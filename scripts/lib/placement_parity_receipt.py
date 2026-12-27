"""Commit-bound archived placement evidence for local and synced CPU gates."""
from contextlib import closing
import base64
import socket
import sqlite3
import subprocess
import hashlib
import json
import os
from pathlib import Path
import re
import xml.etree.ElementTree as ET

if __package__:
    from . import cuteafd_paths
    from .placement_groups import ASSEMBLY_HELPERS, JOBS
else:
    import cuteafd_paths
    from placement_groups import ASSEMBLY_HELPERS, JOBS

LOCK = 'third_party/sparkinfer.lock.json'
MANIFEST = 'scripts/build/placement-parity-archives.json'
PATHS = (
    'scripts/lib/placement_groups/', 'scripts/build/placement-offline.py',
    'scripts/lib/placement_switch.py', 'scripts/lib/placement_activation.py', 'scripts/tests/test_placement_activation.py',
    'scripts/build/placement-discovery-inputs.py', 'scripts/build/placement-produce.py',
    'scripts/build/placement-toolchain.lock.json', 'scripts/tests/test_placement_discovery.py',
    'scripts/dev/placement-seed', 'scripts/lib/placement_journal.py', 'scripts/lib/placement_seed.py',
    'scripts/tests/test_placement_journal.py', 'scripts/tests/test_placement_seed_dispatch.py',
    'scripts/dev/placement-parity', 'scripts/lib/placement_parity_receipt.py',
    'scripts/tests/test_kernel_records.py', 'scripts/tests/test_placement_groups.py', 'scripts/tests/test_placement_parity.py',
    'rust/crates/cuteafd-loader-placement/src/plan/inputs/grouped.rs',
    'rust/crates/cuteafd-loader-placement/src/plan/inputs/grouped/',
    MANIFEST, JOBS, *ASSEMBLY_HELPERS, 'scripts/build/export-placement-inputs.py',
    'python/tools/aot/export_b12x_dense_trellis_k6_aot.py', 'rust/Cargo.lock',
)
RUST_CASES = ('both_views', 'compact_record_mutations', 'rejects_changed_generic_invocations_and_verifier')
OUTPUTS = ('baseline.pin', 'candidate.pin', 'junit.xml', 'rust.txt')
ARCHIVE_TESTS = ('test_baseline_both_views_without_workers', 'test_retained_pair_reuse')
RUST_TEST = 'plan::inputs::grouped::tests::archived_'
ROOT = Path(__file__).resolve().parents[2]
ORIGIN = 'refs/remotes/origin/dev'


def archive_spec():
    """Read local producer inputs only on parity paths. Landing reads the candidate commit."""
    return json.loads((ROOT / MANIFEST).read_bytes())


def archive_batches():
    return tuple(row['batch'] for row in archive_spec()['batches'])


def relevant(git, head, base, merge_base=None):
    # PeerSwarm sync transfers HEAD and its ancestors but does not refresh
    # origin/dev. Only raptor can use that ref to determine the queue delta.
    local = coordinator()
    if local:
        if ORIGIN not in git('for-each-ref', '--format=%(refname)', ORIGIN).splitlines():
            raise SystemExit('cpu-gate: missing origin/dev on raptor')
    elif not merge_base:
        raise SystemExit('cpu-gate: synced workers require --placement-merge-base computed on raptor')
    if merge_base and (not re.fullmatch('[0-9a-f]{40}', merge_base)
                       or git('merge-base', merge_base, head).strip() != merge_base):
        raise SystemExit('cpu-gate: expected a full ancestor SHA for --placement-merge-base')
    if local and merge_base and origin_base(git, head) != merge_base:
        raise SystemExit('cpu-gate: placement merge base differs from origin/dev')
    # A synced worker cannot distinguish a landed tip from a supplied
    # empty range masking earlier placement commits. Require proof for both.
    if not local and merge_base == head:
        return True
    if git('status', '--porcelain', '--untracked-files=all', '--', *PATHS):
        return True
    if git('diff-tree', '--root', '-m', '-r', '--no-commit-id', '--name-only', '--no-renames', head, '--', *PATHS):
        return True
    # A comparison range can broaden, never narrow, the branch delta.
    return any(git('diff', '--name-only', '--no-renames', '--merge-base', ref, head, '--', *PATHS)
               for ref in (ORIGIN if local else merge_base, base) if ref)


def clean(git, head):
    return (not git('status', '--porcelain', '--untracked-files=all', '--ignore-submodules=none')
            and git('rev-parse', 'HEAD').strip() == head)


def coordinator():
    return socket.gethostname().split('.')[0] == 'raptor'


def work_root():
    # Never let a caller-selected cache or state override supply the jobs database.
    if not coordinator():
        raise ValueError('authoritative placement parity requires raptor')
    return cuteafd_paths.swarm_root(ROOT, env={}) / 'peerswarm.state' / 'work'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def origin_base(git, head):
    base = git('merge-base', ORIGIN, head).strip()
    if not re.fullmatch('[0-9a-f]{40}', base):
        raise ValueError('cannot determine origin/dev merge base')
    return base


def job_record(head, *, running=False):
    """Select the latest exact-revision attempt, even if a later retry failed."""
    if not re.fullmatch('[0-9a-f]{40}', head):
        raise ValueError('invalid placement parity revision')
    work = work_root()
    prefix = f'scripts/dev/placement-parity --head {head} --inputs '
    with closing(sqlite3.connect((work / 'peerswarm.db').as_uri() + '?mode=ro', uri=True)) as db:
        db.row_factory = sqlite3.Row
        row = db.execute("""SELECT id, command, unit_name, host, exec_mode, workdir, log_path,
                                   status, exit_code, finished_at, cancel_requested, terminate_requested
                            FROM jobs WHERE command GLOB ? ORDER BY id DESC LIMIT 1""", (prefix + '*',)).fetchone()
    if (row is None or row['host'] != 'local' or row['exec_mode'] != 'local'
            or row['cancel_requested'] or row['terminate_requested']
            or not re.fullmatch(re.escape(prefix) + r'/[A-Za-z0-9_./-]+', row['command'])):
        raise ValueError('missing local placement parity job')
    if running:
        if (str(row['id']) != os.environ['PEERSWARM_JOB_ID'] or row['unit_name'] != os.environ['PEERSWARM_JOB_UNIT']
                or Path(row['workdir']).resolve() != ROOT or row['status'] != 'running'):
            raise ValueError('placement parity job does not match this producer')
    elif row['status'] != 'succeeded' or row['exit_code'] != 0 or not row['finished_at']:
        raise ValueError('placement parity did not complete successfully')
    log = work / row['log_path']
    if not log.is_relative_to(work / 'data') or log.resolve() != log or log.suffix != '.log':
        raise ValueError('invalid job log')
    return row, log


def check_outputs(outputs, spec):
    cases = ET.fromstring(outputs['junit.xml']).findall('.//testcase')
    if (sorted(case.get('name', '') for case in cases) != sorted(ARCHIVE_TESTS)
            or any(case.find(tag) is not None for case in cases for tag in ('skipped', 'error', 'failure'))):
        raise ValueError('both placement archive tests must pass')
    lines = outputs['rust.txt'].decode().splitlines()
    for name in RUST_CASES:
        if lines.count(f'test {RUST_TEST}{name} ... ok') != 1:
            raise ValueError(f'missing successful test {name}')
    for name, reference in zip(OUTPUTS[:2], spec['batches'], strict=True):
        line = outputs[name].decode()
        pins = json.loads(line.removeprefix('Reader pins '))
        if (not line.startswith('Reader pins ') or pins['batch'] != reference['batch']
                or pins['selection'] != reference['selection']):
            raise ValueError('wrong placement reader pins')


def evidence(row, head, base, outputs, spec, active):
    check_outputs(outputs, spec)
    batches = [item['batch'] for item in spec['batches']]
    return json.dumps(dict(schema=4, scope='archive-replay', archive_revision=spec['revision'],
                           active_revision=active['revision'], head=head, merge_base=base, host='raptor', job_id=row['id'],
                           unit=row['unit_name'], workdir=row['workdir'], batches=batches,
                           sha256={name: digest(outputs[name]) for name in OUTPUTS}),
                      sort_keys=True, separators=(',', ':')).encode()


def marker(raw):
    return 'Placement parity receipt SHA256 ' + digest(raw)


def publish(git, head, verify):
    row, log = job_record(head, running=True)
    base = origin_base(git, head)
    if not clean(git, head):
        raise ValueError('placement parity requires a clean checkout at the registered revision')
    outputs = verify()
    raw = evidence(row, head, base, outputs, archive_spec(), json.loads(git('show', f'{head}:{LOCK}')))
    if not clean(git, head) or origin_base(git, head) != base:
        raise ValueError('placement parity checkout or merge base changed during the run')
    folder = log.with_suffix('.parity')
    folder.mkdir(mode=0o700)
    for name in OUTPUTS:
        (folder / name).write_bytes(outputs[name])
    (folder / 'receipt.json').write_bytes(raw)
    print(marker(raw), flush=True)


def verify_checkout(git, row, head):
    """The coordinator may be on dev. Check the recorded linked worktree, not its own HEAD."""
    root = Path(row['workdir'])
    if not root.is_absolute() or root.resolve(strict=True) != root:
        raise ValueError('invalid placement job worktree')

    def producer(*args):
        return subprocess.run(['git', '--no-optional-locks', '--no-replace-objects', '-C', str(root), *args],
                              check=True, capture_output=True, text=True, timeout=60,
                              env={k: v for k, v in os.environ.items() if not k.startswith('GIT_')}).stdout.strip()

    common = ('rev-parse', '--path-format=absolute', '--git-common-dir')
    if (Path(producer('rev-parse', '--show-toplevel')) != root
            or not Path(producer(*common)).samefile(git(*common).strip())
            or not clean(producer, head)):
        raise ValueError('placement parity job checkout changed')


AUTHORITY_ERRORS = (IndexError, KeyError, ValueError, TypeError, OSError, AttributeError,
                    sqlite3.Error, ET.ParseError, subprocess.SubprocessError)


def authoritative(git, head):
    row, log = job_record(head)
    verify_checkout(git, row, head)
    folder = log.with_suffix('.parity')
    if folder.is_symlink() or any((folder / n).is_symlink() or not (folder / n).is_file()
                                   for n in (*OUTPUTS, 'receipt.json')):
        raise ValueError('invalid retained parity files')
    outputs = {name: (folder / name).read_bytes() for name in OUTPUTS}
    # A landing may itself refresh the archived batch pair.
    spec = json.loads(git('show', f'{head}:{MANIFEST}'))
    raw = evidence(row, head, origin_base(git, head), outputs, spec, json.loads(git('show', f'{head}:{LOCK}')))
    if ((folder / 'receipt.json').read_bytes() != raw
            or log.read_bytes().splitlines().count(marker(raw).encode()) != 1):
        raise ValueError('parity outputs differ from the recorded job')
    return raw


def require(git, head, hint=None, merge_base=None):
    if not clean(git, head):
        raise SystemExit('cpu-gate: placement parity requires a clean, unchanged checkout')
    try:
        if coordinator():
            # A worker hint is never a substitute for the raptor job.
            raw = authoritative(git, head)
            return base64.urlsafe_b64encode(raw).decode()
        # Workers cannot attest a pass. This is only an early consistency check.
        raw = base64.b64decode(hint, altchars=b'-_', validate=True)
        info = json.loads(raw)
        if not merge_base:
            raise ValueError('missing raptor merge base')
        base = merge_base
        if (info['schema'] != 4 or info['scope'] != 'archive-replay'
                or info['archive_revision'] != archive_spec()['revision']
                or info['active_revision'] != json.loads(git('show', f'{head}:{LOCK}'))['revision']
                or info['head'] != head or info['merge_base'] != base or info['host'] != 'raptor'
                or not isinstance(info['job_id'], int) or info['job_id'] <= 0 or info['batches'] != list(archive_batches())
                or set(info['sha256']) != set(OUTPUTS)
                or any(not re.fullmatch('[0-9a-f]{64}', h) for h in info['sha256'].values())):
            raise ValueError('wrong advisory placement receipt')
    except AUTHORITY_ERRORS:
        raise SystemExit('cpu-gate: run scripts/dev/placement-parity for this HEAD on raptor and check retained outputs') from None
