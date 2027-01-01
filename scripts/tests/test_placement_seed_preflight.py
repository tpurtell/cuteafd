"""Offline #686 preflight. Never touch the host's schedules, installed binaries or caches."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import pytest

from scripts.lib.placement_groups import preflight as gate

ROOT = Path(__file__).resolve().parents[2]
ATTEMPT = 'c' * 32


def collect_fleet(policy, monkeypatch):
    reports = []
    for host in policy:
        monkeypatch.setattr(gate.socket, 'gethostname', lambda host=host: host)
        reports.append(gate.collect(policy, ATTEMPT))
    return reports


@pytest.fixture
def fleet(tmp_path, monkeypatch):
    binary = tmp_path / 'peerswarm'
    binary.write_text('test release')
    checkout = tmp_path / 'old'
    for name in gate.GC_FILES:
        (checkout / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, checkout / name)
    sources = {'--user': '', '--system': '', 'crontab': f'@daily {binary} gc --apply\n@weekly {checkout}/scripts/dev/cache-gc'}
    rule = dict(binary=str(binary), sha256=gate.file_sha(binary), checkouts=[str(checkout)],
                extra_sources=[], non_gc_sha256={}, non_gc_targets={}, schedules_sha256=gate.fingerprint(sources))
    policy = {host: deepcopy(rule) for host in gate.required_hosts()}
    assert len(policy) == 10 and {'maxq', 'raptor', 'kakapo', 'cassowary'} <= policy.keys()

    def probe(*args):
        assert args == (str(binary), 'worker-compat', '--json', '--require-feature', gate.FEATURE)
        return json.dumps(dict(remote_protocol_version=1, features=[gate.FEATURE], git_sha='unknown'))

    monkeypatch.setattr(gate, 'run', probe)
    monkeypatch.setattr(gate, 'schedules', lambda extra, pins: sources)
    monkeypatch.setattr(gate, 'shutil', SimpleNamespace(which=lambda _: str(binary)))
    monkeypatch.setattr(gate.time, 'time', lambda: 1000)
    return policy, collect_fleet(policy, monkeypatch)


def test_parity_manifest_bound_to_replay_and_every_checkout(fleet):
    from scripts.lib.placement_parity_receipt import MANIFEST

    policy, reports = fleet
    expected = gate.file_sha(ROOT / MANIFEST)
    for report in reports:
        for files in report['checkouts'].values():
            assert files[MANIFEST] == expected
    gate.verify(policy, ATTEMPT, reports)


def test_missing_deployed_manifest_blocks_collection(fleet, tmp_path):
    policy, _ = fleet
    (tmp_path / 'old' / gate.PARITY_MANIFEST).unlink()
    with pytest.raises(FileNotFoundError, match='placement-parity-archives'):
        gate.collect(policy, ATTEMPT)


def test_matching_fleet_with_stale_pin_cannot_seed(fleet, monkeypatch):
    policy, reports = fleet
    stale = '1' * 64
    monkeypatch.setitem(gate.GC_FILES, gate.PARITY_MANIFEST, stale)
    for report in reports:
        for files in report['checkouts'].values():
            files[gate.PARITY_MANIFEST] = stale
    with pytest.raises(ValueError, match='differs from the replay manifest'):
        gate.verify(policy, ATTEMPT, reports)


def test_manifest_is_not_a_gc_launcher():
    rule = dict(binary='/bin/peerswarm', checkouts=['/old'])
    with pytest.raises(ValueError, match='unapproved'):
        gate.inspect_commands({'crontab': f'@daily python3 /old/{gate.PARITY_MANIFEST}'}, rule)


def test_offline_cli(fleet, tmp_path, monkeypatch, capsys):
    policy, reports = fleet
    paths = []
    for i, obj in enumerate([policy, *reports]):
        path = tmp_path / f'{i}.json'
        path.write_text(json.dumps(obj))
        paths.append(str(path))
    monkeypatch.setattr(sys, 'argv', ['preflight', 'verify', paths[0], ATTEMPT, *paths[1:]])
    gate.main()
    assert 'passed' in capsys.readouterr().out
    Path(paths[-1]).write_text('{"host":"a","host":"b"}')
    with pytest.raises(SystemExit, match='duplicate'):
        gate.main()


@pytest.mark.parametrize('failure', [
    'legacy', 'policy', 'duplicate', 'feature', 'old', 'future', 'attempt',
    'unapproved', 'protocol', 'checkout', 'schedules', 'policy-changed',
])
def test_reject_incomplete_or_stale_evidence(fleet, failure):
    policy, reports = fleet
    report = next(r for r in reports if r['host'] == 'kakapo')
    if failure == 'legacy':
        reports.remove(report)
    elif failure == 'policy':
        del policy['kakapo']
    elif failure == 'duplicate':
        reports.append(report)
    elif failure == 'feature':
        report['compat']['features'] = ['remote_unit_v1']
    elif failure == 'old':
        report['started'] = 699
    elif failure == 'future':
        report['started'] = 1001
    elif failure == 'attempt':
        report['attempt'] = 'a' * 32
    elif failure == 'unapproved':
        report['sha256'] = 'f' * 64
    elif failure == 'protocol':
        report['compat']['remote_protocol_version'] = True
    elif failure == 'checkout':
        report['checkouts'].clear()
    elif failure == 'schedules':
        report['schedules_sha256'] = 'a' * 64
    elif failure == 'policy-changed':
        policy['kakapo']['extra_sources'] = ['/new']
    with pytest.raises(ValueError):
        gate.verify(policy, ATTEMPT, reports)


@pytest.mark.parametrize('file', [*gate.GC_FILES, 'peerswarm'])
def test_reject_modified_deployment(fleet, tmp_path, file):
    policy, _ = fleet
    (tmp_path / ('' if file == 'peerswarm' else 'old') / file).write_text('changed')
    with pytest.raises(ValueError, match='unapproved|unprotected'):
        gate.collect(policy, ATTEMPT)


@pytest.mark.parametrize('command', [
    '@/new/peerswarm argv0 gc', 'nice -n 5 /new/peerswarm gc',
    'ionice -c 3 /new/peerswarm gc', '/usr/bin/timeout 60 /new/peerswarm gc',
    '/old/scripts/dev/cache-gc --apply', 'peerswarm gc --apply',
    '"/old/bin/peerswarm" "gc" --apply', '/old/scripts/dev/cache-gc&&echo done',
    'python3 ./scripts/dev/prune-placement-inputs', '/old/bin/peerswarm --root /tmp gc',
])
def test_unresolved_gc_command(command):
    with pytest.raises(ValueError, match='unapproved'):
        gate.inspect_commands({'--user/a.timer/a.service': 'ExecStart=' + command}, {'binary': '/new/peerswarm', 'checkouts': []})


def test_cron_and_timer_inventory(tmp_path, monkeypatch):
    def run(*args):
        if args[0] == 'crontab':
            return '@daily /bin/test'
        if 'list-units' in args:
            return 'daily.timer loaded active waiting Daily'
        if '--property=Triggers' in args:
            return 'gc.service'
        if '--property=NeedDaemonReload' in args:
            return 'no'
        assert 'cat' in args
        return 'ExecStart=/old/scripts/dev/cache-gc' if args[-1] == 'gc.service' else 'OnCalendar=daily'

    monkeypatch.setattr(gate, 'run', run)
    (tmp_path / 'cron.d').mkdir()
    (tmp_path / 'cron.d/daily').write_text('@daily root /bin/test')
    sources = gate.schedules([], etc=tmp_path)
    assert len(sources) == 8
    with pytest.raises(ValueError, match='unapproved'):
        gate.inspect_commands(sources, {'binary': '/bin/peerswarm', 'checkouts': []})
    monkeypatch.setattr(gate, 'run', lambda *args: 'daily.timer' if 'list-units' in args else '')
    with pytest.raises(ValueError, match='unresolved timer'):
        gate.schedules([], etc=tmp_path)


def test_nested_scheduled_launchers(fleet, tmp_path, monkeypatch):
    policy, reports = fleet
    outer = tmp_path / 'nightly'
    inner = tmp_path / 'maintain'
    outer.write_text(f'#!/bin/sh\nset -eu\nexec /usr/bin/flock -n /run/cache.lock {inner}\n')
    script = tmp_path / 'old/scripts/dev/cache-gc'
    inner.write_text(f'#!/usr/bin/env bash\nexec /usr/bin/env MODE=daily python3 "{script}" --dry-run\n')
    sources = {
        '--user': '', '--system': '',
        '--system/daily.timer/job.service': f"[Service]\nExecStart=-/bin/sh -c 'exec {outer}'",
        'crontab': f'30 4 * * 6 /usr/bin/env bash {outer}',
        str(outer): outer.read_text(), str(inner): inner.read_text(),
    }
    original = gate.schedules
    host = reports[-1]['host']
    monkeypatch.setattr(gate, 'schedules', lambda *args: sources if gate.socket.gethostname() == host else original(*args))
    rule = policy[host]
    rule.update(extra_sources=[str(outer), str(inner)], schedules_sha256=gate.fingerprint(sources))
    reports = collect_fleet(policy, monkeypatch)
    gate.verify(policy, ATTEMPT, reports)
    sources[str(inner)] += '# drift\n'
    reports[-1] = gate.collect(policy, ATTEMPT)
    with pytest.raises(ValueError, match='unreviewed scheduler'):
        gate.verify(policy, ATTEMPT, reports)
    sources[str(inner)] = '#!/bin/sh\nexec /stale/scripts/dev/cache-gc\n'
    with pytest.raises(ValueError, match='unapproved'):
        gate.collect(policy, ATTEMPT)


@pytest.mark.parametrize('action', [
    'env BASH_ENV=/old bash /opt/child', 'exec /opt/missing', 'exec /opt/nightly', 'exec /bin/sh /opt/nightly',
    '/usr/bin/env bash -c "exec /stale/peerswarm gc"',
    'exec "$ROOT/scripts/dev/cache-gc"', 'python3 -m cache_gc_multihost',
    'exec /opt/peerswarm job run -- /stale/scripts/dev/cache-gc',
    'eval "$JOB"', '/usr/bin/env -S "$COMMAND"', 'bash -c "unterminated',
    'exec /opt/peerswarm gc && /old/peerswarm gc', 'exec ./maintain', 'exec /opt/miss*',
])
def test_reject_unresolved_dispatch(action):
    sources = {
        '/etc/cron.d/nightly': '@daily tj /opt/nightly',
        '/opt/nightly': '#!/bin/bash\nexec /opt/child',
        '/opt/child': '#!/bin/sh\n' + action,
    }
    rule = dict(binary='/opt/peerswarm', checkouts=[], extra_sources=['/opt/nightly', '/opt/child'])
    with pytest.raises(ValueError, match='unapproved'):
        gate.inspect_commands(sources, rule)


def test_missing_or_indirect_scheduler_source(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, 'run', lambda *args: '')
    path = tmp_path / 'wrapper'
    with pytest.raises(ValueError, match='unreadable'):
        gate.schedules([path], etc=tmp_path)
    actual = tmp_path / 'real'
    actual.write_text('#!/bin/sh\ntrue')
    path.symlink_to(actual)
    with pytest.raises(ValueError, match='indirect'):
        gate.schedules([path], etc=tmp_path)


@pytest.mark.parametrize('schema', [1, 2, 3, 4, 5, 6])
def test_reject_previous_collector(fleet, schema):
    policy, reports = fleet
    reports[-1]['schema'] = schema
    with pytest.raises(ValueError, match='mismatched'):
        gate.verify(policy, ATTEMPT, reports)


@pytest.mark.parametrize(('origin', 'config'), [
    ('/etc/cron.daily/cache', '#!/old/launcher\necho ok'),
    ('crontab', 'SHELL=/opt/old-wrapper\n@daily /opt/peerswarm gc'),
    ('/etc/cron.d/cache', 'PATH=/opt/old:/bin\n@weekly tj /opt/peerswarm gc'),
    ('--user/t.timer/t.service', 'EnvironmentFile=/opt/old\nExecStart=/opt/peerswarm gc'),
    ('--system/t.timer/t.service', 'ExecStart=/opt/peerswarm gc\nExecStartPost=/old'),
])
def test_unresolved_scheduler_context(origin, config):
    with pytest.raises(ValueError, match='unresolved'):
        gate.inspect_commands({origin: config}, dict(binary='/opt/peerswarm', checkouts=[]))


def test_reviewed_stock_schedules(fleet, monkeypatch):
    monkeypatch.setattr(gate, 'package_file', lambda path: str(path) == '/usr/lib/apt/apt.systemd.daily')
    policy, reports = fleet
    host = reports[-1]['host']
    rule = policy[host]
    stock = {
        '/etc/crontab': '17 * * * * root cd / && run-parts --report /etc/cron.hourly\n',
        '--system/apt-daily.timer/apt-daily.service':
            '[Unit]\nWants=network-online.target\n[Service]\nExecStart=/usr/lib/apt/apt.systemd.daily update\n',
    }
    sources = {**stock, '--user': '', '--system': '', 'crontab': f"@daily {rule['binary']} gc --plan"}
    original = gate.schedules
    monkeypatch.setattr(gate, 'schedules', lambda *args: sources if gate.socket.gethostname() == host else original(*args))
    rule['schedules_sha256'] = gate.fingerprint(sources)
    with pytest.raises(ValueError, match='unresolved'):
        gate.collect(policy, ATTEMPT)
    rule['non_gc_sha256'] = {origin: gate.digest(text.encode()) for origin, text in stock.items()}
    reports = collect_fleet(policy, monkeypatch)
    gate.verify(policy, ATTEMPT, reports)
    assert reports[-1]['non_gc_count'] == len(stock)
    reports[-1]['non_gc_count'] = 0
    with pytest.raises(ValueError, match='mismatched'):
        gate.verify(policy, ATTEMPT, reports)
    reports[-1]['non_gc_count'] = len(stock)
    rule['non_gc_sha256'].clear()
    with pytest.raises(ValueError, match='mismatched'):
        gate.verify(policy, ATTEMPT, reports)


@pytest.mark.parametrize('action', [
    '/opt/custom-release', 'peerswarm gc', 'exec /opt/nightly', 'bash nightly',
    'python3 -m cache_gc_host_agent', '/old/cache-"gc"', 'something gc',
    *(f'/old/{name}' for name in gate.GC_FILES),
])
def test_pins_cannot_exempt_gc_references(action):
    text = f'@daily root {action}\n'
    rule = dict(binary='/opt/custom-release', checkouts=[], extra_sources=['/opt/nightly'],
                non_gc_sha256={'/etc/crontab': gate.digest(text.encode())})
    sources = {'/etc/crontab': text, '/opt/nightly': '#!/bin/sh\ntrue\n'}
    with pytest.raises(ValueError, match='GC reference'):
        gate.inspect_commands(sources, rule)


@pytest.mark.parametrize('origin', ['/etc/crontab', '/etc/cron.d/other', '*', '/opt/nightly'])
def test_exception_requires_exact_origin_and_content(origin):
    text = '#!/bin/sh\ntrue\n'
    rule = dict(binary='/opt/peerswarm', checkouts=[], extra_sources=['/opt/nightly'],
                non_gc_sha256={origin: gate.digest(text.encode())})
    sources = {'/etc/crontab': text + '\n', '/opt/nightly': text}
    with pytest.raises(ValueError, match='non-GC source'):
        gate.inspect_commands(sources, rule)


@pytest.mark.parametrize('origin', ['/var/spool/cron/crontabs/tj', '/var/spool/cron/tj'])
def test_account_crontabs(origin):
    rule = dict(binary='/opt/peerswarm', checkouts=[], extra_sources=[origin])
    jobs = '@daily /opt/peerswarm gc\n30 4 * * 6 /opt/peerswarm gc --plan'
    gate.inspect_commands({origin: jobs}, rule)
    with pytest.raises(ValueError, match='unapproved'):
        gate.inspect_commands({origin: '@daily /stale /opt/peerswarm gc'}, rule)


def test_unreferenced_wrapper_requires_interpreter():
    rule = dict(binary='/opt/peerswarm', checkouts=[], extra_sources=['/opt/nightly'])
    with pytest.raises(ValueError, match='interpreter'):
        gate.inspect_commands({'/opt/nightly': 'true\n'}, rule)


def test_scheduler_command_preserves_pinned_bytes(monkeypatch):
    raw = b'@daily /usr/bin/maintenance\r\n'
    result = gate.subprocess.CompletedProcess([], 0, raw, b'')
    monkeypatch.setattr(gate.subprocess, 'run', lambda *args, **kwargs: result)
    text = gate.run('crontab', '-l')
    assert text.encode() == raw
    rule = dict(binary='/opt/peerswarm', checkouts=[],
                non_gc_sha256={'crontab': gate.digest(raw.replace(b'\r', b''))})
    with pytest.raises(ValueError, match='changed non-GC'):
        gate.inspect_commands({'crontab': text}, rule)
    result.returncode, result.stdout, result.stderr = 1, b'', b'no crontab for tj\n'
    assert gate.run('crontab', '-l') == ''


@pytest.mark.parametrize('pins', [[], {'/etc/crontab': '*'}, {'': '0' * 64}])
def test_malformed_non_gc_policy(fleet, pins):
    policy, reports = fleet
    policy[reports[-1]['host']]['non_gc_sha256'] = pins
    with pytest.raises(ValueError, match='invalid non-GC'):
        gate.collect(policy, ATTEMPT)


def test_pinned_scheduler_symlink(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, 'run', lambda *args: '')
    daily = tmp_path / 'cron.daily'
    daily.mkdir()
    link = daily / 'browser'
    target = tmp_path / 'package-job'
    target.write_text('#!/bin/sh\n/usr/bin/true\n')
    link.symlink_to(target)
    with pytest.raises(ValueError, match='indirect scheduler'):
        gate.schedules([], etc=tmp_path)
    pin = dict(link=str(target), resolved=str(target), sha256=gate.file_sha(target))
    pins = {str(link): pin}
    rule = dict(binary='/opt/peerswarm', checkouts=[], non_gc_sha256=pins)
    gate.inspect_commands(gate.schedules([], pins, etc=tmp_path), rule)
    link.unlink()
    link.symlink_to(str(target.parent) + '/./' + target.name)
    assert link.resolve() == target
    with pytest.raises(ValueError, match='changed non-GC link'):
        gate.schedules([], pins, etc=tmp_path)
    other = tmp_path / 'copy'
    shutil.copyfile(target, other)
    link.unlink()
    link.symlink_to(other)
    with pytest.raises(ValueError, match='changed non-GC'):
        gate.inspect_commands(gate.schedules([], pins, etc=tmp_path), rule)
    link.unlink()
    link.symlink_to(target)
    target.write_text('#!/bin/sh\nfalse\n')
    with pytest.raises(ValueError, match='changed non-GC'):
        gate.inspect_commands(gate.schedules([], pins, etc=tmp_path), rule)


@pytest.mark.parametrize('command', [
    '/home/tj/.local/bin/mount-nas.sh', '-/home/tj/bin/helper',
    '/bin/sh "/home/tj/my script.sh"', '/bin/sh -c "exec /home/tj/bin/start.py"',
])
def test_exempt_unit_requires_executable_pin(command):
    origin = '--user/mount-nas.timer/mount-nas.service'
    text = f'[Service]\nExecStart={command}\n'
    rule = dict(binary='/opt/peerswarm', checkouts=[], non_gc_sha256={origin: gate.digest(text.encode())})
    with pytest.raises(ValueError, match='unpinned non-GC executable'):
        gate.inspect_commands({origin: text}, rule)


def test_exempt_target_closure(tmp_path):
    origin = '--user/mount-nas.timer/mount-nas.service'
    launcher = tmp_path / 'mount-nas.sh'
    child = tmp_path / 'helper'
    child.write_text('#!/bin/sh\n/usr/bin/true\n')
    child.chmod(0o755)
    launcher.write_text(f'#!/bin/sh\nexec {child}\n')
    text = f'[Service]\nExecStart=/bin/bash {launcher}\n'
    targets = {str(launcher): gate.file_sha(launcher)}
    # Our test scratch root lives inside peerswarm.state, so test the
    # executable walk with the GC script names alone as protected tokens.
    def check():
        gate.inspect_exempt({origin: text}, {origin: gate.digest(text.encode())}, targets,
                            {Path(name).stem for name in gate.GC_FILES})

    with pytest.raises(ValueError, match='unpinned non-GC executable'):
        check()
    targets[str(child)] = gate.file_sha(child)
    check()
    child.write_text('#!/bin/sh\nexec /old/scripts/dev/cache-gc\n')
    with pytest.raises(ValueError, match='changed non-GC executable'):
        check()
    targets[str(child)] = gate.file_sha(child)
    with pytest.raises(ValueError, match='GC reference'):
        check()
    child.unlink()
    child.symlink_to(launcher)
    with pytest.raises(ValueError, match='indirect or missing'):
        check()


@pytest.mark.parametrize('change', ['owned', 'writable', 'parent', 'symlink'])
def test_package_path_must_remain_root_controlled(tmp_path, monkeypatch, change):
    package = tmp_path / 'usr/bin'
    package.mkdir(parents=True)
    tool = package / 'tool'
    tool.write_text('#!/bin/sh\ntrue\n')
    tool.chmod(0o755)
    monkeypatch.setattr(gate, 'PACKAGE_DIRS', (package,))
    # Simulate package ownership and mode without any privileged filesystem changes.
    original = Path.lstat
    overrides = {}

    def metadata(path):
        from types import SimpleNamespace
        actual = original(path)
        uid, writable = overrides.get(path, (0, 0))
        return SimpleNamespace(st_uid=uid, st_mode=(actual.st_mode & ~0o022) | writable)

    monkeypatch.setattr(Path, 'lstat', metadata)
    assert gate.package_file(tool)
    if change == 'symlink':
        tool.unlink()
        outside = tmp_path / 'other'
        outside.write_text('other')
        tool.symlink_to(outside)
    else:
        overrides[package if change == 'parent' else tool] = (1000, 0) if change == 'owned' else (0, 0o002)
    assert not gate.package_file(tool)


def test_link_cannot_exempt_gc_reference():
    origin = '/etc/cron.daily/maintenance'
    text = '#!/bin/sh\ntrue\n'
    pin = dict(link='/opt/cache-gc', resolved='/opt/cache-gc', sha256=gate.digest(text.encode()))
    rule = dict(binary='/opt/peerswarm', checkouts=[], non_gc_sha256={origin: pin})
    sources = {origin: dict(link=pin['link'], resolved=pin['resolved'], body=text)}
    with pytest.raises(ValueError, match='GC reference'):
        gate.inspect_commands(sources, rule)
    with pytest.raises(ValueError, match='changed non-GC link'):
        gate.inspect_commands({origin: text}, rule)


@pytest.mark.parametrize('command', [
    """/bin/sh -c "'/home/tj/bin/nightly'" """,
    """/bin/sh -c '"/home/tj/bin/nightly"' """,
    """/bin/sh -c '`/home/tj/bin/nightly`' """,
    """bash -ec 'exec /home/tj/bin/nightly'""",
    '/bin/sh -e /home/tj/bin/nightly',
    '/usr/bin/python3 -u /home/tj/bin/nightly',
    '/usr/bin/env -S "python3 -u /home/tj/bin/nightly"',
    '/usr/bin/env -S python3 -u /home/tj/bin/nightly',
    '/usr/bin/env --split-string="sh -e /home/tj/bin/nightly"',
])
def test_wrapped_extensionless_command_requires_pin(command, monkeypatch):
    monkeypatch.setattr(gate, 'package_file', lambda path: str(path).startswith(('/usr/bin/', '/bin/')))
    origin = '--user/a.timer/a.service'
    text = f'ExecStart={command}\n'
    assert list(gate.referenced_targets(origin, text)) == [Path('/home/tj/bin/nightly')]
    rule = dict(binary='/opt/peerswarm', checkouts=[], non_gc_sha256={origin: gate.digest(text.encode())})
    with pytest.raises(ValueError, match='unpinned non-GC executable'):
        gate.inspect_commands({origin: text}, rule)


@pytest.mark.parametrize(('origin', 'prefix'), [
    ('/etc/anacrontab', '1 5 job'),
    ('/etc/cron.d/task', '@daily root'),
    ('/etc/crontab', '30 4 * * 7 tj'),
    ('crontab', '@hourly'),
    ('/var/spool/cron/crontabs/tj', '0 6 * * *'),
])
def test_absent_cron_target_requires_pin(tmp_path, origin, prefix):
    target = tmp_path / 'not-installed'
    text = f'PATH=/bin:/usr/bin\nHOME=/var/empty\n{prefix} {target}\n'
    assert list(gate.referenced_targets(origin, text)) == [target]


def test_ignore_non_dispatch_metadata_and_input_data(monkeypatch):
    monkeypatch.setattr(gate, 'package_file', lambda path: str(path).startswith(('/usr/bin/', '/bin/')))
    service = """[Unit]
Description=Today's scheduled task
ConditionPathExists=/var/local/data
RequiresMountsFor=/mnt/files
[Service]
WorkingDirectory=/home/account
Environment=ROOT=/tmp
ExecStartPre=/home/account/pre
ExecStart=/bin/sh -e /home/account/run
"""
    assert list(gate.referenced_targets('--user/a.timer/a.service', service)) == [
        Path('/home/account/pre'), Path('/home/account/run')]
    script = """#!/bin/sh
GPG_FILE=/tmp/keyring.gpg
cat <<'KEY'
/3UUMgaqx
Don't tokenize shell data
KEY
read value <<< 'label|/mnt/volume'
exec /home/account/run
"""
    assert list(gate.referenced_targets('/etc/cron.daily/task', script)) == [Path('/home/account/run')]
    python = """#!/usr/bin/python3
print('''The job's status''')
"""
    assert list(gate.referenced_targets('/etc/cron.daily/uploader', python)) == []


@pytest.mark.parametrize('resolved', [None, 1, '/a/../b', 'b'])
def test_reject_invalid_resolved_link_path(fleet, resolved):
    policy, _ = fleet
    rule = policy['raptor']
    rule['non_gc_sha256'] = {'/etc/cron.daily/task': dict(link='/b', resolved=resolved, sha256='a' * 64)}
    with pytest.raises(ValueError, match='invalid non-GC link pin'):
        gate.check_policy(rule)


def test_absent_package_file(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, 'PACKAGE_DIRS', (tmp_path,))
    assert not gate.package_file(tmp_path / 'missing')


@pytest.mark.parametrize('text', [
    """sh -c '"$JOB"'""", 'env -S', 'bash -ec', 'echo `unterminated',
    'cat <<EOF\n$(/home/account/unsafe)\nEOF', 'cat <<DATA\nmissing end',
])
def test_reject_unresolved_exempt_dispatch(text):
    with pytest.raises(ValueError, match='unresolved'):
        list(gate.referenced_targets('/etc/cron.daily/task', text))


@pytest.mark.parametrize('command', [
    '. /optional/input', 'source /optional/input', """/bin/sh -c '. /optional/input'""",
    'CONFIG=/optional/input\n. "$CONFIG"',
])
def test_dot_source_needs_pin(command, monkeypatch):
    monkeypatch.setattr(gate, 'package_file', lambda path: path == Path('/bin/sh'))
    text = '#!/bin/sh\n' + command
    origin = '/etc/cron.daily/backup'
    assert list(gate.referenced_targets(origin, text)) == [Path('/optional/input')]
    with pytest.raises(ValueError, match='unpinned'):
        gate.inspect_exempt({origin: text}, {origin: gate.digest(text.encode())}, {}, set())


def test_absent_pin_is_only_for_missing_sourced_file(tmp_path):
    path = tmp_path / 'optional'
    origin = '/etc/cron.daily/task'
    def check(command):
        gate.inspect_exempt({origin: command}, {origin: gate.digest(command.encode())},
                            {str(path): 'absent'}, set())

    check(f'. {path}')
    for text in (f'{path}', f'sh {path}', f'. {path}\n{path}', f'python3 -u {path}'):
        with pytest.raises(ValueError, match='absent pin'):
            check(text)
    path.write_text('value=changed')
    with pytest.raises(ValueError, match='appeared'):
        check(f'. {path}')
    path.unlink()
    path.symlink_to(tmp_path / 'missing')
    with pytest.raises(ValueError, match='appeared'):
        check(f'. {path}')


@pytest.mark.parametrize('command', [
    """sh -c 'echo "$(/home/account/run)"'""", 'X="$(/home/account/run)"',
    'echo "$(grep "value" "$(/home/account/run)")"', 'X=$(\n/home/account/run\n)',
    'echo "$((1 + $(/home/account/run)))"', 'sh -o errexit /home/account/run',
    'sh +e /home/account/run', 'python3 -W ignore /home/account/run',
    'env -u FOO sh -e /home/account/run', 'env -u FOO /home/account/run',
])
def test_nested_dispatch_cannot_hide_an_executable(command):
    assert list(gate.referenced_targets('/etc/cron.daily/task', command)) == [Path('/home/account/run')]


@pytest.mark.parametrize(('origin', 'command'), [
    ('--user/job.timer/job.service', """ExecStart=sh -c 'echo "$(/home/account/run)"'"""),
    ('/etc/cron.d/task', '0 * * * * tj echo "$(/home/account/run)"'),
])
def test_schedule_substitution(origin, command):
    assert list(gate.referenced_targets(origin, command)) == [Path('/home/account/run')]


@pytest.mark.parametrize('prefix', ['nice -n 19', 'ionice -c3', 'flock /tmp/lock', 'timeout 2', 'nohup', 'setsid'])
def test_refuse_opaque_prefix(prefix):
    for action in ("sh -c '/home/account/run'", 'sh -e /home/account/run'):
        with pytest.raises(ValueError, match='prefix wrapper'):
            list(gate.referenced_targets('crontab', f'@daily {prefix} {action}'))


@pytest.mark.parametrize('header', ["sh <<'EOF'", 'python3 <<EOF', 'cat | sh <<EOF', 'cat <<EOF | sh'])
def test_reject_executable_heredoc(header):
    with pytest.raises(ValueError, match='heredoc'):
        list(gate.referenced_targets('/etc/cron.daily/task', header + '\n/home/account/run\nEOF'))


def test_heredoc_delimiter_and_empty_command_operand():
    origin = '/etc/cron.daily/task'
    assert not list(gate.referenced_targets(origin, 'sh -c "" /missing/argument'))
    assert not list(gate.referenced_targets(origin, 'cat <<EOF\n\tEOF\n/data\nEOF'))
    assert list(gate.referenced_targets(origin, 'cat <<-EOF\n\tEOF\n/run/task')) == [Path('/run/task')]


def test_package_shell_data_and_static_sourced_config(monkeypatch):
    monkeypatch.setattr(gate, 'package_file', lambda path: path == Path('/usr/bin/helper'))
    script = """CONFIG="/etc/default/fixture"
TOOL=$(command -v helper 2>/dev/null)
DATA=$(cat <<END
/random-base64
END
)
VALUE=$($TOOL --version)
N=$(($N + 1))
. "$CONFIG"
"""
    assert list(gate.referenced_targets('/etc/cron.daily/task', script)) == [Path('/etc/default/fixture')]


@pytest.fixture
def readiness_cli(fleet, tmp_path, monkeypatch):
    # Produce fresh reports for the isolated CLI with its real wall clock.
    from datetime import datetime, timezone
    import subprocess

    policy, _ = fleet
    now = int(datetime.now(timezone.utc).timestamp())
    monkeypatch.setattr(gate.time, 'time', lambda: now)
    reports = collect_fleet(policy, monkeypatch)
    policy_path = tmp_path / 'policy.json'
    policy_path.write_text(json.dumps(policy))
    approved = gate.file_sha(policy_path)

    def invoke(*options, digest=approved):
        paths = []
        for i, report in enumerate(reports):
            path = tmp_path / f'observation-{i}.json'
            path.write_text(json.dumps(report))
            paths.append(path)
        return subprocess.run(
            [sys.executable, '-I', '-B', ROOT / 'scripts/build/placement-seed-readiness.py',
             '--policy', policy_path, '--policy-sha256', digest, '--attempt', ATTEMPT, *options, *paths],
            cwd=tmp_path, capture_output=True, text=True, timeout=15)

    return policy_path, reports, invoke


def test_seed_gc_readiness_is_read_only(readiness_cli, tmp_path):
    policy_path, reports, invoke = readiness_cli
    result = invoke()
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == dict(
        action='check-seed-gc', gc_ready=True, attempt=ATTEMPT, policy_sha256=gate.file_sha(policy_path),
        hosts=sorted(gate.required_hosts()), oldest_started=reports[0]['started'])
    assert not any((tmp_path / name).exists() for name in ('placement-groups', 'placement-sets', 'current'))


@pytest.mark.parametrize('failure', [
    'missing', 'none', 'duplicate', 'stale', 'wrong-attempt', 'policy-drift', 'offline', 'recorded',
    'offline-receipt', '--offline', '--recorded',
])
def test_seed_gc_readiness_requires_fresh_fleet_evidence(readiness_cli, failure):
    policy_path, reports, invoke = readiness_cli
    options = []
    if failure == 'missing':
        reports.remove(next(report for report in reports if report['host'] == 'kakapo'))
    elif failure == 'none':
        reports.clear()
    elif failure == 'duplicate':
        reports[-1] = reports[0]
    elif failure == 'stale':
        reports[-1]['started'] -= 301
    elif failure == 'wrong-attempt':
        reports[-1]['attempt'] = 'a' * 32
    elif failure == 'policy-drift':
        policy_path.write_bytes(policy_path.read_bytes() + b'\n')
    elif failure == 'offline-receipt':
        reports[-1] = dict(action='verify', set_xxh128='e' * 32, receipt_xxh128='f' * 32)
    elif failure.startswith('--'):
        options.append(failure)
    else:
        reports[-1][failure] = True
    result = invoke(*options)
    assert result.returncode == 2
    assert not result.stdout
    assert 'error:' in result.stderr


def test_seed_gc_readiness_cannot_narrow_fleet(readiness_cli):
    policy_path, reports, invoke = readiness_cli
    policy = json.loads(policy_path.read_bytes())
    del policy[reports.pop()['host']]
    policy_path.write_text(json.dumps(policy))
    result = invoke(digest=gate.file_sha(policy_path))
    assert result.returncode == 2 and not result.stdout
    assert 'policy does not cover configured fleet' in result.stderr


@pytest.fixture
def seed_inputs(fleet, tmp_path):
    policy, reports = fleet
    policy_path = tmp_path / 'policy.json'
    policy_path.write_text(json.dumps(policy))
    paths = tuple(tmp_path / (report['host'] + '.json') for report in reports)
    for path, report in zip(paths, reports):
        path.write_text(json.dumps(report))
    return policy_path, gate.file_sha(policy_path), ATTEMPT, paths


def test_grouped_submission_verifies_each_attempt(seed_inputs, monkeypatch):
    from scripts.lib.placement_seed import check_seed_gc, dispatch_grouped_seed

    calls = []
    def submit():
        calls.append('submit')
        return 'job-id'

    # A successful preview can expire while the runner waits for admission.
    assert check_seed_gc(*seed_inputs)['gc_ready']
    monkeypatch.setattr(gate.time, 'time', lambda: 1300)
    assert dispatch_grouped_seed(*seed_inputs, submit=submit) == 'job-id'
    monkeypatch.setattr(gate.time, 'time', lambda: 1301)
    with pytest.raises(ValueError, match='stale'):
        dispatch_grouped_seed(*seed_inputs, submit=submit)
    assert calls == ['submit']


@pytest.mark.parametrize('change', [
    'policy', 'missing', 'feature', 'checkout', 'schedule', 'recorded', 'offline', 'preview', 'duplicate-key',
    'missing-manifest', 'wrong-manifest',
])
def test_grouped_submission_reopens_evidence_before_side_effects(seed_inputs, change):
    from scripts.lib.placement_seed import check_seed_gc, dispatch_grouped_seed

    preview = check_seed_gc(*seed_inputs)
    policy_path, _, _, paths = seed_inputs
    path = paths[-1]
    report = gate.load(path.read_bytes())
    if change == 'policy':
        policy_path.write_bytes(policy_path.read_bytes() + b'\n')
    elif change == 'missing':
        path.unlink()
    elif change == 'duplicate-key':
        path.write_text('{"host":"raptor","host":"raptor"}')
    else:
        if change == 'feature':
            report['compat']['features'].clear()
        elif change == 'checkout':
            report['checkouts'].clear()
        elif change in ('missing-manifest', 'wrong-manifest'):
            files = next(iter(report['checkouts'].values()))
            del files[gate.PARITY_MANIFEST]
            if change == 'wrong-manifest':
                files[gate.PARITY_MANIFEST] = '0' * 64
        elif change == 'schedule':
            report['schedules_sha256'] = '0' * 64
        elif change == 'preview':
            report = preview
        else:
            report[change] = True
        path.write_text(json.dumps(report))
    with pytest.raises((OSError, KeyError, ValueError)):
        dispatch_grouped_seed(*seed_inputs, submit=lambda: pytest.fail('unexpected grouped submission'))


def test_failed_submission_never_retries_without_rechecking(seed_inputs):
    from scripts.lib.placement_seed import dispatch_grouped_seed

    def fail():
        seed_inputs[-1][0].unlink()
        raise RuntimeError('submission failed')

    with pytest.raises(RuntimeError, match='submission failed'):
        dispatch_grouped_seed(*seed_inputs, submit=fail)
    with pytest.raises(FileNotFoundError):
        dispatch_grouped_seed(*seed_inputs, submit=lambda: pytest.fail('unexpected retry'))


@pytest.mark.parametrize('failure', ['partial-policy', 'unexpected-host', 'invalid-attempt'])
def test_producer_validates_fleet_before_probing(fleet, monkeypatch, failure):
    policy, reports = fleet
    attempt = ATTEMPT
    monkeypatch.setattr(gate.shutil, 'which', lambda _: pytest.fail('unexpected installed binary lookup'))
    if failure == 'partial-policy':
        del policy[reports[0]['host']]
    elif failure == 'unexpected-host':
        monkeypatch.setattr(gate.socket, 'gethostname', lambda: 'unconfigured')
    else:
        attempt = 'not-an-attempt'
    with pytest.raises(ValueError, match='configured fleet|collector host|invalid attempt'):
        gate.collect(policy, attempt)


@pytest.mark.parametrize('missing', ['crontab', '--system', '--user', '/opt/maintenance'])
def test_producer_rejects_partial_inventory_even_if_digest_matches(fleet, monkeypatch, missing):
    policy, reports = fleet
    sources = {'crontab': '', '--system': '', '--user': '', '/opt/maintenance': '#!/bin/sh\ntrue'}
    del sources[missing]
    policy[reports[-1]['host']].update(extra_sources=['/opt/maintenance'], schedules_sha256=gate.fingerprint(sources))
    monkeypatch.setattr(gate, 'schedules', lambda *args: sources)
    with pytest.raises(ValueError, match='missing scheduler sources'):
        gate.collect(policy, ATTEMPT)


@pytest.mark.parametrize('finish', [999, 1301])
def test_producer_refuses_expired_observation(fleet, monkeypatch, finish):
    clock = iter([1000, finish])
    # Only the gate sees this clock: other threads read the process's own and would take its values.
    monkeypatch.setattr(gate, 'time', SimpleNamespace(time=lambda: next(clock)))
    with pytest.raises(ValueError, match='stale collection'):
        gate.collect(fleet[0], ATTEMPT)


def test_collect_cli_to_dispatch(fleet, tmp_path, monkeypatch, capsys):
    from scripts.lib.placement_seed import dispatch_grouped_seed

    policy, _ = fleet
    source = tmp_path / 'policy.json'
    source.write_text(json.dumps(policy))
    paths = []
    for host in sorted(policy):
        monkeypatch.setattr(gate.socket, 'gethostname', lambda: host)
        monkeypatch.setattr(sys, 'argv', ['preflight', 'collect', str(source), ATTEMPT])
        gate.main()
        path = tmp_path / f'{host}.json'
        path.write_text(capsys.readouterr().out)
        paths.append(path)
    calls = []
    inputs = source, gate.file_sha(source), ATTEMPT, paths
    dispatch_grouped_seed(*inputs, submit=lambda: calls.append('complete'))
    paths[-1].write_bytes(paths[0].read_bytes())
    with pytest.raises(ValueError, match='duplicate'):
        dispatch_grouped_seed(*inputs, submit=lambda: calls.append('duplicate'))
    paths[-1].unlink()
    with pytest.raises(FileNotFoundError):
        dispatch_grouped_seed(*inputs, submit=lambda: calls.append('missing'))
    assert calls == ['complete']


@pytest.mark.parametrize('change', ['other-rule', 'rename', 'retime', 'reattempt', 'producer'])
def test_report_context_cannot_be_transplanted(seed_inputs, monkeypatch, tmp_path, change):
    from scripts.lib.placement_seed import dispatch_grouped_seed

    policy_path, sha, attempt, paths = seed_inputs
    report = gate.load(paths[-1].read_bytes())
    if change == 'other-rule':
        # Same local rule and attempt, but collected under a different fleet policy.
        policy = gate.load(policy_path.read_bytes())
        policy[paths[0].stem]['sha256'] = 'f' * 64
        report = gate.collect(policy, attempt)
    elif change == 'rename':
        report = gate.load(paths[0].read_bytes())
        report['host'] = paths[-1].stem
    elif change == 'retime':
        report['started'] -= 1
    elif change == 'reattempt':
        report = gate.collect(gate.load(policy_path.read_bytes()), 'a' * 32)
        report['attempt'] = attempt
    else:
        producer = tmp_path / 'different-collector.py'
        producer.write_bytes(Path(gate.__file__).read_bytes() + b'\n')
        with monkeypatch.context() as patch:
            patch.setattr(gate, '__file__', str(producer))
            patch.setattr(gate, 'required_hosts', lambda: {p.stem for p in paths})
            report = gate.collect(gate.load(policy_path.read_bytes()), attempt)
    paths[-1].write_text(json.dumps(report))
    with pytest.raises(ValueError, match='mismatched observation'):
        dispatch_grouped_seed(policy_path, sha, attempt, paths, submit=lambda: pytest.fail('unexpected submission'))


@pytest.fixture
def fleet_runner(seed_inputs, monkeypatch):
    """Exercise local and SSH collection without consulting any installed scheduler."""
    import runpy
    import shlex
    import subprocess

    cli = runpy.run_path(str(ROOT / 'scripts/build/placement-seed-readiness.py'))
    policy, _, attempt, paths = seed_inputs
    reports = {path.stem: path.read_bytes() for path in paths}
    monkeypatch.setattr(gate.socket, 'gethostname', lambda: 'raptor.local')
    calls = []

    def runner(argv, *, input, capture_output, timeout):
        assert capture_output and timeout < gate.MAX_AGE
        assert input == policy.read_bytes()
        if argv[0] == 'ssh':
            assert '-oStrictHostKeyChecking=yes' in argv and '-oBatchMode=yes' in argv
            host = argv[-2]
            assert host != 'raptor'
            command = shlex.split(argv[-1].split('&& exec ', 1)[1])
        else:
            host = 'raptor'
            command = argv
        assert command[:4] == ['python3', '-IB', '-c', cli['PROBE']]
        checkout = Path(gate.load(input)[host]['checkouts'][0])
        assert command[4:] == [str(checkout / 'scripts/lib/placement_groups/preflight.py'),
                               gate.file_sha(Path(gate.__file__)), attempt]
        calls.append(host)
        return subprocess.CompletedProcess(argv, 0, reports[host], b'')

    monkeypatch.setattr(subprocess, 'run', runner)
    return cli, reports, calls


def test_collect_fleet_then_dispatch(seed_inputs, fleet_runner, tmp_path, monkeypatch, capsys):
    from scripts.lib.placement_seed import dispatch_grouped_seed

    cli, reports, calls = fleet_runner
    policy, sha, attempt, _ = seed_inputs
    out = tmp_path / 'observations'
    monkeypatch.setattr(sys, 'argv', ['readiness', '--policy', str(policy), '--policy-sha256', sha,
                                     '--attempt', attempt, '--collect', str(out)])
    cli['main']()
    result = gate.load(capsys.readouterr().out)
    assert result['gc_ready'] and result['hosts'] == sorted(calls) == sorted(reports)
    assert out.stat().st_mode & 0o777 == 0o700
    paths = sorted(out.glob('*.json'))
    assert {path.stem: gate.load(path.read_bytes()) for path in paths} == {
        host: gate.load(data) for host, data in reports.items()}
    assert dispatch_grouped_seed(policy, sha, attempt, paths, submit=lambda: 'submitted') == 'submitted'
    with pytest.raises(FileExistsError):
        cli['collect_fleet'](policy, sha, attempt, out)
    assert sorted(calls) == sorted(reports)


@pytest.mark.parametrize('failure', ['policy', 'host', 'collector', 'stale', 'recorded', 'invalid'])
def test_fleet_collection_rejects_partial_or_mixed_evidence(seed_inputs, fleet_runner, tmp_path, failure):
    cli, reports, calls = fleet_runner
    policy, sha, attempt, _ = seed_inputs
    out = tmp_path / 'observations'
    report = gate.load(reports['moa'])
    if failure == 'policy':
        sha = 'e' * 64
    elif failure == 'host':
        report['host'] = 'maxq'
    elif failure == 'collector':
        report['context'] = '0' * 64
    elif failure == 'stale':
        report['started'] -= gate.MAX_AGE + 1
    elif failure == 'recorded':
        report['recorded'] = True
    reports['moa'] = b'invalid' if failure == 'invalid' else json.dumps(report).encode()
    with pytest.raises(ValueError, match='policy differs|moa'):
        cli['collect_fleet'](policy, sha, attempt, out)
    assert not list(out.glob('*.json'))
    if failure == 'policy':
        assert not calls


def test_deployed_collector_must_match_before_execution(tmp_path):
    import runpy
    import subprocess

    cli = runpy.run_path(str(ROOT / 'scripts/build/placement-seed-readiness.py'))
    path = tmp_path / 'preflight.py'
    path.write_text('raise AssertionError("unexpected collector execution")')
    argv = [sys.executable, '-IB', '-c', cli['PROBE'], path, gate.file_sha(Path(gate.__file__)), ATTEMPT]
    result = subprocess.run(argv, input=b'{}', capture_output=True, timeout=10)
    assert result.returncode != 0 and b'deployed preflight differs' in result.stderr
    assert not result.stdout
    # The actual installed entry point must accept piped input over SSH.
    # An empty policy stops it before any scheduler or binary probes.
    argv[4] = Path(gate.__file__)
    result = subprocess.run(argv, input=b'{}', capture_output=True, timeout=10)
    assert result.returncode != 0 and b'policy does not cover configured fleet' in result.stderr
    assert not result.stdout


def test_gc_agent_rolling_upgrade(fleet, monkeypatch):
    policy, reports = fleet
    host = reports[0]['host']
    old = next(iter(reports[0]['checkouts'].values()))
    # Cross-pairs mixing #1777 PR 2 files with pre-#1777-PR2 CLI/multihost/agent are rejected.
    for overrides in (
        {gate.GC_CLI: gate.PRE_1777_PR2_GC_CLI_SHA},
        {gate.GC_MULTIHOST: gate.PRE_1777_PR2_GC_MULTIHOST_SHA},
        {gate.GC_MULTIHOST: gate.PRE_1786_GC_MULTIHOST_SHA},
        {gate.GC_AGENT: gate.PRE_1777_PR2_GC_AGENT_SHA},
        {gate.GC_MULTIHOST: gate.PRE_1777_GC_MULTIHOST_SHA},
        {gate.GC_AGENT: gate.PRE_1777_GC_AGENT_SHA},
        {gate.GC_AGENT: gate.PRE_1683_GC_AGENT_SHA},
    ):
        saved = dict(old)
        old.update(overrides)
        with pytest.raises(ValueError, match='unprotected GC'):
            gate.verify(policy, ATTEMPT, reports)
        old.clear()
        old.update(saved)
    # Pre-#1777-PR2 deployed baseline (#1777 PR 1 host-scoped scan) stays accepted.
    old.update(gate.PRE_1777_PR2_GC_FILES)
    gate.verify(policy, ATTEMPT, reports)
    # Cross-pairs mixing #1777 PR 1 files with pre-#1777 multihost/agent are rejected.
    for overrides in (
        {gate.GC_MULTIHOST: gate.PRE_1777_GC_MULTIHOST_SHA},
        {gate.GC_AGENT: gate.PRE_1777_GC_AGENT_SHA},
        {gate.GC_AGENT: gate.PRE_1683_GC_AGENT_SHA},
    ):
        saved = dict(old)
        old.update(overrides)
        with pytest.raises(ValueError, match='unprotected GC'):
            gate.verify(policy, ATTEMPT, reports)
        old.clear()
        old.update(saved)
    old[gate.GC_MULTIHOST] = gate.PRE_1786_GC_MULTIHOST_SHA
    gate.verify(policy, ATTEMPT, reports)
    old[gate.GC_AGENT] = gate.PRE_1777_GC_AGENT_SHA
    with pytest.raises(ValueError, match='unprotected GC'):
        gate.verify(policy, ATTEMPT, reports)
    # Pre-#1777 deployed baseline (post-#1683 agent + post-#1681 multihost) stays accepted.
    old.update(gate.PRE_1777_GC_FILES)
    gate.verify(policy, ATTEMPT, reports)
    # Pre-#1683 deployed baseline (post-#1681 multihost + pre-#1683 agent) stays accepted.
    old[gate.GC_AGENT] = gate.PRE_1683_GC_AGENT_SHA
    gate.verify(policy, ATTEMPT, reports)
    # Pre-#1681 deployed baseline (pre-#1681 multihost + pre-#1683 agent) stays accepted.
    old[gate.GC_MULTIHOST] = gate.PRE_1681_GC_MULTIHOST_SHA
    gate.verify(policy, ATTEMPT, reports)
    # Cross-pairs mixing pre-#1681 multihost with post-#1683 or post-#1777 agent are rejected.
    for agent_sha in (
        gate.PRE_1777_GC_AGENT_SHA,
        gate.PRE_1777_PR2_GC_AGENT_SHA,
        gate.GC_FILES[gate.GC_AGENT],
    ):
        old[gate.GC_AGENT] = agent_sha
        with pytest.raises(ValueError, match='unprotected GC'):
            gate.verify(policy, ATTEMPT, reports)
    # Pre-#1642 deployed baseline (pre-#1681 multihost + pre-#1642 agent) stays accepted.
    old[gate.GC_AGENT] = gate.PRE_1642_GC_AGENT_SHA
    gate.verify(policy, ATTEMPT, reports)
    # Cross-pair mixing post-#1681 multihost with pre-#1642 agent is rejected.
    old[gate.GC_MULTIHOST] = gate.PRE_1777_GC_MULTIHOST_SHA
    with pytest.raises(ValueError, match='unprotected GC'):
        gate.verify(policy, ATTEMPT, reports)
    old.update(gate.PRE_1777_GC_FILES)
    # Cross-pairs mixing post-#1478 files with pre-#1478 agents/collectors are rejected.
    for overrides in (
        {gate.GC_PRUNE: gate.PRE_1478_PRUNE_SHA},
        {gate.GC_MULTIHOST: gate.PRE_1478_GC_MULTIHOST_SHA},
        {gate.GC_AGENT: gate.PRE_1478_GC_AGENT_SHA},
        {gate.PARITY_MANIFEST: gate.PRE_1478_PARITY_MANIFEST_SHA},
        {gate.GC_CLI: gate.PRE_1491_GC_CLI_SHA},
        {gate.GC_AGENT: gate.PRE_1491_GC_AGENT_SHA},
    ):
        saved = dict(old)
        old.update(overrides)
        with pytest.raises(ValueError, match='unprotected GC'):
            gate.verify(policy, ATTEMPT, reports)
        old.clear()
        old.update(saved)
    # Only old collector bundles can omit the SparkNest module.
    old.pop(gate.GC_NEST_KACHE)
    with pytest.raises(ValueError, match='unprotected GC'):
        gate.verify(policy, ATTEMPT, reports)
    old.update(gate.PRE_1560_GC_FILES)
    gate.verify(policy, ATTEMPT, reports)
    # Deployed pre-#1478 (post-#1491) baseline keeps all pre-#1478 SHAs together.
    old.update(gate.PRE_1478_GC_FILES)
    gate.verify(policy, ATTEMPT, reports)
    # Cross-pairs mixing #1491 CLI/multihost/agent with pre-#1491 files are rejected.
    for overrides in (
        {gate.GC_CLI: gate.PRE_1491_GC_CLI_SHA},
        {gate.GC_MULTIHOST: gate.PRE_1491_GC_MULTIHOST_SHA},
        {gate.GC_AGENT: gate.PRE_1491_GC_AGENT_SHA},
        {gate.GC_CLI: gate.PRE_1491_GC_CLI_SHA, gate.GC_MULTIHOST: gate.PRE_1491_GC_MULTIHOST_SHA},
        {gate.GC_MULTIHOST: gate.PRE_1491_GC_MULTIHOST_SHA, gate.GC_AGENT: gate.PRE_1491_GC_AGENT_SHA},
    ):
        saved = dict(old)
        old.update(overrides)
        with pytest.raises(ValueError, match='unprotected GC'):
            gate.verify(policy, ATTEMPT, reports)
        old.clear()
        old.update(saved)
    # Deployed pre-#1491 (#1285) baseline keeps all pre-#1491 SHAs together.
    old.update(gate.PRE_1491_GC_FILES)
    gate.verify(policy, ATTEMPT, reports)
    # Cross-pairs mixing the #1285 multihost collector with pre-1285 agents are rejected.
    for agent in (gate.POST_1182_GC_AGENT_SHA, gate.PREVIOUS_GC_AGENT_SHA, gate.PRE_1138_GC_AGENT_SHA):
        old[gate.GC_AGENT] = agent
        with pytest.raises(ValueError, match='unprotected GC'):
            gate.verify(policy, ATTEMPT, reports)
    # Deployed pre-#1285 baselines keep PRE_1491_GC_CLI_SHA + PRE_1285_GC_MULTIHOST_SHA paired with their agents.
    old[gate.GC_MULTIHOST] = gate.PRE_1285_GC_MULTIHOST_SHA
    for agent in (gate.PRE_1491_GC_AGENT_SHA, gate.POST_1182_GC_AGENT_SHA, gate.PREVIOUS_GC_AGENT_SHA):
        old[gate.GC_AGENT] = agent
        gate.verify(policy, ATTEMPT, reports)
    old[gate.GC_AGENT] = gate.PRE_1138_GC_AGENT_SHA
    with pytest.raises(ValueError, match='unprotected GC'):
        gate.verify(policy, ATTEMPT, reports)
    old[gate.GC_MULTIHOST] = gate.PRE_1138_GC_MULTIHOST_SHA
    for agent in (gate.GC_FILES[gate.GC_AGENT], gate.PRE_1478_GC_AGENT_SHA, gate.PRE_1491_GC_AGENT_SHA, gate.POST_1182_GC_AGENT_SHA, gate.PREVIOUS_GC_AGENT_SHA):
        old[gate.GC_AGENT] = agent
        with pytest.raises(ValueError, match='unprotected GC'):
            gate.verify(policy, ATTEMPT, reports)
    old[gate.GC_AGENT] = gate.PRE_1138_GC_AGENT_SHA
    old[gate.GC_MULTIHOST] = gate.PRE_1491_GC_MULTIHOST_SHA
    with pytest.raises(ValueError, match='unprotected GC'):
        gate.verify(policy, ATTEMPT, reports)
    old[gate.GC_MULTIHOST] = gate.PRE_1138_GC_MULTIHOST_SHA
    gate.verify(policy, ATTEMPT, reports)
    file_sha = gate.file_sha
    pre_1138 = {**gate.PRE_1491_GC_FILES, gate.GC_AGENT: gate.PRE_1138_GC_AGENT_SHA,
                gate.GC_MULTIHOST: gate.PRE_1138_GC_MULTIHOST_SHA}
    (Path(next(iter(reports[0]['checkouts']))) / gate.GC_NEST_KACHE).unlink()
    with monkeypatch.context() as patch:
        patch.setattr(gate, 'socket', SimpleNamespace(gethostname=lambda: host))
        patch.setattr(gate, 'file_sha', lambda p: next(
            (sha for rel, sha in pre_1138.items() if str(p).endswith(rel)), file_sha(p)))
        assert gate.collect(policy, ATTEMPT)['checkouts'] == reports[0]['checkouts']
    old[gate.GC_AGENT] = '0' * 64
    with pytest.raises(ValueError, match='unprotected GC'):
        gate.verify(policy, ATTEMPT, reports)
