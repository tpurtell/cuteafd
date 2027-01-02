"""Read-only #686 gate before grouped placement seeding, Python 3.11+.

Run on each host under the GC account, then verify centrally, immediately
before seeding. Use a fresh random 32-hex attempt ID shared across hosts.
Run this same file with the same full policy and peerswarm.toml fleet on
every host. A policy edit requires collecting a new complete report set.

    python3 preflight.py collect POLICY ATTEMPT > HOST.json
    python3 preflight.py verify POLICY ATTEMPT HOST.json ...

POLICY is a separately reviewed JSON object keyed by peerswarm.toml host.
Each value has binary (absolute installed path), sha256 (approved release),
checkouts (absolute roots of all GC-capable scheduled/legacy checkouts),
extra_sources (absolute shell wrappers and other accounts' crontabs in
/var/spool/cron or /var/spool/cron/crontabs), non_gc_sha256 (empty object
unless explicitly reviewed unrelated jobs require exceptions),
non_gc_targets (absolute path to reviewed SHA256, or "absent" only for
explicitly optional sourced files with no directory entry), and
schedules_sha256 (digest of the reviewed scheduler inventory). Collect reports
the inventory digest before approval. Pin each exception by its exact source
key (e.g. /etc/crontab or --system/apt-daily.timer/apt-daily.service) and
SHA256 of its UTF-8 content. For a symlink use an object with link
(exact readlink string), resolved (absolute path), and sha256 (file bytes).
Pin referenced executables outside root-controlled PACKAGE_DIRS by their own
UTF-8 script bytes. Review indirect dispatch, relative commands and generated
paths manually before pinning.
The textual guard cannot prove what an opaque job runs. Audit additional
accounts and nonstandard schedulers explicitly when preparing policy. The
collector covers system and user systemd timers, system cron and this user's
crontab. GC commands and shell wrappers must use absolute paths. List every
wrapper in extra_sources. Only static commands are supported. Dynamic shell
syntax, opaque launchers and unsupported schedules block collection. Transfer
reports over trusted channels. The verifier accepts unsigned observations for five minutes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import socket
import stat
import subprocess
import sys
import time
import tomllib

REPORT_SCHEMA = 7
MAX_AGE = 300
FEATURE = 'gc_placement_freeze_v1'
PACKAGE_DIRS = tuple(map(Path, ('/usr/bin', '/usr/sbin', '/usr/lib', '/usr/libexec',
                                '/bin', '/sbin', '/lib')))
# Freeze and parity archive collectors (#670). Compare deployed bytes, including
# uncommitted changes, even on hosts without a Git checkout.
GC_CLI = 'scripts/dev/cache-gc'
GC_PRUNE = 'scripts/dev/prune-placement-inputs'
GC_AGENT = 'scripts/lib/cache_gc_host_agent.py'
GC_MULTIHOST = 'scripts/lib/cache_gc_multihost.py'
GC_NEST_KACHE = 'scripts/lib/cache_gc_nest_kache.py'
# Retire each exact baseline once all deployed checkouts have rolled.
# #1777 PR 2 added explicit owner-approved opt-in --class logit-dumps across CLI, multihost, and agent.
# #1777 scoped active_script_scan_incomplete and improved shell path resolution in multihost and agent.
# #1683 skipped persistent exited/dead Docker ghost records in cache_gc_host_agent.py.
# #1681 promoted kakapo and cassowary into the 8-Spark serving pool in cache_gc_multihost.py.
# #1642 allowlisted setgid ssh-agent tmux wrappers in cache_gc_host_agent.py.
# #1478 retired EXLR8/PMUL from prune-placement-inputs, multihost, agent, and the parity manifest.
# #1491 changed the CLI, multihost collector, and agent.
# #1285 changed only the multihost collector. #1182 changed only the agent.
# #1138 changed both.
PRE_1777_PR2_GC_CLI_SHA = '88f6da1f2eac757260cde4a94f0d619e58d0d5a281de525bc8a1800fbb483b74'
PRE_1777_PR2_GC_MULTIHOST_SHA = 'ab8c46808e7840a58689ee51827cac92d944ea841df6f59406cb4afe29d7a64e'
PRE_1777_PR2_GC_AGENT_SHA = 'b97571956c082d57a819ffcdd8369f84c7f2f165c5837947d55d5703f70c7d05'
PRE_1786_GC_MULTIHOST_SHA = '148c9abad568f9a17cb7d9f21c705dff02bf7406340e3af985b08b8186556546'
PRE_1777_GC_MULTIHOST_SHA = 'ee61dfcf42921035c25abaf0eaebf9af58d85c51ee0b727af88b6cce67f5e42c'
PRE_1777_GC_AGENT_SHA = '8e3f9ec6147c1752fb695dea84213b7d011d066573ba00c47d8c58b156181cf5'
PRE_1683_GC_AGENT_SHA = '2bcca062436f54d6b74aea6e120d95f970a511dd073b2c76571f160a8caf7bca'
PRE_1681_GC_MULTIHOST_SHA = '0372bf85ab811f870f578ffcf31050ac39c47a2e65eadb1a2e140cda2a66bbfa'
PRE_1642_GC_AGENT_SHA = '2b68d14e24bccace2e90c61a4f0c5db62a791bd4eae8a394330d45fcb8125bf0'
PRE_1478_PRUNE_SHA = '36ada459272220996d7a32c52d6ede10bf7b8e257bfa78ec2b8c259c20107442'
PRE_1478_GC_MULTIHOST_SHA = '7e5d889839c0832b894743300b197bcdbdf5a8ed93942d18b7877c9423bb5ca6'
PRE_1478_GC_AGENT_SHA = 'eef708381b4f070e9b47183da29ab6bcd3693e5b924c46c11c2c87a2c299a021'
PRE_1478_PARITY_MANIFEST_SHA = '7ec6d3d436622c88c86f2f7a2ebfdc76e0a46ae24db927f3bdfe9e85493647a3'
PRE_1491_GC_CLI_SHA = 'e70b4fb28024278e00eeb2ebba2b3a1bc99afe1b4fdcc96e170765ecf09cbd26'
PRE_1491_GC_MULTIHOST_SHA = 'c239bac9da68738107d71f2bd9d3d34cddadd6f3d012fd968ba3cc33da0b22ee'
PRE_1491_GC_AGENT_SHA = 'b94351cee105a7bb63a79cd7bca6570c82c0f14f5db6d9fd1d27d660aacfb5ea'
PRE_1285_GC_MULTIHOST_SHA = '08024e65bd0986df9f97fa81a3740bf29075a529be84922209b074e1cbad8b5d'
POST_1182_GC_AGENT_SHA = 'b44234febc933e32138b061b5d7d89e8d2d30b3478f29ec74e3997a3f928a8b2'
PREVIOUS_GC_AGENT_SHA = 'd8d1a29188a3a555c50109e7ef5406d2caa591e3945fec88eb2865d2ced75c68'
PRE_1138_GC_MULTIHOST_SHA = 'e5832474ce50b3255702eeccbf8b39422c226799b3a1335d8c01425c7f1669f3'
PRE_1138_GC_AGENT_SHA = '46d8d864ee8bd8fcf32a45616aa62477457d513a99a3eb377f9637a92f909a12'
GC_SCRIPTS = {
    GC_CLI: 'bb10f0848386e9b40342b7ea9981451ce09e092d8ad8586fc2ac00bae9e4e382',
    GC_NEST_KACHE: 'b7215698841e62cd1985294c5138cc6b20b22d479c4e00bcb2b73860348b75af',
    GC_PRUNE: '98703640fdb3686f8ca701e0d3ab7cddb2f4f2853ef9ab9bae39b2bb10be0de0',
    GC_MULTIHOST: '6dcbb0b1ce13c837ac46a7301816ea0f8d80df79389cc038be20ef84101d4053',
    GC_AGENT: 'd7f37c7f48b8bfb69fc446f851fc11ded1d3a8cc999d1404ba3c4ccb116e1bf1',
}

# Roll this pin with the archive pair. The manifest is data, never a launcher.
PARITY_MANIFEST = 'scripts/build/placement-parity-archives.json'
GC_FILES = {**GC_SCRIPTS, PARITY_MANIFEST: '38e00b6f3197bd59c43cc375a422abbe4a2df39bc833eba657a79e8d5f50ea6c'}
PRE_1777_PR2_GC_FILES = {
    **GC_FILES,
    GC_CLI: PRE_1777_PR2_GC_CLI_SHA,
    GC_MULTIHOST: PRE_1777_PR2_GC_MULTIHOST_SHA,
    GC_AGENT: PRE_1777_PR2_GC_AGENT_SHA,
}
PRE_1777_GC_FILES = {
    **PRE_1777_PR2_GC_FILES,
    GC_MULTIHOST: PRE_1777_GC_MULTIHOST_SHA,
    GC_AGENT: PRE_1777_GC_AGENT_SHA,
}
PRE_1560_GC_FILES = {
    **{name: sha for name, sha in PRE_1777_GC_FILES.items() if name != GC_NEST_KACHE},
    GC_CLI: 'fbe388b0778e60299a1380346c925c86f6a1a58e531700fef5ea65713cafbe82',
    GC_MULTIHOST: PRE_1681_GC_MULTIHOST_SHA,
    GC_AGENT: PRE_1642_GC_AGENT_SHA,
}
PRE_1478_GC_FILES = {
    **PRE_1560_GC_FILES,
    GC_PRUNE: PRE_1478_PRUNE_SHA,
    GC_MULTIHOST: PRE_1478_GC_MULTIHOST_SHA,
    GC_AGENT: PRE_1478_GC_AGENT_SHA,
    PARITY_MANIFEST: PRE_1478_PARITY_MANIFEST_SHA,
}
PRE_1491_GC_FILES = {
    **PRE_1478_GC_FILES,
    GC_CLI: PRE_1491_GC_CLI_SHA,
    GC_MULTIHOST: PRE_1491_GC_MULTIHOST_SHA,
    GC_AGENT: PRE_1491_GC_AGENT_SHA,
}


def protected_gc(files):
    return files in (
        GC_FILES,
        PRE_1777_PR2_GC_FILES,
        {**PRE_1777_PR2_GC_FILES, GC_MULTIHOST: PRE_1786_GC_MULTIHOST_SHA},
        PRE_1777_GC_FILES,
        {**PRE_1777_GC_FILES, GC_AGENT: PRE_1683_GC_AGENT_SHA},
        {**PRE_1777_GC_FILES, GC_MULTIHOST: PRE_1681_GC_MULTIHOST_SHA, GC_AGENT: PRE_1683_GC_AGENT_SHA},
        {**PRE_1777_GC_FILES, GC_MULTIHOST: PRE_1681_GC_MULTIHOST_SHA, GC_AGENT: PRE_1642_GC_AGENT_SHA},
        {
            **PRE_1777_GC_FILES,
            GC_NEST_KACHE: '4d26f53bd6ed9c37f129e387326ab8f98b6087428836bf4307ae3ab528da8354',
            GC_MULTIHOST: PRE_1681_GC_MULTIHOST_SHA,
            GC_AGENT: PRE_1642_GC_AGENT_SHA,
        },
        PRE_1560_GC_FILES,
        PRE_1478_GC_FILES,
        PRE_1491_GC_FILES,
        {**PRE_1491_GC_FILES, GC_MULTIHOST: PRE_1285_GC_MULTIHOST_SHA},
        {**PRE_1491_GC_FILES, GC_MULTIHOST: PRE_1285_GC_MULTIHOST_SHA, GC_AGENT: POST_1182_GC_AGENT_SHA},
        {**PRE_1491_GC_FILES, GC_MULTIHOST: PRE_1285_GC_MULTIHOST_SHA, GC_AGENT: PREVIOUS_GC_AGENT_SHA},
        {**PRE_1491_GC_FILES, GC_MULTIHOST: PRE_1138_GC_MULTIHOST_SHA, GC_AGENT: PRE_1138_GC_AGENT_SHA},
    )


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), 'duplicate JSON key')
    return result


def load(raw):
    return json.loads(raw, object_pairs_hook=unique)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(obj):
    return digest(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode())


def required_hosts():
    config = tomllib.loads((Path(__file__).resolve().parents[3] / 'peerswarm.toml').read_text())
    names = [config['project']['coordinator_host'], *(h['host'] for h in config['remote_hosts'])]
    require(len(names) == len(set(names)) and len(names) > 1, 'invalid fleet')
    return set(names)


def check_policy(rule):
    require(set(rule) == {'binary', 'sha256', 'checkouts', 'extra_sources',
                          'non_gc_sha256', 'non_gc_targets', 'schedules_sha256'},
            'incomplete host policy')
    require(re.fullmatch('[0-9a-f]{64}', rule['sha256']), 'invalid release SHA')
    for field in ('non_gc_sha256', 'non_gc_targets'):
        pins = rule[field]
        require(type(pins) is dict, 'invalid non-GC pins')
        for origin, pin in pins.items():
            if field == 'non_gc_targets' and pin == 'absent':
                continue
            if field == 'non_gc_sha256' and type(pin) is dict:
                require(set(pin) == {'link', 'resolved', 'sha256'} and type(pin['link']) is str
                        and pin['link'] and type(pin['resolved']) is str
                        and Path(pin['resolved']).is_absolute() and '..' not in Path(pin['resolved']).parts,
                        'invalid non-GC link pin')
                pin = pin['sha256']
            require(origin and type(pin) is str and re.fullmatch('[0-9a-f]{64}', pin), 'invalid non-GC pins')
    for paths in ([rule['binary']], rule['checkouts'], rule['extra_sources'], list(rule['non_gc_targets'])):
        require(type(paths) is list and len(set(paths)) == len(paths), 'invalid path list')
        for path in paths:
            require(Path(path).is_absolute() and '..' not in Path(path).parts, 'invalid path')


def run(*argv):
    result = subprocess.run(argv, capture_output=True, timeout=15, env={**os.environ, 'LC_ALL': 'C'})
    if argv == ('crontab', '-l') and result.returncode == 1 and re.fullmatch(
            rb'no crontab for [^\s]+\s*', result.stderr) and not result.stdout:
        return ''
    require(result.returncode == 0 and not result.stderr, f'failed to inspect {argv[0]}')
    require(b'\0' not in result.stdout, 'unexpected NUL in command output')
    return result.stdout.decode()


def schedules(extra_sources, pins=(), *, etc=Path('/etc')):
    # Hash only. Never emit command lines or scheduler secrets into reports.
    sources = {'crontab': run('crontab', '-l')}
    paths = [Path(p) for p in extra_sources]
    for name in ('crontab', 'anacrontab', 'cron.d', 'cron.hourly', 'cron.daily',
                 'cron.weekly', 'cron.monthly', 'cron.yearly'):
        path = etc / name
        try:
            path.lstat()
        except FileNotFoundError:
            continue
        paths.extend(path.iterdir() if path.is_dir() else [path])
    for path in paths:
        require(path.is_file(), f'unreadable scheduler file {path}')
        resolved = path.resolve(strict=True)
        origin = str(path)
        link = None
        if resolved != path:
            require(origin in pins and type(pins[origin]) is dict
                    and path.is_symlink() and path.parent.resolve() == path.parent,
                    f'indirect scheduler file {path}')
            link = os.readlink(path)
            require(link == pins[origin]['link'] and str(resolved) == pins[origin]['resolved'],
                    f'changed non-GC link {path}')
        body = resolved.read_bytes().decode()
        require('\0' not in body and path.resolve(strict=True) == resolved
                and (link is None or os.readlink(path) == link), f'changed scheduler file {path}')
        sources[origin] = body if link is None else dict(link=link, resolved=str(resolved), body=body)
    for scope in ('--user', '--system'):
        def systemctl(*args):
            return run('systemctl', scope, '--no-pager', '--no-legend', '--plain', *args)
        timers = systemctl('list-units', '--all', '--type=timer')
        sources[scope] = ''
        for line in timers.splitlines():
            timer = line.split()[0]
            require(timer.endswith('.timer'), 'unknown systemd timer')
            triggers = systemctl('show', timer, '--property=Triggers', '--value').split()
            require(triggers, f'unresolved timer {timer}')
            for unit in triggers:
                require(unit.endswith('.service'), f'unresolved trigger {unit}')
                for name in (timer, unit):
                    reload = systemctl('show', name, '--property=NeedDaemonReload', '--value')
                    require(reload.strip() == 'no', f'unresolved systemd changes for {name}')
                    definition = systemctl('cat', name)
                    require(definition.strip(), f'missing definition for {name}')
                    sources[f'{scope}/{timer}/{name}'] = definition
    return sources


def account_crontab(origin):
    return origin == 'crontab' or Path(origin).parent in (
        Path('/var/spool/cron'), Path('/var/spool/cron/crontabs'))


def cron_command(line, path, account):
    count = (1 if line.startswith('@') else 5) + int(not account)
    if not account and path.name == 'anacrontab':
        count = 3
    fields = line.split(None, count)
    require(len(fields) == count + 1, f'unresolved cron job in {path}')
    return fields[-1]


def scheduled_lines(origin, text, *, wrapper=False):
    """Extract actions, preserving which scheduler owns each line."""
    systemd = origin.startswith(('--user/', '--system/'))
    path = Path(origin)
    account = account_crontab(origin)
    cron = account or path.name == 'crontab' or path.parent.name == 'cron.d'
    require(not re.search(r'[\x00-\x08\x0b-\x1f]', text), f'unresolved control character in {origin}')
    if wrapper or text.startswith('#!'):
        require(re.fullmatch(r'#!\s*(?:/usr/bin/env |/(?:usr/)?bin/)(?:ba|da)?sh',
                             text.partition('\n')[0]), f'unresolved interpreter in {origin}')
    for line in text.split('\n'):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        require(not line.endswith('\\'), f'unresolved continuation in {origin}')
        if systemd:
            key, _, value = line.partition('=')
            key = key.strip()
            if key.startswith('Exec') and key != 'ExecSearchPath' and value.strip():
                yield value.strip().lstrip('-+!:')
            elif key in ('RootDirectory', 'RootImage', 'BindPaths', 'BindReadOnlyPaths',
                         'MountImages', 'ExtensionImages', 'EnvironmentFile', 'Environment',
                         'ExecSearchPath', 'PassEnvironment', 'OnSuccess', 'OnFailure',
                         'Wants', 'Requires', 'BindsTo', 'Upholds') and value.strip():
                raise ValueError(f'unresolved service context in {origin}')
            continue
        if not wrapper and (cron or path.name == 'anacrontab'):
            if re.match(r'[A-Za-z_]\w*\s*=', line):
                key, _, value = line.partition('=')
                require(key.strip() in ('MAILTO', 'MAILFROM', 'RANDOM_DELAY', 'START_HOURS_RANGE',
                                        'CRON_TZ', 'HOME', 'LANG') or
                        (key.strip() == 'SHELL' and value.strip() in ('/bin/sh', '/bin/bash')) or
                        (key.strip() == 'PATH' and all(entry in ('/usr/bin', '/bin', '/usr/sbin', '/sbin')
                                                     for entry in value.strip().split(':'))),
                        f'unresolved cron environment in {origin}')
                continue
            line = cron_command(line, path, account)
        yield line


def package_file(path):
    # Check every directory and symlink hop, including merged /usr aliases.
    # Root ownership alone is insufficient when a parent is writable.
    if not any(parent in PACKAGE_DIRS for parent in path.parents):
        return False
    current = Path('/')
    root = current.lstat()
    if root.st_uid != 0 or root.st_mode & 0o022:
        return False
    remaining = list(reversed(path.parts[1:]))
    links = 0
    while remaining:
        part = remaining.pop()
        if part == '..':
            current = current.parent
            continue
        current /= part
        try:
            info = current.lstat()
        except FileNotFoundError:
            return False
        if info.st_uid != 0:
            return False
        if stat.S_ISLNK(info.st_mode):
            links += 1
            require(links <= 40, 'unresolved package link')
            dest = current.readlink()
            current = Path('/') if dest.is_absolute() else current.parent
            remaining.extend(reversed(dest.parts[1:] if dest.is_absolute() else dest.parts))
        elif info.st_mode & 0o022:
            return False
    return current.is_file() and any(parent in PACKAGE_DIRS for parent in current.parents)


def shell_input(lines):
    """Skip only plain cat data, including VAR=$(cat <<EOF ... EOF )."""
    for line in lines:
        if line.lstrip().startswith('#'):
            continue
        if re.search(r'(?<!<)<<(?!<)', line):
            match = re.fullmatch(
                r"""\s*((?:[A-Za-z_]\w*=\$\(\s*)?(?:/(?:usr/)?bin/)?cat)\s*"""
                r"""<<(-?)\s*(['"]?)([\w.-]+)\3\s*""", line)
            require(match, 'unresolved non-GC heredoc')
            for data in lines:
                if (data.lstrip('\t') if match[2] else data) == match[4]:
                    break
                if not match[3]:
                    require('`' not in data and '$(' not in data, 'unresolved non-GC heredoc substitution')
            else:
                raise ValueError('unresolved non-GC heredoc')
            line = match[1]
        yield line


def exempt_commands(origin, text):
    """Separate scheduler actions from metadata and shell input data."""
    path = Path(origin)
    account = account_crontab(origin)
    systemd = origin.startswith(('--user/', '--system/'))
    cron = account or path.name in ('crontab', 'anacrontab') or path.parent.name == 'cron.d'
    if not cron and not systemd and text.startswith('#!'):
        header, _, text = text.partition('\n')
        yield header[2:].strip()
        # Non-shell programs are opaque reviewed bytes. Never interpret
        # e.g. Python or Perl program text as shell commands.
        if not re.search(r'(?:/|\s)(?:ba|da|k|z)?sh(?:\s|$)', header):
            return
    lines = iter(text.replace('\\\n', ' ' if systemd else '').splitlines())
    if not cron and not systemd:
        lines = shell_input(lines)
    for line in lines:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if systemd:
            key, _, value = line.partition('=')
            if re.fullmatch(r'Exec(?:Start(?:Pre|Post)?|Stop(?:Post)?|Reload|Condition)', key.strip()):
                yield value.strip().lstrip('-+!:@')
            continue
        if cron:
            if re.match(r'[A-Za-z_]\w*\s*=', line):
                continue
            line = cron_command(line, path, account)
        elif '$(' in line:
            while not substitutions(line, allow_partial=True):
                continuation = next(lines, None)
                require(continuation is not None, 'unresolved non-GC substitution')
                line += '\n' + continuation
        yield line


def shell_words(line):
    try:
        lexer = shlex.shlex(line, posix=True, punctuation_chars=';&|()<>')
        lexer.whitespace_split = True
        return list(lexer)
    except ValueError:
        raise ValueError('unresolved quoted non-GC command') from None


def substitutions(line, *, allow_partial=False):
    """Isolate $(...) before shlex loses nested quote boundaries."""
    pieces, commands, stack = [], [], []
    start = index = 0
    quote = None
    while index < len(line):
        char = line[index]
        if char == '\\' and quote != "'":
            index += 2
            continue
        if char == quote:
            quote = None
        elif not quote and char in "'\"":
            quote = char
        elif quote != "'" and line.startswith('$(', index):
            if not stack:
                pieces.append(line[start:index])
                start = index + 2
            stack.append(quote)
            quote = None
            index += 1
        elif stack and not quote:
            if char == '(':
                stack.append(None)
            elif char == ')':
                quote = stack.pop()
                if not stack:
                    payload = line[start:index]
                    if payload.startswith('(') and payload.endswith(')'):
                        # Arithmetic expansion is data, except for nested
                        # command substitutions, which still run.
                        require('`' not in payload, 'unresolved arithmetic substitution')
                        _, nested = substitutions(payload[1:-1])
                        commands.extend(nested)
                    else:
                        commands.append(payload)
                    pieces.append('__substitution__')
                    start = index + 1
        index += 1
    if stack and allow_partial:
        return None
    require(not stack, 'unresolved non-GC substitution')
    return ''.join(pieces) + line[start:], commands


def dispatch_paths(line, depth=0, lookups=None):
    """Walk shell command positions and interpreter operands, without evaluation."""
    require(depth < 12, 'unresolved nested non-GC dispatch')
    line, commands = substitutions(line)
    for nested in commands:
        yield from dispatch_paths(nested, depth + 1, lookups)
    words = shell_words(line.replace('\n', ' ; '))
    position = True
    interpreter = None
    split_next = option_value = False
    for index, word in enumerate(words):
        if option_value:
            option_value = False
            continue
        if split_next:
            yield from dispatch_paths(word, depth + 1, lookups)
            split_next = False
            position = False
            interpreter = None
            continue
        if not word:
            continue
        if re.fullmatch(r'[;&|()]+', word):
            position = True
            interpreter = None
            continue
        if '`' in word:
            require(word.count('`') % 2 == 0, 'unresolved non-GC substitution')
            for payload in word.split('`')[1::2]:
                yield from dispatch_paths(payload, depth + 1, lookups)
            continue
        if position and re.match(r'[A-Za-z_]\w*=', word):
            continue
        if interpreter == 'env' and (word.startswith('-S') or word.startswith('--split-string')):
            payload = word[2:] if word.startswith('-S') else word.partition('=')[2]
            if not payload:
                require(index + 1 < len(words), 'unresolved env split string')
                index += 1
                payload = words[index]
            yield from dispatch_paths(payload + ' ' + shlex.join(words[index + 1:]), depth + 1, lookups)
            return
        if interpreter and (word.startswith('-') or (interpreter == 'shell' and word.startswith('+'))):
            if ((interpreter == 'env' and word in ('-u', '--unset', '-C', '--chdir'))
                    or (interpreter == 'shell' and word in ('-o', '+o', '-O', '+O'))
                    or (interpreter == 'python' and word in ('-W', '-X'))):
                option_value = True
            elif interpreter == 'shell' and re.fullmatch(r'-[a-zA-Z]*c[a-zA-Z]*', word):
                split_next = True
            continue
        if (position or interpreter) and lookups:
            variable = re.fullmatch(r'\$(?:\{(\w+)\}|(\w+))', word)
            if variable:
                word = lookups.get(variable[1] or variable[2], word)
        if depth and (position or interpreter):
            require(not re.search(r'[$*?~]', word), 'unresolved nested non-GC command')
        if interpreter == 'source':
            require(word.startswith('/'), 'unresolved non-GC source path')
        if word.startswith('/'):
            path = Path(word)
            require('..' not in path.parts, 'unresolved non-GC path')
            if (position or interpreter or (path.is_file() and path.stat().st_mode & 0o111)):
                yield path, interpreter == 'source'
        if not position and not interpreter:
            continue
        name = Path(word).name
        interpreter = None
        position = False
        if name in ('if', 'then', 'elif', 'else', 'while', 'until', 'do', '!', 'exec', 'command', 'time'):
            position = True
        elif name == 'env':
            interpreter = 'env'
            position = True
        elif name in ('sh', 'bash', 'dash', 'ksh', 'zsh'):
            interpreter = 'shell'
        elif word == '.' or name == 'source':
            interpreter = 'source'
        elif name in ('nice', 'ionice', 'flock', 'timeout', 'nohup', 'setsid'):
            raise ValueError('unresolved non-GC prefix wrapper')
        elif re.fullmatch(r'python[\d.]*', name):
            interpreter = 'python'
        elif name in ('perl', 'ruby', 'node'):
            interpreter = 'script'
    require(not split_next and not option_value, 'unresolved non-GC command payload')


def referenced_targets(origin, text, *, targets=None):
    # Resolve simple shell lookup assignments to root-controlled tools.
    # Never execute the lookup or use the collector's PATH.
    lookups = {}
    for command in exempt_commands(origin, text):
        assignment = re.match(r'([A-Za-z_]\w*)=', command)
        if assignment:
            lookups.pop(assignment[1], None)
            literal = re.fullmatch(r"""(['"]?)(/[\w./-]+)\1""", command[assignment.end():])
            if literal:
                lookups[assignment[1]] = literal[2]
            lookup = re.fullmatch(
                r'"?\$\((?:command -v|which|type -[pP]) ([\w.-]+)(?: 2>/dev/null)?\)"?',
                command[assignment.end():])
            if lookup:
                tool = Path('/usr/bin') / lookup[1]
                if package_file(tool):
                    lookups[assignment[1]] = str(tool)
        for path, sourced in dispatch_paths(command, lookups=lookups):
            if targets and targets.get(str(path)) == 'absent':
                require(sourced, 'absent pin requires a sourced input')
                try:
                    path.lstat()
                except FileNotFoundError:
                    yield path
                    continue
                raise ValueError('optional non-GC input appeared')
            if not package_file(path):
                yield path


def inspect_exempt(sources, pins, targets, protected):
    # A target may itself invoke another non-package script. Process each
    # reviewed file once, including cycle edges, without running any of it.
    pending = []
    for origin, pin in pins.items():
        text = sources[origin]
        if type(pin) is dict:
            require(type(text) is dict and text['link'] == pin['link'] and text['resolved'] == pin['resolved'],
                    f'changed non-GC link {origin}')
            for name in (text['link'], text['resolved']):
                require(not protected.intersection(Path(name).parts)
                        and not any(token in Path(name).name for token in protected),
                        f'GC reference in non-GC link {origin}')
            text, pin = text['body'], pin['sha256']
        require(type(text) is str and digest(text.encode()) == pin, f'changed non-GC source {origin}')
        pending.append((origin, text))
    seen = set()
    while pending:
        origin, text = pending.pop()
        flat = re.sub(r"""['"\\\s]""", '', text)
        require(not any(name in text or name in flat for name in protected) and not re.search(r'\bgc\b', text),
                f'GC reference in non-GC source {origin}')
        for path in referenced_targets(origin, text, targets=targets):
            key = str(path)
            if key in seen:
                continue
            require(key in targets, f'unpinned non-GC executable in {origin}')
            if targets[key] == 'absent':
                seen.add(key)
                continue
            require(path.is_file() and path.resolve(strict=True) == path,
                    f'indirect or missing non-GC executable in {origin}')
            data = path.read_bytes()
            require(b'\0' not in data and digest(data) == targets[key], f'changed non-GC executable in {origin}')
            seen.add(key)
            pending.append((key, data.decode()))
    require(seen == targets.keys(), 'unused non-GC executable pin')


def inspect_commands(sources, rule):
    """Resolve a small static launcher grammar. Never run scheduler code."""
    scripts = {str(Path(root) / name) for root in rule['checkouts'] for name in GC_SCRIPTS}
    wrappers = {name for name in rule.get('extra_sources', ()) if not account_crontab(name)}
    pins = rule.get('non_gc_sha256', {})
    require(pins.keys() <= sources.keys() - wrappers - {'--user', '--system'},
            'missing or ineligible non-GC source')
    protected = {'peerswarm', Path(rule['binary']).name, *(Path(p).name for p in wrappers),
                 *(Path(p).stem for p in GC_FILES)}
    shells = {'sh', 'bash', 'dash'}
    checked = set()

    def inspect(line, origin, chain):
        error = f'unapproved or unresolved GC launcher in {origin}'
        require(len(chain) < 16 and not re.search(r'[\\$`%*?{}<>;&|()~]', line), error)
        try:
            argv = shlex.split(line)
        except ValueError:
            raise ValueError(error) from None
        while argv:
            command = argv.pop(0)
            if command == rule['binary']:
                if argv[:1] == ['--root']:
                    argv = argv[2:]
                require(argv[:1] == ['gc'], error)
                return
            if command in scripts:
                return
            if command in wrappers:
                require(command in sources and command not in chain, error)
                if command in checked:
                    return
                body = sources[command]
                for action in scheduled_lines(command, body, wrapper=True):
                    inspect(action, command, chain + [command])
                checked.add(command)
                return
            name = Path(command).name
            require(command in (name, '/bin/' + name, '/usr/bin/' + name), error)
            if name in ('exec', 'command', 'env'):
                if argv[:1] == ['--']:
                    argv.pop(0)
                if name == 'env':
                    while argv and re.fullmatch(r'[A-Za-z_]\w*=.*', argv[0]):
                        key = argv.pop(0).partition('=')[0]
                        require(key not in ('PATH', 'BASH_ENV', 'ENV', 'SHELLOPTS') and
                                not key.startswith(('LD_', 'PYTHON')), error)
            elif name == 'flock':
                if argv[:1] in (['-n'], ['--nonblock']):
                    argv.pop(0)
                require(argv and argv.pop(0).startswith('/'), error)
            elif name in shells:
                if argv[:1] == ['-c']:
                    require(len(argv) == 2, error)
                    return inspect(argv[1], origin, chain + [name])
                require(argv and argv[0] in wrappers, error)
            elif name == 'python3':
                require(argv and argv[0] in scripts, error)
                return
            elif name in ('true', 'false', 'test', 'echo', 'set'):
                return
            else:
                raise ValueError(error)
        raise ValueError(error)

    inspect_exempt(sources, pins, rule.get('non_gc_targets', {}), protected)
    for origin, text in sources.items():
        if origin in pins:
            continue
        for line in scheduled_lines(origin, text, wrapper=origin in wrappers):
            inspect(line, origin, [origin])


def file_sha(path):
    require(path.is_file(), f'missing file {path}')
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check_binary(compat, host):
    require(type(compat['remote_protocol_version']) is int and compat['remote_protocol_version'] == 1
            and type(compat['features']) is list and FEATURE in compat['features'],
            f'{host}: missing installed GC protection')


def fleet_context(policy, attempt):
    hosts = required_hosts()
    require(type(policy) is dict and set(policy) == hosts, 'policy does not cover configured fleet')
    require(type(attempt) is str and re.fullmatch('[0-9a-f]{32}', attempt), 'invalid attempt')
    for rule in policy.values():
        check_policy(rule)
    # Bind the producer version and *all* host rules. Matching one host's
    # rule alone would allow mixing observations from different audits.
    return fingerprint(dict(collector=file_sha(Path(__file__)), policy=policy, attempt=attempt))


def observation_context(fleet, host, started):
    # Consistency check only. Reports still require trusted transport.
    return fingerprint(dict(fleet=fleet, host=host, started=started))


def collect(policy, attempt):
    fleet = fleet_context(policy, attempt)
    host = socket.gethostname().split('.')[0]
    require(host in policy, f'unexpected collector host {host}')
    rule = policy[host]
    started = int(time.time())
    binary = Path(rule['binary'])
    installed = shutil.which('peerswarm')
    require(installed and Path(installed).samefile(binary), 'installed peerswarm mismatch')
    sha = file_sha(binary)
    require(sha == rule['sha256'], 'unapproved installed peerswarm')
    compat = load(run(str(binary), 'worker-compat', '--json', '--require-feature', FEATURE))
    check_binary(compat, host)
    sources = schedules(rule['extra_sources'], rule['non_gc_sha256'])
    required = {'crontab', '--user', '--system', *rule['extra_sources']}
    require(required <= sources.keys(), f'{host}: missing scheduler sources')
    inspect_commands(sources, rule)
    checkouts = {}
    for root in rule['checkouts']:
        files = {}
        for name in GC_FILES:
            path = Path(root) / name
            if name == GC_NEST_KACHE:
                try:
                    path.lstat()
                except FileNotFoundError:
                    continue  # Only a complete pre-#1560 baseline permits absence.
            require(path.resolve(strict=True) == path, f'indirect GC checkout path {path}')
            files[name] = file_sha(path)
        require(protected_gc(files), f'unprotected GC checkout {root}')
        checkouts[root] = files
    require(file_sha(binary) == sha, 'installed peerswarm changed during inspection')
    require(0 <= int(time.time()) - started <= MAX_AGE, f'{host}: stale collection')
    return dict(schema=REPORT_SCHEMA, non_gc_count=len(rule['non_gc_sha256']), host=host, attempt=attempt,
                started=started, context=observation_context(fleet, host, started),
                sha256=sha, compat=compat, checkouts=checkouts, schedules_sha256=fingerprint(sources))


def verify(policy, attempt, reports):
    fleet = fleet_context(policy, attempt)
    # Reject a stale pin even when every deployed collector agrees with it.
    manifest = Path(__file__).resolve().parents[3] / PARITY_MANIFEST
    require(manifest.resolve(strict=True) == manifest and file_sha(manifest) == GC_FILES[PARITY_MANIFEST],
            'preflight parity pin differs from the replay manifest')
    remaining = set(policy)
    now = int(time.time())
    for report in reports:
        host = report['host']
        require(host in remaining, f'duplicate or unexpected host {host}')
        remaining.remove(host)
        rule = policy[host]
        require(type(report['schema']) is int and report['schema'] == REPORT_SCHEMA
                and type(report['non_gc_count']) is int and report['non_gc_count'] == len(rule['non_gc_sha256'])
                and report['attempt'] == attempt
                and type(report['started']) is int and 0 <= now - report['started'] <= MAX_AGE
                and report['context'] == observation_context(fleet, host, report['started']),
                f'{host}: stale or mismatched observation')
        require(report['sha256'] == rule['sha256'], f'{host}: unapproved installed peerswarm')
        check_binary(report['compat'], host)
        require(isinstance(report['checkouts'], dict) and set(report['checkouts']) == set(rule['checkouts'])
                and all(protected_gc(files) for files in report['checkouts'].values()),
                f'{host}: unprotected GC checkout')
        require(re.fullmatch('[0-9a-f]{64}', rule['schedules_sha256'])
                and report['schedules_sha256'] == rule['schedules_sha256'],
                f'{host}: unreviewed scheduler configuration')
    require(not remaining, f'missing hosts {sorted(remaining)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', choices=['collect', 'verify'])
    parser.add_argument('policy', type=Path)
    parser.add_argument('attempt')
    parser.add_argument('reports', nargs='*', type=Path)
    args = parser.parse_args()
    try:
        policy = load(args.policy.read_bytes())
        if args.mode == 'collect':
            require(not args.reports, 'unexpected reports')
            print(json.dumps(collect(policy, args.attempt), sort_keys=True))
        else:
            verify(policy, args.attempt, [load(path.read_bytes()) for path in args.reports])
            print('Placement GC preflight passed')
    except (ValueError, TypeError, KeyError, IndexError, OSError, subprocess.SubprocessError) as error:
        sys.exit(f'Placement GC preflight blocked: {error}')


if __name__ == '__main__':
    main()
