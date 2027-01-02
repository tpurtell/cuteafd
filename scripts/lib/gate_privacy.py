"""What cpu-gate's children may inherit and what its shared output may say (#122).

Test output is saved, and cpu-gate's stdout, stderr and receipts reach job logs, the
dashboard and a summary service. Two rules follow:

- A child gets only the settings named in SETTINGS, each with a checked value. Names
  are exact: no prefixes, no list of "known secrets". Anything else is removed.
- Shared text is fixed wording, bounded numbers, and names that the gated source
  already contains. Raw child output stays in owner-only files.

No function here puts a setting's value in an error, a log or a process argument.

This is not a sandbox. Test code runs as the same user, so it can still open private
files under HOME (or the password database's home) and read the /proc environment of
the processes above the gate. It limits what tests inherit and what the gate shares.
"""
from __future__ import annotations

import os
from pathlib import Path
import pwd
import re
import shutil
import stat
import subprocess
import uuid

PLAIN_PATH = re.compile(r'(?:/[A-Za-z0-9._+-]+)+/?\Z')
MAX_VALUE = 4096


class BadSetting(Exception):
    """A listed setting is present but unusable. Holds its name only."""


def _plain(value):
    return len(value) <= MAX_VALUE and PLAIN_PATH.match(value) is not None and '..' not in value.split('/')


plain_path = _plain


def _directory(value):
    return _plain(value) and os.path.isdir(value)


def _new_directory(value):
    """A directory, or a name nothing uses yet in an existing parent."""
    path = value.rstrip('/')
    return _plain(value) and (os.path.isdir(path) or
                              (not os.path.lexists(path) and os.path.isdir(os.path.dirname(path))))


def _file(value):
    return _plain(value) and os.path.isfile(value)


def _executable(value, path=None):
    """An executable's path, or a plain command name found on PATH."""
    if re.fullmatch(r'[A-Za-z0-9._+-]{1,64}', value):
        return shutil.which(value, path=path) is not None
    return _file(value) and os.access(value, os.X_OK)


def _program(value):
    """An executable file's plain absolute path. A bare name is refused: the lock client
    does not look on PATH, so it would use another program (review #450)."""
    return _file(value) and os.access(value, os.X_OK)


def toolchain_name(value):
    """A plain rustup toolchain name/channel (no slashes, spaces, or '..')."""
    return len(value) <= 128 and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._+-]*', value) is not None and '..' not in value


def _matches(pattern):
    compiled = re.compile(pattern)
    return lambda value: len(value) <= MAX_VALUE and compiled.fullmatch(value) is not None


# Who may receive a setting.
GATE = 'gate'    # this process only: its path lookup, limits and lock client
LOCK = 'lock'    # this process and the PeerSwarm lock commands
BUILD = 'build'  # Cargo: compiling, and Rust test runs (which can compile)
RUST = 'rust'    # Cargo too: the inputs that installed-checkpoint tests open
RECEIVERS = (GATE, LOCK, BUILD, RUST)
_COUNT = _matches(r'[1-9][0-9]{0,3}')
_LOCKS = _matches(r'[a-z0-9-]+(?:,[a-z0-9-]+)*')
_TICKETS = _matches(r'[0-9]{1,18}(?::[0-9]{1,18})*')
_NUMBER = _matches(r'[0-9]{1,18}')

# name: (receiver, check, why it is needed). Present but invalid stops the gate: dropping
# a mistyped path could test other inputs and pass. An empty value is kept as it is
# (PEERSWARM_BIN alone is refused when empty).
# Script tests get none of these; PATH, HOME, USER and LOGNAME are built by base().
SETTINGS = {
    'PEERSWARM_ROOT': (GATE, _directory, 'cache-root lookup and the lock client'),
    'PEERSWARM_BIN': (GATE, _program, 'the lock client'),
    'PEERSWARM_CACHES': (GATE, _new_directory, 'cache-root lookup'),
    # Never given to a child: a launcher that a Rust test starts with a private HOME would
    # use this cache root instead, and replace folders in it.
    'CUTEAFD_CACHE_ROOT': (GATE, _new_directory, 'cache-root override'),
    # Cargo gets the gate's own resolved, checked build folder (gate()), not this value.
    'CUTEAFD_BUILD_ROOT': (GATE, _new_directory, 'build-root override'),
    'CUTEAFD_TEST_JOBS': (GATE, _COUNT, 'default worker budget'),
    'CUTEAFD_TEST_THREAD_CAP': (GATE, _COUNT, 'per-suite worker cap'),
    'CARGO_HOME': (BUILD, _new_directory, 'Cargo registry and installed tools'),
    'RUSTUP_HOME': (BUILD, _directory, 'Rust toolchain'),
    'RUSTUP_TOOLCHAIN': (BUILD, toolchain_name, 'pinned Rust toolchain selection'),
    'CUTEAFD_BUILD_CACHES': (BUILD, _matches('on|off'), 'the documented global cache switch'),
    'CUTEAFD_KACHE': (BUILD, _executable, 'kache binary, or 1 to find it on PATH'),
    'CUTEAFD_KACHE_CACHE_DIR': (BUILD, _new_directory, 'kache store'),
    # Shape only: compiler-cache.sh warns and goes on when a remote is unavailable.
    'CUTEAFD_KACHE_REMOTE': (BUILD, _plain, 'kache filesystem remote'),
    'CUTEAFD_KACHE_MAX_SIZE': (BUILD, _matches(r'[1-9][0-9]{0,17}(?:KiB|MiB|GiB|TiB)?'), 'kache size cap'),
    'CUTEAFD_KACHE_TIMEOUT_SECONDS': (BUILD, _matches(r'[1-9][0-9]{0,4}'), 'kache invocation limit'),
    'SCCACHE_DIR': (BUILD, _new_directory, 'store of an unmanaged sccache wrapper'),
    'RUSTC_WRAPPER': (BUILD, _executable, 'unmanaged compiler wrapper'),
    'RUSTC_WORKSPACE_WRAPPER': (BUILD, _executable, 'unmanaged compiler wrapper'),
    'CMAKE_C_COMPILER_LAUNCHER': (BUILD, _executable, 'unmanaged compiler launcher'),
    'CMAKE_CXX_COMPILER_LAUNCHER': (BUILD, _executable, 'unmanaged compiler launcher'),
    'CMAKE_CUDA_COMPILER_LAUNCHER': (BUILD, _executable, 'unmanaged compiler launcher'),
    'HF_HOME': (RUST, _directory, 'checkpoint cache the installed tests read'),
    'CUTEAFD_DEPLOYMENT_TEST_HF_HOME': (RUST, _directory, 'checkpoint inventory override'),
    'CUTEAFD_DEPLOYMENT_TEST_PROGRAMS': (RUST, _file, 'placement-inputs override'),
    'CUTEAFD_V4_PLACEMENT_INPUTS': (RUST, _directory, 'live V4 placement-inputs override'),
    # Lease identity. PEERSWARM_REMOTE_FENCE_ID decides whether a worker may borrow its
    # parent's lease, so it and its companions never reach Cargo, tests or helpers.
    'PEERSWARM_STATE_DIR': (LOCK, _new_directory, 'the scheduler database'),
    'PEERSWARM_HOST_ROLE': (LOCK, _matches('[a-z]{1,32}'), 'worker mode'),
    'PEERSWARM_LOCKS_HELD': (LOCK, _LOCKS, 'nested-lock check'),
    'CUTEAFD_HW_LOCKS_HELD': (LOCK, _LOCKS, 'nested-lock check (compat_env_prefix)'),
    'PEERSWARM_REMOTE_FENCE_ID': (LOCK, _matches(r'[0-9]{1,18}:[0-9]{1,18}'), 'worker lease borrowing'),
    'PEERSWARM_REMOTE_HOST': (LOCK, _matches('[A-Za-z0-9.-]{1,253}'), 'worker lease borrowing'),
    'PEERSWARM_REMOTE_CLAIM_DIR': (LOCK, _plain, 'worker lease borrowing'),
    'PEERSWARM_PARENT_ALLOC_SLOTS': (LOCK, _matches(r'\{[a-z0-9":,\[\] -]*\}'), 'worker lease borrowing'),
    'PEERSWARM_PARENT_EXCLUSIVE': (LOCK, _matches('[01]'), 'worker lease borrowing'),
    'PEERSWARM_PARENT_RELEASE_BY_EPOCH': (LOCK, _matches(r'[0-9]{1,12}(?:\.[0-9]{1,6})?'), 'worker lease borrowing'),
    'PEERSWARM_RESOURCE_TICKET': (LOCK, _NUMBER, 'nested-ticket check'),
    'PEERSWARM_GATE_TICKETS': (LOCK, _TICKETS, 'gate ancestry check'),
    'CUTEAFD_HW_GATE_TICKETS': (LOCK, _TICKETS, 'gate ancestry check (compat_env_prefix)'),
    'PEERSWARM_JOB_ID': (LOCK, _NUMBER, 'links a lock ticket to its job'),
}
LOCK_NAMES = tuple(name for name, rule in SETTINGS.items() if rule[0] == LOCK)
PATH_LOOKUP = ('PEERSWARM_ROOT', 'PEERSWARM_CACHES', 'CUTEAFD_CACHE_ROOT', 'CUTEAFD_BUILD_ROOT')

# The only results compiler-cache.sh may hand back (its exported names).
CACHE_OUTPUTS = (
    'CUTEAFD_KACHE_ACTIVE', 'CUTEAFD_KACHE_MODE', 'CUTEAFD_KACHE_WARNING_DIR', 'CUTEAFD_KACHE_SHIM_DIR',
    'KACHE_CONFIG', 'KACHE_HOST_CONFIG', 'KACHE_EVENT_ROOT', 'KACHE_CACHE_DIR', 'KACHE_BUILD_SCRIPT_CACHE',
    'KACHE_OUT_DIR_ALIAS', 'KACHE_VERIFY_RESTORES', 'KACHE_INPUT_PREDICTIONS', 'RUSTC_WRAPPER', 'CC_KNOWN_WRAPPER_CUSTOM',
    'CARGO_INCREMENTAL', 'CC', 'CXX', 'CMAKE_C_COMPILER_LAUNCHER', 'CMAKE_CXX_COMPILER_LAUNCHER')

# Added after the caller's PATH folders when missing: a short PATH can lack /usr/sbin
# (ldconfig), which stops pytest while it collects tests.
SYSTEM_BINS = ('/usr/bin', '/bin', '/usr/sbin', '/sbin')

# Fixed values for every child: no prompt for a login and no per-user Python start-up code.
CHILD_DEFAULTS = {'LANG': 'C.UTF-8', 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONNOUSERSITE': '1',
                  'GIT_TERMINAL_PROMPT': '0'}
# Builds and tests also ignore Git's global and system configuration (credential helpers,
# URL logins) and the saved Hugging Face login. Only the gate's own Git commands and
# `cargo fetch`, which runs no build script, keep HOME's Git configuration.
NO_LOGINS = {'GIT_CONFIG_GLOBAL': os.devnull, 'GIT_CONFIG_NOSYSTEM': '1',
             'HF_HUB_DISABLE_IMPLICIT_TOKEN': '1', 'HF_TOKEN_PATH': os.devnull}


def base(environ):
    """What every child starts from: checked PATH and HOME, the account, fixed values."""
    account = pwd.getpwuid(os.getuid())
    home = environ.get('HOME') or account.pw_dir
    if not _directory(home):
        raise BadSetting('HOME')
    # Missing PATH folders are normal. main() stops when a required tool is not found.
    path = [entry for entry in environ.get('PATH', '').split(os.pathsep) if _directory(entry)]
    path += [entry for entry in SYSTEM_BINS if entry not in path and os.path.isdir(entry)]
    return {'PATH': os.pathsep.join(path), 'HOME': home, 'USER': account.pw_name,
            'LOGNAME': account.pw_name, **CHILD_DEFAULTS}


def select(environ, *receivers):
    """base() plus the listed settings for receivers. Raises BadSetting on a bad value."""
    chosen = base(environ)
    for name, (receiver, check, _) in SETTINGS.items():
        value = environ.get(name)
        if value is None or receiver not in receivers:
            continue
        if name in PATH_LOOKUP and (value == '~' or value.startswith('~/')):
            value = chosen['HOME'] + value[1:]  # as cuteafd_paths and paths.rs do
        # An outer build's managed launcher: the gate sets up its own. Kept without the
        # rest of that build's state, it would look unmanaged and turn kache off.
        if check is _executable and value.endswith('/compiler-cache.sh'):
            continue
        valid = not value or (check(value, chosen['PATH']) if check is _executable else check(value))
        if name == 'PEERSWARM_BIN' and not value:
            valid = False  # empty would quietly run the normal program instead of the one meant
        if name == 'CUTEAFD_KACHE' and value == '1':
            valid = True  # compiler-cache.sh's own meaning: find kache on PATH
        if not valid:
            raise BadSetting(name)
        chosen[name] = value
    return chosen


def folder_identity(path):
    """`device:inode` of the folder at path: a swapped link, folder or mount changes it."""
    info = os.stat(path)
    return f'{info.st_dev}:{info.st_ino}'


# `peerswarm resource exec` adds lease settings, and its lock's CARGO_BUILD_JOBS limit, to
# the command it starts. This wrapper goes after its `--`, so it runs once the lock is
# granted, however long that took. It keeps only the names it is given, and so keeps that
# limit; values never enter argv. `cargo -j N` still overrides the limit. It also checks
# that CUTEAFD_BUILD_ROOT is still the folder whose filesystem the gate checked: the caller
# passes that folder's identity, and this never takes a new one.
BAD_JOB_LIMIT_EXIT = 78
CHANGED_FOLDER_EXIT = 79
_KEEP_ONLY = (
    'import os,re,sys\n'
    'keep=set(sys.argv[1].split(","))\n'
    'env={k:v for k,v in os.environ.items() if k in keep}\n'
    'if not re.fullmatch("[1-9][0-9]{0,3}",env.get("CARGO_BUILD_JOBS","1")):\n'
    ' sys.stderr.write("cpu-gate: invalid CARGO_BUILD_JOBS (value withheld)\\n")\n'
    f' sys.exit({BAD_JOB_LIMIT_EXIT})\n'
    'root=env.get("CUTEAFD_BUILD_ROOT")\n'
    'if root:\n'
    ' try:\n'
    '  s=os.stat(root)\n'
    '  same=os.path.realpath(root)==root and f"{s.st_dev}:{s.st_ino}"==sys.argv[2]\n'
    ' except OSError:\n'
    '  same=False\n'
    ' if not same:\n'
    '  sys.stderr.write("cpu-gate: the build folder changed (path withheld)\\n")\n'
    f'  sys.exit({CHANGED_FOLDER_EXIT})\n'
    'os.execvpe(sys.argv[3],sys.argv[3:],env)\n')


def keep_only(python, env, command, identity=None):
    """command, run with only env's names.

    identity is the folder_identity that passed the gate's filesystem check. With
    env['CUTEAFD_BUILD_ROOT'] set, the command starts only if that folder still has it;
    without an identity it never starts."""
    names = {*env, 'CARGO_BUILD_JOBS'} - set(LOCK_NAMES)
    return [str(python), '-I', '-c', _KEEP_ONLY, ','.join(sorted(names)), identity or '-', *command]


# The only `peerswarm` a script test can find on PATH (a checkout's own build, when it has
# one, still comes first in peerswarm_bin()). Everything but --version needs a private
# PEERSWARM_STATE_DIR: without one, peerswarm would find the live state from its root or
# the current folder. Nothing has set one while pytest collects tests. --container would
# run `docker stop` (or `ssh <host> docker stop`) whatever the state folder is, so only
# `drop` may have it. peerswarm also looks for leftover work on the host without it, when an
# `exec` is stopped, an `exec` or `hold` runs past --max-run, or a `drop` gives up a lock: it
# asks the real cards who uses them and stops that container. So these three need a `docker`
# from PATH that is our own file under PRIVATE, and the same for `ssh` if PATH has one. Lock
# names don't matter: that `gpu:1` means a card is only in the config. peerswarm finds both
# tools through PATH and passes the docker socket as an argument, so a stand-in is enough.
# `hold` and `drop` start no command of the caller, so they get only PATH's private folders:
# a `hold` that outlives the run and its folder then finds no docker at all. `exec` keeps PATH
# for its command. `is_private_executable` guards against test mistakes, not against a hostile test.
PEERSWARM_REFUSED_EXIT = 97
_PEERSWARM_GUARD = """#!{python} -I
import os, shutil, stat, sys

PROGRAM, PRIVATE = {program!r}, {private!r}


def refuse(reason):
    sys.stderr.write(f'peerswarm for tests: refused ({{reason}})\\n')
    sys.exit({code})


def is_private_executable(path):
    real = os.path.realpath(path)
    try:
        info = os.stat(real)
    except OSError:
        return False
    return (real.startswith(PRIVATE + '/') and stat.S_ISREG(info.st_mode)
            and os.access(real, os.X_OK) and info.st_uid == os.getuid())


def check_tools():
    docker = shutil.which('docker')
    if not docker or not is_private_executable(docker):
        refuse(f'{{subcommand[0]}} (unconfined docker)')
    ssh = shutil.which('ssh')
    if ssh and not is_private_executable(ssh):
        refuse(f'{{subcommand[0]}} (unconfined ssh)')


args = sys.argv[1:]
if args == ['--version']:
    os.execv(PROGRAM, [PROGRAM, *args])
options = args[:args.index('--')] if '--' in args else args
at = 0
while options[at:at + 1] in (['--root'], ['--json']):
    at += 2 if options[at] == '--root' else 1
subcommand = options[at + 1:at + 2]
if options[at:at + 1] != ['resource'] or subcommand not in (
    ['exec'], ['hold'], ['status'], ['pick'], ['pool-mode'], ['drop']
):
    refuse('command')
checked = options if subcommand == ['exec'] else args
if any(option.startswith('--container') for option in checked) and subcommand != ['drop']:
    refuse('--container')
if subcommand in (['exec'], ['hold'], ['drop']):
    check_tools()
if subcommand in (['hold'], ['drop']):
    folders = map(os.path.realpath, os.environ.get('PATH', '').split(os.pathsep))
    os.environ['PATH'] = os.pathsep.join(folder for folder in folders if (folder + '/').startswith(PRIVATE + '/'))
    check_tools()  # the shorter PATH can find another docker, or none
state = os.environ.get('PEERSWARM_STATE_DIR', '')
real = os.path.realpath(state)
if not state.startswith('/') or '..' in state.split('/') or not real.startswith(PRIVATE + '/'):
    refuse('no private state folder')
if os.path.lexists(real) and (not os.path.isdir(real) or os.stat(real).st_uid != os.getuid()):
    refuse('unsafe state folder')
os.execv(PROGRAM, [PROGRAM, *args])
"""


def write_peerswarm_guard(folder, program, private, python):
    """A new `peerswarm` in folder that starts program only for private test state under private."""
    path = Path(folder) / 'peerswarm'
    with create_private(path) as output:
        output.write(_PEERSWARM_GUARD.format(python=python, program=str(program), private=os.path.realpath(private),
                                             code=PEERSWARM_REFUSED_EXIT))
    os.chmod(path, 0o700)
    return path


def private_directory(path):
    """Create path as 0700 (parents keep the normal umask), or accept our own from this run."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        info = os.lstat(path)
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077:
            raise PermissionError('private log directory is not private') from None
    return path


def create_private(path):
    """Open a new owner-only file for writing; never reuse or follow an existing one."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
    return os.fdopen(os.open(path, flags, 0o600), 'w', encoding='utf-8', errors='backslashreplace')


def save_private(directory, label, *texts):
    """Save raw helper output in a new owner-only file and return its path."""
    path = private_directory(directory) / f'{label}-{uuid.uuid4().hex[:12]}.log'
    with create_private(path) as output:
        for text in texts:
            if text:
                output.write(text.decode('utf-8', 'backslashreplace') if isinstance(text, bytes) else text)
                output.write('\n')
    return path


class SourceNames:
    """Decides which parts of an ID or name may be shown.

    IDs come from child output, so they can hold any text. A word is shown only when the
    gated source's tracked files contain it, or the ID is in `known` (written in cpu-gate).
    Unsafe parameters become `[case N]`, N being the case's place in collection order
    (`cases`: full ID -> N). Anything else unsafe becomes a numbered `[withheld #N]`, so
    every failure stays listed and distinct. These labels are for reading only: callers
    compare full IDs in memory.
    """
    WORD = re.compile(r'[A-Za-z0-9_]+')
    SHAPE = re.compile(r'[A-Za-z0-9_./:=+,-]{1,400}\Z')
    ROOTS = ('scripts/tests', 'python/tests', 'quantization/tests', 'rust')

    def __init__(self, sources, known=(), env=None, cases=None):
        self.sources = [Path(source) for source in sources]
        self.known = set(known)
        self.env = env
        self.cases = dict(cases or {})
        self.words = None
        self.files = {}
        self.shown = {}
        self.withheld = 0

    def load(self):
        if self.words is not None:
            return
        self.words = set()
        for source in self.sources:
            try:
                listed = subprocess.run(['git', '-C', str(source), 'ls-files', '-z', '--', *self.ROOTS],
                                        env=self.env, capture_output=True, timeout=60)
            except (OSError, subprocess.SubprocessError):
                continue  # nothing verified: names are withheld, failures are not
            if listed.returncode:
                continue
            for name in os.fsdecode(listed.stdout).split('\0'):
                if not name.endswith(('.py', '.rs')):
                    continue
                try:
                    text = (source / name).read_text(encoding='utf-8', errors='replace')
                except OSError:
                    continue
                words = set(self.WORD.findall(text))
                self.files.setdefault(name, set()).update(words)
                self.words |= words | set(self.WORD.findall(name))

    def _in(self, text, words):
        """Whether every word of text is in words. pytest's `case0` index and True/False/None pass."""
        return self.SHAPE.match(text) is not None and all(
            word in words or word in ('True', 'False', 'None') or re.sub(r'[0-9]{1,2}\Z', '', word) in words
            for word in self.WORD.findall(text))

    def safe(self, raw):
        """Whether raw can be shown whole."""
        if raw in self.known:
            return True
        self.load()
        base, bracket, parameters = raw.partition('[')
        if not self._in(base, self.words):
            return False
        # Parameter IDs can be built from run-time text: accept only words of that test's own file.
        return not bracket or (parameters.endswith(']') and
                               self._in(parameters[:-1], self.files.get(base.split('::', 1)[0], set())))

    def identifier(self, raw):
        if raw not in self.shown:
            self.shown[raw] = raw if self.safe(raw) else self._replace(raw)
        return self.shown[raw]

    def _replace(self, raw):
        base, bracket, _ = raw.partition('[')
        if not self._in(base, self.words):
            module = base.split('::', 1)[0]
            base = module + '::' if module in self.files else ''
        elif bracket and raw in self.cases:
            return f'{base}[case {self.cases[raw]}]'
        self.withheld += 1
        return f'{base}[withheld #{self.withheld}]'

    def scratch(self, name):
        """A scratch entry's name, or `other`. pytest cuts a test's directory name to 30 characters."""
        self.load()
        prefix, _, rest = name.rpartition(':')
        if prefix == 'pytest':
            return name if any(word[:30] == rest for word in self.words if word.startswith('test_')) else 'pytest:other'
        return name if name in ('tmp*', '.tmp*') or self._in(name, self.words) else 'other'


def match_cases(failed_lines, collected):
    """({line: full ID}, {full ID: case number}) for pytest's `FAILED <id>[ - message]` text.

    IDs may contain spaces and ` - `, so only an ID that pytest collected is trusted. A
    line that fits no collected ID, or more than one, is left out: `t[a] - b]` fits both
    `t[a]` and `t[a] - b]` when both exist, and the caller then treats it as uncertain.
    """
    cases, seen = {}, {}
    for identifier in collected:
        function = identifier.split('[', 1)[0]
        seen[function] = seen.get(function, 0) + 1
        cases.setdefault(identifier, seen[function])
    matched = {}
    for line in failed_lines:
        fits = {identifier for identifier in cases
                if line == identifier or line.startswith(identifier + ' - ')}
        if len(fits) == 1:
            matched[line] = fits.pop()
    return matched, cases
