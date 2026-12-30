#!/usr/bin/env python3
"""Run a family golden subcommand, a native test or a command from sealed WIP slots
on raptor's RTX GPUs, optionally against real expert workers on Sparks, or a native
test or command on one Spark's GB10 GPU (SM121, --sm121-host).

  scripts/bench/golden-run.py --task NAME --family dsv4|glm|glmf|glm54|mimo|qwen4|qwen35|step5|kimi|muse|muse_glimmer|minimax|ergo|ling33|lfm3|nemochonk \\
      --model HF_ID_OR_SNAPSHOT_DIR --arm A=WIP_INSTANCE:SLOT [--arm B=...] \\
      [--arm-env A:KEY=VALUE] [--arm-arg A:TOKEN] [--env KEY=VALUE] [--gpus 0,1|gpu:N] [--repeats N] \\
      [--timeout SECONDS] [--preflight CMD] [--compare-logits A:B] \\
      [--native-test TEST_EXECUTABLE | --command] [--fixtures DIR [--fixtures-writable]] [--mount PATH] [--rdma] \\
      [--sm121-host HOST|sparks:1 [--memory-bytes N]] \\
      [--sparks N|sparks:N|H1,H2,... | --spark-hosts H1,H2,...|sparks:N] \\
      [--expert-layers 3,5-7] [--worker-env KEY=VALUE] [--arm-worker-env A:KEY=VALUE] [--worker-arg ARG] \\
      -- ARGS...

Each arm runs its slot's `cuteafd`, `libcuteafd_native.so`, `PROGRAMS.json` and expert
packages, mounted read-only as /opt/cuteafd/{bin,lib,share} in the slot's own dev image
(its sealed layer list, on whichever Docker store the host uses), with CDI
`--device nvidia.com/gpu=N`, `--ipc host`, memlock
unlimited, the host uid (release_serving_docker_args), the full namespace read-only at /mnt/sparknest
(HF_HOME=/mnt/sparknest/hf-home). What runs:

- default: the family's golden subcommand (`glm-golden ARGS`, ...). The slot supplies
  --native-lib and --manifest; ARGS may not override them.
- --native-test EXE: a test executable built in the coordinator dev image from the
  slot's commit (e.g. `cargo test --no-run` via scripts/build/cuteafd-dev.sh), mounted
  read-only and run as `EXE ARGS` (e.g. `NAME --exact --ignored --nocapture`); green only
  when its `test result:` lines show at least one test passed and none failed.
- --command: ARGS verbatim (e.g. `python3 -m pytest -q python/tests/...`).
--rdma gives the container host networking and /dev/infiniband without Sparks (a
same-host verbs loopback test); --spark-hosts implies it.
Both raw modes run in the slot's sealed source tree, mounted read-only at
/workspace/cuteafd (the working directory, PYTHONPATH with the reference packages,
PYTHONDONTWRITEBYTECODE=1), with CUTEAFD_NATIVE_LIB and CUTEAFD_PROGRAM_MANIFEST set.

SM121 (--sm121-host HOST|sparks:1, with --native-test or --command): the same raw modes on one
Spark's GB10 GPU instead of raptor, from each arm's sealed Spark leg (the spark-expert
slot `./wip.sh --role both|expert` seals) in HOST's own WIP root, where wip.sh seals a
seed's leg and copies it to the serving Sparks. HOST is any of the 8 GB10 Sparks
(`ostrich..moa`, or dual-use build seeds `kakapo`/`cassowary`), or `sparks:1` to acquire any
free serving Spark from PeerSwarm's counted pool.
Locks: a dual-use GB10 build seed takes its build slot and one-slot GPU lock (`kakapo,kakapo-gpu` or
`cassowary,cassowary-gpu`; `--exclusive` when serving or with `--spark-timing`); a pinned serving Spark
takes its individual host lock (`ostrich`, `dodo`, `emu`, `kiwi`, `rhea`, `moa`, or `kakapo,kakapo-gpu` /
`cassowary,cassowary-gpu`) when defined in `peerswarm.toml` (falling back to the legacy `sparks` lock for
`ostrich`/`dodo`/`emu`/`kiwi` on older configs); counted pool requests take `sparks:N`
(e.g. `--sm121-host sparks:1`, `--sparks N`, `--sparks sparks:N`) or `gpu:N` (`--gpus gpu:N`)
with concrete granted hosts/GPUs bound dynamically at grant. The container runs the slot's
sealed dev image and aarch64 artifacts with the same source tree, mounts, environment and
working directory as raptor, plus `--device nvidia.com/gpu=all`, the serving identity and
a memory cap (--memory-bytes, else CUTEAFD_DEV_MEMORY, else 16g, swap equally), bounded by
an in-container timeout. --native-test names an aarch64 test executable on HOST under its
~/Developer/cuteafd/peerswarm.state/caches/builds; a relative path resolves in the
instance's Spark build tree (WIP_ROOT/build/expert/, e.g. native/cuteafd_native_selftest
from the native CMake tree) and requires a pinned `--sm121-host HOST` (`--sm121-host sparks:1`
refuses relative paths before enqueueing because wip.sh does not distribute
WIP_ROOT/build/expert across arbitrary pool Sparks).
--mount and argument paths are HOST paths. Before enqueue and at grant, HOST must be a
single GB10 (compute 12.1), the slot sealed and unchanged (REMOTE_CHECK, as for real
experts), its dev image's toolchain label equal to the slot's dev-toolchain.py (a stale
image is refused) and the executable an aarch64 ELF; a slot sealed on another host is
refused with the host named. With `--sm121-host sparks:1`, the pre-enqueue probe on the
build seed checks only the slot seal and `--native-test` ELF/sha256, deferring checkpoint,
`--mount`, GPU, image, and container checks to the granted target Spark at grant. {out} is a fresh scratch under HOST's own
~/Developer/cuteafd/peerswarm.state/caches/builds/TASK/golden-sm121, copied back into ARM/rN/ and removed with the container (ours only,
by label) on every exit, timeouts and signals included, before the locks go. Receipts and
summary.md take the raptor layout; argv.json adds host, host_gpu, compute_cap, memory and
toolchain. Not with --gpus, --spark-hosts, --rdma, --fixtures or family goldens.

Timed Spark sessions only: add --spark-timing BASE to either Spark mode. The
runner brackets the entrants with BASE and an identical BASE-check, pins the
Spark containers to cores 5-9,15-19 and checks their effective masks. Each
payload must do its own untimed warm-up immediately before measuring and print
one SPARK_TIMING_TOTAL=NUMBER line (or pass --spark-timing-regex with one capture
group for the same positive metric). A base difference over 0.3% in any repeat
invalidates the session. Container wall times include setup and are never scored.
With --sm121-host also declare --sm121-cuda-bytes N for each simultaneously
resident CUDA worker. The runner adds these budgets to the host container cap,
checks fresh MemAvailable and takes an exclusive lease on LAN seeds. An enclosing
lease must be a verifiable PeerSwarm --exclusive ticket on both seed locks.
Without --spark-timing runs are unscored.

Placeholders in ARGS and in --env/--arm-env values: {snapshot} (the checkpoint's
container path), {hub} (the resolved host hub path), {out} (the run's writable output directory, e.g.
`--save-logits {out}/logits`), {fixtures}, {peers} and {expert_layers}. Other existing
non-executable host data paths in ARGS (outside image directories) are mounted read-only
at the same path; pass --mount PATH to mount a host file or binary explicitly. --fixtures DIR is
mounted at its own path (read-only; --fixtures-writable for a fixture-generation run,
which must write under <cache root>/builds/TASK/ outside golden/ and never holds
Sparks) and exported as CUTEAFD_GOLDEN_FIXTURES.

Real experts (--spark-hosts, ranks in the given order): before every run the arm's
sealed spark-expert slot is checked on each host (seal, artifact checksums, SparkInfer
lock, the same source manifest as the coordinator slot, the dev image's RootFS layer
list (its identity on either Docker store), CDI, a free
--expert-port, no leftover container, the checkpoint visible), then each host runs the
serving path's `cuteafd expertd-native --rank R --world N` from that slot (read-only
mounts, no staging copy), bounded by an in-container timeout. The coordinator waits for
every worker's "native worker bootstrap ready" (--worker-ready-timeout; a worker that
exits fails the run at once), runs with host networking and /dev/infiniband, and gets
CUTEAFD_GOLDEN_PEERS (lane-A IP:PORT by rank, from --config), CUTEAFD_GOLDEN_SPARK_WORLD,
CUTEAFD_GOLDEN_EXPERT_LAYERS (expanded --expert-layers) and CUTEAFD_GOLDEN_SPARK_PACKAGES
(the workers' package manifest.json files, identical on every host, read-only under
/opt/cuteafd/spark). A golden subcommand must take them as `--peers {peers}`. Its
explicit --core-view (or CUTEAFD_CORE_VIEW in an arm's environment) also selects the
workers' core view; conflicting worker overrides are refused before enqueue.
With --command, CUTEAFD_GOLDEN_SPARK_MEMORY_SAMPLES supplies the same measured
JSON rows used to budget the workers (absent with an explicit memory cap).

At launch, each worker receives its rank's measured serving budget or an explicit
cap. Family goldens receive the same memory policy and measurements. The optional
container limit is a separate bound. Workers are removed (logs kept) after every run,
on failure, timeout and SIGTERM/SIGINT too, before the locks are released. The
LAN-only build seeds are refused.

Hardware: locks are acquired once through PeerSwarm's fair queue (`peerswarm resource`,
preferring counted pool locks `sparks:N` / `gpu:N` via `--sparks N` / `--gpus gpu:N` /
`--sm121-host sparks:1`, with concrete granted hosts bound dynamically at grant; explicit
pinned host lists remain supported for host-pinned checkpoints/repros) and every arm and
repeat runs back to back inside that one turn, in interleaved order (B,A on even repeats),
so A/B pairs share conditions. Slots, images, pinned Spark hosts and container names are
checked before enqueue and again at grant (counted Spark pool hosts are checked at grant
once PeerSwarm publishes the granted host list); --preflight adds a shell check at both
points. Each container (golden-TASK-ARM) first checks it sees its GPUs (exit 86 when
not), is removed on any exit before the locks are released, and runs under a per-arm
timeout. --dry-run runs the checks and reports the lock set and workers' core-view
arguments (if any), without taking locks or printing the full argv.

Output, under <cache root>/builds/TASK/golden/: ARM/rN/{log,exit,argv.json,
workers/HOST.log} and whatever the run wrote to {out}; argv.json holds the exact docker
and worker commands, image IDs, seal SHAs, env and the GPUs' power context (gpu-powerd
state, sampled power limit and draw). summary.md lists exit codes and the key log lines
(admission, logits digests, agreement/top-1, resume verdicts, test results, errors),
the workers' readiness and errors, plus each --compare-logits A:B result: byte
equality, then max |diff|, KL and top-1 over rows (vocab from the checkpoint's
config.json or params.json, or --vocab). Comparisons are report-only unless --require-identical,
which exits 1 when any pair is not byte-identical. Both layouts a golden writes are compared: a flat
`*logits*.bin` dump and the per-row safetensors directory (row-NNNNNNNN.safetensors
plus manifest.jsonl) that Kimi and the shared probe write; for the row layout the
table names the row carrying the largest KL.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import math
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts/lib'))
import cuteafd_paths  # noqa: E402
import golden_kv_records  # noqa: E402
import spark_timing  # noqa: E402


def remote_script(script):
    """A program run on a Spark or seed: REMOTE_BUILDS names that host's own
    <home>/<canonical cache root>/builds, never this host's."""
    return script.replace('REMOTE_BUILDS', repr(f'{cuteafd_paths.REMOTE_CACHE_ROOT}/builds'))


SUBCOMMANDS = {'dsv4': 'dsv4-golden', 'v41': 'v41-golden', 'glm': 'glm-golden', 'glmf': 'glmf-golden',
               'glm54': 'glm54-golden',
               'mimo': 'mimo-golden', 'qwen4': 'qwen4-golden', 'qwen35': 'qwen35-golden',
               'step5': 'step5-golden', 'muse': 'muse-golden', 'muse_glimmer': 'muse-glimmer-golden',
               'kimi': 'kimi-golden',
               'minimax': 'minimax-golden', 'inkling2': 'inkling2-golden',
               'inkling2_mini': 'inkling2-mini-golden', 'hy4f': 'hy4f-golden', 'hy4': 'hy4-golden',
               'ergo': 'ergo-golden', 'ling33': 'ling33-golden', 'lfm3': 'lfm3-golden',
               'nemochonk': 'nemochonk-golden'}
NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]*\Z')
ROW_FILE = re.compile(r'row-[0-9]+\.safetensors\Z')
ENV_KEY = re.compile(r'[A-Za-z_][A-Za-z0-9_]*\Z')
ANSI = re.compile(r'\x1b\[[0-9;]*m')
# Key result lines across the families' goldens.
KEY_LINE = re.compile(r'(?i)(admission|context-only|nll sanity|prefill logits|decode logits|logits digest|top-1|agreement|mean nll|mean kl|'
                      r'resume at|resume check|vs one straight|byte-identical|rows:|verify|layer +[0-9]+: cosine|'
                      r'test result|^test |^running [0-9]+ test|'
                      r'\berror\b|panicked|failed|refus|out of memory|systemd-oomd|SIGKILL|exit 137|golden-run:)')
TEST_RESULT = re.compile(r'test result: (\w+)\. (\d+) passed; (\d+) failed')
GPU_CHECK_EXIT = 86
SIGKILL_EXIT = 137
OOMD_JOURNAL_TIMEOUT_S = 5.0
OOMD_REMOTE_JOURNAL_TIMEOUT_S = 10.0
OOMD_MAX_LINES = 8
OOMD_MAX_LINE_LEN = 500
CID_HEX = re.compile(r'[0-9a-f]{64}\Z')
# Golden flags that write files: only the arm's {out} directory is writable.
# Diagnostic options the daemons declare with `#[arg(long, hide = true)]`: Clap's
# --help omits them, so the help-derived schema adds them here. Booleans take no
# operand; the rest take one. scripts/tests/test_golden_run.py checks this list
# against every `hide = true` field in rust/crates/cuteafd-daemon/src.
HIDDEN_FLAGS = ('--skip-routed-experts', '--skip-experts', '--resume-cold',
                '--resume-poison-unit0', '--independent-decode-lanes')
HIDDEN_OPTIONS = ('--save-logits', '--kda-nvfp4-gate', '--draft-window-marks')
WRITERS = ('--dump-dir', '--save-logits', '--report', '--bench-dump', '--replay-dump', '--geometry-trace')
CONTAINER_HOME = '/tmp/cuteafd-home'
OUT = '/out'
SLOT_LIB, SLOT_BIN, SLOT_SHARE = '/opt/cuteafd/lib', '/opt/cuteafd/bin', '/opt/cuteafd/share'
ENTRYPOINT = '/opt/cuteafd/entry/release-entrypoint.sh'
POWER_STATE = Path('/run/gpu-powerd/state.json')
POWER_SAMPLE_S = 5.0
# Raw modes: the slot's sealed source tree, read-only, is the working directory.
SOURCE = '/workspace/cuteafd'
TEST_DIR = '/opt/cuteafd/test'
SPARK_PACKAGES = '/opt/cuteafd/spark'
def namespace_root():
    return str(Path(os.environ.get('CUTEAFD_NAMESPACE_ROOT', '/mnt/sparknest')).expanduser().resolve())


HUB = '/mnt/sparknest/hf-home/hub'
# Real experts. Hosts refused outright, with the reason (lift a refusal here once cleared).
REFUSED_HOSTS = {
    'raptor': 'the coordinator, not a Spark rank',
}
# Which hardware lock covers a Spark (scripts/hw/peerswarm_resource.py order; as `cuteafd bench smoke`).
HOST_LOCKS = {
    'ostrich': 'sparks', 'dodo': 'sparks', 'emu': 'sparks', 'kiwi': 'sparks',
    'rhea': 'rhea', 'moa': 'moa', 'kakapo': 'kakapo', 'cassowary': 'cassowary',
}
WORKER_READY = 'native worker bootstrap ready'
WORKER_LABEL = 'cuteafd.golden-run'
DEFAULT_EXPERT_PORT = 19451  # beside serving's 19441, so a stray serving worker is detected, not reused
# Forwarded to the coordinator and every worker when set (as run-family.sh does).
RDMA_ENV = ('CUTEAFD_PROTOCOL_V2_VERBS_HOST_DEVICE_MAP', 'CUTEAFD_PROTOCOL_V2_VERBS_HOST_EXECUTION_LANES')


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


hwlock = _load('hwlock', REPO / 'scripts/hw/peerswarm_resource.py')
rtx_power_lock = _load('rtx_power_lock', REPO / 'scripts/hw/rtx_power_lock.py')
cards = _load('wip_cards', REPO / 'scripts/bench/wip-cards.py')
checkpoint_family = _load('checkpoint_family', REPO / 'scripts/lib/checkpoint-family.py')
spark_plan = _load('golden_spark_plan', REPO / 'scripts/bench/golden_spark_plan.py')


class Interrupted(Exception):
    pass


def _interrupt(signum, _frame):
    raise Interrupted(f'signal {signum}')


def run(cmd, timeout=120, **kwargs):
    return subprocess.run(cmd, check=True, text=True, capture_output=True, timeout=timeout, **kwargs)


# --------------------------------------------------------------------------- parsing

def parse_arms(values):
    arms = {}
    for value in values:
        name, sep, address = value.partition('=')
        instance, sep2, slot = address.partition(':')
        if not (sep and sep2) or not all(NAME.fullmatch(x) for x in (name, instance, slot)) \
                or len(instance) > 41 or len(slot) > 64:
            raise ValueError(f'invalid --arm {value!r} (NAME=WIP_INSTANCE:SLOT)')
        if name in arms:
            raise ValueError(f'duplicate arm {name}')
        arms[name] = {'instance': instance, 'slot': slot, 'env': {}, 'args': []}
    return arms


def parse_env(value):
    key, sep, val = value.partition('=')
    if not sep or not ENV_KEY.fullmatch(key) or '\n' in val:
        raise ValueError(f'invalid environment setting {value!r} (KEY=VALUE)')
    return key, val


def apply_env(arms, common, per_arm):
    for value in common:
        key, val = parse_env(value)
        for arm in arms.values():
            arm['env'][key] = val
    for value in per_arm:
        name, sep, setting = value.partition(':')
        if not sep or name not in arms:
            raise ValueError(f'--arm-env {value!r} names no arm (ARM:KEY=VALUE)')
        key, val = parse_env(setting)
        arms[name]['env'][key] = val


def parse_gpus(value):
    gpus = sorted({int(g) for g in value.split(',') if g.strip()})
    if not gpus or any(g not in (0, 1) for g in gpus):
        raise ValueError('--gpus takes raptor GPU indices 0 and/or 1')
    return gpus


def parse_gpu_spec(value):
    """Parse `--gpus` accepting explicit indices (`0`, `1`, `0,1`) or counted pool `gpu:N`."""
    stripped = str(value).strip()
    if not stripped:
        raise ValueError('--gpus takes raptor GPU indices 0 and/or 1, or counted pool gpu:1 / gpu:2')
    if ':' in stripped:
        try:
            parsed = hwlock.parse_pool_spec(stripped)
        except ValueError as error:
            raise ValueError(f'--gpus: {error}') from None
        if parsed is None or parsed[0] != 'gpu':
            raise ValueError(f'--gpus: expected GPU indices (0, 1, 0,1) or gpu:1 / gpu:2, got {value!r}')
        _, count = parsed
        return dict(mode='pool', count=count, gpus=None, lock_spec=f'gpu:{count}')
    gpus = parse_gpus(stripped)
    return dict(mode='pinned', count=len(gpus), gpus=gpus, lock_spec=None)


def schedule(arms, repeats, interleave=True):
    for repeat in range(1, repeats + 1):
        order = list(arms)
        if interleave and repeat % 2 == 0:
            order.reverse()
        for name in order:
            yield name, repeat


def golden_args(family, args, sparks=False):
    if family not in SUBCOMMANDS:
        raise ValueError(f'family {family} has no golden subcommand; use --native-test or --command')
    for i, arg in enumerate(args):
        flag, sep, value = arg.partition('=')
        if flag in ('--native-lib', '--manifest'):
            raise ValueError(f'{flag} comes from the slot; drop it from the golden args')
        if flag == '--peers' or flag.startswith('--sparks'):
            value = value if sep else (args[i + 1] if i + 1 < len(args) else '')
            if not sparks:
                raise ValueError('Spark peers come from --spark-hosts; without it run coordinator-only '
                                 '(e.g. --skip-routed-experts)')
            if flag != '--peers' or value != '{peers}':
                raise ValueError('with --spark-hosts pass the workers as `--peers {peers}`')
    if sparks and not any(a in ('--peers', '--peers={peers}') for a in args):
        raise ValueError('--spark-hosts starts workers the golden must use: add `--peers {peers}`')
    for flag, value in zip(args, args[1:]):
        if flag in WRITERS and not value.startswith('{out}'):
            raise ValueError(f'{flag} {value}: write outputs under the arm directory ({flag} {{out}}/NAME)')
    for arg in args:
        flag, sep, value = arg.partition('=')
        if sep and flag in WRITERS and not value.startswith('{out}'):
            raise ValueError(f'{arg}: write outputs under the arm directory ({flag}={{out}}/NAME)')
    return [SUBCOMMANDS[family], *args]


EXPERT_LAYERS_REQUIRED_FAMILIES = frozenset({'step5', 'kimi'})
WORKER_OWNED_FLAGS = frozenset({'--snapshot', '--native-lib', '--rank', '--world', '--device-budget-bytes', '--listen'})
PLACEHOLDERS = ('snapshot', 'hub', 'out', 'fixtures', 'peers', 'expert_layers')
PLACEHOLDER_TOKEN = re.compile(r'(?<!\$)\{([A-Za-z_][A-Za-z0-9_.-]*)\}')


def option_value(args, target_flag):
    """Extract a single option value (`--flag VALUE` or `--flag=VALUE`), rejecting duplicates or missing operands."""
    found = None
    for i, arg in enumerate(args):
        flag, sep, value = arg.partition('=')
        if flag != target_flag:
            continue
        if found is not None:
            raise ValueError(f'{target_flag} supplied more than once')
        found = value if sep else (args[i + 1] if i + 1 < len(args) else '')
        if not found or found.startswith('--'):
            raise ValueError(f'{target_flag} requires a value')
    return found


def has_flag(args, target_flag):
    return any(a == target_flag or a.startswith(target_flag + '=') for a in args)


def core_view_arg(args):
    return option_value(args, '--core-view')


def coordinator_core_view(state, arm):
    """Return (explicit_view, effective_view) matching Clap precedence: CLI, env, then original."""
    key = 'CUTEAFD_CORE_VIEW'
    view = core_view_arg(run_args(state, arm)) if state['mode'] == 'golden' else None
    if view is None and key in arm['env']:
        view = substitute([arm['env'][key]], state['snapshot_container'], **placeholder_values(state))[0]
    return view, (view if view is not None else 'original')


def worker_core_view_args(state, name, arm):
    """Match the coordinator's Clap precedence: CLI, environment, then original."""
    sparks = state['sparks']
    key = 'CUTEAFD_CORE_VIEW'
    view, expected = coordinator_core_view(state, arm)
    worker_args = sparks.get('resolved_args', sparks['args'])
    worker_arg = core_view_arg(worker_args)
    # Arbitrary commands/tests may select their view internally; without an
    # explicit coordinator selection, leave their worker settings alone.
    if view is None and state['mode'] != 'golden':
        return []
    worker_env = sparks.get('resolved_env', {}).get(name, {**sparks['env'], **sparks['arm_env'][name]}).get(key)
    for source, actual in (('--worker-arg --core-view', worker_arg), ('worker ' + key, worker_env)):
        if actual is not None and actual != expected:
            raise ValueError(f'arm {name}: {source}={actual!r} disagrees with coordinator core view {expected!r}')
    return ['--core-view', view] if view is not None and worker_arg is None else []


def substitute(args, snapshot, out=OUT, **values):
    """Replace {snapshot}, {hub}, {out}, {fixtures}, {peers} and {expert_layers}.
    Refuses any unknown or unsubstituted {placeholder} token fail-closed."""
    table = {'snapshot': snapshot, 'hub': HUB, 'out': out, **values}
    valid = ', '.join('{' + key + '}' for key in PLACEHOLDERS)
    missing_hint = {'fixtures': '--fixtures', 'expert_layers': '--expert-layers'}
    result = []
    for orig in args:
        def _replace(match, _orig=orig):
            key = match.group(1)
            if key not in PLACEHOLDERS:
                raise ValueError(f'unknown placeholder {match.group(0)!r} in {_orig!r} (valid placeholders: {valid})')
            if table.get(key) is None:
                hint = missing_hint.get(key, '--spark-hosts')
                raise ValueError(f'{{{key}}} in {_orig!r} has no value in this run ({hint})')
            return table[key]

        result.append(PLACEHOLDER_TOKEN.sub(_replace, orig))
    return result


def validate_golden_arm_args(state, name, arm):
    """Validate per-arm golden arguments, resolved --snapshot, and compact core-view manifest."""
    raw_arm_args = arm.get('args', [])
    if raw_arm_args:
        for i, arg in enumerate(raw_arm_args):
            flag, sep, value = arg.partition('=')
            if flag in ('--native-lib', '--manifest'):
                raise ValueError(f'arm {name}: {flag} comes from the slot; drop it from --arm-arg')
            if flag == '--peers' or flag.startswith('--sparks'):
                value = value if sep else (raw_arm_args[i + 1] if i + 1 < len(raw_arm_args) else '')
                if not state.get('sparks'):
                    raise ValueError(f'arm {name}: Spark peers come from --spark-hosts')
                if flag != '--peers' or value != '{peers}':
                    raise ValueError(f'arm {name}: with --spark-hosts pass the workers as `--peers {{peers}}`')
            if flag in WRITERS:
                target = value if sep else (raw_arm_args[i + 1] if i + 1 < len(raw_arm_args) else '')
                if not target.startswith('{out}'):
                    raise ValueError(f'arm {name}: {flag}: write outputs under the arm directory ({flag} {{out}}/NAME)')
    argv = run_args(state, arm)
    snap_val = option_value(argv[1:], '--snapshot')
    if snap_val is not None:
        snap_path = Path(snap_val)
        if not (snap_path.is_dir() and checkpoint_config(snap_path).is_file()):
            raise ValueError(f'arm {name}: --snapshot {snap_val!r} is not a checkpoint directory with config.json or params.json')
        if state.get('sparks') and snap_path.resolve() != Path(state['snapshot']).resolve():
            raise ValueError(f"arm {name}: --snapshot {snap_val!r} disagrees with Spark worker --model snapshot "
                             f"{state['snapshot_container']!r}")
        target_snapshot = snap_path
    else:
        target_snapshot = Path(state['snapshot'])
    _, effective_view = coordinator_core_view(state, arm)
    if effective_view != 'original' and not (target_snapshot / 'cuteafd-mc.json').is_file():
        raise ValueError(f'arm {name}: CORE_VIEW={effective_view} requires {target_snapshot}/cuteafd-mc.json; '
                         'no compact view exists in a plain checkpoint')


def validate_spark_consistency(state, name, arm):
    """Validate required Spark/family settings and coordinator-vs-worker agreement before locks."""
    sparks = state['sparks']
    worker_args = sparks.get('resolved_args', sparks['args'])
    for arg in worker_args:
        flag = arg.partition('=')[0]
        if flag in WORKER_OWNED_FLAGS:
            raise ValueError(f'arm {name}: --worker-arg {flag} conflicts with golden-run managed worker launch flags')
    worker_env = sparks.get('resolved_env', {}).get(name, {**sparks['env'], **sparks['arm_env'][name]})
    coord_env = {k: substitute([v], state['snapshot_container'], **placeholder_values(state))[0]
                 for k, v in arm['env'].items()}
    layers_key = 'CUTEAFD_GOLDEN_EXPERT_LAYERS'
    expected_layers = sparks['layers'] or None
    for source, raw in (('arm ' + layers_key, coord_env.get(layers_key)), ('worker ' + layers_key, worker_env.get(layers_key))):
        if raw is None:
            continue
        parsed = parse_layers(raw)
        if expected_layers is not None and parsed != expected_layers:
            raise ValueError(f"arm {name}: {source}={raw!r} disagrees with --expert-layers "
                             f"{','.join(map(str, expected_layers))!r}")
        expected_layers = parsed
    if state['mode'] == 'golden':
        argv = run_args(state, arm)[1:]
        family = state['family']
        if family in EXPERT_LAYERS_REQUIRED_FAMILIES:
            exempt = (family == 'step5' and has_flag(argv, '--dump-layer0')) or (
                family == 'kimi' and has_flag(argv, '--skip-routed-experts'))
            if not exempt and not expected_layers:
                raise ValueError(f'arm {name}: {family}-golden with --spark-hosts requires --expert-layers '
                                 '(e.g. --expert-layers 3-90)')


def placeholder_values(state):
    sparks = state.get('sparks')
    peers = None
    if sparks:
        peers = sparks['peers_csv'] if sparks.get('hosts') is not None else sparks.get('preview_peers_csv')
    return dict(hub=str(state['hub']), fixtures=state.get('fixtures'), peers=peers,
                expert_layers=','.join(map(str, sparks['layers'])) if sparks and sparks['layers'] else None)


def container_name(task, arm):
    return f'golden-{task}-{arm}'


def worker_name(task, arm, rank):
    return f'golden-{task}-{arm}-expert{rank}'


# --------------------------------------------------------------------------- Spark workers

def parse_hosts(value, *, flag='--spark-hosts'):
    hosts = [h.strip() for h in value.split(',') if h.strip()]
    if not hosts:
        raise ValueError(f'{flag} names no host')
    if len(set(hosts)) != len(hosts):
        raise ValueError(f'{flag} repeats a host: {value}')
    for host in hosts:
        if host in REFUSED_HOSTS:
            raise ValueError(f'{flag}: {host} is refused ({REFUSED_HOSTS[host]})')
        if host not in HOST_LOCKS:
            raise ValueError(f'{flag}: {host} is not a pool Spark ({", ".join(sorted(HOST_LOCKS))})')
    return hosts


def parse_spark_spec(value, *, flag='--sparks', allow_bare_count=True):
    """Parse a Spark specification: counted (`N` or `sparks:N`) or pinned host CSV (`ostrich,emu`).

    Fails closed on zero, negative, leading-zero, non-integer, out-of-range counts (> serving pool
    size 8), wrong pool names, refused hosts, unknown hosts, or duplicates.
    """
    stripped = str(value).strip()
    if not stripped:
        raise ValueError(f'{flag} requires a Spark count (1..{len(HOST_LOCKS)}), sparks:N, or host list')
    max_sparks = len(HOST_LOCKS)
    if ':' in stripped:
        pool, _, raw_count = stripped.partition(':')
        if pool != 'sparks':
            raise ValueError(f'{flag}: expected sparks:N (1..{max_sparks}) or serving Spark hosts, got {value!r}')
        if not re.fullmatch(r'[1-9][0-9]*', raw_count):
            raise ValueError(f'{flag}: invalid Spark pool count in {value!r} (must be 1..{max_sparks})')
        count = int(raw_count)
        if not 1 <= count <= max_sparks:
            raise ValueError(f'{flag}: Spark count {count} exceeds serving pool size (1..{max_sparks})')
        return dict(mode='pool', count=count, hosts=None, lock_spec=f'sparks:{count}')
    if allow_bare_count and re.fullmatch(r'[+-]?[0-9]+', stripped):
        if not re.fullmatch(r'[1-9][0-9]*', stripped):
            raise ValueError(f'{flag}: invalid Spark count {value!r} (must be 1..{max_sparks})')
        count = int(stripped)
        if not 1 <= count <= max_sparks:
            raise ValueError(f'{flag}: Spark count {count} exceeds serving pool size (1..{max_sparks})')
        return dict(mode='pool', count=count, hosts=None, lock_spec=f'sparks:{count}')
    hosts = parse_hosts(stripped, flag=flag)
    return dict(mode='pinned', count=len(hosts), hosts=hosts, lock_spec=None)


def parse_layers(value):
    """'3,5-7' -> [3, 5, 6, 7] (sorted, unique)."""
    layers = set()
    for part in value.split(','):
        part = part.strip()
        first, sep, last = part.partition('-')
        if not first.isdigit() or (sep and not last.isdigit()):
            raise ValueError(f'invalid --expert-layers {value!r} (e.g. 3 or 3,5-7)')
        lo, hi = int(first), int(last) if sep else int(first)
        if hi < lo:
            raise ValueError(f'invalid --expert-layers range {part}')
        layers.update(range(lo, hi + 1))
    return sorted(layers)


def _raw_spark_lane_map(config_path):
    """Map every configured Spark host in `config_path` to its raw lane-A value, in rank order."""
    values = cards.config(config_path)
    indexed = []
    for key, host in values.items():
        match = re.fullmatch(r'SPARK_(\d+)_HOST', key)
        if match and values.get(f'SPARK_{match.group(1)}_LANE_A'):
            indexed.append((int(match.group(1)), host, values[f'SPARK_{match.group(1)}_LANE_A']))
    indexed.sort(key=lambda item: item[0])
    return {host: addr for _, host, addr in indexed}


def _validate_lane_addr(config_path, host, addr):
    if not re.fullmatch(r'[0-9A-Fa-f.:]+', addr):
        raise ValueError(f'{config_path}: lane address of {host} is not an IP: {addr}')
    return addr


def spark_lane_map(config_path, hosts=None):
    """Map configured Spark hosts in `config_path` to validated lane-A fabric IPs, in rank order.

    When `hosts` is given, validate only those requested hosts so unrelated broken rows do not
    break pinned runs; when `hosts` is None, validate every configured row.
    """
    raw = _raw_spark_lane_map(config_path)
    selected = None if hosts is None else set(hosts)
    lanes = {}
    for host, addr in raw.items():
        if selected is not None and host not in selected:
            continue
        lanes[host] = _validate_lane_addr(config_path, host, addr)
    return lanes


def spark_lanes(config_path, hosts):
    """Each requested host's validated lane-A fabric address from SPARK_i_HOST/SPARK_i_LANE_A."""
    raw = _raw_spark_lane_map(config_path)
    missing = [h for h in hosts if h not in raw]
    if missing:
        raise ValueError(f'{config_path} has no SPARK_i_HOST/SPARK_i_LANE_A for {", ".join(missing)}')
    return [_validate_lane_addr(config_path, h, raw[h]) for h in hosts]


def grantable_spark_pool_hosts():
    """Return every Spark host the `sparks` pool may grant (from peerswarm.toml, else HOST_LOCKS)."""
    members = hwlock.pool_members('sparks')
    if members:
        return list(members)
    return list(HOST_LOCKS)


def validate_spark_pool_config(config_path, count):
    """Verify `config_path` defines valid lanes for EVERY grantable member of the `sparks` pool.

    Because `sparks:N` may grant any pool member, partial configs must pin explicit hosts
    (`--sparks h1,h2`) rather than failing after queueing. Returns preview lanes strictly for
    pre-enqueue CPU-only Clap/`--check-headers` validation (never used for SSH or launches).
    """
    raw = _raw_spark_lane_map(config_path)
    required_hosts = grantable_spark_pool_hosts()
    if len(required_hosts) < count:
        raise ValueError(
            f'sparks:{count} exceeds configured sparks pool size ({len(required_hosts)}: '
            f'{", ".join(required_hosts) or "none"})'
        )
    missing = [host for host in required_hosts if host not in raw]
    if missing:
        configured = [
            host for host, addr in raw.items()
            if host in HOST_LOCKS and re.fullmatch(r'[0-9A-Fa-f.:]+', addr)
        ]
        hint_hosts = ','.join(configured[:count]) if len(configured) >= count else ','.join(configured)
        hint = (
            f'; pin explicit hosts with --sparks {hint_hosts} or add the missing SPARK_i_HOST/SPARK_i_LANE_A rows'
            if hint_hosts
            else '; add SPARK_i_HOST/SPARK_i_LANE_A rows for all pool Sparks'
        )
        raise ValueError(
            f'{config_path} is missing SPARK_i_HOST/SPARK_i_LANE_A lane(s) for grantable sparks pool member(s): '
            f'{", ".join(missing)} (sparks:{count} may grant any pool member{hint})'
        )
    lanes = {host: _validate_lane_addr(config_path, host, raw[host]) for host in required_hosts}
    return [lanes[host] for host in required_hosts[:count]]


def build_seed(config_path):
    """Fallback WIP build seed for legacy slot lookup when `seed-host` is absent (e.g.
    `spark_seed_layers` for older slots): returns the configured WIP_BUILD_SEED, defaulting
    to kakapo as release-common.sh does. Automatic `wip.sh` builds now select a seed from
    the fabric `sparks:1` pool and write the chosen host to the slot's `seed-host` record."""
    return cards.config(config_path).get('WIP_BUILD_SEED') or 'kakapo'


def _pinned_spark_lock(host, defined=None):
    if defined is None:
        defined = hwlock.defined_resources()
    if host in defined:
        return host
    return HOST_LOCKS[host]


def locks_for(gpus=(), hosts=(), *, spark_count=None, gpu_count=None):
    names = set()
    if gpu_count is not None:
        if gpus:
            raise ValueError('cannot combine concrete GPUs with counted gpu_count')
        if isinstance(gpu_count, bool) or not isinstance(gpu_count, int) or not 1 <= gpu_count <= hwlock.POOL_LIMITS['gpu']:
            raise ValueError(f'gpu_count out of range: {gpu_count!r}')
        names.add(f'gpu:{gpu_count}')
    else:
        names.update(f'gpu{g}' for g in gpus)
    if spark_count is not None:
        if hosts:
            raise ValueError('cannot combine pinned Spark hosts with counted spark_count')
        if isinstance(spark_count, bool) or not isinstance(spark_count, int) or not 1 <= spark_count <= len(HOST_LOCKS):
            raise ValueError(f'spark_count out of range: {spark_count!r}')
        names.add(f'sparks:{spark_count}')
    elif hosts:
        defined = hwlock.defined_resources()
        for h in hosts:
            names.add(_pinned_spark_lock(h, defined))
            if h in hwlock.LAN_SEEDS:
                names.add(f'{h}-gpu')
    return hwlock.canonical(sorted(names))


def ssh(host, command, timeout=120, check=True):
    return subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', host, command],
                          check=check, text=True, capture_output=True, timeout=timeout)


# Runs on the build seed (python3 -c, argv: root slot instance): the sealed
# spark-expert slot's store-independent image layer list, from its META or, for
# an older slot, from the sealed ID's layers on the seed itself (the seed's
# store-local ID does not resolve on a Spark with another image store).
SEED_LAYERS = remote_script(r'''import json,pathlib,subprocess,sys
root,slot,instance=sys.argv[1:4]
home=pathlib.Path.home()
if root=='-':
    found=subprocess.run(['docker','inspect','-f','{{range .Mounts}}{{if eq .Destination "/wip"}}{{.Source}}{{end}}{{end}}','cuteafd-spark-expert-wip-'+instance],capture_output=True,text=True)
    root=found.stdout.strip() if found.returncode==0 and found.stdout.strip() else str(home/REMOTE_BUILDS/('wip-'+instance))
p=pathlib.Path(root).expanduser()/'slots'/slot/'spark-expert'
try:
    m=json.loads((p/'META.json').read_text())
except (OSError, ValueError):
    sys.exit(0)
layers=m.get('base_image_layers')
if not layers:
    r=subprocess.run(['docker','image','inspect','-f','{{json .RootFS.Layers}}',m.get('base_image_id') or ''],capture_output=True,text=True)
    try:
        layers=json.loads(r.stdout) if r.returncode==0 else None
    except ValueError:
        layers=None
if isinstance(layers,list) and layers: print(json.dumps(layers))
''')


# Runs on each Spark (python3 -c, argv: root slot role instance image port worker_names_json
# snapshot_rel snapshot_abs seed_layers): the sealed spark-expert slot, its artifacts,
# SparkInfer lock, dev image, CDI, a free port, no leftover worker, the checkpoint, the
# workers' serving identity and package manifests, as JSON. SEED_LAYERS is the sealed
# image's layer list looked up on the build seed, used when the slot predates
# base_image_layers.
REMOTE_CHECK = remote_script(r'''import hashlib,json,os,pathlib,re,subprocess,sys
root,slot,instance,image,port,names,snap_rel,snap_abs,seed_layers=sys.argv[1:10]
home=pathlib.Path.home()
if root=='-':
    found=subprocess.run(['docker','inspect','-f','{{range .Mounts}}{{if eq .Destination "/wip"}}{{.Source}}{{end}}{{end}}','cuteafd-spark-expert-wip-'+instance],capture_output=True,text=True)
    root=found.stdout.strip() if found.returncode==0 and found.stdout.strip() else str(home/REMOTE_BUILDS/('wip-'+instance))
p=pathlib.Path(root).expanduser()/'slots'/slot/'spark-expert'
def fail(m):
    print(json.dumps({'error':m})); sys.exit(0)
try:
    meta=(p/'META.json').read_bytes()
except OSError as e:
    fail(f'no sealed spark-expert slot {instance}:{slot} under {root} ({e.strerror})')
if hashlib.sha256(meta).hexdigest()!=(p/'FINGERPRINT').read_text().strip(): fail('spark-expert META seal mismatch')
m=json.loads(meta)
if (m.get('slot'),m.get('role'),m.get('wip_instance'))!=(slot,'spark-expert',instance): fail('spark-expert slot identity mismatch')
art=p/'workspace/.cuteafd-wip'
for rel,key in (('SOURCE_SHA256SUMS','source_manifest_sha256'),('workspace/.cuteafd-wip/ARTIFACT_SHA256SUMS','artifact_manifest_sha256')):
    if hashlib.sha256((p/rel).read_bytes()).hexdigest()!=m.get(key): fail(rel+' seal mismatch')
listed={}
for line in (art/'ARTIFACT_SHA256SUMS').read_text().splitlines():
    if line.strip():
        d,n=line.split(None,1); listed[n.strip().removeprefix('./')]=d
for n in ('cuteafd','libcuteafd_native.so'):
    if n not in listed: fail('ARTIFACT_SHA256SUMS does not list '+n)
for n,d in listed.items():
    h=hashlib.sha256()
    with open(art/n,'rb') as f:
        while c:=f.read(1<<24): h.update(c)
    if h.hexdigest()!=d: fail(n+' does not match ARTIFACT_SHA256SUMS')
ws=p/'workspace'
for rel in ('docker/release-entrypoint.sh','third_party/sparkinfer','scripts/lib/release-common.sh'):
    if not (ws/rel).exists(): fail('slot lacks '+rel)
v=subprocess.run([sys.executable,str(ws/'scripts/build/verify-sparkinfer-source.py'),'--source',str(ws/'third_party/sparkinfer'),'--lock',str(ws/'third_party/sparkinfer.lock.json')],capture_output=True,text=True)
if v.returncode: fail('SparkInfer source does not match its lock: '+(v.stderr.strip().splitlines() or ['?'])[-1])
if m.get('base_image_id')!=image and image!='-': fail(f'slot dev image {m.get("base_image_id")} differs from the expected {image}')
def image_layers(ref):
    if not ref: return None
    r=subprocess.run(['docker','image','inspect','-f','{{json .RootFS.Layers}}',ref],capture_output=True,text=True)
    if r.returncode or not r.stdout.strip(): return None
    try: value=json.loads(r.stdout)
    except ValueError: return None
    return value if isinstance(value,list) and value else None
def local_images():
    r=subprocess.run(['docker','image','ls','-q','--no-trunc'],capture_output=True,text=True)
    return r.stdout.split() if r.returncode==0 else []
# Sparks mix Docker's classic and containerd image stores: the same image has a
# different .Id in each (save|load), so match the sealed RootFS layer list.
expected=m.get('base_image_layers')
if expected is None and seed_layers!='-':  # older slot: the seed resolved the sealed ID's layers
    try: value=json.loads(seed_layers)
    except ValueError: value=None
    expected=value if isinstance(value,list) and value else None
if expected is None:  # no layers anywhere: the store-local ID, where it resolves at all
    expected=image_layers(m.get('base_image_id'))
matched=None
if expected is not None:  # the sealed name first, then any local copy with exactly those layers
    if m.get('base_image') and image_layers(m['base_image'])==expected:
        matched=m['base_image']
    else:
        matched=next((ref for ref in local_images() if image_layers(ref)==expected),None)
if matched is None:
    if expected is None:  # neither the sealed layers nor the seed's ID are available here
        fail(f'dev image {m.get("base_image_id")} is missing')
    fail(f'dev image {m.get("base_image") or m.get("base_image_id")} does not match the sealed spark-expert image layers')
image_id=subprocess.run(['docker','image','inspect','-f','{{.Id}}',matched],capture_output=True,text=True).stdout.strip()
if not image_id: image_id=matched
if os.environ.get('CUTEAFD_CDI_CHECK')!='off':  # off: script tests only
    cdi=any(re.search(r'^\s*-?\s*name:\s*\W?all\W?\s*$',pathlib.Path(s).read_text(),re.M) for s in ('/var/run/cdi/nvidia.yaml','/etc/cdi/nvidia.yaml') if os.access(s,os.R_OK))
    if not cdi: fail('CDI device nvidia.com/gpu=all is not in /var/run/cdi/nvidia.yaml')
    if not os.path.exists('/dev/infiniband'): fail('no /dev/infiniband')
if port!='-':  # checked at grant: an earlier queued run may hold it until then
    s=subprocess.run(['ss','-Hltn','sport = :'+port],capture_output=True,text=True)
    if s.returncode==0 and s.stdout.strip(): fail('port '+port+' is already in use')
ps=subprocess.run(['docker','ps','-a','--format','{{.Names}}'],capture_output=True,text=True,check=True).stdout.split()
left=[n for n in json.loads(names) if n in ps]
if left: fail('container '+left[0]+' already exists (a previous run left it; inspect, save its logs and docker rm -f it)')
hub=os.path.realpath(home/'.cache/huggingface/hub')
snapshot=snap_abs if snap_rel=='-' else os.path.join(hub,snap_rel)
if not any(os.path.isfile(os.path.join(snapshot,name)) for name in ('config.json','params.json')): fail('checkpoint not visible: '+snapshot)
sv=subprocess.run(['bash','-c','source "$1"; release_serving_docker_args; printf "%s\\0" "${RELEASE_SERVING_ARGS[@]}"','x',str(ws/'scripts/lib/release-common.sh')],capture_output=True)
if sv.returncode: fail('release_serving_docker_args failed: '+sv.stderr.decode(errors='replace').strip()[-300:])
packages={}
for kind in ('fp8','exl3'):
    for d in sorted((art/kind).iterdir()) if (art/kind).is_dir() else ():
        if (d/'manifest.json').is_file(): packages[f'{kind}/{d.name}']=(d/'manifest.json').read_text()
variants={k:sorted(x.name for x in (art/k).iterdir() if x.is_dir()) for k in ('bin-variants','lib-variants') if (art/k).is_dir()}
print(json.dumps({'root':str(p),'seal_sha256':hashlib.sha256(meta).hexdigest(),'source_manifest_sha256':m['source_manifest_sha256'],
  'artifact_manifest_sha256':m['artifact_manifest_sha256'],'artifacts':listed,'image_id':image_id,'sealed_image_id':m['base_image_id'],
  'image':m.get('base_image'),
  'hub':hub,'snapshot':snapshot,'serving_args':sv.stdout.decode().rstrip('\0').split('\0'),'packages':packages,'variants':variants}))
''')


def spark_seed_layers(state, coordinator):
    """The spark-expert image's sealed layer list, looked up once per slot on the
    build seed: older slots carry no base_image_layers, and their store-local ID
    does not resolve on a Spark with another image store. Uses the slot's recorded
    `seed-host` when present, falling back to `state['sparks']['seed']` (from
    `build_seed()`) for legacy slots without `seed-host`. '-' when the seed cannot
    resolve it either; the host check then refuses an old slot."""
    cache = state['sparks'].setdefault('seed_layers', {})
    root = spark_wip_root(coordinator)
    key = f"{coordinator['instance']}:{coordinator['slot']}:{root}"
    if key not in cache:
        recorded = seed_record(coordinator)
        seed = recorded if recorded in SM121_HOSTS else state['sparks']['seed']
        query = shlex.join(['python3', '-c', SEED_LAYERS, root, coordinator['slot'], coordinator['instance']])
        try:
            out = ssh(seed, query, timeout=120).stdout.strip()
        except subprocess.SubprocessError:
            out = ''
        cache[key] = out.splitlines()[-1] if out else '-'
    return cache[key]


def spark_wip_root(coordinator):
    """The coordinator slot's recorded WIP_ROOT as a Spark or seed names it: the same
    builds-relative root under that host's own home ('~/...', expanded there), or
    '-' for the default (the container's /wip mount, else the canonical root)."""
    root = coordinator.get('wip_root') or '-'
    if root == '-':
        return root
    try:
        return cuteafd_paths.remote_wip_root(root)
    except ValueError as error:
        raise ValueError(f"{coordinator['instance']}:{coordinator['slot']}: {error}") from None


def check_spark(host, arm, state, coordinator, at_grant=True, seed_layers='-'):
    """The arm's spark-expert slot on HOST (raises ValueError with the host named).
    The worker port is checked only at grant: before enqueue the run ahead of us
    in the fair queue may legitimately hold it."""
    root = spark_wip_root(coordinator)
    snap = state['snapshot_container']
    snap_rel = '-'
    names = json.dumps([worker_name(state['task'], arm, r) for r in range(len(state['sparks']['hosts']))])
    argv = ['python3', '-c', REMOTE_CHECK, root, coordinator['slot'], coordinator['instance'], '-',
            str(state['sparks']['port']) if at_grant else '-', names, snap_rel, snap if snap_rel == '-' else '-',
            seed_layers]
    try:
        out = ssh(host, shlex.join(argv), timeout=600).stdout
        record = json.loads(out.strip().splitlines()[-1])
    except (subprocess.SubprocessError, json.JSONDecodeError, IndexError) as error:
        detail = (getattr(error, 'stderr', None) or str(error)).strip().splitlines()
        raise ValueError(f'{host}: Spark check failed: {detail[-1] if detail else error}') from None
    if record.get('error'):
        raise ValueError(f"{host}: {record['error']}")
    if record['source_manifest_sha256'] != coordinator['source_manifest_sha256']:
        raise ValueError(f"{host}: spark-expert slot {coordinator['instance']}:{coordinator['slot']} was built from "
                         'different sources than the coordinator slot')
    return record


def check_sparks(state, arm, coordinator, at_grant=True):
    hosts = state['sparks'].get('hosts')
    if not hosts:
        raise ValueError('Spark pool hosts must be bound from the granted lease before checking workers')
    seed_layers = spark_seed_layers(state, coordinator)
    records = {host: check_spark(host, arm, state, coordinator, at_grant, seed_layers)
               for host in hosts}
    first = next(iter(records.values()))
    for host, record in records.items():
        if record['packages'] != first['packages'] or record['artifact_manifest_sha256'] != first['artifact_manifest_sha256']:
            raise ValueError(f'{host}: spark-expert slot differs from {hosts[0]}\'s '
                             '(artifacts or package manifests)')
    return records


def timed_container(state):
    return ['--cpuset-cpus', spark_timing.CPUSET] if state.get('timing') else []


def timed_entrypoint(state):
    if state.get('timing'):
        return ['bash', '-c', spark_timing.CONTAINER_CHECK, 'spark-timing', ENTRYPOINT]
    return [ENTRYPOINT]


def worker_command(state, arm, rank, record):
    """The serving path's expertd-native for one rank, from the sealed spark-expert slot."""
    sparks = state['sparks']
    if not sparks.get('hosts'):
        raise ValueError('Spark pool hosts must be bound from the granted lease before launching workers')
    root = Path(record['root'])
    art = root / 'workspace/.cuteafd-wip'
    mounts = [(art / 'cuteafd', f'{SLOT_BIN}/cuteafd'), (art / 'libcuteafd_native.so', f'{SLOT_LIB}/libcuteafd_native.so')]
    if 'libcuteafd_kernels.so' in record['artifacts']:
        mounts.append((art / 'libcuteafd_kernels.so', f'{SLOT_LIB}/libcuteafd_kernels.so'))
    for kind, target in (('bin-variants', SLOT_BIN), ('lib-variants', SLOT_LIB)):
        for variant in record['variants'].get(kind, ()):
            mounts.append((art / kind / variant, f'{target}/{variant}'))
    for kind in sorted({p.split('/')[0] for p in record['packages']}):
        mounts.append((art / kind, f'{SLOT_LIB}/{kind}'))
    mounts += [(art, SLOT_SHARE), (root / 'workspace/docker/release-entrypoint.sh', ENTRYPOINT),
               (root / 'workspace/third_party/sparkinfer', '/source/third_party/sparkinfer'),
               (namespace_root(), namespace_root())]
    snapshot = record['snapshot']
    hub = Path(record['hub'])
    if not hub.is_relative_to(namespace_root()):
        mounts.append((hub, hub))
    if not Path(snapshot).is_relative_to(namespace_root()) and not Path(snapshot).is_relative_to(hub):
        mounts.append((snapshot, snapshot))
    cmd = ['docker', 'run', '-d', '--name', worker_name(state['task'], arm, rank), '--restart', 'no',
           '--label', f"{WORKER_LABEL}={state['task']}/{arm}", '--device', 'nvidia.com/gpu=all', '--network', 'host',
           '--ipc', 'host', '--ulimit', 'memlock=-1:-1', '--device=/dev/infiniband', *record['serving_args'], *timed_container(state)]
    if sparks.get('memory'):  # a shared Spark's unified memory: cap the container, swap equally
        cmd += ['--memory', str(sparks['memory']), '--memory-swap', str(sparks['memory'])]
    for source, target in mounts:
        cmd += ['-v', f'{source}:{target}:ro']
    resolved_worker_env = sparks.get('resolved_env', {}).get(arm)
    if resolved_worker_env is None:
        resolved_worker_env = {**sparks['env'], **sparks.get('arm_env', {}).get(arm, {})}
    resolved_worker_args = sparks.get('resolved_args', sparks['args'])
    env = {'PATH': f'{SLOT_BIN}:/usr/local/sbin:/usr/local/bin:/usr/local/cuda/bin:/usr/sbin:/usr/bin:/sbin:/bin',
           'PYTHONPATH': '/source/third_party/sparkinfer', 'CUTEAFD_NATIVE_LIB': f'{SLOT_LIB}/libcuteafd_native.so',
           # As the coordinator gets it: workers resolve installed programs and packages from it.
           'CUTEAFD_PROGRAM_MANIFEST': f'{SLOT_SHARE}/PROGRAMS.json',
           'RUST_LOG': 'info', 'HF_HOME': namespace_root() + '/hf-home',
           **{k: os.environ[k] for k in ('CUTEAFD_PUSH_SOCKET',) if os.environ.get(k)}, **{k: os.environ[k] for k in RDMA_ENV if os.environ.get(k)},
           **resolved_worker_env}
    for key, value in env.items():
        cmd += ['-e', f'{key}={value}']
    # Bounded by itself: a killed driver still frees the Spark after the run's budget.
    lifetime = state['timeout'] + sparks['ready_timeout'] + 120
    cmd += ['--entrypoint', 'timeout', record['image_id'], '--kill-after=30', str(lifetime), *timed_entrypoint(state),
            'cuteafd', *record['spark_policy'], 'expertd-native', '--snapshot', snapshot, '--native-lib', f'{SLOT_LIB}/libcuteafd_native.so',
            '--rank', str(rank), '--world', str(len(sparks['hosts'])), '--device-budget-bytes', str(record['worker_budget_bytes']),
            '--listen', f"0.0.0.0:{sparks['port']}", *resolved_worker_args, *sparks['core_view_args'][arm]]
    return cmd


# --------------------------------------------------------------------------- one Spark GPU (SM121)

# --sm121-host: any of the 8 GB10 Sparks (dual-use build seeds kakapo/cassowary
# and dedicated serving Sparks ostrich..moa). A dual-use seed takes its counting
# build slot and one-slot GPU lock (SEED-gpu), so no second GPU run starts beside
# it. A dedicated serving Spark takes its serving lock, so no card runs beside it.
SM121_HOSTS = tuple(dict.fromkeys(('kakapo', 'cassowary', *HOST_LOCKS)))
DEFAULT_SM121_MEMORY = '16g'
SM121_SCRATCH = 'golden-sm121'  # under the Spark's REMOTE_BUILDS/TASK/; removed after the turn


def sm121_locks(host):
    if host == 'sparks:1':
        return hwlock.canonical(['sparks:1'])
    if ':' in str(host):
        raise ValueError(f'--sm121-host accepts a single GB10 Spark hostname or sparks:1, got {host!r}')
    if host not in SM121_HOSTS:
        raise ValueError(f'--sm121-host {host} is not a GB10 Spark ({", ".join(SM121_HOSTS)}) or sparks:1')
    if host in hwlock.LAN_SEEDS:
        return hwlock.canonical([host, f'{host}-gpu'])
    return hwlock.canonical([_pinned_spark_lock(host)])


def sm121_memory(memory_bytes):
    """--memory-bytes, else CUTEAFD_DEV_MEMORY, else 16g (docker --memory/--memory-swap)."""
    memory = str(memory_bytes) if memory_bytes is not None else os.environ.get('CUTEAFD_DEV_MEMORY') or DEFAULT_SM121_MEMORY
    if not re.fullmatch(r'[1-9][0-9]*[kmg]?', memory):
        raise ValueError(f'CUTEAFD_DEV_MEMORY must be a docker size such as 16g: {memory}')
    return memory


# Runs on the --sm121-host (python3 -c, argv: slot instance task native_test candidates_json
# REMOTE_CHECK_ARGS_JSON): a single GB10 (SM121) GPU, then REMOTE_CHECK on the slot in this
# host's own WIP root (where wip.sh seals a seed's Spark leg and copies it to the serving
# Sparks), then the dev image's toolchain against the slot's, the --native-test executable
# (an aarch64 ELF under REMOTE_BUILDS there; a relative path resolves in the
# instance's Spark build tree, WIP_ROOT/build/expert/, e.g. native/cuteafd_native_selftest),
# host paths for --mount and argument mounts, and the run scratch. One JSON line.
SM121_CHECK = remote_script(r'''import hashlib,json,os,pathlib,subprocess,sys
slot,instance,task,test,cands,check_args=sys.argv[1:7]
home=pathlib.Path.home()
def fail(m):
    print(json.dumps({'error':m})); sys.exit(0)
g=subprocess.run(['nvidia-smi','--query-gpu=name,compute_cap','--format=csv,noheader'],capture_output=True,text=True)
gpus=[[x.strip() for x in l.split(',')] for l in g.stdout.splitlines() if l.strip()] if g.returncode==0 else []
if len(gpus)!=1 or len(gpus[0])!=2 or gpus[0][1]!='12.1' or 'GB10' not in gpus[0][0]:
    fail('not a single-GPU GB10 (SM121) host: '+(', '.join(' '.join(x) for x in gpus) if gpus else 'nvidia-smi failed'))
r=subprocess.run([sys.executable,'-c',REMOTE_CHECK,*json.loads(check_args)],capture_output=True,text=True)
try: rec=json.loads(r.stdout.strip().splitlines()[-1])
except (ValueError,IndexError): fail('slot check failed: '+((r.stderr.strip().splitlines() or ['no output'])[-1]))
if rec.get('error'): fail(rec['error'])
p=pathlib.Path(rec['root']); ws=p/'workspace'; wiproot=p.parents[2]
seccomp=ws/'docker/seccomp-code-bench.json'
if not seccomp.is_file(): fail('slot lacks docker/seccomp-code-bench.json')
t=subprocess.run([sys.executable,str(ws/'scripts/build/dev-toolchain.py')],capture_output=True,text=True)
want=t.stdout.strip()
if t.returncode or not want: fail('slot dev-toolchain.py failed')
label=subprocess.run(['docker','image','inspect','-f','{{index .Config.Labels "io.cuteafd.toolchain.hash"}}',rec['image_id']],capture_output=True,text=True).stdout.strip()
if label!=want: fail(f'dev image {rec["image_id"]} is stale: toolchain {label or "<unlabelled>"}, slot sources tc-{want} (scripts/build/build-dev-images.sh, then rebuild the slot)')
native=None
if test!='-':
    tree=(wiproot/'build/expert').resolve() if not test.startswith('/') else (home/REMOTE_BUILDS).resolve()
    exe=(pathlib.Path(test) if test.startswith('/') else tree/test).resolve()
    if not exe.is_relative_to(tree): fail('--native-test '+test+' is outside '+str(tree)+' (a Spark build tree)')
    if not exe.is_file() or not os.access(exe,os.X_OK): fail('--native-test '+str(exe)+' is not an executable file on this host')
    with open(exe,'rb') as f: head=f.read(20)
    if head[:4]!=b'\x7fELF' or int.from_bytes(head[18:20],'little')!=183: fail('--native-test '+str(exe)+' is not an aarch64 ELF (build it in the Spark dev image)')
    h=hashlib.sha256()
    with open(exe,'rb') as f:
        while c:=f.read(1<<24): h.update(c)
    native={'path':str(exe),'sha256':h.hexdigest()}
stats={}
for c in json.loads(cands):
    q=pathlib.Path(c)
    stats[c]={'exists':q.exists(),'file':q.is_file(),'exec':q.is_file() and os.access(q,os.X_OK),'resolved':str(q.resolve())}
builds=home/REMOTE_BUILDS
a=subprocess.run([sys.executable,str(ws/'scripts/build/assert-build-filesystem.py'),str(builds)],capture_output=True,text=True)
if a.returncode: fail((a.stderr.strip().splitlines() or ['unsafe build filesystem'])[0])
try: ident=json.loads((ws/'BUILD_IDENTITY.json').read_text())
except (OSError,ValueError): ident={}
rec.update(gpu=gpus[0][0],compute_cap=gpus[0][1],toolchain=want,source_commit=ident.get('commit'),source_dirty=ident.get('dirty'),seccomp=str(seccomp),native_test=native,stats=stats,
           scratch=str(builds/task/'golden-sm121'),wip_root=str(wiproot))
print(json.dumps(rec))
''')


# Runs on a build seed host before enqueue for `--sm121-host sparks:1` (python3 -c, argv:
# root slot instance native_test): verifies ONLY the sealed spark-expert slot seal/artifacts
# and (when given) the absolute `--native-test` aarch64 ELF/sha256. Does NOT require the
# checkpoint, --mount paths, GPU, Docker image, or container checks on the seed host; full
# SM121_CHECK verifies all of those on the granted target Spark at grant.
SM121_SEED_CHECK = remote_script(r'''import hashlib,json,os,pathlib,subprocess,sys
root,slot,instance,test=sys.argv[1:5]
home=pathlib.Path.home()
def fail(m):
    print(json.dumps({'error':m})); sys.exit(0)
if root=='-':
    try:
        found=subprocess.run(['docker','inspect','-f','{{range .Mounts}}{{if eq .Destination "/wip"}}{{.Source}}{{end}}{{end}}','cuteafd-spark-expert-wip-'+instance],capture_output=True,text=True)
        root=found.stdout.strip() if found.returncode==0 and found.stdout.strip() else str(home/REMOTE_BUILDS/('wip-'+instance))
    except OSError:
        root=str(home/REMOTE_BUILDS/('wip-'+instance))
p=pathlib.Path(root).expanduser()/'slots'/slot/'spark-expert'
try:
    meta=(p/'META.json').read_bytes()
except OSError as e:
    fail(f'no sealed spark-expert slot {instance}:{slot} under {root} ({e.strerror})')
try:
    fingerprint=(p/'FINGERPRINT').read_text().strip()
except OSError:
    fail('spark-expert FINGERPRINT missing')
if hashlib.sha256(meta).hexdigest()!=fingerprint: fail('spark-expert META seal mismatch')
try:
    m=json.loads(meta)
except ValueError:
    fail('spark-expert META.json is not valid JSON')
if not isinstance(m,dict) or (m.get('slot'),m.get('role'),m.get('wip_instance'))!=(slot,'spark-expert',instance): fail('spark-expert slot identity mismatch')
art=p/'workspace/.cuteafd-wip'
for rel,key in (('SOURCE_SHA256SUMS','source_manifest_sha256'),('workspace/.cuteafd-wip/ARTIFACT_SHA256SUMS','artifact_manifest_sha256')):
    try:
        raw=(p/rel).read_bytes()
    except OSError:
        fail('slot lacks '+rel)
    if hashlib.sha256(raw).hexdigest()!=m.get(key): fail(rel+' seal mismatch')
listed={}
for line in (art/'ARTIFACT_SHA256SUMS').read_text().splitlines():
    if line.strip():
        parts=line.split(None,1)
        if len(parts)!=2: fail('malformed ARTIFACT_SHA256SUMS line')
        d,n=parts; listed[n.strip().removeprefix('./')]=d
for n in ('cuteafd','libcuteafd_native.so'):
    if n not in listed: fail('ARTIFACT_SHA256SUMS does not list '+n)
for n,d in listed.items():
    h=hashlib.sha256()
    try:
        with open(art/n,'rb') as f:
            while c:=f.read(1<<24): h.update(c)
    except OSError:
        fail(n+' missing from sealed slot')
    if h.hexdigest()!=d: fail(n+' does not match ARTIFACT_SHA256SUMS')
native=None
if test!='-':
    if not test.startswith('/'): fail('--native-test '+test+' must be an absolute path for --sm121-host sparks:1')
    tree=(home/REMOTE_BUILDS).resolve()
    exe=pathlib.Path(test).resolve()
    if not exe.is_relative_to(tree): fail('--native-test '+test+' is outside '+str(tree)+' (a Spark build tree)')
    if not exe.is_file() or not os.access(exe,os.X_OK): fail('--native-test '+str(exe)+' is not an executable file on this host')
    with open(exe,'rb') as f: head=f.read(20)
    if head[:4]!=b'\x7fELF' or int.from_bytes(head[18:20],'little')!=183: fail('--native-test '+str(exe)+' is not an aarch64 ELF (build it in the Spark dev image)')
    h=hashlib.sha256()
    with open(exe,'rb') as f:
        while c:=f.read(1<<24): h.update(c)
    native={'path':str(exe),'sha256':h.hexdigest()}
print(json.dumps({'root':str(p),'seal_sha256':hashlib.sha256(meta).hexdigest(),'source_manifest_sha256':m['source_manifest_sha256'],
  'artifact_manifest_sha256':m['artifact_manifest_sha256'],'artifacts':listed,'native_test':native}))
''')


def sm121_candidates(state):
    """Absolute host paths in ARGS and --mount values, stat'ed on the Spark."""
    values = list(state['sm121']['mounts'])
    for arg in state['golden']:
        value = arg.split('=', 1)[1] if arg.startswith('--') and '=' in arg else arg
        if value.startswith('/') and not value.startswith(OUT) and '{' not in value:
            values.append(value)
    return list(dict.fromkeys(values))


def seed_record(arm):
    """The host wip.sh sealed ARM's Spark leg on (its raptor seed-host record), or None."""
    path = cuteafd_paths.builds_root(REPO) / f"wip-{arm['instance']}" / 'slots' / arm['slot'] / 'seed-host'
    try:
        return path.read_text().strip() or None
    except OSError:
        return None


def check_sm121(state, name, arm, *, seed_only=False):
    """The arm's sealed Spark leg on --sm121-host, its image and the run inputs (raises
    ValueError naming the host).

    When `seed_only=True` (pre-enqueue build-seed probe for `--sm121-host sparks:1`),
    verifies only the slot seal and `--native-test` ELF/sha256 on the seed host without
    requiring checkpoints, `--mount` paths, GPU, image, or container checks there.
    """
    sm = state['sm121']
    host = sm['host']
    if seed_only:
        argv = ['python3', '-c', SM121_SEED_CHECK, '-', arm['slot'], arm['instance'], sm['native_test'] or '-']
    else:
        check_args = ['-', arm['slot'], arm['instance'], '-', '-', json.dumps([container_name(state['task'], name)]),
                      '-', state['snapshot_container'], '-']
        script = f'REMOTE_CHECK = {REMOTE_CHECK!r}\n' + SM121_CHECK
        argv = ['python3', '-c', script, arm['slot'], arm['instance'], state['task'], sm['native_test'] or '-',
                json.dumps(sm121_candidates(state)), json.dumps(check_args)]
    try:
        out = ssh(host, shlex.join(argv), timeout=600).stdout
        record = json.loads(out.strip().splitlines()[-1])
    except (subprocess.SubprocessError, json.JSONDecodeError, IndexError) as error:
        detail = (getattr(error, 'stderr', None) or str(error)).strip().splitlines()
        raise ValueError(f'{host}: SM121 check failed: {detail[-1] if detail else error}') from None
    if record.get('error'):
        message = f"{host}: {record['error']}"
        sealed_on = seed_record(arm)
        if record['error'].startswith('no sealed spark-expert slot') and sealed_on and sealed_on != host:
            message += f' (wip.sh sealed this Spark leg on {sealed_on}: use --sm121-host {sealed_on})'
        raise ValueError(message)
    if not seed_only:
        for value in sm['mounts']:
            if not record['stats'][value]['exists']:
                raise ValueError(f'--mount {value!r} does not exist on {host}')
    return record


def sm121_mounts(state, record):
    """--mount values plus existing non-executable data paths in ARGS, on the Spark
    (path_mounts' rule, with the Spark's view of each path)."""
    stats = record['stats']
    covered = [Path(namespace_root()), Path(record['hub']), Path(record['snapshot'])]
    mounts = []
    for value in sm121_candidates(state):
        stat = stats[value]
        explicit = value in state['sm121']['mounts']
        if not explicit and (any(Path(value).is_relative_to(r) for r in IMAGE_ROOTS)
                             or not stat['exists'] or stat['exec']):
            continue
        resolved = Path(stat['resolved'])
        if any(resolved.is_relative_to(c) for c in covered + ([] if explicit else list(IMAGE_ROOTS))):
            continue
        if value not in mounts:
            mounts.append(value)
    return mounts


def sm121_docker_command(state, name, arm, record, remote_out, golden, *, cidfile=None):
    """The raw-mode container on the Spark: the slot's sealed aarch64 artifacts and
    source tree, read-only, in its sealed dev image, one GPU, capped memory."""
    root = Path(record['root'])
    art = root / 'workspace/.cuteafd-wip'
    mode = state['mode']
    mounts = [(art / 'cuteafd', f'{SLOT_BIN}/cuteafd'), (art / 'libcuteafd_native.so', f'{SLOT_LIB}/libcuteafd_native.so')]
    if 'libcuteafd_kernels.so' in record['artifacts']:
        mounts.append((art / 'libcuteafd_kernels.so', f'{SLOT_LIB}/libcuteafd_kernels.so'))
    for kind, target in (('bin-variants', SLOT_BIN), ('lib-variants', SLOT_LIB)):
        for variant in record['variants'].get(kind, ()):
            mounts.append((art / kind / variant, f'{target}/{variant}'))
    for kind in sorted({p.split('/')[0] for p in record['packages']}):
        mounts.append((art / kind, f'{SLOT_LIB}/{kind}'))
    mounts += [(art, SLOT_SHARE), (root / 'workspace/docker/release-entrypoint.sh', ENTRYPOINT),
               (root / 'workspace/third_party/sparkinfer', '/source/third_party/sparkinfer'),
               (namespace_root(), namespace_root()), (root / 'workspace', SOURCE)]
    hub = Path(record['hub'])
    if not hub.is_relative_to(namespace_root()):
        mounts.append((hub, hub))
    mounts += [(p, p) for p in sm121_mounts(state, record)]
    if mode == 'native-test':
        test = record['native_test']['path']
        mounts.append((test, f'{TEST_DIR}/{Path(test).name}'))
    # The Spark's serving identity (release_serving_docker_args: uid, groups, --init, caches).
    cmd = ['docker', 'run', '--rm', '--name', container_name(state['task'], name)]
    if cidfile:
        cmd += ['--cidfile', str(cidfile)]
    cmd += ['--label', f"{WORKER_LABEL}={state['task']}/{name}", *record['serving_args'],
            '--device', 'nvidia.com/gpu=all', '--ipc', 'host', '--ulimit', 'memlock=-1:-1',
            '--security-opt', f"seccomp={record['seccomp']}",
            '--memory', state['sm121']['memory'], '--memory-swap', state['sm121']['memory'], *timed_container(state)]
    for source, target in mounts:
        cmd += ['-v', f'{source}:{target}:ro']
    cmd += ['-v', f'{remote_out}:{OUT}', '-w', SOURCE]
    env = {'PATH': f'{SLOT_BIN}:/usr/local/sbin:/usr/local/bin:/usr/local/cuda/bin:/usr/sbin:/usr/bin:/sbin:/bin',
           'PYTHONPATH': f'/source/third_party/sparkinfer:{SOURCE}/python/reference', 'PYTHONDONTWRITEBYTECODE': '1',
           'CUTEAFD_NATIVE_LIB': f'{SLOT_LIB}/libcuteafd_native.so', 'RUST_LOG': 'info',
           'HF_HOME': namespace_root() + '/hf-home'}
    if 'PROGRAMS.json' in record['artifacts']:
        env['CUTEAFD_PROGRAM_MANIFEST'] = f'{SLOT_SHARE}/PROGRAMS.json'
    env['CUTEAFD_GOLDEN_SNAPSHOT'] = state['snapshot_container']
    env['CUTEAFD_GOLDEN_OUT'] = OUT
    values = placeholder_values(state)
    for key, value in arm['env'].items():
        env[key] = substitute([value], state['snapshot_container'], **values)[0]
    env['CUTEAFD_REFERENCE_IMAGE'] = record['image_id']
    env['CUTEAFD_REFERENCE_IMAGE_SHA256'] = record['image_id']
    for key, value in env.items():
        cmd += ['-e', f'{key}={value}']
    check = (f'mkdir -p "$HOME"; n=$(nvidia-smi -L 2>&1 | grep -c "^GPU "); nvidia-smi -L >&2; '
             f'if [ "$n" -ne 1 ]; then echo "golden-run: GPU access check failed: saw $n of 1 GPUs" >&2; '
             f'exit {GPU_CHECK_EXIT}; fi; exec "$@"')
    program = [f"{TEST_DIR}/{Path(record['native_test']['path']).name}"] if mode == 'native-test' else []
    # Bounded by itself: a killed driver still frees the Spark after the arm's budget.
    cmd += ['--entrypoint', 'timeout', record['image_id'], '--kill-after=30', str(state['timeout'] + 60),
            'bash', '-c', check, 'golden-run', *timed_entrypoint(state), *program, *golden]
    return cmd, env


def _local_sm121_slot_metadata(arm):
    """Read local raptor slot directory metadata (`seed-host`, `spark-nest.json`, `coordinator/META.json`)."""
    slot_dir = cuteafd_paths.builds_root(REPO) / f"wip-{arm['instance']}" / 'slots' / arm['slot']
    if not slot_dir.is_dir():
        return None
    sealed_on = seed_record(arm)
    nest_fingerprint = None
    nest_path = slot_dir / 'spark-nest.json'
    if nest_path.is_file():
        try:
            nest = json.loads(nest_path.read_text(encoding='utf-8'))
        except (OSError, ValueError) as error:
            raise ValueError(f"arm {arm['instance']}:{arm['slot']}: unreadable {nest_path}: {error}") from None
        fp = nest.get('fingerprint') if isinstance(nest, dict) else None
        if isinstance(fp, str) and re.fullmatch(r'[0-9a-f]{64}', fp):
            nest_fingerprint = fp
    coord_source_sha = None
    coord_meta = slot_dir / 'coordinator/META.json'
    if coord_meta.is_file():
        try:
            meta = json.loads(coord_meta.read_text(encoding='utf-8'))
        except (OSError, ValueError) as error:
            raise ValueError(f"arm {arm['instance']}:{arm['slot']}: unreadable {coord_meta}: {error}") from None
        src_sha = meta.get('source_manifest_sha256') if isinstance(meta, dict) else None
        if isinstance(src_sha, str) and re.fullmatch(r'[0-9a-f]{64}', src_sha):
            coord_source_sha = src_sha
    return dict(
        slot_dir=str(slot_dir),
        seed_host=sealed_on,
        nest_fingerprint=nest_fingerprint,
        coord_source_manifest_sha256=coord_source_sha,
    )


def _validate_sm121_pool_native_test(native_test):
    if native_test is not None and not native_test.startswith('/'):
        raise ValueError(
            f'--sm121-host sparks:1 cannot use relative --native-test {native_test!r}: '
            'wip.sh does not distribute WIP_ROOT/build/expert across arbitrary pool Sparks '
            '(pass an absolute path present on every pool Spark, or pin the build seed host with --sm121-host HOST)'
        )


def preflight_sm121_deferred(state, arms):
    """Pre-enqueue validation for `--sm121-host sparks:1` before the target Spark is granted.

    Refuses relative `--native-test` paths up front (since `wip.sh` does not distribute
    `WIP_ROOT/build/expert` across arbitrary pool Sparks) and validates each arm's local slot
    record on raptor. When `seed-host` names a valid GB10 host, probes that sealing host with
    `check_sm121(..., seed_only=True)` to verify ONLY the sealed Spark leg and `--native-test`
    ELF/sha256 without requiring checkpoints or `--mount` paths to exist on the build seed.
    Otherwise records local seal metadata (`spark-nest.json` / `coordinator/META.json`) and
    marks remote host checks as explicitly deferred until grant.
    """
    _validate_sm121_pool_native_test(state['sm121'].get('native_test'))
    records = {}
    local_seals = {}
    probed_hosts = {}
    deferred_arms = []
    for name, arm in arms.items():
        meta = _local_sm121_slot_metadata(arm)
        if meta is None:
            expected_dir = cuteafd_paths.builds_root(REPO) / f"wip-{arm['instance']}" / 'slots' / arm['slot']
            raise ValueError(
                f"arm {name}: no local slot record for {arm['instance']}:{arm['slot']} at {expected_dir} "
                '(cannot preflight --sm121-host sparks:1 before grant; build/seal with ./wip.sh or pass a pinned --sm121-host HOST)'
            )
        sealed_on = meta['seed_host']
        if sealed_on:
            if sealed_on not in SM121_HOSTS:
                raise ValueError(
                    f"arm {name}: invalid seed-host {sealed_on!r} recorded for {arm['instance']}:{arm['slot']}"
                )
            probe_state = {**state, 'sm121': {**state['sm121'], 'host': sealed_on}}
            records[name] = check_sm121(probe_state, name, arm, seed_only=True)
            probed_hosts[name] = sealed_on
        else:
            if not meta['nest_fingerprint'] and not meta['coord_source_manifest_sha256']:
                raise ValueError(
                    f"arm {name}: local slot directory {meta['slot_dir']} has no seed-host, spark-nest.json, "
                    'or coordinator/META.json seal record'
                )
            local_seals[name] = meta
            deferred_arms.append(name)
    state['sm121']['probed_seed_hosts'] = probed_hosts
    state['sm121']['local_seals'] = local_seals
    state['sm121']['remote_preflight_deferred'] = bool(deferred_arms)
    state['sm121']['pre_enqueue_checked'] = True
    return records


def preflight_sm121(state, arms):
    records = {name: check_sm121(state, name, arm) for name, arm in arms.items()}
    has_enqueued = 'slots' in state or bool(state['sm121'].get('pre_enqueue_checked'))
    if not has_enqueued:
        return records
    previous = state.get('slots') or {}
    local_seals = state['sm121'].get('local_seals') or {}
    for name, record in records.items():
        prev_record = previous.get(name)
        local_meta = local_seals.get(name)
        if prev_record is None and local_meta is None:
            raise ValueError(
                f"arm {name}: missing enqueue-time SM121 seal record for {state['sm121']['host']}"
            )
        if prev_record is not None and (record['seal_sha256'], record['artifacts'], (record['native_test'] or {}).get('sha256')) != (
                prev_record['seal_sha256'], prev_record['artifacts'], (prev_record['native_test'] or {}).get('sha256')):
            raise ValueError(f"arm {name}: sealed Spark leg or --native-test on {state['sm121']['host']} changed since enqueue")
        if local_meta is not None:
            checked_any = False
            if local_meta.get('nest_fingerprint'):
                checked_any = True
                if record['seal_sha256'] != local_meta['nest_fingerprint']:
                    raise ValueError(
                        f"arm {name}: sealed Spark leg on {state['sm121']['host']} changed since enqueue "
                        '(seal_sha256 differs from local spark-nest.json fingerprint)'
                    )
            if local_meta.get('coord_source_manifest_sha256'):
                checked_any = True
                if record.get('source_manifest_sha256') != local_meta['coord_source_manifest_sha256']:
                    raise ValueError(
                        f"arm {name}: sealed Spark leg on {state['sm121']['host']} source manifest differs "
                        'from local coordinator/META.json'
                    )
            if not checked_any:
                raise ValueError(
                    f"arm {name}: empty local enqueue-time SM121 seal record for {state['sm121']['host']}"
                )
    return records


def copy_back(host, remote, local):
    """The run's {out} from the Spark into the raptor arm directory."""
    source = subprocess.Popen(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', host,
                               shlex.join(['tar', '-C', remote, '-cf', '-', '.'])], stdout=subprocess.PIPE)
    try:
        sink = subprocess.run(['tar', '-C', str(local), '-xf', '-'], stdin=source.stdout, capture_output=True, timeout=3600)
    finally:
        source.stdout.close()
        code = source.wait(timeout=60)
    if code or sink.returncode:
        return f'could not copy {host}:{remote} back (ssh {code}, tar {sink.returncode})'
    return None


def enclosing_lease_missing(state, env=None):
    """Return concrete or counted locks/hosts required by `state` that are missing from enclosing lease env.

    Accepts concrete Spark locks matching the requested Spark hosts as well as
    legacy `sparks` and counted pool specs (`sparks:N`, `gpu:N`); never infers
    full 4-Spark ownership from a partial grant.
    """
    held = hwlock.held_locks(env)
    if state.get('sm121'):
        host = state['sm121'].get('host')
        if host is None and state['sm121'].get('pool_spec') == 'sparks:1':
            return hwlock.locks_cover_layout(held, spark_count=1)
        if host not in hwlock.LAN_SEEDS:
            return hwlock.locks_cover_layout(held, spark_hosts=(host,))
        return hwlock.locks_cover_layout(held, extra_locks=state['locks'])
    gpus = state.get('gpus') or ()
    gpu_count = state.get('gpu_count') if not gpus else None
    sparks = state.get('sparks')
    spark_hosts = sparks['hosts'] if (sparks and sparks.get('hosts')) else ()
    spark_count = sparks.get('requested_count') if (sparks and not sparks.get('hosts')) else None
    return hwlock.locks_cover_layout(
        held,
        gpus=gpus,
        gpu_count=gpu_count,
        spark_hosts=spark_hosts,
        spark_count=spark_count,
    )


def _refresh_spark_substitutions(state, arms):
    sparks = state.get('sparks')
    if not sparks:
        return
    values = placeholder_values(state)
    container_path = state['snapshot_container']
    for arm in arms.values():
        run_args(state, arm)
        for value in arm['env'].values():
            substitute([value], container_path, **values)
    sparks['resolved_args'] = substitute(sparks['args'], container_path, **values)
    sparks['resolved_env'] = {
        name: {k: substitute([v], container_path, **values)[0]
               for k, v in {**sparks['env'], **sparks['arm_env'][name]}.items()}
        for name in arms
    }
    sparks['core_view_args'] = {name: worker_core_view_args(state, name, arm) for name, arm in arms.items()}
    for name, arm in arms.items():
        validate_spark_consistency(state, name, arm)
    if state['mode'] == 'golden':
        for name, arm in arms.items():
            validate_golden_arm_args(state, name, arm)


def bind_granted_resources(state, arms, grant=None, *, env=None, from_hold=False):
    """Bind dynamic counted pool grants (`sparks:N`, `gpu:N`, `--sm121-host sparks:1`) to concrete resources.

    When `grant` is provided (or `from_hold=True`), extracts concrete members strictly from the
    `--ready-file` JSON via `hwlock.granted_spark_hosts` / `hwlock.granted_gpu_devices` and enforces
    exact counts fail-closed. When running under an enclosing lease (`from_hold=False`, `grant=None`),
    binds from `hwlock.leased_spark_hosts(env)` / `hwlock.leased_gpu_devices(env)` fail-closed.
    """
    state.setdefault('requested_locks', list(state['locks']))
    deferred_gpus = bool(not state.get('sm121') and not state.get('gpus') and state.get('gpu_count'))
    sparks = state.get('sparks')
    deferred_sparks = bool(sparks and sparks.get('hosts') is None)
    sm121 = state.get('sm121')
    deferred_sm121 = bool(sm121 and sm121.get('host') is None)
    needs_binding = deferred_gpus or deferred_sparks or deferred_sm121

    if needs_binding and from_hold and grant is None:
        raise ValueError(f'counted pool lock grant payload missing for {",".join(state["locks"])}')

    # 1. Deferred GPUs (`--gpus gpu:N`).
    if deferred_gpus:
        need_gpus = int(state['gpu_count'])
        if grant is not None:
            devices = hwlock.granted_gpu_devices(grant, expected_count=need_gpus)
        else:
            leased = hwlock.leased_gpu_devices(env) or []
            if len(leased) < need_gpus:
                raise ValueError(
                    f'enclosing lease exposes {len(leased)} GPU device(s) ({leased!r}), '
                    f'fewer than required gpu:{need_gpus}'
                )
            devices = list(leased[:need_gpus])
        if len(devices) != need_gpus or len(set(devices)) != need_gpus or any(g not in (0, 1) for g in devices):
            raise ValueError(f'invalid granted GPU devices for gpu:{need_gpus}: {devices!r}')
        state['gpus'] = sorted(devices)

    # 2. Deferred Sparks (`--sparks N` / `--sparks sparks:N` / `--spark-hosts sparks:N`).
    if deferred_sparks:
        need_sparks = int(sparks['requested_count'])
        if grant is not None:
            granted_hosts = hwlock.granted_spark_hosts(grant, expected_count=need_sparks)
        else:
            leased_hosts = hwlock.leased_spark_hosts(env) or []
            if len(leased_hosts) < need_sparks:
                raise ValueError(
                    f'enclosing lease exposes {len(leased_hosts)} Spark host(s) ({leased_hosts!r}), '
                    f'fewer than required sparks:{need_sparks}'
                )
            granted_hosts = list(leased_hosts[:need_sparks])
        validated = parse_hosts(','.join(granted_hosts), flag='--sparks')
        if len(validated) != need_sparks:
            raise ValueError(
                f'expected {need_sparks} granted serving Spark host(s), got {len(validated)} ({validated!r})'
            )
        lanes = spark_lanes(sparks['config_path'], validated)
        sparks['hosts'] = validated
        sparks['lanes'] = lanes
        sparks['peers_csv'] = ','.join(f"{lane}:{sparks['port']}" for lane in lanes)
        _refresh_spark_substitutions(state, arms)

    # 3. Deferred SM121 host (`--sm121-host sparks:1`).
    if deferred_sm121:
        if grant is not None:
            granted_hosts = hwlock.granted_spark_hosts(grant, expected_count=1)
        else:
            leased_hosts = hwlock.leased_spark_hosts(env) or []
            if len(leased_hosts) < 1:
                raise ValueError('enclosing lease exposes no Spark host for --sm121-host sparks:1')
            granted_hosts = list(leased_hosts[:1])
        validated = parse_hosts(','.join(granted_hosts), flag='--sm121-host')
        if len(validated) != 1:
            raise ValueError(f'expected 1 granted Spark host for --sm121-host sparks:1, got {validated!r}')
        sm121['host'] = validated[0]

    # 4. Record concrete granted locks for provenance.
    if grant is not None:
        has_locks = isinstance(grant, dict) and any(k in grant for k in ('granted_locks', 'resources', 'locks'))
        if needs_binding or has_locks:
            concrete = hwlock._grant_concrete_locks(grant)
            state['granted_locks'] = list(concrete)
            state['locks'] = list(concrete)
    else:
        held = hwlock.held_locks(env)
        if held:
            state['granted_locks'] = list(held)
            if any(':' in tok for tok in state['locks']):
                # Provenance-only for an already-held enclosing lease (written to plan.json/summary.md,
                # never passed to hwlock.hold/release): keep concrete bound hosts per Review #5344
                # instead of collapsing a partial Spark subset to legacy `sparks` via _pinned_spark_lock.
                if state.get('sm121'):
                    host = state['sm121']['host']
                    bound = [host, f'{host}-gpu'] if host in hwlock.LAN_SEEDS else [host]
                    state['locks'] = hwlock.canonical(bound)
                else:
                    bound_hosts = list(state['sparks']['hosts']) if state.get('sparks') else []
                    bound = [
                        *(f'gpu{g}' for g in state['gpus']),
                        *bound_hosts,
                        *(f'{h}-gpu' for h in bound_hosts if h in hwlock.LAN_SEEDS and f'{h}-gpu' in held),
                    ]
                    state['locks'] = hwlock.canonical(bound)
    return state


def ensure_rtx_power_mode(state):
    """Verify floating 600 W mode unless a healthy tracked live sibling holds 425 W on another card."""
    try:
        rtx_power_lock.ensure_floating()
    except rtx_power_lock.PowerLockDriftError as exc:
        msg = str(exc)
        if (
            len(state.get('gpus') or ()) == 1
            and not state.get('timing')
            and 'with 0 live power-lock holders' not in msg
            and 'with 0 power-lock holders' not in msg
        ):
            st = rtx_power_lock.status(reap_dead=False, include_live=True)
            if st.get('locked') and st.get('healthy'):
                raw_holders = st.get('holders', ())
                live_holders = []
                boot_id = pid_ns = hostname = None
                for h in raw_holders:
                    if isinstance(h, dict) and 'pid' in h and 'boot_id' in h:
                        if boot_id is None:
                            boot_id = rtx_power_lock.read_boot_id()
                            pid_ns = rtx_power_lock.read_pid_ns()
                            hostname = rtx_power_lock.read_hostname()
                        if not rtx_power_lock._inspect_holder_liveness(h, boot_id, pid_ns, hostname)[0]:
                            continue
                    live_holders.append(h['holder_id'])
                if live_holders:
                    print(
                        f"golden-run: note: sibling active {rtx_power_lock.LOCK_WATTS} W RTX power lock held by "
                        f"{', '.join(live_holders)}; proceeding on single GPU {state['gpus'][0]} without modifying gpu-powerd",
                        file=sys.stderr,
                    )
                    state['sibling_power_lock'] = {'holders': live_holders, 'watts': rtx_power_lock.LOCK_WATTS}
                    return
        raise


def require_exclusive_parent(locks, *, spark_hosts=()):
    """A lock name alone cannot distinguish a shared build slot from an exclusive seed."""
    ticket = os.environ.get('PEERSWARM_RESOURCE_TICKET', '')
    hint = f'timed Spark run needs a verified enclosing --exclusive lease for {",".join(locks)} or no outer locks'
    if not re.fullmatch(r'[1-9][0-9]*', ticket):
        raise ValueError(hint)
    try:
        result = run([hwlock.peerswarm_bin(), '--root', str(hwlock.repo_root()), '--json', 'resource', 'status'],
                     timeout=30)
        resources = {row['name']: row for row in json.loads(result.stdout)['resources']}
        # resource exec owns the ticket while its command (possibly wrapped
        # in a shell) runs. Reject ticket IDs belonging to unrelated processes.
        parents = set()
        pid = os.getppid()
        while pid > 1 and pid not in parents:
            parents.add(pid)
            pid = int(Path(f'/proc/{pid}/stat').read_bytes().rsplit(b')', 1)[-1].split()[1])
        check_locks = []
        for lock in locks:
            if lock == 'sparks' and 'sparks' not in resources:
                targets = [h for h in spark_hosts if h in hwlock.LEGACY_SPARK_HOSTS] or list(hwlock.LEGACY_SPARK_HOSTS)
                check_locks.extend(targets)
            else:
                check_locks.append(lock)
        for lock in check_locks:
            row = resources[lock]
            holder, = row['holders']
            if (str(holder['seq']) != ticket or holder['pid'] not in parents or holder['exclusive'] is not True
                    or row['capacity'] < 1 or sorted(holder['slots']) != list(range(row['capacity']))):
                raise ValueError(f'ticket {ticket} does not exclusively hold {lock} for this process')
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError, IndexError) as error:
        raise ValueError(f'{hint} ({error})') from error


def timed_memory(hosts, limits, samples=None):
    # The serving planner already sampled each worker unless an explicit cap
    # replaced the measurement. Raw commands get no serving attic credit.
    serving_sample = samples is not None
    samples = spark_plan.validate_samples(samples if serving_sample else spark_plan.sample(REPO, hosts), hosts)
    if any(row['cached'] for row in samples):
        raise ValueError('Spark timing requires fresh idle memory measurements')
    available = [row['bytes'] + (row['carveout_bytes'] if serving_sample else 0) for row in samples]
    return [spark_timing.check_memory(host, free, budgets)
            for host, free, budgets in zip(hosts, available, limits, strict=True)]


def run_arm_sm121(state, name, repeat, arms):
    arm, record = arms[name], state['slots'][name]
    host = state['sm121'].get('host')
    if not host:
        raise ValueError('SM121 host must be bound from the granted lease before running')
    out_dir = Path(state['root']) / name / f'r{repeat}'
    out_dir.mkdir(parents=True, exist_ok=False)
    remote_out = f"{record['scratch']}/{name}/r{repeat}"
    remote_cidfile = f"{remote_out}.cid"
    golden = run_args(state, arm)
    cmd, env = sm121_docker_command(state, name, arm, record, remote_out, golden, cidfile=remote_cidfile)
    container = container_name(state['task'], name)
    native = record['native_test'] or {}
    rec = dict(arm=name, repeat=repeat, argv=cmd, golden=golden, container=container, mode=state['mode'],
               host=host, host_gpu=record['gpu'], compute_cap=record['compute_cap'],
               native_test=native.get('path'), native_test_sha256=native.get('sha256'), fixtures=None, workers=[],
               image=record['image'], image_id=record['image_id'], sealed_image_id=record['sealed_image_id'],
               toolchain=record['toolchain'], image_tags=[], seal_sha256=record['seal_sha256'],
               artifact_manifest_sha256=record['artifact_manifest_sha256'], slot=f"{arm['instance']}:{arm['slot']}",
               slot_root=f"{host}:{record['root']}", source_commit=record.get('source_commit'),
               source_dirty=record.get('source_dirty'),
               source_manifest_sha256=record['source_manifest_sha256'], env=env, arm_env=arm['env'],
               arm_args=arm['args'], gpus=[], memory=state['sm121']['memory'], locks=state['locks'],
               snapshot=state['snapshot'], timeout_s=state['timeout'], power_before=None, power_samples={})
    if state.get('timing'):
        memory = state['sm121']['memory']
        shift = {'k': 10, 'm': 20, 'g': 30}.get(memory[-1], 0)
        host_cap = int(memory.rstrip('kmg')) << shift
        rec['timing_memory'] = timed_memory([host], [[host_cap, *state['timing']['cuda_bytes']]])
    print(f"golden-run: {name} r{repeat} on {host} -> {out_dir}", flush=True)
    started = time.time()
    code, problem, proc, timed_out = None, None, None, False
    with open(out_dir / 'log', 'w') as log:
        try:
            # Fresh, ours: Docker would create a missing bind source as root.
            ssh(host, shlex.join(['bash', '-c', 'rm -rf -- "$1" "$2" && mkdir -p -- "$1"', 'mk',
                                  remote_out, remote_cidfile]), timeout=120)
            proc = subprocess.Popen(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', host, shlex.join(cmd)],
                                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            code = proc.wait(timeout=state['timeout'])
        except subprocess.TimeoutExpired:
            problem, timed_out = f"timed out after {state['timeout']} s", True
        except subprocess.SubprocessError as error:
            problem = f'{host}: {error}'
        finally:
            if proc is not None and proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
            # A dead ssh client does not stop the remote container: remove it (ours only).
            removal = teardown_worker(host, container, f"{state['task']}/{name}", out_dir / 'teardown.log')
            copied = copy_back(host, remote_out, out_dir) if proc is not None else None
            problem = '; '.join(filter(None, [problem, removal, copied])) or None
    if code == 255 and problem is None:
        problem = f'ssh to {host} failed'
    if code == GPU_CHECK_EXIT:
        problem = 'GPU access check failed inside the container'
    elif code == 0 and problem is None and state['mode'] == 'native-test':
        problem = test_verdict(out_dir / 'log')
    exit_code = code if problem is None else 124 if timed_out else code if code not in (None, 0) else 1
    finished = time.time()
    container_id = None
    oomd_result = None
    if exit_code != 0 and not timed_out:
        container_id, oomd_result = query_remote_oomd_kills(host, started, finished, cidfile=remote_cidfile)
        oom_note = append_oom_diagnostic(
            out_dir / 'log', exit_code, oomd_result, container_id=container_id, timed_out=False,
        )
        if oom_note:
            problem = '; '.join(filter(None, [problem, oom_note]))
    rec.update(started=started, seconds=round(finished - started, 1), exit=exit_code, problem=problem)
    if container_id:
        rec['container_id'] = container_id
    if oomd_result is not None and oomd_result['matched']:
        rec['oomd_kills'] = oomd_result['matched']
    elif exit_code == SIGKILL_EXIT and not timed_out and oomd_result is None:
        rec['oomd_check'] = 'unavailable'
    (out_dir / 'exit').write_text(f"{rec['exit']}\n")
    (out_dir / 'argv.json').write_text(json.dumps(rec, indent=2) + '\n')
    return rec


def remove_sm121_scratch(state):
    """The Spark-side run scratch (outputs already copied back); never the task's other files."""
    scratch = {r['scratch'] for r in (state.get('slots') or {}).values() if r.get('scratch')}
    for path in scratch:
        if Path(path).name != SM121_SCRATCH:
            continue
        try:
            ssh(state['sm121']['host'], shlex.join(['bash', '-c', 'rm -rf -- "$1" && rmdir --ignore-fail-on-non-empty -- "$(dirname "$1")"',
                                                    'rm', path]), timeout=300, check=False)
        except subprocess.SubprocessError:
            pass


WORKER_STATE = ('n={name}; if docker logs "$n" 2>&1 | grep -qF {marker}; then echo ready; '
                'elif [ "$(docker inspect -f {{{{.State.Running}}}} "$n" 2>/dev/null)" = true ]; then echo starting; '
                'else echo exited; fi')
WORKER_TEARDOWN = ('n={name}; docker container inspect "$n" >/dev/null 2>&1 || exit 0; '
                   'l=$(docker inspect -f \'{{{{index .Config.Labels "{label}"}}}}\' "$n"); '
                   '[ "$l" = {value} ] || {{ echo "refusing to remove foreign container $n ($l)" >&2; exit 3; }}; '
                   'docker logs -t "$n" 2>&1; docker rm -f "$n" >/dev/null; '
                   '! docker container inspect "$n" >/dev/null 2>&1')


def start_worker(host, cmd):
    res = ssh(host, shlex.join(cmd), timeout=180)
    for line in reversed((res.stdout or '').splitlines()):
        cand = line.strip()
        if CID_HEX.fullmatch(cand):
            return cand
    return None


def worker_state(host, name):
    try:
        out = ssh(host, WORKER_STATE.format(name=shlex.quote(name), marker=shlex.quote(WORKER_READY)), timeout=60).stdout
    except subprocess.SubprocessError:
        return 'unknown'
    return out.strip() or 'unknown'


def teardown_worker(host, name, label, log):
    """Save the worker's log and remove it (only with our label). Returns a problem or None."""
    command = WORKER_TEARDOWN.format(name=shlex.quote(name), label=WORKER_LABEL, value=shlex.quote(label))
    for attempt in range(3):
        try:
            proc = ssh(host, command, timeout=180, check=False)
        except subprocess.SubprocessError as error:
            problem = f'{host}: worker teardown failed: {error}'
            continue
        if proc.stdout:
            Path(log).write_text(proc.stdout)
        if proc.returncode == 0:
            return None
        problem = f'{host}: worker {name} not removed: {proc.stderr.strip() or proc.returncode}'
        if proc.returncode == 3:
            return problem
    return problem


def start_workers(state, arm, records, out_dir, *, worker_cids=None):
    """Start every rank, then wait for all to be ready; raises on exit or timeout.

    Populates worker_cids ({host: [64-hex cid, ...]}) as each rank starts so
    post-failure diagnostics retain launched worker CIDs even if readiness fails.
    """
    cids_by_host = worker_cids if worker_cids is not None else {}
    hosts = state['sparks'].get('hosts')
    if not hosts:
        raise ValueError('Spark pool hosts must be bound from the granted lease before starting workers')
    for rank, host in enumerate(hosts):
        print(f'golden-run: starting expert rank {rank} on {host}', flush=True)
        cid = start_worker(host, worker_command(state, arm, rank, records[host]))
        if cid:
            cids_by_host.setdefault(host, []).append(cid)
    deadline = time.monotonic() + state['sparks']['ready_timeout']
    pending = dict(enumerate(hosts))
    while pending:
        for rank, host in list(pending.items()):
            status = worker_state(host, worker_name(state['task'], arm, rank))
            if status == 'ready':
                del pending[rank]
            elif status == 'exited':
                raise RuntimeError(f'expert rank {rank} on {host} exited before readiness '
                                   f'(log: {out_dir}/workers/{host}.log)')
        if not pending:
            break
        if time.monotonic() >= deadline:
            raise RuntimeError(f"expert ranks {sorted(pending)} not ready after {state['sparks']['ready_timeout']} s")
        time.sleep(state['sparks']['poll_s'])
    print(f"golden-run: {len(hosts)} expert ranks ready", flush=True)
    return cids_by_host


def stop_workers(state, arm, out_dir):
    workers = Path(out_dir) / 'workers'
    workers.mkdir(parents=True, exist_ok=True)
    problems = []
    for rank, host in enumerate(state['sparks']['hosts']):
        problem = teardown_worker(host, worker_name(state['task'], arm, rank), f"{state['task']}/{arm}",
                                  workers / f'{host}.log')
        if problem:
            problems.append(problem)
    return problems


# --------------------------------------------------------------------------- checkpoint

def hub_root():
    default = Path(namespace_root()) / 'hf-home/hub' if os.environ.get('CUTEAFD_NAMESPACE_ROOT') else Path.home() / '.cache/huggingface/hub'
    return Path(os.environ.get('CUTEAFD_HF_HUB', default)).resolve()


def checkpoint_config(snapshot):
    # Match the loader's plain view, including consolidated Mistral snapshots.
    config = Path(snapshot) / 'config.json'
    params = Path(snapshot) / 'params.json'
    return config if config.is_file() or not params.is_file() else params


def resolve_model(model, hub=None):
    """(host snapshot dir, container path, extra read-only mounts)."""
    hub = hub or hub_root()
    path = Path(model).expanduser()
    if not path.is_absolute():
        repo_id, _, revision = model.partition('@')
        if repo_id.count('/') != 1:
            raise ValueError(f'--model {model!r} is neither a snapshot directory nor ORG/NAME[@REVISION]')
        root = hub / ('models--' + repo_id.replace('/', '--'))
        if not revision:
            ref = root / 'refs/main'
            if not ref.is_file():
                raise ValueError(f'{repo_id}: no {ref}; pass the snapshot directory')
            revision = ref.read_text().strip()
        path = root / 'snapshots' / revision
    path = path.resolve()
    if not checkpoint_config(path).is_file():
        raise ValueError(f'{path} has no config.json or params.json')
    if path.is_relative_to(namespace_root()):
        return path, str(path), []
    return path, str(path), [str(path)]


def vocab_size(snapshot):
    path = checkpoint_config(snapshot)
    config = json.loads(path.read_text())
    for scope in (config, config.get('text_config') or {}, config.get('language_config') or {}):
        if isinstance(scope.get('vocab_size'), int):
            return scope['vocab_size']
    raise ValueError(f'{path} has no vocab_size; pass --vocab')


IMAGE_ROOTS = (Path('/usr'), Path('/bin'), Path('/sbin'), Path('/lib'), Path('/lib64'),
               Path('/opt'), Path('/etc'), Path(SOURCE))


def path_mounts(args, covered):
    """Existing non-executable host data paths in ARGS, outside image and already-mounted paths."""
    mounts = []
    for arg in args:
        value = arg.split('=', 1)[1] if arg.startswith('--') and '=' in arg else arg
        if not value.startswith('/') or value.startswith(OUT) or '{' in value:
            continue
        path = Path(value)
        if any(path.is_relative_to(r) for r in IMAGE_ROOTS):
            continue
        if not path.exists() or (path.is_file() and os.access(path, os.X_OK)):
            continue
        resolved = path.resolve()
        if any(resolved.is_relative_to(c) for c in covered + list(IMAGE_ROOTS)):
            continue
        if str(path) not in mounts:
            mounts.append(str(path))
    return mounts


def resolve_mounts(values, covered):
    """Caller-requested read-only host mounts (--mount PATH)."""
    mounts = []
    for value in values:
        path = Path(value).expanduser()
        if not path.is_absolute() or not path.exists():
            raise ValueError(f'--mount {value!r} is not an existing absolute host path')
        if any(path.resolve().is_relative_to(c) for c in covered):
            continue
        if str(path) not in mounts:
            mounts.append(str(path))
    return mounts


# --------------------------------------------------------------------------- slot

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        while chunk := handle.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def verify_slot(arm):
    """Seal (META/FINGERPRINT, source and artifact manifests, as wip-cards'
    slot_check), then every listed artifact's own sha256. Returns the record."""
    probe = {'instance': arm['instance'], 'slot': arm['slot']}
    if arm.get('root'):
        probe['root'] = arm['root']
    meta = json.loads(cards.slot_check(probe, 'raptor'))
    source = meta.get('seal_source', '')
    if not source.startswith('host:'):
        raise ValueError(f"{arm['instance']}:{arm['slot']}: slot is readable only inside its container ({source}); "
                         'rebuild it with ./wip.sh as the host user')
    root = Path(source[5:])
    artifacts = root / 'workspace/.cuteafd-wip'
    listed = {}
    for line in (artifacts / 'ARTIFACT_SHA256SUMS').read_text().splitlines():
        if line.strip():
            digest, name = line.split(None, 1)
            listed[name.strip().removeprefix('./')] = digest
    for name in ('cuteafd', 'libcuteafd_native.so', 'PROGRAMS.json'):
        if name not in listed:
            raise ValueError(f'{root}: ARTIFACT_SHA256SUMS does not list {name}')
    for name, digest in listed.items():
        if sha256_file(artifacts / name) != digest:
            raise ValueError(f'{root}: {name} does not match ARTIFACT_SHA256SUMS')
    for relative in ('workspace/docker/release-entrypoint.sh', 'workspace/third_party/sparkinfer'):
        if not (root / relative).exists():
            raise ValueError(f'{root}: slot lacks {relative}')
    identity = {}
    try:
        identity = json.loads((root / 'workspace/BUILD_IDENTITY.json').read_text())
    except (OSError, json.JSONDecodeError):
        pass
    image_id = meta.get('base_image_id')
    if not image_id:
        raise ValueError(f'{root}: META.json has no base_image_id')
    return dict(instance=arm['instance'], slot=arm['slot'], root=str(root), seal_sha256=meta['seal_sha256'],
                artifact_manifest_sha256=meta['artifact_manifest_sha256'], artifacts=listed,
                packages=(meta.get('contents') or {}).get('packages'), image=meta.get('base_image'),
                image_id=image_id, source_commit=identity.get('commit'), source_dirty=identity.get('dirty'),
                sparkinfer_revision=meta.get('sparkinfer_revision'), wip_root=meta.get('wip_root'),
                source_manifest_sha256=meta['source_manifest_sha256'])


def verify_sparkinfer(slot):
    workspace = Path(slot['root']) / 'workspace'
    run([sys.executable, str(workspace / 'scripts/build/verify-sparkinfer-source.py'),
         '--source', str(workspace / 'third_party/sparkinfer'),
         '--lock', str(workspace / 'third_party/sparkinfer.lock.json')])


def image_record(image_id):
    try:
        info = json.loads(run(['docker', 'image', 'inspect', image_id]).stdout)[0]
    except (subprocess.SubprocessError, IndexError, json.JSONDecodeError):
        raise ValueError(f'dev image {image_id} is missing (scripts/build/build-dev-images.sh, or rebuild the slot)') from None
    if info['Id'] != image_id:
        raise ValueError(f'dev image {image_id} resolved to {info["Id"]}')
    return dict(id=info['Id'], tags=info.get('RepoTags') or [])


def container_exists(name):
    names = run(['docker', 'ps', '-a', '--format', '{{.Names}}']).stdout.split()
    return name in names


def sealed_help(slot, subcommand):
    """Ask the exact sealed executable, without GPUs, networking or a hardware lease."""
    art = Path(slot['root']) / 'workspace/.cuteafd-wip'
    result = run(['docker', 'run', '--rm', '--network', 'none',
                  '--user', f'{os.getuid()}:{os.getgid()}',
                  '-e', 'LD_LIBRARY_PATH=/opt/cuteafd/lib',
                  '-e', 'COLUMNS=240', '-v', f'{art}:/opt/cuteafd/lib:ro',
                  '--entrypoint', '/usr/bin/timeout', slot['image_id'],
                  '45', '/opt/cuteafd/lib/cuteafd', subcommand, '--help'], timeout=60)
    return ANSI.sub('', result.stdout)


class GoldenCLI(argparse.ArgumentParser):
    def error(self, message):
        # Do not echo argv (tokens and paths can contain private data).
        if message.startswith('unrecognized arguments:'):
            message = 'unrecognized arguments: ' + ', '.join(re.findall(r'--[\w-]+', message))
        raise ValueError(f'sealed golden CLI: {message}')


def cli_from_help(text):
    """Build the option schema from Clap help, including required usage operands."""
    parser = GoldenCLI(add_help=False, allow_abbrev=False)
    defaults = {}
    # Clap wraps descriptions/defaults onto following indented lines.
    entries = list(re.finditer(r'^(?: {6}| {2}-\w, )(--[\w-]+)([^\n]*)', text, re.M))
    for index, match in enumerate(entries):
        flag, declaration = match.groups()
        entry = text[match.start():entries[index + 1].start() if index + 1 < len(entries) else len(text)]
        operand = re.match(r'(?:[ =]|\[=)(<[^>]+>)(\.\.\.)?', declaration)
        optional = declaration.startswith('[=')
        default = re.search(r'\[default: ([^]]+)\]', entry)
        defaults[flag] = default[1] if default else None
        choices = re.search(r'\[possible values: ([^]]+)\]', entry)
        kwargs = {'choices': choices[1].split(', ')} if choices else {}
        if operand:
            parser.add_argument(flag, nargs='?' if optional else '+' if operand[2] else None,
                                required=bool(re.search(re.escape(flag) + r'[ =]<',
                                                       text.split('Options:', 1)[0]))
                                and flag not in ('--native-lib', '--manifest'), **kwargs)
        else:
            parser.add_argument(flag, action='store_true')
    if not parser._actions:
        raise ValueError('sealed golden CLI: no options found in --help')
    for flag in HIDDEN_FLAGS:
        if flag not in defaults:
            parser.add_argument(flag, action='store_true')
    for flag in HIDDEN_OPTIONS:
        if flag not in defaults:
            parser.add_argument(flag)
    return parser, defaults


def validate_golden_cli(state, arm, text):
    """Return the sealed CLI options with this arm's arguments overlaid on its defaults."""
    parser, defaults = cli_from_help(text)
    argv = run_args(state, arm)[1:]
    parsed = vars(parser.parse_args(argv))
    options = defaults.copy()
    options.update({'--' + key.replace('_', '-'): value for key, value in parsed.items() if value is not None})
    for flag in WRITERS:
        value = parsed.get(flag[2:].replace('-', '_'))
        if value is not None and not (value == OUT or value.startswith(OUT + '/')):
            raise ValueError(f'{flag}: write outputs under the arm directory ({flag} {{out}}/NAME)')

    def number(flag):
        value = options.get(flag)
        if value is None:
            return None
        try:
            return int(value)
        except (ValueError, TypeError):
            raise ValueError(f'sealed golden CLI: {flag} must be an integer') from None

    gpu_count = len(state['gpus']) if state.get('gpus') else int(state.get('gpu_count') or 0)
    for flag in ('--device', '--split-device'):
        device = number(flag)
        if device is not None and not 0 <= device < gpu_count:
            raise ValueError(f'{flag} must name a container-visible logical ordinal '
                             f'0..{gpu_count - 1}; the GPU selection option names physical GPUs')
    if state['family'] == 'qwen35' and has_flag(argv, '--exact-head-sweep'):
        flag = '--exact-head-sweep'
        if sum(has_flag([arg], flag) for arg in argv) != 1:
            raise ValueError(f'{flag} may only be used once')
        if not re.fullmatch(r'\+?[0-9]+', options[flag]) or number(flag) not in (64, 128):
            raise ValueError(f'{flag} requires 64 or 128 rows')
        if not options.get('--golden') or options.get('--decode-graphs') == 'false':
            raise ValueError(f'{flag} requires --golden and enabled decode graphs')
        for conflict in ('--check-headers', '--packed-check', '--spec-decode', '--draft',
                         '--mtp-golden', '--split-device'):
            if has_flag(argv, conflict):
                raise ValueError(f'{flag} cannot be used with {conflict}')
        if arm.get('env', {}).get('CUTEAFD_TARGET_HEAD', '').strip() != 'exact':
            raise ValueError(f'{flag} requires CUTEAFD_TARGET_HEAD=exact in the arm environment')
    count = number('--rtx-gpus')
    if count is not None and not 1 <= count <= gpu_count:
        raise ValueError('--rtx-gpus exceeds the container-visible GPU count')
    for flag in ('--prefill-rows', '--prefill-batch-tokens'):
        rows = number(flag)
        if rows == 0 and defaults.get(flag) == '0':
            continue  # This sealed CLI uses zero for automatic prefill resolution.
        if rows is not None and not (64 <= rows <= 4096 and rows % 64 == 0):
            raise ValueError(f'{flag} must be page-aligned (64-row pages), in 64..4096')
        if rows is not None and state['family'] == 'v41' and rows < 256:
            raise ValueError(f'{flag}: V4.1 prefill unit cap must equal its live rows (at least 256)')
    waves = number('--prefill-waves')
    if not (waves == 0 and defaults.get('--prefill-waves') == '0'):
        if waves is not None and not 1 <= waves <= 4:
            raise ValueError('--prefill-waves must be in 1..4')
    return options


def check_flash_next_programs(name, slot, options, env):
    """Both Qwen architectures share qwen4-golden. Only Flash Next uses qwen4_*."""
    source = f"arm {name}: {slot['instance']}:{slot['slot']}"

    def read_object(path):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            raise ValueError(f'{source} cannot read {path}: {error}') from None
        if not isinstance(data, dict):
            raise ValueError(f'{source} expected a JSON object in {path}')
        return data

    config = read_object(checkpoint_config(options['--snapshot']))
    # Match Qwen4Config::from_config, including text-only Flash Next snapshots.
    family = checkpoint_family.family_of(config)
    text = config.get('text_config') or config
    if family == 'qwen4_moe' or (family != 'qwen4' and text.get('model_type') != 'qwen4_exp_text'):
        return

    # Respect the sealed CLI's choices first. When no choices are advertised,
    # also recognize boolish spellings so an enabled feature cannot be skipped.
    def enabled(flag):
        return str(options.get(flag)).strip().lower() in ('true', '1', 'yes', 'on')

    # DecodeRowsSetting accepts auto or a positive integer. Flash Next's
    # DecodeRowSupport caps the request at 128, including intermediate sizes.
    setting = options.get('--decode-rows')
    setting = '64' if setting is None or setting.strip().lower() == 'auto' else setting.strip()
    try:
        rows = int(setting)
        if not re.fullmatch(r'\+?[0-9]+', setting) or not 1 <= rows <= 128:
            raise ValueError
    except ValueError:
        raise ValueError(f'{source} --decode-rows must be auto or an integer in 1..128 for Flash Next') from None

    # FixedProgram sites shared by whole layers and head split. Live rows, PLE
    # and qwen42_* depend on the execution path.
    required = {'qwen4_hc_pre', 'qwen4_hc_post_pre', 'qwen4_hc_post', 'qwen4_router_scores'}
    if options.get('--split-device') is None and 'CUTEAFD_QWEN_SPLIT_DEVICE' not in env:
        required.add('qwen4_shared')  # Head-split layers use qwen42_shared.
    # Mirror qwen4::required_fp8_programs for the selected core, KV and head.
    if enabled('--fp8-decode'):
        decode = 64 if rows <= 64 else 128
        required.update(f'qwen4_{op}_w8_m{cap}' for cap in (decode, 4096)
                        for op in ('gdn', 'attn_projection', 'attn_o'))
        key, _, value = (options.get('--gqa-kv-cache') or 'fp8').partition(':')
        layout = key if not value or key == value else f'{key}_{value}'
        required.add('qwen4_attn_post_c' + ('' if layout == 'bf16' else f'_kv_{layout}'))
    if enabled('--mtp-fp8-head'):
        required.add('qwen4_head_fp8')

    path = Path(slot['root']) / 'workspace/.cuteafd-wip/PROGRAMS.json'
    programs = read_object(path).get('programs')
    if not isinstance(programs, list):
        raise ValueError(f'{source} {path} lacks a programs array')
    missing = required.difference(p['name'] for p in programs if isinstance(p, dict) and isinstance(p.get('name'), str))
    if missing:
        raise ValueError(f"{source} PROGRAMS.json lacks Flash Next "
                         f"programs {', '.join(sorted(missing))}; use a coordinator slot exported with qwen4")


def check_sealed_headers(state, name, arm, slot):
    """Run the sealed golden subcommand with --check-headers inside the sealed image:
    CPU-only (--network none, zero GPUs, zero workers, read-only mounts, ephemeral /out).
    Fails closed if the check fails or cannot run."""
    golden = list(run_args(state, arm))
    if state.get('sparks'):
        golden += spark_plan.policy_args(spark_plan.options(golden), state['sparks']['config'])
    if golden[0] == 'qwen35-golden':
        # The full invocation was validated above. Clap disallows the sweep
        # argument on the CPU-only header probe.
        for index, arg in enumerate(golden[1:], start=1):
            if has_flag([arg], '--exact-head-sweep'):
                del golden[index:index + (1 if '=' in arg else 2)]
                break
    if not has_flag(golden[1:], '--check-headers'):
        golden.append('--check-headers')
    mounts = coordinator_mounts(state, slot, packages=None, fixtures_writable=False)
    env = coordinator_env(state, arm, slot, packages=None)
    identity = state.get('serving_args') or ['--user', f'{os.getuid()}:{os.getgid()}']
    with tempfile.TemporaryDirectory(prefix=f'golden-check-headers-{name}-') as scratch_out:
        cmd = ['docker', 'run', '--rm', '--init', '--network', 'none', *identity,
               '--security-opt', f"seccomp={REPO / 'docker/seccomp-code-bench.json'}"]
        for source, target in mounts:
            cmd += ['-v', f'{source}:{target}:ro']
        cmd += ['-v', f'{scratch_out}:{OUT}']
        for key, value in env.items():
            cmd += ['-e', f'{key}={value}']
        cmd += ['--entrypoint', '/usr/bin/timeout', slot['image_id'], '120', ENTRYPOINT, 'cuteafd', *golden]
        try:
            result = subprocess.run(cmd, check=False, text=True, capture_output=True, timeout=150)
        except (OSError, subprocess.SubprocessError) as error:
            raise ValueError(f'arm {name}: CPU-only --check-headers preflight could not run: {error}') from None
        if result.returncode != 0:
            lines = [line.strip() for line in (result.stderr or result.stdout or '').splitlines() if line.strip()]
            detail = lines[-1] if lines else f'exit {result.returncode}'
            raise ValueError(f'arm {name}: CPU-only --check-headers preflight failed (exit {result.returncode}): {detail}')


def preflight(state, arms, at_grant=True):
    """CPU-only checks, before enqueue and again at grant: every slot sealed and
    unchanged, its image present, no container of ours left over and, with
    --spark-hosts, every Spark's spark-expert slot (see check_spark)."""
    records = {}
    for name, arm in arms.items():
        slot = verify_slot(arm)
        verify_sparkinfer(slot)
        slot['image_record'] = image_record(slot['image_id'])
        if state['mode'] == 'golden' and state.get('sparks') and '--spark-memory-samples' in spark_plan.options(run_args(state, arm)):
            raise ValueError('--spark-memory-samples comes from the Spark measurements')
        if state['mode'] == 'golden':
            options = validate_golden_cli(state, arm, sealed_help(slot, state['golden'][0]))
            if state['family'] == 'qwen4':
                check_flash_next_programs(name, slot, options, arm['env'])
            if '--check-headers' in options:
                check_sealed_headers(state, name, arm, slot)
        if container_exists(container_name(state['task'], name)):
            raise ValueError(f"container {container_name(state['task'], name)} already exists "
                             '(a previous run of this task left it; inspect and docker rm it)')
        if state.get('sparks'):
            if state['sparks'].get('hosts'):
                slot['sparks'] = check_sparks(state, name, slot, at_grant)
            elif at_grant:
                raise ValueError('counted Spark pool hosts must be bound from the lease before at-grant preflight')
        records[name] = slot
    previous = state.get('slots')
    if previous:
        for name, slot in records.items():
            if (slot['seal_sha256'], slot['artifacts']) != (previous[name]['seal_sha256'], previous[name]['artifacts']):
                raise ValueError(f'arm {name}: sealed slot changed since enqueue')
            prev_sparks = previous[name].get('sparks') or {}
            for host, record in (slot.get('sparks') or {}).items():
                before = prev_sparks.get(host)
                if before and (record['seal_sha256'], record['artifacts']) != (before['seal_sha256'], before['artifacts']):
                    raise ValueError(f'arm {name}: sealed spark-expert slot on {host} changed since enqueue')
    return records


def spark_package_files(state, name, slot):
    """The workers' package manifests (identical on every host), written under the
    task for a read-only mount; returns {relative path: sha256}."""
    record = next(iter(slot['sparks'].values()))
    root = Path(state['root']) / name / 'spark-packages'
    digests = {}
    for package, text in sorted(record['packages'].items()):
        path = root / package / 'manifest.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        digests[f'{package}/manifest.json'] = hashlib.sha256(text.encode()).hexdigest()
    root.mkdir(parents=True, exist_ok=True)
    return root, digests


# --------------------------------------------------------------------------- docker

def serving_args():
    """The shared serving identity (uid/gid, groups, USER, HOME, HF_HOME, caches)."""
    script = 'source scripts/lib/release-common.sh; release_serving_docker_args; printf "%s\\0" "${RELEASE_SERVING_ARGS[@]}"'
    out = subprocess.run(['bash', '-c', script], cwd=REPO, check=True, capture_output=True, timeout=60).stdout
    return out.decode().rstrip('\0').split('\0')


def coordinator_mounts(state, slot, packages=None, *, fixtures_writable=False):
    root = Path(slot['root'])
    art = root / 'workspace/.cuteafd-wip'
    mode = state['mode']
    mounts = [(str(art / 'cuteafd'), f'{SLOT_BIN}/cuteafd'),
              (str(art / 'libcuteafd_native.so'), f'{SLOT_LIB}/libcuteafd_native.so')]
    if (art / 'libcuteafd_kernels.so').is_file():
        mounts.append((str(art / 'libcuteafd_kernels.so'), f'{SLOT_LIB}/libcuteafd_kernels.so'))
    for source, target in (('bin-variants', SLOT_BIN), ('lib-variants', SLOT_LIB)):
        variants = art / source
        if variants.is_dir():
            for variant in sorted(variants.iterdir()):
                if variant.is_dir():
                    mounts.append((str(variant), f'{target}/{variant.name}'))
    for package in ('exl3', 'fp8'):
        if (art / package).is_dir():
            mounts.append((str(art / package), f'{SLOT_LIB}/{package}'))
    mounts += [(str(art), SLOT_SHARE),
               (str(root / 'workspace/docker/release-entrypoint.sh'), ENTRYPOINT),
               (str(root / 'workspace/third_party/sparkinfer'), '/source/third_party/sparkinfer'),
               (namespace_root(), namespace_root())]
    mounts += [(p, p) for p in state['extra_mounts']]
    if mode != 'golden':
        mounts.append((str(root / 'workspace'), SOURCE))
    if mode == 'native-test':
        mounts.append((state['native_test'], f"{TEST_DIR}/{Path(state['native_test']).name}"))
    if state.get('fixtures') and not fixtures_writable and Path(state['fixtures']).exists():
        mounts.append((state['fixtures'], state['fixtures']))
    if packages is not None:
        mounts.append((str(packages), SPARK_PACKAGES))
    return mounts


def coordinator_env(state, arm, slot, packages=None):
    mode = state['mode']
    # The sealed program manifest in every mode: family goldens read it from the
    # environment as well as from --manifest.
    env = {'PATH': f'{SLOT_BIN}:/usr/local/sbin:/usr/local/bin:/usr/local/cuda/bin:/usr/sbin:/usr/bin:/sbin:/bin',
           'PYTHONPATH': '/source/third_party/sparkinfer', 'CUTEAFD_NATIVE_LIB': f'{SLOT_LIB}/libcuteafd_native.so',
           'CUTEAFD_PROGRAM_MANIFEST': f'{SLOT_SHARE}/PROGRAMS.json', 'RUST_LOG': 'info',
           'HF_HOME': namespace_root() + '/hf-home'}
    if os.environ.get('CUTEAFD_PUSH_SOCKET'):
        env['CUTEAFD_PUSH_SOCKET'] = os.environ['CUTEAFD_PUSH_SOCKET']
    if mode != 'golden':
        env.update(PYTHONPATH=f'/source/third_party/sparkinfer:{SOURCE}/python/reference',
                   PYTHONDONTWRITEBYTECODE='1')
    env['CUTEAFD_GOLDEN_SNAPSHOT'] = state['snapshot_container']
    env['CUTEAFD_GOLDEN_OUT'] = OUT
    if state.get('fixtures'):
        env['CUTEAFD_GOLDEN_FIXTURES'] = state['fixtures']
    if state.get('sparks'):
        sparks = state['sparks']
        if sparks.get('hosts') is not None:
            env.update(CUTEAFD_GOLDEN_PEERS=sparks['peers_csv'], CUTEAFD_GOLDEN_SPARK_WORLD=str(len(sparks['hosts'])),
                       CUTEAFD_GOLDEN_SPARK_HOSTS=','.join(sparks['hosts']))
        else:
            env.update(CUTEAFD_GOLDEN_PEERS=sparks['preview_peers_csv'],
                       CUTEAFD_GOLDEN_SPARK_WORLD=str(sparks['requested_count']))
        if sparks['layers']:
            env['CUTEAFD_GOLDEN_EXPERT_LAYERS'] = ','.join(map(str, sparks['layers']))
        if packages is not None:
            env['CUTEAFD_GOLDEN_SPARK_PACKAGES'] = SPARK_PACKAGES
        env.update({k: os.environ[k] for k in RDMA_ENV if os.environ.get(k)})
        env['CUTEAFD_SPARK_ADMISSION_TIMEOUT_SECONDS'] = str(sparks['ready_timeout'])
    values = placeholder_values(state)
    for key, value in arm['env'].items():
        env[key] = substitute([value], state['snapshot_container'], **values)[0]
    if mode == 'command' and state.get('sparks'):
        env.pop('CUTEAFD_GOLDEN_SPARK_MEMORY_SAMPLES', None)
        if slot.get('spark_memory_samples') is not None:
            env['CUTEAFD_GOLDEN_SPARK_MEMORY_SAMPLES'] = json.dumps(slot['spark_memory_samples'], separators=(',', ':'))
    # Metadata always describes the sealed image actually launched, not a caller override.
    env['CUTEAFD_REFERENCE_IMAGE'] = slot['image_id']
    env['CUTEAFD_REFERENCE_IMAGE_SHA256'] = slot['image_id']
    return env


def docker_command(state, name, arm, slot, out_dir, golden, packages=None, *, cidfile=None):
    gpus = state['gpus']
    if not gpus:
        raise ValueError('GPU pool devices must be bound from the granted lease before container launch')
    if state.get('sparks') and not state['sparks'].get('hosts'):
        raise ValueError('Spark pool hosts must be bound from the granted lease before container launch')
    mode = state['mode']
    mounts = coordinator_mounts(state, slot, packages=packages, fixtures_writable=bool(state.get('fixtures_writable')))
    cmd = ['docker', 'run', '--rm', '--init', '--name', container_name(state['task'], name)]
    if cidfile:
        cmd += ['--cidfile', str(cidfile)]
    cmd += ['--label', f"cuteafd.golden-run={state['task']}/{name}",
            *state['serving_args'], *cards.cdi_gpu_args(gpus), '--ipc', 'host',
            '--ulimit', 'memlock=-1:-1',
            # The serving coordinator's profile (run-family.sh): mapped Engram/PLE
            # tables gather through io_uring instead of the mmap fallback.
            '--security-opt', f"seccomp={REPO / 'docker/seccomp-code-bench.json'}"]
    if state.get('memory'):  # cap the coordinator container's host memory, swap equally
        cmd += ['--memory', str(state['memory']), '--memory-swap', str(state['memory'])]
    if state.get('sparks') or state.get('rdma'):
        cmd += ['--network', 'host', '--device=/dev/infiniband']
    for source, target in mounts:
        cmd += ['-v', f'{source}:{target}:ro']
    cmd += ['-v', f'{out_dir}:{OUT}']
    if state.get('fixtures_writable'):
        cmd += ['-v', f"{state['fixtures']}:{state['fixtures']}"]
    if mode != 'golden':
        cmd += ['-w', SOURCE]
    env = coordinator_env(state, arm, slot, packages=packages)
    for key, value in env.items():
        cmd += ['-e', f'{key}={value}']
    # The container first proves it sees its GPUs (a systemd daemon-reload on the
    # host strips GPU access silently), then execs the golden through the slot's
    # release entrypoint (library path for the native lib and CuTe runtime).
    check = (f'mkdir -p "$HOME"; n=$(nvidia-smi -L 2>&1 | grep -c "^GPU "); nvidia-smi -L >&2; '
             f'if [ "$n" -ne {len(gpus)} ]; then echo "golden-run: GPU access check failed: '
             f'saw $n of {len(gpus)} GPUs" >&2; exit {GPU_CHECK_EXIT}; fi; exec "$@"')
    program = (['cuteafd'] if mode == 'golden' else
               [f"{TEST_DIR}/{Path(state['native_test']).name}"] if mode == 'native-test' else [])
    cmd += ['--entrypoint', 'bash', slot['image_id'], '-c', check, 'golden-run', ENTRYPOINT, *program, *golden]
    return cmd, env


def remove_container(name):
    """Stop and remove our container; never one without our label."""
    try:
        found = run(['docker', 'ps', '-aq', '--filter', f'name=^{name}$']).stdout.split()
    except subprocess.SubprocessError as error:
        return f'could not list containers: {error}'
    for ident in found:
        labels = json.loads(run(['docker', 'inspect', '-f', '{{json .Config.Labels}}', ident]).stdout or 'null') or {}
        if 'cuteafd.golden-run' not in labels:
            return f'refusing to remove foreign container {name}'
        subprocess.run(['docker', 'rm', '-f', ident], capture_output=True, timeout=120)
    if container_exists(name):
        return f'container {name} is still present'
    return None


# --------------------------------------------------------------------------- power

def governor_summary():
    try:
        state = json.loads(POWER_STATE.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return dict(source=str(POWER_STATE), updated=state.get('updated'), budget_w=state.get('budget_w'),
                reason=state.get('reason'),
                gpus=[dict(index=g.get('index'), limit_w=g.get('limit_w'), max_w=g.get('max_w'),
                           bound=(g.get('plan') or {}).get('bound'), reason=(g.get('plan') or {}).get('reason'))
                      for g in state.get('gpus', [])])


class PowerSampler:
    """nvidia-smi power limit/draw of the arm's GPUs every few seconds while it runs."""

    def __init__(self, gpus, period=POWER_SAMPLE_S):
        self.gpus, self.period, self.samples = gpus, period, []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while True:
            try:
                out = run(['nvidia-smi', '-i', ','.join(map(str, self.gpus)), '--format=csv,noheader,nounits',
                           '--query-gpu=index,power.limit,power.draw'], timeout=20).stdout
                for line in out.splitlines():
                    index, limit, draw = (x.strip() for x in line.split(','))
                    self.samples.append((int(index), float(limit), float(draw)))
            except (OSError, subprocess.SubprocessError, ValueError):
                pass
            if self.stop.wait(self.period):
                return

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=30)

    def summary(self):
        result = {}
        for gpu in self.gpus:
            rows = [(limit, draw) for index, limit, draw in self.samples if index == gpu]
            if rows:
                result[str(gpu)] = dict(samples=len(rows), mean_limit_w=round(sum(r[0] for r in rows) / len(rows), 1),
                                        min_limit_w=min(r[0] for r in rows), max_limit_w=max(r[0] for r in rows),
                                        mean_draw_w=round(sum(r[1] for r in rows) / len(rows), 1),
                                        max_draw_w=max(r[1] for r in rows))
        return result


# --------------------------------------------------------------------------- running

# Per run beyond --timeout (and the Spark workers' ready timeout). A raptor-only
# run starts and removes one local container: measured 2026-11-24 on raptor,
# docker run 0.5-0.7 s, docker rm -f 0.25 s, and the at-grant slot re-check
# (artifact sha256s 0.3 s, SparkInfer tree 0.2 s, sealed --help container
# 1.0 s) about 2 s per arm; 120 s also covers a killed CUDA process releasing a
# full 96 GB card. A run with Spark expert workers (ssh start and per-host
# teardown, 180 s per attempt) or on --sm121-host (remote scratch, teardown and
# copying {out} back over ssh) keeps the old remote allowance.
LOCAL_ARM_SLACK_S = 120
REMOTE_ARM_SLACK_S = 900


def arm_slack(state):
    """Per-run teardown slack: remote only when Spark workers or an SM121 copy-back are involved."""
    return REMOTE_ARM_SLACK_S if state.get('sparks') or state.get('sm121') else LOCAL_ARM_SLACK_S


def turn_max_run(state, runs, args):
    """The lock turn's hwlock --max-run: every run's --timeout, its workers'
    ready timeout and arm_slack, plus the at-grant --preflight."""
    ready = state['sparks']['ready_timeout'] if state.get('sparks') else 0
    return runs * (state['timeout'] + ready + arm_slack(state)) + (args.preflight_timeout if args.preflight else 0)


def run_args(state, arm=None):
    """The golden argv, plus ARM's own --arm-arg tokens appended."""
    return substitute(state['golden'] + (arm or {}).get('args', []), state['snapshot_container'],
                      **placeholder_values(state))


def run_arm(state, name, repeat, arms):
    arm, slot = arms[name], state['slots'][name]
    golden = run_args(state, arm)
    if state.get('sparks'):
        sparks = state['sparks']
        cli = spark_plan.options(golden) if state['mode'] == 'golden' else {}
        config_args = spark_plan.policy_args(cli, sparks['config'])
        policy = spark_plan.options(config_args)
        policy.update((flag, cli[flag]) for flag in spark_plan.SPARK_POLICY if flag in cli)
        if any(value is None for value in policy.values()):
            raise ValueError('Spark memory policy option requires a value')
        samples, budgets = spark_plan.rank_limits(REPO, sparks['hosts'], policy, sparks['memory'])
        slot['spark_memory_samples'] = samples
        slot['spark_policy'] = [token for pair in policy.items() for token in pair]
        for host, budget in zip(sparks['hosts'], budgets):
            slot['sparks'][host].update(worker_budget_bytes=budget, spark_policy=slot['spark_policy'])
        if state['mode'] == 'golden':
            golden += config_args
            if samples is not None:
                golden += ['--spark-memory-samples', json.dumps(samples, separators=(',', ':'))]
    out_dir = Path(state['root']) / name / f'r{repeat}'
    out_dir.mkdir(parents=True, exist_ok=False)
    # Keep the cidfile outside out_dir (which is bind-mounted as /out inside the container).
    cidfile = out_dir.parent / f'.{out_dir.name}.cid'
    cidfile.unlink(missing_ok=True)
    packages, package_digests = spark_package_files(state, name, slot) if state.get('sparks') else (None, None)
    cmd, env = docker_command(state, name, arm, slot, out_dir, golden, packages, cidfile=cidfile)
    workers = [dict(host=host, rank=rank, container=worker_name(state['task'], name, rank),
                    argv=worker_command(state, name, rank, slot['sparks'][host]),
                    worker_budget_bytes=slot['sparks'][host]['worker_budget_bytes'],
                    seal_sha256=slot['sparks'][host]['seal_sha256'], image_id=slot['sparks'][host]['image_id'])
               for rank, host in enumerate(state['sparks']['hosts'])] if state.get('sparks') else []
    record = dict(arm=name, repeat=repeat, argv=cmd, golden=golden, container=container_name(state['task'], name),
                  mode=state['mode'], native_test=state.get('native_test'), native_test_sha256=state.get('native_test_sha256'),
                  fixtures=state.get('fixtures'), workers=workers, spark_packages=package_digests,
                  expert_layers=state['sparks']['layers'] if state.get('sparks') else None,
                  spark_memory_policy=slot.get('spark_policy'),
                  spark_memory_samples=samples if state.get('sparks') else None,
                  image=slot['image'], image_id=slot['image_id'], image_tags=slot['image_record']['tags'],
                  seal_sha256=slot['seal_sha256'], artifact_manifest_sha256=slot['artifact_manifest_sha256'],
                  slot=f"{slot['instance']}:{slot['slot']}", slot_root=slot['root'], source_commit=slot['source_commit'],
                  source_dirty=slot['source_dirty'], env=env, arm_env=arm['env'], arm_args=arm['args'], gpus=state['gpus'],
                  locks=state['locks'], snapshot=state['snapshot'], timeout_s=state['timeout'],
                  power_before=governor_summary(), sibling_power_lock=state.get('sibling_power_lock'))
    if state.get('timing'):
        record['timing_memory'] = timed_memory(sparks['hosts'], [[budget] for budget in budgets], samples)
    print(f"golden-run: {name} r{repeat} -> {out_dir}", flush=True)
    started = time.time()
    code, problem, proc, timed_out, container_id = None, None, None, False, None
    worker_cids = {}
    with open(out_dir / 'log', 'w') as log, PowerSampler(state['gpus']) as sampler:
        try:
            if workers:
                started_workers = time.time()
                start_workers(state, name, slot['sparks'], out_dir, worker_cids=worker_cids)
                record['workers_ready_s'] = round(time.time() - started_workers, 1)
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            code = proc.wait(timeout=state['timeout'])
        except subprocess.TimeoutExpired:
            problem, timed_out = f"timed out after {state['timeout']} s", True
        except (RuntimeError, subprocess.SubprocessError) as error:
            problem = f'expert workers: {error}'
        finally:
            container_id = read_cidfile(cidfile)
            cidfile.unlink(missing_ok=True)
            removal = remove_container(record['container'])
            if proc is not None and proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
            # Workers go before the locks do, whatever happened (logs kept).
            teardown = stop_workers(state, name, out_dir) if workers else []
            problem = '; '.join(filter(None, [problem, removal, *teardown])) or None
    if code == GPU_CHECK_EXIT:
        problem = 'GPU access check failed inside the container'
    elif code == 0 and problem is None and state['mode'] == 'native-test':
        problem = test_verdict(out_dir / 'log')
    # A problem never leaves exit 0: timeouts are 124, other failures keep a nonzero code or become 1.
    exit_code = code if problem is None else 124 if timed_out else code if code not in (None, 0) else 1
    finished = time.time()
    oomd_result = None
    if exit_code != 0 and not timed_out:
        oomd_result = collect_arm_oomd_kills(
            started, finished, container_id=container_id, worker_cids=worker_cids,
        )
        oom_note = append_oom_diagnostic(
            out_dir / 'log', exit_code, oomd_result, container_id=container_id, timed_out=False,
        )
        if oom_note:
            problem = '; '.join(filter(None, [problem, oom_note]))
    record.update(started=started, seconds=round(finished - started, 1), exit=exit_code, problem=problem,
                  power_after=governor_summary(),
                  power_samples=sampler.summary())
    if container_id:
        record['container_id'] = container_id
    if worker_cids:
        record['worker_cids'] = worker_cids
    if oomd_result is not None:
        all_matched = list(dict.fromkeys([*oomd_result.get('matched', ()), *oomd_result.get('worker_matched', ())]))
        if all_matched:
            record['oomd_kills'] = all_matched
        if oomd_result.get('unchecked_hosts'):
            record['oomd_check'] = 'partial'
            record['oomd_unchecked_hosts'] = oomd_result['unchecked_hosts']
    elif exit_code == SIGKILL_EXIT and not timed_out:
        record['oomd_check'] = 'unavailable'
    (out_dir / 'exit').write_text(f"{record['exit']}\n")
    (out_dir / 'argv.json').write_text(json.dumps(record, indent=2) + '\n')
    return record


def read_cidfile(path):
    """Read and validate a 64-hex Docker container ID from a --cidfile."""
    try:
        raw = Path(path).read_text(encoding='utf-8', errors='replace').strip()
    except OSError:
        return None
    return raw if CID_HEX.fullmatch(raw) else None


def is_local_host(host):
    """True when host names this local coordinator host rather than a remote Spark."""
    if not host:
        return True
    name = host.strip().lower()
    if name in ('local', 'localhost', '127.0.0.1'):
        return True
    local = socket.gethostname().strip().lower()
    fqdn = socket.getfqdn().strip().lower()
    return name in {local, local.split('.', 1)[0], fqdn}


def _killed_cgroup_path(line):
    _, sep, after = line.partition('Killed ')
    if not sep:
        return None
    parts = after.split(None, 1)
    return parts[0] if parts else None


def _is_container_cgroup_path(path):
    return (
        '/docker-' in path
        or '/docker/' in path
        or '/libpod-' in path
        or '/cuteafd-containers.slice/' in path
        or path.startswith(('docker-', 'docker/', 'libpod-'))
    )


def _cid_matches_cgroup_path(cid, path):
    return f'docker-{cid}.scope' in path or f'/docker/{cid}' in path or path == f'docker/{cid}'


def partition_oomd_kill_lines(output, container_id=None, *, container_ids=None, worker_container_ids=None,
                              limit=OOMD_MAX_LINES):
    """Split systemd-oomd kill lines into exact scope matches for this arm and unrelated host container kills.

    Never falls back to an unrelated scope when container IDs are known, and never
    causally attributes a kill when no matching container ID is present.
    """
    coord_cids = []
    if container_id and CID_HEX.fullmatch(container_id):
        coord_cids.append(container_id)
    for cid in (container_ids or ()):
        if cid and CID_HEX.fullmatch(cid) and cid not in coord_cids:
            coord_cids.append(cid)
    worker_cids = [
        cid for cid in (worker_container_ids or ())
        if cid and CID_HEX.fullmatch(cid) and cid not in coord_cids
    ]

    matched, worker_matched, other = [], [], []
    for raw in output.splitlines():
        line = raw.strip()
        if not line:
            continue
        killed_path = _killed_cgroup_path(line)
        if not killed_path:
            continue
        clipped = line[:OOMD_MAX_LINE_LEN]
        if any(_cid_matches_cgroup_path(cid, killed_path) for cid in coord_cids):
            matched.append(clipped)
        elif any(_cid_matches_cgroup_path(cid, killed_path) for cid in worker_cids):
            worker_matched.append(clipped)
        elif _is_container_cgroup_path(killed_path):
            other.append(clipped)
    result = {'matched': matched[-limit:], 'other': other[-limit:]}
    if worker_container_ids is not None or worker_matched:
        result['worker_matched'] = worker_matched[-limit:]
    return result


def filter_oomd_kill_lines(output, container_id=None, *, container_ids=None, limit=OOMD_MAX_LINES):
    """Return only exact docker-<cid>.scope matches for causal attribution."""
    return partition_oomd_kill_lines(output, container_id=container_id, container_ids=container_ids,
                                     limit=limit)['matched']


def query_oomd_kills(since_epoch, until_epoch, *, container_id=None, container_ids=None,
                     worker_container_ids=None, journalctl_bin='journalctl', timeout=OOMD_JOURNAL_TIMEOUT_S):
    """Best-effort bounded query for systemd-oomd kills in [since-2s, until+5s].

    Returns None if journalctl could not be run or exited non-zero, otherwise
    {'matched': [...], 'other': [...], ...}.
    """
    since_ts = max(0, int(since_epoch) - 2)
    until_ts = max(since_ts + 1, int(until_epoch) + 5)
    try:
        res = subprocess.run(
            [journalctl_bin, '-u', 'systemd-oomd', '--since', f'@{since_ts}', '--until', f'@{until_ts}',
             '-r', '-n', '128', '--no-pager', '-o', 'short-iso'],
            capture_output=True, text=True, timeout=timeout, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    chronological = '\n'.join(reversed((res.stdout or '').splitlines()))
    return partition_oomd_kill_lines(
        chronological, container_id=container_id, container_ids=container_ids,
        worker_container_ids=worker_container_ids,
    )


REMOTE_OOMD_PROBE = '''
import json, pathlib, re, subprocess, sys
cid_path, since_ts, until_ts = sys.argv[1:4]
cid = None
if cid_path:
    p = pathlib.Path(cid_path)
    raw = p.read_text(encoding="utf-8", errors="replace").strip() if p.is_file() else ""
    p.unlink(missing_ok=True)
    cid = raw if re.fullmatch(r"[0-9a-f]{64}", raw) else None
ok, out = False, ""
try:
    r = subprocess.run(
        ["journalctl", "-u", "systemd-oomd", "--since", f"@{since_ts}", "--until", f"@{until_ts}",
         "-r", "-n", "128", "--no-pager", "-o", "short-iso"],
        capture_output=True, text=True, timeout=5, check=False,
    )
    ok = (r.returncode == 0)
    out = "\\n".join(reversed(r.stdout.splitlines())) if ok else ""
except (OSError, subprocess.SubprocessError):
    pass
print(json.dumps({"container_id": cid, "journal_ok": ok, "stdout": out}))
'''.strip()


def query_remote_oomd_kills(host, since_epoch, until_epoch, *, cidfile=None, container_ids=None,
                            timeout=OOMD_REMOTE_JOURNAL_TIMEOUT_S):
    """Best-effort bounded remote SSH lookup of optional cidfile + systemd-oomd journal on a host.

    Returns (container_id_or_None, oomd_result_or_None), where oomd_result is None
    whenever SSH or remote journalctl failed/was unavailable.
    """
    since_ts = max(0, int(since_epoch) - 2)
    until_ts = max(since_ts + 1, int(until_epoch) + 5)
    remote_cmd = shlex.join(['python3', '-c', REMOTE_OOMD_PROBE, str(cidfile or ''), str(since_ts), str(until_ts)])
    try:
        res = ssh(host, remote_cmd, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError):
        return None, None
    if res.returncode != 0 or not res.stdout.strip():
        return None, None
    try:
        payload = json.loads(res.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return None, None
    cid = payload.get('container_id')
    if not (isinstance(cid, str) and CID_HEX.fullmatch(cid)):
        cid = None
    if not payload.get('journal_ok'):
        return cid, None
    all_cids = list(container_ids or ())
    if cid and cid not in all_cids:
        all_cids.insert(0, cid)
    return cid, partition_oomd_kill_lines(payload.get('stdout') or '', container_ids=all_cids)


def collect_arm_oomd_kills(since_epoch, until_epoch, *, container_id=None, worker_cids=None):
    """Query local (coordinator + local workers) and distinct remote worker hosts for exact-CID oomd kills."""
    local_worker_cids = []
    remote_worker_hosts = {}
    for host, cids in (worker_cids or {}).items():
        valid = [c for c in cids if c and CID_HEX.fullmatch(c)]
        if not valid:
            continue
        if is_local_host(host):
            local_worker_cids.extend(valid)
        else:
            remote_worker_hosts.setdefault(host, []).extend(valid)

    matched, worker_matched, other, unchecked_hosts = [], [], [], []
    any_checked = False

    local_res = query_oomd_kills(
        since_epoch, until_epoch, container_id=container_id, worker_container_ids=local_worker_cids,
    )
    if local_res is None:
        unchecked_hosts.append('local')
    else:
        any_checked = True
        matched.extend(local_res.get('matched', ()))
        worker_matched.extend(local_res.get('worker_matched', ()))
        other.extend(local_res.get('other', ()))

    for host, cids in remote_worker_hosts.items():
        _, remote_res = query_remote_oomd_kills(host, since_epoch, until_epoch, container_ids=cids)
        if remote_res is None:
            unchecked_hosts.append(host)
        else:
            any_checked = True
            worker_matched.extend(remote_res.get('matched', ()))

    if not any_checked:
        return None
    result = {
        'matched': list(dict.fromkeys(matched))[-OOMD_MAX_LINES:],
        'worker_matched': list(dict.fromkeys(worker_matched))[-OOMD_MAX_LINES:],
        'other': list(dict.fromkeys(other))[-OOMD_MAX_LINES:],
    }
    if unchecked_hosts:
        result['unchecked_hosts'] = unchecked_hosts
    return result


def _format_unchecked_hosts_note(unchecked_hosts):
    hosts = ', '.join(unchecked_hosts)
    if all(h != 'local' for h in unchecked_hosts):
        return f'golden-run: note: systemd-oomd journal could not be checked on worker host(s): {hosts}'
    return f'golden-run: note: systemd-oomd journal could not be checked on host(s): {hosts}'


def append_oom_diagnostic(log_path, exit_code, oomd_result, *, container_id=None, timed_out=False):
    """Append exit-137 / systemd-oomd diagnostics to the arm log and stderr.

    oomd_result is None when no journal could be checked, or
    {'matched': [...], 'worker_matched': [...], 'other': [...], ...} when checked.
    """
    if timed_out or exit_code == 0:
        return None
    matched = oomd_result.get('matched', []) if oomd_result is not None else []
    worker_matched = oomd_result.get('worker_matched', []) if oomd_result is not None else []
    other = oomd_result.get('other', []) if oomd_result is not None else []
    unchecked_hosts = oomd_result.get('unchecked_hosts', []) if oomd_result is not None else []
    all_matched = list(dict.fromkeys([*matched, *worker_matched]))
    diag_lines = []
    if exit_code == SIGKILL_EXIT:
        if matched and worker_matched:
            diag_lines.append(
                'golden-run: container exited with 137 (SIGKILL; systemd-oomd killed coordinator and worker container(s) of this arm)'
            )
            diag_lines.extend(f'golden-run: systemd-oomd: {line}' for line in all_matched)
            if unchecked_hosts:
                diag_lines.append(_format_unchecked_hosts_note(unchecked_hosts))
            problem = 'killed by SIGKILL (exit 137; systemd-oomd)'
        elif matched:
            diag_lines.append('golden-run: container exited with 137 (SIGKILL; systemd-oomd killed this container)')
            diag_lines.extend(f'golden-run: systemd-oomd: {line}' for line in matched)
            if unchecked_hosts:
                diag_lines.append(_format_unchecked_hosts_note(unchecked_hosts))
            problem = 'killed by SIGKILL (exit 137; systemd-oomd)'
        elif worker_matched:
            diag_lines.append(
                'golden-run: container exited with 137 (SIGKILL; systemd-oomd killed an expert worker container of this arm)'
            )
            diag_lines.extend(f'golden-run: systemd-oomd: {line}' for line in worker_matched)
            if unchecked_hosts:
                diag_lines.append(_format_unchecked_hosts_note(unchecked_hosts))
            problem = 'killed by SIGKILL (exit 137; worker killed by systemd-oomd)'
        elif oomd_result is None or 'local' in unchecked_hosts:
            diag_lines.append(
                'golden-run: container exited with 137 (SIGKILL; OOM or external kill; systemd-oomd journal could not be checked)'
            )
            remote_unchecked = [h for h in unchecked_hosts if h != 'local']
            if remote_unchecked:
                diag_lines.append(_format_unchecked_hosts_note(remote_unchecked))
            problem = 'killed by SIGKILL (exit 137; OOM or external kill)'
        elif container_id:
            diag_lines.append(
                'golden-run: container exited with 137 (SIGKILL; OOM or external kill; no matching systemd-oomd entry for this container)'
            )
            if unchecked_hosts:
                diag_lines.append(_format_unchecked_hosts_note(unchecked_hosts))
            if other:
                diag_lines.append(
                    'golden-run: note: unrelated host systemd-oomd activity (different scope; not attributed to this container):'
                )
                diag_lines.extend(f'golden-run: systemd-oomd (other scope): {line}' for line in other)
            problem = 'killed by SIGKILL (exit 137; OOM or external kill)'
        else:
            diag_lines.append(
                'golden-run: container exited with 137 (SIGKILL; OOM or external kill; container ID unavailable for exact systemd-oomd attribution)'
            )
            if unchecked_hosts:
                diag_lines.append(_format_unchecked_hosts_note(unchecked_hosts))
            if other:
                diag_lines.append(
                    'golden-run: note: unattributed host systemd-oomd activity (container ID unknown; not attributed to this container):'
                )
                diag_lines.extend(f'golden-run: systemd-oomd (other scope): {line}' for line in other)
            problem = 'killed by SIGKILL (exit 137; OOM or external kill)'
    elif matched and worker_matched:
        diag_lines.append(
            f'golden-run: arm exited with {exit_code} while systemd-oomd killed coordinator and worker container(s) of this arm'
        )
        diag_lines.extend(f'golden-run: systemd-oomd: {line}' for line in all_matched)
        if unchecked_hosts:
            diag_lines.append(_format_unchecked_hosts_note(unchecked_hosts))
        problem = 'systemd-oomd killed arm containers during run'
    elif matched:
        diag_lines.append(
            f'golden-run: container exited with {exit_code} while systemd-oomd killed this container'
        )
        diag_lines.extend(f'golden-run: systemd-oomd: {line}' for line in matched)
        if unchecked_hosts:
            diag_lines.append(_format_unchecked_hosts_note(unchecked_hosts))
        problem = 'systemd-oomd killed this container during run'
    elif worker_matched:
        diag_lines.append(
            f'golden-run: arm exited with {exit_code} after systemd-oomd killed an expert worker container of this arm'
        )
        diag_lines.extend(f'golden-run: systemd-oomd: {line}' for line in worker_matched)
        if unchecked_hosts:
            diag_lines.append(_format_unchecked_hosts_note(unchecked_hosts))
        problem = 'expert worker killed by systemd-oomd'
    else:
        return None
    try:
        with open(log_path, 'a') as log:
            for line in diag_lines:
                log.write(line + '\n')
    except OSError:
        pass
    for line in diag_lines:
        print(line, file=sys.stderr, flush=True)
    return problem


def test_verdict(log):
    """None when the test binary's summaries show tests ran and none failed."""
    try:
        text = ANSI.sub('', Path(log).read_text(errors='replace'))
    except OSError as error:
        return f'no test log: {error}'
    results = TEST_RESULT.findall(text)
    if not results:
        return 'no `test result:` summary in the log'
    if any(int(failed) for _, _, failed in results) or any(status != 'ok' for status, _, _ in results):
        return 'tests failed'
    if not sum(int(passed) for _, passed, _ in results):
        return 'no test ran (filter matched nothing, or the test is ignored without --ignored)'
    return None


def worker_lines(directory, limit=6):
    lines = []
    for log in sorted(Path(directory).glob('*.log')):
        text = ANSI.sub('', log.read_text(errors='replace'))
        ready = [l for l in text.splitlines() if WORKER_READY in l]
        # Error-level lines only: workers log `WARN ... peer closed` when the coordinator exits.
        errors = [l.strip()[:300] for l in text.splitlines()
                  if re.search(r'\bERROR\b|^\S*\s*[Ee]rror:|panicked|NV_ERR|out of memory', l)]
        lines.append(f"{log.stem}: {'ready' if ready else 'NOT ready'}; {len(errors)} error lines")
        lines += [f'  {l}' for l in errors[-limit:]]
    return lines


def key_lines(log, limit=16):
    try:
        text = ANSI.sub('', Path(log).read_text(errors='replace'))
    except OSError:
        return []
    lines = [line.strip() for line in text.splitlines() if KEY_LINE.search(line)]
    return [line[:400] for line in lines[-limit:]]


# --------------------------------------------------------------------------- comparison

def numpy_python():
    git_common = subprocess.run(['git', '-C', str(REPO), 'rev-parse', '--path-format=absolute', '--git-common-dir'],
                                capture_output=True, text=True)
    candidates = [Path(sys.executable), REPO / '.venv/bin/python']
    if git_common.returncode == 0:
        candidates.append(Path(git_common.stdout.strip()).parent / '.venv/bin/python')
    for python in candidates:
        if python.exists() and subprocess.run([str(python), '-c', 'import numpy'], capture_output=True).returncode == 0:
            return [str(python)]
    return None


def logits_files(directory):
    return sorted(str(p.relative_to(directory)) for p in Path(directory).rglob('*logits*.bin') if p.is_file())


def logits_digest_files(directory):
    return {str(p.relative_to(directory)): p for p in Path(directory).rglob('logits-sha256.json') if p.is_file()}


def row_dump_dirs(directory):
    """Relative directories holding a per-row safetensors dump (row-NNNNNNNN.safetensors).

    Kimi and the shared probe write their logits this way: one F32 tensor per
    row plus manifest.jsonl, instead of a single flat `.bin` file.
    """
    return sorted({str(p.parent.relative_to(directory)) for p in Path(directory).rglob('row-*.safetensors')
                   if p.is_file() and ROW_FILE.fullmatch(p.name)})


def bin_token_args(a_path, b_path, vocab):
    """Align scored-only logits rows with their next-token positions."""
    tokens = a_path.parent / 'tokens.bin'
    if a_path.name != 'logits.bin' or not tokens.is_file():
        return []
    rows, remainder = divmod(a_path.stat().st_size, 4 * vocab)
    token_count, token_remainder = divmod(tokens.stat().st_size, 4)
    if remainder or token_remainder or not rows:
        raise ValueError('invalid logits or token byte count for NLL alignment')
    meta = a_path.parent / 'meta.json'
    positions = json.loads(meta.read_text()).get('positions') if meta.is_file() else None
    if positions is None:
        if rows not in (token_count - 1, token_count):
            raise ValueError('scored-only logits require meta.json positions for NLL alignment')
        positions = list(range(1, rows + 1))
    if (not isinstance(positions, list) or len(positions) != rows
            or any(type(p) is not int for p in positions)
            or positions[0] < 1 or positions[-1] > token_count
            or (positions[-1] == token_count and positions[0] != 1)
            or positions != list(range(positions[0], positions[0] + rows))):
        raise ValueError('logits positions must be contiguous next-token indices matching every row')
    other_meta = b_path.parent / 'meta.json'
    if other_meta.is_file():
        other_positions = json.loads(other_meta.read_text()).get('positions')
        if other_positions is not None and other_positions != positions:
            raise ValueError('logits arms have different scored positions')
    other_tokens = b_path.parent / 'tokens.bin'
    if other_tokens.is_file() and other_tokens.read_bytes() != tokens.read_bytes():
        raise ValueError('logits arms have different token sequences')
    return ['--tokens', str(tokens), '--offset', str(positions[0] - 1)]


def check_nemochonk_rows(directory, entry, depth, vocab, prefill_digest):
    """Equal dumps can both be empty or lose the same whole rows."""
    if type(vocab) is not int or vocab <= 0:
        raise ValueError('invalid NemoChonk vocabulary size')
    prompt = entry['id']
    row_bytes = 4 * vocab
    for kind, rows, tokens in (('gen', entry['max_new_tokens'], entry['greedy_tokens']),
                               ('mtp', depth, entry['mtp_draft_ids'])):
        if kind == 'mtp' and not depth:
            if tokens or entry['mtp_logits_file'] is not None:
                raise ValueError(f'{prompt}: unexpected MTP summary at depth zero')
            continue
        name = f'{prompt}_{kind}_logits.bin'
        if (type(rows) is not int or rows <= 0 or not isinstance(tokens, list) or len(tokens) != rows
                or any(type(t) is not int or not 0 <= t < vocab for t in tokens)
                or entry[f'{kind}_logits_file'] != name):
            raise ValueError(f'{name}: invalid NemoChonk row summary')
        dump = directory / name
        if dump.stat().st_size != rows * row_bytes:
            raise ValueError(f'{name}: expected FP32 shape ({rows}, {vocab})')
        if kind == 'gen':
            # run_prompts records the last prefill logits as generation row zero.
            with dump.open('rb') as f:
                if hashlib.sha256(f.read(row_bytes)).hexdigest() != prefill_digest:
                    raise ValueError(f'{name}: first row differs from prefill_logits')


def check_nemochonk_frontiers(directory, files, vocab):
    """Bind every prefill receipt to the prompt dumps written by run_prompts."""
    receipts = logits_digest_files(directory)
    generated = {Path(f.removesuffix('_gen_logits.bin')) for f in files if f.endswith('_gen_logits.bin')}
    draft = {Path(f.removesuffix('_mtp_logits.bin')) for f in files if f.endswith('_mtp_logits.bin')}
    if not receipts:
        raise ValueError('missing NemoChonk prefill frontier receipt')
    if draft and draft != generated:
        raise ValueError('incomplete NemoChonk MTP logits dumps')
    covered = set()
    for name, path in receipts.items():
        receipt = json.loads(path.read_text())
        if not isinstance(receipt, dict) or not receipt:
            raise ValueError(f'{name}: empty or invalid NemoChonk prefill frontier receipt')
        summary = json.loads(path.with_name('summary.json').read_text())
        prompts, ranks, depth = summary['prompts'], summary['ranks'], summary['mtp_depth']
        if type(ranks) is not int or ranks not in (1, 2) or type(depth) is not int or depth < 0:
            raise ValueError(f'{name}: invalid rank count or MTP depth')
        if len(prompts) != len(receipt) or {p['id'] for p in prompts} != receipt.keys():
            raise ValueError(f'{name}: NemoChonk prefill frontier prompts differ from summary')
        # The GDP layer layout is shared by all prompts and ranks.
        blocks = {match[1] for state in receipt.values() if isinstance(state, dict)
                  for key in state if (match := re.fullmatch(r'r[0-9]+_(gdp_b[0-9]+)_(state|conv)', key))}
        if not blocks:
            raise ValueError(f'{name}: missing GDP frontier')
        for entry in prompts:
            prompt = entry['id']
            state = receipt[prompt]
            if not prompt or Path(prompt).name != prompt or not isinstance(state, dict):
                raise ValueError(f'{name}: invalid NemoChonk prompt entry')
            key = Path(name).parent / prompt
            covered.add(key)
            required = {'prefill_logits'}
            for rank in range(ranks):
                required.add(f'r{rank}_dsa_kv_and_indexer')
                required.update(f'r{rank}_{block}_{part}' for block in blocks for part in ('state', 'conv'))
            if depth:
                if key not in draft or state.get('mtp_draft_frontier') != str(entry['prompt_len']):
                    raise ValueError(f'{key}: missing or incorrect MTP frontier or logits dump')
                required.update(('mtp_draft_kv', 'mtp_draft_indexer', 'mtp_draft_pending_sidecar'))
            elif key in draft or any(k.startswith('mtp_draft_') for k in state):
                raise ValueError(f'{key}: unexpected MTP output at depth zero')
            for field in sorted(required):
                digest = state.get(field)
                if not isinstance(digest, str) or not re.fullmatch(r'[0-9a-f]{64}', digest):
                    raise ValueError(f'{key}: missing or invalid {field} digest')
            check_nemochonk_rows(path.parent, entry, depth, vocab, state['prefill_logits'])
    if generated != covered:
        raise ValueError('NemoChonk prefill frontier prompts differ from logits dumps')


def compare_pairs(state, pairs, repeats):
    """Compare saved logits of arm pairs, per repeat, file by file."""
    results = []
    if not pairs:
        return results
    python = numpy_python()
    tool = REPO / 'scripts/bench/compare-logits.py'
    for a, b in pairs:
        for repeat in range(1, repeats + 1):
            da, db = Path(state['root']) / a / f'r{repeat}', Path(state['root']) / b / f'r{repeat}'
            # Older Nano goldens only emitted logits. A wave comparison also
            # requires the pre-proposal GDP, DSA and MTP frontier receipt.
            if state.get('family') == 'nemochonk' and state.get('mode') == 'golden':
                left, right = logits_files(da), logits_files(db)
                if left != right or not any(f.endswith('_gen_logits.bin') for f in left):
                    results.append(dict(a=a, b=b, repeat=repeat, file=None,
                                        error='missing or mismatched NemoChonk logits dumps'))
                    continue
                try:
                    check_nemochonk_frontiers(da, left, state.get('vocab'))
                    check_nemochonk_frontiers(db, right, state.get('vocab'))
                except (OSError, ValueError, TypeError, KeyError) as error:
                    results.append(dict(a=a, b=b, repeat=repeat, file='logits-sha256.json',
                                        error=str(error)))
                    continue
            if state.get('expected_kv_records') is not None:
                receipt = Path(state['root']) / f'kv-record-pair-{a}-{b}-r{repeat}.json'
                receipt.unlink(missing_ok=True)
                try:
                    expected = state['expected_kv_records']
                    raw = (Path(state['root']) / 'kv-record-declaration.json').read_bytes()
                    raw_hash = hashlib.sha256(raw).hexdigest()
                    if raw_hash != state.get('expected_kv_file_sha256'):
                        raise ValueError('original native KV declaration file hash mismatch')
                    if golden_kv_records.expectations(raw, expected, pairs) != expected:
                        raise ValueError('native KV declaration differs from saved plan')
                    hashes = {arm: golden_kv_records.declaration_hash(expected[arm]) for arm in (a, b)}
                    if any(hashes[arm] != state.get('expected_kv_sha256', {}).get(arm) for arm in hashes):
                        raise ValueError('native KV declaration hash mismatch')
                    bins, row_dirs, digests = logits_files(da), row_dump_dirs(da), logits_digest_files(da)
                    if bins != logits_files(db):
                        raise ValueError('native KV pair has different sets of logits files')
                    if row_dirs != row_dump_dirs(db):
                        raise ValueError('native KV pair has different sets of row dump directories')
                    if digests.keys() != logits_digest_files(db).keys():
                        raise ValueError('native KV pair has different sets of digest receipts')
                    outputs = [(path, kind) for paths, kind in ((bins, 'bin'), (row_dirs, 'rows'), (digests, 'digest'))
                               for path in paths]
                    if not outputs:
                        raise ValueError('native KV pair has no reportable output')
                    files, producer_vocab = golden_kv_records.check_pair(state['root'], a, b, repeat, expected, state.get('vocab'), outputs)
                    receipt.write_text(json.dumps(dict(repeat=repeat, baseline=a, candidate=b,
                        vocab=state['vocab'], producer_vocab=producer_vocab, declaration_file_sha256=raw_hash, declaration_sha256=hashes, producer_file_sha256=files,
                        matched_records={arm:expected[arm] for arm in (a,b)}), indent=2) + '\n')
                except (ValueError, OSError) as error:
                    results.append(dict(a=a, b=b, repeat=repeat, file='kv-records.json', error=str(error)))
                    continue
            dumped = False
            files = [f for f in logits_files(da) if (db / f).is_file()]
            for name in files:
                dumped = True
                out = Path(state['root']) / f'compare-{a}-{b}-r{repeat}-{name.replace("/", "_")}.json'
                try:
                    extra = bin_token_args(da / name, db / name, state['vocab'])
                except (ValueError, OSError) as error:
                    results.append(dict(a=a, b=b, repeat=repeat, file=name, error=str(error)))
                    continue
                args = [str(da / name), str(db / name), str(state['vocab']), *extra, '--json', str(out)]
                results.append(compare_one(state, python, tool, args, out, dict(a=a, b=b, repeat=repeat, file=name)))
            # Per-row dumps: each directory of row-NNNNNNNN.safetensors compares as
            # one set, and the tool reports the row holding the largest KL.
            dirs_b = set(row_dump_dirs(db)) if db.is_dir() else set()
            for name in row_dump_dirs(da) if da.is_dir() else []:
                dumped = True
                if name not in dirs_b:
                    results.append(dict(a=a, b=b, repeat=repeat, file=name,
                                        error='row dump present in one arm only'))
                    continue
                out = Path(state['root']) / f'compare-{a}-{b}-r{repeat}-{name.replace("/", "_")}-rows.json'
                args = [str(da / name), str(db / name), '--json', str(out)]
                results.append(compare_one(state, python, tool, args, out, dict(a=a, b=b, repeat=repeat, file=name)))
            # Width/accepted-prefix oracles can retain just a digest receipt
            # rather than a potentially large dump of every F32 row.
            left, right = logits_digest_files(da), logits_digest_files(db)
            for name in sorted(left.keys() | right.keys()):
                dumped = True
                record = dict(a=a, b=b, repeat=repeat, file=name)
                if name not in left or name not in right:
                    results.append(dict(record, error='logit digest receipt present in one arm only'))
                    continue
                try:
                    same = json.loads(left[name].read_text()) == json.loads(right[name].read_text())
                except (OSError, ValueError) as error:
                    results.append(dict(record, error=f'invalid logit digest receipt: {error}'))
                    continue
                results.append(dict(record, path_a=str(left[name]), path_b=str(right[name]), rows=0, byte_identical=same))
            if not dumped:
                results.append(dict(a=a, b=b, repeat=repeat, file=None,
                                    error='no saved logits common to both arms'))
    return results


def compare_one(state, python, tool, args, out, record):
    """Run compare-logits.py once and fold its JSON into a summary row."""
    if python:
        cmd = [*python, str(tool), *args]
    else:  # the dev image has numpy; read-only views of the outputs
        image = state['slots'][record['a']]['image_id']
        cmd = ['docker', 'run', '--rm', '--init', '--network', 'none', '--user', f'{os.getuid()}:{os.getgid()}',
               '-v', f'{tool}:{tool}:ro', '-v', f"{state['root']}:{state['root']}", '--entrypoint',
               'python3', image, str(tool), *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    if proc.returncode or not out.is_file():
        return dict(record, error=(proc.stderr.strip().splitlines() or ['compare failed'])[-1])
    measured = json.loads(out.read_text())
    return dict(measured, **record, path_a=measured['a'], path_b=measured['b'])


def timing_plan(args, arms):
    base = args.spark_timing
    if base is None:
        if args.sm121_cuda_bytes or args.spark_timing_regex is not None:
            raise ValueError('timing options require --spark-timing BASE')
        return None
    if not (args.spark_hosts or getattr(args, 'sparks', None) or args.sm121_host) or base not in arms:
        raise ValueError('--spark-timing needs a named base arm and --sm121-host, --sparks or --spark-hosts')
    if args.fixtures_writable or args.expect_kv_records:
        raise ValueError('Spark timing cannot modify fixtures or add arms to an expected KV manifest')
    if bool(args.sm121_host) != bool(args.sm121_cuda_bytes) or any(n <= 0 for n in args.sm121_cuda_bytes):
        raise ValueError('with --sm121-host declare positive --sm121-cuda-bytes for each resident CUDA worker')
    regex = args.spark_timing_regex if args.spark_timing_regex is not None else r'^SPARK_TIMING_TOTAL=(\S+)$'
    try:
        if re.compile(regex).groups != 1:
            raise ValueError('--spark-timing-regex must have exactly one capture group')
    except re.error as error:
        raise ValueError(f'invalid --spark-timing-regex: {error}') from None
    alias = base + '-check'
    if alias in arms or any(v.partition(':')[0] == alias for v in args.arm_worker_env):
        raise ValueError(f'arm {alias} is reserved for the duplicate base')
    # Share the exact slot, program, args and environment. Only names and
    # writable output directories differ. Copy worker overrides before resolution.
    arms[alias] = arms[base]
    args.arm_worker_env += [alias + v[len(base):] for v in args.arm_worker_env if v.startswith(base + ':')]
    return dict(base=base, alias=alias, regex=regex, cuda_bytes=args.sm121_cuda_bytes,
                cores=spark_timing.CPUSET, limit_percent=spark_timing.BASE_LIMIT_PERCENT)


def timing_verdict(state, records, order):
    plan = state['timing']
    if [(r['arm'], r['repeat']) for r in records] != order or any(r['exit'] for r in records):
        return dict(valid=False, error='incomplete or failed arm')
    totals = {}
    seals = {}
    for r in records:
        if r['arm'] in (plan['base'], plan['alias']):
            identity = (r['slot'], r['seal_sha256'], r['image_id'], r.get('native_test_sha256'),
                        [(w['host'], w['seal_sha256'], w['image_id']) for w in r['workers']])
            if identity != seals.setdefault(r['repeat'], identity):
                return dict(valid=False, error='different sealed artifacts for the two base runs')
        key = r['arm'], r['repeat']
        log = Path(state['root']) / r['arm'] / f"r{r['repeat']}" / 'log'
        matches = re.findall(plan['regex'], ANSI.sub('', log.read_text(errors='replace')), re.MULTILINE)
        try:
            value, = matches
            total = float(value)
            if not math.isfinite(total) or total <= 0:
                raise ValueError
        except ValueError:
            return dict(valid=False, error=f'{log}: expected exactly one positive finite timing metric')
        totals[key] = total
    checks = []
    for name, repeat in order:
        if name == plan['base']:
            check = spark_timing.check_bases(totals[name, repeat], totals[plan['alias'], repeat])
            checks.append(dict(repeat=repeat, **check))
    return dict(valid=bool(checks) and all(c['valid'] for c in checks), checks=checks)


def write_summary(state, records, comparisons):
    if state.get('sm121'):
        sm_host = state['sm121'].get('host') or f"{state['sm121'].get('pool_spec', 'sparks:1')} (not granted)"
        where = (f"SM121 host {sm_host} ({next(iter(state['slots'].values()), {}).get('gpu', 'GB10')}), "
                 f"memory cap {state['sm121']['memory']}")
    else:
        where = f"GPUs {state['gpus']}" if state.get('gpus') else f"GPUs gpu:{state.get('gpu_count', '?')} (not granted)"
    lines = [f"# golden-run {state['task']}", '',
             f"family `{state['family']}`, checkpoint `{state['snapshot']}`, {where}, locks "
             f"{','.join(state['locks'])}", '', f"golden args: `{shlex.join(state['golden'])}`", '',
             '| arm | repeat | exit | seconds | slot | seal | image | env | GPU limit W (mean) |',
             '|---|---|---|---|---|---|---|---|---|']
    for r in records:
        env = ' '.join(f'{k}={v}' for k, v in r['arm_env'].items()) or '-'
        power = ', '.join(f"gpu{g} {p['mean_limit_w']:g}" for g, p in sorted(r['power_samples'].items())) or '-'
        exit_cell = str(r['exit']) + (f" ({r['problem']})" if r['problem'] else '')
        lines.append(f"| {r['arm']} | {r['repeat']} | {exit_cell} | {r['seconds']} | {r['slot']} | "
                     f"{r['seal_sha256'][:12]} | {r['image_id'][7:19]} | {env} | {power} |")
    if state.get('sibling_power_lock'):
        spl = state['sibling_power_lock']
        holders_desc = ', '.join(spl.get('holders') or ()) or 'unknown'
        lines += [
            '',
            f"Power mode: sibling active {spl.get('watts', rtx_power_lock.LOCK_WATTS)} W RTX power lock "
            f"({holders_desc}); single-GPU run proceeded without modifying gpu-powerd "
            f"(not comparable to floating 600 W timing).",
        ]
    if state.get('sparks'):
        sparks = state['sparks']
        if sparks.get('hosts'):
            lines += ['', f"Spark expert ranks: {', '.join(f'{r}={h}' for r, h in enumerate(sparks['hosts']))} "
                      f"(port {sparks['port']}, peers `{sparks['peers_csv']}`), expert layers "
                      f"{','.join(map(str, sparks['layers'])) or 'unspecified'}"]
        else:
            lines += ['', f"Spark expert ranks: requested {sparks.get('pool_spec', 'sparks')} (not granted), "
                      f"expert layers {','.join(map(str, sparks['layers'])) or 'unspecified'}"]
    if state['mode'] != 'golden':
        test = next((r for r in records if r.get('native_test')), None) if state.get('sm121') else state
        lines += ['', f"mode `{state['mode']}`" + (f", test `{test['native_test']}` sha256 "
                                                    f"{test['native_test_sha256'][:12]}" if test and test.get('native_test') else '')]
    for r in records:
        run_dir = Path(state['root']) / r['arm'] / f"r{r['repeat']}"
        lines += ['', f"## {r['arm']} r{r['repeat']} (exit {r['exit']})", '', '```',
                  *(key_lines(run_dir / 'log') or ['(no key lines)']), '```']
        if r.get('oomd_kills'):
            lines += ['', 'systemd-oomd:', '', '```', *r['oomd_kills'], '```']
        if r.get('workers'):
            lines += ['', f"workers (ready after {r.get('workers_ready_s', '-')} s):", '', '```',
                      *(worker_lines(run_dir / 'workers') or ['(no worker logs)']), '```']
    if comparisons:
        lines += ['', '## Logits comparisons', '',
                  'KL and top-1 here are arm-vs-arm numerics drift between two runs of the same fixture, '
                  'not a quality score against a reference: context-only fixture: no quality verdict '
                  '(use the published fidelity set).', '', '| a | b | repeat | file | byte-identical | rows | max abs diff | arm-drift mean KL | arm-drift max KL | arm-drift top-1 | worst row |',
                  '|---|---|---|---|---|---|---|---|---|---|---|']
        for c in comparisons:
            if c.get('error'):
                lines.append(f"| {c['a']} | {c['b']} | {c['repeat']} | {c['file'] or '-'} | error: {c['error']} | | | | | | |")
                continue
            worst = '-' if c['byte_identical'] or not c.get('worst_row') else c['worst_row']
            if not c['rows']:
                lines.append(f"| {c['a']} | {c['b']} | {c['repeat']} | {c['file']} | {c['byte_identical']} | 0 | | | | | {worst} |")
                continue
            lines.append(f"| {c['a']} | {c['b']} | {c['repeat']} | {c['file']} | {c['byte_identical']} | {c['rows']} | "
                         f"{c['max_abs_diff']:.4e} | {c['mean_kl']:.6f} | {c['max_kl']:.6f} | {100 * c['top1_agreement']:.2f}% | {worst} |")
    if state.get('timing'):
        verdict = state['timing_verdict']
        status = 'pass' if verdict['valid'] else 'INCONCLUSIVE'
        lines += ['', f"## Spark timing {status}", '', json.dumps(verdict)]
    text = '\n'.join(lines) + '\n'
    (Path(state['root']) / 'summary.md').write_text(text)
    return text


# --------------------------------------------------------------------------- main

def resolve_fixtures(args, task_root):
    if not args.fixtures:
        if args.fixtures_writable:
            raise ValueError('--fixtures-writable needs --fixtures DIR')
        return None
    path = Path(args.fixtures).expanduser()
    if not path.is_absolute():
        raise ValueError('--fixtures takes an absolute directory')
    path = path.resolve()
    if args.fixtures_writable:
        if args.spark_hosts or getattr(args, 'sparks', None):
            raise ValueError('fixture generation runs GPU-only: drop --sparks / --spark-hosts (the Sparks would idle)')
        if not path.is_relative_to(task_root) or path.is_relative_to(task_root / 'golden') or path == task_root:
            raise ValueError(f'--fixtures-writable directory must be under {task_root}/ and outside golden/')
        subprocess.run([sys.executable, str(REPO / 'scripts/build/assert-build-filesystem.py'), str(task_root.parent)],
                       check=True, capture_output=True, timeout=60)
    elif not path.is_dir():
        raise ValueError(f'--fixtures {path} is not a directory')
    if not re.fullmatch(r'/[A-Za-z0-9._/+-]+', str(path)):
        raise ValueError(f'--fixtures {path}: path characters must be [A-Za-z0-9._/+-]')
    if not args.fixtures_writable:
        check_reference_logits(path)
    return str(path)


def golden_reference_dirs(args):
    """The --golden DIR values after `--` (the reference a family golden scores against)."""
    dirs = []
    for i, arg in enumerate(args):
        flag, sep, value = arg.partition('=')
        if flag == '--golden':
            value = value if sep else (args[i + 1] if i + 1 < len(args) else '')
            if value.startswith('/') and '{' not in value:
                dirs.append(Path(value))
    return dirs


REFERENCE_CHUNK = 1 << 24


def check_reference_logits(directory):
    """Refuse a legacy golden reference (tokens.bin + [T, vocab] F32 logits.bin) whose
    logits carry no information: all zero, a constant row, or non-finite (#2719).

    A KL against an all-zero reference is a number about the engine alone (8.95 for
    GLM 5.3), so the run must not reach the hardware queue. Reads the file once in
    bounded chunks; a directory without that pair (a fidelity set, a fresh dump) passes.
    """
    directory = Path(directory)
    logits, tokens = directory / 'logits.bin', directory / 'tokens.bin'
    if not (logits.is_file() and tokens.is_file()):
        return
    rows, size = tokens.stat().st_size // 4, logits.stat().st_size
    if rows == 0 or size == 0 or size % (rows * 4):
        raise ValueError(f'golden reference {logits}: {size} bytes are not [{rows} tokens, vocab] F32 rows')
    vocab = size // (rows * 4)
    # Stdlib only (the host python3 has no numpy). Per row: a constant row is its
    # first value repeated (one bytes compare); a non-finite value makes the row's
    # float64 sum non-finite (F32 magnitudes cannot overflow a double sum).
    import array
    row_bytes = vocab * 4
    per_chunk = max(1, REFERENCE_CHUNK // row_bytes)
    zero = bytes(row_bytes)
    with logits.open('rb') as handle:
        for first in range(0, rows, per_chunk):
            block = handle.read(min(per_chunk, rows - first) * row_bytes)
            for offset in range(0, len(block), row_bytes):
                row, data = first + offset // row_bytes, block[offset:offset + row_bytes]
                values = array.array('f')
                values.frombytes(data)
                if sys.byteorder != 'little':
                    values.byteswap()
                if not math.isfinite(sum(values)):
                    column = next(i for i, v in enumerate(values) if not math.isfinite(v))
                    raise ValueError(f'golden reference {logits}: row {row} column {column} is non-finite '
                                     f'({values[column]}); regenerate it from the family reference golden.py')
                if data == data[:4] * vocab:
                    if row == 0 and data == zero and handle.read().strip(b'\0') == b'' \
                            and block.strip(b'\0') == b'':
                        raise ValueError(f'golden reference {logits}: all {rows} x {vocab} logits are zero (a '
                                         'shape-only placeholder); no reference logits for this fixture. '
                                         'Regenerate it from the family reference golden.py (#2719)')
                    raise ValueError(f'golden reference {logits}: row {row} is constant (every logit is '
                                     f'{values[0]}), so KL and top-1 against it carry no information; '
                                     'regenerate it from the family reference golden.py (#2719)')


def build_state(args, arms):
    task_root = cuteafd_paths.builds_root(REPO) / args.task
    snapshot, container_path, extra = resolve_model(args.model)
    hub = hub_root()
    sparks = None
    raw_sparks_arg = getattr(args, 'sparks', None)
    if raw_sparks_arg and args.spark_hosts:
        raise ValueError('use either --sparks or --spark-hosts, not both')
    if raw_sparks_arg or args.spark_hosts:
        if raw_sparks_arg:
            spark_spec = parse_spark_spec(raw_sparks_arg, flag='--sparks', allow_bare_count=True)
        else:
            spark_spec = parse_spark_spec(args.spark_hosts, flag='--spark-hosts', allow_bare_count=False)
        if args.worker_ready_timeout < 1:
            raise ValueError('--worker-ready-timeout must be positive seconds')
        if not 1 <= args.expert_port <= 65535:
            raise ValueError('--expert-port out of range')
        if args.worker_memory_bytes is not None and args.worker_memory_bytes <= 0:
            raise ValueError('--worker-memory-bytes must be positive')
        if any(token.split('=', 1)[0] in {'--device-budget-bytes', '--spark-memory-samples', *spark_plan.SPARK_POLICY}
               for token in args.worker_arg):
            raise ValueError('pass Spark memory policy through --config or golden arguments')
        config_path = args.config or str(REPO / 'cuteafd.config')
        if spark_spec['mode'] == 'pinned':
            hosts = spark_spec['hosts']
            lanes = spark_lanes(config_path, hosts)
            peers_csv = ','.join(f'{lane}:{args.expert_port}' for lane in lanes)
            preview_peers_csv = peers_csv
        else:
            hosts = None
            lanes = None
            peers_csv = None
            preview_lanes = validate_spark_pool_config(config_path, spark_spec['count'])
            preview_peers_csv = ','.join(f'{lane}:{args.expert_port}' for lane in preview_lanes)
        policy = cards.config(args.config) if args.config else {}
        worker_env = {}
        for value in args.worker_env:
            key, val = parse_env(value)
            worker_env[key] = val
        arm_worker_env = {name: {} for name in arms}
        for value in args.arm_worker_env:
            name, sep, setting = value.partition(':')
            if not sep or name not in arms:
                raise ValueError(f'--arm-worker-env {value!r} names no arm (ARM:KEY=VALUE)')
            key, val = parse_env(setting)
            arm_worker_env[name][key] = val
        sparks = dict(hosts=hosts, lanes=lanes, port=args.expert_port,
                      requested_count=spark_spec['count'], pool_spec=spark_spec['lock_spec'],
                      config_path=config_path,
                      seed=build_seed(config_path),
                      peers_csv=peers_csv, preview_peers_csv=preview_peers_csv,
                      layers=parse_layers(args.expert_layers) if args.expert_layers else [],
                      env=worker_env, arm_env=arm_worker_env, args=list(args.worker_arg),
                      config={key: policy[key] for key in spark_plan.SPARK_POLICY.values() if key in policy},
                      memory=args.worker_memory_bytes,
                      ready_timeout=args.worker_ready_timeout, poll_s=args.worker_poll)
    elif args.expert_layers or args.worker_env or args.arm_worker_env or args.worker_arg or args.worker_memory_bytes is not None:
        raise ValueError('--expert-layers, --worker-env, --arm-worker-env, --worker-arg and --worker-memory-bytes need --sparks or --spark-hosts')
    mode = 'native-test' if args.native_test else 'command' if args.command else 'golden'
    if args.sm121_host:
        return build_sm121_state(args, arms, task_root, snapshot, container_path, hub, mode)
    if mode == 'golden' and snapshot.is_relative_to(namespace_root()) and not (args.rdma or sparks):
        raise ValueError('SparkNest snapshots require push loading: add --rdma (host network and verbs)')
    if mode == 'golden':
        golden = golden_args(args.family, args.golden, sparks=sparks is not None)
        for directory in golden_reference_dirs(args.golden):
            check_reference_logits(directory)
    else:
        golden = list(args.golden)
    native_test = native_digest = None
    if args.native_test:
        test = Path(args.native_test).expanduser()
        if not test.is_absolute() or not test.is_file() or not os.access(test, os.X_OK):
            raise ValueError(f'--native-test {args.native_test} is not an executable file (an absolute path)')
        native_test, native_digest = str(test.resolve()), sha256_file(test)
    fixtures = resolve_fixtures(args, task_root)
    if not hub.is_relative_to(namespace_root()):
        extra = [str(hub)] + [path for path in extra if not Path(path).is_relative_to(hub)]
    covered = [hub, Path(namespace_root()), snapshot] + ([Path(fixtures)] if fixtures else [])
    explicit = resolve_mounts(getattr(args, 'mount', ()), covered + [Path(p) for p in extra])
    extra_mounts = extra + explicit + path_mounts(golden, covered + [Path(p) for p in extra + explicit])
    gpu_count = None
    if args.gpus:
        gpu_spec = parse_gpu_spec(args.gpus)
        if gpu_spec['mode'] == 'pinned':
            resolved_gpus = gpu_spec['gpus']
            gpu_count = len(resolved_gpus)
        else:
            resolved_gpus = []
            gpu_count = gpu_spec['count']
    else:
        leased_gpus = hwlock.leased_gpu_devices()
        resolved_gpus = sorted({g for g in leased_gpus if g in (0, 1)}) if leased_gpus else parse_gpus('0,1')
        gpu_count = len(resolved_gpus)
    state = dict(task=args.task, family=args.family, root=str(task_root / 'golden'),
                 gpus=resolved_gpus, gpu_count=gpu_count, memory=args.memory_bytes,
                 snapshot=str(snapshot), snapshot_container=container_path, hub=str(hub), timeout=args.timeout,
                 golden=golden, extra_mounts=extra_mounts,
                 mode=mode, native_test=native_test, native_test_sha256=native_digest, fixtures=fixtures,
                 fixtures_writable=bool(args.fixtures_writable), sparks=sparks,
                 rdma=bool(args.rdma), power_lock=bool(args.power_lock))
    state['locks'] = locks_for(
        state['gpus'],
        sparks['hosts'] if (sparks and sparks['hosts'] is not None) else (),
        spark_count=sparks['requested_count'] if (sparks and sparks['hosts'] is None) else None,
        gpu_count=gpu_count if not state['gpus'] else None,
    )
    state['vocab'] = args.vocab or (vocab_size(snapshot) if args.compare_logits else None)
    values = placeholder_values(state)
    for arm in arms.values():
        run_args(state, arm)  # every placeholder resolves, per arm
    for arm in arms.values():
        for value in arm['env'].values():
            substitute([value], container_path, **values)
    if sparks:
        _refresh_spark_substitutions(state, arms)
    elif mode == 'golden':
        for name, arm in arms.items():
            validate_golden_arm_args(state, name, arm)
    return state


def build_sm121_state(args, arms, task_root, snapshot, container_path, hub, mode):
    """--sm121-host: a raw mode on one Spark GPU from each arm's sealed Spark leg."""
    raw_host = args.sm121_host
    locks = sm121_locks(raw_host)
    if mode == 'golden':
        raise ValueError('--sm121-host runs --native-test or --command (family goldens need the coordinator)')
    raptor_only = ('gpus', 'sparks', 'spark_hosts', 'rdma', 'fixtures', 'expert_layers', 'worker_env', 'arm_worker_env',
                   'worker_arg', 'worker_memory_bytes', 'power_lock')
    conflicts = ['--' + key.replace('_', '-') for key in raptor_only if getattr(args, key, None) not in (None, False, [])]
    if conflicts:
        raise ValueError(f'--sm121-host runs on one Spark GPU alone: drop {", ".join(conflicts)}')
    native_test = args.native_test
    if native_test is not None and (not native_test or '\n' in native_test):
        raise ValueError('--native-test needs a path (absolute on the Spark, or relative to its WIP build/expert tree)')
    pool_spec = 'sparks:1' if raw_host == 'sparks:1' else None
    bound_host = None if pool_spec else raw_host
    if pool_spec == 'sparks:1':
        _validate_sm121_pool_native_test(native_test)
    for value in args.mount:
        if not value.startswith('/') or '{' in value:
            raise ValueError(f'--mount {value!r} is not an absolute host path')
    golden = list(args.golden)
    state = dict(task=args.task, family=args.family, root=str(task_root / 'golden'), gpus=[], gpu_count=0, memory=None,
                 snapshot=str(snapshot), snapshot_container=container_path, hub=str(hub), timeout=args.timeout,
                 golden=golden, extra_mounts=[], mode=mode, native_test=native_test, native_test_sha256=None,
                 fixtures=None, fixtures_writable=False, sparks=None, rdma=False, locks=locks,
                 sm121=dict(host=bound_host, pool_spec=pool_spec, memory=sm121_memory(args.memory_bytes),
                            native_test=native_test, mounts=list(dict.fromkeys(args.mount))))
    state['vocab'] = args.vocab or (vocab_size(snapshot) if args.compare_logits else None)
    for arm in arms.values():
        run_args(state, arm)
        for value in arm['env'].values():
            substitute([value], container_path, **placeholder_values(state))
    return state


def parse_pairs(values, arms):
    pairs = []
    for value in values:
        a, sep, b = value.partition(':')
        if not sep or a not in arms or b not in arms or a == b:
            raise ValueError(f'--compare-logits {value!r} needs two different arms (A:B)')
        pairs.append((a, b))
    return pairs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--task', required=True, help="output under <cache root>/builds/TASK/golden")
    parser.add_argument('--family', required=True, choices=sorted(SUBCOMMANDS),
                        help='family (its golden subcommand; raw-only families need --native-test/--command)')
    parser.add_argument('--model', required=True, help='HF id (ORG/NAME[@REV]) or snapshot directory; {snapshot} in ARGS')
    parser.add_argument('--arm', action='append', default=[], metavar='NAME=WIP_INSTANCE:SLOT')
    parser.add_argument('--arm-env', action='append', default=[], metavar='ARM:KEY=VALUE')
    parser.add_argument('--arm-arg', action='append', default=[], metavar='ARM:TOKEN',
                        help='one extra argv token appended for that arm only (repeatable, in order)')
    parser.add_argument('--env', action='append', default=[], metavar='KEY=VALUE', help='environment for every arm')
    parser.add_argument('--gpus', help='raptor GPUs: physical indices (0, 1, 0,1) or counted pool (gpu:1, gpu:2; default leased or 0,1)')
    parser.add_argument('--power-lock', action='store_true',
                        help='hold the shared reference-counted 425 W RTX power lock (scripts/hw/rtx_power_lock.py) across the raptor run')
    parser.add_argument('--spark-timing', metavar='BASE', help='timed Spark session with a duplicate of arm BASE')
    parser.add_argument('--spark-timing-regex', metavar='REGEX', help='capture one positive timing total per arm')
    parser.add_argument('--sm121-cuda-bytes', type=int, metavar='N', action='append', default=[],
                        help='CUDA budget in addition to the Docker cap, once per concurrent --sm121-host worker')
    parser.add_argument('--sm121-host', metavar='HOST|sparks:1', help='run --native-test/--command on one Spark\'s GB10 GPU '
                        '(SM121) from the arm\'s sealed Spark leg instead of raptor: sparks:1 (any free serving Spark), '
                        'or a pinned GB10 Spark (kakapo, cassowary, ostrich..moa)')
    raw = parser.add_mutually_exclusive_group()
    raw.add_argument('--native-test', metavar='EXE', help='run this test executable (built in the coordinator dev '
                     'image from the slot commit; with pinned --sm121-host HOST an aarch64 one on that host, '
                     'absolute or relative to its Spark build tree; with --sm121-host sparks:1 an absolute path '
                     'present on every pool Spark) with ARGS instead of a golden subcommand')
    raw.add_argument('--command', action='store_true', help='run ARGS verbatim in the slot source tree')
    parser.add_argument('--fixtures', metavar='DIR', help='fixture directory, mounted at its own path; {fixtures}')
    parser.add_argument('--fixtures-writable', action='store_true',
                        help='mount --fixtures writable (a GPU-only fixture-generation run under the task)')
    parser.add_argument('--mount', action='append', default=[], metavar='PATH',
                        help='mount an existing absolute host path read-only at the same path (repeatable)')
    parser.add_argument('--rdma', action='store_true',
                        help='host networking and /dev/infiniband without Sparks (same-host verbs loopback)')
    parser.add_argument('--sparks', metavar='N|sparks:N|H1,H2,...',
                        help='start real expert workers: prefer a count (2, 4, sparks:2) to acquire counted pool locks '
                             'and bind granted hosts dynamically, or explicit pinned hostnames (ostrich,emu)')
    parser.add_argument('--spark-hosts', metavar='H1,H2,...|sparks:N',
                        help='start real expert workers (explicit pinned hostnames in rank order, or sparks:N)')
    parser.add_argument('--expert-layers', metavar='LIST', help='expert layers the run exercises (e.g. 3 or 3,5-7); '
                        'CUTEAFD_GOLDEN_EXPERT_LAYERS and {expert_layers}')
    parser.add_argument('--expert-port', type=int, default=DEFAULT_EXPERT_PORT)
    parser.add_argument('--worker-env', action='append', default=[], metavar='KEY=VALUE', help='worker environment')
    parser.add_argument('--arm-worker-env', action='append', default=[], metavar='ARM:KEY=VALUE',
                        help='worker environment for one arm (repeatable; over --worker-env)')
    parser.add_argument('--worker-arg', action='append', default=[], metavar='ARG',
                        help='extra expertd-native argument (repeatable; e.g. --worker-arg=--exl3-schedule)')
    parser.add_argument('--memory-bytes', type=int, metavar='N',
                        help='host memory cap for the coordinator container (docker --memory/--memory-swap); with '
                        '--sm121-host the Spark container\'s cap (default CUTEAFD_DEV_MEMORY, else 16g)')
    parser.add_argument('--worker-memory-bytes', type=int, metavar='N',
                        help='container memory cap per worker (docker --memory/--memory-swap); above the device budget')
    parser.add_argument('--worker-ready-timeout', type=int, default=1500, help='seconds for worker bootstrap and coordinator model admission')
    parser.add_argument('--worker-poll', type=float, default=5.0, help=argparse.SUPPRESS)
    parser.add_argument('--config',
                        help='serving config with Spark hosts, lanes and optional memory policy; by default cuteafd.config supplies topology only')
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--no-interleave', action='store_true', help='keep arm order on every repeat')
    parser.add_argument('--timeout', type=int, default=3600, help='seconds per arm (default 3600)')
    parser.add_argument('--wait', type=float, default=float(os.environ.get('CUTEAFD_HW_LOCK_WAIT_S', 21600)))
    parser.add_argument('--preflight', default='', help='shell check before enqueue and at grant (as hwlock)')
    parser.add_argument('--preflight-timeout', type=float, default=300)
    parser.add_argument('--preflight-at-grant', action='store_true',
                        help='run --preflight only once the locks are granted (free-memory floors and the like)')
    parser.add_argument('--compare-logits', action='append', default=[], metavar='A:B')
    parser.add_argument('--expect-kv-records', type=Path, metavar='JSON',
                        help="preregister each arm's full ordered KV owner manifest for a native golden pair")
    parser.add_argument('--require-identical', action='store_true',
                        help='exit 1 unless every --compare-logits pair is byte-identical (comparisons are otherwise report-only)')
    parser.add_argument('--vocab', type=int, help='logits row width (default: the checkpoint vocab_size)')
    parser.add_argument('--overwrite', action='store_true', help='replace an earlier golden/ of this task')
    parser.add_argument('--dry-run', action='store_true', help='run the checks, report locks and worker core-view args, take no locks')
    parser.add_argument('--preflight-only', action='store_true', help='run the CPU checks and exit (0 = pass)')
    parser.add_argument('golden', nargs=argparse.REMAINDER, help='-- GOLDEN ARGS (verbatim, after the subcommand)')
    args = parser.parse_args(argv)
    if args.golden[:1] == ['--']:
        args.golden = args.golden[1:]
    try:
        if not NAME.fullmatch(args.task) or args.repeats < 1 or args.timeout < 1:
            raise ValueError('invalid --task, --repeats or --timeout')
        if not args.golden and not args.native_test:
            raise ValueError('missing args after --')
        arms = parse_arms(args.arm)
        if not arms:
            raise ValueError('at least one --arm is required')
        apply_env(arms, args.env, args.arm_env)
        for value in args.arm_arg:
            name, sep, token = value.partition(':')
            if not sep or name not in arms or not token or '\n' in token:
                raise ValueError(f'--arm-arg {value!r} names no arm (ARM:TOKEN)')
            arms[name]['args'].append(token)
        pairs = parse_pairs(args.compare_logits, arms)
        timing = timing_plan(args, arms)
        state = build_state(args, arms)
        if timing:
            state['timing'] = timing
        if args.expect_kv_records is not None:
            if state['mode'] != 'golden' or state.get('fixtures_writable'):
                raise ValueError('KV record pairing needs native coordinator goldens and read-only fixtures')
            declaration_bytes = args.expect_kv_records.read_bytes()
            expected = golden_kv_records.expectations(declaration_bytes, arms, pairs)
            state['vocab_source'] = '--vocab' if args.vocab else str(checkpoint_config(state['snapshot']))
            state['expected_kv_file_sha256'] = hashlib.sha256(declaration_bytes).hexdigest()
            state['expected_kv_records'] = expected
            state['expected_kv_sha256'] = {arm: golden_kv_records.declaration_hash(record) for arm, record in expected.items()}
        for name in arms:
            if len(container_name(args.task, name)) > 128:
                raise ValueError('task and arm names make a container name over 128 characters')
        if state.get('sm121'):
            state['slots'] = preflight_sm121(state, arms) if state['sm121'].get('host') else preflight_sm121_deferred(state, arms)
        else:
            state['serving_args'] = serving_args()
            state['slots'] = preflight(state, arms, at_grant=False)
        if not args.preflight_at_grant:
            hwlock.check_preflight(args.preflight, args.preflight_timeout)
    except (ValueError, OSError, subprocess.SubprocessError, hwlock.PreflightFailed) as error:
        message = 'sealed CLI/container check failed' if isinstance(error, subprocess.SubprocessError) else str(error)
        print(f'golden-run: {message}', file=sys.stderr)
        return 78 if isinstance(error, hwlock.PreflightFailed) else 2
    names = list(arms)
    if timing:
        names.remove(timing['base'])
        names.insert(0, timing['base'])
    order = list(schedule(names, args.repeats, not args.no_interleave))
    pinned_seed_sparks = bool(
        state.get('sparks') and state['sparks'].get('hosts')
        and any(h in hwlock.LAN_SEEDS for h in state['sparks']['hosts'])
    )
    exclusive = bool((timing and args.sm121_host in hwlock.LAN_SEEDS) or pinned_seed_sparks)
    if args.preflight_only or args.dry_run:
        if args.dry_run:
            print(f"# locks (fair queue, in order): {','.join(state['locks'])}; "
                  f"--max-run {turn_max_run(state, len(order), args):.0f}")
            if timing:
                print(f'# Spark timing {timing}, order {order}, exclusive={exclusive}')
            if state.get('power_lock'):
                print('# power lock: shared refcounted 425 W (scripts/hw/rtx_power_lock.py)')
            if state.get('sparks'):
                for name in arms:
                    view = core_view_arg([*state['sparks']['resolved_args'], *state['sparks']['core_view_args'][name]])
                    if view is not None:
                        print(f'# arm {name} worker argv: {shlex.join(["--core-view", view])}')
        if state.get('sm121') and state['sm121'].get('host') is None:
            probed = state['sm121'].get('probed_seed_hosts') or {}
            if state['sm121'].get('remote_preflight_deferred'):
                print('# SM121 preflight: local slot metadata verified; remote Spark host/ELF checks deferred until sparks:1 grant')
            elif probed:
                hosts_desc = ', '.join(f'{k}@{v}' for k, v in probed.items())
                print(f'# SM121 preflight: verified sealed slot on seed host ({hosts_desc}); target Spark host checks deferred until sparks:1 grant')
        elif state.get('sparks') and state['sparks'].get('hosts') is None:
            print(f"# Spark worker preflight: coordinator slot verified; remote Spark worker checks deferred until {state['sparks']['pool_spec']} grant")
        print('golden-run: preflight pass')
        return 0
    root = Path(state['root'])
    if root.exists() and any(root.iterdir()):
        if not args.overwrite:
            print(f'golden-run: {root} exists; pass --overwrite or use another --task', file=sys.stderr)
            return 2
        import shutil
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    if args.expect_kv_records is not None:
        (root / 'kv-record-declaration.json').write_bytes(declaration_bytes)
    if state.get('fixtures_writable'):
        Path(state['fixtures']).mkdir(parents=True, exist_ok=True)  # ours, before Docker would create it as root
    (root / 'plan.json').write_text(json.dumps(dict(state, order=order, arms=arms), indent=2, default=str) + '\n')

    held = hwlock.held_locks()
    missing = enclosing_lease_missing(state) if held else []
    if held and missing:
        # As wip-cards and smoke (#2364): an inner ticket for the rest would wait
        # on locks the enclosing hold itself has, so it could never be granted.
        suggested = list(dict.fromkeys([*held, *missing]))
        try:
            suggested_csv = ','.join(hwlock.canonical(suggested))
        except ValueError:
            suggested_csv = ','.join(state['locks'])
        print(f"golden-run: needs {','.join(state['locks'])}, but the enclosing lease holds "
              f"{','.join(held)} (missing: {','.join(missing)}); rerun under peerswarm resource exec --locks "
              f"{suggested_csv}", file=sys.stderr)
        return 2
    records = []
    previous = {signum: signal.signal(signum, _interrupt) for signum in (signal.SIGTERM, signal.SIGHUP)}

    def body(grant=None, *, from_hold=False):
        bind_granted_resources(state, arms, grant, from_hold=from_hold)
        (root / 'plan.json').write_text(json.dumps(dict(state, order=order, arms=arms), indent=2, default=str) + '\n')
        # At grant: the slots are still what was checked at enqueue.
        state['slots'] = preflight_sm121(state, arms) if state.get('sm121') else preflight(state, arms)
        print(f"golden-run: locks {','.join(state['locks'])} held; {len(order)} runs", flush=True)
        ticket_seq = grant.get('ticket_seq') if isinstance(grant, dict) else None
        if not state.get('sm121') and not state.get('power_lock'):
            ensure_rtx_power_mode(state)
            if state.get('sibling_power_lock'):
                (root / 'plan.json').write_text(json.dumps(dict(state, order=order, arms=arms), indent=2, default=str) + '\n')
        power_ctx = (
            rtx_power_lock.hold(reason=f'golden-run {args.task}', ticket_seq=ticket_seq)
            if state.get('power_lock') else contextlib.nullcontext()
        )
        try:
            with power_ctx:
                for name, repeat in order:
                    records.append((run_arm_sm121 if state.get('sm121') else run_arm)(state, name, repeat, arms))
                    if timing and records[-1]['exit']:
                        break
        finally:
            if state.get('sm121'):
                remove_sm121_scratch(state)

    code = 0
    try:
        if held and not missing:
            if exclusive:
                spark_hosts = (
                    state['sparks']['hosts'] if state.get('sparks')
                    else ((state['sm121']['host'],) if state.get('sm121') else ())
                )
                require_exclusive_parent(state['locks'], spark_hosts=spark_hosts)
            body()  # an enclosing hwlock already holds our locks
        else:
            with hwlock.hold(state['locks'], args.wait, f'golden-run {args.task}', preflight=args.preflight,
                             preflight_timeout=args.preflight_timeout,
                             preflight_at_grant_only=args.preflight_at_grant,
                             exclusive=exclusive, max_run=turn_max_run(state, len(order), args)) as grant:
                body(grant, from_hold=True)
    except hwlock.PreflightFailed as error:
        print(f'golden-run: {error}', file=sys.stderr)
        code = 78
    except TimeoutError as error:
        print(f'golden-run: {error}', file=sys.stderr)
        code = 75
    except (Interrupted, KeyboardInterrupt) as error:
        if hwlock.OVERRAN[0]:
            print(f"golden-run: the turn's --max-run bound ({turn_max_run(state, len(order), args):.0f} s) "
                  'was reached; containers removed, locks released', file=sys.stderr)
            code = 124
        else:
            print(f'golden-run: interrupted ({error}); containers removed, locks released', file=sys.stderr)
            code = 130
    except (ValueError, OSError, subprocess.SubprocessError, rtx_power_lock.PowerLockError) as error:
        message = 'sealed CLI/container check failed' if isinstance(error, subprocess.SubprocessError) else str(error)
        print(f'golden-run: {message}', file=sys.stderr)
        code = 2
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    comparisons = compare_pairs(state, pairs, args.repeats) if records and len(records) == len(order) else []
    if timing:
        try:
            if code or any(c.get('error') or (args.require_identical and not c.get('byte_identical'))
                           for c in comparisons):
                verdict = dict(valid=False, error='session or required comparison failed')
            else:
                verdict = timing_verdict(state, records, order)
        except (OSError, ValueError) as error:
            verdict = dict(valid=False, error=str(error))
        state['timing_verdict'] = verdict
        (root / 'spark-timing.json').write_text(json.dumps(verdict, indent=2) + '\n')
        if not verdict['valid'] and not code:
            code = SIGKILL_EXIT if any(r['exit'] == SIGKILL_EXIT for r in records) else 1
    print(write_summary(state, records, comparisons))
    if code:
        return code
    if state.get('expected_kv_records') is not None and len(records) != len(order):
        print('golden-run: missing preregistered native golden arm', file=sys.stderr)
        return 1
    if any(r['exit'] != 0 for r in records) or any(c.get('error') for c in comparisons):
        return SIGKILL_EXIT if any(r['exit'] == SIGKILL_EXIT for r in records) else 1
    if args.require_identical and not all(c.get('byte_identical') for c in comparisons):
        print('golden-run: --require-identical: a --compare-logits pair is not byte-identical', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
