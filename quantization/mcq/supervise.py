"""Restarts of ``run``: each attempt is a child process, so every attempt starts with none of the GPU memory of the one before.

An attempt that dies is followed by another, which goes on from the journal, as long as the run keeps sealing layers: the
second attempt in a row that ends on the same layer stops the run. Out of memory is one such death; its numbers are kept in
``ROOT/attempts.jsonl`` and printed at the stop. A refusal (a wrong recipe, a held-out miss, a working set or a package
that does not fit, a journal of another identity or with damaged bytes) would come out the same again and stops the run at
once, as does a signal to this process, which is handed to the child.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ATTEMPT = "MCQ_ATTEMPT"         # set in a child's environment
REFUSED = 3                     # a child's exit code for what another attempt cannot change
LOG = "attempts.jsonl"


def is_attempt():
    return ATTEMPT in os.environ


def _log(root, **row):
    with (Path(root) / LOG).open("a") as file:
        file.write(json.dumps(dict(time=time.time(), **row), sort_keys=True) + "\n")


def _position(root):
    """The number of sealed units and the open one: where an attempt ended."""
    journal, unit = Path(root) / "journal", None
    try:
        sealed = len(json.loads((journal / "frontier.json").read_text())["units"])
    except (OSError, ValueError):
        sealed = 0
    try:
        unit = json.loads((journal / "progress.json").read_text()).get("unit")
    except (OSError, ValueError):
        pass
    return sealed, unit


@contextmanager
def report(root, device):
    """In the child: out of memory is logged with its numbers, a refusal exits with ``REFUSED``."""
    try:
        yield
    except BaseException as error:
        torch = sys.modules.get("torch")
        if torch is not None and isinstance(error, torch.OutOfMemoryError):
            from . import profiles
            _log(root, event="out of memory", unit=_position(root)[1], memory=profiles.gpu_usage(device),
                 error=str(error).splitlines()[0])
            raise
        if isinstance(error, (ValueError, MemoryError)):  # the journal's refusals are ValueErrors
            traceback.print_exc()
            raise SystemExit(REFUSED)
        if isinstance(error, OSError):
            from . import source
            if isinstance(error, source.InsufficientDisk):
                traceback.print_exc()
                raise SystemExit(REFUSED)
        raise


def run(arguments, root, *, command=(sys.executable, "-m", "quantization.mcq")):
    """Run ``arguments`` in child processes until one succeeds or the run stops; returns the exit code."""
    root, child, stopped, unsent, attempt, last = Path(root), None, [], [], 0, None

    def forward(number, frame):
        stopped.append(number)
        if child is None:
            unsent.append(number)
        else:
            child.send_signal(number)
    previous = {number: signal.signal(number, forward) for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    started = time.time()
    try:
        while not stopped:
            attempt += 1
            child = subprocess.Popen([*command, *map(str, arguments)], env={**os.environ, ATTEMPT: str(attempt)})
            while unsent:               # signals that arrived while the child was being started
                child.send_signal(unsent.pop(0))
            code = child.wait()
            child = None
            if code == 0:
                return 0
            sealed, unit = _position(root)
            _log(root, event="attempt", attempt=attempt, exit=code, sealed=sealed, unit=unit)
            if code == REFUSED:
                return code
            if stopped:
                break
            unit = unit or "its start"
            if sealed == last:
                print(f"mcq: attempts {attempt - 1} and {attempt} both ended on {unit} with {sealed} units sealed; the run "
                      f"stops", file=sys.stderr, flush=True)
                for line in (root / LOG).read_text().splitlines():
                    row = json.loads(line)
                    if row["event"] == "out of memory" and row["time"] >= started:
                        print(f"mcq: out of GPU memory on {row['unit']}: {row['memory']}; {row['error']}",
                              file=sys.stderr, flush=True)
                return 1
            print(f"mcq: attempt {attempt} ended with exit code {code} on {unit}; going on from the journal ({sealed} units "
                  f"sealed)", file=sys.stderr, flush=True)
            last = sealed
        return 128 + stopped[0]
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)
