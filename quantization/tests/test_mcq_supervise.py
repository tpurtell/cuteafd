"""Restarts of ``run`` (CPU): the child here is a small script that plays one planned ending per attempt."""
import json
from pathlib import Path
import signal
import subprocess
import sys
import textwrap
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcq import cli, supervise
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/lib"))
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment

CHILD = textwrap.dedent("""
    import json, os, signal, sys
    from pathlib import Path
    sys.path.insert(0, sys.argv[1])
    from mcq import supervise
    root = Path(sys.argv[2])
    sealed, ending = json.loads((root / "plan.json").read_text())[int(os.environ[supervise.ATTEMPT]) - 1]
    (root / "journal").mkdir(exist_ok=True)
    (root / "journal/frontier.json").write_text(json.dumps(dict(units=list(range(sealed)))))
    (root / "journal/progress.json").write_text(json.dumps(dict(unit=f"layer-{sealed:02d}")))
    with supervise.report(root, "cpu"):
        if ending == "kill":
            os.kill(os.getpid(), signal.SIGKILL)
        if ending == "memory":
            import torch
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 3.00 GiB")
        if ending == "refuse":
            raise ValueError("a held-out miss")
        if ending == "identity":
            from mcq import journal
            raise journal.IdentityMismatch("another numeric identity")
        if ending == "corrupt":
            from mcq import journal
            raise journal.JournalCorrupt("committed bytes differ")
        if ending == "disk":
            from mcq import source
            raise source.InsufficientDisk("the disk cannot hold the package")
        if ending == "read":
            raise OSError("a failed read")
        if ending == "crash":
            raise RuntimeError("a lost device")
        if ending == "wait":
            (root / "waiting").touch()
            signal.pause()
""")


def play(root, *plan):
    (root / "plan.json").write_text(json.dumps(plan))
    code = supervise.run([root], root, command=(sys.executable, "-c", CHILD, str(Path(__file__).resolve().parents[1])))
    path = root / supervise.LOG
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    return code, [(row["exit"], row["sealed"]) for row in rows if row["event"] == "attempt"], rows


def test_it_goes_on_while_the_run_keeps_sealing_layers(tmp_path):
    code, attempts, _ = play(tmp_path, (3, "kill"), (4, "crash"), (9, "memory"), (12, None))
    assert code == 0 and attempts == [(-signal.SIGKILL, 3), (1, 4), (1, 9)]


def test_out_of_memory_twice_on_one_layer_stops_with_the_numbers(tmp_path, capfd):
    code, attempts, rows = play(tmp_path, (3, "memory"), (7, "memory"), (7, "memory"), (8, None))
    assert code == 1 and [sealed for _, sealed in attempts] == [3, 7, 7]
    assert [row["unit"] for row in rows if row["event"] == "out of memory"] == ["layer-03", "layer-07", "layer-07"]
    printed = capfd.readouterr().err
    assert "attempts 2 and 3 both ended on layer-07 with 7 units sealed; the run stops" in printed
    assert printed.count("mcq: out of GPU memory on layer-07: not on a GPU; CUDA out of memory. Tried to allocate 3.00 GiB") == 2


@pytest.mark.parametrize("ending,message", [
    ("refuse", "a held-out miss"), ("identity", "IdentityMismatch: another numeric identity"),
    ("corrupt", "JournalCorrupt: committed bytes differ"), ("disk", "InsufficientDisk: the disk cannot hold the package")])
def test_a_refusal_is_not_tried_again(tmp_path, capfd, ending, message):
    code, attempts, _ = play(tmp_path, (3, ending), (4, None))
    assert code == supervise.REFUSED and attempts == [(supervise.REFUSED, 3)]
    assert message in capfd.readouterr().err


def test_the_command_refuses_damaged_reply_reference_sums(tmp_path):
    """``python -m quantization.mcq`` and ``reply_ref`` (which imports ``mcq``) each have their own journal classes."""
    tool = Path(__file__).resolve().parents[1]
    child = subprocess.run([sys.executable, "-c", textwrap.dedent(f"""
        import sys
        from types import SimpleNamespace
        sys.path.insert(0, {str(tool.parent)!r})
        from quantization.mcq import journal, supervise
        sys.path.insert(0, {str(tool)!r})
        import reply_ref
        assert reply_ref.journaling is not journal
        sealed = SimpleNamespace(sealed=["layer-00"], evidence=lambda unit: dict(reply_ref=dict(layer=0, xxh3_128="0")))
        with supervise.report({str(tmp_path)!r}, "cpu"):
            reply_ref.LayerSums({str(tmp_path / "layers")!r}, ["layer-00"]).check(sealed)
    """)], capture_output=True, text=True, env=minimal_env())
    assert "JournalCorrupt: the saved down_proj input sums of layer-00 differ" in child.stderr
    assert child.returncode == supervise.REFUSED


def test_another_input_error_is_tried_again(tmp_path):
    code, attempts, _ = play(tmp_path, (3, "read"), (4, None))
    assert code == 0 and attempts == [(1, 3)]


@pytest.mark.parametrize("attempt", [1, 2])
@pytest.mark.parametrize("moment", ["starting", "started"])
def test_a_signal_around_the_start_of_a_child_reaches_that_child_once(tmp_path, monkeypatch, attempt, moment):
    """``starting``: the child runs, but the supervisor does not hold it yet. ``started``: it does."""
    children = []

    class Child:
        def __init__(self, command, env):
            self.number, self.signals = len(children) + 1, []
            children.append(self)
            if (self.number, moment) == (attempt, "starting"):
                signal.raise_signal(signal.SIGTERM)

        def send_signal(self, number):
            self.signals.append(number)

        def wait(self):
            if (self.number, moment) == (attempt, "started"):
                signal.raise_signal(signal.SIGTERM)
            (tmp_path / "journal").mkdir(exist_ok=True)
            (tmp_path / "journal/frontier.json").write_text(json.dumps(dict(units=["unit"] * self.number)))
            return -self.signals[0] if self.signals else 1
    monkeypatch.setattr(supervise.subprocess, "Popen", Child)
    # Past the second child the run would go on: a missed signal shows as a third one, not as a hang.
    before = signal.getsignal(signal.SIGTERM)
    assert supervise.run([], tmp_path) == 128 + signal.SIGTERM
    assert [child.signals for child in children] == [[]] * (attempt - 1) + [[signal.SIGTERM]]
    assert signal.getsignal(signal.SIGTERM) is before


def test_a_signal_between_two_attempts_starts_no_other(tmp_path, monkeypatch):
    log = supervise._log
    monkeypatch.setattr(supervise, "_log", lambda root, **row: (log(root, **row), signal.raise_signal(signal.SIGTERM)))
    code, attempts, _ = play(tmp_path, (3, "crash"), (4, None))
    assert code == 128 + signal.SIGTERM and attempts == [(1, 3)]


def test_a_signal_to_the_tool_reaches_the_child_and_ends_the_run(tmp_path):
    (tmp_path / "plan.json").write_text(json.dumps([(2, "wait"), (3, None)]))
    parent = subprocess.Popen([sys.executable, "-c", textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})
        from mcq import supervise
        root = {str(tmp_path)!r}
        raise SystemExit(supervise.run([root], root, command=(sys.executable, "-c", {CHILD!r}, sys.path[0])))
    """)])
    deadline = time.monotonic() + 60
    while not (tmp_path / "waiting").exists():
        assert time.monotonic() < deadline and parent.poll() is None
        time.sleep(.05)
    parent.send_signal(signal.SIGTERM)
    assert parent.wait(timeout=30) == 128 + signal.SIGTERM
    assert len((tmp_path / supervise.LOG).read_text().splitlines()) == 1


def test_the_run_command_is_supervised_and_its_child_runs(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(cli.Recipe, "load", classmethod(lambda cls, path: "recipe"))
    monkeypatch.setattr(supervise, "run", lambda arguments, root: calls.append((arguments, root)) or 5)
    arguments = ["run", "--recipe", "r.toml", "--root", str(tmp_path), "--device", "cpu", "--layers", "2"]
    monkeypatch.delenv(supervise.ATTEMPT, raising=False)
    with pytest.raises(SystemExit, match="5"):
        cli.main(arguments)
    assert calls == [(arguments, tmp_path)]
    monkeypatch.setenv(supervise.ATTEMPT, "1")
    monkeypatch.setattr(cli, "run", lambda recipe, root, **options: calls.append((recipe, options["layers"])) or {})
    cli.main(arguments)
    assert calls[1:] == [("recipe", 2)]
