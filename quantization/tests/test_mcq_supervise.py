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

CHILD = textwrap.dedent("""
    import json, os, signal, sys
    from pathlib import Path
    sys.path.insert(0, sys.argv[1])
    import torch
    from mcq import profiles, supervise
    root = Path(sys.argv[2])
    sealed, ending = json.loads((root / "plan.json").read_text())[int(os.environ[supervise.ATTEMPT]) - 1]
    (root / "journal").mkdir(exist_ok=True)
    (root / "journal/frontier.json").write_text(json.dumps(dict(units=list(range(sealed)))))
    (root / "journal/progress.json").write_text(json.dumps(dict(unit=f"layer-{sealed:02d}")))
    with supervise.report(root, "cpu"):
        if ending == "kill":
            os.kill(os.getpid(), signal.SIGKILL)
        if ending == "memory":
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 3.00 GiB")
        if ending == "refuse":
            raise ValueError("a held-out miss")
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


def test_a_refusal_is_not_tried_again(tmp_path, capfd):
    code, attempts, _ = play(tmp_path, (3, "refuse"), (4, None))
    assert code == supervise.REFUSED and attempts == [(supervise.REFUSED, 3)]
    assert "a held-out miss" in capfd.readouterr().err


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
