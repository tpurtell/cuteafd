"""Journal: sealed-layer commit, truncate-and-replay recovery, the rolling edge, identity and the watchdog."""
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import threading
import time

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcq import journal as j

IDENTITY = dict(recipe="r1", contract=dict(covariance="k128"))
FILES = ["experts/layer-0.bin", "k8/core.bin"]


def rows(seed, shape=(5, 8)):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def open_journal(tmp_path, identity=IDENTITY, files=FILES):
    return j.Journal(tmp_path / "journal", tmp_path / "output", identity, files)


def seal_layer(journal, unit, payloads, edge_seed):
    for name, data in payloads.items():
        journal.file(name).append(data)
    journal.packed(unit + ".module", dict(w=rows(edge_seed)))
    edge = journal.next_edge(unit)
    edge.append(dict(hidden=rows(edge_seed), ids=torch.arange(3)))
    journal.seal(unit, dict(note=unit))


def test_seal_commits_lengths_and_frontier_is_written_last(tmp_path):
    journal = open_journal(tmp_path)
    assert not journal.resumed and journal.sealed == []
    seal_layer(journal, "a", {"k8/core.bin": b"x" * 100}, 1)
    seal_layer(journal, "b", {"k8/core.bin": b"y" * 50, "experts/layer-0.bin": b"z" * 10}, 2)
    frontier = json.loads((tmp_path / "journal/frontier.json").read_text())
    assert frontier["units"] == ["a", "b"] and frontier["files"] == {"experts/layer-0.bin": 10, "k8/core.bin": 150}
    layer = json.loads((tmp_path / "journal/layers/00001.json").read_text())
    assert layer["files"]["k8/core.bin"]["start"] == 100 and layer["files"]["k8/core.bin"]["committed"] == 150
    assert layer["chain"] == frontier["chain"] and journal.evidence("b") == dict(note="b")
    assert "sha256" not in (tmp_path / "journal/layers/00001.json").read_text()
    assert not (tmp_path / "output/SHA256SUMS").exists()


def test_recovery_truncates_the_open_layer_and_keeps_committed_bytes(tmp_path):
    journal = open_journal(tmp_path)
    seal_layer(journal, "a", {"k8/core.bin": b"x" * 100}, 1)
    chain = journal.chain
    journal.file("k8/core.bin").append(b"open layer")
    journal.file("experts/layer-0.bin").append(b"open experts")
    journal.packed("lost", dict(w=rows(3)))
    journal.next_edge("b").append(dict(hidden=rows(4)))
    journal.scratch("b", "mid").append(dict(hidden=rows(5)))
    (tmp_path / "output/unplanned.txt").write_text("not ours")
    journal.close()

    resumed = open_journal(tmp_path)
    assert resumed.resumed and resumed.sealed == ["a"] and resumed.chain == chain
    assert (tmp_path / "output/k8/core.bin").read_bytes() == b"x" * 100
    assert (tmp_path / "output/experts/layer-0.bin").read_bytes() == b""
    assert (tmp_path / "output/unplanned.txt").read_text() == "not ours"
    assert len(list((tmp_path / "journal/edge").iterdir())) == 1 and not (tmp_path / "journal/scratch").exists()
    assert resumed.file("k8/core.bin").append(b"again") == 100
    _, record = next(resumed.edge().records())
    assert torch.equal(record["hidden"], rows(1)) and torch.equal(record["ids"], torch.arange(3))


def test_a_layer_manifest_without_its_frontier_is_not_committed(tmp_path):
    journal = open_journal(tmp_path)
    seal_layer(journal, "a", {"k8/core.bin": b"x" * 100}, 1)
    frontier = (tmp_path / "journal/frontier.json").read_text()
    seal_layer(journal, "b", {"k8/core.bin": b"y" * 50}, 2)
    journal.close()
    (tmp_path / "journal/frontier.json").write_text(frontier)      # the crash came before the frontier advanced
    resumed = open_journal(tmp_path)
    assert resumed.sealed == ["a"] and (tmp_path / "output/k8/core.bin").stat().st_size == 100
    assert [p.name for p in (tmp_path / "journal/layers").iterdir()] == ["00000.json"]


def test_recovery_refuses_missing_short_or_changed_committed_bytes(tmp_path):
    for damage in ("short", "missing", "flipped"):
        root = tmp_path / damage
        journal = open_journal(root)
        seal_layer(journal, "a", {"k8/core.bin": b"x" * 100}, 1)
        journal.close()
        path = root / "output/k8/core.bin"
        if damage == "short":
            path.write_bytes(b"x" * 99)
        elif damage == "missing":
            path.unlink()
        else:
            path.write_bytes(b"x" * 99 + b"y" + b"tail")
        with pytest.raises(j.JournalCorrupt):
            open_journal(root)


def test_resume_needs_the_same_identity_and_file_plan(tmp_path):
    journal = open_journal(tmp_path)
    seal_layer(journal, "a", {"k8/core.bin": b"x"}, 1)
    journal.close()
    with pytest.raises(j.IdentityMismatch):
        open_journal(tmp_path, identity=dict(IDENTITY, recipe="r2"))
    with pytest.raises(j.IdentityMismatch):
        open_journal(tmp_path, files=[*FILES, "k6/core.bin"])
    with pytest.raises(KeyError):
        open_journal(tmp_path).file("k6/core.bin")
    with pytest.raises(ValueError):
        open_journal(tmp_path / "bad", files=["../escape.bin"])


def test_numeric_identity_has_no_orchestration_fields(tmp_path):
    numeric = tmp_path / "calibrate.py"
    numeric.write_text("a = 1\n")
    arguments = dict(source=dict(repo="r"), corpus="c", recipe=dict(codebook="mul1"), fork_pin=dict(revision="f"),
                     contract=dict(covariance="k128"))
    first = j.numeric_identity(numeric_files=[numeric], **arguments)
    assert set(first) == {"schema", "source", "corpus", "recipe", "fork", "numeric_files", "contract"}
    numeric.write_text("a = 2\n")
    assert j.digest(j.numeric_identity(numeric_files=[numeric], **arguments)) != j.digest(first)


def test_the_edge_rolls_and_only_two_boundaries_ever_exist(tmp_path):
    journal = open_journal(tmp_path)
    edges = tmp_path / "journal/edge"
    seal_layer(journal, "a", {}, 1)
    assert len(list(edges.iterdir())) == 1
    writer = journal.next_edge("b")
    writer.append(dict(hidden=rows(2)))
    assert len(list(edges.iterdir())) == 2          # the input boundary and the one being written
    journal.seal("b")
    assert len(list(edges.iterdir())) == 1          # the older one went as soon as the layer committed
    assert torch.equal(next(journal.edge().records("hidden"))[1]["hidden"], rows(2))
    journal.seal("head")                            # a unit that writes no edge keeps the current one
    assert torch.equal(next(journal.edge().records("hidden"))[1]["hidden"], rows(2))


@pytest.mark.parametrize("keys", [(), ("hidden",), ("ids",)])
def test_a_damaged_edge_is_detected_when_read_after_a_restart(tmp_path, keys):
    journal = open_journal(tmp_path)
    seal_layer(journal, "a", {}, 1)
    journal.close()
    segment = next((tmp_path / "journal/edge").glob("*/segment-00000.bin"))
    data = bytearray(segment.read_bytes())
    data[7] ^= 1
    segment.write_bytes(data)
    with pytest.raises(j.JournalCorrupt):
        list(open_journal(tmp_path).edge().records(*keys))


def test_a_checked_read_of_selected_keys_returns_only_those_keys(tmp_path):
    journal = open_journal(tmp_path)
    seal_layer(journal, "a", {}, 1)
    journal.close()
    resumed = open_journal(tmp_path)
    assert resumed.resumed
    _, record = next(resumed.edge().records("ids"))
    assert list(record) == ["ids"] and torch.equal(record["ids"], torch.arange(3))


@pytest.mark.parametrize("memory", [False, True])
def test_record_store_keeps_order_dtypes_and_segments(tmp_path, memory):
    store = j.RecordStore(tmp_path / "s", durable=False, segment_bytes=300, memory=memory)
    records = [dict(hidden=rows(i, (4, 8)).to(torch.bfloat16), position=torch.arange(i + 1)) for i in range(6)]
    for record in records:
        store.append(record)
    with pytest.raises(ValueError):
        next(store.records())
    store.complete()
    if memory:
        files = dict(store._memory)
        assert len(files) > 1 and not (tmp_path / "s").exists()
    else:
        assert len(list((tmp_path / "s").glob("segment-*.bin"))) > 1 and not (tmp_path / "s/index.json").exists()
    loaded = list(store.records(start=2))
    assert [ordinal for ordinal, _ in loaded] == [2, 3, 4, 5]
    for ordinal, values in loaded:
        assert values["hidden"].dtype == torch.bfloat16 and torch.equal(values["hidden"], records[ordinal]["hidden"])
        assert torch.equal(values["position"], records[ordinal]["position"])
    assert list(next(store.records("position"))[1]) == ["position"]
    with pytest.raises(KeyError):
        next(store.records("absent"))
    if memory:
        del store                         # its memory goes with it
        gc.collect()
        assert not any(Path(f"/proc/self/fd/{fd}").exists() and "mcq-s" in os.readlink(f"/proc/self/fd/{fd}")
                       for fd in files.values())
        with pytest.raises(ValueError, match="durable"):
            j.RecordStore(tmp_path / "d", durable=True, memory=True)


def test_stall_is_phase_aware_and_the_watchdog_alerts_then_stops(tmp_path, monkeypatch):
    from types import SimpleNamespace

    # Use an exact integer-valued monotonic clock so exact boundary checks (beat + 900 / + 300)
    # cannot lose 1 ULP to IEEE-754 float64 rounding of ambient time.monotonic() uptimes (#1677).
    now = 1000.0
    real_time = j.time
    monkeypatch.setattr(
        j,
        "time",
        SimpleNamespace(time=real_time.time, monotonic=lambda: now, monotonic_ns=real_time.monotonic_ns),
    )

    journal = open_journal(tmp_path)
    journal.progress(phase="experts", unit="a")
    beat = journal._beat
    assert journal.stall(beat + 449) is None and journal.stall(beat + 451) == "alert"      # no group of this run yet
    assert journal.stall(beat + 900) == "stop"
    now += 12
    journal.progress(groups_done=1)
    assert journal.stall(journal._beat + 149) is None and journal.stall(journal._beat + 151) == "alert"
    assert journal.stall(journal._beat + 299) == "alert" and journal.stall(journal._beat + 300) == "stop"
    now += 100                                                                             # a model with slow groups
    journal.progress(groups_done=2)
    assert journal.stall(journal._beat + 399) == "alert" and journal.stall(journal._beat + 401) == "stop"
    journal.progress(phase="predict", groups_done=1)                                       # every phase has its own pace
    assert journal.stall(journal._beat + 299) == "alert" and journal.stall(journal._beat + 300) == "stop"
    journal.progress(phase="experts", groups_done=0)
    assert journal.stall(journal._beat + 399) == "alert" and journal.stall(journal._beat + 401) == "stop"
    journal.progress(phase="replay")                                                       # only groups have a pace
    assert journal.stall(journal._beat + 899) is None and journal.stall(journal._beat + 901) == "stop"
    journal.progress(phase="core")
    assert journal.stall(journal._beat + 599) is None and journal.stall(journal._beat + 601) == "alert"
    assert json.loads((tmp_path / "journal/progress.json").read_text())["phase"] == "core"
    journal.event("group", seconds=1.5)
    assert json.loads((tmp_path / "journal/events.jsonl").read_text().splitlines()[-1])["seconds"] == 1.5

    calls = []
    states = iter(["alert", "alert", "stop"])
    journal.stall = lambda now=None: next(states)
    watchdog = j.Watchdog(journal, lambda p: calls.append("alert"), lambda p: calls.append("stop"), interval=0.01, grace=60,
                          on_hung=calls.append)
    watchdog.close()                        # a run that does stop is not ended a second time
    watchdog._thread.join(5)
    assert j.STALLED not in calls

    calls.clear()
    states = iter(["alert", "alert", "stop"])
    watchdog = j.Watchdog(journal, lambda p: calls.append("alert"), lambda p: calls.append("stop"), interval=0.01, grace=0.01,
                          on_hung=calls.append)
    watchdog._thread.join(5)
    watchdog.close()
    assert calls == ["alert", "stop", j.STALLED]


def test_a_boundary_record_restarts_the_stall_clock_outside_the_expert_phases(tmp_path):
    """A large boundary on a slow host (NemoChonk's layer-00 on a GB10, #986) is written record by record under the core
    or replay limit: each record is progress. Beside the expert groups it is not, so it cannot hide a stalled group."""
    journal = open_journal(tmp_path)
    for phase in ("core", "replay", "seal"):
        journal.progress(phase=phase, unit="a")
        journal._beat -= 899
        journal.beat()
        assert journal.stall(journal._beat + 1) is None
    journal.progress(phase="experts", groups_done=0)
    journal._beat -= 901
    before = journal._beat
    journal.beat()
    assert journal._beat == before and journal.stall() == "stop"


def test_a_run_that_waits_for_a_hung_kernel_ends():
    """The main thread waits for a lock that nobody releases: an interrupt does not reach it, the watchdog ends the process."""
    child = subprocess.run([sys.executable, "-c", textwrap.dedent(f"""
        import sys, threading, _thread
        sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})
        from mcq import journal
        class Stalled:
            _progress, _beat = dict(phase="experts"), 0
            def stall(self): return "stop"
        journal.Watchdog(Stalled(), None, lambda progress: None, interval=0.01, grace=0.2)
        lock = threading.Lock(); lock.acquire(); lock.acquire()
    """)], timeout=120)
    assert child.returncode == 75


BATCHES = """
import json, sys, threading, time
sys.path.insert(0, {tool!r})
from pathlib import Path
from mcq import cli, encode, journal
encode.BATCH_SECONDS = {batch_seconds!r}
root = Path({root!r}); (root / "edge").mkdir(parents=True)
class Journal:
    _progress, _beat = dict(phase="experts", unit="layer-07", groups_done=3), 0
    def stall(self): return None
    def event(self, kind, **fields): (root / "event.json").write_text(json.dumps(dict(fields, event=kind)))
book = Journal(); book.root = root
def batch(matrices, work):
    with encode._open_encode([f"expert.{{n}}" for n in range(matrices)], 3.5, batch=matrices): work()
for _ in range(3): batch(2, lambda: time.sleep({pace_sleep!r}))
dog = journal.Watchdog(book, None, None, interval=.05, overdue=encode.overdue, on_overdue=lambda p, late: cli._stop_overdue(book, p, late))
forever = threading.Lock(); forever.acquire()
{what}
dog.close(); print("finished")
"""


def batches(tmp_path, what, *, batch_seconds=1, pace_sleep=0.2):
    tool = str(Path(__file__).resolve().parents[1])
    return subprocess.run(
        [sys.executable, "-c", BATCHES.format(tool=tool, root=str(tmp_path / "journal"), what=what,
                                              batch_seconds=batch_seconds, pace_sleep=pace_sleep)],
        timeout=120, capture_output=True, text=True,
    )


def test_a_batch_that_never_ends_ends_the_process(tmp_path):
    """The batch hangs on a thread of its own and the main thread waits for it, as in a run."""
    begun = time.monotonic()
    child = batches(tmp_path, "thread = threading.Thread(target=batch, args=(2, forever.acquire)); thread.start(); thread.join()")
    assert child.returncode == j.BATCH_OVERDUE == 76 and "finished" not in child.stdout, child
    assert time.monotonic() - begun < 60
    assert "a batch does not end in" in child.stderr and "2 matrices at 3.5 bits run for" in child.stderr, child.stderr
    assert "limit 1 s" in child.stderr and "Run the same command again" in child.stderr
    event = json.loads((tmp_path / "journal/event.json").read_text())
    assert event["event"] == "stop" and event["unit"] == "layer-07"
    assert [(row["bits"], row["matrices"]) for row in event["overdue"].values()] == [(3.5, 2)]
    assert "forever.acquire" in child.stderr or "in batch" in (tmp_path / "journal/stalled-stacks.txt").read_text()


def test_a_slow_batch_that_ends_does_not_end_the_process(tmp_path):
    """Over twice (~2.3x) the usual time per matrix, and longer than the shortest limit: 8 matrices sleep 0.55 s against a
    0.96 s limit (at 0.03 s/matrix baseline and 0.25 s floor, ~0.4 s margin). The first batch of another width has no limit
    yet, nor has the first of another kind at the same width (another codebook or shape)."""
    child = batches(
        tmp_path,
        "batch(8, lambda: time.sleep(0.55)); exec('with encode._open_encode([], 3, batch=1): time.sleep(0.35)'); "
        "exec('with encode._open_encode([], 3.5, batch=1, kind=(\"fitq\", 0, ((7168, 1536),))): time.sleep(0.35)')",
        batch_seconds=0.25,
        pace_sleep=0.06,
    )
    assert child.returncode == 0 and "finished" in child.stdout and "mcq: stopped" not in child.stderr, child


def test_a_failed_batch_leaves_no_time_behind(monkeypatch):
    from mcq import encode
    monkeypatch.setattr(encode, "_batch_pace", {})
    with pytest.raises(RuntimeError, match="broken"), encode._open_encode(["a"], 4, batch=1):
        raise RuntimeError("broken")
    assert not encode._batch_pace and not encode._open_batches and not encode.overdue()


def test_record_store_aligns_every_tensor_and_streams_in_order(tmp_path):
    store = j.RecordStore(tmp_path / "s", durable=True, segment_bytes=1 << 20)
    records = [dict(hidden=rows(i, (3 + i, 7)).to(torch.bfloat16), ids=torch.arange(i, dtype=torch.int8),
                    flags=torch.ones(i % 3, dtype=torch.bool)) for i in range(4 * j.STAGE_DEPTH + 1)]
    for record in records:
        store.append(record)
    store.complete()
    offsets = [offset for entry in store.index for offset, *_ in entry["tensors"].values()]
    assert all(offset % j.IO_ALIGNMENT == 0 for offset in offsets)
    loaded = list(j.RecordStore.load(tmp_path / "s", verify=True).records())
    assert [ordinal for ordinal, _ in loaded] == list(range(len(records)))
    for (_, values), record in zip(loaded, records):
        assert sorted(values) == sorted(record)
        assert all(torch.equal(values[key], record[key]) and values[key].dtype == record[key].dtype for key in record)
    # A consumer that stops early releases the read-ahead thread.
    stream = j.RecordStore.load(tmp_path / "s").records("ids", start=3)
    assert next(stream)[0] == 3
    stream.close()


def test_record_store_reads_an_index_with_unaligned_offsets(tmp_path):
    """Edges written before tensors were aligned stay readable, including a tensor whose offset does
    not suit its element size."""
    directory = tmp_path / "old"
    directory.mkdir()
    first, second = torch.arange(3, dtype=torch.int8), rows(9, (2, 3))
    payload = first.numpy().tobytes() + second.numpy().tobytes()
    (directory / "segment-00000.bin").write_bytes(payload)
    entry = dict(segment=0, tensors=dict(ids=[0, 3, "int8", [3]], hidden=[3, 24, "float32", [2, 3]]),
                 xxh3_128=j.xxhash.xxh3_128_hexdigest(payload))
    (directory / "index.json").write_text(json.dumps([entry]))
    _, values = next(j.RecordStore.load(directory, verify=True).records())
    assert torch.equal(values["ids"], first) and torch.equal(values["hidden"], second)


def test_record_store_keeps_a_record_of_only_empty_tensors(tmp_path):
    store = j.RecordStore(tmp_path / "e", durable=True)
    store.append(dict(ids=torch.empty(0, dtype=torch.int64), hidden=torch.empty(0, 3)))
    store.append(dict(ids=torch.arange(2)))
    store.complete()
    loaded = list(j.RecordStore.load(tmp_path / "e", verify=True).records())
    assert loaded[0][1]["ids"].shape == (0,) and loaded[0][1]["hidden"].shape == (0, 3)
    assert torch.equal(loaded[1][1]["ids"], torch.arange(2))


def test_progress_measures_file_and_directory_sync_separately(tmp_path, monkeypatch):
    import stat
    from types import SimpleNamespace

    journal = open_journal(tmp_path)
    clock = 0
    fsync = j.os.fsync

    def record_sync(fd):
        nonlocal clock
        fsync(fd)
        clock += 23 if stat.S_ISDIR(j.os.fstat(fd).st_mode) else 17

    monkeypatch.setattr(j.os, "fsync", record_sync)
    monkeypatch.setattr(j, "time", SimpleNamespace(time=j.time.time, monotonic=j.time.monotonic,
                                                  monotonic_ns=lambda: clock))
    timing = journal.progress(phase="experts", groups_done=1)
    stored = json.loads((tmp_path / "journal/progress.json").read_text())
    assert timing == dict(started_at=stored["time"], create_ns=0, write_flush_ns=0, file_sync_ns=17,
                          close_replace_ns=0, directory_sync_ns=23, cleanup_ns=0)


def test_progress_still_propagates_failed_file_sync(tmp_path, monkeypatch):
    journal = open_journal(tmp_path)
    journal.progress(phase="experts", groups_done=1)

    def fail_sync(fd):
        raise OSError("failed sync")

    monkeypatch.setattr(j.os, "fsync", fail_sync)
    with pytest.raises(OSError, match="failed sync"):
        journal.progress(groups_done=2)
    assert json.loads((tmp_path / "journal/progress.json").read_text())["groups_done"] == 1
    assert not list((tmp_path / "journal").glob(".json-*"))

def test_pre_group_timing_partitions_host_intervals_once(tmp_path, monkeypatch):
    from types import SimpleNamespace

    journal = open_journal(tmp_path)
    ticks = iter([31, 41, 46, 55, 98])
    monkeypatch.setattr(j, "time", SimpleNamespace(time=lambda: 10.0, monotonic_ns=lambda: next(ticks)))
    journal.seal("a")
    clock = journal.begin_unit_timing()
    clock.mark("prepare_ns")
    clock.mark("core_progress_ns")
    assert clock.fields == dict(started_at=10.0, after_seal=True, transition_ns=10,
                                prepare_ns=5, core_progress_ns=9)
    # Retrying before any new seal must not include the abandoned attempt.
    retry = journal.begin_unit_timing()
    assert retry.fields == dict(started_at=10.0, after_seal=False, transition_ns=0)
    journal.close()
