"""Concurrent worker bookkeeping during an MCQ watchdog report."""
from collections import UserDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcq import cli, encode


def test_report_snapshots_workers_and_releases_them_before_logging(monkeypatch, tmp_path):
    # Check the lock explicitly: copying a plain dict can appear atomic under the GIL.
    class GuardedEntries(UserDict):
        def __iter__(self):
            assert encode._batch_lock.locked()
            # Both workers start leaving their contexts during the first snapshot.
            if self.data:
                finish.wait()
            return super().__iter__()

        def __setitem__(self, key, value):
            assert encode._batch_lock.locked()
            super().__setitem__(key, value)

        def __delitem__(self, key):
            assert encode._batch_lock.locked()
            super().__delitem__(key)

    monkeypatch.setattr(encode, "_open_encodes", GuardedEntries())
    monkeypatch.setattr(encode, "_batch_pace", {})
    active = threading.Barrier(3, timeout=5)
    finish = threading.Barrier(3, timeout=5)

    def worker(name, batch):
        with encode._open_encode([name, None], 4, batch=batch):
            active.wait()
            finish.wait()
            if batch:
                raise RuntimeError("failed batch")

    def event(kind, *, encodes):
        assert kind == "stop"
        single.result(timeout=5)
        with pytest.raises(RuntimeError, match="failed batch"):
            batched.result(timeout=5)
        assert not encode.snapshot_encodes() and not encode._open_batches
        assert sorted(row["modules"] for row in encodes.values()) == [["a"], ["b"]]

    (tmp_path / "edge").mkdir()
    with ThreadPoolExecutor(max_workers=2) as pool:
        single = pool.submit(worker, "a", None)
        batched = pool.submit(worker, "b", 2)
        active.wait()
        cli._report_hung(SimpleNamespace(root=tmp_path, event=event), {}, "stalled")
