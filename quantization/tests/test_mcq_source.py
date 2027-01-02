"""Streaming source: manifest and extent checks, disk prefetch order, leases, caps and injected faults."""
import errno
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcq import source as src


def write_shard(path, tensors):
    header, payload = {}, b""
    for name, tensor in tensors.items():
        raw = tensor.contiguous().view(torch.uint8).numpy().tobytes()
        code = {torch.bfloat16: "BF16", torch.float32: "F32", torch.int32: "I32"}[tensor.dtype]
        header[name] = dict(dtype=code, shape=list(tensor.shape), data_offsets=[len(payload), len(payload) + len(raw)])
        payload += raw
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    path.write_bytes(struct.pack("<Q", len(text)) + text + payload)


def tensors(seed, layers=4, experts=6):
    generator = torch.Generator().manual_seed(seed)
    values = {}
    for layer in range(layers):
        values[f"layers.{layer}.core.weight"] = torch.randn(48, 32, generator=generator).to(torch.bfloat16)
        values[f"layers.{layer}.norm.weight"] = torch.randn(32, generator=generator)
        values[f"layers.{layer}.experts.up"] = torch.randn(experts, 16, 32, generator=generator).to(torch.bfloat16)
    return values


@pytest.fixture
def snapshot(tmp_path):
    root = tmp_path / "snapshot"
    root.mkdir()
    values = tensors(11)
    names = list(values)
    write_shard(root / "model-00001.safetensors", {name: values[name] for name in names[:7]})
    write_shard(root / "model-00002.safetensors", {name: values[name] for name in names[7:]})
    return root, values


def plan_for(source, layers=4, experts=6, group=2):
    inventory, plan = source.inventory(), []
    for layer in range(layers):
        prefix = f"layers.{layer}."
        plan.append(src.ReadUnit(f"L{layer}/core", (inventory[prefix + "core.weight"], inventory[prefix + "norm.weight"]),
                                 f"L{layer}"))
        stack = inventory[prefix + "experts.up"]
        for start in range(0, experts, group):
            plan.append(src.ReadUnit(f"L{layer}/experts-{start}", tuple(
                stack.rows(e, e + 1, f"{prefix}experts.{e}.up") for e in range(start, start + group)), f"L{layer}"))
    return plan


class Event:
    """Stands in for torch.cuda.Event: an H2D copy that completes when the test says so."""
    def __init__(self):
        self.done = False
        self.queried = threading.Event()

    def query(self):
        self.queried.set()
        return self.done


def wait_until(condition):
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.005)


def test_streams_exact_bytes_in_adapter_order_and_deletes_scratch(snapshot, tmp_path):
    root, values = snapshot
    source = src.SnapshotSource(root)
    plan = plan_for(source)
    scratch = tmp_path / "scratch"
    with source.open(plan, scratch) as prefetcher:
        for unit in plan:
            with prefetcher.take(unit.id) as lease:
                for extent in unit.extents:
                    tensor = lease.tensors[extent.name]
                    if ".experts." in extent.name:
                        layer, expert = extent.name.split(".")[1], int(extent.name.split(".")[3])
                        expected = values[f"layers.{layer}.experts.up"][expert:expert + 1]
                    else:
                        expected = values[extent.name]
                    assert tensor.dtype == expected.dtype and torch.equal(tensor, expected)
                    assert bytes(lease.raw(extent.name)) == expected.contiguous().view(torch.uint8).numpy().tobytes()
        stats = prefetcher.stats()
    assert stats["bytes_copied"] == stats["bytes_loaded"] == sum(unit.nbytes for unit in plan)
    assert stats["peak_disk_bytes"] <= prefetcher.disk_bytes and stats["peak_ram_bytes"] <= prefetcher.ram_bytes
    assert list(scratch.iterdir()) == []


def test_identity_is_host_independent_and_manifest_records_stat(snapshot):
    root, _ = snapshot
    source = src.SnapshotSource(root, repo="org/model", revision="abc")
    identity, manifest = source.identity(), source.manifest()
    assert identity["repo"] == "org/model" and identity["revision"] == "abc"
    for name, row in manifest.items():
        stat = (root / name).stat()
        assert (row["size"], row["mtime_ns"], row["inode"], row["device"]) == (
            stat.st_size, stat.st_mtime_ns, stat.st_ino, stat.st_dev)
        assert set(identity["files"][name]) == {"size", "lfs_oid", "header_xxh3_128"}
    assert "sha256" not in json.dumps(manifest)


def test_hub_cache_layout_gives_repo_revision_and_blob_oid(tmp_path):
    oid = "ab" * 32
    blobs = tmp_path / "models--org--name" / "blobs"
    snap = tmp_path / "models--org--name" / "snapshots" / "rev1"
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)
    write_shard(blobs / oid, {"w": torch.randn(4, 4, generator=torch.Generator().manual_seed(1))})
    (snap / "model.safetensors").symlink_to(blobs / oid)
    source = src.SnapshotSource(snap)
    assert (source.repo, source.revision) == ("org/name", "rev1")
    assert source.identity()["files"]["model.safetensors"]["lfs_oid"] == oid


@pytest.mark.parametrize("damage", ["hole", "geometry", "short"])
def test_audit_refuses_headers_that_disagree_with_the_file(tmp_path, damage):
    root = tmp_path / "snapshot"
    root.mkdir()
    path = root / "model.safetensors"
    write_shard(path, {"a": torch.randn(4, 4, generator=torch.Generator().manual_seed(1)),
                       "b": torch.randn(2, 4, generator=torch.Generator().manual_seed(2))})
    raw = path.read_bytes()
    size, = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8:8 + size])
    if damage == "hole":
        header["b"]["data_offsets"] = [72, 104]
    elif damage == "geometry":
        header["a"]["shape"] = [4, 5]
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    body = raw[8 + size:-4] if damage == "short" else raw[8 + size:]
    path.write_bytes(struct.pack("<Q", len(text)) + text + body)
    with pytest.raises(ValueError):
        src.SnapshotSource(root)


def test_extents_outside_the_header_are_refused(snapshot, tmp_path):
    root, _ = snapshot
    source = src.SnapshotSource(root)
    extent = source.inventory()["layers.0.core.weight"]
    for bad in (src.Extent("x", extent.file, extent.offset + 2, extent.nbytes, "BF16", extent.shape),
                src.Extent("x", extent.file, extent.offset + 1, 2, "BF16", (1,)),
                src.Extent("x", extent.file, extent.offset, 4, "F32", (1,)),
                src.Extent("x", "other.safetensors", extent.offset, extent.nbytes, "BF16", extent.shape)):
        with pytest.raises(ValueError):
            source.open([src.ReadUnit("u", (bad,))], tmp_path / "scratch")


def test_oversized_units_are_refused_or_split(snapshot, tmp_path):
    root, _ = snapshot
    source = src.SnapshotSource(root)
    plan = plan_for(source)
    largest = max(unit.buffer_bytes for unit in plan)
    with pytest.raises(src.OversizedUnit, match="RAM window"):
        source.open(plan, tmp_path / "scratch", ram_bytes=largest - 1)
    with pytest.raises(src.OversizedUnit, match="disk window"):
        source.open(plan, tmp_path / "scratch", disk_bytes=largest - 1)
    group = plan[1]
    parts = src.split_unit(group, group.buffer_bytes // 2)
    assert [part.id for part in parts] == [f"{group.id}/0", f"{group.id}/1"]
    assert [e for part in parts for e in part.extents] == list(group.extents)
    assert all(part.layer == group.layer for part in parts)
    assert src.split_unit(group, group.buffer_bytes) == [group]
    with pytest.raises(src.OversizedUnit, match=str(group.extents[0].nbytes)):
        src.split_unit(group, group.extents[0].nbytes - 1)


def test_default_windows_are_one_layer_on_disk_and_two_units_in_ram(snapshot):
    root, _ = snapshot
    plan = plan_for(src.SnapshotSource(root))
    sizes = [unit.buffer_bytes for unit in plan]
    assert src.default_disk_window(plan) == sum(sizes[:4])
    assert src.default_ram_window(plan) == max(a + b for a, b in zip(sizes, sizes[1:]))


def test_disk_window_bounds_the_look_ahead(snapshot, tmp_path):
    root, _ = snapshot
    source = src.SnapshotSource(root)
    plan = plan_for(source)
    scratch = tmp_path / "scratch"
    with source.open(plan, scratch) as prefetcher:
        deadline = time.monotonic() + 10
        while prefetcher.stats()["units"] < 4 and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.1)
        # One layer staged, nothing taken: the copier waits and no RAM is held.
        assert prefetcher.stats()["units"] == 4 and len(list(scratch.iterdir())) == 4
        assert prefetcher.stats()["peak_ram_bytes"] == 0
        assert sum(path.stat().st_size for path in scratch.iterdir()) <= prefetcher.disk_bytes
        prefetcher.take(plan[0].id).release()
        deadline = time.monotonic() + 10
        while prefetcher.stats()["units"] < 5 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert prefetcher.stats()["units"] == 5
        assert prefetcher.stats()["peak_disk_bytes"] <= prefetcher.disk_bytes


def test_a_cancelled_take_of_an_unstaged_unit_returns_none_and_takes_nothing(snapshot, tmp_path):
    root, _ = snapshot
    source = src.SnapshotSource(root)
    plan = plan_for(source)
    with source.open(plan, tmp_path / "scratch") as prefetcher:
        cancel = threading.Event()
        started = time.monotonic()
        threading.Timer(0.2, cancel.set).start()
        # The disk window stages one layer: with nothing taken, a later unit never arrives.
        assert prefetcher.take(plan[-1].id, cancel=cancel) is None
        assert 0.2 <= time.monotonic() - started < 5
        assert prefetcher.stats()["peak_ram_bytes"] == 0
        prefetcher.take(plan[0].id).release()            # nothing was taken: the plan proceeds
        prefetcher.take(plan[1].id).release()


def test_ram_window_counts_active_leases_and_waits_for_the_h2d_event(snapshot, tmp_path):
    root, values = snapshot
    source = src.SnapshotSource(root)
    plan = plan_for(source)[1:4]   # three equal expert groups
    size = plan[0].buffer_bytes
    with source.open(plan, tmp_path / "scratch", ram_bytes=2 * size) as prefetcher:
        first, second = prefetcher.take(plan[0].id), prefetcher.take(plan[1].id)
        # Wait for plan[2] to finish disk staging before timing the RAM-window wait.
        wait_until(lambda: prefetcher.stats()["units"] == len(plan))
        kept = first.tensors[plan[0].extents[0].name]
        expected = kept.clone()
        result = {}
        ram_blocked = threading.Event()
        cv_wait = prefetcher._cv.wait

        def wait_on_ram(timeout=None):
            if plan[2].id in prefetcher._taken:
                ram_blocked.set()
            return cv_wait(timeout)

        prefetcher._cv.wait = wait_on_ram
        thread = threading.Thread(target=lambda: result.update(lease=prefetcher.take(plan[2].id)))
        thread.start()
        assert ram_blocked.wait(10)
        time.sleep(0.15)
        assert thread.is_alive()                # both buffers leased: the cap includes active leases
        event = Event()
        first.release(after=event)
        assert event.queried.wait(10)
        time.sleep(0.15)
        assert thread.is_alive()                # released, but its H2D copy is still in flight
        assert torch.equal(kept, expected)      # so the buffer was not refilled
        event.done = True
        thread.join(10)
        assert not thread.is_alive()
        assert not torch.equal(kept, expected)  # reused only after the event completed
        assert prefetcher.stats()["peak_ram_bytes"] == 2 * size
        assert prefetcher.stats()["ram_blocked_seconds"] > 0.25
        second.release()
        result["lease"].release()


def test_double_release_and_use_after_release_raise(snapshot, tmp_path):
    root, _ = snapshot
    source = src.SnapshotSource(root)
    plan = plan_for(source)[:2]
    with source.open(plan, tmp_path / "scratch") as prefetcher:
        lease = prefetcher.take(plan[0].id)
        lease.release()
        with pytest.raises(src.LeaseError, match="twice"):
            lease.release()
        with pytest.raises(src.LeaseError, match="after release"):
            lease.tensors
        with pytest.raises(src.LeaseError):
            lease.raw(plan[0].extents[0].name)
        with pytest.raises(KeyError):
            prefetcher.take(plan[0].id)
        with pytest.raises(KeyError):
            prefetcher.take("missing")


class FaultIO(src.PosixIO):
    def __init__(self, fail_after=None, failures=0, error=errno.EIO, short=False, truncate_at=None):
        self.calls, self.fail_after, self.failures = 0, fail_after, failures
        self.error, self.short, self.truncate_at = error, short, truncate_at
        self.armed = False
        self._lock = threading.Lock()    # copy-pool stripes call preadv together

    def preadv(self, fd, buffers, offset):
        if self.armed:
            with self._lock:
                self.calls += 1
                inject = self.fail_after is not None and self.calls > self.fail_after and self.failures
                if inject:
                    self.failures -= 1
            if inject:
                raise OSError(self.error, "injected")
            if self.truncate_at is not None and offset >= self.truncate_at:
                return 0
            if self.short:
                buffers = [buffers[0][:max(1, len(buffers[0]) // 3)]]
        return os.preadv(fd, buffers, offset)


def drain(source, plan, scratch, **options):
    with source.open(plan, scratch, **options) as prefetcher:
        loaded = {}
        for unit in plan:
            with prefetcher.take(unit.id) as lease:
                loaded.update({name: tensor.clone() for name, tensor in lease.tensors.items()})
        return loaded, prefetcher.stats()


def test_transient_eio_is_retried_and_short_reads_are_completed(snapshot, tmp_path):
    root, _ = snapshot
    clean, _ = drain(src.SnapshotSource(root), plan_for(src.SnapshotSource(root)), tmp_path / "a")
    io = FaultIO(fail_after=3, failures=4, short=True)
    source = src.SnapshotSource(root, io=io)
    io.armed = True
    loaded, stats = drain(source, plan_for(source), tmp_path / "b")
    assert stats["retries"] == 4
    assert loaded.keys() == clean.keys() and all(torch.equal(loaded[k], clean[k]) for k in clean)


def test_persistent_eio_surfaces_from_take_after_the_bounded_retry(snapshot, tmp_path):
    root, _ = snapshot
    io = FaultIO(fail_after=2, failures=10**6)
    source = src.SnapshotSource(root, io=io)
    plan = plan_for(source)
    io.armed = True
    with source.open(plan, tmp_path / "scratch", retry_seconds=0.2, stripes=1) as prefetcher:
        with pytest.raises(OSError, match="failed for 0.2 s") as caught:
            for unit in plan:
                prefetcher.take(unit.id).release()
        assert caught.value.errno == errno.EIO


def test_truncated_source_stops_the_run(snapshot, tmp_path):
    root, _ = snapshot
    io = FaultIO()
    source = src.SnapshotSource(root, io=io)
    plan = plan_for(source)
    io.truncate_at = plan[2].extents[0].offset
    io.armed = True
    with source.open(plan, tmp_path / "scratch") as prefetcher:
        with pytest.raises(src.SourceChanged, match="shorter"):
            for unit in plan:
                prefetcher.take(unit.id).release()


def test_file_replaced_after_audit_is_refused(snapshot, tmp_path):
    root, values = snapshot
    source = src.SnapshotSource(root)
    plan = plan_for(source)
    path = root / "model-00002.safetensors"
    replacement = path.read_bytes()
    path.unlink()
    path.write_bytes(replacement)          # same bytes, new inode and mtime
    with source.open(plan, tmp_path / "scratch") as prefetcher:
        with pytest.raises(src.SourceChanged, match="changed after audit"):
            for unit in plan:
                prefetcher.take(unit.id).release()


def test_file_modified_between_units_is_refused(snapshot, tmp_path):
    root, _ = snapshot
    source = src.SnapshotSource(root)
    plan = plan_for(source)[:8]            # all in the first shard, two layers
    with source.open(plan, tmp_path / "scratch") as prefetcher:
        # One layer fills the disk window, so plan[4:] cannot be copied until a take.
        # Mutate before that take: staged units are served from scratch and skip the
        # mtime check, so a late utime would miss SourceChanged under CPU load.
        wait_until(lambda: prefetcher.stats()["units"] == 4)
        os.utime(root / "model-00001.safetensors", ns=(1, 1))
        for unit in plan[:4]:
            prefetcher.take(unit.id).release()
        with pytest.raises(src.SourceChanged):
            for unit in plan[4:]:
                prefetcher.take(unit.id).release()


def test_stale_scratch_from_a_killed_run_is_cleared_and_other_files_kept(snapshot, tmp_path):
    root, _ = snapshot
    source = src.SnapshotSource(root)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / "unit-000003.mcq").write_bytes(b"stale")
    (scratch / "notes.txt").write_text("keep")
    plan = plan_for(source)
    drain(source, plan, scratch)
    assert [path.name for path in scratch.iterdir()] == ["notes.txt"]


def test_close_with_units_still_staged_leaves_no_scratch(snapshot, tmp_path):
    root, _ = snapshot
    source = src.SnapshotSource(root)
    scratch = tmp_path / "scratch"
    prefetcher = source.open(plan_for(source), scratch)
    prefetcher.take("L0/core").release()
    prefetcher.close()
    assert list(scratch.iterdir()) == []
    with pytest.raises(RuntimeError, match="closed"):
        prefetcher.take("L3/core")


class Gate:
    """Holds the call that reaches it until ``go``; ``reached`` says that it is waiting there."""
    def __init__(self):
        self.reached, self.go = threading.Event(), threading.Event()

    def wait(self):
        self.reached.set()
        assert self.go.wait(30)


class StalledIO(src.PosixIO):
    """A source whose read at ``offset`` does not return until the gate opens. Counts open shards."""
    def __init__(self):
        self.gate, self.offset, self.opened = Gate(), None, 0

    def open(self, path):
        self.opened += 1
        return src.PosixIO.open(path)

    def close(self, fd):
        self.opened -= 1
        src.PosixIO.close(fd)

    def preadv(self, fd, buffers, offset):
        if offset == self.offset:
            self.gate.wait()
        return os.preadv(fd, buffers, offset)


def test_close_during_a_copy_removes_its_partial_file(snapshot, tmp_path, monkeypatch):
    root, _ = snapshot
    monkeypatch.setattr(src, "COPY_CHUNK_BYTES", 256)
    gate, pwrite = Gate(), os.pwrite

    def paused(fd, data, offset):
        written = pwrite(fd, data, offset)
        if os.readlink(f"/proc/self/fd/{fd}").endswith("unit-000002.mcq"):
            gate.wait()                     # the first chunk is written, the rest of the unit is not
        return written

    monkeypatch.setattr(os, "pwrite", paused)
    source = src.SnapshotSource(root)
    scratch = tmp_path / "scratch"
    prefetcher = source.open(plan_for(source), scratch)
    assert gate.reached.wait(10)
    closer = threading.Thread(target=prefetcher.close)
    closer.start()
    wait_until(lambda: prefetcher._stop)
    gate.go.set()
    closer.join(10)
    assert not closer.is_alive() and list(scratch.iterdir()) == []
    with pytest.raises(RuntimeError, match="closed"):
        prefetcher.take("L0/experts-2")


def test_close_does_not_wait_for_a_stalled_source(snapshot, tmp_path, monkeypatch):
    root, _ = snapshot
    monkeypatch.setattr(src, "CLOSE_SECONDS", 0.2)
    io = StalledIO()
    source = src.SnapshotSource(root, io=io)
    plan, scratch = plan_for(source), tmp_path / "scratch"
    io.offset = plan[1].extents[0].offset
    prefetcher = source.open(plan, scratch)
    assert io.gate.reached.wait(10)
    started = time.monotonic()
    prefetcher.close()
    assert time.monotonic() - started < 5
    assert list(scratch.iterdir()) == [] and io.opened == 1
    with source.open(plan[4:], scratch) as following:      # the next run owns the directory now
        following.take(plan[4].id).release()
        io.gate.go.set()
        wait_until(lambda: not prefetcher._thread.is_alive())
        following.take(plan[5].id).release()
    assert list(scratch.iterdir()) == [] and io.opened == 0


def test_a_stalled_source_does_not_hold_up_interpreter_exit(snapshot, tmp_path):
    root, _ = snapshot
    code = f"""
import sys, threading
sys.path.insert(0, {str(Path(src.__file__).parents[1])!r})
from mcq import source as src
src.CLOSE_SECONDS = 0.1
source = src.SnapshotSource({str(root)!r})
reached = threading.Event()
def stalled(fd, buffers, offset):
    reached.set()
    threading.Event().wait()
source.io.preadv = stalled
with source.open([src.ReadUnit("all", tuple(source.inventory().values()))], {str(tmp_path / "scratch")!r}):
    assert reached.wait(10)
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=30)
    assert list((tmp_path / "scratch").iterdir()) == []


def test_a_failed_stripe_surfaces_while_another_is_stalled(snapshot, tmp_path, monkeypatch):
    root, _ = snapshot
    monkeypatch.setattr(src, "CLOSE_SECONDS", 0.2)
    io = StalledIO()
    source = src.SnapshotSource(root, io=io)
    plan, scratch = plan_for(source), tmp_path / "scratch"
    stalled, failing = plan[1].extents
    io.offset = stalled.offset
    preadv = io.preadv

    def faulty(fd, buffers, offset):
        if offset == failing.offset:
            assert io.gate.reached.wait(10)
            return 0
        return preadv(fd, buffers, offset)

    io.preadv = faulty
    written, pwrite = [], os.pwrite

    def recorded(fd, data, offset):
        written.append(os.readlink(f"/proc/self/fd/{fd}"))
        return pwrite(fd, data, offset)

    monkeypatch.setattr(os, "pwrite", recorded)
    with source.open(plan, scratch) as prefetcher:
        prefetcher.take(plan[0].id).release()
        with pytest.raises(src.SourceChanged, match="shorter"):
            prefetcher.take(plan[1].id)
    assert list(scratch.iterdir()) == []
    written.clear()
    io.gate.go.set()
    wait_until(lambda: not prefetcher._thread.is_alive())
    # The late stripe wrote to its own removed file, not to whatever reused the descriptor.
    assert [Path(path).name for path in written] == ["unit-000001.mcq (deleted)"]


def test_a_second_reader_of_one_unit_is_refused(snapshot, tmp_path):
    root, _ = snapshot
    io = StalledIO()
    source = src.SnapshotSource(root, io=io)
    plan = plan_for(source)
    io.offset = plan[1].extents[0].offset
    results = []

    def read():
        try:
            results.append(prefetcher.take(plan[1].id))
        except KeyError as error:
            results.append(error)

    with source.open(plan, tmp_path / "scratch") as prefetcher:
        readers = [threading.Thread(target=read, daemon=True) for _ in range(2)]
        for reader in readers:
            reader.start()
        assert io.gate.reached.wait(10)
        time.sleep(0.05)                    # both readers wait for the same unit
        io.gate.go.set()
        for reader in readers:
            reader.join(10)
        assert sorted(type(result).__name__ for result in results) == ["KeyError", "Lease"]


def test_a_scratch_directory_in_use_is_refused_and_left_alone(snapshot, tmp_path):
    root, _ = snapshot
    source = src.SnapshotSource(root)
    plan, scratch = plan_for(source), tmp_path / "scratch"
    with source.open(plan, scratch) as prefetcher:
        wait_until(lambda: prefetcher.stats()["units"] == 4)
        staged = sorted(scratch.iterdir())
        with pytest.raises(RuntimeError, match="in use"):
            source.open(plan, scratch)
        assert sorted(scratch.iterdir()) == staged
        prefetcher.take(plan[0].id).release()


@pytest.fixture
def undeletable(monkeypatch):
    """Scratch file names whose deletion fails while they are in this set."""
    names, unlink = set(), Path.unlink

    def refused(path, missing_ok=False):
        if path.name in names:
            raise PermissionError(errno.EACCES, "injected", str(path))
        unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", refused)
    return names


def test_a_take_that_cannot_delete_its_file_returns_the_buffer_and_close_retries(snapshot, tmp_path, undeletable):
    root, _ = snapshot
    source = src.SnapshotSource(root)
    plan, scratch = plan_for(source)[1:3], tmp_path / "scratch"      # two equal units, RAM for one
    undeletable.add("unit-000000.mcq")
    with source.open(plan, scratch, ram_bytes=plan[0].buffer_bytes) as prefetcher:
        with pytest.raises(PermissionError):
            prefetcher.take(plan[0].id)
        reader = threading.Thread(target=lambda: prefetcher.take(plan[1].id).release(), daemon=True)
        reader.start()
        reader.join(10)
        assert not reader.is_alive()
        undeletable.clear()
    assert list(scratch.iterdir()) == []


def test_close_that_cannot_delete_a_file_still_deletes_the_rest_and_frees_the_directory(
        snapshot, tmp_path, undeletable):
    root, _ = snapshot
    source = src.SnapshotSource(root)
    plan, scratch = plan_for(source), tmp_path / "scratch"
    prefetcher = source.open(plan, scratch)
    wait_until(lambda: prefetcher.stats()["units"] == 4)
    undeletable.add("unit-000000.mcq")
    with pytest.raises(PermissionError):
        prefetcher.close()
    assert [path.name for path in scratch.iterdir()] == ["unit-000000.mcq"]
    with pytest.raises(RuntimeError):
        prefetcher._load_pool.submit(int)
    undeletable.clear()
    drain(source, plan, scratch)            # the next run gets the directory and clears the file
    assert list(scratch.iterdir()) == []


def test_a_table_in_parts_covers_every_row_once(snapshot):
    source = src.SnapshotSource(snapshot[0])
    extent = source.inventory()["layers.0.core.weight"]             # 48 rows of 64 bytes
    parts = extent.parts(7 * 64)
    assert [part.shape[0] for part in parts] == [7] * 6 + [6] and {part.whole for part in parts} == {extent.name}
    assert parts[0].offset == extent.offset and sum(part.nbytes for part in parts) == extent.nbytes
    assert all(a.offset + a.nbytes == b.offset for a, b in zip(parts, parts[1:]))
    with pytest.raises(src.OversizedUnit):
        extent.parts(63)
