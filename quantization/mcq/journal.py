"""Identity, sealed-layer recovery, the rolling activation edge, events and progress.

Output files are appended as modules and expert groups finish and committed
only when a layer seals: one fsync per file, one small atomic manifest for the
layer, then ``frontier.json`` last. A crash loses at most the open layer. The
restart truncates every planned file to its committed length, checks the last
committed segment of each file with XXH3, and replays the open layer from the
activation edge the last sealed layer wrote.

The edge is a bounded rolling pair of layer boundaries on disk: a layer reads
the one before it and writes the next, and the older one is deleted as soon as
the layer commits.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time

import xxhash

SCHEMA = "mcq-journal-v1"
SEGMENT_BYTES = 256 << 20
STALL_SECONDS = {"experts": 600, "core": 1200}
STOP_SECONDS = 1800
_DTYPES = ("bool", "uint8", "int8", "int16", "int32", "int64", "bfloat16", "float16", "float32", "float64")


class IdentityMismatch(RuntimeError):
    """The run on disk was made with a different numeric identity or file plan."""


class JournalCorrupt(RuntimeError):
    """Committed bytes are missing or differ from the journal."""


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return xxhash.xxh3_128_hexdigest(canonical(value).encode())


def fsync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_json(path, value):
    path = Path(path)
    descriptor, temporary = tempfile.mkstemp(prefix=".json-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as file:
            file.write(canonical(value) + "\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
        fsync_directory(path.parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def tensor_bytes(tensor):
    """The tensor's storage bytes, without a copy when it is contiguous on the host."""
    import torch
    return memoryview(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())


def tensor_digest(tensor):
    return xxhash.xxh3_128_hexdigest(tensor_bytes(tensor))


def file_digest(path):
    """XXH3 of a file's bytes: the identity of one numeric source file."""
    return xxhash.xxh3_128_hexdigest(Path(path).read_bytes())


def numeric_identity(*, source, corpus, recipe, fork_pin, numeric_files, contract):
    """Everything that decides the output bytes. A resume requires the same value.

    ``source`` is ``SnapshotSource.identity()``; ``corpus`` the panel manifest hash;
    ``numeric_files`` the paths of calibrate.py, encode.py, the adapter and the
    codebook modules; ``contract`` the recipe's pinned ``NumericContract``.
    Orchestration (prefetch, windows, worker count, writer scheduling, watchdog)
    is deliberately absent.
    """
    return dict(schema=SCHEMA, source=source, corpus=corpus, recipe=recipe, fork=fork_pin,
                numeric_files={Path(path).name: file_digest(path) for path in numeric_files},
                contract=contract)


class OutputFile:
    """One planned output file, appended in place."""

    def __init__(self, path, committed):
        self.path = path
        self.length = self.committed = committed
        self._fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o644)
        self._hash = xxhash.xxh3_128()

    def append(self, data):
        """Append bytes; return the offset they start at."""
        view = memoryview(data).cast("B")
        offset, done = self.length, 0
        while done < len(view):
            done += os.pwrite(self._fd, view[done:], offset + done)
        self._hash.update(view)
        self.length += len(view)
        return offset

    def _commit(self):
        os.fsync(self._fd)
        segment = dict(start=self.committed, committed=self.length, xxh3_128=self._hash.hexdigest())
        self.committed = self.length
        self._hash = xxhash.xxh3_128()
        return segment

    def close(self):
        os.close(self._fd)


class RecordStore:
    """Ordered tensor records in bounded sequential segment files.

    Durable stores (the activation edge) fsync each segment and keep an XXH3 per
    record; scratch stores (a layer's own intermediate activations) do neither.
    """

    def __init__(self, directory, *, durable, segment_bytes=SEGMENT_BYTES):
        self.directory, self.durable, self.segment_bytes = Path(directory), durable, segment_bytes
        self.directory.mkdir(parents=True, exist_ok=True)
        self.index = []
        self._fd = self._segment = None
        self._offset = 0
        self._complete = False

    @classmethod
    def load(cls, directory, *, verify=False):
        store = cls(directory, durable=True)
        try:
            store.index = json.loads((store.directory / "index.json").read_text())
        except (OSError, ValueError) as error:
            raise JournalCorrupt(f"activation edge has no committed index: {directory}") from error
        store._complete, store._verify = True, verify
        return store

    _verify = False

    def _roll(self):
        if self._fd is not None:
            if self.durable:
                os.fsync(self._fd)
            os.posix_fadvise(self._fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(self._fd)
        self._segment = 0 if self._segment is None else self._segment + 1
        self._fd = os.open(self.directory / f"segment-{self._segment:05d}.bin",
                           os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        self._offset = 0

    def append(self, record):
        """Write one record (name -> tensor); records keep their order."""
        if self._complete:
            raise ValueError("record store is already complete")
        size = sum(value.numel() * value.element_size() for value in record.values())
        if self._fd is None or (self._offset and self._offset + size > self.segment_bytes):
            self._roll()
        entry, state = dict(segment=self._segment, tensors={}), xxhash.xxh3_128()
        for key, value in record.items():
            dtype = str(value.dtype).removeprefix("torch.")
            if dtype not in _DTYPES:
                raise ValueError(f"unsupported record dtype: {dtype}")
            view = tensor_bytes(value)
            done = 0
            while done < len(view):
                done += os.pwrite(self._fd, view[done:], self._offset + done)
            if self.durable:
                state.update(view)
            entry["tensors"][key] = [self._offset, len(view), dtype, list(value.shape)]
            self._offset += len(view)
        if self.durable:
            entry["xxh3_128"] = state.hexdigest()
        self.index.append(entry)
        return len(self.index) - 1

    def complete(self):
        """Finish writing. A durable store is on disk, with its index, when this returns."""
        if self._fd is not None:
            if self.durable:
                os.fsync(self._fd)
            os.posix_fadvise(self._fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(self._fd)
            self._fd = None
        if self.durable:
            atomic_json(self.directory / "index.json", self.index)
        self._complete = True
        return dict(records=len(self.index), index_xxh3_128=digest(self.index))

    def __len__(self):
        return len(self.index)

    def records(self, *keys, start=0, device="cpu"):
        """Yield ``(ordinal, {name: tensor})`` in order, reading only the named tensors."""
        import torch
        if not self._complete:
            raise ValueError("record store is still being written")
        fd = segment = None
        try:
            for ordinal in range(start, len(self.index)):
                entry = self.index[ordinal]
                if entry["segment"] != segment:
                    if fd is not None:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                        os.close(fd)
                    segment = entry["segment"]
                    fd = os.open(self.directory / f"segment-{segment:05d}.bin", os.O_RDONLY)
                values, state = {}, xxhash.xxh3_128()
                # The record's XXH3 covers every tensor, so a checked read of selected
                # keys still reads and hashes the others; it only does not return them.
                checked = self._verify
                for key, (offset, size, dtype, shape) in entry["tensors"].items():
                    wanted = not keys or key in keys
                    if not wanted and not checked:
                        continue
                    raw = bytearray(size)
                    view, done = memoryview(raw), 0
                    while done < size:
                        got = os.preadv(fd, [view[done:]], offset + done)
                        if got <= 0:
                            raise JournalCorrupt(f"truncated activation record {ordinal} in {self.directory}")
                        done += got
                    if checked:
                        state.update(view)
                    if not wanted:
                        continue
                    tensor = (torch.frombuffer(raw, dtype=getattr(torch, dtype)) if size
                              else torch.empty(0, dtype=getattr(torch, dtype))).reshape(shape)
                    values[key] = tensor.to(device)
                if checked and state.hexdigest() != entry["xxh3_128"]:
                    raise JournalCorrupt(f"activation record {ordinal} differs from its journal: {self.directory}")
                if keys and len(values) != len(keys):
                    raise KeyError(f"record {ordinal} lacks {set(keys) - values.keys()}")
                yield ordinal, values
        finally:
            if fd is not None:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                os.close(fd)


class Journal:
    """One run's durable state under ``root``; the package files live under ``output``."""

    def __init__(self, root, output, identity, files):
        self.root, self.output = Path(root), Path(output)
        self.identity, self.key = identity, digest(identity)
        self.planned = list(files)
        if len(set(self.planned)) != len(self.planned) or any(
                Path(name).is_absolute() or ".." in Path(name).parts for name in self.planned):
            raise ValueError("planned output files must be distinct relative paths")
        for directory in (self.root, self.root / "layers", self.root / "edge", self.output):
            directory.mkdir(parents=True, exist_ok=True)
        self.sealed, self.chain, self.edge_unit = [], digest(dict(identity=self.key)), None
        self._committed = dict.fromkeys(self.planned, 0)
        self._files, self._open_chain, self._edge = {}, None, None
        self._new_directories = set()
        self._events = None
        self._progress = dict(phase="audit", unit=None, groups_done=0, groups=0)
        self._beat = time.monotonic()
        self._recover()
        self._open_chain = self.chain

    # Recovery.
    def _recover(self):
        plan_path, frontier_path = self.root / "identity.json", self.root / "frontier.json"
        if plan_path.exists():
            saved = json.loads(plan_path.read_text())
            if saved.get("key") != self.key or saved.get("files") != self.planned:
                raise IdentityMismatch("this run root holds a different numeric identity or file plan; "
                                       "a resume needs the same identity")
        else:
            if frontier_path.exists() or any((self.root / "layers").iterdir()):
                raise JournalCorrupt("journal has sealed layers but no identity")
            atomic_json(plan_path, dict(schema=SCHEMA, key=self.key, identity=self.identity, files=self.planned))
        last = None
        if frontier_path.exists():
            frontier = json.loads(frontier_path.read_text())
            if frontier.get("key") != self.key:
                raise IdentityMismatch("frontier belongs to a different numeric identity")
            self.sealed, self.chain = list(frontier["units"]), frontier["chain"]
            self.edge_unit = frontier["edge"]
            self._committed.update(frontier["files"])
            last = json.loads(self._layer_path(len(self.sealed) - 1).read_text())
            if last["unit"] != self.sealed[-1] or last["chain"] != self.chain:
                raise JournalCorrupt("last layer manifest disagrees with the frontier")
        self.resumed = bool(self.sealed)
        # A manifest past the frontier belongs to a layer whose commit did not finish.
        keep = {self._layer_path(ordinal).name for ordinal in range(len(self.sealed))}
        for path in (self.root / "layers").iterdir():
            if path.name not in keep:
                path.unlink()
        for name in self.planned:
            path, committed = self.output / name, self._committed[name]
            if not path.exists():
                if committed:
                    raise JournalCorrupt(f"committed output file is missing: {name}")
                continue
            size = path.stat().st_size
            if size < committed:
                raise JournalCorrupt(f"output file {name} is shorter ({size}) than its committed length ({committed})")
            if size > committed:
                os.truncate(path, committed)
        if last is not None:
            for name, segment in last["files"].items():
                self._check_segment(name, segment)
        for path in (self.root / "edge").iterdir():
            if path.name != self._edge_name(self.edge_unit):
                shutil.rmtree(path)
        shutil.rmtree(self.root / "scratch", ignore_errors=True)

    def _check_segment(self, name, segment):
        """The committed-prefix check: the last sealed layer's bytes of one file."""
        state, offset = xxhash.xxh3_128(), segment["start"]
        with (self.output / name).open("rb") as file:
            file.seek(offset)
            while offset < segment["committed"]:
                block = file.read(min(8 << 20, segment["committed"] - offset))
                if not block:
                    break
                state.update(block)
                offset += len(block)
        if offset != segment["committed"] or state.hexdigest() != segment["xxh3_128"]:
            raise JournalCorrupt(f"committed bytes of {name} differ from the journal")

    def _layer_path(self, ordinal):
        return self.root / "layers" / f"{ordinal:05d}.json"

    @staticmethod
    def _edge_name(unit):
        return "none" if unit is None else xxhash.xxh3_64_hexdigest(unit.encode())

    # Output files and the packed chain of the open layer.
    def file(self, name):
        if name not in self._committed:
            raise KeyError(f"{name} is not a planned output file")
        if name not in self._files:
            path = self.output / name
            path.parent.mkdir(parents=True, exist_ok=True)
            self._files[name] = OutputFile(path, self._committed[name])
            self._new_directories.update(parent for parent in path.parents if self.output in (parent, *parent.parents))
        return self._files[name]

    def packed(self, module, tensors):
        """Advance the causal chain with one sealed module's packed bytes; return its digest."""
        value = digest({key: tensor_digest(tensor) for key, tensor in tensors.items()})
        self._open_chain = digest(dict(previous=self._open_chain, module=module, packed=value))
        return value

    def upstream_key(self, module):
        """Cache key of ``module``'s Hessian: the identity and every module packed before it."""
        return digest(dict(identity=self.key, module=module, upstream=self._open_chain))

    # The rolling activation edge.
    def edge(self):
        """The boundary the last sealed unit wrote: the open unit's input."""
        if self.edge_unit is None:
            raise ValueError("no activation edge is committed yet")
        return RecordStore.load(self.root / "edge" / self._edge_name(self.edge_unit), verify=self.resumed)

    def next_edge(self, unit):
        """Open the boundary ``unit`` writes. It becomes the edge when ``unit`` seals."""
        if self._edge is not None:
            raise ValueError("the open unit already has an edge writer")
        directory = self.root / "edge" / self._edge_name(unit)
        shutil.rmtree(directory, ignore_errors=True)
        self._edge = (unit, RecordStore(directory, durable=True))
        return self._edge[1]

    def scratch(self, unit, name):
        """A layer-local record store, lost with the open layer."""
        directory = self.root / "scratch" / self._edge_name(unit) / name
        shutil.rmtree(directory, ignore_errors=True)
        return RecordStore(directory, durable=False)

    # Commit.
    def seal(self, unit, evidence=None):
        """Commit the open unit: file fsyncs, the layer manifest, then the frontier last."""
        if unit in self.sealed:
            raise ValueError(f"unit {unit} is already sealed")
        edge = None
        if self._edge is not None:
            if self._edge[0] != unit:
                raise ValueError("edge writer belongs to another unit")
            edge = self._edge[1].complete()
            fsync_directory(self.root / "edge")
        segments = {}
        for name, file in sorted(self._files.items()):
            if file.length != file.committed:
                segments[name] = file._commit()
                self._committed[name] = file.committed
        # A file created in this layer is durable only once its directory entries are.
        for directory in sorted(self._new_directories | {self.output}):
            fsync_directory(directory)
        self._new_directories.clear()
        ordinal = len(self.sealed)
        atomic_json(self._layer_path(ordinal), dict(
            unit=unit, ordinal=ordinal, key=self.key, files=segments, chain=self._open_chain,
            edge=edge, evidence=evidence or {}))
        previous = self.edge_unit
        if edge is not None:
            self.edge_unit = unit
        self.sealed.append(unit)
        self.chain = self._open_chain
        atomic_json(self.root / "frontier.json", dict(
            key=self.key, units=self.sealed, chain=self.chain, edge=self.edge_unit, files=self._committed))
        # Committed: the older boundary and this layer's scratch are no longer needed.
        if edge is not None and previous is not None:
            shutil.rmtree(self.root / "edge" / self._edge_name(previous), ignore_errors=True)
        shutil.rmtree(self.root / "scratch", ignore_errors=True)
        self._edge = None
        self.resumed = False
        self.event("seal", unit=unit, ordinal=ordinal)

    def evidence(self, unit):
        return json.loads(self._layer_path(self.sealed.index(unit)).read_text())["evidence"]

    def committed(self):
        """Planned file -> committed length."""
        return dict(self._committed)

    def close(self):
        for file in self._files.values():
            file.close()
        self._files.clear()
        if self._events is not None:
            self._events.close()
            self._events = None

    # Events and progress.
    def event(self, kind, **fields):
        """One line in events.jsonl: timings, memory by named owner, prefetch waits, bytes read."""
        if self._events is None:
            self._events = (self.root / "events.jsonl").open("a")
        self._events.write(canonical(dict(event=kind, time=time.time(), **fields)) + "\n")
        self._events.flush()

    def progress(self, **fields):
        """Update progress.json (phase, unit, groups done, ETA) and tell the watchdog work advanced."""
        self._progress.update(fields)
        self._beat = time.monotonic()
        atomic_json(self.root / "progress.json", dict(self._progress, time=time.time()))

    def stall(self, now=None):
        """``None``, ``"alert"`` (phase-aware stall) or ``"stop"`` (30 minutes without progress)."""
        idle = (time.monotonic() if now is None else now) - self._beat
        if idle >= STOP_SECONDS:
            return "stop"
        limit = STALL_SECONDS.get(self._progress["phase"])
        return "alert" if limit is not None and idle >= limit else None


class Watchdog:
    """Polls ``Journal.stall``: alerts once per stall, then asks the run to stop cleanly."""

    def __init__(self, journal, on_alert, on_stop, *, interval=30.0):
        self._journal, self._on_alert, self._on_stop = journal, on_alert, on_stop
        self._interval, self._done = interval, threading.Event()
        self._thread = threading.Thread(target=self._run, name="mcq-watchdog", daemon=True)
        self._thread.start()

    def _run(self):
        alerted = None
        while not self._done.wait(self._interval):
            state = self._journal.stall()
            if state == "stop":
                self._on_stop(dict(self._journal._progress))
                return
            if state == "alert" and alerted != self._journal._beat:
                alerted = self._journal._beat
                self._on_alert(dict(self._journal._progress))

    def close(self):
        self._done.set()
        self._thread.join()
