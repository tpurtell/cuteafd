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
import queue
import shutil
import tempfile
import threading
import time
import weakref

import xxhash

SCHEMA = "mcq-journal-v1"
SEGMENT_BYTES = 256 << 20
IO_ALIGNMENT = 4096          # direct I/O offsets, lengths and buffers
STAGE_BYTES = 64 << 20       # smallest record staging buffer
STAGE_DEPTH = 3              # staging buffers per record stream: read-ahead or write-behind depth
STALL_SECONDS = {"core": 600}  # alert, by phase
STOP_SECONDS = 900
# A complete pass's packages (headers, shard hashes, verify): each step reports progress, so a healthy finish is never
# held to the time since the last seal.
FINISH = "finish"
# Expert groups finish at a steady pace, so a hung kernel shows early there: stop after four times the run's longest group of
# the phase, at least this. A dense layer or the head gives no sign for minutes (GLM Flash: 334 and 268 s) and keeps the long limit.
GROUP_PHASES = ("predict", "experts")
GROUP_STOP_SECONDS = 300
_DTYPES = ("bool", "uint8", "int8", "int16", "int32", "int64", "bfloat16", "float16", "float32", "float64")


class IdentityMismatch(ValueError):
    """The run on disk was made with a different numeric identity or file plan."""


class JournalCorrupt(ValueError):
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


def atomic_json(path, value, *, timing=None):
    """Optionally measure each stage of the durable write with a monotonic clock."""
    path = Path(path)
    if timing is not None:
        started = time.monotonic_ns()
    descriptor, temporary = tempfile.mkstemp(prefix=".json-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as file:
            if timing is not None:
                opened = time.monotonic_ns()
            file.write(canonical(value) + "\n")
            file.flush()
            if timing is not None:
                flushed = time.monotonic_ns()
            os.fsync(file.fileno())
            if timing is not None:
                synced = time.monotonic_ns()
        os.replace(temporary, path)
        if timing is not None:
            replaced = time.monotonic_ns()
        fsync_directory(path.parent)
        if timing is not None:
            durable = time.monotonic_ns()
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    if timing is not None:
        timing.update(create_ns=opened - started, write_flush_ns=flushed - opened,
                      file_sync_ns=synced - flushed, close_replace_ns=replaced - synced,
                      directory_sync_ns=durable - replaced, cleanup_ns=time.monotonic_ns() - durable)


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
    ``numeric_files`` the paths of calibrate.py, encode.py, the adapter
    and its vendor modules; ``contract`` the recipe's pinned ``NumericContract``.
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
        self._hash, self._start = xxhash.xxh3_128(), committed

    def reserve(self, size):
        """Room at the start of the file for bytes known only when every unit is sealed (``fill``). No digest covers it."""
        if self.length:
            raise ValueError(f"{self.path} already holds bytes")
        done = 0
        while done < size:
            done += os.pwrite(self._fd, b" " * min(size - done, 8 << 20), done)
        self.length = self._start = size

    def fill(self, data):
        """Write the reserved start of the file, durably. Idempotent."""
        view, done = memoryview(data).cast("B"), 0
        if len(view) > self.committed:
            raise ValueError(f"{self.path} has not committed its reserved bytes")
        while done < len(view):
            done += os.pwrite(self._fd, view[done:], done)
        os.fsync(self._fd)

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
        segment = dict(start=self._start, committed=self.length, xxh3_128=self._hash.hexdigest())
        self.committed = self._start = self.length
        self._hash = xxhash.xxh3_128()
        return segment

    def close(self):
        os.close(self._fd)


def _aligned(nbytes):
    return -(-nbytes // IO_ALIGNMENT) * IO_ALIGNMENT


def _open_direct(path, flags):
    """Open for direct I/O where the filesystem allows it (page cache untouched), else buffered.
    Returns ``(fd, direct)``."""
    direct = getattr(os, "O_DIRECT", 0)
    if direct:
        try:
            return os.open(path, flags | direct, 0o600), True
        except OSError:
            pass
    return os.open(path, flags, 0o600), False


class _Buffer:
    """One page-aligned host staging buffer, pinned when CUDA copies use it. ``event`` is the
    device copy that still reads or writes it; the buffer is reused only after it completes."""

    def __init__(self, pin):
        self.pin, self.capacity, self.tensor, self.event = pin, 0, None, None

    def reserve(self, nbytes):
        import torch
        if self.event is not None:
            self.event.synchronize()
            self.event = None
        if self.tensor is None or nbytes > self.capacity:
            self.tensor = None
            # The pinned allocator rounds blocks up to a power of two and returns them page aligned.
            capacity = max(1 << (_aligned(nbytes) - 1).bit_length(), STAGE_BYTES)
            raw = torch.empty(capacity, dtype=torch.uint8, pin_memory=self.pin)
            if raw.data_ptr() % IO_ALIGNMENT:
                raw = torch.empty(capacity + IO_ALIGNMENT, dtype=torch.uint8, pin_memory=self.pin)
            shift = -raw.data_ptr() % IO_ALIGNMENT
            self.tensor, self.capacity = raw[shift:shift + capacity], capacity
        return self.tensor

    def view(self, start, stop):
        return memoryview(self.tensor[start:stop].numpy()).cast("B")


class _Pool:
    """A bounded set of staging buffers: the read-ahead or write-behind depth of one stream."""

    def __init__(self, count, pin):
        self._free = queue.SimpleQueue()
        for _ in range(count):
            self._free.put(_Buffer(pin))

    def get(self):
        return self._free.get()

    def put(self, buffer):
        self._free.put(buffer)


def _full_read(fd, view, offset):
    """Read up to ``len(view)`` bytes; fewer only at the end of the file. An unaligned count is the
    end of the file (a direct read cannot continue from it)."""
    done = 0
    while done < len(view):
        got = os.preadv(fd, [view[done:]], offset + done)
        if got <= 0:
            break
        done += got
        if done % IO_ALIGNMENT:
            break
    return done


def _tensor_view(buffer, start, size, dtype, shape):
    """The tensor at ``buffer[start:start+size]``, without a copy when its alignment allows."""
    import torch
    dtype = getattr(torch, dtype)
    if not size:
        return torch.empty(shape, dtype=dtype)
    raw = buffer.tensor[start:start + size]
    if start % torch.empty((), dtype=dtype).element_size():
        raw = raw.clone()
    return raw.view(dtype).reshape(shape)


def _close_all(files):
    while files:
        os.close(files.popitem()[1])


class RecordStore:
    """Ordered tensor records in bounded sequential segment files.

    Durable stores (the activation edge) fsync each segment and keep an XXH3 per
    record; scratch stores (a layer's own intermediate activations) do neither.

    Segments use direct I/O where the filesystem allows it, with every tensor at an aligned offset:
    the store never fills the page cache, so it needs no cache drop, and a read streams at the
    device's rate. Writes are staged through pinned buffers and written behind by one thread;
    reads are read ahead by one thread per ``records`` stream. Bytes and order are those appended.
    """

    def __init__(self, directory, *, durable, segment_bytes=SEGMENT_BYTES, memory=False):
        """``memory``: the segments of a scratch store are anonymous files in host memory; nothing reaches the disk."""
        if memory and durable:
            raise ValueError("a durable store is on disk")
        self.directory, self.durable, self.segment_bytes = Path(directory), durable, segment_bytes
        self._memory = {} if memory else None            # segment -> file descriptor
        if memory:
            weakref.finalize(self, _close_all, self._memory)
        else:
            self.directory.mkdir(parents=True, exist_ok=True)
        self.index = []
        self._segment = None
        self._offset = 0
        self._complete = False
        self._writer = None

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

    def _path(self, segment):
        if self._memory is not None:
            if segment not in self._memory:              # created by the writer's first record of the segment
                self._memory[segment] = os.memfd_create(f"mcq-{self.directory.name}-{segment}")
            return f"/proc/self/fd/{self._memory[segment]}"
        return self.directory / f"segment-{segment:05d}.bin"

    def append(self, record):
        """Queue one record (name -> tensor) for writing; records keep their order. The tensors'
        bytes are captured when this returns (device tensors by a copy ordered on the current stream)."""
        import torch
        if self._complete:
            raise ValueError("record store is already complete")
        layout, size = [], 0
        for key, value in record.items():
            dtype = str(value.dtype).removeprefix("torch.")
            if dtype not in _DTYPES:
                raise ValueError(f"unsupported record dtype: {dtype}")
            nbytes = value.numel() * value.element_size()
            layout.append((key, value, size, nbytes, dtype))
            size += _aligned(nbytes)
        if self._segment is None or (self._offset and self._offset + size > self.segment_bytes):
            self._segment = 0 if self._segment is None else self._segment + 1
            self._offset = 0
        if self._writer is None:
            self._writer = _Writer(self, pin=any(value.device.type == "cuda" for value in record.values()))
        buffer = self._writer.buffer()
        staging = buffer.reserve(size)
        entry, spans, device = dict(segment=self._segment, tensors={}), [], None
        for key, value, start, nbytes, dtype in layout:
            entry["tensors"][key] = [self._offset + start, nbytes, dtype, list(value.shape)]
            spans.append((start, start + nbytes))
            if nbytes:
                target = staging[start:start + nbytes].view(value.dtype).view(value.shape)
                target.copy_(value.detach(), non_blocking=value.device.type == "cuda")
                if value.device.type == "cuda":
                    device = value.device
            if _aligned(nbytes) != nbytes:
                staging[start + nbytes:start + _aligned(nbytes)].zero_()
        if device is not None:
            buffer.event = torch.cuda.Event()
            buffer.event.record(torch.cuda.current_stream(device))
        self.index.append(entry)
        self._writer.put((entry, self._segment, self._offset, size, buffer, spans))
        self._offset += size
        return len(self.index) - 1

    def drain(self):
        """Wait for every queued write; raise the first write error."""
        if self._writer is not None:
            writer, self._writer = self._writer, None
            writer.close()

    def complete(self):
        """Finish writing. A durable store is on disk, with its index, when this returns."""
        self.drain()
        if self.durable:
            atomic_json(self.directory / "index.json", self.index)
        self._complete = True
        return dict(records=len(self.index), index_xxh3_128=digest(self.index))

    def __len__(self):
        return len(self.index)

    def records(self, *keys, start=0, stop=None, device="cpu"):
        """Yield ``(ordinal, {name: tensor})`` in order, reading only the named tensors."""
        import torch
        if not self._complete:
            raise ValueError("record store is still being written")
        device = torch.device(device)
        reader = _Reader(self, keys, start, stop=stop, pin=device.type == "cuda")
        try:
            for ordinal, buffer, base, entry in reader:
                values = {}
                for key, (offset, size, dtype, shape) in entry["tensors"].items():
                    if keys and key not in keys:
                        continue
                    host = _tensor_view(buffer, offset - base, size, dtype, shape)
                    if device.type == "cuda":
                        value = torch.empty(host.shape, dtype=host.dtype, device=device)
                        value.copy_(host, non_blocking=True)
                    else:
                        value = host.clone()
                    values[key] = value
                if device.type == "cuda":
                    buffer.event = torch.cuda.Event()
                    buffer.event.record(torch.cuda.current_stream(device))
                reader.release(buffer)
                if keys and len(values) != len(keys):
                    raise KeyError(f"record {ordinal} lacks {set(keys) - values.keys()}")
                yield ordinal, values
        finally:
            reader.close()


class _Writer:
    """Write-behind for one record store: waits for each record's staging copy, hashes it when the
    store is durable, writes it at its planned offset and fsyncs each finished durable segment."""

    def __init__(self, store, *, pin):
        self.store, self._pool = store, _Pool(STAGE_DEPTH, pin)
        self._queue = queue.Queue(STAGE_DEPTH)
        self._error = None
        self._fd = self._segment = None
        self._thread = threading.Thread(target=self._run, name="mcq-record-writer", daemon=True)
        self._thread.start()

    def buffer(self):
        self._check()
        return self._pool.get()

    def put(self, job):
        self._check()
        self._queue.put(job)

    def _check(self):
        if self._error is not None:
            raise self._error

    def _finish_segment(self):
        if self._fd is not None:
            if self.store.durable:
                os.fsync(self._fd)
            os.close(self._fd)
            self._fd = None

    def _run(self):
        while True:
            job = self._queue.get()
            if job is None:
                return
            entry, segment, offset, size, buffer, spans = job
            try:
                if self._error is None:
                    if buffer.event is not None:
                        buffer.event.synchronize()
                        buffer.event = None
                    if segment != self._segment:
                        self._finish_segment()
                        # A segment is created by its first record; a later writer of the same
                        # store (after a drain) continues it.
                        flags = os.O_WRONLY | os.O_CREAT | (os.O_TRUNC if offset == 0 else 0)
                        self._fd, self._direct = _open_direct(self.store._path(segment), flags)
                        self._segment = segment
                    if self.store.durable:
                        state = xxhash.xxh3_128()
                        for begin, end in spans:
                            state.update(buffer.view(begin, end))
                        entry["xxh3_128"] = state.hexdigest()
                    # Unaligned tails (buffered fallback only) are written exactly; padding is not.
                    length = size if self._direct else max((end for _, end in spans), default=0)
                    view, done = buffer.view(0, length), 0
                    while done < length:
                        done += os.pwrite(self._fd, view[done:], offset + done)
            except BaseException as error:   # noqa: BLE001 - surfaced on the next append or complete
                self._error = error
            finally:
                self._pool.put(buffer)

    def close(self):
        self._queue.put(None)
        self._thread.join()
        try:
            if self._error is None:
                self._finish_segment()
        finally:
            if self._fd is not None:
                os.close(self._fd)
                self._fd = None
        self._check()


class _Reader:
    """Read-ahead for one ``records`` stream: whole records of the wanted tensors, in order, into
    staging buffers; with ``verify`` every tensor of the record is read and checked."""

    def __init__(self, store, keys, start, *, stop=None, pin):
        self.store, self.keys, self.start, self.stop = store, keys, start, stop
        self._pool = _Pool(STAGE_DEPTH, pin)
        self._queue = queue.Queue(STAGE_DEPTH)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="mcq-record-reader", daemon=True)
        self._thread.start()

    def _run(self):
        fd = segment = None
        try:
            index, keys, checked = self.store.index, self.keys, self.store._verify
            end_ordinal = len(index) if self.stop is None else min(len(index), self.stop)
            for ordinal in range(self.start, end_ordinal):
                entry = index[ordinal]
                # The record's XXH3 covers every tensor in written (offset) order, so a checked read
                # of selected keys still reads and hashes the others; it only does not return them.
                # (A committed index has its tensor names sorted, not in written order.)
                spans = sorted((offset, offset + size) for key, (offset, size, _, _) in entry["tensors"].items()
                               if checked or not keys or key in keys)
                buffer = None
                while buffer is None:
                    if self._stop.is_set():
                        return
                    try:
                        buffer = self._pool._free.get(timeout=0.1)
                    except queue.Empty:
                        pass
                if entry["segment"] != segment:
                    if fd is not None:
                        os.close(fd)
                    segment = entry["segment"]
                    fd, _ = _open_direct(self.store._path(segment), os.O_RDONLY)
                low = min((begin for begin, _ in spans), default=0)
                base = low - low % IO_ALIGNMENT
                end = max((stop for _, stop in spans), default=base)
                need = _aligned(end - base)
                buffer.reserve(need)
                got = _full_read(fd, buffer.view(0, need), base) if need else 0
                if got < end - base:
                    raise JournalCorrupt(f"truncated activation record {ordinal} in {self.store.directory}")
                if checked:
                    state = xxhash.xxh3_128()
                    for begin, stop in spans:
                        state.update(buffer.view(begin - base, stop - base))
                    if state.hexdigest() != entry["xxh3_128"]:
                        raise JournalCorrupt(f"activation record {ordinal} differs from its journal: "
                                             f"{self.store.directory}")
                if not self._offer((ordinal, buffer, base, entry)):
                    return
            self._offer(None)
        except BaseException as error:   # noqa: BLE001 - raised in the consuming thread
            self._offer(error)
        finally:
            if fd is not None:
                os.close(fd)

    def _offer(self, item):
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def __iter__(self):
        while True:
            item = self._queue.get()
            if item is None:
                return
            if isinstance(item, BaseException):
                raise item
            yield item

    def release(self, buffer):
        self._pool.put(buffer)

    def close(self):
        self._stop.set()
        self._thread.join()


class UnitTiming:
    """Consecutive host intervals through the first expert group, including descheduling.

    Start at the previous seal event when available in this process. A resumed
    unit starts a new measurement, never including downtime or a failed attempt.
    The committer thread takes the last mark before its first progress write.
    """

    def __init__(self, seal_clock):
        if seal_clock is None:
            started_at, self._last = time.time(), time.monotonic_ns()
            transition = 0
        else:
            started_at, sealed = seal_clock
            self._last = time.monotonic_ns()
            transition = self._last - sealed
        self.fields = dict(started_at=started_at, after_seal=seal_clock is not None, transition_ns=transition)

    def mark(self, stage):
        now = time.monotonic_ns()
        self.fields[stage] = now - self._last
        self._last = now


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
        self._writers = []      # record stores of the open unit, drained before their files go
        self._new_directories = set()
        self._events = None
        self._seal_clock = None
        self._progress = dict(phase="audit", unit=None, groups_done=0, groups=0)
        self._beat = time.monotonic()
        self._longest_group = {}        # seconds by phase, once this run has finished a group in it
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
        self._writers.append(self._edge[1])
        return self._edge[1]

    def scratch(self, unit, name, *, memory=False):
        """A layer-local record store, lost with the open layer; ``memory`` keeps it in host memory."""
        directory = self.root / "scratch" / self._edge_name(unit) / name
        shutil.rmtree(directory, ignore_errors=True)
        store = RecordStore(directory, durable=False, memory=memory)
        self._writers.append(store)
        return store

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
        self._drain_writers()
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

    def _drain_writers(self):
        writers, self._writers = self._writers, []
        for store in writers:
            try:
                store.drain()
            except Exception:   # noqa: BLE001 - its unit is open, so it is replayed whole
                pass

    def close(self):
        self._drain_writers()
        for file in self._files.values():
            file.close()
        self._files.clear()
        if self._events is not None:
            self._events.close()
            self._events = None

    # Events and progress.
    def begin_unit_timing(self):
        clock, self._seal_clock = self._seal_clock, None
        return UnitTiming(clock)

    def event(self, kind, **fields):
        """One line in events.jsonl: timings, memory by named owner, prefetch waits, bytes read."""
        if self._events is None:
            self._events = (self.root / "events.jsonl").open("a")
        stamp = time.time()
        if kind == "seal":
            tick = time.monotonic_ns()
        self._events.write(canonical(dict(event=kind, time=stamp, **fields)) + "\n")
        self._events.flush()
        if kind == "seal":
            self._seal_clock = stamp, tick

    def progress(self, **fields):
        """Update progress.json (phase, unit, groups done, ETA) and tell the watchdog work advanced."""
        now = time.monotonic()
        phase = fields.get("phase", self._progress["phase"])
        if phase in GROUP_PHASES and fields.get("groups_done"):
            self._longest_group[phase] = max(self._longest_group.get(phase, 0), now - self._beat)
        self._progress.update(fields)
        self._beat = now
        started_at = time.time()
        timing = dict(started_at=started_at)
        atomic_json(self.root / "progress.json", dict(self._progress, time=started_at), timing=timing)
        return timing

    def beat(self):
        """Work advanced without a step of its own: a unit's boundary write, once per record. Outside the expert phases it
        restarts the stall clock (a slow host's large boundary is not a hang; a record that never comes still is). In an
        expert phase the groups keep their own pace: a boundary written beside them does not hide a stalled group."""
        if self._progress["phase"] not in GROUP_PHASES:
            self._beat = time.monotonic()

    def stall(self, now=None):
        """``None``, ``"alert"`` or ``"stop"``, by phase: expert groups are held to this run's own pace in their phase,
        everything else (a run's first group of a phase, core encodes, replay, seal) to 15 minutes."""
        idle = (time.monotonic() if now is None else now) - self._beat
        phase, stop = self._progress["phase"], STOP_SECONDS
        limit = STALL_SECONDS.get(phase)
        if phase in GROUP_PHASES:
            if phase in self._longest_group:
                stop = min(stop, max(GROUP_STOP_SECONDS, 4 * self._longest_group[phase]))
            limit = stop / 2
        if idle >= stop:
            return "stop"
        return "alert" if limit is not None and idle >= limit else None


# Exit statuses of a process the watchdog ends.
STALLED, BATCH_OVERDUE = 75, 76


class Watchdog:
    """Polls ``Journal.stall``: alerts once per stall, then asks the run to stop cleanly. A run that waits for a hung kernel
    cannot: ``grace`` seconds later ``on_hung`` ends the process with ``STALLED``. A batch that ``overdue`` returns is such a
    kernel: after ``on_overdue`` the process ends at once, with ``BATCH_OVERDUE``. The sealed layers are safe and a restart goes
    on after them."""

    def __init__(self, journal, on_alert, on_stop, *, interval=10.0, grace=60.0, on_hung=os._exit, overdue=dict,
                 on_overdue=lambda progress, late: None):
        self._journal, self._on_alert, self._on_stop = journal, on_alert, on_stop
        self._grace, self._on_hung, self._overdue, self._on_overdue = grace, on_hung, overdue, on_overdue
        self._interval, self._done = interval, threading.Event()
        self._thread = threading.Thread(target=self._run, name="mcq-watchdog", daemon=True)
        self._thread.start()

    def _run(self):
        alerted = None
        while not self._done.wait(self._interval):
            late = self._overdue()
            if late:
                try:
                    self._on_overdue(dict(self._journal._progress), late)
                finally:
                    self._on_hung(BATCH_OVERDUE)
                return
            state = self._journal.stall()
            if state == "stop":
                self._on_stop(dict(self._journal._progress))
                if not self._done.wait(self._grace):
                    self._on_hung(STALLED)
                return
            if state == "alert" and alerted != self._journal._beat:
                alerted = self._journal._beat
                self._on_alert(dict(self._journal._progress))

    def close(self):
        self._done.set()
        self._thread.join()
