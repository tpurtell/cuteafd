"""Streaming tensor source: byte extents read once from an immutable POSIX snapshot.

A snapshot is a directory of safetensors shards: the SparkNest mount or a full
local download (a Hugging Face cache or a plain directory). Headers are read
once. Weights are read only as byte extents with striped ``pread``, in the
order the family adapter gives. No source file is mapped and no shard is
opened whole.

The look-ahead is on local disk, not in RAM. A background copier stages the
next units as scratch files, up to ``disk_bytes`` (one layer by default), while
the current layer quantizes. ``take`` loads one staged unit into a leased host
buffer and deletes its scratch file. ``ram_bytes`` is the single cap on every
host buffer this module owns: being loaded, leased to the encoder, and
released but not yet reusable. Both caps block rather than overrun.

No extent or file digests are computed here. The header XXH3 in the identity
is the only hash, so that a resume can tell it is reading the same source.

FP8 E4M3 tensors are leased as they are stored. ``dequantized`` gives the FP32
value of a block-scaled FP8 projection for the calibration forward only; the
writer copies the stored bytes (``Lease.raw``) and never re-encodes them.
"""
from __future__ import annotations

import argparse
import bisect
import collections
from concurrent.futures import FIRST_EXCEPTION, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
import fcntl
import json
import math
import mmap
import os
from pathlib import Path
import queue
import re
import struct
import threading
import time

import xxhash

STRIPE_BYTES = 64 << 20
COPY_CHUNK_BYTES = 8 << 20
RAM_CAP_BYTES = 16 << 30
ALIGNMENT = 64
HEADER_LIMIT = 64 << 20
CANCEL_POLL_SECONDS = 0.05            # how often a cancellable take() looks at its cancel event
CLOSE_SECONDS = 10.0                  # how long close() waits for source reads already in flight
ITEM_BYTES = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1,
              "I16": 2, "U16": 2, "BF16": 2, "F16": 2, "I32": 4, "U32": 4, "F32": 4,
              "I64": 8, "U64": 8, "F64": 8}
_TORCH_DTYPES = {"BOOL": "bool", "U8": "uint8", "I8": "int8", "I16": "int16", "BF16": "bfloat16",
                 "F16": "float16", "I32": "int32", "F32": "float32", "I64": "int64", "F64": "float64",
                 "F8_E4M3": "float8_e4m3fn"}
FP8_BLOCK = 128
FP8_SCALE_SUFFIX = "_scale_inv"      # ``<module>.weight`` -> ``<module>.weight_scale_inv``


class SourceChanged(RuntimeError):
    """The source no longer matches its audited manifest."""


class OversizedUnit(ValueError):
    """A read unit, or one tensor, does not fit the disk or RAM window."""


class InsufficientDisk(OSError):
    """The local disk cannot hold what a run or a prefetcher plans to write."""


class LeaseError(RuntimeError):
    """A lease was released twice or used after its release."""


def _padded(nbytes):
    return -(-nbytes // ALIGNMENT) * ALIGNMENT


def dequantize_fp8(weight, scale_inv, *, block=FP8_BLOCK):
    """The FP32 value of a block-scaled FP8 E4M3 matrix: each ``block`` x ``block`` tile (partial
    edge tiles included) times its FP32 ``weight_scale_inv`` entry. Calibration only.

    The scales are applied in place through block views of the one FP32 result: the peak is that
    matrix, never a second expanded-scale matrix beside it."""
    import torch
    if weight.dtype != torch.float8_e4m3fn or weight.ndim != 2 or scale_inv.dtype != torch.float32:
        raise ValueError("expected an FP8 E4M3 matrix and its FP32 block scales")
    rows, columns = weight.shape
    if tuple(scale_inv.shape) != (-(-rows // block), -(-columns // block)):
        raise ValueError(f"FP8 block scale shape {tuple(scale_inv.shape)} does not cover a "
                         f"{rows}x{columns} matrix in {block}x{block} blocks")
    value = weight.to(torch.float32)
    whole_rows, whole_columns = rows // block, columns // block
    top, left = whole_rows * block, whole_columns * block
    # Splitting a dimension of a strided slice is a view: whole tiles, then the two edge strips
    # and the corner, each multiplied by its own block's scale.
    if whole_rows and whole_columns:
        value[:top, :left].view(whole_rows, block, whole_columns, block).mul_(
            scale_inv[:whole_rows, None, :whole_columns, None])
    if whole_rows and left < columns:
        value[:top, left:].view(whole_rows, block, columns - left).mul_(scale_inv[:whole_rows, None, whole_columns:])
    if whole_columns and top < rows:
        value[top:, :left].view(rows - top, whole_columns, block).mul_(scale_inv[whole_rows:, :whole_columns, None])
    if top < rows and left < columns:
        value[top:, left:].mul_(scale_inv[whole_rows, whole_columns])
    # The finite test builds temporaries of its operand's size: bound them to a few rows.
    finite = torch.ones((), dtype=torch.bool, device=value.device)
    for part in value.split(max(1, (1 << 20) // max(columns, 1))):
        finite.logical_and_(torch.isfinite(part).all())
    if not bool(finite):
        raise ValueError("nonfinite FP8 block dequantization")
    return value


def dequantized(tensors, name, *, device=None):
    """The FP32 value of the stored tensor ``name`` among one lease's ``tensors``, as an owned copy.

    An FP8 tensor needs its ``<name>_scale_inv`` companion in the same read unit; its stored bytes
    go to ``device`` first, so the FP32 copy is made there. BF16 and FP32 tensors are widened."""
    import torch
    value = tensors[name]
    if value.dtype != torch.float8_e4m3fn:
        if value.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"{name} is {value.dtype}, not a floating-point weight")
        return value.to(device=device, dtype=torch.float32, copy=True)
    scale = tensors.get(name + FP8_SCALE_SUFFIX)
    if scale is None:
        raise ValueError(f"FP8 tensor {name} has no {name + FP8_SCALE_SUFFIX} in its read unit")
    return dequantize_fp8(value.to(device), scale.to(device))


@dataclass(frozen=True)
class Extent:
    """One tensor, or whole leading rows of one, as an absolute byte range of a shard."""
    name: str
    file: str
    offset: int
    nbytes: int
    dtype: str
    shape: tuple[int, ...]
    whole: str = ""              # the native tensor this is one part of (``parts``)

    def parts(self, max_bytes):
        """The tensor as consecutive runs of whole rows, each at most ``max_bytes`` in a buffer: for a native table
        larger than the RAM window. Each part names the tensor in ``whole``; a FITQ 2.0 package stores one tensor."""
        rows = max_bytes // ALIGNMENT * ALIGNMENT // (self.nbytes // self.shape[0])
        if rows < 1:
            raise OversizedUnit(f"one row of {self.name} is larger than the {max_bytes}-byte window")
        return [replace(self.rows(start, min(start + rows, self.shape[0])), whole=self.name)
                for start in range(0, self.shape[0], rows)]

    def rows(self, start, stop, name=None):
        """Rows ``start:stop`` of the leading dimension (one expert of a stacked tensor)."""
        if not self.shape or not 0 <= start < stop <= self.shape[0]:
            raise ValueError(f"invalid row range {start}:{stop} of {self.name} {self.shape}")
        row = self.nbytes // self.shape[0]
        return Extent(name or f"{self.name}[{start}:{stop}]", self.file, self.offset + start * row,
                      (stop - start) * row, self.dtype, (stop - start, *self.shape[1:]))


@dataclass(frozen=True)
class ReadUnit:
    """What one ``take`` loads into RAM: one layer's core, one small group of experts, or (``native``)
    a part of a native table too large for the core unit: written as it is and shown to the
    adapter's ``gather``."""
    id: str
    extents: tuple[Extent, ...]
    layer: str = ""
    native: bool = False
    keep_original: bool = False  # Copy this expert group into original before fitting it.
    predict: bool = False        # Another read of an expert group, for the choice of its widths only.
    replay: int = 0              # Extra read pass (>= 1) of an expert group for partitioned routed replay.

    @property
    def nbytes(self):
        return sum(extent.nbytes for extent in self.extents)

    @property
    def buffer_bytes(self):
        """Bytes this unit holds on disk or in RAM (each tensor starts on a 64-byte boundary)."""
        return sum(_padded(extent.nbytes) for extent in self.extents)


def split_unit(unit, max_bytes):
    """Split a unit that exceeds the RAM window into consecutive whole-tensor units.

    Adapters call this for expert groups. One tensor larger than ``max_bytes``
    is refused with its size: only a larger recipe window admits it.
    """
    parts, current, used = [], [], 0
    for extent in unit.extents:
        size = _padded(extent.nbytes)
        if size > max_bytes:
            raise OversizedUnit(f"{extent.name} is {extent.nbytes} bytes, larger than the "
                                f"{max_bytes}-byte window")
        if current and used + size > max_bytes:
            parts.append(current)
            current, used = [], 0
        current.append(extent)
        used += size
    parts.append(current)
    if len(parts) == 1:
        return [unit]
    return [ReadUnit(f"{unit.id}/{index}", tuple(part), unit.layer, unit.native, unit.keep_original)
            for index, part in enumerate(parts)]


def default_ram_window(plan):
    """min(the two largest consecutive units, 16 GiB): the unit in work plus the one loading."""
    sizes = [unit.buffer_bytes for unit in plan]
    pair = max((a + b for a, b in zip(sizes, sizes[1:])), default=max(sizes, default=0))
    return min(max(pair, max(sizes, default=0)), RAM_CAP_BYTES)


def default_disk_window(plan):
    """The largest layer: one layer of look-ahead on local disk."""
    largest = run = 0
    previous = object()
    for unit in plan:
        run = run + unit.buffer_bytes if unit.layer == previous else unit.buffer_bytes
        previous = unit.layer
        largest = max(largest, run)
    return largest


class PosixIO:
    """The system calls the reader makes. Fault-injection tests replace this."""
    open = staticmethod(lambda path: os.open(path, os.O_RDONLY))
    close = staticmethod(os.close)
    fstat = staticmethod(os.fstat)
    preadv = staticmethod(os.preadv)

    @staticmethod
    def drop_cache(fd, offset, length):
        # Advisory only. The memory account never relies on it.
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        except (AttributeError, OSError):
            pass


def _file_stat(stat):
    return dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns, inode=stat.st_ino, device=stat.st_dev)


class SnapshotSource:
    """Audited, immutable POSIX snapshot of safetensors shards."""

    def __init__(self, snapshot, *, repo=None, revision=None, io=None):
        self.io = io or PosixIO()
        self.snapshot = Path(snapshot)
        if not self.snapshot.is_dir():
            raise ValueError(f"source snapshot is not a directory: {snapshot}")
        cache = re.fullmatch(r"models--(.+?)--(.+)", self.snapshot.parent.parent.name)
        if cache and self.snapshot.parent.name == "snapshots":
            repo = repo or "/".join(cache.groups())
            revision = revision or self.snapshot.name
        self.repo, self.revision = repo, revision
        self._files, self._tensors, self._ranges = {}, {}, {}
        shards = sorted(path.name for path in self.snapshot.iterdir() if path.name.endswith(".safetensors"))
        if not shards:
            raise ValueError(f"source snapshot has no safetensors shards: {snapshot}")
        for shard in shards:
            self._audit(shard)

    def _audit(self, shard):
        resolved = Path(os.path.realpath(self.snapshot / shard))
        fd = self.io.open(resolved)
        try:
            stat = self.io.fstat(fd)
            prefix = self._exact(fd, 8, 0, shard)
            length, = struct.unpack("<Q", prefix)
            if not 2 <= length <= min(HEADER_LIMIT, stat.st_size - 8):
                raise ValueError(f"invalid safetensors header size in {shard}")
            raw = self._exact(fd, length, 8, shard)
        finally:
            self.io.close(fd)
        header = json.loads(raw)
        header.pop("__metadata__", None)
        base, payload = 8 + length, stat.st_size - 8 - length
        ranges, cursor = [], 0
        for name, spec in sorted(header.items(), key=lambda item: item[1]["data_offsets"]):
            start, end = spec["data_offsets"]
            shape = tuple(spec["shape"])
            if any(type(dim) is not int or dim < 0 for dim in shape) or spec["dtype"] not in ITEM_BYTES:
                raise ValueError(f"invalid tensor geometry or dtype: {shard}:{name}")
            if start != cursor or end - start != math.prod(shape) * ITEM_BYTES[spec["dtype"]]:
                raise ValueError(f"tensor extent differs from its header geometry: {shard}:{name}")
            if name in self._tensors:
                raise ValueError(f"tensor appears in two shards: {name}")
            cursor = end
            extent = Extent(name, shard, base + start, end - start, spec["dtype"], shape)
            self._tensors[name] = extent
            ranges.append((extent.offset, extent.offset + extent.nbytes, spec["dtype"]))
        if cursor != payload:
            raise ValueError(f"safetensors payload length differs from its header: {shard}")
        self._ranges[shard] = ranges
        oid = resolved.name if re.fullmatch(r"[0-9a-f]{64}", resolved.name) else None
        self._files[shard] = dict(path=str(resolved), **_file_stat(stat), lfs_oid=oid,
                                  header_xxh3_128=xxhash.xxh3_128_hexdigest(prefix + raw))

    def _exact(self, fd, count, offset, shard):
        data = bytearray(count)
        view, done = memoryview(data), 0
        while done < count:
            got = self.io.preadv(fd, [view[done:]], offset + done)
            if got <= 0:
                raise ValueError(f"truncated safetensors header in {shard}")
            done += got
        return bytes(data)

    def inventory(self):
        """Tensor name -> extent, from headers only."""
        return dict(self._tensors)

    def manifest(self):
        """Per file: resolved path, size, mtime, inode, device, blob name oid and header XXH3."""
        return {name: dict(row) for name, row in self._files.items()}

    def identity(self):
        """What a resumed or repeated run must match, on any host: no paths, times or inodes."""
        return dict(repo=self.repo, revision=self.revision, files={
            name: dict(size=row["size"], lfs_oid=row["lfs_oid"], header_xxh3_128=row["header_xxh3_128"])
            for name, row in self._files.items()})

    def open_file(self, shard):
        """Open one shard and re-check its stat against the audited manifest."""
        row = self._files[shard]
        fd = self.io.open(row["path"])
        try:
            self.check_file(shard, fd)
        except BaseException:
            self.io.close(fd)
            raise
        return fd

    def check_file(self, shard, fd):
        row = self._files[shard]
        actual = _file_stat(self.io.fstat(fd))
        expected = {key: row[key] for key in actual}
        if actual != expected:
            raise SourceChanged(f"source file changed after audit: {shard}: {actual} != {expected}")

    def check_extent(self, extent):
        """An extent must be a whole tensor, or whole elements inside one tensor, of the header."""
        ranges = self._ranges.get(extent.file)
        if ranges is None:
            raise ValueError(f"extent names a shard outside the snapshot: {extent.file}")
        index = bisect.bisect_right(ranges, (extent.offset, math.inf, "")) - 1
        start, end, dtype = ranges[index] if index >= 0 else (0, 0, "")
        item = ITEM_BYTES.get(extent.dtype, 0)
        if (extent.nbytes < 0 or extent.offset < start or extent.offset + extent.nbytes > end
                or dtype != extent.dtype or (extent.offset - start) % item
                or extent.nbytes != math.prod(extent.shape) * item):
            raise ValueError(f"extent is outside its tensor in the audited header: {extent.name}")

    def open(self, plan, scratch, *, disk_bytes=None, ram_bytes=None, pin=False, stripes=8,
             retry_seconds=60.0):
        """Start staging ``plan`` in order under ``scratch``, a local directory this run owns."""
        return Prefetcher(self, plan, scratch, disk_bytes=disk_bytes, ram_bytes=ram_bytes, pin=pin,
                          stripes=stripes, retry_seconds=retry_seconds)


class _Buffer:
    __slots__ = ("capacity", "view", "owner")

    def __init__(self, capacity, pin):
        self.capacity = capacity
        if pin:
            import torch
            self.owner = torch.empty(max(capacity, 1), dtype=torch.uint8, pin_memory=True)
            self.view = memoryview(self.owner.numpy()).cast("B")
        else:
            self.owner = mmap.mmap(-1, max(capacity, 1))
            self.view = memoryview(self.owner)


class Lease:
    """One unit's tensors in a host buffer borrowed from the RAM window until ``release``."""

    def __init__(self, prefetcher, unit, buffer, layout, wait_seconds):
        self._prefetcher, self._buffer, self._layout = prefetcher, buffer, layout
        self.unit, self.wait_seconds = unit, wait_seconds
        self._tensors = None
        self._released = False

    @property
    def nbytes(self):
        return self.unit.nbytes

    @property
    def tensors(self):
        if self._released:
            raise LeaseError(f"lease {self.unit.id} used after release")
        if self._tensors is None:
            import torch
            values = {}
            for extent, start in self._layout:
                dtype = getattr(torch, _TORCH_DTYPES[extent.dtype])
                if not extent.nbytes:
                    values[extent.name] = torch.empty(extent.shape, dtype=dtype)
                    continue
                if isinstance(self._buffer.owner, torch.Tensor):
                    flat = self._buffer.owner[start:start + extent.nbytes].view(dtype)
                else:
                    flat = torch.frombuffer(self._buffer.view, dtype=dtype, offset=start,
                                            count=extent.nbytes // ITEM_BYTES[extent.dtype])
                values[extent.name] = flat.reshape(extent.shape)
            self._tensors = values
        return self._tensors

    def raw(self, name):
        """The exact source bytes of one tensor, for the byte-for-byte original view."""
        if self._released:
            raise LeaseError(f"lease {self.unit.id} used after release")
        for extent, start in self._layout:
            if extent.name == name:
                return self._buffer.view[start:start + extent.nbytes]
        raise KeyError(name)

    def release(self, after=None):
        """Return the buffer. With ``after`` (a CUDA event of an H2D copy still in flight)
        the buffer is refilled only once that event has completed."""
        if self._released:
            raise LeaseError(f"lease {self.unit.id} released twice")
        self._released = True
        self._tensors = None
        self._prefetcher._release(self._buffer, after)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if not self._released:
            self.release()


class _DaemonPool:
    """Copy threads that, unlike an executor's, do not hold up interpreter exit: a read from a
    stalled source may never return."""

    def __init__(self, count, name):
        self._tasks, self._count = queue.SimpleQueue(), count
        for index in range(count):
            threading.Thread(target=self._run, name=f"{name}-{index}", daemon=True).start()

    def submit(self, function, *args):
        future = Future()
        self._tasks.put((future, function, args))
        return future

    def _run(self):
        while (task := self._tasks.get()) is not None:
            future, function, args = task
            try:
                future.set_result(function(*args))
            except BaseException as error:
                future.set_exception(error)

    def shutdown(self):
        for _ in range(self._count):
            self._tasks.put(None)


class Prefetcher:
    """Stage a plan on local disk ahead of the encoder; load one unit at a time into leased RAM."""

    def __init__(self, source, plan, scratch, *, disk_bytes=None, ram_bytes=None, pin=False,
                 stripes=8, retry_seconds=60.0):
        self.source, self.plan = source, list(plan)
        ids = [unit.id for unit in self.plan]
        if len(set(ids)) != len(ids):
            raise ValueError("read plan repeats a unit id")
        for unit in self.plan:
            for extent in unit.extents:
                source.check_extent(extent)
        self.ram_bytes = default_ram_window(self.plan) if ram_bytes is None else int(ram_bytes)
        self.disk_bytes = default_disk_window(self.plan) if disk_bytes is None else int(disk_bytes)
        for unit in self.plan:
            for label, cap in (("RAM", self.ram_bytes), ("disk", self.disk_bytes)):
                if unit.buffer_bytes > cap:
                    raise OversizedUnit(f"unit {unit.id} needs {unit.buffer_bytes} bytes, larger than the "
                                        f"{cap}-byte {label} window: split it or raise the window")
        self.scratch = Path(scratch)
        self.scratch.mkdir(parents=True, exist_ok=True)
        # Locked until close(): the scratch files in this directory are all this prefetcher's.
        self._directory = os.open(self.scratch, os.O_RDONLY | os.O_DIRECTORY)
        try:
            try:
                fcntl.flock(self._directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(f"{self.scratch} is in use by another prefetcher") from None
            for stale in self.scratch.glob("unit-*.mcq"):
                stale.unlink()  # a killed run's look-ahead; the source is read again
            usage = os.statvfs(self.scratch)
            if usage.f_bavail * usage.f_frsize < self.disk_bytes:
                raise InsufficientDisk(f"{self.scratch} has {usage.f_bavail * usage.f_frsize} free bytes, "
                                       f"less than the {self.disk_bytes}-byte prefetch window")
        except BaseException:
            os.close(self._directory)
            raise
        self._pin, self._retry_seconds = pin, retry_seconds
        self._cv = threading.Condition()
        self._free, self._pending, self._staged = [], collections.deque(), {}
        self._ram = self._ram_peak = self._disk = self._disk_peak = 0
        self._taken, self._error, self._stop = set(), None, False
        self._files = set()     # plan indices with a scratch file, complete or not
        self._fds = {}
        self._copy_pool = _DaemonPool(max(1, stripes), "mcq-copy")
        self._load_pool = ThreadPoolExecutor(max(1, stripes), thread_name_prefix="mcq-load")
        self._local = threading.local()
        self._stats = dict(bytes_copied=0, copy_seconds=0.0, copier_blocked_seconds=0.0, retries=0,
                           bytes_loaded=0, load_seconds=0.0, ram_blocked_seconds=0.0,
                           wait_seconds=0.0, worst_wait_seconds=0.0, units=0)
        self._stripe_seconds = []
        self._thread = threading.Thread(target=self._run, name="mcq-prefetch", daemon=True)
        self._thread.start()

    def _path(self, index):
        return self.scratch / f"unit-{index:06d}.mcq"

    def _unlink(self, index):
        """Delete one scratch file unless close() already did (called with the lock held)."""
        if index in self._files:
            self._path(index).unlink(missing_ok=True)
            self._files.remove(index)       # only now: close() retries a deletion that failed

    def _halted(self):
        return self._stop or self._error is not None

    def _fail(self, error):
        with self._cv:
            self._error = self._error or error
            self._cv.notify_all()

    # Copier: source -> local scratch, in plan order, at most disk_bytes staged.
    def _run(self):
        try:
            for index, unit in enumerate(self.plan):
                blocked = None
                with self._cv:
                    while not self._stop and self._disk + unit.buffer_bytes > self.disk_bytes:
                        blocked = blocked or time.monotonic()
                        self._cv.wait()
                    if self._stop:
                        return
                    if blocked:
                        self._stats["copier_blocked_seconds"] += time.monotonic() - blocked
                    self._disk += unit.buffer_bytes
                    self._disk_peak = max(self._disk_peak, self._disk)
                    out = os.open(self._path(index), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                    self._files.add(index)
                started = time.monotonic()
                self._copy(unit, out)
                with self._cv:
                    self._stats["copy_seconds"] += time.monotonic() - started
                    self._stats["bytes_copied"] += unit.nbytes
                    self._stats["units"] += 1
                    self._staged[unit.id] = index
                    self._cv.notify_all()
        except BaseException as error:
            self._fail(error)
        finally:
            # Here and not in close(), which may give up on a stalled source: no stripe is running.
            self._copy_pool.shutdown()
            for fd in self._fds.values():
                self.source.io.close(fd)
            self._fds.clear()

    def _fd(self, shard):
        if shard not in self._fds:
            self._fds[shard] = self.source.open_file(shard)
        else:
            self.source.check_file(shard, self._fds[shard])
        return self._fds[shard]

    def _layout(self, unit):
        layout, cursor = [], 0
        for extent in unit.extents:
            layout.append((extent, cursor))
            cursor += _padded(extent.nbytes)
        return layout

    def _copy(self, unit, out):
        try:
            os.truncate(out, unit.buffer_bytes)
            stripes = []
            for extent, start in self._layout(unit):
                fd = self._fd(extent.file)
                for done in range(0, extent.nbytes, STRIPE_BYTES):
                    size = min(STRIPE_BYTES, extent.nbytes - done)
                    stripes.append((fd, extent.offset + done, out, start + done, size, extent.name))
            futures = [self._copy_pool.submit(self._stripe, *stripe) for stripe in stripes]
            for future in wait(futures, return_when=FIRST_EXCEPTION).done:
                if future.exception() is not None:
                    self._fail(future.exception())      # readers see it now, and the other stripes stop
            wait(futures)       # a running stripe still uses the descriptors
            for future in futures:
                future.result()
            # Clean pages can be dropped: the look-ahead must not occupy RAM.
            os.fdatasync(out)
            PosixIO.drop_cache(out, 0, unit.buffer_bytes)
        finally:
            os.close(out)

    def _stripe(self, fd, offset, out, out_offset, size, name):
        """Copy one stripe exactly once; retry source I/O errors for a bounded time."""
        if not hasattr(self._local, "chunk"):
            self._local.chunk = memoryview(bytearray(COPY_CHUNK_BYTES))
        started = time.monotonic()
        done, delay, failing = 0, 0.05, None
        while done < size:
            if self._halted():
                raise RuntimeError("prefetcher is closed")
            view = self._local.chunk[:min(COPY_CHUNK_BYTES, size - done)]
            try:
                got = self.source.io.preadv(fd, [view], offset + done)
            except OSError as error:
                failing = failing or time.monotonic()
                if time.monotonic() - failing + delay > self._retry_seconds:
                    raise OSError(error.errno, f"reading {name} at {offset + done} failed for "
                                  f"{self._retry_seconds:g} s: {error}") from error
                with self._cv:
                    self._stats["retries"] += 1
                    self._cv.wait_for(self._halted, delay)
                delay = min(delay * 2, 5.0)
                continue
            if got <= 0:
                raise SourceChanged(f"source file is shorter than its header: {name} at {offset + done}")
            failing, delay, written = None, 0.05, 0
            while written < got:
                written += os.pwrite(out, view[written:got], out_offset + done + written)
            done += got
        self.source.io.drop_cache(fd, offset, size)
        with self._cv:
            self._stripe_seconds.append(time.monotonic() - started)

    # Consumer: local scratch -> one leased host buffer.
    def take(self, unit_id, *, cancel=None):
        """Block until the unit is staged, load it into RAM and delete its scratch file.

        Raises the copier's error if the unit cannot arrive. Returns None, taking nothing, once
        ``cancel`` (an Event, polled while the unit is not yet staged) is set."""
        started = time.monotonic()
        with self._cv:
            known = any(unit.id == unit_id for unit in self.plan)
            while unit_id not in self._staged:
                if not known or unit_id in self._taken:     # perhaps by another reader, during the wait
                    raise KeyError(f"unit {unit_id} is not in the read plan or was already taken")
                if self._error is not None:
                    raise self._error
                if self._stop:
                    raise RuntimeError("prefetcher is closed")
                if cancel is not None and cancel.is_set():
                    return None
                self._cv.wait(None if cancel is None else CANCEL_POLL_SECONDS)
            index = self._staged.pop(unit_id)
            self._taken.add(unit_id)
            waited = time.monotonic() - started
            self._stats["wait_seconds"] += waited
            self._stats["worst_wait_seconds"] = max(self._stats["worst_wait_seconds"], waited)
        unit = self.plan[index]
        buffer = self._acquire(unit.buffer_bytes)
        loading = time.monotonic()
        try:
            layout = self._layout(unit)
            with self._cv:
                if self._stop:
                    raise RuntimeError("prefetcher is closed")
                fd = os.open(self._path(index), os.O_RDONLY)
            futures = []
            try:
                ranges = [(fd, start + done, buffer.view[start + done:start + min(extent.nbytes, done + STRIPE_BYTES)])
                          for extent, start in layout for done in range(0, extent.nbytes, STRIPE_BYTES)]
                for item in ranges:
                    futures.append(self._load_pool.submit(self._load, *item))
                for future in futures:
                    future.result()
                PosixIO.drop_cache(fd, 0, unit.buffer_bytes)
            finally:
                wait(futures)   # a running load still uses the descriptor and the buffer
                os.close(fd)
            with self._cv:
                self._unlink(index)
        except BaseException:
            self._release(buffer, None)
            raise
        with self._cv:
            self._disk -= unit.buffer_bytes
            self._stats["bytes_loaded"] += unit.nbytes
            self._stats["load_seconds"] += time.monotonic() - loading
            self._cv.notify_all()
        return Lease(self, unit, buffer, layout, waited)

    @staticmethod
    def _load(fd, offset, view):
        done = 0
        while done < len(view):
            got = os.preadv(fd, [view[done:]], offset + done)
            if got <= 0:
                raise OSError("truncated prefetch scratch file")
            done += got

    def _acquire(self, need):
        blocked = None
        with self._cv:
            while True:
                if self._stop:
                    raise RuntimeError("prefetcher is closed")
                while self._pending and self._pending[0][1].query():
                    self._free.append(self._pending.popleft()[0])
                fits = [buffer for buffer in self._free if buffer.capacity >= need]
                if fits:
                    buffer = min(fits, key=lambda item: item.capacity)
                    self._free.remove(buffer)
                    break
                if self._ram + need <= self.ram_bytes:
                    self._ram += need
                    self._ram_peak = max(self._ram_peak, self._ram)
                    buffer = None
                    break
                if self._free:
                    # Idle buffers are too small: give their bytes back to the window.
                    self._ram -= self._free.pop().capacity
                    continue
                blocked = blocked or time.monotonic()
                # A pending release carries an event without a callback: poll it.
                self._cv.wait(0.002 if self._pending else None)
            if blocked:
                self._stats["ram_blocked_seconds"] += time.monotonic() - blocked
        return buffer or _Buffer(need, self._pin)

    def _release(self, buffer, after):
        with self._cv:
            if after is None:
                self._free.append(buffer)
            else:
                self._pending.append((buffer, after))
            self._cv.notify_all()

    def stats(self):
        """Bytes copied and loaded, encoder wait (total and worst single wait), stripe latency tail."""
        with self._cv:
            result = dict(self._stats, ram_bytes=self.ram_bytes, peak_ram_bytes=self._ram_peak,
                          disk_bytes=self.disk_bytes, peak_disk_bytes=self._disk_peak)
            seconds = sorted(self._stripe_seconds)
        if seconds:
            result.update(stripes=len(seconds), stripe_p50_seconds=seconds[len(seconds) // 2],
                          stripe_p99_seconds=seconds[min(len(seconds) - 1, len(seconds) * 99 // 100)],
                          stripe_worst_seconds=seconds[-1])
        return result

    def close(self):
        """Stop staging and delete every scratch file this prefetcher made, a partial one included.

        Source reads in flight get ``CLOSE_SECONDS`` to return. The copier of a stalled source is
        left behind as a daemon: it can only write to its deleted file, and it closes its
        descriptors if the read ever returns. A file that cannot be deleted raises after the rest
        is cleaned up; the next prefetcher on the directory clears it."""
        failures = []
        with self._cv:
            if self._stop:
                return
            self._stop = True
            self._cv.notify_all()
            # The copier makes files under this lock and none after a stop, so none can follow.
            for index in list(self._files):
                try:
                    self._unlink(index)
                except OSError as error:
                    failures.append(error)
            self._files.clear()     # the names belong to the next prefetcher once the directory is unlocked
            self._staged.clear()
        try:
            self._thread.join(CLOSE_SECONDS)
            self._load_pool.shutdown(wait=True)
            with self._cv:
                self._free.clear()
        finally:
            os.close(self._directory)
        if failures:
            raise failures[0]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _bench(args):
    """Stream tensors in file order as fixed-size units through the disk prefetch, releasing each at once."""
    source = SnapshotSource(args.snapshot)
    extents = sorted(source.inventory().values(), key=lambda extent: (extent.file, extent.offset))
    unit_bytes, skip, limit = int(args.unit_gib * 2**30), int(args.skip_gib * 2**30), int(args.limit_gib * 2**30)
    plan, current, used, total = [], [], 0, 0
    for extent in extents:
        if skip >= extent.nbytes:
            skip -= extent.nbytes
            continue
        skip = 0
        if _padded(extent.nbytes) > unit_bytes:
            continue
        if current and used + _padded(extent.nbytes) > unit_bytes:
            plan.append(ReadUnit(f"unit-{len(plan)}", tuple(current)))
            current, used = [], 0
        current.append(extent)
        used += _padded(extent.nbytes)
        total += extent.nbytes
        if total >= limit:
            break
    if current:
        plan.append(ReadUnit(f"unit-{len(plan)}", tuple(current)))
    started = time.monotonic()
    with source.open(plan, args.scratch, disk_bytes=int(args.disk_gib * 2**30),
                     ram_bytes=int(args.ram_gib * 2**30), stripes=args.stripes) as prefetcher:
        for unit in plan:
            prefetcher.take(unit.id).release()
        stats = prefetcher.stats()
    elapsed = time.monotonic() - started
    stats.update(snapshot=str(args.snapshot), units=len(plan), elapsed_seconds=elapsed,
                 mb_per_second=stats["bytes_copied"] / elapsed / 1e6,
                 copy_mb_per_second=stats["bytes_copied"] / max(stats["copy_seconds"], 1e-9) / 1e6,
                 stripe_bytes=STRIPE_BYTES, stripe_threads=args.stripes)
    print(json.dumps(stats, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description="CPU read benchmark of the streaming source")
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--unit-gib", type=float, default=1.0)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--disk-gib", type=float, default=8.0)
    parser.add_argument("--ram-gib", type=float, default=2.0)
    parser.add_argument("--limit-gib", type=float, default=16.0)
    parser.add_argument("--skip-gib", type=float, default=0.0)
    parser.add_argument("--stripes", type=int, default=8)
    _bench(parser.parse_args())


if __name__ == "__main__":
    main()
