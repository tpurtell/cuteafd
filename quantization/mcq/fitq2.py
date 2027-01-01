"""FITQ 2.0 packages: the upstream safetensors container, written directly by MCQ (#1030 C8, DESIGN.md section 4).

A package is a valid FITQ 2.0 folder (``config.json`` with the four-key ``quantization_config``,
``fitq_manifest.json``, safetensors shards and their index) plus our two files beside it: ``cuteafd.json``
(schema ``cuteafd-fitq-v1``: source, the base's ``weights_sha256``, provenance, the reply-reference entry) and the
optional reply-reference sidecar. No MC views, no BF16 original core: the core is quantized in the checkpoint, fq6 by
default (``core_code``). Every matrix uses 128-wide input and output rotations (TJ Ask #327).

The encoder (the fork's FITQ 2.0 writer, C2 #1035) hands each matrix over as a ``LinearRecord``: streams already in
2.0 order (input-major tiles, row-major values in a tile, fq4/fq6 planar), FP32 row scales and packed sign words.
This module plans the files from geometry alone, appends bytes through the journal as the causal pass produces them
(``Writer``, the same sink calls as ``writer.Writer``), and writes the metadata last.

Files follow ``file_layout`` (ask #132): one stack per file (``meta.shards[].group``: native, core, experts, mtp,
tables), at most one file per layer and stack, files of whole layers between 2 and 5 GB. Inside a file each unit's
large tensors lie in arrival order, 256-byte aligned; its small ones (output signs, input signs, small exact
tensors) follow at the unit's end, written when the unit seals. Files are numbered ``model-0000k-of-0000n``.

Hashes: the format requires ``tensor_sha256``, the shard ``sha256``, ``weights_sha256`` and ``signature``. They are
written here, from the bytes in hand (shards once, at ``finalize``), and never checked by CuteAFD (TJ: no
tensor-content hash checks anywhere; metadata checks only).

The FITQ 2.0 ``int8row`` per-row table encoding and zero-scale FP16 floor (``SCALE_FLOOR = 2^-14``) follow the public
Apache-2.0 ``Morrowmake/fitq`` repository (revision ``231bc88e``; see ``THIRD_PARTY_NOTICES.md``).
"""
from __future__ import annotations

from copy import deepcopy
import csv
from dataclasses import dataclass, replace
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import struct

import numpy as np

from . import file_layout, fitq_reference as reference, naming
from .journal import FINISH, atomic_json, canonical, fsync_directory

CODEBOOK = "fitq2"
SNAPSHOT = "2.0-dev"           # what the spec asks a writer to put in meta.snapshot; nothing reads it back
MANIFEST, INDEX, ADDENDUM = "fitq_manifest.json", "model.safetensors.index.json", "cuteafd.json"
ADDENDUM_SCHEMA = "cuteafd-fitq-v1"
TILE_ORDER = "input_major"
QUANTIZATION_CONFIG = dict(quant_method="fitq", version=SNAPSHOT, tile_order=TILE_ORDER, manifest=MANIFEST)
SHARD_METADATA = dict(format="fitq", version=SNAPSHOT, tile_order=TILE_ORDER, manifest=MANIFEST)
ALIGN, SHARD_ALIGN = 256, 16384
ROTATION = 128                 # rot_in = rot_out = 128 for every matrix (TJ Ask #327)
A8_BLOCK = 128
ERROR_CSV = "per-module-errors.csv"
STACKS = ("native", "core", "experts", "mtp", "tables")
CODES = {name: dict(words=row[0], centre=row[2], unit_bits=row[3], bits=row[4])
         for name, row in reference.V2_CODES.items()}
WIDTH_CODES = {row["bits"]: name for name, row in CODES.items()}
# A standalone package has one core width, shared by its dense projections, head and eligible MTP projections.
# Dense-only checkpoints (zero routed experts) may request any single FITQ 2.0 width (any trellis code or plain8).
CORE_CODES = {name: CODES[name]["bits"] for name in naming.FITQ2_PACKED_CORES}
CORE_CODES["plain8"] = 8
DENSE_CORE_CODES = {**{name: row["bits"] for name, row in CODES.items()}, **CORE_CODES}
DENSE_WIDTH_CODES = {bits: name for name, bits in DENSE_CORE_CODES.items()}
DEFAULT_CORE_CODE = naming.FITQ2_DEFAULT_CORE
_OUTER_VISION = re.compile(r"(?:^|\.)(?:visual|vision_|patch_merger|pre_mm_projector)")


def has_routed_experts(adapter):
    """Whether ``adapter`` owns any routed-expert projection in its units."""
    return any(module.expert for unit in adapter.units() for module in adapter.modules(unit))
ITEM_BYTES = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
              "U32": 4, "I32": 4, "F32": 4, "U64": 8, "I64": 8, "F64": 8}
NUMPY = {"U32": (np.uint32, np.int32), "F32": (np.float32,), "F16": (np.float16,), "U8": (np.uint8,)}
SCALE_FLOOR = 2.0 ** -14       # fallback FP16 scale when fp16(absmax / 127) underflows to 0
# A record's parts: field -> (safetensors suffix, dtype, shape from (N, K, words per tile)).
PARTS = {
    "packed": {"streams": (".streams", "U32", lambda n, k, w: [k // 16, n // 16, w]),
               "s_row": (".s_row", "F32", lambda n, k, w: [n]),
               "out_signs": (".out_signs", "U32", lambda n, k, w: [n // 32])},
    "plain8": {"u8": (".q", "U8", lambda n, k, w: [n, k]),
               "s_row": (".s_row", "F32", lambda n, k, w: [n]),
               "out_signs": (".out_signs", "U32", lambda n, k, w: [n // 32])},
}
TABLE_PARTS = {
    "int8row": {"scale": (".scales", "F16", lambda r, d: [r]),
                "u8": (".q", "U8", lambda r, d: [r, d])},
}
NAME_KEYS = ("embedding", "experts", "head", "layers")
TORCH_DTYPES = {"bfloat16": "BF16", "float16": "F16", "float32": "F32", "int32": "I32", "int16": "I16",
                "int64": "I64", "uint8": "U8", "float8_e4m3fn": "F8_E4M3"}


def _nbytes(dtype, shape):
    return math.prod(shape) * ITEM_BYTES[dtype]


def code_for_width(bits):
    if bits not in WIDTH_CODES:
        raise ValueError(f"FITQ 2.0 has no code at {bits} bits: {sorted(WIDTH_CODES)}")
    return WIDTH_CODES[bits]


def unit_value(code):
    """The code's normative unit as the exact FP32 value, a Python float."""
    return float(reference.f32(CODES[code]["unit_bits"]))


def check_matrix(name, shape):
    """Our kernels walk N and K in 128 blocks and run 128-wide rotations: no N or K tail (C1: none exists)."""
    if len(shape) != 2 or any(type(d) is not int or d <= 0 or d % 128 for d in shape):
        raise ValueError(f"{name}: FITQ 2.0 matrices here are [N, K] with N and K multiples of 128, not {list(shape)}")


def encode_int8row(tensor, *, name="table", chunk_rows=4096):
    """Encode a 2D table ``[R, d]`` into FITQ 2.0 ``int8row`` (``scale`` F16 ``[R]``, ``u8`` U8 ``[R, d]``).

    Per-row scale is ``fp16(absmax / 127)``; positive subnormal FP16 scales in ``(0, 2^-14)`` are preserved,
    while any row whose FP16 scale is exact zero (all-zero rows or rows whose ``absmax / 127`` underflows to
    ``0.0`` in FP16) gets ``SCALE_FLOOR = 2^-14`` and all ``u = 128`` so it decodes to exact ``0.0``. Quantized
    values use round-to-nearest-even clamped to ``[-127, 127]`` stored as ``u = q + 128`` in ``uint8``. Processes
    rows in chunks so peak FP32 scratch stays bounded.
    """
    is_torch = hasattr(tensor, "detach") and hasattr(tensor, "to")
    shape = tuple(int(d) for d in tensor.shape)
    if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
        raise ValueError(f"{name}: int8row expects 2D [R, d] with positive dims, got {list(shape)}")
    rows, cols = shape
    scales = np.empty((rows,), dtype="<f2")
    u8 = np.empty((rows, cols), dtype=np.uint8)
    step = max(1, int(chunk_rows))
    floor32 = np.float32(SCALE_FLOOR)
    zero32 = np.float32(0.0)
    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step)
        if is_torch:
            ef = tensor[r0:r1].detach().to(device="cpu", dtype=tensor.dtype).float().numpy()
        else:
            ef = np.asarray(tensor[r0:r1], dtype=np.float32)
        if not bool(np.all(np.isfinite(ef))):
            raise ValueError(f"{name}: row scale not representable in fp16 (nonfinite input)")
        amax = np.abs(ef).max(axis=1, keepdims=True)
        with np.errstate(over="ignore", invalid="ignore"):
            s = (amax / np.float32(127.0)).astype(np.float16).astype(np.float32)
        s = np.where(s == zero32, floor32, s)
        bad = ~np.isfinite(s) | (s <= zero32)
        if np.any(bad):
            raise ValueError(f"{name}: row scale not representable in fp16 for {int(bad.sum())} row(s)")
        q = np.clip(np.rint(ef / s), np.float32(-127.0), np.float32(127.0)) + zero32
        scales[r0:r1] = s.reshape(-1).astype("<f2")
        u8[r0:r1] = (q + np.float32(128.0)).astype(np.uint8)
    return scales, u8


def decode_int8row(scale, u8):
    """Decode FITQ 2.0 ``int8row`` (``scale`` F16 ``[R]``, ``u8`` U8 ``[R, d]``) into FP32 ``[R, d]``."""
    s = np.asarray(scale, dtype=np.float32)[:, None]
    q = np.asarray(u8, dtype=np.float32) - np.float32(128.0)
    return s * q


# What the encoder hands over (C2, #1035).
@dataclass(frozen=True)
class LinearRecord:
    """One encoded matrix in 2.0 order.

    ``streams``: uint32 ``[K / 16, N / 16, W]`` (``packed``), tiles input-major, value ``p`` of a tile at output
    ``p >> 4`` and input ``p & 15``, coarse words then planar fine words; ``q``: the stored uint8 ``[N, K]``
    row-major (``plain8``: the spec's ``u``, value ``u - 128``). ``s_row``: float32 ``[N]``, finite and normal.
    ``sign_in`` / ``out_signs``: the 128-block input and output signs packed as uint32 words, LSB first, bit 1 =
    multiply by -1. ``unit``: the code's default FP32 unit (the engine refuses any other). ``dead_outputs``: output
    rows whose source absmax is <= 1e-30; each must reconstruct to exactly 0 in the original basis or the package
    refuses it (a 2.0 sign bit cannot store the MC format's zero output sign).
    """
    code: str
    shape: tuple
    s_row: object
    sign_in: object
    out_signs: object
    streams: object = None
    q: object = None
    unit: float | None = None
    effort: str = "default"
    dead_outputs: tuple = ()


# What the plan is made of.
@dataclass(frozen=True)
class Exact:
    """A tensor stored as is (``exact``): norms, router, embeddings, tables."""
    name: str
    dtype: str
    shape: tuple
    unit: str
    layer: int
    stack: str = "native"
    role: str = "native"


@dataclass(frozen=True)
class Int8Row:
    """A 2D lookup table stored row-by-row as FITQ 2.0 ``int8row`` (F16 ``.scales`` + U8 ``.q``)."""
    name: str
    shape: tuple
    unit: str
    layer: int
    stack: str = "native"
    role: str = "embedding"


@dataclass(frozen=True)
class Linear:
    """A quantized matrix: record name (``<module>.weight``), code and ``[N, K]``. ``open``: a mix decides its code
    with the layer (``Plan.decide``); until then it stands at its planned code."""
    name: str
    code: str
    shape: tuple
    unit: str
    layer: int
    stack: str
    role: str
    open: bool = False


@dataclass(frozen=True)
class Slot:
    """One safetensors tensor of a shard (a part or a pad), at an offset relative to the data start."""
    name: str
    dtype: str
    shape: tuple
    nbytes: int
    offset: int
    unit: str | None = None
    record: str | None = None
    field: str | None = None
    tail: bool = False

    @property
    def end(self):
        return self.offset + self.nbytes


def _aligned(part):
    """Spec: every streams / q / s_row / scales tensor and every tensor of 256 bytes or more starts on 256 bytes."""
    return part.nbytes >= ALIGN or part.field in ("streams", "u8", "s_row", "scale")


class Plan:
    """Every shard, tensor, pad and offset of one package, from geometry alone.

    ``items``: ``Exact`` and ``Linear`` in the order the causal pass produces them (within a unit, large tensors
    must arrive in this order). Input signs become ``signs`` records, one per (unit, stack, K): every matrix of a
    layer's stack that reads the same width shares it (the fork draws one sign vector per input width; the writer
    refuses a member whose signs differ). ``names``: ``meta.names`` (embedding, experts, head, layers).
    """

    def __init__(self, items, *, names, model_type, min_bytes=file_layout.MIN_FILE_BYTES,
                 max_bytes=file_layout.MAX_FILE_BYTES, split_outer_vision=False):
        if set(names) != set(NAME_KEYS) or not all(isinstance(v, str) and v for v in names.values()):
            raise ValueError(f"meta.names needs non-empty {', '.join(NAME_KEYS)}")
        if not isinstance(model_type, str) or not model_type:
            raise ValueError("a FITQ 2.0 manifest names the source model_type")
        self.names, self.model_type = dict(names), model_type
        self.units, self.records, self.order = [], {}, []
        seen_units = set()
        self.sign_of = {}
        for item in items:
            if item.unit not in seen_units:
                seen_units.add(item.unit)
                self.units.append(item.unit)
            elif self.units[-1] != item.unit:
                raise ValueError(f"unit {item.unit} comes back after {self.units[-1]}: items must keep causal order")
            if item.stack not in STACKS:
                raise ValueError(f"unknown FITQ 2.0 stack {item.stack!r}")
            if isinstance(item, Linear):
                check_matrix(item.name, item.shape)
                if item.code not in CODES and item.code != "plain8":
                    raise ValueError(f"{item.name}: unknown FITQ 2.0 code {item.code!r}")
                if item.open and item.code == "plain8":
                    raise ValueError(f"{item.name}: a mix takes trellis codes only")
                label = f"L{item.layer}" if item.layer >= 0 else re.sub(r"[^A-Za-z0-9_-]", "_", item.unit)
                group = f"{label}.in.{item.stack}.k{item.shape[1]}"
                if group not in self.records:
                    self._add(group, dict(kind="signs", n=item.shape[1], block=ROTATION, shape=[item.shape[1]],
                                          layer=item.layer, role="signs", unit=item.unit, stack=item.stack))
                elif self.records[group]["unit"] != item.unit:
                    raise ValueError(f"sign group {group} spans units")
                self.sign_of[item.name] = group
                self._add(item.name, dict(kind="plain8" if item.code == "plain8" else "packed", code=item.code,
                                          shape=list(item.shape), layer=item.layer, role=item.role, unit=item.unit,
                                          stack=item.stack, open=item.open, sign_in=group))
            elif isinstance(item, Int8Row):
                if len(item.shape) != 2 or any(type(d) is not int or d <= 0 for d in item.shape):
                    raise ValueError(f"{item.name}: invalid int8row shape {list(item.shape)}")
                self._add(item.name, dict(kind="int8row", shape=list(item.shape), layer=item.layer,
                                          role=item.role, unit=item.unit, stack=item.stack))
            else:
                if item.dtype not in ITEM_BYTES or not item.shape or math.prod(item.shape) < 1:
                    raise ValueError(f"{item.name}: invalid exact tensor {item.dtype}{list(item.shape)}")
                self._add(item.name, dict(kind="exact", dtype=item.dtype, shape=list(item.shape), layer=item.layer,
                                          role=item.role, unit=item.unit, stack=item.stack))
        if not self.records:
            raise ValueError("a package needs tensors")
        # Shards (TJ's file layout rule, ``file_layout``): whole units per file, one stack per file, then one global
        # numbering in stack order. Core is everything that is neither a routed expert nor a table, so a unit's exact
        # tensors (norms, router, a drafter's projections, the embedding) share its core file with its core matrices;
        # routed experts (``experts``, a drafter's ``mtp``) and each table keep files of their own.
        self.place = {name: "core" if r["kind"] in ("exact", "int8row") and r["stack"] in ("native", "mtp") else r["stack"]
                      for name, r in self.records.items()}
        stacks, keys = {}, {}
        for name in self.order:
            r = self.records[name]
            stacks.setdefault(self.place[name], {})[name] = sum(p[3] for p in self._parts(name))
            if r["stack"] == "tables":
                keys[name] = ("table", name)
            elif r["layer"] >= 0:
                keys[name] = ("layer", ("", r["layer"]))
            elif split_outer_vision and (
                r["role"] == "vision"
                or (r["kind"] == "signs" and r["unit"] == "embed")
                or (r["kind"] == "exact" and _OUTER_VISION.search(name))
            ):
                keys[name] = ("outer", f"{r['unit']}:vision")
            else:
                keys[name] = ("outer", r["unit"])
        planned = [(stack, names) for stack in STACKS if stack in stacks
                   for names in file_layout.pack_stack(stacks[stack], min_bytes=min_bytes, max_bytes=max_bytes,
                                                       unit_of=keys.__getitem__)]
        count = len(planned)
        self.files = ["model.safetensors"] if count == 1 else [
            f"model-{i:05d}-of-{count:05d}.safetensors" for i in range(1, count + 1)]
        self.group, self.shard_of = {}, {}
        for filename, (stack, names) in zip(self.files, planned):
            self.group[filename] = stack
            for name in names:
                self.shard_of[name] = filename
        # Files whose header waits for a mix's codes: reserved at the start, filled once every unit is sealed.
        self.mixed_files = frozenset(self.shard_of[n] for n in self.order if self.records[n].get("open"))
        # A unit's exact tensors and its encoded matrices arrive in no fixed order between them (leases against
        # encodes), so where both share a file the exact ones wait in the unit's tail and are written at its seal.
        encoded = {(self.shard_of[n], self.records[n]["unit"]) for n in self.order
                   if self.records[n]["kind"] in ("packed", "plain8")}
        self.deferred = frozenset(n for n in self.order if self.records[n]["kind"] == "exact"
                                  and (self.shard_of[n], self.records[n]["unit"]) in encoded)
        self._layout()
        self.rooms = {filename: self._room(filename) for filename in self.files}
        self._place()

    def _add(self, name, record):
        if not isinstance(name, str) or not name or name.startswith("__") or name in self.records:
            raise ValueError(f"invalid or repeated FITQ 2.0 tensor name {name!r}")
        self.records[name] = record
        self.order.append(name)

    def _parts(self, name):
        """``(field, safetensors name, dtype, nbytes, shape)`` of a record, in the record's arrival order."""
        r = self.records[name]
        if r["kind"] == "exact":
            return [("data", name, r["dtype"], _nbytes(r["dtype"], r["shape"]), list(r["shape"]))]
        if r["kind"] == "signs":
            return [("bits", name + ".signs", "U32", r["n"] // 8, [r["n"] // 32])]
        if r["kind"] == "int8row":
            rows, cols = r["shape"]
            return [(f, name + suffix, dtype, _nbytes(dtype, shape(rows, cols)), shape(rows, cols))
                    for f, (suffix, dtype, shape) in TABLE_PARTS["int8row"].items()]
        n, k = r["shape"]
        words = CODES[r["code"]]["words"] if r["kind"] == "packed" else 0
        return [(f, name + suffix, dtype, _nbytes(dtype, shape(n, k, words)), shape(n, k, words))
                for f, (suffix, dtype, shape) in PARTS[r["kind"]].items()]

    def _layout(self):
        """Slots of every shard from the records' present codes: per unit its large parts in arrival order, then its
        small parts (and every signs record) at the unit's end; pads before aligned parts; the 16 KiB shard pad."""
        self.slots, self.entries, self.unit_ends, self.payload_end = {}, {}, {}, {}
        self.pads, self.tails = {}, {}
        by_file = {filename: [] for filename in self.files}
        for name in self.order:
            by_file[self.shard_of[name]].append(name)
        aligned_fields = ("streams", "u8", "s_row", "scale")
        for filename in self.files:
            body, tail = {}, {}
            for name in by_file[filename]:
                r = self.records[name]
                unit = r["unit"]
                is_signs = r["kind"] == "signs"
                is_deferred = name in self.deferred
                for f, st, dtype, nbytes, shape in self._parts(name):
                    small = is_signs or f == "out_signs" or nbytes < ALIGN or is_deferred
                    (tail if small else body).setdefault(unit, []).append(
                        (st, dtype, tuple(shape), nbytes, unit, name, f, small)
                    )
            slots, cursor, pads = [], 0, 0
            for unit in (u for u in self.units if u in body or u in tail):
                tail_rows = tail.get(unit)
                if tail_rows:
                    tail_rows.sort(key=lambda p: (not (p[3] >= ALIGN or p[6] in aligned_fields), p[0]))
                    rows = (body.get(unit) or []) + tail_rows
                else:
                    rows = body.get(unit) or []
                for st, dtype, shape, nbytes, u_name, rec_name, field, small in rows:
                    if (nbytes >= ALIGN or field in aligned_fields) and cursor % ALIGN:
                        size = -cursor % ALIGN
                        slots.append(Slot(f"__fitq_pad_{pads}", "U8", (size,), size, cursor, unit, tail=small))
                        pads, cursor = pads + 1, cursor + size
                    slots.append(Slot(st, dtype, shape, nbytes, cursor, u_name, rec_name, field, small))
                    cursor += nbytes
                self.unit_ends[filename, unit] = cursor
            self.slots[filename], self.payload_end[filename] = slots, cursor
            self.pads[filename] = {slot.offset: slot for slot in slots if slot.record is None}
            for slot in slots:
                if slot.record is not None:
                    if slot.name in self.entries:
                        raise ValueError(f"FITQ 2.0 tensor {slot.name!r} of {slot.record!r} repeats a part of "
                                         f"{self.entries[slot.name][1].record!r}: physical names must be unique")
                    self.entries[slot.name] = (filename, slot)
                    if slot.tail:
                        self.tails.setdefault((filename, slot.unit), []).append(slot)

    def _header(self, filename, shard_pad):
        header = {"__metadata__": dict(SHARD_METADATA)}
        for slot in self.slots[filename]:
            header[slot.name] = dict(dtype=slot.dtype, shape=list(slot.shape), data_offsets=[slot.offset, slot.end])
        end = self.payload_end[filename]
        if shard_pad:
            header["__fitq_shard_pad"] = dict(dtype="U8", shape=[shard_pad], data_offsets=[end, end + shard_pad])
        return header

    def _room(self, filename):
        """The header's length: minimal for a file whose codes are known (the shard pad and the room depend on each
        other, so settle them together); in a mixed file the most any choice can need (a choice moves offsets
        inside its layer, whose digits can grow up to the payload's; every trellis W has two digits)."""
        end = self.payload_end[filename]
        base_len = len(canonical(self._header(filename, 0)))

        def header_len(pad):
            if not pad:
                return base_len
            entry = canonical({"__fitq_shard_pad": dict(dtype="U8", shape=[pad], data_offsets=[end, end + pad])})
            return base_len + len(entry) - 1

        def room(text_bytes):
            return (8 + text_bytes + ALIGN - 1) // ALIGN * ALIGN - 8

        if filename not in self.mixed_files:
            pad = SHARD_ALIGN - 1
            for _ in range(8):
                length = room(header_len(pad))
                start = 8 + length
                settled = (start + end + SHARD_ALIGN - 1) // SHARD_ALIGN * SHARD_ALIGN - start - end
                if settled == pad:
                    return length
                pad = settled
        units = {self.records[n]["unit"] for n in self.order if self.records[n].get("open")
                 and self.shard_of[n] == filename}
        slack = sum(2 * len(str(end)) - len(str(slot.offset)) - len(str(slot.end))
                    for slot in self.slots[filename] if slot.unit in units)
        return room(header_len(SHARD_ALIGN - 1) + slack)

    def _place(self):
        self.data_offsets, self.sizes = {}, {}
        for filename in self.files:
            start = 8 + self.rooms[filename]
            self.data_offsets[filename] = start
            self.sizes[filename] = (start + self.payload_end[filename] + SHARD_ALIGN - 1) // SHARD_ALIGN * SHARD_ALIGN

    def shard_pad(self, filename):
        return self.sizes[filename] - self.data_offsets[filename] - self.payload_end[filename]

    def header(self, filename):
        """The shard's safetensors header bytes (length prefix, JSON, padding), once its codes are decided."""
        open_names = [n for n in self.order if self.records[n].get("open") and self.shard_of[n] == filename]
        if open_names:
            raise ValueError(f"{filename} still has matrices without a code: {open_names[:3]}")
        text = canonical(self._header(filename, self.shard_pad(filename))).encode()
        room = self.rooms[filename]
        if len(text) > room:
            raise ValueError(f"{filename} needs a longer header than was reserved")
        spare = room - len(text)
        # Readers allow under 256 trailing spaces; a mix's spare room goes inside the object, which JSON ignores.
        text = text + b" " * spare if spare < ALIGN else text[:-1] + b" " * spare + b"}"
        return struct.pack("<Q", room) + text

    def decide(self, codes):
        """The codes a mix chose for one layer's open matrices, laid where they stood: no other offset moves."""
        unknown = [n for n in codes if not self.records.get(n, {}).get("open")]
        if unknown:
            raise ValueError(f"codes for decided or unknown matrices: {unknown[:4]}")
        if bad := [c for c in codes.values() if c not in CODES]:
            raise ValueError(f"a mix takes trellis codes, not {bad[:2]}")
        units = {self.records[n]["unit"] for n in codes}

        def shape(slot):     # what may not move: everything outside the decided units, and every unit end
            return (slot.name, slot.unit) if slot.unit in units else (slot.name, slot.offset, slot.nbytes)

        before = ({f: list(map(shape, self.slots[f])) for f in self.files}, dict(self.unit_ends))
        saved = {n: dict(self.records[n]) for n in codes}
        for name, code in codes.items():
            self.records[name].update(code=code, open=False)
        self._layout()
        if ({f: list(map(shape, self.slots[f])) for f in self.files}, self.unit_ends) != before:
            for name, record in saved.items():
                self.records[name] = record
            self._layout()
            raise ValueError("the chosen codes change the size or layout of their layer")

    @property
    def undecided(self):
        return {n for n in self.order if self.records[n].get("open")}

    def weight_map(self):
        return {slot.name: f for f in self.files for slot in self.slots[f] if slot.record is not None}

    def payload(self):
        return sum(slot.nbytes for f in self.files for slot in self.slots[f] if slot.record is not None)

    @property
    def total_bytes(self):
        return sum(self.sizes.values())

    def linear(self, name):
        r = self.records[name]
        if r["kind"] not in ("packed", "plain8"):
            raise KeyError(f"{name} is not a planned matrix")
        return r

    def deferred_exact_bytes(self):
        """Maximum per-unit bytes of exact tensors buffered in host RAM until unit seal."""
        by_unit = {}
        for name in self.deferred:
            r = self.records[name]
            by_unit[r["unit"]] = by_unit.get(r["unit"], 0) + _nbytes(r["dtype"], r["shape"])
        return max(by_unit.values(), default=0)

    def manifest_records(self):
        """The manifest's ``tensors``: every record with its shard index and part names, no bookkeeping keys."""
        index = {f: i for i, f in enumerate(self.files)}
        tensors = {}
        for name in self.order:
            r = self.records[name]
            row = dict(kind=r["kind"], layer=r["layer"], role=r["role"], shape=list(r["shape"]),
                       shard=index[self.shard_of[name]], parts={p[0]: p[1] for p in self._parts(name)})
            if r["kind"] == "exact":
                row["dtype"] = r["dtype"]
            elif r["kind"] == "signs":
                row.update(n=r["n"], block=r["block"])
            elif r["kind"] == "int8row":
                pass
            else:
                row.update(rot_in=ROTATION, rot_out=ROTATION, sign_in=r["sign_in"])
                if r["kind"] == "packed":
                    row.update(code=r["code"], effort=r.get("effort", "default"), unit=unit_value(r["code"]),
                               tile_order=TILE_ORDER)
            tensors[name] = row
        return tensors

    @classmethod
    def from_adapter(cls, adapter, *, core_code=DEFAULT_CORE_CODE, mix=None, width_map=None,
                     split_outer_vision=None, **bounds):
        """The plan of one adapter's pass: its native tensors exact, its core modules at ``core_code``, its routed
        experts at their width (a drafter's in the ``mtp`` stack), or with ``mix`` (``allocate.Split``) at the widths
        it lays out until ``decide``, or driven by a resolved ``width_map`` (``width_map.ResolvedWidthMap``) with
        per-module core/expert/vision widths and optional ``int8row`` embedding. MoE adapters without ``width_map``
        take ``CORE_CODES`` (``fq6`` or ``plain8``); dense-only adapters take any single code in ``DENSE_CORE_CODES``
        and no ``mix``. Outer vision tensors stay in their unit unless ``split_outer_vision = True``."""
        if width_map is not None:
            if mix is not None:
                raise ValueError("width_map and mix are mutually exclusive")
            if hasattr(width_map, "resolve"):
                width_map = width_map.resolve(adapter)
            return cls._from_adapter_width_map(adapter, width_map, split_outer_vision=split_outer_vision, **bounds)
        routed = has_routed_experts(adapter)
        allowed_codes = CORE_CODES if routed else DENSE_CORE_CODES
        if core_code not in allowed_codes:
            raise ValueError(f"core_code is one of {', '.join(allowed_codes)}")
        if not routed and mix is not None:
            raise ValueError("a dense-only checkpoint has no routed experts to mix")
        core_bits = allowed_codes[core_code]
        own = {} if mix is None else dict(mix.layout())
        stored = getattr(adapter, "stored", lambda name: None)
        extras = getattr(adapter, "extras", lambda unit: {})
        drafter_units = [u for u in adapter.units() if any(m.drafter for m in adapter.modules(u))]
        items, seen, sources = [], set(), set()
        for unit in adapter.units():
            if getattr(adapter, "is_forward_only", None) and adapter.is_forward_only(unit):
                continue
            layer = unit_layer(adapter, unit, drafter_units)
            modules = adapter.modules(unit)
            native_stack = "mtp" if unit in drafter_units else "native"
            for name, tensor in extras(unit).items():
                if name in adapter.inventory or name in seen:
                    raise ValueError(f"an extra package tensor repeats a source tensor: {name}")
                seen.add(name)
                dtype = TORCH_DTYPES[str(tensor.dtype).removeprefix("torch.")]
                items.append(Exact(name, dtype, tuple(tensor.shape), unit, layer, native_stack))
            reads = adapter.read_plan(unit)
            for extent in _package_extents(adapter, reads):
                if extent.name in seen:
                    continue
                seen.add(extent.name)
                role = adapter.role(extent.name)
                if role == "expert":
                    raise ValueError(f"routed expert in a core read unit: {extent.name}")
                if role in ("core", "drafter"):
                    sources.add(extent.name)      # quantized in the package; no original core is kept
                    continue
                kept = stored(extent.name)
                dtype, shape = (extent.dtype, tuple(extent.shape)) if kept is None else (kept.dtype, tuple(kept.shape))
                # A table the adapter stores converted (Qwen4's FP8 PLE and its scale) is the family's contract, read
                # by name. A source FP8 tensor kept as is relied on the source config's block-scale declaration,
                # which the four-key FITQ 2.0 config replaces.
                if kept is None and dtype.startswith("F8") and "quantization_config" in adapter.document:
                    raise ValueError(f"{extent.name}: a native FP8 tensor of a quantized source loses its block-scale "
                                     "declaration in a FITQ 2.0 config")
                stack = "tables" if file_layout.is_table(extent.name) else native_stack
                items.append(Exact(extent.name, dtype, shape, unit, layer, stack,
                                   "table" if stack == "tables" else "native"))
            for module in modules:
                if not module.expert and module.source not in sources:
                    raise ValueError(f"module source is never read: {module.name}")
                bits = own.pop(module.name, None)
                if bits is not None and not module.expert:
                    raise ValueError(f"only a routed expert takes a width of its own: {module.name}")
                if module.expert:
                    code, stack, role = code_for_width(module.bits[0] if bits is None else bits), \
                        "mtp" if module.drafter else "experts", "expert"
                else:
                    code, stack, role = core_code, "core", "head" if unit == "head" else "core"
                    if module.bits != (core_bits,):
                        raise ValueError(f"{module.name}: the adapter quantizes the core at {module.bits}, "
                                         f"core_code {core_code} is {core_bits}")
                items.append(Linear(module.name + ".weight", code, (module.out_features, module.in_features), unit,
                                    layer, stack, role, open=bits is not None))
        if own:
            raise ValueError(f"a mix of modules outside the plan: {sorted(own)[:4]}")
        core_sources = {m.source for u in adapter.units() for m in adapter.modules(u) if not m.expert}
        if stray := sorted(n for n in sources if adapter.role(n) == "core" and n not in core_sources):
            raise ValueError(f"core tensors that no quantized module stores: {stray[:4]}")
        document = adapter.document
        model_type = (document.get("model_type") or document.get("text_config", {}).get("model_type")
                      or getattr(adapter, "name", None))
        if split_outer_vision is None:
            split_outer_vision = bool(getattr(adapter, "split_outer_vision", False))
        return cls(items, names=names_for(adapter, items), model_type=model_type,
                   split_outer_vision=split_outer_vision, **bounds)

    @classmethod
    def _from_adapter_width_map(cls, adapter, resolved, *, split_outer_vision=None, **bounds):
        """Plan one FITQ 2.0 package driven by a resolved ``qf-widthmap/1`` allocation."""
        stored = getattr(adapter, "stored", lambda name: None)
        extras = getattr(adapter, "extras", lambda unit: {})
        drafter_units = [u for u in adapter.units() if any(m.drafter for m in adapter.modules(u))]
        quantized_vision = resolved.quantized_vision
        items, seen, sources = [], set(), set()
        for unit in adapter.units():
            if getattr(adapter, "is_forward_only", None) and adapter.is_forward_only(unit):
                continue
            layer = unit_layer(adapter, unit, drafter_units)
            modules = adapter.modules(unit)
            by_source = {m.source: m for m in modules if not m.expert}
            native_stack = "mtp" if unit in drafter_units else "native"
            unit_vision_linears = []
            for name, tensor in extras(unit).items():
                if name in adapter.inventory or name in seen:
                    raise ValueError(f"an extra package tensor repeats a source tensor: {name}")
                seen.add(name)
                dtype = TORCH_DTYPES[str(tensor.dtype).removeprefix("torch.")]
                items.append(Exact(name, dtype, tuple(tensor.shape), unit, layer, native_stack))
            reads = adapter.read_plan(unit)
            for extent in _package_extents(adapter, reads):
                if extent.name in seen:
                    continue
                seen.add(extent.name)
                role = adapter.role(extent.name)
                if role == "expert":
                    raise ValueError(f"routed expert in a core read unit: {extent.name}")
                if role in ("core", "drafter"):
                    sources.add(extent.name)
                    mod = by_source.get(extent.name)
                    if mod is not None and resolved.code_of(mod.name) == "exact":
                        items.append(Exact(extent.name, extent.dtype, tuple(extent.shape), unit, layer,
                                           native_stack, "head" if unit == "head" else "core"))
                    continue
                if extent.name == resolved.embedding_name and resolved.embedding == "int8row":
                    items.append(Int8Row(extent.name, tuple(extent.shape), unit, layer, native_stack, "embedding"))
                    continue
                if extent.name in quantized_vision:
                    unit_vision_linears.append((extent.name, quantized_vision[extent.name], tuple(extent.shape)))
                    continue
                kept = stored(extent.name)
                dtype, shape = (extent.dtype, tuple(extent.shape)) if kept is None else (kept.dtype, tuple(kept.shape))
                if kept is None and dtype.startswith("F8") and "quantization_config" in adapter.document:
                    raise ValueError(f"{extent.name}: a native FP8 tensor of a quantized source loses its block-scale "
                                     "declaration in a FITQ 2.0 config")
                stack = "tables" if file_layout.is_table(extent.name) else native_stack
                rec_role = ("table" if stack == "tables" else
                            "vision" if _OUTER_VISION.search(extent.name) else
                            "embedding" if extent.name == resolved.embedding_name else "native")
                items.append(Exact(extent.name, dtype, shape, unit, layer, stack, rec_role))
            for vname, vcode, vshape in unit_vision_linears:
                items.append(Linear(vname, vcode, vshape, unit, layer, "core", "vision", open=False))
            for module in modules:
                if not module.expert and module.source not in sources:
                    raise ValueError(f"module source is never read: {module.name}")
                code = resolved.code_of(module.name)
                if code == "exact":
                    if module.expert:
                        raise ValueError(f"{module.name}: routed experts cannot be stored exact")
                    continue
                if module.expert:
                    if code not in CODES:
                        raise ValueError(f"{module.name}: routed experts take trellis codes only, not {code!r}")
                    stack, rec_role = "mtp" if module.drafter else "experts", "expert"
                else:
                    stack, rec_role = "core", "head" if unit == "head" else "core"
                items.append(Linear(module.name + ".weight", code, (module.out_features, module.in_features),
                                    unit, layer, stack, rec_role, open=False))
        core_sources = {m.source for u in adapter.units() for m in adapter.modules(u) if not m.expert}
        if stray := sorted(n for n in sources if adapter.role(n) == "core" and n not in core_sources):
            raise ValueError(f"core tensors that no quantized module stores: {stray[:4]}")
        document = adapter.document
        model_type = (document.get("model_type") or document.get("text_config", {}).get("model_type")
                      or getattr(adapter, "name", None))
        if split_outer_vision is None:
            split_outer_vision = bool(getattr(adapter, "split_outer_vision", False))
        return cls(items, names=names_for(adapter, items), model_type=model_type,
                   split_outer_vision=split_outer_vision, **bounds)


def _package_extents(adapter, reads):
    """The source tensors of a unit's core, native and ``keep_original`` reads, in read order. A native table read in
    parts (``Extent.parts``) counts once, as the whole tensor: its parts must follow each other and cover it."""
    open_table = end = None
    for read in reads:
        if not (read is reads[0] or read.native or read.keep_original):
            continue
        for extent in read.extents:
            if open_table is not None and (extent.whole != open_table.name or extent.offset != end):
                raise ValueError(f"the parts of {open_table.name} are not read in order: {extent.name}")
            if not extent.whole:
                yield extent
                continue
            whole = adapter.inventory[extent.whole]
            if open_table is None:
                if extent.offset != whole.offset or not read.native or not file_layout.is_table(whole.name):
                    raise ValueError(f"only a native table is read in parts, from its first row: {extent.name}")
                yield whole
            end = extent.offset + extent.nbytes
            open_table = None if end == whole.offset + whole.nbytes else whole
    if open_table is not None:
        raise ValueError(f"the read plan ends inside {open_table.name}")


def unit_layer(adapter, unit, drafter_units=()):
    """A record's ``layer``: the adapter's ``record_layer(unit)`` hook when present, else the decoder layer of
    ``layer-N``, past the decoder for a drafter unit, else -1."""
    hook = getattr(adapter, "record_layer", None)
    if hook is not None:
        return hook(unit)
    match = re.fullmatch(r"layer-(\d+)", unit)
    if match:
        return int(match[1])
    if unit in drafter_units:
        return adapter.layers + list(drafter_units).index(unit)
    return -1


def names_for(adapter, items):
    """``meta.names``: the adapter's ``fitq_names``, else read off its tensors."""
    given = getattr(adapter, "fitq_names", None)
    if given is not None:
        return dict(given)
    names = {}
    exact = [i for i in items if isinstance(i, (Exact, Int8Row))]
    linears = [i for i in items if isinstance(i, Linear)]
    embed = [i.name for i in exact if i.unit == "embed"]
    names["embedding"] = next((n for n in embed if n.endswith(("embed_tokens.weight", "tok_embeddings.weight"))),
                              embed[0] if embed else "")
    head = [i.name for i in items if i.unit == "head" and ("lm_head" in i.name or i.name.endswith("output.weight"))]
    names["head"] = head[0] if head else ""
    decoder = [i.name for i in items if i.layer >= 0 and file_layout.layer_unit(i.name) is not None
               and not i.name.startswith("mtp")]
    names["layers"] = file_layout.layer_unit(decoder[0])[0] if decoder else ""
    expert = next((i.name for i in linears if i.role == "expert" and file_layout.layer_unit(i.name)), None)
    names["experts"] = "mlp.experts"
    if expert:
        prefix, index = file_layout.layer_unit(expert)
        match = re.match(r"(.*?experts)\.\d+\.", expert[len(prefix) + len(str(index)) + 1:])
        names["experts"] = match[1] if match else ""
    if not all(names.values()):
        raise ValueError(f"cannot read meta.names off the adapter's tensors ({names}); give it fitq_names")
    return names


def _array(value, dtypes, shape, what):
    """A host numpy view of ``value`` (numpy or torch) with one of ``dtypes`` (bit views for U32) and ``shape``."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().contiguous().numpy()
    array = np.ascontiguousarray(value)
    if array.dtype.type not in dtypes or list(array.shape) != list(shape):
        raise ValueError(f"{what} is {array.dtype}{list(array.shape)}, planned {dtypes[0].__name__}{list(shape)}")
    return array.view(dtypes[0])


def weights_sha256(tensor_sha256, tensors):
    """The layout-invariant digest: records without parts and shard, each unit as 8 lowercase hex digits of its FP32
    bits (big-endian), canonical ASCII JSON beside ``tensor_sha256``, SHA-256."""
    logical = {}
    for name, record in tensors.items():
        row = {k: v for k, v in record.items() if k not in ("parts", "shard")}
        if "unit" in row:
            row["unit"] = struct.pack(">f", float(row["unit"])).hex()
        logical[name] = row
    text = json.dumps(dict(tensor_sha256=tensor_sha256, tensors=logical), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def manifest_bytes(meta, tensors):
    """The canonical manifest with its signature: SHA-256 of the bytes with the signature's 64 digits zeroed."""
    root = dict(format="FITQ", version=2, tile_order=TILE_ORDER, meta=dict(meta, signature="0" * 64), tensors=tensors)
    text = json.dumps(root, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")
    placeholder = b'"signature":"' + b"0" * 64 + b'"'
    if text.count(placeholder) != 1:
        raise ValueError("the manifest's signature field is not unique")
    signature = hashlib.sha256(text).hexdigest().encode("ascii")
    return text.replace(placeholder, b'"signature":"' + signature + b'"')


def config_document(document):
    """``config.json``: the source's, its own ``quantization_config`` replaced by the four FITQ 2.0 keys (a nested
    text config that declared one gets the same four)."""
    config = deepcopy(document)
    config["quantization_config"] = dict(QUANTIZATION_CONFIG)
    text = config.get("text_config")
    if isinstance(text, dict) and "quantization_config" in text:
        text["quantization_config"] = dict(QUANTIZATION_CONFIG)
    return config


def addendum(*, source, weights, provenance, family=None, reply_ref=None):
    """``cuteafd.json``: our addendum, bound to the base by its ``weights_sha256`` (re-sharding keeps it valid)."""
    if not source.get("repo") or not source.get("revision"):
        raise ValueError("cuteafd.json needs the pinned source repository and revision")
    document = dict(schema=ADDENDUM_SCHEMA, required_features=[], source=dict(repo=source["repo"],
                    revision=source["revision"]), base=dict(weights_sha256=weights), provenance=provenance)
    if family:
        document["family"] = family
    if reply_ref is not None:
        from .mc_package import mc_manifest
        mc_manifest.validate_reply_ref(reply_ref, document["source"])
        document["reply_ref"] = reply_ref
    return (canonical(document) + "\n").encode()


def extend_addendum(document, **entries):
    """``cuteafd.json`` with further entries, everything else as it is."""
    if document.get("schema") != ADDENDUM_SCHEMA:
        raise ValueError(f"the package has no {ADDENDUM_SCHEMA} addendum")
    return (canonical({**document, **entries}) + "\n").encode()


def attach_reply_ref(package, entry, sidecar):
    """Add a reply-reference sidecar to a finished FITQ 2.0 package: the file beside the base (in no index), the entry
    in ``cuteafd.json``. The base, its manifest and its signature do not change. The entry must bind to the package's
    source; the sidecar's header must match the entry (schema metadata, tensor geometry). No byte is hashed."""
    from . import fitq2_verify
    from .mc_package import mc_manifest
    package = Path(package)
    document = json.loads((package / ADDENDUM).read_text())
    data = extend_addendum(document, reply_ref=entry)
    mc_manifest.validate_reply_ref(entry, document["source"])
    check = fitq2_verify.Check()
    fitq2_verify._reply_ref_header(check, Path(sidecar), entry)
    check.done("reply_ref sidecar")
    _write(package / entry["file"], Path(sidecar).read_bytes())
    _write(package / ADDENDUM, data)
    fsync_directory(package)
    return dict(package=str(package), layers=len(entry["layers"]))


class Writer:
    """The causal pass's sink for one FITQ 2.0 package, and its metadata once every unit has sealed.

    The same calls as ``writer.Writer``: ``original`` (native tensors of a lease), ``core`` and ``experts``
    (encoded matrices, ``LinearRecord``), ``seal``, ``fill_headers`` and ``finalize``; ``exact`` and ``linear`` are
    the plain forms. Each unit's tensor digests (and dead-output counts) are saved beside its metrics at ``seal``,
    so a resumed run needs no read-back.
    """

    def __init__(self, journal, plan, adapter, *, directory, provenance):
        directory = Path(directory)
        if directory.is_absolute() or len(directory.parts) != 1 or directory.name in ("", ".", ".."):
            raise ValueError(f"a package directory is one plain name: {directory}")
        self.directory = directory.name
        mine = [f"{self.directory}/{filename}" for filename in plan.files]
        if [name for name in journal.planned if name.startswith(self.directory + "/")] != mine:
            raise ValueError("the journal was opened with a different file plan")
        missing_assets = [asset for asset in adapter.assets if not (adapter.source.snapshot / asset).is_file()]
        if missing_assets:
            raise FileNotFoundError(
                f"source snapshot {adapter.source.snapshot} is missing required package assets: {missing_assets}"
            )
        source = adapter.source
        if not source.repo or not source.revision:
            raise ValueError("a package needs its pinned source repository and revision")
        self.journal, self.plan, self.adapter = journal, plan, adapter
        self.output = journal.output / self.directory
        if not journal.sealed and (self.output / ADDENDUM).exists():
            raise ValueError(f"refusing to overwrite the finished checkpoint in {self.output}")
        self.output.mkdir(parents=True, exist_ok=True)
        self.provenance = json.loads(canonical(provenance))
        self.metrics_dir = journal.root / "metrics" / self.directory
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        self._stored = getattr(adapter, "stored", lambda name: None)
        self._extras = getattr(adapter, "extras", lambda unit: {})
        self._part = None            # the open table: (name, bytes written, SHA-256 so far)
        self._extras_done, self._rows, self._tail, self._signs, self._sha, self._dead = set(), {}, {}, {}, {}, {}
        if plan.undecided:
            for unit in journal.sealed:          # a resumed run: the codes of the units it has sealed
                path = self.metrics_dir / f"{unit}.fitq2.json"
                if path.exists():
                    codes = {n: c for n, c in json.loads(path.read_text())["codes"].items() if n in plan.undecided}
                    if codes:
                        plan.decide(codes)

    # Bytes.
    def _file(self, filename):
        file = self.journal.file(f"{self.directory}/{filename}")
        if file.length == 0:
            if filename in self.plan.mixed_files:
                file.reserve(self.plan.data_offsets[filename])
            else:
                file.append(self.plan.header(filename))
        return file

    def _advance(self, filename, file, offset):
        """Write the planned zero pads between the file's end and ``offset``."""
        base, pads = self.plan.data_offsets[filename], self.plan.pads[filename]
        while file.length < offset and (pad := pads.get(file.length - base)) is not None:
            file.append(bytes(pad.nbytes))
        if file.length != offset:
            raise ValueError(f"{filename}: a tensor arrived out of the planned order "
                             f"({file.length} against {offset})")

    def _put(self, unit, name, data):
        filename, slot = self.plan.entries[name]
        if slot.unit != unit:
            raise ValueError(f"{name} belongs to {slot.unit}, not {unit}")
        view = memoryview(data).cast("B")
        if view.nbytes != slot.nbytes:
            raise ValueError(f"{name} is {view.nbytes} bytes, planned {slot.nbytes}")
        if slot.tail:
            self._tail.setdefault(unit, {})[name] = bytes(view)
            return
        file = self._file(filename)
        self._advance(filename, file, self.plan.data_offsets[filename] + slot.offset)
        file.append(view)

    def _digest(self, unit, record, parts):
        """``tensor_sha256``: the parts' bytes in sorted part-name order."""
        h = hashlib.sha256()
        for _, data in sorted(parts.items()):
            h.update(memoryview(data).cast("B"))
        self._sha.setdefault(unit, {})[record] = h.hexdigest()

    # Sink.
    def exact(self, unit, name, data):
        r = self.plan.records.get(name)
        if r is None or r["kind"] != "exact" or r["unit"] != unit:
            raise ValueError(f"{name} is not an exact tensor of {unit}")
        self._digest(unit, name, {"data": data})
        self._put(unit, name, data)

    def exact_part(self, unit, name, offset, data):
        """The next bytes of a table that arrives in parts, ``offset`` bytes into it: the same file bytes and digest as
        ``exact`` with the whole table. Nothing else is written to its file until its last part."""
        r = self.plan.records.get(name)
        if r is None or r["kind"] != "exact" or r["unit"] != unit or r["stack"] != "tables":
            raise ValueError(f"{name} is not a table of {unit}")
        filename, slot = self.plan.entries[name]
        view = memoryview(data).cast("B")
        known, done, digest = self._part or (name, 0, hashlib.sha256())
        if known != name or offset != done or done + view.nbytes > slot.nbytes or slot.tail:
            raise ValueError(f"{name}: a part at byte {offset}, after byte {done} of {known}")
        file = self._file(filename)
        start = self.plan.data_offsets[filename] + slot.offset
        if done == 0:
            self._advance(filename, file, start)
        elif file.length != start + done:
            raise ValueError(f"{filename}: something was written between two parts of {name}")
        file.append(view)
        digest.update(view)
        done += view.nbytes
        self._part = (name, done, digest)
        if done == slot.nbytes:
            self._sha.setdefault(unit, {})[name] = digest.hexdigest()
            self._part = None

    def int8row(self, unit, name, scale, u8):
        """One ``int8row`` table record (F16 ``scale`` [R] and U8 ``u8`` [R, d])."""
        r = self.plan.records.get(name)
        if r is None or r["kind"] != "int8row" or r["unit"] != unit:
            raise ValueError(f"{name} is not an int8row tensor of {unit}")
        rows, cols = r["shape"]
        scale_arr = _array(scale, NUMPY["F16"], [rows], f"{name}.scales")
        if not bool(np.all(np.isfinite(scale_arr) & (scale_arr > np.float16(0.0)))):
            raise ValueError(f"{name}: every int8row scale must be finite positive FP16 (> 0)")
        u8_arr = _array(u8, NUMPY["U8"], [rows, cols], f"{name}.q")
        parts = {"scale": scale_arr, "u8": u8_arr}
        self._digest(unit, name, parts)
        for f, (suffix, _, _) in TABLE_PARTS["int8row"].items():
            self._put(unit, name + suffix, parts[f])

    def original(self, unit, lease):
        """The native tensors of one lease, in plan order; the unit's extra tensors before its first lease."""
        from .journal import tensor_bytes
        if unit not in self._extras_done:
            self._extras_done.add(unit)
            for name, tensor in self._extras(unit).items():
                self.exact(unit, name, tensor_bytes(tensor))
        for extent in lease.unit.extents:
            if extent.whole:
                if self._stored(extent.whole) is not None:
                    raise ValueError(f"{extent.whole} is stored converted: it cannot be read in parts")
                self.exact_part(unit, extent.whole, extent.offset - self.adapter.inventory[extent.whole].offset,
                                lease.raw(extent.name))
                continue
            r = self.plan.records.get(extent.name)
            if r is None or r["unit"] != unit:
                continue          # a quantized module's source, or a tensor another unit writes
            if r["kind"] == "int8row":
                scale, u8 = encode_int8row(lease.tensors[extent.name], name=extent.name)
                self.int8row(unit, extent.name, scale, u8)
                continue
            if r["kind"] != "exact":
                continue
            kept = self._stored(extent.name)
            if kept is None:
                self.exact(unit, extent.name, lease.raw(extent.name))
                continue
            converted = kept.convert(lease.tensors[extent.name])
            if list(converted.shape) != r["shape"]:
                raise ValueError(f"{extent.name} converted to {list(converted.shape)}, planned {r['shape']}")
            self.exact(unit, extent.name, tensor_bytes(converted))

    def linear(self, unit, name, record):
        """One encoded matrix (``LinearRecord``) in 2.0 order."""
        r = self.plan.linear(name)
        if r["unit"] != unit:
            raise ValueError(f"{name} belongs to {r['unit']}, not {unit}")
        if r.get("open"):
            raise ValueError(f"{name} has no decided code yet")
        n, k = r["shape"]
        if record.code != r["code"] or tuple(record.shape) != (n, k):
            raise ValueError(f"{name} arrived as {record.code}{list(record.shape)}, planned {r['code']}{[n, k]}")
        if not isinstance(record.effort, str) or not record.effort:
            raise ValueError(f"{name}: effort is a non-empty string")
        s_row = _array(record.s_row, NUMPY["F32"], [n], f"{name}.s_row")
        exponent = (s_row.view(np.uint32) >> np.uint32(23)) & np.uint32(0xFF)
        if np.any(exponent == 0) or np.any(exponent == 0xFF):
            raise ValueError(f"{name}: every row scale must be finite and normal")
        sign_in = _array(record.sign_in, NUMPY["U32"], [k // 32], f"{name}.sign_in")
        out_signs = _array(record.out_signs, NUMPY["U32"], [n // 32], f"{name}.out_signs")
        if r["kind"] == "packed":
            unit_bits = CODES[r["code"]]["unit_bits"]
            if record.unit is not None and int(np.float32(record.unit).view(np.uint32)) != unit_bits:
                raise ValueError(f"{name}: unit {record.unit!r} is not the {r['code']} default (the engine refuses it)")
            body = _array(record.streams, NUMPY["U32"], [k // 16, n // 16, CODES[r["code"]]["words"]],
                          f"{name}.streams")
            parts = {"streams": body}
        else:
            body = _array(record.q, NUMPY["U8"], [n, k], f"{name}.q")
            parts = {"u8": body}
        dead = sorted(set(record.dead_outputs))
        if dead != list(record.dead_outputs) or any(type(i) is not int or not 0 <= i < n for i in dead):
            raise ValueError(f"{name}: dead_outputs are sorted distinct output rows")
        if dead:
            _require_zero_rows(name, r["code"], body, s_row, sign_in, out_signs, dead, n, k)
            self._dead.setdefault(unit, {})[name] = len(dead)
        r["effort"] = record.effort
        group = self.plan.sign_of[name]
        known = self._signs.get(group)
        if known is None:
            self._signs[group] = sign_in.tobytes()
            self._digest(unit, group, {"bits": sign_in})
            self._put(unit, group + ".signs", sign_in)
        elif known != sign_in.tobytes():
            raise ValueError(f"{name}: its input signs differ from the rest of sign group {group}")
        parts.update(s_row=s_row, out_signs=out_signs)
        self._digest(unit, name, parts)
        for f, (suffix, _, _) in PARTS[r["kind"]].items():
            self._put(unit, name + suffix, parts[f])

    def _record(self, name, bits, packed, metrics):
        """A ``LinearRecord`` as given, or from an encode's tensors (``encode.Fitq2Codec``) at ``bits``, with the
        encoder's effort from its ``metrics`` row."""
        if isinstance(packed, LinearRecord):
            return packed
        extra = set(packed) - {"streams", "q", "s_row", "sign_in", "out_signs", "dead_outputs"}
        if extra:
            raise ValueError(f"{name}: an encode with unknown tensors {sorted(extra)}")
        dead = packed.get("dead_outputs")
        return LinearRecord("plain8" if bits == CORE_CODES["plain8"] else code_for_width(bits),
                            tuple(self.plan.linear(name)["shape"]), packed["s_row"], packed["sign_in"],
                            packed["out_signs"], streams=packed.get("streams"), q=packed.get("q"),
                            effort=metrics.get("effort", "default"),
                            dead_outputs=() if dead is None else tuple(int(row) for row in dead.tolist()))

    def decide(self, widths):
        """A mix's widths of one layer (``{module: bits}``): the codes of its open matrices; every other matrix must
        already stand at its width (a plain package in a pass of mixes)."""
        codes, open_names = {}, self.plan.undecided
        for module, bits in widths.items():
            name = module + ".weight"
            code = code_for_width(bits)
            if name in open_names:
                codes[name] = code
            elif self.plan.linear(name)["code"] != code:
                raise ValueError(f"{name} stands at {self.plan.linear(name)['code']}, not {code}")
        if codes:
            self.plan.decide(codes)

    def core(self, unit, name, packed, metrics):
        """``packed`` = ``{bits: LinearRecord or encode tensors}`` of one core module (one entry: one core)."""
        if len(packed) != 1:
            raise ValueError(f"{name}: a FITQ 2.0 package stores one core code, got {sorted(packed)}")
        (bits, record), = packed.items()
        self.linear(unit, name + ".weight", self._record(name + ".weight", bits, record, metrics[bits]))
        self._rows.setdefault(unit, []).append(metrics[bits])

    def experts(self, unit, group, packed, metrics):
        """``packed`` = ``{module: LinearRecord or encode tensors}`` of one expert group; ``metrics`` its rows, which
        give each module its width."""
        rows = {row["module"]: row for row in metrics if "module" in row}
        for name, record in packed.items():
            if self.plan.linear(name + ".weight")["role"] != "expert":
                raise ValueError(f"{name} is not a routed expert")
            if not isinstance(record, LinearRecord) and name not in rows:
                raise ValueError(f"{name}: an encode without its metrics row")
            row = rows.get(name, {})
            self.linear(unit, name + ".weight", self._record(name + ".weight", row.get("bits"), record, row))
        self._rows.setdefault(unit, []).extend(metrics)

    def seal(self, unit):
        """Every planned byte of the unit in place: its small tensors, pads and a closing shard pad; then its
        digests, dead-output counts, codes and metrics, durably."""
        missing = [n for n, r in self.plan.records.items() if r["unit"] == unit and n not in self._sha.get(unit, {})]
        if missing:
            raise ValueError(f"{unit} sealed without {missing[:4]}")
        tail = self._tail.pop(unit, {})
        for filename in self.plan.files:
            end = self.plan.unit_ends.get((filename, unit))
            if end is None:
                continue
            file = self._file(filename)
            base = self.plan.data_offsets[filename]
            for slot in self.plan.tails.get((filename, unit), ()):
                self._advance(filename, file, base + slot.offset)
                file.append(tail.pop(slot.name))
            self._advance(filename, file, base + end)
            if end == self.plan.payload_end[filename]:
                file.append(bytes(self.plan.shard_pad(filename)))
                if file.length != self.plan.sizes[filename]:
                    raise ValueError(f"{filename} ends at {file.length}, planned {self.plan.sizes[filename]}")
        if tail:
            raise ValueError(f"{unit} left unplanned small tensors {sorted(tail)[:4]}")
        codes = {n: r["code"] for n, r in self.plan.records.items() if r["unit"] == unit and "code" in r}
        atomic_json(self.metrics_dir / f"{unit}.fitq2.json",
                    dict(tensor_sha256=self._sha.pop(unit), dead_outputs=self._dead.pop(unit, {}), codes=codes,
                         efforts={n: r.get("effort", "default") for n, r in self.plan.records.items()
                                  if r["unit"] == unit and r["kind"] == "packed"}))
        atomic_json(self.metrics_dir / f"{unit}.json", self._rows.pop(unit, []))

    def fill_headers(self):
        """The headers that waited for a mix's codes, once every unit is sealed. Idempotent."""
        for filename in sorted(self.plan.mixed_files):
            self.journal.file(f"{self.directory}/{filename}").fill(self.plan.header(filename))

    # Metadata.
    def _unit_state(self):
        sha, dead, efforts = {}, {}, {}
        for unit in self.plan.units:
            state = json.loads((self.metrics_dir / f"{unit}.fitq2.json").read_text())
            sha.update(state["tensor_sha256"])
            dead.update(state["dead_outputs"])
            efforts.update(state["efforts"])
        return sha, dead, efforts

    def _error_csv(self):
        rows = []
        for unit in self.plan.units:
            path = self.metrics_dir / f"{unit}.json"
            rows.extend(json.loads(path.read_text()) if path.exists() else [])
        if not rows:
            return None
        expected = {n.removesuffix(".weight") for n, r in self.plan.records.items() if r["kind"] in PARTS}
        if len(rows) != len(expected) or {row["module"] for row in rows} != expected:
            raise ValueError("error metrics must cover every quantized matrix exactly once")
        extra = sorted(set().union(*(row.keys() for row in rows)) - {"module", "bits"})
        text = io.StringIO(newline="")
        table = csv.DictWriter(text, ("module", "bits", *extra))
        table.writeheader()
        for row in rows:
            table.writerow({key: canonical(value) if isinstance(value, (list, dict)) else value
                            for key, value in row.items()})
        return text.getvalue().encode()

    def finalize(self, reply_ref=None):
        """Indexes, config, manifest, per-module errors, assets, the reply-reference sidecar, and ``cuteafd.json``
        last. Idempotent. ``reply_ref``: the pass's ``(manifest entry, sidecar path)``, or None."""
        journal, plan, adapter = self.journal, self.plan, self.adapter
        sealed = [u for u in journal.sealed
                  if not (getattr(adapter, "is_forward_only", None) and adapter.is_forward_only(u))]
        if not adapter.complete or sealed != plan.units:
            raise ValueError("only a complete pass over every unit becomes a package")
        committed = journal.committed()
        if {f: committed[f"{self.directory}/{f}"] for f in plan.files} != plan.sizes:
            raise ValueError("committed file lengths differ from the plan")
        if plan.undecided:
            raise ValueError(f"matrices without a code: {sorted(plan.undecided)[:4]}")
        self.fill_headers()
        sha, dead, efforts = self._unit_state()
        for name, effort in efforts.items():
            plan.records[name]["effort"] = effort
        tensors = plan.manifest_records()
        if set(sha) != set(tensors):
            raise ValueError("tensor digests must cover every record exactly once")
        source_config = adapter.source.snapshot / "config.json"
        if not source_config.is_file():
            source_config = adapter.source.snapshot / "params.json"
        config_bytes = source_config.read_bytes()
        shards = []
        for filename in plan.files:
            # Each shard's hash is progress: the run's stall watchdog holds the finish to it, not to the last seal.
            journal.progress(phase=FINISH, unit=self.directory, step=f"sha256 {filename}")
            row = dict(file=filename, bytes=plan.sizes[filename], data_offset=plan.data_offsets[filename],
                       sha256=_file_sha256(self.output / filename), group=plan.group[filename])
            shards.append(row)
        ordered = {name: sha[name] for name in sorted(sha)}
        weights = weights_sha256(ordered, tensors)
        meta = dict(names=plan.names, partial=None, snapshot=SNAPSHOT, a8_block_size=A8_BLOCK,
                    model=dict(model_type=plan.model_type, config_sha256=hashlib.sha256(config_bytes).hexdigest()),
                    shards=shards, tensor_sha256=ordered, weights_sha256=weights)
        documents = {MANIFEST: manifest_bytes(meta, tensors)}
        documents[INDEX] = (canonical(dict(metadata=dict(format="fitq", tile_order=TILE_ORDER,
                                                         total_size=plan.payload(), version=SNAPSHOT),
                                           weight_map=plan.weight_map())) + "\n").encode()
        documents["config.json"] = (canonical(config_document(adapter.document)) + "\n").encode()
        errors = self._error_csv()
        if errors is not None:
            documents[ERROR_CSV] = errors
        entry = None
        if reply_ref is not None:
            entry, sidecar = reply_ref
            documents[entry["file"]] = Path(sidecar).read_bytes()
        for asset in adapter.assets:
            if asset in documents or asset == ADDENDUM:
                raise ValueError(f"a source asset would replace package metadata: {asset}")
            documents[asset] = (adapter.source.snapshot / asset).read_bytes()
        if documents.keys() & set(plan.files):
            raise ValueError("a metadata file would replace a weight file")
        has_int8_emb = any(r["kind"] == "int8row" for r in plan.records.values())
        has_quant_vision = any(r["role"] == "vision" and r["kind"] in ("packed", "plain8")
                               for r in plan.records.values())
        extra_encoding = {}
        if has_int8_emb or has_quant_vision or "width_map" in self.provenance:
            has_any_vision = has_quant_vision or any(
                r["role"] == "vision" or _OUTER_VISION.search(name)
                for name, r in plan.records.items()
            )
            extra_encoding["embedding_encoding"] = "int8row" if has_int8_emb else "exact"
            extra_encoding["vision_encoding"] = (
                "weight_only_uncalibrated_H_I" if has_quant_vision
                else ("exact" if has_any_vision else "none")
            )
        provenance = dict(self.provenance, format=dict(container=2, snapshot=SNAPSHOT, rotation=ROTATION),
                          codes=sorted({r["code"] for r in plan.records.values() if "code" in r}),
                          dead_outputs=dict(sorted(dead.items())),
                          **extra_encoding)
        source = dict(repo=adapter.source.repo, revision=adapter.source.revision)
        last = addendum(source=source, weights=weights, provenance=provenance,
                        family=getattr(adapter, "name", None), reply_ref=entry)
        for filename, data in (*documents.items(), (ADDENDUM, last)):
            _write(self.output / filename, data)
        for directory in sorted({(self.output / name).parent for name in documents} - {self.output}):
            fsync_directory(directory)
        fsync_directory(self.output)
        return dict(status="complete", output=str(self.output), kind="fitq2", weight_files=len(plan.files),
                    weight_bytes=plan.total_bytes, payload_bytes=plan.payload(), weights_sha256=weights,
                    metadata_files=sorted([*documents, ADDENDUM]))


def _require_zero_rows(name, code, body, s_row, sign_in, out_signs, dead, n, k):
    """Dead outputs (DESIGN section 4): each must come back as exactly 0 in the original basis, through our own
    reconstruction (codes, FP32 chain, FP64 unrotation rounded once). Only their 128-row output blocks are decoded."""
    signs_in = reference.sign_bits(sign_in, k)
    signs_out = reference.sign_bits(out_signs, n)
    for block in sorted({row // ROTATION for row in dead}):
        lo, hi = block * ROTATION, (block + 1) * ROTATION
        if code == "plain8":
            q = body[lo:hi]              # the stored bytes u; the value is u - 128
        else:
            q = reference.v2_codes(np.ascontiguousarray(body[:, lo // 16:hi // 16]), code, ROTATION, k)
        rotated = reference.v2_rotated(q, code, s_row[lo:hi])
        original = reference.v2_unrotate(rotated, signs_in, ROTATION, signs_out[lo:hi], ROTATION)
        rows = [row - lo for row in dead if lo <= row < hi]
        if np.any(original[rows] != 0):
            bad = [lo + row for row in rows if np.any(original[row] != 0)]
            raise ValueError(f"{name}: dead output rows {bad[:8]} do not reconstruct to exactly 0; a FITQ 2.0 sign "
                             "bit cannot store a zero output sign, so the encoder must make them exact or refuse")


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as file:
        while block := file.read(64 << 20):
            h.update(block)
    return h.hexdigest()


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.partial")
    with temporary.open("wb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)
