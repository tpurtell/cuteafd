"""The package writer: every file planned before the first byte, appended in place.

Two package kinds, chosen by the recipe's core widths:

- MC (``core_widths`` non-empty): the ``original`` view plus one compact view
  per core width, discovered through ``cuteafd-mc.json``.
- plain (``core_widths = []``, D1 #515): routed experts in EXL3 at the expert
  width, every other tensor the source's own bytes (an FP8 core keeps its
  ``weight_scale_inv`` block scales; a routed expert's FP8 scales are dropped
  with its weight). One view: ``config.json`` names
  ``quantize_config.json:tensor_storage`` and the loader discovers the rest
  from the safetensors headers. No ``cuteafd-mc.json`` and no view files.

The plan follows ``file_layout`` (ask #132): routed experts at most one file
per layer, core at most one file per layer and stack, files of 2 to 5 GB
holding whole layers, and the stacks (shared native, shared experts, original
core, each compact core) never mixed.

A drafter's routed experts (an MTP layer's, ask #250) are the one exception to
"experts are shared": the compact views hold them packed at the expert width, or
at a mix's two widths like every other layer (one copy, in the first compact view's stack, which the other compact views
index too), and ``original`` keeps the source tensors byte for byte in its own
stack. A plain package has no compact view and keeps the drafter native.

Packed sizes follow from geometry and bits, so each file's safetensors header,
with every tensor's offset, is known up front. ``file_layout`` decides which
tensors share a file; inside a file the tensors lie in the order the causal
pass produces them.

Bytes go through ``Journal.file``: appended as modules and expert groups
finish, committed when the layer seals, truncated to the committed length on
recovery. Nothing is written twice and nothing is read back. The package is on
disk once.

The only SHA-256 here are the MC ``cuteafd-mc-v1`` format fields over names and
the small metadata files (``shared_inventory_sha256``, ``metadata_sha256``,
``fingerprint``), computed from the bytes in hand as they are written. No
weight byte is hashed with SHA-256: the format's per-layer weight digests
belong to the optional Engram alternate, which MCQ does not produce.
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
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import file_layout
import mc_package as package

from . import rotation as rotating
from .journal import atomic_json, canonical, fsync_directory, tensor_bytes
from .source import ITEM_BYTES

VIEW_BITS = {8: "k8-compact", 6: "k6-compact"}
DTYPE_CODES = {"int16": "I16", "float16": "F16", "int32": "I32", "float32": "F32", "bfloat16": "BF16",
               "float8_e4m3fn": "F8_E4M3"}
ERROR_CSV = "per-module-errors.csv"
MANIFEST = package.mc_manifest.MANIFEST
PLAIN_INDEX, PLAIN_CONFIG, PLAIN_QUANTIZE = "model.safetensors.index.json", "config.json", "quantize_config.json"
PLAIN_STORAGE = f"{PLAIN_QUANTIZE}:tensor_storage"
# The units of a package's FITQ Q codes, which the engine reads from the package (#802).
FITQ_CODES = "codes.json"
# The plan entry kind of a drafter's packed routed experts: every view but ``original`` indexes them.
COMPACT = "compact"


def packed_kind(module, bits):
    """The plan entry kind of one module's packed tensors at ``bits``."""
    if module.drafter:
        return COMPACT
    return "shared" if module.expert else VIEW_BITS[bits]


def packed_specs(codebook, module, bits, rotation=rotating.NARROW):
    """``suffix -> (dtype, shape)`` of one packed projection, in file order.

    The EXL3 tensors follow from geometry and bits. The marker and any extra
    tensors come from the codebook; the MC format (``mc_package``) defines each
    extra tensor's geometry, because the files are planned before the first
    encode. A codebook that also states it (``extra_specs``) must agree. A codebook
    that states its rotation (``states_rotation``: FITQ) stores sign records that
    carry the matrix's block widths from the pass's ``rotation`` policy:
    ``suh`` [in / R_in, R_in] and ``svh`` [out / R_out, R_out].
    """
    inputs, outputs = module.in_features, module.stored_out_features
    if not codebook.supports(bits) or inputs <= 0 or inputs % 128 or module.out_features <= 0:
        raise ValueError(f"codebook {codebook.name} cannot store {module.name} at K{bits}")
    # int16 per tile: 16 * bits, which a codebook with a non-integer width (FITQ t2p5: 40) states itself.
    width = codebook.tile_width(bits) if hasattr(codebook, "tile_width") else bits * 16
    if type(width) is not int or width != 16 * bits:
        raise ValueError(f"codebook {codebook.name} K{bits} tiles are not {16 * bits} int16 wide")
    specs = {"trellis": ("I16", [inputs // 16, outputs // 16, width])}
    if codebook.states_rotation:
        rotation_in, rotation_out = rotation.module(module)
        specs.update(suh=("F16", [inputs // rotation_in, rotation_in]),
                     svh=("F16", [outputs // rotation_out, rotation_out]))
    else:
        specs.update(suh=("F16", [inputs]), svh=("F16", [outputs]))
    marker = codebook.marker(bits)
    if marker is not None:
        specs[marker[0].removeprefix(".")] = ("I32", [])
    extra = [suffix.removeprefix(".") for suffix in getattr(codebook, "extra_suffixes", ())]
    if unknown := [suffix for suffix in extra if suffix not in package.EXTRA_TENSOR_SPECS]:
        raise ValueError(f"codebook {codebook.name} extra tensors {unknown} are not in the MC format")
    defined = {suffix: package.EXTRA_TENSOR_SPECS[suffix](inputs, outputs, bits) for suffix in extra}
    if hasattr(codebook, "extra_specs"):
        declared = {suffix.removeprefix("."): (dtype, list(shape))
                    for suffix, (dtype, shape) in codebook.extra_specs(inputs, outputs, bits).items()}
        if declared != defined:
            raise ValueError(f"codebook {codebook.name} extra tensor geometry differs from the MC format")
    if len(defined) != len(extra) or defined.keys() & specs.keys():
        raise ValueError(f"codebook {codebook.name} extra tensors repeat a packed tensor")
    specs.update(defined)
    return specs


def adapter_stored(adapter):
    """``name -> adapters.Stored | None``: how a native tensor is stored when not byte for byte."""
    return getattr(adapter, "stored", lambda name: None)


def adapter_extras(adapter):
    """``unit -> {name: tensor}``: package tensors the source does not hold, written first in their unit."""
    return getattr(adapter, "extras", lambda unit: {})


def _nbytes(dtype, shape):
    return math.prod(shape) * ITEM_BYTES[dtype]


@dataclass(frozen=True)
class Entry:
    """One tensor of the package: where it lives and which unit writes it."""
    kind: str             # "shared" (every view), COMPACT (every view but original) or the one view that indexes it
    name: str
    dtype: str
    shape: tuple
    nbytes: int
    unit: str
    file: str = ""
    offset: int = 0       # absolute file offset of the first byte

    @property
    def spec(self):
        return (self.dtype, list(self.shape))


class Plan:
    """Every output file, tensor and offset, from the adapter's geometry alone.

    An adapter without quantized core modules (the recipe's ``core_widths = []``)
    plans a plain package: ``views`` is empty and every tensor is shared.
    """

    def __init__(self, adapter, codebook, *, rotation=rotating.NARROW, min_bytes=file_layout.MIN_FILE_BYTES,
                 max_bytes=file_layout.MAX_FILE_BYTES, mix=None):
        """``mix`` (``allocate.Split``): the routed experts, a drafter's included, take the widths ``decide`` is told,
        one layer at a time. Until then every layer stands at its final size, so no later offset moves."""
        self.codebook, self.mix, self.undecided = codebook, mix, set() if mix is None else set(mix.layout())
        own = {} if mix is None else mix.layout()
        widths = tuple(dict.fromkeys(bits for unit in adapter.units() for module in adapter.modules(unit)
                                     if not module.expert for bits in module.bits))
        self.plain = not widths
        if rotation != rotating.NARROW and not codebook.states_rotation:
            raise ValueError(f"codebook {codebook.name} stores no rotation record: its layout implies 128 x 128")
        self.rotation = rotation
        if self.plain:
            self.views, self.upstream = (), None
        elif set(widths) - VIEW_BITS.keys():
            raise ValueError(f"core widths must be drawn from {sorted(VIEW_BITS)}: {widths}")
        else:
            self.views = ("original", *(VIEW_BITS[bits] for bits in sorted(widths, reverse=True)))
            self.upstream = VIEW_BITS[widths[0]]
        entries, self.modules, native = [], {}, []
        seen, drafted = set(), set()
        stored, extras = adapter_stored(adapter), adapter_extras(adapter)
        for unit in adapter.units():
            # Tensors the package holds that the source does not (a conversion's scale) come first.
            for name, tensor in extras(unit).items():
                if self.plain:
                    raise ValueError(f"a plain package keeps the source tensors byte for byte: {name} is an extra")
                if name in adapter.inventory or name in seen:
                    raise ValueError(f"an extra package tensor repeats a source tensor: {name}")
                seen.add(name)
                dtype = DTYPE_CODES[str(tensor.dtype).removeprefix("torch.")]
                entries.append(Entry("shared", name, dtype, tuple(tensor.shape), _nbytes(dtype, tensor.shape), unit))
                native.append(name)
            reads = adapter.read_plan(unit)
            for extent in (extent for read in reads if read is reads[0] or read.native or read.keep_original
                           for extent in read.extents):
                if extent.name in seen:
                    continue      # read again for its arithmetic; written once, by its first unit
                seen.add(extent.name)
                role = adapter.role(extent.name)
                if role == "expert":
                    raise ValueError(f"routed expert in a core read unit: {extent.name}")
                if role == "core" and self.plain:
                    raise ValueError(f"a plain package keeps every core tensor native: {extent.name} is core")
                if role == "drafter":
                    if self.plain:
                        raise ValueError(f"a plain package keeps the drafter native: {extent.name} is drafter")
                    drafted.add(unit)
                kept = stored(extent.name)
                if kept is not None and role != "native":
                    raise ValueError(f"only a native tensor is stored converted: {extent.name}")
                if kept is not None and self.plain:
                    raise ValueError(f"a plain package keeps the source tensors byte for byte: {extent.name} "
                                     "is stored converted")
                dtype, shape = (extent.dtype, tuple(extent.shape)) if kept is None else (kept.dtype, tuple(kept.shape))
                original = role in ("core", "drafter")
                entries.append(Entry("original" if original else "shared", extent.name, dtype, shape,
                                     _nbytes(dtype, shape), unit))
                if not original:
                    native.append(extent.name)
            for module in adapter.modules(unit):
                if module.name in self.modules or (not module.expert and module.source not in seen):
                    raise ValueError(f"module is planned twice or its source is never read: {module.name}")
                if self.plain and not module.expert:
                    raise ValueError(f"a plain package quantizes routed experts only: {module.name}")
                if module.name in own:
                    if not module.expert:
                        raise ValueError(f"only a routed expert takes a width of its own: {module.name}")
                    module = replace(module, bits=(own.pop(module.name),))
                if module.drafter and unit not in drafted:
                    raise ValueError(f"a drafter expert's unit keeps no drafter source in original: {module.name}")
                self.modules[module.name] = module
                for bits in module.bits:
                    kind = packed_kind(module, bits)
                    for suffix, (dtype, shape) in packed_specs(codebook, module, bits, rotation).items():
                        entries.append(Entry(kind, f"{module.name}.{suffix}", dtype, tuple(shape),
                                             _nbytes(dtype, shape), unit))
        if own:
            raise ValueError(f"a mix of modules outside the plan: {sorted(own)[:4]}")
        # A drafter's source tensors are kept whole in original: every one of them, once any drafter
        # expert is planned or the pass is the whole checkpoint.
        drafter = {name for name in adapter.inventory if adapter.role(name) == "drafter"}
        if drafter and (adapter.complete or any(module.drafter for module in self.modules.values())):
            if self.plain:
                raise ValueError(f"a plain package keeps the drafter native: {sorted(drafter)[0]} is drafter")
            missing = drafter - {entry.name for entry in entries if entry.kind == "original"}
            if missing:
                raise ValueError(f"the drafter's source tensors are not all kept in original: {sorted(missing)[:4]}")
        # Every native tensor the package shares across views: source tensors and extras.
        self.native = frozenset(native)
        stacks = {}
        for entry in entries:
            stack = self._stack(entry)
            if entry.name in stacks.setdefault(stack, {}):
                raise ValueError(f"tensor is planned twice in one stack: {entry.name}")
            stacks[stack][entry.name] = entry.nbytes
        files = file_layout.plan_files(stacks, min_bytes=min_bytes, max_bytes=max_bytes)
        home = {(stack, name): filename for filename, (stack, names) in files.items() for name in names}
        self.stacks = {filename: stack for filename, (stack, _) in files.items()}
        file_layout.require_layout({filename: names for filename, (_, names) in files.items()},
                                   {(filename, name): stack for (stack, name), filename in home.items()},
                                   what="planned MC package")
        # Inside a file the tensors lie in the order the causal pass writes them.
        members = {filename: [] for filename in files}
        for entry in entries:
            members[home[self._stack(entry), entry.name]].append(entry)
        self.sizes, self.entries, self.unit_lengths, self._rooms = {}, {}, {}, {}
        for filename, rows in members.items():
            header, cursor = {"__metadata__": {"format": "pt"}}, 0
            for entry in rows:
                header[entry.name] = dict(dtype=entry.dtype, shape=list(entry.shape),
                                          data_offsets=[cursor, cursor + entry.nbytes])
                cursor += entry.nbytes
            base = 8 + self._room(header, cursor, [entry.name for entry in rows if self._open(entry)])
            self._rooms[filename] = base - 8
            for entry in rows:
                start = base + header[entry.name]["data_offsets"][0]
                placed = Entry(entry.kind, entry.name, entry.dtype, entry.shape, entry.nbytes, entry.unit,
                               filename, start)
                self.entries[entry.kind, entry.name] = placed
                self.unit_lengths.setdefault(entry.unit, {})[filename] = start + entry.nbytes
            self.sizes[filename] = base + cursor
        self.files = sorted(files)
        self.units = adapter.units()
        self.open_files = frozenset(self.entries[key].file for key in self._keys(self.undecided))

    def _keys(self, modules):
        """The plan entry keys of ``modules``' packed tensors at their present widths."""
        return [(packed_kind(self.modules[name], self.modules[name].bits[0]), f"{name}.{suffix}") for name in modules
                for suffix in packed_specs(self.codebook, self.modules[name], self.modules[name].bits[0], self.rotation)]

    def _open(self, entry):
        """Whether ``entry`` is a packed tensor of a module without its width yet (a drafter's source in ``original``
        is not, though its module may be)."""
        return entry.kind in ("shared", COMPACT) and entry.name.rpartition(".")[0] in self.undecided

    def _room(self, header, payload, mixed):
        """The header's length: its own, or in a file with open widths (``mixed`` tensors) the most any choice can
        need."""
        size = len(json.dumps(header, separators=(",", ":")))
        if mixed:
            # A choice moves offsets, whose digits grow up to the payload's, and swaps one width's shape for the other's.
            for name in mixed:
                module, suffix = self.modules[name.rpartition(".")[0]], name.rpartition(".")[2]
                longest = max(len(json.dumps(packed_specs(self.codebook, module, bits, self.rotation)[suffix][1],
                                             separators=(",", ":"))) for bits in (self.mix.lower, self.mix.upper))
                row = header[name]
                size += (longest - len(json.dumps(row["shape"], separators=(",", ":")))
                         + sum(len(str(payload)) - len(str(offset)) for offset in row["data_offsets"]))
        return size + -size % 8

    def header(self, filename):
        """The safetensors header of one file, once every width in it is decided."""
        rows = sorted((entry for entry in self.entries.values() if entry.file == filename),
                      key=lambda entry: entry.offset)
        if any(map(self._open, rows)):
            raise ValueError(f"{filename} still has matrices without a width")
        base, header = 8 + self._rooms[filename], {"__metadata__": {"format": "pt"}}
        for entry in rows:
            header[entry.name] = dict(dtype=entry.dtype, shape=list(entry.shape),
                                      data_offsets=[entry.offset - base, entry.offset - base + entry.nbytes])
        text = json.dumps(header, separators=(",", ":")).encode()
        if len(text) > self._rooms[filename]:
            raise ValueError(f"{filename} needs a longer header than was reserved")
        return struct.pack("<Q", self._rooms[filename]) + text.ljust(self._rooms[filename])

    def decide(self, widths):
        """The final widths of one layer's routed experts (``allocate.Split.choose``), laid where they stood."""
        if not widths.keys() <= self.undecided:
            raise ValueError(f"widths of their own for decided or unknown modules: {sorted(widths)[:4]}")
        names = [name for name in self.modules if name in widths]
        old = [self.entries[key] for key in self._keys(names)]
        cursor, span = old[0].offset, sum(entry.nbytes for entry in old)
        if len({entry.file for entry in old}) != 1 or old[-1].offset + old[-1].nbytes != cursor + span:
            raise ValueError("a layer's routed experts do not lie together in one file")
        placed = []
        for name in names:
            self.modules[name] = module = replace(self.modules[name], bits=(widths[name],))
            for suffix, (dtype, shape) in packed_specs(self.codebook, module, widths[name], self.rotation).items():
                entry = replace(old[0], name=f"{name}.{suffix}", dtype=dtype, shape=tuple(shape),
                                nbytes=_nbytes(dtype, shape), offset=cursor)
                placed.append(entry)
                cursor += entry.nbytes
        if cursor != old[0].offset + span or {entry.name for entry in placed} != {entry.name for entry in old}:
            raise ValueError("the chosen widths change the size of their layer")
        self.entries.update({(entry.kind, entry.name): entry for entry in placed})
        self.undecided -= widths.keys()

    def _stack(self, entry):
        """A drafter's packed experts lie in the first compact view's stack: the stack the layout
        checker assigns a tensor that every view but ``original`` maps to one file."""
        view = self.views[1] if entry.kind == COMPACT else entry.kind
        return file_layout.tensor_stack(entry.name, shared=entry.kind == "shared", view=view)

    @staticmethod
    def kinds(view):
        """The entry kinds one view indexes."""
        return ("shared", view) if view in (None, "original") else ("shared", COMPACT, view)

    def weight_map(self, view=None):
        """The view's index; a plain package's single index is ``weight_map()``."""
        return {name: entry.file for (kind, name), entry in self.entries.items() if kind in self.kinds(view)}

    def core_tensors(self, view):
        """The view's own tensors: everything it indexes that not every view shares."""
        return sorted(name for kind, name in self.entries if kind != "shared" and kind in self.kinds(view))

    def payload(self, view=None):
        return sum(entry.nbytes for (kind, _), entry in self.entries.items() if kind in self.kinds(view))

    @property
    def total_bytes(self):
        return sum(self.sizes.values())


def codebook_fields(codebook, bits):
    """How a module's tensor-storage entry names its codebook."""
    marker = codebook.marker(bits)
    if codebook.name in package.CODEBOOK_MULTIPLIERS and marker is not None:
        return {f"{codebook.name}_multiplier": marker[1]}
    return {"codebook": codebook.code(bits)}


def required_features(codebook):
    """A codebook the base decode does not cover changes how weights are read: engines must opt in. Every
    codebook of the MC-FITQ layout (``.fitq`` marker) is read by the one FITQ feature."""
    if codebook.name in package.CODEBOOK_MULTIPLIERS:
        return []
    return ["exl3-codebook-fitq" if codebook.marker_suffix == "fitq" else f"exl3-codebook-{codebook.name}"]


def fitq_codes(codebook, modules):
    """``{"codes.json": bytes}`` for a package that stores a FITQ Q code, else ``{}``. The marker names a Q code but
    not its step: ``unit`` is the encoding codebook's own value, which the loader writes in front of the routed row
    scales and refuses to guess (#802). Lists every Q code of the codebook's table, and refuses a table without both
    widths of a stored value function: the K2 and K3 decoder tiers load as a pair even when one stores nothing."""
    table = getattr(codebook, "codes", None)
    if codebook.marker_suffix != "fitq" or not isinstance(table, dict):
        return {}
    q_codes = {bits: code for bits, code in table.items() if getattr(code, "value", None) in ("q2", "q3")}
    used = {q_codes[bits].value for module in modules for bits in module.bits if bits in q_codes}
    if not used:
        return {}
    for value in sorted(used):
        widths = {code.bits for code in q_codes.values() if code.value == value}
        if not {2, 3} <= widths:
            raise ValueError(f"the codebook has fitq_{value} codes only at K{sorted(widths)}: the decoder loads the "
                             "K2 and K3 tiers as a pair, so codes.json needs both units")
    rows = [dict(name=code.name, code_id=code.code_id, value=code.value, K=code.bits, delta=code.delta,
                 centre=code.centre, unit=code.unit)
            for code in sorted(q_codes.values(), key=lambda code: code.code_id)]
    return {FITQ_CODES: (json.dumps(dict(codes=rows), indent=1) + "\n").encode()}


def view_widths(plan, view, bits):
    """``{name: (module, width)}`` of one MC view's ``tensor_storage``: the decoder's routed experts at their own width
    in every view; in a compact view (``bits``) also the core at the view's width and a drafter's modules at their own,
    which ``original`` keeps native."""
    modules = plan.modules.values()
    widths = {m.name: (m, m.bits[0]) for m in modules if m.expert and not m.drafter}
    if view != "original":
        widths.update({m.name: (m, bits) for m in modules if not m.expert})
        widths.update({m.name: (m, m.bits[0]) for m in modules if m.drafter})
    return widths


def storage_entry(codebook, module, bits, rotation=rotating.NARROW):
    """One module's ``tensor_storage`` record: what the loader reads for it. A codebook that states its rotation
    records the matrix's ``rotation`` = ``{"input": R_in, "output": R_out}``, which its sign records' shapes repeat."""
    tensors = {f"{module.name}.{suffix}": dict(torch_dtype=package.DTYPES[dtype], shape=shape)
               for suffix, (dtype, shape) in packed_specs(codebook, module, bits, rotation).items()}
    geometry = dict(bits=bits, in_features=module.in_features, out_features=module.out_features,
                    stored_out_features=module.stored_out_features)
    stated = {"rotation": rotating.record(rotation.module(module))} if codebook.states_rotation else {}
    return package.tensor_storage_entry(geometry, tensors, side=1,
                                        **{"mcg_multiplier": None, **codebook_fields(codebook, bits), **stated})


def format_fields(codebook):
    """``{"fitq_format": 2}`` for a codebook that states its rotation, else ``{}``: part of every declaration."""
    return {"fitq_format": package.FITQ_FORMAT} if codebook.states_rotation else {}


def plain_metadata(document, codebook, *, bits, tensor_storage, retained, provenance, module_include, weight_map,
                   total_size, view_config=lambda config: config):
    """The bytes of a plain package's index, ``config.json`` and ``quantize_config.json``.

    ``document`` is the source ``config.json``. Its ``quantization_config`` (an
    FP8 source's block contract) becomes ``native_quantization_config`` in both
    declarations: it describes the native core the package keeps. The rest of
    the declaration is the one GPTQModel writes for an MC view without a core
    width.
    """
    name = codebook.name
    declaration = dict(quant_method="exl3", format="exl3", codebook=name, per_module_metadata=PLAIN_STORAGE,
                       **format_fields(codebook))
    multiplier = package.CODEBOOK_MULTIPLIERS.get(name)
    if multiplier is not None:
        declaration["codebook_multiplier"] = multiplier
    config = deepcopy(document)
    native = config.pop("quantization_config", None)
    config["quantization_config"] = declaration
    metadata = package.quantize_config_for_view(declaration, tensor_storage=tensor_storage,
                                                retained_native_tensors=retained, provenance=provenance)
    metadata, config = package.gptqmodel_mc_view(config, metadata, bits=bits, module_include=module_include,
                                                 codebook=name)
    if native is not None:
        config["quantization_config"]["native_quantization_config"] = deepcopy(native)
    config = view_config(config)
    metadata.update(config["quantization_config"])
    documents = {PLAIN_INDEX: dict(metadata=dict(total_size=total_size), weight_map=weight_map),
                 PLAIN_CONFIG: config, PLAIN_QUANTIZE: metadata}
    return {filename: (canonical(document) + "\n").encode() for filename, document in documents.items()}


def decide_stored(plan, metrics, units):
    """The widths of sealed ``units`` from their metric rows."""
    from .calibrate import mixed_layer
    for unit in units:
        layer = mixed_layer(plan.mix, unit)
        if layer is None:
            continue
        bits = {row["module"]: row["bits"] for row in json.loads((Path(metrics) / f"{unit}.json").read_text())
                if row["module"] in plan.undecided}
        plan.decide(plan.mix.check(layer, bits))


class Writer:
    """The causal pass's sink, and the package's metadata once every unit has sealed."""

    def __init__(self, journal, plan, adapter, codebook, *, directory, provenance):
        """One package of the pass, in ``directory`` under the journal's output."""
        directory = Path(directory)
        if directory.is_absolute() or len(directory.parts) != 1 or directory.name in ("", ".", ".."):
            raise ValueError(f"a package directory is one plain name: {directory}")
        self.directory = directory.name
        mine = [self._file(filename) for filename in plan.files]
        if [name for name in journal.planned if name.startswith(self.directory + "/")] != mine:
            raise ValueError("the journal was opened with a different file plan")
        source = adapter.source
        if not source.repo or not source.revision:
            raise ValueError("a package needs its pinned source repository and revision")
        self.journal, self.plan, self.adapter, self.codebook = journal, plan, adapter, codebook
        self.output = journal.output / self.directory
        self.output.mkdir(parents=True, exist_ok=True)
        self.provenance = json.loads(canonical(provenance))
        self._stored, self._extras, self._extras_done = adapter_stored(adapter), adapter_extras(adapter), set()
        self.metrics_dir = journal.root / "metrics" / self.directory
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        self._rows = {}
        if plan.mix is not None:               # a resumed run: the widths of the units it has sealed
            decide_stored(plan, self.metrics_dir, journal.sealed)
        # Built now, from the plan alone: an unsupported codebook or feature stops before layer 0.
        self._metadata = {**self._build_metadata(), **fitq_codes(codebook, plan.modules.values())}

    def _file(self, filename):
        """The journal's name of one of this package's files."""
        return f"{self.directory}/{filename}"

    # Sink.
    def _append(self, unit, entry, data):
        if entry.unit != unit:
            raise ValueError(f"{entry.name} belongs to {entry.unit}, not {unit}")
        file = self.journal.file(self._file(entry.file))
        if file.length == 0:
            if entry.file in self.plan.open_files:
                file.reserve(entry.offset)
            else:
                file.append(self.plan.header(entry.file))
        view = memoryview(data).cast("B")
        if file.length != entry.offset or view.nbytes != entry.nbytes:
            raise ValueError(f"{entry.name} arrived out of the planned order or size "
                             f"({file.length}+{view.nbytes} against {entry.offset}+{entry.nbytes})")
        file.append(view)

    def original(self, unit, lease):
        """The native tensors of one lease (the unit's core lease or a native one), in plan order;
        the unit's extra tensors before its first lease."""
        if unit not in self._extras_done:
            self._extras_done.add(unit)
            for name, tensor in self._extras(unit).items():
                self._append(unit, self.plan.entries["shared", name], tensor_bytes(tensor))
        for extent in lease.unit.extents:
            role = self.adapter.role(extent.name)
            entry = self.plan.entries["original" if role in ("core", "drafter") else "shared", extent.name]
            if entry.unit != unit:
                continue
            kept = self._stored(extent.name)
            if kept is None:
                self._append(unit, entry, lease.raw(extent.name))
                continue
            converted = kept.convert(lease.tensors[extent.name])
            if (DTYPE_CODES.get(str(converted.dtype).removeprefix("torch.")) != kept.dtype
                    or tuple(converted.shape) != tuple(kept.shape)):
                raise ValueError(f"{extent.name} converted to {converted.dtype}{list(converted.shape)}, "
                                 f"planned {kept.dtype}{list(kept.shape)}")
            self._append(unit, entry, tensor_bytes(converted))

    def _packed(self, unit, kind, name, bits, tensors):
        specs = packed_specs(self.codebook, self.plan.modules[name], bits, self.plan.rotation)
        if tensors.keys() != specs.keys():
            raise ValueError(f"{name} K{bits} packed tensors {sorted(tensors)} differ from the plan {sorted(specs)}")
        for suffix, (dtype, shape) in specs.items():
            tensor = tensors[suffix]
            actual = DTYPE_CODES.get(str(tensor.dtype).removeprefix("torch."))
            if actual != dtype or list(tensor.shape) != shape:
                raise ValueError(f"{name}.{suffix} is {actual}{list(tensor.shape)}, planned {dtype}{shape}")
            self._append(unit, self.plan.entries[kind, f"{name}.{suffix}"], tensor_bytes(tensor))

    def core(self, unit, name, packed, metrics):
        if tuple(packed) != self.plan.modules[name].bits:
            raise ValueError(f"{name} was encoded at {tuple(packed)}, planned {self.plan.modules[name].bits}")
        for bits, tensors in packed.items():
            self._packed(unit, VIEW_BITS[bits], name, bits, tensors)
        self._rows.setdefault(unit, []).extend(metrics[bits] for bits in packed)

    def experts(self, unit, group, packed, metrics):
        for name, tensors in packed.items():
            module = self.plan.modules[name]
            if not module.expert:
                raise ValueError(f"{name} is not a routed expert")
            self._packed(unit, packed_kind(module, module.bits[0]), name, module.bits[0], tensors)
        # An adapter that picks its recovery candidates under its own contract names it; the
        # pass's default label is the ungrouped ``calibrate.candidate_routes``.
        contract = getattr(self.adapter, "candidate_gamma_contract", None)
        if contract is not None:
            metrics = [dict(row, candidate_gamma_contract=contract) for row in metrics]
        self._rows.setdefault(unit, []).extend(metrics)

    def seal(self, unit):
        """The pass's ``seal`` hook: every planned byte of the unit is in place, its metrics durable."""
        for filename, length in self.plan.unit_lengths.get(unit, {}).items():
            if self.journal.file(self._file(filename)).length != length:
                raise ValueError(f"{unit} left {self._file(filename)} at "
                                 f"{self.journal.file(self._file(filename)).length} bytes, planned {length}")
        atomic_json(self.metrics_dir / f"{unit}.json", self._rows.pop(unit, []))

    # Metadata.
    def _storage(self, module, bits):
        return storage_entry(self.codebook, module, bits, self.plan.rotation)

    def _build_plain_metadata(self):
        """The plain package's index, config and storage map: no manifest, no views."""
        plan, modules = self.plan, list(self.plan.modules.values())
        widths = sorted({module.bits[0] for module in modules})
        if len(widths) > 1 and plan.mix is None:
            raise ValueError(f"routed experts must share one width: {widths}")
        if self.adapter.complete and not modules:
            raise ValueError("a plain package quantizes routed experts, and none are planned")
        retained = {entry.name: dict(dtype=entry.dtype, shape=list(entry.shape))
                    for entry in plan.entries.values() if entry.name in plan.native}
        return plain_metadata(
            self.adapter.document, self.codebook, bits=widths[0] if widths else None,
            tensor_storage={module.name: self._storage(module, module.bits[0]) for module in modules},
            retained=retained, provenance=self.provenance, module_include=self.adapter.expert_patterns(),
            weight_map=plan.weight_map(), total_size=plan.payload(),
            view_config=lambda config: self.adapter.view_config("plain", config, PLAIN_INDEX))

    def _build_metadata(self):
        """The bytes of every per-view metadata file and of the discovery manifest."""
        if self.plan.plain:
            return self._build_plain_metadata()
        plan, name = self.plan, self.codebook.name
        modules = list(plan.modules.values())
        core = [module for module in modules if not module.expert]
        drafter = sorted((m for m in modules if m.drafter), key=lambda m: m.name)
        native = {entry.name: dict(dtype=entry.dtype, shape=list(entry.shape))
                  for (kind, _), entry in plan.entries.items()
                  if kind == "shared" and entry.name in plan.native}
        # The drafter's source tensors, kept byte for byte in original beside the native core.
        sources = {module.source for module in core}
        drafter_sources = {name: dict(dtype=entry.dtype, shape=list(entry.shape))
                           for (kind, name), entry in plan.entries.items()
                           if kind == "original" and name not in sources}
        multiplier = package.CODEBOOK_MULTIPLIERS.get(name)
        expert_bits = sorted({m.bits[0] for m in modules if m.expert})
        if len(expert_bits) > 1 and plan.mix is None:
            raise ValueError(f"routed experts must share one width: {expert_bits}")
        files, variants, shared = {}, [], None
        for view in plan.views:
            index, config_name, quantize, bits = package.mc_manifest.FILES[view]
            declaration = dict(quant_method="exl3", format="exl3", codebook=name,
                               per_module_metadata=f"{quantize}:tensor_storage", **format_fields(self.codebook))
            if multiplier is not None:
                declaration["codebook_multiplier"] = multiplier
            config = deepcopy(self.adapter.document)
            config["quantization_config"] = declaration
            storage = {key: self._storage(module, width)
                       for key, (module, width) in view_widths(plan, view, bits).items()}
            retained = dict(native)
            patterns = list(self.adapter.expert_patterns())
            if view == "original":
                for module in core:
                    retained[module.source] = dict(dtype=self.adapter.original_core_dtype,
                                                   shape=[module.out_features, module.in_features])
                retained.update(drafter_sources)
            else:
                patterns.extend("^" + re.escape(m.name) + "$" for m in sorted(core, key=lambda m: m.name))
                patterns.extend("^" + re.escape(m.name) + "$" for m in drafter)
            metadata = package.quantize_config_for_view(
                declaration, tensor_storage=storage, retained_native_tensors=retained, provenance=self.provenance,
                core_view=view, upstream_activations=plan.upstream)
            metadata, config = package.gptqmodel_mc_view(
                config, metadata, bits=expert_bits[0] if expert_bits else bits,
                core_bits=None if view == "original" else bits, module_include=patterns, codebook=name)
            config = self.adapter.view_config(view, config, index)
            metadata.update(config["quantization_config"])
            weights = plan.weight_map(view)
            documents = {index: dict(metadata=dict(total_size=plan.payload(view)), weight_map=weights),
                         config_name: config, quantize: metadata}
            hashes = {}
            for filename, document in documents.items():
                files[filename] = (canonical(document) + "\n").encode()
                hashes[filename] = hashlib.sha256(files[filename]).hexdigest()
            tensors = plan.core_tensors(view)
            digest = package.mc_manifest.shared_inventory_digest(weights, tensors)
            if shared not in (None, digest):
                raise ValueError("MC views disagree on the shared inventory")
            shared = digest
            variants.append(dict(name=view, index=index, config=config_name, quantize=quantize, core_bits=bits,
                                 core_tensors=tensors, metadata_sha256=hashes,
                                 fingerprint=package.mc_manifest.view_fingerprint(view, digest, hashes)))
        manifest = dict(schema=package.mc_manifest.SCHEMA,
                        source=dict(repo=self.adapter.source.repo, revision=self.adapter.source.revision),
                        original_core_dtype=self.adapter.original_core_dtype, shared_inventory_sha256=shared,
                        variants=sorted(variants, key=lambda variant: variant["name"]))
        features = required_features(self.codebook)
        if features:
            manifest["required_features"] = features
        if multiplier is not None:
            manifest["exl3_codebook"] = dict(name=name, multiplier=multiplier)
        if self.adapter.complete:
            package.mc_manifest.validate(manifest)
        files[MANIFEST] = (canonical(manifest) + "\n").encode()
        return files

    def _error_csv(self):
        rows = []
        for unit in self.plan.units:
            rows.extend(json.loads((self.metrics_dir / f"{unit}.json").read_text()))
        expected = {(module.name, bits) for module in self.plan.modules.values() for bits in module.bits}
        if len(rows) != len(expected) or {(row["module"], row["bits"]) for row in rows} != expected:
            raise ValueError("error metrics must cover every committed encode exactly once")
        extra = sorted(set().union(*(row.keys() for row in rows)) - {"module", "bits"})
        text = io.StringIO(newline="")
        table = csv.DictWriter(text, ("module", "bits", *extra))
        table.writeheader()
        for row in rows:
            table.writerow({key: canonical(value) if isinstance(value, (list, dict)) else value
                            for key, value in row.items()})
        return text.getvalue().encode()

    def fill_headers(self):
        """The headers that waited for the last width, once every unit is sealed. Idempotent."""
        for filename in sorted(self.plan.open_files):
            self.journal.file(self._file(filename)).fill(self.plan.header(filename))

    def finalize(self, reply_ref=None):
        """Write indexes, configs, per-module errors, assets and the discovery file last: the MC
        manifest, or a plain package's ``config.json``. Idempotent. ``reply_ref`` is the pass's
        reply-reference ``(manifest entry, sidecar path)``, or None."""
        journal, plan = self.journal, self.plan
        if not self.adapter.complete or journal.sealed != plan.units:
            raise ValueError("only a complete pass over every unit becomes a package")
        committed = journal.committed()
        if {filename: committed[self._file(filename)] for filename in plan.files} != plan.sizes:
            raise ValueError("committed file lengths differ from the plan")
        if plan.mix is not None:
            self.fill_headers()
            self._metadata = {**self._build_metadata(), **fitq_codes(self.codebook, plan.modules.values())}
        documents = dict(self._metadata)
        last = PLAIN_CONFIG if plan.plain else MANIFEST
        discovery = documents.pop(last)
        documents[ERROR_CSV] = self._error_csv()
        if reply_ref is not None:
            if plan.plain:
                raise ValueError("a plain package has no cuteafd-mc.json to carry a reply_ref sidecar")
            # Outside every index (RFC #573 R2 section 4).
            entry, sidecar = reply_ref
            documents[entry["file"]] = Path(sidecar).read_bytes()
            manifest = dict(json.loads(discovery), reply_ref=entry)
            package.mc_manifest.validate(manifest)
            discovery = (canonical(manifest) + "\n").encode()
        for asset in self.adapter.assets:
            if asset in documents or asset == last:
                raise ValueError(f"a source asset would replace package metadata: {asset}")
            documents[asset] = (self.adapter.source.snapshot / asset).read_bytes()
        if documents.keys() & set(plan.files):
            raise ValueError("a metadata file would replace a weight file")
        for filename, data in (*documents.items(), (last, discovery)):
            self._write(filename, data)
        for directory in sorted({(self.output / name).parent for name in documents} - {self.output}):
            fsync_directory(directory)
        fsync_directory(self.output)
        if plan.plain:
            return dict(status="complete", output=str(self.output), kind="plain", weight_files=len(plan.files),
                        weight_bytes=plan.total_bytes, payload_bytes=plan.payload(),
                        metadata_files=sorted([*documents, last]))
        return dict(status="complete", output=str(self.output), views=list(plan.views),
                    weight_files=len(plan.files), weight_bytes=plan.total_bytes,
                    view_payload_bytes={view: plan.payload(view) for view in plan.views},
                    metadata_files=sorted([*documents, MANIFEST]))

    def _write(self, filename, data):
        path = self.output / filename
        if path.parent != self.output:          # an asset in a source subdirectory (tokenizer-compat/...)
            path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.partial")
        with temporary.open("wb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
