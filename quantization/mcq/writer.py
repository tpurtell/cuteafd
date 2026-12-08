"""The MC package writer: every file planned before the first byte, appended in place.

The plan follows ``file_layout`` (ask #132): routed experts at most one file
per layer, core at most one file per layer and stack, files of 2 to 5 GB
holding whole layers, and the stacks (shared native, shared experts, original
core, each compact core) never mixed. Packed sizes follow from geometry and
bits, so each file's safetensors header, with every tensor's offset, is known
up front. ``file_layout`` decides which tensors share a file; inside a file
the tensors lie in the order the causal pass produces them.

Bytes go through ``Journal.file``: appended as modules and expert groups
finish, committed when the layer seals, truncated to the committed length on
recovery. Nothing is written twice and nothing is read back. The package is on
disk once.

The only SHA-256 here are the ``cuteafd-mc-v1`` format fields over names and
the small metadata files (``shared_inventory_sha256``, ``metadata_sha256``,
``fingerprint``), computed from the bytes in hand as they are written. No
weight byte is hashed with SHA-256: the format's per-layer weight digests
belong to the optional Engram alternate, which MCQ does not produce.
"""
from __future__ import annotations

from copy import deepcopy
import csv
from dataclasses import dataclass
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

from .journal import atomic_json, canonical, fsync_directory, tensor_bytes
from .source import ITEM_BYTES

VIEW_BITS = {8: "k8-compact", 6: "k6-compact"}
DTYPE_CODES = {"int16": "I16", "float16": "F16", "int32": "I32", "float32": "F32", "bfloat16": "BF16"}
ERROR_CSV = "per-module-errors.csv"
MANIFEST = package.mc_manifest.MANIFEST


def packed_specs(codebook, module, bits):
    """``suffix -> (dtype, shape)`` of one packed projection, in file order.

    The EXL3 tensors follow from geometry and bits. The marker and any extra
    tensors come from the codebook; the MC format (``mc_package``) defines each
    extra tensor's geometry, because the files are planned before the first
    encode. A codebook that also states it (``extra_specs``) must agree.
    """
    inputs, outputs = module.in_features, module.stored_out_features
    if not codebook.supports(bits) or inputs <= 0 or inputs % 128 or module.out_features <= 0:
        raise ValueError(f"codebook {codebook.name} cannot store {module.name} at K{bits}")
    specs = {"trellis": ("I16", [inputs // 16, outputs // 16, bits * 16]),
             "suh": ("F16", [inputs]), "svh": ("F16", [outputs])}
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


def _nbytes(dtype, shape):
    return math.prod(shape) * ITEM_BYTES[dtype]


@dataclass(frozen=True)
class Entry:
    """One tensor of the package: where it lives and which unit writes it."""
    kind: str             # "shared" (every view) or the one view that indexes it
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
    """Every output file, tensor and offset, from the adapter's geometry alone."""

    def __init__(self, adapter, codebook, *, min_bytes=file_layout.MIN_FILE_BYTES,
                 max_bytes=file_layout.MAX_FILE_BYTES):
        widths = tuple(dict.fromkeys(bits for unit in adapter.units() for module in adapter.modules(unit)
                                     if not module.expert for bits in module.bits))
        if not widths or set(widths) - VIEW_BITS.keys():
            raise ValueError(f"core widths must be drawn from {sorted(VIEW_BITS)}: {widths}")
        self.views = ("original", *(VIEW_BITS[bits] for bits in sorted(widths, reverse=True)))
        self.upstream = VIEW_BITS[widths[0]]
        entries, self.modules = [], {}
        seen = set()
        for unit in adapter.units():
            for extent in adapter.read_plan(unit)[0].extents:
                if extent.name in seen:
                    continue      # read again for its arithmetic; written once, by its first unit
                seen.add(extent.name)
                role = adapter.role(extent.name)
                if role == "expert":
                    raise ValueError(f"routed expert in a core read unit: {extent.name}")
                entries.append(Entry("original" if role == "core" else "shared", extent.name, extent.dtype,
                                     tuple(extent.shape), extent.nbytes, unit))
            for module in adapter.modules(unit):
                if module.name in self.modules or (not module.expert and module.source not in seen):
                    raise ValueError(f"module is planned twice or its source is never read: {module.name}")
                self.modules[module.name] = module
                for bits in module.bits:
                    kind = "shared" if module.expert else VIEW_BITS[bits]
                    for suffix, (dtype, shape) in packed_specs(codebook, module, bits).items():
                        entries.append(Entry(kind, f"{module.name}.{suffix}", dtype, tuple(shape),
                                             _nbytes(dtype, shape), unit))
        stacks = {}
        for entry in entries:
            stack = file_layout.tensor_stack(entry.name, shared=entry.kind == "shared", view=entry.kind)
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
            stack = file_layout.tensor_stack(entry.name, shared=entry.kind == "shared", view=entry.kind)
            members[home[stack, entry.name]].append(entry)
        self.headers, self.sizes, self.entries, self.unit_lengths = {}, {}, {}, {}
        for filename, rows in members.items():
            header, cursor = {"__metadata__": {"format": "pt"}}, 0
            for entry in rows:
                header[entry.name] = dict(dtype=entry.dtype, shape=list(entry.shape),
                                          data_offsets=[cursor, cursor + entry.nbytes])
                cursor += entry.nbytes
            text = json.dumps(header, separators=(",", ":")).encode()
            text += b" " * (-len(text) % 8)
            self.headers[filename] = struct.pack("<Q", len(text)) + text
            base = len(self.headers[filename])
            for entry in rows:
                start = base + header[entry.name]["data_offsets"][0]
                placed = Entry(entry.kind, entry.name, entry.dtype, entry.shape, entry.nbytes, entry.unit,
                               filename, start)
                self.entries[entry.kind, entry.name] = placed
                self.unit_lengths.setdefault(entry.unit, {})[filename] = start + entry.nbytes
            self.sizes[filename] = base + cursor
        self.files = sorted(files)
        self.units = adapter.units()

    def weight_map(self, view):
        return {name: entry.file for (kind, name), entry in self.entries.items() if kind in ("shared", view)}

    def core_tensors(self, view):
        return sorted(name for kind, name in self.entries if kind == view)

    def payload(self, view):
        return sum(entry.nbytes for (kind, _), entry in self.entries.items() if kind in ("shared", view))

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
    """A codebook the base decode does not cover changes how weights are read: engines must opt in."""
    return [] if codebook.name in package.CODEBOOK_MULTIPLIERS else [f"exl3-codebook-{codebook.name}"]


class Writer:
    """The causal pass's sink, and the package's metadata once every unit has sealed."""

    def __init__(self, journal, plan, adapter, codebook, *, provenance):
        if journal.planned != plan.files:
            raise ValueError("the journal was opened with a different file plan")
        source = adapter.source
        if not source.repo or not source.revision:
            raise ValueError("an MC package needs its pinned source repository and revision")
        self.journal, self.plan, self.adapter, self.codebook = journal, plan, adapter, codebook
        self.provenance = json.loads(canonical(provenance))
        self.metrics_dir = journal.root / "metrics"
        self.metrics_dir.mkdir(exist_ok=True)
        self._rows = {}
        # Built now, from the plan alone: an unsupported codebook or feature stops before layer 0.
        self._metadata = self._build_metadata()

    # Sink.
    def _append(self, unit, entry, data):
        if entry.unit != unit:
            raise ValueError(f"{entry.name} belongs to {entry.unit}, not {unit}")
        file = self.journal.file(entry.file)
        if file.length == 0:
            file.append(self.plan.headers[entry.file])
        view = memoryview(data).cast("B")
        if file.length != entry.offset or view.nbytes != entry.nbytes:
            raise ValueError(f"{entry.name} arrived out of the planned order or size "
                             f"({file.length}+{view.nbytes} against {entry.offset}+{entry.nbytes})")
        file.append(view)

    def original(self, unit, lease):
        for extent in lease.unit.extents:
            role = self.adapter.role(extent.name)
            entry = self.plan.entries["original" if role == "core" else "shared", extent.name]
            if entry.unit == unit:
                self._append(unit, entry, lease.raw(extent.name))

    def _packed(self, unit, kind, name, bits, tensors):
        specs = packed_specs(self.codebook, self.plan.modules[name], bits)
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
            self._packed(unit, "shared", name, module.bits[0], tensors)
        self._rows.setdefault(unit, []).extend(metrics)

    def seal(self, unit):
        """The pass's ``seal`` hook: every planned byte of the unit is in place, its metrics durable."""
        for filename, length in self.plan.unit_lengths.get(unit, {}).items():
            if self.journal.file(filename).length != length:
                raise ValueError(f"{unit} left {filename} at {self.journal.file(filename).length} bytes, "
                                 f"planned {length}")
        atomic_json(self.metrics_dir / f"{unit}.json", self._rows.pop(unit, []))

    # Metadata.
    def _storage(self, module, bits):
        tensors = {f"{module.name}.{suffix}": dict(torch_dtype=package.DTYPES[dtype], shape=shape)
                   for suffix, (dtype, shape) in packed_specs(self.codebook, module, bits).items()}
        geometry = dict(bits=bits, in_features=module.in_features, out_features=module.out_features,
                        stored_out_features=module.stored_out_features)
        return package.tensor_storage_entry(geometry, tensors, side=1,
                                            **{"mcg_multiplier": None, **codebook_fields(self.codebook, bits)})

    def _build_metadata(self):
        """The bytes of every per-view metadata file and of the discovery manifest."""
        plan, name = self.plan, self.codebook.name
        modules = list(plan.modules.values())
        core = [module for module in modules if not module.expert]
        expert_storage = {m.name: self._storage(m, m.bits[0]) for m in modules if m.expert}
        native = {entry.name: dict(dtype=entry.dtype, shape=list(entry.shape))
                  for (kind, _), entry in plan.entries.items()
                  if kind == "shared" and entry.name in self.adapter.inventory}
        multiplier = package.CODEBOOK_MULTIPLIERS.get(name)
        expert_bits = sorted({m.bits[0] for m in modules if m.expert})
        if len(expert_bits) > 1:
            raise ValueError(f"routed experts must share one width: {expert_bits}")
        files, variants, shared = {}, [], None
        for view in plan.views:
            index, config_name, quantize, bits = package.mc_manifest.FILES[view]
            declaration = dict(quant_method="exl3", format="exl3", codebook=name,
                               per_module_metadata=f"{quantize}:tensor_storage")
            if multiplier is not None:
                declaration["codebook_multiplier"] = multiplier
            config = deepcopy(self.adapter.document)
            config["quantization_config"] = declaration
            storage, retained = dict(expert_storage), dict(native)
            patterns = list(self.adapter.expert_patterns())
            if view == "original":
                for module in core:
                    retained[module.source] = dict(dtype=self.adapter.original_core_dtype,
                                                   shape=[module.out_features, module.in_features])
            else:
                storage.update({m.name: self._storage(m, bits) for m in core})
                patterns.extend("^" + re.escape(m.name) + "$" for m in sorted(core, key=lambda m: m.name))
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

    def finalize(self):
        """Write indexes, configs, per-module errors, assets and the manifest (last). Idempotent."""
        journal, plan = self.journal, self.plan
        if not self.adapter.complete or journal.sealed != plan.units:
            raise ValueError("only a complete pass over every unit becomes a package")
        if journal.committed() != plan.sizes:
            raise ValueError("committed file lengths differ from the plan")
        documents = dict(self._metadata)
        manifest = documents.pop(MANIFEST)
        documents[ERROR_CSV] = self._error_csv()
        for asset in self.adapter.assets:
            documents[asset] = (self.adapter.source.snapshot / asset).read_bytes()
        if documents.keys() & set(plan.files):
            raise ValueError("a metadata file would replace a weight file")
        for filename, data in (*documents.items(), (MANIFEST, manifest)):
            self._write(filename, data)
        fsync_directory(journal.output)
        return dict(status="complete", output=str(journal.output), views=list(plan.views),
                    weight_files=len(plan.files), weight_bytes=plan.total_bytes,
                    view_payload_bytes={view: plan.payload(view) for view in plan.views},
                    metadata_files=sorted([*documents, MANIFEST]))

    def _write(self, filename, data):
        path = self.journal.output / filename
        temporary = path.with_name(f".{path.name}.partial")
        with temporary.open("wb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
