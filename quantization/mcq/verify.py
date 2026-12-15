"""Verification of what the run wrote, always from the packed bytes in the output files.

- ``heldout``: on the preflight's representative units, each module's held-out
  NMSE from its packed bytes against the bars (K8 1e-4, K6 1e-3, K4 1e-2). The
  held-out input of a unit is the (source) boundary the preflight kept; inside
  the unit the rows are the source module's, as calibration's were. One routed
  expert per layer, the one with the most real held-out rows, is measured on its
  own routed rows.
- ``package``: the file layout rule, the ``cuteafd-mc-v1`` manifest with its
  shared-inventory digests, ``required_features`` against the codebook, every
  header and index against the plan, every module in every view (the bundled
  drafter, its routed experts included, native in ``original`` and packed in the
  compact views), codebook
  markers, the rotation record of every module of a codebook that states its
  rotation (each view's storage map against the plan and the sign records' shapes;
  a record without it is refused), and the shared native and ``original`` core bytes
  against the source (a converted native tensor against its conversion of the
  source, an extra tensor against the adapter's).
- ``golden_decode``: sampled real tiles decoded by the codebook plugin against
  the engine's independent decode reference, bit for bit.
- ``loader_views``: ``cuteafd plan --require-ready`` with the real loader on all
  four views; ``fp8-compact`` is derived from ``original`` at load.
- ``plain_package`` / ``loader_plain``: a plain package (``plain.py``) against
  the plan, the source (every native byte) and the writer's metadata, then one
  ``cuteafd plan --require-ready``.

Quant quality is still qualified only by the engine's generated-row verdict.
Nothing here is a quality gate, and no weight byte is hashed.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
import shutil

import torch

from . import calibrate, encode, journal as journaling, plain
from .fork import REPOSITORY, fork_module
from .journal import tensor_bytes
from .writer import (FITQ_CODES, MANIFEST, adapter_extras, adapter_stored, file_layout, fitq_codes, format_fields,
                     package as mc_package,
                     packed_kind, packed_specs, required_features, storage_entry)

SAMPLE_BYTES = 1 << 20
COMPARE_BYTES = 8 << 20
TORCH_DTYPES = {"I16": torch.int16, "F16": torch.float16, "I32": torch.int32, "F32": torch.float32,
                "BF16": torch.bfloat16}


def _pread(fd, offset, size):
    data = bytearray(size)
    view, done = memoryview(data), 0
    while done < size:
        got = os.preadv(fd, [view[done:]], offset + done)
        if got <= 0:
            raise ValueError("output file is shorter than its planned tensors")
        done += got
    return data


class Package:
    """Planned tensors read back from the output files by offset."""

    def __init__(self, output, plan):
        self.output, self.plan = Path(output), plan
        self._fds = {}

    def fd(self, filename):
        if filename not in self._fds:
            self._fds[filename] = os.open(self.output / filename, os.O_RDONLY)
        return self._fds[filename]

    def read(self, kind, name):
        entry = self.plan.entries[kind, name]
        raw = _pread(self.fd(entry.file), entry.offset, entry.nbytes)
        return torch.frombuffer(raw, dtype=TORCH_DTYPES[entry.dtype]).reshape(entry.shape)

    def packed(self, codebook, module, bits):
        kind = packed_kind(module, bits)
        return {suffix: self.read(kind, f"{module.name}.{suffix}")
                for suffix in packed_specs(codebook, module, bits, self.plan.rotation)}

    def close(self):
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()


def projection_nmse(inputs, native, candidate):
    """FP32 reference projection on held-out rows, bounded over outputs."""
    x = inputs.reshape(-1, inputs.shape[-1]).float()
    sums = torch.zeros(2, dtype=torch.float64, device=x.device)
    for w, q in zip(native.split(2048), candidate.split(2048), strict=True):
        expected = x @ w.float().T
        sums[0].add_((x @ q.float().T - expected).square().sum(dtype=torch.float64))
        sums[1].add_(expected.square().sum(dtype=torch.float64))
    error, energy = sums.tolist()
    if not (math.isfinite(error) and math.isfinite(energy) and energy > 0):
        raise ValueError("invalid held-out projection energy")
    return error / energy


def _take(source, unit, scratch):
    with source.open([unit], scratch) as prefetcher:
        lease = prefetcher.take(unit.id)
        tensors = {name: value.clone() for name, value in lease.tensors.items()}
        lease.release()
    return tensors


@torch.inference_mode()
def heldout(adapter, plan, codec, output, root, *, device, scratch=None):
    """Held-out NMSE of every module of the preflight units present in ``plan``, from packed bytes.

    ``adapter`` is built over the preflight's probes and units; ``root`` holds the preflight's
    held-out boundaries. ``scratch`` (default ``root/verify``) is this verification's own and is
    removed before and after: give each package its own so concurrent verifications never share it.
    Returns the measurement rows; raises on the first module outside its bar.
    """
    root, device = Path(root), torch.device(device)
    scratch = root / "verify" if scratch is None else Path(scratch)
    shutil.rmtree(scratch, ignore_errors=True)
    package, rows = Package(output, plan), []

    def measure(module, bits, inputs, native):
        restored = codec.reconstruct(package.packed(codec.codebook, module, bits), native.shape, device)
        error, bar = projection_nmse(inputs, native, restored), encode.ERROR_BARS[bits]
        rows.append(dict(module=module.name, bits=bits, heldout_nmse=error, heldout_bar=bar,
                         heldout_rows=inputs.reshape(-1, inputs.shape[-1]).shape[0]))
        if not 0 <= error <= bar:
            raise ValueError(f"{module.name} K{bits} held-out NMSE {error} exceeds {bar}")
        return restored

    try:
        for unit in adapter.units():
            modules = [module for module in adapter.modules(unit) if module.name in plan.modules]
            if not modules:
                continue
            store = journaling.RecordStore.load(root / "heldout" / unit)
            context = calibrate.UnitContext(
                unit, device, lambda *keys, start=0, store=store: store.records(*keys, start=start, device=device),
                lambda name, unit=unit: journaling.RecordStore(scratch / "scratch" / unit / name, durable=False))
            groups = adapter.read_plan(unit)
            module = adapter.build(unit, _take(adapter.source, groups[0], scratch / "prefetch"), context)
            for read in groups[1:]:
                if read.native:
                    adapter.gather(module, _take(adapter.source, read, scratch / "prefetch"), context)
            groups = [groups[0], *(read for read in groups[1:] if not read.native)]
            for capture in adapter.stages(module, context):
                inputs = torch.cat([value.reshape(-1, value.shape[-1]) for value in capture.rows()])
                for name, weight in capture.modules.items():
                    for bits in plan.modules[name].bits:
                        measure(plan.modules[name], bits, inputs, weight)
            spec = adapter.expert_groups(unit)
            if spec is None:
                continue
            # No recovery rows here: only real held-out routes measure an expert.
            bank = calibrate.ExpertBank(adapter.routes(module, context), tokens=adapter.tokens(unit),
                                        width=spec.width, experts=spec.count, top_k=spec.top_k, device=device,
                                        input_dtype=spec.input_dtype, minimum=0)
            bounds = bank.native.bounds
            expert = max(range(spec.count), key=lambda e: (bounds[e + 1] - bounds[e], -e))
            selected, gamma = bank.natural(expert)
            if not len(selected):
                raise ValueError(f"{unit} has no naturally routed held-out expert witness")
            math_ = adapter.expert_math(module, context)
            tensors = _take(adapter.source, groups[1 + expert // spec.group_size], scratch / "prefetch")
            weights = {part: value.to(device) for part, value in math_.weights(tensors, expert).items()}
            buffers, workspace = encode.GatherBuffers.allocate(spec, device), math_.workspace(device)
            for stage, parts in enumerate(spec.stages):
                offset, chunks = 0, []
                for chunk in bank.chunks(selected, buffers.gather, native_buffer=buffers.native):
                    chunks.append(math_.capture(stage, chunk, weights, gamma[offset:offset + len(chunk)],
                                                workspace).clone())
                    offset += len(chunk)
                for part in parts:
                    measure(plan.modules[math_.name(expert, part)], spec.bits, torch.cat(chunks), weights[part])
            del bank, module
    finally:
        package.close()
        shutil.rmtree(scratch, ignore_errors=True)
    return rows


def _converted_bytes(adapter, package, entry, kept, exhaustive):
    """A converted native tensor against its conversion of the source rows: every row, or the first
    and last rows of about a megabyte each."""
    extent = adapter.inventory[entry.name]
    if (entry.dtype, tuple(entry.shape)) != (kept.dtype, tuple(kept.shape)) or not extent.shape \
            or extent.shape[0] != entry.shape[0]:
        raise ValueError(f"{entry.name} geometry differs from its planned conversion")
    rows, stored_row = extent.shape[0], entry.nbytes // entry.shape[0]
    step = max(1, COMPARE_BYTES // max(1, extent.nbytes // rows))
    sample = max(1, SAMPLE_BYTES // max(1, extent.nbytes // rows))
    spans = ([(start, min(rows, start + step)) for start in range(0, rows, step)] if exhaustive
             else sorted({(0, min(rows, sample)), (max(0, rows - sample), rows)}))
    fd, compared = adapter.source.open_file(extent.file), 0
    try:
        for start, stop in spans:
            part = extent.rows(start, stop)
            raw = _pread(fd, part.offset, part.nbytes)
            source = torch.frombuffer(raw, dtype=TORCH_DTYPES[extent.dtype]).reshape(part.shape)
            expected = bytes(tensor_bytes(kept.convert(source)))
            if _pread(package.fd(entry.file), entry.offset + start * stored_row, (stop - start) * stored_row) \
                    != expected:
                raise ValueError(f"{entry.name} differs from its conversion of the source at row {start}")
            compared += part.nbytes
    finally:
        os.close(fd)
    return compared


def _source_bytes(adapter, package, entry, exhaustive):
    """Compare one native tensor with its source extent: whole, or its first and last megabyte."""
    extent = adapter.inventory[entry.name]
    if (extent.dtype, tuple(extent.shape), extent.nbytes) != (entry.dtype, tuple(entry.shape), entry.nbytes):
        raise ValueError(f"{entry.name} geometry differs from the source")
    if exhaustive or entry.nbytes <= 2 * SAMPLE_BYTES:
        windows = [(start, min(COMPARE_BYTES, entry.nbytes - start)) for start in range(0, entry.nbytes, COMPARE_BYTES)]
    else:
        windows = [(0, SAMPLE_BYTES), (entry.nbytes - SAMPLE_BYTES, SAMPLE_BYTES)]
    fd = adapter.source.open_file(extent.file)
    try:
        for start, size in windows:
            if _pread(package.fd(entry.file), entry.offset + start, size) != _pread(fd, extent.offset + start, size):
                raise ValueError(f"{entry.name} differs from the source bytes at offset {start}")
    finally:
        os.close(fd)
    return sum(size for _, size in windows)


def package(adapter, plan, codebook, output, *, exhaustive=False):
    """Check a complete package against the plan, the format and the source. Reads headers,
    markers and native windows only."""
    output = Path(output)
    layout = file_layout.require_snapshot_layout(output, what="MC package")
    manifest = json.loads((output / MANIFEST).read_text())
    mc_package.mc_manifest.validate(manifest, output)
    sidecars = set()
    if "reply_ref" in manifest:
        mc_package.mc_manifest.check_reply_ref_file(output, manifest["reply_ref"])
        sidecars.add(manifest["reply_ref"]["file"])
    if manifest.get("required_features", []) != required_features(codebook):
        raise ValueError("required_features differ from the codebook")
    if [variant["name"] for variant in manifest["variants"]] != sorted(plan.views):
        raise ValueError("manifest variants differ from the planned views")
    if {path.name for path in output.glob("*.safetensors")} - sidecars != set(plan.files):
        raise ValueError("unplanned or missing weight files in the package")
    reader, compared = Package(output, plan), 0
    try:
        _planned_files(output, plan, reader)
        for view in plan.views:
            index, _, _, bits = mc_package.mc_manifest.FILES[view]
            weights = json.loads((output / index).read_text())["weight_map"]
            if weights != plan.weight_map(view):
                raise ValueError(f"{view} index differs from the plan")
            # Every module in every view: native core in original, packed core in the compact
            # views (the bundled drafter included), shared experts in all of them, a drafter's
            # experts packed in the compact views only (original keeps their source stacks).
            for module in plan.modules.values():
                width = module.bits[0] if module.expert else bits
                if view == "original" and not module.expert:
                    names, absent = [module.source], []
                else:
                    packed = [f"{module.name}.{suffix}" for suffix in packed_specs(codebook, module, width,
                                                                                   plan.rotation)]
                    names, absent = (([], packed) if module.drafter and view == "original" else
                                     (packed, [module.source]))
                if not set(names) <= weights.keys() or weights.keys() & set(absent):
                    raise ValueError(f"{view} does not hold {module.name} as planned")
        _markers(plan, codebook, reader)
        _fitq_codes(output, plan, codebook)
        _rotation_records(output, plan, codebook)
        stored, extras = adapter_stored(adapter), {}
        for unit in plan.units:
            extras.update(adapter_extras(adapter)(unit))
        for (kind, name), entry in plan.entries.items():
            if name in extras:
                if bytes(_pread(reader.fd(entry.file), entry.offset, entry.nbytes)) != bytes(tensor_bytes(extras[name])):
                    raise ValueError(f"{name} differs from the adapter's extra tensor")
            elif name in adapter.inventory and kind in ("shared", "original"):
                kept = stored(name)
                compared += (_source_bytes(adapter, reader, entry, exhaustive) if kept is None
                             else _converted_bytes(adapter, reader, entry, kept, exhaustive))
    finally:
        reader.close()
    return dict(layout=layout, views=list(plan.views), modules=len(plan.modules), weight_files=len(plan.files),
                source_bytes_compared=compared, source_comparison="exhaustive" if exhaustive else "sampled",
                required_features=required_features(codebook), fp8_source="original")


def _planned_files(output, plan, reader):
    for filename in plan.files:
        header = plan.headers[filename]
        if (output / filename).stat().st_size != plan.sizes[filename] \
                or _pread(reader.fd(filename), 0, len(header)) != header:
            raise ValueError(f"{filename} differs from its planned header or length")


def _fitq_codes(output, plan, codebook):
    """A package that stores FITQ Q codes carries the encoding codebook's units, and no other package does."""
    expected = fitq_codes(codebook, plan.modules.values()).get(FITQ_CODES)
    path = output / FITQ_CODES
    if (path.read_bytes() if path.is_file() else None) != expected:
        raise ValueError(f"{FITQ_CODES} differs from the encoding codebook's Q codes" if expected
                         else f"{FITQ_CODES} in a package without FITQ Q codes")


def rotation_records(storage, plan, codebook, modules):
    """Every planned module's rotation record in one storage map (``tensor_storage``), for a codebook that states its
    rotation: the record names the widths (``{"input": R_in, "output": R_out}``, refused when missing), they are the
    plan's, and the record's sign tensors carry them as their row length."""
    if not codebook.states_rotation:
        return
    for module, bits in modules:
        entry = storage.get(module.name)
        if not isinstance(entry, dict):
            raise ValueError(f"{module.name} has no tensor-storage record")
        stated = entry.get("rotation")
        if (not isinstance(stated, dict) or set(stated) != {"input", "output"}
                or any(type(value) is not int for value in stated.values())):
            raise ValueError(f"{module.name}: the storage record states no rotation ({stated!r}); no width is implied")
        widths = plan.rotation.module(module)
        if (stated["input"], stated["output"]) != widths:
            raise ValueError(f"{module.name}: the storage record's rotation {stated} differs from the plan's {widths}")
        tensors = entry.get("stored_tensors", {})
        for suffix, width in (("suh", widths[0]), ("svh", widths[1])):
            shape = tensors.get(f"{module.name}.{suffix}", {}).get("shape")
            if not isinstance(shape, list) or len(shape) != 2 or shape[1] != width:
                raise ValueError(f"{module.name}.{suffix} {shape} does not carry the {width}-wide rotation block")


def _format_field(codebook, config, quantize, what):
    """``fitq_format`` in the quantize file and in every declaration of the config, exactly as the codebook asks for it:
    the loader tells a package with rotation records from one without by this field alone."""
    expected = format_fields(codebook).get("fitq_format")
    nested = (config.get("text_config") or {}).get("quantization_config")
    for declaration in (quantize, config["quantization_config"], *([] if nested is None else [nested])):
        stated = declaration.get("fitq_format")
        if type(stated) is not type(expected) or stated != expected:
            raise ValueError(f"{what} declares fitq_format {stated!r}, not {expected!r}")


def _rotation_records(output, plan, codebook):
    """``_format_field`` of every view, and ``rotation_records`` of its storage map: routed experts in every view, the
    core and a drafter's experts in the compact views (``original`` keeps them native)."""
    for view in plan.views:
        _, config, quantize, bits = mc_package.mc_manifest.FILES[view]
        document = json.loads((output / quantize).read_text())
        _format_field(codebook, json.loads((output / config).read_text()), document, f"{view} view")
        storage = document["tensor_storage"]
        rotation_records(storage, plan, codebook,
                         [(module, module.bits[0] if module.expert else bits) for module in plan.modules.values()
                          if view != "original" or (module.expert and not module.drafter)])


def _markers(plan, codebook, reader):
    for module in plan.modules.values():
        for bits in module.bits:
            marker = codebook.marker(bits)
            if marker is not None:
                stored = reader.read(packed_kind(module, bits), f"{module.name}.{marker[0].removeprefix('.')}")
                if int(stored.view(torch.uint32).item()) != marker[1]:
                    raise ValueError(f"{module.name} K{bits} codebook marker differs")


def plain_package(adapter, plan, codebook, output):
    """Check a complete plain package: the layout rule, discovery as the loader reads it, every
    header and the index against the plan, codebook markers, every native byte against the
    source, the dropped expert tensors, and the metadata against the writer's."""
    output = Path(output)
    layout = file_layout.require_snapshot_layout(output, what="plain package")
    discovered = plain.discover(output)
    if set(discovered.weight_map.values()) != set(plan.files):
        raise ValueError("unplanned or missing weight files in the package")
    kept = {name for name in adapter.inventory if adapter.role(name) != "expert"}
    if kept != discovered.native.keys():
        raise ValueError("the native tensors differ from the source tensors the adapter keeps: "
                         f"{sorted(kept ^ discovered.native.keys())[:4]}")
    if discovered.weight_map != plan.weight_map():
        raise ValueError("the index differs from the plan")
    if discovered.storage.keys() != plan.modules.keys():
        raise ValueError("the storage map differs from the planned modules")
    # Every emitted record against the plan's own module and width, not the package's metadata.
    _format_field(codebook, json.loads((output / plain.PLAIN_CONFIG).read_text()), discovered.quantize, "plain package")
    rotation_records(discovered.storage, plan, codebook, [(module, module.bits[0]) for module in plan.modules.values()])
    for name, module in plan.modules.items():
        expected = plain.loader_view(storage_entry(codebook, module, module.bits[0], plan.rotation))
        if plain.loader_view(discovered.storage[name]) != expected:
            raise ValueError(f"{name}: the emitted storage record differs from the planned {expected}")
    retained = discovered.quantize.get("retained_native_tensors")
    expected = {name: dict(dtype=adapter.inventory[name].dtype, shape=list(adapter.inventory[name].shape))
                for name in kept}
    if retained != expected:
        raise ValueError("retained_native_tensors differs from the source tensors the adapter keeps")
    reader = Package(output, plan)
    try:
        _planned_files(output, plan, reader)
        _markers(plan, codebook, reader)
        _fitq_codes(output, plan, codebook)
    finally:
        reader.close()
    return dict(kind="plain", layout=layout, discovered=discovered.summary(), modules=len(plan.modules),
                weight_files=len(plan.files), source=plain.compare_source(discovered, adapter.source),
                writer=plain.writer_agreement(discovered, adapter.document, codebook,
                                              lambda config: adapter.view_config("plain", config, plain.PLAIN_INDEX),
                                              rotation=plan.rotation))


def _reference_module(name):
    path = REPOSITORY / "third_party/sparkinfer/tests/_reference" / name
    spec = importlib.util.spec_from_file_location("_mcq_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FitqReference:
    """MC-FITQ tiles through the engine's bit-serial oracle: FP32 format values at unit row scale."""
    dtype, comparison = "float32", "plugin-FP32-unit-scale-vs-engine-reference-exact"

    def __init__(self, codebook):
        self.oracle, self.code = _reference_module("fitq_trellis.py"), codebook.code
        # A Q code's unit is data of the package: the codebook that encoded it, never the oracle's own default (#802).
        for code in getattr(codebook, "codes", {}).values():
            if getattr(code, "value", None) in ("q2", "q3"):
                self.oracle.UNIT_BITS[code.name] = code.unit_bits

    def decode_tiles(self, data, bits):
        # The codebook's code at this width, by name: 32- and 48-int16 tiles are shared by several codes.
        code = self.code(bits)
        codes = self.oracle.tile_matrix(self.oracle.decode_codes(data, code))
        return self.oracle.format_weight(codes, torch.ones((), dtype=torch.float32), code).numpy()


def engine_reference(codebook):
    """The engine's independent decode oracle for the codebook (no kernel or quantizer imports)."""
    if codebook.marker_suffix == "fitq":
        return FitqReference(codebook)
    return _reference_module("native_trellis.py").Reference(codebook.name)


def plugin_tiles(codebook, raw, bits, device):
    """Eight raw tiles through the codebook plugin's own decode: ``[8, 16, 16]``, F16 (FITQ: FP32
    format values at unit row scale)."""
    import numpy as np
    packed = torch.from_numpy(np.frombuffer(raw, dtype="<i2").copy()).reshape(1, 8, -1).to(device)
    decode = getattr(codebook, "decode_tiles", None)
    if decode is not None:
        output = decode(packed, bits)
    elif codebook.marker_suffix == "fitq":
        fitq = fork_module("exllamav3.modules.quant.exl3_lib.fitq")
        output = fitq.reconstruct_rotated(packed, torch.ones(128, dtype=torch.float16, device=device),
                                          fitq.code_for_width(bits, codebook.codes))
    else:
        output = torch.empty((16, 128), dtype=torch.float16, device=device)
        fork_module("exllamav3.modules.quant.exl3_lib.quantize").ext.reconstruct(
            output, packed, bits, codebook.kernel_mcg, codebook.kernel_mul1)
    return output.cpu().numpy().reshape(16, 8, 16).transpose(1, 0, 2).copy()


def golden_decode(plan, codebook, output, module, bits, *, device, reference=None):
    """Sampled real tiles of one module: plugin decode against the engine reference, bit for bit."""
    import numpy as np
    reference = reference or engine_reference(codebook)
    entry = plan.entries[packed_kind(module, bits), module.name + ".trellis"]
    count, tile_bytes = entry.shape[0] * entry.shape[1], entry.shape[2] * 2   # 32 * bits; t2p5: 80
    indices = sorted({0, count - 1, *(i * (count - 1) // 7 for i in range(8))})
    chosen = (indices * 8)[:8]       # the plugin decodes groups of eight output tiles
    reader = Package(output, plan)
    try:
        raw = b"".join(bytes(_pread(reader.fd(entry.file), entry.offset + index * tile_bytes, tile_bytes))
                       for index in chosen)
    finally:
        reader.close()
    dtype = np.dtype(getattr(reference, "dtype", "float16"))
    expected = reference.decode_tiles(raw, bits).astype(dtype)
    actual = plugin_tiles(codebook, raw, bits, device)
    if actual.dtype != dtype or not np.array_equal(actual.view(f"u{dtype.itemsize}"),
                                                   expected.view(f"u{dtype.itemsize}")):
        raise ValueError(f"golden decode differs: {module.name} K{bits}")
    return dict(module=module.name, bits=bits, tiles=chosen,
                comparison=getattr(reference, "comparison", "plugin-F16-vs-engine-reference-exact"))


def golden_modules(plan):
    """One module per stored width: the first core module at each core width, the first expert."""
    core = next((m for m in plan.modules.values() if not m.expert), None)
    expert = next((m for m in plan.modules.values() if m.expert), None)
    return [*((core, bits) for bits in (core.bits if core else ())), *([(expert, expert.bits[0])] if expert else [])]


def loader_views(plan, output, planner, arguments=()):
    """``cuteafd plan --require-ready`` on all four views with the real loader."""
    return {view: plain.ready([str(planner), "plan", str(output), *arguments, "--json", "--require-ready",
                               "--core-view", view], f"{view} view")
            for view in (*plan.views, "fp8-compact")}


def loader_plain(output, planner, arguments=()):
    """``cuteafd plan --require-ready`` once on a plain package: it has no views."""
    return plain.loader(output, planner, arguments)
