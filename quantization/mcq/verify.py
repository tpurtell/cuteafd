"""Verification of what the run wrote, always from the packed bytes in the output files.

- ``heldout``: on the first unit of every layer kind, each module's held-out
  NMSE from its packed bytes against the bars (K8 1e-4, K6 1e-3, K4 1e-2). The
  run carried a few held-out records along and saved what each module sees of
  them, the source model's activations as calibration's were; one routed expert
  per unit, the one with the most real held-out rows, on its own routed rows. The
  run makes the same check itself before it seals such a unit.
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
  views; ``fp8-compact`` is derived from ``original`` at load.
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

import torch

from . import encode, file_layout, fitq_reference, mc_package, plain, rotation as rotating
from .adapters import first_units
from .fork import REPOSITORY, fork_module
from .heldout import Captures
from .journal import tensor_bytes
from .writer import (MANIFEST, adapter_extras, adapter_stored, format_fields, packed_kind,
                     packed_specs, required_features, storage_entry, view_widths)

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


@torch.inference_mode()
def heldout(adapter, plan, codec, output, directory, *, device, units=None):
    """Held-out NMSE, from packed bytes, of every module the run saved held-out inputs for (``heldout.Carried`` under
    ``directory``): the projections of the first unit of each layer kind, and one expert of a routed one. ``units`` are
    the units to measure (default: each of those). Returns the rows; raises on the first module outside its bar."""
    device = torch.device(device)
    package, rows = Package(output, plan), []
    try:
        for unit in first_units(adapter) if units is None else units:
            for inputs, weights in Captures.load(Path(directory) / unit, device):
                for name, native in weights.items():
                    module = plan.modules.get(name)
                    for bits in () if module is None else module.bits:
                        restored = codec.reconstruct(package.packed(codec.codebook, module, bits), native.shape, device)
                        error, bar = projection_nmse(inputs, native, restored), encode.ERROR_BARS[bits]
                        rows.append(dict(module=name, bits=bits, heldout_nmse=error, heldout_bar=bar,
                                         heldout_rows=len(inputs)))
                        if not 0 <= error <= bar:
                            raise ValueError(f"{name} K{bits} held-out NMSE {error} exceeds {bar}")
    finally:
        package.close()
    return rows


FITQ2_ROWS = 4096          # output rows decoded at once on the way back from a FITQ 2.0 package (a multiple of 128)


def _hadamard(width, device):
    """The normalized Sylvester Hadamard matrix of ``width`` (FP32, symmetric)."""
    matrix = torch.ones((1, 1), dtype=torch.float32, device=device)
    while len(matrix) < width:
        matrix = torch.cat([torch.cat([matrix, matrix], 1), torch.cat([matrix, -matrix], 1)], 0)
    return matrix / math.sqrt(width)


def fitq2_matrix(plan, output, name, device):
    """One matrix of a FITQ 2.0 package (``fitq2.Plan``) read back from its sealed bytes: the fork's 2.0 decoder, then
    ``diag(s_out) H W~ H diag(s_in)`` with 128-wide blocks, in FP32 on ``device``, ``FITQ2_ROWS`` outputs at a time."""
    from . import fitq2
    record = plan.linear(name)
    n, k = record["shape"]

    def part(part_name, dtype):
        filename, slot = plan.entries[part_name]
        with open(Path(output) / filename, "rb") as file:
            raw = _pread(file.fileno(), plan.data_offsets[filename] + slot.offset, slot.nbytes)
        return torch.frombuffer(raw, dtype=dtype).reshape(slot.shape).to(device)

    def signs(words, count):
        index = torch.arange(count, device=device)
        flips = (words.to(torch.int64)[index // 32] >> (index % 32)) & 1
        return 1 - 2 * flips.to(torch.float32)

    decode = fork_module("exllamav3.modules.quant.exl3_lib.fitq2").reconstruct_rotated
    code = record["code"]
    body = part(name + (".q" if code == "plain8" else ".streams"), torch.uint8 if code == "plain8" else torch.int32)
    s_row = part(name + ".s_row", torch.float32)
    s_in = signs(part(plan.sign_of[name] + ".signs", torch.int32), k)
    s_out = signs(part(name + ".out_signs", torch.int32), n)
    rotation, restored = _hadamard(fitq2.ROTATION, device), []
    for start in range(0, n, FITQ2_ROWS):
        stop = min(n, start + FITQ2_ROWS)
        rows = body[start:stop] if code == "plain8" else body[:, start // 16:stop // 16]
        x = decode(rows.contiguous(), s_row[start:stop].contiguous(), code).to(torch.float32)
        x = (x.reshape(stop - start, k // fitq2.ROTATION, fitq2.ROTATION) @ rotation).reshape(stop - start, k) * s_in
        x = (rotation @ x.reshape((stop - start) // fitq2.ROTATION, fitq2.ROTATION, k)).reshape(stop - start, k)
        restored.append(x * s_out[start:stop, None])
    return torch.cat(restored)


@torch.inference_mode()
def heldout_fitq2(adapter, plan, output, directory, *, device, units=None):
    """``heldout`` for a FITQ 2.0 package: every module with saved held-out inputs, read back from the package's bytes
    and held to the bar of its code's width."""
    from . import fitq2
    device, rows = torch.device(device), []
    for unit in first_units(adapter) if units is None else units:
        for inputs, weights in Captures.load(Path(directory) / unit, device):
            for name, native in weights.items():
                record = plan.records.get(name + ".weight")
                if record is None or record["kind"] not in ("packed", "plain8"):
                    continue
                bits = fitq2.CORE_CODES["plain8"] if record["code"] == "plain8" else fitq2.CODES[record["code"]]["bits"]
                restored = fitq2_matrix(plan, output, name + ".weight", device)
                error, bar = projection_nmse(inputs, native, restored), encode.ERROR_BARS[bits]
                rows.append(dict(module=name, bits=bits, code=record["code"], heldout_nmse=error, heldout_bar=bar,
                                 heldout_rows=len(inputs)))
                if not 0 <= error <= bar:
                    raise ValueError(f"{name} {record['code']} held-out NMSE {error} exceeds {bar}")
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
    markers, extended FITQ core row scales and native windows only."""
    output = Path(output)
    layout = file_layout.require_snapshot_layout(output, what="MC package")
    manifest = json.loads((output / MANIFEST).read_text())
    mc_package.mc_manifest.validate(manifest, output)
    sidecars = set()
    if "reply_ref" in manifest:
        mc_package.mc_manifest.check_reply_ref_file(output, manifest["reply_ref"])
        sidecars.add(manifest["reply_ref"]["file"])
    if manifest.get("required_features", []) != required_features(codebook, plan.views):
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
        _dense_fitq_scales(plan, codebook, reader)
        _rotation_records(output, plan, codebook)
        _storage_records(output, plan, codebook)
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
                required_features=required_features(codebook, plan.views), fp8_source="original")


def _planned_files(output, plan, reader):
    for filename in plan.files:
        header = plan.header(filename)
        if (output / filename).stat().st_size != plan.sizes[filename] \
                or _pread(reader.fd(filename), 0, len(header)) != header:
            raise ValueError(f"{filename} differs from its planned header or length")


def rotation_records(storage, plan, codebook, modules):
    """Every planned module's rotation record in one storage map (``tensor_storage``), for a codebook that states its
    rotation: the record names the widths (``{"input": R_in, "output": R_out}``, refused when missing), the engine runs
    them, they are the plan's, and the record's sign tensors hold one row of that length per block."""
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
        for width in stated.values():
            if not rotating.BASE <= width <= rotating.MAX or width & (width - 1):
                raise ValueError(f"{module.name}: the engine runs no {width}-wide rotation")
        widths = plan.rotation.module(module)
        if (stated["input"], stated["output"]) != widths:
            raise ValueError(f"{module.name}: the storage record's rotation {stated} differs from the plan's {widths}")
        tensors = entry.get("stored_tensors", {})
        for suffix, features, width in (("suh", module.in_features, widths[0]),
                                        ("svh", module.stored_out_features, widths[1])):
            shape = tensors.get(f"{module.name}.{suffix}", {}).get("shape")
            if shape != [features // width, width]:
                raise ValueError(f"{module.name}.{suffix} {shape} does not carry the {features // width} "
                                 f"{width}-wide rotation blocks")


def _format_field(codebook, config, quantize, what, *, core_bits=None):
    """Check the format and compact core width across the quantize file and each config declaration."""
    expected = format_fields(codebook).get("fitq_format")
    nested = (config.get("text_config") or {}).get("quantization_config")
    for declaration in (quantize, config["quantization_config"], *([] if nested is None else [nested])):
        if core_bits is not None:
            width = declaration.get("core_bits")
            if type(width) is not type(core_bits) or width != core_bits:
                raise ValueError(f"{what} declares core_bits {width!r}, expected {core_bits!r}")
        stated = declaration.get("fitq_format")
        if type(stated) is not type(expected) or stated != expected:
            raise ValueError(f"{what} declares fitq_format {stated!r}, not {expected!r}")


def _rotation_records(output, plan, codebook):
    """``_format_field`` of every view, and ``rotation_records`` of its storage map: routed experts in every view, the
    core and a drafter's experts in the compact views (``original`` keeps them native)."""
    for view in plan.views:
        _, config, quantize, bits = mc_package.mc_manifest.FILES[view]
        document = json.loads((output / quantize).read_text())
        _format_field(codebook, json.loads((output / config).read_text()), document, f"{view} view",
                      core_bits=bits if view != "original" else None)
        storage = document["tensor_storage"]
        rotation_records(storage, plan, codebook,
                         [(module, module.bits[0] if module.expert else bits) for module in plan.modules.values()
                          if view != "original" or (module.expert and not module.drafter)])


def _storage_records(output, plan, codebook):
    """Every view's ``tensor_storage``: exactly the modules the view holds, each record the one its planned module and
    width make (a mix: the widths the run decided, never the layout it reserved first)."""
    for view in plan.views:
        _, _, quantize, bits = mc_package.mc_manifest.FILES[view]
        storage = json.loads((output / quantize).read_text())["tensor_storage"]
        planned = view_widths(plan, view, bits)
        if storage.keys() != planned.keys():
            raise ValueError(f"{view} tensor_storage differs from the planned modules: "
                             f"{sorted(storage.keys() ^ planned.keys())[:4]}")
        for name, (module, width) in planned.items():
            expected = plain.loader_view(storage_entry(codebook, module, width, plan.rotation))
            if plain.loader_view(storage[name]) != expected:
                raise ValueError(f"{view} {name}: the storage record differs from the planned {expected}")


def _dense_fitq_scales(plan, codebook, reader):
    """Verify serialized FITQ 2.0 row scales on each extended dense view before accepting its package."""
    if codebook.name != "fitq":
        return
    for module in plan.modules.values():
        if module.expert:
            continue
        for bits in module.bits:
            if bits not in mc_package.mc_manifest.FITQ_CORE_BITS:
                continue
            scales = reader.read(packed_kind(module, bits), f"{module.name}.fitq_srow")
            if scales.dtype != torch.float32 or not bool(
                    (torch.isfinite(scales) & (scales >= torch.finfo(torch.float32).tiny)).all()):
                raise ValueError(f"{module.name} K{bits} fitq_srow must hold positive normal FP32 scales")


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
    """FITQ 2.0 tiles of the pinned fork's ``fitq`` codebook: FP32 format values at unit row scale, ``[tiles, 16 inputs,
    16 outputs]``. Every tile's code values come from the tool's own 2.0 decoder (``fitq_reference``) and must equal the
    engine oracle's (SparkInfer ``fitq_trellis``: a tile's values in stream order, which the 2.0 placement does not
    change) before they are placed in 2.0 order. ``plain8`` is stored as raw ``[N, K]`` bytes, not tiles."""
    dtype, comparison = "float32", "plugin-FP32-unit-scale-vs-tool-reference-and-engine-oracle-exact"

    def __init__(self, codebook):
        self.oracle, self.code = _reference_module("fitq_trellis.py"), codebook.code

    def decode_tiles(self, data, bits):
        import numpy as np
        from . import fitq2, fitq2_verify
        if bits == 8:
            raise ValueError("FITQ 2.0 plain8 is raw row-major uint8 [N, K]: it has no tiles to decode")
        code = fitq2.code_for_width(bits)
        if self.code(bits) != fitq2_verify.ORACLE_CODES[code]:
            raise ValueError(f"the codebook's {bits}-bit code {self.code(bits)} is not FITQ 2.0's {code}")
        words = np.frombuffer(data, "<u4").reshape(-1, fitq2.CODES[code]["words"])
        ours = fitq_reference.v2_values(words, code)
        if not np.array_equal(ours, fitq2_verify._oracle_values(self.oracle, words, code)):
            raise ValueError(f"{code}: the tool's reference decode and the engine oracle's code values differ")
        return fitq_reference.v2_tile_values(words, code)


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
        output = fitq.reconstruct_rotated(packed, torch.ones(128, dtype=torch.float32, device=device),
                                          fitq.code_for_width(bits))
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
    count, tile_bytes = entry.shape[0] * entry.shape[1], entry.shape[2] * 2   # 32 * bits; 2.5 bits: 80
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
    """One module per stored width: the first core module at each core width, the first expert at each expert width."""
    core = next((m for m in plan.modules.values() if not m.expert), None)
    experts = {}
    for module in plan.modules.values():
        for bits in module.bits if module.expert else ():
            experts.setdefault(bits, module)
    return [*((core, bits) for bits in (core.bits if core else ())), *((experts[bits], bits) for bits in sorted(experts))]


def loader_views(plan, output, planner, arguments=()):
    """``cuteafd plan --require-ready`` on every stored view and derived FP8 with the real loader."""
    return {view: plain.ready([str(planner), "plan", str(output), *arguments, "--json", "--require-ready",
                               "--core-view", view], f"{view} view")
            for view in (*plan.views, "fp8-compact")}


def loader_plain(output, planner, arguments=()):
    """``cuteafd plan --require-ready`` once on a plain package: it has no views."""
    return plain.loader(output, planner, arguments)
