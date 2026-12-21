"""The plain mixed-format EXL3 package: discovery and checks, from files alone.

A plain package (D1 #515) stores its routed experts in EXL3 at one width and
keeps every other tensor as the source's own bytes: an FP8 core with its block
scales (``weight_scale_inv``, or ``qscale_weight`` in Mistral's consolidated
naming), the MTP layer, towers, embeddings and the head. A quantized expert's
FP8 scales leave with its weight. It is discovered the way the loader does:

- ``config.json`` declares ``quant_method = exl3`` and names
  ``quantize_config.json:tensor_storage``; an FP8 source's block contract is
  ``native_quantization_config``, the same in both declarations;
- the storage map lists the EXL3 modules, each a routed expert, and every
  stored tensor's header agrees with it;
- ``model.safetensors.index.json`` and the safetensors headers are the whole
  inventory; a tensor no module stores is native;
- there is no ``cuteafd-mc.json``, no compact view index and no core width.

``check`` is the authentic-package pilot: discovery, every native tensor byte
for byte against the pinned source, every source tensor either kept or a
quantized expert's, the plain writer's metadata for the discovered inventory
against the package's own, and one ``cuteafd plan --require-ready``. The file
layout rule is advisory here (an existing package is checked as published, not
regenerated); the writer's plan and ``verify.plain_package`` enforce it on
every package MCQ writes.

``python -m quantization.mcq.plain --package DIR --source DIR [--planner BIN]``
prints the report as JSON. Reads headers and native bytes only; no hashing.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shlex
import subprocess

from . import file_layout, mc_package, source as sourcing
from .adapters import Module
from .writer import DTYPE_CODES, PLAIN_CONFIG, PLAIN_INDEX, PLAIN_QUANTIZE, PLAIN_STORAGE, plain_metadata, storage_entry

FP8 = "F8_E4M3"
SCALES = (".weight_scale_inv", ".qscale_weight")
PACKED = (".trellis", ".suh", ".svh", ".su", ".sv", ".mcg", ".mul1", ".fitq", ".fitq_srow")
MC_FILES = (file_layout.MC_MANIFEST, *(index for view, index in file_layout.INDEXES.items() if view != "original"))
COMPARE_BYTES = 8 << 20
# What the loader reads from a storage record, and from each declaration.
STORAGE_KEYS = ("quant_format", "bits_per_weight", "in_features", "out_features", "stored_out_features",
                "mcg_multiplier", "mul1_multiplier", "codebook", "rotation")
QUANTIZE_KEYS = ("method", "codebook", "out_scales", "group_size", "desc_act", "lm_head")
OPTIONAL_KEYS = ("codebook_multiplier", "sym")


def scale_owner(name):
    """The FP8 weight a block-scale tensor belongs to, or None."""
    for suffix in SCALES:
        if name.endswith(suffix):
            return name[:-len(suffix)] + ".weight"
    return None


def _module_of(name):
    """The quantized module a dropped source tensor (weight or block scale) belongs to."""
    owner = scale_owner(name) or name
    return owner.removesuffix(".weight") if owner.endswith(".weight") else None


@dataclass(frozen=True)
class Discovered:
    root: Path
    config: dict
    quantize: dict
    weight_map: dict
    storage: dict        # module -> storage record
    packed: dict         # stored tensor -> module
    native: dict         # tensor -> Extent in the package
    payload: int         # bytes of every indexed tensor

    @property
    def declaration(self):
        return self.config["quantization_config"]

    @property
    def codebook(self):
        return self.quantize.get("codebook", "mcg")

    def summary(self):
        widths = sorted({entry["bits_per_weight"] for entry in self.storage.values()})
        return dict(modules=len(self.storage), packed_tensors=len(self.packed), native_tensors=len(self.native),
                    native_bytes=sum(extent.nbytes for extent in self.native.values()),
                    fp8_native=sum(extent.dtype == FP8 for extent in self.native.values()),
                    expert_bits=widths, codebook=self.codebook, weight_files=len(set(self.weight_map.values())),
                    native_quantization_config=self.declaration.get("native_quantization_config"))


def discover(root):
    """Read a plain package the way the loader does, failing closed on anything else."""
    root = Path(root)
    if present := [name for name in MC_FILES if (root / name).exists()]:
        raise ValueError(f"not a plain package: it has MC files {present}")
    config = json.loads((root / PLAIN_CONFIG).read_text())
    declaration = config.get("quantization_config") or {}
    if declaration.get("quant_method") != "exl3" or declaration.get("per_module_metadata") != PLAIN_STORAGE:
        raise ValueError(f"config.json does not declare EXL3 with {PLAIN_STORAGE}")
    quantize = json.loads((root / PLAIN_QUANTIZE).read_text())
    for config_entry in (declaration, quantize):
        if config_entry.get("codebook", "mcg") not in mc_package.CODEBOOK_MULTIPLIERS:
            raise ValueError("unsupported EXL3 codebook in plain package")
    if "core_bits" in declaration or "core_bits" in quantize:
        raise ValueError("a plain package declares no core width")
    if declaration.get("native_quantization_config") != quantize.get("native_quantization_config"):
        raise ValueError("config.json and quantize_config.json disagree at native_quantization_config")
    storage = quantize.get("tensor_storage")
    if not isinstance(storage, dict) or not storage:
        raise ValueError("quantize_config.json has no tensor_storage")
    weight_map = json.loads((root / PLAIN_INDEX).read_text())["weight_map"]
    if {path.name for path in root.glob("*.safetensors")} != set(weight_map.values()):
        raise ValueError("the weight files differ from the index")
    extents = sourcing.SnapshotSource(root).inventory()
    if extents.keys() != weight_map.keys() or any(extents[name].file != weight_map[name] for name in weight_map):
        raise ValueError("the index differs from the safetensors headers")
    packed = {}
    for module, entry in storage.items():
        if not file_layout.is_expert(module):
            raise ValueError(f"a plain package quantizes routed experts only: {module}")
        if entry.get("quant_format") != "exl3" or not entry.get("stored_tensors"):
            raise ValueError(f"{module} is not an EXL3 storage record")
        for name, spec in entry["stored_tensors"].items():
            extent = extents.get(name)
            if not name.startswith(module + ".") or extent is None or name in packed:
                raise ValueError(f"{module} stored tensor {name} is missing, foreign or stored twice")
            if (DTYPE_CODES.get(spec.get("torch_dtype")), list(spec.get("shape", ()))) != \
                    (extent.dtype, list(extent.shape)):
                raise ValueError(f"{name} header {extent.dtype}{list(extent.shape)} differs from its storage record")
            packed[name] = module
    native = {name: extent for name, extent in extents.items() if name not in packed}
    if stray := sorted(name for name in native if name.endswith(PACKED)):
        raise ValueError(f"EXL3 tensors outside every storage record: {stray[:4]}")
    if kept := sorted(name for module in storage for name in (module + ".weight", *(module + s for s in SCALES))
                      if name in native):
        raise ValueError(f"quantized modules keep native tensors: {kept[:4]}")
    for name, extent in native.items():
        if extent.dtype == FP8 and sum(name.removesuffix(".weight") + s in native for s in SCALES) != 1:
            raise ValueError(f"native FP8 {name} needs exactly one block-scale companion")
        owner = scale_owner(name)
        if owner is not None and (owner not in native or native[owner].dtype != FP8):
            raise ValueError(f"block scale {name} has no native FP8 weight")
    if any(extent.dtype == FP8 for extent in native.values()) and not declaration.get("native_quantization_config"):
        raise ValueError("native FP8 tensors need the declared native_quantization_config")
    return Discovered(root, config, quantize, weight_map, storage, packed, native,
                      sum(extent.nbytes for extent in extents.values()))


def _pread(fd, offset, size):
    data = bytearray(size)
    view, done = memoryview(data), 0
    while done < size:
        got = os.preadv(fd, [view[done:]], offset + done)
        if got <= 0:
            raise ValueError("file is shorter than its tensor extents")
        done += got
    return data


def compare_source(discovered, source):
    """Every native tensor byte for byte against the source; every other source tensor a
    quantized module's weight or block scale. ``source`` is a ``SnapshotSource``."""
    inventory = source.inventory()
    dropped, compared, fds = dict(weights=0, scales=0), 0, {}
    for name in inventory:
        if name in discovered.native:
            continue
        module = _module_of(name)
        if module not in discovered.storage:
            raise ValueError(f"source tensor {name} is neither kept nor a quantized expert's")
        dropped["scales" if scale_owner(name) else "weights"] += 1
    if missing := sorted(module for module in discovered.storage if module + ".weight" not in inventory):
        raise ValueError(f"quantized modules without a source weight: {missing[:4]}")
    try:
        for name, extent in sorted(discovered.native.items(), key=lambda item: (item[1].file, item[1].offset)):
            origin = inventory.get(name)
            if origin is None or (origin.dtype, origin.shape) != (extent.dtype, extent.shape):
                raise ValueError(f"native {name} is not the source tensor of that dtype and shape")
            # One descriptor namespace per snapshot: a package file may share a source shard's name.
            ours, theirs = ("package", extent.file), ("source", origin.file)
            if ours not in fds:
                fds[ours] = os.open(discovered.root / extent.file, os.O_RDONLY)
            if theirs not in fds:
                fds[theirs] = source.open_file(origin.file)
            for start in range(0, extent.nbytes, COMPARE_BYTES):
                size = min(COMPARE_BYTES, extent.nbytes - start)
                if _pread(fds[ours], extent.offset + start, size) != _pread(fds[theirs], origin.offset + start, size):
                    raise ValueError(f"{name} differs from the source bytes at offset {start}")
            compared += extent.nbytes
    finally:
        for fd in fds.values():
            os.close(fd)
    return dict(native_tensors=len(discovered.native), native_bytes_compared=compared, comparison="exhaustive",
                dropped_expert_weights=dropped["weights"], dropped_expert_scales=dropped["scales"],
                source=dict(repo=source.repo, revision=source.revision))


def loader_view(entry):
    view = {key: entry[key] for key in STORAGE_KEYS if key in entry}
    view["stored_tensors"] = {name: (spec["torch_dtype"], list(spec["shape"]))
                              for name, spec in entry["stored_tensors"].items()}
    return view


def writer_agreement(discovered, document, codebook, view_config=lambda config: config):
    """The plain writer's metadata for the discovered inventory against the package's own.

    ``document`` is the source ``config.json``; ``codebook`` the registry
    plugin named by the package; ``view_config`` the adapter's family edits. Each storage record must be the one the writer
    builds from the module's geometry; the declarations must agree on every
    key the loader reads; the rest of ``config.json`` is the source's.
    """
    if codebook.name != discovered.codebook:
        raise ValueError(f"the package is {discovered.codebook}, not {codebook.name}")
    modules, storage = {}, {}
    for name, entry in discovered.storage.items():
        module = Module(name, entry["in_features"], entry["out_features"], (entry["bits_per_weight"],), expert=True)
        modules[name] = module
        storage[name] = storage_entry(codebook, module, entry["bits_per_weight"])
        if loader_view(storage[name]) != loader_view(entry):
            raise ValueError(f"{name}: the writer's storage record {loader_view(storage[name])} differs from "
                             f"the package's {loader_view(entry)}")
    # A mix declares its lower width, as the writer does; verify binds each record to the plan's width.
    widths = sorted({module.bits[0] for module in modules.values()})
    if not widths:
        raise ValueError("a plain package quantizes routed experts, and none are stored")
    files = plain_metadata(
        document, codebook, bits=widths[0], tensor_storage=storage,
        retained={name: dict(dtype=e.dtype, shape=list(e.shape)) for name, e in discovered.native.items()},
        provenance={}, module_include=[], weight_map=discovered.weight_map, total_size=discovered.payload,
        view_config=view_config)
    config, quantize = (json.loads(files[name]) for name in (PLAIN_CONFIG, PLAIN_QUANTIZE))
    expected, actual = config.pop("quantization_config"), dict(discovered.config)
    actual_declaration = actual.pop("quantization_config")
    if config != actual:
        raise ValueError("config.json differs from the source config outside quantization_config")
    if expected != actual_declaration:
        raise ValueError(f"the writer declares {expected}, the package {actual_declaration}")
    keys = (*expected, *QUANTIZE_KEYS)
    differ = [key for key in keys if quantize.get(key) != discovered.quantize.get(key)]
    differ += [key for key in OPTIONAL_KEYS
               if key in quantize and key in discovered.quantize and quantize[key] != discovered.quantize[key]]
    if differ:
        raise ValueError(f"quantize_config.json differs from the writer's at {differ}")
    if set(json.loads(files[PLAIN_INDEX])["weight_map"]) != set(discovered.packed) | set(discovered.native):
        raise ValueError("the writer's index differs from the discovered inventory")
    return dict(storage_records=len(storage), declaration=expected, quantize_keys=sorted(keys))


def ready(command, what):
    """Run one ``cuteafd plan --require-ready`` and refuse any plan that is not ready."""
    result = subprocess.run(command, capture_output=True, text=True, timeout=600)
    if result.returncode:
        raise ValueError(f"loader refused the {what}: {result.stderr.strip()[-2000:]}")
    parsed = json.loads(result.stdout)
    if (not parsed["fits"] or parsed["config_error"] or parsed["missing_shards"]
            or parsed["numerics_deviations"] or parsed.get("hints")):
        raise ValueError(f"the {what} is not ready: {result.stdout.strip()[-2000:]}")
    return dict(command=command, exit_code=result.returncode)


def loader(output, planner, arguments=()):
    """``cuteafd plan --require-ready`` once: a plain package has one view."""
    return ready([str(planner), "plan", str(output), *arguments, "--json", "--require-ready"], "plain package")


def check(package_root, source_root, *, planner=None, plan_arguments=()):
    """The authentic-package pilot: everything above on a published plain package."""
    from .fork import codebook as registry
    discovered = discover(package_root)
    source = sourcing.SnapshotSource(Path(source_root))
    layout = file_layout.audit(package_root)
    report = dict(package=str(package_root), discovered=discovered.summary(),
                  layout=dict(files=layout["files"], violations=len(layout["violations"]),
                              first_violations=layout["violations"][:4],
                              rule="advisory: audited on this existing package, which is checked as published "
                                   "and not regenerated; the plan enforces the rule on every package MCQ writes"),
                  source=compare_source(discovered, source),
                  writer=writer_agreement(discovered, json.loads((source.snapshot / PLAIN_CONFIG).read_text()),
                                          registry(discovered.codebook)),
                  loader="not run", status="loader-pending")
    if planner is not None:
        report["loader"] = loader(package_root, planner, plan_arguments)
        report["status"] = "passed"
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m quantization.mcq.plain", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", required=True, type=Path, help="the plain package snapshot")
    parser.add_argument("--source", required=True, type=Path, help="its pinned source snapshot")
    parser.add_argument("--planner", type=Path, help="the cuteafd binary for plan --require-ready")
    parser.add_argument("--plan-args", default="", help="layout arguments passed to cuteafd plan")
    parser.add_argument("--report", type=Path, help="also write the report here")
    args = parser.parse_args(argv)
    report = check(args.package, args.source, planner=args.planner, plan_arguments=shlex.split(args.plan_args))
    text = json.dumps(report, sort_keys=True)
    if args.report is not None:
        args.report.write_text(text + "\n")
    print(text, flush=True)


if __name__ == "__main__":
    main()
