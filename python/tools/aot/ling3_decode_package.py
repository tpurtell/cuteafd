"""Opt-in Ling routed decode class exports, never part of legacy registries.

Only physical m80 EXL3 and m64 FP8 decode are described here. Prefill and
core/reply/segment producers are separate qualification work, not inferred
from this receipt. The worklist lists aliases, not claims of binary dedup.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

SCHEMA = "cuteafd.ling3-decode-class.v1"
RECEIPT_DIR = "LING-RECEIPT"
RECEIPT = "LING-CLASS.json"
CLASSES = ("once0-v1", "post10-v1")
FORMATS = ("exl3-k45-mul1", "fp8")
ROLES = ("spark", "rtx")


@dataclass(frozen=True)
class LingDecodeIdentity:
    format: str
    role: str
    world: int
    width: int
    activation_class: str

    def __post_init__(self):
        if (self.format not in FORMATS or self.role not in ROLES
                or self.activation_class not in CLASSES
                or type(self.world) is not int
                or not 1 <= self.world <= (8 if self.role == "spark" else 2)):
            raise ValueError("unsupported Ling decode class identity")
        widths = {128 * (10 // self.world), 128 * ((10 + self.world - 1) // self.world)}
        if type(self.width) is not int or self.width not in widths:
            raise ValueError("Ling exact width does not belong to this world")

    @property
    def capacity(self):
        return 80 if self.format == FORMATS[0] else 64

    @property
    def compute(self):
        return [12, 1 if self.role == "spark" else 0]

    @property
    def once(self):
        return self.activation_class == CLASSES[0]

    @property
    def limit(self):
        return None if self.once and self.format == FORMATS[0] else 0.0 if self.once else 10.0

    @property
    def activation(self):
        if self.format == FORMATS[0]:
            return "silu" if self.once else "silu_post_clamp"
        return "silu_fp32_once" if self.once else "silu_post_clamp_fp32_product"

    @property
    def input(self):
        return "wire" if self.format == "fp8" and self.role == "spark" else "bf16"

    @property
    def directory(self):
        root = "exl3-ling3-k45-mul1" if self.format == FORMATS[0] else "fp8-ling3"
        return f"{root}/{self.role}/tp{self.world}-w{self.width}-{self.activation_class}"

    @property
    def artifact_directory(self):
        return f"{self.directory}/m{self.capacity}" if self.format == FORMATS[0] else self.directory

    @property
    def library(self):
        return "libcuteafd_exl3.so" if self.format == FORMATS[0] else "libcuteafd_fp8moe.so"

    def identity(self):
        return dict(format=self.format, role=self.role, world=self.world, width=self.width,
                    activation_class=self.activation_class, capacity=self.capacity,
                    compute=self.compute, input=self.input, projection="bf16",
                    activation=self.activation, limit_bits=None if self.limit is None else
                    0 if self.once else 0x41200000, policy="ling-fixed64-v1")

    def native_words(self):
        # EXL3 additive static query; world is an alias, not a kernel flag.
        # FP8 existing ABI7 info words include TP and ingress.
        if self.format == FORMATS[0]:
            return [1, 1, 1 if self.once else 2, 0 if self.once else 1,
                    0 if self.once else 0x41200000, self.width, 1, self.capacity]
        abi = 7 | 1 << 8 | (6 if self.once else 2) << 16 | 1 << 24
        return [abi, 4096, self.width, 512, 8, 1280, self.world, 7 if self.input == "wire" else 1,
                0 if self.once else 0x41200000, 1, 64] + [0] * 7 + [0x3f800000, 0]

    def exl3_options(self):
        if self.format != FORMATS[0]:
            raise ValueError("not an EXL3 class")
        return dict(hidden=4096, intermediate=self.width, experts=512, topk=8, bits=(4, 5),
                    capacity=80, routing="packed", route_block=8, output_dtype="bf16",
                    tile=(64, 128, 64, 128), activation=self.activation, swiglu_limit=self.limit,
                    codebook="mul1")

    def fp8_options(self):
        if self.format != "fp8":
            raise ValueError("not an FP8 class")
        return dict(route="decode", max_rows=64, wire=self.input == "wire", prefill="auto",
                    row_addresses=False, core_only=False)


def worklist():
    return [LingDecodeIdentity(fmt, role, world, width, activation_class)
            for fmt in FORMATS for role in ROLES
            for world in range(1, 9 if role == "spark" else 3)
            for width in sorted({128 * (10 // world), 128 * ((10 + world - 1) // world)})
            for activation_class in CLASSES]


def export_exl3_decode(identity: LingDecodeIdentity, output: Path):
    """Explicit entry only; caller supplies qualified AOT environment/pin."""
    from export_b12x_exl3_aot import export
    return export(output, **identity.exl3_options(), ling_identity=identity)


def compile_fp8_decode(identity: LingDecodeIdentity):
    """Compile the single-class fixed capacity, not generic auto or reply."""
    from b12x.integration.cuteafd.fp8_moe import (
        ling3_fp8_geometry, compile_fp8_moe_aot, fp8_moe_scratch_bytes)
    from package_fp8_moe_aot import with_width, info_words
    options = identity.fp8_options()
    g = with_width(ling3_fp8_geometry(limit=identity.limit).with_tp(identity.world), identity.width)
    if not g.ling_fixed64 or info_words(g, [64], options["wire"]) != identity.native_words():
        raise ValueError("Ling FP8 native class metadata mismatch")
    program = compile_fp8_moe_aot(g, **options)
    scratch = fp8_moe_scratch_bytes(g, "decode", 64, options["wire"], "auto")
    return program, scratch, identity.native_words()


def export_fp8_decode(identity: LingDecodeIdentity, output: Path):
    """Export exactly one m64 program plus its existing ABI7 bridge source."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
    import _pinned_sparkinfer
    from b12x._lib.aot_target import describe_target
    props = describe_target(tuple(identity.compute))
    from b12x.integration.cuteafd import exportable_compilation, validate_exported_header
    from package_fp8_moe_aot import bridge_source, POINTERS
    import torch
    if [props.major, props.minor] != identity.compute:
        raise ValueError("Ling FP8 target does not match package role")
    if torch.cuda.is_initialized():
        raise RuntimeError("Ling FP8 offline target has initialized CUDA")
    output.mkdir(parents=True, exist_ok=False)
    try:
        # The recorder sees final artifact paths. This directory is owned by
        # this invocation only; failure removes only this newly created output.
        stage = output
        stem = "fp8moe_ling3_decode"
        with exportable_compilation():
            program, scratch, words = compile_fp8_decode(identity)
        program.export_to_c(str(stage), stem, "cuteafd_" + stem)
        checked = validate_exported_header(program, stage / f"{stem}.h", "cuteafd_" + stem)
        if checked["argument_count"] != POINTERS + 2:
            raise ValueError("Ling FP8 unexpected exported header arity")
        if (program.geometry["arithmetic_routes"] != [{"end_rows": 64, "route_id": 1}]
                or program.geometry["weight_read_grouping"] != {"contract": "exact_grouping",
                    "segments": [{"end_rows": 64, "group_rows": 64}]}):
            raise ValueError("Ling FP8 compile did not emit the static decode grouping")
        programs = [dict(stem=stem, capacity=64, entry=checked["symbol"], form="auto",
                         scratch=scratch, segmented=False, core_only=False,
                         weight_read_grouping=program.geometry["weight_read_grouping"],
                         arithmetic_routes=program.geometry["arithmetic_routes"])]
        (stage / "fp8moe_bridge.cc").write_text(bridge_source(programs, words))
        manifest = dict(ling_class=identity.identity(), sparkinfer_revision=_pinned_sparkinfer.REVISION,
                        objects=[dict(label=stem, object_sha256=digest(stage / f"{stem}.o"))],
                        native_words=words, arithmetic_routes=program.geometry["arithmetic_routes"],
                        weight_read_grouping=program.geometry["weight_read_grouping"])
        (stage / "ling-fp8-export.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if torch.cuda.is_initialized():
            raise RuntimeError("Ling FP8 offline export initialized CUDA")
        validate_export_descriptor(identity, manifest)
        return manifest
    except BaseException as original:
        try:
            shutil.rmtree(output)
        except BaseException as cleanup:
            # Cleanup is best-effort: preserve the compiler/export traceback.
            original.add_note(f"Ling FP8 output cleanup failed for {output}: {cleanup!r}")
        raise


def validate_export_descriptor(identity: LingDecodeIdentity, manifest: dict):
    if manifest.get("ling_class") != identity.identity():
        raise ValueError("Ling emitted class descriptor mismatch")
    if identity.format == FORMATS[0]:
        required = dict(hidden=4096, intermediate=identity.width, experts=512, top_k=8,
                        capacity=80, bits=[4, 5], codebook="mul1", tile=[64, 128, 64, 128],
                        compute=identity.compute, output_dtype="bf16", direct=False)
        if (any(manifest.get(k) != v for k, v in required.items())
                or manifest.get("activation", "silu") != identity.activation
                or "swiglu_limit" not in manifest or manifest["swiglu_limit"] != identity.limit
                or manifest.get("route_block", 8) != 8
                or any(manifest.get(v) for v in ("warp_specialized", "descriptor_rows", "row_addresses",
                                                "token_major_rotation", "wire_input"))):
            raise ValueError("Ling EXL3 emitted native geometry/activation mismatch")
    elif (manifest.get("native_words") != identity.native_words()
            or manifest.get("arithmetic_routes") != [{"end_rows": 64, "route_id": 1}]
            or manifest.get("weight_read_grouping") != {"contract": "exact_grouping",
                "segments": [{"end_rows": 64, "group_rows": 64}]}):
        raise ValueError("Ling FP8 emitted native geometry/activation mismatch")


def digest(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _hash(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def seal_receipt(identity: LingDecodeIdentity, directory: Path, *, fork_revision: str,
                 program_records: Path, core_object: Path, record_key: str,
                 export_manifest: Path):
    """Finalize after link by checking actual core object against kernel-records.

    The caller must supply the export identity emitted by the opted-in compiler
    adapter, the actual kernel-records capture, and the installed library.
    The trusted external receipt digest is published only after qualification.
    """
    export_bytes = export_manifest.read_bytes()
    emitted = json.loads(export_bytes)
    validate_export_descriptor(identity, emitted)
    if emitted.get("sparkinfer_revision") != fork_revision:
        raise ValueError("Ling exported revision differs from requested identity")
    if not re.fullmatch(r"[0-9a-f]{40}", fork_revision):
        raise ValueError("missing exact fork revision")
    records_bytes = program_records.read_bytes()
    records = json.loads(records_bytes)
    record = records[record_key]
    object_hash = digest(core_object)
    label = "v41_exl3_core" if identity.format == FORMATS[0] else "fp8moe_ling3_decode"
    if core_object.name != label + ".o" or Path(record_key).name != core_object.name:
        raise ValueError("Ling receipt must name the actual core object")
    if not any(entry.get("label") == label and entry.get("object_sha256") == object_hash
               for entry in emitted.get("objects", [])):
        raise ValueError("Ling emitted manifest does not bind actual core object")
    cubins = record.get("cubin_sha256")
    inputs = record.get("compile_inputs")
    if (record.get("object_sha256") != object_hash or not isinstance(cubins, list)
            or not cubins or not all(_hash(v) for v in cubins)
            or not _hash(record.get("compile_key")) or not _hash(record.get("abi_sha256"))
            or not isinstance(inputs, dict) or inputs.get("target") != identity.compute
            or inputs.get("abi_sha256") != record["abi_sha256"]
            or hashlib.sha256(json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode()).hexdigest() != record["compile_key"]
            or digest(core_object.with_suffix(".h")) != record["abi_sha256"]):
        raise ValueError("Ling kernel-records receipt does not attest actual core object")
    library = directory / identity.library
    library_bytes = library.read_bytes()
    if not library_bytes:
        raise ValueError("missing linked Ling library")
    receipt = dict(schema=SCHEMA, identity=identity.identity(), fork_revision=fork_revision,
                   native_words=identity.native_words(), library=identity.library,
                   library_sha256=hashlib.sha256(library_bytes).hexdigest(),
                   records_sha256=hashlib.sha256(records_bytes).hexdigest(),
                   export_manifest_sha256=hashlib.sha256(export_bytes).hexdigest(), record_key=record_key, object_sha256=object_hash, cubin_sha256=cubins,
                   compile_key=record["compile_key"], abi_sha256=record["abi_sha256"])
    # Publish one complete envelope. The existing linked library remains
    # outside this directory; its exact digest is verified before any query.
    # Nonempty committed envelopes cannot be overwritten by directory rename.
    target = directory / RECEIPT_DIR
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(prefix=".ling-receipt-", dir=directory) as temporary:
        stage = Path(temporary) / RECEIPT_DIR
        stage.mkdir()
        (stage / "LING-EXPORT.json").write_bytes(export_bytes)
        (stage / "LING-PROGRAMS.json").write_bytes(records_bytes)
        (stage / RECEIPT).write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
        os.rename(stage, target)
    return receipt
