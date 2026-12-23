"""Opt-in Ling routed class exports.

Spark EXL3 pairs m80 decode with m2752 warp-specialized BF16 prefill.
RTX EXL3 and FP8 retain their decode-only exports. The worklist lists
logical aliases. Each program carries an independent linked receipt.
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

CLASSES = ("once0-v1", "post10-v1")
FORMATS = ("exl3-k45-mul1", "fp8")
ROLES = ("spark", "rtx")
# The shared three-wave prefill unit (cuteafd-core EXL3_CAPACITIES).
PREFILL_CAPACITY = 2752


@dataclass(frozen=True)
class LingDecodeIdentity:
    format: str
    role: str
    world: int
    width: int
    activation_class: str
    prefill: bool = False

    def __post_init__(self):
        if type(self.prefill) is not bool or self.prefill and (self.format, self.role) != (FORMATS[0], "spark"):
            raise ValueError("Ling wide prefill programs are Spark EXL3 only")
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
        return PREFILL_CAPACITY if self.prefill else 80 if self.format == FORMATS[0] else 64

    @property
    def route_block(self):
        return 64 if self.prefill else 8

    @property
    def tile(self):
        if not self.prefill:
            return (64, 128, 64, 128)
        return (64, 256 if self.width % 256 == 0 else 192 if self.width % 192 == 0 else 128, 64, 256)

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
                    0 if self.once else 0x41200000,
                    policy="ling-prefill-v1" if self.prefill else "ling-fixed64-v1")

    def native_words(self):
        # EXL3 additive static query; world is an alias, not a kernel flag.
        # FP8 existing ABI7 info words include TP and ingress.
        if self.format == FORMATS[0]:
            return [1, 1, 1 if self.once else 2, 0 if self.once else 1,
                    0 if self.once else 0x41200000, self.width, int(not self.prefill), self.capacity]
        abi = 7 | 1 << 8 | (6 if self.once else 2) << 16 | 1 << 24
        return [abi, 4096, self.width, 512, 8, 1280, self.world, 7 if self.input == "wire" else 1,
                0 if self.once else 0x41200000, 1, 64] + [0] * 7 + [0x3f800000, 0]

    def exl3_options(self):
        # Only Spark registers wide prefill banks. For TP1/TP2 the same widths
        # use identical packed BF16 routing, class clamp and tile on SM120, so
        # qualify_ling3_mul1_prefill shares these options and sets compute separately.
        if self.format != FORMATS[0]:
            raise ValueError("not an EXL3 class")
        return dict(hidden=4096, intermediate=self.width, experts=512, topk=8, bits=(4, 5),
                    capacity=self.capacity, routing="packed", route_block=self.route_block, output_dtype="bf16",
                    tile=self.tile, activation=self.activation, swiglu_limit=self.limit, codebook="mul1",
                    warp_specialized=self.prefill, ws_dynamic_tiles=self.prefill)

    def fp8_options(self):
        if self.format != "fp8":
            raise ValueError("not an FP8 class")
        return dict(route="decode", max_rows=64, wire=self.input == "wire", prefill="auto",
                    row_addresses=False, core_only=False)


def worklist():
    return [LingDecodeIdentity(fmt, role, world, width, activation_class, prefill)
            for fmt in FORMATS for role in ROLES
            for world in range(1, 9 if role == "spark" else 3)
            for width in sorted({128 * (10 // world), 128 * ((10 + world - 1) // world)})
            for activation_class in CLASSES
            for prefill in ((False, True) if (fmt, role) == (FORMATS[0], "spark") else (False,))]


# Only the explicit comparison worker consumes these jobs. Never append
# them to a shipping placement/export registry or infer them from dimensions.
WORKER_EXPORTER = "ling3_decode_package.py"
WORKER_FLAGS = ("--format", "--role", "--world", "--width", "--activation-class", "--phase",
                "--fork-revision", "--source-tree-sha256")
PHASES = ("decode", "prefill")


def worker_args(identity: LingDecodeIdentity, revision: str, tree: str):
    if not re.fullmatch(r"[0-9a-f]{40}", revision) or not re.fullmatch(r"[0-9a-f]{64}", tree):
        raise ValueError("Ling worker requires exact fork and tree identity")
    values = (identity.format, identity.role, str(identity.world), str(identity.width),
              identity.activation_class, PHASES[identity.prefill], revision, tree)
    return [item for pair in zip(WORKER_FLAGS, values) for item in pair]


def parse_worker_args(args):
    if not isinstance(args, list) or len(args) != 2 * len(WORKER_FLAGS) or tuple(args[::2]) != WORKER_FLAGS:
        raise ValueError("Ling worker requires canonical explicit class arguments")
    fmt, role, world, width, cls, phase, revision, tree = args[1::2]
    if not all(isinstance(v, str) for v in args[1::2]):
        raise ValueError("Ling worker argument values must be strings")
    identity = LingDecodeIdentity(fmt, role, int(world), int(width), cls, phase == PHASES[1])
    if args != worker_args(identity, revision, tree):
        raise ValueError("noncanonical Ling worker identity")
    return identity, revision, tree


def worker_sms(identity):
    return 48 if identity.role == "spark" else 188


def candidate_root(path: Path):
    original = path.expanduser().absolute()
    resolved = original.resolve()
    forbidden = {"current", "placement-inputs", "v4-placement-inputs"}
    if forbidden.intersection(original.parts) or forbidden.intersection(resolved.parts):
        raise ValueError("Ling candidate cannot write placement-publication stores")
    return resolved


def candidate_worklist(output: Path, revision: str, tree: str, *,
                       format=None, role=None, world=None, width=None, activation_class=None, prefill=None):
    """One independent raw capture for each logical alias; planning has no writes."""
    root = candidate_root(output)
    filters = dict(format=format, role=role, world=world, width=width,
                   activation_class=activation_class, prefill=prefill)
    identities = [i for i in worklist()
                  if all(value is None or getattr(i, field) == value for field, value in filters.items())]
    if not identities:
        raise ValueError("Ling candidate filter matches no exact class")
    return [dict(exporter=WORKER_EXPORTER, args=worker_args(i, revision, tree),
                 output=str(root / "captures" / i.artifact_directory),
                 sms=worker_sms(i), role=i.role, program_records=True, host_admission=True)
            for i in identities]


def validate_worker_payload(payload):
    identity, revision, tree = parse_worker_args(payload["args"])
    if (payload.get("exporter") != WORKER_EXPORTER
            or payload.get("program_records") is not True or payload.get("host_admission") is not True
            or payload.get("role") != identity.role or payload.get("sms") != worker_sms(identity)
            or payload.get("catalog_only") or payload.get("selected_objects") is not None):
        raise ValueError("Ling capture requires an exact class, complete records and managed worker")
    output = Path(payload["output"])
    if not output.is_absolute() or candidate_root(output) != output:
        raise ValueError("Ling capture needs a canonical private output path")
    return identity, revision, tree


def require_candidate_source(root: Path, identity, revision: str, tree: str):
    """Preflight the pinned class source before compiler imports. The worker's
    normal _pinned_sparkinfer import independently verifies the actual tree."""
    lock = json.loads((root / "third_party/sparkinfer.lock.json").read_text())
    if lock.get("revision") != revision or lock.get("source_tree_sha256") != tree:
        raise ValueError("Ling worker pin/tree differs from explicit capture identity")
    source = root / "third_party/sparkinfer/b12x"
    import ast
    if identity.format == FORMATS[0]:
        module = ast.parse((source / "moe/_shared/kernels/w4a16/mixed_trellis.py").read_text())
        ready = any(isinstance(n, ast.FunctionDef) and n.name == "compile_mixed_trellis"
                    and any(a.arg == "ling_fixed64" for a in [*n.args.args, *n.args.kwonlyargs])
                    for n in module.body)
    else:
        module = ast.parse((source / "integration/cuteafd/fp8_moe.py").read_text())
        ready = any(isinstance(n, ast.FunctionDef) and n.name == "ling3_fp8_geometry" for n in module.body)
    if not ready:
        raise ValueError("Ling class native source is not present in the verified candidate pin")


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
    from package_fp8_moe_aot import bridge_source, program_decode_recipe, POINTERS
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
                         arithmetic_routes=program.geometry["arithmetic_routes"],
                         decode_recipe=program_decode_recipe(stem, program, stage / f"{stem}.o"))]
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
                        capacity=identity.capacity, decode_capacity=not identity.prefill, bits=[4, 5], codebook="mul1", tile=list(identity.tile),
                        compute=identity.compute, output_dtype="bf16", direct=False)
        if (any(manifest.get(k) != v for k, v in required.items())
                or manifest.get("activation", "silu") != identity.activation
                or "swiglu_limit" not in manifest or manifest["swiglu_limit"] != identity.limit
                or manifest.get("route_block", 8) != identity.route_block
                or any(manifest.get(v, False) is not identity.prefill for v in ("warp_specialized", "ws_dynamic_tiles"))
                or manifest.get("activations", "a16") != "a16" or "fitq_ws_a8" in manifest
                or any(manifest.get(v) for v in ("descriptor_rows", "row_addresses", "token_major_rotation",
                                                "wire_input", "input_format", "ws_input_stages"))):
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


# Stage B source-only closure. The linked envelope alone never enables
# loading, admission or publication; only a role kit built from it does.
LINK_RECEIPT_DIR = "LING-LINK-RECEIPT"
LINK_RECEIPT = "LING-LINKED-CLASS.json"


def _capture_bytes(root, name):
    path = root / name
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"Ling capture requires a regular private file: {name}")
    data = path.read_bytes()
    if not data:
        raise ValueError(f"Ling capture has an empty file: {name}")
    return data


def _sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _stable_hash(value):
    return _sha_bytes(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def _capture_helpers():
    import importlib.util
    root = Path(__file__).resolve().parents[3]
    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, root / path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    return (load("ling_capture_records", "scripts/build/kernel-records.py"),
            load("ling_capture_images", "scripts/qualify/deepseek_v41/inspect-cute-object.py"))


def _capture_info(payload):
    """Validate the complete class-visible raw capture; never import CUDA."""
    from package_exl3_aot import verify_object_target
    records_module, inspector = _capture_helpers()
    identity, revision, tree = validate_worker_payload(payload)
    capture = Path(payload["output"])
    raw = capture / "raw"
    context_name = "comparison-context.json"
    records_name = "program-records.json"
    context_bytes = _capture_bytes(capture, context_name)
    records_bytes = _capture_bytes(capture, records_name)
    context, records = json.loads(context_bytes), json.loads(records_bytes)
    expected_context = dict(exporter=WORKER_EXPORTER, args=payload["args"],
                            sparkinfer_revision=revision, source_tree_sha256=tree,
                            capability=identity.compute, sms=worker_sms(identity))
    if (context.get("cuda_initialized") is not False
            or any(context.get(k) != v for k, v in expected_context.items())):
        raise ValueError("Ling capture context differs from exact worker")
    global_inputs = records_module.job_global_inputs(context)
    checkout = Path(__file__).resolve().parents[3]
    export_sources = {str(p.relative_to(checkout)): digest(p)
                      for p in sorted((checkout / "python/tools/aot").glob("*.py"))}
    if (context["export_sources_sha256"] != export_sources
            or context["exporter_sha256"] != digest(Path(__file__).resolve())
            or context["comparison_script_sha256"] != digest(checkout / "scripts/build/compare-sm-exports.py")):
        raise ValueError("Ling capture does not match current exporter/worklist source")

    is_exl3 = identity.format == FORMATS[0]
    manifest_name = "v41_exl3.json" if is_exl3 else "ling-fp8-export.json"
    documents = {manifest_name: _capture_bytes(raw, manifest_name)}
    manifest = json.loads(documents[manifest_name])
    validate_export_descriptor(identity, manifest)
    if manifest.get("sparkinfer_revision") != revision:
        raise ValueError("Ling capture manifest revision mismatch")
    stems = ["v41_exl3_core", "v41_exl3_sum"] if is_exl3 else ["fp8moe_ling3_decode"]
    objects = manifest.get("objects", [])
    if [entry.get("label") for entry in objects] != stems:
        raise ValueError("Ling capture must contain exact core/epilogue objects")
    expected = {}
    raw_hashes = {}
    bridge = "v41_exl3_bridge.cc" if is_exl3 else "fp8moe_bridge.cc"
    raw_hashes[bridge] = _sha_bytes(_capture_bytes(raw, bridge))
    for stem, entry in zip(stems, objects):
        obj, header = stem + ".o", stem + ".h"
        abi = _sha_bytes(_capture_bytes(raw, header))
        if is_exl3 and entry.get("header_sha256") != abi:
            raise ValueError("Ling EXL3 manifest does not bind header")
        raw_hashes[header] = abi
        expected[obj] = (entry.get("object_sha256"), abi, None)

    libraries = {identity.library: [stem + ".o" for stem in stems]}
    if is_exl3:
        routes_name = "routes/v41_exl3_routes.json"
        lut_name = "trellis_lut.bin"
        documents[routes_name] = _capture_bytes(raw, routes_name)
        documents[lut_name] = _capture_bytes(raw, lut_name)
        if (manifest.get("requires_route_preparation") is not True
                or manifest.get("route_preparation") != dict(manifest=routes_name, sha256=_sha_bytes(documents[routes_name]))
                or manifest.get("trellis_lut") != dict(file=lut_name, bytes=len(documents[lut_name]), sha256=_sha_bytes(documents[lut_name]))):
            raise ValueError("Ling EXL3 manifest does not bind route preparation/LUT")
        route = json.loads(documents[routes_name])
        dims = dict(schema="cuteafd.v41-exl3-routes-aot.v1", sparkinfer_revision=revision,
                    compute=identity.compute, capacity=identity.capacity, topk=8, experts=512,
                    block_size=identity.route_block)
        if any(route.get(k) != v for k, v in dims.items()) or type(route.get("small_prefix")) is not bool:
            raise ValueError("Ling packed route geometry mismatch")
        stages = ["small_prefix", "sort"] if route["small_prefix"] else ["count", "prefix", "post_prefix", "sort"]
        if [obj.get("stage") for obj in route.get("objects", [])] != stages:
            raise ValueError("Ling packed route stage set mismatch")
        route_bridge = "routes/v41_exl3_routes.cc"
        raw_hashes[route_bridge] = _sha_bytes(_capture_bytes(raw, route_bridge))
        route_objects = []
        for stage, obj in zip(stages, route["objects"]):
            name, ptx = f"routes/{stage}.cubin", f"routes/{stage}.ptx"
            ir = _sha_bytes(_capture_bytes(raw, ptx))
            raw_hashes[ptx] = ir
            expected[name] = (obj.get("sha256"), None, ir)
            route_objects.append(name)
        libraries["routes/libv41_exl3_routes.so"] = route_objects

    expected_keys = {"raw/" + name for name in expected}
    actual_keys = {p.relative_to(capture).as_posix() for p in capture.rglob("*") if p.suffix in (".o", ".cubin")}
    if set(records) != expected_keys or actual_keys != expected_keys:
        raise ValueError("Ling capture has missing/extra object records")
    images = {}
    for name, (object_hash, abi, ptx_ir) in expected.items():
        blob = _capture_bytes(raw, name)
        record = records["raw/" + name]
        actual_hash = _sha_bytes(blob)
        values = [_sha_bytes(image) for _, image in inspector.cuda_images(blob)]
        verify_object_target(raw / name, identity.compute)
        key = record.get("compile_inputs")
        expected_key = dict(ir_sha256=record.get("ir_sha256"), target=identity.compute,
                            toolchain=context["toolchain"], environment=context["environment"],
                            abi_sha256=abi, build_kind=context["build_kind"], job_global_inputs=global_inputs)
        if (actual_hash != object_hash or record.get("object_sha256") != actual_hash
                or not values or record.get("cubin_sha256") != values
                or record.get("abi_sha256") != abi or key != expected_key
                or not _hash(record.get("ir_sha256")) or record.get("compile_key") != _stable_hash(key)
                or (ptx_ir is not None and (record.get("ir_kind") != "ptx" or record.get("ir_sha256") != ptx_ir))):
            raise ValueError(f"Ling capture object/ABI/compile identity mismatch: {name}")
        raw_hashes[name] = actual_hash
        images[name] = values
    raw_hashes.update({name: _sha_bytes(data) for name, data in documents.items()})
    return dict(identity=identity, revision=revision, tree=tree, raw=raw, documents=documents,
                records=records, context_bytes=context_bytes, records_bytes=records_bytes,
                raw_hashes=raw_hashes, images=images, libraries=libraries, stems=stems)


def _link_plan(payload, package_root, args, info):
    from package_exl3_aot import variant_link_commands
    from package_fp8_moe_aot import variant_link_command
    root = candidate_root(package_root)
    capture = Path(payload["output"])
    if root == capture or root.is_relative_to(capture) or capture.is_relative_to(root):
        raise ValueError("Ling capture and package roots must be disjoint")
    identity, raw = info["identity"], info["raw"]
    destination = root / identity.artifact_directory
    if destination.resolve() != destination:
        raise ValueError("Ling link target cannot be a symlink")
    commands = (variant_link_commands(args, raw, destination, True)
                if identity.format == FORMATS[0]
                else [variant_link_command(args, raw, raw, destination / identity.library, info["stems"])])
    return dict(destination=str(destination), commands=commands,
                copy_files={name: str(raw / name) for name in info["documents"]},
                capture_files=info["raw_hashes"],
                context_sha256=_sha_bytes(info["context_bytes"]),
                records_sha256=_sha_bytes(info["records_bytes"]))


def prepare_link(payload, package_root: Path, args):
    """Pure plan, not an exporter or linker invocation. One exact private alias."""
    return _link_plan(payload, package_root, args, _capture_info(payload))


def seal_link_receipt(payload, package_root: Path, args, plan):
    """Bind full captures and linked bytes after an explicitly authorized link.

    This validates actual embedded images and files, not execution/correctness,
    and confers no runtime authority until publish_kit lists the bank.
    """
    from collections import Counter
    from package_exl3_aot import verify_object_target
    info = _capture_info(payload)
    if plan != _link_plan(payload, package_root, args, info):
        raise ValueError("Ling capture or link plan changed")
    _, inspector = _capture_helpers()
    identity = info["identity"]
    directory = Path(plan["destination"])
    if (directory / LINK_RECEIPT_DIR).exists():
        raise FileExistsError(directory / LINK_RECEIPT_DIR)
    actual = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file() or p.is_symlink()}
    if actual != set(info["libraries"]) | set(info["documents"]):
        raise ValueError("Ling linked package contains missing or unexpected files")
    files = {}
    for name, source in info["documents"].items():
        if _capture_bytes(directory, name) != source:
            raise ValueError(f"Ling installed document differs from raw capture: {name}")
        files[name] = _sha_bytes(source)
    for name, objects in info["libraries"].items():
        blob = _capture_bytes(directory, name)
        verify_object_target(directory / name, identity.compute)
        actual = Counter(_sha_bytes(image) for _, image in inspector.cuda_images(blob))
        expected = Counter(image for obj in objects for image in info["images"][obj])
        if actual != expected:
            raise ValueError(f"Ling linked CUDA images differ from capture: {name}")
        files[name] = _sha_bytes(blob)
    receipt = dict(schema=LINKED_CAPTURE_SCHEMA, identity=identity.identity(),
                   fork_revision=info["revision"], source_tree_sha256=info["tree"],
                   native_words=identity.native_words(), native_execution_verified=False,
                   files=files, raw_files=info["raw_hashes"], context_sha256=plan["context_sha256"],
                   records_sha256=plan["records_sha256"], link_commands=plan["commands"],
                   objects=sorted(info["records"]))
    target = directory / LINK_RECEIPT_DIR
    with tempfile.TemporaryDirectory(prefix=".ling-link-receipt-", dir=directory) as temporary:
        stage = Path(temporary) / LINK_RECEIPT_DIR
        stage.mkdir()
        (stage / "LING-CONTEXT.json").write_bytes(info["context_bytes"])
        (stage / "LING-PROGRAMS.json").write_bytes(info["records_bytes"])
        (stage / LINK_RECEIPT).write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
        os.rename(stage, target)
    return receipt


# Role kit: the manifest the Rust reader (cuteafd-loader families/ling3/kit.rs)
# authenticates. Keyed by fork, tree, role and bank key, never by rank.
KIT_SCHEMA = "cuteafd.ling3-kit.v1"
KIT_FILE = "kit.json"
LINKED_CAPTURE_SCHEMA = "cuteafd.ling3-linked-capture.v1"
LINK_CONTEXT = "LING-CONTEXT.json"
LINK_RECORDS = "LING-PROGRAMS.json"
ENVELOPE = tuple(f"{LINK_RECEIPT_DIR}/{name}" for name in (LINK_RECEIPT, LINK_CONTEXT, LINK_RECORDS))


def bank_files(identity: LingDecodeIdentity):
    """Every file one installed bank directory holds, exactly."""
    files = {identity.library, *ENVELOPE}
    if identity.format == FORMATS[0]:
        files |= {"v41_exl3.json", "routes/libv41_exl3_routes.so", "routes/v41_exl3_routes.json", "trellis_lut.bin"}
    else:
        files.add("ling-fp8-export.json")
    return files


def kit_entry(identity: LingDecodeIdentity, files):
    return dict(key=dict(format=identity.format, role=identity.role, world=identity.world,
                         width=identity.width, activation_class=identity.activation_class),
                directory=identity.artifact_directory, identity=identity.identity(),
                native_words=identity.native_words(), files=dict(sorted(files.items())))


def kit_document(role: str, fork_revision: str, source_tree_sha256: str, entries):
    if role not in ROLES or not re.fullmatch(r"[0-9a-f]{40}", fork_revision) or not _hash(source_tree_sha256):
        raise ValueError("Ling kit requires a role and exact fork and tree identity")
    banks = sorted(entries, key=lambda entry: entry["directory"])
    if len({entry["directory"] for entry in banks}) != len(banks):
        raise ValueError("Ling kit lists a bank twice")
    # v1 stores one receipt per directory. Multiple capacities repeat the class
    # key, preserving existing decode receipts and their canonical digests.
    decode = {entry["directory"] for entry in banks if entry["identity"]["capacity"] == 80}
    for entry in banks:
        if entry["identity"]["capacity"] > 80 and entry["directory"].rsplit("/", 1)[0] + "/m80" not in decode:
            raise ValueError("Ling Spark prefill bank lacks its m80 decode program")
    return dict(schema=KIT_SCHEMA, role=role, fork_revision=fork_revision,
                source_tree_sha256=source_tree_sha256, banks=banks)


def kit_digest(kit):
    """Same canonical digest as the Rust reader's canonical_sha256."""
    return _stable_hash(kit)


def _installed_files(directory: Path):
    files = set()
    for path in directory.rglob("*"):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError(f"Ling bank holds a symlink or special file: {path}")
        if path.is_file():
            files.add(path.relative_to(directory).as_posix())
    return files


def _sealed_bank_files(root: Path, identity: LingDecodeIdentity, revision: str, tree: str):
    """The files table of one sealed bank, checked against its linked receipt."""
    directory = root / identity.artifact_directory
    if directory.resolve() != directory or not directory.is_dir():
        raise ValueError(f"Ling bank is missing or not a private directory: {identity.artifact_directory}")
    installed = _installed_files(directory)
    receipt_bytes = _capture_bytes(directory, ENVELOPE[0])
    receipt = json.loads(receipt_bytes)
    if (receipt.get("schema") != LINKED_CAPTURE_SCHEMA or receipt.get("identity") != identity.identity()
            or receipt.get("native_words") != identity.native_words()
            or receipt.get("fork_revision") != revision or receipt.get("source_tree_sha256") != tree):
        raise ValueError(f"Ling linked receipt has another class, fork or tree: {identity.artifact_directory}")
    linked = receipt.get("files")
    if not isinstance(linked, dict) or set(linked) | set(ENVELOPE) != bank_files(identity) or set(ENVELOPE) & set(linked):
        raise ValueError(f"Ling linked receipt does not list the exact bank files: {identity.artifact_directory}")
    if installed != bank_files(identity):
        raise ValueError(f"Ling bank has missing or unlisted files: {identity.artifact_directory}: "
                         f"missing {sorted(bank_files(identity) - installed)}, unlisted {sorted(installed - bank_files(identity))}")
    files = {name: _sha_bytes(_capture_bytes(directory, name)) for name in sorted(installed)}
    if (any(files[name] != sha for name, sha in linked.items())
            or files[ENVELOPE[1]] != receipt.get("context_sha256")
            or files[ENVELOPE[2]] != receipt.get("records_sha256")):
        raise ValueError(f"Ling installed bytes differ from the linked receipt: {identity.artifact_directory}")
    records = json.loads(_capture_bytes(directory, ENVELOPE[2]))
    if not isinstance(records, dict) or sorted(records) != receipt.get("objects"):
        raise ValueError(f"Ling linked receipt objects differ from its records: {identity.artifact_directory}")
    return files


def publish_kit(role: str, package_root: Path, identities):
    """Emit ling3/<role>/kit.json for exactly these sealed banks, once.

    package_root is the private ling3 root seal_link_receipt installed into.
    Every listed bank must be sealed at the pinned fork and tree, and every
    installed bank directory of this role must be listed. The kit is staged
    and linked into place, so an existing kit is never overwritten.
    """
    if role not in ROLES:
        raise ValueError("unknown Ling kit role")
    root = candidate_root(Path(package_root))
    identities = list(identities)
    if (not identities or len(set(identities)) != len(identities)
            or any(not isinstance(i, LingDecodeIdentity) or i.role != role for i in identities)):
        raise ValueError("Ling kit requires distinct banks of its own role")
    lock = json.loads((Path(__file__).resolve().parents[3] / "third_party/sparkinfer.lock.json").read_text())
    revision, tree = lock["revision"], lock["source_tree_sha256"]
    listed = {i.directory for i in identities}
    for directory in listed:
        programs = {i.artifact_directory for i in identities if i.directory == directory}
        if directory not in programs and (not (root / directory).is_dir()
                or {f"{directory}/{p.name}" for p in (root / directory).iterdir()} != programs):
            raise ValueError(f"Ling EXL3 program inventory mismatch: {directory}")
    for fmt_root in ("exl3-ling3-k45-mul1", "fp8-ling3"):
        base = root / fmt_root / role
        if base.is_dir():
            unlisted = sorted(f"{fmt_root}/{role}/{p.name}" for p in base.iterdir()
                              if f"{fmt_root}/{role}/{p.name}" not in listed)
            if unlisted:
                raise ValueError(f"Ling kit omits installed banks: {unlisted}")
    kit = kit_document(role, revision, tree,
                       [kit_entry(i, _sealed_bank_files(root, i, revision, tree)) for i in identities])
    target = root / role / KIT_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    with tempfile.NamedTemporaryFile("w", dir=target.parent, prefix=".kit-", suffix=".json", delete=False) as stage:
        stage.write(json.dumps(kit, sort_keys=True, indent=2) + "\n")
        stage.flush()
        os.fchmod(stage.fileno(), 0o644)
        os.fsync(stage.fileno())
    try:
        os.link(stage.name, target)  # atomic, and refuses an existing kit
    finally:
        os.unlink(stage.name)
    return kit, kit_digest(kit)
