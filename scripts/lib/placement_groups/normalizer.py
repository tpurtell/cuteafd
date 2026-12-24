"""Turn catalog inputs and measured worker output into reusable group fragments."""
from __future__ import annotations

from collections import defaultdict
import hashlib
from itertools import groupby
import json
import math
from pathlib import Path
import struct

from .catalog import V41, _job
from .identity import canonical, hexdigest, parse, relative


def payload(value):
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()


def _labels(entry):
    name = entry["name"]
    if not name or name.startswith("kimi_pmul1x_k1p5_"):
        raise ValueError("reserved or empty generic program")
    if "labels" in entry:
        # A catalog pass knows the ordered object labels before constructing kernels.
        if (set(entry) - {"name", "labels", "family", "op"}
                or entry["labels"] not in ([name], [f"{name}_sm170", f"{name}_sm188"])):
            raise ValueError("invalid catalog labels or measured fields in catalog-only program")
        return [(label + ".o", None) for label in entry["labels"]]
    cards = entry.get("card_plans")
    if "card_plans" not in entry:
        return [(entry.get("object_file", name + ".o"), entry)]
    if (not isinstance(cards, list)
            or [[p["sm_count"], p["label"]] for p in cards] != [[n, f"{name}_sm{n}"] for n in (170, 188)]
            or any(type(p["sm_count"]) is not int for p in cards)):
        raise ValueError("split or reordered card plans")
    return [(p["label"] + ".o", p) for p in cards]


def _recipe_value(value):
    # Family manifests contain fractional model constants. Preserve exact IEEE
    # bits across Python and Rust while keeping the key domain integer-only.
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("nonfinite catalog constant")
        return {"$f64": struct.pack(">d", value).hex()}
    if isinstance(value, dict):
        if "$f64" in value:
            raise ValueError("reserved catalog key")
        return {k: _recipe_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_recipe_value(v) for v in value]
    return value


def recipe(fragment, exporter, args):
    """Bind the checked-in worker command and catalog projection before compilation."""
    if ("/" in relative(exporter) or not isinstance(args, list)
            or any(not isinstance(arg, str) or "\0" in arg for arg in args)):
        raise ValueError("invalid generic worker command")
    programs = [{"name": entry["name"], "labels": [name.removesuffix(".o") for name, _ in _labels(entry)]}
                for entry in fragment["programs"]]
    projection = _recipe_value(dict(families=fragment["families"],
                                    family_capacities=fragment["family_capacities"], programs=programs))
    return dict(exporter=exporter, args=list(args), projection=projection)


def measured_records(fragment, records):
    """Bind each local program to the ordered, measured labels before sealing."""
    result = {}
    for entry in fragment["programs"]:
        for label, plan in _labels(entry):
            if plan is None:
                raise ValueError("catalog-only entry lacks measured output")
            if label in result or label not in records:
                raise ValueError(f"missing or duplicate label {label}")
            record = result[label] = records[label]
            metadata = {k: v for k, v in entry.items() if k not in ("object_sha256", "card_plans")}
            metadata["plan"] = plan
            scratch = {str(entry["capacity_rows"]): plan["scratch_bytes_at_capacity"]}
            if (record["object_sha256"] != hexdigest(plan["object_sha256"], 64)
                    or record["family"] != entry["family"]
                    or canonical(record["scratch_bytes_at_capacity"]) != canonical(scratch)
                    or json.dumps(record["planner_metadata"], sort_keys=True) != json.dumps(metadata, sort_keys=True)):
                raise ValueError(f"{label}: measured plan differs from fragment")
    return result


def _no_pin(data, revision, tree):
    if hexdigest(revision, 40)[:12].encode() in data or hexdigest(tree, 64).encode() in data:
        raise ValueError("fork identity outside declared slot")
    return data


def split(scope, manifest, revision, tree, dense=None):
    """Keep original ordinals only in the assembly layout, outside reusable fragments."""
    if (canonical([manifest["schema"], manifest["capability"]]) != b"[1,[12,0]]"
            or manifest["sparkinfer_revision"] != revision
            or set(manifest) != {"schema", "capability", "sparkinfer_revision", "programs",
                                 "families", "family_capacities", "capacities"}):
        raise ValueError("unexpected generic catalog header")
    jobs = defaultdict(lambda: dict(families={}, family_capacities={}, programs=[]))
    first, labels, names = {}, set(), set()
    sequence = []
    for entry in manifest["programs"]:
        name = _job(entry, scope)
        for label, _ in _labels(entry):
            if label in labels:
                raise ValueError(f"duplicate generic label {label}")
            labels.add(label)
        if entry["name"] in names:
            raise ValueError("duplicate program")
        names.add(entry["name"])
        first.setdefault(entry["family"], name)
        jobs[name]["programs"].append(entry)
        sequence.append(name)
    if not sequence:
        raise ValueError("empty generic catalog")
    if "dense_trellis_k6" in first:
        header = manifest["families"]["dense_trellis_k6"]
        if not dense or any(canonical(header[k]) != canonical(v) for k, v in dense.items()):
            raise ValueError("dense catalog differs from the shared recipe")
        prefix = "dense_trellis_k6_"
        stated, present = dense.get("v41_programs", []), {name for name in names if name.startswith(prefix + "v41_")}
        if header.get("v41_programs", []) != stated or present != {prefix + name for name in stated}:
            raise ValueError("V4.1's dense programs differ from the shared recipe")
        stated_mul1, present_mul1 = (
            dense.get("mul1_programs", []),
            {name for name in names if name.startswith(prefix + "mul1_")},
        )
        if header.get("mul1_programs", []) != stated_mul1 or present_mul1 != {prefix + name for name in stated_mul1}:
            raise ValueError("MUL1 fused dense programs differ from the shared recipe")
        static = dense.get("static_row_policies", [])
        if bool(static) != ("ergo" in dense["architectures"]) or header.get("static_row_policies", []) != static:
            raise ValueError("Ergo static policies differ from the shared recipe")
        for row in [*dense["row_policies"], *static]:
            for field in ("native_program", "native_input", "output_program", "input_mix_program", "a8_program",
                          "a8_input_program", "fused_program", "fused_f32_program", "a8_decode_input", "a8_decode_program"):
                if field in row and prefix + row[field] not in names:
                    raise ValueError(f"missing dense program {row[field]}")
        for stack in dense.get("a8_decode_stacks", []):
            # The engine runs one more program behind this stack (`a8_stack.rs`, `declared_programs`).
            joined = ["qwen4moe_shared_act_joined"] if stack["stack"] == "shared_gate_up" else []
            for program in [stack["input_program"], stack["core_program"], stack["output_program"], *joined]:
                if prefix + program not in names:
                    raise ValueError(f"missing dense program {program}")
    layout = dict(capacities=manifest["capacities"], runs=[[k, len(list(g))] for k, g in groupby(sequence)])
    for field in ("families", "family_capacities"):
        layout[field] = list(manifest[field])
        for family, value in manifest[field].items():
            if family == "kimi_bms_candidate":
                if value["source_tree_sha256"] != tree:
                    raise ValueError("incorrect Kimi candidate pin")
                value = {**value, "source_tree_sha256": None}
                job = first["kimik3"]
            else:
                # Nano uses the geometry as its two header keys, but every
                # worklist item carries the model family.
                program_family = "nemochonk" if family == "nemochonk_nano" else family
                if program_family not in first:
                    raise ValueError(f"missing generic programs for {family}")
                job = first[program_family]
            jobs[job][field][family] = value
    fragments = {name: _no_pin(payload(data), revision, tree) for name, data in jobs.items()}
    return layout, fragments


def _route(path, metadata):
    link = metadata.get("route_preparation")
    if not link:
        return None
    if not path.endswith("/v41_exl3.json") or link["manifest"] != "routes/v41_exl3_routes.json":
        raise ValueError("unexpected EXL3 route path")
    return path.rsplit("/", 1)[0] + "/" + link["manifest"]


def package_fragments(files, revision, tree):
    """Normalize only declared provenance fields. Route bytes are needed to restamp EXL3."""
    result = {}
    for name, data in files.items():
        document = parse(data)
        if name != "manifest.json":
            if document.get("sparkinfer_revision") != revision:
                raise ValueError("package pin differs")
            document["sparkinfer_revision"] = None
        route = _route(name, document)
        if route:
            link = document["route_preparation"]
            if link["sha256"] != hashlib.sha256(files[route]).hexdigest():
                raise ValueError("EXL3 route digest differs")
            link["sha256"] = None
        result[relative(name)] = _no_pin(payload(document), revision, tree)
    return result


def _exl3_inventory(docs, records):
    found = set()
    for path, manifest in docs.items():
        routes = path.endswith("/v41_exl3_routes.json")
        objects = manifest.get("objects")
        if not isinstance(objects, list) or not objects:
            raise ValueError(f"empty EXL3 object inventory in {path}")
        for obj in objects:
            stem = relative(obj["stage" if routes else "label"])
            label = path.rsplit("/", 1)[0] + "/" + stem + (".cubin" if routes else ".o")
            if "/" in stem or label in found or label not in records:
                raise ValueError(f"unexpected or duplicate EXL3 object {label}")
            found.add(label)
            digest = hexdigest(obj["sha256" if routes else "object_sha256"], 64)
            record = records[label]
            if record["object_sha256"] != digest or (routes and record["cubin_sha256"] != [digest]):
                raise ValueError(f"EXL3 object digest differs for {label}")
    if found != set(records):
        raise ValueError("EXL3 object inventory differs from records")


def _fp8_inventory(doc, records, args):
    # The placement manifest reduces measured program variants to the largest
    # scratch allocation per (layout, capacity). Every cell has an auto form.
    def option(flag):
        if args.count(flag) != 1:
            raise ValueError(f"invalid FP8 invocation {flag}")
        return args[args.index(flag) + 1]

    geometry = option("--geometry")
    layouts = option("--layouts").split(",")
    capacities = sorted(int(value) for value in option("--capacities").split(","))
    if (not set(layouts) <= {"tp1", "tp2"} or len(layouts) != len(set(layouts))
            or len(capacities) != len(set(capacities)) or min(capacities) <= 0):
        raise ValueError("invalid FP8 layout or capacity inventory")
    expected = {(layout, capacity) for layout in layouts for capacity in capacities}
    defaults, maxima, ranks = set(), {}, {}
    for label, record in records.items():
        program = record["planner_metadata"]
        layout, rows, form = program["layout"], program["capacity"], program["form"]
        cell = layout, rows
        if type(rows) is not int or cell not in expected or form not in ("auto", "w8a8", "w8a16"):
            raise ValueError(f"unexpected FP8 program {label}")
        stem = f"fp8moe_{geometry}_{layout}_m{rows}" + ("" if form == "auto" else "_" + form)
        if label != stem + ".o" or program["name"] != stem or record["export_prefix"] != "cuteafd_" + stem:
            raise ValueError(f"FP8 object name differs for {label}")
        rank = program["geometry"]
        measured = record["plan"]["geometry"]
        scratch = program["scratch_bytes"]
        if (type(scratch) is not int or scratch < 0
                or canonical(record["scratch_bytes_at_capacity"]) != canonical({str(rows): scratch})
                or canonical([rank["tp"], measured["tp"], measured["max_rows"], measured["prefill"]])
                != canonical([int(layout[-1]), int(layout[-1]), rows, form])
                or "capacities" in rank
                or json.dumps(ranks.setdefault(layout, rank), sort_keys=True) != json.dumps(rank, sort_keys=True)):
            raise ValueError(f"FP8 measured layout differs for {label}")
        if form == "auto":
            defaults.add(cell)
        maxima[cell] = max(maxima.get(cell, 0), scratch)
    if defaults != expected:
        raise ValueError("incomplete FP8 object inventory")
    derived = {layout: dict(ranks[layout], capacities=[
        dict(capacity=rows, scratch_bytes=maxima[layout, rows]) for rows in capacities]) for layout in layouts}
    if json.dumps(doc["layouts"], sort_keys=True) != json.dumps(derived, sort_keys=True):
        raise ValueError("FP8 manifest layouts differ from records")


def _v41_inventory(name, doc, records, args):
    """Bind each planner variant to the recorded object and C header."""
    fp8 = name == "v41-fp8"
    role = "coordinator" if fp8 or name == "v41-experts" else name.removeprefix("v41-")
    if (doc["role"] != role or doc["device"] != "sm120" or canonical(doc["capability"]) != b"[12,0]"
            or canonical(doc["schema"]) != (b"2" if fp8 else b"1")):
        raise ValueError(f"wrong V4.1 package identity for {name}")
    capacities = [int(r) for r in args[args.index("--rows") + 1].split(",")]
    if not capacities or min(capacities) < 1 or len(set(capacities)) != len(capacities):
        raise ValueError("invalid V4.1 capacities")
    objects = set()

    def add(stem, symbol):
        path = relative(stem) + ".o"
        if ("/" in stem or path in objects or not symbol.startswith("_mlir_cuteafd_" + stem + "__")):
            raise ValueError(f"duplicate or inconsistent V4.1 entry {stem}")
        objects.add(path)

    if fp8:
        artifacts = doc["artifacts"]
        headers = {"v41_fp8_variants.h"}
        projections = {p["name"]: [p["groups"], p["k"], p["n"]] for p in doc["projections"]}
        if not projections or len(projections) != len(doc["projections"]):
            raise ValueError("invalid V4.1 FP8 projections")
        base = {f"v41_{p}_fp8_m{rows}": [rows, *dimensions]
                for p, dimensions in projections.items() for rows in capacities}
        seen = set()
        for variant in doc["variants"]:
            label = variant["label"]
            stem = label.removesuffix("_decode")
            groups = variant.get("groups", 1)
            dimensions = [variant["capacity"], groups, variant["input_dim"], variant["output_dim"]]
            if (stem not in base or variant["decode_only"] is not label.endswith("_decode")
                    or canonical(dimensions) != canonical(base[stem])):
                raise ValueError(f"invalid V4.1 FP8 variant {label}")
            seen.add(label)
            for kind in ("quant", "gemm", "quant_rope") if groups > 1 else ("quant", "gemm"):
                add(label + "_" + kind, variant[kind + "_abi"]["symbol"])
        if not base.keys() <= seen:
            raise ValueError("incomplete V4.1 FP8 variants")
        add("v41_hc_project", doc["hc_project"]["abi"]["symbol"])
        if "hc_lagged" in doc:
            add("v41_hc_lagged", doc["hc_lagged"]["abi"]["symbol"])
    else:
        artifacts = doc["artifact_sha256"]
        headers = {"v41_expert_variants.h", "v41_input_quant_dispatch.h"}
        if role != "coordinator":
            headers.add({"rtx_backbone": "v41_local_expert_variants.h", "rtx_tp2": "v41_tp2_expert_variants.h",
                         "dspark_tp2": "v41_dspark_tp2_expert_variants.h"}[role])
        if (doc["family"] != "v41" or args[args.index("--role") + 1] != role
                or ("--input-format" in args and doc["input_format"] != args[args.index("--input-format") + 1])
                or ("--width" in args and doc["width"] != int(args[args.index("--width") + 1]))
                or len(doc["variants"]) != len(capacities)):
            raise ValueError(f"wrong V4.1 expert inventory for {name}")
        for variant in doc["variants"]:
            rows = variant["capacity_rows"]
            if (type(rows) is not int or rows not in capacities or variant["name"] != f"v41_{role}_m{rows}"
                    or variant["width"] != doc["width"]):
                raise ValueError("invalid V4.1 expert variant")
            add(variant["name"], variant["native_entry"])
        quantizer = doc["input_quantizer"]
        add("v41_expert_input_quant", quantizer["abi"]["symbol"])
        if quantizer["object_sha256"] != artifacts.get("v41_expert_input_quant.o"):
            raise ValueError("V4.1 quantizer digest differs")

    headers.update(path[:-2] + ".h" for path in objects)
    if set(records) != objects or set(artifacts) != objects | headers:
        raise ValueError(f"V4.1 artifact inventory differs for {name}")
    for digest in artifacts.values():
        hexdigest(digest, 64)
    for path, record in records.items():
        stem = path[:-2]
        if (record["export_prefix"] != "cuteafd_" + stem or record["object_sha256"] != artifacts[path]
                or record["abi_sha256"] != artifacts[stem + ".h"]):
            raise ValueError(f"V4.1 object or ABI differs for {path}")
    # publication_records attaches metadata to the first label. A fully
    # replicated inventory must agree with the same manifest on every label.
    metadata = {k: v for k, v in doc.items() if k not in ("artifacts", "device", "physical_sms", "sparkinfer_revision")}
    expected = json.dumps(metadata, sort_keys=True)
    copies = {path for path, record in records.items() if "planner_metadata" in record}
    if copies != {min(records)} and copies != records.keys():
        raise ValueError("V4.1 planner metadata has incomplete coverage")
    for path in copies:
        if json.dumps(records[path]["planner_metadata"], sort_keys=True) != expected:
            raise ValueError(f"V4.1 planner metadata differs for {path}")


def check_package(name, records, fragments, args):
    docs = {relative(path): parse(data) for path, data in fragments.items()}
    if not all(isinstance(doc, dict) and payload(doc) == fragments[path] for path, doc in docs.items()):
        raise ValueError("expected JSON package fragment")
    if name in V41:
        expected = {V41[name]}
    elif name.startswith("fp8/"):
        expected = {"manifest.json"}
    elif name == "exl3" or name.startswith("exl3/"):
        expected = set()
        for label in records:
            path = Path(relative(label))
            directory = path.parent.parent if path.parent.name == "routes" else path.parent
            if directory == Path("."):
                raise ValueError("EXL3 record outside package directory")
            manifest = str(directory / "v41_exl3.json")
            expected.add(manifest)
            if path.parent.name == "routes":
                expected.add(str(directory / "routes/v41_exl3_routes.json"))
        linked = {route for path, doc in docs.items() if (route := _route(path, doc))}
        if linked != {path for path in expected if path.endswith("/v41_exl3_routes.json")}:
            raise ValueError("inconsistent EXL3 route inventory")
    else:
        raise ValueError(f"unknown package {name}")
    if set(docs) != expected:
        raise ValueError(f"unexpected package manifest inventory for {name}")
    if name.startswith("fp8/"):
        _fp8_inventory(docs["manifest.json"], records, args)
    elif name in V41:
        _v41_inventory(name, docs[V41[name]], records, args)
    else:
        _exl3_inventory(docs, records)
