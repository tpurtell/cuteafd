"""Run coordinator-only placement recipes. Never link runtime packages."""
from contextlib import ExitStack
from unittest.mock import patch

from .normalizer import payload


def _fp8(package, geometry, args, output):
    from b12x.integration.cuteafd.fp8_moe import GEOMETRIES, prefill_forms

    base = GEOMETRIES[geometry]
    wire = package.input_kind("coordinator", base.weights) == "wire"
    capacities = sorted(map(int, args["--capacities"].split(",")))
    ranks, layouts, programs = {}, {}, []
    for layout in args["--layouts"].split(","):
        tp, g = package.layout_geometry(base, layout)
        rank = ranks[layout] = {
            "tp": tp, **{key: getattr(g, key) for key in
                ("hidden", "slice", "experts", "top_k", "intermediate", "weights")},
            "input": "wire" if wire else "bf16", "abi_version": package.ABI_VERSION,
            "activation": g.activation, "projection": g.projection, "swiglu_limit": g.swiglu_limit,
            **package.static_scale_metadata(g),
            **dict(zip(("swiglu_alpha", "swiglu_beta"), package.activation_params(
                g.activation, g.weights, getattr(g, "swiglu_alpha", None),
                getattr(g, "swiglu_beta", None), g.swiglu_limit))),
        }
        forms = [(rows, "auto") for rows in capacities]
        forms.extend((rows, form) for rows in capacities for form in prefill_forms(g, rows, wire))
        entries = []
        for rows, form in forms:
            stem = f"fp8moe_{geometry}_{layout}_m{rows}" + ("" if form == "auto" else "_" + form)
            entry = package._compile_fp8_moe_program(output, stem, g, rows, form, False, False, wire, None)
            entries.append(entry)
            programs.append(dict(name=stem, layout=layout, capacity=rows, form=form, scratch_bytes=entry["scratch"]))
        layouts[layout] = dict(rank, capacities=package.capacity_scratch(entries))
    return {"manifest.json": payload(dict(layouts=layouts)), "programs": programs, "geometry": ranks}


def _exl3(package, geometry, args, output):
    import torch
    from triton import knobs
    # This image ships the toolkit assembler, with no second copy in Triton.
    knobs.nvidia.ptxas = "/usr/local/cuda/bin/ptxas"
    from b12x.moe._shared.kernels.w4a16 import mixed_trellis, mixed_trellis4
    from export_b12x_exl3_aot import export, export_slots

    with ExitStack() as stack:
        # These are runtime LUTs. Retain their values on CPU throughout export.
        for module in (mixed_trellis, mixed_trellis4):
            original = module._trellis256_execution_lut
            stack.enter_context(patch.object(module, "_trellis256_execution_lut",
                lambda device, codebook, fn=original: fn(torch.device("cpu"), codebook)))
        for profile, rows, suffix, width, experts, topk, dtype, bits, kwargs in exl3_variants(package, geometry, args):
            target = output / profile / f"m{rows}{suffix}"
            if "slot_class" in kwargs:
                export_slots(target, width, experts, rows, topk=topk, output_dtype=dtype, **kwargs)
            else:
                export(target, width, experts, rows, bits, kwargs.pop("routing", "auto"), topk, dtype, **kwargs)
    return {path.relative_to(output).as_posix(): path.read_bytes()
            for path in output.rglob("v41_exl3*.json")}


def exl3_variants(package, geometry, args):
    """Coordinator placement variants at the pinned SM120 target, in export order."""
    role = "coordinator"
    bits = tuple(map(int, args["--bits"].split(",")))
    codebook = args.get("--codebook", "mcg")
    package.check_codebook(geometry, codebook, bits=bits, role=role)
    capacities = package.package_capacities(geometry, args["--capacities"])
    q_a8 = "--fitq-q-a8" in args
    decode = "--fitq-a8-decode" in args
    if q_a8 and not package.fitq_q(codebook, bits):
        raise ValueError("--fitq-q-a8 requires a FITQ Q pair")
    slot_class = package.fitq_slot_class(codebook, bits)
    if decode and not (package.fitq_slot_a8_decode(geometry, slot_class) if slot_class else
                       codebook == "fitq" and geometry in package.FITQ_A8_DECODE_GEOMETRIES
                       and bits in package.FITQ_A8_DECODE_PAIRS):
        raise ValueError("--fitq-a8-decode requires a supported coordinator FITQ pair or slot class")
    compute = (12, 0)
    for profile, width, experts, topk, dtype, _ in package.profiles_for_role(role, geometry):
        if slot_class:
            for rows, schedule, options in package.slot_exports(
                    geometry, role, width, slot_class, capacities, a8_decode=decode):
                yield (profile, rows, f"-{schedule}" if schedule else "", width, experts, topk, dtype, bits, options)
            continue
        for rows in capacities:
            options = dict(compile_only=True, hidden=package.GEOMETRIES[geometry][0])
            if codebook != "mcg":
                options["codebook"] = codebook
            if package.activation(geometry) != "silu":
                options["activation"] = package.activation(geometry)
            tile = package.decode_tile(geometry, width, rows, codebook=codebook, bits=bits)
            if tile is not None:
                options["tile"] = tile
            cooperative = package.cooperative_only_export(
                codebook, bits, role, geometry=geometry, width=width, capacity=rows, compact=False)
            block = (package.cooperative_route_block if cooperative else package.route_block)(geometry, rows, role)
            eligible = geometry != "kimik3" or bits == (2, 3)
            ws = (len(bits) == 2 and tile is None and not cooperative and eligible
                  and package.warp_specialized(geometry, role, width, rows))
            if ws:
                block = package.ws_route_block(geometry, role, width, rows)
                options["warp_specialized"] = True
                if codebook != "fitq" and package.wire_input(geometry, role, width, rows):
                    options["wire_input"] = True
                stages = package.ws_input_stages(geometry, role, width, rows)
                if stages is not None:
                    options["ws_input_stages"] = stages
                options.update(package.ws_tiling_options(
                    geometry, role, profile, width, rows, bits, codebook, (12, 0)))
            elif len(bits) == 2 and package.token_major_rotation(geometry, rows, role):
                options["token_major_rotation"] = True
            if block != 8:
                options["route_block"] = block
            if (limit := package.swiglu_limit(geometry)) != 10.0:
                options["swiglu_limit"] = limit
            if not ws and package.mul1_routed_decode_export(geometry, role, codebook, bits, False, rows, compute):
                options["mul1_routed_decode"] = True
            default = dict(options)
            schedule = package.default_decode_schedule(
                geometry, role, profile, rows, list(bits), codebook=codebook, compute=compute)
            if schedule is not None:
                default["decode_schedule"] = schedule
            variants = [("", default)]
            if codebook != "fitq":
                variants.extend(("-" + name, options | extra) for name, extra in
                                package.decode_schedule_variants(geometry, role, profile, rows))
            if q_a8 and rows > 128:
                a8 = dict(
                    compile_only=True, hidden=options["hidden"], codebook=codebook, swiglu_limit=limit,
                    warp_specialized=True, route_block=64, ws_dynamic_tiles=True, activations="a8",
                    broadcast_suh=True, fitq_q_geometry=geometry)
                if "activation" in options:
                    a8["activation"] = options["activation"]
                if options.get("activation") in package.UNGATED_ACTIVATIONS:
                    a8["routing"] = "packed"
                variants.append(("-a8", a8))
            elif ((not package.fitq_q(codebook, bits) or q_a8)
                    and package.fitq_ws_a8_export(role, profile, codebook, False, default)):
                variants.append(("-a8", package.fitq_ws_a8_options(
                    role, default, geometry=geometry, width=width, capacity=rows, bits=bits)))
            elif package.mul1_a8_export(geometry, codebook, bits, False, width, rows, role=role):
                variants.append(("-a8", package.mul1_a8_options(
                    default, geometry=geometry, role=role, width=width, capacity=rows)))
            for suffix, kwargs in variants:
                yield profile, rows, suffix, width, experts, topk, dtype, bits, kwargs
        if decode:
            for rows in package.FITQ_A8_DECODE_CAPACITIES:
                options = dict(compile_only=True, **package.a8_decode_options(geometry, width, bits))
                yield profile, rows, "-a8-decode", width, experts, topk, dtype, bits, options


def package_options(context):
    fp8 = context["exporter"] == "package_fp8_moe_aot.py"
    flags = () if fp8 else ("--fitq-q-a8", "--fitq-a8-decode")
    values = {"--role", "--geometry", "--capacities", *(("--layouts",) if fp8 else ("--bits", "--codebook"))}
    args = iter(context["args"])
    options = {}
    for key in args:
        if key in options or key not in values and key not in flags:
            raise ValueError(f"unsupported or duplicate coordinator package option: {key}")
        value = True if key in flags else next(args, None)
        if value is None or (key in values and value.startswith("--")):
            raise ValueError(f"missing coordinator package value: {key}")
        options[key] = value
    if options.get("--role") != "coordinator":
        raise ValueError("expected coordinator package arguments")
    return options


def export(module, context, output):
    options = package_options(context)
    fp8 = context["exporter"] == "package_fp8_moe_aot.py"
    return (_fp8 if fp8 else _exl3)(module, options["--geometry"], options, output)
