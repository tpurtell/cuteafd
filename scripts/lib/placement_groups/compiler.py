"""One native owner and one SM target per fresh CPU compiler process."""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import importlib
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch
import weakref

from . import catalog, normalizer, recipes
from .identity import parse

ROOT = Path(__file__).resolve().parents[3]


def _generic_dependencies(request):
    """Backend modules selected inside deferred constructors and JIT bodies.

    The catalog holds thunks, so building the worklist alone misses these
    imports. Keep them on the same owner as the caller. Neither discovery
    nor cache lookup may call a compiler factory to resolve them.
    """
    owner = request["owner"]
    name = request["name"]
    if owner == "shared-core":
        owner = name.rsplit("/", 1)[-1]

    if owner in {"v4", "glm", "ml4"}:
        # _RouterScores imports its large-row backend inside __init__.
        yield "b12x.moe._shared.v41_router"
    if owner in {"v4", "glm", "glmf", "kimi", "ml4", "hy4"}:
        yield "b12x.attention.dsa_indexer.api"
        yield "b12x.attention.dsa_indexer.tiled_topk"
        yield "b12x.attention.dsa_indexer.contiguous_kernel"
        yield "b12x.attention.dsa_indexer.fused_indexer"
    if owner in {"v4", "glm", "glmf", "ml4"}:
        yield "b12x.attention._shared.mla.prefill"
        yield "b12x.attention._shared.mla.prefill_mg"
    if owner == "v4":
        yield "b12x.gemm._preparation"
        yield "b12x.gemm.block_fp8_linear.api"
        yield "b12x.gemm.wo_projection.api"
        yield "b12x.attention.compressed_sparse_mla.api"
        yield "b12x.attention.sparse_mla.api"
        yield "b12x.attention._shared.mla.kv_cache"
        yield "b12x.attention._shared.mla.packed"
        yield "b12x.attention.compressed_sparse_mla._metadata"
        if name.split("/", 1)[0] in catalog.CONTEXTS:
            yield "b12x.attention.dsa_indexer.kernel"
            yield "b12x.gemm.bf16_gemv._prefill"
            yield "b12x.integration.cuteafd.glmf"
            yield "b12x.integration.cuteafd.mla_bms"
            yield "b12x.integration.cuteafd.gqa_bms_seal"
            yield "b12x.integration.cuteafd._glmf_kernels"
    if owner in {"v4", "ernie55f"}:
        yield "b12x.attention.dsv4_compressor.api"
        yield "b12x.attention.dsv4_producer.api"
    if owner in {"v4", "glmf", "ernie55f"}:
        yield "b12x.norm.mhc.api"
        yield "b12x.norm.mhc._pre_prefill"
    if owner in {"glm", "glmf", "kimi", "qwen", "ml4", "native_attention"} or (
            owner == "mimo" and name.endswith("/base")):
        yield "b12x.integration.cuteafd._glmf_fp8"
    if owner in {"glmf", "qwen", "native_attention"}:
        yield "b12x.integration.cuteafd._fp8_gemv_nc"
    if owner in {"glmf", "kimi", "qwen"}:
        yield "b12x.sequence._shared.delta_prefill._cute_kernels"
    if owner in {"glmf", "kimi"}:
        yield "b12x.sequence.kda_prefill._impl"
        yield "b12x.integration.cuteafd._glmf_kda_fast"
    if owner == "glmf":
        yield "b12x.integration.cuteafd._glmf_output_shard"
        yield "b12x.integration.cuteafd._glmf_output_rows"
        yield "b12x.integration.cuteafd._glmf_prefill_w8"
    if owner == "kimi":
        yield "b12x.integration.cuteafd.kimi_mla_prefill_fp8"
        yield "b12x.integration.cuteafd.kimi_mla_prefill_int"
        yield "b12x.integration.cuteafd.kimi_residual"
    if owner == "qwen":
        yield "b12x.attention.qsa._score_cute"
        yield "b12x.attention.qsa._sparse_gqa_cute"
        yield "b12x.attention.paged._selected_direct_gqa8"
        yield "b12x._lib.scratch_layout"
        yield "b12x.sequence.gdn_prefill._impl"
        yield "b12x.sequence.gdn_prefill._parallel"
    if owner in {"minimax", "step5"}:
        yield "b12x.attention.dsa_indexer.tiled_topk"
    if owner == "minimax":
        yield "b12x.attention.dsa_indexer.contiguous_kernel"
        yield "b12x.gemm.dense_mxfp8"
    if owner == "step5":
        yield "b12x.attention.paged._weighted_regions"
    if owner in {"dense_trellis_k6", "exlr8_dense"}:
        for kernel in ("_fitq_linear", "_native", "_glmf_k8", "_sm120_decode", "_prefill_wide"):
            yield "b12x.gemm.trellis_linear." + kernel
    if owner == "dense_trellis_k6":
        for kernel in ("_fused_k8", "_fitq_prefill", "_fitq_a8", "_fitq_a8_decode", "_sm120_a8"):
            yield "b12x.gemm.trellis_linear." + kernel
    if owner == "exlr8_dense":
        yield "b12x.gemm.native_tile_linear"
        yield "b12x.gemm.dense_mxfp8"
    if owner == "ling33":
        yield "b12x.integration.cuteafd.ling33_csa"
        yield "b12x.integration.cuteafd.ling33_dspark"
    if owner == "ling3":
        yield "b12x.integration.cuteafd.ling3_kda"
        yield "b12x.integration.cuteafd.ling3_mla"
    if owner == "nemochonk":
        for kernel in ("_nemochonk_gdp_kernels", "_nemochonk_k1", "nemochonk_attn", "nemochonk_gdp", "nemochonk_router"):
            yield "b12x.integration.cuteafd." + kernel
        yield "b12x.gemm.bf16_gemv._joined"
    if owner == "native_attention":
        yield "b12x.integration.cuteafd.native_projection"


def _setup(request, sms, output):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or sms not in (170, 188):
        raise ValueError("expected an offline SM120 placement target")
    import _pinned_sparkinfer as pin
    from b12x._lib.aot_target import describe_target

    describe_target((12, 0), device_uuid="sm-export-comparison", product_name="sm-export-comparison",
                    sm_count=sms, l2_cache_size=(96 << 20) if sms == 170 else None, preserve_existing=False)
    import torch
    from b12x.integration.cuteafd import AotProgram
    from cutlass.base_dsl.dsl import BaseDSL
    from cutlass.base_dsl.jit_executor import JitCompiledFunction
    import _export_jobs

    recipe = request["recipe"]
    if "/programs/" in request["name"]:
        exporter, args = recipe["exporter"], recipe["args"]
    else:
        exporter, args, _ = recipe
    module = importlib.import_module(exporter.removesuffix(".py"))
    if "/programs/" in request["name"]:
        for backend in _generic_dependencies(request):
            importlib.import_module(backend)
    if exporter in ("package_exl3_aot.py", "package_fp8_moe_aot.py"):
        from . import native_packages
    if exporter == "package_exl3_aot.py":
        import export_b12x_exl3_aot
        import export_b12x_exl3_routes_aot
        import b12x.moe.fused_moe._impl
        from b12x.moe._shared.kernels.w4a16 import (
            host, route_pack, fitq_sm120_a8_m128, fitq_ws_a8, mixed_trellis_k4, mixed_trellis_k4_decode_sm120,
            mixed_trellis_ws, v41_mul1_decode, v41_mul1_n128_k64,
        )
        from b12x.moe._shared.kernels.w4a16 import mixed_trellis, mixed_trellis4
        if "--codebook" in args and args[args.index("--codebook") + 1] == "fitq":
            import _sparkinfer_capabilities
            from b12x.moe._shared.kernels.w4a16 import (
                fitq2_lowbit_sm120, fitq_sm120_a8_coop, fitq_ws_a8_sm120, mixed_trellis_fitq_decode_sm120,
            )
            if "--fitq-a8-decode" in args:
                from b12x.moe._shared.kernels.w4a16 import fitq2_routed_a8_decode
            if args[args.index("--bits") + 1].count(",") > 1:  # a slot package (#1053)
                from b12x.moe._shared.kernels.w4a16 import (
                    fitq2_routed, fitq2_routed_a8_decode, fitq2_slots, fitq2_slots_a16_decode, fitq2_slots_c6_decode,
                    fitq2_slots_ws_a16_host, fitq2_slots_ws_a8_host,
                )
        for kernel in (mixed_trellis, mixed_trellis4):
            Path(kernel.__file__).resolve(strict=True)
    if exporter == "package_fp8_moe_aot.py":
        from b12x.integration.cuteafd.fp8_moe import GEOMETRIES
        base = GEOMETRIES[args[args.index("--geometry") + 1]]
        for layout in args[args.index("--layouts") + 1].split(","):
            module.layout_geometry(base, layout)
    if exporter in ("export_b12x_slices_aot.py", "export_b12x_v41_experts_aot.py"):
        import export_b12x_slices_aot
        import export_b12x_v41_experts_aot
        import export_b12x_v41_fp8_aot
        import b12x._lib.quant.mxfp8_rows
        import b12x.moe._shared.kernels.v41_slice_pipeline
    if exporter == "export_b12x_v41_fp8_aot.py":
        import b12x._lib.dense_gemm
        import b12x._lib.quant.mxfp8_rows
        import b12x.gemm.wo_projection._quant_cute
        import b12x.gemm._shared.block_fp8
        import b12x.norm.mhc._v41_project
        import b12x.norm.mhc._v41_lagged_aot
    images = runpy.run_path(str(ROOT / "scripts/qualify/deepseek_v41/inspect-cute-object.py"))["cuda_images"]
    props = torch.cuda.get_device_properties(0)
    if (props.major, props.minor, props.multi_processor_count) != (12, 0, sms) or torch.cuda.is_initialized():
        raise ValueError("unexpected compiler target")
    summary = dict(capability=[12, 0], sms=sms, cuda_initialized=False, exporter=exporter, args=args,
                   sparkinfer_revision=pin.REVISION, source_tree_sha256=pin.LOCK_DATA["source_tree_sha256"],
                   build_kind=os.environ["CUTEAFD_BUILD_KIND"])
    return summary, module, props, images


def discover(request, sms, output):
    """Inspect native worklist and selected recipe without constructing any kernels."""
    summary, module, props, _ = _setup(request, sms, output)
    if "/programs/" in request["name"]:
        args = module.parse_args(["--output-dir", str(output), *summary["args"]])
        manifest = recipes.catalog_only(module, args, props)
        labels = [label + ".o" for row in manifest["programs"]
                  if catalog._job(row, request["name"].split("/")[0]) == request["name"]
                  for label in row["labels"]]
        if labels != request["labels"]:
            raise ValueError("worker selection differs from native catalog")
    return summary


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _capture(stack, output):
    """Bind original IR to the actual executor, then to each export path."""
    from b12x.integration.cuteafd import AotProgram
    from cutlass.base_dsl.dsl import BaseDSL
    from cutlass.base_dsl.jit_executor import JitCompiledFunction

    modules, executors, exported, plans = {}, {}, {}, {}
    frontend = BaseDSL.generate_original_ir
    backend = BaseDSL.compile_and_cache
    write = JitCompiledFunction.export_to_c
    plan = AotProgram.export_to_c

    def generate(dsl, *args, **kwargs):
        result = frontend(dsl, *args, **kwargs)
        module = result[0]
        try:
            ref = weakref.ref(module)
        except TypeError:
            # For bindings without weakref support retain the module until compile.
            def ref():
                return module
        modules[id(module)] = ref, _sha(str(module).encode())
        return result

    def compile_module(dsl, module, *args, **kwargs):
        entry = modules.pop(id(module), None)
        digest = entry[1] if entry and entry[0]() is module else None
        result = backend(dsl, module, *args, **kwargs)
        executors[id(result)] = weakref.ref(result), digest
        return result

    def emit(executor, file_path, file_name, function_prefix=""):
        ref, digest = executors[id(executor)]
        name = (Path(file_path) / (file_name + ".o")).relative_to(output).as_posix()
        if ref() is not executor or not digest or name in exported:
            raise ValueError(f"missing or ambiguous compiler IR for {name}")
        result = write(executor, file_path, file_name, function_prefix)
        exported[name] = dict(ir_kind="original_mlir", ir_sha256=digest, export_prefix=function_prefix or file_name)
        return result

    def emit_plan(program, file_path, file_name, function_prefix):
        plans[file_name] = dict(geometry=dict(program.geometry), abi=program.abi)
        return plan(program, file_path, file_name, function_prefix)

    stack.enter_context(patch.object(BaseDSL, "generate_original_ir", generate))
    stack.enter_context(patch.object(BaseDSL, "compile_and_cache", compile_module))
    stack.enter_context(patch.object(JitCompiledFunction, "export_to_c", emit))
    stack.enter_context(patch.object(AotProgram, "export_to_c", emit_plan))
    return exported, plans


def _measure(output, images, exported, plans):
    # The pinned bootstrap loads this ELF reader before discovery. Its content
    # belongs to the bootstrap implementation identity, outside recipe queries.
    resources = sys.modules["_cuteafd_kernel_records"].elf_resources
    measured = {}
    for path in sorted(output.rglob("*")):
        if path.suffix not in (".o", ".cubin"):
            continue
        name = path.relative_to(output).as_posix()
        if path.suffix == ".cubin":
            record = dict(ir_kind="ptx", ir_sha256=_sha(path.with_suffix(".ptx").read_bytes()))
        else:
            record = exported.pop(name)
        blob = path.read_bytes()
        evidence = [dict(cubin_sha256=_sha(image), kernels=resources(image)) for _, image in images(blob)]
        header = path.with_suffix(".h")
        measured[name] = dict(**record, resources=evidence, object_sha256=_sha(blob),
                              cubin_sha256=[item["cubin_sha256"] for item in evidence],
                              abi_sha256=_sha(header.read_bytes()) if header.exists() else None,
                              plan=plans.get(path.stem))
    if not measured or exported:
        raise ValueError("incomplete measured object inventory")
    return measured


def _generic(request, context, output, measured):
    manifest = parse((output / "dsv4_programs.json").read_bytes())
    if (manifest["sparkinfer_revision"] != context["sparkinfer_revision"]
            or manifest["capability"] != context["capability"] or manifest["schema"] != 1):
        raise ValueError("unexpected generic export provenance")
    projection = request["recipe"]["projection"]
    part = {k: {name: value for name, value in manifest[k].items() if name in projection[k]}
            for k in ("families", "family_capacities")}
    if "kimi_bms_candidate" in part["families"]:
        candidate = part["families"]["kimi_bms_candidate"]
        if candidate["source_tree_sha256"] != context["source_tree_sha256"]:
            raise ValueError("Kimi candidate pin differs")
        candidate["source_tree_sha256"] = None
    part["programs"] = manifest["programs"]
    ordered = {}
    for program in part["programs"]:
        if catalog._job(program, request["name"].split("/")[0]) != request["name"]:
            raise ValueError("unexpected generic program owner")
        for label, plan in normalizer._labels(program):
            metadata = {k: v for k, v in program.items() if k not in ("object_sha256", "card_plans")}
            metadata["plan"] = plan
            ordered[label] = dict(measured.pop(label), family=program["family"], planner_metadata=metadata,
                                  scratch_bytes_at_capacity={str(program["capacity_rows"]): plan["scratch_bytes_at_capacity"]})
    if measured or list(ordered) != request["labels"]:
        raise ValueError("unexpected measured generic inventory")
    return ordered, {"catalog.json": normalizer.payload(part)}


def execute(request, sms, output):
    """Return raw per-target measurements. The dispatcher must bind verified source reads."""
    context, module, _, images = _setup(request, sms, output)
    import torch
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("expected empty compiler output")
    with ExitStack() as stack:
        exported, plans = _capture(stack, output)
        if context["exporter"] in ("package_fp8_moe_aot.py", "package_exl3_aot.py"):
            from . import native_packages
            fragments = native_packages.export(module, context, output)
        else:
            stack.enter_context(patch.object(sys, "argv", [module.__file__, "--output-dir", str(output), *context["args"]]))
            runpy.run_path(module.__file__, run_name="__main__", init_globals={
                "_disable_program_cache": True, "_placement_mode": True,
                "_selected_object_labels": [label.removesuffix(".o") for label in request.get("labels", [])] or None})
    if torch.cuda.is_initialized() or torch.cuda.get_device_properties(0).multi_processor_count != sms:
        raise ValueError("export changed target or initialized CUDA")
    measured = _measure(output, images, exported, plans)
    if "/programs/" in request["name"]:
        measured, fragments = _generic(request, context, output, measured)
    else:
        local = request["recipe"][2]
        if local in catalog.V41:
            name = "v41_fp8.json" if local == "v41-fp8" else "v41_experts.json"
            raw = (output / name).read_bytes()
            measured[min(measured)]["planner_metadata"] = {
                k: v for k, v in parse(raw).items()
                if k not in ("artifacts", "device", "physical_sms", "sparkinfer_revision")}
            fragments = {catalog.V41[local]: raw}
        elif local.startswith("fp8/"):
            for program in fragments.pop("programs"):
                key = program["name"] + ".o"
                measured[key]["planner_metadata"] = dict(program, geometry=fragments["geometry"][program["layout"]])
                measured[key]["scratch_bytes_at_capacity"] = {str(program["capacity"]): program["scratch_bytes"]}
            fragments.pop("geometry")
        fragments = normalizer.package_fragments(fragments, context["sparkinfer_revision"], context["source_tree_sha256"])
    return context, measured, fragments
