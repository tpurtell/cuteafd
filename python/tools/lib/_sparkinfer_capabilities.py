"""Family-specific SparkInfer pin capability probes (EXL3, FITQ, etc.).

Kept separate from ``_pinned_sparkinfer.py`` so adding or modifying a capability
probe does not invalidate invocation-level export caches for unrelated exporters
(vision, audio, attention, FP8/NVFP4, slices, etc.) that import
``_pinned_sparkinfer`` solely for pinned-tree bootstrap and provenance.
"""

from __future__ import annotations

import ast
from contextlib import nullcontext
from functools import lru_cache
import importlib.util
from pathlib import Path
import sys

import _pinned_sparkinfer  # noqa: F401


def _pinned():
    module = sys.modules.get("_pinned_sparkinfer")
    if module is None:
        import _pinned_sparkinfer as module
    return module


def _default_source(source: Path | None) -> Path:
    if source is not None:
        return source
    return Path(_pinned().SOURCE)


def _default_revision(revision: str | None) -> str:
    if revision is not None:
        return revision
    return str(_pinned().REVISION)


def _export_cache_paused():
    paused = getattr(_pinned(), "_export_cache_paused", None)
    if paused is not None:
        return paused()
    recorder = sys.modules.get("_export_cache")
    if recorder is None:
        return nullcontext()
    return recorder.paused()


def supports_ml4_compact_sm121(source: Path | None = None) -> bool:
    """Only synchronized ML4 compact decode pins advertise this policy."""
    mixed = _default_source(source) / "b12x" / "moe" / "_shared" / "kernels" / "w4a16" / "mixed_trellis.py"
    return mixed.is_file() and "ML4_COMPACT_SM121 = True" in mixed.read_text(encoding="utf-8").splitlines()


def supports_routed_mul1(source: Path | None = None) -> bool:
    """True when the verified SparkInfer tree exports routed-expert MUL1 kernels."""
    resolved = _default_source(source)
    codebooks = resolved / "b12x" / "moe" / "_shared" / "trellis_codebooks.py"
    mixed = resolved / "b12x" / "moe" / "_shared" / "kernels" / "w4a16" / "mixed_trellis.py"
    if not codebooks.is_file() or not mixed.is_file():
        return False
    with _export_cache_paused():
        spec = importlib.util.spec_from_file_location("_cuteafd_trellis_codebooks_probe", codebooks)
        if spec is None or spec.loader is None:
            return False
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        has_mul1 = getattr(module, "MUL1", None) == "mul1" and "mul1" in getattr(module, "CODEBOOKS", ())
        return bool(has_mul1 and "MUL1" in mixed.read_text(encoding="utf-8"))


def require_routed_mul1(source: Path | None = None, revision: str | None = None) -> None:
    if not supports_routed_mul1(source):
        raise ValueError(
            f"EXL3 routed-expert MUL1 requires a newer SparkInfer pin (current revision {_default_revision(revision)})"
        )


def supports_routed_mul1_k2p5(source: Path | None = None) -> bool:
    """True when the verified SparkInfer tree registers the MUL1 half-rate K=2.5 code
    (width key 25, 40-int16 tiles, KA=2 MASK=0xAAAA) for the cooperative routed-expert kernel."""
    resolved = _default_source(source)
    codebooks = resolved / "b12x" / "moe" / "_shared" / "trellis_codebooks.py"
    return (
        supports_routed_mul1(resolved)
        and codebooks.is_file()
        and any(line.rstrip() == "MUL1_K2P5_BITS = 25"
                for line in codebooks.read_text(encoding="utf-8").splitlines())
    )


def require_routed_mul1_k2p5(source: Path | None = None, revision: str | None = None) -> None:
    if not supports_routed_mul1_k2p5(source):
        raise ValueError(
            "EXL3 routed-expert MUL1 K=2.5 (tiers 25/3) requires a newer SparkInfer pin "
            f"(current revision {_default_revision(revision)} has no MUL1_K2P5_BITS code)"
        )


# The one int8 prefill form of a MUL1 program this engine runs: the core leaves each route's rotated F16
# FC2 row and the separate top-k sum adds them, as in the A16 programs.
MUL1_A8_FORM = "fc2_rows"


def supports_dense_fitq(source: Path | None = None) -> bool:
    """True when the verified SparkInfer tree exports dense MC-FITQ trellis_linear programs."""
    resolved = _default_source(source)
    return (resolved / "b12x" / "gemm" / "trellis_linear" / "_fitq.py").is_file()


def supports_dense_fitq_q4k6(source: Path | None = None) -> bool:
    """True when the verified SparkInfer tree decodes the second 6-bit dense FITQ code (marker 1046)."""
    fitq = _default_source(source) / "b12x" / "gemm" / "trellis_linear" / "_fitq.py"
    return fitq.is_file() and any(line.strip() == 'FITQ_Q4K6 = "fitq_q4k6"'
                                  for line in fitq.read_text(encoding="utf-8").splitlines())


def supports_fused_fitq(source: Path | None = None) -> bool:
    """True when the verified SparkInfer tree compiles fitq_plain8 fused K8 programs (and their live twins)."""
    resolved = _default_source(source)
    fused = resolved / "b12x" / "integration" / "cuteafd" / "trellis_linear.py"
    return fused.is_file() and "FITQ_PLAIN8" in fused.read_text(encoding="utf-8")


def supports_fitq_a8(source: Path | None = None) -> bool:
    """True when the verified SparkInfer tree compiles the fused H128 + FITQ A8 (INT8 IMMA)
    prefill program."""
    resolved = _default_source(source)
    abi = resolved / "b12x" / "integration" / "cuteafd" / "trellis_linear.py"
    return abi.is_file() and "def compile_trellis_linear_h128_a8_aot(" in abi.read_text(encoding="utf-8")


def supports_fitq_a8_decode(source: Path | None = None) -> bool:
    """True when the verified SparkInfer tree compiles the dense FITQ INT8 decode core with a shared input step (#1111)
    and every program of the launch of several matrices of one input (#1119)."""
    root = _default_source(source) / "b12x" / "integration" / "cuteafd"
    programs = {"trellis_linear.py": ("trellis_linear_a8_decode_prequant", "trellis_linear_a8_decode_stacked"),
                "trellis_transform.py": ("trellis_output_stacked",), "qwen4moe_split.py": ("qwen4moe_shared_act_joined",)}
    return all((root / file).is_file() and f"def compile_{name}_aot(" in (root / file).read_text(encoding="utf-8")
               for file, names in programs.items() for name in names)


def require_fitq_a8_decode(source: Path | None = None, revision: str | None = None) -> None:
    if not supports_fitq_a8_decode(source):
        raise ValueError(
            f"dense FITQ INT8 decode requires a newer SparkInfer pin (current revision {_default_revision(revision)})"
        )


def supports_fitq_a8_decode_live(source: Path | None = None) -> bool:
    """True when the verified SparkInfer tree compiles ``live_rows=True`` twins for every dense FITQ INT8 decode
    program (#1147): shared input step, prequant GEMM, stacked GEMM, stacked output, and joined Qwen4 shared_act."""
    root = _default_source(source) / "b12x" / "integration" / "cuteafd"
    wanted = {
        "trellis_linear.py": (
            "compile_trellis_input_a8_decode_aot",
            "compile_trellis_linear_a8_decode_prequant_aot",
            "compile_trellis_linear_a8_decode_stacked_aot",
        ),
        "trellis_transform.py": ("compile_trellis_output_stacked_aot",),
        "qwen4moe_split.py": ("compile_qwen4moe_shared_act_joined_aot",),
    }
    for filename, names in wanted.items():
        path = root / filename
        if not path.is_file():
            return False
        defined = {
            node.name: {arg.arg for arg in (*node.args.args, *node.args.kwonlyargs)}
            for node in ast.parse(path.read_text(encoding="utf-8")).body
            if isinstance(node, ast.FunctionDef)
        }
        if not all(name in defined and "live_rows" in defined[name] for name in names):
            return False
    return True


def require_fitq_a8_decode_live(source: Path | None = None, revision: str | None = None) -> None:
    if not supports_fitq_a8_decode_live(source):
        raise ValueError(
            "dense FITQ INT8 decode live_rows twins require a newer SparkInfer pin "
            f"(current revision {_default_revision(revision)})"
        )


def supports_routed_fitq_a8_decode(source: Path | None = None) -> bool:
    """True when the verified SparkInfer tree compiles the routed FITQ INT8 decode (#1064)."""
    kernels = _default_source(source) / "b12x" / "moe" / "_shared" / "kernels" / "w4a16"
    return (kernels / "fitq2_routed_a8_decode.py").is_file()


def require_routed_fitq_a8_decode(source: Path | None = None, revision: str | None = None) -> None:
    if not supports_routed_fitq_a8_decode(source):
        raise ValueError(
            f"EXL3 routed FITQ INT8 decode requires a newer SparkInfer pin (current revision {_default_revision(revision)})"
        )


def supports_routed_fitq2_slots(source: Path | None = None) -> bool:
    """True when the verified SparkInfer tree compiles the FITQ 2.0 slot kernels of all four routed paths (#1053)."""
    kernels = _default_source(source) / "b12x" / "moe" / "_shared" / "kernels" / "w4a16"
    return all((kernels / f"fitq2_slots{part}.py").is_file()
               for part in ("", "_a8_decode", "_a16_decode", "_c6_decode", "_ws_a8_host", "_ws_a16_host"))


def require_routed_fitq2_slots(source: Path | None = None, revision: str | None = None) -> None:
    if not supports_routed_fitq2_slots(source):
        raise ValueError(
            f"EXL3 FITQ 2.0 slot exports require a newer SparkInfer pin (current revision {_default_revision(revision)})"
        )


# The class table of each slot kernel, by (routed path, A16 decode kernel).
_FITQ2_SLOT_TABLES = {
    ("a8_decode", None): ("fitq2_slots_a8_decode.py", "A8S_CLASSES"),
    ("a16_decode", "c6"): ("fitq2_slots_c6_decode.py", "C6S_CLASSES"),
    ("a16_decode", "generic"): ("fitq2_slots_a16_decode.py", "A16G_CLASSES"),
    ("a8_prefill", None): ("fitq2_slots_ws_a8.py", "WS8S_CLASSES"),
    ("a16_prefill", None): ("fitq2_slots_ws_a16.py", "WS16S_CLASSES"),
}


def routed_fitq2_slot_menus(source: Path | None = None) -> dict[tuple, dict[str, tuple[list[int], int]]]:
    """(code menu, ``fitq_code_menu`` mask) of every slot kernel and class, read from the verified SparkInfer tree's
    own tables without importing its compiler (#1053)."""
    return _routed_fitq2_slot_menus(_default_source(source))


@lru_cache(maxsize=4)
def _routed_fitq2_slot_menus(source: Path) -> dict[tuple, dict[str, tuple[list[int], int]]]:
    kernels = source / "b12x" / "moe" / "_shared" / "kernels" / "w4a16"

    def assigned(module: str, name: str):
        for node in ast.parse((kernels / module).read_text(encoding="utf-8")).body:
            targets = [node.target] if isinstance(node, ast.AnnAssign) else getattr(node, "targets", [])
            if any(isinstance(target, ast.Name) and target.id == name for target in targets):
                return node.value
        raise ValueError(f"SparkInfer {module} defines no {name}")

    markers = ast.literal_eval(assigned("fitq2_slots_a16_decode.py", "A16G_MARKERS"))
    ladder = ast.literal_eval(assigned("fitq2_slots.py", "FITQ2_CODE_LADDER"))
    # The class tables are written as slices and sums of these.
    names = {"A8R_CODES": tuple(ast.literal_eval(assigned("fitq2_routed_a8_decode.py", "A8R_CODES"))),
             "A16G_CODES": tuple(markers),
             "_LOW_KINDS": tuple(ast.literal_eval(assigned("fitq2_slots_c6_decode.py", "_LOW_KINDS")))}
    menus = {}
    for kernel, (module, table) in _FITQ2_SLOT_TABLES.items():
        code = compile(ast.Expression(assigned(module, table)), module, "eval")
        menus[kernel] = {name: ([markers[kind] for kind in kinds], sum(1 << ladder.index(kind) for kind in kinds))
                         for name, kinds in eval(code, {"__builtins__": {}}, names).items()}
    return menus


def supports_routed_fitq(source: Path | None = None) -> bool:
    """True when the verified SparkInfer tree exports routed-expert MC-FITQ kernels."""
    resolved = _default_source(source)
    mixed = resolved / "b12x" / "moe" / "_shared" / "kernels" / "w4a16" / "mixed_trellis.py"
    return mixed.is_file() and "def fitq_row_scale_table(" in mixed.read_text(encoding="utf-8")


def supports_routed_fitq_ws_a8(source: Path | None = None) -> bool:
    """True when the verified SparkInfer tree compiles the #490 FITQ WS A8 fused
    direct-reduce routed-expert prefill (typed scratch contract, runtime accum shift)."""
    resolved = _default_source(source)
    mixed = resolved / "b12x" / "moe" / "_shared" / "kernels" / "w4a16" / "mixed_trellis.py"
    return mixed.is_file() and "class FitqWsA8ScratchContract" in mixed.read_text(encoding="utf-8")


def require_routed_fitq_ws_a8(source: Path | None = None, revision: str | None = None) -> None:
    if not supports_routed_fitq_ws_a8(source):
        raise ValueError(
            f"EXL3 routed-expert FITQ WS A8 requires a newer SparkInfer pin (current revision {_default_revision(revision)})"
        )


def supports_routed_fitq_ws_a8_shared_rotation(source: Path | None = None) -> bool:
    """True when the verified SparkInfer tree compiles the #622 shared FC1 rotation of
    FITQ WS A8 (one INT8 row per token under one SUH for every expert)."""
    resolved = _default_source(source)
    mixed = resolved / "b12x" / "moe" / "_shared" / "kernels" / "w4a16" / "mixed_trellis.py"
    return mixed.is_file() and "ws_shared_fc1_rotation: bool" in mixed.read_text(encoding="utf-8")


def require_routed_fitq_ws_a8_shared_rotation(source: Path | None = None, revision: str | None = None) -> None:
    if not supports_routed_fitq_ws_a8_shared_rotation(source):
        raise ValueError(
            f"EXL3 FITQ WS A8 shared FC1 rotation requires a newer SparkInfer pin (current revision {_default_revision(revision)})"
        )


def supports_routed_fitq_segments(source: Path | None = None) -> bool:
    """True when the verified SparkInfer tree compiles row-address (merged-wave) FITQ WS
    programs: A16 and the fused A8 in every FC1 rotation mode (#657 winner, #659)."""
    resolved = _default_source(source)
    mixed = resolved / "b12x" / "moe" / "_shared" / "kernels" / "w4a16" / "mixed_trellis.py"
    return mixed.is_file() and "fitq_ws_a8_fc2_split_rows: int" in mixed.read_text(encoding="utf-8")


def require_routed_fitq_segments(source: Path | None = None, revision: str | None = None) -> None:
    if not supports_routed_fitq_segments(source):
        raise ValueError(
            f"EXL3 FITQ merged-wave (row-address) programs require a newer SparkInfer pin (current revision {_default_revision(revision)})"
        )


def supports_routed_fitq_q(source: Path | None = None) -> bool:
    """True when SparkInfer registers routed FITQ Q codes."""
    resolved = _default_source(source)
    codebooks = resolved / "b12x" / "moe" / "_shared" / "trellis_codebooks.py"
    return codebooks.is_file() and any(line.startswith("FITQ_Q_WIDTHS = ")
                                       for line in codebooks.read_text(encoding="utf-8").splitlines())


def require_routed_fitq_q(source: Path | None = None, revision: str | None = None) -> None:
    if not supports_routed_fitq_q(source):
        raise ValueError(
            "EXL3 routed-expert FITQ Q codes require a newer SparkInfer pin "
            f"(current revision {_default_revision(revision)} has no FITQ_Q_WIDTHS)"
        )


def require_routed_fitq_q_a8(source: Path | None = None, revision: str | None = None) -> None:
    """Both platforms require native-pair support in the general WS A8 kernel."""
    resolved = _default_source(source)
    if not (supports_routed_fitq_q(resolved) and supports_routed_fitq_ws_a8(resolved)
            and supports_routed_fitq_q_spark_a8(resolved)):
        raise ValueError(
            f"FITQ Q WS A8 requires a SparkInfer pin with SM120 Q kernels (current revision {_default_revision(revision)})"
        )


def supports_routed_fitq_q_spark_a8(source: Path | None = None) -> bool:
    """Check the native pair selector without importing CUDA dependencies."""
    resolved = _default_source(source)
    kernel = resolved / "b12x" / "moe" / "_shared" / "kernels" / "w4a16" / "fitq_ws_a8.py"
    if not kernel.is_file():
        return False
    for node in ast.parse(kernel.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.FunctionDef) and node.name == "fitq_ws_a8_fused_eligibility":
            return any(arg.arg == "native_pair" for arg in (*node.args.args, *node.args.kwonlyargs))
    return False


def require_routed_fitq_q_spark_a8(source: Path | None = None, revision: str | None = None) -> None:
    if not supports_routed_fitq_q_spark_a8(source):
        raise ValueError(
            "EXL3 FITQ Q Spark packages require a newer SparkInfer pin "
            f"(current revision {_default_revision(revision)} has no SM121 INT8 prefill for the Q codes)"
        )


def require_routed_fitq(source: Path | None = None, revision: str | None = None) -> None:
    if not supports_routed_fitq(source):
        raise ValueError(
            f"EXL3 routed-expert FITQ requires a newer SparkInfer pin (current revision {_default_revision(revision)})"
        )


def supports_v41_core(source: Path | None = None) -> bool:
    """True when the verified SparkInfer tree has the SM120 programs of V4.1's dense MUL1 matrices (#898)."""
    return (_default_source(source) / "b12x" / "gemm" / "trellis_linear" / "_v41_routes.py").is_file()


def supports_mul1_prefill(source: Path | None = None) -> bool:
    """True when the verified SparkInfer tree compiles the generic MUL1 prefill programs other families' plain matrices
    run on SM120 (#912 Track 2, #1025): the INT8 H128 quantizer, and A16, A8 and unpacked GEMMs that also write the raw
    F32 accumulator of a TP2 input half. A pin with V4.1's own programs alone has none of the A8 or raw F32 forms."""
    kernels = _default_source(source) / "b12x" / "gemm" / "trellis_linear"
    wanted = {"_v41_prefill_a8": {"compile_v41_h128_quant_a8_aot": None, "compile_v41_prefill_a8_aot": "out_raw_f32"},
              "_v41_prefill_a16": {"compile_v41_prefill_a16_aot": "out_raw_f32"},
              "_v41_prefill_unpacked": {"compile_v41_prefill_unpacked_aot": "out_raw_f32"}}
    for module, functions in wanted.items():
        path = kernels / f"{module}.py"
        if not path.is_file():
            return False
        defined = {node.name: {arg.arg for arg in (*node.args.args, *node.args.kwonlyargs)}
                   for node in ast.parse(path.read_text(encoding="utf-8")).body if isinstance(node, ast.FunctionDef)}
        if not all(name in defined and (arg is None or arg in defined[name]) for name, arg in functions.items()):
            return False
    return True


def supports_v41_mul1_decode(source: Path | None = None) -> bool:
    """True when the verified SparkInfer tree exports SM120 adaptive fused V4.1 MUL1 decode
    programs (ABI v16)."""
    resolved = _default_source(source)
    abi = resolved / "b12x" / "integration" / "cuteafd" / "v41_mul1_decode.py"
    return abi.is_file() and "def compile_v41_mul1_fused_aot(" in abi.read_text(encoding="utf-8")


def supports_routed_mul1_sm120_decode(source: Path | None = None) -> bool:
    """True when the verified SparkInfer tree supports opt-in SM120 persistent MUL1 routed decode
    (`W4A16MixedTrellisV41Mul1SM120Decode` across K in {2, 2.5, 3, 4, 5} via `_mul1_routed_decode_override`)."""
    resolved = _default_source(source)
    kernels = resolved / "b12x" / "moe" / "_shared" / "kernels" / "w4a16"
    mixed = kernels / "mixed_trellis.py"
    decode = kernels / "v41_mul1_n128_k64.py"
    return (
        supports_routed_mul1(resolved)
        and mixed.is_file()
        and decode.is_file()
        and "_mul1_routed_decode_override" in mixed.read_text(encoding="utf-8")
        and "SM120_MUL1_DECODE_SUPPORTED_BITS" in decode.read_text(encoding="utf-8")
    )


def require_routed_mul1_sm120_decode(source: Path | None = None, revision: str | None = None) -> None:
    if not supports_routed_mul1_sm120_decode(source):
        raise ValueError(
            "EXL3 SM120 persistent MUL1 routed decode requires a newer SparkInfer pin "
            f"(current revision {_default_revision(revision)} has no _mul1_routed_decode_override)"
        )


def supports_routed_ungated_clamped_relu2_fitq(source: Path | None = None) -> bool:
    """True when the verified SparkInfer tree supports ungated ``clamped_relu2``
    routed EXL3/FITQ 2.0 kernels (FP16/FP32 row scales, A16 decode/prefill,
    SM120 WS A8 prefill, and physical W2 expert count validation)."""
    resolved = _default_source(source)
    kernels = resolved / "b12x" / "moe" / "_shared" / "kernels" / "w4a16"
    mixed = kernels / "mixed_trellis.py"
    kernel = kernels / "kernel.py"
    a8 = kernels / "fitq_ws_a8.py"
    if not (
        supports_routed_fitq(resolved)
        and supports_routed_fitq_q(resolved)
        and mixed.is_file()
        and kernel.is_file()
        and a8.is_file()
    ):
        return False
    mixed_text = mixed.read_text(encoding="utf-8")
    kernel_text = kernel.read_text(encoding="utf-8")
    a8_text = a8.read_text(encoding="utf-8")
    return (
        "CLAMPED_RELU2" in mixed_text
        and '("relu2", CLAMPED_RELU2)' in mixed_text
        and "tier0_fc1_e" in mixed_text
        and "fc2_counts_list" in mixed_text
        and "CLAMPED_RELU2" in kernel_text
        and "activation_is_clamped_relu2" in kernel_text
        and "CLAMPED_RELU2" in a8_text
        and "is_gated_moe_activation" in a8_text
    )


def require_routed_ungated_clamped_relu2_fitq(
    source: Path | None = None, revision: str | None = None
) -> None:
    if not supports_routed_ungated_clamped_relu2_fitq(source):
        raise ValueError(
            "EXL3 routed-expert ungated clamped_relu2 FITQ 2.0 requires a newer SparkInfer pin "
            f"(current revision {_default_revision(revision)} has no ungated clamped_relu2 FITQ 2.0 support)"
        )


def supports_nvfp4_w4a16_linear(source: Path | None = None) -> bool:
    """True when the verified SparkInfer tree exports the dynamic-shape ModelOpt
    ``W4A16_NVFP4`` dense linear AOT program (``nvfp4_w4a16_linear``)."""
    if source is None and not hasattr(_pinned(), "SOURCE"):
        return False
    resolved = _default_source(source)
    abi = resolved / "b12x" / "integration" / "cuteafd" / "nvfp4_w4a16_linear.py"
    return (
        abi.is_file()
        and "def compile_nvfp4_w4a16_linear_aot(" in abi.read_text(encoding="utf-8")
    )
