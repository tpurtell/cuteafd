"""Family-specific SparkInfer pin capability probes (EXL3, FITQ, etc.).

Kept separate from ``_pinned_sparkinfer.py`` so adding or modifying a capability
probe does not invalidate invocation-level export caches for unrelated exporters
(vision, audio, attention, FP8/NVFP4, slices, etc.) that import
``_pinned_sparkinfer`` solely for pinned-tree bootstrap and provenance.
"""

from __future__ import annotations

from contextlib import nullcontext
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


def supports_wide_rotation(source: Path | None = None) -> bool:
    """True when the verified SparkInfer tree compiles input rotations wider than 128, and the programs that share
    them: the rotation that also stores the routed experts' mix, and fused K8 cores over rotated rows."""
    b12x = _default_source(source) / "b12x"
    wide, abi = b12x / "gemm" / "trellis_linear" / "_wide_input.py", b12x / "integration" / "cuteafd" / "trellis_linear.py"
    return (wide.is_file() and '"mix")' in wide.read_text(encoding="utf-8")
            and abi.is_file() and "prerotated: bool" in abi.read_text(encoding="utf-8"))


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


def supports_routed_fitq_syav(source: Path | None = None) -> bool:
    """True when the verified SparkInfer tree decodes FITQ SyAv t2/t3 routed-expert tiles
    (#619)."""
    resolved = _default_source(source)
    fitq = resolved / "b12x" / "gemm" / "trellis_linear" / "_fitq.py"
    return fitq.is_file() and "def fitq_syav_windows_to_half2x4(" in fitq.read_text(encoding="utf-8")


def supports_routed_fitq_syav_prefill(source: Path | None = None) -> bool:
    """True when the verified SparkInfer tree also runs FITQ SyAv t2/t3 routed prefill on both
    the warp-specialized A16 kernel and the fused FITQ WS A8 kernel (#629): the SyAv INT8
    fragment decode, the WS A16 SyAv K step, the fused WS A8 SyAv K loop, and the fused WS A8
    schedule itself (`supports_routed_fitq_ws_a8`). A tree missing any of them would build a
    K2/K3 package without its A8 siblings, so the packager refuses it instead."""
    resolved = _default_source(source)
    kernels = resolved / "b12x" / "moe" / "_shared" / "kernels" / "w4a16"
    markers = (
        (resolved / "b12x" / "gemm" / "trellis_linear" / "_fitq.py", "def fitq_syav_windows_to_s8x4x2("),
        (kernels / "mixed_trellis_ws.py", "def _ws_kloop_step_syav("),
        (kernels / "fitq_ws_a8.py", "def _ws_kloop_syav_a8("),
    )
    return supports_routed_fitq_ws_a8(resolved) and all(
        path.is_file() and marker in path.read_text(encoding="utf-8") for path, marker in markers)


def require_routed_fitq_syav_prefill(source: Path | None = None, revision: str | None = None) -> None:
    if not supports_routed_fitq_syav_prefill(source):
        raise ValueError(
            "EXL3 routed-expert FITQ SyAv (t2/t3) warp-specialized and A8 prefill requires a newer "
            f"SparkInfer pin (current revision {_default_revision(revision)})"
        )


def require_routed_fitq_syav(source: Path | None = None, revision: str | None = None) -> None:
    if not supports_routed_fitq_syav(source):
        raise ValueError(
            f"EXL3 routed-expert FITQ SyAv (t2/t3) requires a newer SparkInfer pin (current revision {_default_revision(revision)})"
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


def supports_routed_fitq_t2p5(source: Path | None = None) -> bool:
    """True when the verified SparkInfer tree registers the FITQ t2p5 code (#631: width key 25,
    40-int16 SyAv tiles) for the cooperative routed-expert kernel."""
    resolved = _default_source(source)
    fitq = resolved / "b12x" / "gemm" / "trellis_linear" / "_fitq.py"
    return fitq.is_file() and any(line.strip() == 'FITQ_T2P5 = "fitq_t2p5"'
                                  for line in fitq.read_text(encoding="utf-8").splitlines())


def require_routed_fitq_t2p5(source: Path | None = None, revision: str | None = None) -> None:
    if not supports_routed_fitq_t2p5(source):
        raise ValueError(
            "EXL3 routed-expert FITQ t2p5 (2.5 bpw SyAv, tiers 25/3) requires a newer SparkInfer pin "
            f"(current revision {_default_revision(revision)} has no FITQ_T2P5 code)"
        )


def supports_routed_fitq_q(source: Path | None = None) -> bool:
    """True when the verified SparkInfer tree decodes the FITQ Q codes (q2k2 / q2k3 / q3k2 / q3k3, width keys
    1000 + 10v + K) on the cooperative mixed Trellis kernel."""
    resolved = _default_source(source)
    codebooks = resolved / "b12x" / "moe" / "_shared" / "trellis_codebooks.py"
    return codebooks.is_file() and any(line.startswith("FITQ_Q_WIDTHS = ")
                                       for line in codebooks.read_text(encoding="utf-8").splitlines())


def require_routed_fitq_q(source: Path | None = None, revision: str | None = None) -> None:
    if not supports_routed_fitq_q(source):
        raise ValueError(
            "EXL3 routed-expert FITQ Q codes (tiers 1032/1033 or 1022/1023) require a newer SparkInfer pin "
            f"(current revision {_default_revision(revision)} has no FITQ_Q_WIDTHS)"
        )


def require_routed_fitq_q_a8(source: Path | None = None, revision: str | None = None) -> None:
    """A cooperative Q decoder and an unrelated SyAv A8 kernel do not imply Q A8 support."""
    resolved = _default_source(source)
    kernels = resolved / "b12x" / "moe" / "_shared" / "kernels" / "w4a16"
    markers = (
        (kernels / "mixed_trellis.py", "FitqMixedTrellisSM120SyAvWSA8Kernel"),
        (kernels / "fitq_ws_a8_syav_sm120.py", "fitq_q_to_s8x4x2("),
        (kernels / "fitq_sm120_a8_coop.py", "fitq_q_to_s8x4x2("),
    )
    if not (supports_routed_fitq_q(resolved) and supports_routed_fitq_ws_a8(resolved)
            and all(path.is_file() and marker in path.read_text(encoding="utf-8") for path, marker in markers)):
        raise ValueError(
            f"FITQ Q WS A8 requires a SparkInfer pin with SM120 Q kernels (current revision {_default_revision(revision)})"
        )


def supports_routed_fitq_q_spark_a8(source: Path | None = None) -> bool:
    """True when the general FITQ WS A8 kernel, the one the Spark exports use (SM121, one shared INT8 input
    row), picks each tier's decode by its code (#830). Before it, Q tiers had INT8 prefill on SM120 only."""
    resolved = _default_source(source)
    kernel = resolved / "b12x" / "moe" / "_shared" / "kernels" / "w4a16" / "fitq_ws_a8.py"
    return kernel.is_file() and "\ndef fitq_ws_a8_code(" in kernel.read_text(encoding="utf-8")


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
