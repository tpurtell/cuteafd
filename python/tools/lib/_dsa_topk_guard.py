"""Fail-closed deterministic DSA index_topk / scored_index_topk export guard (#564).

SparkInfer's ``paged_fused`` DSA index top-k route breaks equal-score pivot ties
and emits output slots by atomic CTA/thread arrival order rather than
deterministic lower logical-index order, and setting
``B12X_DSA_TOPK_DETERMINISTIC`` to a falsy value disables tie-breaking across
all DSA top-k exports.

This shared pure-Python helper guards every CuteAFD DSA ``index_topk`` and
``scored_index_topk`` AOT exporter (without importing torch/cutlass on the host)
against both pre-#564 SparkInfer pins (e.g. ``9572d1a8``) and post-#564 pins
(``56904f2f+``).
"""

from __future__ import annotations

from collections.abc import Mapping
import contextlib
import contextvars
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

DETERMINISTIC_ENV = "B12X_DSA_TOPK_DETERMINISTIC"
ALLOW_NONDETERMINISTIC_FLAG = "--allow-nondeterministic-dsa-topk"
_FALSY_ENV_VALUES = frozenset({"0", "false", "no", "off"})

# Small-row thresholds where an unfixed SparkInfer auto-router
# (b12x/attention/dsa_indexer/fused_indexer.py) selects arrival-order paged_fused:
#   - FUSED_MAX_ROWS = 6 (general / DSV4 Pro 64-head topk=1024)
#   - _C4_B12X_FUSED_MAX_ROWS = 16 (C4 topk=512, heads in {32, 64})
#   - _GLM32_FUSED_MAX_ROWS = 16 (32-head topk=2048: GLM, ML4, Kimi, Hy4)
FUSED_GENERAL_MAX_ROWS = 6
FUSED_WIDE_MAX_ROWS = 16
TILED_SAFE_MIN_ROWS = 64

_ALLOW_NONDETERMINISTIC: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_dsa_topk_allow_nondeterministic", default=False
)


@contextlib.contextmanager
def allow_nondeterministic_dsa_topk(enabled: bool = True):
    """Scoped override for explicit non-shipping diagnostic A/B exports or tests."""
    token = _ALLOW_NONDETERMINISTIC.set(bool(enabled))
    try:
        yield
    finally:
        _ALLOW_NONDETERMINISTIC.reset(token)


def is_dsa_index_topk_program(
    *,
    op: str | None = None,
    stem: str = "",
    family: str | None = None,
    params: Mapping[str, Any] | None = None,
    geometry: Mapping[str, Any] | None = None,
) -> bool:
    """Return True for DSA indexer top-k / scored top-k programs (excluding Qwen4 QSA)."""
    if isinstance(geometry, Mapping):
        route = geometry.get("route")
        if isinstance(route, str) and route.strip() == "paged_fused":
            return True
    if family in ("qwen4", "qwen4moe"):
        return False
    if op in (
        "scored_index_topk",
        "index_topk_decode",
        "index_topk_prefill",
        "scored_index_topk_decode",
        "scored_index_topk_prefill",
    ):
        return True
    if op == "index_topk":
        # Qwen4 QSA index_topk carries max_context with no mode/max_pages/route.
        if params is not None and ("mode" in params or "max_pages" in params):
            return True
        if isinstance(geometry, Mapping) and ("route" in geometry or "mode" in geometry or "topk" in geometry):
            return True
        return "decode" in stem or "prefill" in stem
    if stem:
        return (
            "index_topk_decode" in stem
            or "index_topk_prefill" in stem
            or "scored_index_topk" in stem
        )
    return False


def _effective_dsa_topk_mode(
    *,
    mode: str | None = None,
    op: str | None = None,
    stem: str = "",
    params: Mapping[str, Any] | None = None,
) -> str | None:
    """Infer DSA top-k mode strictly from trusted caller/worklist metadata."""
    eff_mode = mode
    if eff_mode is None and params is not None:
        eff_mode = params.get("mode")
    if eff_mode is None:
        if (op and op.endswith("_decode")) or "decode" in stem:
            eff_mode = "decode"
        elif (op and op.endswith("_prefill")) or "prefill" in stem:
            eff_mode = "prefill"
    return eff_mode


def dsa_topk_deterministic_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Return False when ``B12X_DSA_TOPK_DETERMINISTIC`` disables deterministic selection.

    Matches SparkInfer ``tiled_topk.deterministic_topk()`` (``"0"`` disables
    deterministic tie-breaking) and also fails closed on standard falsy values
    (``false``, ``no``, ``off``, case-insensitive, whitespace-stripped). Unset
    or empty values preserve deterministic selection.
    """
    env = os.environ if environ is None else environ
    raw = env.get("B12X_DSA_TOPK_DETERMINISTIC")
    if raw is None:
        return True
    normalized = raw.strip().lower()
    if not normalized:
        return True
    return normalized not in _FALSY_ENV_VALUES


def require_deterministic_dsa_topk_env(
    stem: str,
    *,
    allow_nondeterministic: bool = False,
    environ: Mapping[str, str] | None = None,
) -> None:
    """Refuse DSA index_topk export when ``B12X_DSA_TOPK_DETERMINISTIC`` is falsy."""
    if allow_nondeterministic:
        return
    env = os.environ if environ is None else environ
    if not dsa_topk_deterministic_enabled(env):
        raw = env.get("B12X_DSA_TOPK_DETERMINISTIC")
        raise ValueError(
            f"{stem}: refusing non-deterministic DSA index_topk export with "
            f"{DETERMINISTIC_ENV}={raw!r} (#564: arrival-order / paged_fused selection "
            "breaks equal-score ties by scheduler timing instead of deterministic lower "
            "logical-index tie order via 'paged_tiled'; unset "
            f"{DETERMINISTIC_ENV} or set it to '1', or pass "
            f"{ALLOW_NONDETERMINISTIC_FLAG} for non-shipping diagnostic A/B exports only)"
        )


def validate_dsa_topk_env(
    stem: str,
    *,
    op: str | None = None,
    family: str | None = None,
    params: Mapping[str, Any] | None = None,
    allow_nondeterministic: bool = False,
    environ: Mapping[str, str] | None = None,
) -> None:
    """Environment-only preflight guard for DSA ``index_topk`` / ``scored_index_topk`` exports.

    Used by exporter parent and worker preflights that do not hold the selector
    geometry; exact geometry-aware route validation runs inside the thunk's
    ``guarded_dsa_topk_compile`` wrapper (plus pre-restore and pre-export
    ``validate_dsa_topk_program`` checks).
    """
    if not is_dsa_index_topk_program(op=op, stem=stem, family=family, params=params):
        return
    require_deterministic_dsa_topk_env(
        stem, allow_nondeterministic=allow_nondeterministic, environ=environ,
    )


def validate_nondeterministic_output_dir(
    output_dir: Path | str,
    *,
    only: str | None,
    shipping_files: tuple[str, ...],
    diagnostic_manifest: str,
) -> None:
    """Enforce isolated non-shipping diagnostic output when ``--allow-nondeterministic-dsa-topk`` is set."""
    if not only or not any(part.strip() for part in str(only).split(",")):
        raise SystemExit(
            f"{ALLOW_NONDETERMINISTIC_FLAG} is restricted to non-shipping "
            "--only diagnostic A/B exports (#564)"
        )
    out = Path(output_dir)
    if not out.is_dir():
        return
    existing_shipping = [name for name in shipping_files if os.path.lexists(out / name)]
    if existing_shipping:
        joined = ", ".join(existing_shipping)
        raise SystemExit(
            f"{ALLOW_NONDETERMINISTIC_FLAG} refuses to write into standard export directory "
            f"{out} containing shipping artifact(s) ({joined}); use a separate diagnostic "
            "--output-dir (#564)"
        )
    if not os.path.lexists(out / diagnostic_manifest):
        existing_artifacts = sorted(
            entry.name for entry in out.iterdir()
            if entry.is_file() and entry.suffix in (".o", ".h")
        )
        if existing_artifacts:
            sample = ", ".join(existing_artifacts[:3])
            raise SystemExit(
                f"{ALLOW_NONDETERMINISTIC_FLAG} refuses to overwrite existing exported "
                f"artifact(s) ({sample}) in {out} without {diagnostic_manifest}; use a "
                "separate diagnostic --output-dir (#564)"
            )


def validate_dsa_topk_route(
    stem: str,
    route: Any,
    *,
    allow_nondeterministic: bool = False,
) -> None:
    """Refuse arrival-order ``paged_fused`` DSA index_topk routes."""
    if allow_nondeterministic:
        return
    if isinstance(route, str) and route.strip() == "paged_fused":
        raise ValueError(
            f"{stem}: refusing non-deterministic arrival-order DSA index_topk route "
            "'paged_fused' (#564: paged_fused breaks equal-score ties and emits winners "
            "by atomic CTA/thread arrival timing instead of deterministic lower "
            "logical-index tie order via 'paged_tiled'; use max_rows >= 64 or a "
            "SparkInfer pin with deterministic paged_tiled routing, or pass "
            f"{ALLOW_NONDETERMINISTIC_FLAG} for non-shipping diagnostic A/B exports only)"
        )


def _load_dsv4_indexer(dsv4_indexer: Any = None) -> Any:
    if dsv4_indexer is not None:
        return dsv4_indexer
    cached = sys.modules.get("b12x.integration.cuteafd.dsv4_indexer")
    if cached is not None:
        return cached
    try:
        from b12x.integration.cuteafd import dsv4_indexer as imported
        return imported
    except ImportError:
        return None


def _effective_topk_and_heads(geometry: Any, heads: int | None = None) -> tuple[int | None, int | None]:
    topk = getattr(geometry, "index_topk", None) if geometry is not None else None
    if topk is not None:
        topk = int(topk)
        if hasattr(geometry, "index_kpool") and not hasattr(geometry, "o_groups"):
            topk = topk // int(geometry.index_kpool)
    if heads is not None:
        eff_heads = int(heads)
    elif geometry is not None and hasattr(geometry, "index_heads"):
        eff_heads = int(geometry.index_heads)
    elif geometry is not None and topk is not None:
        eff_heads = 64
    else:
        eff_heads = None
    return topk, eff_heads


def _would_pick_paged_fused_unfixed(
    max_rows: int,
    *,
    topk: int | None = None,
    heads: int | None = None,
) -> bool:
    """Return True if an unfixed SparkInfer auto-router could pick ``paged_fused``."""
    rows = int(max_rows)
    if rows >= TILED_SAFE_MIN_ROWS:
        return False
    if topk is None or heads is None:
        return rows <= FUSED_WIDE_MAX_ROWS
    if topk == 512 and heads in (32, 64):
        return rows <= FUSED_WIDE_MAX_ROWS
    if topk == 2048 and heads == 32:
        return rows <= FUSED_WIDE_MAX_ROWS
    return rows <= FUSED_GENERAL_MAX_ROWS


def _sparkinfer_forces_tiled_decode(
    dsv4_indexer: Any,
    *,
    mode: str,
    scored_logical: bool,
) -> bool:
    resolve_fn = getattr(dsv4_indexer, "_resolve_topk_route", None)
    if not callable(resolve_fn):
        return False
    try:
        try:
            requested = resolve_fn(mode, scored_logical=scored_logical)
        except TypeError:
            requested = resolve_fn(mode)
    except Exception:
        return False
    return requested == "paged_tiled"


def resolve_dsa_topk_route(
    geometry: Any,
    *,
    max_rows: int,
    max_pages: int,
    mode: str = "decode",
    scored_logical: bool = False,
    heads: int | None = None,
    dsv4_indexer: Any = None,
) -> str | None:
    """Resolve the SparkInfer DSA index_topk route when a route resolver is available.

    Compatible with both pre-#564 SparkInfer (``9572d1a8``, where
    ``index_topk_route`` defaults to 64 heads and auto-routes low-row decode to
    ``paged_fused``) and post-#564 SparkInfer (``56904f2f+``, where
    ``_resolve_topk_route`` forces ``paged_tiled`` for deterministic decode).
    Returns ``None`` when no SparkInfer route resolver is present (for example
    pure-CPU mocked unit tests).
    """
    if geometry is None or int(max_rows) <= 0 or int(max_pages) <= 0:
        return None
    indexer = _load_dsv4_indexer(dsv4_indexer)
    if indexer is None:
        return None

    topk, eff_heads = _effective_topk_and_heads(geometry, heads=heads)
    if topk is None:
        return None
    norm_geometry = (
        SimpleNamespace(index_topk=topk, index_heads=eff_heads)
        if hasattr(geometry, "index_kpool") and not hasattr(geometry, "o_groups")
        else geometry
    )

    route_fn = getattr(indexer, "index_topk_route", None)
    prepared_fn = getattr(indexer, "_prepared_layout", None)
    resolve_fn = getattr(indexer, "_resolve_topk_route", None)

    resolved: str | None = None
    if not scored_logical and callable(route_fn):
        resolved = route_fn(
            norm_geometry,
            max_rows=int(max_rows),
            max_pages=int(max_pages),
            mode=mode,
        )
        if resolved == "paged_fused":
            return resolved

    if callable(prepared_fn) and (
        scored_logical or resolved is None or (eff_heads is not None and eff_heads != 64)
    ):
        if callable(resolve_fn):
            try:
                req_route = resolve_fn(mode, scored_logical=scored_logical)
            except TypeError:
                req_route = resolve_fn(mode)
        else:
            req_route = "paged_tiled" if scored_logical and mode == "decode" else "auto"
        layout = prepared_fn(
            norm_geometry,
            int(max_rows),
            int(max_pages),
            mode,
            64 if eff_heads is None else eff_heads,
            req_route,
        )
        resolved = getattr(layout, "route", None)
    return resolved


def validate_dsa_topk_request(
    stem: str,
    *,
    geometry: Any = None,
    max_rows: int | None = None,
    max_pages: int | None = None,
    mode: str | None = None,
    scored_logical: bool = False,
    heads: int | None = None,
    op: str | None = None,
    family: str | None = None,
    params: Mapping[str, Any] | None = None,
    allow_nondeterministic: bool = False,
    environ: Mapping[str, str] | None = None,
    dsv4_indexer: Any = None,
) -> str | None:
    """Fail-closed pre-compile guard for DSA ``index_topk`` / ``scored_index_topk`` exports."""
    if not is_dsa_index_topk_program(op=op, stem=stem, family=family, params=params):
        return None
    require_deterministic_dsa_topk_env(
        stem, allow_nondeterministic=allow_nondeterministic, environ=environ,
    )
    if allow_nondeterministic:
        return None

    eff_mode = _effective_dsa_topk_mode(
        mode=mode, op=op, stem=stem, params=params,
    )
    if eff_mode != "decode":
        return None

    eff_scored = (
        bool(scored_logical)
        or op in ("scored_index_topk", "scored_index_topk_decode", "scored_index_topk_prefill")
        or "scored_index_topk" in stem
    )
    eff_rows = max_rows if max_rows is not None else (
        params.get("max_rows") if params is not None else None
    )
    eff_pages = max_pages if max_pages is not None else (
        params.get("max_pages") if params is not None else None
    )

    indexer = _load_dsv4_indexer(dsv4_indexer)
    resolved: str | None = None
    if geometry is not None and eff_rows is not None and eff_pages is not None:
        try:
            resolved = resolve_dsa_topk_route(
                geometry,
                max_rows=int(eff_rows),
                max_pages=int(eff_pages),
                mode=eff_mode,
                scored_logical=eff_scored,
                heads=heads,
                dsv4_indexer=indexer,
            )
        except RuntimeError as err:
            text = str(err)
            if "paged_fused" in text or "deterministic" in text.lower():
                raise ValueError(
                    f"{stem}: SparkInfer refused non-deterministic DSA index_topk route "
                    "(#564: paged_fused breaks equal-score ties by arrival timing instead of "
                    f"deterministic lower logical-index tie order via 'paged_tiled'): {text}"
                ) from err
            raise

    if resolved is not None:
        validate_dsa_topk_route(stem, resolved, allow_nondeterministic=False)
        return resolved

    if (
        not eff_scored
        and eff_rows is not None
        and int(eff_rows) < TILED_SAFE_MIN_ROWS
        and not _sparkinfer_forces_tiled_decode(indexer, mode=eff_mode, scored_logical=eff_scored)
    ):
        topk, eff_heads = _effective_topk_and_heads(geometry, heads=heads)
        if _would_pick_paged_fused_unfixed(int(eff_rows), topk=topk, heads=eff_heads):
            raise ValueError(
                f"{stem}: refusing DSA index_topk decode export at max_rows={int(eff_rows)} < "
                f"{TILED_SAFE_MIN_ROWS} without a verified deterministic route (#564: this "
                "capacity can select arrival-order 'paged_fused' with timing-dependent tie "
                "order instead of deterministic lower logical-index tie order via "
                "'paged_tiled'; use max_rows >= 64, verify on a SparkInfer pin with "
                "deterministic paged_tiled routing, or pass "
                f"{ALLOW_NONDETERMINISTIC_FLAG} for non-shipping diagnostic A/B exports only)"
            )
    return None


def validate_dsa_topk_program(
    stem: str,
    geometry: Mapping[str, Any] | None = None,
    *,
    op: str | None = None,
    family: str | None = None,
    params: Mapping[str, Any] | None = None,
    mode: str | None = None,
    require_route: bool = True,
    allow_nondeterministic: bool = False,
    environ: Mapping[str, str] | None = None,
) -> None:
    """Post-compile / post-cache-lookup guard before writing any exported object.

    For DSA decode or unresolved-mode ``index_topk`` / ``scored_index_topk``
    programs (when not ``allow_nondeterministic``), requires a present
    ``geometry`` mapping with a non-empty string ``geometry["route"]`` that is
    not ``"paged_fused"``.
    """
    if not is_dsa_index_topk_program(
        op=op, stem=stem, family=family, params=params, geometry=geometry,
    ):
        return
    require_deterministic_dsa_topk_env(
        stem, allow_nondeterministic=allow_nondeterministic, environ=environ,
    )
    if allow_nondeterministic:
        return
    has_geometry = isinstance(geometry, Mapping)
    route = geometry.get("route") if has_geometry else None
    validate_dsa_topk_route(stem, route, allow_nondeterministic=False)
    eff_mode = _effective_dsa_topk_mode(
        mode=mode, op=op, stem=stem, params=params,
    )
    if require_route and eff_mode != "prefill":
        if not has_geometry:
            raise ValueError(
                f"{stem}: refusing DSA index_topk decode export without program geometry "
                "(#564: missing geometry['route'] cannot rule out arrival-order 'paged_fused' "
                "and verify deterministic lower logical-index tie order via 'paged_tiled'; "
                "recompile on a SparkInfer pin that records geometry['route'], or pass "
                f"{ALLOW_NONDETERMINISTIC_FLAG} for non-shipping diagnostic A/B exports only)"
            )
        if not isinstance(route, str) or not route.strip():
            raise ValueError(
                f"{stem}: refusing DSA index_topk decode export with missing or invalid "
                f"geometry['route']={route!r} (#564: cannot rule out arrival-order "
                "'paged_fused' and verify deterministic lower logical-index tie order via "
                "'paged_tiled'; recompile on a SparkInfer pin that records a non-empty "
                f"string geometry['route'], or pass {ALLOW_NONDETERMINISTIC_FLAG} for "
                "non-shipping diagnostic A/B exports only)"
            )


def guarded_dsa_topk_compile(
    compile_fn,
    geometry,
    /,
    *,
    stem: str,
    scored_logical: bool = False,
    heads: int | None = None,
    default_mode: str = "decode",
    **compile_kwargs,
):
    """Wrap a SparkInfer DSA ``index_topk`` / ``scored_index_topk`` compile call with #564 guards.

    Preserves exact compiler arguments, return values, and ``_export_cache``
    recipe identity while failing closed before and after compilation if
    ``B12X_DSA_TOPK_DETERMINISTIC`` is falsy or the route resolves to
    ``paged_fused`` (or lacks a non-empty ``geometry["route"]`` on exportable
    decode programs).
    """
    allow = _ALLOW_NONDETERMINISTIC.get()
    op = "scored_index_topk" if scored_logical else "index_topk"
    mode = compile_kwargs.get("mode", default_mode)
    validate_dsa_topk_request(
        stem,
        geometry=geometry,
        max_rows=compile_kwargs.get("max_rows"),
        max_pages=compile_kwargs.get("max_pages"),
        mode=mode,
        scored_logical=scored_logical,
        heads=heads,
        op=op,
        allow_nondeterministic=allow,
    )
    program = compile_fn(geometry, **compile_kwargs)
    program_geometry = getattr(program, "geometry", None)
    is_exportable = callable(getattr(program, "export_to_c", None))
    if is_exportable or isinstance(program_geometry, Mapping):
        validate_dsa_topk_program(
            stem,
            program_geometry if isinstance(program_geometry, Mapping) else None,
            op=op,
            mode=mode,
            require_route=is_exportable,
            allow_nondeterministic=allow,
        )
    return program
