"""Per-family zero-waste ``*_live`` decode program registry (#300).

Each family owns its own module ``python/tools/aot/live_programs/<namespace>.py``
exporting ``append_live_work(work: list, ctx: LiveExportContext) -> None``.
Splitting per-family live-program lists into independent modules removes
``export_b12x_dsv4_aot.py`` as a merge hotspot across parallel family rollouts.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
import importlib
from pathlib import Path
import re
from types import ModuleType
from typing import Any

PACKAGE_DIR = Path(__file__).resolve().parent
_NAMESPACE_RE = re.compile(r"^[a-z][a-z0-9_]*$")


@dataclass(frozen=True)
class LiveExportContext:
    """Shared coordinator AOT export context passed to per-family live modules."""

    geometries: tuple[str, ...]
    decode_rows: int
    prefill_rows: int
    max_context: int
    context_split: str
    kv_caches: Mapping[str, tuple[str, ...]]
    dense_families: tuple[str, ...]
    glmf_wide_decode_rows: int
    geometry_context: Callable[[str, int], int]
    page_rows: int
    args: Any
    props: Any


def available_namespaces() -> tuple[str, ...]:
    """Return sorted coordinator live-program namespaces discovered in this package."""
    return tuple(
        sorted(
            path.stem
            for path in PACKAGE_DIR.glob("*.py")
            if not path.name.startswith("_") and _NAMESPACE_RE.fullmatch(path.stem)
        )
    )


def _namespace_exists(namespace: str) -> bool:
    return bool(_NAMESPACE_RE.fullmatch(namespace)) and (PACKAGE_DIR / f"{namespace}.py").is_file()


def parse_live_rows_namespaces(raw: str | None) -> tuple[str, ...]:
    """Parse ``--live-rows`` into a deduplicated tuple of validated namespaces.

    Empty, ``off``, and ``none`` disable live-row exports; ``all`` expands to
    every discovered namespace. Unknown or malformed namespaces raise ValueError.
    """
    if raw is None:
        return ()
    stripped = raw.strip()
    if not stripped or stripped.lower() in ("off", "none"):
        return ()
    tokens = [token.strip() for token in re.split(r"[,;]", stripped)]
    if any(not token for token in tokens):
        raise ValueError(f"--live-rows contains an empty namespace entry: {raw!r}")
    # Only scan the directory when 'all' is requested or an unknown token needs
    # diagnostics: explicit namespaces must not depend on unrelated sibling files.
    available: tuple[str, ...] | None = None
    out: list[str] = []
    seen: set[str] = set()
    unknown: list[str] = []
    for token in tokens:
        if token.lower() == "all":
            if available is None:
                available = available_namespaces()
            for ns in available:
                if ns not in seen:
                    seen.add(ns)
                    out.append(ns)
            continue
        if not _namespace_exists(token):
            unknown.append(token)
            continue
        if token not in seen:
            seen.add(token)
            out.append(token)
    if unknown:
        if available is None:
            available = available_namespaces()
        avail_text = ", ".join(available) if available else "none"
        raise ValueError(
            f"--live-rows unknown namespace(s): {', '.join(unknown)} (available: {avail_text})"
        )
    return tuple(out)


def load_namespace(namespace: str) -> ModuleType:
    """Import one validated ``live_programs.<namespace>`` module."""
    if not _namespace_exists(namespace):
        available = available_namespaces()
        avail_text = ", ".join(available) if available else "none"
        raise ValueError(
            f"unknown live-program namespace {namespace!r} (available: {avail_text})"
        )
    module = importlib.import_module(f"{__name__}.{namespace}")
    if not callable(getattr(module, "append_live_work", None)):
        raise ValueError(
            f"live-program module {module.__name__} must define append_live_work(work, ctx)"
        )
    return module


def append_live_programs(
    work: list,
    namespaces: Iterable[str],
    ctx: LiveExportContext,
) -> None:
    """Append each requested namespace's ``*_live`` programs onto ``work`` in order."""
    for namespace in namespaces:
        load_namespace(namespace).append_live_work(work, ctx)
