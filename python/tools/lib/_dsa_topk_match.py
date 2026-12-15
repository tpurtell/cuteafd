"""Single-source pure-Python classifier for DSA index_topk / scored_index_topk programs (#564).

Kept separate from ``_dsa_topk_guard.py`` so AOT exporters can decide whether a
program requires the deterministic DSA top-k guard without importing
``_dsa_topk_guard.py`` on non-DSA paths, while widening this matcher
immediately invalidates and enforces the guard across all exporters.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

ALLOW_NONDETERMINISTIC_FLAG = "--allow-nondeterministic-dsa-topk"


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
