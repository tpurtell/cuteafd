"""Family-agnostic comparison of reference values against captured upstream taps.

Our side only: reads capture files, never imports upstream code. A family adapter replays its
reference operators on the upstream operator *inputs* and hands each (reference, upstream) pair to
``Report.add``; ``Report.decide`` then turns the per-candidate errors of one numerical switch into a
verdict with a stated tolerance.

Metrics (reference in F32, upstream in its stored dtype):
  rel_l2     ||ref - up|| / ||up||
  max_abs    max |ref - up|
  cosine     <ref, up> / (||ref|| ||up||)
  exact      fraction of elements where the reference, rounded to the upstream dtype, equals upstream
  ulp_p99    99th percentile of |ref - up| in units of the upstream element's dtype spacing
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path

SCHEMA = "cuteafd.upstream-compare.v1"


def load_taps(path) -> dict:
    from safetensors.torch import load_file
    return load_file(str(path))


def spacing(value):
    """Distance to the next representable number of ``value``'s dtype, as F32 (BF16: 8 mantissa bits)."""
    import torch
    bits = {torch.bfloat16: 8, torch.float16: 11, torch.float32: 24, torch.float64: 53}[value.dtype]
    magnitude = value.float().abs().clamp_min(torch.finfo(torch.float32).tiny)
    return torch.exp2(torch.floor(torch.log2(magnitude)) - (bits - 1))


def metrics(reference, upstream) -> dict:
    """Error of ``reference`` (any float dtype, compared in F32/F64) against the stored ``upstream`` tensor."""
    import torch
    if tuple(reference.shape) != tuple(upstream.shape):
        raise ValueError(f"shape {tuple(reference.shape)} != upstream {tuple(upstream.shape)}")
    if not upstream.is_floating_point():
        equal = (reference.to(upstream.dtype) == upstream).float().mean().item()
        return {"exact": equal, "elements": upstream.numel()}
    ref, up = reference.double().flatten(), upstream.double().flatten()
    for side, values in (("reference", ref), ("upstream", up)):
        if not torch.isfinite(values).all():      # NaN compares unequal to everything: never score it
            raise ValueError(f"{side} tensor has {int((~torch.isfinite(values)).sum())} non-finite values")
    difference = (ref - up).abs()
    norm_up, norm_ref = up.norm().item(), ref.norm().item()
    rounded = reference.to(upstream.dtype)
    ulps = (difference.float() / spacing(upstream).flatten())
    return {
        "rel_l2": (difference.norm().item() / norm_up) if norm_up else (0.0 if not difference.any() else math.inf),
        "max_abs": difference.max().item() if difference.numel() else 0.0,
        "cosine": (torch.dot(ref, up).item() / (norm_up * norm_ref)) if norm_up and norm_ref else float(norm_up == norm_ref),
        "exact": (rounded == upstream).float().mean().item() if upstream.numel() else 1.0,
        "ulp_p99": torch.quantile(ulps[:: max(1, ulps.numel() // 1_000_000)], 0.99).item() if ulps.numel() else 0.0,
        "elements": upstream.numel(),
    }


@dataclass(frozen=True)
class Tolerance:
    """Stated limits for one tap; ``why`` says what noise the limit allows."""
    why: str
    rel_l2_max: float | None = None
    max_abs_max: float | None = None
    exact_min: float | None = None

    def check(self, m: dict) -> bool:
        return ((self.rel_l2_max is None or m.get("rel_l2", 0.0) <= self.rel_l2_max)
                and (self.max_abs_max is None or m.get("max_abs", 0.0) <= self.max_abs_max)
                and (self.exact_min is None or m.get("exact", 1.0) >= self.exact_min))

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}


@dataclass
class Report:
    tolerances: dict
    rows: list = field(default_factory=list)
    decisions: dict = field(default_factory=dict)

    def add(self, *, tap: str, probe: str, layer, variant: str, values: dict) -> dict:
        """One comparison. ``variant`` names the switch setting, ``default`` for the reference defaults."""
        if tap not in self.tolerances:
            raise KeyError(f"no stated tolerance for tap {tap!r}")
        row = {"tap": tap, "probe": probe, "layer": layer, "variant": variant, **values,
               "within": self.tolerances[tap].check(values)}
        self.rows.append(row)
        return row

    def worst(self, tap: str, variant: str, metric: str = "rel_l2", *, layers=None):
        """Worst value of ``metric`` over probes and layers (max; min for 'exact' and 'cosine')."""
        chosen = [row[metric] for row in self.rows
                  if row["tap"] == tap and row["variant"] == variant and metric in row
                  and (layers is None or row["layer"] in layers)]
        if not chosen:
            return None
        return min(chosen) if metric in ("exact", "cosine") else max(chosen)

    def decide(self, switch: str, *, tap: str, candidates: dict, metric: str = "rel_l2", margin: float = 4.0,
               layers=None, note: str = "") -> dict:
        """Verdict for one switch from the worst-case ``metric`` of each candidate's variant on ``tap``.

        ``candidates`` maps a switch value to its variant name. The verdict is *decisive* only when the
        best candidate is within the tap's tolerance and every other candidate is at least ``margin``
        times worse (for 'exact': at least ``margin`` times more mismatching elements); otherwise the
        switch is reported as not distinguishable on this evidence."""
        scores = {value: self.worst(tap, variant, metric, layers=layers) for value, variant in candidates.items()}
        if not scores or any(score is None for score in scores.values()):
            decision = {"switch": switch, "tap": tap, "metric": metric, "scores": scores, "verdict": None,
                        "decisive": False, "note": "no captured data for at least one candidate. " + note}
            self.decisions[switch] = decision
            return decision
        loss = {value: (1.0 - score if metric in ("exact", "cosine") else score) for value, score in scores.items()}
        best = min(loss, key=loss.get)
        tolerance = self.tolerances[tap]
        within = all(row["within"] for row in self.rows
                     if row["tap"] == tap and row["variant"] == candidates[best] and (layers is None or row["layer"] in layers))
        others = [value for value in loss if value != best]
        # a lone candidate has nothing to be separated from: never decisive (review #1491 I3)
        separated = bool(others) and all(loss[value] >= margin * max(loss[best], 1e-30) and loss[value] > 0
                                         for value in others)
        decision = {"switch": switch, "tap": tap, "metric": metric, "scores": scores, "verdict": best,
                    "decisive": bool(within and separated), "within_tolerance": within, "margin": margin,
                    "tolerance": tolerance.as_dict(), "note": note}
        self.decisions[switch] = decision
        return decision

    def summary(self) -> dict:
        """Worst-case metrics per (tap, variant)."""
        table = {}
        for row in self.rows:
            entry = table.setdefault(f"{row['tap']}|{row['variant']}", {"rows": 0, "within": True})
            entry["rows"] += 1
            entry["within"] &= row["within"]
            for key in ("rel_l2", "max_abs", "ulp_p99"):
                if key in row:
                    entry[key] = max(entry.get(key, 0.0), row[key])
            for key in ("exact", "cosine"):
                if key in row:
                    entry[key] = min(entry.get(key, 1.0), row[key])
        return dict(sorted(table.items()))

    def write(self, path, *, extra=None) -> dict:
        result = {"schema": SCHEMA, **(extra or {}),
                  "tolerances": {tap: tolerance.as_dict() for tap, tolerance in sorted(self.tolerances.items())},
                  "decisions": self.decisions, "summary": self.summary(), "rows": self.rows}
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
        return result
