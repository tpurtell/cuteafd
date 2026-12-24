#!/usr/bin/env python3
"""Compares the tokens that a GLM-5.4 server has attended to with those that the reference selects (#1271).

  glm54_selection_compare.py limits REFERENCE.npz ROUNDED.npz... > LIMITS.json
  glm54_selection_compare.py mark DUMP > MARK.json
  glm54_selection_compare.py compare DUMP REFERENCE.npz LIMITS.json [--from N] [--since MARK.json] [--json OUT]

DUMP is the folder of `CUTEAFD_DIAG_SELECTION_DUMP` (docs/options.md): one file per logical layer, so the two passes of a
looped layer are two files. The .npz files hold the scores of the reference's indexers for one text, from
python/reference/families/glm54/selection.py: `first` (the first row that has to choose), `tokens`, `layers` (logical
layers of the indexers) and `scores<layer>` [rows, tokens], -inf where a row may not look.

Checked, for every row from `first` (or N) to the end of the text:

* all 49 files are there with the right source, and every row is in each of them;
* a list of the first pass, the prelude or the coda has the reference's tokens, up to what rounding explains;
* a list of the second pass is exactly the one that its indexer has selected in the first, and the last 128 rows.

A row that was run more than once (a rejected draft is) counts as it was run last, so the text has to be the only
one of its length since MARK. The third check needs no reference. Layers that REFERENCE does not have are named.

How far lists differ is measured in misses: tokens of the reference's list that the server's does not have, as a share of
those that a list drawn by chance would miss. Next to 2,048 tokens any two lists are nearly the same, and that share takes
it into account. 0 is the same list, 1 a list that has nothing to do with the reference's.
`limits` measures this for the reference with the server's rounding (ROUNDED) and allows MARGIN times the largest value;
it refuses limits that the list of the row before, of another layer, or shifted by a token would meet.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sparse_selection_study import read_layer  # noqa: E402

TOPK, WINDOW = 2048, 128
INDEXERS = [0, 1, 2, *range(6, 75, 4)]          # physical layers
SECOND = range(54, 82)                          # logical layers of the second pass over the physical layers 26 to 53
MARGIN = 2.0
# A single row is judged only if chance would miss this many tokens of its list.
LEAST = 64


def sources() -> dict[int, int]:
    """Recorded logical layer -> the logical layer whose indexer has selected its list."""
    first = {p if p < 54 else p + 28 for p in INDEXERS}
    return {layer: layer for layer in first} | {layer: max(p for p in first if p <= layer - 28) for layer in SECOND}


def part(layer: int) -> str:
    return "prelude" if layer < 26 else "first pass" if layer < 54 else "second pass" if layer < 82 else "coda"


def chosen(scores: np.ndarray) -> np.ndarray:
    """The reference's lists as a mask; of equal scores the lower token wins."""
    order = np.argsort(-scores, axis=-1, kind="stable")[:, :TOPK]
    mask = np.zeros(scores.shape, bool)
    np.put_along_axis(mask, order, True, -1)
    return mask


def by_chance(positions: np.ndarray) -> np.ndarray:
    """Misses of a list drawn by chance."""
    return TOPK * (positions + 1 - TOPK) / (positions + 1)


def misses(right: np.ndarray, other: np.ndarray, positions: np.ndarray) -> dict:
    """How far ``other`` is from ``right`` (masks by row): over all rows, and in the worst row that says something."""
    missed, chance = (right & ~other).sum(-1), by_chance(positions)
    judged = chance >= LEAST
    return dict(all=float(missed.sum() / chance.sum()), row=float((missed / chance)[judged].max()) if judged.any() else 0.0,
                matching=float(1 - missed.mean() / TOPK), worst=float(1 - missed.max() / TOPK),
                worst_position=int(positions[missed.argmax()]))


def load(path) -> tuple[int, np.ndarray, dict[int, np.ndarray]]:
    with np.load(path) as file:
        scores = {int(layer): file[f"scores{layer}"] for layer in file["layers"]}
        return int(file["first"]), file["tokens"], scores


def limits(reference, rounded) -> dict:
    first, tokens, scores = load(reference)
    if first != TOPK:
        raise ValueError(f"the reference's rows begin at {first}, not at {TOPK}")
    positions = np.arange(first, len(tokens))
    right = {layer: chosen(s) for layer, s in scores.items()}
    normal, wrong = {}, {}
    for path in rounded:
        _, others, scores = load(path)
        if not np.array_equal(tokens, others):
            raise ValueError(f"{path} is for another text")
        normal[Path(path).stem] = {layer: misses(right[layer], chosen(s), positions) for layer, s in scores.items()}
    for layer, mask in right.items():
        # Compared from the second row on, which is the first with a row before it here.
        wrong[f"{layer}: the row before"] = misses(mask[1:], mask[:-1], positions[1:])
        wrong[f"{layer}: a token too high"] = misses(mask, np.roll(mask, 1, -1), positions)
        for other in right:
            if other != layer:
                wrong[f"{layer}: layer {other}"] = misses(mask, right[other], positions)
    out = {}
    for key in ("all", "row"):
        out[key] = MARGIN * max(m[key] for of in normal.values() for m in of.values())
        # The worst row of a wrong list says little; a wrong list has to fail as a whole.
        near = min(wrong, key=lambda name: wrong[name]["all"])
        if out[key] >= wrong[near]["all"] / 1.5:
            raise ValueError(f"rounding explains misses of {out[key]:.3f}, and a wrong list ({near}) has only {wrong[near]['all']:.3f}")
    return dict(limits=out, margin=MARGIN, tokens=len(tokens), normal=normal, wrong=wrong)


def mark(dump) -> dict:
    return {path.name: len(read_layer(path)["position"]) for path in sorted(Path(dump).glob("layer-*.bin"))}


def compare(dump, reference, allowed, *, start=None, since=None) -> tuple[list[dict], list[str]]:
    """A line per layer, and what is wrong."""
    first, tokens, scores = load(reference)
    first = first if start is None else start
    if not TOPK <= first < len(tokens):
        raise ValueError(f"no rows from {first} on in a text of {len(tokens)} tokens")
    positions, wanted, files, faults, lines = np.arange(first, len(tokens)), sources(), {}, [], []
    found = {int(path.stem[6:]) for path in Path(dump).glob("layer-*.bin")}
    if found != set(wanted):
        faults.append(f"layers missing: {sorted(set(wanted) - found)}, not expected: {sorted(found - set(wanted))}")
    for layer in sorted(found & set(wanted)):
        file, second = read_layer(Path(dump) / f"layer-{layer:03}.bin"), layer in SECOND
        header = dict(layer=layer, source=wanted[layer], heads=2 if second else 1, unit_tokens=1, width=TOPK + (WINDOW if second else 0))
        if any(file[key] != value for key, value in header.items()):
            faults.append(f"layer {layer}: the file says {({key: file[key] for key in header})}, expected {header}")
            continue
        skip = (since or {}).get(f"layer-{layer:03}.bin", 0)
        last = {int(position): row for row, position in enumerate(file["position"]) if row >= skip}
        gone = [int(p) for p in positions if int(p) not in last]
        if gone:
            faults.append(f"layer {layer}: {len(gone)} rows are missing, the first at position {gone[0]}")
            continue
        rows = [last[int(p)] for p in positions]
        kinds = np.zeros((2, len(positions), len(tokens)), bool)
        strange = None
        for n, row in enumerate(rows):
            ids = file["ids"][row][:file["count"][row]]
            token, kind = ids // file["heads"], ids % file["heads"]
            if len(ids) and token.max() >= len(tokens) or file["frontier"][row] != positions[n] + 1:
                strange = strange or f"position {positions[n]} names a token past the text, or has another frontier"
                continue
            kinds[kind, n, token] = True
        if strange:
            faults.append(f"layer {layer}: {strange}")
            continue
        files[layer] = kinds
    for layer, (own, window) in files.items():
        source, line = wanted[layer], dict(layer=layer, part=part(layer), source=wanted[layer])
        if layer in SECOND:
            line["physical"] = layer - 28
            right = np.zeros_like(window)
            for n, position in enumerate(positions):
                right[n, position + 1 - WINDOW:position + 1] = True
            bad = (window != right).any(-1)
            if bad.any():
                faults.append(f"layer {layer} (second pass): {bad.sum()} rows have another window, the first at position {positions[bad][0]}")
            if source in files:
                bad = (own != files[source][0]).any(-1)
                line["as_selected"] = bool(not bad.any())
                if bad.any():
                    faults.append(f"layer {layer} (second pass): {bad.sum()} rows do not have the list that layer {source} selected in the "
                                  f"first pass, the first at position {positions[bad][0]}")
        counts = own.sum(-1)
        if (counts != TOPK).any():
            n = int((counts != TOPK).argmax())
            faults.append(f"layer {layer}: position {positions[n]} has {counts[n]} tokens, not {TOPK}")
        if source in scores:
            part_of = scores[source][first - (len(tokens) - len(scores[source])):]
            right = chosen(part_of)
            line |= misses(right, own, positions)
            # How far from the edge the server and the reference disagree, in standard deviations of the row's scores.
            finite = np.where(np.isfinite(part_of), part_of, np.nan)
            ordered = -np.sort(-part_of, axis=-1)
            edge = (ordered[:, TOPK - 1:TOPK + 1].sum(-1) / 2)[:, None]
            distance = np.abs(finite - edge) / np.nanstd(finite, axis=-1)[:, None]
            line["farthest"] = float(np.nanmax(np.where(right ^ own, distance, 0)))
            for key, what in (("all", "over all rows"), ("row", "in one row")):
                if not line[key] <= allowed["limits"][key]:
                    faults.append(f"layer {layer} ({part(layer)}): misses {line[key]:.3f} of a chance list {what}, allowed {allowed['limits'][key]:.3f}")
        lines.append(line)
    if not any("matching" in line for line in lines):
        faults.append("no list could be compared with the reference")
    return lines, faults


def report(lines, faults, allowed) -> None:
    known = [line for line in lines if "matching" in line]
    print("layer  part         list of  matching  worst row (position)  misses: all rows, worst row  farthest")
    for line in known:
        print(f"{line['layer']:5}  {line['part']:11}  {line['source']:7}  {line['matching']:8.2%}  {line['worst']:9.2%} ({line['worst_position']:6})"
              f"  {line['all']:17.3f}, {line['row']:.3f}      {line['farthest']:.2f} sd")
    print(f"allowed: {allowed['limits']['all']:.3f} over all rows, {allowed['limits']['row']:.3f} in one row")
    unknown = [line["layer"] for line in lines if "matching" not in line]
    if unknown:
        print(f"without a reference: {len(unknown)} layers, {unknown}")
    second = [line for line in lines if line["layer"] in SECOND]
    print(f"second pass: {sum(line.get('as_selected', False) for line in second)} of {len(SECOND)} layers have exactly the list of the first pass")
    for fault in faults:
        print("WRONG:", fault)
    print("DIFFERENT" if faults else "EQUAL up to rounding")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("limits"); sub.add_argument("reference"); sub.add_argument("rounded", nargs="+")
    sub = commands.add_parser("mark"); sub.add_argument("dump")
    sub = commands.add_parser("compare"); sub.add_argument("dump"); sub.add_argument("reference"); sub.add_argument("limits")
    sub.add_argument("--from", dest="start", type=int); sub.add_argument("--since"); sub.add_argument("--json")
    args = parser.parse_args()
    if args.command == "limits":
        print(json.dumps(limits(args.reference, args.rounded), indent=1))
        return 0
    if args.command == "mark":
        print(json.dumps(mark(args.dump)))
        return 0
    allowed = json.loads(Path(args.limits).read_text())
    since = json.loads(Path(args.since).read_text()) if args.since else None
    lines, faults = compare(args.dump, args.reference, allowed, start=args.start, since=since)
    report(lines, faults, allowed)
    if args.json:
        Path(args.json).write_text(json.dumps(dict(lines=lines, faults=faults, limits=allowed["limits"]), indent=1))
    return int(bool(faults))


if __name__ == "__main__":
    sys.exit(main())
