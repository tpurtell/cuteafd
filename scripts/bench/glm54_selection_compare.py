#!/usr/bin/env python3
"""Compares the tokens that a GLM-5.4 server has attended to with those that the reference selects (#1271).

  glm54_selection_compare.py compare DUMP REFERENCE.npz --inputs same|quantized [--from N] [--since MARK.json] [--tokens TOKENS.json] [--json OUT]
  glm54_selection_compare.py mark DUMP > MARK.json
  glm54_selection_compare.py limits REFERENCE.npz ROUNDED.npz...

DUMP is the folder of `CUTEAFD_DIAG_SELECTION_DUMP` (docs/options.md): one file per logical layer, so the two passes of a
looped layer are two files. The .npz files hold the scores of the reference's indexers for one text, from
python/reference/families/glm54/selection.py: `first` (the first row that has to choose), `tokens`, `layers` (logical
layers of the indexers) and `scores<layer>` [rows, tokens], -inf where a row may not look.

Hard checks. They need no scores, allow no difference, and always decide:

* all 49 files are there with the right source, and every row from `first` (or N) to the end of the text is in each;
* all layers have run the same rows in the same steps, repeated ones too, and these steps are those of one request;
* every row names 2,048 tokens, each once and none behind the row; a row before 2,048 names all of its tokens;
* a list of the second pass is exactly the one that its indexer has selected in the first, and the last 128 rows.

A row that was run more than once (a rejected draft is) counts as it was run last. That is only right within one request, so
every request needs a mark of its own, made right before it while the server has nothing else to do; without a mark the request
has to be the only one in DUMP. N has to be the first position that the request has computed itself: 2,048 for a cold prompt,
and the number of reused tokens, if that is larger, after a hit in the prefix cache or when a cancelled request is asked again.
Both are checked.

A list is compared with the reference's only if its row, and all before it, had the same tokens as input. Two kinds of rows have
no such reference. They are NOT COMPARED, neither right nor wrong, and the result is INCOMPLETE (exit 2):

* Drafts of the very last step. Rows of a decode step behind its first one are drafts, and the step after it begins with the
  first row that was not accepted: all before that are the answer's tokens, and what was taken back counts as it was run again.
  Behind the last step nothing says which drafts were accepted. Ask for a few tokens more than the text has, and there are none.
  The dump leaves out rows before CUTEAFD_DIAG_SELECTION_DUMP_FROM, also inside of a step. So a decode step that begins right there
  may have lost its first row, and all of its rows count as drafts.
* Rows from the first token on where the server has answered something else than the reference's text. The files hold no tokens.
  --tokens takes those of the request, the prompt and the whole answer, as a list. Without it both are taken to be the same.

What the hard checks can't see: a wrong list that is as long as it should be and that both passes share, and a repeated step
that was not recorded in any layer. Only the misses show those, and only --inputs same judges them.

How far the lists are from the reference's is measured in misses: tokens of the reference's list that the server's does not
have, as a share of those that a list drawn by chance would miss. Next to 2,048 tokens any two lists are nearly the same, and
that share takes it into account. 0 is the same list, 1 a list that has nothing to do with the reference's. What explains
misses depends on what the indexers get (--inputs):

* same: the server computes with the reference's values, so only rounding differs. ROUNDING is the limit, and decides.
* quantized: the layers in front of an indexer are quantized and the reference's are not. That moves its input by far more
  than rounding does, and nobody has measured how far. So there is no limit: the misses are reported and decide nothing.

`limits` measures the misses of the reference with the server's rounding (ROUNDED), for ROUNDING. It takes MARGIN times the
largest and refuses limits that the list of the row before, of another layer, or shifted by a token would meet.
"""
from __future__ import annotations

import argparse
from collections import Counter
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
DECODE_ROWS = 128                               # the most that a decode step can have, and only those have drafts
# The limit for `--inputs same`, from the reference alone and before any server had written a list. Its reason: index keys and
# queries in FP8, 0.5 to 1% noise on the inputs of INT8 matrices, 3 to 4% on FP8 keys and values. The reference with these misses
# at most 0.0733 over all rows and 0.1951 in one row (text of 3,177 tokens, three indexers); this is twice that. The lists of other
# layers or rows miss 0.98 and more there.
ROUNDING = dict(all=0.147, row=0.390)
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


def broken(file, second) -> list[tuple[str, int]]:
    """What no list may be, whatever was selected: how many rows are, and the first position."""
    positions, ids = file["position"].astype(np.int64), file["ids"].astype(np.int64)
    used = np.arange(ids.shape[1]) < file["count"][:, None]
    count = file["count"].astype(np.int64)
    token, kind = ids // file["heads"], ids % file["heads"]
    own, window = used & (kind == 0), used & (kind == 1)
    found = {
        "have another number of tokens than they say": (count < 0) | (count > ids.shape[1]) | (~used & (ids != -1)).any(-1),
        "name a token twice, or not in order": (used[:, 1:] & (ids[:, 1:] <= ids[:, :-1])).any(-1),
        "name a token behind them, or have another frontier": (used & ((ids < 0) | (token > positions[:, None]))).any(-1) | (file["frontier"] != positions + 1),
        f"do not have {TOPK} tokens": (own.sum(-1) != TOPK) & (positions >= TOPK),
        f"leave tokens out, with no more than {TOPK} to choose from": (own.sum(-1) != positions + 1) & (positions < TOPK),
    }
    if second:
        found["have another window"] = (window.sum(-1) != np.minimum(positions + 1, WINDOW)) | (window & (token <= positions[:, None] - WINDOW)).any(-1)
    return [(what, rows) for what, rows in ((what, positions[rows]) for what, rows in found.items()) if len(rows)]


def recorded_from(dump) -> int:
    """The first position that the dump keeps. What a step has before it is not in the files."""
    with open(Path(dump) / "manifest.jsonl") as file:
        return int(json.loads(file.readline())["from"])


def clipped(first, rows, kept) -> np.ndarray:
    """Which steps may have had rows before ``kept``, the first position that is recorded: decode steps that begin right there."""
    return (first == kept) & (rows <= DECODE_ROWS) & (kept > 0)


def one_request(steps, positions, start, kept) -> list[str]:
    """Why these rows, in the order in which they ran, are not those of one request that begins at ``start``."""
    faults = []
    same = steps[1:] == steps[:-1]
    if (positions[1:][same] != positions[:-1][same] + 1).any() or (np.diff(steps) < 0).any() or (np.diff(steps) > 1).any():
        faults.append("a step has rows that do not follow each other, or a step is missing")
    begins = np.flatnonzero(np.r_[True, ~same])
    first, last = positions[begins], positions[np.r_[begins[1:] - 1, len(positions) - 1]]
    # Several steps can begin with the first row that is kept, if each of them began before it.
    cut = clipped(first, last - first + 1, kept)
    # The next step may only take drafts back: rows of a decode step, and not its first one.
    again = (first[1:] <= first[:-1]) & ~(cut[1:] & cut[:-1]) | (first[1:] <= last[:-1]) & (last[:-1] - first[:-1] >= DECODE_ROWS)
    gap = first[1:] > last[:-1] + 1
    if again.any():
        faults.append(f"position {first[1:][again][0]} is run after a step with {first[:-1][again][0]} to {last[:-1][again][0]}, which can't be a rejected draft: more than one request, or not in order. "
                      "Every request needs a mark of its own")
    if gap.any():
        faults.append(f"no step has run position {last[:-1][gap][0] + 1}, and the next one begins at {first[1:][gap][0]}")
    if max(int(first[0]), TOPK) != start:
        faults.append(f"the request begins at position {first[0]}, and the comparison at {start}: --from has to be the first position that it computed itself")
    return faults


def settled(steps, positions, kept) -> np.ndarray:
    """Which of these rows, in the order in which they ran, had a token of the request as input and not a draft that was or may have been rejected."""
    begins = np.flatnonzero(np.r_[True, steps[1:] != steps[:-1]])
    first, rows = positions[begins], np.diff(np.r_[begins, len(positions)])
    # A step begins with the first row that the one before has not settled. More rows than a decode step can have are a prompt's.
    until = np.r_[first[1:], first[-1] + (rows[-1] if rows[-1] > DECODE_ROWS else 0 if clipped(first, rows, kept)[-1] else 1)]
    return positions < np.repeat(until, rows)


def compare(dump, reference, allowed, *, start=None, since=None, served=None) -> tuple[list[dict], list[str]]:
    """A line per layer, and what is wrong. ``allowed``: the most misses over all rows and in one row, or None to judge no list by them.
    ``served``: the tokens of the request, if they are known. A line's ``drafts`` and ``other`` are the positions without a reference for
    the same input: drafts of the last step (`settled`), and rows with or behind another token."""
    first, tokens, scores = load(reference)
    first = first if start is None else start
    if not TOPK <= first < len(tokens):
        raise ValueError(f"no rows from {first} on in a text of {len(tokens)} tokens")
    positions, wanted, files, faults, lines = np.arange(first, len(tokens)), sources(), {}, [], []
    found = {int(path.stem[6:]) for path in Path(dump).glob("layer-*.bin")}
    if found != set(wanted):
        faults.append(f"layers missing: {sorted(set(wanted) - found)}, not expected: {sorted(found - set(wanted))}")
    # The rows from this position on had another text as input than the reference.
    served = tokens if served is None else np.asarray(served)
    same = np.r_[served[:len(tokens)] == tokens[:len(served)], False]
    parting = int(np.argmin(same))
    runs, sure, kept = {}, {}, recorded_from(dump)
    for layer in sorted(found & set(wanted)):
        file, second = read_layer(Path(dump) / f"layer-{layer:03}.bin"), layer in SECOND
        header = dict(layer=layer, source=wanted[layer], heads=2 if second else 1, unit_tokens=1, width=TOPK + (WINDOW if second else 0))
        if any(file[key] != value for key, value in header.items()):
            faults.append(f"layer {layer}: the file says {({key: file[key] for key in header})}, expected {header}")
            continue
        for what, at in broken(file, second):
            faults.append(f"layer {layer} ({part(layer)}): {len(at)} rows {what}, the first at position {at[0]}")
        skip = (since or {}).get(f"layer-{layer:03}.bin", 0)
        if skip > len(file["position"]):
            faults.append(f"layer {layer}: {len(file['position'])} rows, and {skip} when the mark was made: a mark of another folder")
            continue
        steps = file["step"][skip:].astype(np.int64)
        runs[layer] = steps - (steps[0] if len(steps) else 0), file["position"][skip:]
        last = {int(position): row for row, position in enumerate(file["position"]) if row >= skip}
        gone = [int(p) for p in positions if int(p) not in last]
        if gone:
            faults.append(f"layer {layer}: {len(gone)} rows are missing, the first at position {gone[0]}")
            continue
        known = settled(*runs[layer], kept)
        sure[layer] = np.array([known[last[int(position)] - skip] for position in positions])
        files[layer] = np.zeros((len(positions), len(tokens)), bool)
        for own, position in zip(files[layer], positions):
            row = last[int(position)]
            ids = file["ids"][row][:file["count"][row]]
            token = ids[ids % file["heads"] == 0] // file["heads"]
            own[token[(token >= 0) & (token < len(tokens))]] = True
    # Before anything is said about the last run of a row: it is the last one only if every layer has run the same.
    kinds = Counter((steps.tobytes(), at.tobytes()) for steps, at in runs.values())
    if kinds:
        usual = kinds.most_common(1)[0][0]
        others = [layer for layer, (steps, at) in runs.items() if (steps.tobytes(), at.tobytes()) != usual]
        if others:
            faults.append(f"layers {others} have run other rows than the others, or in another order or other steps")
        for steps, at in {(steps.tobytes(), at.tobytes()): (steps, at) for steps, at in runs.values()}.values():
            faults.extend(one_request(steps, at, first, kept) if len(at) else ["nothing was run since the mark"])
    for layer, own in files.items():
        source, sound = wanted[layer], sure[layer] & (positions < parting)
        line = dict(layer=layer, part=part(layer), source=source, rows=int(sound.sum()), other=[int(p) for p in positions[positions >= parting]],
                    drafts=[int(p) for p in positions[~sure[layer] & (positions < parting)]])
        if layer in SECOND:
            line["physical"] = layer - 28
            if source in files:
                bad = (own != files[source]).any(-1)
                line["as_selected"] = bool(not bad.any())
                if bad.any():
                    faults.append(f"layer {layer} (second pass): {bad.sum()} rows do not have the list that layer {source} selected in the "
                                  f"first pass, the first at position {positions[bad][0]}")
        if source in scores and sound.any():
            part_of = scores[source][first - (len(tokens) - len(scores[source])):][sound]
            right, own = chosen(part_of), own[sound]
            line |= misses(right, own, positions[sound])
            # How far from the edge the server and the reference disagree, in standard deviations of the row's scores.
            finite = np.where(np.isfinite(part_of), part_of, np.nan)
            ordered = -np.sort(-part_of, axis=-1)
            edge = (ordered[:, TOPK - 1:TOPK + 1].sum(-1) / 2)[:, None]
            distance = np.abs(finite - edge) / np.nanstd(finite, axis=-1)[:, None]
            line["farthest"] = float(np.nanmax(np.where(right ^ own, distance, 0)))
            for key, what in (("all", "over all rows"), ("row", "in one row")):
                if allowed is not None and not line[key] <= allowed[key]:
                    faults.append(f"layer {layer} ({part(layer)}): misses {line[key]:.3f} of a chance list {what}, allowed {allowed[key]:.3f}")
        lines.append(line)
    if not any("matching" in line or line["drafts"] or line["other"] for line in lines):
        faults.append("no list could be compared with the reference")
    return lines, faults


def report(lines, faults, allowed) -> None:
    known = [line for line in lines if "matching" in line]
    print("layer  part         list of  matching  worst row (position)  misses: all rows, worst row  farthest")
    for line in known:
        print(f"{line['layer']:5}  {line['part']:11}  {line['source']:7}  {line['matching']:8.2%}  {line['worst']:9.2%} ({line['worst_position']:6})"
              f"  {line['all']:17.3f}, {line['row']:.3f}      {line['farthest']:.2f} sd")
    if allowed is None:
        print("NOT JUDGED: whether the indexers have chosen the right tokens. Their inputs are quantized and nobody has measured what that may\n"
              "change, so the numbers above have no limit. Lists that are swapped or shifted in both passes alike would pass here.")
    else:
        print(f"allowed for rounding: {allowed['all']:.3f} over all rows, {allowed['row']:.3f} in one row")
    unknown = [line["layer"] for line in lines if "matching" not in line]
    if unknown:
        print(f"without a reference: {len(unknown)} layers, {unknown}")
    left = set()
    for kind, why in (("drafts", "ran as drafts of the last step, and nothing says whether they were accepted"),
                      ("other", "had other tokens as input than the reference: the server's answer goes on differently")):
        at = sorted({position for line in lines for position in line[kind]})
        left.update(at)
        if at:
            print(f"NOT COMPARED: {len(at)} rows from position {at[0]} to {at[-1]} {why}. That is neither for nor against their lists")
    second = [line for line in lines if line["layer"] in SECOND]
    print(f"second pass: {sum(line.get('as_selected', False) for line in second)} of {len(SECOND)} layers have exactly the list of the first pass")
    for fault in faults:
        print("WRONG:", fault)
    print("DIFFERENT" if faults else f"INCOMPLETE: {'nothing wrong in the rows that were compared' if known else 'no row was compared'}, and {len(left)} rows were not" if left else "HARD CHECKS PASSED, the choice of the tokens is not judged" if allowed is None else "EQUAL up to rounding")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("limits"); sub.add_argument("reference"); sub.add_argument("rounded", nargs="+")
    sub = commands.add_parser("mark"); sub.add_argument("dump")
    sub = commands.add_parser("compare"); sub.add_argument("dump"); sub.add_argument("reference"); sub.add_argument("--inputs", choices=["same", "quantized"], required=True)
    sub.add_argument("--from", dest="start", type=int); sub.add_argument("--tokens"); sub.add_argument("--since"); sub.add_argument("--json")
    args = parser.parse_args()
    if args.command == "limits":
        print(json.dumps(limits(args.reference, args.rounded), indent=1))
        return 0
    if args.command == "mark":
        print(json.dumps(mark(args.dump)))
        return 0
    allowed = ROUNDING if args.inputs == "same" else None
    since = json.loads(Path(args.since).read_text()) if args.since else None
    served = json.loads(Path(args.tokens).read_text()) if args.tokens else None
    lines, faults = compare(args.dump, args.reference, allowed, start=args.start, since=since, served=served)
    if served is None:
        print("ASSUMED: the server's tokens are those of the reference's text (no --tokens)")
    report(lines, faults, allowed)
    if args.json:
        Path(args.json).write_text(json.dumps(dict(lines=lines, faults=faults, inputs=args.inputs, limits=allowed), indent=1))
    return 1 if faults else 2 if any(line["drafts"] or line["other"] for line in lines) else 0


if __name__ == "__main__":
    sys.exit(main())
