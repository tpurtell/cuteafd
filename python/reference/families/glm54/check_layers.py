#!/usr/bin/env python3
"""Single layers on the real weights, before the long run: each gets the same input in every arm.

Takes the texts a pilot kept (OUT/taps) through the pilot's own layers, then through the first
and the last looped layer in both passes, which start from the pilot's last state. Per layer:

* our fixed-row tiles against transformers' own untiled code, and against that code with a mistake;
* rows in which the two chose another expert or another selected position. Such a row jumps
  however small the rounding is, so it is judged by its choice, see ``tipped`` and ``allowed``.
  All other rows are judged by their error;
* bit for bit: the rows a shorter text shares with a longer one, and the output beside replies.py.

For the pilot's layers the two also run apart from the embedding on, each on its own results,
as in ``pilot.py compare``; that is reported, not judged. Layers with experts also get their
reply sizes (replies.py), from these texts only.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import layer_major
from families.glm54 import model, replies
from families.glm54.golden import Family

ERROR = 1e-4  # relative, of the worst row; a planted mistake must reach ten times that over all rows
SCORES = 1e-5  # what rounding may change in a row's scores: the router's as they are (they lie between 0 and
#                1), the indexer's, a sum over heads without a fixed scale, relative to the row's largest
TIPPED, PAIRS = 0.005, 2  # share of rows, and exchanged candidates in one row
CUTS = ((576, 640), (2100, None))  # within the top-k limit, and past it


def next_row_visible(family):
    """Every row also sees the one after it: noticed where a layer selects for itself."""
    official = model.additive_mask

    def mask(factory, config, hidden, sequence):
        value = official(factory, config, hidden, sequence).clone()
        rows = sequence[0, :-1]
        value[..., rows, rows + 1] = 0
        return value
    return "every row sees the next one", model, "additive_mask", mask


def window_too_short(family):
    """The second pass sees one row less of its own window."""
    official = family.reference.create_sliding_window_causal_mask
    size = family.config.loop_swa_window

    def mask(**kwargs):
        import torch
        value = official(**kwargs).clone()
        rows = torch.arange(size - 1, value.shape[-1], device=value.device)
        value[..., rows, rows - size + 1] = torch.finfo(value.dtype).min
        return value
    return "window one row too short", family.reference, "create_sliding_window_causal_mask", mask


def gate_left_out(family):
    return "blend left out", model, "damp_blend", lambda gate, anchor, hidden: hidden


def previous_row_missing(carry, selector):
    """A selection from another layer lacks the row before each row."""
    import torch
    ids = carry[f"topk{selector}"]
    own = torch.arange(ids.shape[1], device=ids.device, dtype=ids.dtype)[None, :, None]
    return {**carry, f"topk{selector}": torch.where(ids == own - 1, own, ids)}


class Choices:
    """What one forward chose and by which scores: experts, and tokens where the layer selects them itself."""

    def __init__(self, module):
        self.gate, self.made = getattr(module[0].mlp, "gate", None), {}

    def __enter__(self):
        import shape_invariant
        import torch
        self.topk, tiles = shape_invariant.fixed_index_topk, []

        def keep(gate, _args, output):
            scores = output[0].float().sigmoid() + gate.e_score_correction_bias
            self.made["experts"] = (scores, torch.zeros_like(scores, dtype=torch.bool).scatter_(1, output[2], True),
                                    gate.top_k)

        def topk(scores, slots):
            tiles.append(scores[0])
            return self.topk(scores, slots)
        shape_invariant.fixed_index_topk, self.tiles = topk, tiles
        self.handle = self.gate.register_forward_hook(keep) if self.gate is not None else None
        return self

    def __exit__(self, *_):
        import shape_invariant
        shape_invariant.fixed_index_topk = self.topk
        if self.handle is not None:
            self.handle.remove()

    def selected(self, ids, slots):
        """Adds the layer's own selection, [1, rows, slots], to the scores of its tiles."""
        import torch
        import torch.nn.functional as F
        rows = ids.shape[1]
        scores = torch.cat([F.pad(tile[:, :rows], (0, max(0, rows - tile.shape[1]))) for tile in self.tiles])[:rows]
        chosen = torch.zeros((rows, rows), dtype=torch.bool, device=ids.device).scatter_(1, ids[0].long(), True)
        self.made["selection"] = scores.masked_fill(~torch.ones_like(chosen).tril(), -torch.inf), chosen.tril(), slots
        self.tiles.clear()


def stable_topk(scores, slots):
    """What a stable descending sort chooses: of equal scores the lower position. -inf is never chosen."""
    import torch
    order = scores.argsort(dim=-1, descending=True, stable=True)[..., :slots]
    return torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, order, True) & scores.isfinite()


def a_topk(scores, chosen, slots):
    """Whether a choice is one of the possible top-k of its scores, whichever way equal ones are ordered."""
    import torch
    seen = scores.isfinite()
    last = scores.masked_fill(~chosen, torch.inf).amin(-1)
    first = scores.masked_fill(chosen | ~seen, -torch.inf).amax(-1)
    return (chosen.sum(-1) == seen.sum(-1).clamp_max(slots)) & ~(chosen & ~seen).any(-1) & (last >= first), last == first


def tipped(mine, theirs):
    """(mask of the rows that chose differently, one entry for each and what it chose).

    The two may differ only because rounding moved scores across the cutoff, so each choice must
    follow from its own scores. Ours must be the stable top-k: equal scores leave nothing open.
    So must transformers' selection of tokens: it calls ``topk``, which leaves the order of equal
    scores open (modeling_glm_loop.py:260), but both arms run it with the stable order. The
    router's ``topk(sorted=False)`` (:528) runs as it is, so theirs may be any valid top-k.
    """
    import torch
    rows, entries = None, []
    for what, (scores, chosen, slots) in mine.made.items():
        others, other, _ = theirs.made[what]
        different = (chosen != other).any(-1)
        rows = different if rows is None else rows | different
        for row in different.nonzero()[:, 0].tolist():
            a, b, picked, taken = scores[row], others[row], chosen[row], other[row]
            seen = a.isfinite()
            ours, tie = a_topk(a, picked, slots)
            valid, their_tie = a_topk(b, taken, slots)
            lost, gained = picked & ~taken, taken & ~picked
            exact, exchanged = a.double(), a.double()[lost | gained]
            rejected = exact[seen & ~picked]
            last = exact[picked].min()
            first = rejected.max() if len(rejected) else last  # chosen too many; ours_follows is false then
            difference = (exact - b.double())[seen].abs().max()
            entries.append({
                "row": row, "what": what, "pairs": int(max(lost.sum(), gained.sum())), "gap": (last - first).item(),
                "score_difference": difference.item(), "largest_score": exact[seen].abs().max().item(),
                "tie": bool(tie | their_tie), "same_scores": torch.equal(a[seen], b[seen]),
                "lost_as_gained": bool(lost.sum() == gained.sum()),
                "ours_follows": bool(ours) and torch.equal(picked, stable_topk(a, slots)),
                "theirs_follows": bool(valid) and (what == "experts" or torch.equal(taken, stable_topk(b, slots))),
                # Both sides of the cutoff, and every exchanged candidate, lie within what rounding moved.
                "close": bool(difference > 0 and 0 <= last - first <= 2 * difference
                              and (exchanged <= last + 2 * difference).all()
                              and (exchanged >= first - 2 * difference).all())})
    return rows, entries


def allowed(entry):
    scale = entry["largest_score"] if entry["what"] == "selection" else 1.0
    return (entry["ours_follows"] and entry["theirs_follows"] and entry["lost_as_gained"] and not entry["same_scores"]
            and entry["close"] and entry["score_difference"] < SCORES * scale and entry["pairs"] <= PAIRS)


def shorter(carry, rows, family):
    """The state of the text's first ``rows`` rows; every tensor is [..., rows, width]."""
    import torch
    result = {}
    for name, value in carry.items():
        value = value[..., :rows, :]
        if name.startswith("topk") and rows <= family.config.index_topk:
            # All earlier rows, then the row itself again, as the indexer leaves them.
            at = torch.arange(rows, device=value.device, dtype=value.dtype)
            value = torch.minimum(at[None, :], at[:, None])[None]
        result[name] = value
    return result


def tap(root, wid, layer, name, width, device):
    import numpy as np
    import torch
    values = np.fromfile(root / wid / f"layer{layer:03d}.{name}.bin", "<i4" if name == "selection" else "<f4")
    return torch.from_numpy(values.reshape(1, -1, width)).to(device)


def relative(a, b, without=None):
    """Error over all rows, of the worst row, and how many rows are above ERROR."""
    a, b = a[0].double(), b[0].double()
    if without is not None:
        a, b = a[~without], b[~without]
    rows = (a - b).norm(dim=-1) / b.norm(dim=-1)
    return [((a - b).norm() / b.norm()).item(), rows.max().item(), (rows > ERROR).sum().item()]


def bits(a, b):
    import torch
    return a.shape == b.shape and torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))


def check(family, taps, texts, layers, out):
    """Yields one row per layer. ``layers``: how many the pilot computed."""
    import torch
    limit, width = family.config.index_topk, family.config.hidden_size
    first, last = ([i for i, step in enumerate(family.steps) if getattr(step, name)] for name in ("first", "last"))
    order = [*range(layers), first[0], last[0], first[1], last[1]]
    lengths = {wid: (taps / wid / "layer000.hidden.bin").stat().st_size // (4 * width) for wid in texts}
    inputs = {wid: family.embed(tokens) for wid, tokens in texts.items()}
    carries = {wid: {} for wid in texts}
    apart = {wid: (hidden, {}) for wid, hidden in inputs.items()}  # the untiled code on its own results
    family.release_outer()
    recorder = replies.Replies(family, out)
    for index in order:
        step = family.steps[index]
        family.check_layer(index)
        module = family.load_layer(index)
        experts = hasattr(module[0].mlp, "experts")
        row = {"logical": index, "physical": step.physical, "cycle": step.cycle,
               "tiled": {}, "tipped": {}, "other_rows": {}, "mistakes": {},
               "same_bits_as_a_longer_text": True, "same_bits_beside_the_recorder": True}
        plants = [plant(family) for plant in (*([next_row_visible] if step.selects else ()),
                                              *([window_too_short] if step.cycle else ()),
                                              *([gate_left_out] if step.last else ()))]

        cuts, recorded, matched = [], [], []

        def run(hidden, carry, geometry=family.geometry, observer=lambda *_: nullcontext()):
            with geometry(), observer(module, index):
                return model.step_forward(family.reference, family.config, step, module, family.rotary, hidden, carry)
        for wid in texts:
            hidden, carry = inputs[wid], carries[wid]
            if not step.selects and f"topk{step.selector}" not in carry:
                # The last looped layers read a selection of layers this check leaves out: take the latest one.
                carry = {**carry, f"topk{step.selector}": carry[max((k for k in carry if k.startswith("topk")),
                                                                     key=lambda k: int(k[4:]))]}
            def choosing(hidden, carry, geometry):
                with Choices(module) as choices:
                    output, made = run(hidden, carry, geometry)
                if step.selects:
                    choices.selected(made[f"topk{step.selector}"], limit)
                return choices, output, made
            mine, tiled, written = choosing(hidden, carry, family.geometry)
            theirs, official, _ = choosing(hidden, carry, family.official_geometry)
            row["tiled"][wid] = relative(tiled, official)
            rows, row["tipped"][wid] = tipped(mine, theirs)
            # Also where both agree: our selection is the stable top-k in every row. The router's ties are only counted.
            if step.selects:
                scores, chosen, slots = mine.made["selection"]
                stable = torch.equal(chosen, stable_topk(scores, slots))
                row["stable_selection"] = row.get("stable_selection", True) and stable
            if "experts" in mine.made:
                row.setdefault("router_ties", {})[wid] = int(a_topk(*mine.made["experts"])[1].sum())
            row["other_rows"][wid] = relative(tiled, official, rows)
            if index < layers:
                there, output, made = choosing(*apart[wid], family.official_geometry)
                rows, entries = tipped(mine, there)
                row.setdefault("from_the_embedding", {})[wid] = {
                    "error": relative(tiled, output), "other_rows": relative(tiled, output, rows), "tipped": entries}
                apart[wid] = output, {**apart[wid][1], **made}
            for name, owner, attribute, wrong in plants:
                right = getattr(owner, attribute)
                setattr(owner, attribute, wrong)
                try:
                    row["mistakes"].setdefault(name, {})[wid] = relative(run(hidden, carry, family.official_geometry)[0],
                                                                         official)
                finally:
                    setattr(owner, attribute, right)
            if not step.selects:
                wrong = run(hidden, previous_row_missing(carry, step.selector), family.official_geometry)[0]
                row["mistakes"].setdefault("selection lacks the row before", {})[wid] = relative(wrong, official)
            for rows, longer in CUTS:
                longer = longer or lengths[wid]
                if rows < longer <= lengths[wid]:
                    a, b = (run(hidden[:, :n], shorter(carry, n, family))[0] for n in (rows, longer))
                    row["same_bits_as_a_longer_text"] &= bits(a, b[:, :rows])
                    cuts.append((wid, rows, longer))
            if experts:
                row["same_bits_beside_the_recorder"] &= bits(tiled, run(hidden, carry, observer=recorder.observe)[0])
                recorded = sorted([*recorded, wid])
            if index < layers:
                matched = sorted([*matched, wid])
                # The pilot's own values: the same bits again, and the next layer's input.
                row["same_bits_as_the_pilot"] = row.get("same_bits_as_the_pilot", True) and bits(
                    tiled, tap(taps, wid, index, "hidden", width, family.device))
                if step.selects:
                    selection = tap(taps, wid, index, "selection", min(limit, lengths[wid]), family.device)
                    row["same_bits_as_the_pilot"] &= bits(written[f"topk{step.selector}"].to(torch.int32), selection)
            inputs[wid], carries[wid] = tiled, {**carries[wid], **written}
        family.release_layer(module)
        del module
        if family.device.type == "cuda":
            torch.cuda.empty_cache()
        # What a verdict needs to have looked at; an empty comparison is no pass.
        row["compared"] = {"texts": sorted(row["tiled"]), "cuts": sorted(cuts), "recorder": recorded, "pilot": matched,
                           "complete": bool(texts) and set(row["tiled"]) == set(texts)
                           and {cut for _, cut, _ in cuts} == {rows for rows, _ in CUTS}
                           and recorded == (sorted(texts) if experts else [])
                           and matched == (sorted(texts) if index < layers else [])
                           and len(row["mistakes"]) == len(plants) + (not step.selects)
                           and all(set(found) == set(texts) for found in row["mistakes"].values())}
        entries = [entry for found in row["tipped"].values() for entry in found]
        # The worst row's error, and rows choosing differently only as few close calls.
        row["passed"] = (row["compared"]["complete"] and all(v[1] < ERROR for v in row["other_rows"].values())
                         and row.get("stable_selection", not step.selects) and all(allowed(entry) for entry in entries)
                         and len({(wid, e["row"]) for wid, found in row["tipped"].items() for e in found})
                         <= TIPPED * sum(lengths.values())
                         and all(v[0] > 10 * ERROR for wids in row["mistakes"].values() for v in wids.values())
                         and all(v for k, v in row.items() if k.startswith("same_bits")))
        yield row


def expected_texts(family, taps, windows, names, layers):
    """The named texts' tokens; the pilot must have kept these and no others, complete in every layer."""
    texts = {w["id"]: w["tokens"] for w in windows if w["id"] in names}
    kept = sorted(path.name for path in taps.iterdir() if path.is_dir()) if taps.exists() else []
    if not layers or not (sorted(set(names)) == sorted(texts) == kept):
        raise ValueError(f"texts expected {sorted(names)}, in the set {sorted(texts)}, "
                         f"kept by the pilot {kept}, layers {layers}")
    for wid, tokens in texts.items():
        for index in range(layers):
            size = (taps / wid / f"layer{index:03d}.hidden.bin").stat().st_size
            if size != 4 * len(tokens) * family.config.hidden_size:
                raise ValueError(f"the pilot's layer {index} of {wid} does not have the text's {len(tokens)} rows")
    for rows, longer in CUTS:
        if not any(len(tokens) >= (longer or rows + 1) for tokens in texts.values()):
            raise ValueError(f"no text is long enough to compare its first {rows} rows")
    return texts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True, help="output folder of the finished pilot")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--texts", nargs="+", required=True, help="exactly the texts the pilot must have kept")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--gpu-memory-gib", type=float, default=76)
    args = parser.parse_args()
    import torch
    from fidelity_windows import load_set
    model.verify_snapshot_pins(args.snapshot)
    if args.device == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_memory_gib * 2 ** 30 / total))
    family = Family(args.snapshot, args.device)
    layer_major.DEVICE = args.device
    family.configure()
    taps = args.pilot / "taps"
    layers = len(json.loads((args.pilot / "pilot.json").read_bytes())["layers"])
    texts = expected_texts(family, taps, load_set(args.windows)["windows"], args.texts, layers)
    args.out.mkdir(parents=True, exist_ok=True)
    rows, lengths = [], {name: len(tokens) for name, tokens in texts.items()}
    with torch.inference_mode():
        for row in check(family, taps, texts, layers, args.out):
            rows.append(row)
            layer_major.atomic_json(args.out / "layers.json", {"texts": lengths, "layers": rows})
            print(json.dumps(row), flush=True)
    if len(rows) != layers + 4 or not all(row["passed"] for row in rows):
        raise SystemExit("NOT PASSED")
    print(f"ALL {len(rows)} LAYERS PASSED", flush=True)


if __name__ == "__main__":
    main()
