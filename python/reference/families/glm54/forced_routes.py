"""The official-geometry check of the prefix proof when rounding tips a router tie.

The runner computes a short text once with our tiles and once with transformers' untiled code, and
``layer_major.official_check`` compares the logits. Two experts whose scores are one rounding step
apart can change places between the two. From there on every later token differs, however right both
are, and the check rightly fails: it cannot tell this from a fault.

So a third version runs beside those two: the untiled code with the experts our tiles chose, as in
Kimi K3.1's proof. Only the ids are forced; their weights come from its own scores, and what it would
have chosen itself is recorded. If it never wishes for other experts, nothing changes here and the
check judges the free run as always. If it does, each such choice must be a proven tie (``proven``),
and this version must pass the unchanged ``official_check``. The free run is written beside it.
A different selection of earlier tokens is never forced and always fails.

Published logits come from the unforced run with our tiles; nothing here touches them.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path

import layer_major
from families.glm54 import model
from families.glm54.check_layers import PAIRS, SCORES, TIPPED, Choices, a_topk, allowed, bits, shorter, stable_topk, tipped

INPUT = 1e-5  # relative difference of a layer's inputs, over all rows and of the token itself, at a tie
EXCHANGED = 10  # comparisons of one expert lost with one gained, in the whole short text: a token with two swapped
#                 experts counts four. More are no proof, however well each is explained
COMPARISON = ("official untiled eager attention, linears, indexer and head with the expert ids of the fixed geometry, "
              "their weights from its own scores, versus fixed-M128 linears and 128-row causal tiles; same checkpoint "
              "weights and family arithmetic. Every expert choice it would have made otherwise is a proven rounding "
              "tie, listed per layer; the free official run is recorded beside it. Published scoring is unforced")
WINDOWS = ("prefix_short", "prefix_extended", "official_short", "adapted_short")  # the runner's order in every layer


def force(gate, chosen):
    """The router keeps its scores and weighs them by the official formula, for these experts."""
    def weigh(_gate, _args, output):
        logits, _, own = output
        if own.shape != chosen.shape:
            raise ValueError("forced experts have another shape")
        scores = logits.float().sigmoid().gather(1, chosen)
        scores = scores / (scores.sum(dim=-1, keepdim=True) + 1e-20)
        return logits, (scores * gate.routed_scaling_factor).float(), chosen
    return gate.register_forward_hook(weigh)


def execute(family, module, index, hidden, carry, chosen=None):
    """One layer in the geometry now in force: its output, all live state, what it chose, and the experts' ids."""
    import torch
    step, gate, ids = family.steps[index], getattr(module[0].mlp, "gate", None), []
    reads = {k: v for k, v in carry.items() if k in family.carry_reads(index)}
    with Choices(module) as choices:
        keep = gate.register_forward_hook(lambda _g, _a, out: ids.append(out[2])) if gate is not None else None
        forcing = force(gate, chosen) if gate is not None and chosen is not None else None
        try:
            output, written = model.step_forward(family.reference, family.config, step, module, family.rotary, hidden, reads)
        finally:
            for handle in (keep, forcing):
                if handle is not None:
                    handle.remove()
    if step.selects:
        choices.selected(written[f"topk{step.selector}"], family.config.index_topk)
    if output.dtype != torch.float32:
        raise ValueError(f"layer {index}: output is {output.dtype}")
    names = model.live_after(family.steps, index)
    return output, {name: written.get(name, carry.get(name)) for name in names}, choices, ids[0] if ids else None


def row_errors(a, b):
    a, b = a[0].double(), b[0].double()
    return (a - b).norm(dim=-1) / b.norm(dim=-1)


def overall(a, b):
    a, b = a.double(), b.double()
    return ((a - b).norm() / b.norm()).item()


def earlier(ids):
    """A selection as the tokens each row sees; how it fills up rows with fewer earlier tokens does not matter."""
    import torch
    rows = ids.shape[1]
    return torch.zeros((rows, rows), dtype=torch.bool, device=ids.device).scatter_(1, ids[0].long(), True).tril()


def state_read(step, mine, theirs):
    """How far the carried state the layer reads agrees; ``agrees`` is the rule."""
    import torch
    found = {}
    for name in step.reads():
        if name.startswith("topk"):
            same = torch.equal(earlier(mine[name]), earlier(theirs[name]))
            found[name] = {"same_tokens": same, "agrees": same}
        else:
            error = overall(mine[name], theirs[name])
            found[name] = {"error": error, "agrees": error <= INPUT}
    return found


def changed(mine, theirs):
    """Per kind of choice: the tokens that chose differently, and [least, median, most] of the gaps exchanged there."""
    import torch
    result = {}
    for what, (scores, chosen, slots) in mine.made.items():
        others, other, _ = theirs.made[what]
        lost, gained = chosen & ~other, other & ~chosen
        rows = (lost | gained).any(-1)

        def gap(values, ahead, behind):
            values = values.double()
            wide = values.masked_fill(~ahead, -torch.inf).amax(-1) - values.masked_fill(~behind, torch.inf).amin(-1)
            wide = torch.nan_to_num(wide[rows], posinf=1e30, neginf=-1e30)
            return [wide.min().item(), wide.median().item(), wide.max().item()] if len(wide) else None
        visible = scores.isfinite() & others.isfinite()
        result[what] = {
            "tokens": int(rows.sum()), "first": rows.nonzero()[:8, 0].tolist(), "most_exchanged": int(lost.sum(-1).max()),
            "gap_ours": gap(scores, lost, gained), "gap_other": gap(others, gained, lost),
            "scores_moved_at_most": (scores.double() - others.double())[visible].abs().max().item(),
            "ours_follows": bool(torch.equal(chosen, stable_topk(scores, slots))),
            "other_follows": bool(a_topk(others, other, slots)[0].all()) if what == "experts"
            else bool(torch.equal(other, stable_topk(others, slots)))}
    return result


def gaps_apart(entry, crossed, errors):
    """Adds, for every pair of a lost and a gained candidate, its gap and what moved it.

    ``crossed[code, input]`` are the choices of both codes on both inputs. A value that is not finite
    becomes None, which no rule accepts.
    """
    import math
    row, what = entry["row"], entry["what"]
    scores = {key: choices.made[what][0][row].double() for key, choices in crossed.items()}

    def finite(value):
        return value if math.isfinite(value) else None

    def apart(lost, gained):
        gap = {key: (values[lost] - values[gained]).item() for key, values in scores.items()}

        def moved(*pairs):
            found = [abs(gap[a] - gap[b]) for a, b in pairs]
            return finite(max(found)) if all(map(math.isfinite, found)) else None
        return {"ours": lost, "official": gained,
                "gaps": {f"{code} code, {data} input": finite(value) for (code, data), value in gap.items()},
                "gap": finite(max(abs(gap["ours", "ours"]), abs(gap["official", "official"]))),
                "moved_by_input": moved(*(((code, "ours"), (code, "official")) for code in ("ours", "official"))),
                "moved_by_code": moved(*((("ours", data), ("official", data)) for data in ("ours", "official")))}
    entry["input_error"] = errors[row].item()
    entry["each_pair"] = [apart(lost, gained) for lost, *_ in entry["lost"] for gained, *_ in entry["gained"]]
    return entry


def explained(pair):
    """Rounding of the size measured on this very pair explains its exchange.

    The other input and the other code each moved it by less than SCORES, on its own and not only in
    sum, where the two could cancel out. And the gap is no wider than one of them alone moved it. Both
    together would be no condition: they always add up to the gap once each choice follows its scores.
    The two codes multiply in other shapes, so they may round the same input differently.
    """
    moved = pair["moved_by_input"], pair["moved_by_code"]
    return None not in (pair["gap"], *moved) and max(moved) < SCORES and pair["gap"] <= max(moved)


def proven(entry, inputs, state):
    """A tie, and nothing else.

    ``allowed`` is the rule for single layers: each choice follows from its own scores, at most PAIRS
    experts changed, and the gaps moved by less than SCORES. On top of it the inputs agree to INPUT,
    the state read from earlier layers does too, and every single pair is ``explained``.
    """
    return (entry["what"] == "experts" and allowed(entry) and inputs <= INPUT and entry["input_error"] <= INPUT
            and all(found["agrees"] for found in state.values())
            and bool(entry["each_pair"]) and all(explained(pair) for pair in entry["each_pair"]))


class ForcedRoutes:
    """Runs the third version inside the runner's prefix probe, layer by layer."""

    def __init__(self, family):
        self.family, self.index, self.calls = family, None, 0
        self.layers, self.free, self.exchanged = [], [], 0
        self.hidden, self.carry, self.logits = None, {}, None

    @contextmanager
    def installed(self):
        family, check = self.family, layer_major.official_check
        before = {name: getattr(family, name) for name in ("forward", "load_final")}

        def load_final():
            before["load_final"]()
            self.logits = family.official_final(self.hidden[0, :-1]).float().cpu().numpy()
        family.forward, family.load_final = self.forward, load_final
        self.official_forward, self.check = before["forward"], check
        layer_major.official_check = self.judge
        try:
            yield
        finally:
            layer_major.official_check = check
            for name in before:
                delattr(family, name)

    def forward(self, module, index, hidden, values):
        """One of the runner's four calls per layer, unchanged; the third version runs in the untiled one's place."""
        if index != self.index:
            if self.index is not None and self.calls != len(WINDOWS):
                raise ValueError("the prefix probe ran other texts than expected")
            self.index, self.calls = index, 0
        window, self.calls = WINDOWS[self.calls], self.calls + 1
        if "positions" in values:
            raise ValueError("forced routes are only defined for texts without images")
        if window == "prefix_extended":
            return self.official_forward(module, index, hidden, values)
        ids, made, step_forward = [], {}, model.step_forward

        def kept(*args):
            output, written = step_forward(*args)
            made.update(written)
            return output, written
        gate = getattr(module[0].mlp, "gate", None)
        keep = gate.register_forward_hook(lambda _g, _a, out: ids.append(out[2])) if gate is not None else None
        model.step_forward = kept
        try:
            with Choices(module) as choices:
                result = self.official_forward(module, index, hidden, values)
        finally:
            model.step_forward = step_forward
            if keep is not None:
                keep.remove()
        step = self.family.steps[index]
        if step.selects:
            choices.selected(made[f"topk{step.selector}"], self.family.config.index_topk)
        seen = {"input": (hidden, dict(values)), "choices": choices, "ids": ids[0] if ids else None}
        getattr(self, window)(module, index, seen, result[0])
        return result

    def prefix_short(self, _module, _index, seen, _output):
        self.ours = seen  # our choices, needed before the short text itself comes up in our tiles

    def official_short(self, module, index, seen, _output):
        """In the untiled geometry: the third version, and the untiled code on our input."""
        hidden = seen["input"][0]
        rows = hidden.shape[1]
        if index == 0:
            self.hidden = hidden
        chosen = self.ours["ids"][:rows] if self.ours["ids"] is not None else None
        self.ours = {"input": (self.ours["input"][0][:, :rows], shorter(self.ours["input"][1], rows, self.family)),
                     "ids": chosen}
        self.input, self.free_choices = (self.hidden, self.carry), seen["choices"]
        self.hidden, self.carry, self.wishes, _ = execute(self.family, module, index, *self.input, chosen)
        self.official_on_ours = execute(self.family, module, index, *self.ours["input"])[2]

    def adapted_short(self, module, index, seen, output):
        """In our tiles: compare, and take every wish for other experts apart."""
        import torch
        ours, step = seen["choices"], self.family.steps[index]
        if not bits(seen["input"][0], self.ours["input"][0]) or (
                seen["ids"] is not None and not torch.equal(seen["ids"].sort(-1).values, self.ours["ids"].sort(-1).values)):
            raise ValueError(f"layer {index}: the short text and the longer one's first rows chose differently")
        _, entries = tipped(ours, self.wishes)
        inputs, state = overall(seen["input"][0], self.input[0]), state_read(step, seen["input"][1], self.input[1])
        if entries:
            crossed = {("ours", "ours"): ours, ("official", "official"): self.wishes, ("official", "ours"): self.official_on_ours,
                       ("ours", "official"): execute(self.family, module, index, *self.input)[2]}
            errors = row_errors(seen["input"][0], self.input[0])
            entries = [gaps_apart(entry, crossed, errors) for entry in entries]
            for entry in entries:
                entry["proven"] = proven(entry, inputs, state)
        difference = (self.hidden - output).float()
        self.exchanged += len(entries)
        self.layers.append({
            "layer": index, "max_abs_hidden_difference": difference.abs().max().item(),
            "relative_hidden_l2": (difference.norm() / self.hidden.norm().clamp_min(1e-30)).item(),
            "natural_routing": {
                "selection_flip_tokens": len({entry["row"] for entry in entries}), "flips": entries,
                "input_error": inputs, "state_read": state, "trajectory": "natural choices on the forced upstream state",
                "passed": all(entry["proven"] for entry in entries)
                and len({entry["row"] for entry in entries}) <= TIPPED * output.shape[1]}})
        self.free.append({"layer": index, "choices": changed(ours, self.free_choices)})

    def judge(self, out, logits, per_layer, comparison=None):
        """In the place of ``official_check``, which still does the judging, by its own limits."""
        if not self.exchanged:
            return self.check(out, logits, per_layer, comparison)
        path = out / "official-forward.json"
        try:
            free = self.check(out, logits, per_layer, comparison)
        except ValueError:
            free = json.loads(path.read_bytes())
        free["layers"] = [{**layer, **found} for layer, found in zip(free["layers"], self.free, strict=True)]
        layer_major.atomic_json(out / "official-forward-free.json", free)
        result = self.check(out, {**logits, "official_short": self.logits}, self.layers, COMPARISON)
        exchanges = [{"layer": layer["layer"], "token": flip["row"], "what": flip["what"], "proven": flip["proven"], **pair}
                     for layer in self.layers for flip in layer["natural_routing"]["flips"] for pair in flip["each_pair"]]
        swapped = sum(flip["pairs"] for layer in self.layers for flip in layer["natural_routing"]["flips"])
        ties, few = all(layer["natural_routing"]["passed"] for layer in self.layers), len(exchanges) <= EXCHANGED
        result.update(
            passed=result["passed"] and ties and few, free_run=free,
            forced_routes={"schema": "cuteafd.reference.forced-routes/1", "forced_ids_only": True, "exchanged": len(exchanges),
                           "exchanged_unit": "comparisons of one expert lost with one gained", "swapped_choices": swapped,
                           "exchanges": exchanges, "published_scoring": "unforced fixed-M128",
                           "limits": {"exchanged_max": EXCHANGED, "score_moved_max": SCORES, "input_relative_max": INPUT, "experts_exchanged_max": PAIRS,
                                      "share_of_tokens_max": TIPPED},
                           "source_sha256": {name: model.sha256(Path(__file__).with_name(name))
                                             for name in ("forced_routes.py", "check_layers.py", "replies.py")}})
        layer_major.atomic_json(path, result)
        print(f"forced routes: {swapped} swapped choices, {len(exchanges)} comparisons, all proven ties: {ties}", *(json.dumps(e) for e in exchanges),
              sep="\n", flush=True)
        if not ties:
            raise ValueError("an exchanged expert choice is not a proven tie")
        if not few:
            raise ValueError(f"{len(exchanges)} exchanged comparisons in the short text, more than {EXCHANGED}")
        return result
