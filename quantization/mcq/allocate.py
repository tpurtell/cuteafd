"""Routed experts at two widths: in every layer with routed experts, a drafter's (MTP) included, the matrices with the
larger predicted error take the upper one (recipe keys ``expert_widths`` and ``expert_target``).

An expert has two units: gate_proj and up_proj, which always share one width (the kernel reads them together; a family
without a gate has up_proj alone), and down_proj. ``matrices`` gives each matrix that role from the adapter's expert stages,
whatever the family calls it (NemoChonk's w1 is up_proj, its w2 down_proj). The units of a layer are ranked together by the error one use leaves in
the layer's routed output (``scores``, from ``predict``'s errors of the layer's own Hessians). Every layer raises the same
share of its matrices, and a target that does not give each of them a whole number is refused. So the size of every layer
is known before its first encode.

A FITQ 2.0 package (``Ladder``) takes one to three widths, each layer at exactly its target: the units rise one width at a
time by predicted error drop per bit (``scores`` times the code's ``distortion``), freely over the whole layer.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import heapq
import math
import re
import statistics

PRIOR_USES = 300        # calibration uses at which an expert's own error per use weighs as much as its layer's median
PAIR, DOWN = ("gate_proj", "up_proj"), ("down_proj",)        # an expert's units
_EXPERT = re.compile(r"(?:^|\.)experts\.(\d+)\.(\w+)$")


@dataclass(frozen=True)
class Matrix:
    """One routed-expert matrix. ``unit``: the pass unit whose experts it is, a decoder layer's or a drafter's, whatever
    the family names it. ``part``: its role in the expert, ``PAIR`` or ``DOWN``."""
    name: str
    unit: str
    expert: int
    part: str
    weights: int


def roles(stages):
    """``{part: role}`` from an adapter's expert stages: the parts of the first stage are the pair (or up_proj alone), the
    last stage's one part is down_proj."""
    if len(stages) != 2 or not 1 <= len(stages[0]) <= 2 or len(stages[1]) != 1:
        raise ValueError(f"an expert's widths are for {PAIR[0]} with {PAIR[1]}, and {DOWN[0]}; not the stages {stages}")
    return dict(zip(stages[0], PAIR[-len(stages[0]):])) | {stages[1][0]: DOWN[0]}


def matrices(adapter):
    """The routed-expert matrices in plan order, a drafter's included: every layer takes the same mix."""
    rows = []
    for unit in adapter.units():
        experts = [module for module in adapter.modules(unit) if module.expert]
        if not experts:
            continue
        role = roles(adapter.expert_groups(unit).stages)
        for module in experts:
            found = _EXPERT.search(module.name)
            if found is None or found[2] not in role:
                raise ValueError(f"not a routed-expert matrix: {module.name} in {unit}")
            rows.append(Matrix(module.name, unit, int(found[1]), role[found[2]],
                               module.in_features * module.stored_out_features))
    return rows


def units(rows):
    """The units of ``rows`` in plan order: every expert's gate_proj (where it has one) and up_proj together, its down_proj
    alone."""
    experts = {}
    for row in rows:
        if experts.setdefault((row.unit, row.expert), {}).setdefault(row.part, row) is not row:
            raise ValueError(f"{row.name} is planned twice")
    out = []
    for parts in experts.values():
        if parts.keys() - {*PAIR, *DOWN} or "gate_proj" in parts and "up_proj" not in parts:
            raise ValueError(f"an expert's widths are for {PAIR[0]} with {PAIR[1]}, and {DOWN[0]}; not {sorted(parts)} of "
                             f"{next(iter(parts.values())).name}")
        out += [unit for unit in (tuple(parts[part] for part in unit if part in parts) for unit in (PAIR, DOWN)) if unit]
    return out


def _median(values):
    if not values or not statistics.median(values) > 0:
        raise ValueError("a layer whose median expert has no calibration error cannot be ranked")
    return statistics.median(values)


def scores(rows, relative, energy, uses, prior=PRIOR_USES):
    """``{name: score}`` of one layer: the predicted error one use of the matrix leaves in the layer's routed output, over
    the median expert's output energy per use. Each error per use is pulled towards the layer's median for that matrix
    type by ``prior`` uses. ``energy`` and ``uses`` are by expert."""
    out, level = {}, _median([energy[expert] for expert in energy if uses[expert]])
    for part in dict.fromkeys(row.part for row in rows):
        members = [row for row in rows if row.part == part]
        error = {row: relative[row.name] * energy[row.expert] for row in members}
        middle = _median([error[row] for row in members if uses[row.expert]])
        for row in members:
            seen = uses[row.expert]
            out[row.name] = (error[row] * seen + prior * middle) / (seen + prior) / level
            if not math.isfinite(out[row.name]) or out[row.name] < 0:
                raise ValueError(f"{row.name} has no usable predicted error")
    return out


def worst(rows, score, count):
    """The names of the ``count`` matrices of one layer that take the upper width."""
    left, taken = count, []
    # Units by their score per matrix; ties go to the earlier one. A last single matrix goes to the next down_proj.
    order = sorted(units(rows), key=lambda unit: -sum(score[row.name] for row in unit) / len(unit))
    for unit in order:
        if left and len(unit) <= left:
            taken.append(unit)
            left -= len(unit)
    if left:            # one matrix is missing and every down_proj is taken: the next pair for the last of them
        taken.remove(next(unit for unit in reversed(taken) if len(unit) == 1))
        taken.append(next(unit for unit in order if len(unit) == 2 and unit not in taken))
    return {row.name for unit in taken for row in unit}


class Split:
    """One model's routed experts at two widths: ``layers`` maps each unit with routed experts (a decoder layer or a
    drafter, by its unit name) to its matrices."""

    def __init__(self, widths, target, rows, codebook):
        """``target``: the mean bits per weight of every layer."""
        self.lower, self.upper = widths
        if not self.lower < self.upper or not all(map(codebook.supports, widths)):
            raise ValueError(f"{codebook.name} has no widths {list(widths)}, the lower one first")
        lower, upper, mean = (Fraction(str(bits)) for bits in (*widths, target))
        if not lower < mean < upper:
            raise ValueError(f"a target of {target} bits does not lie between {list(widths)}")
        self.share = (mean - lower) / (upper - lower)
        self.layers = {}
        for row in rows:
            self.layers.setdefault(row.unit, []).append(row)
        if not self.layers:
            raise ValueError("the model has no routed experts")
        for unit, rows in self.layers.items():
            if len({row.weights for row in rows}) != 1:
                raise ValueError(f"{unit}: the routed-expert matrices must be of one size")
        # A layer of pairs only raises whole pairs.
        steps = math.gcd(*(len(rows) // min(map(len, units(rows))) for rows in self.layers.values()))
        if not (self.share * steps).is_integer():
            means = [lower + (upper - lower) * count / steps for count in range(1, steps)]
            means = [bits for bits in means if Fraction(str(float(bits))) == bits]         # those a recipe can state
            near = [max((bits for bits in means if bits < mean), default=None),
                    min((bits for bits in means if bits > mean), default=None)]
            raise ValueError(f"a target of {target} bits does not raise a whole number of matrices in every layer; the "
                             f"nearest that do: {' and '.join(str(float(bits)) for bits in near if bits) or 'none'}")

    def raised(self, unit):
        """How many matrices of the unit take the upper width."""
        return int(self.share * len(self.layers[unit]))

    def _widths(self, rows, upper):
        return {row.name: self.upper if row.name in upper else self.lower for row in rows}

    def layout(self):
        """``{name: bits}`` with every layer's final number of matrices at each width, not yet the chosen ones."""
        return {name: bits for unit, rows in self.layers.items()
                for name, bits in self._widths(rows, {row.name for row in rows[:self.raised(unit)]}).items()}

    def choose(self, unit, relative, energy, uses):
        """``{name: bits}`` of one unit."""
        rows = self.layers[unit]
        return self._widths(rows, worst(rows, scores(rows, relative, energy, uses), self.raised(unit)))

    def check(self, unit, widths):
        """One layer's widths read back from a run, refused unless they are whole, raise the layer's number of matrices, and
        share gate and up."""
        rows = self.layers[unit]
        if (widths.keys() != {row.name for row in rows} or set(widths.values()) - {self.lower, self.upper}
                or sum(bits == self.upper for bits in widths.values()) != self.raised(unit)
                or any(len({widths[row.name] for row in unit}) != 1 for unit in units(rows))):
            raise ValueError(f"the stored widths of {unit} are not {self.raised(unit)} of {len(rows)} matrices at "
                             f"{self.upper} and the others at {self.lower}")
        return widths


MAX_CODES = 3


def _gcd(values):
    """The greatest common divisor of positive fractions (0 for none)."""
    denominator = math.lcm(*(value.denominator for value in values)) if values else 1
    return Fraction(math.gcd(*(int(value * denominator) for value in values)), denominator)


def distortion(bits):
    """A code's relative error per unit of predicted error (``predict``): the Gaussian rate-distortion law, 2^(-2 bits). A
    trellis code keeps a near-constant gap to it, which cancels between the codes of one layer."""
    return 2.0 ** (-2 * float(bits))


class Ladder:
    """One model's routed experts at one, two or three widths of a codebook (FITQ 2.0, ``expert_widths``), each layer at
    exactly ``target`` bits per weight. A layer starts at the lowest width; every unit (gate with up, or down) then rises
    one width at a time, the step with the largest drop of predicted error per bit first, while it fits what is left of
    the layer's bits. A step that no longer fits is passed over. If bits are left that no step fits, one taken step is
    traded for one that fills the layer exactly, at the least cost in predicted error. Free choice over the whole layer:
    no share is fixed per width. Ties go to the earlier unit. One width is a plain package: nothing to choose."""

    def __init__(self, widths, target, rows, codebook):
        widths = tuple(widths)
        if (not 1 <= len(widths) <= MAX_CODES or list(widths) != sorted(set(widths))
                or not all(map(codebook.supports, widths))):
            raise ValueError(f"{codebook.name} has no widths {list(widths)}: one to {MAX_CODES}, the lowest first")
        self.widths, self.lower, self.upper = widths, widths[0], widths[-1]
        self.steps = [Fraction(str(high)) - Fraction(str(low)) for low, high in zip(widths, widths[1:])]
        self.target = Fraction(str(target))
        if len(widths) == 1 and self.target != Fraction(str(widths[0])) or len(widths) > 1 and not (
                Fraction(str(self.lower)) < self.target < Fraction(str(self.upper))):
            raise ValueError(f"a target of {target} bits does not lie between {list(widths)}")
        self.layers = {}
        for row in rows:
            self.layers.setdefault(row.unit, []).append(row)
        if not self.layers:
            raise ValueError("the model has no routed experts")
        for unit, members in self.layers.items():
            if len({row.weights for row in members}) != 1:
                raise ValueError(f"{unit}: the routed-expert matrices must be of one size")
            grain = _gcd([step * len(group) for step in self.steps for group in units(members)])
            if grain and (self._budget(unit) / grain).denominator != 1:
                raise ValueError(f"a target of {target} bits is not a whole number of steps of {list(widths)} in {unit}")

    def _budget(self, unit):
        """The bits the unit's matrices take above the lowest width, in matrices times bits."""
        return (self.target - Fraction(str(self.lower))) * len(self.layers[unit])

    def _assign(self, unit, score):
        """``{name: bits}`` of one layer from each matrix's ``score`` (predicted error at unit distortion)."""
        rows, left = self.layers[unit], self._budget(unit)
        groups = units(rows)
        level = [0] * len(groups)
        if self.steps:
            loss = [distortion(bits) for bits in self.widths]

            def drop(index, step):
                return sum(score[row.name] for row in groups[index]) * (loss[step] - loss[step + 1])

            def cost(index, step):
                return self.steps[step] * len(groups[index])

            heap = [(-drop(index, 0) / float(cost(index, 0)), index) for index in range(len(groups))]
            heapq.heapify(heap)
            while heap and left:
                _, index = heapq.heappop(heap)
                step = level[index]
                if cost(index, step) > left:
                    continue                    # never fits again: what is left only shrinks
                level[index], left = step + 1, left - cost(index, step)
                if level[index] < len(self.steps):
                    heapq.heappush(heap, (-drop(index, level[index]) / float(cost(index, level[index])), index))
            if left:
                # Trade one taken step (a unit's last) for one not taken that costs exactly ``left`` more: per cost, the
                # two cheapest steps to give back and the two best to take, so that a unit never trades with itself.
                backs, nexts = {}, {}
                for index in range(len(groups)):
                    if level[index]:
                        backs.setdefault(cost(index, level[index] - 1), []).append((drop(index, level[index] - 1), index))
                    if level[index] < len(self.steps):
                        nexts.setdefault(cost(index, level[index]), []).append((-drop(index, level[index]), index))
                best = None
                for given, out in backs.items():
                    for (lost, undo) in sorted(out)[:2]:
                        for (gained, take) in sorted(nexts.get(given + left, ()))[:2]:
                            if take != undo and (best is None or (lost + gained, undo, take) < best):
                                best = (lost + gained, undo, take)
                if best is None:
                    raise ValueError(f"{unit}: no choice of {list(self.widths)} meets {float(self.target)} bits exactly")
                _, undo, take = best
                level[undo] -= 1
                level[take] += 1
        return {row.name: self.widths[level[index]] for index, group in enumerate(groups) for row in group}

    def layout(self):
        """``{name: bits}`` of every layer with the planned total of each: the choice of equal scores."""
        return {name: bits for unit, rows in self.layers.items()
                for name, bits in self._assign(unit, {row.name: 1.0 for row in rows}).items()}

    def choose(self, unit, relative, energy, uses):
        """``{name: bits}`` of one unit."""
        rows = self.layers[unit]
        if not self.steps:
            return {row.name: self.lower for row in rows}
        return self._assign(unit, scores(rows, relative, energy, uses))

    def check(self, unit, widths):
        """One layer's widths read back from a run: its matrices, the ladder's widths, gate and up alike, the exact total."""
        rows = self.layers[unit]
        if (widths.keys() != {row.name for row in rows} or set(widths.values()) - set(self.widths)
                or any(len({widths[row.name] for row in group}) != 1 for group in units(rows))
                or sum(Fraction(str(bits)) for bits in widths.values()) != self.target * len(rows)):
            raise ValueError(f"the stored widths of {unit} are not {list(self.widths)} at a mean of {float(self.target)}")
        return widths
