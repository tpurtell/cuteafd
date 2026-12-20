"""Routed experts at two widths: in every layer with routed experts, a drafter's (MTP) included, the matrices with the
larger predicted error take the upper one (recipe keys ``expert_widths`` and ``expert_target``).

An expert has two units: gate_proj and up_proj, which always share one width (the kernel reads them together; a family
without a gate has up_proj alone), and down_proj. ``matrices`` gives each matrix that role from the adapter's expert stages,
whatever the family calls it (NemoChonk's w1 is up_proj, its w2 down_proj). The units of a layer are ranked together by the error one use leaves in
the layer's routed output (``scores``, from ``predict``'s errors of the layer's own Hessians). Every layer raises the same
share of its matrices, and a target that does not give each of them a whole number is refused. So the size of every layer
is known before its first encode.

A FITQ 2.0 package (``Ladder``) takes one to three widths, each layer at exactly its target: the choice of least predicted
error (``scores`` times the code's ``distortion``, measured once from the fork's encoder) at exactly the layer's bits,
freely over the whole layer. With two widths the constants cancel: the choice is the same for any pair.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import re
import statistics

import numpy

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
    """The relative error per unit of predicted error (``predict``) of the FITQ 2.0 code at ``bits``: its noise over the
    mean square of what it encodes, measured once from the pinned fork's encoder on rotated-basis Gaussian tiles at the
    run's beam (``distortion.TABLE``, #1058). With two widths in a layer any constants give the same choice (the
    difference of the two multiplies every unit's score alike); with three their ratios decide."""
    from . import distortion as measured, fitq2
    return measured.load()[fitq2.code_for_width(bits)]


class Ladder:
    """One model's routed experts at one, two or three widths of a codebook (FITQ 2.0, ``expert_widths``), each layer at
    exactly ``target`` bits per weight. Every unit (gate with up, or down) takes one of the widths; the layer's choice is
    the one of least predicted error (each matrix's ``scores`` times its width's measured ``distortion``) among those
    whose bits sum to the target exactly. An exact dynamic
    program over the layer's bits above the lowest width, in steps of their common divisor, decides it: free over the
    whole layer, no share fixed per width, no special rule. A target is refused only where no choice meets it. On equal
    predicted error the earlier unit keeps the lower width. One width is a plain package: nothing to choose."""

    def __init__(self, widths, target, rows, codebook):
        widths = tuple(widths)
        supports = getattr(codebook, "supports_expert", codebook.supports)
        if (not 1 <= len(widths) <= MAX_CODES or list(widths) != sorted(set(widths))
                or not all(map(supports, widths))):
            raise ValueError(f"{codebook.name} has no widths {list(widths)}: one to {MAX_CODES}, the lowest first")
        self.widths, self.lower, self.upper = widths, widths[0], widths[-1]
        self.rises = [Fraction(str(bits)) - Fraction(str(self.lower)) for bits in widths]
        self.steps = self.rises[1:]
        self.target = Fraction(str(target))
        if len(widths) == 1 and self.target != Fraction(str(widths[0])) or len(widths) > 1 and not (
                Fraction(str(self.lower)) < self.target < Fraction(str(self.upper))):
            raise ValueError(f"a target of {target} bits does not lie between {list(widths)}")
        self.layers = {}
        for row in rows:
            self.layers.setdefault(row.unit, []).append(row)
        if not self.layers:
            raise ValueError("the model has no routed experts")
        self._planned = {}
        for unit, members in self.layers.items():
            if len({row.weights for row in members}) != 1:
                raise ValueError(f"{unit}: the routed-expert matrices must be of one size")
            # Feasibility is the program's own answer: the layout of equal scores, kept for ``layout``.
            self._planned[unit] = self._assign(unit, {row.name: 1.0 for row in members})

    def _budget(self, unit):
        """The bits the unit's matrices take above the lowest width, in matrices times bits."""
        return (self.target - Fraction(str(self.lower))) * len(self.layers[unit])

    def _assign(self, unit, score):
        """``{name: bits}`` of one layer from each matrix's ``score`` (predicted error at unit distortion): the least
        predicted error at exactly the layer's bits. ``best[b]`` is the least error of the units so far using ``b``
        grains above the lowest width; each unit adds one of its widths."""
        rows = self.layers[unit]
        groups = units(rows)
        if not self.steps:
            return {row.name: self.lower for row in rows}
        grain = _gcd([rise * len(group) for rise in self.steps for group in groups])
        budget = self._budget(unit) / grain
        if budget.denominator != 1:
            raise ValueError(f"a target of {float(self.target)} bits cannot be met exactly with {list(self.widths)} in "
                             f"{unit}")
        total, loss = int(budget), [distortion(bits) for bits in self.widths]
        costs = [[int(rise * len(group) / grain) for rise in self.rises] for group in groups]
        best = numpy.full(total + 1, numpy.inf)
        best[0] = 0.0
        picks = numpy.zeros((len(groups), total + 1), dtype=numpy.int8)
        # Units go in reverse plan order and are retraced in plan order: the retrace settles the earliest unit first,
        # and its strict comparison keeps the lower width on a tie, so a tie widens the later unit.
        for index in reversed(range(len(groups))):
            group = groups[index]
            weight = sum(score[row.name] for row in group)
            reached = numpy.full(total + 1, numpy.inf)
            for level, cost in enumerate(costs[index]):
                if cost > total:
                    continue
                candidate = numpy.full(total + 1, numpy.inf)
                candidate[cost:] = best[:total + 1 - cost] + weight * loss[level]
                better = candidate < reached               # strictly: a tie keeps the lower width
                reached[better] = candidate[better]
                picks[index][better] = level
            best = reached
        if not numpy.isfinite(best[total]):
            raise ValueError(f"a target of {float(self.target)} bits cannot be met exactly with {list(self.widths)} in "
                             f"{unit}")
        levels, left = [0] * len(groups), total
        for index in range(len(groups)):
            levels[index] = int(picks[index][left])
            left -= costs[index][levels[index]]
        if left:
            raise AssertionError(f"{unit}: the choice does not retrace to the layer's bits")
        return {row.name: self.widths[levels[index]] for index, group in enumerate(groups) for row in group}

    def layout(self):
        """``{name: bits}`` of every layer with the planned total of each: the choice of equal scores."""
        return {name: bits for unit in self.layers for name, bits in self._planned[unit].items()}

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
