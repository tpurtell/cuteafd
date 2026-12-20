"""Which of a layer's routed-expert matrices take the upper width (no model, no encoder)."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcq import allocate
from mcq.adapters import Module
from mcq.allocate import Matrix, Split

PARTS = ("gate_proj", "up_proj", "down_proj")


def book(*widths):
    return SimpleNamespace(name="fitq", supports=lambda bits: bits in widths)


WHOLE = book(1, 2, 3, 4, 5, 6, 7, 8)


def unit(layer):
    return f"layer-{layer:02d}"


def rows(layers=2, experts=16, parts=PARTS, size=64):
    return [Matrix(f"model.layers.{layer}.mlp.experts.{expert}.{part}", unit(layer), expert, part, size)
            for layer in range(layers) for expert in range(experts) for part in parts]


def raised(matrices, relative, energy=lambda layer, expert: 1.0, uses=lambda layer, expert: 10 ** 9, widths=(3, 4),
           target=None):
    """The matrices at the upper width, every layer chosen from its own numbers only."""
    split, out = Split(widths, sum(widths) / 2 if target is None else target, matrices, book(*widths)), {}
    for layer, members in split.layers.items():
        experts = {row.expert for row in members}
        out |= split.check(layer, split.choose(layer, {row.name: relative(row) for row in members},
                                                 {expert: energy(layer, expert) for expert in experts},
                                                 {expert: uses(layer, expert) for expert in experts}))
    assert out.keys() == {row.name for row in matrices} and set(out.values()) == set(widths)
    return {name for name, bits in out.items() if bits == widths[1]}


@pytest.mark.parametrize("experts", [16, 18, 64, 96])
@pytest.mark.parametrize("widths", [(3, 4), (4, 6), (3, 3.5)])
def test_half_of_every_layer_takes_the_upper_width(experts, widths):
    matrices = rows(experts=experts)
    got = raised(matrices, lambda row: 1.0 + (7 * row.expert + len(row.part)) % 97, widths=widths)
    for layer in range(2):
        assert sum(row.name in got for row in matrices if row.unit == unit(layer)) == 3 * experts // 2
    assert all((row.name in got) == (row.name.replace("gate_proj", "up_proj") in got) for row in matrices)


@pytest.mark.parametrize("widths, target, count", [((4, 4.5), 4.125, 192), ((4, 5), 4.125, 96), ((3, 3.5), 3.25, 384),
                                                   ((3, 4), 3.25, 192), ((3.5, 4), 3.75, 384), ((3, 4), 3.75, 576)])
def test_a_target_raises_the_same_whole_number_in_every_layer(widths, target, count):
    matrices = rows(experts=256)
    got = raised(matrices, lambda row: 1.0 + (7 * row.expert + len(row.part)) % 97, widths=widths, target=target)
    for layer in range(2):
        assert sum(row.name in got for row in matrices if row.unit == unit(layer)) == count
    assert widths[0] + (widths[1] - widths[0]) * count / 768 == target


def test_a_target_without_whole_numbers_is_refused_with_the_nearest_valid_ones():
    for experts, parts, widths, target, near in (
            (256, PARTS, (4, 4.5), 4.1, "4.099609375 and 4.1015625"),
            (16, PARTS, (3, 4), 3.01, "3.0625"),                                  # nothing valid below it
            (4, PARTS[:2], (3, 4), 3.4, "3.25 and 3.5"),                          # pairs only: whole pairs
            (1, PARTS[:2], (3, 4), 3.5, "none")):
        with pytest.raises(ValueError, match=f"nearest that do: {near}$"):
            Split(widths, target, rows(experts=experts, parts=parts), book(*widths))
        for valid in near.split(" and ") if near != "none" else ():
            Split(widths, float(valid), rows(experts=experts, parts=parts), book(*widths))
    uneven = [*rows(layers=1, experts=16), *[row for row in rows(experts=24) if row.unit == unit(1)]]
    with pytest.raises(ValueError, match="nearest that do: 3.125 and 3.25$"):     # 3.1875 is whole in the first layer only
        Split((3, 4), 3.1875, uneven, WHOLE)


def test_the_worst_units_of_each_layer_whatever_the_layers_scale():
    matrices = rows()
    bad = {row.name for row in matrices if row.part == "down_proj" or row.expert < 4}
    assert raised(matrices, lambda row: 3.0 if row.name in bad else 1.0, lambda name, expert: 10.0 ** int(name[-2:])) == bad


def test_one_loud_expert_does_not_change_the_others_scores():
    matrices = rows(layers=1)
    score = allocate.scores(matrices, {row.name: 1.0 for row in matrices}, {e: 1000.0 if e == 2 else 1.0 for e in range(16)},
                            dict.fromkeys(range(16), 10 ** 9))
    assert score["model.layers.0.mlp.experts.0.up_proj"] == 1
    assert score["model.layers.0.mlp.experts.2.up_proj"] == pytest.approx(1000)


def test_a_rare_experts_error_is_pulled_to_its_layers_median():
    matrices = rows(layers=1)
    score = allocate.scores(matrices, {row.name: 5.0 if row.expert == 0 else 1.0 for row in matrices},
                            dict.fromkeys(range(16), 1.0), {e: {0: 300, 1: 0}.get(e, 10 ** 9) for e in range(16)})
    assert score["model.layers.0.mlp.experts.0.up_proj"] == pytest.approx(3, rel=1e-6)
    assert score["model.layers.0.mlp.experts.1.up_proj"] == pytest.approx(1)


def test_gate_and_up_rank_by_their_mean():
    matrices, error = rows(layers=1), {"gate_proj": 4.0, "up_proj": 1.0, "down_proj": 2.0}
    got = raised(matrices, lambda row: error[row.part] if row.expert < 12 else 0.5)
    assert got == {row.name for row in matrices if row.expert < 12 and row.part != "down_proj"}             # (4 + 1) / 2
    error["up_proj"] = -0.5 + 1e-9                                                                          # 1.75
    got = raised(matrices, lambda row: error[row.part] + 1 if row.expert < 8 else 0.5)
    assert got == {row.name for row in matrices if row.expert < 8}


def test_a_last_single_matrix_goes_to_a_down():
    matrices = rows(layers=1, experts=2)                       # six matrices, three to raise
    names = lambda got: sorted(name.split("experts.")[1] for name in got)
    assert names(raised(matrices, lambda row: 1.0 if row.part == "down_proj" else 2.0)) == [
        "0.down_proj", "0.gate_proj", "0.up_proj"]
    matrices = rows(layers=1, experts=2)
    assert names(raised(matrices, lambda row: 3.0 + row.expert if row.part == "down_proj" else 1.0)) == [
        "0.gate_proj", "0.up_proj", "1.down_proj"]             # both downs would leave half a pair


def test_a_family_without_a_gate_has_two_single_units():
    """Ergo's experts: up_proj and down_proj."""
    matrices = rows(layers=1, parts=("up_proj", "down_proj"))
    assert raised(matrices, lambda row: 2.0 if row.expert < 8 else 1.0) == {row.name for row in matrices if row.expert < 8}


def test_impossible_splits_are_refused():
    for widths, book_ in (((4, 5), book(3, 4, 6)), ((4, 3), WHOLE)):
        with pytest.raises(ValueError, match="no widths"):
            Split(widths, 4.5, rows(), book_)
    for widths in ((3, 3.5), (3, 4), (3.5, 4), (3, 5)):                      # also with a width of the codebook between them
        Split(widths, sum(widths) / 2, rows(), book(3, 3.5, 4, 5))
    for target in (3, 4, 4.5):
        with pytest.raises(ValueError, match="does not lie between"):
            Split((3, 4), target, rows(), WHOLE)
    with pytest.raises(ValueError, match="no routed experts"):
        Split((3, 4), 3.5, [], WHOLE)
    with pytest.raises(ValueError, match="of one size"):
        Split((3, 4), 3.5, [*rows()[:-1], Matrix("x", unit(1), 15, "down_proj", 65)], WHOLE)
    with pytest.raises(ValueError, match="an expert's widths are for"):
        Split((3, 4), 3.5, rows(parts=("gate_proj", "down_proj")), WHOLE)
    with pytest.raises(ValueError, match="planned twice"):
        Split((3, 4), 3.5, rows() + rows(), WHOLE)


def test_stored_widths_are_held_to_the_split():
    split = Split((3, 4), 3.5, rows(), WHOLE)
    widths = {name: bits for name, bits in split.layout().items() if ".layers.1." in name}
    assert split.check(unit(1), widths) == widths
    name = lambda expert, part: f"model.layers.1.mlp.experts.{expert}.{part}"
    for changed in ({key: bits for key, bits in widths.items() if key != name(0, "gate_proj")},
                    widths | {name(0, "down_proj"): 3},                                            # too few
                    widths | {name(0, "gate_proj"): 3, name(15, "gate_proj"): 4},                  # split pairs
                    widths | {name(0, "down_proj"): 5}):
        with pytest.raises(ValueError, match="are not 24 of 48 matrices at 4"):
            split.check(unit(1), changed)


def test_a_drafter_takes_the_mix_under_its_own_unit_name_and_roles_come_from_the_stages():
    """A drafter unit is a layer like any other, whatever the family names it (Qwen4's ``mtp``); NemoChonk's w1 and w2 are
    up_proj and down_proj."""
    def module(prefix, expert, part, drafter=False):
        return Module(f"{prefix}.experts.{expert}.{part}", 64, 64, (4,), expert=True, drafter=drafter)
    layout = {"embed": [], "layer-00": [module("model.layers.0.mlp", e, p) for e in range(4) for p in PARTS],
              "head": [], "mtp": [module("mtp.layers.0.mlp", e, p, drafter=True) for e in range(4) for p in PARTS],
              "layer-01": [module("layers.1", e, p) for e in range(4) for p in ("w1", "w2")]}
    stages = {"layer-00": (("gate_proj", "up_proj"), ("down_proj",)), "mtp": (("gate_proj", "up_proj"), ("down_proj",)),
              "layer-01": (("w1",), ("w2",))}
    adapter = SimpleNamespace(units=lambda: list(layout), modules=lambda name: layout[name],
                              expert_groups=lambda name: SimpleNamespace(stages=stages[name]) if name in stages else None)
    matrices = allocate.matrices(adapter)
    assert [row.unit for row in matrices] == ["layer-00"] * 12 + ["mtp"] * 12 + ["layer-01"] * 8
    assert {row.part for row in matrices if row.unit == "layer-01"} == {"up_proj", "down_proj"}
    split = Split((3, 4), 3.5, matrices, WHOLE)
    assert list(split.layers) == ["layer-00", "mtp", "layer-01"] and split.raised("mtp") == 6


# FITQ 2.0: one to three widths, each layer at exactly its target (``allocate.Ladder``).
from fractions import Fraction  # noqa: E402

from mcq.allocate import Ladder  # noqa: E402


def laddered(matrices, relative, widths, target, energy=lambda layer, expert: 1.0,
             uses=lambda layer, expert: 10 ** 9):
    """Every layer's widths, each from its own numbers only, read back through ``check``."""
    ladder, out = Ladder(widths, target, matrices, book(*widths)), {}
    for layer, members in ladder.layers.items():
        experts = {row.expert for row in members}
        out |= ladder.check(layer, ladder.choose(layer, {row.name: relative(row) for row in members},
                                                 {expert: energy(layer, expert) for expert in experts},
                                                 {expert: uses(layer, expert) for expert in experts}))
    return ladder, out


def uneven(row):
    return 1.0 + (7 * row.expert + 13 * len(row.part) + 3 * int(row.unit[-2:])) % 97


@pytest.mark.parametrize("widths, target", [((1.25, 1.75, 2), 1.5), ((2.5, 3.5, 4.5), 3.25), ((2.5, 3.5, 4.5), 3.5),
                                            ((2.5, 3.5, 4.5), 4), ((3, 3.5, 4), 3.625), ((0.5, 1), 0.75),
                                            ((2.5, 3.5), 3), ((3.5, 4.5), 4)])
@pytest.mark.parametrize("experts, parts", [(16, PARTS), (20, PARTS), (32, PARTS), (16, ("up_proj", "down_proj"))])
def test_a_ladder_meets_its_target_exactly_in_every_layer(widths, target, experts, parts):
    matrices = rows(experts=experts, parts=parts)
    ladder, got = laddered(matrices, uneven, widths, target)
    for layer in range(2):
        members = [row for row in matrices if row.unit == unit(layer)]
        assert sum(Fraction(str(got[row.name])) for row in members) == Fraction(str(target)) * len(members)
    assert all(got[row.name] == got[row.name.replace("gate_proj", "up_proj")] for row in matrices
               if row.part == "gate_proj")
    assert ladder.layout().keys() == got.keys()


def test_three_widths_are_chosen_by_error_drop_per_bit():
    """Louder experts never take less (an expert at the edge between two widths may raise its down alone: the exact
    packing); with equal scores every unit takes its first step before any takes a second (a unit's next step is worth
    less per bit than its last: the measured constants are convex in the bits)."""
    matrices = rows(layers=1, experts=32)
    _, got = laddered(matrices, lambda row: 2.0 ** (row.expert / 4), (1.25, 1.75, 2), 1.5)
    by_expert = [{got[row.name] for row in matrices if row.expert == expert} for expert in range(32)]
    assert all(max(quiet) <= min(loud) for quiet, loud in zip(by_expert, by_expert[1:]))   # louder never take less
    assert set().union(*by_expert) == {1.25, 1.75, 2} and sum(len(widths) > 1 for widths in by_expert) <= 2
    _, flat = laddered(matrices, lambda row: 1.0, (1.25, 1.75, 2), 1.5)
    assert sorted(flat.values()) == [1.25] * 48 + [1.75] * 48              # 0.25 bits over 96 matrices: 48 half steps


def predicted(matrices, relative, widths):
    """The predicted error of a choice, the ladder's objective."""
    score = {}
    for layer in {row.unit for row in matrices}:
        members = [row for row in matrices if row.unit == layer]
        experts = {row.expert for row in members}
        score |= allocate.scores(members, {row.name: relative(row) for row in members}, dict.fromkeys(experts, 1.0),
                                 dict.fromkeys(experts, 10 ** 9))
    return sum(score[name] * allocate.distortion(bits) for name, bits in widths.items())


def test_two_widths_never_lose_to_the_split():
    """With two widths the exact choice leaves no more predicted error than the two-width rule's, at the same bits."""
    for experts, target in ((16, 3.5), (18, 3.5), (256, 3.25), (2, 3.5)):
        matrices = rows(experts=experts)
        _, got = laddered(matrices, uneven, (3, 4), target)
        split = Split((3, 4), target, matrices, WHOLE)
        chosen = {name: bits for layer in split.layers for name, bits in split.choose(
            layer, {row.name: uneven(row) for row in split.layers[layer]}, dict.fromkeys(range(experts), 1.0),
            dict.fromkeys(range(experts), 10 ** 9)).items()}
        assert predicted(matrices, uneven, got) <= predicted(matrices, uneven, chosen) * (1 + 1e-12)


def test_a_ladder_fills_a_layer_greedy_would_leave_short():
    """Six matrices, three bits above 3: the two loud downs alone would leave one bit no single matrix fills, so the
    loudest down and one pair rise."""
    matrices = rows(layers=1, experts=2)
    _, got = laddered(matrices, lambda row: 3.0 + row.expert if row.part == "down_proj" else 1.0, (3, 4), 3.5)
    raised_ = sorted(name.split("experts.")[1] for name, bits in got.items() if bits == 4)
    assert "1.down_proj" in raised_ and len(raised_) == 3 and sum(".down_proj" in name for name in raised_) == 1


def test_codex_counterexample_is_met_exactly():
    """Review #3730: five gated experts at (2, 2.5, 5.5) and 2.6 bits. Every first rise spends 7.5 of 9 half bits and no
    one trade adds the 1.5 left; one down at 5.5, two downs at 2 and the rest at 2.5 is exact."""
    matrices = rows(layers=1, experts=5)
    for relative in (lambda row: 1.0, uneven, lambda row: 10.0 if row.part == "down_proj" else 1.0):
        _, got = laddered(matrices, relative, (2, 2.5, 5.5), 2.6)
        assert sum(Fraction(str(bits)) for bits in got.values()) == Fraction("2.6") * 15


def test_the_program_matches_brute_force_on_small_layers():
    """The least predicted error at exactly the target, and a refusal exactly where no choice meets it, against every
    choice of every unit."""
    import itertools
    import random
    generator = random.Random(1040)
    ladders = ((2, 2.5, 5.5), (1.25, 1.75, 2), (2.5, 3.5, 4.5), (3, 4), (0.5, 1), (2, 3.5, 4))
    for trial in range(120):
        widths = generator.choice(ladders)
        experts, parts = generator.choice(((1, PARTS), (2, PARTS), (3, PARTS), (3, ("up_proj", "down_proj")),
                                           (4, ("up_proj", "down_proj"))))
        matrices = rows(layers=1, experts=experts, parts=parts)
        step = Fraction(1, 8)
        lower, upper = Fraction(str(widths[0])), Fraction(str(widths[-1]))
        target = lower + step * generator.randrange(1, int((upper - lower) / step))
        relative = {row.name: generator.uniform(.1, 10.0) for row in matrices}
        groups = allocate.units(matrices)
        score = allocate.scores(matrices, relative, dict.fromkeys(range(experts), 1.0),
                                dict.fromkeys(range(experts), 10 ** 9))
        best = None
        for choice in itertools.product(range(len(widths)), repeat=len(groups)):
            bits = sum(Fraction(str(widths[level])) * len(group) for level, group in zip(choice, groups))
            if bits == target * len(matrices):
                error = sum(score[row.name] * allocate.distortion(widths[level])
                            for level, group in zip(choice, groups) for row in group)
                best = error if best is None else min(best, error)
        if best is None:
            with pytest.raises(ValueError, match="cannot be met exactly"):
                Ladder(widths, float(target), matrices, book(*widths))
            continue
        ladder = Ladder(widths, float(target), matrices, book(*widths))
        got = ladder.check(unit(0), ladder.choose(unit(0), relative, dict.fromkeys(range(experts), 1.0),
                                                  dict.fromkeys(range(experts), 10 ** 9)))
        error = sum(score[name] * allocate.distortion(bits) for name, bits in got.items())
        assert error == pytest.approx(best, rel=1e-12), (trial, widths, float(target))


def test_on_a_tie_the_earlier_unit_keeps_the_lower_width():
    """Review #3736: equal predicted errors and bits that widen exactly one unit (or two of four): the later ones rise."""
    for experts, widths, target, upper in ((2, (3, 4), 3.5, [1]), (4, (3, 4), 3.5, [2, 3]),
                                           (2, (2.5, 3.5, 4.5), 3, [1]), (4, (2.5, 3.5, 4.5), 3, [2, 3])):
        matrices = rows(layers=1, experts=experts, parts=("down_proj",))
        ladder, got = laddered(matrices, lambda row: 1.0, widths, target)
        risen = sorted(row.expert for row in matrices if got[row.name] > widths[0])
        assert risen == upper, (widths, target, got)
        assert ladder.layout() == got


def test_one_width_takes_it_everywhere_and_needs_no_score():
    ladder = Ladder((3.5,), 3.5, rows(), book(3.5))
    assert set(ladder.choose(unit(0), {}, {}, {}).values()) == {3.5} and set(ladder.layout().values()) == {3.5}


def test_impossible_ladders_are_refused():
    for widths, target, match in (((2, 3, 4, 5), 3.5, "one to 3"), ((3, 2.5), 2.75, "lowest first"),
                                  ((3, 3), 3, "lowest first"), ((3, 4), 3, "does not lie between"),
                                  ((3.5,), 3, "does not lie between"), ((2.5, 3.5, 4.5), 4.5, "does not lie between")):
        with pytest.raises(ValueError, match=match):
            Ladder(widths, target, rows(), book(2, 2.5, 3, 3.5, 4, 4.5, 5))
    with pytest.raises(ValueError, match="no widths"):
        Ladder((3, 4), 3.5, rows(), book(3))
    with pytest.raises(ValueError, match="cannot be met exactly"):
        Ladder((3, 4), 3.5, rows(experts=1, parts=PARTS[:2]), WHOLE)          # one pair: one bit or none
    with pytest.raises(ValueError, match="cannot be met exactly"):
        Ladder((3, 4), 3.01, rows(experts=16), WHOLE)
    with pytest.raises(ValueError, match="no widths"):                         # plain8 is a core code only
        Ladder((6, 8), 7, rows(), SimpleNamespace(name="fitq2", supports=lambda bits: True,
                                                 supports_expert=lambda bits: bits != 8))


def test_ladder_widths_are_held_to_the_target():
    ladder = Ladder((2.5, 3.5, 4.5), 3.5, rows(), book(2.5, 3.5, 4.5))
    widths = {name: bits for name, bits in ladder.layout().items() if ".layers.1." in name}
    assert ladder.check(unit(1), widths) == widths
    name = lambda expert, part: f"model.layers.1.mlp.experts.{expert}.{part}"
    flat = {key: 3.5 for key in widths}
    assert ladder.check(unit(1), flat) == flat                             # one width at the target is a valid choice
    for changed in (flat | {name(0, "down_proj"): 4.5},                    # over the target
                    flat | {name(0, "gate_proj"): 2.5, name(0, "down_proj"): 4.5},    # gate and up apart
                    flat | {name(0, "down_proj"): 3}):                     # not a ladder width
        with pytest.raises(ValueError, match="at a mean of 3.5"):
            ladder.check(unit(1), changed)


@pytest.mark.parametrize("widths, target", [((2.5, 3.5), 3), ((3.5, 4.5), 4), ((0.5, 1), 0.75), ((1.25, 2), 1.5)])
def test_two_widths_choose_alike_for_any_constants(widths, target, monkeypatch):
    """With two widths the constants cancel: a layer of Qwen4-35B-A3B's size (256 experts) chooses the same with the
    measured table as with the 2^-2b law it replaced (#1058), so run 1's choices are unchanged."""
    import random
    generator = random.Random(1058)
    matrices = rows(layers=1, experts=256)
    relative = {row.name: generator.lognormvariate(0, 1) for row in matrices}
    uses = {expert: generator.randrange(1, 4000) for expert in range(256)}
    energy = {expert: generator.lognormvariate(0, 1) for expert in range(256)}

    def choice():
        ladder = Ladder(widths, target, matrices, book(*widths))
        return ladder.check(unit(0), ladder.choose(unit(0), relative, energy, uses))

    measured = choice()
    monkeypatch.setattr(allocate, "distortion", lambda bits: 2.0 ** (-2 * float(bits)))
    assert choice() == measured and len(set(measured.values())) == 2


def test_three_widths_follow_the_measured_constants(monkeypatch):
    """With three widths the ratios of the constants decide how many units take each width, at the same bits."""
    import collections
    from mcq import distortion
    matrices = rows(layers=1, experts=256)
    relative = {row.name: 1.0 + (row.expert * 37 % 101) / 10 for row in matrices}

    def counts():
        ladder = Ladder((1.25, 1.75, 2), 1.5, matrices, book(1.25, 1.75, 2))
        chosen = ladder.check(unit(0), ladder.choose(unit(0), relative, dict.fromkeys(range(256), 1.0),
                                                     dict.fromkeys(range(256), 10 ** 9)))
        return collections.Counter(chosen.values())

    table = distortion.load()
    assert [allocate.distortion(bits) for bits in (1.25, 1.75, 2)] == [table["fq1p25"], table["fq1p75"], table["fq2"]]
    measured = counts()
    monkeypatch.setattr(allocate, "distortion", lambda bits: {1.25: 1.0, 1.75: 0.9, 2: 0.1}[bits])
    assert counts() != measured
