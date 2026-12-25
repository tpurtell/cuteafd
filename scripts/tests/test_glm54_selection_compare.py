"""The comparison of a GLM-5.4 server's lists with the reference's: what rounding may change, and planted mistakes."""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import glm54_selection_compare as compare  # noqa: E402

TOPK, WINDOW, TOKENS = 64, 16, 200
KNOWN = (1, 30, 46)  # the indexers that the reference has scores of


@pytest.fixture(autouse=True)
def small(monkeypatch):
    for name, value in dict(TOPK=TOPK, WINDOW=WINDOW, LEAST=8, DECODE_ROWS=8).items():
        monkeypatch.setattr(compare, name, value)


def scores(seed, noise=0.0):
    """By indexer, like the reference's: rows from the first that has to choose."""
    out = {}
    for layer in compare.INDEXERS:
        layer = layer if layer < 54 else layer + 28
        value = np.random.default_rng([seed, layer]).standard_normal((TOKENS, TOKENS)).astype(np.float32)
        value += noise * np.random.default_rng([seed, layer, 1]).standard_normal(value.shape).astype(np.float32)
        value[np.triu_indices(TOKENS, 1)] = -np.inf
        out[layer] = value[TOPK:]
    return out


def save(path, values, layers=KNOWN):
    np.savez(path, first=TOPK, tokens=np.arange(TOKENS), layers=np.array(layers), **{f"scores{k}": values[k] for k in layers})
    return path


def lists(values):
    """What a server without mistakes attends to: layer -> [(position, ids)]."""
    top = {layer: [np.flatnonzero(row) for row in compare.chosen(value)] for layer, value in values.items()}
    out = {}
    for layer, source in compare.sources().items():
        rows = []
        for n, position in enumerate(range(TOPK, TOKENS)):
            ids = top[source][n]
            if layer in compare.SECOND:
                ids = np.concatenate([2 * ids, 2 * np.arange(position + 1 - WINDOW, position + 1) + 1])
            rows.append((position, np.sort(ids)))
        out[layer] = rows
    return out


def steps(rows):
    """The step of every row as the engine counts them: here of four rows, or fewer if the positions don't go on."""
    out = [0] if rows else []
    for (before, _), (position, _) in zip(rows, rows[1:]):
        out.append(out[-1] + (position != before + 1 or position % 4 == 3))
    return out


def write(folder, files, numbered=steps, kept=TOPK):
    folder.mkdir(exist_ok=True)
    (folder / "manifest.jsonl").write_text(json.dumps({"from": kept}) + "\n")
    for layer, rows in files.items():
        second = layer in compare.SECOND
        width = TOPK + (WINDOW if second else 0)
        with open(folder / f"layer-{layer:03}.bin", "wb") as file:
            file.write(b"SSEL0001" + struct.pack("<6IQ", layer, width, 1, compare.sources()[layer], 2 if second else 1, 0, len(rows)))
            for step, (position, ids) in zip(numbered(rows), rows):
                padded = np.full(width, -1, "<i4")
                padded[:len(ids)] = ids
                file.write(struct.pack("<QQii", step, position, position + 1, len(ids)) + padded.tobytes())
    return folder


@pytest.fixture
def case(tmp_path):
    reference = save(tmp_path / "clean.npz", scores(1))
    allowed = compare.limits(reference, [save(tmp_path / "rounded.npz", scores(1, 0.03))])["limits"]
    return tmp_path, reference, allowed, lists(scores(1, 0.03))


def test_rounding_passes_and_every_layer_is_compared(case):
    folder, reference, allowed, files = case
    lines, faults = compare.compare(write(folder / "dump", files), reference, allowed)
    assert not faults and len(lines) == 49
    known = [line for line in lines if "matching" in line]
    assert [line["layer"] for line in known] == [1, 30, 46, 58, 59, 60, 61, 74, 75, 76, 77]
    assert all(0.9 < line["matching"] < 1 and line["farthest"] < 0.3 for line in known)
    assert all(line["as_selected"] for line in lines if line["part"] == "second pass")


def both(files):
    """The first pass over layer 30 has a wrong list, and the second one the same."""
    files[30] = [(p, np.sort(np.random.default_rng(p).choice(p + 1, TOPK, replace=False))) for p, _ in files[30]]
    files[58] = [(p, np.sort(np.concatenate([2 * ids, 2 * np.arange(p + 1 - WINDOW, p + 1) + 1]))) for p, ids in files[30]]


def other(files):
    """The second pass over layers 30 to 33 takes the list of layer 46."""
    for layer in range(58, 62):
        files[layer] = files[layer + 16]


def late(files):
    """Every row has the list of the one before; the first keeps its own."""
    for layer in (1, 30, 46):
        rows = files[layer]
        files[layer] = rows[:1] + [(position, before) for (position, _), (_, before) in zip(rows[1:], rows)]


def shifted(files):
    """Every list names the token behind the right one."""
    for layer in KNOWN:
        files[layer] = [(position, np.unique(np.where(ids == position, 0, ids + 1))) for position, ids in files[layer]]


def moved(files):
    """The rows are written under the next position."""
    for layer in files:
        files[layer] = [(position + 1, ids) for position, ids in files[layer]]


def missing(files):
    del files[60]


def short(files):
    """One row of a layer was not written."""
    del files[46][10]


def window(files):
    files[75] = [(position, ids[ids != 2 * (position + 1 - WINDOW) + 1]) for position, ids in files[75]]


@pytest.mark.parametrize("plant, message", [
    (both, "layer 30 (first pass): misses"), (other, "layer 58 (second pass): "), (late, "layer 30 (first pass): misses"),
    (shifted, "layer 1 (prelude): misses"), (moved, "layer 0: 1 rows are missing, the first at position 64"),
    (missing, "layers missing: [60]"), (short, "layer 46: 1 rows are missing, the first at position 74"), (window, "layer 75 (second pass): 136 rows have another window")])
def test_planted_mistakes_are_noticed(case, plant, message):
    folder, reference, allowed, files = case
    plant(files)
    _, faults = compare.compare(write(folder / "dump", files), reference, allowed)
    assert any(message in fault for fault in faults), faults


@pytest.mark.parametrize("header", [False, True])
def test_swapped_passes_are_noticed(case, header):
    """The two files of physical layer 30 change places, with their headers or only what is behind them."""
    folder, reference, allowed, files = case
    dump = write(folder / "dump", files)
    first, second = dump / "layer-030.bin", dump / "layer-058.bin"
    a, b = first.read_bytes(), second.read_bytes()
    if header:
        a, b = a[:8] + struct.pack("<I", 58) + a[12:], b[:8] + struct.pack("<I", 30) + b[12:]
    first.write_bytes(b), second.write_bytes(a)
    _, faults = compare.compare(dump, reference, allowed)
    assert [fault.split(":")[0] for fault in faults[:2]] == ["layer 30", "layer 58"], faults


def test_a_mistake_in_a_layer_without_reference_shows_in_the_second_pass(case):
    folder, reference, allowed, files = case
    files[55] = files[60]
    _, faults = compare.compare(write(folder / "dump", files), reference, allowed)
    assert len(faults) == 1 and "layer 55 (second pass)" in faults[0] and "layer 26 selected" in faults[0]


def test_the_last_run_of_a_row_counts(case):
    folder, reference, allowed, files = case
    wrong = lists(scores(2))
    # Rejected drafts first, then the same rows with the right tokens.
    again = {layer: rows[:100] + wrong[layer][100:103] + rows[100:] for layer, rows in files.items()}
    assert not compare.compare(write(folder / "again", again), reference, allowed)[1]
    late = {layer: rows[:103] + wrong[layer][100:] for layer, rows in files.items()}
    faults = compare.compare(write(folder / "late", late), reference, allowed)[1]
    assert faults and all("misses" in fault for fault in faults)
    # Another text behind a mark, of which only the end was run.
    dump = write(folder / "late", {layer: wrong[layer] + rows[100:] for layer, rows in files.items()})
    since = compare.mark(write(folder / "before", wrong))
    assert not compare.compare(dump, reference, allowed, start=TOPK + 100, since=since)[1]
    faults = compare.compare(dump, reference, allowed, since=since)[1]
    assert any("rows are missing" in fault for fault in faults) and any("--from has to be the first position" in fault for fault in faults)
    # Too late a --from leaves rows out that this request has computed, and without the mark it is two requests.
    assert ["--from has to be" in fault for fault in compare.compare(dump, reference, allowed, start=TOPK + 101, since=since)[1]] == [True]
    assert any("more than one request" in fault for fault in compare.compare(dump, reference, allowed)[1])
    assert any("a mark of another folder" in fault for fault in compare.compare(dump, reference, allowed, since=dict.fromkeys(since, 10 ** 6))[1])
    assert "nothing was run since the mark" in compare.compare(dump, reference, allowed, since=compare.mark(dump))[1]


def ended(files, wrong, last):
    """The server stopped behind a step from ``last`` to the end of the text, whose drafts are not the text's tokens."""
    return {layer: rows[:last + 1 - TOPK] + wrong[layer][last + 1 - TOPK:] for layer, rows in files.items()}


@pytest.mark.parametrize("last", [192, 196, 199])
def test_drafts_of_the_last_step_are_not_compared(case, capsys, last):
    """The one that the first run on a server found: its drafts were held against the text's rows. They are neither wrong nor right."""
    folder, reference, allowed, files = case
    numbered = lambda rows: [min(position, last) - TOPK for position, _ in rows]
    dump = write(folder / "dump", ended(files, lists(scores(2)), last), numbered)
    lines, faults = compare.compare(dump, reference, allowed)
    left = list(range(last + 1, TOKENS))
    assert not faults and all(line["drafts"] == left and not line["other"] and line["rows"] == TOKENS - TOPK - len(left) for line in lines)
    compare.report(lines, faults, allowed)
    out = capsys.readouterr().out
    assert ("NOT COMPARED" in out and "INCOMPLETE" in out and "EQUAL" not in out) if left else "EQUAL up to rounding" in out
    # The hard checks take these rows as well.
    for layer in (60, 61):
        files[layer] = files[layer][:-1] + [(TOKENS - 1, np.sort(np.append(files[layer][-1][1][:-1], 2 * TOKENS + 1)))]
    assert any("layer 60 (second pass): 1 rows name a token behind them" in fault for fault in compare.compare(write(folder / "dump", files, numbered), reference, allowed)[1])


@pytest.mark.parametrize("parting", [150, 199, 200])
def test_rows_behind_another_answer_are_not_compared(case, capsys, monkeypatch, parting):
    """The server goes on with another token from ``parting`` on: its rows from there on have no reference, those before it have."""
    folder, reference, allowed, files = case
    wrong = lists(scores(2))
    dump = write(folder / "dump", {layer: rows[:parting - TOPK] + wrong[layer][parting - TOPK:] for layer, rows in files.items()})
    served = [*range(parting), *range(5000, 5100)]
    lines, faults = compare.compare(dump, reference, allowed, served=served)
    other = list(range(parting, TOKENS))
    assert not faults and all(line["other"] == other and not line["drafts"] and line["rows"] == parting - TOPK for line in lines)
    # Without the tokens they are held against the text, and one before the parting is judged either way.
    assert bool(compare.compare(dump, reference, allowed)[1]) == bool(other)
    late(files)
    assert any("misses" in fault for fault in compare.compare(write(folder / "late", files), reference, allowed, served=served)[1])
    (folder / "tokens.json").write_text(json.dumps(served))
    monkeypatch.setattr(compare, "ROUNDING", allowed)
    monkeypatch.setattr(sys, "argv", ["compare", "compare", str(dump), str(reference), "--inputs", "same", "--tokens", str(folder / "tokens.json")])
    assert compare.main() == (2 if other else 0)
    out = capsys.readouterr().out
    assert ("NOT COMPARED" in out and "INCOMPLETE" in out and "EQUAL" not in out) if other else "EQUAL up to rounding" in out
    # An answer that ends before the text does, and a request with another prompt: nothing to compare, which is no fault of the lists.
    assert compare.compare(dump, reference, allowed, served=served[:parting])[0][0]["rows"] == parting - TOPK
    lines, faults = compare.compare(dump, reference, allowed, served=[7] + served[1:])
    assert not faults and all(line["rows"] == 0 and len(line["other"]) == TOKENS - TOPK and "matching" not in line for line in lines)
    (folder / "tokens.json").write_text(json.dumps([7] + served[1:]))
    assert compare.main() == 2 and "INCOMPLETE: no row was compared" in capsys.readouterr().out


def test_accepted_drafts_are_compared_and_rejected_ones_are_not(case):
    """Steps of four rows. The first draft of the step at 164 is accepted, so row 165 counts, and 166 and 167 as they are run again."""
    folder, reference, allowed, files = case
    wrong, at = lists(scores(2)), 164 - TOPK
    number = lambda rows: [n if n < at else at + (n - at) // 4 if n < at + 4 else at + 1 + n - (at + 4) for n in range(len(rows))]
    run = lambda accepted, rejected: {layer: rows[:at + 1] + accepted[layer][at + 1:at + 2] + rejected[layer][at + 2:at + 4] + rows[at + 2:] for layer, rows in files.items()}
    good = compare.compare(write(folder / "good", run(files, wrong), number), reference, allowed)
    assert not good[1] and all(line["rows"] == TOKENS - TOPK for line in good[0])
    bad = compare.compare(write(folder / "bad", run(wrong, files), number), reference, allowed)[1]
    assert bad and all("in one row" in fault or "over all rows" in fault for fault in bad)


def test_settled_rows():
    steps, positions = np.array([0] * 9 + [1] * 4 + [2] * 2 + [3] * 3), np.array([*range(9), *range(9, 13), 11, 12, 12, 13, 14])
    assert compare.settled(steps, positions, 0).tolist() == [True] * 9 + [True, True, False, False] + [True, False] + [True, False, False]
    # More rows than a decode step can have are a prompt's.
    assert compare.settled(np.zeros(9, int), np.arange(9), 0).all() and compare.settled(np.zeros(8, int), np.arange(8), 0).sum() == 1
    # A step that begins with the first row that is kept may have begun before it, unless it is a prompt's or nothing can be before it.
    assert not compare.settled(np.zeros(3, int), np.arange(64, 67), 64).any() and compare.settled(np.zeros(3, int), np.arange(64, 67), 63).sum() == 1
    assert compare.settled(np.zeros(9, int), np.arange(64, 73), 64).all()
    # The step after it settles what comes before its own first row, whether it is clipped itself or not.
    assert compare.settled(np.array([0, 0, 0, 1, 1]), np.array([64, 65, 66, 65, 66]), 64).tolist() == [True, False, False, True, False]
    assert not compare.settled(np.array([0, 0, 1, 1]), np.array([64, 65, 64, 65]), 64).any()


def test_a_step_that_the_dump_has_clipped(tmp_path):
    """The one that codex found. The dump keeps rows from 64 on. A decode step over 63 and 64 leaves only the draft in the files."""
    values = {layer: value[:1] for layer, value in scores(1).items()}
    reference = tmp_path / "short.npz"
    np.savez(reference, first=TOPK, tokens=np.arange(TOPK + 1), layers=np.array(KNOWN), **{f"scores{k}": values[k][:, :TOPK + 1] for k in KNOWN})
    allowed, right = dict(all=0.147, row=0.390), {layer: rows[:1] for layer, rows in lists(scores(1)).items()}
    # The lists of a rejected draft. At 64 there is one token to leave out, so another one is.
    wrong = {layer: [(TOPK, np.setdiff1d(np.arange(TOPK + 1), [(np.setdiff1d(np.arange(TOPK + 1), right[layer][0][1]) + 7) % TOPK]))] for layer in right if layer not in compare.SECOND}
    last = 2 * np.arange(TOPK + 1 - WINDOW, TOPK + 1) + 1
    wrong |= {layer: [(TOPK, np.sort(np.concatenate([2 * wrong[source][0][1], last])))] for layer, source in compare.sources().items() if layer in compare.SECOND}
    each = lambda rows: list(range(len(rows)))
    # Nothing behind it: nobody knows whether the draft was accepted.
    lines, faults = compare.compare(write(tmp_path / "alone", wrong, each), reference, allowed)
    assert not faults and all(line["drafts"] == [TOPK] and line["rows"] == 0 for line in lines)
    # Rejected and run again from the same position: that is still one request, and the last step may be clipped as well.
    lines, faults = compare.compare(write(tmp_path / "again", {layer: wrong[layer] + right[layer] for layer in wrong}, each), reference, allowed)
    assert not faults and all(line["drafts"] == [TOPK] for line in lines)


def test_a_retry_at_the_first_row_that_is_kept(case):
    """Steps over 62 to 65 and 63 to 66, of which the files have the rows from 64 on, then 64 and the rest of the text."""
    folder, reference, allowed, files = case
    wrong = lists(scores(2))
    number = lambda rows: [0, 0, 1, 1, 1, *range(2, len(rows) - 3)]
    drafts = {layer: wrong[layer][:2] + wrong[layer][:3] + rows for layer, rows in files.items()}
    lines, faults = compare.compare(write(folder / "retry", drafts, number), reference, allowed)
    assert not faults and all(line["rows"] == TOKENS - TOPK for line in lines)
    # The same steps where nothing was clipped are another request, and so is a prompt that begins there again.
    assert any("more than one request" in fault for fault in compare.compare(write(folder / "whole", drafts, number, kept=TOPK - 1), reference, allowed)[1])
    prompt = {layer: rows[:2] + rows for layer, rows in files.items()}
    assert any("more than one request" in fault for fault in compare.compare(write(folder / "prompt", prompt, lambda rows: [0, 0, *[1] * (len(rows) - 2)]), reference, allowed)[1])


def test_limits_that_a_wrong_list_would_meet_are_refused(tmp_path):
    reference = save(tmp_path / "clean.npz", scores(1))
    with pytest.raises(ValueError, match="a wrong list"):
        compare.limits(reference, [save(tmp_path / "noise.npz", scores(1, 1.0))])
    with pytest.raises(ValueError, match="another text"):
        other = dict(np.load(reference)) | {"tokens": np.arange(1, TOKENS + 1)}
        np.savez(tmp_path / "other.npz", **other)
        compare.limits(reference, [tmp_path / "other.npz"])


def in_layers(change, layers=None):
    """``change`` for the rows of these layers, or of all."""
    def plant(files):
        for layer in files if layers is None else layers:
            files[layer] = change(files[layer])
    return plant


def once_more(rows): return rows[:11] + rows[10:]
def drafts_again(rows): return rows[:60] + rows[50:]
def left_out(rows): return rows[:40] + rows[45:]
def turned(rows): return rows[:40] + rows[45:50] + rows[40:45] + rows[50:]
def labelled(by): return lambda rows: rows[:40] + [(rows[40][0] + by, rows[40][1])] + rows[41:]


SECOND, FIRST = tuple(range(54, 82)), tuple(layer for layer in compare.sources() if layer not in range(54, 82))


@pytest.mark.parametrize("plant, message", [
    (in_layers(once_more, [layer for layer in compare.sources() if layer]), "layers [0] have run other rows"),
    (in_layers(drafts_again, SECOND), "have run other rows"), (in_layers(drafts_again, FIRST), "have run other rows"),
    (in_layers(drafts_again, [60]), "layers [60] have run other rows"),
    (in_layers(left_out), "no step has run position 104"), (in_layers(left_out, [2]), "layers [2] have run other rows"),
    (in_layers(turned), "more than one request, or not in order"), (in_layers(turned, [2]), "layers [2] have run other rows"),
    (in_layers(labelled(1)), "rows are missing"), (in_layers(labelled(-1)), "rows are missing"),
    (in_layers(labelled(1), [2]), "layers [2] have run other rows"), (in_layers(labelled(-1), [2]), "layers [2] have run other rows"),
    (in_layers(lambda rows: rows + rows), "more than one request"), (in_layers(lambda rows: rows[5:]), "the request begins at position 69")])
def test_other_rows_or_another_order_are_noticed(case, plant, message):
    folder, reference, _, files = case
    plant(files)
    _, faults = compare.compare(write(folder / "dump", files), reference, None)
    assert any(message in fault for fault in faults), faults


def test_steps_of_their_own_are_compared_too(case):
    """Decode steps of one row pass; the same rows in other steps in one layer do not, nor does a number left out."""
    folder, reference, _, files = case
    each = lambda rows: list(range(len(rows)))
    assert not compare.compare(write(folder / "each", files, each), reference, None)[1]
    write(folder / "each", {2: files[2]})
    assert "layers [2] have run other rows" in compare.compare(folder / "each", reference, None)[1][0]
    left = lambda rows: [n + (n > 50) for n in range(len(rows))]
    assert "a step is missing" in compare.compare(write(folder / "left", files, left), reference, None)[1][0]
    hole = {layer: rows[:41] + rows[42:] for layer, rows in files.items()}
    faults = compare.compare(write(folder / "hole", hole, lambda rows: [n // 4 for n in range(len(rows))]), reference, None)[1]
    assert any("a step has rows that do not follow each other" in fault for fault in faults)


@pytest.mark.parametrize("value, message", [(1, "behind them"), (-1000, "behind them")])
@pytest.mark.parametrize("layer", [0, 1, 60])
def test_a_token_that_does_not_exist_is_refused_whatever_is_allowed(case, layer, value, message):
    """The one that codex found: the last token of a row becomes the one after the row, or is below 0."""
    folder, reference, _, files = case
    position, ids = files[layer][10]
    ids = ids.copy()
    ids[-1 if value > 0 else 0] = (position + 1) * (2 if layer == 60 else 1) if value > 0 else value
    files[layer][10] = position, ids
    _, faults = compare.compare(write(folder / "dump", files), reference, dict(all=np.inf, row=np.inf))
    assert any(f"layer {layer} " in fault and message in fault for fault in faults), faults


def twice(files):
    """One token is there twice and another one is missing."""
    position, ids = files[0][20]
    files[0][20] = position, np.sort(np.concatenate([ids[1:], ids[-1:]]))


def behind(files):
    """A row sees the token after it."""
    position, ids = files[0][20]
    files[0][20] = position, np.append(ids[:-1], position + 1)


def few(files):
    files[0][20] = files[0][20][0], files[0][20][1][:-1]


def early(files):
    """A row with nothing to choose from leaves a token out."""
    files[0].insert(0, (30, np.arange(30)))


@pytest.mark.parametrize("plant, message", [(twice, "1 rows name a token twice"), (behind, "1 rows name a token behind them"), (few, "1 rows do not have 64 tokens"),
    (early, "1 rows leave tokens out"), (missing, "layers missing: [60]"), (window, "136 rows have another window"), (other, "rows do not have the list that layer 30 selected")])
def test_hard_checks_decide_whatever_the_indexers_get(case, plant, message):
    folder, reference, allowed, files = case
    plant(files)
    for limit in (allowed, None):
        _, faults = compare.compare(write(folder / f"dump-{limit is None}", files), reference, limit)
        assert any(message in fault for fault in faults), faults


def test_a_second_request_is_no_rejected_draft(case):
    """It begins behind the first one's only step, a long one of the prompt."""
    folder, reference, _, files = case
    prompt = lambda rows: [0] * TOPK + list(range(1, len(rows) - TOPK + 1))
    dump = write(folder / "dump", {layer: rows[:TOPK] + rows[TOPK - 3:] for layer, rows in files.items()}, prompt)
    assert any("more than one request" in fault for fault in compare.compare(dump, reference, None)[1])
    assert not compare.compare(write(folder / "one", files, prompt), reference, None)[1]


def test_misses_of_quantized_inputs_are_reported_and_not_judged(case):
    folder, reference, allowed, _ = case
    far = lists(scores(1, 0.6))
    for layer in far:  # the rows with nothing to choose from are there as well
        for position in reversed(range(TOPK)):
            ids = np.arange(position + 1)
            far[layer].insert(0, (position, np.sort(np.concatenate([2 * ids, 2 * ids[-WINDOW:] + 1])) if layer in compare.SECOND else ids))
    dump = write(folder / "dump", far)
    assert any("misses" in fault for fault in compare.compare(dump, reference, allowed)[1])
    lines, faults = compare.compare(dump, reference, None)
    assert not faults and all(line["all"] > allowed["all"] for line in lines if "matching" in line)


def test_command_line(case, capsys, monkeypatch):
    folder, reference, allowed, files = case
    dump = write(folder / "dump", files)
    monkeypatch.setattr(compare, "ROUNDING", allowed)
    run = lambda *args: monkeypatch.setattr(sys, "argv", ["compare", *map(str, args)]) or compare.main()
    assert run("compare", dump, reference, "--inputs", "same", "--json", folder / "out.json") == 0
    assert "EQUAL up to rounding" in capsys.readouterr().out and not json.loads((folder / "out.json").read_text())["faults"]
    assert run("compare", dump, reference, "--inputs", "quantized") == 0
    out = capsys.readouterr().out
    assert "NOT JUDGED" in out and "HARD CHECKS PASSED, the choice of the tokens is not judged" in out and "EQUAL" not in out
    with pytest.raises(SystemExit):
        run("compare", dump, reference)
    (dump / "layer-060.bin").unlink()
    assert run("compare", dump, reference, "--inputs", "same") == 1
    assert "DIFFERENT" in capsys.readouterr().out
    assert run("mark", dump) == 0 and json.loads(capsys.readouterr().out)["layer-001.bin"] == TOKENS - TOPK


@pytest.mark.container_torch
def test_the_reference_is_watched_and_rounded_like_the_engine():
    """Rounding against all E4M3 numbers, and the scores of two layers from tiles of a text."""
    torch = pytest.importorskip("torch")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python/reference"))
    from types import SimpleNamespace
    from families.glm54 import selection
    from families.mistral_large4 import model
    numbers = [(1 + m / 8) * 2.0 ** (e - 7) for e in range(1, 16) for m in range(8) if (e, m) != (15, 7)] + [m * 2.0 ** -9 for m in range(8)]
    numbers = torch.tensor(sorted({sign * x for x in numbers for sign in (1, -1)}))
    x = torch.randn(64, 128, generator=torch.Generator().manual_seed(1)) * torch.logspace(-5, 1, 128)
    scale = x.abs().amax(-1, keepdim=True) / 448
    nearest = (x / scale)[..., None].sub(numbers).abs().min(-1).values
    rounded = selection.fp8(x) / scale
    assert torch.allclose((rounded - x / scale).abs(), nearest, atol=1e-4) and not torch.equal(rounded, x / scale)
    assert not selection.fp8(torch.zeros(2, 128)).any()

    module = SimpleNamespace(normalized_hadamard=lambda x: x)
    with selection.engine_index(module):
        assert torch.equal(module.normalized_hadamard(x), selection.fp8(x))
    assert module.normalized_hadamard(x) is x

    whole, before = torch.randn(3, 6, 6), model.fixed_index_topk
    with selection.watch(4, 6) as seen:
        for logical in (1, 30):
            seen.before(logical)
            # Two tiles of four rows, the second one filled up, over eight tokens.
            padded = torch.nn.functional.pad(whole[logical % 3], (0, 2, 0, 2))
            for tile in padded.split(4):
                model.fixed_index_topk(tile[None], 2)
    assert model.fixed_index_topk is before
    found = seen.result()
    assert sorted(found) == [1, 30]
    for logical, value in found.items():
        for row in (4, 5):
            assert value[row - 4][:row + 1].tolist() == whole[logical % 3][row][:row + 1].tolist() and np.isneginf(value[row - 4][row + 1:]).all()
