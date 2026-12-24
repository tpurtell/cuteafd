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
    for name, value in dict(TOPK=TOPK, WINDOW=WINDOW, LEAST=8).items():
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


def write(folder, files):
    folder.mkdir(exist_ok=True)
    for layer, rows in files.items():
        second = layer in compare.SECOND
        width = TOPK + (WINDOW if second else 0)
        with open(folder / f"layer-{layer:03}.bin", "wb") as file:
            file.write(b"SSEL0001" + struct.pack("<6IQ", layer, width, 1, compare.sources()[layer], 2 if second else 1, 0, len(rows)))
            for step, (position, ids) in enumerate(rows):
                padded = np.full(width, -1, "<i4")
                padded[:len(ids)] = ids
                file.write(struct.pack("<QQii", step, position, position + 1, len(ids)) + padded.tobytes())
    return folder


@pytest.fixture
def case(tmp_path):
    reference = save(tmp_path / "clean.npz", scores(1))
    allowed = compare.limits(reference, [save(tmp_path / "rounded.npz", scores(1, 0.03))])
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
    again = {layer: rows[:100] + wrong[layer][100:105] + rows[100:] for layer, rows in files.items()}
    assert not compare.compare(write(folder / "again", again), reference, allowed)[1]
    late = {layer: rows + wrong[layer][100:] for layer, rows in files.items()}
    assert compare.compare(write(folder / "late", late), reference, allowed)[1]
    # Another text behind a mark, of which only the end was run.
    dump = write(folder / "late", {layer: wrong[layer] + rows[100:] for layer, rows in files.items()})
    since = compare.mark(write(folder / "before", wrong))
    assert not compare.compare(dump, reference, allowed, start=TOPK + 100, since=since)[1]
    assert "rows are missing" in compare.compare(dump, reference, allowed, since=since)[1][0]


def test_limits_that_a_wrong_list_would_meet_are_refused(tmp_path):
    reference = save(tmp_path / "clean.npz", scores(1))
    with pytest.raises(ValueError, match="a wrong list"):
        compare.limits(reference, [save(tmp_path / "noise.npz", scores(1, 1.0))])
    with pytest.raises(ValueError, match="another text"):
        other = dict(np.load(reference)) | {"tokens": np.arange(1, TOKENS + 1)}
        np.savez(tmp_path / "other.npz", **other)
        compare.limits(reference, [tmp_path / "other.npz"])


def test_command_line(case, capsys, monkeypatch):
    folder, reference, allowed, files = case
    dump, limits = write(folder / "dump", files), folder / "limits.json"
    limits.write_text(json.dumps(allowed))
    run = lambda *args: monkeypatch.setattr(sys, "argv", ["compare", *map(str, args)]) or compare.main()
    assert run("compare", dump, reference, limits, "--json", folder / "out.json") == 0
    assert "EQUAL up to rounding" in capsys.readouterr().out and not json.loads((folder / "out.json").read_text())["faults"]
    (dump / "layer-060.bin").unlink()
    assert run("compare", dump, reference, limits) == 1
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
