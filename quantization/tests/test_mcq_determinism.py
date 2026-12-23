"""The determinism matrix and the kill-mid-layer restart on the synthetic adapter (CPU).

Worker count 1 against W, a fit against its repeat, and an uninterrupted run
against a run killed in the expert phase and resumed must give identical raw
Hessian bytes and row counts, route selections and recovery rows, the
next-layer activation edge, and packed output bytes.
"""
import json
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mcq_synthetic as synthetic
from mcq import encode


def outputs(root, codecs=(synthetic.Codec(),)):
    return {name: (root / "output" / name).read_bytes() for name in synthetic.files(codecs)}


def evidence(root):
    rows = []
    for path in sorted((root / "journal" / "layers").iterdir()):
        layer = json.loads(path.read_text())
        layer["evidence"].pop("prefetch")
        rows.append(layer)
    return rows


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    return synthetic.write_snapshot(tmp_path_factory.mktemp("source") / "snapshot")


@pytest.fixture(scope="module")
def reference(snapshot, tmp_path_factory):
    root = tmp_path_factory.mktemp("reference")
    journal, stats = synthetic.run(root, snapshot, workers=1)
    assert journal.sealed == ["embed", "layer-0", "layer-1", "layer-2"]
    return root


def test_reference_run_exercises_smooth_global_prior_and_every_file(reference):
    layers = evidence(reference)
    rows = [row for layer in layers[1:] for row in layer["evidence"]["route_rows"]]
    assert all(prior == 64 and identity == 0 for _, prior, identity in rows)
    assert all(natural + prior + identity == natural + 64 for natural, prior, identity in rows)
    assert any(natural < 64 for natural, _, _ in rows) and any(natural > 0 for natural, _, _ in rows)
    assert all(len(data) for data in outputs(reference).values())
    for layer in layers[1:]:
        found = layer["evidence"]
        assert len(found["hessians"]) == 1 + 2 * synthetic.EXPERTS      # core, then up and down per expert
        assert len(found["modules"]) == 1 + 2 * synthetic.EXPERTS and found["frontier"] and found["routes"]


def test_each_group_records_its_progress_write_outside_sealed_evidence(reference):
    journal = reference / "journal"
    events = [json.loads(line) for line in (journal / "events.jsonl").read_text().splitlines()]
    groups = [row for row in events if row["event"] == "group"]
    assert [(row["unit"], row["done"]) for row in groups] == [
        (f"layer-{layer}", done) for layer in range(synthetic.LAYERS)
        for done in range(1, synthetic.EXPERTS // synthetic.GROUP + 1)]
    previous = {row["ordinal"]: row["time"] for row in events if row["event"] == "seal"}
    stages = {"transition_ns", "prepare_ns", "core_progress_ns", "load_ns", "capture_ns",
              "encode_setup_ns", "routes_progress_ns", "routes_ns", "core_finish_ns",
              "experts_progress_ns", "first_group_ns"}
    for row in groups:
        if row["done"] == 1:
            before = row["pre_group"]
            assert before.keys() == stages | {"started_at", "after_seal"}
            assert before["after_seal"] is True
            assert before["started_at"] == previous[int(row["unit"].removeprefix("layer-"))]
            assert all(type(before[key]) is int and before[key] >= 0 for key in stages)
        else:
            assert "pre_group" not in row
        timing = row["progress_write"]
        assert timing["started_at"] > 0
        assert all(timing[stage] >= 0 for stage in ("create_ns", "write_flush_ns", "file_sync_ns",
                                                   "close_replace_ns", "directory_sync_ns", "cleanup_ns"))
    for path in [journal / "progress.json", journal / "frontier.json", *sorted((journal / "layers").iterdir())]:
        assert "progress_write" not in path.read_text()
        assert "pre_group" not in path.read_text()


def test_original_view_is_the_source_bytes(reference, snapshot):
    import mcq.source as sourcing
    inventory = sourcing.SnapshotSource(snapshot).inventory()
    raw = (snapshot / "model.safetensors").read_bytes()
    expected = b""
    for name in ["embed.weight", *[f"layers.{i}.{leaf}.weight" for i in range(synthetic.LAYERS) for leaf in ("proj", "gate")]]:
        extent = inventory[name]
        expected += raw[extent.offset:extent.offset + extent.nbytes]
    assert outputs(reference)["synthetic/original/core.bin"] == expected


# Standard tier checks representative multi-worker determinism (workers=3 vs reference workers=1);
# the full worker-count sweep ([2, 3, 6]) lives in ``test_mcq_determinism_dev.py``.
@pytest.mark.parametrize("workers", [3])
def test_worker_count_does_not_change_any_byte(reference, snapshot, tmp_path, workers):
    synthetic.run(tmp_path, snapshot, workers=workers)
    assert outputs(tmp_path) == outputs(reference)
    assert evidence(tmp_path) == evidence(reference)


def test_core_encodes_overlapping_the_routes_write_the_same_bytes(reference, snapshot, tmp_path, monkeypatch):
    """The overlap a CUDA device takes, forced on the host; a failure in the routes waits for the encodes."""
    started = []
    original = encode.CoreEncodes.__init__

    def forced(self, *arguments, **keywords):
        assert keywords["reserve"] > 0                 # the bank built meanwhile is accounted for
        original(self, *arguments, **dict(keywords, parallel=True))
        started.append(self)
    monkeypatch.setattr(encode.CoreEncodes, "__init__", forced)
    synthetic.run(tmp_path / "overlap", snapshot, workers=1)
    assert len(started) == synthetic.LAYERS and all(core.parallel for core in started)
    assert outputs(tmp_path / "overlap") == outputs(reference)
    assert evidence(tmp_path / "overlap") == evidence(reference)

    def routes(self, module, context):
        raise RuntimeError("routes")
        yield
    monkeypatch.setattr(synthetic.Adapter, "routes", routes)
    with pytest.raises(RuntimeError, match="routes"):
        synthetic.run(tmp_path / "failed", snapshot, workers=1)
    assert started[-1]._handles == [] and started[-1].jobs is None


# Standard tier runs the multi-codec superset; single-codec variant lives in ``test_mcq_determinism_dev.py``.
@pytest.mark.parametrize("codecs", [(synthetic.Codec(), synthetic.Codec("other", -0.3))])
def test_hessian_fed_during_the_forward_is_the_scratch_round_trip(snapshot, tmp_path, codecs):
    """``Capture.hessian`` (one add per record during the forward) against ``rows()`` read back from
    scratch: the same raw Hessian bytes, packed bytes and evidence, one codebook or two."""
    synthetic.run(tmp_path / "rows", snapshot, workers=1, cache=False, codecs=codecs)
    synthetic.run(tmp_path / "taps", snapshot, workers=1, cache=False, codecs=codecs, taps=True)
    assert outputs(tmp_path / "taps", codecs) == outputs(tmp_path / "rows", codecs)
    assert evidence(tmp_path / "taps") == evidence(tmp_path / "rows")


def test_repeat_without_hessian_cache_and_with_a_tight_ram_window_is_identical(reference, snapshot, tmp_path):
    import mcq.source as sourcing
    adapter = synthetic.Adapter(sourcing.SnapshotSource(snapshot))
    largest = max(unit.buffer_bytes for name in adapter.units() for unit in adapter.read_plan(name))
    _, stats = synthetic.run(tmp_path, snapshot, workers=1, cache=False, ram_bytes=largest)
    assert stats["peak_ram_bytes"] <= largest
    assert outputs(tmp_path) == outputs(reference)
    assert evidence(tmp_path) == evidence(reference)


@pytest.fixture(scope="module")
def triple(snapshot, tmp_path_factory):
    root = tmp_path_factory.mktemp("triple")
    synthetic.run(root, snapshot, workers=1, codecs=synthetic.TRIPLE)
    return root


# Standard tier keeps the mid-layer multi-worker triple-codebook SIGKILL subprocess restart;
# additional single-codebook kill points live in ``test_mcq_determinism_dev.py``.
@pytest.mark.parametrize("unit,groups,workers,three", [("layer-1", 3, 2, True)])
def test_kill_mid_layer_then_restart_is_byte_identical(reference, triple, snapshot, tmp_path, unit, groups, workers,
                                                       three):
    command = [sys.executable, str(Path(synthetic.__file__)), "--root", str(tmp_path), "--snapshot", str(snapshot),
               "--workers", str(workers), *(["--triple"] if three else [])]
    reference, codecs, name = ((triple, synthetic.TRIPLE, "alpha") if three
                               else (reference, (synthetic.Codec(),), "synthetic"))
    killed = subprocess.run([*command, "--kill-unit", unit, "--kill-groups", str(groups)], capture_output=True)
    assert killed.returncode == 137, killed.stderr.decode()
    frontier = json.loads((tmp_path / "journal" / "frontier.json").read_text())
    sealed = synthetic.Adapter.units(None)[:synthetic.Adapter.units(None).index(unit)]
    assert frontier["units"] == sealed
    # The kill left the open layer's bytes past the committed lengths, and its scratch behind.
    partial = tmp_path / "output" / name / f"experts/{unit}.bin"
    assert partial.stat().st_size > frontier["files"][f"{name}/experts/{unit}.bin"] == 0
    assert (tmp_path / "output" / name / "k8/core.bin").stat().st_size > frontier["files"][f"{name}/k8/core.bin"]
    assert (tmp_path / "journal" / "scratch").exists()
    resumed = subprocess.run(command, capture_output=True)
    assert resumed.returncode == 0, resumed.stderr.decode()
    events = map(json.loads, (tmp_path / "journal/events.jsonl").read_text().splitlines())
    first, retry = (row["pre_group"] for row in events
                    if row["event"] == "group" and row["unit"] == unit and row["done"] == 1)
    assert first["after_seal"] is True
    assert retry["after_seal"] is False and retry["transition_ns"] == 0
    assert outputs(tmp_path, codecs) == outputs(reference, codecs)
    assert evidence(tmp_path) == evidence(reference)
    assert json.loads((tmp_path / "journal" / "frontier.json").read_text())["files"] == \
        json.loads((reference / "journal" / "frontier.json").read_text())["files"]
    # Bounded rolling edge: one committed boundary, no scratch, no prefetch leftovers.
    assert len(list((tmp_path / "journal" / "edge").iterdir())) == 1
    assert not (tmp_path / "journal" / "scratch").exists() and list((tmp_path / "prefetch").iterdir()) == []


def test_kill_at_the_seal_before_the_frontier_replays_that_layer(reference, snapshot, tmp_path):
    class Stop(Exception):
        pass

    def at_seal(unit):
        if unit == "layer-1":
            raise Stop

    with pytest.raises(Stop):
        synthetic.run(tmp_path, snapshot, workers=2, hooks=dict(seal=at_seal))
    journal, _ = synthetic.run(tmp_path, snapshot, workers=2)
    assert journal.sealed == ["embed", "layer-0", "layer-1", "layer-2"]
    assert outputs(tmp_path) == outputs(reference) and evidence(tmp_path) == evidence(reference)


def test_a_different_numeric_identity_refuses_the_resume(reference, snapshot, tmp_path, monkeypatch):
    import mcq.journal as journaling
    synthetic.run(tmp_path, snapshot)
    original = synthetic.identity
    monkeypatch.setattr(synthetic, "identity",
                        lambda source, contract, codecs: dict(original(source, contract, codecs), corpus="other"))
    with pytest.raises(journaling.IdentityMismatch):
        synthetic.run(tmp_path, snapshot)
