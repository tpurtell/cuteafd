"""Reply-reference sidecar (#573): the stand-alone source pass on the synthetic MCQ family against brute force, and
the sums an encode accumulates itself (#864) against that pass."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import mcq_synthetic as synthetic  # noqa: E402
import reply_ref  # noqa: E402
from mcq import calibrate, journal as journaling, source as sourcing  # noqa: E402

ROUTED = list(range(synthetic.LAYERS))
SOURCE = dict(repo="example/source", revision="0123456789abcdef0123456789abcdef01234567")
DATASET = dict(repo_id="wrldsuksgo2mars/agentic-quant-panel-v3", revision="e3ac6ee6126f469e37ddf879a6cb2dccc10c6c99",
               sha256sums_sha256="c504793259a6ea0e323e6e4e95d347ecd585d79dc80f67529b4c4b325ea05a7f")
COMMIT = "c" * 40
FIXTURE = HERE.parents[1] / "scripts/tests/fixtures/mc-v1"


class Stop(RuntimeError):
    pass


def run_pass(root, snapshot, *, window_tokens=64, hooks=None, adapter=None, routed=ROUTED, tokens=None):
    """What ``reply_ref.run`` does, on the synthetic adapter by default (no corpus)."""
    source = sourcing.SnapshotSource(snapshot)
    adapter = adapter(source) if adapter is not None else synthetic.Adapter(source)
    key = journaling.numeric_identity(source=source.identity(), corpus="synthetic-tokens-v1",
                                      recipe=dict(tool="reply-ref", window_tokens=window_tokens), fork_pin=None,
                                      numeric_files=[reply_ref.__file__, synthetic.__file__], contract={})
    journal = journaling.Journal(root / "journal", root / "journal-output", key, [])
    plan = [unit for name in adapter.units() if name not in journal.sealed for unit in adapter.read_plan(name)]
    try:
        if plan:
            with source.open(plan, root / "prefetch") as prefetcher:
                reply_ref.ReplyRefPass(adapter, prefetcher, journal, root / "layers", device="cpu",
                                       window_tokens=window_tokens, hooks=hooks).run()
    finally:
        journal.close()
    return reply_ref.finalize(root, routed, source=SOURCE, dataset=DATASET,
                              tokens=tokens or sum(synthetic.PROMPTS), commit=COMMIT)


def brute_force(snapshot, *, candidates=False):
    """Per layer and expert: F64 sums and counts of relu(x @ up.T) over every routed (token, expert) pair,
    with the synthetic forward written out token by token."""
    tensors, _ = reply_ref._read_safetensors(Path(snapshot) / "model.safetensors")
    hidden = torch.cat([tensors["embed.weight"][ids] for ids in synthetic.tokens()])
    result = {}
    for layer in ROUTED:
        prefix = f"layers.{layer}."
        proj, gate = tensors[prefix + "proj.weight"], tensors[prefix + "gate.weight"]
        up, down = tensors[prefix + "experts.up"], tensors[prefix + "experts.down"]
        middle = hidden + torch.tanh(hidden.to(torch.bfloat16) @ proj.T).float()
        sums = torch.zeros(synthetic.EXPERTS, synthetic.INNER, dtype=torch.float64)
        rows = torch.zeros(synthetic.EXPERTS, dtype=torch.int64)
        combined = torch.zeros_like(middle)
        for t, x in enumerate(middle):
            scores = torch.sigmoid(x @ gate.T)
            ids = scores.topk(synthetic.TOP_K, sorted=False).indices
            gamma = scores[ids] / scores[ids].sum()
            chosen = ids.tolist()
            if candidates:
                rest = scores.clone()
                rest[ids] = -torch.inf
                chosen += rest.topk(synthetic.TOP_K).indices.tolist()
            for e in chosen:
                act = torch.relu(x.to(torch.bfloat16) @ up[e].T)
                sums[e] += act.double()
                rows[e] += 1
            for e, g in sorted(zip(ids.tolist(), gamma.tolist())):
                combined[t] += (torch.relu(x.to(torch.bfloat16) @ up[e].T) @ down[e].T).float() * g
        result[layer] = (sums, rows)
        hidden = middle + combined
    return result


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    return synthetic.write_snapshot(tmp_path_factory.mktemp("reply-ref") / "snapshot")


def sidecar(root):
    return reply_ref._read_safetensors(Path(root) / "output" / reply_ref.SIDECAR)


def test_mean_matches_brute_force_over_natural_rows_only(tmp_path, snapshot):
    receipt = run_pass(tmp_path / "run", snapshot)
    tensors, metadata = sidecar(tmp_path / "run")
    assert metadata == {"schema": "cuteafd-reply-ref-v1", "source_repo": SOURCE["repo"],
                        "source_revision": SOURCE["revision"]}
    natural, augmented = brute_force(snapshot), brute_force(snapshot, candidates=True)
    tokens = sum(synthetic.PROMPTS)
    for layer in ROUTED:
        mean_name, rows_name = reply_ref.mc_manifest.reply_ref_tensors(layer)
        mean, rows = tensors[mean_name], tensors[rows_name]
        assert mean.dtype == torch.float32 and mean.shape == (synthetic.EXPERTS, synthetic.INNER)
        assert rows.dtype == torch.int32 and rows.shape == (synthetic.EXPERTS,)
        sums, counts = natural[layer]
        # Natural routes only: every token contributes exactly its top-k experts, once each.
        assert torch.equal(rows.to(torch.int64), counts) and int(rows.sum()) == tokens * synthetic.TOP_K
        expected = (sums / counts.clamp(min=1)[:, None]).float()
        torch.testing.assert_close(mean, expected, rtol=2e-3, atol=2e-4)
        assert torch.equal(mean[counts == 0], torch.zeros_like(mean[counts == 0]))
        # Candidate (low-row recovery) rows would change the means: they are excluded.
        with_candidates, all_counts = augmented[layer]
        assert int(all_counts.sum()) == 2 * int(counts.sum())
        assert not torch.allclose(mean, (with_candidates / all_counts.clamp(min=1)[:, None]).float(),
                                  rtol=2e-3, atol=2e-4)
    entry = receipt["entry"]
    assert entry["layers"] == ROUTED and entry["experts"] == synthetic.EXPERTS
    assert entry["intermediate"] == synthetic.INNER and entry["calibration"]["tokens"] == tokens
    assert entry["calibration"]["method"] == "source-natural-down-input-mean-v1"
    assert entry["calibration"]["producer"] == {"commit": COMMIT} and entry["calibration"]["dataset"] == DATASET
    assert [row["rows_total"] for row in receipt["coverage"]] == [tokens * synthetic.TOP_K] * len(ROUTED)
    assert receipt["totals"]["below_min_rows"] == sum(
        int((natural[layer][1] < reply_ref.MIN_ROWS).sum()) for layer in ROUTED)


def test_window_size_only_regroups_the_bank(tmp_path, snapshot):
    run_pass(tmp_path / "small", snapshot, window_tokens=37)
    run_pass(tmp_path / "whole", snapshot, window_tokens=1 << 20)
    small, _ = sidecar(tmp_path / "small")
    whole, _ = sidecar(tmp_path / "whole")
    for name in small:
        if name.endswith(".rows"):
            assert torch.equal(small[name], whole[name])
        else:
            torch.testing.assert_close(small[name], whole[name], rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("stop", [("seal", "layer-1"), ("window", "layer-2")])
def test_resume_writes_an_identical_file(tmp_path, snapshot, stop):
    run_pass(tmp_path / "fresh", snapshot)
    hook, at = stop

    def die(unit, **_):
        if unit == at:
            raise Stop(unit)
    with pytest.raises(Stop):
        run_pass(tmp_path / "resumed", snapshot, hooks={hook: die})
    sealed = json.loads((tmp_path / "resumed/journal/frontier.json").read_text())["units"]
    assert at not in sealed and sealed[-1] == f"layer-{int(at[-1]) - 1}"
    run_pass(tmp_path / "resumed", snapshot)
    fresh = (tmp_path / "fresh/output" / reply_ref.SIDECAR).read_bytes()
    assert (tmp_path / "resumed/output" / reply_ref.SIDECAR).read_bytes() == fresh
    receipts = [json.loads((tmp_path / run / "output" / reply_ref.RECEIPT).read_text()) for run in ("fresh", "resumed")]
    assert receipts[0] == receipts[1]


def encode(root, snapshot, **options):
    """The synthetic encode with the reply reference, and its sidecar assembled as the CLI does."""
    synthetic.run(root, snapshot, reply_ref=True, **options)
    return finalize(root)


def finalize(root):
    return reply_ref.finalize(root / "reply-ref", ROUTED, source=SOURCE, dataset=DATASET,
                              tokens=sum(synthetic.PROMPTS), commit=COMMIT)


def encoded_files(root, codecs):
    return {name: (Path(root) / "output" / name).read_bytes() for name in synthetic.files(codecs)}


@pytest.fixture(scope="module")
def whole(snapshot, tmp_path_factory):
    """The stand-alone pass with every token in one window: the encode's own bank."""
    root = tmp_path_factory.mktemp("whole")
    return root, run_pass(root, snapshot, window_tokens=1 << 20)


@pytest.mark.parametrize("workers,codecs", [(1, (synthetic.Codec(),)), (3, synthetic.TRIPLE)])
def test_the_encode_writes_the_stand_alone_pass_s_file(tmp_path, snapshot, whole, workers, codecs):
    """Byte for byte, receipt included, for any worker count and any number of packages; the encoded bytes are those of
    an encode without it. Recovery and identity rows, which this encode has, are in neither."""
    root, receipt = whole
    assert encode(tmp_path / "with", snapshot, workers=workers, codecs=codecs) == receipt
    for name in (reply_ref.SIDECAR, reply_ref.RECEIPT):
        assert (tmp_path / "with/reply-ref/output" / name).read_bytes() == (root / "output" / name).read_bytes()
    synthetic.run(tmp_path / "without", snapshot, workers=workers, codecs=codecs)
    assert encoded_files(tmp_path / "with", codecs) == encoded_files(tmp_path / "without", codecs)
    for path in sorted((tmp_path / "without/journal/layers").iterdir()):
        ours, theirs = (json.loads(at.read_text())["evidence"]
                        for at in (tmp_path / "with/journal/layers" / path.name, path))
        assert ("reply_ref" in ours) == (path.stem != "00000")       # the embedding routes nothing
        assert {key: value for key, value in ours.items() if key not in ("reply_ref", "prefetch")} == \
            {key: value for key, value in theirs.items() if key != "prefetch"}
    rows = [row for path in (tmp_path / "with/journal/layers").iterdir()
            for row in json.loads(path.read_text())["evidence"].get("route_rows", [])]
    assert any(augmented for _, augmented, _ in rows) and any(missing for _, _, missing in rows)


def test_held_out_records_stay_out_of_the_reply_reference(tmp_path, snapshot, whole):
    """They are replayed after the calibration records, so an expert's last chunk may hold rows of both."""
    g = torch.Generator().manual_seed(3)
    extra = [torch.randint(0, synthetic.VOCAB, (count,), generator=g) for count in (35, 28)]
    encode(tmp_path, snapshot, held_out=extra, cache=False)
    ours, theirs = sidecar(tmp_path / "reply-ref")[0], sidecar(whole[0])[0]
    assert ours.keys() == theirs.keys()
    for name, value in theirs.items():
        if name.endswith(".rows"):
            assert torch.equal(ours[name], value)
        else:
            torch.testing.assert_close(ours[name], value, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("unit,groups", [("layer-0", 2), ("layer-2", 5)])
def test_a_killed_encode_resumes_to_the_same_file(tmp_path, snapshot, whole, unit, groups):
    command = [sys.executable, str(Path(synthetic.__file__)), "--root", str(tmp_path), "--snapshot", str(snapshot),
               "--workers", "2", "--reply-ref"]
    killed = subprocess.run([*command, "--kill-unit", unit, "--kill-groups", str(groups)], capture_output=True)
    assert killed.returncode == 137, killed.stderr.decode()
    sealed = int(unit[-1])
    assert len(json.loads((tmp_path / "journal/frontier.json").read_text())["units"]) == 1 + sealed
    # Only sealed layers have their sums on disk.
    saved = sorted((tmp_path / "reply-ref/layers").iterdir())
    assert [path.name for path in saved] == [f"layer-{layer:05d}.safetensors" for layer in range(sealed)]
    kept = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in saved}
    resumed = subprocess.run(command, capture_output=True)
    assert resumed.returncode == 0, resumed.stderr.decode()
    assert all((path.read_bytes(), path.stat().st_mtime_ns) == was for path, was in kept.items())
    assert finalize(tmp_path) == whole[1]
    assert (tmp_path / "reply-ref/output" / reply_ref.SIDECAR).read_bytes() == \
        (whole[0] / "output" / reply_ref.SIDECAR).read_bytes()


@pytest.mark.parametrize("damage", ["change", "remove"])
def test_a_resume_refuses_sums_that_differ_from_the_sealed_layer(tmp_path, snapshot, damage):
    def die(unit):
        if unit == "layer-2":
            raise Stop(unit)
    with pytest.raises(Stop):
        synthetic.run(tmp_path, snapshot, reply_ref=True, hooks=dict(seal=die))
    path = reply_ref.layer_file(tmp_path / "reply-ref/layers", 1)
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.unlink()
    if damage == "change":
        path.write_bytes(bytes(data))
    with pytest.raises(journaling.JournalCorrupt, match="sums of layer-1"):
        synthetic.run(tmp_path, snapshot, reply_ref=True)


@pytest.mark.parametrize("mode", ["full", "windowed"])
def test_the_stand_alone_pass_reads_long_documents_as_the_corpus_holds_them(tmp_path, monkeypatch, mode):
    import panel_corpus
    (tmp_path / "manifest.json").write_text(json.dumps(dict(contract=dict(long_context_mode=mode))))
    monkeypatch.setattr(panel_corpus, "load_token_records", lambda *args, **options: options)
    options, manifest = reply_ref._corpus_records(tmp_path)
    assert options == dict(full=True, long_context_mode=mode) and manifest["contract"]["long_context_mode"] == mode


def test_down_input_mean_accumulates_in_f64():
    accumulator = calibrate.DownInputMean(3, 4, "cpu")
    rows = torch.full((5, 4), 1 + 2 ** -7, dtype=torch.bfloat16)
    accumulator.add(1, rows[:2])
    accumulator.add(1, rows[2:])
    assert accumulator.sums.dtype == torch.float64 and accumulator.rows.tolist() == [0, 5, 0]
    assert torch.equal(accumulator.mean()[1], torch.full((4,), 1 + 2 ** -7))
    assert torch.equal(accumulator.mean()[0], torch.zeros(4))
    with pytest.raises(ValueError):
        accumulator.add(0, torch.zeros(2, 5))


def package_from_fixture(root):
    shutil.copytree(FIXTURE, root)
    return root


def test_attach_binds_the_sidecar_to_a_package_from_the_same_source(tmp_path, snapshot):
    run_pass(tmp_path / "run", snapshot)
    package = package_from_fixture(tmp_path / "package")
    before = {v["name"]: v["fingerprint"] for v in json.loads((package / "cuteafd-mc.json").read_text())["variants"]}
    result = reply_ref.attach(package, tmp_path / "run")
    manifest = json.loads((package / "cuteafd-mc.json").read_text())
    reply_ref.mc_manifest.validate(manifest, package)
    reply_ref.mc_manifest.check_reply_ref_file(package, manifest["reply_ref"])
    assert result["layers"] == len(ROUTED) and manifest["reply_ref"]["source"] == manifest["source"]
    assert {v["name"]: v["fingerprint"] for v in manifest["variants"]} == before
    assert (package / reply_ref.SIDECAR).read_bytes() == (tmp_path / "run/output" / reply_ref.SIDECAR).read_bytes()
    # Attaching again replaces the entry with the same bytes.
    reply_ref.attach(package, tmp_path / "run")
    assert json.loads((package / "cuteafd-mc.json").read_text()) == manifest


def test_attach_refuses_another_source_and_hub_snapshots(tmp_path, snapshot):
    run_pass(tmp_path / "run", snapshot)
    other = package_from_fixture(tmp_path / "other")
    manifest = json.loads((other / "cuteafd-mc.json").read_text())
    manifest["source"]["revision"] = "f" * 40
    (other / "cuteafd-mc.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="different source checkpoint"):
        reply_ref.attach(other, tmp_path / "run")
    assert not (other / reply_ref.SIDECAR).exists()
    hub = package_from_fixture(tmp_path / "hub/models--org--name/snapshots/abc")
    with pytest.raises(ValueError, match="Hub cache snapshot"):
        reply_ref.attach(hub, tmp_path / "run")


def test_sidecar_is_one_reply_ref_stack_file(tmp_path, snapshot):
    run_pass(tmp_path / "run", snapshot)
    tensors, _ = sidecar(tmp_path / "run")
    plan = reply_ref.file_layout.plan_files({"reply-ref": {n: t.numel() * t.element_size() for n, t in tensors.items()}})
    assert list(plan) == ["reply-ref-00001-of-00001.safetensors"]
    assert all(reply_ref.file_layout.is_expert(name) for name in tensors)


def test_glm5_flash_tiny_covers_the_routed_target_layers_and_never_the_mtp_layer(tmp_path):
    import mcq_glm5_flash_tiny as tiny
    from mcq.adapters import glm5_flash
    tiny.cpu_kda()
    snapshot = tiny.write_snapshot(tmp_path / "snapshot")

    def adapter(source):
        units = reply_ref.decoder_units(glm5_flash.Adapter(source, []))
        assert units == ["embed", *[f"layer-{i:02d}" for i in range(tiny.LAYERS)]]
        return glm5_flash.Adapter(source, tiny.prompts(), units=units)
    tokens = sum(tiny.PROMPTS)
    receipt = run_pass(tmp_path / "run", snapshot, adapter=adapter, routed=[3, 4], tokens=tokens, window_tokens=50)
    tensors, _ = sidecar(tmp_path / "run")
    assert sorted(tensors) == sorted(name for layer in (3, 4) for name in reply_ref.mc_manifest.reply_ref_tensors(layer))
    for layer in (3, 4):
        mean, rows = (tensors[name] for name in reply_ref.mc_manifest.reply_ref_tensors(layer))
        assert mean.shape == (tiny.EXPERTS, 128) and int(rows.sum()) == tokens * 8
        assert bool(torch.isfinite(mean).all()) and bool((mean[rows > 0].abs().sum(1) > 0).all())
    assert receipt["entry"]["experts"] == tiny.EXPERTS and receipt["entry"]["intermediate"] == 128
    # One window or many: the same routed rows reach every expert.
    whole = run_pass(tmp_path / "whole", snapshot, adapter=adapter, routed=[3, 4], tokens=tokens, window_tokens=1 << 20)
    assert [row["rows_total"] for row in whole["coverage"]] == [row["rows_total"] for row in receipt["coverage"]]
    other, _ = sidecar(tmp_path / "whole")
    for name, value in tensors.items():
        torch.testing.assert_close(other[name], value, rtol=1e-5, atol=1e-6)


def test_family_store_links_one_sidecar_per_source(tmp_path, snapshot):
    run_pass(tmp_path / "run", snapshot)
    store = tmp_path / "store"
    directory = reply_ref.publish_to_store(store, tmp_path / "run/output")
    assert directory.name == "example--source@" + SOURCE["revision"]
    _, receipt = reply_ref.store_entry(store, SOURCE)
    assert receipt["entry"]["sha256"] == json.loads((tmp_path / "run/output/reply-ref.json").read_text())["entry"]["sha256"]
    assert reply_ref.publish_to_store(store, tmp_path / "run/output") == directory      # idempotent
    assert reply_ref.store_entry(store, dict(SOURCE, revision="f" * 40))[1] is None
    # A package attaches from the store entry as from a run root.
    package = package_from_fixture(tmp_path / "package")
    reply_ref.attach(package, directory)
    assert json.loads((package / "cuteafd-mc.json").read_text())["reply_ref"] == receipt["entry"]
    # Tampered store bytes are never linked.
    data = bytearray((directory / reply_ref.SIDECAR).read_bytes())
    data[-1] ^= 1
    (directory / reply_ref.SIDECAR).write_bytes(bytes(data))
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        reply_ref.store_entry(store, SOURCE)


def test_ergo_runs_on_the_mcq_adapter_and_the_legacy_pipeline_is_gone():
    """``--family ergo`` loads ``mcq/adapters/ergo.py`` (#588); the legacy Ergo closure is deleted."""
    import importlib.util
    from mcq.adapters import ergo
    assert reply_ref.family_adapter("ergo") is ergo.Adapter
    for name in ("ergo", "hy4_flash", "kimi_k3", "inkling2"):
        assert importlib.util.find_spec(name) is None, name
    assert ergo.Adapter.heldout_length_witness.source_revision == ergo.SOURCE_REVISION


def test_ergo_candidate_routes_against_brute_force():
    """Rank 9-16 by the corrected score, each substituted for the weakest native slot (BF16 gain)."""
    from types import SimpleNamespace
    from mcq.adapters import ergo
    generator = torch.Generator().manual_seed(5)
    experts, top_k, tokens = 32, 8, 6
    gate = SimpleNamespace(e_score_correction_bias=torch.randn(experts, generator=generator) * 0.1, top_k=top_k,
                           routed_scaling_factor=2.5)
    logits = torch.randn(tokens, experts, generator=generator)
    ranking = logits.sigmoid() + gate.e_score_correction_bias
    ids = ranking.topk(top_k, dim=1).indices[:, torch.randperm(top_k, generator=generator)]   # unsorted slots
    kept = logits.clone()
    near, gamma = ergo.candidates(gate, logits, ids, torch.bfloat16)
    assert torch.equal(logits, kept) and near.dtype == torch.int32 and gamma.dtype == torch.float32
    scores = logits.sigmoid()
    for t in range(tokens):
        native = ids[t].tolist()
        order = sorted((e for e in range(experts) if e not in native), key=lambda e: -float(ranking[t, e]))
        assert near[t].tolist() == order[:top_k]
        weakest = min(native, key=lambda e: float(ranking[t, e]))
        for rank, expert in enumerate(order[:top_k]):
            total = sum(float(scores[t, e]) for e in native if e != weakest) + float(scores[t, expert])
            expected = torch.tensor(float(scores[t, expert]) / total * gate.routed_scaling_factor)
            assert float(gamma[t, rank]) == pytest.approx(float(expected.bfloat16()), rel=1e-2)

