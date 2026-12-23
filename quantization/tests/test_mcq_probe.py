"""The layer probe's own rules (CPU); each family's test holds its forwards to the vendor's."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mcq_glm5_flash_tiny as tiny
from mcq import calibrate, cli, encode, probe, source as sourcing


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    tiny.cpu_kda()
    return tiny.write_snapshot(tiny.snapshot_path(tmp_path_factory.mktemp("source")))


@pytest.fixture
def prepared(snapshot, tmp_path, monkeypatch):
    root = tmp_path / "root"
    tiny.prepare(root, monkeypatch.setattr)
    return cli.Recipe.load(tiny.write_recipe(tmp_path / "recipe.toml", snapshot, tmp_path / "output", codebook="mul1")), root


def test_it_holds_the_full_input_bank_and_a_few_expert_groups_whatever_the_number_of_layers(prepared, monkeypatch):
    recipe, root = prepared
    banks, groups, forwards = [], [], []
    create, fit, stages = calibrate.ExpertBank.__init__, encode.fit_groups, calibrate.CausalPass.captures
    monkeypatch.setattr(calibrate.ExpertBank, "__init__", lambda self, batches, *, tokens, minimum, **options: (
        banks.append((tokens, minimum)), create(self, batches, tokens=tokens, minimum=minimum, **options))[1])
    monkeypatch.setattr(encode, "fit_groups", lambda bank, spec, math, units, *args, **options: (
        groups.append((len(units), options["workers"])), fit(bank, spec, math, units, *args, **options))[1])

    def captures(self, module, context, evidence):
        forwards.append((context.unit, [ids.numel() for ids in self.adapter.prompts]))
        return stages(self, module, context, evidence)
    monkeypatch.setattr(calibrate.CausalPass, "captures", captures)
    report = cli.probe(recipe, root, device="cpu", workers=1, budgets=tiny.BUDGETS)
    # The corpus as the run holds it: the calibration records alone.
    rows = [len(row["input_ids"]) for row in tiny.records(root, recipe, "calibration")[0]]
    minimum = recipe.contract().min_expert_rows
    assert [row for row in banks if row[1]] == [(sum(rows), minimum)]
    count = -(-tiny.EXPERTS // 16)
    assert groups == [(min(probe.EXPERT_ROUNDS, count), 1)]
    kinds = ["layer-00", "layer-03", "layer-04", "head", "layer-05"]
    assert forwards == [(unit, sorted(rows)[-2:]) for unit in kinds for _ in range(probe.ROUNDS)]
    assert [row["unit"] for row in report["kinds"]] == kinds and json.loads((root / "probe.json").read_text()) == report
    assert not (root / "probe").exists() and not recipe.output.exists()
    # The run takes the receipt of the same workers.
    monkeypatch.setattr(probe, "run", lambda *args, **options: pytest.fail("probed again"))
    assert cli.run(recipe, root, device="cpu", workers=1, layers=1, budgets=tiny.BUDGETS)["status"] == "pilot"


def test_a_working_set_that_cannot_fit_is_refused_before_anything_is_allocated(prepared, monkeypatch):
    recipe, root = prepared
    monkeypatch.setattr(probe, "run", lambda *args, **options: pytest.fail("probed"))
    with pytest.raises(MemoryError, match="GPU memory share cannot admit .*input_bank"):
        cli.probe(recipe, root, device="cpu", budgets=dict(tiny.BUDGETS, device_cap=1 << 10))


def test_the_probe_of_a_pilot_is_admitted_with_every_window_it_reads_through(prepared, monkeypatch):
    """It reads a layer of every kind, also of those past the pilot's last unit."""
    recipe, root = prepared
    windows, admitted = [], []
    create, admit = sourcing.Prefetcher.__init__, cli.profiles.admit

    def opened(self, *args, **options):
        create(self, *args, **options)
        windows.append(self.ram_bytes)
    monkeypatch.setattr(sourcing.Prefetcher, "__init__", opened)
    monkeypatch.setattr(cli.profiles, "admit", lambda *args, host_owners, **options: (
        admitted.append(host_owners["prefetch"]), admit(*args, host_owners=host_owners, **options))[1])
    monkeypatch.setattr(calibrate.CausalPass, "run", lambda self: None)
    cli.run(recipe, root, device="cpu", layers=1, budgets=tiny.BUDGETS)
    assert len(admitted) == 2 and admitted[0] < admitted[1] and max(windows) <= admitted[1]       # the pilot's, the probe's


def test_out_of_memory_names_the_step_and_leaves_no_receipt(prepared, monkeypatch):
    recipe, root = prepared

    def full(*args, **options):
        raise torch.OutOfMemoryError("CUDA out of memory")
    monkeypatch.setattr(encode, "fit_groups", full)
    with pytest.raises(MemoryError, match="layer-03, the input bank of .* rows and 1 workers' expert groups"):
        cli.probe(recipe, root, device="cpu", budgets=tiny.BUDGETS)
    assert not (root / "probe.json").exists() and not (root / "probe").exists()


def test_the_increment_is_held_to_the_bar_beside_a_much_larger_stream():
    g = torch.Generator().manual_seed(1)
    stream = 100 * torch.randn(1, 64, 128, generator=g)
    increment = torch.randn(1, 64, 128, generator=g)
    wrong = increment * 1.05
    record = lambda value: [dict(hidden=value)]
    compare = lambda ours, start=stream: probe._compare("layer-40", record(start), record(ours), record(start + increment),
                                                        False, 1e-4)
    assert probe.nmse(stream + wrong, stream + increment) < 1e-6           # the output alone hides it
    with pytest.raises(ValueError, match="layer-40 differs from the vendor forward: record 0 adds an increment at NMSE 2"):
        compare(stream + wrong)
    assert compare(stream + increment)["increment_nmse"] is None
    # BF16 streams: two sums that round differently are no error, though the increment is small beside the step.
    start = stream.to(torch.bfloat16)
    theirs, ours = (start + increment).to(torch.bfloat16), (start + increment * (1 + 2 ** -9)).to(torch.bfloat16)
    row = probe._compare("layer-40", record(start), record(ours), record(theirs), False, 1e-4)
    assert not row["equal"] and row["increment_nmse"] > 0


def test_allocated_memory_that_keeps_growing_or_a_full_card_is_refused(monkeypatch):
    gib = 1 << 30
    fake = SimpleNamespace(empty_cache=lambda: None, reset_peak_memory_stats=lambda device: None,
                           max_memory_allocated=lambda device: 5 * gib, max_memory_reserved=lambda device: int(96.9 * gib))
    monkeypatch.setattr(torch, "cuda", fake)
    monkeypatch.setattr(probe.profiles, "_caps", {0: 100 * gib})

    def step(allocated, reserved=None, **options):
        memory = probe._Memory(torch.device("cuda:0"))
        held, kept = iter(allocated), iter(reserved or allocated)
        fake.memory_allocated = lambda device: int(next(held) * gib)
        fake.memory_reserved = lambda device: int(next(kept) * gib)
        for _ in allocated:
            memory.sample()
        return memory.close("layer-03, its step", **options)
    row = step([4, 8, 8.1])
    assert row["allocated_by_round"][-1] == int(8.1 * gib) and not row["reserved_grew"]
    # The allocator's cache may grow: noted, not refused.
    row = step([4, 4, 4], [47, 47.2, 50.9])
    assert row["reserved_grew"] and row["reserved_by_round"][-1] == int(50.9 * gib)
    # Two workers: a sample beside another worker's group is no growth, a higher floor is.
    assert step([2, 6, 2, 9], per_round=2)["peak_allocated"] == 5 * gib
    with pytest.raises(MemoryError, match="still grows in round 2"):
        step([2, 6, 5, 9], per_round=2)
    with pytest.raises(MemoryError, match=r"layer-03, its step: allocated GPU memory still grows in round 3: \['4.00'"):
        step([4, 6, 8.1])
    fake.max_memory_reserved = lambda device: int(97.1 * gib)
    with pytest.raises(MemoryError, match="reserved GPU memory reached 97.10 of 100.00 GiB"):
        step([4, 4, 4])
    # Without a cap both are measured against the card.
    monkeypatch.setattr(probe.profiles, "_caps", {})
    fake.get_device_properties = lambda device: SimpleNamespace(total_memory=200 * gib)
    assert step([4, 6, 8.1])["reserved_grew"] is False


def test_probe_scorer_fails_closed_on_truncated_or_overlong_scorer():
    """Bank-backed scorers run once without cycling; context-backed scorers verify exact source_tokens on every pass."""
    tokens, source_tokens, cold = 25, 10, torch.tensor([0, 1])
    inputs = torch.arange(tokens * 4, dtype=torch.float32).reshape(tokens, 4)

    # 1. Bank-backed exact coverage succeeds in exactly one pass.
    calls = [0]

    def bank_exact(x, c):
        calls[0] += 1
        for chunk in x[:, :len(c)].split(8):
            yield chunk
    wrapped = probe._probe_scorer(bank_exact, tokens=tokens, source_tokens=source_tokens)
    out = torch.cat(list(wrapped(inputs, cold)))
    assert calls == [1] and torch.equal(out, inputs[:, :2])

    # 2. Bank-backed truncated scorer (including one emitting source_tokens < tokens) fails closed instead of cycling!
    for emitted in (0, 1, source_tokens, tokens - 1):
        def bank_short(x, c, n=emitted):
            if n:
                yield x[:n, :len(c)]
        with pytest.raises(ValueError, match="bank-backed cold_scores emitted"):
            list(probe._probe_scorer(bank_short, tokens=tokens, source_tokens=source_tokens)(inputs, cold))

    # 3. Bank-backed overlong or empty chunk fails closed.
    def bank_over(x, c):
        yield torch.zeros((tokens + 1, len(c)))
    with pytest.raises(ValueError, match="bank-backed cold_scores emitted invalid row count"):
        list(probe._probe_scorer(bank_over, tokens=tokens, source_tokens=source_tokens)(inputs, cold))

    def bank_empty(x, c):
        yield torch.zeros((0, len(c)))
    with pytest.raises(ValueError, match="bank-backed cold_scores emitted invalid row count"):
        list(probe._probe_scorer(bank_empty, tokens=tokens, source_tokens=source_tokens)(inputs, cold))

    # 4. Context-backed exact coverage cycles cleanly across full and partial passes.
    src = torch.arange(source_tokens * 2, dtype=torch.float32).reshape(source_tokens, 2)

    def ctx_exact(x, c):
        for chunk in src.split(4):
            yield chunk
    ctx_exact.context_backed = True
    cycled = torch.cat(list(probe._probe_scorer(ctx_exact, tokens=tokens, source_tokens=source_tokens)(inputs, cold)))
    expected = torch.cat([src, src, src[:5]], dim=0)
    assert torch.equal(cycled, expected)

    # 5. Context-backed truncated pass 1 fails closed instead of cycling a prefix!
    for emitted in (0, 1, source_tokens - 1):
        def ctx_short(x, c, n=emitted):
            if n:
                yield src[:n]
        ctx_short.context_backed = True
        with pytest.raises(ValueError, match="context-backed cold_scores emitted"):
            list(probe._probe_scorer(ctx_short, tokens=tokens, source_tokens=source_tokens)(inputs, cold))

    # 6. Context-backed scorer that truncates on pass 2 or on the final partial pass fails closed!
    for fail_on_pass, short_len in ((2, source_tokens - 2), (3, source_tokens - 1)):
        seen_pass = [0]

        def ctx_late_short(x, c, target_pass=fail_on_pass, n=short_len):
            seen_pass[0] += 1
            rows = n if seen_pass[0] == target_pass else source_tokens
            for chunk in src[:rows].split(4):
                yield chunk
        ctx_late_short.context_backed = True
        with pytest.raises(ValueError, match="context-backed cold_scores emitted"):
            list(probe._probe_scorer(ctx_late_short, tokens=tokens, source_tokens=source_tokens)(inputs, cold))

    # 7. Context-backed overlong pass or empty chunk fails closed.
    def ctx_over(x, c):
        yield torch.zeros((source_tokens + 1, len(c)))
    ctx_over.context_backed = True
    with pytest.raises(ValueError, match="context-backed cold_scores emitted"):
        list(probe._probe_scorer(ctx_over, tokens=tokens, source_tokens=source_tokens)(inputs, cold))

    def ctx_empty(x, c):
        yield torch.zeros((0, len(c)))
    ctx_empty.context_backed = True
    with pytest.raises(ValueError, match="empty chunk"):
        list(probe._probe_scorer(ctx_empty, tokens=tokens, source_tokens=source_tokens)(inputs, cold))


def test_probe_refuses_truncated_cold_scorer_end_to_end(prepared, monkeypatch):
    """End-to-end probe fails closed (and writes no receipt) if an adapter's cold_scores emits only a prefix."""
    from mcq.adapters import glm5_flash
    recipe, root = prepared
    real_cold_scores = glm5_flash.Adapter.cold_scores

    def truncated_bank(self, module, context):
        inner = real_cold_scores(self, module, context)

        def score(inputs, cold):
            yield next(iter(inner(inputs[:max(1, len(inputs) // 2)], cold)))
        return score

    monkeypatch.setattr(glm5_flash.Adapter, "cold_scores", truncated_bank)
    with pytest.raises(ValueError, match="bank-backed cold_scores emitted"):
        cli.probe(recipe, root, device="cpu", workers=1, budgets=tiny.BUDGETS)
    assert not (root / "probe.json").exists()

    def truncated_context(self, module, context):
        inner = real_cold_scores(self, module, context)

        def score(inputs, cold):
            yield next(iter(inner(inputs[:1], cold)))
        score.context_backed = True
        return score

    monkeypatch.setattr(glm5_flash.Adapter, "cold_scores", truncated_context)
    with pytest.raises(ValueError, match="context-backed cold_scores emitted"):
        cli.probe(recipe, root, device="cpu", workers=1, budgets=tiny.BUDGETS)
    assert not (root / "probe.json").exists()
