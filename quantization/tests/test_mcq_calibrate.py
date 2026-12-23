"""Calibration numerics moved into MCQ: exact parity with the GLM Flash MUL1 and Hy4-flash sources.

Those pipelines were deleted in #451 (pinned at f7d709ce88). Each parity test recomputes the legacy
result in this runtime with a small reference of the legacy math and compares exactly; no test
compares a float result against bytes recorded on another host.
"""
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import xxhash

import weakref
from torch.utils._python_dispatch import TorchDispatchMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcq import calibrate, profiles

CONTRACT = calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10")


def raw_bytes(tensor):
    flat = torch.empty(tensor.numel(), dtype=tensor.dtype)       # a fresh unit-stride buffer
    flat.copy_(tensor.reshape(-1))
    return flat.view(torch.uint8)


def same_bits(a, b):
    """Bit-exact: same dtype and shape, and identical bytes (signed zeros and NaN payloads count)."""
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(raw_bytes(a), raw_bytes(b))


def test_k128_contract_is_the_forks_bounded_accumulator_with_fp64_sum():
    # Exact on any host: the witness and the accumulator run the same FP32 products in this runtime,
    # and the identity rows are an exact integer add on the diagonal.
    inputs = torch.randn(300, 5, generator=torch.Generator().manual_seed(7))
    accumulator = CONTRACT.accumulator(5, "cpu")
    accumulator.add(inputs)
    expected = sum((x.T @ x).double() for x in inputs.split(128)).float()
    assert f"{type(accumulator).__module__}.{type(accumulator).__qualname__}" == (
        "gptqmodel.utils.exl3_hessian.BoundedHessianAccumulator")
    torch.testing.assert_close(accumulator.snapshot(), expected, rtol=0, atol=0)
    ours = calibrate.raw_hessian(accumulator, 724)
    # The legacy raw_hessian: the snapshot with the identity deficit added to the diagonal.
    legacy = expected.clone()
    legacy.diagonal().add_(724)
    assert ours["H"].dtype == torch.float32 and same_bits(ours["H"], legacy)
    assert {k: v for k, v in ours.items() if k != "H"} == dict(count=1024, finalized=False, identity_rows=724)
    assert calibrate.hessian_witness(ours)["count"] == 1024
    with pytest.raises(ValueError):
        calibrate.raw_hessian(CONTRACT.accumulator(5, "cpu"))


def test_contract_fields_are_pinned_and_in_the_identity():
    identity = CONTRACT.identity()
    assert identity["covariance"] == "fp32-products-k128-fp64-sum-fp32-storage-v1"
    assert identity["row_order"] == "natural-corpus-then-margin-top-deficit-v2"
    assert identity["hessian_blend"] == "normalized-sample-fraction-all-stages-v3"
    assert identity["expert_weighting"] == "native-gamma-sq-all-stages-v1"
    assert calibrate.RECOVERY_CONTRACT == "ungrouped-router-margin-top-deficit-normalized-blend-v3"
    assert identity["min_expert_rows"] is None and identity["min_expert_rows_factor"] == 2
    assert CONTRACT.expert_floor(2048) == 4096 and CONTRACT.expert_floor(4096) == 8192
    assert calibrate.min_expert_rows(CONTRACT, 128) == 256
    override = calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10", min_expert_rows=64)
    assert override.expert_floor(2048) == 64
    scaled = calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10", min_expert_rows_factor=3)
    assert scaled.expert_floor(128) == 384
    assert {"row_order", "sum_order", "hessian_blend", "expert_weighting", "host_class", "tf32",
            "matmul_precision", "min_expert_rows", "min_expert_rows_factor"} <= identity.keys()
    for bad in (dict(covariance="fast-2048"), dict(covariance=calibrate.K128, tf32=True),
                dict(covariance=calibrate.K128, sum_order="slot-order"),
                dict(covariance=calibrate.K128, row_order="natural-corpus-then-rank-major-candidates-v1"),
                dict(covariance=calibrate.K128, hessian_blend="raw-gamma-v1"),
                dict(covariance=calibrate.K128, hessian_blend="normalized-sample-fraction-v2"),
                dict(covariance=calibrate.K128, expert_weighting="down-proj-only-v1"),
                dict(covariance=calibrate.K128, min_expert_rows=0),
                dict(covariance=calibrate.K128, min_expert_rows=True),
                dict(covariance=calibrate.K128, min_expert_rows_factor=0),
                dict(covariance=calibrate.K128, min_expert_rows=64, min_expert_rows_factor=3)):
        with pytest.raises(ValueError):
            calibrate.NumericContract(host_class="gb10", **bad)
    CONTRACT.apply("cpu")
    assert not torch.backends.cuda.matmul.allow_tf32 and torch.get_float32_matmul_precision() == "highest"


def route_batches(tokens=700, experts=40, width=16, seed=3, top_k=8):
    g = torch.Generator().manual_seed(seed)
    config = SimpleNamespace(n_group=1, topk_group=1, norm_topk_prob=True, routed_scaling_factor=2.5)
    bias = torch.randn(experts, generator=g) * 0.05
    for count in (300, 250, 150):
        hidden = torch.randn(count, width, generator=g)
        # A skewed router: several experts are cold (including zero-natural) and need margin recovery.
        scores = torch.sigmoid(torch.randn(count, experts, generator=g) + torch.linspace(3, -6, experts))
        choice = scores + bias
        ids = choice.topk(top_k, dim=1, sorted=False).indices
        picked = scores.gather(1, ids)
        gamma = picked / picked.sum(dim=1, keepdim=True) * 2.5
        cutoff = calibrate.route_cutoff(choice, ids)
        yield hidden, scores, choice, ids, gamma, cutoff, config


def make_scorer(choice_full, chunk_size=128):
    def scorer(inputs, cold):
        for chunk in choice_full[:, cold].split(chunk_size):
            yield chunk
    return scorer


class ReferenceMarginBank:
    """Plain-loop reference for router-margin top-deficit recovery with ascending corpus-row tie-breaking."""

    def __init__(self, batches, choice_full, experts, minimum):
        hidden, ids, gamma, cutoff = (torch.cat(parts) for parts in zip(*batches))
        self.inputs, self.experts, self.minimum = hidden.float(), experts, minimum
        k = ids.shape[1]
        self.natural = {e: ([], []) for e in range(experts)}
        native_sets = [set() for _ in range(experts)]
        for row in range(len(ids)):
            for slot in range(k):
                e = int(ids[row, slot])
                self.natural[e][0].append(row)
                self.natural[e][1].append(gamma[row, slot].item())
                native_sets[e].add(row)
        self.recovery = {e: ([], []) for e in range(experts)}
        for e in range(experts):
            deficit = max(0, minimum - len(self.natural[e][0]))
            if not deficit:
                continue
            pool = []
            for row in range(len(ids)):
                if row in native_sets[e]:
                    continue
                val = float(choice_full[row, e] - cutoff[row])
                if np.isfinite(val):
                    pool.append((val, row))
            pool.sort(key=lambda item: (-item[0], item[1]))
            for margin, row in pool[:deficit]:
                self.recovery[e][0].append(row)
                self.recovery[e][1].append(margin)

    def fields(self, expert):
        (rows, scales), (rec_rows, rec_margins) = self.natural[expert], self.recovery[expert]
        return (np.array(rows, dtype=np.int64), np.array(scales, dtype=np.float32),
                np.array(rec_rows, dtype=np.int64), np.array(rec_margins, dtype=np.float32))

    def selection(self, expert):
        rows, scales, rec_rows, _ = self.fields(expert)
        count = len(rows) + len(rec_rows)
        return (torch.from_numpy(rows), torch.from_numpy(scales), torch.from_numpy(rec_rows),
                max(0, self.minimum - count))

    def receipts(self):
        for expert in range(self.experts):
            fields = self.fields(expert)
            digest = xxhash.xxh3_128()
            for value in fields:
                digest.update(len(value).to_bytes(8, "little"))
                digest.update(memoryview(value).cast("B"))
            count = len(fields[0]) + len(fields[2])
            yield dict(expert=expert, natural_rows=len(fields[0]), augmented_rows=len(fields[2]),
                       identity_rows=max(0, self.minimum - count), effective_rows=max(count, self.minimum),
                       recovery_margin_min=float(fields[3][-1]) if len(fields[3]) else None,
                       recovery_margin_max=float(fields[3][0]) if len(fields[3]) else None,
                       selection_xxh3_128=digest.hexdigest(), selection_policy=calibrate.SELECTION_POLICY,
                       recovery_contract=calibrate.RECOVERY_CONTRACT, identity_contract=calibrate.IDENTITY_CONTRACT)

    def combine(self, scale):
        """Ascending experts; each natural row adds its weighted output once per expert."""
        result = torch.zeros_like(self.inputs)
        for expert in range(self.experts):
            rows, scales, *_ = self.fields(expert)
            rows = torch.from_numpy(rows)
            result[rows] += self.inputs[rows] * scale(expert) * torch.from_numpy(scales)[:, None]
        return result


def test_expert_bank_matches_margin_reference_row_for_row():
    raw = list(route_batches())
    batches = [(h, i, g, cut) for h, _, _, i, g, cut, _ in raw]
    choice_full = torch.cat([c for _, _, c, _, _, _, _ in raw])
    # Default minimum is 2 * width = 32 (all experts reach 32 without identity rows since 700 >= 32).
    ours = calibrate.ExpertBank(iter(batches), tokens=700, width=16, experts=40, top_k=8, device="cpu",
                                scorer=make_scorer(choice_full, chunk_size=113))
    assert ours.minimum == 32
    ref = ReferenceMarginBank(batches, choice_full, experts=40, minimum=32)
    receipts = list(ours.receipts())
    assert receipts == list(ref.receipts())
    assert any(row["natural_rows"] >= 32 and row["augmented_rows"] == 0 for row in receipts)
    assert any(row["augmented_rows"] > 0 and row["identity_rows"] == 0 for row in receipts)
    assert all(row["identity_rows"] == 0 for row in receipts)
    for expert in range(40):
        a, b = ours.selection(expert), ref.selection(expert)
        assert same_bits(a[0], b[0]) and same_bits(a[1], b[1]) and same_bits(a[2], b[2]) and a[3] == b[3]
    buffer = torch.empty(64, 16)
    combined = ours.combine(lambda expert, rows: (chunk * (expert + 1) for chunk in ours.chunks(rows, buffer)))
    assert same_bits(combined, ref.combine(lambda expert: expert + 1))
    # Tiny-corpus last-resort identity guard when explicit minimum > tokens:
    oversized = calibrate.ExpertBank(iter(batches), tokens=700, width=16, experts=40, top_k=8, device="cpu",
                                     minimum=750, scorer=make_scorer(choice_full, chunk_size=97))
    over_ref = ReferenceMarginBank(batches, choice_full, experts=40, minimum=750)
    assert list(oversized.receipts()) == list(over_ref.receipts())
    assert all(row["identity_rows"] == 50 and row["effective_rows"] == 750 for row in oversized.receipts())


def test_routed_inputs_are_the_banks_rows_and_come_back_as_they_were(tmp_path):
    from mcq import journal
    records = [dict(attention=torch.randn(1, n, 16).bfloat16(), normalized=torch.randn(1, n, 16).bfloat16())
               for n in (300, 400)]
    store = calibrate.RoutedInputs(journal.RecordStore(tmp_path / "attention", durable=False), tokens=700, width=16,
                                   top_k=8, input_dtype=torch.bfloat16, device="cpu")
    for record in records:
        store.append(record)
    store.complete()
    for keys in ((), ("attention", "normalized"), ("normalized",), ("attention",)):
        got = list(store.records(*keys, device="cpu"))
        assert [index for index, _ in got] == [0, 1]
        for (_, values), record in zip(got, records):
            assert values.keys() == set(keys or record) and all(same_bits(values[key], record[key]) for key in values)
    raw = list(route_batches())
    choice_full = torch.cat([c for _, _, c, _, _, _, _ in raw])
    routes = [(i, g, cut) for _, _, _, i, g, cut, _ in raw]
    lengths = [len(batch[0]) for batch in routes]
    assert sum(lengths) == 700
    rows = store.rows.split(lengths)
    bank = calibrate.ExpertBank(((h, *batch) for h, batch in zip(rows, routes)), tokens=700, width=16, experts=40,
                                top_k=8, device="cpu", input_dtype=torch.bfloat16, inputs=store.rows,
                                scorer=make_scorer(choice_full))
    assert bank.inputs is store.rows and same_bits(bank.inputs, torch.cat([r["normalized"][0] for r in records]))
    with pytest.raises(ValueError, match="already in place"):
        calibrate.ExpertBank(((h.clone(), *batch) for h, batch in zip(rows, routes)), tokens=700, width=16, experts=40,
                             top_k=8, device="cpu", input_dtype=torch.bfloat16, inputs=store.rows,
                             scorer=make_scorer(choice_full))


def test_reducer_requires_ascending_experts_and_a_complete_inventory():
    raw = list(route_batches())
    choice_full = torch.cat([c for _, _, c, _, _, _, _ in raw])
    batches = [(h, i, g, cut) for h, _, _, i, g, cut, _ in raw]
    bank = calibrate.ExpertBank(iter(batches), tokens=700, width=16, experts=40, top_k=8, device="cpu",
                                scorer=make_scorer(choice_full))
    reducer = bank.reducer()
    with pytest.raises(ValueError, match="ascending"):
        reducer.add(1, ())
    with pytest.raises(ValueError, match="incomplete"):
        reducer.finish()
    with pytest.raises(ValueError):
        calibrate.ExpertBank(iter(batches[:2]), tokens=700, width=16, experts=40, top_k=8, device="cpu",
                             scorer=make_scorer(choice_full))


def test_expert_bank_refuses_an_invalid_batch_anywhere_in_the_layer():
    # The value checks reduce over every batch and are read once: a bad batch that is not the last still fails.
    raw = list(route_batches())
    choice_full = torch.cat([c for _, _, c, _, _, _, _ in raw])
    batches = [(h, i, g, cut) for h, _, _, i, g, cut, _ in raw]
    for index, field, value in ((0, 1, 40), (1, 2, float("nan")), (0, 2, -1.0), (1, 0, float("inf")),
                                (0, 3, float("nan"))):
        broken = [list(batch) for batch in batches]
        tensor = broken[index][field].clone()
        tensor.view(-1)[3] = value
        broken[index][field] = tensor
        with pytest.raises(ValueError, match="invalid expert input"):
            calibrate.ExpertBank(iter(map(tuple, broken)), tokens=700, width=16, experts=40, top_k=8, device="cpu",
                                 scorer=make_scorer(choice_full))
    duplicate = [list(batch) for batch in batches]
    ids = duplicate[0][1].clone()
    ids[5, 1] = ids[5, 0]
    duplicate[0][1] = ids
    with pytest.raises(ValueError, match="invalid expert input"):
        calibrate.ExpertBank(iter(map(tuple, duplicate)), tokens=700, width=16, experts=40, top_k=8, device="cpu",
                             scorer=make_scorer(choice_full))
    # Missing scorer fails closed when cold experts exist.
    with pytest.raises(ValueError, match="router scorer"):
        calibrate.ExpertBank(iter(batches), tokens=700, width=16, experts=40, top_k=8, device="cpu", minimum=64)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_hessian_feed_adds_every_record_in_order_on_its_own_thread(device):
    """A feed's accumulators hold the same bytes as direct adds of the same rows in the same order."""
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    g = torch.Generator().manual_seed(11)
    records = [dict(x=torch.randn(rows, 64, generator=g).to(device), o=torch.randn(rows, 128, generator=g).to(device))
               for rows in (300, 1, 129, 64, 257)]
    direct = dict(x=CONTRACT.accumulator(64, device), o=CONTRACT.accumulator(128, device))
    for record in records:
        for name, accumulator in direct.items():
            accumulator.add(record[name])
    fed = dict(x=CONTRACT.accumulator(64, device), o=CONTRACT.accumulator(128, device))
    threads = set()
    for accumulator in fed.values():
        add = accumulator.add
        accumulator.add = lambda rows, add=add: (threads.add(threading.current_thread().name), add(rows))[1]
    with calibrate.HessianFeed(fed, device, depth=2) as feed:
        for record in records:
            feed.add(record)
    assert threads == {"mcq-hessian-feed"}
    for name in direct:
        assert fed[name].count == direct[name].count == sum(len(record[name]) for record in records)
        assert same_bits(fed[name].snapshot().cpu(), direct[name].snapshot().cpu())


def test_hessian_feed_raises_its_first_error_and_never_masks_the_callers():
    class Failing:
        def __init__(self):
            self.calls = 0

        def add(self, rows):
            self.calls += 1
            if self.calls == 2:
                raise ValueError("nonfinite FP32 covariance product")
    failing = Failing()
    with pytest.raises(ValueError, match="nonfinite"):
        with calibrate.HessianFeed(dict(x=failing), "cpu") as feed:
            for value in range(6):
                feed.add(dict(x=value))
    assert failing.calls == 2                  # later records are dropped, not added
    with pytest.raises(KeyError, match="caller"):
        with calibrate.HessianFeed(dict(x=Failing()), "cpu") as feed:
            feed.add(dict(x=0))
            feed.add(dict(x=1))
            raise KeyError("caller")


def bounded(body, seconds=60):
    """Run ``body`` on a thread of its own and fail instead of hanging; returns what it raised."""
    raised = []

    def call():
        try:
            body()
        except BaseException as error:  # noqa: BLE001 - returned to the test
            raised.append(error)
    thread = threading.Thread(target=call, daemon=True)
    thread.start()
    thread.join(seconds)
    assert not thread.is_alive(), "the caller hangs"
    return raised[0] if raised else None


def feeds():
    return [thread for thread in threading.enumerate() if thread.name == "mcq-hessian-feed"]


@pytest.mark.parametrize("where", ["setup", "add"])
def test_a_dead_hessian_feed_never_blocks_its_caller(monkeypatch, where):
    """More records than the queue holds, offered without looking at the feed's error: the thread keeps
    taking them, the exit raises the error, and the thread is gone."""
    class Failing:
        def add(self, rows):
            raise MemoryError("the feed failed")
    if where == "setup":
        def refuse(self, created):
            raise MemoryError("the feed failed")
        monkeypatch.setattr(calibrate.HessianFeed, "_feed", refuse)

    def body():
        with calibrate.HessianFeed(dict(x=Failing()), "cpu", depth=2) as feed:
            for value in range(20):
                feed._queue.put((dict(x=value), None))
    error = bounded(body)
    assert isinstance(error, MemoryError) and not feeds()


def test_a_failed_caller_drops_the_queued_records_and_joins_the_feed():
    started, release, added = threading.Event(), threading.Event(), []

    class Slow:
        def add(self, rows):
            added.append(rows)
            started.set()
            release.wait(60)

    def body():
        with calibrate.HessianFeed(dict(x=Slow()), "cpu", depth=4) as feed:
            for value in range(4):
                feed.add(dict(x=value))
            started.wait(60)
            threading.Timer(0.2, release.set).start()     # while the exit is already joining
            raise KeyError("caller")
    error = bounded(body)
    assert isinstance(error, KeyError) and added == [0] and not feeds()


def test_hessian_feed_runs_on_its_own_stream_and_hands_the_sums_back():
    """Rows that are still being computed on the caller's stream when they are added, and freed at once."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    device, streams, kept = "cuda:0", [], []
    caller = torch.cuda.Stream(device)
    fed, direct = CONTRACT.accumulator(64, device), CONTRACT.accumulator(64, device)
    add = fed.add
    fed.add = lambda rows: (streams.append(torch.cuda.current_stream(device)), add(rows))[1]
    torch.cuda.synchronize()
    with torch.inference_mode(), torch.cuda.stream(caller):
        rows, load = torch.randn(256, 64, device=device), torch.randn(4096, 4096, device=device)
        with calibrate.HessianFeed(dict(x=fed), device) as feed:
            for _ in range(12):
                for _ in range(4):
                    load = load @ load / 64
                rows = rows * 1.01
                kept.append(rows)
                feed.add(dict(x=rows.clone()))
        ours = fed.snapshot()
        for value in kept:
            direct.add(value)
        assert same_bits(ours.cpu(), direct.snapshot().cpu())
    assert len(set(streams)) == 1 and streams[0] not in (caller, torch.cuda.default_stream(device))


class _PeakStorageMode(TorchDispatchMode):
    """Exact live-storage byte tracker on CPU/CUDA via Tensor weakrefs (handles views & shared storages)."""

    def __init__(self, ignore=()):
        self.ignore = {t.untyped_storage().data_ptr() for t in ignore if isinstance(t, torch.Tensor)}
        self.live = {}
        self.current = 0
        self.peak = 0

    def _track(self, tensor):
        if isinstance(tensor, torch.Tensor) and tensor.numel() > 0:
            storage = tensor.untyped_storage()
            ptr, nbytes = storage.data_ptr(), storage.nbytes()
            if ptr == 0 or ptr in self.ignore:
                return
            entry = self.live.get(ptr)
            if entry is None:
                entry = [nbytes, 0]
                self.live[ptr] = entry
                self.current += nbytes
                if self.current > self.peak:
                    self.peak = self.current
            entry[1] += 1

            def _release(p=ptr):
                item = self.live.get(p)
                if item is not None:
                    item[1] -= 1
                    if item[1] <= 0:
                        self.current -= item[0]
                        del self.live[p]
            weakref.finalize(tensor, _release)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))

        def walk(value):
            if isinstance(value, torch.Tensor):
                self._track(value)
            elif isinstance(value, (tuple, list)):
                for item in value:
                    walk(item)
            elif isinstance(value, dict):
                for item in value.values():
                    walk(item)
        walk(result)
        return result


def test_bank_bytes_cover_inputs_cutoff_and_native_routes():
    # With minimum=0 (source-only pass), no cutoff or recovery memory is charged.
    source_only = calibrate.ExpertBank.device_bytes(
        tokens=10, width=64, top_k=8, input_dtype=torch.bfloat16, experts=64, minimum=0)
    assert source_only == 10 * (64 * 2 + 8 * 36)
    # On normal large panels, including worst-case recovery stays >35% below the old upfront [T, top_k] near peak.
    for tokens, width, experts, dtype in (
        (1_898_800, 2048, 256, torch.bfloat16),
        (1_842_467, 4096, 256, torch.bfloat16),
        (1_949_098, 4096, 256, torch.float32),
        (1_842_467, 1024, 128, torch.bfloat16),
    ):
        inputs = tokens * width * dtype.itemsize
        old_route_peak = tokens * 2 * 8 * 36
        single = calibrate.ExpertBank.device_bytes(
            tokens=tokens, width=width, top_k=8, input_dtype=dtype, experts=experts)
        multi = calibrate.ExpertBank.device_bytes(
            tokens=tokens, width=width, top_k=8, input_dtype=dtype, experts=experts, tranches=5)
        assert single > inputs + tokens * (4 + 8 * 36)
        assert multi > single
        assert (single - inputs) < 0.65 * old_route_peak
        assert (multi - inputs) < 0.70 * old_route_peak
    # Monotonic in experts and fails closed on invalid arguments.
    small_e = calibrate.ExpertBank.device_bytes(tokens=4096, width=64, top_k=4, input_dtype=torch.bfloat16, experts=16)
    large_e = calibrate.ExpertBank.device_bytes(tokens=4096, width=64, top_k=4, input_dtype=torch.bfloat16, experts=128)
    assert large_e > small_e
    for bad in (dict(tokens=10, width=64, top_k=8, input_dtype=torch.bfloat16, experts=4),
                dict(tokens=10, width=64, top_k=8, input_dtype=torch.bfloat16, experts=16, minimum=-1),
                dict(tokens=10, width=64, top_k=8, input_dtype=torch.bfloat16, experts=16, tranches=0),
                dict(tokens=10, width=64, top_k=8, input_dtype=torch.bfloat16, experts=16, tranches={"A": 4, "B": 4})):
        with pytest.raises(ValueError):
            calibrate.ExpertBank.device_bytes(**bad)


def test_expert_bank_device_bytes_bounds_actual_recovery_peak():
    """ExpertBank.device_bytes strictly bounds actual peak tensor storage on worst-case cold and multi-tranche panels."""
    cases = [
        # Single-tranche worst-case: almost all experts cold with full deficit.
        dict(tokens=512, width=64, experts=64, top_k=4, minimum=256, chunk_rows=128, dtype=torch.bfloat16, tranches=None),
        dict(tokens=1024, width=64, experts=128, top_k=4, minimum=512, chunk_rows=256, dtype=torch.bfloat16, tranches=None),
        dict(tokens=512, width=64, experts=128, top_k=4, minimum=512, chunk_rows=512, dtype=torch.float32, tranches=None),
        # Multi-tranche worst-case (5 contiguous tranches, all non-routed experts cold in every tranche).
        dict(tokens=1024, width=64, experts=128, top_k=4, minimum=512, chunk_rows=256, dtype=torch.bfloat16,
             tranches={"A": 200, "B": 200, "C": 200, "D": 200, "E": 224}),
        dict(tokens=2048, width=64, experts=96, top_k=8, minimum=256, chunk_rows=256, dtype=torch.bfloat16,
             tranches={"A": 400, "B": 400, "C": 400, "D": 400, "E": 448}),
        # Tiny corpus where tokens <= minimum (every cold expert retains all tokens).
        dict(tokens=64, width=32, experts=32, top_k=4, minimum=64, chunk_rows=64, dtype=torch.bfloat16,
             tranches={"A": 16, "B": 16, "C": 16, "D": 16}),
    ]
    g = torch.Generator().manual_seed(1152)
    for case in cases:
        tokens, width, experts = case["tokens"], case["width"], case["experts"]
        top_k, minimum, chunk_rows, dtype, tranches = (
            case["top_k"], case["minimum"], case["chunk_rows"], case["dtype"], case["tranches"])
        hidden = torch.randn(tokens, width, generator=g, dtype=dtype)
        # Route every token only to 0..top_k-1 so all remaining experts have full deficit = minimum.
        ids = torch.arange(top_k, dtype=torch.int32).unsqueeze(0).expand(tokens, top_k).contiguous()
        gamma = torch.full((tokens, top_k), 1.0 / top_k, dtype=torch.float32)
        cutoff = torch.zeros(tokens, dtype=torch.float32)
        gate = torch.randn(experts, width, generator=g)

        def scorer(inputs, cold, gate=gate, chunk_rows=chunk_rows):
            weight = gate[cold].float()
            for chunk in inputs.split(chunk_rows):
                yield torch.nn.functional.linear(chunk.float(), weight)

        tracker = _PeakStorageMode()
        with tracker:
            calibrate.ExpertBank([(hidden, ids, gamma, cutoff)], tokens=tokens, width=width, experts=experts,
                                 top_k=top_k, device="cpu", input_dtype=dtype, minimum=minimum,
                                 scorer=scorer, tranches=tranches)
        budget = calibrate.ExpertBank.device_bytes(
            tokens=tokens, width=width, top_k=top_k, input_dtype=dtype, experts=experts,
            minimum=minimum, tranches=tranches, chunk_rows=chunk_rows)
        assert budget >= tracker.peak, (case, budget, tracker.peak)


def _full_fp64_combine_reference(h_nat, n, h_rec, m, *, width, weighted=False, w_nat=0.0, identity_rows=0):
    """Unoptimized full-[W, W] FP64 reference for bit-exact validation of tiled combine_expert_hessians."""
    if m == 0:
        combined = h_nat.clone() if n else torch.zeros((width, width), dtype=torch.float32)
    elif n == 0 or (weighted and w_nat == 0.0):
        combined = h_rec.clone()
    elif not weighted:
        combined = (h_nat.double() + h_rec.double()).float()
    else:
        scale = float(w_nat) / n
        blended = h_nat.double() + scale * h_rec.double()
        diag_mean = float(blended.diagonal().mean().item()) / (n + m)
        if diag_mean < 1e-20 and float(h_rec.double().diagonal().mean().item()) / m >= 1e-20:
            inv_scale = float(n) / float(w_nat)
            unit_nat = inv_scale * h_nat.double() if np.isfinite(inv_scale) else torch.full_like(blended, float("inf"))
            blended = unit_nat + h_rec.double() if bool(torch.isfinite(unit_nat).all()) else h_rec.double()
        combined = blended.float()
    if identity_rows:
        combined.diagonal().add_(identity_rows)
    return combined


def test_combine_expert_hessians_tiled_blend_is_bit_identical_to_full_fp64():
    """Bounded tiled FP64 blend matches a full-FP64 reference bit-for-bit across widths and edge cases, with exact scratch bound."""
    assert calibrate.hessian_blend_scratch_bytes(4096) == 8 << 20
    g = torch.Generator().manual_seed(2026)
    # Include width=1, widths < tile_rows (37), exact multiple (128), and non-multiples (131, 300).
    for width in (1, 37, calibrate.HESSIAN_BLEND_TILE_ROWS, calibrate.HESSIAN_BLEND_TILE_ROWS + 3, 300):
        a_nat = torch.randn(40, width, generator=g)
        a_rec = torch.randn(50, width, generator=g)
        h_nat = (a_nat.T @ a_nat).float()
        h_rec = (a_rec.T @ a_rec).float()
        h_tiny = h_nat * 1e-24  # diag_mean ~ 1e-22 -> triggers < 1e-20 rescue
        cases = [
            # (h_nat, n, h_rec, m, weighted, w_nat, identity_rows)
            (h_nat, 40, h_rec, 50, False, 0.0, 0),
            (h_nat, 40, h_rec, 50, False, 0.0, 7),
            (h_nat, 40, h_rec, 50, True, 0.73, 0),
            (h_nat, 40, h_rec, 50, True, 0.73, 11),
            (None, 0, h_rec, 50, True, 0.0, 0),
            (None, 0, h_rec, 50, True, 0.0, 5),
            (h_nat, 40, None, 0, True, 0.73, 3),
            (None, 0, None, 0, True, 0.0, 19),
            (torch.zeros_like(h_nat), 40, h_rec, 50, True, 0.0, 0),
            (torch.zeros_like(h_nat), 40, h_rec, 50, True, 0.0, 4),
            # Underflow rescue -> unit-weight normalized blend (n / w_nat) * H_nat + H_rec
            (h_tiny, 40, h_rec, 50, True, 40 * 1e-24, 0),
            (h_tiny, 40, h_rec, 50, True, 40 * 1e-24, 9),
            # Underflow rescue where inv_scale * h_nat overflows FP64 -> fallback to h_rec
            (h_tiny * 1e12, 40, h_rec, 50, True, 1e-305, 0),
            # Underflow rescue with subnormal w_nat (inv_scale == inf) -> fallback to h_rec
            (h_tiny, 40, h_rec, 50, True, 1e-320, 2),
        ]
        if width >= 2:
            h_tiny_nan = h_tiny.clone()
            h_tiny_nan[0, 1] = float("nan")
            h_tiny_ninf = h_tiny.clone()
            h_tiny_ninf[0, 1] = -float("inf")
            cases.extend([
                (h_tiny_nan, 40, h_rec, 50, True, 40 * 1e-24, 0),
                (h_tiny_ninf, 40, h_rec, 50, True, 40 * 1e-24, 0),
            ])
        budget = calibrate.hessian_blend_scratch_bytes(width)
        for nat_src, n, rec_src, m, weighted, w_nat, ident in cases:
            expected = _full_fp64_combine_reference(
                nat_src, n, rec_src, m, width=width, weighted=weighted, w_nat=w_nat, identity_rows=ident)
            # Out-of-place must match bit-for-bit, never mutate caller inputs, and bound scratch strictly.
            nat_copy = None if nat_src is None else nat_src.clone()
            rec_copy = None if rec_src is None else rec_src.clone()
            oop_tracker = _PeakStorageMode(ignore=tuple(t for t in (nat_copy, rec_copy) if t is not None))
            with oop_tracker:
                out = calibrate.combine_expert_hessians(
                    nat_copy, n, rec_copy, m, width=width, device="cpu",
                    weighted=weighted, w_nat=w_nat, identity_rows=ident, in_place=False)
            assert same_bits(out["H"], expected)
            assert out["count"] == n + m + ident and out["identity_rows"] == ident and out["finalized"] is False
            assert oop_tracker.peak <= out["H"].nbytes + budget, (width, n, m, weighted, w_nat, oop_tracker.peak, budget)
            if nat_src is not None:
                assert same_bits(nat_copy, nat_src)
            if rec_src is not None:
                assert same_bits(rec_copy, rec_src)
            # In-place must match bit-for-bit, reuse h_nat on blend paths, and strictly obey hessian_blend_scratch_bytes.
            nat_ip = None if nat_src is None else nat_src.clone()
            rec_ip = None if rec_src is None else rec_src.clone()
            ip_tracker = _PeakStorageMode(ignore=tuple(t for t in (nat_ip, rec_ip) if t is not None))
            with ip_tracker:
                out_ip = calibrate.combine_expert_hessians(
                    nat_ip, n, rec_ip, m, width=width, device="cpu",
                    weighted=weighted, w_nat=w_nat, identity_rows=ident, in_place=True)
            assert same_bits(out_ip["H"], expected)
            if n > 0 or m > 0:
                assert ip_tracker.peak <= budget, (width, n, m, weighted, w_nat, ip_tracker.peak, budget)
            else:
                assert ip_tracker.peak <= out_ip["H"].nbytes + budget
            if n > 0 and m > 0 and (not weighted or (w_nat > 0.0 and w_nat >= 1e-300 and torch.isfinite(nat_src).all())):
                assert out_ip["H"].data_ptr() == nat_ip.data_ptr()

    # Nonfinite values (including diagonal overflow from identity_rows) fail closed.
    bad = torch.zeros((32, 32), dtype=torch.float32)
    bad[5, 7] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        calibrate.combine_expert_hessians(bad, 10, torch.eye(32), 10, width=32, device="cpu", weighted=False)
    huge_diag = torch.zeros((32, 32), dtype=torch.float32)
    huge_diag[3, 3] = float("inf")
    with pytest.raises(ValueError, match="nonfinite"):
        calibrate.combine_expert_hessians(huge_diag, 10, None, 0, width=32, device="cpu", identity_rows=5)

    # Strict bounded scratch check on W=300 (zero slack above hessian_blend_scratch_bytes, well below full [W, W] FP64).
    width = 300
    nat = torch.randn(width, width, generator=g).float()
    rec = torch.randn(width, width, generator=g).float()
    tracker = _PeakStorageMode(ignore=(nat, rec))
    with tracker:
        calibrate.combine_expert_hessians(nat, 40, rec, 50, width=width, device="cpu",
                                          weighted=True, w_nat=0.5, identity_rows=7, in_place=True)
    full_fp64 = width * width * 8
    assert tracker.peak <= calibrate.hessian_blend_scratch_bytes(width) < full_fp64


def test_tranched_margin_recovery_skips_clone_on_partial_slice_exceeding_k_max():
    """Partial first tranche slices with len(part) > k_max feed torch.topk directly without cloning."""
    class _CloneAndPeakMode(_PeakStorageMode):
        def __init__(self, ignore=()):
            super().__init__(ignore=ignore)
            self.int64_clones = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.clone.default and args and isinstance(args[0], torch.Tensor):
                if args[0].dtype == torch.int64:
                    self.int64_clones.append(tuple(args[0].shape))
            return super().__torch_dispatch__(func, types, args, kwargs)

    g = torch.Generator().manual_seed(4243)
    width, experts, top_k, minimum = 16, 24, 4, 32

    # 1. All partial tranche slices exceed k_max (80, 120, 96 > 32) inside one 296-row chunk -> zero int64 clones.
    tranches_large = dict(A=80, B=120, C=96)
    tokens = sum(tranches_large.values())
    hidden = torch.randn(tokens, width, generator=g)
    choice = torch.randn(tokens, experts, generator=g) + torch.linspace(3, -5, experts)
    ids = choice.topk(top_k, dim=1, sorted=False).indices
    gamma = torch.full((tokens, top_k), 1.0 / top_k, dtype=torch.float32)
    cutoff = calibrate.route_cutoff(choice, ids)
    batches = [(hidden, ids, gamma, cutoff)]
    ref = ReferenceMarginBank(batches, choice, experts=experts, minimum=minimum)

    tracker = _CloneAndPeakMode(ignore=(hidden, ids, gamma, cutoff, choice))
    with tracker:
        bank_large = calibrate.ExpertBank(
            batches, tokens=tokens, width=width, experts=experts, top_k=top_k, device="cpu",
            minimum=minimum, tranches=tranches_large, scorer=make_scorer(choice, chunk_size=tokens))
    assert tracker.int64_clones == []
    assert list(bank_large.receipts()) == list(ref.receipts())
    # Chunk-aligned scoring must match single-spanning-chunk scoring bit-for-bit per tranche.
    def aligned_scorer(inputs, cold):
        offset = 0
        for length in tranches_large.values():
            yield choice[offset:offset + length, cold]
            offset += length
    bank_aligned = calibrate.ExpertBank(
        batches, tokens=tokens, width=width, experts=experts, top_k=top_k, device="cpu",
        minimum=minimum, tranches=tranches_large, scorer=aligned_scorer)
    for name in tranches_large:
        c1, r1 = bank_large.tranches[name]
        c2, r2 = bank_aligned.tranches[name]
        assert c1 == c2 and r1.bounds == r2.bounds
        assert same_bits(r1.rows, r2.rows) and same_bits(r1.margins, r2.margins)

    # 2. Mixed chunk with a small partial slice (20 <= k_max=20) and large partial slices (100, 80 > k_max=32):
    # only the small partial slice is cloned (to avoid pinning packed), while the large slices go straight to topk.
    tranches_mixed = dict(S=20, M=100, L=80)
    tokens_m = sum(tranches_mixed.values())
    hidden_m = torch.randn(tokens_m, width, generator=g)
    choice_m = torch.randn(tokens_m, experts, generator=g) + torch.linspace(3, -5, experts)
    ids_m = choice_m.topk(top_k, dim=1, sorted=False).indices
    gamma_m = torch.full((tokens_m, top_k), 1.0 / top_k, dtype=torch.float32)
    cutoff_m = calibrate.route_cutoff(choice_m, ids_m)
    batches_m = [(hidden_m, ids_m, gamma_m, cutoff_m)]
    ref_m = ReferenceMarginBank(batches_m, choice_m, experts=experts, minimum=minimum)

    tracker_m = _CloneAndPeakMode(ignore=(hidden_m, ids_m, gamma_m, cutoff_m, choice_m))
    with tracker_m:
        bank_mixed = calibrate.ExpertBank(
            batches_m, tokens=tokens_m, width=width, experts=experts, top_k=top_k, device="cpu",
            minimum=minimum, tranches=tranches_mixed, scorer=make_scorer(choice_m, chunk_size=tokens_m))
    assert list(bank_mixed.receipts()) == list(ref_m.receipts())
    assert len(tracker_m.int64_clones) == 1 and tracker_m.int64_clones[0][0] == 20
    budget = calibrate.ExpertBank.device_bytes(
        tokens=tokens_m, width=width, top_k=top_k, input_dtype=torch.float32, experts=experts,
        minimum=minimum, tranches=tranches_mixed, chunk_rows=tokens_m)
    assert tracker_m.peak <= budget


def test_warm_layer_skips_cold_scorer_and_keeps_pure_natural_hessians(monkeypatch):
    """When every expert meets 2*D natural rows, scorer and blend are never invoked and both stages are exact g^2-weighted natural."""
    from mcq import encode
    tokens, width, experts, top_k = 200, 16, 4, 2
    g = torch.Generator().manual_seed(42)
    hidden = torch.randn(tokens, width, generator=g)
    # Deterministic balanced routing: every expert receives 100 >= 2*16 = 32 natural rows.
    ids = torch.tensor([[t % experts, (t + 1) % experts] for t in range(tokens)], dtype=torch.int32)
    # Non-uniform routing weights so g^2 weighting on stage 0 is distinctly observable.
    gamma = torch.rand(tokens, top_k, generator=g, dtype=torch.float32) * 2.0 + 0.05
    cutoff = torch.zeros(tokens, dtype=torch.float32)

    def forbidden(*args, **kwargs):
        raise AssertionError("warm layer must do zero cold-expert work")

    bank = calibrate.ExpertBank([(hidden, ids, gamma, cutoff)], tokens=tokens, width=width, experts=experts,
                                top_k=top_k, device="cpu", scorer=forbidden)
    assert bank.minimum == 2 * width == 32
    assert all(r["augmented_rows"] == 0 and r["identity_rows"] == 0 and r["recovery_margin_min"] is None
               for r in bank.receipts())
    spec = calibrate.ExpertSpec(count=experts, top_k=top_k, width=width, group_size=experts,
                                stages=(("up",), ("down",)), chunk_rows=128)
    w_up = torch.randn(width, width, generator=g)
    w_down = torch.randn(width, width, generator=g)
    weights = {e: dict(up=w_up, down=w_down) for e in range(experts)}

    class LinearMath:
        intermediate = width
        def name(self, e, p): return f"e{e}.{p}"
        def capture(self, stage, chunk, w, gam, ws):
            return (chunk if stage == 0 else torch.relu(chunk @ w["up"].T)) * gam[:, None]

    # Warm bypass must never call combine_expert_hessians on either stage 0 or stage 1.
    monkeypatch.setattr(calibrate, "combine_expert_hessians", forbidden)
    buffers = encode.GatherBuffers.allocate(spec, "cpu")
    for stage, parts in enumerate(spec.stages):
        captured = encode.capture_stage(bank, list(range(experts)), weights, stage, parts,
                                        math=LinearMath(), contract=CONTRACT, buffers=buffers, workspace=None)
        for e in range(experts):
            nat_rows, nat_gamma = bank.natural(e)
            acc = CONTRACT.accumulator(width, "cpu")
            x = hidden[nat_rows]
            obs = (x if stage == 0 else torch.relu(x @ w_up.T)) * nat_gamma[:, None]
            acc.add(obs)
            expected = calibrate.raw_hessian(acc)
            assert same_bits(captured[e]["H"], expected["H"])
            assert captured[e]["count"] == expected["count"] == 100 and captured[e]["identity_rows"] == 0
            # Independent analytical FP64 oracle: sum_t g_t^2 v_t v_t^T.
            base = x.double() if stage == 0 else torch.relu(x @ w_up.T).double()
            oracle = (base.T * nat_gamma.double().square()) @ base
            torch.testing.assert_close(captured[e]["H"].double(), oracle, rtol=1e-5, atol=1e-5)
            # Stage 0 must differ from unweighted sum_t x_t x_t^T.
            if stage == 0:
                unweighted = base.T @ base
                assert not torch.allclose(captured[e]["H"].double(), unweighted, rtol=1e-2, atol=1e-2)


def test_router_margin_is_shift_invariant_and_breaks_ties_by_corpus_row_order():
    """Adding a per-token constant to router choices preserves selection & margins; ties break by ascending row index."""
    tokens, width, experts, top_k = 120, 16, 10, 2
    g = torch.Generator().manual_seed(17)
    hidden = torch.randn(tokens, width, generator=g)
    # 1. Exact-mantissa scores with deliberate margin ties (0.0 on rows 10..24, -0.25 on 50..64, -0.5 elsewhere):
    choice = torch.round(torch.randn(tokens, experts, generator=g) * 16.0) / 16.0
    kth = choice[:, :9].topk(top_k, dim=1).values[:, -1]
    choice[:, 9] = kth - 0.5
    choice[10:25, 9] = kth[10:25]          # exact 0.0 margin tie across rows 10..24
    choice[50:65, 9] = kth[50:65] - 0.25   # exact -0.25 tie across rows 50..64
    ids = choice[:, :9].topk(top_k, dim=1, sorted=False).indices
    gamma = torch.full((tokens, top_k), 0.5, dtype=torch.float32)
    cutoff = calibrate.route_cutoff(choice, ids)

    # Shift each token by a per-token integer constant: margins, rows, and selection_xxh3_128 are bit-identical.
    shift = torch.randint(-8, 9, (tokens,), generator=g).float() * 4.0
    choice_shifted = choice + shift[:, None]
    cutoff_shifted = calibrate.route_cutoff(choice_shifted, ids)

    base = calibrate.ExpertBank([(hidden, ids, gamma, cutoff)], tokens=tokens, width=width, experts=experts,
                                top_k=top_k, device="cpu", minimum=32, scorer=make_scorer(choice, chunk_size=19))
    shifted = calibrate.ExpertBank([(hidden, ids, gamma, cutoff_shifted)], tokens=tokens, width=width, experts=experts,
                                   top_k=top_k, device="cpu", minimum=32,
                                   scorer=make_scorer(choice_shifted, chunk_size=37))
    r_base, m_base = base.recovered(9)
    r_shift, m_shift = shifted.recovered(9)
    assert same_bits(r_base, r_shift) and same_bits(m_base, m_shift)
    assert list(base.receipts())[9]["selection_xxh3_128"] == list(shifted.receipts())[9]["selection_xxh3_128"]
    # First 15 rows must be 10..24 in strictly ascending corpus order; next 15 must be 50..64 ascending; last 2 are 0, 1.
    assert r_base[:15].tolist() == list(range(10, 25))
    assert r_base[15:30].tolist() == list(range(50, 65))
    assert r_base[30:32].tolist() == [0, 1]

    # 2. Continuous randn scores + continuous per-token shift also select identical rows for non-tied margins.
    cont = torch.randn(tokens, experts, generator=g)
    cont[:, 9] = cont[:, :9].topk(top_k, dim=1).values[:, -1] - torch.linspace(0.01, 2.0, tokens)
    cont_ids = cont[:, :9].topk(top_k, dim=1, sorted=False).indices
    cont_shift = torch.randn(tokens, generator=g) * 10.0
    c_base = calibrate.ExpertBank([(hidden, cont_ids, gamma, calibrate.route_cutoff(cont, cont_ids))],
                                  tokens=tokens, width=width, experts=experts, top_k=top_k, device="cpu", minimum=32,
                                  scorer=make_scorer(cont, chunk_size=17))
    c_shifted = calibrate.ExpertBank(
        [(hidden, cont_ids, gamma, calibrate.route_cutoff(cont + cont_shift[:, None], cont_ids))],
        tokens=tokens, width=width, experts=experts, top_k=top_k, device="cpu", minimum=32,
        scorer=make_scorer(cont + cont_shift[:, None], chunk_size=29))
    assert torch.equal(c_base.recovered(9)[0], c_shifted.recovered(9)[0])

    # Explicit IEEE-754 ordering check including -0.0 == +0.0 and -inf sentinel.
    probe = torch.tensor([-float("inf"), -1e30, -1.0, -1e-30, -0.0, 0.0, 1e-30, 1.0, 1e30], dtype=torch.float32)
    ord_vals = calibrate._float_to_ordered_int64(probe)
    assert ord_vals[0].item() == calibrate._NEG_INF_ORD
    assert ord_vals[4].item() == ord_vals[5].item() == 0
    assert (ord_vals[:4] < ord_vals[1:5]).all() and (ord_vals[5:-1] < ord_vals[6:]).all()
    torch.testing.assert_close(calibrate._ordered_int64_to_float(ord_vals), probe + 0.0, rtol=0, atol=0)
    # Tranched whole-bank recovery matches untranched bit-for-bit across arbitrary tranche splits.
    tranched = calibrate.ExpertBank([(hidden, ids, gamma, cutoff)], tokens=tokens, width=width, experts=experts,
                                    top_k=top_k, device="cpu", minimum=32,
                                    tranches=dict(A=17, B=43, C=60), scorer=make_scorer(choice, chunk_size=23))
    assert list(tranched.receipts()) == list(base.receipts())


def test_normalized_blend_eliminates_tail_underflow_and_unweighted_swamping_and_is_continuous():
    """Verify normalized H_nat / H_rec blend on down_proj across n=0, 0<n<2D, n->2D, deep-tail collapse, and underflow."""
    from mcq import encode, predict
    g = torch.Generator().manual_seed(99)
    dim = 32
    target = 2 * dim  # 64
    # Construct two orthogonal activation subspaces: natural lives on channels 0..15, recovery on channels 16..31.
    n = 32
    m = 32
    a_nat = torch.zeros(n, dim)
    a_nat[:, :16] = torch.randn(n, 16, generator=g)
    a_rec = torch.zeros(m, dim)
    a_rec[:, 16:] = torch.randn(m, 16, generator=g)
    gamma_nat = torch.full((n,), 0.12, dtype=torch.float32)  # mean(gamma^2) = 0.0144 (~1/70 vs unweighted 1.0)
    w_nat = float(gamma_nat.double().square().sum().item())

    acc_nat = CONTRACT.accumulator(dim, "cpu")
    acc_nat.add(a_nat * gamma_nat[:, None])
    h_nat = acc_nat.snapshot()
    acc_rec = CONTRACT.accumulator(dim, "cpu")
    acc_rec.add(a_rec)
    h_rec = acc_rec.snapshot()

    raw = calibrate.combine_expert_hessians(h_nat, n, h_rec, m, width=dim, device="cpu", weighted=True, w_nat=w_nat)
    assert raw["count"] == n + m == target and raw["identity_rows"] == 0
    # Normalized blend: H / (n + m) == (w_nat / n) * [(n/(n+m)) * (h_nat / w_nat) + (m/(n+m)) * (h_rec / m)].
    expected_mean = (w_nat / n) * ((n / (n + m)) * (h_nat.double() / w_nat) + (m / (n + m)) * (h_rec.double() / m))
    torch.testing.assert_close((raw["H"].double() / raw["count"]), expected_mean, rtol=1e-6, atol=1e-7)
    # Zero 70x unweighted swamping: natural block trace / recovery block trace reflects exact 50/50 sample fraction.
    nat_energy = float(raw["H"][:16, :16].trace())
    rec_energy = float(raw["H"][16:, 16:].trace())
    nat_unit = float(a_nat.double().square().sum()) / n
    rec_unit = float(a_rec.double().square().sum()) / m
    assert (nat_energy / rec_energy) == pytest.approx(nat_unit / rec_unit, rel=1e-5)
    # Naive unweighted (gamma_rec=1) would swamp natural by ~70x; ours preserves natural mean(gamma^2) output_energy scale!
    weight = torch.randn(dim, dim, generator=g) / 4
    warm_energy = predict.output_energy(weight, dict(H=h_nat, count=n, identity_rows=0, finalized=False))
    cold_energy = predict.output_energy(weight, raw)
    assert 0.3 < cold_energy / warm_energy < 3.0  # same O(gamma_nat^2) scale, NOT 70x inflated!

    # Boundary continuity at n = target - 1 (m = 1) vs n = target (m = 0) on identically distributed activations:
    a_all = torch.randn(target, dim, generator=g)
    g_all = torch.full((target,), 0.125, dtype=torch.float32)
    acc_full = CONTRACT.accumulator(dim, "cpu")
    acc_full.add(a_all * g_all[:, None])
    raw_full = calibrate.raw_hessian(acc_full)

    acc_n1 = CONTRACT.accumulator(dim, "cpu")
    acc_n1.add(a_all[:-1] * g_all[:-1, None])
    acc_m1 = CONTRACT.accumulator(dim, "cpu")
    acc_m1.add(a_all[-1:])
    raw_n1 = calibrate.combine_expert_hessians(
        acc_n1.snapshot(), target - 1, acc_m1.snapshot(), 1, width=dim, device="cpu",
        weighted=True, w_nat=float(g_all[:-1].double().square().sum().item()))
    # Since all gammas equal 0.125, scale = w_nat / (target - 1) == 0.125^2 EXACTLY -> bit-identical to raw_full!
    torch.testing.assert_close(raw_n1["H"] / raw_n1["count"], raw_full["H"] / raw_full["count"], rtol=1e-5, atol=1e-6)
    assert predict.output_energy(weight, raw_n1) == pytest.approx(predict.output_energy(weight, raw_full), rel=1e-5)

    # Zero-natural expert (n == 0): pure H_rec with 0 identity rows and natural activation variance diag_mean.
    raw_zero = calibrate.combine_expert_hessians(None, 0, h_rec, m, width=dim, device="cpu", weighted=True, w_nat=0.0)
    assert same_bits(raw_zero["H"], h_rec) and raw_zero["count"] == m and raw_zero["identity_rows"] == 0
    assert float(raw_zero["H"].diagonal().mean()) / m > 0.1

    # Extreme near-zero gamma_nat underflow guard (diag_mean < 1e-20 rescued cleanly to unit-weight blend):
    tiny_g = torch.full((n,), 1e-12, dtype=torch.float32)
    acc_tiny = CONTRACT.accumulator(dim, "cpu")
    acc_tiny.add(a_nat * tiny_g[:, None])
    raw_tiny = calibrate.combine_expert_hessians(
        acc_tiny.snapshot(), n, h_rec, m, width=dim, device="cpu", weighted=True,
        w_nat=float(tiny_g.double().square().sum().item()))
    assert float(raw_tiny["H"].diagonal().mean()) / raw_tiny["count"] > 1e-3 and raw_tiny["count"] == n + m

    # Zero-weight natural guard (w_nat == 0 with n > 0): falls back cleanly to H_rec with count = n + m.
    raw_w0 = calibrate.combine_expert_hessians(
        torch.zeros_like(h_nat), n, h_rec, m, width=dim, device="cpu", weighted=True, w_nat=0.0)
    assert same_bits(raw_w0["H"], h_rec) and raw_w0["count"] == n + m


def test_dead_expert_zero_natural_encodes_through_real_fitq2_ldlq(monkeypatch):
    """End-to-end n == 0 dead expert (D=128, 2*D=256) recovers 256 top-margin tokens with 0 identity rows and passes Fitq2Codec."""
    from mcq import encode
    monkeypatch.setattr(encode, "FITQ_BEAM", 1)
    tokens, width, inter, experts, top_k = 320, 128, 128, 4, 2
    g = torch.Generator().manual_seed(1152)
    hidden = torch.randn(tokens, width, generator=g).bfloat16()
    # Expert 3 is completely dead (n == 0 natural routes) with deep-tail softmax logits (-30 below winners!).
    logits = torch.randn(tokens, experts, generator=g)
    logits[:, 3] = logits[:, :3].amax(dim=1) - 30.0 + torch.randn(tokens, generator=g) * 0.5
    probs = torch.softmax(logits, dim=-1)
    assert float(probs[:, 3].max()) < 1e-10  # deep-tail softmax collapse!
    ids = logits[:, :3].topk(top_k, dim=1, sorted=False).indices
    picked = probs.gather(1, ids)
    gamma = (picked / picked.sum(dim=1, keepdim=True)).float()
    cutoff = calibrate.route_cutoff(logits, ids)

    bank = calibrate.ExpertBank([(hidden, ids, gamma, cutoff)], tokens=tokens, width=width, experts=experts,
                                top_k=top_k, device="cpu", input_dtype=torch.bfloat16,
                                scorer=make_scorer(logits, chunk_size=64))
    assert bank.minimum == 2 * width == 256
    receipt = list(bank.receipts())[3]
    assert (receipt["natural_rows"], receipt["augmented_rows"], receipt["identity_rows"], receipt["effective_rows"]) == (
        0, 256, 0, 256)

    w_gate = (torch.randn(inter, width, generator=g) / 8).bfloat16()
    w_up = (torch.randn(inter, width, generator=g) / 8).bfloat16()
    w_down = (torch.randn(width, inter, generator=g) / 8).bfloat16()
    weights = {3: dict(gate_proj=w_gate, up_proj=w_up, down_proj=w_down)}

    class SwiGLUMath:
        intermediate = inter
        def name(self, e, p): return f"layer.0.mlp.experts.{e}.{p}"
        def capture(self, stage, chunk, w, gam, ws):
            if stage == 0:
                return chunk * gam[:, None]
            x = chunk.bfloat16()
            act = torch.nn.functional.silu(x @ w["gate_proj"].T) * (x @ w["up_proj"].T)
            return act.float() * gam[:, None]

    spec = calibrate.ExpertSpec(count=experts, top_k=top_k, width=width, group_size=4,
                                stages=(("gate_proj", "up_proj"), ("down_proj",)),
                                input_dtype=torch.bfloat16, chunk_rows=64)
    buffers = encode.GatherBuffers.allocate(spec, "cpu")
    codec = encode.Fitq2Codec()
    for stage, parts in enumerate(spec.stages):
        raw = encode.capture_stage(bank, [3], weights, stage, parts, math=SwiGLUMath(), contract=CONTRACT,
                                   buffers=buffers, workspace=None)[3]
        assert raw["count"] == 256 and raw["identity_rows"] == 0
        assert float(raw["H"].diagonal().mean()) / raw["count"] > 1e-4
        packed, record = codec.encode(weights[3][parts[0]], raw, 4, "cpu", name=SwiGLUMath().name(3, parts[0]))
        assert record["quantizer_path"] == "hessian_ldlq" and record["hessian_metric_status"] == "ok"
        assert record["hessian_sample_count"] == 256 and record["identity_rows"] == 0
        assert 0.0 <= record["hessian_weighted_relative_error"] < 0.05
        assert "streams" in packed


def test_curve_store_v3_refuses_legacy_schemas_and_unweighted_routed_groups(tmp_path):
    from mcq import curve, journal as journaling
    assert curve.CurveStore.schema == "mcq-panel-curve-v3"
    for ordinal, legacy_schema in enumerate(("mcq-panel-curve-v1", "mcq-panel-curve-v2")):
        sub = tmp_path / legacy_schema
        store = curve.CurveStore(sub / "curve")
        journal = journaling.Journal(sub / "journal", store.root, dict(test=legacy_schema), store.files)
        store.resume(journal, CONTRACT)
        legacy_index = dict(schema=legacy_schema, panel="p", contract=CONTRACT.identity(),
                            lengths=dict(A=1), variants=["A"], modules={}, groups={})
        journal.seal("layer-00", dict(curve=dict(index=legacy_index, checksum=journaling.digest(legacy_index))))
        with pytest.raises(journaling.IdentityMismatch, match="curve schema or numeric contract differs"):
            store.index("layer-00")
        journal.close()

    # Legacy v2 contract inside a v3-schema CurveStore also fails closed.
    sub_c = tmp_path / "legacy-contract"
    store_c = curve.CurveStore(sub_c / "curve")
    journal_c = journaling.Journal(sub_c / "journal", store_c.root, dict(test="contract"), store_c.files)
    store_c.resume(journal_c, CONTRACT)
    legacy_contract = {k: v for k, v in CONTRACT.identity().items() if k != "expert_weighting"}
    legacy_contract["hessian_blend"] = "normalized-sample-fraction-v2"
    bad_contract_index = dict(schema=curve.CurveStore.schema, panel="p", contract=legacy_contract,
                              lengths=dict(A=1), variants=["A"], modules={}, groups={})
    journal_c.seal("layer-00", dict(curve=dict(index=bad_contract_index,
                                               checksum=journaling.digest(bad_contract_index))))
    with pytest.raises(journaling.IdentityMismatch, match="curve schema or numeric contract differs"):
        store_c.index("layer-00")
    journal_c.close()

    # Unweighted routed group in v3 CurveStore fails closed in finish() and raw().
    sub_u = tmp_path / "unweighted-v3"
    store_u = curve.CurveStore(sub_u / "curve")
    journal_u = journaling.Journal(sub_u / "journal", store_u.root, dict(test="unweighted"), store_u.files)
    store_u.resume(journal_u, CONTRACT)
    h = torch.eye(4, dtype=torch.float32)
    routes = (torch.arange(4, dtype=torch.int64), torch.ones(4, dtype=torch.float32))
    store_u.slice("layer-00", {"e0.gate_proj": None}, "A", h, 4, routes)
    store_u.set_routed_meta({"e0.gate_proj": None}, target=4, weighted=False)
    with pytest.raises(ValueError, match="incomplete or unweighted curve routed metadata"):
        store_u.finish({"e0.gate_proj"}, dict(A=4), ("A",), "p")
    # Force-seal an unweighted routed index and confirm raw() fails closed with JournalCorrupt.
    corrupt_index = dict(schema=curve.CurveStore.schema, panel="p", contract=CONTRACT.identity(),
                         lengths=dict(A=4), variants=["A"], modules={"e0.gate_proj": "e0.gate_proj"},
                         groups=store_u.groups)
    journal_u.seal("layer-00", dict(curve=dict(index=corrupt_index, checksum=journaling.digest(corrupt_index))))
    with pytest.raises(journaling.JournalCorrupt, match="routed curve group must be route-weighted"):
        store_u.raw("layer-00", "e0.gate_proj", "A")
    journal_u.close()

    # A journal written under a legacy v2 numeric identity (unweighted stage 0) fails closed on v3 resume.
    v2_identity = journaling.numeric_identity(
        source=dict(repo="test"), corpus="c", recipe=dict(adapter="synthetic"), fork_pin=dict(rev="1"),
        numeric_files=[], contract=legacy_contract)
    v3_identity = journaling.numeric_identity(
        source=dict(repo="test"), corpus="c", recipe=dict(adapter="synthetic"), fork_pin=dict(rev="1"),
        numeric_files=[], contract=CONTRACT.identity())
    jdir = tmp_path / "v2-journal"
    j_old = journaling.Journal(jdir / "journal", jdir / "output", v2_identity, [])
    j_old.close()
    with pytest.raises(journaling.IdentityMismatch, match="different numeric identity"):
        journaling.Journal(jdir / "journal", jdir / "output", v3_identity, [])


def test_causal_pass_uses_default_2d_floor_end_to_end(tmp_path):
    """Tiny-model CausalPass with default NumericContract (min_expert_rows=None) enforces 2*D=64 with 0 identity rows."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import mcq_synthetic as synthetic
    from mcq import journal as journaling, source as sourcing

    snapshot = synthetic.write_snapshot(tmp_path / "snapshot")
    source = sourcing.SnapshotSource(snapshot)
    adapter = synthetic.Adapter(source)
    codec = synthetic.Codec()
    assert CONTRACT.min_expert_rows is None and CONTRACT.expert_floor(synthetic.HIDDEN) == 2 * synthetic.HIDDEN == 64
    journal = journaling.Journal(tmp_path / "journal", tmp_path / "output",
                                 synthetic.identity(source, CONTRACT, (codec,)), synthetic.files((codec,)))
    plan = [unit for name in adapter.units() for unit in adapter.read_plan(name)]
    with source.open(plan, tmp_path / "prefetch") as prefetcher:
        calibrate.CausalPass(
            adapter, prefetcher, journal, [calibrate.Output(codec, synthetic.Sink(journal, codec.name))],
            contract=CONTRACT, profile=profiles.profile("gb10"), device="cpu", workers=2, witness=True).run()
    for unit in adapter.units()[1:]:
        rows = journal.evidence(unit)["route_rows"]
        assert len(rows) == synthetic.EXPERTS
        assert sum(nat for nat, _, _ in rows) == sum(synthetic.PROMPTS) * synthetic.TOP_K
        assert any(aug > 0 for _, aug, _ in rows)
        assert all(ident == 0 for _, _, ident in rows)
        assert all(nat + aug == max(64, nat) for nat, aug, _ in rows)
    journal.close()


def test_core_hessian_cache_round_trips_and_drops_torn_entries(tmp_path):
    accumulator = CONTRACT.accumulator(6, "cpu")
    accumulator.add(torch.randn(200, 6, generator=torch.Generator().manual_seed(1)))
    raw = calibrate.raw_hessian(accumulator)
    cache = calibrate.CoreHessianCache(tmp_path)
    assert cache.get("k", 6, "cpu") is None
    cache.put("k", raw)
    loaded = cache.get("k", 6, "cpu")
    assert torch.equal(loaded["H"], raw["H"]) and loaded["count"] == 200 and loaded["finalized"] is False
    path = tmp_path / "k.h"
    path.write_bytes(path.read_bytes()[:-3])
    assert cache.get("k", 6, "cpu") is None and not path.exists()
    with pytest.raises(ValueError):
        cache.put("e", dict(raw, identity_rows=3))
    cache.put("k", raw)
    cache.clear()
    assert list(tmp_path.iterdir()) == []


def test_admission_names_every_owner_and_fails_closed():
    owners = profiles.expert_owners(1000, 4096, 8, input_dtype_bytes=2, weight_bytes=5, hessian_bytes=7, workspace_bytes=11)
    # The GLM Flash MUL1 memory plan for the same inputs: integer byte counts from literal sizes,
    # identical on any host.
    legacy = dict(owners=dict(frontier=0, hessians=7, input_bank=8192000, output_sum=16384000, routes=576000,
                              weights=5, workspace=11), required=25152023, available=57982058496)
    assert owners == legacy["owners"]
    gb10, rtx = profiles.profile("gb10"), profiles.profile("rtx")
    assert (gb10.name, gb10.pin, rtx.name, rtx.pin, rtx.workers) == ("unified", False, "discrete", True, 4)
    plan = profiles.admit(gb10, device_owners=owners, host_owners=dict(writer=1 << 20), mem_available=64 << 30)
    assert plan["pools"][0]["required"] == sum(owners.values()) + (1 << 20) == legacy["required"] + (1 << 20)
    assert plan["pools"][0]["available"] == legacy["available"]
    with pytest.raises(MemoryError, match="input_bank"):
        profiles.admit(gb10, device_owners=owners, mem_available=(10 << 30) + 1000)
    with pytest.raises(MemoryError, match="unified RAM"):
        profiles.admit(gb10, device_owners=owners, mem_available=64 << 30, container_remaining=100)
    with pytest.raises(MemoryError, match="device"):
        profiles.admit(rtx, device_owners=owners, mem_available=64 << 30, device_free=1000)
    with pytest.raises(ValueError):
        profiles.admit(rtx, device_owners=owners, mem_available=64 << 30)
    # This process's share of the card bounds the device owners, on unified memory too.
    plan = profiles.admit(gb10, device_owners=owners, mem_available=64 << 30, device_cap=sum(owners.values()))
    assert [row["pool"] for row in plan["pools"]] == ["unified RAM", "GPU memory share"]
    with pytest.raises(MemoryError, match="GPU memory share cannot admit"):
        profiles.admit(gb10, device_owners=owners, mem_available=64 << 30, device_cap=sum(owners.values()) - 1)
    assert profiles.device_budget(90 << 30, 96 << 30, 0, wsl2=False) == 90 << 30
    assert profiles.device_budget(96 << 30, 96 << 30, 0, wsl2=True) == 90 << 30
    with pytest.raises(ValueError):
        profiles.profile("tpu")


def test_the_gpu_limit_caps_the_process_and_sets_the_allocator(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(profiles, "_caps", {})
    monkeypatch.setattr(torch._C, "_accelerator_setAllocatorSettings", calls.append)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda share, device: calls.append((share, str(device))))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(total_memory=100 << 30))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (90 << 30, 100 << 30))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 30 << 30)
    assert profiles.limit_gpu("cpu") is None and not calls
    assert profiles.gpu_cap("cuda:1") is None and profiles.gpu_headroom("cuda:1") == 90 << 30
    limit = profiles.limit_gpu("cuda:1")
    assert calls == [profiles.GPU_ALLOCATOR, (.80, "cuda:1")]
    assert limit == dict(share=.80, cap_bytes=80 << 30, device_bytes=100 << 30, allocator=profiles.GPU_ALLOCATOR)
    assert "capped at 80.0 of 100.0 GiB (0.80)" in capsys.readouterr().err
    assert profiles.gpu_cap("cuda:1") == 80 << 30 and profiles.gpu_headroom("cuda:1") == 50 << 30
    assert profiles.gpu_cap("cuda:0") is None
    for share in (0, 1.1):
        with pytest.raises(ValueError, match="share"):
            profiles.limit_gpu("cuda:1", share)


def test_a_cap_belongs_to_one_card_whatever_the_device_is_called(monkeypatch):
    monkeypatch.setattr(profiles, "_caps", {})
    monkeypatch.setattr(torch._C, "_accelerator_setAllocatorSettings", lambda settings: None)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda share, device: None)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(total_memory=100 << 30))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    caps = lambda: [profiles.gpu_cap(device) for device in ("cpu", "cuda", "cuda:0", "cuda:1")]
    assert caps() == [None] * 4
    profiles.limit_gpu("cuda:0", .5)
    assert caps() == [None, None, 50 << 30, None]
    profiles.limit_gpu("cuda")                  # the current card
    assert caps() == [None, 80 << 30, 50 << 30, 80 << 30]


def test_torch_takes_the_allocator_settings():
    """The settings call is torch's own and refuses a key it does not know."""
    torch._C._accelerator_setAllocatorSettings(profiles.GPU_ALLOCATOR)
    assert torch._C._accelerator_getAllocatorSettings() == profiles.GPU_ALLOCATOR
    with pytest.raises(ValueError, match="Unrecognized key"):
        torch._C._accelerator_setAllocatorSettings("no_such_key:1")


def test_stage0_g2_analytical_oracle_warm_cold_and_mixed_bypass(monkeypatch):
    """Exact analytical FP64 oracle for g^2 weighting on stage 0 + stage 1 across gated SwiGLU
    (GLM Flash, Qwen4 MoE, Ling3) and ungated MoE adapters, covering warm bypass, cold normalized
    blend (0 < n < 2D, n == 0, continuity, orthogonal subspaces, underflow rescue, identity fallback),
    chunk immutability, and workspace reuse aliasing safety."""
    from mcq import encode
    from mcq.adapters import glm5_flash, ling3, qwen4_moe

    width, inter, experts, top_k = 32, 24, 6, 2
    tokens = 240
    minimum = 2 * width  # 64
    g = torch.Generator().manual_seed(1162)

    # Construct routing with:
    # - experts 0, 1: warm (n >= 64)
    # - experts 2, 3: cold (0 < n < 64)
    # - expert 4: dead (n == 0)
    # - expert 5: warm (n >= 64)
    ids = torch.empty((tokens, top_k), dtype=torch.int32)
    for t in range(tokens):
        if t < 10:
            ids[t] = torch.tensor([2, 0], dtype=torch.int32)
        elif t < 30:
            ids[t] = torch.tensor([3, 1], dtype=torch.int32)
        else:
            pair = [(0, 1), (1, 5), (0, 5)][t % 3]
            ids[t] = torch.tensor(pair, dtype=torch.int32)
    # Strongly non-uniform routing weights spanning [0.05, 2.5] so g^2 weighting differs sharply from unweighted.
    gamma = torch.rand((tokens, top_k), generator=g, dtype=torch.float32) * 2.45 + 0.05
    choice = torch.randn((tokens, experts), generator=g, dtype=torch.float32)
    for t in range(tokens):
        for s in range(top_k):
            choice[t, int(ids[t, s])] = 10.0 + float(gamma[t, s])
    cutoff = calibrate.route_cutoff(choice, ids)

    class UngatedMath:
        intermediate = inter
        def workspace(self, device):
            return torch.empty((128, width), dtype=torch.float32, device=device)
        def name(self, e, p): return f"ungated.experts.{e}.{p}"
        def capture(self, stage, chunk, w, gam, ws):
            if stage == 0:
                out = ws[:len(chunk)]
                torch.mul(chunk, gam[:, None], out=out)
                return out
            act = torch.relu(chunk.bfloat16() @ w["up_proj"].T).square().float()
            return act * gam[:, None]
        def down_input(self, chunk, w, ws):
            return torch.relu(chunk.bfloat16() @ w["up_proj"].T).square()
        def down(self, act, w, ws):
            return act @ w["down_proj"].T
        def forward(self, chunk, w, ws):
            return self.down(self.down_input(chunk, w, ws), w, ws)

    def make_weights(kind):
        out = {}
        for e in range(experts):
            if kind == "ling3":
                out[e] = dict(
                    gate_proj=(torch.randn(inter, width, generator=g) / 4).float(),
                    up_proj=(torch.randn(inter, width, generator=g) / 4).float(),
                    down_proj=(torch.randn(width, inter, generator=g) / 4).float(),
                )
            elif kind == "ungated":
                out[e] = dict(
                    up_proj=(torch.randn(inter, width, generator=g) / 4).bfloat16(),
                    down_proj=(torch.randn(width, inter, generator=g) / 4).bfloat16(),
                )
            else:
                out[e] = dict(
                    gate_proj=(torch.randn(inter, width, generator=g) / 4).bfloat16(),
                    up_proj=(torch.randn(inter, width, generator=g) / 4).bfloat16(),
                    down_proj=(torch.randn(width, inter, generator=g) / 4).bfloat16(),
                )
        return out

    configs = [
        ("glm5_flash", torch.bfloat16, (("gate_proj", "up_proj"), ("down_proj",)),
         glm5_flash._Experts("p.", width, inter, limit=5.0),
         lambda: glm5_flash._Workspace(width, inter, "cpu", rows=64)),
        ("qwen4_moe", torch.bfloat16, (("gate_proj", "up_proj"), ("down_proj",)),
         qwen4_moe._Experts("p.", width, inter, experts),
         lambda: qwen4_moe._Workspace(width, inter, "cpu", rows=64)),
        ("ling3", torch.float32, (("gate_proj", "up_proj"), ("down_proj",)),
         ling3._Experts("p.", width, inter, limit=5.0, device="cpu"),
         lambda: ling3._Workspace(width, inter, "cpu", rows=64)),
        ("ungated", torch.bfloat16, (("up_proj",), ("down_proj",)),
         UngatedMath(),
         lambda: UngatedMath().workspace("cpu")),
    ]

    for kind, input_dtype, stages, math, make_ws in configs:
        hidden = torch.randn((tokens, width), generator=g).to(input_dtype)
        bank = calibrate.ExpertBank(
            [(hidden, ids, gamma, cutoff)], tokens=tokens, width=width, experts=experts,
            top_k=top_k, device="cpu", input_dtype=input_dtype, minimum=minimum,
            scorer=make_scorer(choice, chunk_size=53))
        spec = calibrate.ExpertSpec(
            count=experts, top_k=top_k, width=width, group_size=experts,
            stages=stages, input_dtype=input_dtype, chunk_rows=64)
        weights = make_weights(kind)
        buffers = encode.GatherBuffers.allocate(spec, "cpu")
        workspace = make_ws()

        # 1. Verify capture(0) never mutates caller's chunk and workspace reuse has zero aliasing across all ops.
        probe_x = hidden[:17].float()
        probe_snap = probe_x.clone()
        probe_g = gamma[:17, 0]
        c0 = math.capture(0, probe_x, weights[0], probe_g, workspace).clone()
        assert same_bits(probe_x, probe_snap), kind
        assert same_bits(c0, probe_x * probe_g[:, None]), kind
        c1 = math.capture(1, probe_x, weights[0], probe_g, workspace).clone()
        fwd_reused = math.forward(probe_x, weights[0], workspace).clone()
        fwd_fresh = math.forward(probe_x, weights[0], make_ws()).clone()
        assert same_bits(fwd_reused, fwd_fresh), kind
        c1_fresh = math.capture(1, probe_x, weights[0], probe_g, make_ws()).clone()
        assert same_bits(c1, c1_fresh), kind
        if hasattr(workspace, "inputs") and hasattr(workspace, "outputs"):
            assert workspace.inputs.data_ptr() != workspace.outputs.data_ptr()
            assert abs(workspace.outputs.data_ptr() - workspace.inputs.data_ptr()) >= workspace.inputs.nbytes

        # 2. Track combine_expert_hessians calls: must ONLY be invoked for cold/dead experts (2, 3, 4), NEVER warm (0, 1, 5).
        blend_calls = []
        real_combine = calibrate.combine_expert_hessians

        def spy_combine(*args, **kwargs):
            blend_calls.append((args[1], args[3], kwargs.get("weighted"), kwargs.get("w_nat"), kwargs.get("in_place")))
            return real_combine(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(calibrate, "combine_expert_hessians", spy_combine)
            stage0 = encode.capture_stage(bank, list(range(experts)), weights, 0, stages[0],
                                          math=math, contract=CONTRACT, buffers=buffers, workspace=workspace)
            stage1 = encode.capture_stage(bank, list(range(experts)), weights, 1, stages[1],
                                          math=math, contract=CONTRACT, buffers=buffers, workspace=workspace)

        # Exactly 3 cold experts per stage -> 6 calls total, all weighted=True and in_place=True.
        assert len(blend_calls) == 6, (kind, blend_calls)
        assert all(w is True and ip is True for _, _, w, _, ip in blend_calls)
        assert [n for n, _, _, _, _ in blend_calls] == [10, 20, 0, 10, 20, 0]
        assert [m for _, m, _, _, _ in blend_calls] == [54, 44, 64, 54, 44, 64]

        # 3. Verify exact analytical FP64 oracle for every expert on BOTH stage 0 and stage 1.
        for e in range(experts):
            nat_rows, nat_gamma, rec_rows, identity = bank.selection(e)
            n, m = len(nat_rows), len(rec_rows)
            assert identity == 0
            x_nat = hidden[nat_rows].float()
            x_rec = hidden[rec_rows].float()
            w_nat = float(nat_gamma.double().square().sum().item()) if n else 0.0

            # Stage 0 FP64 analytical oracle: H_nat = sum_t g_t^2 x_t x_t^T, H_rec = sum_t x_t x_t^T.
            h_nat0_f64 = (x_nat.double().T * nat_gamma.double().square()) @ x_nat.double() if n else None
            h_rec0_f64 = x_rec.double().T @ x_rec.double() if m else None
            if m == 0:
                oracle0 = h_nat0_f64
                assert stage0[e]["count"] == n
                # Must differ sharply from unweighted X^T X on warm experts.
                unweighted0 = x_nat.double().T @ x_nat.double()
                assert not torch.allclose(stage0[e]["H"].double(), unweighted0, rtol=1e-2, atol=1e-2)
            elif n == 0:
                oracle0 = h_rec0_f64
                assert stage0[e]["count"] == m
            else:
                oracle0 = h_nat0_f64 + (w_nat / n) * h_rec0_f64
                assert stage0[e]["count"] == n + m == minimum
            torch.testing.assert_close(stage0[e]["H"].double(), oracle0, rtol=1e-5, atol=1e-5)

            # Stage 1 FP64 analytical oracle: H_nat = sum_t g_t^2 a_t a_t^T, H_rec = sum_t a_t a_t^T.
            def down_inputs(rows_x):
                ws_ref = make_ws()
                return torch.cat([math.down_input(part, weights[e], ws_ref).float().clone() for part in rows_x.split(64)])

            a_nat = down_inputs(x_nat) if n else None
            a_rec = down_inputs(x_rec) if m else None
            h_nat1_f64 = (a_nat.double().T * nat_gamma.double().square()) @ a_nat.double() if n else None
            h_rec1_f64 = a_rec.double().T @ a_rec.double() if m else None
            if m == 0:
                oracle1 = h_nat1_f64
                assert stage1[e]["count"] == n
            elif n == 0:
                oracle1 = h_rec1_f64
                assert stage1[e]["count"] == m
            else:
                oracle1 = h_nat1_f64 + (w_nat / n) * h_rec1_f64
                assert stage1[e]["count"] == n + m == minimum
            torch.testing.assert_close(stage1[e]["H"].double(), oracle1, rtol=1e-5, atol=1e-5)

    # 4. Stage-0 cold normalized blend eliminates unweighted swamping on orthogonal subspaces & preserves continuity.
    dim = 32
    target = 2 * dim
    n_s0, m_s0 = 24, target - 24
    x_all = torch.zeros(target, dim)
    x_all[:n_s0, :16] = torch.randn(n_s0, 16, generator=g)
    x_all[n_s0:, 16:] = torch.randn(m_s0, 16, generator=g)
    g_small = torch.full((n_s0,), 0.12, dtype=torch.float32)  # mean(g^2) = 0.0144 (~1/70 vs 1.0)
    ids_s0 = torch.full((target, 1), 1, dtype=torch.int32)
    ids_s0[:n_s0, 0] = 0
    gam_s0 = torch.ones((target, 1), dtype=torch.float32)
    gam_s0[:n_s0, 0] = g_small
    ch_s0 = torch.zeros((target, 2), dtype=torch.float32)
    ch_s0[:n_s0, 0] = 2.0
    ch_s0[n_s0:, 1] = 2.0
    ch_s0[n_s0:, 0] = torch.linspace(1.0, 0.1, m_s0)
    bank_s0 = calibrate.ExpertBank(
        [(x_all, ids_s0, gam_s0, calibrate.route_cutoff(ch_s0, ids_s0))],
        tokens=target, width=dim, experts=2, top_k=1, device="cpu",
        minimum=target, scorer=make_scorer(ch_s0, chunk_size=32))
    math_s0 = ling3._Experts("p.", dim, dim, limit=None, device="cpu")
    ws_s0 = ling3._Workspace(dim, dim, "cpu", rows=target)
    spec_s0 = calibrate.ExpertSpec(count=2, top_k=1, width=dim, group_size=2,
                                   stages=(("gate_proj", "up_proj"), ("down_proj",)),
                                   input_dtype=torch.float32, chunk_rows=target)
    w_s0 = {0: dict(gate_proj=torch.eye(dim), up_proj=torch.eye(dim), down_proj=torch.eye(dim))}
    raw_s0 = encode.capture_stage(bank_s0, [0], w_s0, 0, ("gate_proj", "up_proj"),
                                  math=math_s0, contract=CONTRACT,
                                  buffers=encode.GatherBuffers.allocate(spec_s0, "cpu"), workspace=ws_s0)[0]
    nat_tr = float(raw_s0["H"][:16, :16].trace())
    rec_tr = float(raw_s0["H"][16:, 16:].trace())
    expected_ratio = (float(x_all[:n_s0, :16].double().square().sum()) / n_s0) * n_s0 / (
        (float(x_all[n_s0:, 16:].double().square().sum()) / m_s0) * m_s0)
    assert (nat_tr / rec_tr) == pytest.approx(expected_ratio, rel=1e-5)

    # Tiny-corpus identity fallback on stage 0 (tokens < minimum -> identity_rows > 0):
    tiny_tok = 20
    bank_tiny = calibrate.ExpertBank(
        [(x_all[:tiny_tok], ids_s0[:tiny_tok], gam_s0[:tiny_tok], calibrate.route_cutoff(ch_s0[:tiny_tok], ids_s0[:tiny_tok]))],
        tokens=tiny_tok, width=dim, experts=2, top_k=1, device="cpu",
        minimum=target, scorer=make_scorer(ch_s0[:tiny_tok], chunk_size=16))
    raw_tiny = encode.capture_stage(bank_tiny, [0], w_s0, 0, ("gate_proj", "up_proj"),
                                    math=math_s0, contract=CONTRACT,
                                    buffers=encode.GatherBuffers.allocate(spec_s0, "cpu"), workspace=ws_s0)[0]
    assert raw_tiny["count"] == target and raw_tiny["identity_rows"] == target - tiny_tok


def test_stage0_zero_slack_peak_memory_and_workspace_accounting(monkeypatch):
    """Zero-slack TorchDispatchMode proof:
    - GLM Flash, Qwen4 MoE, and Ling3 workspaces match their exact row_bytes budget with zero extra bytes,
      and their stage-0 capture(0, ...) allocates 0 new storage bytes.
    - Stage-0 cold capture_stage blend phase strictly obeys hessian_blend_scratch_bytes(width) with zero slack,
      and full cold stage-0 capture never overlaps two FP64 accumulators or allocates a full [W, W] FP64 blend."""
    from mcq import encode
    from mcq.adapters import glm5_flash, ling3, qwen4_moe

    rows, width, inter = 64, 128, 96
    g = torch.Generator().manual_seed(1162)
    chunk = torch.randn(rows, width, generator=g, dtype=torch.float32)
    gam = torch.rand(rows, generator=g, dtype=torch.float32) + 0.1
    w_bf16 = dict(gate_proj=torch.randn(inter, width, generator=g).bfloat16(),
                  up_proj=torch.randn(inter, width, generator=g).bfloat16(),
                  down_proj=torch.randn(width, inter, generator=g).bfloat16())
    w_f32 = {k: v.float() for k, v in w_bf16.items()}

    # 1. Exact workspace bytes & 0-byte capture(0) allocation across all three SwiGLU adapters.
    for cls_ws, math, weights, expected_ws_bytes in (
        (glm5_flash._Workspace, glm5_flash._Experts("p.", width, inter, limit=5.0), w_bf16,
         rows * (width * (2 + 2) + inter * (4 + 2 + 4))),
        (qwen4_moe._Workspace, qwen4_moe._Experts("p.", width, inter, 4), w_bf16,
         rows * (width * (2 + 2) + inter * (4 + 2 + 4))),
        (ling3._Workspace, ling3._Experts("p.", width, inter, limit=5.0, device="cpu"), w_f32,
         rows * (width * 4 + inter * 4 * 4)),
    ):
        ws_tracker = _PeakStorageMode()
        with ws_tracker:
            ws = cls_ws(width, inter, "cpu", rows=rows)
        assert ws_tracker.current == ws_tracker.peak == expected_ws_bytes, cls_ws

        cap_tracker = _PeakStorageMode(ignore=(chunk, gam, ws.scaled_in, ws.fused, ws.activated, ws.scaled,
                                               *weights.values()))
        with cap_tracker:
            out = math.capture(0, chunk, weights, gam, ws)
        assert cap_tracker.peak == 0, (cls_ws, cap_tracker.peak)
        assert same_bits(out, chunk * gam[:, None])

    # 2. Zero-slack blend scratch check inside encode.capture_stage on stage 0 across non-multiple & large widths.
    for w_dim in (128, 131, 300):
        n_tok = 2 * w_dim + 16
        hidden = torch.randn(n_tok, w_dim, generator=g).bfloat16()
        # Expert 0 has n = 40 natural rows (< 2*w_dim), so m = 2*w_dim - 40 recovery rows.
        ids = torch.ones((n_tok, 1), dtype=torch.int32)
        ids[:40, 0] = 0
        gam_all = torch.rand((n_tok, 1), generator=g, dtype=torch.float32) + 0.1
        ch = torch.zeros((n_tok, 2), dtype=torch.float32)
        ch[:40, 0] = 2.0
        ch[40:, 1] = 2.0
        ch[40:, 0] = torch.linspace(1.0, 0.0, n_tok - 40)
        bank = calibrate.ExpertBank(
            [(hidden, ids, gam_all, calibrate.route_cutoff(ch, ids))],
            tokens=n_tok, width=w_dim, experts=2, top_k=1, device="cpu",
            input_dtype=torch.bfloat16, scorer=make_scorer(ch, chunk_size=64))
        spec = calibrate.ExpertSpec(
            count=2, top_k=1, width=w_dim, group_size=2,
            stages=(("gate_proj", "up_proj"), ("down_proj",)),
            input_dtype=torch.bfloat16, chunk_rows=64)
        math = glm5_flash._Experts("p.", w_dim, 64, limit=5.0)
        ws = glm5_flash._Workspace(w_dim, 64, "cpu", rows=64)
        buffers = encode.GatherBuffers.allocate(spec, "cpu")
        weights = {0: dict(gate_proj=torch.randn(64, w_dim, generator=g).bfloat16(),
                           up_proj=torch.randn(64, w_dim, generator=g).bfloat16(),
                           down_proj=torch.randn(w_dim, 64, generator=g).bfloat16())}

        blend_peaks = []
        real_combine = calibrate.combine_expert_hessians

        def tracked_combine(h_nat, n, h_rec, m, **kwargs):
            tracker = _PeakStorageMode(ignore=tuple(t for t in (h_nat, h_rec) if t is not None))
            with tracker:
                res = real_combine(h_nat, n, h_rec, m, **kwargs)
            blend_peaks.append(tracker.peak)
            return res

        with monkeypatch.context() as patch:
            patch.setattr(calibrate, "combine_expert_hessians", tracked_combine)
            outer = _PeakStorageMode(ignore=(
                bank.inputs, bank.native.rows, bank.native.gamma, bank.recovery.rows, bank.recovery.margins,
                buffers.gather, buffers.native, ws.scaled_in, ws.fused, ws.activated, ws.scaled,
                *weights[0].values()))
            with outer:
                raws = encode.capture_stage(bank, [0], weights, 0, ("gate_proj", "up_proj"),
                                            math=math, contract=CONTRACT, buffers=buffers, workspace=ws)
        assert len(blend_peaks) == 1
        assert blend_peaks[0] <= calibrate.hessian_blend_scratch_bytes(w_dim)
        if w_dim == 300:
            assert blend_peaks[0] < w_dim * w_dim * 8
        # End-to-end single-expert cold capture_stage never overlaps two FP64 accumulators:
        # peak is bounded by max(accum/snapshot phase: h_nat + acc_rec._sum + h_rec/product + bool isfinite + ones,
        #                        blend phase: h_nat + h_rec + hessian_blend_scratch_bytes(w_dim)).
        m_rec = 2 * w_dim - 40
        accum_phase = 17 * w_dim * w_dim + m_rec * 4 + 4096
        blend_phase = 8 * w_dim * w_dim + calibrate.hessian_blend_scratch_bytes(w_dim)
        assert outer.peak <= max(accum_phase, blend_phase)
        if w_dim == 300:
            # Strictly below two overlapping FP64 accumulators + h_nat (20*W^2).
            assert outer.peak < 20 * w_dim * w_dim
        assert raws[0]["count"] == 2 * w_dim and raws[0]["identity_rows"] == 0


def test_all_routed_adapters_working_set_admits_on_rtx_and_gb10(tmp_path):
    """Working sets across GLM Flash, Qwen4 MoE, Ling3, and NemoChonk account for stage-0+stage-1
    blending and admit cleanly on RTX (80% 96 GiB cap) and GB10 (128 GiB unified), while Recipe.load
    rejects legacy v2 hessian_blend / invalid expert_weighting."""
    from mcq import cli
    from mcq.adapters import glm5_flash, ling3, nemochonk, qwen4_moe

    rtx, gb10 = profiles.profile("rtx"), profiles.profile("gb10")
    rtx_cap = 81_576_276_787  # 80% share of 96 GiB RTX PRO 6000 (#853)

    glm_layer = SimpleNamespace(tokens=lambda unit: 1_842_467, width=4096, _routed_core_bytes=lambda: 329_959_256,
                                config=dict(hc_mult=4, moe_intermediate_size=2048))
    glm_rtx = glm5_flash.Adapter.working_set(glm_layer, 4)["device"]
    assert sum(glm_rtx.values()) <= rtx_cap
    profiles.admit(rtx, device_owners=glm_rtx, mem_available=128 << 30, device_free=94 << 30, device_cap=rtx_cap)
    glm_gb10 = glm5_flash.Adapter.working_set(glm_layer, 2)["device"]
    profiles.admit(gb10, device_owners=glm_gb10, mem_available=120 << 30)

    q4_layer = SimpleNamespace(tokens=lambda unit: 1_898_800, width=2048, ple=None, config=SimpleNamespace(
        moe_intermediate_size=512, hc_count=4, num_experts_per_tok=8, ngram_size=3, heads_per_ngram=8))
    q4_rtx = qwen4_moe.Adapter.working_set(q4_layer, 4)["device"]
    profiles.admit(rtx, device_owners=q4_rtx, mem_available=128 << 30, device_free=94 << 30, device_cap=rtx_cap)
    q4_gb10 = qwen4_moe.Adapter.working_set(q4_layer, 2)["device"]
    profiles.admit(gb10, device_owners=q4_gb10, mem_available=120 << 30)

    ling_layer = SimpleNamespace(tokens=lambda unit: 1_949_098, width=4096, _core_bytes=lambda: 1_310_130_944,
                                 config=SimpleNamespace(moe_intermediate_size=1280, num_experts_per_tok=8))
    ling_gb10 = ling3.Adapter.working_set(ling_layer, 2)["device"]
    profiles.admit(gb10, device_owners=ling_gb10, mem_available=120 << 30)

    nemo_layer = SimpleNamespace(
        tokens=lambda unit: 1_842_467, width=6144,
        config=SimpleNamespace(
            moe=SimpleNamespace(expert_latent_dim=1536, expert_hidden_dim=7168, num_experts_per_tok=8),
            wide_residual=SimpleNamespace(num_residuals=3)))
    nemo_gb10 = nemochonk.Adapter.working_set(nemo_layer, 1)["device"]
    profiles.admit(gb10, device_owners=nemo_gb10, mem_available=120 << 30)
    profiles.admit(rtx, device_owners=nemo_gb10, mem_available=128 << 30, device_free=94 << 30, device_cap=rtx_cap)

    # Recipe.load accepts pinned v3 contract fields and rejects legacy v2 / unknown expert_weighting.
    def write_recipe(path, extra_numerics):
        path.write_text(
            'adapter = "glm5_flash"\n'
            'source = "/tmp/src"\n'
            'codebooks = ["fitq2"]\n'
            'expert_bits = 4\n'
            'core_widths = []\n'
            'panel_revision = "rev"\n'
            'output = "/tmp/out"\n'
            '[numerics]\n'
            f'covariance = "{calibrate.K128}"\n'
            'host_class = "gb10"\n'
            + extra_numerics
        )
        return path

    ok = cli.Recipe.load(write_recipe(
        tmp_path / "ok.toml",
        f'hessian_blend = "{calibrate.HESSIAN_BLEND}"\nexpert_weighting = "{calibrate.EXPERT_WEIGHTING}"\n',
    ))
    assert ok.contract() == CONTRACT
    for fname, bad_line in (
        ("v2.toml", 'hessian_blend = "normalized-sample-fraction-v2"\n'),
        ("ew.toml", 'expert_weighting = "down-proj-only"\n'),
    ):
        recipe = cli.Recipe.load(write_recipe(tmp_path / fname, bad_line))
        with pytest.raises(ValueError, match="unknown"):
            recipe.contract()
