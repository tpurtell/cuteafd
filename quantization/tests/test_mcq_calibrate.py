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
    assert identity["row_order"] == "natural-corpus-with-global-prior-v4"
    assert identity["hessian_blend"] == "smooth-bayesian-global-prior-all-stages-v5"
    assert identity["expert_weighting"] == "native-gamma-linear-all-stages-v2"
    assert identity["expert_prior_samples"] == calibrate.PRIOR_SAMPLES == 32_768
    assert calibrate.PRIOR_CONTRACT == "smooth-global-h-all-strided-down-bayesian-v4"
    assert not hasattr(calibrate, "RECOVERY_CONTRACT")
    assert not hasattr(calibrate, "SELECTION_POLICY")
    assert not hasattr(calibrate, "route_cutoff")
    assert identity["min_expert_rows"] is None and identity["min_expert_rows_factor"] == 2
    assert CONTRACT.prior_rows(2048) == 4096 and CONTRACT.prior_rows(4096) == 8192
    assert calibrate.prior_rows(CONTRACT, 128) == 256
    assert calibrate.prior_samples(CONTRACT) == 32_768
    override = calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10", min_expert_rows=64)
    assert override.prior_rows(2048) == 64
    scaled = calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10", min_expert_rows_factor=3)
    assert scaled.prior_rows(128) == 384
    sampled = calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10", expert_prior_samples=4096)
    assert calibrate.prior_samples(sampled) == 4096 and sampled.identity()["expert_prior_samples"] == 4096
    assert {"row_order", "sum_order", "hessian_blend", "expert_weighting", "expert_prior_samples",
            "host_class", "tf32", "matmul_precision", "min_expert_rows", "min_expert_rows_factor"} <= identity.keys()
    for bad in (dict(covariance="fast-2048"), dict(covariance=calibrate.K128, tf32=True),
                dict(covariance=calibrate.K128, sum_order="slot-order"),
                dict(covariance=calibrate.K128, row_order="natural-corpus-then-rank-major-candidates-v1"),
                dict(covariance=calibrate.K128, row_order="natural-corpus-then-margin-top-deficit-v2"),
                dict(covariance=calibrate.K128, hessian_blend="raw-gamma-v1"),
                dict(covariance=calibrate.K128, hessian_blend="normalized-sample-fraction-v2"),
                dict(covariance=calibrate.K128, hessian_blend="normalized-sample-fraction-all-stages-v3"),
                dict(covariance=calibrate.K128, hessian_blend="smooth-bayesian-global-prior-all-stages-v4"),
                dict(covariance=calibrate.K128, expert_weighting="down-proj-only-v1"),
                dict(covariance=calibrate.K128, expert_weighting="native-gamma-sq-all-stages-v1"),
                dict(covariance=calibrate.K128, expert_prior_samples=0),
                dict(covariance=calibrate.K128, expert_prior_samples=-1),
                dict(covariance=calibrate.K128, expert_prior_samples=True),
                dict(covariance=calibrate.K128, expert_prior_samples=1.5),
                dict(covariance=calibrate.K128, min_expert_rows=0),
                dict(covariance=calibrate.K128, min_expert_rows=True),
                dict(covariance=calibrate.K128, min_expert_rows_factor=0),
                dict(covariance=calibrate.K128, min_expert_rows=64, min_expert_rows_factor=3)):
        with pytest.raises(ValueError):
            calibrate.NumericContract(host_class="gb10", **bad)
    CONTRACT.apply("cpu")
    assert not torch.backends.cuda.matmul.allow_tf32 and torch.get_float32_matmul_precision() == "highest"


def test_uniform_prior_indices_is_deterministic_strictly_ascending_and_overflow_free():
    # N <= max_samples returns exact 0..N-1.
    for total, cap in ((1, 1), (1, 32_768), (17, 17), (128, 32_768), (32_768, 32_768)):
        idx = calibrate.uniform_prior_indices(total, cap, torch.device("cpu"))
        assert idx.dtype == torch.int64 and idx.shape == (total,)
        assert torch.equal(idx, torch.arange(total, dtype=torch.int64))

    # N > max_samples matches exact arbitrary-precision integer midpoint stride ((2*j+1)*N)//(2*s).
    for total, cap in ((2, 1), (33, 1), (100, 37), (100, 99), (1024, 128), (1_842_467, 32_768),
                       (2_000_000, 32_768), ((1 << 31) - 1, 257), ((1 << 40) + 12345, 513)):
        idx = calibrate.uniform_prior_indices(total, cap, torch.device("cpu"))
        assert idx.dtype == torch.int64 and idx.shape == (cap,)
        assert int(idx[0]) >= 0 and int(idx[-1]) < total
        assert bool((idx[1:] > idx[:-1]).all())  # strictly ascending => strictly unique
        if cap <= 2000:
            expected = [((2 * j + 1) * total) // (2 * cap) for j in range(cap)]
            assert idx.tolist() == expected
        else:
            # Spot-check start, middle, and tail against exact arbitrary-precision integer arithmetic.
            for j in (0, 1, 17, cap // 2, cap - 2, cap - 1):
                assert int(idx[j]) == ((2 * j + 1) * total) // (2 * cap)
        # Repeat calls are bit-identical.
        assert torch.equal(idx, calibrate.uniform_prior_indices(total, cap, torch.device("cpu")))
        if torch.cuda.is_available():
            gpu_idx = calibrate.uniform_prior_indices(total, cap, torch.device("cuda:0"))
            assert gpu_idx.device.type == "cuda" and torch.equal(gpu_idx.cpu(), idx)

    # Invalid arguments fail closed.
    for total, cap in ((0, 16), (-5, 16), (True, 16), (16, 0), (16, -1), (16, False), (16.0, 8), (16, 8.0)):
        with pytest.raises(ValueError):
            calibrate.uniform_prior_indices(total, cap, torch.device("cpu"))


def route_batches(tokens=700, experts=40, width=16, seed=3, top_k=8):
    g = torch.Generator().manual_seed(seed)
    config = SimpleNamespace(n_group=1, topk_group=1, norm_topk_prob=True, routed_scaling_factor=2.5)
    bias = torch.randn(experts, generator=g) * 0.05
    for count in (300, 250, 150):
        hidden = torch.randn(count, width, generator=g)
        # A skewed router: covers warm, cold, and dead (n == 0) experts in the same layer.
        scores = torch.sigmoid(torch.randn(count, experts, generator=g) + torch.linspace(3, -6, experts))
        choice = scores + bias
        ids = choice.topk(top_k, dim=1, sorted=False).indices
        picked = scores.gather(1, ids)
        gamma = picked / picked.sum(dim=1, keepdim=True) * 2.5
        yield hidden, scores, choice, ids, gamma, config


class ReferenceNaturalBank:
    """Plain-loop reference for native top-k grouping and smooth global-prior receipts."""

    def __init__(self, batches, experts, prior_weight):
        hidden, ids, gamma = (torch.cat(parts) for parts in zip(*batches))
        self.inputs, self.experts, self.prior_weight = hidden.float(), experts, prior_weight
        self.tokens = len(ids)
        k = ids.shape[1]
        self.natural = {e: ([], []) for e in range(experts)}
        for row in range(len(ids)):
            for slot in range(k):
                e = int(ids[row, slot])
                self.natural[e][0].append(row)
                self.natural[e][1].append(gamma[row, slot].item())

    def fields(self, expert):
        rows, scales = self.natural[expert]
        return np.array(rows, dtype=np.int64), np.array(scales, dtype=np.float32)

    def receipts(self):
        prior_rows = min(self.prior_weight, self.tokens)
        identity_rows = max(0, self.prior_weight - self.tokens)
        for expert in range(self.experts):
            rows, scales = self.fields(expert)
            digest = xxhash.xxh3_128()
            for value in (rows, scales):
                digest.update(len(value).to_bytes(8, "little"))
                digest.update(memoryview(value).cast("B"))
            yield dict(expert=expert, natural_rows=len(rows), prior_rows=prior_rows,
                       identity_rows=identity_rows, effective_rows=len(rows) + self.prior_weight,
                       selection_xxh3_128=digest.hexdigest(),
                       prior_contract=calibrate.PRIOR_CONTRACT, identity_contract=calibrate.IDENTITY_CONTRACT)

    def combine(self, scale):
        """Ascending experts; each natural row adds its weighted output once per expert."""
        result = torch.zeros_like(self.inputs)
        for expert in range(self.experts):
            rows, scales = self.fields(expert)
            rows = torch.from_numpy(rows)
            result[rows] += self.inputs[rows] * scale(expert) * torch.from_numpy(scales)[:, None]
        return result


def test_expert_bank_matches_reference_row_for_row():
    raw = list(route_batches())
    batches = [(h, i, g) for h, _, _, i, g, _ in raw]
    # Default prior_weight is 2 * width = 32 (0 identity rows since tokens=700 >= 32).
    ours = calibrate.ExpertBank(iter(batches), tokens=700, width=16, experts=40, top_k=8, device="cpu")
    assert ours.prior_weight == 32
    ref = ReferenceNaturalBank(batches, experts=40, prior_weight=32)
    receipts = list(ours.receipts())
    assert receipts == list(ref.receipts())
    assert any(row["natural_rows"] >= 32 for row in receipts)
    assert any(row["natural_rows"] == 0 for row in receipts)
    assert all(row["prior_rows"] == 32 and row["identity_rows"] == 0 for row in receipts)
    for expert in range(40):
        a_rows, a_gamma = ours.natural(expert)
        b_rows, b_gamma = ref.fields(expert)
        assert same_bits(a_rows, torch.from_numpy(b_rows)) and same_bits(a_gamma, torch.from_numpy(b_gamma))
    buffer = torch.empty(64, 16)
    combined = ours.combine(lambda expert, rows: (chunk * (expert + 1) for chunk in ours.chunks(rows, buffer)))
    assert same_bits(combined, ref.combine(lambda expert: expert + 1))
    # Tiny-corpus last-resort identity guard when explicit prior_weight > tokens:
    oversized = calibrate.ExpertBank(iter(batches), tokens=700, width=16, experts=40, top_k=8, device="cpu",
                                     prior_weight=750)
    over_ref = ReferenceNaturalBank(batches, experts=40, prior_weight=750)
    assert list(oversized.receipts()) == list(over_ref.receipts())
    assert all(row["prior_rows"] == 700 and row["identity_rows"] == 50
               and row["effective_rows"] == row["natural_rows"] + 750 for row in oversized.receipts())
    # Multi-tranche counts sum cleanly to total natural rows per expert.
    tranched = calibrate.ExpertBank(iter(batches), tokens=700, width=16, experts=40, top_k=8, device="cpu",
                                    tranches=dict(A=200, B=300, C=200))
    assert list(tranched.receipts()) == receipts
    assert all(sum(tranched.tranches[t][2][e] for t in "ABC") == len(ours.natural(e)[0]) for e in range(40))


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
    routes = [(i, g) for _, _, _, i, g, _ in raw]
    lengths = [len(batch[0]) for batch in routes]
    assert sum(lengths) == 700
    rows = store.rows.split(lengths)
    bank = calibrate.ExpertBank(((h, *batch) for h, batch in zip(rows, routes)), tokens=700, width=16, experts=40,
                                top_k=8, device="cpu", input_dtype=torch.bfloat16, inputs=store.rows)
    assert bank.inputs is store.rows and same_bits(bank.inputs, torch.cat([r["normalized"][0] for r in records]))
    with pytest.raises(ValueError, match="already in place"):
        calibrate.ExpertBank(((h.clone(), *batch) for h, batch in zip(rows, routes)), tokens=700, width=16, experts=40,
                             top_k=8, device="cpu", input_dtype=torch.bfloat16, inputs=store.rows)


def test_reducer_requires_ascending_experts_and_a_complete_inventory():
    raw = list(route_batches())
    batches = [(h, i, g) for h, _, _, i, g, _ in raw]
    bank = calibrate.ExpertBank(iter(batches), tokens=700, width=16, experts=40, top_k=8, device="cpu")
    reducer = bank.reducer()
    with pytest.raises(ValueError, match="ascending"):
        reducer.add(1, ())
    with pytest.raises(ValueError, match="incomplete"):
        reducer.finish()
    with pytest.raises(ValueError):
        calibrate.ExpertBank(iter(batches[:2]), tokens=700, width=16, experts=40, top_k=8, device="cpu")


def test_expert_bank_refuses_an_invalid_batch_anywhere_in_the_layer():
    # The value checks reduce over every batch and are read once: a bad batch that is not the last still fails.
    raw = list(route_batches())
    batches = [(h, i, g) for h, _, _, i, g, _ in raw]
    for index, field, value in ((0, 1, 40), (1, 2, float("nan")), (0, 2, -1.0), (1, 0, float("inf"))):
        broken = [list(batch) for batch in batches]
        tensor = broken[index][field].clone()
        tensor.view(-1)[3] = value
        broken[index][field] = tensor
        with pytest.raises(ValueError, match="invalid expert input"):
            calibrate.ExpertBank(iter(map(tuple, broken)), tokens=700, width=16, experts=40, top_k=8, device="cpu")
    duplicate = [list(batch) for batch in batches]
    ids = duplicate[0][1].clone()
    ids[5, 1] = ids[5, 0]
    duplicate[0][1] = ids
    with pytest.raises(ValueError, match="invalid expert input"):
        calibrate.ExpertBank(iter(map(tuple, duplicate)), tokens=700, width=16, experts=40, top_k=8, device="cpu")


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


def test_bank_bytes_cover_inputs_and_native_routes_with_zero_recovery_buffers():
    for tokens, width, top_k, dtype in (
        (10, 64, 8, torch.bfloat16),
        (1_898_800, 2048, 8, torch.bfloat16),
        (1_842_467, 4096, 8, torch.bfloat16),
        (1_949_098, 4096, 8, torch.float32),
        (1_842_467, 1024, 8, torch.bfloat16),
    ):
        expected = tokens * (width * dtype.itemsize + top_k * 36)
        assert calibrate.ExpertBank.device_bytes(
            tokens=tokens, width=width, top_k=top_k, input_dtype=dtype) == expected


def test_expert_bank_device_bytes_bounds_actual_storage_peak():
    """ExpertBank.device_bytes strictly bounds actual peak tensor storage on single and multi-tranche panels."""
    cases = [
        dict(tokens=512, width=64, experts=64, top_k=4, prior_weight=256, dtype=torch.bfloat16, tranches=None),
        dict(tokens=1024, width=64, experts=128, top_k=4, prior_weight=512, dtype=torch.bfloat16, tranches=None),
        dict(tokens=512, width=64, experts=128, top_k=4, prior_weight=512, dtype=torch.float32, tranches=None),
        dict(tokens=1024, width=64, experts=128, top_k=4, prior_weight=512, dtype=torch.bfloat16,
             tranches={"A": 200, "B": 200, "C": 200, "D": 200, "E": 224}),
        dict(tokens=64, width=32, experts=32, top_k=4, prior_weight=64, dtype=torch.bfloat16,
             tranches={"A": 16, "B": 16, "C": 16, "D": 16}),
    ]
    g = torch.Generator().manual_seed(1164)
    for case in cases:
        tokens, width, experts = case["tokens"], case["width"], case["experts"]
        top_k, prior_weight, dtype, tranches = case["top_k"], case["prior_weight"], case["dtype"], case["tranches"]
        hidden = torch.randn(tokens, width, generator=g, dtype=dtype)
        ids = torch.arange(top_k, dtype=torch.int32).unsqueeze(0).expand(tokens, top_k).contiguous()
        gamma = torch.full((tokens, top_k), 1.0 / top_k, dtype=torch.float32)

        tracker = _PeakStorageMode(ignore=(hidden, ids, gamma))
        with tracker:
            calibrate.ExpertBank([(hidden, ids, gamma)], tokens=tokens, width=width, experts=experts,
                                 top_k=top_k, device="cpu", input_dtype=dtype, prior_weight=prior_weight,
                                 tranches=tranches)
        budget = calibrate.ExpertBank.device_bytes(tokens=tokens, width=width, top_k=top_k, input_dtype=dtype)
        assert budget >= tracker.peak, (case, budget, tracker.peak)


def _full_fp64_combine_reference(h_nat, n, h_prior, prior_count, *, width, prior_weight_rows,
                                 weighted=True, w_nat=0.0, identity_rows=0):
    """Unoptimized full-[W, W] FP64 reference for bit-exact validation of tiled smooth Bayesian combine."""
    eff_n = n if (n > 0 and (not weighted or w_nat > 0.0)) else 0
    prior_scale = float(prior_weight_rows) / prior_count if prior_weight_rows else 0.0
    rescued = False
    if prior_weight_rows == 0:
        combined = h_nat.clone() if eff_n else torch.zeros((width, width), dtype=torch.float32)
    elif eff_n == 0:
        combined = (h_prior.clone() if prior_weight_rows == prior_count
                    else (h_prior.double() * prior_scale).float())
    elif not weighted:
        combined = (h_nat.double() + h_prior.double() * prior_scale).float()
    else:
        scale = (float(w_nat) / n) * prior_scale
        diag_mean = float((h_nat.diagonal().double() + h_prior.diagonal().double() * scale).mean().item()) / (
            n + prior_weight_rows)
        prior_diag_mean = float(h_prior.diagonal().double().mean().item()) / prior_count
        if diag_mean < 1e-20 and prior_diag_mean >= 1e-20:
            inv_scale = float(n) / float(w_nat)
            if np.isfinite(inv_scale):
                unit_nat = h_nat.double() * inv_scale
                if bool(torch.isfinite(unit_nat).all()):
                    rescued = True
                    combined = (unit_nat + (h_prior.double() if prior_scale == 1.0 else h_prior.double() * prior_scale)).float()
                else:
                    eff_n = 0
                    combined = (h_prior.clone() if prior_weight_rows == prior_count
                                else (h_prior.double() * prior_scale).float())
            else:
                eff_n = 0
                combined = (h_prior.clone() if prior_weight_rows == prior_count
                            else (h_prior.double() * prior_scale).float())
        else:
            combined = (h_nat.double() + (h_prior.double() if scale == 1.0 else h_prior.double() * scale)).float()
    if identity_rows:
        identity_scale = (float(w_nat) / n) if (weighted and eff_n > 0 and not rescued) else 1.0
        combined.diagonal().add_(float(identity_rows) * identity_scale)
    return combined, eff_n + prior_weight_rows + identity_rows


def test_combine_expert_hessians_tiled_blend_is_bit_identical_to_full_fp64():
    """Bounded tiled FP64 smooth Bayesian blend matches a full-FP64 reference bit-for-bit across widths,
    prior scales, identity_rows scaling, rescue probes, and shared H_all immutability (mutate_prior=False)."""
    assert calibrate.hessian_blend_scratch_bytes(4096) == 8 << 20
    g = torch.Generator().manual_seed(2026)
    for width in (1, 37, calibrate.HESSIAN_BLEND_TILE_ROWS, calibrate.HESSIAN_BLEND_TILE_ROWS + 3, 300):
        a_nat = torch.randn(40, width, generator=g)
        a_prior = torch.randn(200, width, generator=g)
        h_nat = (a_nat.T @ a_nat).float()
        h_prior = (a_prior.T @ a_prior).float()
        h_tiny = h_nat * 1e-24  # diag_mean ~ 1e-22 -> triggers < 1e-20 rescue
        alpha = 64
        cases = [
            # (h_nat, n, h_prior, prior_count, prior_weight_rows, weighted, w_nat, identity_rows)
            (h_nat, 40, h_prior, 200, alpha, False, 0.0, 0),
            (h_nat, 40, h_prior, 200, alpha, False, 0.0, 7),
            (h_nat, 40, h_prior, 200, alpha, True, 0.73, 0),
            (h_nat, 40, h_prior, 200, alpha, True, 0.73, 11),
            (h_nat, 40, h_prior, 200, 200, True, 0.73, 0),          # prior_weight_rows == prior_count
            (None, 0, h_prior, 200, alpha, True, 0.0, 0),
            (None, 0, h_prior, 200, 200, True, 0.0, 0),             # n=0, prior_scale=1.0
            (None, 0, h_prior, 200, alpha, True, 0.0, 5),
            (h_nat, 40, None, 0, 0, True, 0.73, 3),
            (None, 0, None, 0, 0, True, 0.0, 19),
            (torch.zeros_like(h_nat), 40, h_prior, 200, alpha, True, 0.0, 0),
            (torch.zeros_like(h_nat), 40, h_prior, 200, alpha, True, 0.0, 4),
            # Underflow rescue -> unit-weight normalized blend (n / w_nat) * H_nat + (alpha / prior_count) * H_prior
            (h_tiny, 40, h_prior, 200, alpha, True, 40 * 1e-24, 0),
            (h_tiny, 40, h_prior, 200, alpha, True, 40 * 1e-24, 9),
            # Underflow rescue where inv_scale * h_nat overflows FP64 -> fallback to prior_only (count = alpha + ident)
            (h_tiny * 1e12, 40, h_prior, 200, alpha, True, 1e-305, 0),
            # Underflow rescue with subnormal w_nat (inv_scale == inf) -> fallback to prior_only
            (h_tiny, 40, h_prior, 200, alpha, True, 1e-320, 2),
        ]
        if width >= 2:
            h_tiny_nan = h_tiny.clone()
            h_tiny_nan[0, 1] = float("nan")
            h_tiny_ninf = h_tiny.clone()
            h_tiny_ninf[0, 1] = -float("inf")
            cases.extend([
                (h_tiny_nan, 40, h_prior, 200, alpha, True, 40 * 1e-24, 0),
                (h_tiny_ninf, 40, h_prior, 200, alpha, True, 40 * 1e-24, 0),
            ])
        budget = calibrate.hessian_blend_scratch_bytes(width)
        for nat_src, n, prior_src, p_cnt, p_wt, weighted, w_nat, ident in cases:
            expected, expected_count = _full_fp64_combine_reference(
                nat_src, n, prior_src, p_cnt, width=width, prior_weight_rows=p_wt,
                weighted=weighted, w_nat=w_nat, identity_rows=ident)
            # 1. Out-of-place: matches bit-for-bit, never mutates or aliases inputs, bounds scratch strictly.
            nat_copy = None if nat_src is None else nat_src.clone()
            prior_copy = None if prior_src is None else prior_src.clone()
            oop_tracker = _PeakStorageMode(ignore=tuple(t for t in (nat_copy, prior_copy) if t is not None))
            with oop_tracker:
                out = calibrate.combine_expert_hessians(
                    nat_copy, n, prior_copy, p_cnt, width=width, device="cpu",
                    prior_weight_rows=p_wt, weighted=weighted, w_nat=w_nat, identity_rows=ident,
                    in_place=False, mutate_prior=False)
            assert same_bits(out["H"], expected)
            assert out["count"] == expected_count and out["identity_rows"] == ident and out["finalized"] is False
            assert oop_tracker.peak <= out["H"].nbytes + budget, (width, n, p_cnt, p_wt, oop_tracker.peak, budget)
            if nat_src is not None:
                assert same_bits(nat_copy, nat_src) and out["H"].data_ptr() != nat_copy.data_ptr()
            if prior_src is not None:
                assert same_bits(prior_copy, prior_src) and out["H"].data_ptr() != prior_copy.data_ptr()

            # 2. In-place with mutate_prior=False (shared H_all contract!): NEVER mutates or aliases h_prior!
            nat_ip = None if nat_src is None else nat_src.clone()
            prior_ro = None if prior_src is None else prior_src.clone()
            ip_tracker = _PeakStorageMode(ignore=tuple(t for t in (nat_ip, prior_ro) if t is not None))
            with ip_tracker:
                out_ro = calibrate.combine_expert_hessians(
                    nat_ip, n, prior_ro, p_cnt, width=width, device="cpu",
                    prior_weight_rows=p_wt, weighted=weighted, w_nat=w_nat, identity_rows=ident,
                    in_place=True, mutate_prior=False)
            assert same_bits(out_ro["H"], expected) and out_ro["count"] == expected_count
            if prior_src is not None:
                assert same_bits(prior_ro, prior_src)
                assert out_ro["H"].data_ptr() != prior_ro.data_ptr()
            if nat_ip is not None:
                assert ip_tracker.peak <= budget, (width, n, p_cnt, p_wt, ip_tracker.peak, budget)
                assert out_ro["H"].data_ptr() == nat_ip.data_ptr()
            else:
                assert ip_tracker.peak <= out_ro["H"].nbytes + budget

            # 3. In-place with mutate_prior=True (owned stage-1 A_down contract): reuses h_prior when h_nat is None.
            nat_mp = None if nat_src is None else nat_src.clone()
            prior_mp = None if prior_src is None else prior_src.clone()
            mp_tracker = _PeakStorageMode(ignore=tuple(t for t in (nat_mp, prior_mp) if t is not None))
            with mp_tracker:
                out_mp = calibrate.combine_expert_hessians(
                    nat_mp, n, prior_mp, p_cnt, width=width, device="cpu",
                    prior_weight_rows=p_wt, weighted=weighted, w_nat=w_nat, identity_rows=ident,
                    in_place=True, mutate_prior=True)
            assert same_bits(out_mp["H"], expected) and out_mp["count"] == expected_count
            if nat_mp is not None or prior_mp is not None:
                assert mp_tracker.peak <= budget, (width, n, p_cnt, p_wt, mp_tracker.peak, budget)
            if nat_mp is None and prior_mp is not None:
                assert out_mp["H"].data_ptr() == prior_mp.data_ptr()

    # Nonfinite values fail closed.
    bad = torch.zeros((32, 32), dtype=torch.float32)
    bad[5, 7] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        calibrate.combine_expert_hessians(bad, 10, torch.eye(32), 10, width=32, device="cpu",
                                          prior_weight_rows=10, weighted=False)
    huge_diag = torch.zeros((32, 32), dtype=torch.float32)
    huge_diag[3, 3] = float("inf")
    with pytest.raises(ValueError, match="nonfinite"):
        calibrate.combine_expert_hessians(huge_diag, 10, None, 0, width=32, device="cpu",
                                          prior_weight_rows=0, weighted=False, identity_rows=5)

    # Strict bounded scratch check on W=300 (zero slack above hessian_blend_scratch_bytes, well below full [W, W] FP64).
    width = 300
    nat = torch.randn(width, width, generator=g).float()
    prior = torch.randn(width, width, generator=g).float()
    tracker = _PeakStorageMode(ignore=(nat, prior))
    with tracker:
        calibrate.combine_expert_hessians(nat, 40, prior, 200, width=width, device="cpu",
                                          prior_weight_rows=64, weighted=True, w_nat=0.5,
                                          identity_rows=7, in_place=True, mutate_prior=False)
    full_fp64 = width * width * 8
    assert tracker.peak <= calibrate.hessian_blend_scratch_bytes(width) < full_fp64


def test_smooth_bayesian_shrinkage_eliminates_cliff_swamping_and_small_g_identity_swamping():
    """Verify smooth Bayesian shrinkage across n=0, n<alpha, n==alpha (exact 50/50), n>alpha (zero cliff),
    zero unweighted swamping, shared H_all immutability, and small-g identity_rows scaling."""
    from mcq import predict
    g = torch.Generator().manual_seed(99)
    dim = 32
    alpha = 2 * dim  # 64
    prior_count = 400

    # 1. Exact 50/50 at n == alpha on orthogonal subspaces with small g = 0.12 (mean(g) = 0.12):
    a_nat = torch.zeros(alpha, dim)
    a_nat[:, :16] = torch.randn(alpha, 16, generator=g)
    a_prior = torch.zeros(prior_count, dim)
    a_prior[:, 16:] = torch.randn(prior_count, 16, generator=g)
    gamma_nat = torch.full((alpha,), 0.12, dtype=torch.float32)
    w_nat = float(gamma_nat.sum(dtype=torch.float64).item())

    acc_nat = CONTRACT.accumulator(dim, "cpu")
    acc_nat.add(a_nat * gamma_nat.clamp_min(0.0).sqrt()[:, None])
    h_nat = acc_nat.snapshot()
    acc_prior = CONTRACT.accumulator(dim, "cpu")
    acc_prior.add(a_prior)
    h_prior = acc_prior.snapshot()
    h_prior_snap = h_prior.clone()

    raw = calibrate.combine_expert_hessians(h_nat, alpha, h_prior, prior_count, width=dim, device="cpu",
                                            prior_weight_rows=alpha, weighted=True, w_nat=w_nat,
                                            in_place=False, mutate_prior=False)
    assert same_bits(h_prior, h_prior_snap)
    assert raw["count"] == 2 * alpha and raw["identity_rows"] == 0
    expected_mean = (w_nat / alpha) * (0.5 * (h_nat.double() / w_nat) + 0.5 * (h_prior.double() / prior_count))
    torch.testing.assert_close(raw["H"].double() / raw["count"], expected_mean, rtol=1e-6, atol=1e-7)
    nat_energy = float(raw["H"][:16, :16].trace())
    prior_energy = float(raw["H"][16:, 16:].trace())
    nat_unit = float(a_nat.double().square().sum()) / alpha
    prior_unit = float(a_prior.double().square().sum()) / prior_count
    assert (nat_energy / prior_energy) == pytest.approx(nat_unit / prior_unit, rel=1e-5)
    weight = torch.randn(dim, dim, generator=g) / 4
    warm_energy = predict.output_energy(weight, dict(H=h_nat, count=alpha, identity_rows=0, finalized=False))
    blended_energy = predict.output_energy(weight, raw)
    assert 0.3 < blended_energy / warm_energy < 3.0  # preserves natural O(gamma) scale!

    # 2. Zero cutoff cliff across n = alpha - 1, alpha, alpha + 1, and smooth convergence as n >> alpha:
    n_max = 16 * alpha
    a_seq = torch.randn(n_max, dim, generator=g)
    g_const = 0.25
    h_prior_big = (a_seq[:prior_count].double().T @ a_seq[:prior_count].double()).float()
    prior_cov = h_prior_big.double() / prior_count
    prev_cov = None
    for n_cur in (0, 1, alpha - 1, alpha, alpha + 1, 4 * alpha, n_max):
        if n_cur == 0:
            h_n, w_n, nat_cov = None, 0.0, None
        else:
            x_n = a_seq[:n_cur]
            s_const = g_const ** 0.5
            h_n = ((x_n * s_const).double().T @ (x_n * s_const).double()).float()
            w_n = float(n_cur) * g_const
            nat_cov = h_n.double() / w_n
        res = calibrate.combine_expert_hessians(h_n, n_cur, h_prior_big, prior_count, width=dim, device="cpu",
                                                prior_weight_rows=alpha, weighted=True, w_nat=w_n,
                                                in_place=True, mutate_prior=False)
        assert same_bits(h_prior_big, (a_seq[:prior_count].double().T @ a_seq[:prior_count].double()).float())
        assert res["H"].data_ptr() != h_prior_big.data_ptr()
        assert res["count"] == n_cur + alpha
        cov = res["H"].double() / res["count"]
        if n_cur == 0:
            torch.testing.assert_close(cov, prior_cov, rtol=1e-6, atol=1e-7)
        else:
            weight_nat = n_cur / (n_cur + alpha)
            weight_pri = alpha / (n_cur + alpha)
            expected_cov = g_const * (weight_nat * nat_cov + weight_pri * prior_cov)
            torch.testing.assert_close(cov, expected_cov, rtol=1e-5, atol=1e-6)
        if n_cur in (alpha, alpha + 1):
            # Continuous transition across alpha-1 -> alpha -> alpha+1 (no cliff!).
            rel_step = float((cov - prev_cov).norm() / cov.norm())
            assert rel_step < 0.05
        prev_cov = cov

    # 3. Small g (g = 1/64, w_nat/n = 1/64) with identity_rows > 0 scales diagonal guard by w_nat/n
    # so identity_rows does NOT swamp H_nat by 64x; rescue / n==0 / w_nat==0 / unweighted keep 1.0!
    n_id = 16
    p_cnt_small = 20
    id_rows = alpha - p_cnt_small  # 44
    g_small = 1.0 / 64.0
    w_small = float(n_id) * g_small
    x_unit = torch.randn(n_id, dim, generator=g)
    h_nat_small = ((x_unit * (g_small ** 0.5)).double().T @ (x_unit * (g_small ** 0.5)).double()).float()
    x_pri_small = torch.randn(p_cnt_small, dim, generator=g)
    h_pri_small = (x_pri_small.double().T @ x_pri_small.double()).float()
    raw_id = calibrate.combine_expert_hessians(
        h_nat_small, n_id, h_pri_small, p_cnt_small, width=dim, device="cpu",
        prior_weight_rows=p_cnt_small, weighted=True, w_nat=w_small, identity_rows=id_rows)
    expected_id = (h_nat_small.double() + g_small * h_pri_small.double()
                   + g_small * id_rows * torch.eye(dim, dtype=torch.float64))
    torch.testing.assert_close(raw_id["H"].double(), expected_id, rtol=1e-6, atol=1e-7)
    # Without w_nat/n scaling on identity_rows, trace would be inflated by ~64x!
    assert float(raw_id["H"].trace()) / (raw_id["count"] * dim) == pytest.approx(g_small, rel=0.3)

    # Rescue mode (g = 1e-24 -> sqrt(g) = 1e-12): promoted to unit weight so identity_rows uses unscaled 1.0.
    g_tiny = 1e-24
    h_nat_tiny = ((x_unit * (g_tiny ** 0.5)).double().T @ (x_unit * (g_tiny ** 0.5)).double()).float()
    raw_rescue = calibrate.combine_expert_hessians(
        h_nat_tiny, n_id, h_pri_small, p_cnt_small, width=dim, device="cpu",
        prior_weight_rows=p_cnt_small, weighted=True, w_nat=float(n_id) * g_tiny, identity_rows=id_rows)
    expected_rescue = ((float(n_id) / (float(n_id) * g_tiny)) * h_nat_tiny.double()
                       + h_pri_small.double() + id_rows * torch.eye(dim, dtype=torch.float64))
    torch.testing.assert_close(raw_rescue["H"].double(), expected_rescue, rtol=1e-5, atol=1e-5)

    # n == 0, w_nat == 0, and unweighted all use unscaled identity_rows * 1.0.
    for h_in, n_in, wt_flag, wn_in in (
        (None, 0, True, 0.0),
        (torch.zeros_like(h_nat_small), n_id, True, 0.0),
    ):
        r_fallback = calibrate.combine_expert_hessians(
            h_in, n_in, h_pri_small, p_cnt_small, width=dim, device="cpu",
            prior_weight_rows=p_cnt_small, weighted=wt_flag, w_nat=wn_in, identity_rows=id_rows)
        torch.testing.assert_close(
            r_fallback["H"].double(), h_pri_small.double() + id_rows * torch.eye(dim, dtype=torch.float64),
            rtol=1e-6, atol=1e-7)
        assert r_fallback["count"] == p_cnt_small + id_rows == alpha


def test_dead_expert_zero_natural_encodes_through_real_fitq2_ldlq(monkeypatch):
    """End-to-end n == 0 dead expert (D=128, alpha=256) uses shared H_all (stage 0) and strided A_down
    (stage 1) with 0 identity rows, leaves H_all untouched, and encodes cleanly through Fitq2Codec."""
    from mcq import encode
    monkeypatch.setattr(encode, "FITQ_BEAM", 1)
    tokens, width, inter, experts, top_k = 320, 128, 128, 4, 2
    g = torch.Generator().manual_seed(1164)
    hidden = torch.randn(tokens, width, generator=g).bfloat16()
    logits = torch.randn(tokens, experts, generator=g)
    logits[:, 3] = logits[:, :3].amax(dim=1) - 30.0
    probs = torch.softmax(logits, dim=-1)
    ids = logits[:, :3].topk(top_k, dim=1, sorted=False).indices
    picked = probs.gather(1, ids)
    gamma = (picked / picked.sum(dim=1, keepdim=True)).float()

    bank = calibrate.ExpertBank([(hidden, ids, gamma)], tokens=tokens, width=width, experts=experts,
                                top_k=top_k, device="cpu", input_dtype=torch.bfloat16)
    assert bank.prior_weight == 2 * width == 256
    receipt = list(bank.receipts())[3]
    assert (receipt["natural_rows"], receipt["prior_rows"], receipt["identity_rows"], receipt["effective_rows"]) == (
        0, 256, 0, 256)

    w_gate = (torch.randn(inter, width, generator=g) / 8).bfloat16()
    w_up = (torch.randn(inter, width, generator=g) / 8).bfloat16()
    w_down = (torch.randn(width, inter, generator=g) / 8).bfloat16()
    weights = {3: dict(gate_proj=w_gate, up_proj=w_up, down_proj=w_down)}

    class SwiGLUMath:
        intermediate = inter
        def name(self, e, p): return f"layer.0.mlp.experts.{e}.{p}"
        def capture(self, stage, chunk, w, gam, ws):
            scale = gam.clamp_min(0.0).sqrt()[:, None]
            if stage == 0:
                return chunk * scale
            x = chunk.bfloat16()
            act = torch.nn.functional.silu(x @ w["gate_proj"].T) * (x @ w["up_proj"].T)
            return act.float() * scale

    spec = calibrate.ExpertSpec(count=experts, top_k=top_k, width=width, group_size=4,
                                stages=(("gate_proj", "up_proj"), ("down_proj",)),
                                input_dtype=torch.bfloat16, chunk_rows=64)
    buffers = encode.GatherBuffers.allocate(spec, "cpu")
    shared_h_all, shared_count = calibrate.global_input_hessian(bank.inputs, contract=CONTRACT)
    shared_snap = shared_h_all.clone()
    prior_indices = calibrate.uniform_prior_indices(tokens, calibrate.prior_samples(CONTRACT), bank.inputs.device)
    codec = encode.Fitq2Codec()
    for stage, parts in enumerate(spec.stages):
        raw = encode.capture_stage(
            bank, [3], weights, stage, parts, math=SwiGLUMath(), contract=CONTRACT,
            buffers=buffers, workspace=None,
            shared_prior=(shared_h_all, shared_count) if stage == 0 else None,
            prior_indices=prior_indices if stage > 0 else None)[3]
        assert raw["count"] == 256 and raw["identity_rows"] == 0
        if stage == 0:
            assert same_bits(shared_h_all, shared_snap) and raw["H"].data_ptr() != shared_h_all.data_ptr()
        assert float(raw["H"].diagonal().mean()) / raw["count"] > 1e-4
        packed, record = codec.encode(weights[3][parts[0]], raw, 4, "cpu", name=SwiGLUMath().name(3, parts[0]))
        assert record["quantizer_path"] == "hessian_ldlq" and record["hessian_metric_status"] == "ok"
        assert record["hessian_sample_count"] == 256 and record["identity_rows"] == 0
        assert 0.0 <= record["hessian_weighted_relative_error"] < 0.05
        assert "streams" in packed


def test_curve_store_v5_refuses_legacy_schemas_and_corrupt_prior_metadata(tmp_path):
    from mcq import curve, journal as journaling
    assert curve.CurveStore.schema == "mcq-panel-curve-v5"
    for legacy_schema in ("mcq-panel-curve-v1", "mcq-panel-curve-v2", "mcq-panel-curve-v3", "mcq-panel-curve-v4"):
        sub = tmp_path / legacy_schema
        store = curve.CurveStore(sub / "curve")
        journal = journaling.Journal(sub / "journal", store.root, dict(test=legacy_schema), store.files)
        store.resume(journal, CONTRACT)
        legacy_index = dict(schema=legacy_schema, panel="p", contract=CONTRACT.identity(),
                            lengths=dict(A=1), variants=["A"], modules={}, groups={}, stage0_prior={})
        journal.seal("layer-00", dict(curve=dict(index=legacy_index, checksum=journaling.digest(legacy_index))))
        with pytest.raises(journaling.IdentityMismatch, match="curve schema or numeric contract differs"):
            store.index("layer-00")
        journal.close()

    # Legacy v2, v3, and v4 (g^2) contracts inside a v5-schema CurveStore also fail closed.
    for tag, legacy_contract in (
        ("v2-contract", {k: v for k, v in CONTRACT.identity().items()
                         if k not in ("expert_weighting", "expert_prior_samples")}
         | dict(row_order="natural-corpus-then-margin-top-deficit-v2",
                hessian_blend="normalized-sample-fraction-v2")),
        ("v3-contract", {k: v for k, v in CONTRACT.identity().items() if k != "expert_prior_samples"}
         | dict(row_order="natural-corpus-then-margin-top-deficit-v2",
                hessian_blend="normalized-sample-fraction-all-stages-v3",
                expert_weighting="native-gamma-sq-all-stages-v1")),
        ("v4-g2-contract", CONTRACT.identity()
         | dict(hessian_blend="smooth-bayesian-global-prior-all-stages-v4",
                expert_weighting="native-gamma-sq-all-stages-v1")),
    ):
        sub_c = tmp_path / tag
        store_c = curve.CurveStore(sub_c / "curve")
        journal_c = journaling.Journal(sub_c / "journal", store_c.root, dict(test=tag), store_c.files)
        store_c.resume(journal_c, CONTRACT)
        bad_contract_index = dict(schema=curve.CurveStore.schema, panel="p", contract=legacy_contract,
                                  lengths=dict(A=1), variants=["A"], modules={}, groups={}, stage0_prior={})
        journal_c.seal("layer-00", dict(curve=dict(index=bad_contract_index,
                                                   checksum=journaling.digest(bad_contract_index))))
        with pytest.raises(journaling.IdentityMismatch, match="curve schema or numeric contract differs"):
            store_c.index("layer-00")
        journal_c.close()

        # Legacy v2/v3/v4 (g^2) journals also fail closed on v5 resume.
        old_id = journaling.numeric_identity(
            source=dict(repo="test"), corpus="c", recipe=dict(adapter="synthetic"), fork_pin=dict(rev="1"),
            numeric_files=[], contract=legacy_contract)
        new_id = journaling.numeric_identity(
            source=dict(repo="test"), corpus="c", recipe=dict(adapter="synthetic"), fork_pin=dict(rev="1"),
            numeric_files=[], contract=CONTRACT.identity())
        jdir = tmp_path / f"journal-{tag}"
        j_old = journaling.Journal(jdir / "journal", jdir / "output", old_id, [])
        j_old.close()
        with pytest.raises(journaling.IdentityMismatch, match="different numeric identity"):
            journaling.Journal(jdir / "journal", jdir / "output", new_id, [])

    # Unweighted routed group or bad prior metadata in v5 CurveStore fails closed in finish() and raw().
    sub_u = tmp_path / "unweighted-v5"
    store_u = curve.CurveStore(sub_u / "curve")
    journal_u = journaling.Journal(sub_u / "journal", store_u.root, dict(test="unweighted"), store_u.files)
    store_u.resume(journal_u, CONTRACT)
    h = torch.eye(4, dtype=torch.float32)
    routes = (torch.arange(4, dtype=torch.int64), torch.ones(4, dtype=torch.float32))
    store_u.slice("layer-00", {"e0.gate_proj": None}, "A", h, 4, routes)
    store_u.set_stage0_prior("A", h, 4)
    store_u.set_routed_meta({"e0.gate_proj": None}, stage=0, prior_weight_rows=8, weighted=False)
    with pytest.raises(ValueError, match="incomplete or unweighted curve routed metadata"):
        store_u.finish({"e0.gate_proj"}, dict(A=4), ("A",), "p")
    corrupt_index = dict(schema=curve.CurveStore.schema, panel="p", contract=CONTRACT.identity(),
                         lengths=dict(A=4), variants=["A"], modules={"e0.gate_proj": "e0.gate_proj"},
                         groups=store_u.groups, stage0_prior=store_u.stage0_prior)
    journal_u.seal("layer-00", dict(curve=dict(index=corrupt_index, checksum=journaling.digest(corrupt_index))))
    with pytest.raises(journaling.JournalCorrupt, match="routed curve group must be route-weighted"):
        store_u.raw("layer-00", "e0.gate_proj", "A")
    journal_u.close()

    # Tampered prior_weight_rows or legacy weight_sq_sum without weight_sum fails closed in raw().
    sub_p = tmp_path / "tampered-prior"
    store_p = curve.CurveStore(sub_p / "curve")
    journal_p = journaling.Journal(sub_p / "journal", store_p.root, dict(test="tampered"), store_p.files)
    store_p.resume(journal_p, CONTRACT)
    store_p.slice("layer-00", {"e0.gate_proj": None}, "A", h, 4, routes)
    store_p.set_routed_meta({"e0.gate_proj": None}, stage=0, prior_weight_rows=99, weighted=True)
    bad_alpha_index = dict(schema=curve.CurveStore.schema, panel="p", contract=CONTRACT.identity(),
                           lengths=dict(A=4), variants=["A"], modules={"e0.gate_proj": "e0.gate_proj"},
                           groups=store_p.groups, stage0_prior={})
    journal_p.seal("layer-00", dict(curve=dict(index=bad_alpha_index, checksum=journaling.digest(bad_alpha_index))))
    with pytest.raises(journaling.JournalCorrupt, match="curve prior weight differs"):
        store_p.raw("layer-00", "e0.gate_proj", "A")
    journal_p.close()

    sub_w = tmp_path / "legacy-weight-sq"
    store_w = curve.CurveStore(sub_w / "curve")
    journal_w = journaling.Journal(sub_w / "journal", store_w.root, dict(test="legacy-weight-sq"), store_w.files)
    store_w.resume(journal_w, CONTRACT)
    store_w.slice("layer-00", {"e0.gate_proj": None}, "A", h, 4, routes)
    store_w.set_stage0_prior("A", h, 4)
    store_w.set_routed_meta({"e0.gate_proj": None}, stage=0, prior_weight_rows=8, weighted=True)
    store_w.groups["e0.gate_proj"]["slices"]["A"]["weight_sq_sum"] = store_w.groups["e0.gate_proj"]["slices"]["A"].pop("weight_sum")
    bad_wt_index = dict(schema=curve.CurveStore.schema, panel="p", contract=CONTRACT.identity(),
                        lengths=dict(A=4), variants=["A"], modules={"e0.gate_proj": "e0.gate_proj"},
                        groups=store_w.groups, stage0_prior=store_w.stage0_prior)
    journal_w.seal("layer-00", dict(curve=dict(index=bad_wt_index, checksum=journaling.digest(bad_wt_index))))
    with pytest.raises(journaling.JournalCorrupt, match="missing linear weight_sum"):
        store_w.raw("layer-00", "e0.gate_proj", "A")
    journal_w.close()


def test_causal_pass_uses_default_2d_prior_end_to_end(tmp_path):
    """Tiny-model CausalPass with default NumericContract (min_expert_rows=None) applies smooth alpha=2*D=64 with 0 identity rows."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import mcq_synthetic as synthetic
    from mcq import journal as journaling, source as sourcing

    snapshot = synthetic.write_snapshot(tmp_path / "snapshot")
    source = sourcing.SnapshotSource(snapshot)
    adapter = synthetic.Adapter(source)
    codec = synthetic.Codec()
    assert CONTRACT.min_expert_rows is None and CONTRACT.prior_rows(synthetic.HIDDEN) == 2 * synthetic.HIDDEN == 64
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
        assert all(prior == 64 and ident == 0 for _, prior, ident in rows)
        assert all(nat + prior == nat + 64 for nat, prior, _ in rows)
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


def test_stage0_and_stage1_smooth_global_prior_analytical_oracle_across_adapters(monkeypatch):
    """Exact analytical FP64 oracle for smooth Bayesian shrinkage across gated SwiGLU
    (GLM Flash, Qwen4 MoE, Ling3) and ungated MoE adapters across n=0, 0<n<alpha, n==alpha
    (exact 50/50!), and n>alpha (zero cliff) on BOTH stage 0 (shared read-only H_all, immutability
    verified!) and stage 1 (strided A_down with both N <= prior_samples and N > prior_samples)."""
    from mcq import encode
    from mcq.adapters import glm5_flash, ling3, qwen4_moe

    width, inter, experts, top_k = 32, 24, 6, 2
    alpha0, alpha1 = 2 * width, 2 * inter  # 64, 48
    tokens = 240
    g = torch.Generator().manual_seed(1164)

    # Construct routing covering every regime:
    # - expert 0: n >> alpha0 (warm)
    # - expert 1: n == alpha0 (exact 50/50 on stage 0!)
    # - expert 2: 0 < n < alpha0 (cold: n = 10)
    # - expert 3: 0 < n < alpha0 (cold: n = 20)
    # - expert 4: n == 0 (dead)
    # - expert 5: n > alpha0 (warm)
    ids = torch.empty((tokens, top_k), dtype=torch.int32)
    for t in range(tokens):
        if t < 10:
            ids[t] = torch.tensor([2, 0], dtype=torch.int32)
        elif t < 30:
            ids[t] = torch.tensor([3, 0], dtype=torch.int32)
        elif t < 30 + alpha0:
            ids[t] = torch.tensor([1, 0], dtype=torch.int32)
        else:
            ids[t] = torch.tensor([0, 5], dtype=torch.int32)
    # Strongly non-uniform routing weights spanning [0.05, 2.5].
    gamma = torch.rand((tokens, top_k), generator=g, dtype=torch.float32) * 2.45 + 0.05

    class UngatedMath:
        intermediate = inter
        def workspace(self, device):
            return torch.empty((128, width), dtype=torch.float32, device=device)
        def name(self, e, p): return f"ungated.experts.{e}.{p}"
        def capture(self, stage, chunk, w, gam, ws):
            scale = gam.clamp_min(0.0).sqrt()[:, None]
            if stage == 0:
                out = ws[:len(chunk)]
                torch.mul(chunk, scale, out=out)
                return out
            act = torch.relu(chunk.bfloat16() @ w["up_proj"].T).square().float()
            return act * scale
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
            [(hidden, ids, gamma)], tokens=tokens, width=width, experts=experts,
            top_k=top_k, device="cpu", input_dtype=input_dtype, prior_weight=alpha0)
        spec = calibrate.ExpertSpec(
            count=experts, top_k=top_k, width=width, group_size=experts,
            stages=stages, input_dtype=input_dtype, chunk_rows=64)
        weights = make_weights(kind)
        buffers = encode.GatherBuffers.allocate(spec, "cpu")
        workspace = make_ws()

        # 1. Verify capture(0/1) never mutate caller's chunk or gamma, apply sqrt(clamp_min(gamma, 0)),
        #    and workspace reuse has zero aliasing across all ops.
        probe_x = hidden[:17].float()
        probe_snap = probe_x.clone()
        probe_g = gamma[:17, 0]
        probe_g_snap = probe_g.clone()
        c0 = math.capture(0, probe_x, weights[0], probe_g, workspace).clone()
        assert same_bits(probe_x, probe_snap) and same_bits(probe_g, probe_g_snap), kind
        assert same_bits(c0, probe_x * probe_g.clamp_min(0.0).sqrt()[:, None]), kind
        assert not torch.allclose(c0, probe_x * probe_g[:, None]), kind
        c1 = math.capture(1, probe_x, weights[0], probe_g, workspace).clone()
        assert same_bits(probe_g, probe_g_snap), kind
        fwd_reused = math.forward(probe_x, weights[0], workspace).clone()
        fwd_fresh = math.forward(probe_x, weights[0], make_ws()).clone()
        assert same_bits(fwd_reused, fwd_fresh), kind
        c1_fresh = math.capture(1, probe_x, weights[0], probe_g, make_ws()).clone()
        assert same_bits(c1, c1_fresh), kind
        # Negative gamma clamps cleanly to zero without NaN or mutating gamma.
        neg_g = torch.tensor([-0.5, 0.0, 0.25, 1.0], dtype=torch.float32)
        neg_g_snap = neg_g.clone()
        c0_neg = math.capture(0, probe_x[:4], weights[0], neg_g, workspace).clone()
        c1_neg = math.capture(1, probe_x[:4], weights[0], neg_g, workspace).clone()
        assert same_bits(neg_g, neg_g_snap), kind
        assert bool(torch.isfinite(c0_neg).all()) and bool(torch.isfinite(c1_neg).all()), kind
        assert torch.equal(c0_neg[:2], torch.zeros_like(c0_neg[:2])), kind
        assert torch.equal(c1_neg[:2], torch.zeros_like(c1_neg[:2])), kind
        assert same_bits(c0_neg[2], probe_x[2] * 0.5) and same_bits(c0_neg[3], probe_x[3]), kind

        # 2. Test BOTH N <= expert_prior_samples (full corpus) and N > expert_prior_samples (strided A_down).
        for prior_cap in (32_768, 96):
            contract = calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10",
                                                 expert_prior_samples=prior_cap)
            shared_h_all, shared_count = calibrate.global_input_hessian(bank.inputs, contract=contract)
            shared_snap = shared_h_all.clone()
            prior_indices = calibrate.uniform_prior_indices(tokens, prior_cap, bank.inputs.device)

            stage0 = encode.capture_stage(bank, list(range(experts)), weights, 0, stages[0],
                                          math=math, contract=contract, buffers=buffers, workspace=workspace,
                                          shared_prior=(shared_h_all, shared_count))
            # Shared H_all is byte-identical and never aliased across all 6 experts (including dead expert 4!).
            assert same_bits(shared_h_all, shared_snap), kind
            for e in range(experts):
                assert stage0[e]["H"].data_ptr() != shared_h_all.data_ptr(), (kind, e)

            stage1 = encode.capture_stage(bank, list(range(experts)), weights, 1, stages[1],
                                          math=math, contract=contract, buffers=buffers, workspace=workspace,
                                          prior_indices=prior_indices)

            x_all_f64 = hidden.float().double()
            h_all_f64 = x_all_f64.T @ x_all_f64
            x_prior = hidden[prior_indices].float()
            p_count1 = len(prior_indices)

            for e in range(experts):
                nat_rows, nat_gamma = bank.natural(e)
                n = len(nat_rows)
                x_nat = hidden[nat_rows].float()
                w_nat = float(nat_gamma.sum(dtype=torch.float64).item()) if n else 0.0

                # Stage 0 exact FP64 linear-g smooth Bayesian shrinkage oracle:
                h_nat0 = (x_nat.double().T * nat_gamma.double()) @ x_nat.double() if n else None
                oracle0 = ((float(alpha0) / tokens) * h_all_f64 if n == 0
                           else h_nat0 + (w_nat / n) * (float(alpha0) / tokens) * h_all_f64)
                assert stage0[e]["count"] == n + alpha0 and stage0[e]["identity_rows"] == 0
                torch.testing.assert_close(stage0[e]["H"].double(), oracle0, rtol=5e-5, atol=5e-5)

                # Stage 1 exact FP64 linear-g strided A_down smooth Bayesian shrinkage oracle:
                def down_inputs(rows_x):
                    ws_ref = make_ws()
                    return torch.cat([math.down_input(part, weights[e], ws_ref).float().clone()
                                      for part in rows_x.split(64)])
                a_nat = down_inputs(x_nat) if n else None
                a_prior = down_inputs(x_prior)
                h_nat1 = (a_nat.double().T * nat_gamma.double()) @ a_nat.double() if n else None
                h_prior1 = a_prior.double().T @ a_prior.double()
                oracle1 = ((float(alpha1) / p_count1) * h_prior1 if n == 0
                           else h_nat1 + (w_nat / n) * (float(alpha1) / p_count1) * h_prior1)
                assert stage1[e]["count"] == n + alpha1 and stage1[e]["identity_rows"] == 0
                torch.testing.assert_close(stage1[e]["H"].double(), oracle1, rtol=5e-5, atol=5e-5)


def test_stage0_and_stage1_zero_slack_peak_memory_and_workspace_accounting(monkeypatch):
    """Zero-slack TorchDispatchMode proof:
    - GLM Flash, Qwen4 MoE, and Ling3 workspaces match their exact row_bytes budget with zero extra bytes,
      and their stage-0 capture(0, ...) allocates 0 new storage bytes.
    - Stage-0 shared H_all blend AND stage-1 strided A_down capture & blend strictly obey
      hessian_blend_scratch_bytes(width) with zero slack, zero overlapping FP64 accumulators,
      and GatherBuffers.ones slice <= chunk_rows (zero per-expert ones allocation)."""
    from mcq import encode
    from mcq.adapters import glm5_flash, ling3, qwen4_moe

    rows, width, inter = 64, 128, 96
    g = torch.Generator().manual_seed(1164)
    chunk = torch.randn(rows, width, generator=g, dtype=torch.float32)
    gam = torch.rand(rows, generator=g, dtype=torch.float32) + 0.1
    w_bf16 = dict(gate_proj=torch.randn(inter, width, generator=g).bfloat16(),
                  up_proj=torch.randn(inter, width, generator=g).bfloat16(),
                  down_proj=torch.randn(width, inter, generator=g).bfloat16())
    w_f32 = {k: v.float() for k, v in w_bf16.items()}

    # 1. Exact workspace bytes & 0-byte capture(0/1) allocation across all three SwiGLU adapters.
    gam_snap = gam.clone()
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
        assert same_bits(gam, gam_snap)
        assert same_bits(out, chunk * gam.clamp_min(0.0).sqrt()[:, None])
        # Warm _gate_up cache once, then prove capture(1) also allocates 0 bytes on steady-state chunks.
        _ = math.capture(1, chunk, weights, gam, ws)
        cap1_tracker = _PeakStorageMode(ignore=(chunk, gam, ws.scaled_in, ws.fused, ws.activated, ws.scaled,
                                                ws._gate_up, *weights.values()))
        with cap1_tracker:
            out1 = math.capture(1, chunk, weights, gam, ws)
        assert cap1_tracker.peak == 0, (cls_ws, cap1_tracker.peak)
        assert same_bits(gam, gam_snap)
        assert same_bits(out1, math.down_input(chunk, weights, ws).float() * gam.clamp_min(0.0).sqrt()[:, None])

    # 2. Zero-slack blend & capture peak checks on BOTH stage 0 (shared H_all) and stage 1 (strided A_down).
    for w_dim in (128, 131, 300):
        inter_dim = w_dim
        n_tok = 2 * w_dim + 64
        hidden = torch.randn(n_tok, w_dim, generator=g).bfloat16()
        # Expert 0 has 40 natural rows, expert 1 has 0 (dead) -> both tested under zero-slack peak tracking.
        ids = torch.full((n_tok, 1), 2, dtype=torch.int32)
        ids[:40, 0] = 0
        gam_all = torch.rand((n_tok, 1), generator=g, dtype=torch.float32) + 0.1
        bank = calibrate.ExpertBank(
            [(hidden, ids, gam_all)], tokens=n_tok, width=w_dim, experts=3, top_k=1,
            device="cpu", input_dtype=torch.bfloat16)
        spec = calibrate.ExpertSpec(
            count=3, top_k=1, width=w_dim, group_size=3,
            stages=(("gate_proj", "up_proj"), ("down_proj",)),
            input_dtype=torch.bfloat16, chunk_rows=64)
        math = glm5_flash._Experts("p.", w_dim, inter_dim, limit=5.0)
        ws = glm5_flash._Workspace(w_dim, inter_dim, "cpu", rows=64)
        buffers = encode.GatherBuffers.allocate(spec, "cpu")
        weights = {e: dict(gate_proj=torch.randn(inter_dim, w_dim, generator=g).bfloat16(),
                           up_proj=torch.randn(inter_dim, w_dim, generator=g).bfloat16(),
                           down_proj=torch.randn(w_dim, inter_dim, generator=g).bfloat16())
                   for e in (0, 1)}
        shared_h_all, shared_count = calibrate.global_input_hessian(bank.inputs, contract=CONTRACT)
        shared_snap = shared_h_all.clone()
        prior_indices = calibrate.uniform_prior_indices(n_tok, 384, bank.inputs.device)

        blend_peaks = []
        real_combine = calibrate.combine_expert_hessians

        def tracked_combine(h_nat, n, h_prior, p_cnt, **kwargs):
            tracker = _PeakStorageMode(ignore=tuple(t for t in (h_nat, h_prior) if t is not None))
            with tracker:
                res = real_combine(h_nat, n, h_prior, p_cnt, **kwargs)
            blend_peaks.append((kwargs["width"], n, kwargs.get("mutate_prior"), tracker.peak, res["H"].nbytes))
            return res

        common_ignore = (
            bank.inputs, bank.native.rows, bank.native.gamma,
            buffers.gather, buffers.native, buffers.ones,
            ws.scaled_in, ws.fused, ws.activated, ws.scaled,
            shared_h_all, prior_indices,
            *(t for w in weights.values() for t in w.values()))

        with monkeypatch.context() as patch:
            patch.setattr(calibrate, "combine_expert_hessians", tracked_combine)
            outer0 = _PeakStorageMode(ignore=common_ignore)
            with outer0:
                raws0 = encode.capture_stage(bank, [0, 1], weights, 0, ("gate_proj", "up_proj"),
                                             math=math, contract=CONTRACT, buffers=buffers, workspace=ws,
                                             shared_prior=(shared_h_all, shared_count))
            outer1 = _PeakStorageMode(ignore=common_ignore)
            with outer1:
                raws1 = encode.capture_stage(bank, [0, 1], weights, 1, ("down_proj",),
                                             math=math, contract=CONTRACT, buffers=buffers, workspace=ws,
                                             prior_indices=prior_indices)

        assert same_bits(shared_h_all, shared_snap)
        assert len(blend_peaks) == 4
        # Stage 0: expert 0 (n=40) blends in-place into h_nat (<= scratch); expert 1 (n=0) allocates fresh FP32 H + scratch.
        assert blend_peaks[0][3] <= calibrate.hessian_blend_scratch_bytes(w_dim)
        assert blend_peaks[1][3] <= blend_peaks[1][4] + calibrate.hessian_blend_scratch_bytes(w_dim)
        # Stage 1: both experts reuse owned h_nat/h_prior (mutate_prior=True) -> strictly <= scratch!
        assert blend_peaks[2][3] <= calibrate.hessian_blend_scratch_bytes(inter_dim)
        assert blend_peaks[3][3] <= calibrate.hessian_blend_scratch_bytes(inter_dim)
        if w_dim == 300:
            assert blend_peaks[0][3] < w_dim * w_dim * 8
            # Stage 0 never creates a second FP64 accumulator: only 1 H_all (ignored) + 1 live acc + output Hessians!
            assert outer0.peak < 24 * w_dim * w_dim
            # Stage 1 deletes acc_nat BEFORE allocating acc_prior -> never overlaps two FP64 accumulators
            # (two overlapping FP64 accumulators + raws[0] + h_nat + product would exceed 28 * I^2).
            assert outer1.peak < 24 * inter_dim * inter_dim
        assert raws0[0]["count"] == 40 + 2 * w_dim and raws0[1]["count"] == 2 * w_dim
        assert raws1[0]["count"] == 40 + 2 * inter_dim and raws1[1]["count"] == 2 * inter_dim


def test_all_routed_adapters_working_set_admits_on_rtx_and_gb10(tmp_path):
    """Working sets across GLM Flash, Qwen4 MoE, Ling3, and NemoChonk account for shared stage-0 H_all,
    per-worker stage-1 A_down prior, prior indices, and tiled blend scratch, admit cleanly on RTX
    (80% 96 GiB cap) and GB10 (128 GiB unified), while Recipe.load accepts v4 fields and rejects
    legacy v2/v3 contracts and invalid expert_prior_samples."""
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

    # Recipe.load accepts pinned v4 contract fields and rejects legacy v2/v3 / invalid expert_prior_samples.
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
        f'row_order = "{calibrate.ROW_ORDER}"\n'
        f'hessian_blend = "{calibrate.HESSIAN_BLEND}"\n'
        f'expert_weighting = "{calibrate.EXPERT_WEIGHTING}"\n'
        f'expert_prior_samples = {calibrate.PRIOR_SAMPLES}\n',
    ))
    assert ok.contract() == CONTRACT
    for fname, bad_line in (
        ("v2_row.toml", 'row_order = "natural-corpus-then-margin-top-deficit-v2"\n'),
        ("v2_blend.toml", 'hessian_blend = "normalized-sample-fraction-v2"\n'),
        ("v3_blend.toml", 'hessian_blend = "normalized-sample-fraction-all-stages-v3"\n'),
        ("v4_blend.toml", 'hessian_blend = "smooth-bayesian-global-prior-all-stages-v4"\n'),
        ("ew.toml", 'expert_weighting = "down-proj-only"\n'),
        ("v1_ew.toml", 'expert_weighting = "native-gamma-sq-all-stages-v1"\n'),
        ("bad_samples.toml", 'expert_prior_samples = 0\n'),
    ):
        recipe = cli.Recipe.load(write_recipe(tmp_path / fname, bad_line))
        with pytest.raises(ValueError):
            recipe.contract()


def test_core_capture_beats_per_record_and_still_detects_genuine_stall(tmp_path, monkeypatch):
    """Per-record ``journal.beat()`` during ``phase="core"`` keeps long healthy captures (both
    ``forward_only`` stages, tapped ``Capture(hessian=...)`` stages, and ``Capture(rows=...)``)
    from triggering false 600s alerts or 900s stops, while a genuine stall mid-record still alerts
    at ``STALL_SECONDS["core"]`` and stops at ``STOP_SECONDS``."""
    from mcq import journal as journaling

    clock = [1000.0]
    real_time = journaling.time
    monkeypatch.setattr(
        journaling,
        "time",
        SimpleNamespace(
            time=real_time.time,
            monotonic=lambda: clock[0],
            monotonic_ns=real_time.monotonic_ns,
        ),
    )

    records_n = 4
    step_seconds = 250.0  # 4 * 250s = 1000s > STOP_SECONDS (900s) and > STALL_SECONDS["core"] (600s)
    assert records_n * step_seconds > journaling.STOP_SECONDS

    class _StubPrefetcher:
        def stats(self):
            return dict(wait_seconds=0.0, worst_wait_seconds=0.0, bytes_copied=0)

    class _StubCodec:
        name = "stub"

        def supports(self, width):
            return True

        def encode(self, weight, raw, bits, device, *, name=None):
            return (
                dict(w=torch.zeros(1, dtype=torch.uint8)),
                dict(module=name, bits=bits, hessian_weighted_relative_error=0.0),
            )

    class _StubSink:
        def original(self, unit, lease):
            pass

        def core(self, unit, name, packed, metrics):
            pass

        def experts(self, unit, group, packed, metrics):
            pass

    observed = {}
    stall_probes = {}

    class _CoreBeatAdapter:
        def units(self):
            return ["embed", "cycle0-00", "layer-00", "head"]

        def is_forward_only(self, unit):
            return unit == "cycle0-00"

        def read_plan(self, unit):
            return []

        def expert_groups(self, unit):
            return None

        def build(self, unit, tensors, context):
            return None

        def stages(self, module, context):
            unit = context.unit
            if unit == "embed":
                return
            beats = observed.setdefault(unit, [])
            if unit == "cycle0-00":
                for _, rec in context.edge("hidden"):
                    assert journal._progress["phase"] == "core"
                    beats.append(journal._beat)
                    clock[0] += step_seconds
                    assert journal.stall(clock[0]) is None
                    del rec
                return
            if unit == "layer-00":
                acc = context.hessian(8)
                for idx, rec in context.edge("hidden"):
                    assert journal._progress["phase"] == "core"
                    beats.append(journal._beat)
                    acc.add(rec["hidden"])
                    if idx == 1:
                        # Simulate a genuine mid-record hang without calling edge()/beat() again.
                        stall_probes["mid_record_alert"] = journal.stall(
                            journal._beat + journaling.STALL_SECONDS["core"] + 1
                        )
                        stall_probes["mid_record_stop"] = journal.stall(
                            journal._beat + journaling.STOP_SECONDS + 1
                        )
                    clock[0] += step_seconds
                    assert journal.stall(clock[0]) is None
                yield calibrate.Capture(
                    modules={"layer0.proj": torch.ones((4, 8), dtype=torch.float32)},
                    widths=(4,),
                    hessian=acc,
                )
                return
            if unit == "head":
                # Pure Capture(rows=...) NOT backed by context.edge(): CausalPass.captures() must beat per batch.
                def row_gen():
                    for _ in range(records_n):
                        assert journal._progress["phase"] == "core"
                        beats.append(journal._beat)
                        clock[0] += step_seconds
                        assert journal.stall(clock[0]) is None
                        yield torch.ones((2, 8), dtype=torch.float32)

                yield calibrate.Capture(
                    modules={"lm_head": torch.ones((4, 8), dtype=torch.float32)},
                    widths=(4,),
                    rows=row_gen,
                )

        def finish(self, module, context, combined, bank):
            if context.unit == "embed":
                for _ in range(records_n):
                    yield dict(hidden=torch.ones((2, 8), dtype=torch.float32))
                return
            for _, rec in context.edge("hidden"):
                yield dict(hidden=rec["hidden"])

    journal = journaling.Journal(tmp_path / "journal", tmp_path / "output", dict(test="core-beat"), [])
    try:
        output = calibrate.Output(_StubCodec(), _StubSink(), expert_bits=4, name="stub")
        calibrate.CausalPass(
            _CoreBeatAdapter(),
            _StubPrefetcher(),
            journal,
            [output],
            contract=CONTRACT,
            profile=profiles.profile("gb10"),
            device="cpu",
            workers=1,
        ).run()
    finally:
        journal.close()

    for unit in ("cycle0-00", "layer-00", "head"):
        assert len(observed[unit]) == records_n, (unit, observed[unit])
        # Every record saw a strictly later _beat than the previous record, keeping total elapsed > 900s stall-free.
        assert all(b > a for a, b in zip(observed[unit], observed[unit][1:])), (unit, observed[unit])
        assert observed[unit][-1] - observed[unit][0] >= (records_n - 1) * step_seconds
    assert stall_probes == dict(mid_record_alert="alert", mid_record_stop="stop")
