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
    assert {"row_order", "sum_order", "host_class", "tf32", "matmul_precision", "min_expert_rows"} <= identity.keys()
    for bad in (dict(covariance="fast-2048"), dict(covariance=calibrate.K128, tf32=True),
                dict(covariance=calibrate.K128, sum_order="slot-order")):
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
        # A skewed router: several experts are cold and need candidate and identity rows.
        scores = torch.sigmoid(torch.randn(count, experts, generator=g) + torch.linspace(3, -6, experts))
        choice = scores + bias
        # Tie-free by construction check: every row's scores and ranking scores are distinct, so any correct
        # top-k (torch.topk or the per-row sort in legacy_candidate_routes) picks the same set and order.
        assert all(len(set(row)) == experts for t in (scores, choice) for row in t.tolist())
        ids = choice.topk(top_k, dim=1, sorted=False).indices
        picked = scores.gather(1, ids)
        gamma = picked / picked.sum(dim=1, keepdim=True) * 2.5
        yield hidden, scores, choice, ids, gamma, config


def candidates(scores, choice, ids):
    return calibrate.candidate_routes(scores, choice, ids, norm_topk_prob=True, scale=2.5)


def legacy_candidate_routes(scores, choice, ids, scale=2.5):
    """Hy4-flash's candidate routes (hy4_flash/storage.py at f7d709ce88), selection written per row.

    Each row takes the k best non-native experts by ``choice``; each candidate's gamma is its sigmoid
    score over the sum of the k-1 best native scores plus its own, times the routed scale.
    """
    rows, experts = scores.shape
    k = ids.shape[1]
    width = min(k, experts - k)
    near = torch.empty((rows, width), dtype=torch.int32)
    keep = torch.empty((rows, k - 1), dtype=scores.dtype)
    for row in range(rows):
        native = ids[row].tolist()
        others = sorted((e for e in range(experts) if e not in native), key=lambda e: -choice[row, e].item())
        near[row] = torch.tensor(others[:width], dtype=torch.int32)
        ranked = sorted(native, key=lambda e: -choice[row, e].item())
        keep[row] = scores[row, ranked[:-1]]
    candidate = scores.gather(1, near.long())
    # The denominator is the same batched FP32 sum of k values per candidate as in the source.
    hypothetical = torch.cat((keep[:, None, :].expand(-1, width, -1), candidate[:, :, None]), dim=2)
    return near, candidate / (hypothetical.sum(dim=2) + 1e-20) * scale


def test_candidate_routes_match_the_hy4_source():
    # Exact on any host: both sides select by comparisons of the same scores and divide the same
    # FP32 values from the same reduction in this runtime.
    for _, scores, choice, ids, _, _ in route_batches():
        ours, legacy = candidates(scores, choice, ids), legacy_candidate_routes(scores, choice, ids)
        assert same_bits(ours[0], legacy[0])
        assert same_bits(ours[1], legacy[1])
        plain = calibrate.candidate_routes(scores, choice, ids, norm_topk_prob=False, scale=1.0)
        assert torch.equal(plain[1], scores.gather(1, plain[0].long()))


class LegacyBank:
    """The GLM Flash MUL1 expert bank (glm5_flash/mul1_mc/experts.py at f7d709ce88), as plain loops.

    Natural routes per expert in corpus order; then candidates rank-major (rank k+1 first), corpus
    order within a rank, up to the 1024-row deficit; identity rows fill the rest.
    """
    minimum = 1024

    def __init__(self, batches, experts):
        hidden, ids, gamma, near, near_gamma = (torch.cat(parts) for parts in zip(*batches))
        self.inputs, self.experts, k = hidden.float(), experts, ids.shape[1]
        self.natural = {e: ([], []) for e in range(experts)}
        for row in range(len(ids)):
            for slot in range(k):
                rows, scales = self.natural[int(ids[row, slot])]
                rows.append(row)
                scales.append(gamma[row, slot].item())
        self.recovery = {e: ([], [], []) for e in range(experts)}
        for column in range(k):
            for row in range(len(near)):
                expert = int(near[row, column])
                rows, scales, ranks = self.recovery[expert]
                if len(rows) < max(0, self.minimum - len(self.natural[expert][0])):
                    rows.append(row)
                    scales.append(near_gamma[row, column].item())
                    ranks.append(column + k + 1)
        self.first_rank, self.k = k + 1, k

    def fields(self, expert):
        (rows, scales), (near, near_scales, ranks) = self.natural[expert], self.recovery[expert]
        return (np.array(rows, dtype=np.int64), np.array(scales, dtype=np.float32),
                np.array(near, dtype=np.int64), np.array(near_scales, dtype=np.float32),
                np.array(ranks, dtype=np.int64))

    def selection(self, expert):
        rows, scales, near, near_scales, _ = self.fields(expert)
        count = len(rows) + len(near)
        return (torch.from_numpy(np.concatenate((rows, near))), torch.from_numpy(np.concatenate((scales, near_scales))),
                len(rows), max(0, self.minimum - count))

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
                       candidate_rank_first=self.first_rank, augmented_rank_counts=[
                           int((fields[4] == rank).sum()) for rank in range(self.first_rank, self.first_rank + self.k)],
                       selection_xxh3_128=digest.hexdigest(), selection_policy="rank-major-then-corpus-row",
                       candidate_gamma_contract="native-last-ranked-topk-substitution-renormalized-v1",
                       identity_contract="raw-XTX-missing-times-I-equivalent-to-normalized-2I")

    def combine(self, scale):
        """Ascending experts; each natural row adds its weighted output once per expert."""
        result = torch.zeros_like(self.inputs)
        for expert in range(self.experts):
            rows, scales, *_ = self.fields(expert)
            rows = torch.from_numpy(rows)
            result[rows] += self.inputs[rows] * scale(expert) * torch.from_numpy(scales)[:, None]
        return result


def test_expert_bank_matches_the_glm_flash_bank_row_for_row():
    # Exact on any host: selections and receipts are integer and copy work on this runtime's routes;
    # the combine is elementwise FP32 products and one add per row and expert, in the same order.
    batches = []
    for hidden, scores, choice, ids, gamma, _ in route_batches():
        near, near_gamma = candidates(scores, choice, ids)
        batches.append((hidden, ids, gamma, near, near_gamma))
    ours = calibrate.ExpertBank(iter(batches), tokens=700, width=16, experts=40, top_k=8, device="cpu")
    legacy = LegacyBank(batches, experts=40)
    receipts = list(ours.receipts())
    assert receipts == list(legacy.receipts())
    assert any(row["augmented_rows"] for row in receipts) and any(row["identity_rows"] for row in receipts)
    for expert in range(40):
        a, b = ours.selection(expert), legacy.selection(expert)
        assert same_bits(a[0], b[0]) and same_bits(a[1], b[1]) and a[2:] == b[2:]
    buffer = torch.empty(64, 16)
    combined = ours.combine(lambda expert, rows: (chunk * (expert + 1) for chunk in ours.chunks(rows, buffer)))
    assert same_bits(combined, legacy.combine(lambda expert: expert + 1))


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
    routes = [batch[1:] for batch in ((h, i, g, *candidates(s, c, i)) for h, s, c, i, g, _ in route_batches())]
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
    batches = [(h, i, g, *candidates(s, c, i)) for h, s, c, i, g, _ in route_batches()]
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
    batches = [(h, i, g, *candidates(s, c, i)) for h, s, c, i, g, _ in route_batches()]
    for index, field, value in ((0, 1, 40), (1, 2, float("nan")), (0, 4, -1.0), (1, 0, float("inf"))):
        broken = [list(batch) for batch in batches]
        tensor = broken[index][field].clone()
        tensor.view(-1)[3] = value
        broken[index][field] = tensor
        with pytest.raises(ValueError, match="invalid expert input"):
            calibrate.ExpertBank(iter(map(tuple, broken)), tokens=700, width=16, experts=40, top_k=8, device="cpu")
    duplicate = [list(batch) for batch in batches]
    near = duplicate[0][3].clone()
    near[5, 0] = duplicate[0][1][5, 0]
    duplicate[0][3] = near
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


def test_bank_bytes_cover_the_inputs_and_both_route_sets():
    # The routed-phase terms of the Qwen4 working set (36 bytes per native and candidate route).
    assert calibrate.ExpertBank.device_bytes(tokens=10, width=64, top_k=8, input_dtype=torch.bfloat16) == (
        10 * 64 * 2 + 10 * 2 * 8 * 36)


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
