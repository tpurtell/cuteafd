"""Calibration numerics moved into MCQ: exact parity with the GLM Flash MUL1 and Hy4-flash sources.

Those pipelines were deleted in #451 (pinned at f7d709ce88). Each parity test recomputes the legacy
result in this runtime with a small reference of the legacy math and compares exactly; no test
compares a float result against bytes recorded on another host.
"""
from pathlib import Path
import sys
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
    assert profiles.device_budget(90 << 30, 96 << 30, 0, wsl2=False) == 90 << 30
    assert profiles.device_budget(96 << 30, 96 << 30, 0, wsl2=True) == 90 << 30
    with pytest.raises(ValueError):
        profiles.profile("tpu")
