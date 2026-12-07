"""Calibration numerics moved into MCQ: byte parity with the GLM Flash MUL1 sources they came from."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcq import calibrate, profiles
from glm5_flash.mul1_mc import experts as legacy_experts, numerics as legacy_numerics
from hy4_flash import storage as legacy_storage

CONTRACT = calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10")


def test_k128_contract_is_the_forks_bounded_accumulator_with_fp64_sum():
    inputs = torch.randn(300, 5, generator=torch.Generator().manual_seed(7))
    accumulator = CONTRACT.accumulator(5, "cpu")
    accumulator.add(inputs)
    legacy = legacy_numerics.covariance_accumulator(5, "cpu")
    legacy.add(inputs)
    expected = sum((x.T @ x).double() for x in inputs.split(128)).float()
    assert type(accumulator) is type(legacy)
    torch.testing.assert_close(accumulator.snapshot(), expected, rtol=0, atol=0)
    ours, theirs = calibrate.raw_hessian(accumulator, 724), legacy_numerics.raw_hessian(legacy, 724)
    assert torch.equal(ours["H"], theirs["H"]) and {k: v for k, v in ours.items() if k != "H"} == {
        k: v for k, v in theirs.items() if k != "H"}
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
        ids = choice.topk(top_k, dim=1, sorted=False).indices
        picked = scores.gather(1, ids)
        gamma = picked / picked.sum(dim=1, keepdim=True) * 2.5
        yield hidden, scores, choice, ids, gamma, config


def test_candidate_routes_match_the_hy4_source():
    for _, scores, choice, ids, _, config in route_batches():
        ours = calibrate.candidate_routes(scores, choice, ids, norm_topk_prob=True, scale=2.5)
        theirs = legacy_storage.candidate_routes(scores, choice, ids, config)
        assert torch.equal(ours[0], theirs[0]) and torch.equal(ours[1], theirs[1])
        plain = calibrate.candidate_routes(scores, choice, ids, norm_topk_prob=False, scale=1.0)
        assert torch.equal(plain[1], scores.gather(1, plain[0].long()))


def test_expert_bank_matches_the_glm_flash_bank_row_for_row():
    batches = []
    for hidden, scores, choice, ids, gamma, config in route_batches():
        near, near_gamma = legacy_storage.candidate_routes(scores, choice, ids, config)
        batches.append((hidden, ids, gamma, near, near_gamma))
    ours = calibrate.ExpertBank(iter(batches), tokens=700, width=16, experts=40, top_k=8, device="cpu")
    theirs = legacy_experts.ExpertBank(iter(batches), tokens=700, width=16, experts=40, device="cpu")
    receipts = list(ours.receipts())
    assert receipts == list(theirs.receipts())
    assert any(row["augmented_rows"] for row in receipts) and any(row["identity_rows"] for row in receipts)
    for expert in range(40):
        a, b = ours.selection(expert), theirs.selection(expert)
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and a[2:] == b[2:]
    buffer = torch.empty(64, 16)
    def outputs(bank):
        return lambda expert, rows: (chunk * (expert + 1) for chunk in bank.chunks(rows, buffer))
    assert torch.equal(ours.combine(outputs(ours)), theirs.combine(outputs(theirs)))


def test_reducer_requires_ascending_experts_and_a_complete_inventory():
    batches = [(h, i, g, *legacy_storage.candidate_routes(s, c, i, cfg)) for h, s, c, i, g, cfg in route_batches()]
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
    legacy = legacy_experts.memory_plan(1000, 4096, frontier_bytes=0, weight_bytes=5, hessian_bytes=7,
                                        workspace_bytes=11, mem_available=64 << 30, input_dtype=torch.bfloat16)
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
