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


# Group-limited routers: low-row recovery under the grouped contract.

def grouped_batch(tokens=400, groups=8, per_group=16, top_k=8, topk_group=4, seed=11):
    """A group-limited sigmoid router with a correction bias, as the routed layer computes it."""
    g = torch.Generator().manual_seed(seed)
    experts = groups * per_group
    scores = torch.sigmoid(torch.randn(tokens, experts, generator=g) + torch.linspace(2, -4, experts))
    choice = scores + torch.randn(experts, generator=g) * 0.05
    eligible = calibrate.group_eligibility(choice, groups=groups, topk_group=topk_group, group_top=2)
    ids = choice.masked_fill(~eligible, -torch.inf).topk(top_k, dim=1, sorted=False).indices
    return scores, choice, eligible, ids


def test_group_eligibility_keeps_the_groups_with_the_best_top_two_sums():
    choice = torch.tensor([[.9, .1, .2, .3, .5, .5, .8, .0],       # groups of two: sums 1.0, .5, 1.0, .8
                           [.1, .1, .9, .0, .2, .3, .4, .4]])      # sums .2, .9, .5, .8
    kept = calibrate.group_eligibility(choice, groups=4, topk_group=2, group_top=2)
    assert kept.tolist() == [[True, True, False, False, True, True, False, False],
                             [False, False, True, True, False, False, True, True]]
    # One best expert per group ranks them differently: the rule is part of the contract.
    single = calibrate.group_eligibility(choice, groups=4, topk_group=2, group_top=1)
    assert single[0].tolist() == [True, True, False, False, False, False, True, True]
    assert calibrate.group_eligibility(choice, groups=1, topk_group=1, group_top=2).all()
    for bad in (dict(groups=3, topk_group=1, group_top=1), dict(groups=4, topk_group=5, group_top=1),
                dict(groups=4, topk_group=2, group_top=3), dict(groups=4, topk_group=0, group_top=1)):
        with pytest.raises(ValueError, match="group geometry"):
            calibrate.group_eligibility(choice, **bad)


def test_grouped_candidates_stay_in_the_tokens_groups_and_carry_the_routers_coefficient():
    scores, choice, eligible, ids = grouped_batch()
    arguments = dict(groups=8, topk_group=4, group_top=2, norm_topk_prob=True, scale=2.5)
    near, gamma = calibrate.grouped_candidate_routes(scores, choice, ids, **arguments)
    assert near.dtype == torch.int32 and near.shape == ids.shape == gamma.shape
    assert bool(eligible.gather(1, near.long()).all())
    escaped = 0
    for token in range(len(scores)):
        native = set(ids[token].tolist())
        pool = [e for e in range(128) if eligible[token, e] and e not in native]
        ranked = sorted(pool, key=lambda e: -float(choice[token, e]))[:8]
        assert near[token].tolist() == ranked
        # Each candidate replaces the last-ranked native route; the route still sums to the scale.
        order = sorted(native, key=lambda e: -float(choice[token, e]))
        kept = scores[token, order[:-1]].sum()
        for slot, expert in enumerate(ranked):
            expected = scores[token, expert] / (kept + scores[token, expert] + 1e-20) * 2.5
            torch.testing.assert_close(gamma[token, slot], expected)
            renormalized = scores[token, order[:-1]] / (kept + scores[token, expert] + 1e-20) * 2.5
            torch.testing.assert_close(renormalized.sum() + gamma[token, slot], torch.tensor(2.5))
        outside = [e for e in range(128) if not eligible[token, e]]
        escaped += max(float(choice[token, e]) for e in outside) > float(choice[token, ranked[-1]])
    # The rule matters: for some tokens an expert of an unkept group outranks an admitted candidate,
    # and the ungrouped contract would have taken it.
    assert escaped
    ungrouped, _ = calibrate.candidate_routes(scores, choice, ids, norm_topk_prob=True, scale=2.5)
    assert not bool(eligible.gather(1, ungrouped.long()).all())
    plain = calibrate.grouped_candidate_routes(scores, choice, ids, **dict(arguments, norm_topk_prob=False, scale=1.0))
    assert torch.equal(plain[0], near) and torch.equal(plain[1], scores.gather(1, near.long()))


def test_grouped_candidates_reduce_to_the_ungrouped_contract_for_one_group_and_fail_closed():
    for _, scores, choice, ids, _, _ in route_batches():
        ours = calibrate.grouped_candidate_routes(scores, choice, ids, groups=1, topk_group=1, group_top=2,
                                                  norm_topk_prob=True, scale=2.5)
        theirs = calibrate.candidate_routes(scores, choice, ids, norm_topk_prob=True, scale=2.5)
        assert torch.equal(ours[0], theirs[0]) and torch.equal(ours[1], theirs[1])
    scores, choice, eligible, ids = grouped_batch()
    arguments = dict(groups=8, topk_group=4, group_top=2, norm_topk_prob=True, scale=2.5)
    stray = ids.clone()
    stray[5, 0] = int((~eligible[5]).nonzero()[0])
    with pytest.raises(ValueError, match="outside its token's eligible router groups"):
        calibrate.grouped_candidate_routes(scores, choice, stray, **arguments)
    # Eight routes from one kept group of sixteen leave eight candidates; from one of eight, none.
    narrow = grouped_batch(groups=8, per_group=8, top_k=8, topk_group=1)
    with pytest.raises(ValueError, match="fewer than 2k experts"):
        calibrate.grouped_candidate_routes(narrow[0], narrow[1], narrow[3], groups=8, topk_group=1, group_top=2,
                                           norm_topk_prob=True, scale=2.5)
    assert calibrate.GROUPED_CANDIDATE_GAMMA_CONTRACT != calibrate.CANDIDATE_GAMMA_CONTRACT


def test_expert_bank_records_the_candidate_contract_it_was_built_under():
    scores, choice, _, ids = grouped_batch(tokens=300)
    picked = scores.gather(1, ids)
    gamma = picked / picked.sum(dim=1, keepdim=True) * 2.5
    near, near_gamma = calibrate.grouped_candidate_routes(scores, choice, ids, groups=8, topk_group=4, group_top=2,
                                                          norm_topk_prob=True, scale=2.5)
    hidden = torch.randn(300, 16, generator=torch.Generator().manual_seed(2))

    def bank(**options):
        return calibrate.ExpertBank(iter([(hidden, ids, gamma, near, near_gamma)]), tokens=300, width=16,
                                    experts=128, top_k=8, device="cpu", minimum=64, **options)
    grouped = list(bank(candidate_contract=calibrate.GROUPED_CANDIDATE_GAMMA_CONTRACT).receipts())
    default = list(bank().receipts())
    assert {row["candidate_gamma_contract"] for row in grouped} == {
        "group-eligible-last-ranked-topk-substitution-renormalized-v1"}
    assert {row["candidate_gamma_contract"] for row in default} == {calibrate.CANDIDATE_GAMMA_CONTRACT}
    strip = lambda rows: [{k: v for k, v in row.items() if k != "candidate_gamma_contract"} for row in rows]
    assert strip(grouped) == strip(default)
    assert any(row["augmented_rows"] for row in grouped) and any(row["identity_rows"] for row in grouped)
    assert calibrate.ExpertSpec(count=128, top_k=8, width=16, group_size=16,
                                stages=(("up",),)).candidate_contract == calibrate.CANDIDATE_GAMMA_CONTRACT
    with pytest.raises(ValueError, match="unknown candidate gamma contract"):
        bank(candidate_contract="next-best-v0")
