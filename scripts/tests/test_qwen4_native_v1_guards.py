"""Env-free protocol checks for the native scorer. No weight, inference or reference fixtures."""
import copy
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python/reference"))
from fidelity_windows import prefix_comparison, validate_native_standard_panel
from families.qwen4_moe import legacy, native_contract as contract, native_metrics as metrics
from families.qwen4_moe import native_sparse as sparse
from families.qwen4_moe.qualification import IDENTITY, digest

WINDOWS = ROOT / "set/deepseek_v41/v2_20261005/windows.json"


def group_indices(groups, complete, tail):
    ids = np.full(2051, -1, dtype="<i4")
    ids[:2048] = (np.asarray(groups)[:, None] * 4 + np.arange(4)).ravel()
    ids[2048:2048 + tail] = np.arange(complete * 4, complete * 4 + tail)
    return ids


def test_qsa_only_cutoff_ties_are_interchangeable():
    # A ranking predicate with 510 strictly greater groups, four tied, one below.
    scores = np.r_[np.arange(510, dtype="<f4") + 5, [3, 3, 3, 3, 1]].astype("<f4")
    groups = [*range(510), 510, 513]
    position = 4 * len(scores) + 1
    indices = group_indices(groups, len(scores), 2)
    assert sparse.cutoff(scores, indices, position) == (3., 4, 2)
    indices[:2048] = group_indices([*range(510), 512, 511], len(scores), 2)[:2048]
    assert sparse.cutoff(scores, indices, position) == (3., 4, 2)
    for replacement in ([*range(510), 510, 514], [*range(509), 510, 511, 512]):
        with pytest.raises(ValueError, match="score-optimal"):
            sparse.cutoff(scores, group_indices(replacement, len(scores), 2), position)
    for key, new in (
        (slice(0,4), [1,2,3,4]),  # four consecutive but misaligned
        (slice(0,4), [0,1,3,2]),  # aligned group start, wrong expansion
        (slice(0,4), [4,5,6,7]),  # duplicate group
        (slice(0,4), np.arange(4) + 4*len(scores)),  # incomplete, outside legal group range
        (2048, len(scores)*4 + 1), (2050, 0),
    ):
        invalid = indices.copy()
        invalid[key] = new
        with pytest.raises(ValueError, match="illegal"):
            sparse.cutoff(scores, invalid, position)


def test_sparse_capture_preserves_vendor_default_selector_and_restores(monkeypatch, tmp_path):
    calls = []
    class StopAtVendor(Exception):
        pass

    def vendor(scores, mask, budget, size):
        calls.append((scores, mask, budget, size))
        raise StopAtVendor

    reference = SimpleNamespace(select_compression_indices=vendor, eager_attention_forward=object(),
                                select_topk_indices=object())
    topk = reference.select_topk_indices
    # Exercise the actual wrapper up to the real dispatch boundary. The narrow
    # callable signature catches an injected deterministic/sort argument.
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(are_deterministic_algorithms_enabled=lambda: True))
    with pytest.raises(StopAtVendor):
        with sparse.observe(reference, tmp_path, 3, 2052):
            assert reference.select_topk_indices is topk
            reference.select_compression_indices("scores", "mask", 2048, 4)
    assert calls == [("scores","mask",2048,4)]
    assert reference.select_compression_indices is vendor


def test_sparse_raw_tiles_reopen_and_reject_partial_writes(tmp_path):
    length = 2055
    paths = sparse.layer_files(tmp_path, 3, length)
    paths["scores"][0].parent.mkdir(parents=True)
    for key, (path, dtype, shape) in paths.items():
        if key == "cutoffs":
            continue
        if key == "scores":
            array = np.broadcast_to(np.arange(shape[-1], dtype=dtype), shape)
        elif key == "indices":
            array = np.stack([group_indices(range(1,513), 513, n % 4) for n in range(4)])
        else:
            array = np.arange(np.prod(shape), dtype=dtype).reshape(shape)
        array.tofile(path)
    first = sparse.validate_layer(tmp_path, 3, length, record=True)
    assert sparse.validate_layer(tmp_path, 3, length) == first
    path, _, _ = paths["cutoffs"]
    extent = path.stat().st_size
    with path.open("ab") as stream:
        stream.write(b"partial-next-record")
    with pytest.raises(ValueError, match="native sparse artifact size differs"):
        sparse.validate_layer(tmp_path, 3, length)
    with path.open("rb+") as stream:
        stream.truncate(extent - 1)
    with pytest.raises(ValueError, match="native sparse artifact size differs"):
        sparse.validate_layer(tmp_path, 3, length)


def test_metrics_inclusive_limits_signed_zero_and_uncompared_tail():
    reference = np.array([[1., 2., 4.], [3., 1., -1.]], dtype="<f4")
    candidate = np.vstack((reference, reference[:1]))
    candidate[0,0] = np.nextafter(candidate[0,0], np.float32(math.inf))
    measured = metrics.metrics(reference, candidate)
    assert metrics.bounded(measured)
    assert not prefix_comparison(reference, candidate)["passed"]
    candidate[-1,-1] = math.inf
    with pytest.raises(ValueError, match="nonfinite"):
        metrics.metrics(reference, candidate)
    for key, maximum in (("kl", 1e-6), ("relative_logit_l2", 1e-4)):
        assert metrics.bounded({**measured, key:maximum})
        assert not metrics.bounded({**measured, key:math.nextafter(maximum, math.inf)})
        assert not metrics.bounded({**measured, key:-0.})
    assert not metrics.bounded({**measured,"argmax_disagreements":1})
    assert math.copysign(1,metrics.normalized_kl(-1e-12)) == 1
    with pytest.raises(ValueError, match="F64 KL"):
        metrics.normalized_kl(math.nextafter(-1e-12, -math.inf))
    with pytest.raises(ValueError, match="reference norm"):
        metrics.metrics(reference-reference, reference)


def test_full_head_operation_order_including_final_unscored_tile(monkeypatch):
    # Test call order through native_head with a protocol spy. Actual CPU Torch
    # rank-three GEMM, values and finiteness are exercised by the archive group.
    import importlib
    spy = MagicMock()
    with patch.dict(sys.modules, {"torch":spy}):
        spec = importlib.util.spec_from_file_location("families.qwen4_moe._head_contract_test",
                        ROOT/"python/reference/families/qwen4_moe/native_runner.py")
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
    monkeypatch.setattr(runner, "torch", spy)
    hidden, logits = MagicMock(), MagicMock()
    hidden.ndim, hidden.shape, hidden.dtype = 3, (1,65,8), spy.float32
    logits.shape, logits.dtype = (1,65,7), spy.float32
    tiles = [object(), object(), object()]
    logits[0].split.return_value = tiles
    finite = MagicMock()
    finite.all.return_value.item.side_effect = [True,True,False]
    spy.isfinite.return_value = finite
    family = SimpleNamespace(config=SimpleNamespace(hc_count=2,hidden_size=4,vocab_size=7),
                             official_final=MagicMock(return_value=logits))
    with pytest.raises(ValueError, match="nonfinite"):
        runner.native_head(family, hidden, 61)
    family.official_final.assert_called_once_with(hidden)
    logits[0].split.assert_called_once_with(32)
    assert [c.args[0] for c in spy.isfinite.call_args_list] == tiles
    finite.all.return_value.item.side_effect = [True,True,True]
    runner.native_head(family, hidden, 61)
    logits.__getitem__.assert_called_with((0,slice(60,64)))
    logits[0,60:64].detach().to.assert_called_once_with(device="cpu",copy=True)


def test_canary_endpoint_guards_without_model_or_archive(monkeypatch, tmp_path):
    values = np.array([[1., 0., 2.]], dtype="<f4")
    with pytest.raises(ValueError, match="hidden="):
        metrics.same_length_bytes(values, metrics.SHORT_TOKENS, values)
    with pytest.raises(ValueError, match="logit hash"):
        metrics.same_length_bytes(values, metrics.SHORT_HIDDEN, values)
    changed = values.copy()
    changed[0,1] = -0.
    with pytest.raises(ValueError, match="'vocab_id': 1"):
        metrics.same_length_bytes(values, metrics.SHORT_HIDDEN, changed)
    monkeypatch.setattr(metrics, "archived_arrays", lambda _: {"official_short":values})
    with pytest.raises(ValueError, match="layer replay"):
        metrics.verify_canary(tmp_path, metrics.SHORT_HIDDEN, [metrics.SHORT_TOKENS]*40, values)
    with pytest.raises(ValueError, match="logit hash"):
        metrics.verify_canary(tmp_path, metrics.SHORT_HIDDEN, [metrics.SHORT_TOKENS]*39+[metrics.SHORT_HIDDEN], values)
    # A torn write can never become the replay record used by a resumed panel.
    folder = tmp_path/"native-canary"
    folder.mkdir()
    (folder/"replay.pending").write_bytes(b'{"schema"')
    with pytest.raises(ValueError, match="evidence path"):
        contract.reopen_canary(tmp_path, {}, {})


def test_sealed_legacy_identity_cannot_be_replaced_by_self_consistent_hash():
    from fidelity_windows import canonical
    import hashlib
    # A structurally valid unrelated manifest must fail the fixed SHA fence
    # before the first-party context schema is even considered.
    unrelated = {"reference_snapshot":IDENTITY}
    file_sha = hashlib.sha256(canonical(unrelated) + b"\n").hexdigest()
    with patch.object(legacy,"validate_legacy_manifest", side_effect=AssertionError("passed fixed SHA")):
        with pytest.raises(ValueError, match="unscored"):
            legacy.validate_hosted_context(unrelated, IDENTITY, file_sha)


@pytest.fixture(scope="module")
def proof_metadata():
    """Untrusted metadata only. No raw evidence exists, so this cannot qualify or be packaged."""
    original = json.loads(WINDOWS.read_bytes())
    windows = original["windows"]
    # Give two protocol entries the same genuine token extent to exercise tie order.
    longest = max(windows, key=lambda w: len(w["tokens"]))
    tied = next(w for w in windows if w["id"] == "b01")
    for key in ("tokens","roles","score_from"):
        tied[key] = longest[key]
    panel = {"family":"qwen4_moe", "checkpoint":contract.sources.CHECKPOINT, "windows":windows,
             "set_sha256":digest({"protocol_only":original["set_sha256"]})}
    paths = contract.native_sources()
    source = {"arithmetic_path_sha256":paths["arithmetic_path_sha256"], "cast_ledger_sha256":paths["cast_ledger_sha256"]}
    # These deliberately are metadata digests, never invented logit arrays.
    standin = digest({"protocol_only":"metadata path test"})
    receipts = {w["id"]:contract.window_proof(w,i,standin) for i,w in enumerate(windows)}
    first, ties, length = contract.longest(panel)
    assert ties == ["b01","b02"] and first == ties[0]
    common = {"window_id":first, "input_length":length,
              "tokens_sha256":receipts[first]["tokens_sha256"], "passed":True}
    fit = {"schema":"cuteafd.qwen4_moe.native-fit/1", **common, "tie_ids":ties,
           "set_sha256":panel["set_sha256"], **source, "source_pin_sha256":digest(source),
           "logits_sha256":standin, "completed_layers":40, "seconds":float(length),
           "seconds_per_input_token":1., "input_tokens_per_second":1.,
           "artifacts":dict.fromkeys(contract.fit_paths(first), standin),
           "resources":{"peak_allocated_bytes":1,"peak_reserved_bytes":2,"peak_rss_bytes":1,
                        "min_mem_available_kib":1,"logits_bytes":512*metrics.VOCAB*4,"head_seconds":1.}}
    replay = {"schema":"cuteafd.qwen4_moe.native-same-length/1","passed":True,"finite":True,
              **contract.canary_binding(panel,source),"rows":511,"input_length":512,"head_rows":512,
              "vocab":metrics.VOCAB,"hidden_sha256":metrics.SHORT_HIDDEN,"tokens_sha256":metrics.SHORT_TOKENS,
              "logits_sha256":metrics.SHORT_LOGITS,"kl":0.,"relative_logit_l2":0.,"argmax_disagreements":0,
              "layer_hidden_sha256":[standin]*39+[metrics.SHORT_HIDDEN],"router_l22_sha256":standin}
    # Numerical scalar values below are the actual offline #10672 result.
    cross = {"schema":"cuteafd.qwen4_moe.native-cross-length/1","archive_seal_sha256":metrics.ARCHIVE_SEAL,
             "descriptor_sha256":metrics.RAW_DESCRIPTOR,"metric_spec":metrics.METRIC,"lengths":[576,640],
             "score_from":64,"rows":512,"extended_rows":576,"vocab":metrics.VOCAB,"passed":True,
             "different_rows":512,"different_words":124409082,"argmax_disagreements":0,"finite":True,
             "raw_min_kl":-6.962257249172487e-14,"kl":4.2863301787814894e-12,
             "relative_logit_l2":1.6988146740447348e-6,
             "tokens_sha256":[metrics.ARCHIVE[k][3] for k in ("prefix_short","prefix_extended")],
             "logits_sha256":[metrics.ARCHIVE[k][2] for k in ("prefix_short","prefix_extended")]}
    cast = {"schema":"cuteafd.qwen4_moe.native-cast/1",**common,"ledger_sha256":source["cast_ledger_sha256"],
            "layers":[{"layer":i,"dtype":"float32","float_outputs":1} for i in range(40)]}
    selection = {"schema":sparse.SCHEMA,**common,"selector":"vendor-topk","deterministic_algorithms":True,
                 "layers":[{"layer":i,"first_position":sparse.FIRST,"active_rows":length-sparse.FIRST,
                            "optimal":True,"causal":True,"finite":True} for i in sparse.LAYERS]}
    proof = {"schema":metrics.SCHEMA,"family":"qwen4_moe","checkpoint":panel["checkpoint"],
             "set_sha256":panel["set_sha256"],"snapshot_identity":IDENTITY,**source,"completed_layers":40,
             "metric_spec":metrics.METRIC,"limits":dict(metrics.LIMITS),"same_length_replay":replay,
             "cross_length_agreement":cross,"native_sparse_qsa":selection,"cast_trace":cast,
             "longest_window_fit":fit,"windows":receipts,"passed":True}
    meta = {"geometry":metrics.GEOMETRY,"native_f32_qualification":proof,"source_pin":source}
    return panel, meta


def test_native_metadata_contract_without_raw_cannot_qualify(proof_metadata, tmp_path):
    panel, meta = proof_metadata
    assert contract.validate_proof(meta, panel, IDENTITY) == metrics.VOCAB
    with pytest.raises(ValueError, match="evidence path"):
        contract.verify_raw(tmp_path,meta,panel)


@pytest.mark.parametrize("fields,replacement,error", [
    (("limits","kl_max"),1.1e-6,"identity"),
    (("longest_window_fit","window_id"),"b02","fit binding"),
    (("longest_window_fit","source_pin_sha256"),metrics.SHORT_HIDDEN,"fit binding"),
    (("longest_window_fit","artifacts","tokens"),"partial","fit artifacts"),
    (("same_length_replay","hidden_sha256"),metrics.SHORT_TOKENS,"S512 proof"),
    (("same_length_replay","layer_hidden_sha256",-1),metrics.SHORT_TOKENS,"S512 proof"),
    (("cross_length_agreement","extended_rows"),512,"cross-length proof"),
    (("cast_trace","ledger_sha256"),metrics.SHORT_HIDDEN,"casts differ"),
    (("cast_trace","layers"),[],"lack coverage"),
    (("native_sparse_qsa","layers"),[],"lack coverage"),
    (("native_sparse_qsa","layers",0,"active_rows"),1,"sparse qualification"),
    (("native_sparse_qsa","selector"),"forced-stable-sort","sparse qualification"),
])
def test_native_metadata_mutations(proof_metadata, fields, replacement, error):
    panel, base = proof_metadata
    meta = copy.deepcopy(base)
    target = meta["native_f32_qualification"]
    for key in fields[:-1]:
        target = target[key]
    target[fields[-1]] = replacement
    with pytest.raises(ValueError, match=error):
        contract.validate_proof(meta,panel,IDENTITY)


def test_window_512_gate_survives_self_consistent_descriptor(proof_metadata):
    panel, base = proof_metadata
    meta = copy.deepcopy(base)
    original = panel["windows"][0]
    changed = {**original, "score_from":original["score_from"]+1}
    p = {**panel, "windows":[changed,*panel["windows"][1:]]}
    receipts = meta["native_f32_qualification"]["windows"]
    receipts[changed["id"]] = contract.window_proof(changed, 0, receipts[changed["id"]]["logits_sha256"])
    with pytest.raises(ValueError, match="window metadata"):
        contract.validate_proof(meta,p,IDENTITY)


def test_native_standard_panel_requires_genuine_generated_floor_and_ctx_only_code():
    # Actual published DeepSeek role counts are below the new Qwen4 floor.
    panel = json.loads(WINDOWS.read_bytes())
    with pytest.raises(ValueError, match="generated-row floor"):
        validate_native_standard_panel(panel)
    c = next(w for w in panel["windows"] if w["block"] == "C")
    c["roles"][0] = "gen"
    with pytest.raises(ValueError, match="context-only roles"):
        validate_native_standard_panel(panel)


def test_cast_coverage_uses_one_based_vendor_config_and_actual_observations():
    config = json.loads((ROOT/"rust/crates/cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json").read_bytes())
    ple_ids = config["text_config"]["ple_layer_ids"]
    assert ple_ids == [2]
    def observations(i):
        names = ["decoder","mlp","mlp.experts","mlp.gate","attn_hyper_connection","mlp_hyper_connection",
                 "self_attn" if i in sparse.LAYERS else "linear_attn"]
        if i+1 in ple_ids:
            names.append("ple")
        return {"layer":i,"observations":[{"name":n,"dtype":"float32","count":1} for n in names]}
    metadata = [observations(i) for i in range(40)]
    assert len(contract.cast_summary(metadata,ple_ids)) == 40
    with pytest.raises(ValueError, match="layer 3"):
        contract.cast_summary(metadata,[*ple_ids,4])
    with pytest.raises(ValueError, match="coverage"):
        contract.cast_summary(metadata[:-1],ple_ids)
    metadata[ple_ids[0]-1]["observations"].pop()
    with pytest.raises(ValueError, match="layer 1"):
        contract.cast_summary(metadata,ple_ids)
    metadata[0]["observations"][0]["dtype"] = "bfloat16"
    with pytest.raises(ValueError, match="layer 0"):
        contract.cast_summary(metadata,ple_ids)


def test_longest_returns_all_ties_in_frozen_order():
    windows = json.loads(WINDOWS.read_bytes())["windows"]
    window = max(windows, key=lambda w:len(w["tokens"]))
    # Reuse the same observed token extent in two distinct protocol ordinals.
    panel = {"windows":[{**window,"id":"first"}, {**window,"id":"second"},windows[0]]}
    assert contract.longest(panel) == ("first", ["first","second"], len(window["tokens"]))
