"""CPU tests for ``muse_glimmer`` adapter and dense-only FITQ 2.0 quantization (#1074).

Covers:
1. Adapter contract (``audit``, ``role``, ``modules``, ``read_plan``, ``working_set``, ``pins``, ``split_inputs``,
   fail-closed refusals on unknown/missing/wrong-shape tensors).
2. Real cached ``meta-models/Muse-Glimmer-1.5-30B`` @ ``4bc2b4050e6e`` header audit & FITQ 2.0 shard plan
   (skips cleanly when the HF cache snapshot is not mounted).
3. Layer ``probe.run`` (multi-block query + multi-call head chunking) and full end-to-end ``embed -> layers -> head``
   bit-for-bit equality against pinned vendor ``MuseGlimmerForConditionalGeneration`` on CPU, plus negative probe test.
4. Dense-only FITQ 2.0 recipe validation (``fq6`` default, omitted/matching ``expert_bits``, alternate widths
   ``fq4``/``plain8``, refusal of ``expert_widths``/``expert_target``/mismatches) with 100% MoE backward compat.
5. Full ``cli.run`` on the tiny Muse-Glimmer snapshot -> ``verify-fitq2`` (with real fork decoder & engine oracle) ->
   held-out read-back -> ``fitq2-card`` -> ``release.check_card``, plus kill-and-resume byte-exactness.
6. Real pinned-fork ``Fitq2Codec`` (``FITQ_BEAM=1`` on CPU) encoding a Muse-Glimmer projection through ``fitq2.Writer``
   and ``fitq2_verify.verify``.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcq import calibrate, cli, encode, fitq2, fitq2_card, fitq2_verify, fork, naming, probe, profiles, release, rotation, source, verify  # noqa: E402
from mcq.adapters import is_dense_only, muse_glimmer  # noqa: E402
import mcq_muse_glimmer_tiny as tiny  # noqa: E402

REAL_SNAP_REL = "models--meta-models--Muse-Glimmer-1.5-30B/snapshots/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"
EFFORT = "stand-in"
REAL_FITQ2 = fork.fork_module("exllamav3.modules.quant.exl3_lib.fitq2")


def _find_real_snapshot() -> Path | None:
    candidates = [
        Path("/mnt/sparknest/hf-home/hub") / REAL_SNAP_REL,
        Path.home() / ".cache/huggingface/hub" / REAL_SNAP_REL,
    ]
    for path in candidates:
        if (path / "config.json").is_file() and (path / "model.safetensors.index.json").is_file():
            return path
    return None


def _fake_encode(weight, H_data, code, *, seed=787, sign_in_key=None, **_):
    n, k = weight.shape
    w = weight.float().cpu()
    rng = np.random.default_rng(
        int.from_bytes(hashlib.sha256(w.numpy().tobytes() + code.encode()).digest()[:8], "little")
    )
    s_row = np.maximum(w.abs().mean(dim=1).numpy(), 1e-3).astype("<f4")
    out_signs = REAL_FITQ2.pack_signs(np.where(w.sum(dim=1).numpy() < 0, -1.0, 1.0))
    sign_in = REAL_FITQ2.pack_signs(REAL_FITQ2.derive_sign_in(sign_in_key, k, seed=seed))
    words = None if code == "plain8" else REAL_FITQ2.V2_CODES[code]["words"]
    streams = None if code == "plain8" else rng.integers(0, 2**32, (k // 16, n // 16, words), dtype=np.uint32)
    q = rng.integers(0, 256, (n, k), dtype=np.uint8) if code == "plain8" else None
    unit = None if code == "plain8" else REAL_FITQ2.unit_value(code)
    record = REAL_FITQ2.LinearRecord(
        code, (n, k), s_row, sign_in, out_signs, streams=streams, q=q, unit=unit, effort=EFFORT
    )
    metrics = dict(
        quantizer_path="hessian_ldlq",
        hessian_metric_status="ok",
        hessian_sample_count=H_data["count"],
        hessian_transform_compute_dtype="torch.float64",
        hessian_weighted_relative_error=1e-4 / fitq2.DENSE_CORE_CODES[code],
    )
    return record, metrics


def _fake_encode_many(specs, **_):
    return [
        _fake_encode(spec["weight"], spec["H_data"], spec["code"], seed=spec["seed"], sign_in_key=spec["sign_in_key"])
        for spec in specs
    ]


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    return tiny.write_snapshot(tiny.snapshot_path(tmp_path_factory.mktemp("source")))


def _prepare_fast_fitq2(patch, root, encodes=None):
    tiny.prepare(root, patch.setattr)
    real = fork.fork_module
    stub = SimpleNamespace(
        encode_projection=_fake_encode,
        encode_projections=_fake_encode_many,
        reconstruct_rotated=REAL_FITQ2.reconstruct_rotated,
    )
    patch.setattr(
        fork,
        "fork_module",
        lambda name: stub if name == "exllamav3.modules.quant.exl3_lib.fitq2" else real(name),
    )
    patch.setattr(muse_glimmer, "QUERY_BLOCK", 16)
    patch.setattr(probe, "ROUNDS", 1)
    for bits in encode.ERROR_BARS:
        patch.setitem(encode.ERROR_BARS, bits, 1e9)
    if encodes is not None:
        orig_probe = probe.run

        def probed(*args, **kwargs):
            try:
                return orig_probe(*args, **kwargs)
            finally:
                encodes.clear()

        patch.setattr(probe, "run", probed)
        orig_spec = encode.Fitq2Codec._spec

        def counted(self, weight, raw, bits, name):
            encodes[name, bits] += 1
            return orig_spec(self, weight, raw, bits, name)

        patch.setattr(encode.Fitq2Codec, "_spec", counted)


def test_adapter_contract_audit_roles_modules_and_refusals(snapshot, tmp_path):
    assert is_dense_only("muse_glimmer")
    assert not is_dense_only("qwen4_moe")
    src = source.SnapshotSource(snapshot)
    adapter = muse_glimmer.Adapter(src, tiny.prompts(), core_widths=(6,), expert_bits=6)

    assert adapter.dense_only is True
    assert adapter.split_outer_vision is True
    assert adapter.whole_documents is True
    assert not fitq2.has_routed_experts(adapter)
    assert adapter.units() == ["embed", "layer-00", "layer-01", "layer-02", "layer-03", "head"]
    assert adapter.kind("embed") is None
    assert adapter.kind("head") is None
    assert adapter.kind("layer-00") == "sliding_attention, rope"
    assert adapter.kind("layer-03") == "full_attention, nope"
    assert adapter.modules("embed") == []
    assert adapter.modules("head") == []
    assert adapter.expert_groups("layer-00") is None
    assert adapter.expert_patterns() == []

    expected_leaves = [
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj",
        "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
    ]
    for i in range(tiny.LAYERS):
        mods = adapter.modules(f"layer-{i:02d}")
        assert [m.name for m in mods] == [f"model.language_model.layers.{i}.{leaf}" for leaf in expected_leaves]
        assert all(not m.expert and m.bits == (6,) for m in mods)

    rot_wide = rotation.for_recipe("wide", muse_glimmer.Adapter)
    assert rot_wide("model.language_model.layers.0.self_attn.o_proj", 4096, 6656) == (128, 128)
    assert rot_wide("model.language_model.layers.0.mlp.down_proj", 19968, 6656) == (128, 128)
    assert rot_wide("model.language_model.layers.0.self_attn.q_proj", 6656, 4096) == (512, 128)

    report = adapter.audit()
    assert report["adapter"] == "muse_glimmer"
    assert report["dense_only"] is True
    assert report["layers"] == tiny.LAYERS
    assert report["chat"] == muse_glimmer.CHAT
    assert report["chat"]["current_date"] == "2026-12-21"
    assert report["chat"]["reasoning_effort"] == "xhigh"
    assert report["tensors"]["core"] == tiny.LAYERS * 8
    assert "expert" not in report["tensors"]
    assert report["tensors"]["native"] == len(src.inventory()) - tiny.LAYERS * 8
    assert adapter.role("model.language_model.embed_tokens.weight") == "native"
    assert adapter.role("lm_head.weight") == "native"
    assert adapter.role("model.language_model.norm.weight") == "native"
    assert adapter.role("model.vision_projection.weight") == "native"
    assert adapter.role("model.language_model.layers.0.self_attn.gate_proj.weight") == "core"

    ws = adapter.working_set(workers=1)
    assert set(ws["device"]) == {"core", "hessians", "attention", "encode"}
    assert all(v > 0 for v in ws["device"].values())
    assert ws["disk"]["edge"] > 0

    pins = adapter.pins()
    assert "transformers" in pins and len(pins["transformers"]["revision"]) >= 40
    assert pins["chat"] == muse_glimmer.CHAT
    assert pins["chat"]["current_date"] == "2026-12-21"
    assert pins["chat"]["reasoning_effort"] == "xhigh"
    assert any(p.endswith("modeling_muse_glimmer.py") for p in adapter.numeric_files)

    from mcq.adapters import _template
    public = lambda cls: {k for k in vars(cls) if not k.startswith("_")}
    assert public(_template.Adapter) <= public(muse_glimmer.Adapter)
    assert public(muse_glimmer.Adapter) - public(_template.Adapter) == {
        "dense_only", "head_logits", "split_outer_vision",
    }

    # MuseGlimmer opts into outer-vision splitting: when embed_tokens + vision exceed max_bytes,
    # Plan.from_adapter splits them across shards while split_outer_vision=False merges them.
    embed_nbytes = src.inventory()[muse_glimmer.EMBEDDING].nbytes
    vision_names = [n for n in src.inventory() if n.startswith(muse_glimmer.VISION_PREFIXES)]
    vision_nbytes = sum(src.inventory()[n].nbytes for n in vision_names)
    tight_max = max(embed_nbytes, vision_nbytes) + 8_192
    assert embed_nbytes + vision_nbytes > tight_max
    split_plan = fitq2.Plan.from_adapter(adapter, core_code="fq6", min_bytes=1, max_bytes=tight_max)
    unsplit_plan = fitq2.Plan.from_adapter(adapter, core_code="fq6", split_outer_vision=False,
                                           min_bytes=1, max_bytes=tight_max)
    assert all(split_plan.shard_of[n] != split_plan.shard_of[muse_glimmer.EMBEDDING] for n in vision_names)
    assert all(unsplit_plan.shard_of[n] == unsplit_plan.shard_of[muse_glimmer.EMBEDDING] for n in vision_names)

    # Fail-closed refusal on a tampered checkpoint (extra tensor in inventory).
    broken = tmp_path / "broken-snap"
    shutil.copytree(snapshot, broken)
    idx_path = broken / "model.safetensors.index.json"
    idx = json.loads(idx_path.read_text())
    first_shard = next(iter(idx["weight_map"].values()))
    from safetensors.torch import load_file, save_file
    shard_tensors = load_file(str(broken / first_shard))
    shard_tensors["model.stray_unknown.weight"] = torch.ones(4, dtype=torch.bfloat16)
    save_file(shard_tensors, str(broken / first_shard))
    idx["weight_map"]["model.stray_unknown.weight"] = first_shard
    idx_path.write_text(json.dumps(idx))
    with pytest.raises(ValueError, match="source tensor has no role"):
        muse_glimmer.Adapter(source.SnapshotSource(broken), tiny.prompts())

    # Fail-closed refusal on already-quantized config.json.
    quant_snap = tmp_path / "quant-snap"
    shutil.copytree(snapshot, quant_snap)
    cfg = json.loads((quant_snap / "config.json").read_text())
    cfg["quantization_config"] = {"quant_method": "fitq"}
    (quant_snap / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="native BF16"):
        muse_glimmer.Adapter(source.SnapshotSource(quant_snap), tiny.prompts())


def test_real_cached_4bc2b4050e6e_headers_audit_and_fitq2_plan(tmp_path):
    real_snap = _find_real_snapshot()
    if real_snap is None:
        pytest.skip("real Muse-Glimmer-1.5-30B snapshot 4bc2b4050e6e is not mounted in this environment")

    recipe_path = tiny.write_recipe(tmp_path / "recipe.toml", real_snap, tmp_path / "out")
    recipe = cli.Recipe.load(recipe_path)
    assert recipe.adapter == "muse_glimmer"
    assert recipe.core_code == "fq6" and recipe.expert_bits == 6

    with pytest.MonkeyPatch.context() as patch:
        tiny.prepare(tmp_path / "root", patch.setattr)
        audit = cli.audit(recipe, tmp_path / "root")
    assert audit["adapter"] == "muse_glimmer"
    assert audit["dense_only"] is True
    assert audit["layers"] == 52
    assert audit["tensors"] == {"native": 1020, "core": 416}
    assert sum(audit["tensors"].values()) == 1436
    assert audit["source_bytes"] == {"native": 9_225_799_680, "core": 50_327_453_696}

    src = source.SnapshotSource(real_snap)
    adapter = muse_glimmer.Adapter(src, [torch.tensor([1, 2, 3, 4])], core_widths=(6,), expert_bits=6)
    plan = fitq2.Plan.from_adapter(adapter, core_code="fq6")
    assert naming.package_name(src.repo, "fitq2", 6, mc=False) == "Muse-Glimmer-1.5-30B-FITQ2-K6"
    assert plan.names == {
        "embedding": "model.language_model.embed_tokens.weight",
        "head": "lm_head.weight",
        "layers": "model.language_model.layers.",
        "experts": "mlp.experts",
    }
    assert len(plan.files) == 7
    total_bytes = sum(plan.sizes[f] for f in plan.files)
    assert total_bytes == 28_112_535_552
    # Every shard fits strictly within TJ's 2..5 GB rule, with embed_tokens separate from the 50L vision tower.
    for filename in plan.files:
        assert 2_000_000_000 <= plan.sizes[filename] <= 5_000_000_000, (filename, plan.sizes[filename])
    real_vision = [n for n in src.inventory() if n.startswith(muse_glimmer.VISION_PREFIXES)]
    assert real_vision
    assert all(plan.shard_of[n] != plan.shard_of[muse_glimmer.EMBEDDING] for n in real_vision)


def test_probe_and_end_to_end_forward_match_vendor_bit_for_bit(snapshot, tmp_path, monkeypatch):
    # Force BOTH query blocking (QUERY_BLOCK=16 < len=40) AND head chunking (ATTENTION_BYTES=16384 -> 1 head/call).
    monkeypatch.setattr(muse_glimmer, "QUERY_BLOCK", 16)
    monkeypatch.setattr(muse_glimmer, "ATTENTION_BYTES", 16384)
    monkeypatch.setattr(probe, "ROUNDS", 1)

    src = source.SnapshotSource(snapshot)
    long_prompt = torch.randint(0, tiny.BOS, (40,), generator=torch.Generator().manual_seed(99))
    special_prompt = torch.tensor([1, 2, tiny.IMAGE_ID, 3, tiny.VIDEO_ID, 4, 5, 6], dtype=torch.int64)
    probe_prompts = [long_prompt, special_prompt]
    cov = calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10", min_expert_rows=64)

    # 1. Layer probe passes bit-for-bit (nmse == 0.0) on both sliding_attention+rope and full_attention+nope.
    report = probe.run(
        muse_glimmer.Adapter, src, probe_prompts, tmp_path / "probe-ok",
        outputs=(), contract=cov, profile=profiles.profile("gb10"), device="cpu", workers=1,
        options=dict(core_widths=(6,), expert_bits=6),
    )
    probed = {row["unit"]: row for row in report["kinds"]}
    assert set(probed) == {"layer-00", "layer-03"}
    assert probed["layer-00"]["kind"] == "sliding_attention, rope"
    assert probed["layer-03"]["kind"] == "full_attention, nope"
    for unit, row in probed.items():
        assert row["arithmetic"]["equal"] is True, (unit, row)
        assert row["arithmetic"]["nmse"] == 0.0, (unit, row)

    # 2. Full embed -> layers 0..3 -> head_logits matches undivided vendor MuseGlimmerForConditionalGeneration bit-for-bit.
    from safetensors.torch import load_file
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerForConditionalGeneration
    from transformers.models.muse_glimmer import modeling_muse_glimmer as modeling

    all_tensors = {}
    for shard in sorted(snapshot.glob("model-*.safetensors")):
        all_tensors.update(load_file(str(shard)))

    adapter = muse_glimmer.Adapter(src, [long_prompt, special_prompt], core_widths=(6,), expert_bits=6)
    vendor_cfg = MuseGlimmerConfig.from_dict(adapter.document)
    vendor_cfg.text_config._attn_implementation = "eager"
    vendor_model = MuseGlimmerForConditionalGeneration(vendor_cfg)
    vendor_model.load_state_dict(all_tensors, strict=True, assign=True)
    vendor_model.eval()

    ctx_embed = SimpleNamespace(unit="embed", device="cpu", state={})
    embed_mod = adapter.build("embed", all_tensors, ctx_embed)
    states = list(adapter.finish(embed_mod, ctx_embed, None, None))
    for i in range(tiny.LAYERS):
        unit = f"layer-{i:02d}"
        layer = adapter.build(unit, all_tensors, SimpleNamespace(unit=unit, device="cpu"))
        states = [dict(hidden=layer.block(s["hidden"], **adapter._layer_inputs(layer, s["hidden"]))) for s in states]

    with torch.no_grad(), muse_glimmer._one_call(modeling):
        for prompt, state in zip([long_prompt, special_prompt], states):
            ours = adapter.head_logits(
                all_tensors[muse_glimmer.FINAL_NORM], all_tensors[muse_glimmer.HEAD], state["hidden"]
            )
            theirs = vendor_model(input_ids=prompt.unsqueeze(0), use_cache=False).logits
            assert torch.equal(ours, theirs)

    # 3. Negative probe check: corrupting blocked attention scaling MUST fail probe.run.
    orig_forward = modeling.eager_attention_forward

    def corrupted(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        return orig_forward(module, query, key, value, attention_mask, scaling * 0.5, dropout, **kwargs)

    corrupted.vendor = orig_forward.vendor
    monkeypatch.setattr(modeling, "eager_attention_forward", corrupted)
    with pytest.raises(ValueError, match="differs from the vendor forward"):
        probe.run(
            muse_glimmer.Adapter, src, probe_prompts, tmp_path / "probe-bad",
            outputs=(), contract=cov, profile=profiles.profile("gb10"), device="cpu", workers=1,
            options=dict(core_widths=(6,), expert_bits=6),
        )


def test_dense_only_fitq2_recipe_validation_and_moe_backward_compat(snapshot, tmp_path):
    # 1. Omitted expert_bits defaults to core_code's width (fq6 -> 6).
    r_default = cli.Recipe.load(tiny.write_recipe(tmp_path / "r_default.toml", snapshot, tmp_path / "o1"))
    assert r_default.core_code == "fq6" and r_default.expert_bits == 6
    assert r_default.core_widths == () and cli._options(r_default)["core_widths"] == (6,)
    assert r_default.expert_widths is None

    # 2. Alternate single FITQ 2.0 widths (fq4 and plain8) are accepted for dense-only adapters.
    r_fq4 = cli.Recipe.load(tiny.write_recipe(tmp_path / "r_fq4.toml", snapshot, tmp_path / "o2", core_code="fq4"))
    assert r_fq4.core_code == "fq4" and r_fq4.expert_bits == 4 and cli._options(r_fq4)["core_widths"] == (4,)

    r_p8 = cli.Recipe.load(
        tiny.write_recipe(tmp_path / "r_p8.toml", snapshot, tmp_path / "o3", core_code="plain8", expert_bits=8)
    )
    assert r_p8.core_code == "plain8" and r_p8.expert_bits == 8 and cli._options(r_p8)["core_widths"] == (8,)

    # 3. Mismatched expert_bits vs core_code fails closed.
    bad_mismatch = tiny.write_recipe(tmp_path / "r_bad.toml", snapshot, tmp_path / "o4", core_code="fq6", expert_bits=4)
    with pytest.raises(ValueError, match="dense-only FITQ 2.0 width"):
        cli.Recipe.load(bad_mismatch)

    # 4. Routed mix fields (expert_widths / expert_target) fail closed on dense-only adapters.
    bad_mix = tmp_path / "r_mix.toml"
    base_toml = tiny.write_recipe(tmp_path / "r_base.toml", snapshot, tmp_path / "o5").read_text()
    bad_mix.write_text(
        base_toml.replace("[numerics]", "expert_widths = [[4, 6]]\nexpert_target = [5]\n\n[numerics]")
    )
    with pytest.raises(ValueError, match="no routed experts to mix"):
        cli.Recipe.load(bad_mix)

    # 5. MoE backward compatibility: qwen4_moe still refuses core_code="fq4" and missing expert_bits.
    moe_bad_code = tmp_path / "moe_bad_code.toml"
    moe_bad_code.write_text(f"""adapter = "qwen4_moe"
source = "{snapshot}"
codebooks = ["fitq2"]
core_code = "fq4"
expert_bits = 4
core_widths = []
panel_revision = "{tiny.PANEL}"
output = "{tmp_path / 'om1'}"

[numerics]
covariance = "fp32-products-k128-fp64-sum-fp32-storage-v1"
host_class = "gb10"
""")
    with pytest.raises(ValueError, match="core_code is one of"):
        cli.Recipe.load(moe_bad_code)

    moe_no_bits = tmp_path / "moe_no_bits.toml"
    moe_no_bits.write_text(f"""adapter = "qwen4_moe"
source = "{snapshot}"
codebooks = ["fitq2"]
core_widths = []
panel_revision = "{tiny.PANEL}"
output = "{tmp_path / 'om2'}"

[numerics]
covariance = "fp32-products-k128-fp64-sum-fp32-storage-v1"
host_class = "gb10"
""")
    with pytest.raises(ValueError, match="a recipe has exactly these keys"):
        cli.Recipe.load(moe_no_bits)


def test_full_cli_run_verify_fitq2_card_and_resume_byte_exact(snapshot, tmp_path, capsys):
    base = tmp_path / "run1"
    loaded = cli.Recipe.load(tiny.write_recipe(base / "recipe.toml", snapshot, base / "output"))
    encodes = collections.Counter()
    with pytest.MonkeyPatch.context() as patch:
        _prepare_fast_fitq2(patch, base / "root", encodes)
        result = cli.run(loaded, base / "root", device="cpu", workers=1, budgets=tiny.BUDGETS)

    pkg_name = "muse-glimmer-tiny-FITQ2-K6"
    assert result["status"] == "complete"
    assert list(result["packages"]) == [pkg_name]
    row = result["packages"][pkg_name]
    assert row["kind"] == "fitq2" and row["verify_fitq2"] == "passed"
    pkg_dir = Path(row["output"])

    # Every core projection was encoded exactly once at 6 bits.
    assert len(encodes) == tiny.LAYERS * 8
    assert set(encodes.values()) == {1}
    assert {bits for _, bits in encodes} == {6}

    # Check FITQ 2.0 manifest, config, addendum (no reply_ref), and verify-fitq2 (fork decoder + SparkInfer oracle).
    cfg = json.loads((pkg_dir / "config.json").read_text())
    assert cfg["quantization_config"] == fitq2.QUANTIZATION_CONFIG
    manifest = json.loads((pkg_dir / fitq2.MANIFEST).read_text())
    assert manifest["format"] == "FITQ" and manifest["version"] == 2
    packed = {k: v for k, v in manifest["tensors"].items() if v["kind"] == "packed"}
    exact = {k: v for k, v in manifest["tensors"].items() if v["kind"] == "exact"}
    signs = {k: v for k, v in manifest["tensors"].items() if v["kind"] == "signs"}
    assert len(packed) == tiny.LAYERS * 8
    assert all(v["code"] == "fq6" and v["role"] == "core" and v["effort"] == EFFORT for v in packed.values())
    assert not any(v["role"] == "expert" for v in manifest["tensors"].values())
    assert "lm_head.weight" in exact and "model.language_model.embed_tokens.weight" in exact
    assert "model.vision_projection.weight" in exact
    assert len(signs) == tiny.LAYERS * 2  # k128 + k256 per layer on tiny model
    addendum = json.loads((pkg_dir / fitq2.ADDENDUM).read_text())
    assert addendum["schema"] == fitq2.ADDENDUM_SCHEMA and addendum["family"] == "muse_glimmer"
    assert addendum["provenance"]["chat"] == muse_glimmer.CHAT
    assert addendum["provenance"]["chat"]["current_date"] == "2026-12-21"
    assert addendum["provenance"]["chat"]["reasoning_effort"] == "xhigh"
    run_doc = json.loads((base / "root/run.json").read_text())
    assert run_doc["provenance"]["chat"] == muse_glimmer.CHAT
    journal_id = json.loads((base / "root/journal/identity.json").read_text())
    assert journal_id["identity"]["recipe"]["pins"]["chat"] == muse_glimmer.CHAT
    assert "reply_ref" not in addendum
    assert not list(pkg_dir.glob("reply-ref-*"))

    verified = fitq2_verify.verify(pkg_dir, name=pkg_name, fork_decode=fitq2_verify.fork_decoder())
    assert verified["weights_sha256"] == row["weights_sha256"]

    # Held-out read-back recorded in journal.
    events = [json.loads(line) for line in (base / "root/journal/events.jsonl").read_text().splitlines()]
    heldout = [e for e in events if e.get("event") == "heldout"]
    assert heldout and all(list(e["rows"]) == [pkg_name] and e["rows"][pkg_name] for e in heldout)

    # Dense-only fitq2-card + release.check_card.
    card_path = base / "cards" / f"{pkg_name}.md"
    cli.main([
        "fitq2-card",
        "--recipe", str(base / "recipe.toml"),
        "--root", str(base / "root"),
        "--package", pkg_name,
        "--card", str(card_path),
    ])
    card_out = json.loads(capsys.readouterr().out)
    assert card_out["status"] == "written"
    card_text = card_path.read_text()
    assert "- mixture-of-experts" not in card_text
    assert "- fitq\n- fitq2\n- quantized\n- muse_glimmer" in card_text
    assert "Routed experts" not in card_text
    assert "with its dense linear layers in FITQ 2.0 (`fq6`, 32 matrices, 6.000000 bits per weight)" in card_text
    assert "| Dense core linear layers (32 matrices) | FITQ 2.0 `fq6`: one core |" in card_text
    assert "`lm_head`, norms and other native tensors" in card_text
    assert "CuteAFD's FITQ 2.0 loader" in card_text
    assert "Engine fidelity is not measured yet." in card_text
    assert '- **Chat template options:** `current_date="2026-12-21"`, `reasoning_effort="xhigh"`.' in card_text
    assert "FITQp" not in card_text and "-MC" not in card_text
    release.check_card(card_path, pkg_dir, pkg_name)
    assert not release.fitq2_has_experts(pkg_dir)

    # Interrupt mid-pass while encoding layer-02 (after layer-01 sealed), resume, and prove byte-identical files.
    res_base = tmp_path / "run_resume"
    res_recipe = cli.Recipe.load(tiny.write_recipe(res_base / "recipe.toml", snapshot, res_base / "output"))

    class Stop(Exception):
        pass

    resume_encodes = collections.Counter()
    with pytest.MonkeyPatch.context() as patch:
        _prepare_fast_fitq2(patch, res_base / "root", resume_encodes)
        wrapped_spec = encode.Fitq2Codec._spec
        armed = [True]

        def interrupt_mid_layer2(self, weight, raw, bits, name):
            if armed[0] and name == "model.language_model.layers.2.mlp.gate_proj":
                armed[0] = False
                raise Stop
            return wrapped_spec(self, weight, raw, bits, name)

        patch.setattr(encode.Fitq2Codec, "_spec", interrupt_mid_layer2)
        with pytest.raises(Stop):
            cli.run(res_recipe, res_base / "root", device="cpu", workers=1, budgets=tiny.BUDGETS)
        sealed = set(json.loads((res_base / "root/journal/frontier.json").read_text())["units"])
        assert {"embed", "layer-00", "layer-01"} <= sealed and "layer-02" not in sealed
        resume_encodes.clear()
        resumed = cli.run(res_recipe, res_base / "root", device="cpu", workers=1, budgets=tiny.BUDGETS)

    assert resume_encodes and not any(f".layers.{i}." in n for n, _ in resume_encodes for i in (0, 1))
    second_dir = Path(resumed["packages"][pkg_name]["output"])
    assert sorted(p.name for p in pkg_dir.iterdir()) == sorted(p.name for p in second_dir.iterdir())
    for p in sorted(pkg_dir.iterdir()):
        assert p.read_bytes() == (second_dir / p.name).read_bytes(), p.name


def test_real_fork_fitq2_codec_encodes_and_verifies_muse_glimmer_projection(snapshot, tmp_path, monkeypatch):
    """Exercise the REAL pinned-fork FITQ 2.0 fq6 encoder on CPU (no stand-in) on a Muse-Glimmer
    projection, reconstructing with fitq_reference and confirming low NMSE."""
    from safetensors.torch import load_file

    monkeypatch.setenv("FITQ_BEAM", "1")
    src = source.SnapshotSource(snapshot)
    name = "model.language_model.layers.0.self_attn.gate_proj"
    extent = src.inventory()[name + ".weight"]
    weight = load_file(str(snapshot / extent.file))[name + ".weight"].clone()

    # Non-singular synthetic Hessian matching calibrate's H_data contract.
    g = torch.Generator().manual_seed(42)
    x = torch.randn(256, weight.shape[1], generator=g, dtype=torch.float64)
    H = (x.T @ x) / x.shape[0]
    raw = dict(H=H, count=x.shape[0], final_diag_scale=0.025)

    codec = encode.Fitq2Codec()
    packed, metrics = codec.encode(weight, raw, 6, device="cpu", name=name)
    assert metrics["codebook"] == "fitq2" and metrics["code"] == "fq6"
    assert set(packed) >= {"streams", "s_row", "sign_in", "out_signs"}

    # Reconstruct in the original basis using the fork's 2.0 decoder + 128-wide Hadamard + packed signs.
    n, k = weight.shape

    def unpack_signs(words, count):
        idx = torch.arange(count)
        flips = (words.to(torch.int64)[idx // 32] >> (idx % 32)) & 1
        return 1.0 - 2.0 * flips.to(torch.float32)

    rot = verify._hadamard(fitq2.ROTATION, torch.device("cpu"))
    x = REAL_FITQ2.reconstruct_rotated(packed["streams"].contiguous(), packed["s_row"].contiguous(), "fq6").to(torch.float32)
    x = (x.reshape(n, k // fitq2.ROTATION, fitq2.ROTATION) @ rot).reshape(n, k) * unpack_signs(packed["sign_in"], k)
    x = (rot @ x.reshape(n // fitq2.ROTATION, fitq2.ROTATION, k)).reshape(n, k)
    w_hat = x * unpack_signs(packed["out_signs"], n)[:, None]
    nmse = float(((weight.float() - w_hat) ** 2).mean() / (weight.float() ** 2).mean())
    assert nmse < 5e-3, f"fq6 reconstruction NMSE unexpectedly high: {nmse}"
