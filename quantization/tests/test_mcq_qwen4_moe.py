"""The Qwen4 MoE adapter on a small snapshot with the real config shape (CPU), on the vendor Transformers 5.26.0
overlay: collected with the suite, the module re-runs itself there (``mcq_vendor_overlay``); without the overlay it skips.
"""
import contextlib
import json
from pathlib import Path
import sys

import pytest
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mcq_vendor_overlay as overlay  # noqa: E402


if not overlay.inner():
    def test_the_qwen4_moe_suite_runs_on_the_vendor_overlay(tmp_path):
        overlay.run_on_overlay(__file__, tmp_path)

else:
    import copy
    import hashlib
    import shutil
    from types import SimpleNamespace

    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from mcq import adapters, calibrate, cli, encode, journal as journaling, probe, profiles, source as sourcing, verify
    from mcq.adapters import load, qwen4_moe
    import mcq_qwen4_moe_tiny as tiny

    PREFIX = "model.language_model."
    REAL = Path("/mnt/sparknest/hf-home/hub/models--Qwen--Qwen4-35B-A3B/snapshots/"
                "c06f0c19d9411aba77f8d5948f69ae825c7161cb")
    PANEL = Path("/mnt/sparknest/hf-home/hub/datasets--wrldsuksgo2mars--agentic-quant-panel-v3/snapshots/"
                 "e3ac6ee6126f469e37ddf879a6cb2dccc10c6c99")

    @pytest.fixture(scope="module")
    def snapshot(tmp_path_factory):
        return tiny.write_snapshot(tiny.snapshot_path(tmp_path_factory.mktemp("qwen4-moe")))

    @pytest.fixture(scope="module")
    def adapter(snapshot):
        return qwen4_moe.Adapter(sourcing.SnapshotSource(snapshot), tiny.prompts())

    @pytest.mark.parametrize("core_code", ["fq4p5", "fq5", "fq5p5", "fq6"])
    def test_fitq2_plan_and_verify_with_quantized_mtp_core_and_mixed_experts(tmp_path, monkeypatch, core_code):
        """A FITQ 2.0 plan from the real Qwen4 adapter with 128-multiple projections: all eight MTP block projections
        serialize at the core code in the core stack (beside MTP native tensors, sharing L{n}.in.core.k* signs), while MTP routed
        experts follow the mixed allocation in the mtp stack (sharing L{n}.in.mtp.k* signs), and verify passes."""
        from mcq import allocate, fitq2, fitq2_verify
        import numpy as np

        base_cfg = tiny.text_config
        monkeypatch.setattr(tiny, "text_config", lambda: dict(
            base_cfg(), num_attention_heads=4, num_key_value_heads=2, indexer_n_heads=3, indexer_kv_heads=1))
        snap = tiny.write_snapshot(tiny.snapshot_path(tmp_path / "source"))
        options = cli._options(SimpleNamespace(core_code=core_code, expert_bits=3.5))
        adapter = qwen4_moe.Adapter(sourcing.SnapshotSource(snap), tiny.prompts(), **options)
        mix = allocate.Ladder((2.5, 3.5), 3, allocate.matrices(adapter), encode.Fitq2Codec())
        plan = fitq2.Plan.from_adapter(adapter, core_code=core_code, mix=mix, min_bytes=1, max_bytes=2_000_000)
        mtp_layer = tiny.LAYERS
        envelope = {"mtp.fc_embedding.weight", "mtp.fc_hidden.weight"}
        assert qwen4_moe.SHARED_ROLES == dict.fromkeys(envelope, adapters.MTP_ENVELOPE)
        for name in envelope:
            rec = plan.records[name]
            assert (rec["kind"], rec["dtype"], rec["unit"], rec["shape"]) == (
                "exact", "BF16", "mtp", [tiny.WIDTH, tiny.WIDTH])
        mtp_core = {
            "mtp.layers.0.self_attn.q_proj.weight", "mtp.layers.0.self_attn.k_proj.weight",
            "mtp.layers.0.self_attn.v_proj.weight", "mtp.layers.0.self_attn.indexer.index_qk_proj.weight",
            "mtp.layers.0.self_attn.o_proj.weight", "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
            "mtp.layers.0.mlp.shared_expert.up_proj.weight", "mtp.layers.0.mlp.shared_expert.down_proj.weight",
        }
        core_shards = set()
        for name in mtp_core:
            rec = plan.records[name]
            assert (rec["kind"], rec["code"], rec["role"], rec["stack"], rec["layer"]) == (
                "packed", core_code, "core", "core", mtp_layer), name
            assert rec["sign_in"] == f"L{mtp_layer}.in.core.k{rec['shape'][1]}", name
            core_shards.add(plan.shard_of[name])
        assert len(core_shards) == 1
        assert plan.shard_of["mtp.pre_fc_norm_embedding.weight"] in core_shards
        assert plan.shard_of["mtp.layers.0.mlp.gate.weight"] in core_shards
        mtp_experts = [name for name, rec in plan.records.items()
                       if name.startswith("mtp.layers.0.mlp.experts.") and rec["kind"] == "packed"]
        assert len(mtp_experts) == 3 * tiny.EXPERTS
        assert {plan.records[name]["stack"] for name in mtp_experts} == {"mtp"}
        assert {plan.records[name]["role"] for name in mtp_experts} == {"expert"}
        assert {plan.records[name]["sign_in"] for name in mtp_experts} == {f"L{mtp_layer}.in.mtp.k{tiny.WIDTH}"}
        assert len({plan.shard_of[name] for name in mtp_experts}) == 1
        assert plan.shard_of[mtp_experts[0]] not in core_shards
        # Decide every routed layer's mixed widths, write synthetic records, and verify the full package.
        rng = np.random.default_rng(1079)
        signs = {}

        def sign_for(k):
            return signs.setdefault(k, rng.integers(0, 2 ** 32, k // 32, dtype=np.uint32))

        journal = journaling.Journal(tmp_path / "journal", tmp_path / "out", dict(test="qwen4-fitq2"),
                                     [f"pkg/{name}" for name in plan.files])
        try:
            sink = fitq2.Writer(journal, plan, adapter, directory="pkg", provenance=dict(schema="test"))
            for unit in plan.units:
                if unit in mix.layers:
                    relative = {m.name: float(i + 1) for i, m in enumerate(mix.layers[unit])}
                    energy = {e: 1.0 for e in range(tiny.EXPERTS)}
                    uses = {e: 64 for e in range(tiny.EXPERTS)}
                    plan.decide({f"{name}.weight": fitq2.code_for_width(bits)
                                 for name, bits in mix.choose(unit, relative, energy, uses).items()})
                if unit == "mtp":
                    reads = adapter.read_plan(unit)
                    with adapter.source.open(reads, tmp_path / "prefetch") as prefetcher:
                        for read in reads:
                            with prefetcher.take(read.id) as lease:
                                sink.original(unit, lease)
                for name in plan.order:
                    rec = plan.records[name]
                    if rec["unit"] != unit or rec["kind"] == "signs":
                        continue
                    if rec["kind"] == "exact":
                        if unit == "mtp":
                            continue
                        raw = rng.integers(0, 256, fitq2._nbytes(rec["dtype"], rec["shape"]), dtype=np.uint8)
                        sink.exact(unit, name, raw)
                    else:
                        n, k = rec["shape"]
                        code = rec["code"]
                        s_row = (rng.random(n, dtype=np.float32) + np.float32(0.5)) * np.float32(1e-2)
                        out_signs = rng.integers(0, 2 ** 32, n // 32, dtype=np.uint32)
                        streams = rng.integers(0, 2 ** 32, (k // 16, n // 16, fitq2.CODES[code]["words"]),
                                               dtype=np.uint32)
                        sink.linear(unit, name, fitq2.LinearRecord(code, (n, k), s_row, sign_for(k), out_signs,
                                                                   streams=streams, unit=fitq2.unit_value(code)))
                sink.seal(unit)
                journal.seal(unit)
            sink.finalize(None)
        finally:
            journal.close()
        report = fitq2_verify.verify(tmp_path / "out/pkg")
        assert report["status"] == "passed" and set(report["groups"]) == {"core", "experts", "mtp", "tables"}
        manifest = json.loads((tmp_path / "out/pkg" / fitq2.MANIFEST).read_text())
        assert manifest["tensors"]["lm_head.weight"]["code"] == core_code
        assert {rec["code"] for rec in manifest["tensors"].values() if rec.get("role") == "core"} == {core_code}
        assert {manifest["tensors"][name]["code"] for name in mtp_experts} == {"fq2p5", "fq3p5"}

        index = json.loads((snap / "model.safetensors.index.json").read_text())["weight_map"]
        for name in envelope:
            entry = manifest["tensors"][name]
            shard = manifest["meta"]["shards"][entry["shard"]]
            with safe_open(str(snap / index[name]), "pt") as file:
                expected = journaling.tensor_bytes(file.get_tensor(name))
            assert fitq2_verify._read_part(sink.output, shard, entry["parts"]["data"]) == bytes(expected)

    def test_fitq2_plan_reads_the_adapter_and_refuses_n_tails(snapshot):
        """A FITQ 2.0 plan from the real adapter: its K6 module set at fq6, the MTP experts in their own stack. The
        tiny snapshot's 64-wide k/v projections have no 128-multiple N, which the engine's kernels refuse."""
        from mcq import fitq2
        adapter = qwen4_moe.Adapter(sourcing.SnapshotSource(snapshot), tiny.prompts(), core_widths=(6,))
        with pytest.raises(ValueError, match=r"k_proj.weight: FITQ 2.0 matrices here are \[N, K\] with N and K "
                                             "multiples of 128, not \\[64, 128\\]"):
            fitq2.Plan.from_adapter(adapter)

    def test_fitq2_plan_keeps_outer_vision_unsplit_for_qwen4_moe(snapshot):
        """Review #3917: ``qwen4_moe`` does not opt into outer-vision splitting, so its FITQ 2.0 plan is
        byte-identical to ``split_outer_vision=False`` even when ``embed_tokens`` + ``model.visual.*`` > ``max_bytes``."""
        from mcq import fitq2
        src = sourcing.SnapshotSource(snapshot)
        # embed + layer-00 (GDN, all 128-aligned) + head exercises real Qwen4 embed_tokens + model.visual.*.
        ad = qwen4_moe.Adapter(src, tiny.prompts(), core_widths=(6,), expert_bits=4,
                               units=["embed", "layer-00", "head"])
        vis_names = [n for n in src.inventory() if n.startswith("model.visual.")]
        embed_bytes = src.inventory()[PREFIX + "embed_tokens.weight"].nbytes
        vis_bytes = sum(src.inventory()[n].nbytes for n in vis_names)
        bounds = dict(min_bytes=1, max_bytes=max(embed_bytes, vis_bytes) + min(embed_bytes, vis_bytes) // 2)
        assert embed_bytes + vis_bytes > bounds["max_bytes"]
        default = fitq2.Plan.from_adapter(ad, **bounds)
        unsplit = fitq2.Plan.from_adapter(ad, split_outer_vision=False, **bounds)
        split = fitq2.Plan.from_adapter(ad, split_outer_vision=True, **bounds)
        assert (default.files, default.group, default.shard_of, default.sizes, default.data_offsets, default.slots) == (
            unsplit.files, unsplit.group, unsplit.shard_of, unsplit.sizes, unsplit.data_offsets, unsplit.slots)
        assert all(default.header(f) == unsplit.header(f) for f in default.files)
        assert all(default.shard_of[n] == default.shard_of[PREFIX + "embed_tokens.weight"] for n in vis_names)
        assert any(split.shard_of[n] != split.shard_of[PREFIX + "embed_tokens.weight"] for n in vis_names)

    def test_mc_compact_views_require_integer_k6_or_k8(snapshot, tmp_path):
        from mcq import fork, writer

        recipe = tiny.write_recipe(tmp_path / "recipe.toml", snapshot, tmp_path / "out", codebooks=("mul1",))
        valid = recipe.read_text()
        source = sourcing.SnapshotSource(snapshot)
        codebook = fork.codebook("mul1")
        adapter = qwen4_moe.Adapter(source, tiny.prompts(), core_widths=cli.Recipe.load(recipe).core_widths)
        plan = writer.Plan(adapter, codebook)
        assert plan.views == ("original", "k8-compact", "k6-compact")
        journal = journaling.Journal(tmp_path / "journal", tmp_path / "out", dict(test=1),
                                     [f"mul1/{name}" for name in plan.files])
        try:
            sink = writer.Writer(journal, plan, adapter, codebook, directory="mul1", provenance={})
            for filename, data in sink._metadata.items():
                (sink.output / filename).write_bytes(data)
        finally:
            journal.close()
        verify._storage_records(sink.output, plan, codebook)
        verify._core_widths(sink.output, plan)
        config = sink.output / "config.k6.json"
        document = json.loads(config.read_text())
        document["text_config"]["quantization_config"]["core_bits"] = 6.0
        config.write_text(json.dumps(document))
        with pytest.raises(ValueError, match="declares core_bits"):
            verify._core_widths(sink.output, plan)

        for bits in (4, 4.5, 5, 5.5, 6.0, 8.0):
            recipe.write_text(valid.replace("[8, 6]", f"[{bits}]"))
            with pytest.raises(ValueError, match="core widths|invalid recipe field types"):
                cli.Recipe.load(recipe)
            with pytest.raises(ValueError, match="core widths"):
                writer.Plan(qwen4_moe.Adapter(source, tiny.prompts(), core_widths=(bits,)), codebook)

    @torch.inference_mode()
    def test_fitq2_dense_head_roundtrip(snapshot, tmp_path, monkeypatch):
        """Encode the tiny vendor head from its actual calibration activations with the pinned fork's FITQ 2.0 encoder,
        write it through MCQ's FITQ 2.0 writer and read its sealed bytes back: every tile decodes alike in the fork, the
        tool's 2.0 reference and the engine oracle."""
        import numpy as np
        from mcq import fitq2, fitq2_verify, fitq_reference, fork

        prompts = tiny.prompts()
        boundaries = _boundaries(snapshot, prompts, tmp_path / "pass")
        source = sourcing.SnapshotSource(snapshot)
        adapter = qwen4_moe.Adapter(source, prompts, units=["embed", "head"])
        head = _built(adapter, "head", tmp_path / "head")
        contract = calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10")
        acc = contract.accumulator(tiny.WIDTH, "cpu")
        for record in boundaries[f"layer-{tiny.LAYERS - 1:02d}"]:
            acc.add(head.mixer(record["hidden"]))
        encoder = fork.fork_module("exllamav3.modules.quant.exl3_lib.fitq2")
        quant = fork.fork_module("exllamav3.modules.quant.exl3_lib.quantize")
        shape = tuple(head.head.shape)
        assert shape == (tiny.VOCAB, tiny.WIDTH)
        # The fork uses CUDA stream contexts unconditionally, even for CPU tensors. Only the stream contexts change
        # here; the actual reference encoder runs at a bounded CPU beam.
        with monkeypatch.context() as patch:
            patch.setattr(quant, "get_quant_stream", lambda device: torch.cpu.current_stream())
            patch.setattr(quant, "quant_stream_scope", lambda device: contextlib.nullcontext(torch.cpu.current_stream()))
            patch.setattr(torch.cuda, "current_stream", lambda device=None: torch.cpu.current_stream())
            patch.setattr(torch.cuda, "stream", torch.cpu.stream)
            encoded = {code: encoder.encode_projection(head.head, calibrate.raw_hessian(acc), code, device="cpu",
                                                       keep=1)
                       for code in ("fq4p5", "fq5", "fq5p5")}
        oracle = verify._reference_module("fitq2_trellis.py")
        names = dict(embedding=PREFIX + "embed_tokens.weight", experts="mlp.experts", head="lm_head.weight",
                     layers=PREFIX + "layers.")
        package_source = SimpleNamespace(source=source, document=adapter.document, assets=(), name="qwen4-head",
                                         complete=True)
        for code, (record, metrics) in encoded.items():
            assert record.code == code and record.shape == shape and record.unit == fitq2.unit_value(code)
            assert 0 < metrics["hessian_weighted_relative_error"] < 1
            plan = fitq2.Plan([fitq2.Linear("lm_head.weight", code, shape, "head", -1, "core", "head")], names=names,
                              model_type="qwen4_moe", min_bytes=1)
            journal = journaling.Journal(tmp_path / code / "journal", tmp_path / code / "out", dict(test=code),
                                         [f"{code}/{name}" for name in plan.files])
            try:
                sink = fitq2.Writer(journal, plan, package_source, directory=code, provenance={})
                sink.linear("head", "lm_head.weight", record)
                sink.seal("head")
                journal.seal("head")
                sink.finalize(None)
            finally:
                journal.close()
            report = fitq2_verify.verify(sink.output, fork_decode=fitq2_verify.fork_decoder())
            assert [row["comparison"] for row in report["decode"]] == [
                "mcq-reference+engine-oracle-exact+fork-v2-decoder-exact"]
            # Every tile of the sealed bytes, at the serialized FP32 scales.
            manifest = json.loads((sink.output / fitq2.MANIFEST).read_text())
            entry = manifest["tensors"]["lm_head.weight"]
            shard = manifest["meta"]["shards"][entry["shard"]]
            words = fitq_reference.V2_CODES[code][0]
            streams = np.frombuffer(fitq2_verify._read_part(sink.output, shard, entry["parts"]["streams"]), "<u4")
            s_row = np.frombuffer(fitq2_verify._read_part(sink.output, shard, entry["parts"]["s_row"]), "<f4")
            assert np.array_equal(streams, np.asarray(record.streams).reshape(-1))
            assert np.array_equal(s_row.view(np.uint32), np.asarray(record.s_row, np.float32).view(np.uint32))
            q = fitq_reference.v2_codes(streams.reshape(tiny.WIDTH // 16, tiny.VOCAB // 16, words), code, *shape)
            tiles = streams.reshape(-1, words)
            assert np.array_equal(fitq_reference.v2_values(tiles, code),
                                  fitq2_verify._oracle_values(oracle, tiles, code))
            expected = fitq_reference.v2_rotated(q, code, s_row)
            actual = np.asarray(encoder.reconstruct_rotated(streams.reshape(tiny.WIDTH // 16, tiny.VOCAB // 16, words),
                                                            s_row, code))
            assert actual.shape == shape and np.array_equal(actual.view(np.uint32), expected.view(np.uint32))

        # Intact headers and records cannot certify a corrupted scale payload.
        path, start, _ = fitq2_verify._part_extent(sink.output, shard, entry["parts"]["s_row"])
        with path.open("r+b") as file:
            file.seek(start)
            file.write(bytes(4))
        with pytest.raises(fitq2_verify.Problems, match="positive normal FP32"):
            fitq2_verify.verify(sink.output)

    def probes():
        return tiny.prompts(tiny.HELDOUT, seed=8)

    def _copy(snapshot, other, tensors=None):
        """A copy of the tiny snapshot (symlinked shards) with ``tensors`` replacing one shard's."""
        shutil.copytree(snapshot.parents[2], other)
        copied = other / snapshot.relative_to(snapshot.parents[2])
        if tensors is not None:
            shard = copied / "model-00001-of-00002.safetensors"
            save_file(tensors(load_file(str(shard))), str(shard))
        return copied

    def test_a_long_prompt_runs_in_bounded_blocks_with_the_results_of_whole_calls(adapter, monkeypatch):
        """A whole document never builds a [heads, T, T] weight, a [T, heads, pools] score or a [T, T] mask. The selected
        tokens equal the vendor indexer's one call, and the attention equals one call over all heads per query block,
        bit for bit, however few heads the byte budget leaves per call."""
        _, modeling = qwen4_moe._vendor()
        eager, builder = modeling.eager_attention_forward.vendor, modeling.build_attention_mask_from_topk.vendor
        indexer = modeling.Qwen4MoeTextQSAIndexer.forward.vendor
        config = copy.deepcopy(adapter.config)
        config.hidden_size, config.num_attention_heads, config.num_key_value_heads, config.head_dim = 256, 8, 2, 64
        generator, block, length = torch.Generator().manual_seed(853), 32, 4 * 32 + 13
        attention = modeling.Qwen4MoeTextAttention(config, 3).to(torch.bfloat16).eval()
        tiny._fill(attention, generator)
        hidden = torch.randn(1, length, 256, generator=generator).to(torch.bfloat16)
        layer = SimpleNamespace(rotary=modeling.Qwen4MoeTextRotaryEmbedding(config))
        inputs = adapter._inputs(layer, hidden)
        positions, counts = inputs["position_embeddings"], inputs["attention_mask"]
        monkeypatch.setattr(qwen4_moe, "QUERY_BLOCK", block)
        seen = []

        def recorded(module, query, key, value, mask, scaling, dropout=0.0, **kwargs):
            output, weights = eager(module, query, key, value, mask, scaling, dropout, **kwargs)
            seen.append(tuple(weights.shape[1:]))
            return output, weights

        def whole_heads(module, query, key, value, mask, scaling, dropout=0.0, *, indices=None, **kwargs):
            mask = builder(module.config, indices, query, key.shape[2])
            return torch.cat([eager(module, query[:, :, start:start + block], key, value, mask[:, :, start:start + block],
                                    scaling, dropout)[0] for start in range(0, length, block)], dim=1), None
        with torch.inference_mode():
            selected = attention.indexer(hidden_states=hidden, position_embeddings=positions, attention_mask=counts)
            assert torch.equal(selected, indexer(attention.indexer, hidden, positions, counts))
            assert (selected[0, -1] >= 0).sum() < length          # a real selection, not every token
            with monkeypatch.context() as patch:
                patch.setattr(modeling, "eager_attention_forward", whole_heads)
                expected, _ = attention(hidden, positions, counts)
            patched = qwen4_moe._query_blocks(recorded, builder)
            monkeypatch.setattr(modeling, "eager_attention_forward", patched)
            for heads, calls in ((8, [8]), (4, [4, 4]), (3, [3, 1, 3, 1]), (1, [1] * 8), (0, [1] * 8)):
                monkeypatch.setattr(qwen4_moe, "ATTENTION_BYTES", heads * 4 * block * length)
                seen.clear()
                assert torch.equal(attention(hidden, positions, counts)[0], expected), heads
                assert seen == [(count, rows, length) for rows in (*[block] * 4, 13) for count in calls]
            # A prompt of at most one block is the vendor's own call.
            short = hidden[:, :block]
            few = adapter._inputs(layer, short)
            blocked, _ = attention(short, few["position_embeddings"], few["attention_mask"])
            assert qwen4_moe._block_masks(builder)(config, selected[:, :block], short[:, None], block) is not None
            assert blocked.shape == short.shape and seen[-1] == (8, block, block)

    def test_the_heads_per_call_follow_from_the_record_length_alone(adapter, monkeypatch):
        """On CUDA the split of a call reaches the encoded bytes: it is the same on every host, card and --gpu-share."""
        pinned = {2049: 63, 8192: 16, 8193: 15, 12288: 10, 16385: 7, 32633: 4, 36000: 3, 41483: 3, 65536: 2, 65537: 1, 1 << 20: 1}
        assert {length: qwen4_moe._heads_per_call(length) for length in pinned} == pinned
        assert (qwen4_moe.QUERY_BLOCK, qwen4_moe.ATTENTION_BYTES) == (2048, 1 << 30)
        for module, names in ((torch.cuda, ("mem_get_info", "memory_reserved", "memory_allocated", "get_device_properties")),
                              (profiles, ("gpu_cap", "gpu_usage", "mem_available", "container_remaining"))):
            for name in names:
                monkeypatch.setattr(module, name, lambda *args, _name=name, **options: pytest.fail(f"asked {_name}"))
        _, modeling = qwen4_moe._vendor()
        eager, seen = modeling.eager_attention_forward.vendor, []

        def recorded(module, query, key, value, *args, **kwargs):
            seen.append((query.shape[1], query.shape[2]))
            return eager(module, query, key, value, *args, **kwargs)
        config = copy.deepcopy(adapter.config)
        config.hidden_size, config.num_attention_heads, config.num_key_value_heads, config.head_dim = 256, 16, 2, 16
        monkeypatch.setattr(modeling, "eager_attention_forward",
                            qwen4_moe._query_blocks(recorded, modeling.build_attention_mask_from_topk.vendor))
        with torch.device("meta"), torch.inference_mode():
            attention = modeling.Qwen4MoeTextAttention(config, 3).to(torch.bfloat16)
            for length, calls in ((8192, [16]), (8193, [8, 8]), (16385, [7, 1] * 2), (32633, [4] * 4), (41483, [3, 3, 2] * 2)):
                seen.clear()
                turn = torch.empty(1, length, config.head_dim, dtype=torch.bfloat16)
                attention(torch.empty(1, length, 256, dtype=torch.bfloat16), (turn, turn),
                          torch.empty(1, length + 1, dtype=torch.int64))
                blocks = [min(2048, length - start) for start in range(0, length, 2048)]
                assert seen == [(heads, rows) for rows in blocks for heads in calls], length

    def test_a_journal_of_another_attention_split_is_not_resumed(snapshot, tmp_path, monkeypatch):
        root, output = tmp_path / "run", tmp_path / "output"
        root.mkdir()
        tiny.prepare(root, monkeypatch.setattr)
        recipe = cli.Recipe.load(tiny.write_recipe(tmp_path / "recipe.toml", snapshot, output))
        run = lambda: cli.run(recipe, root, device="cpu", workers=1, layers=1, budgets=tiny.glm_tiny.BUDGETS)
        assert run()["status"] == "pilot"
        text, line = Path(qwen4_moe.__file__).read_text(), "ATTENTION_BYTES = 1 << 30"
        assert text.count(line) == 1
        other = tmp_path / "qwen4_moe.py"
        other.write_text(text.replace(line, "ATTENTION_BYTES = 1 << 40"))
        files = qwen4_moe.Adapter.numeric_files.fget
        with monkeypatch.context() as patch:
            patch.setattr(qwen4_moe.Adapter, "numeric_files", property(lambda self: (str(other), *files(self)[1:])))
            with pytest.raises(journaling.IdentityMismatch):
                run()
        assert run()["status"] == "pilot"

    def test_the_calculated_working_set_covers_the_measured_peaks():
        """Qwen4-35B-A3B, 1,898,800 rows. Larger of GB10 and Max-Q (#1012), then four-worker RTX (#853)."""
        measured = {1: 26_377_775_104, 2: 28_066_246_144, 4: 29_157_890_560}
        layer = SimpleNamespace(tokens=lambda unit: 1_898_800, width=2048, ple=None, config=SimpleNamespace(
            moe_intermediate_size=512, hc_count=4, num_experts_per_tok=8, ngram_size=3, heads_per_ngram=8))
        for workers, peak in measured.items():
            device = qwen4_moe.Adapter.working_set(layer, workers)["device"]
            assert 1 <= sum(device.values()) / peak < 1.1, workers
            assert device["gate_up"] == (workers + 1) * (8 << 20)

    # 1. What the checkpoint holds.
    def test_units_modules_and_the_core_keep_list_follow_the_engine_contract(adapter):
        assert load("qwen4_moe") is qwen4_moe.Adapter
        assert adapter.units() == ["embed", *[f"layer-{i:02d}" for i in range(tiny.LAYERS)], "head", "mtp"]
        gdn = [module.name.split("layers.0.")[1] for module in adapter.modules("layer-00")[:6]]
        assert gdn == ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj",
                       "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj"]
        attention = adapter.modules("layer-03")
        assert [m.name.split("layers.3.")[1] for m in attention[:8]] == [
            "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.indexer.index_qk_proj",
            "self_attn.o_proj", "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj",
            "mlp.shared_expert.down_proj"]
        assert [m.bits for m in attention[:8]] == [(8, 6)] * 8 and len(attention) == 8 + 3 * tiny.EXPERTS
        experts = attention[8:]
        assert all(m.expert and m.bits == (4,) for m in experts)
        assert [m.name.split("layers.3.")[1] for m in experts[:3]] == [
            "mlp.experts.0.gate_proj", "mlp.experts.0.up_proj", "mlp.experts.0.down_proj"]
        assert [(m.in_features, m.out_features) for m in experts[:3]] == [(128, 128)] * 3
        assert [m.name for m in adapter.modules("head")] == ["lm_head"] and adapter.modules("embed") == []
        # The exact keep-list: target core, lm_head, and all eight MTP block projections are core; stacked experts
        # are expert / drafter; all else native.
        core = {name.removesuffix(".weight") for name in adapter.inventory if adapter.role(name) == "core"}
        mtp_core = {
            *(f"mtp.layers.0.{leaf}" for leaf in (
                "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.indexer.index_qk_proj",
                "self_attn.o_proj", "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj",
                "mlp.shared_expert.down_proj")),
        }
        expected = {"lm_head"} | mtp_core
        for index, kind in enumerate(adapter.kinds):
            leaves = (("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj")
                      if kind == "linear_attention" else
                      ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.indexer.index_qk_proj",
                       "self_attn.o_proj"))
            expected |= {f"{PREFIX}layers.{index}.{leaf}" for leaf in
                         (*leaves, "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj",
                          "mlp.shared_expert.down_proj")}
        assert core == expected
        assert {name for name in adapter.inventory if adapter.role(name) == "expert"} == {
            f"{PREFIX}layers.{i}.mlp.experts.{part}" for i in range(tiny.LAYERS) for part in ("gate_up_proj", "down_proj")}
        for leaf in ("linear_attn.in_proj_b.weight", "linear_attn.in_proj_a.weight", "linear_attn.conv1d.weight",
                     "linear_attn.A_log", "linear_attn.dt_bias", "linear_attn.norm.weight", "mlp.gate.weight",
                     "mlp.shared_expert_gate.weight", "attn_hyper_connection.block_inject_weight.weight",
                     "mlp_hyper_connection.input_mix_weight_down.weight", "ple.key_proj.weight",
                     "ple.value_proj.weight", "ple.conv1d.weight", "ple.ple_embedding.layer_multipliers",
                     "ple.ple_embedding.ngram_embedding.shard_3.weight"):
            assert adapter.role(f"{PREFIX}layers.1.{leaf}") == "native", leaf
        assert adapter.role(f"{PREFIX}layers.3.self_attn.indexer.q_layernorm.weight") == "native"
        # The drafter (ask #250, #1079): its eight block projections follow core_widths, its stacked routed experts are
        # drafter tensors (packed in compact views / FITQ 2.0, kept in MC original), and norms/routers/mixers stay native.
        mtp = [name for name in adapter.inventory if name.startswith("mtp.")]
        stacked = {"mtp.layers.0.mlp.experts.gate_up_proj", "mtp.layers.0.mlp.experts.down_proj"}
        mtp_core_weights = {name + ".weight" for name in mtp_core}
        assert stacked <= set(mtp) and mtp_core_weights <= set(mtp)
        assert all(adapter.role(name) == ("drafter" if name in stacked else
                                          "core" if name in mtp_core_weights else "native") for name in mtp)
        drafter = adapter.modules("mtp")
        assert len(drafter) == 8 + 3 * tiny.EXPERTS
        assert [m.name for m in drafter[:8]] == [
            "mtp.layers.0.self_attn.q_proj", "mtp.layers.0.self_attn.k_proj", "mtp.layers.0.self_attn.v_proj",
            "mtp.layers.0.self_attn.indexer.index_qk_proj", "mtp.layers.0.self_attn.o_proj",
            "mtp.layers.0.mlp.shared_expert.gate_proj", "mtp.layers.0.mlp.shared_expert.up_proj",
            "mtp.layers.0.mlp.shared_expert.down_proj"]
        assert all(not m.expert and not m.drafter and m.bits == (8, 6) for m in drafter[:8])
        assert all(m.expert and m.drafter and m.bits == (4,) for m in drafter[8:])
        assert [m.name for m in drafter[8:11]] == [
            "mtp.layers.0.mlp.experts.0.gate_proj", "mtp.layers.0.mlp.experts.0.up_proj",
            "mtp.layers.0.mlp.experts.0.down_proj"]
        assert [(m.in_features, m.out_features) for m in drafter[8:11]] == [(128, 128)] * 3
        assert not any(m.drafter for m in experts)
        assert adapter.tokens("mtp") == sum(tiny.PROMPTS) - len(tiny.PROMPTS)
        assert adapter.role(PREFIX + "embed_tokens.weight") == "native"
        assert adapter.role(PREFIX + "hyper_connection_mixer.input_mix_weight_up.weight") == "native"
        assert adapter.role("model.visual.blocks.0.attn.qkv.bias") == "native"
        assert adapter.tokens("layer-03") == sum(tiny.PROMPTS)
        assert adapters.first_units(adapter) == ["layer-00", "layer-01", "layer-03", "head", "mtp"]
        # A plain recipe has no compact view: the whole drafter stays native, read by the head.
        plain = qwen4_moe.Adapter(adapter.source, tiny.prompts(), core_widths=())
        assert plain.units()[-1] == "head" == adapters.first_units(plain)[-1]
        # The drafter needs a next token for every row: a one-token prompt is refused up front.
        short = [*tiny.prompts(), torch.tensor([7])]
        with pytest.raises(ValueError, match="two or more"):
            qwen4_moe.Adapter(adapter.source, short)
        assert qwen4_moe.Adapter(adapter.source, short, units=["embed", "layer-00"]).units() == ["embed", "layer-00"]
        assert all(plain.role(name) == "native" for name in mtp)

    def test_audit_assigns_every_tensor_and_refuses_what_the_vendor_modules_do_not_hold(snapshot, tmp_path):
        report = qwen4_moe.Adapter(sourcing.SnapshotSource(snapshot), tiny.prompts()).audit()
        assert report["tensors"]["expert"] == 2 * tiny.LAYERS and report["tensors"]["core"] == 4 * 6 + 8 + 1 + 8
        assert report["tensors"]["drafter"] == 2 and report["drafter"] == "mtp"
        assert sum(report["tensors"].values()) == len(sourcing.SnapshotSource(snapshot).inventory())
        assert report["ple"]["shards"] == tiny.SHARDS and report["ple"]["scale"]["value"] == tiny.SCALE
        cases = {
            "extra": (lambda t: {**t, PREFIX + "layers.2.linear_attn.surprise.weight": torch.ones(4, dtype=torch.bfloat16)},
                      "extra=\\['model.language_model.layers.2"),
            "mtp": (lambda t: {k: v for k, v in t.items() if not k.startswith("mtp.")} | (
                {"mtp.fc_hidden.weight": torch.ones(4, 4, dtype=torch.bfloat16)}), "mtp\\."),
            "vision": (lambda t: {k: (torch.cat([v, v]) if k.startswith("model.visual.") else v) for k, v in t.items()},
                       "model\\.visual\\."),
        }
        for case, (edit, message) in cases.items():
            # Every case must touch this shard: the edits name tensors in the first shard only.
            other = _copy(snapshot, tmp_path / case, edit)
            with pytest.raises(ValueError, match="source tensors differ from the vendor modules: .*" + message):
                qwen4_moe.Adapter(sourcing.SnapshotSource(other), tiny.prompts()).audit()
        with pytest.raises(ValueError, match="causal order"):
            qwen4_moe.Adapter(sourcing.SnapshotSource(snapshot), tiny.prompts(), units=["layer-00"])

    def test_read_plan_reads_the_ple_table_in_native_units_and_experts_as_stacked_row_slices(adapter, monkeypatch):
        names = [extent.name for unit in adapter.units() for read in adapter.read_plan(unit) for extent in read.extents]
        stacked = {name for name in adapter.inventory if adapter.role(name) == "expert"}
        assert sorted(set(names) - {n for n in names if "[" in n}) == sorted(set(adapter.inventory) - stacked)
        # Read once each, but the token embedding: the drafter reads it again for its next-token input.
        assert len(names) == len(set(names)) + 1 and names.count(PREFIX + "embed_tokens.weight") == 2
        shards = [f"{PREFIX}layers.1.ple.ple_embedding.ngram_embedding.shard_{k}.weight" for k in range(tiny.SHARDS)]
        plan = adapter.read_plan("layer-01")
        assert [read.native for read in plan] == [False, True, False, False]
        assert [extent.name for extent in plan[1].extents] == shards
        assert not set(shards) & {extent.name for extent in plan[0].extents}
        # Units stay inside the native window, in shard order.
        monkeypatch.setattr(qwen4_moe, "NATIVE_UNIT_BYTES", 2 * adapter.inventory[shards[0]].nbytes)
        plan = adapter.read_plan("layer-01")
        assert [read.id for read in plan] == ["layer-01/core", "layer-01/ple-000", "layer-01/ple-001",
                                              "layer-01/experts-000", "layer-01/experts-016"]
        assert [extent.name for read in plan[1:3] for extent in read.extents] == shards
        group = plan[4]
        gate_up = adapter.inventory[f"{PREFIX}layers.1.mlp.experts.gate_up_proj"]
        assert [extent.name.rsplit(".", 1)[1] for extent in group.extents] == ["gate_up_proj[16:32]", "down_proj[16:32]"]
        assert group.extents[0] == gate_up.rows(16, 32, f"{PREFIX}layers.1.mlp.experts.gate_up_proj[16:32]")
        assert adapter.read_plan("head")[0].extents and len(adapter.read_plan("head")) == 1
        assert {extent.name for extent in adapter.read_plan("head")[0].extents} == {
            name for name in adapter.inventory if name.startswith(PREFIX + "hyper_connection_mixer.")
        } | {"lm_head.weight"}
        # The drafter: every mtp tensor (its stacked experts too, written to original from here) and the
        # embedding in its core unit, then its experts as stacked row slices.
        plan = adapter.read_plan("mtp")
        assert {extent.name for extent in plan[0].extents} == {
            name for name in adapter.inventory if name.startswith("mtp.")} | {PREFIX + "embed_tokens.weight"}
        assert [read.id for read in plan[1:]] == ["mtp/experts-000", "mtp/experts-016"]
        assert [extent.name for extent in plan[2].extents] == [
            "mtp.layers.0.mlp.experts.gate_up_proj[16:32]", "mtp.layers.0.mlp.experts.down_proj[16:32]"]
        assert adapter.expert_groups("mtp") == adapter.expert_groups("layer-03")
        spec = adapter.expert_groups("layer-03")
        assert (spec.count, spec.top_k, spec.group_size, spec.stages, spec.input_dtype) == (
            32, 8, 16, (("gate_proj", "up_proj"), ("down_proj",)), torch.bfloat16)
        assert adapter.expert_groups("head") is None and adapter.expert_groups("embed") is None

    def test_expert_weights_split_the_stacked_tensors_as_the_vendor_chunk_does(adapter, snapshot):
        source = sourcing.SnapshotSource(snapshot)
        group = adapter.read_plan("layer-02")[2]
        with source.open([group], snapshot.parents[3] / "expert-scratch") as prefetcher, \
                prefetcher.take(group.id) as lease:
            context = calibrate.UnitContext("layer-02", torch.device("cpu"), None, None)
            weights = adapter.expert_math(None, context).weights(lease.tensors, 21)
            weights = {part: value.clone() for part, value in weights.items()}
        group = adapter.read_plan("mtp")[2]
        with source.open([group], snapshot.parents[3] / "drafter-scratch") as prefetcher, \
                prefetcher.take(group.id) as lease:
            math = adapter.expert_math(None, calibrate.UnitContext("mtp", torch.device("cpu"), None, None))
            drafted = {part: value.clone() for part, value in math.weights(lease.tensors, 21).items()}
        assert math.name(21, "down_proj") == "mtp.layers.0.mlp.experts.21.down_proj"
        full = {}
        for path in sorted(snapshot.glob("model-*.safetensors")):
            full.update(load_file(str(path)))
        for prefix, split in ((f"{PREFIX}layers.2.", weights), ("mtp.layers.0.", drafted)):
            gate, up = full[prefix + "mlp.experts.gate_up_proj"][21].chunk(2, dim=0)
            assert torch.equal(split["gate_proj"], gate) and torch.equal(split["up_proj"], up)
            assert torch.equal(split["down_proj"], full[prefix + "mlp.experts.down_proj"][21])

    # 2. The package's PLE table: the official FP8 release's format.
    def test_ple_shards_are_stored_as_the_official_fp8_release_with_its_scale(adapter, snapshot, tmp_path):
        shard = f"{PREFIX}layers.1.ple.ple_embedding.ngram_embedding.shard_2.weight"
        kept = adapter.stored(shard)
        assert (kept.dtype, kept.shape) == ("F8_E4M3", tuple(adapter.inventory[shard].shape))
        assert adapter.stored(PREFIX + "layers.1.ple.key_proj.weight") is None
        assert adapter.stored(f"{PREFIX}layers.0.linear_attn.in_proj_a.weight") is None
        table = next(load_file(str(path))[shard] for path in sorted(snapshot.glob("model-*.safetensors"))
                     if shard in load_file(str(path)))
        scale = torch.tensor([tiny.SCALE], dtype=torch.bfloat16)
        converted = kept.convert(table)
        assert converted.dtype == torch.float8_e4m3fn
        # The release's formula: the division in BF16, then the E4M3 cast; also element by element.
        assert torch.equal(converted.view(torch.uint8), (table / scale).to(torch.float8_e4m3fn).view(torch.uint8))
        quotient = (table.float() / scale.float()).to(torch.bfloat16)
        assert torch.equal(converted.view(torch.uint8), quotient.to(torch.float8_e4m3fn).view(torch.uint8))
        extras = adapter.extras("layer-01")
        name = f"{PREFIX}layers.1.ple.ple_embedding.ngram_embedding.weight_scale"
        assert list(extras) == [name] and torch.equal(extras[name], scale) and extras[name].dtype == torch.bfloat16
        assert adapter.extras("layer-00") == {} and adapter.extras("head") == {}
        assert adapter.pins()["ple_scale"] == dict(
            repo="Qwen/Qwen4-35B-A3B-FP8", revision="96ea0a8503cae69ab63ba4710bce595e50d2998e",
            file="model-00001-of-00001.safetensors", tensor=name, value=tiny.SCALE, bf16="a83b")
        # Fail closed without the pinned FP8 sibling beside the source.
        lonely = tmp_path / "lonely/hub"
        shutil.copytree(snapshot.parents[1], lonely / snapshot.parents[1].name, symlinks=True)
        other = qwen4_moe.Adapter(sourcing.SnapshotSource(lonely / snapshot.relative_to(snapshot.parents[2])), [])
        with pytest.raises(ValueError, match="needs the pinned Qwen/Qwen4-35B-A3B-FP8@96ea0a85"):
            other.extras("layer-01")

    def test_the_identity_records_which_gdn_kernels_the_vendor_layer_dispatches_to(adapter):
        """FLA and causal-conv1d when installed (the overlay builds them), else the PyTorch reference;
        either way the record names the function each vendor GDN call reaches, with the versions."""
        record = qwen4_moe.gdn_kernels()
        assert adapter.pins()["gdn_kernels"] == record
        assert list(record["implementations"]) == list(qwen4_moe.GDN_FUNCTIONS)
        assert list(record["versions"]) == list(qwen4_moe.GDN_DISTRIBUTIONS)
        fla, conv = record["versions"]["flash-linear-attention"], record["versions"]["causal-conv1d"]
        for name, implementation in record["implementations"].items():
            package = fla if "delta_rule" in name else conv
            vendor = implementation.startswith("transformers.models.qwen4_moe.modeling_qwen4_moe.")
            assert vendor == (package is None), (name, implementation)
            if package is not None:
                assert implementation.split(".")[0] == ("fla" if "delta_rule" in name else "causal_conv1d")

    def test_the_identity_pins_the_transformers_release_the_adapter_executes(adapter, monkeypatch, tmp_path):
        from transformers.models.qwen4_moe import modeling_qwen4_moe
        assert [Path(path).name for path in adapter.numeric_files] == [
            "qwen4_moe.py", "configuration_qwen4_moe.py", "modeling_qwen4_moe.py", "masking_utils.py"]
        lock = json.loads(qwen4_moe.LOCK.read_text())
        pins = adapter.pins()
        assert pins["transformers"] == dict(version="5.26.0", revision=lock["transformers_revision"],
                                            files=dict(sorted(lock["transformers_files"].items())))
        copy = tmp_path / "modeling_qwen4_moe.py"
        copy.write_text(Path(modeling_qwen4_moe.__file__).read_text())
        monkeypatch.setattr(modeling_qwen4_moe, "__file__", str(copy))
        with pytest.raises(ValueError, match="not imported from the pinned Transformers source"):
            adapter.pins()
        monkeypatch.undo()
        altered = dict(lock, transformers_files=dict(lock["transformers_files"], **{
            "conversion_mapping.py": "0" * 64}))
        monkeypatch.setitem(adapter.__dict__, "_lock", altered)
        with pytest.raises(ValueError, match="conversion_mapping.py differs from the pinned Transformers"):
            adapter.pins()

    # 3. The calibration path against the vendor forward.
    def _boundaries(snapshot, prompts, root, *, curve=None, **options):
        """The source causal pass (no outputs): every unit's output boundary, by unit."""
        source = sourcing.SnapshotSource(snapshot)
        adapter = qwen4_moe.Adapter(source, prompts, **options)
        contract = calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10", min_expert_rows=1)
        journal = journaling.Journal(root / "journal", root / "output", dict(test="qwen4"), [])
        boundaries = {}

        def keep(unit):
            if journal.edge_unit is not None:
                boundaries[journal.edge_unit] = [record for _, record in journal.edge().records()]
        plan = [read for unit in adapter.units() for read in adapter.read_plan(unit)]
        with source.open(plan, root / "prefetch") as prefetcher:
            calibrate.CausalPass(adapter, prefetcher, journal, (), contract=contract,
                                 profile=profiles.profile("gb10"), device="cpu", workers=1,
                                 hooks=dict(seal=keep), curve=curve).run()
        keep(None)
        journal.close()
        return boundaries

    def test_panel_curve_preserves_source_boundaries_and_shifts_each_mtp_record(snapshot, tmp_path):
        from mcq.curve import PanelCurve

        prompts = tiny.prompts([*tiny.PROMPTS, 13, 7])
        records = [dict(tranche=name, tokens=len(ids), input_ids=ids.tolist())
                   for name, ids in zip("AABCDE", prompts, strict=True)]
        seen = set()

        def observe(unit, modules, name, raw, recovery):
            if not any(".experts." in key for key in modules):
                assert raw["count"] == sum(row["tokens"] - int(unit == "mtp")
                                           for row in records if row["tranche"] in name)
                seen.add((unit, name))

        curve = PanelCurve(records, SimpleNamespace(slice=lambda *args: None, variant=observe))
        actual = _boundaries(snapshot, prompts, tmp_path / "curve", curve=curve)
        reference = _boundaries(snapshot, prompts, tmp_path / "plain")
        assert {("mtp", name) for name in curve.variants} <= seen
        assert actual.keys() == reference.keys()
        for unit in actual:
            for left, right in zip(actual[unit], reference[unit], strict=True):
                torch.testing.assert_close(left, right, rtol=0, atol=0)

    def test_curve_store_restarts_at_last_sealed_boundary(snapshot, tmp_path, monkeypatch):
        from mcq.curve import PanelCurve, CurveStore

        prompts = tiny.prompts([*tiny.PROMPTS, 13, 7])
        records = [dict(tranche=name, tokens=len(ids), input_ids=ids.tolist())
                   for name, ids in zip("AABCDE", prompts, strict=True)]
        source = sourcing.SnapshotSource(snapshot)
        contract = calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10", min_expert_rows=64)
        store = CurveStore(tmp_path / "curve")

        placed = set()

        def run(interrupt=False):
            adapter = qwen4_moe.Adapter(source, prompts)
            finish = adapter.finish

            def check_placement(module, context, combined, bank):
                if bank is not None:
                    assert isinstance(context.placed, calibrate.RoutedInputs)
                    assert context.placed.rows.data_ptr() == bank.inputs.data_ptr()
                    assert context.placed.store._memory is not None
                    placed.add(context.unit)
                return finish(module, context, combined, bank)

            monkeypatch.setattr(adapter, "finish", check_placement)
            journal = journaling.Journal(tmp_path / "journal", store.root, dict(test="curve"), store.files)
            plan = [read for unit in adapter.units() if unit not in journal.sealed for read in adapter.read_plan(unit)]

            def stop(unit):
                if interrupt and unit == adapter.units()[2]:
                    raise RuntimeError("interrupted before seal")

            with contextlib.closing(journal), source.open(plan, tmp_path / "prefetch") as prefetcher:
                calibrate.CausalPass(adapter, prefetcher, journal, (), contract=contract,
                                     profile=profiles.profile("gb10"), device="cpu", workers=2,
                                     hooks=dict(seal=stop), attention_in_memory=True,
                                     curve=PanelCurve(records, store)).run()
            assert journal.sealed == adapter.units()

        with pytest.raises(RuntimeError, match="interrupted before seal"):
            run(True)
        assert len(store.journal.sealed) == 2
        first = store.journal.sealed[1]
        before = store.index(first)
        run()
        assert store.index(first) == before
        assert store.raw("head", "lm_head", "ABC")["count"] == sum(tiny.PROMPTS)
        group = next(g for g in store.index("mtp")["groups"].values() if g["routed"])
        natural = sum(group["slices"][t]["count"] for t in "AD")
        assert store.raw("mtp", group["names"][0], "AD")["count"] == natural + 64
        assert placed == {unit for unit in store.journal.sealed if unit.startswith("layer-") or unit == "mtp"}
        # Compare the replayed unit, lm_head and drafter with an uninterrupted source pass
        # containing only A+D. Its ordinary unfused rows and bank never see B, C or E.
        subset = [ids for row, ids in zip(records, prompts) if row["tranche"] in "AD"]
        boundaries = _boundaries(snapshot, subset, tmp_path / "subset")
        adapter = qwen4_moe.Adapter(source, subset)
        for unit in (adapter.units()[2], "head", "mtp"):
            previous = adapter.units()[adapter.units().index(unit) - 1]
            _check_subset(store, contract, adapter, unit, boundaries[previous], tmp_path / "direct" / unit)
        records[1]["tranche"] = "B"
        with pytest.raises(journaling.IdentityMismatch, match="panel differs"):
            PanelCurve(records, store).prepare(qwen4_moe.Adapter(source, prompts), store.journal, contract)

    @torch.inference_mode()
    def _check_subset(store, contract, adapter, unit, inputs, root):
        def edge(*keys, start=0):
            return ((i, {key: rec[key] for key in keys or rec}) for i, rec in enumerate(inputs))

        def compare(name, reference):
            raw = store.raw(unit, name, "AD")
            torch.testing.assert_close(raw, reference, rtol=2e-5, atol=1e-5)

        context = calibrate.UnitContext(unit, torch.device("cpu"), edge,
                                        lambda name: journaling.RecordStore(root / name, durable=False))
        module = _built(adapter, unit, root / "module")
        for capture in adapter.stages(module, context):
            name = next(iter(capture.modules))
            acc = contract.accumulator(capture.modules[name].shape[1], "cpu")
            for rows in capture.rows():
                acc.add(rows)
            compare(name, calibrate.raw_hessian(acc))

        spec = adapter.expert_groups(unit)
        if spec is None:
            return
        bank = calibrate.ExpertBank(adapter.routes(module, context), tokens=adapter.tokens(unit),
                                    experts=spec.count, width=spec.width, top_k=spec.top_k, device="cpu",
                                    prior_weight=calibrate.prior_rows(contract, spec.width),
                                    input_dtype=spec.input_dtype)
        math = adapter.expert_math(module, context)
        weights = {}
        experts = module.block.mlp.experts
        for expert in range(spec.count):
            gate, up = experts.gate_up_proj[expert].chunk(2)
            weights[expert] = dict(gate_proj=gate, up_proj=up, down_proj=experts.down_proj[expert])
        buffers, workspace = encode.GatherBuffers.allocate(spec, "cpu"), math.workspace("cpu")
        shared_prior = calibrate.global_input_hessian(bank.inputs, contract=contract)
        prior_indices = calibrate.uniform_prior_indices(len(bank.inputs), calibrate.prior_samples(contract),
                                                        bank.inputs.device)
        for stage, parts in enumerate(spec.stages):
            reference = encode.capture_stage(
                bank, list(weights), weights, stage, parts, math=math, contract=contract,
                buffers=buffers, workspace=workspace,
                shared_prior=shared_prior if stage == 0 else None,
                prior_indices=prior_indices if stage > 0 else None)
            for expert, raw in reference.items():
                compare(math.name(expert, parts[0]), raw)

    def _built(adapter, unit, scratch):
        """``unit`` built from its core lease, its PLE rows gathered and its routed experts loaded."""
        source, plan = adapter.source, adapter.read_plan(unit)
        context = calibrate.UnitContext(unit, torch.device("cpu"), None, None)
        with source.open(plan, scratch) as prefetcher:
            with prefetcher.take(plan[0].id) as lease:
                module = adapter.build(unit, lease.tensors, context)
            for read in plan[1:]:
                with prefetcher.take(read.id) as lease:
                    if read.native:
                        adapter.gather(module, lease.tensors, context)
                    else:
                        adapter.load_experts(module, lease.tensors)
        return module

    def test_built_units_are_the_vendor_model_transformers_loads_from_the_checkpoint(snapshot, tmp_path):
        """Checkpoint names, the PLE shard order, the masks and the rotary inputs against the vendor's
        own loader and model forward: on the vendor's inputs every unit is its output bit for bit."""
        from transformers import Qwen4MoeForConditionalGeneration
        rows = probes()
        adapter = qwen4_moe.Adapter(sourcing.SnapshotSource(snapshot), rows)
        units = {unit: _built(adapter, unit, tmp_path / unit) for unit in adapter.units()}
        model = Qwen4MoeForConditionalGeneration.from_pretrained(
            snapshot, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager",
            experts_implementation="eager").eval()
        language = model.model.language_model
        # The vendor drafter over the main model; 5.26 maps no mtp checkpoint names, so its layer takes
        # the state the adapter loaded under the checkpoint names (MTP_ENVELOPE). MtpModel takes its norm
        # class from the last decoder layer, an attention layer in the real checkpoint but gated DeltaNet
        # here: it is built over a copy of the model (it ties and initializes the shared modules) with
        # this config's attention layer last.
        from transformers.modeling_layers import MtpModel
        main = copy.deepcopy(model)
        layers = main.model.language_model.layers
        layers[-1] = layers[adapter.kinds.index(qwen4_moe.ATTENTION)]
        mtp = MtpModel(main, 1).eval()
        mtp.layers[0].to(torch.bfloat16).load_state_dict(units["mtp"].envelope.state_dict())
        for ids in rows:
            ids, seen = ids.reshape(1, -1), {}
            hooks = [layer.register_forward_hook(lambda module, args, output, i=i: seen.__setitem__(i, output))
                     for i, layer in enumerate(language.layers)]
            hooks.append(language.layers[0].register_forward_pre_hook(
                lambda module, args: seen.__setitem__(-1, args[0])))
            hooks.append(model.lm_head.register_forward_pre_hook(
                lambda module, args: seen.__setitem__("head", args[0])))
            with torch.inference_mode():
                model(input_ids=ids)
                for hook in hooks:
                    hook.remove()
                hc = adapter.config.hc_count
                assert torch.equal(F.embedding(ids, units["embed"].embedding).repeat(1, 1, hc), seen[-1])
                for index in range(tiny.LAYERS):
                    layer, hidden = units[f"layer-{index:02d}"], seen[index - 1]
                    ours = layer.block(hidden, ple_input_ids=ids, **adapter._inputs(layer, hidden))
                    assert torch.equal(ours, seen[index]), index
                assert torch.equal(units["head"].mixer(seen[tiny.LAYERS - 1]), seen["head"])
                # The drafter as the vendor drafting step runs it (MtpModel.forward_layer, sharing the
                # target's embedding and rotary): the last decoder output at positions 0..T-2 and the
                # next tokens at positions 1..T-1.
                drafter = units["mtp"]
                positions = torch.arange(1, ids.shape[1]).view(1, 1, -1).expand(4, 1, -1)
                vendor = mtp.forward_layer(0, seen[tiny.LAYERS - 1][:, :-1], positions, None, input_ids=ids[:, 1:])
                args, kwargs = adapter._drafter_inputs(drafter, seen[tiny.LAYERS - 1], ids)
                assert torch.equal(drafter.envelope(*args, **kwargs), vendor)

    def test_the_layer_decomposition_is_the_vendor_forward_bit_for_bit_given_the_vendor_routed_sum(snapshot, tmp_path):
        """Hooks record the core inputs, then the vendor layer with the attention output and routed sum
        supplied: given the vendor's own routed experts output it is the vendor forward exactly."""
        source = sourcing.SnapshotSource(snapshot)
        rows = probes()
        boundaries = _boundaries(snapshot, rows, tmp_path / "pass")
        adapter = qwen4_moe.Adapter(source, rows)
        for unit in ("layer-01", "layer-03"):
            index = adapter._index(unit)
            layer = _built(adapter, unit, tmp_path / unit)
            inputs = boundaries[f"layer-{index - 1:02d}"]
            with torch.inference_mode():
                for record, ids in zip(inputs, rows, strict=True):
                    hidden, ids = record["hidden"], ids.reshape(1, -1)
                    vendor = layer.block(hidden, ple_input_ids=ids, **adapter._inputs(layer, hidden))
                    with adapter._recorder(layer) as record:
                        seen = record(hidden, ids)
                    assert seen["x"].shape == hidden.shape[:2] + (tiny.WIDTH,)
                    mlp = layer.block.mlp
                    flat = seen["normalized"].reshape(-1, tiny.WIDTH)
                    logits, weights, chosen = mlp.gate(flat)
                    # The record's routes are the router's on its MoE input, as routes() computed them.
                    for ours, theirs in zip(seen["routes"], (chosen, weights.float()), strict=True):
                        assert ours.dtype == theirs.dtype and torch.equal(ours, theirs), unit
                    routed = mlp.experts(flat, chosen, weights)
                    ours = adapter._forward(layer, hidden, ids, {key: seen[key] for key in ("attention", "normalized")},
                                            routed)
                    assert torch.equal(ours, vendor), unit
        # The drafter on the target's last decoder output: all four core taps (indexed_attention + shared
        # expert) are recorded alongside attention/normalized/routes, and with the vendor's routed sum it is the
        # vendor MtpLayerHC forward exactly.
        drafter = _built(adapter, "mtp", tmp_path / "mtp")
        with torch.inference_mode():
            for record, ids in zip(boundaries["head"], rows, strict=True):
                hidden, ids = record["hidden"], ids.reshape(1, -1)
                args, kwargs = adapter._drafter_inputs(drafter, hidden, ids)
                vendor = drafter.envelope(*args, **kwargs)
                with adapter._recorder(drafter) as record:
                    seen = record(hidden, ids)
                assert seen.keys() == {"x", "o", "attention", "normalized", "down", "routes"}
                assert seen["normalized"].shape[1] == ids.shape[1] - 1
                mlp = drafter.block.mlp
                flat = seen["normalized"].reshape(-1, tiny.WIDTH)
                _, weights, chosen = mlp.gate(flat)
                assert torch.equal(seen["routes"][0], chosen) and torch.equal(seen["routes"][1], weights.float())
                ours = adapter._forward(drafter, hidden, ids, seen, mlp.experts(flat, chosen, weights))
                assert ours.shape == (1, ids.shape[1] - 1, tiny.WIDTH) and torch.equal(ours, vendor)

    @pytest.mark.parametrize("native", [True, False])
    def test_a_fed_capture_is_the_hessian_of_its_rows_for_mtp(snapshot, tmp_path, monkeypatch, native):
        """The encoding pass feeds every MTP core Hessian during its forward; verification asks ``stages`` for rows.
        Both produce identical Hessian bytes, including the envelope only if its native rule is disabled."""
        if not native:
            monkeypatch.setattr(adapters, "NATIVE_ROLES", frozenset())
        source = sourcing.SnapshotSource(snapshot)
        rows = probes()
        boundaries = _boundaries(snapshot, rows, tmp_path / "pass")
        adapter = qwen4_moe.Adapter(source, rows)
        contract = calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10", min_expert_rows=1)
        drafter = _built(adapter, "mtp", tmp_path / "mtp")

        def edge(*keys, start=0):
            return ((i, {key: rec[key] for key in keys or rec}) for i, rec in enumerate(boundaries["head"]))

        fed_ctx = calibrate.UnitContext("mtp", torch.device("cpu"), edge,
                                        lambda name: journaling.RecordStore(tmp_path / "fed" / name, durable=False),
                                        hessian=lambda width: contract.accumulator(width, "cpu"))
        rows_ctx = calibrate.UnitContext("mtp", torch.device("cpu"), edge,
                                         lambda name: journaling.RecordStore(tmp_path / "rows" / name, durable=False))
        fed = list(adapter.stages(drafter, fed_ctx))
        assert [name for cap in fed for name in cap.modules] == [
            m.name for m in adapter.modules("mtp") if not m.expert]
        assert len(fed) == (4 if native else 6)
        seen = 0
        for left, right in zip(fed, adapter.stages(drafter, rows_ctx), strict=True):
            assert left.modules.keys() == right.modules.keys()
            acc = contract.accumulator(next(iter(right.modules.values())).shape[1], "cpu")
            for batch in right.rows():
                acc.add(batch)
            assert calibrate.hessian_witness(calibrate.raw_hessian(left.hessian)) == \
                calibrate.hessian_witness(calibrate.raw_hessian(acc)), list(left.modules)
            seen += 1
        assert seen == len(fed)

    def test_without_core_widths_only_the_routed_inputs_are_recorded_and_the_boundaries_hold(snapshot, tmp_path):
        """``core_widths = []`` records no core projection inputs (nothing captures them), and the
        source boundaries are the same bytes as with core widths."""
        rows = probes()
        with_core = _boundaries(snapshot, rows, tmp_path / "core")
        without = _boundaries(snapshot, rows, tmp_path / "plain", core_widths=())
        # Without core widths there is no drafter unit, and the head writes an empty boundary; with them
        # the head passes the last decoder output on to the drafter.
        assert with_core.keys() == without.keys() | {"mtp"} and without["head"] == []
        last = f"layer-{tiny.LAYERS - 1:02d}"
        for ours, theirs in zip(with_core["head"], with_core[last], strict=True):
            assert torch.equal(ours["hidden"], theirs["hidden"])
        assert [record["hidden"].shape[1] for record in with_core["mtp"]] == [n - 1 for n in tiny.HELDOUT]
        for unit, records in without.items():
            for ours, theirs in zip(records, with_core[unit] if unit != "head" else [], strict=True):
                assert torch.equal(ours["hidden"], theirs["hidden"]), unit
        adapter = qwen4_moe.Adapter(sourcing.SnapshotSource(snapshot), rows, core_widths=())
        layer = _built(adapter, "layer-01", tmp_path / "layer")
        with torch.inference_mode():
            with adapter._recorder(layer) as record:
                seen = record(with_core["layer-00"][0]["hidden"], rows[0].reshape(1, -1))
        assert seen.keys() == {"attention", "normalized", "routes"}

    @pytest.mark.parametrize("recorded", [1, 3])
    def test_routes_refuse_a_count_that_differs_from_the_stored_inputs(adapter, recorded):
        store = SimpleNamespace(index=[{}, {}], records=lambda *keys, device: pytest.fail("nothing is read"))
        context = SimpleNamespace(state=dict(routes=[()] * recorded, mlp=store), device=torch.device("cpu"))
        with pytest.raises(ValueError, match=f"{recorded} recorded routes for 2 MoE inputs"):
            next(adapter.routes(None, context))

    def test_gathered_ple_rows_look_up_what_the_full_table_does(adapter, snapshot, tmp_path):
        from transformers.models.qwen4_moe import modeling_qwen4_moe as vendor
        source = sourcing.SnapshotSource(snapshot)
        plan = adapter.read_plan("layer-01")
        context = calibrate.UnitContext("layer-01", torch.device("cpu"), None, None)
        with source.open(plan[:2], tmp_path / "ple") as prefetcher:
            with prefetcher.take(plan[0].id) as lease:
                layer = adapter.build("layer-01", lease.tensors, context)
            with pytest.raises(ValueError, match="PLE table shards not gathered"):
                layer.rows(torch.zeros(1, dtype=torch.int64))
            with prefetcher.take(plan[1].id) as lease:
                adapter.gather(layer, lease.tensors, context)
                with pytest.raises(ValueError, match="not an ungathered shard"):
                    adapter.gather(layer, lease.tensors, context)
        assert 0 < len(layer.rows.ids) < sum(adapter.inventory[name].shape[0] for name in adapter._shards)
        table = torch.cat([load_file(str(path))[name] for name in adapter._shards
                           for path in sorted(snapshot.glob("model-*.safetensors")) if name in load_file(str(path))])
        full = vendor.Qwen4MoeTextNGramEmbedding(adapter.config, adapter.config.ple_embed_dim, 1, 0)
        full.load_state_dict({**{key: value for key, value in layer.block.ple.ple_embedding.state_dict().items()
                                 if not key.startswith("ngram_embedding.")}, "ngram_embedding.weight": table}, assign=True)
        with torch.inference_mode():
            for ids in tiny.prompts():
                ids = ids.reshape(1, -1)
                assert torch.equal(layer.block.ple.ple_embedding(ids, None), full(ids, None))
            with pytest.raises(ValueError, match="outside the gathered rows"):
                layer.block.ple.ple_embedding(torch.tensor([[7, 9, 11, 13, 200, 3]]), None)

    def probed(source, root):
        contract = calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10", min_expert_rows=1)
        report = probe.run(qwen4_moe.Adapter, source, tiny.prompts(), root, outputs=(), contract=contract,
                           profile=profiles.profile("gb10"), device="cpu", workers=1)
        return {row["unit"]: row for row in report["kinds"]}

    def test_the_probe_holds_one_layer_of_every_kind_to_the_undivided_vendor_forward(snapshot, tmp_path, monkeypatch):
        """Our path runs in query blocks, the vendor's in one call with its own functions."""
        from transformers.models.qwen4_moe import modeling_qwen4_moe as vendor
        monkeypatch.setattr(qwen4_moe, "QUERY_BLOCK", 8)
        monkeypatch.setattr(qwen4_moe, "ATTENTION_BYTES", 8 * 4 * 8)
        blocked, calls = vendor.eager_attention_forward, []
        monkeypatch.setattr(blocked, "vendor", lambda *args, _vendor=blocked.vendor, **kwargs: calls.append(
            args[1].shape[2]) or _vendor(*args, **kwargs))
        rows = probed(sourcing.SnapshotSource(snapshot), tmp_path)
        assert {unit: row["kind"] for unit, row in rows.items()} == {
            "layer-00": "linear_attention", "layer-01": "linear_attention, PLE", "layer-03": "indexed_attention",
            "head": "head", "mtp": "mtp"}
        length = qwen4_moe.Adapter(sourcing.SnapshotSource(snapshot), []).reference_tokens
        assert length > 8 and length in calls and vendor.eager_attention_forward is blocked
        head = rows.pop("head")["arithmetic"]                           # the head passes its input on to the drafter
        assert head["exact"] and head["equal"]
        for row in rows.values():
            assert not row["arithmetic"]["exact"] and 0 <= row["arithmetic"]["nmse"] <= qwen4_moe.REFERENCE_BAR

    def test_the_probe_fails_closed_when_the_adapter_path_leaves_the_vendor_forward(snapshot, tmp_path, monkeypatch):
        source = sourcing.SnapshotSource(snapshot)
        monkeypatch.setattr(probe, "ROUNDS", 1)
        monkeypatch.setattr(probe, "EXPERT_ROUNDS", 1)
        down = qwen4_moe._Experts.down
        monkeypatch.setattr(qwen4_moe._Experts, "down",
                            lambda self, activation, weights, workspace: down(self, activation, weights, workspace) * 1.5)
        with pytest.raises(ValueError, match="layer-00 differs from the vendor forward"):
            probed(source, tmp_path / "routed")

    def test_probes_include_a_witness_past_the_qsa_budget(adapter):
        records = [dict(id=f"r{i}", input_ids=list(range(i, i + 10))) for i in range(7)]
        with pytest.raises(ValueError, match="12-token QSA witness"):
            adapter.probes(records)
        windows = [dict(id="lc/w00", input_ids=list(range(8))), dict(id="lc/w01", input_ids=list(range(8, 16)))]
        rows = adapter.probes(records + windows)
        assert len(rows) == qwen4_moe.PROBES + 1 and rows[-1].tolist() == list(range(4, 16))

    # 4. A whole tiny run through the CLI: one MC package with the stand-in codebook.
    def test_a_complete_tiny_run_writes_the_package(snapshot, tmp_path, monkeypatch):
        root, output = tmp_path / "run", tmp_path / "output"
        root.mkdir()
        tiny.prepare(root, monkeypatch.setattr)
        monkeypatch.setattr(probe, "ROUNDS", 1)
        monkeypatch.setattr(probe, "EXPERT_ROUNDS", 1)
        recipe = cli.Recipe.load(tiny.write_recipe(tmp_path / "recipe.toml", snapshot, output))
        result = cli.run(recipe, root, device="cpu", workers=1, budgets=tiny.glm_tiny.BUDGETS)
        assert result["status"] == "complete"
        (name, package), = result["packages"].items()
        package = Path(package["output"])
        config = json.loads((package / "config.json").read_text())
        assert config["architectures"] == ["Qwen4MoeForConditionalGeneration"]
        assert config["quantization_config"]["quant_method"] == "exl3"
        assert config["text_config"]["quantization_config"] == config["quantization_config"]
        assert config["text_config"]["num_hidden_layers"] == tiny.LAYERS
        weight_map = json.loads((package / "model.safetensors.index.json").read_text())["weight_map"]
        source = sourcing.SnapshotSource(snapshot)
        inventory = source.inventory()

        def tensor(name):
            with safe_open(str(package / weight_map[name]), "pt") as file:
                return file.get_tensor(name)

        def original(name):
            with safe_open(str(snapshot / inventory[name].file), "pt") as file:
                return file.get_tensor(name)
        scale = f"{PREFIX}layers.1.ple.ple_embedding.ngram_embedding.weight_scale"
        assert torch.equal(tensor(scale), torch.tensor([tiny.SCALE], dtype=torch.bfloat16))
        for k in range(tiny.SHARDS):
            shard = f"{PREFIX}layers.1.ple.ple_embedding.ngram_embedding.shard_{k}.weight"
            stored = tensor(shard)
            assert stored.dtype == torch.float8_e4m3fn
            expected = (original(shard) / torch.tensor([tiny.SCALE], dtype=torch.bfloat16)).to(torch.float8_e4m3fn)
            assert torch.equal(stored.view(torch.uint8), expected.view(torch.uint8))
            assert weight_map[shard].startswith("tables-") and weight_map[scale].startswith("tables-")
        mtp = [name for name in inventory if name.startswith("mtp.")]
        for name in [*mtp, f"{PREFIX}layers.0.linear_attn.in_proj_a.weight", "model.visual.blocks.0.attn.qkv.weight"]:
            assert torch.equal(tensor(name).view(torch.uint8), original(name).view(torch.uint8)), name
        assert f"{PREFIX}layers.3.mlp.experts.7.down_proj.trellis" in weight_map
        assert f"{PREFIX}layers.3.mlp.experts.gate_up_proj" not in weight_map
        # The drafter's routed experts (ask #250): original keeps the BF16 stacks (compared byte for byte
        # with every other mtp tensor above); both compact views index one per-expert packed copy.
        k6 = json.loads((package / "model.k6.safetensors.index.json").read_text())["weight_map"]
        stacks = ("mtp.layers.0.mlp.experts.gate_up_proj", "mtp.layers.0.mlp.experts.down_proj")
        assert all(name in weight_map for name in stacks)
        assert "mtp.layers.0.mlp.experts.7.down_proj.trellis" not in weight_map
        assert f"{PREFIX}layers.0.linear_attn.in_proj_qkv.weight" in weight_map       # original view: BF16 core
        k8 = json.loads((package / "model.k8.safetensors.index.json").read_text())["weight_map"]
        assert f"{PREFIX}layers.0.linear_attn.in_proj_qkv.trellis" in k8 and "lm_head.trellis" in k8
        assert f"{PREFIX}layers.3.self_attn.indexer.index_qk_proj.trellis" in k8
        assert f"{PREFIX}layers.0.linear_attn.in_proj_b.weight" in k8
        mtp_core = ("mtp.layers.0.self_attn.q_proj",
                    "mtp.layers.0.self_attn.k_proj", "mtp.layers.0.self_attn.v_proj",
                    "mtp.layers.0.self_attn.indexer.index_qk_proj", "mtp.layers.0.self_attn.o_proj",
                    "mtp.layers.0.mlp.shared_expert.gate_proj", "mtp.layers.0.mlp.shared_expert.up_proj",
                    "mtp.layers.0.mlp.shared_expert.down_proj")
        for stem in mtp_core:
            assert stem + ".weight" in weight_map and stem + ".trellis" not in weight_map
            for view_map in (k8, k6):
                assert stem + ".trellis" in view_map and stem + ".weight" not in view_map
        for native_mtp in ("mtp.fc_embedding.weight", "mtp.fc_hidden.weight",
                           "mtp.pre_fc_norm_embedding.weight", "mtp.layers.0.mlp.gate.weight",
                           "mtp.layers.0.mlp.shared_expert_gate.weight"):
            assert native_mtp in k8 and native_mtp in k6
        for expert in range(tiny.EXPERTS):
            for part in qwen4_moe.PARTS:
                stem = f"mtp.layers.0.mlp.experts.{expert}.{part}"
                assert k8[stem + ".trellis"] == k6[stem + ".trellis"] and stem + ".mul1" in k8
        assert not any(name in k8 or name in k6 for name in stacks)
        quantize = {view: json.loads((package / name).read_text()) for view, name in
                    (("original", "quantize_config.json"), ("k8", "quantize_config.k8.json"))}
        assert "mtp.layers.0.mlp.experts.3.up_proj" in quantize["k8"]["tensor_storage"]
        assert "mtp.layers.0.mlp.experts.3.up_proj" not in quantize["original"]["tensor_storage"]
        assert quantize["original"]["retained_native_tensors"]["mtp.layers.0.mlp.experts.down_proj"] == dict(
            dtype="BF16", shape=[tiny.EXPERTS, tiny.WIDTH, 128])
        for asset in qwen4_moe.ASSETS:
            assert (package / asset).read_bytes() == (snapshot / asset).read_bytes()
        # Held-out bars from the packed bytes on the first unit of each kind, then the package checks: the
        # format and every native byte (the PLE shards against their conversion, the scale against
        # the adapter's). The golden decode is the codebook plugin's, not the adapter's.
        codec = encode.ForkCodec("mul1")
        subject = qwen4_moe.Adapter(source, [])
        plan = cli._plan(recipe, subject, codec.codebook)
        rows = verify.heldout(subject, plan, codec, package, root / "heldout", device="cpu")
        core = {(m.name, bits) for unit in adapters.first_units(subject) for m in subject.modules(unit) if not m.expert
                for bits in m.bits}
        assert {(row["module"], row["bits"]) for row in rows} >= core
        assert len(rows) == len(core) + 4 * 3                     # one expert in each routed layer and the drafter
        assert any(row["module"].startswith("mtp.layers.0.mlp.experts.") for row in rows)
        assert all(0 < row["heldout_nmse"] <= row["heldout_bar"] for row in rows)
        checked = verify.package(subject, plan, codec.codebook, package, exhaustive=True)
        assert checked["views"] == ["original", "k8-compact", "k6-compact"]
        # The reply reference the encode accumulated is the stand-alone pass's, without the drafter.
        from mcq import reply_ref
        records, manifest = tiny.records(root, recipe, "calibration")
        alone = reply_ref.source_pass(qwen4_moe.Adapter, source, [torch.tensor(row["input_ids"]) for row in records],
                                      tmp_path / "alone", corpus_digest="tiny", dataset=manifest["dataset"],
                                      device="cpu", window_tokens=1 << 20)
        assert (package / reply_ref.SIDECAR).read_bytes() == Path(alone["sidecar"]).read_bytes()
        assert json.loads((package / "cuteafd-mc.json").read_text())["reply_ref"]["layers"] == list(range(tiny.LAYERS))

    # 5. The corpus renderer: the checkpoint's own tokenizer, as the official example renders.
    def test_the_native_tokenizer_renders_the_official_example_with_the_panel_kwargs():
        if not (REAL / "tokenization_qwen4.py").is_file():
            pytest.skip(f"the Qwen4-35B-A3B snapshot is not mounted: {REAL}")
        pytest.importorskip("tiktoken", reason="the Qwen4 tokenizer needs tiktoken, which the dev image lacks")
        pytest.importorskip("xgrammar", reason="Transformers' remote-code import check needs xgrammar (imported "
                                               "lazily by tokenization_qwen4.py), which the dev image lacks")
        lock = json.loads(qwen4_moe.LOCK.read_text())
        tokenizer = qwen4_moe.Adapter.tokenizer(REAL)
        example = "Write a Python function to merge two sorted linked lists. <think>"
        ids = tokenizer.apply_chat_template([dict(role="user", content=example)], **qwen4_moe.CHAT)
        assert ids == lock["pilot_input_ids"]
        for name in qwen4_moe.TOKENIZER_ASSETS:
            assert (REAL / name).is_file()
        assert hashlib.sha256((REAL / "tokenizer_config.json").read_bytes()).hexdigest() == \
            lock["snapshot_files"]["tokenizer_config.json"]

    def test_the_raw_text_rows_tokenizer_encodes_the_native_ids():
        """tokenizer-compat/tokenizer.json packs the exl3_standard rows: it must give tiktoken's ids."""
        if not (REAL / "tokenization_qwen4.py").is_file():
            pytest.skip(f"the Qwen4-35B-A3B snapshot is not mounted: {REAL}")
        pytest.importorskip("tiktoken", reason="the Qwen4 tokenizer needs tiktoken, which the dev image lacks")
        pytest.importorskip("xgrammar", reason="Transformers' remote-code import check needs xgrammar")
        from tokenizers import Tokenizer
        native = qwen4_moe.Adapter.tokenizer(REAL)
        compat = Tokenizer.from_file(str(REAL / qwen4_moe.STANDARD_TOKENIZER / "tokenizer.json"))
        texts = ["The quick brown fox jumps over the lazy dog.\n\n  Indented   spaces\ttabs\r\n",
                 "def merge(a, b):\n    return sorted(a + b)  # 12345 67890 3.14159\n",
                 "Grüße, café, naïve, 東京, Привет мир, مرحبا, 🙂🚀, ∑∫√∞"]
        segments = PANEL / "exl3_standard/segments.jsonl"
        if segments.is_file():
            with segments.open() as file:       # every raw-text segment the rows are packed from
                texts += [json.loads(line)["text"] for line in file]
        for text in texts:
            assert compat.encode(text, add_special_tokens=False).ids == \
                native.encode(text, add_special_tokens=False), text[:80]
        assert compat.get_vocab_size() <= json.loads((REAL / "config.json").read_text())["text_config"]["vocab_size"]

    def test_offline_curve_encode(snapshot, tmp_path, monkeypatch):
        import mcq_synthetic as synthetic
        from mcq import allocate, predict
        from mcq.curve import CurveStore, CurveVariant, PanelCurve

        prompts = tiny.prompts([*tiny.PROMPTS, 13, 7])
        records = [dict(tranche=name, tokens=len(ids), input_ids=ids.tolist())
                   for name, ids in zip("AABCDE", prompts, strict=True)]
        source = sourcing.SnapshotSource(snapshot)
        contract = calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10", min_expert_rows=16)
        options = dict(contract=contract, profile=profiles.profile("gb10"), device="cpu", workers=2)
        store = CurveStore(tmp_path / "curve")
        identity = dict(source=dict(source.identity(), config_sha256=hashlib.sha256(
            (snapshot / "config.json").read_bytes()).hexdigest()))
        log = journaling.Journal(tmp_path / "forward", store.root, identity, store.files)
        adapter = qwen4_moe.Adapter(source, prompts)
        plan = [read for unit in adapter.units() for read in adapter.read_plan(unit)]
        with contextlib.closing(log), source.open(plan, tmp_path / "prefetch") as reader:
            calibrate.CausalPass(adapter, reader, log, (), curve=PanelCurve(records, store), **options).run()

        class Codec(synthetic.Codec):
            def supports(self, bits):
                return bits in (2, 3) or super().supports(bits)

        def forbidden(*args, **kwargs):
            pytest.fail("offline encode ran the source model")

        adapter = qwen4_moe.Adapter(source, [], core_widths=(6,), expert_bits=3)
        for method in ("build", "gather", "routes", "stages", "finish"):
            monkeypatch.setattr(adapter, method, forbidden)
        monkeypatch.setattr(predict, "predict", lambda codec, weight, raw, *a, **kw: float(raw["H"].trace()))
        codec = Codec()
        for variant, widths in (("A", None), ("AB", None), ("AD", None), ("ABC", (2, 3)), ("ABDE", (3, 4))):
            offline = CurveVariant(store, variant)
            mix = allocate.Ladder(widths, sum(widths) / 2, allocate.matrices(adapter), encode.Fitq2Codec()) if widths else None
            seen, decisions = set(), {}
            sink = SimpleNamespace(original=lambda *a: None, decide=decisions.update,
                                   core=lambda unit, name, packed, metrics: seen.add(name),
                                   experts=lambda unit, group, packed, metrics: seen.update(packed))
            output = calibrate.Output(codec, sink, expert_bits=3 if not mix else None, mix=mix)
            root = tmp_path / variant
            log = journaling.Journal(root / "journal", root / "out", dict(curve=offline.identity()), [])
            plan = [read for unit in adapter.units() for read in calibrate.read_plan(adapter, unit, mix=mix)]
            with contextlib.closing(log), source.open(plan, tmp_path / "prefetch") as reader:
                with pytest.raises(journaling.IdentityMismatch, match="curve identity"):
                    wrong = CurveVariant(store, "AD" if variant == "A" else "A")
                    calibrate.CausalPass(adapter, reader, log, [output], offline=wrong, **options)
                calibrate.CausalPass(adapter, reader, log, [output], offline=offline, witness=True, **options).run()
            assert seen == {module.name for unit in adapter.units() for module in adapter.modules(unit)}
            assert log.edge_unit is None
            for unit in adapter.units():
                spec = adapter.expert_groups(unit)
                if spec is None:
                    continue
                evidence = log.evidence(unit)
                for name, witness in evidence["hessians"].items():
                    module = name.split("+")[0]
                    assert witness == calibrate.hessian_witness(store.raw(unit, module, variant))
                count = sum(len(ids) - int(unit == "mtp") for row, ids in zip(records, prompts)
                            if row["tranche"] in variant)
                assert sum(row[0] for row in evidence["route_rows"]) == spec.top_k * count
                alpha = calibrate.prior_rows(contract, spec.width)
                expected_prior = min(alpha, count)
                expected_identity = max(0, alpha - count)
                for natural, prior, identity in evidence["route_rows"]:
                    assert prior == expected_prior and identity == expected_identity
                    assert natural + prior + identity == natural + alpha
                if mix:
                    assert set(decisions[m.name] for m in mix.layers[unit]) == set(widths)
                    assert sum(evidence["expert_uses"].values()) == spec.top_k * count
