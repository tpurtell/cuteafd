"""GLM-5.4 F32 reference adapter against the official Transformers model, on CPU.

A tiny random model is written with the real checkpoint's tensor names in BF16. The
official ``GlmLoopForConditionalGeneration`` loads it in F32 through its own weight
conversion and runs whole; the adapter streams the same files layer by layer through
``layer_major``. Both sides must agree after every logical layer.

Needs the pinned Transformers source (families/glm54/model.py SOURCE_PINS), which the
third_party pin does not contain yet. CUTEAFD_GLM54_REFERENCE_PATH names it explicitly,
with its newer huggingface-hub: <checkout>/src:<site directory>. Without the source the
model tests skip; with the variable set a wrong source fails.
"""
from __future__ import annotations

import ast
from collections import OrderedDict
from contextlib import contextmanager
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
REF = ROOT / "python/reference"
EXPLICIT = [p for p in os.environ.get("CUTEAFD_GLM54_REFERENCE_PATH", "").split(os.pathsep) if p]
sys.path[:0] = [*EXPLICIT, str(REF)]

import fidelity_windows
from families.glm54 import model as glm

# 16 indexer heads: with 2, every fourth row over the limit ties at a score of exactly 0 (all heads cut
# by the relu), and the official topk leaves the order of ties open. The release has 32.
TEXT = dict(
    hidden_size=48, intermediate_size=32, moe_intermediate_size=16, vocab_size=128, pad_token_id=0, eos_token_id=2,
    num_hidden_layers=9, num_attention_heads=2, num_key_value_heads=2, q_lora_rank=32, kv_lora_rank=16,
    qk_nope_head_dim=16, qk_rope_head_dim=16, v_head_dim=16, index_head_dim=32, index_n_heads=16, index_topk=128,
    n_routed_experts=8, num_experts_per_tok=2, first_k_dense_replace=1, loop_prelude_layers=2, loop_layers=4,
    loop_coda_layers=3, loop_swa_window=24, num_nextn_predict_layers=1,
    indexer_types=["full", "full", "shared", "full", "shared", "full", "shared", "full", "shared"],
    rope_parameters={"rope_type": "default", "rope_theta": 10000, "mrope_section": [2, 3, 3]})
VISION = dict(depth=2, hidden_size=48, intermediate_size=32, projection_intermediate_size=64, out_hidden_size=48,
              num_heads=2, image_size=28, patch_size=14, spatial_merge_size=2)
IMAGE, BEGIN, END = 7, 5, 6


# --- pure Python ------------------------------------------------------------------


def real_like():
    kinds = ["full" if i < 3 or i % 4 == 2 else "shared" for i in range(78)]
    return SimpleNamespace(indexer_types=kinds, loop_prelude_layers=26, loop_layers=28, loop_cycles=2,
                           loop_coda_layers=24, num_hidden_layers=78, effective_num_hidden_layers=106)


def test_plan_of_the_release():
    steps = glm.plan(real_like())
    assert [s.physical for s in steps] == [*range(26), *range(26, 54), *range(26, 54), *range(54, 78)]
    assert [i for i, s in enumerate(steps) if s.first] == [26, 54]
    assert [i for i, s in enumerate(steps) if s.last] == [53, 81]
    assert [i for i, s in enumerate(steps) if s.selects] == [0, 1, 2, *range(6, 54, 4), *range(82, 106, 4)]
    # The second pass reads the first pass's keys and selection for the same physical layer.
    assert steps[54].reads() == ["topk26", "kv26"] and steps[81].reads() == ["topk50", "kv53", "anchor1"]
    held = glm.live_after(steps, 53)
    assert sorted(held) == sorted([f"kv{i}" for i in range(26, 54)] + [f"topk{i}" for i in range(26, 54, 4)])
    # Nothing outlives its last reader, and everything read was kept.
    assert glm.live_after(steps, 81) == [] and glm.live_after(steps, 105) == []
    for index, step in enumerate(steps[1:], 1):
        assert set(step.reads()) <= set(glm.live_after(steps, index - 1)) | set(step.writes())


def test_layer_state_drops_unreferenced_files_and_loads_only_what_is_read(tmp_path):
    torch = pytest.importorskip("torch")
    import layer_major
    binding = {"state_bytes_per_layer": 0}
    state = layer_major.LayerState(tmp_path, binding)
    rows = torch.arange(4.0)
    for layer, values, reuse in ((0, {"hidden": rows, "kv": rows + 1}, ()), (1, {"hidden": rows + 2, "kv": None}, ("kv",)),
                                 (2, {"hidden": rows + 3, "kv": None}, ("kv",))):
        pending = state.begin(layer)
        state.save(pending, "w", values, reuse=reuse)
        state.commit(pending)
    assert sorted(str(p.relative_to(tmp_path)) for p in tmp_path.glob("*/*")) == ["layer001/w.kv.bin", "layer003/w.hidden.bin"]
    # A crash after the commit and before its cleanup: the resume deletes what is left over.
    (tmp_path / "layer002").mkdir()
    for stale in ("layer002/w.hidden.bin", "layer001/w.hidden.bin"):
        (tmp_path / stale).write_bytes(b"old")
    resumed = layer_major.LayerState(tmp_path, binding)
    assert sorted(str(p.relative_to(tmp_path)) for p in tmp_path.glob("*/*")) == ["layer001/w.kv.bin", "layer003/w.hidden.bin"]
    assert set(resumed.load("w", "cpu", names={"hidden"})) == {"hidden"}
    assert torch.equal(resumed.load("w", "cpu")["kv"], rows + 1)
    # Damaged state is refused before anything is deleted.
    (tmp_path / "layer002").mkdir()
    (tmp_path / "layer003/w.hidden.bin").write_bytes(b"bad")
    with pytest.raises(ValueError, match="differs"):
        layer_major.LayerState(tmp_path, binding)
    assert (tmp_path / "layer002").exists()


def test_abort_while_writing_the_first_state(tmp_path, monkeypatch):
    """The leftovers must not cost the restart its headroom; files the run cannot have written stay."""
    torch = pytest.importorskip("torch")
    import layer_major
    binding = {"state_bytes_per_layer": 4000, "windows": {"a": "", "b.1": ""}}
    root = tmp_path / "state"
    disk = layer_major.HEADROOM + 6000

    def usage(path):
        return SimpleNamespace(free=disk - sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file()))
    monkeypatch.setattr(layer_major.shutil, "disk_usage", usage)
    sync, calls = os.fsync, []

    def die(descriptor):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        sync(descriptor)
    state = layer_major.LayerState(root, binding)
    pending = state.begin(-1)
    monkeypatch.setattr(layer_major.os, "fsync", die)
    state.save(pending, "a", {"hidden": torch.ones(500)})
    with pytest.raises(KeyboardInterrupt):
        state.save(pending, "b.1", {"hidden": torch.ones(500)})
    monkeypatch.setattr(layer_major.os, "fsync", sync)
    assert sorted(p.name for p in root.glob("*/*")) == ["a.hidden.bin", "b.1.hidden.bin"]
    assert not (root / "latest.json").exists()
    with pytest.raises(ValueError, match="headroom"):
        state.begin(-1)  # what a restart met before: the leftovers are in the way
    for foreign in ("layer000/other.hidden.bin", "layer000/notes.txt", "layer050/a.hidden.bin"):
        (root / foreign).parent.mkdir(exist_ok=True)
        (root / foreign).write_bytes(b"x")
    restarted = layer_major.LayerState(root, binding)
    assert sorted(str(p.relative_to(root)) for p in root.glob("*/*")) == [
        "layer000/notes.txt", "layer000/other.hidden.bin", "layer050/a.hidden.bin"]
    pending = restarted.begin(-1)
    restarted.save(pending, "a", {"hidden": torch.ones(500)})
    restarted.commit(pending)
    assert torch.equal(layer_major.LayerState(root, binding).load("a", "cpu")["hidden"], torch.ones(500))


# --- against the official model ---------------------------------------------------


@pytest.fixture(scope="module")
def official():
    pytest.importorskip("torch")
    try:
        glm.source_identity()
        from transformers.models.glm_loop import modeling_glm_loop
    except (ImportError, ValueError) as error:
        if EXPLICIT:
            raise
        pytest.skip(f"pinned GLM-5.4 Transformers source not on the path: {error}")
    return modeling_glm_loop


def test_ledger_lists_every_cast_of_the_text_path(official):
    source = Path(official.__file__).read_text()
    ledger = json.loads(glm.CAST_LEDGER.read_bytes())
    listed = {(row["line"], row["expression"]) for row in ledger["casts"] + ledger["vision_casts"]}
    assert all(row["original"] and row["reference"] for row in ledger["casts"] + ledger["vision_casts"])
    names = {"float", "half", "bfloat16", "double", "to", "type", "type_as", "softmax", "finfo", "rms_norm"}
    found = {(n.lineno, " ".join(ast.get_source_segment(source, n).split())) for n in ast.walk(ast.parse(source))
             if isinstance(n, ast.Call) and n.lineno < 1610
             and ((isinstance(n.func, ast.Attribute) and n.func.attr in names)
                  or any(k.arg == "dtype" for k in n.keywords))}
    assert found <= listed, sorted(found - listed)


def write_checkpoint(folder, official, seed=0):
    """Random weights under the release's names and dtypes, plus an MTP layer the reference must ignore."""
    import torch
    from safetensors.torch import save_file
    from transformers.models.glm_loop.configuration_glm_loop import GlmLoopConfig
    config = GlmLoopConfig(text_config=dict(TEXT), vision_config=dict(VISION), image_token_id=IMAGE,
                           image_start_token_id=BEGIN, image_end_token_id=END, video_token_id=8,
                           video_start_token_id=3, video_end_token_id=4)
    raw = config.to_dict()
    raw["model_type"] = "glm_loop"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(raw))
    generator = torch.Generator().manual_seed(seed)

    def draw(shape, scale):
        return (torch.randn(shape, generator=generator) * scale).to(torch.bfloat16)
    text = config.text_config
    contract = glm.outer_contract(text)
    for step in glm.plan(text):
        contract.update(glm.layer_contract(official, text, step))
    tensors = {}
    for name, (shape, dtype) in contract.items():
        if name.endswith(("norm.weight", "layernorm.weight")):
            tensors[name] = (1 + draw(shape, 0.2).float()).to(torch.bfloat16)
        elif dtype == "F32":
            tensors[name] = torch.randn(shape, generator=generator) * 0.1
        elif name.startswith("loop_region_gate"):
            tensors[name] = draw(shape, 0.15 if name.endswith("weight") else 0.5)
        elif name == glm.EMBED:
            tensors[name] = draw(shape, 1.0)
        else:
            tensors[name] = draw(shape, 1.5 * shape[-1] ** -0.5)
    tensors[f"{glm.PREFIX}layers.{text.num_hidden_layers}.eh_proj.weight"] = draw([4, 8], 1.0)
    config.vision_config._attn_implementation = "sdpa"
    for name, value in official.GlmLoopVisionModel(config.vision_config).named_parameters():
        tensors["model.visual." + name] = draw(value.shape, 0.1 if value.ndim > 1 else 1.0)
    names = sorted(tensors)
    shards = {"model-00001-of-00002.safetensors": names[::2], "model-00002-of-00002.safetensors": names[1::2]}
    for shard, members in shards.items():
        save_file({n: tensors[n].contiguous() for n in members}, folder / shard)
    index = {n: shard for shard, members in shards.items() for n in members}
    (folder / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": index}))
    return folder


@pytest.fixture(scope="module")
def snapshot(official, tmp_path_factory):
    return write_checkpoint(tmp_path_factory.mktemp("glm54") / "tiny", official)


@pytest.fixture(scope="module")
def whole(official, snapshot):
    """The official model, loaded by Transformers' own conversion, whole and in F32."""
    import torch
    network, report = official.GlmLoopForConditionalGeneration.from_pretrained(
        snapshot, dtype=torch.float32, attn_implementation="eager", experts_implementation="eager",
        output_loading_info=True)
    assert not report["missing_keys"] and not report["mismatched_keys"]
    assert {p.dtype for p in network.parameters()} == {torch.float32}
    return network.eval()


def random_tokens(count, seed):
    return np.random.default_rng(seed).integers(10, 128, count).tolist()


def run_whole(network, tokens, **inputs):
    """Every logical layer's output, blended where a cycle ends, and the logits, from one official forward."""
    import torch
    text = network.model.language_model
    raw, entries, handles = [], [], []
    for layer in text.layers:
        handles.append(layer.register_forward_pre_hook(lambda _m, args: entries.append(args[0])))
        handles.append(layer.register_forward_hook(lambda _m, _a, output: raw.append(output[0])))
    handles.append(text.norm.register_forward_pre_hook(lambda _m, args: entries.append(args[0])))
    try:
        with torch.inference_mode():
            logits = network(input_ids=torch.tensor([tokens]), use_cache=False, **inputs).logits[0]
    finally:
        for handle in handles:
            handle.remove()
    # The input of layer i + 1 is layer i's output after any damp blend.
    return [e.clone() for e in entries[1:]], raw, logits


@pytest.fixture
def family(official, snapshot, monkeypatch):
    import layer_major
    from families.glm54.golden import Family
    monkeypatch.setattr(layer_major, "DEVICE", "cpu")
    return Family(snapshot, "cpu")


def run_adapter(family, windows, *, tiled, change=None):
    """The golden runner's per-layer loop without its files: outputs per window and logical layer."""
    import torch
    family.configure()
    outputs = {w["id"]: [] for w in windows}
    logits = {}
    with torch.inference_mode():
        state = {w["id"]: (family.embed(w["tokens"]) if "hidden" not in w else w["hidden"], family.initial_carry(w))
                 for w in windows}
        family.release_outer()
        for index in range(family.layers):
            module = family.load_layer(index)
            for w in windows:
                hidden, carry = state[w["id"]]
                reads = {k: v for k, v in carry.items() if k in family.carry_reads(index)}
                if change is not None:
                    reads = change(index, reads, carry)
                with family.geometry() if tiled else family.official_geometry():
                    hidden, out, reuse = family.forward(module, index, hidden, reads)
                state[w["id"]] = hidden, {n: carry[n] if n in reuse else v for n, v in out.items()}
                outputs[w["id"]].append(hidden)
        family.load_final()
        for w in windows:
            logits[w["id"]] = (family.final if tiled else family.official_final)(state[w["id"]][0][0])
        family.release_final()
    return outputs, logits


DEVICES = ["cpu", "cuda"]


@pytest.fixture
def one_thread():
    """torch's CPU kernels split work by thread, and sigmoid and silu round the last partial vector differently."""
    import torch
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def need(device):
    import torch
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no GPU")
    if device == "cuda":  # a container's limit does not cover the card's memory on a Spark
        torch.cuda.set_per_process_memory_fraction(min(1.0, 16 * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("change", [None, "linears without fixed rows"])
def test_layers_do_not_depend_on_what_follows(official, snapshot, monkeypatch, one_thread, device, change):
    """A longer text leaves the earlier rows bit-identical in all layers, with a top-k limit that cuts."""
    import torch
    import layer_major
    from families.glm54.golden import Family
    need(device)
    monkeypatch.setattr(layer_major, "DEVICE", device)
    monkeypatch.setattr(glm, "SPAN", 256)
    family = Family(snapshot, device)
    if change:
        import shape_invariant
        monkeypatch.setattr(shape_invariant, "linear", shape_invariant._linear)
    same = []
    for short, long in ((96, 128), (288, 320), (512, 704), (704, 1216)):  # multiples of 32 for the CPU
        tokens = random_tokens(long, 9)
        outputs, _ = run_adapter(family, [{"id": "long", "tokens": tokens}, {"id": "short", "tokens": tokens[:short]}],
                                 tiled=True)
        same += [torch.equal(a[:, :short], b) for a, b in zip(outputs["long"], outputs["short"])]
    print(f"{device}, {change}: {sum(same)}/{len(same)} layer outputs bit-identical")
    assert all(same) is (change is None)


def selections(official, device, lengths, tiled):
    """One release-sized indexer over texts of several lengths: raw scores and selections.

    Tokens repeat a few prototypes with a relative noise of 1e-6 and share one position, so
    the cutoff falls among scores a few rounding steps apart.
    """
    import torch
    import shape_invariant
    config = SimpleNamespace(hidden_size=6144, index_n_heads=32, index_head_dim=128, qk_rope_head_dim=64,
                             index_topk=2048, q_lora_rank=2048)
    generator = torch.Generator().manual_seed(1)
    with torch.device("meta"):
        indexer = official.GlmLoopIndexer(config, 0)
    for name, value in list(indexer.named_parameters()):
        data = torch.randn(value.shape, generator=generator) * value.shape[-1] ** -0.5
        glm.set_tensor(indexer, name, (data + 1 if name == "k_norm.weight" else data).to(device))
    longest = max(lengths)
    pick = torch.randint(0, 5, (longest,), generator=generator)

    def draw(width):
        rows = torch.randn(5, width, generator=generator)[pick]
        return (rows * (1 + 1e-6 * torch.randn(rows.shape, generator=generator)))[None].to(device)
    hidden, query = draw(6144), draw(2048)
    angles = torch.randn(1, 1, 64, generator=generator).expand(1, longest, 64).to(device)
    captured, original = [], shape_invariant.fixed_index_topk

    def topk(scores, slots):
        captured.append(scores)
        return original(scores, slots)
    results = {}
    shape_invariant.fixed_index_topk = topk
    try:
        with torch.inference_mode():
            for length in lengths:
                captured.clear()
                mask = torch.full((1, length, length), torch.finfo(torch.float32).min, device=device).triu(1)
                with (glm.geometry if tiled else glm.official_geometry)(official):
                    ids = indexer(hidden[:, :length], query[:, :length],
                                  (angles[:, :length].cos(), angles[:, :length].sin()), mask)[0]
                scores = torch.full((length, length), torch.finfo(torch.float32).min)
                row = 0
                for tile in captured:
                    count, width = min(tile.shape[1], length - row), min(tile.shape[2], length)
                    scores[row:row + count, :width] = tile[0, :count, :width].cpu()
                    row += count
                chosen = torch.zeros(length, length, dtype=torch.bool)
                chosen.scatter_(1, ids.long().cpu(), True)
                results[length] = scores.tril(), chosen.tril()
    finally:
        shape_invariant.fixed_index_topk = original
    return results


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("change", [None, "linears without fixed rows", "whole text at once"])
def test_selection_does_not_depend_on_what_follows(official, monkeypatch, one_thread, device, change):
    """2,048 of up to 4,200 tokens: the shared rows' scores and selections are identical bit for bit."""
    import torch
    need(device)
    if change == "linears without fixed rows":
        if device == "cpu":
            pytest.skip("the CPU product of these widths does not depend on the row count")
        import shape_invariant
        monkeypatch.setattr(shape_invariant, "linear", shape_invariant._linear)
    lengths = (2250, 3000, 3333, 4200)
    results = selections(official, device, lengths, tiled=change != "whole text at once")
    scores, chosen = results[lengths[-1]]
    assert (chosen.sum(-1) == torch.arange(1, 4201).clamp_max(2048)).all()
    differing = {"scores": 0, "rows": 0}
    for length in lengths[:-1]:
        own_scores, own = results[length]
        differing["scores"] += (own_scores != scores[:length, :length]).sum().item()
        differing["rows"] += (own != chosen[:length, :length]).any(-1).sum().item()
    print(f"{device}, {change}: {differing['scores']} scores and {differing['rows']} rows' selections differ")
    assert (differing == {"scores": 0, "rows": 0}) is (change is None)


def error(a, b):
    return ((a - b).abs().max() / b.abs().max()).item()


# Window 24, top-k 128: below the window, between both, a whole tile, and beyond the top-k limit.
LENGTHS = [9, 24, 25, 100, 128, 129, 300, 517]


@pytest.mark.parametrize("tiled", [False, True])
def test_every_logical_layer_matches_the_official_model(family, whole, tiled, monkeypatch):
    """Several texts at once, each compared with its own whole-model forward: bit for bit without tiles."""
    import torch
    monkeypatch.setattr(glm, "SPAN", 256)  # 300 and 517 tokens cross it
    windows = [{"id": f"w{n}", "tokens": random_tokens(n, n)} for n in LENGTHS]
    outputs, logits = run_adapter(family, windows, tiled=tiled)
    assert family.layers == 13 == whole.config.text_config.effective_num_hidden_layers
    for w in windows:
        expected, _, expected_logits = run_whole(whole, w["tokens"])
        assert len(expected) == len(outputs[w["id"]]) == 13
        for index, (got, want) in enumerate(zip(outputs[w["id"]], expected)):
            assert got.dtype == torch.float32
            same = error(got, want) < 2e-5 if tiled else torch.equal(got, want)
            assert same, (w["id"], index, error(got, want))
        assert (error(logits[w["id"]], expected_logits) < 2e-5 if tiled
                else torch.equal(logits[w["id"]], expected_logits))


def test_the_long_texts_really_use_the_limits(family, whole):
    """Guard for the test above: selection, window and damp gates all change the tiny model's output."""
    config = whole.config.text_config
    tokens = random_tokens(300, 300)
    base, raw, _ = run_whole(whole, tokens)
    assert error(base[5], raw[5]) > 1e-2 and error(base[9], raw[9]) > 1e-2  # blended, not the raw layer output
    for name, value in (("index_topk", 300), ("loop_swa_window", 300)):
        previous = getattr(config, name)
        modules = [m for m in whole.modules() if hasattr(m, name)]
        setattr(config, name, value)
        for m in modules:
            setattr(m, name, value)
        try:
            changed, _, _ = run_whole(whole, tokens)
        finally:
            setattr(config, name, previous)
            for m in modules:
                setattr(m, name, previous)
        assert error(changed[-1], base[-1]) > 1e-3, name


def mistakes(family):
    def rename(prefix, choose):
        def change(index, reads, carry):
            if family.steps[index].cycle != 1:
                return reads
            return {k: carry[choose(k)] if k.startswith(prefix) else v for k, v in reads.items()}
        return change
    other = {"kv2": "kv3", "kv3": "kv2", "kv4": "kv5", "kv5": "kv4", "topk1": "topk3", "topk3": "topk5", "topk5": "topk5"}

    def shifted(index, reads, carry):
        return {k: v.roll(1, dims=2) if k.startswith("kv") else v for k, v in reads.items()}
    # Only names still held may be swapped in; the first second-pass layer sees all of them.
    return {"keys of another layer": lambda i, r, c: rename("kv", other.get)(i, r, c) if i == 6 else r,
            "selection of another layer": lambda i, r, c: rename("topk", other.get)(i, r, c) if i == 6 else r,
            "keys one position off": shifted}


@pytest.mark.parametrize("name", ["keys of another layer", "selection of another layer", "keys one position off"])
def test_wrong_first_pass_state_is_caught(family, whole, name):
    tokens = random_tokens(300, 300)
    expected, _, _ = run_whole(whole, tokens)
    outputs, _ = run_adapter(family, [{"id": "w", "tokens": tokens}], tiled=True, change=mistakes(family)[name])
    errors = [error(a, b) for a, b in zip(outputs["w"], expected)]
    assert max(errors[:6]) < 2e-5 and errors[6] > 1e-3, errors


@pytest.mark.parametrize("name", ["no gate", "gates swapped", "no gate in the first pass", "second pass selects anew",
                                  "window without the row itself", "window one longer", "window as a second softmax"])
def test_wrong_loop_is_caught(family, whole, official, monkeypatch, name):
    import torch
    first_wrong = 6
    if name in ("no gate", "no gate in the first pass"):
        original = glm.damp_blend
        calls = []

        def blend(gate, anchor, hidden):
            calls.append(1)
            return hidden if name == "no gate" or len(calls) == 1 else original(gate, anchor, hidden)
        monkeypatch.setattr(glm, "damp_blend", blend)
        first_wrong = 5
    elif name == "gates swapped":
        original = glm.gate_names
        monkeypatch.setattr(glm, "gate_names", lambda cycle: original(1 - cycle))
        first_wrong = 5
    elif name == "second pass selects anew":
        # Layer 3 has an indexer; let the second pass use it instead of the first pass's list.
        original = official.GlmLoopAttention.forward

        def forward(self, hidden_states, position_embeddings, attention_mask, **kwargs):
            if kwargs.get("loop_prefix_key_values") is not None and self.indexer is not None:
                q = self.q_a_layernorm(self.q_a_proj(hidden_states))
                kwargs["prev_topk_indices"] = self.indexer(hidden_states, q, position_embeddings, attention_mask[:, 0])
            return original(self, hidden_states, position_embeddings, attention_mask, **kwargs)
        monkeypatch.setattr(official.GlmLoopAttention, "forward", forward)
        first_wrong = 7
    elif name.startswith("window") and name != "window as a second softmax":
        original = official.create_sliding_window_causal_mask

        def mask(**kwargs):
            value = original(**kwargs)
            length = value.shape[-1]
            rows = torch.arange(length)
            floor = torch.finfo(value.dtype).min
            if name == "window without the row itself":
                value[..., rows, rows] = floor
            else:
                value[..., rows[24:], rows[24:] - 24] = 0
            return value
        monkeypatch.setattr(official, "create_sliding_window_causal_mask", mask)
    else:
        original = official.eager_attention_forward

        def attention(module, query, key, value, attention_mask, scaling, **kwargs):
            length = key.shape[-2] // 2
            if attention_mask.shape[-1] == attention_mask.shape[-2]:
                return original(module, query, key, value, attention_mask, scaling, **kwargs)
            halves = [original(module, query, key[..., s, :], value[..., s, :], attention_mask[..., s], scaling, **kwargs)[0]
                      for s in (slice(0, length), slice(length, None))]
            return (halves[0] + halves[1]) / 2, None
        monkeypatch.setattr(official, "eager_attention_forward", attention)
    tokens = random_tokens(300, 300)
    outputs, _ = run_adapter(family, [{"id": "w", "tokens": tokens}], tiled=name != "window as a second softmax")
    monkeypatch.undo()
    expected, _, _ = run_whole(whole, tokens)
    errors = [error(a, b) for a, b in zip(outputs["w"], expected)]
    assert max(errors[:first_wrong]) < 2e-5 and errors[first_wrong] > 1e-4, errors


# --- images: three different position axes ----------------------------------------


def image_window():
    """Two images, 2x5 and 3x2 merged tokens, so T, H and W all differ."""
    tokens, media = random_tokens(20, 1), []
    for h, w in ((2, 5), (3, 2)):
        tokens += [BEGIN]
        media.append({"start": len(tokens), "len": h * w, "kind": "image", "grid": [1, 2 * h, 2 * w]})
        tokens += [IMAGE] * (h * w) + [END] + random_tokens(30, h)
    return {"id": "image", "tokens": tokens, "media": media}


def image_inputs(window):
    import torch
    kinds = torch.zeros(1, len(window["tokens"]), dtype=torch.int32)
    for span in window["media"]:
        kinds[0, span["start"]:span["start"] + span["len"]] = 1
    grids = torch.tensor([s["grid"] for s in window["media"]])
    patches = int(grids.prod(-1).sum())
    pixels = torch.randn(patches, 3 * 2 * 14 * 14, generator=torch.Generator().manual_seed(3))
    return dict(pixel_values=pixels, image_grid_thw=grids, mm_token_type_ids=kinds)


@pytest.fixture
def pictures(family, whole, snapshot, monkeypatch):
    """The image window with the adapter's own tower rows already in its embedding."""
    import torch
    import glm54_media
    from glm_flash_media import official_tower_arithmetic
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self: self)
    window = image_window()
    inputs = image_inputs(window)
    tower = glm54_media.load_tower(snapshot, "fp32")
    with torch.inference_mode(), official_tower_arithmetic():
        rows = tower(inputs["pixel_values"], inputs["image_grid_thw"]).pooler_output
        hidden = family.embed(window["tokens"])
        offset = 0
        for span in window["media"]:
            hidden[0, span["start"]:span["start"] + span["len"]] = rows[offset:offset + span["len"]]
            offset += span["len"]
    return {**window, "hidden": hidden}, inputs


def test_images_match_the_official_model(family, whole, pictures):
    window, inputs = pictures
    expected, _, logits = run_whole(whole, window["tokens"], **inputs)
    positions = family.initial_carry(window)["positions"]
    assert not (positions[1] == positions[2]).all() and not (positions[0] == positions[1]).all()
    for tiled in (False, True):
        outputs, got = run_adapter(family, [window], tiled=tiled)
        assert max(error(a, b) for a, b in zip(outputs["image"], expected)) < 2e-5
        assert error(got["image"], logits) < 2e-5


@pytest.mark.parametrize("order", [(0, 2, 1), (1, 0, 2), (2, 1, 0), "text positions", "plain modulo"])
def test_wrong_position_axes_are_caught(family, whole, pictures, order):
    import torch
    window, inputs = pictures
    expected, _, _ = run_whole(whole, window["tokens"], **inputs)
    if order == "plain modulo":  # the axis table without exhausted sections
        family.rotary.mrope_axes = torch.arange(8) % 3
        carry = family.initial_carry(window)
    elif order == "text positions":
        carry = {}
    else:
        carry = {"positions": family.initial_carry(window)["positions"][list(order)]}
    family.initial_carry = lambda _: carry
    outputs, _ = run_adapter(family, [window], tiled=True)
    assert error(outputs["image"][0], expected[0]) > 1e-4


# --- the runner -------------------------------------------------------------------


def panel(lengths):
    windows = []
    for i, n in enumerate(lengths):
        start = n - 40
        windows.append({"id": f"w{i}", "tokens": random_tokens(n, 50 + i), "roles": ["ctx"] * start + ["gen"] * 40,
                        "score_from": start, "bucket": fidelity_windows.bucket(start)})
    manifest = {"schema": fidelity_windows.SET_SCHEMA, "family": "glm54", "checkpoint": glm.CHECKPOINT,
                "windows": windows, "quick_windows": ["w0"]}
    manifest["set_sha256"] = fidelity_windows.set_hash(manifest)
    return manifest


def test_pilot_and_loop_probe(official, snapshot, tmp_path, monkeypatch, capsys):
    """Command line to estimate; the pilot's state is then taken over by the full run's own family."""
    import torch
    import layer_major
    from families.glm54 import golden, pilot
    monkeypatch.setattr(layer_major, "verify_snapshot", lambda manifest, path: {"snapshot_revision": Path(path).name})
    monkeypatch.setattr(layer_major, "HEADROOM", 0)
    monkeypatch.setattr(layer_major, "DEVICE", "cpu")
    monkeypatch.setattr(golden.model, "verify_snapshot_pins", lambda _: None)
    monkeypatch.setattr(golden.model, "check_gate_epsilon", lambda _: None)
    manifest = panel([300, 90])
    (tmp_path / "windows.json").write_text(json.dumps(manifest))
    out = tmp_path / "golden"
    common = ["golden.py", "--snapshot", str(snapshot), "--windows", str(tmp_path / "windows.json"), "--out", str(out),
              "--device", "cpu"]
    monkeypatch.setattr(sys, "argv", [*common, "--taps", "w1", "--pilot-layers", "4"])
    golden.main()
    rows = json.loads((out / "pilot.json").read_bytes())["layers"]
    assert [r["kind"] for r in rows] == ["dense", "experts, own selection", "experts", "experts, own selection"]
    for row in rows:
        assert min(row[k] for k in ("read", "convert", "compute", "state")) > 0
        assert row["seconds"] == pytest.approx(sum(row[k] for k in ("read", "convert", "compute", "state")))
    before = (tmp_path / "golden-layer-state/latest.json").read_bytes()
    monkeypatch.setattr(sys, "argv", [*common, "--loop-probe"])
    golden.main()
    probe = json.loads((tmp_path / "golden-loop-probe/pilot.json").read_bytes())["layers"]
    assert [(r["logical"], r["physical"], r["kind"]) for r in probe] == [
        (1, 1, "experts, own selection"), (2, 2, "experts"), (6, 2, "second pass")]
    result = json.loads((tmp_path / "golden-loop-probe/estimate.json").read_bytes())
    mean = {}
    for row in rows + probe:
        mean.setdefault(row["kind"], []).append(row["seconds"])
    mean = {k: sum(v) / len(v) for k, v in mean.items()}
    # 13 layers: 1 dense, 4 with their own selection (1, 3, 5, 11), 4 in the second pass, 4 others.
    assert result["panel_hours"] * 3600 == pytest.approx(
        mean["dense"] + 4 * mean["experts, own selection"] + 4 * mean["second pass"] + 4 * mean["experts"])
    # The same layers through the official code, for the tapped text only; a changed value shows.
    command = [str(ROOT / "python/reference/families/glm54/pilot.py")]
    small, official_out = tmp_path / "subset.json", tmp_path / "golden-official"
    monkeypatch.setattr(sys, "argv", [*command, "subset", str(tmp_path / "windows.json"), str(small), "w1"])
    pilot.main()
    monkeypatch.setattr(sys, "argv", [*common, "--taps", "w1", "--pilot-layers", "4", "--geometry", "official-full",
                                      "--windows", str(small), "--out", str(official_out)])
    golden.main()
    monkeypatch.setattr(sys, "argv", [*command, "compare", str(snapshot), str(out), str(official_out)])
    pilot.main()
    compared = json.loads((official_out / "comparison.json").read_bytes())
    assert set(compared) == {f"w1/layer{i:03d}.hidden" for i in range(4)} | {f"w1/layer{i:03d}.selection" for i in (0, 1, 3)}
    length = len(next(w["tokens"] for w in manifest["windows"] if w["id"] == "w1"))
    for name, row in compared.items():
        assert row["rows"] == length and row.get("rows_with_another_selection", 0) == 0 and row.get("worst_row", 0) < 2e-5
    assert any(not row["identical"] for row in compared.values() if "identical" in row)  # two ways of computing
    config = golden.Family(snapshot, "cpu").config
    for name, change in (("layer002.hidden", 1e-2), ("layer003.selection", None)):
        path = out / f"taps/w1/{name}.bin"
        kept = path.read_bytes()
        values = np.frombuffer(kept, "<f4" if change else "<i4").copy()
        if change:
            values[-1] += change
        else:  # the last row loses its first position
            last = values.reshape(length, -1)[-1]
            last[last == last.min()] = length - 1
        path.write_bytes(values.tobytes())
        row = pilot.compare(out / "taps", official_out / "taps", config)[f"w1/{name}"]
        assert row.get("rows_with_another_selection", 0) == 1 or row.get("worst_row", 0) > 1e-4, row
        path.write_bytes(kept)
    # The probe leaves the pilot's state alone, and the full run accepts it.
    assert (tmp_path / "golden-layer-state/latest.json").read_bytes() == before
    family = golden.Family(snapshot, "cpu")
    family.taps = ["w1"]
    ran = []
    forward = family.forward
    family.forward = lambda module, index, *rest: (ran.append(index), forward(module, index, *rest))[1]
    layer_major.run(SimpleNamespace(snapshot=snapshot, windows=tmp_path / "windows.json", out=out, pilot_layers=6), family)
    assert sorted(set(ran)) == [4, 5]
    # The calculated peak of the state is the most the runner ever has on disk.
    assert pilot.state_peak(family, [300, 90]) >= sum(family.state_bytes(n) for n in (300, 90)) / 2


def runner_on_cpu(monkeypatch):
    import layer_major
    monkeypatch.setattr(layer_major, "verify_snapshot", lambda manifest, path: {"snapshot_revision": Path(path).name})
    monkeypatch.setattr(layer_major, "HEADROOM", 0)
    monkeypatch.setattr(layer_major, "DEVICE", "cpu")


def test_reply_sizes(family, snapshot, tmp_path, monkeypatch):
    """The recorder changes no bit, and finds what the official experts give with one slice of the inner width."""
    import torch
    import layer_major
    from families.glm54 import replies
    runner_on_cpu(monkeypatch)
    monkeypatch.setattr(replies, "SAMPLE", 1)
    monkeypatch.setattr(replies, "LIMIT", 0.05)
    (tmp_path / "windows.json").write_text(json.dumps(panel([300, 90])))
    forward, wanted = family.forward, {}

    def slices_of(experts, args):
        width = experts.down_proj.shape[-1]
        for sparks in (1, 2, 4):
            for rank in range(sparks):
                part = copy.copy(experts)
                part._forward_pre_hooks, part._forward_hooks = OrderedDict(), OrderedDict()
                down = torch.zeros_like(experts.down_proj)
                at = slice(rank * width // sparks, (rank + 1) * width // sparks)
                down[..., at] = experts.down_proj[..., at]
                part._parameters = {**experts._parameters, "down_proj": torch.nn.Parameter(down, requires_grad=False)}
                wanted.setdefault((current[0], sparks, rank), []).append(part(*args))
    current = []

    def watched(module, index, hidden, carry):
        current[:] = [index]
        experts = getattr(module[0].mlp, "experts", None)
        handle = experts.register_forward_pre_hook(slices_of) if experts is not None else None
        try:
            return forward(module, index, hidden, carry)
        finally:
            if handle is not None:
                handle.remove()
    states = []
    for name, run in (("plain", layer_major.run), ("recorded", replies.recording(layer_major.run))):
        if name == "recorded":
            family.forward = watched
        run(SimpleNamespace(snapshot=snapshot, windows=tmp_path / "windows.json", out=tmp_path / name, pilot_layers=13), family)
        states.append(json.loads((tmp_path / f"{name}-layer-state/latest.json").read_bytes())["windows"])
    assert states[0] == states[1] and not (tmp_path / "plain/replies").exists()  # with every tensor's SHA-256
    files = sorted((tmp_path / "recorded/replies").glob("layer*.json"))
    assert [path.name for path in files] == [f"layer{i:03d}.json" for i in range(1, 13)]
    shares = []
    for path in files:
        found = json.loads(path.read_bytes())
        assert (found["texts"], found["rows"]) == (2, 390) and found["physical"] == family.steps[found["logical"]].physical
        for sparks in (1, 2, 4):
            for rank, row in enumerate(found["sparks"][str(sparks)]):
                size = torch.cat(wanted[found["logical"], sparks, rank]).abs()
                assert row["max"] == pytest.approx(size.max().item(), rel=1e-5)
                assert row["share_above"] == pytest.approx((size > 0.05).double().mean().item(), abs=2 / size.numel())
                over = (size > 0.05).any(-1).double().mean().item()
                assert row["share_of_rows_above"] == pytest.approx(over, abs=1 / 390)
                ascending = size.flatten().sort().values
                assert row["p999"] == pytest.approx(ascending[math.ceil(0.999 * len(ascending)) - 1].item(), rel=5e-3)
                shares.append(row["share_above"])
    assert 0 < min(shares) < max(shares) < 1
    # The texts of the prefix check are left out.
    seen = []
    probe = SimpleNamespace(out=tmp_path / "probe", _prefix_probe=True)
    replies.recording(lambda a, f: seen.append(f.observe(None, 3)))(probe, family)
    assert seen[0].__enter__() is None and not (tmp_path / "probe").exists()


def test_split_run(family, snapshot, tmp_path, monkeypatch):
    """Layers, prefix proof and logits in separate starts: only on one runtime, and with every layer's replies."""
    import torch
    import layer_major
    from families.glm54 import replies
    runner_on_cpu(monkeypatch)
    monkeypatch.setattr(fidelity_windows, "collect_runtime_platform", lambda: {})
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    manifest = panel([680, 90])
    windows = tmp_path / "windows.json"
    windows.write_text(json.dumps(manifest))
    modes = {"layers": {"pilot_layers": 13}, "prefix": {"prefix_only": True}, "golden": {}}

    def start(mode, image, out, run=replies.recording(layer_major.run)):
        monkeypatch.setenv("CUTEAFD_REFERENCE_IMAGE_SHA256", image)
        run(SimpleNamespace(snapshot=snapshot, windows=windows, out=tmp_path / out, **modes[mode]), family)

    def refused(mode, image, out, reason):
        with pytest.raises(ValueError, match=reason):
            start(mode, image, out)
    # Review #4467: layers on A, the proof on B, logits on A. The runner alone takes that proof over.
    start("layers", "A", "mixed")
    refused("prefix", "B", "mixed", "mixed runtimes, image_sha256")
    start("prefix", "B", "mixed", layer_major.run)
    refused("golden", "A", "mixed", "mixed runtimes, image_sha256")
    # The proof first, then layers elsewhere.
    start("prefix", "B", "early")
    refused("layers", "A", "early", "mixed runtimes, image_sha256")
    # One image throughout gives a reference the evaluation accepts, with the replies of all layers.
    start("layers", "A", "whole")
    start("prefix", "A", "whole")
    out = tmp_path / "whole"
    gate = tmp_path / "whole" / (json.loads((out / "qualified-gate.json").read_bytes())["gate"] + "-layer-state/latest.json")
    kept = gate.read_bytes()
    for name, other in (("torch", "9.9"), ("transformers", "9.9"), ("compute_capability", [12, 0]), ("arithmetic", {})):
        proof = json.loads(kept)
        assert proof["binding"][name] != other
        proof["binding"][name] = other
        gate.write_text(json.dumps(proof))
        refused("golden", "A", "whole", f"mixed runtimes, {name}")
    gate.write_text(json.dumps({**json.loads(kept), "layer": 11}))
    refused("golden", "A", "whole", "lacks the state of its last layer")
    gate.write_bytes(kept)
    for index in (1, 12):
        path = out / f"replies/layer{index:03d}.json"
        record = path.read_bytes()
        path.unlink()
        refused("golden", "A", "whole", f"logical layer {index} is committed without")
        path.write_text(json.dumps({**json.loads(record), "rows": 769}))
        refused("golden", "A", "whole", f"logical layer {index} is committed without")
        path.write_bytes(record)
    start("golden", "A", "whole")
    meta = json.loads((out / "meta.json").read_bytes())
    assert fidelity_windows.validate_reference(meta, manifest) == 128
    index = json.loads((out / "replies/index.json").read_bytes())
    assert index["layers"] == list(range(1, 13)) and set(index["runtimes"]) == {
        "this process", "the panel's layers", "the prefix proof"}
    # A pilot without the recorder cannot be continued: its layers would have no replies.
    modes["layers"] = {"pilot_layers": 3}
    start("layers", "A", "pilot", layer_major.run)
    refused("layers", "A", "pilot", "logical layer 1 is committed without")


def pilot_and_check(snapshot, tmp_path, monkeypatch):
    """A pilot of two layers, and the command line of the check on it. Returns the pilot's folder and ``fails``."""
    from families.glm54 import check_layers, golden
    runner_on_cpu(monkeypatch)
    monkeypatch.setattr(golden.model, "verify_snapshot_pins", lambda _: None)
    monkeypatch.setattr(golden.model, "check_gate_epsilon", lambda _: None)
    monkeypatch.setattr(check_layers, "CUTS", ((64, 96), (192, None)))  # multiples of 32 for the CPU
    (tmp_path / "windows.json").write_text(json.dumps(panel([320, 96])))
    common = ["x", "--snapshot", str(snapshot), "--windows", str(tmp_path / "windows.json"), "--device", "cpu"]
    pilot = tmp_path / "golden"
    monkeypatch.setattr(sys, "argv", [*common, "--out", str(pilot), "--taps", "w0", "w1", "--pilot-layers", "2"])
    golden.main()
    monkeypatch.setattr(sys, "argv", [*common, "--pilot", str(pilot), "--out", str(tmp_path / "layers"), "--texts", "w0", "w1"])

    def fails(which, reason):
        with pytest.raises(SystemExit, match="NOT PASSED"):
            check_layers.main()
        result = json.loads((tmp_path / "layers/layers.json").read_bytes())["layers"]
        assert [row["logical"] for row in result if not row["passed"]] == which, reason
        return result
    return pilot, fails


def test_single_layers(official, snapshot, tmp_path, monkeypatch, one_thread):
    """The check before the long run passes on the tiny model, and not with a changed value or a wrong tile."""
    from families.glm54 import check_layers, golden, replies
    pilot, fails = pilot_and_check(snapshot, tmp_path, monkeypatch)
    check_layers.main()
    rows = json.loads((tmp_path / "layers/layers.json").read_bytes())["layers"]
    assert [row["logical"] for row in rows] == [0, 1, 2, 5, 6, 9] and all(row["passed"] for row in rows)
    assert [sorted(row["mistakes"]) for row in rows[-3:]] == [
        ["blend left out", "every row sees the next one"], ["selection lacks the row before", "window one row too short"],
        ["blend left out", "selection lacks the row before", "window one row too short"]]
    assert all(row["same_bits_as_the_pilot"] for row in rows[:2])
    assert sorted(p.name for p in (tmp_path / "layers").glob("layer0*")) == [f"layer{i:03d}.json" for i in (1, 2, 5, 6, 9)]
    assert [(len(row["compared"]["cuts"]), row["compared"]["recorder"], row["compared"]["pilot"]) for row in rows] == [
        (3, [], ["w0", "w1"]), (3, ["w0", "w1"], ["w0", "w1"]), *[(3, ["w0", "w1"], [])] * 4]
    path = pilot / "taps/w0/layer001.hidden.bin"
    kept = path.read_bytes()
    values = np.frombuffer(kept, "<f4").copy()
    values[-1] = np.nextafter(values[-1], np.inf)
    path.write_bytes(values.tobytes())
    fails([1], "a value of the pilot differs in its last bit")
    path.write_bytes(kept)
    # Tiles that depend on the text's length, and a recorder that changes the result.
    with monkeypatch.context() as patch:
        forward = golden.model.step_forward

        def step(*args):
            return forward(*args[:-2], args[-2] * (1 + 1e-6 * (args[-2].shape[1] == 96)), args[-1])
        patch.setattr(golden.model, "step_forward", step)
        result = fails([0, 1, 2, 5, 6, 9], "a longer text changes earlier rows")
        assert not any(row["same_bits_as_a_longer_text"] for row in result)
    with monkeypatch.context() as patch:
        end = replies.Replies.end
        patch.setattr(replies.Replies, "end", lambda self, e, a, whole: (end(self, e, a, whole), whole.mul_(1 + 1e-6))[0])
        result = fails([1, 2, 5, 6, 9], "the recorder changes the output")
        assert not any(row["same_bits_beside_the_recorder"] for row in result[1:])
    with monkeypatch.context() as patch:
        tiles = golden.model.causal_tiles
        patch.setattr(golden.model, "causal_tiles", lambda official: tiles(
            lambda *args, **options: (official(*args, **options)[0] * 1.01, None)))
        result = fails([0, 1, 2, 5, 6, 9], "tiles that compute something else")
        assert all(row["same_bits_as_a_longer_text"] and row["tiled"]["w0"][0] > 1e-4 for row in result)
    # A wrong selection in a single row is not taken for rounding.
    with monkeypatch.context() as patch:
        indexer = golden.model.tiled_indexer

        def one_other(official):
            forward = indexer(official)

            def changed(*args, **options):
                ids = forward(*args, **options).clone()
                missing = [i for i in range(ids.shape[1]) if i not in ids[0, -1]]
                if missing:  # only past the top-k limit
                    ids[0, -1, 0] = missing[0]
                return ids
            return changed
        patch.setattr(golden.model, "tiled_indexer", one_other)
        patch.setattr(check_layers, "CUTS", ())  # so that in layer 5 nothing else can fail
        result = fails([0, 1, 5], "one selected position that no close call explains")
        assert [e["ours_follows"] for e in result[1]["tipped"]["w0"]] == [False] and result[1]["tipped"]["w1"] == []
    with monkeypatch.context() as patch:
        patch.setattr(check_layers, "gate_left_out", lambda _: ("nothing", golden.model, "damp_blend", golden.model.damp_blend))
        fails([5, 9], "a planted mistake that does not show")
    # Nothing compared is not a pass: other texts than expected, none, an incomplete one, a cut no text reaches.
    command = list(sys.argv)
    for names in (["w0"], ["w0", "w1", "w2"], ["w7"]):
        monkeypatch.setattr(sys, "argv", [*command[:command.index("--texts") + 1], *names])
        with pytest.raises(ValueError, match="texts expected"):
            check_layers.main()
    monkeypatch.setattr(sys, "argv", command)
    with monkeypatch.context() as patch:
        patch.setattr(check_layers, "CUTS", ((64, 96), (320, None)))
        with pytest.raises(ValueError, match="no text is long enough"):
            check_layers.main()
    with monkeypatch.context() as patch:
        patch.setattr(check_layers, "expected_texts", lambda *_: {})
        fails([0, 1, 2, 5, 6, 9], "no text at all")
    path.write_bytes(kept[:-4])
    with pytest.raises(ValueError, match="does not have the text's 320 rows"):
        check_layers.main()
    path.write_bytes(kept)
    (pilot / "taps/w1").rename(pilot / "taps/w3")
    with pytest.raises(ValueError, match="texts expected"):
        check_layers.main()


def test_tipped_choices():
    """A close call between two candidates is allowed; any other change of the choice is not."""
    torch = pytest.importorskip("torch")
    from families.glm54 import check_layers

    def made(scores, slots=2):
        scores = torch.tensor(scores)
        chosen = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, scores.topk(slots, dim=-1).indices, True)
        return SimpleNamespace(made={"experts": (scores, chosen, slots)})
    base = [[0.9, 0.5, 0.500001, 0.1], [0.9, 0.5, 0.500001, 0.1], [0.4, 0.3, 0.2, 0.1]]
    near = [[0.9, 0.500002, 0.500001, 0.1], base[1], base[2]]
    rows, (entry,) = check_layers.tipped(made(base), made(near))
    assert rows.tolist() == [True, False, False] and (entry["row"], entry["pairs"]) == (0, 1)
    assert entry["lost"][0][0] == 2 and entry["gained"][0][0] == 1
    assert entry["score_difference"] == pytest.approx(2e-6, rel=.05) and check_layers.allowed(entry)
    # The scores moved by more than rounding does.
    _, (entry,) = check_layers.tipped(made(base), made([[0.9, 0.5001, 0.500001, 0.1], *base[1:]]))
    assert entry["ours_follows"] and entry["theirs_follows"] and not check_layers.allowed(entry)
    # Almost the same scores, yet another choice: an error, not a close call.
    wrong = made(base)
    wrong.made["experts"][1][2] = torch.tensor([True, False, False, True])
    _, (entry,) = check_layers.tipped(made(base), wrong)
    assert entry["row"] == 2 and not entry["theirs_follows"] and not check_layers.allowed(entry)
    # Also if a true close call hides it: another candidate far from the cutoff is exchanged too.
    wrong = made(near)
    wrong.made["experts"][1][0] = torch.tensor([False, True, False, True])
    _, (entry,) = check_layers.tipped(made(base), wrong)
    assert entry["pairs"] == 2 and not entry["theirs_follows"] and not check_layers.allowed(entry)
    # Only the indexer's scores are judged relative to their size.
    moved = {"pairs": 1, "score_difference": 1e-3, "largest_score": 500.0, "open_tie": False, "ours_follows": True, "theirs_follows": True, "lost_as_gained": True}
    assert check_layers.allowed({**moved, "what": "selection"}) and not check_layers.allowed({**moved, "what": "experts"})
    assert not check_layers.allowed({**moved, "what": "selection", "pairs": 3})


def test_ties_are_no_close_calls():
    """Equal scores: gap and difference are 0, yet the choice is not open. Found in review #4467."""
    torch = pytest.importorskip("torch")
    from families.glm54 import check_layers

    def one(scores, chosen):
        return torch.tensor([scores]), torch.tensor([[i in chosen for i in range(len(scores))]]), 2

    def entry(what, mine, theirs):
        _, (found,) = check_layers.tipped(SimpleNamespace(made={what: one(*mine)}), SimpleNamespace(made={what: one(*theirs)}))
        return found
    tie, close = [0.9, 0.5, 0.5], [0.9, 0.5, 0.500001]
    for what in ("experts", "selection"):
        # Tied in both versions: open only for the router's own topk, and never for ours. Whether another
        # score moved, here that of the candidate both keep, or both moved together, changes nothing (review #4474).
        for others in (tie, [0.900001, 0.5, 0.5], [0.9, 0.500001, 0.500001]):
            found = entry(what, (tie, (0, 1)), (others, (0, 2)))
            assert found["open_tie"] and found["score_difference"] == 0 and found["ours_follows"]
            assert check_layers.allowed(found) is (what == "experts")
            found = entry(what, (tie, (0, 2)), (others, (0, 1)))
            assert found["open_tie"] and not found["ours_follows"] and not check_layers.allowed(found)
        # A tie only in ours: the stable order decides, and then it is a close call like any other.
        found = entry(what, (tie, (0, 1)), (close, (0, 2)))
        assert not found["open_tie"] and found["score_difference"] > 0 and check_layers.allowed(found)
        found = entry(what, ([0.9, 0.5, 0.5, 0.5], (0, 3)), ([0.9, 0.500001, 0.5, 0.5], (0, 1)))
        assert not found["open_tie"] and not found["ours_follows"] and not check_layers.allowed(found)
        # Two exchanged, of which only one moved: the other pair is still tied.
        found = entry(what, ([0.5, 0.5, 0.5, 0.5], (0, 1)), ([0.5, 0.5, 0.5, 0.500001], (2, 3)))
        assert found["pairs"] == 2 and found["open_tie"] and check_layers.allowed(found) is (what == "experts")
        # Not the best two of its own scores, however close; and one more lost than gained.
        found = entry(what, (close, (0, 1)), (tie, (0, 2)))
        assert not found["ours_follows"] and not check_layers.allowed(found)
        found = entry(what, (close, (0, 1, 2)), (tie, (0, 1)))
        assert not found["lost_as_gained"] and not found["ours_follows"] and not check_layers.allowed(found)
    # A tie only in theirs: open for the router's own topk, not for the selection, which runs in the stable order.
    for what, open_order in (("experts", True), ("selection", False)):
        found = entry(what, ([0.9, 0.500001, 0.5], (0, 1)), (tie, (0, 2)))
        assert not found["open_tie"] and found["theirs_follows"] is open_order and check_layers.allowed(found) is open_order


def test_a_tie_in_a_real_layer(official, snapshot, tmp_path, monkeypatch, one_thread):
    """All indexer scores equal: passes in the stable order, and not if our tiles take the next equal position."""
    import shape_invariant
    import torch
    from families.glm54 import check_layers, golden
    load = golden.Family.load_layer

    def without_scores(self, index):
        module = load(self, index)
        if module[0].self_attn.indexer is not None:
            for value in module[0].self_attn.indexer.weights_proj.parameters():
                value.data = torch.zeros_like(value)
        return module
    monkeypatch.setattr(golden.Family, "load_layer", without_scores)
    fails = pilot_and_check(snapshot, tmp_path, monkeypatch)[1]
    check_layers.main()
    monkeypatch.setattr(check_layers, "CUTS", ())
    indexer = golden.model.tiled_indexer

    def next_equal(official):
        def changed(*args, **options):
            ids = indexer(official)(*args, **options).clone()
            if ids.shape[1] > ids.shape[2]:
                assert ids[0, -1].tolist() == list(range(ids.shape[2]))
                ids[0, -1, -1] += 1
            return ids
        return changed
    monkeypatch.setattr(golden.model, "tiled_indexer", next_equal)
    result = fails([0, 1, 5], "another one of two equal positions")
    for row in (result[0], result[1], result[3]):
        (found,) = row["tipped"]["w0"]
        assert found["open_tie"] and found["score_difference"] == 0 and not found["ours_follows"]
        assert row["stable_selection"] is False
    # Both take the last of the equal positions: no row differs, and still ours is not the stable choice.
    monkeypatch.setattr(golden.model, "tiled_indexer", indexer)
    stable = shape_invariant.fixed_index_topk

    def last_equal(scores, slots):
        width = max(scores.shape[-1], slots)
        padded = torch.nn.functional.pad(scores, (0, width - scores.shape[-1]), value=-torch.inf)
        found = stable(padded.flip(-1), slots)
        return found._replace(indices=(width - 1 - found.indices).sort(dim=-1).values)
    monkeypatch.setattr(shape_invariant, "fixed_index_topk", last_equal)
    result = fails([0, 1, 5], "both versions break ties in the same wrong order")
    assert all(row["tipped"]["w0"] == [] and row["stable_selection"] is False for row in (result[0], result[1], result[3]))


def test_why_a_proof_failed(official, snapshot, tmp_path, monkeypatch, one_thread, capsys):
    """route_check: a planted near-tie is proven as one, and a clear gap, a wrong layer or other inputs are not."""
    import torch
    from families.glm54 import golden, route_check
    monkeypatch.setattr(golden.model, "check_gate_epsilon", lambda _: None)
    family = golden.Family(snapshot, "cpu")
    family.configure()
    tokens, layer, plain, load = random_tokens(96, 7), 7, route_check.run, golden.Family.load_layer
    assert family.steps[layer].cycle == 1
    noise = torch.from_numpy(np.random.default_rng(3).standard_normal((1, 96, 48)).astype("f4"))
    plan, seen = {"noise": 3e-6}, {}

    def run(family, module, index, hidden, carry, arm, chosen=None):
        bias = getattr(getattr(module[0].mlp, "gate", None), "e_score_correction_bias", None)
        lift = plan.get("other_router", 0) if arm == "official" and index == layer else 0
        if lift:
            bias[plan["expert"]] += lift
        output, carry, choices, ids = plain(family, module, index, hidden, carry, arm, chosen)
        if lift:
            bias[plan["expert"]] -= lift
        if index == layer:
            seen.setdefault(arm, choices.made["experts"])
        if arm != "ours" and index == layer - 1:
            output = output * (1 + plan["noise"] * noise)
        if arm != "ours" and index == layer + 1:
            output = output * (1 + plan.get("wrong_layer", 0) * noise)
        if arm != "ours" and index == 3 and plan.get("other_state"):
            carry = {**carry, "kv3": carry["kv3"] * (1 + plan["other_state"])}
        return output, carry, choices, ids

    def load_layer(self, index):
        module = load(self, index)
        if index == layer and "bias" in plan:
            module[0].mlp.gate.e_score_correction_bias[plan["expert"]] += plan["bias"]
        return module
    monkeypatch.setattr(route_check, "run", run)
    monkeypatch.setattr(golden.Family, "load_layer", load_layer)

    def result(**changes):
        plan.update(changes)
        with torch.inference_mode():
            *layers, last = route_check.check(golden.Family(snapshot, "cpu"), tokens)
        for name in changes:
            if name not in ("expert", "bias"):
                plan.pop(name)
        plan.setdefault("noise", 3e-6)
        return [row["layer"] for row in layers], last["result"]
    # Move one expert so that the noise decides between it and the last chosen one, in one token.
    layers, last = result()
    assert last["first"] is None and not last["verdict"]["proven"]
    (ours, chosen, _), (theirs, _, _) = seen["ours"], seen["official"]
    low = ours.masked_fill(~chosen, torch.inf).argmin(-1, keepdim=True)
    high = ours.masked_fill(chosen, -torch.inf).argmax(-1, keepdim=True)
    gaps = [(s.gather(1, low) - s.gather(1, high)).double()[:, 0] for s in (ours, theirs)]
    row = int((gaps[0] - gaps[1]).abs().argmax())
    assert (gaps[0] - gaps[1])[row].abs() > 1e-6
    plan["expert"], plan["bias"] = int(high[row]), float(gaps[0][row] + gaps[1][row]) / 2
    layers, last = result()
    first = last["first"]
    assert last["verdict"] == {"proven": True, "rules": dict.fromkeys(last["verdict"]["rules"], True)}, last["verdict"]
    assert (first["layer"], first["cycle"], [e["row"] for e in first["entries"]]) == (layer, 1, [row])
    (entry,) = first["entries"]
    (pair,) = entry["each_pair"]
    assert 0 < pair["gap"] <= pair["moved_by_input"] < 1e-4 and entry["input_error"] < 1e-5
    assert entry["first_pass"]["layer"] == 3 and first["state_read"].keys() == {f"topk{family.steps[layer].selector}", "kv3"}
    assert layers[layer]["official"]["experts"]["tokens"] == layers[layer]["forced"]["experts"]["tokens"] == 1
    assert layers[layer]["forced_wishes"]["all"] == 1 and layers[layer]["forced_wishes"]["no_close_call"] == 0
    # The experts are really forced: the free version is off by a whole expert in that token, the forced one is not.
    assert layers[layer]["official"]["worst_at"] == row and layers[layer]["official"]["worst_token"] > 1e-3
    assert layers[layer]["forced"]["worst_token"] < 1e-4
    forced = last["compared_with_ours"]
    assert forced["forced"]["kl"] < 1e-8 < forced["official"]["kl"]

    def broken(rule, **changes):
        found = result(**changes)[1]["verdict"]
        assert not found["proven"] and [k for k, v in found["rules"].items() if not v] == rule, found
    broken(["forced agrees to the logits"], wrong_layer=.05)
    broken(["same state read"], other_state=2e-5)
    broken(["inputs agree", "gap within what the input moved"], noise=3e-5)  # which also moves the scores too far
    tie = plan.pop("bias")
    # The official router alone prefers another expert: a clear gap, with inputs that agree.
    broken(["gap within what the input moved"], other_router=.2)
    plan["bias"] = tie
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", True)
    with pytest.raises(ValueError, match="does not compute in F32"):
        result()


def test_a_tie_in_the_prefix_proof(official, snapshot, tmp_path, monkeypatch, one_thread):
    """A router tie that rounding tips fails the free check; with our experts it passes, and no fault passes with it."""
    import torch
    import layer_major
    from families.glm54 import forced_routes, golden, replies
    runner_on_cpu(monkeypatch)
    monkeypatch.setattr(fidelity_windows, "collect_runtime_platform", lambda: {})
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    windows = tmp_path / "windows.json"
    windows.write_text(json.dumps(panel([700])))
    layer, plan, seen, folders = 7, {}, {}, []
    noise = torch.from_numpy(np.random.default_rng(3).standard_normal((1, 512, 48)).astype("f4"))
    step_forward, load = golden.model.step_forward, golden.Family.load_layer
    tiled = [False]

    @contextmanager
    def geometry(self, inner=golden.Family.geometry):
        with inner(self):
            tiled[0] = True
            try:
                yield
            finally:
                tiled[0] = False

    def step(reference, config, at, module, rotary, hidden, carry):
        gate = getattr(module[0].mlp, "gate", None)
        index = at.physical + 4 * bool(at.cycle or at.physical >= 6)
        lift = plan.get("other_router", 0) if index == layer and not tiled[0] else 0
        if lift:
            gate.e_score_correction_bias[plan["expert"]] += lift
        output, written = step_forward(reference, config, at, module, rotary, hidden, carry)
        if lift:
            gate.e_score_correction_bias[plan["expert"]] -= lift
        if not tiled[0]:
            strength = {layer - 1: plan.get("noise", 0), layer + 1: plan.get("wrong_layer", 0)}.get(index, 0)
            output = output * (1 + strength * noise)
            if index == 11 and plan.get("other_token"):  # the last layer that selects
                name = f"topk{at.selector}"
                ids = written[name].clone()
                missing = next(i for i in range(512) if i not in ids[0, -1])
                ids[0, -1, 0] = missing
                written = {**written, name: ids}
        return output, written

    def load_layer(self, index):
        module = load(self, index)
        if index == layer and "bias" in plan:
            module[0].mlp.gate.e_score_correction_bias[plan["expert"]] += plan["bias"]
            module[0].mlp.experts.down_proj[plan["expert"]] *= 20  # so that the choice matters in the logits
        return module

    class Spy(forced_routes.ForcedRoutes):
        def adapted_short(self, module, index, found, output):
            if index == layer:
                seen["ours"], seen["wishes"] = found["choices"].made["experts"], self.wishes.made["experts"]
            super().adapted_short(module, index, found, output)
    monkeypatch.setattr(golden.Family, "geometry", geometry)
    monkeypatch.setattr(golden.Family, "load_layer", load_layer)
    monkeypatch.setattr(golden.model, "step_forward", step)
    monkeypatch.setattr(forced_routes, "ForcedRoutes", Spy)

    def proof(run=None, **changes):
        plan.update(changes)
        folders.append(tmp_path / f"run{len(folders)}")
        error = None
        try:
            (run or replies.recording(layer_major.run))(
                SimpleNamespace(snapshot=snapshot, windows=windows, out=folders[-1], prefix_only=True), golden.Family(snapshot, "cpu"))
        except ValueError as caught:
            error = str(caught)
        for name in changes:
            plan.pop(name)
        (path,) = folders[-1].glob("prefix-gate-*/official-forward.json")
        assert (folders[-1] / "qualified-gate.json").exists() is (error is None)
        assert layer_major.official_check is check
        return json.loads(path.read_bytes()), error, path.parent
    check = layer_major.official_check
    # Without a tie nothing changes: the runner alone writes the same file.
    plain, error, folder = proof(layer_major.run)
    assert error is None and plain["passed"] and "free_run" not in plain
    assert proof()[:2] == (plain, None)
    plain, error, _ = proof(wrong_layer=.05)
    assert not plain["passed"] and "forced_routes" not in plain and "official-geometry numerical check failed" in error
    # Put one token's last two candidates so close that the noise decides between them.
    plan["noise"] = 3e-6
    assert proof()[1] is None
    (ours, chosen, _), (theirs, _, _) = seen["ours"], seen["wishes"]
    low = ours.masked_fill(~chosen, torch.inf).argmin(-1, keepdim=True)
    high = ours.masked_fill(chosen, -torch.inf).argmax(-1, keepdim=True)
    gaps = [(s.gather(1, low) - s.gather(1, high)).double()[:, 0] for s in (ours, theirs)]
    row = int((gaps[0] - gaps[1]).abs().argmax())
    plan["expert"], plan["bias"] = int(high[row]), float(gaps[0][row] + gaps[1][row]) / 2
    free, error, _ = proof(layer_major.run)
    assert not free["passed"] and "official-geometry numerical check failed" in error  # what #35402 ran into
    found, error, folder = proof()
    assert error is None and found["passed"] and found["kl"] < 1e-8 and found["limits"] == free["limits"]
    routes = {item["layer"]: item["natural_routing"] for item in found["layers"]}
    assert len(routes) == 13 and [i for i, r in routes.items() if r["selection_flip_tokens"]] == [layer]
    (flip,) = routes[layer]["flips"]
    (pair,) = flip["each_pair"]
    assert flip["row"] == row and flip["proven"] and 0 < pair["gap"] <= pair["moved_by_input"] < 1e-5
    assert found["forced_routes"]["exchanged"] == 1 and found["forced_routes"]["published_scoring"] == "unforced fixed-M128"
    (listed,) = found["forced_routes"]["exchanges"]
    assert listed == {"layer": layer, "token": row, "what": "experts", "proven": True, **pair}
    assert (pair["ours"], pair["official"]) == (flip["lost"][0][0], flip["gained"][0][0])
    # Proven or not, only so many.
    with monkeypatch.context() as patch:
        patch.setattr(forced_routes, "EXCHANGED", 0)
        many, error, _ = proof()
        assert error == "1 exchanged comparisons in the short text, more than 0" and not many["passed"]
        assert many["forced_routes"]["exchanges"] == [listed]
    # The free run stands beside it, with its numbers, its verdict and its changed choices.
    kept = found["free_run"]
    assert not kept["passed"] and all(kept[k] == free[k] for k in ("kl", "top1", "relative_logit_l2"))
    assert kept["layers"][layer]["choices"]["experts"]["tokens"] == 1
    assert json.loads((folder / "official-forward-free.json").read_bytes()) == kept
    # A fault beside the tie, or a choice no rounding explains.
    found, error, _ = proof(wrong_layer=.05)
    assert "official-geometry numerical check failed" in error and not found["passed"]
    bias = plan.pop("bias")
    for change in ({"other_router": .2}, {"other_token": True}):
        found, error, _ = proof(**change)
        assert "not a proven tie" in error or "numerical check failed" in error, change
        assert not found["passed"], change
        flips = [f for item in found["layers"] for f in item.get("natural_routing", {"flips": []})["flips"]]
        assert flips and not any(f["proven"] for f in flips), change
        assert {f["what"] for f in flips} == {"experts" if "other_router" in change else "selection"}
    plan["bias"] = bias
    plan["noise"] = 3e-5
    found, error, _ = proof()
    assert error is not None and not found["passed"]


def test_what_counts_as_a_tie():
    """Every condition of the rule is needed, for every pair by itself."""
    import torch
    from families.glm54 import forced_routes
    state = {"kv32": {"agrees": True}, "topk30": {"agrees": True}}
    codes = [(code, data) for code in ("ours", "official") for data in ("ours", "official")]

    def judge(gaps, *, state=state, inputs=5e-7, error=2e-6, base=0.25, **changes):
        """``gaps``: per pair (lost k, gained k + 4) the gap in our code, ours with the other input, and the official ones."""
        choices = {}
        for at, key in enumerate(codes):
            scores = torch.zeros(1, 8, dtype=torch.float64)
            for k, gap in enumerate(gaps):
                scores[0, k], scores[0, k + 4] = base + gap[at], base
            choices[key] = SimpleNamespace(made={changes.get("what", "experts"): (scores, None, None)})
        mine, theirs = (choices[key, key].made[changes.get("what", "experts")][0][0] for key in ("ours", "official"))
        entry = {"row": 0, "what": "experts", "pairs": len(gaps), "ours_follows": True, "theirs_follows": True,
                 "lost_as_gained": True, "largest_score": 7.5,
                 "score_difference": max(abs(gap[0] - gap[3]) for gap in gaps),
                 "lost": [[k, mine[k].item(), theirs[k].item()] for k in range(len(gaps))],
                 "gained": [[k + 4, mine[k + 4].item(), theirs[k + 4].item()] for k in range(len(gaps))], **changes}
        return forced_routes.proven(forced_routes.gaps_apart(entry, choices, torch.tensor([error])), inputs, state)
    step = 4.76837158203125e-07
    # Token 452 in logical layer 60 (#35421): the input moved it by one F32 step; then the same by the other code.
    assert judge([(0.0, -step, 0.0, -step)]) and judge([(0.0, 0.0, -step, -step)])
    assert judge([(step, 0.0, 0.0, -step)])  # one step from each
    good = [(0.0, -step, 0.0, -step)]
    for change in ({"what": "selection"}, {"pairs": 3}, {"ours_follows": False}, {"theirs_follows": False},
                   {"lost_as_gained": False}, {"score_difference": 2e-5}, {"error": 2e-5}, {"inputs": 2e-5},
                   {"state": {**state, "kv32": {"agrees": False}}}):
        assert not judge(good, **change), change
    # Review #4582: large movements that cancel out between the two versions.
    assert not judge([(5e-7, .1, -.1, -5e-7)]) and not judge([(5e-7, -.1, -.1, -5e-7)])
    assert not judge([(0.0, 2e-5, 2e-5, -step)]) and not judge([(0.0, math.nan, 0.0, -step)])
    # A gap wider than what either moved it.
    assert not judge([(8e-7, 1e-7, 1e-7, -6e-7)])
    # Two exchanges in one token: one that moved a lot does not explain the other, which has a gap of its own.
    assert judge([good[0], good[0]])
    alone = (3e-6, 5e-7, 5e-7, -2e-6)
    assert not judge([(0.0, -5e-6, 0.0, -5e-6), alone]) and not judge([alone]) and judge([(0.0, -5e-6, 0.0, -5e-6)])


def test_two_experts_swapped_in_one_token(tmp_path, capsys):
    """They count as four comparisons in the file, the limit and the output, and as two swapped choices."""
    from families.glm54 import forced_routes, route_check
    pairs = [{"ours": a, "official": b, "gap": 5e-7, "moved_by_input": 5e-7, "moved_by_code": 0.0} for a in (1, 2) for b in (3, 4)]

    def judge(tokens):
        def check(out, _logits, layers, _comparison):
            result = {"passed": True, "layers": layers}
            (out / "official-forward.json").write_text(json.dumps(result))
            return result
        routes = forced_routes.ForcedRoutes(None)
        flips = [{"row": row, "what": "experts", "proven": True, "pairs": 2, "each_pair": pairs} for row in range(tokens)]
        routes.layers, routes.free = [{"layer": 60, "natural_routing": {"passed": True, "flips": flips}}], [{"choices": {}}]
        routes.exchanged, routes.check = len(flips), check
        return routes.judge(tmp_path, {}, [{"layer": 60}])["forced_routes"]
    found = judge(2)
    assert (found["exchanged"], found["swapped_choices"], len(found["exchanges"])) == (8, 4, 8)
    assert "comparisons" in found["exchanged_unit"]
    assert "4 swapped choices, 8 comparisons, all proven ties: True" in capsys.readouterr().out
    with pytest.raises(ValueError, match="12 exchanged comparisons in the short text, more than 10"):
        judge(3)
    # The diagnosis refuses movements that only cancel out, as the proof does.
    fine = {"input_all_rows": 5e-7, "state_read": {}, "entries": [{
        "input_error": 1e-6, "ours_follows": True, "theirs_follows": True, "lost_as_gained": True, "each_pair": pairs[:1]}]}
    passed = {"top1": 1.0, "kl": 0.0, "relative_logit_l2": 0.0}
    assert route_check.verdict(fine, [], passed)["proven"]
    fine["entries"][0]["each_pair"] = [{**pairs[0], "moved_by_input": .1, "moved_by_code": .1}]
    assert not route_check.verdict(fine, [], passed)["proven"]


def test_route_check_repeats_the_proof(official, snapshot, tmp_path, monkeypatch, one_thread, capsys):
    """From a proof's own files it reaches the proof's bits in both versions, over the top-k limit too."""
    from families.glm54 import golden, route_check
    runner_on_cpu(monkeypatch)
    monkeypatch.setattr(golden.model, "verify_snapshot_pins", lambda _: None)
    monkeypatch.setattr(golden.model, "check_gate_epsilon", lambda _: None)
    (tmp_path / "windows.json").write_text(json.dumps(panel([700])))
    common = ["x", "--snapshot", str(snapshot), "--device", "cpu"]
    monkeypatch.setattr(sys, "argv", [*common, "--windows", str(tmp_path / "windows.json"), "--out", str(tmp_path / "full"),
                                      "--prefix-only"])
    golden.main()
    (proof,) = (p.parent for p in (tmp_path / "full").glob("prefix-gate-*/input.json"))
    monkeypatch.setattr(sys, "argv", [*common, "--proof", str(proof), "--out", str(tmp_path / "check")])
    route_check.main()
    found = json.loads((tmp_path / "check/result.json").read_bytes())
    assert found["same_bits_as_the_failed_proof"] == {"ours": True, "official": True} and found["tokens"] == 512
    stored = json.loads((proof / "official-forward.json").read_bytes())
    assert found["compared_with_ours"]["official"]["kl"] == pytest.approx(stored["kl"], rel=1e-3, abs=1e-15)
    layers = json.loads((tmp_path / "check/layers.json").read_bytes())["layers"]
    assert len(layers) == 13 and all("selection" in row["official"] for row in layers if family_selects(row))
    assert "NOT PROVEN" in capsys.readouterr().out


def family_selects(row):
    return not row["cycle"] and TEXT["indexer_types"][row["physical"]] == "full"


def check_taps(family, whole, root, manifest):
    """Every kept value of two texts, one past the top-k limit, against the official whole-model forward."""
    import torch
    family.finish_taps(root, manifest)
    index = json.loads((root / "index.json").read_bytes())
    assert sorted(p.name for p in root.iterdir()) == ["index.json", "w1", "w2"]

    def read(wid, layer, name):
        entry = index["files"][f"{wid}/layer{layer:03d}.{name}.bin"]
        return torch.from_numpy(np.fromfile(root / wid / f"layer{layer:03d}.{name}.bin", entry["dtype"]).reshape(entry["shape"]))
    for window in manifest["windows"][1:]:
        wid, length = window["id"], len(window["tokens"])
        assert np.fromfile(root / wid / "tokens.bin", "<u4").tolist() == window["tokens"]
        picked, handles = [], []
        for layer in whole.model.language_model.layers:
            if layer.self_attn.indexer is not None:
                handles.append(layer.self_attn.indexer.register_forward_hook(lambda _m, _a, out: picked.append(out[0])))
        blended, raw, _ = run_whole(whole, window["tokens"])
        for handle in handles:
            handle.remove()
        for layer in range(13):
            assert error(read(wid, layer, "hidden"), blended[layer][0]) < 2e-5
        for layer in (5, 9):
            assert error(read(wid, layer, "unblended"), raw[layer][0]) < 2e-5
            assert error(read(wid, layer, "unblended"), blended[layer][0]) > 1e-3
        layers = [i for i, step in enumerate(family.steps) if step.selects]
        assert layers == [0, 1, 3, 5, 11] and len(picked) == len(layers)
        for layer, official_ids in zip(layers, picked):
            own, theirs = (torch.zeros(length, length, dtype=torch.bool).scatter_(1, ids.long(), True).tril()
                           for ids in (read(wid, layer, "selection"), official_ids))
            assert torch.equal(own, theirs)
    (root / "w1" / "layer005.unblended.bin").write_bytes(b"")
    with pytest.raises(ValueError, match="incomplete tap"):
        family.finish_taps(root, manifest)


def test_runner_end_to_end_with_an_interruption_in_the_second_pass(family, whole, snapshot, tmp_path, monkeypatch):
    """Pilot, prefix gate, official arm, panel, a crash at logical layer 8 and a resume give the official logits."""
    import torch
    import layer_major
    monkeypatch.setattr(layer_major, "verify_snapshot", lambda manifest, path: {"snapshot_revision": Path(path).name})
    monkeypatch.setattr(layer_major, "HEADROOM", 0)
    monkeypatch.setattr(fidelity_windows, "collect_runtime_platform", lambda: {})
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    manifest = panel([680, 90, 300])
    windows = tmp_path / "windows.json"
    windows.write_text(json.dumps(manifest))
    args = SimpleNamespace(snapshot=snapshot, windows=windows, out=tmp_path / "golden", exits=[5, 9])
    family.taps = ["w1", "w2"]
    forward, seen = family.forward, []

    def count(module, index, hidden, carry):
        seen.append(index)
        return forward(module, index, hidden, carry)
    family.forward = count
    pilot = layer_major.run(SimpleNamespace(**vars(args), pilot_layers=6), family)
    assert [row["layer"] for row in pilot] == list(range(6)) == sorted(set(seen))
    seen.clear()

    def crash(module, index, hidden, carry):
        full_panel = (args.out / "qualified-gate.json").exists()
        seen.append((full_panel, index))
        if full_panel and index == 8 and hidden.shape[1] == 90:
            raise KeyboardInterrupt
        return forward(module, index, hidden, carry)
    family.forward = crash
    with pytest.raises(KeyboardInterrupt):
        layer_major.run(args, family)
    # The panel took over the pilot's layers; only the prefix gate computed them for its own texts.
    assert {index for full_panel, index in seen if full_panel} == {6, 7, 8}
    state = json.loads((tmp_path / "golden-layer-state/latest.json").read_bytes())
    assert state["layer"] == 7 and set(state["windows"]["w0"]) == {
        "hidden", "anchor1", "kv4", "kv5", "topk3", "topk5"}
    seen.clear()

    def resumed(module, index, hidden, carry):
        seen.append(index)
        return forward(module, index, hidden, carry)
    family.forward = resumed
    layer_major.run(args, family)
    assert sorted(set(seen)) == [8, 9, 10, 11, 12]  # nothing before the interrupted layer runs again
    check_taps(family, whole, args.out / "taps", manifest)
    family.taps = ["w1"]
    with pytest.raises(ValueError, match="resume source"):
        layer_major.run(args, family)
    meta = json.loads((args.out / "meta.json").read_bytes())
    assert meta["prefix_qualification"]["passed"] and meta["official_forward"]["passed"]
    for window, entry in zip(manifest["windows"], meta["windows"], strict=True):
        blended, _, logits = run_whole(whole, window["tokens"])
        got = np.fromfile(args.out / entry["path"] / "logits.bin", dtype="<f4").reshape(40, 128)
        want = logits[window["score_from"] - 1:-1]
        assert error(torch.from_numpy(got), want) < 2e-5
        for layer in args.exits:
            exit_rows = np.fromfile(args.out / "exits" / window["id"] / f"layer{layer:02d}.bin", dtype="<i2")
            exit_rows = torch.from_numpy(exit_rows).view(torch.bfloat16).reshape(-1, 48).float()
            assert error(exit_rows, blended[layer][0]) < 2 ** -7


def test_headers_and_checkpoint_inventory(family, official, snapshot, tmp_path):
    assert glm.check_all(family.checkpoint, official, family.config) > 0
    index = copy.deepcopy(family.checkpoint.index)
    family.checkpoint.index["model.language_model.layers.3.self_attn.extra.weight"] = next(iter(index.values()))
    with pytest.raises(ValueError, match="inventory"):
        glm.check_all(family.checkpoint, official, family.config)
    with pytest.raises(ValueError, match="revision"):
        glm.verify_snapshot_pins(snapshot)


def test_tower_headers(family, monkeypatch):
    import glm54_media
    monkeypatch.setattr(glm54_media, "snapshot_identity", lambda _: {})
    monkeypatch.setattr(glm54_media, "image_processor_config", lambda _: {})
    assert glm54_media.check_headers(family.checkpoint) > 0
    name = next(n for n in family.checkpoint.index if n.startswith("model.visual."))
    entry = dict(family.checkpoint.descriptor(name))
    read = family.checkpoint.descriptor
    family.checkpoint.descriptor = lambda n: {**entry, "dtype": "F16"} if n == name else read(n)
    with pytest.raises(ValueError, match="dtype"):
        glm54_media.check_headers(family.checkpoint)
    family.checkpoint.descriptor = read
    shard = family.checkpoint.index.pop(name)
    with pytest.raises(ValueError, match="tower inventory"):
        glm54_media.check_headers(family.checkpoint)
    family.checkpoint.index[name] = shard


def test_release_headers_match_the_adapter(official):
    """The real checkpoint's names, shapes and dtypes, from the header dump beside the plan."""
    plan = Path("/plan/hf-GLM-5.4-BF16")
    if not plan.is_dir():
        pytest.skip("GLM-5.4 header dump not mounted")
    from families.glm54.golden import Family
    assert hashlib.sha256((plan / "config.json").read_bytes()).hexdigest() == glm.SNAPSHOT_PINS["config.json"]
    family = Family(plan, "cpu")
    headers = {name: entry for shard in json.loads((plan / "headers.json").read_bytes()).values()
               for name, entry in shard.items()}
    family.checkpoint.descriptor = headers.__getitem__
    assert glm.check_all(family.checkpoint, official, family.config) == 3 + 4 + 3 * 12 + 75 * (11 + 3 * 256 + 3) + 21 * 5
    assert family.layers == 106


def test_gate_epsilon():
    pytest.importorskip("torch")
    glm.check_gate_epsilon("cpu")


def test_mini_model(official, tmp_path, monkeypatch):
    """The engine comparison's builder at the tiny widths: right against the whole official model, mistakes visible."""
    import torch
    import layer_major
    from safetensors.torch import load_file, save_file
    from families.glm54 import mini
    monkeypatch.setattr(layer_major, "DEVICE", "cpu")
    text = {**TEXT, "num_nextn_predict_layers": 0, "hidden_size": 64}  # the wire has blocks of 32
    family = mini.build(tmp_path / "mini", text, random_tokens(300, 4))
    result = load_file(tmp_path / "mini/reference.safetensors")
    initialize = official.GlmLoopPreTrainedModel._init_weights
    monkeypatch.setattr(official.GlmLoopPreTrainedModel, "_init_weights",  # it wants the real experts' weights
                        lambda self, module: hasattr(module, "fp8") or initialize(self, module))
    with mini.stand_in(official):
        whole = official.GlmLoopForConditionalGeneration.from_pretrained(
            tmp_path / "mini/checkpoint", dtype=torch.float32, attn_implementation="eager",
            experts_implementation="eager").eval()
    for index, layer in enumerate(whole.model.language_model.layers):
        if hasattr(layer.mlp, "experts"):
            layer.mlp.experts.physical = index  # nine modules, four of them run twice
    blended, raw, logits = run_whole(whole, result["tokens"].tolist())
    for index in range(13):
        assert error(result[f"hidden.{index + 1:02d}"], blended[index][0]) < 2e-5
    assert error(result["raw.06"], raw[5][0]) < 2e-5 and error(result["raw.10"], raw[9][0]) < 2e-5
    assert error(result["logits"], logits[-64:]) < 2e-5
    assert result["topk.03"][5].tolist() == [0, 1, 2, 3, 4, 5] + [-1] * 122 and (result["topk.03"][200] >= 0).all()
    assert (result["routes.01"].diff(dim=-1) > 0).all() and "routes.00" not in result
    accumulated, single = (json.loads((tmp_path / f"mini/{n}.json").read_bytes()) for n in ("mistakes", "mistakes_single"))
    assert max(v[0] for v in accumulated["untiled F32"].values()) < 2e-5
    for normal in ("bf16", "experts' input in FP8"):
        assert 1e-4 < single[normal]["hidden.13"][0] < 0.1
    for name in mini.mistakes(family):
        first = 10 if "second gate" in name else 6 if "gates" in name else 8 if "anew" in name else 7
        errors = accumulated[name]
        assert min(errors) == "06" and all(errors[f"{i:02d}"][0] < 2e-5 for i in range(6, first)), (name, errors)
        assert errors[f"{first:02d}"][0] > 1e-4, (name, errors)
        # Layer by layer a mistake shows where it happens: inside layers, or in a blend, never both.
        inside = {f"hidden.{i:02d}" for i in range(first, 10)} | {"raw.10"}
        where = {"second gate left out": {"hidden.10"}, "gates swapped": {"hidden.06", "hidden.10"},
                 "second pass selects anew": {"hidden.08", "raw.10"}}.get(name, inside)
        assert {k for k, v in single[name].items() if v[0] > 1e-4} == where, (name, single[name])
        assert all(v[0] == 0 for k, v in single[name].items() if k not in where), (name, single[name])
        saved = load_file(tmp_path / "mini/single" / ("-".join(re.findall("[a-z0-9]+", name)) + ".safetensors"))
        assert set(saved) == where
    # The BF16 run makes none of the mistakes, though its errors are as large as some of them.
    shares = json.loads((tmp_path / "mini/shares.json").read_bytes())
    print({k: {n: round(x, 3) for n, x in v.items()} for k, v in shares.items()})
    assert set(shares) == set(mini.mistakes(family)) and all(abs(x) < 0.2 for v in shares.values() for x in v.values())
    assert len(list((tmp_path / "mini/single").iterdir())) == len(shares)
    # And a BF16 run that does make a mistake is recognised, one no larger than the rounding included.
    with mini.stand_in(official):
        family = mini.Family(tmp_path / "mini/checkpoint", "cpu")
        family.configure()
        tokens = random_tokens(300, 4)
        right = mini.run(family, tokens)
        for name in ("window one row too short", "window one row too long", "second pass selects anew"):
            context, reads = mini.mistakes(family)[name]
            with context():
                made = mini.run(family, tokens, single=True, source=right, first=5, stop=10, reads=reads, bf16=True)
            for key, value in load_file(tmp_path / "mini/single" / (name.replace(" ", "-") + ".safetensors")).items():
                assert 0.8 < mini.share(made.states()[key], value, right.states()[key]) < 1.2, (name, key)
    check_mini_restarts(mini, tmp_path / "mini", text, monkeypatch)
    # An existing reference is never replaced, not even by one that differs in the last bit.
    path = tmp_path / "mini/reference.safetensors"
    right = load_file(path)
    one = torch.tensor([[1.0, -0.0]])
    assert mini.same(one, one.clone())
    for other in (one.double(), one[0], one.abs(), torch.nextafter(one, one + 1)):
        assert not mini.same(one, other), other
    last = right["hidden.13"].clone()
    last[0, 0] = torch.nextafter(last[0, 0], torch.tensor(torch.inf))
    for wrong in ({"hidden.13": last}, {"routes.01": right["routes.01"].long()}):
        save_file({**right, **wrong}, path)
        before = path.read_bytes()
        with pytest.raises(ValueError, match="this type of machine"):
            mini.build(tmp_path / "mini", text, random_tokens(300, 4))
        assert path.read_bytes() == before
    check_mini_image(mini, official, whole, tmp_path / "mini", text)


def change_a_number(values):
    """Changes the first number anywhere in ``values`` a little; False if there is none."""
    for at, value in values.items() if isinstance(values, dict) else enumerate(values):
        if isinstance(value, (int, float)):
            values[at] = value + (1 if isinstance(value, int) else 1e-3)
            return True
        if change_a_number(value):
            return True
    return False


def check_mini_restarts(mini, out, text, monkeypatch):
    """However a build was stopped or damaged, the next one ends with the same files and repeats only what is needed."""
    def contents():
        return {str(p.relative_to(out)): p.read_bytes() for p in out.rglob("*") if p.is_file()}

    def rebuild():
        started = []
        with monkeypatch.context() as patch:
            patch.setattr(mini, "run", lambda *a, **k: (started.append(k), original(*a, **k))[1])
            mini.build(out, text, random_tokens(300, 4))
        assert contents() == complete
        return started[1:]  # without the reference itself, which is always computed and compared

    def stopped(name, replacement):
        with monkeypatch.context() as patch:
            patch.setattr(mini, name, replacement)
            with pytest.raises(InterruptedError):
                mini.build(out, text, random_tokens(300, 4))

    def stop(*_args, **_options):
        raise InterruptedError
    original, complete = mini.run, contents()
    mark = json.loads(complete["done.json"])
    assert set(mark["complete"]) == set(complete) - {"done.json"}
    assert rebuild() == []
    # Between the last pass and the shares.
    (out / "shares.json").unlink()
    stopped("share", stop)
    assert not (out / "shares.json").exists() and "complete" not in json.loads((out / "done.json").read_bytes())
    assert rebuild() == []
    # Between a pass's values and its mark; or its file or its values are no longer what the mark says.
    passes = {k: v for k, v in mark["passes"].items() if k != "mistakes_single: bf16"}
    values = {k: v for k, v in json.loads(complete["mistakes_single.json"]).items() if k != "bf16"}
    for name, content in (("done.json", json.dumps({**mark, "passes": passes}).encode()),
                          ("bf16_single.safetensors", complete["bf16_single.safetensors"][:-1] + b"?"),
                          ("mistakes_single.json", json.dumps(values).encode())):
        (out / name).write_bytes(content)
        started = rebuild()
        assert len(started) == 1 and started[0]["bf16"] and started[0]["single"], name
    # One number is another, in the same form: only the pass that it comes from runs again.
    for kind, key, bf16, single in (("mistakes", "gates swapped", False, False), ("mistakes_single", "gates swapped", False, True),
                                    ("mistakes", "bf16", True, False), ("mistakes_single", "bf16", True, True),
                                    ("bf16", "whole", True, False), ("bf16", "layer by layer", True, True)):
        values = json.loads(complete[f"{kind}.json"])
        assert change_a_number(values[key])
        (out / f"{kind}.json").write_text(json.dumps(values))
        started = rebuild()
        assert [(k.get("bf16", False), k.get("single", False)) for k in started] == [(bf16, single)], (kind, key)
    # A pass that stops leaves nothing in single/ that could pass for a mistake.
    name = "single/gates-swapped.safetensors"
    (out / name).unlink()
    stopped("write", lambda path, save: (save(path.parents[1] / "partial"), stop()))
    assert not (out / name).exists() and len(list((out / "single").iterdir())) == len(json.loads(complete["shares.json"])) - 1
    assert len(rebuild()) == 1
    # Values of an older rule, and of a build from before there were marks: all anew.
    for old in ({**mark, "version": mini.VERSION - 1}, None):
        for kind in ("mistakes", "mistakes_single", "bf16", "shares"):
            values = json.loads(complete[f"{kind}.json"])
            (out / f"{kind}.json").write_text(json.dumps({k: {"hidden.07": 9.0} for k in values}))
        (out / "single/no-longer-a-mistake.safetensors").write_bytes(b"")
        (out / "done.json").write_text(json.dumps(old)) if old else (out / "done.json").unlink()
        assert len(rebuild()) == len(mark["passes"])


def test_mini_share():
    torch = pytest.importorskip("torch")
    from families.glm54 import mini
    wanted = torch.zeros(5, 2)
    mistake = torch.tensor([[1.0, 0], [1, 0], [2, 0], [0, 4], [0, 0]])  # the last row does not count

    def share(*rows):
        return mini.share(torch.tensor([*rows, 9.0])[:, None] * torch.tensor([[1.0, 0], [1, 0], [2, 0], [0, 4], [1, 1]]),
                          mistake, wanted)
    assert share(0, 0, 0, 1) == 0 and share(0, 1, 1, 1) == 1
    assert share(0, 1, 0, 1) == share(1, 0, 1, 0) == 1  # exactly half the rows: made
    assert math.isnan(mini.share(wanted, wanted, wanted))


def check_mini_image(mini, official, whole, out, text):
    """The image text against the official text model with the same rows and positions."""
    import torch
    from safetensors.torch import load_file
    mini.build(out, text, [0] * 200, image=(5, 8))
    result = load_file(out / "image/reference.safetensors")
    start, end = result["image_rows"].tolist()
    positions = result["positions"]
    assert (start, end) == (50, 90) and positions.shape == (3, 200)
    assert positions[:, start - 1].tolist() == [49] * 3 and positions[:, start].tolist() == [50] * 3
    assert positions[:, start + 11].tolist() == [50, 51, 53]  # second row, fourth column
    assert positions[:, end].tolist() == [58] * 3             # after the longer side
    assert torch.equal(result["hidden.00"][start:end], result["image_embeddings"].float())
    entries, handles = [], []
    model = whole.model.language_model
    for module in [*model.layers, model.norm]:
        handles.append(module.register_forward_pre_hook(lambda _m, args: entries.append(args[0][0].clone())))
    with torch.inference_mode():
        model(inputs_embeds=result["hidden.00"][None], position_ids=positions[:, None], use_cache=False)
    for handle in handles:
        handle.remove()
    assert len(entries) == 14
    for index, want in enumerate(entries):
        assert error(result[f"hidden.{index:02d}"], want) < 2e-5
    single, shares = (json.loads((out / f"image/{n}.json").read_bytes()) for n in ("mistakes_single", "shares"))
    assert len(shares) == 4
    # Wrong axes for the last pairs only touch the slowest rotations: in a short text that is
    # smaller than the rounding, and no comparison of states can find it.
    hidden = shares.pop("axes strictly by turns")
    assert 0 < single["axes strictly by turns"]["hidden.01"][0] < 1e-2 and hidden
    for name, layers in shares.items():
        assert single[name]["hidden.01"][0] > 1e-3 and single[name]["hidden.13"][0] > 1e-4, (name, single[name])
        assert all(abs(x) < 0.5 for x in layers.values()), (name, layers)
