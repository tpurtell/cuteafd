#!/usr/bin/env python3
"""A small random GLM-5.4 at the release's widths, to compare the engine with this reference (#1206).

9 physical and 13 logical layers, 4096 tokens, routed experts replaced by a formula:
routed(x) = sum of w[e] * c(l, e) * x over the chosen experts, with
c(l, e) = ((167 * e + 31 * l + 13) mod 256) / 128 for physical layer l.

Writes into --out: checkpoint/, reference.safetensors, reference_fp8_experts.safetensors (the
routed experts' input rounded as on the wire), mistakes.json (the relative error each planted
mistake causes, name -> NN of hidden.NN -> [all rows, worst row]; layers it cannot reach are
left out), mistakes_single.json (the same with every layer fed from the reference; a damp blend
is its own step from the reference's raw.NN, so keys are hidden.NN, and raw.NN for the layer
before a blend) and
bf16.json (the official layers in BF16, the size of a normal error).

done.json is written last after each pass: the SHA-256 of the pass's files and of its values in the
JSON files, the reference's, and VERSION. Run again on the same --out, it computes only the passes
without a valid mark. Its
"complete" lists every file; without it the folder is unfinished.

--image writes the same files into --out/image for a text with one image that is not square, on
the same checkpoint: official T, H, W positions, and random rows in place of the tower's.

Small mistakes are no larger than that normal error, so a limit on the size cannot find them.
Their direction can: with e = engine - reference and d = mistake - reference for one layer fed
from the reference, a row's share <e, d> / <d, d> is near 1 if the engine makes the mistake and
near 0 if not. Take the median over the rows d changes: in the sum over all rows, the few whose
expert choice tips over through rounding alone reach 0.4. Of an even number of rows it is the
upper of the two middle ones, sorted[n // 2], so a mistake in exactly half the rows counts; the
engine's test does the same. single/ holds nothing but one <mistake>.safetensors each, with the
mistake's changed hidden.NN and raw.NN; bf16_single.safetensors has the same states of the BF16
run, which makes none of them, and shares.json its shares.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "python/reference"))
import layer_major
from fp8_k32 import fp8_k32_decode, fp8_k32_wire
from families.glm54 import model
from families.glm54.golden import Family

# The release's config.json values, except layer counts, vocabulary and special tokens.
TEXT = dict(
    hidden_size=6144, intermediate_size=12288, moe_intermediate_size=2048, vocab_size=4096, pad_token_id=0,
    eos_token_id=2, num_hidden_layers=9, num_attention_heads=64, num_key_value_heads=64, q_lora_rank=2048,
    kv_lora_rank=512, qk_nope_head_dim=192, qk_rope_head_dim=64, v_head_dim=256, index_head_dim=128,
    index_n_heads=32, index_topk=2048, n_routed_experts=256, num_experts_per_tok=8, routed_scaling_factor=2.5,
    first_k_dense_replace=1, loop_prelude_layers=2, loop_layers=4, loop_coda_layers=3, loop_swa_window=128,
    rms_norm_eps=1e-5, num_nextn_predict_layers=0,
    indexer_types=["full", "full", "shared", "full", "shared", "full", "shared", "full", "shared"],
    rope_parameters={"rope_type": "default", "rope_theta": 8000000, "mrope_section": [8, 12, 12]})
SPECIAL = dict(image_token_id=7, image_start_token_id=5, image_end_token_id=6, video_token_id=8,
               video_start_token_id=3, video_end_token_id=4)
LAST_ROWS = 64
# Raise it when a pass or a value in the JSON files is calculated differently: all are computed anew.
VERSION = 2


@contextmanager
def replaced(owner, name, value):
    previous = getattr(owner, name)
    setattr(owner, name, value)
    try:
        yield
    finally:
        setattr(owner, name, previous)


def stand_in(reference):
    """GlmLoopExperts without weights; ``physical`` is set when a layer is loaded."""
    import torch

    class StandIn(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.num_experts, self.fp8 = config.num_local_experts, False

        def forward(self, hidden_states, top_k_index, top_k_weights):
            if self.fp8:
                rows = hidden_states.to(torch.bfloat16).float().numpy()
                hidden_states = torch.from_numpy(fp8_k32_decode(fp8_k32_wire(rows)))
            ids, order = top_k_index.sort(dim=-1)
            weights = top_k_weights.gather(-1, order)
            factors = ((167 * ids + 31 * self.physical + 13) % self.num_experts).float() / (self.num_experts // 2)
            total = torch.zeros_like(hidden_states)
            for slot in range(ids.shape[-1]):
                total += (hidden_states * factors[:, slot, None] * weights[:, slot, None]).to(total.dtype)
            return total
    return replaced(reference, "GlmLoopExperts", StandIn)


def write_checkpoint(folder, text, seed=0):
    """Random weights with the release's names and dtypes; call inside ``stand_in``."""
    import torch
    from safetensors.torch import save_file
    from transformers.models.glm_loop.configuration_glm_loop import GlmLoopConfig
    raw = GlmLoopConfig(text_config=dict(text), **SPECIAL).to_dict()
    raw["model_type"] = "glm_loop"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(raw, indent=1, sort_keys=True) + "\n")
    reference, config = model.load_official(folder)
    config = config.text_config
    contract = model.outer_contract(config)
    for step in model.plan(config):
        contract.update(model.layer_contract(reference, config, step))
    generator = torch.Generator().manual_seed(seed)
    shards, index = {}, {}
    for name, (shape, dtype) in sorted(contract.items()):
        value = torch.randn(shape, generator=generator)
        if name.endswith(("norm.weight", "layernorm.weight")):
            value = 1 + 0.2 * value
        elif dtype == "F32":
            value *= 0.1
        elif name.startswith("loop_region_gate"):
            # A gate input of about one, so neither gate is simply open or shut.
            value *= 0.5 if name.endswith("bias") else 0.15 * math.sqrt(48 / config.hidden_size)
        elif name != model.EMBED:
            value *= 1.5 * shape[-1] ** -0.5
        parts = name.removeprefix(model.PREFIX).split(".")
        shard = f"layer-{int(parts[1]):02d}.safetensors" if parts[0] == "layers" else "outer.safetensors"
        shards.setdefault(shard, {})[name] = value.to(torch.float32 if dtype == "F32" else torch.bfloat16)
        index[name] = shard
    for shard, tensors in shards.items():
        save_file(tensors, folder / shard, metadata={"format": "pt"})
    (folder / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": index}, indent=1) + "\n")


class Run:
    """One text through logical layers ``first`` to ``stop``.

    ``source`` is the run it starts from; with ``single`` every layer and every damp blend does.
    """

    def __init__(self, family, tokens, *, picture=None, first=0, stop=None, source=None, single=False, reads=None,
                 bf16=False, fp8=False, tiled=True):
        import torch
        self.single = single
        self.family, self.steps, self.bf16, self.fp8 = family, family.steps, bf16, fp8
        self.logits, self.picture = None, picture
        self.step = None
        self.hidden, self.raw, self.beta, self.routes, self.selection, self.inputs = {}, {}, {}, {}, {}, []
        carry = {}
        geometry = family.geometry if tiled and not bf16 else family.official_geometry
        with torch.inference_mode():
            if source is None:
                hidden = family.embed(tokens)
                if picture:
                    hidden[0, picture["start"]:picture["start"] + len(picture["rows"])] = picture["rows"].float()
                    carry = {"positions": picture["positions"]}
                hidden = self.cast(hidden)
                family.release_outer()
                self.hidden[0] = hidden[0].float()
            for index in range(first, stop or family.layers):
                self.step = step = self.steps[index]
                if source is not None and (single or index == first):
                    hidden, carry = source.inputs[index]
                    hidden, carry = self.cast(hidden), {k: self.cast(v) for k, v in carry.items()}
                if source is None:
                    self.inputs.append((hidden, dict(carry)))
                layer, gate = module = family.load_layer(index)
                self.prepare(layer, gate, step, index)
                with geometry():
                    hidden, written = model.step_forward(family.reference, family.config, step, module, family.rotary,
                                                         hidden, reads(step, carry) if reads else carry)
                    if single and step.last:
                        hidden = model.damp_blend(gate, {**carry, **written}[f"anchor{step.cycle}"],
                                                  self.cast(source.raw[index + 1])[None])
                if "unblended" in written:
                    self.raw[index + 1] = written.pop("unblended")[0].float()
                if step.selects:
                    self.selection[index] = written[f"topk{step.selector}"][0]
                carry = {**carry, **written}
                self.hidden[index + 1] = hidden[0].float()
            if index + 1 < family.layers:
                return
            family.load_final()
            if bf16:
                family.outer = {k: v.to(torch.bfloat16) for k, v in family.outer.items()}
            self.logits = (family.final if tiled and not bf16 else family.official_final)(hidden[0, -LAST_ROWS:]).float()
            family.release_final()

    def cast(self, value):
        import torch
        return value.to(torch.bfloat16) if self.bf16 and value.is_floating_point() else value

    def prepare(self, layer, gate, step, index):
        import torch
        if self.bf16:
            for name, parameter in [*layer.named_parameters(), *(gate.named_parameters() if gate else ())]:
                if "k_norm" not in name:  # F32 in the release, like the router bias (a buffer)
                    parameter.data = parameter.data.to(torch.bfloat16)
        if hasattr(layer.mlp, "experts"):
            layer.mlp.experts.physical, layer.mlp.experts.fp8 = step.physical, self.fp8

            def routes(_module, _args, output):
                ids, order = output[2].sort(dim=-1)
                self.routes[index] = ids.to(torch.int32), output[1].gather(-1, order)
            layer.mlp.gate.register_forward_hook(routes)
        if gate is not None:
            gate.register_forward_hook(lambda _m, _a, out: self.beta.__setitem__(step.cycle, out[0, :, 0].float().sigmoid()))

    def tensors(self, tokens):
        import torch
        result = {"tokens": torch.tensor(tokens), "logits": self.logits}
        result |= self.states()
        if self.picture:
            start, rows = self.picture["start"], self.picture["rows"]
            result |= {"positions": self.picture["positions"][:, 0], "image_embeddings": rows,
                       "image_rows": torch.tensor([start, start + len(rows)])}
        result |= {f"beta.{i}": v for i, v in self.beta.items()}
        for i, (ids, weights) in self.routes.items():
            result |= {f"routes.{i:02d}": ids, f"route_weights.{i:02d}": weights}
        for i, ids in self.selection.items():
            # A short row repeats its own position; each position once, then -1.
            again = torch.zeros_like(ids, dtype=torch.bool)
            again[:, 1:] = ids[:, 1:] == ids[:, :-1]
            result[f"topk.{i:02d}"] = ids.masked_fill(again, -1)
        return {k: v.contiguous().clone() for k, v in result.items()}

    def states(self):
        return ({f"hidden.{i:02d}": v for i, v in self.hidden.items()} | {f"raw.{i:02d}": v for i, v in self.raw.items()})

    def errors(self, wanted):
        """norm(a - b) / norm(b) per state: over all rows, and the worst row."""
        states, reference = self.states(), wanted.states()
        pairs = {k if self.single else k.removeprefix("hidden."): (v, reference[k]) for k, v in states.items()
                 if self.single or k.startswith("hidden.")}
        if self.logits is not None:
            pairs["logits"] = self.logits, wanted.logits
        return {k: relative(a, b) for k, (a, b) in pairs.items()}


def relative(a, b):
    a, b = a.double(), b.double()
    return [((a - b).norm() / b.norm()).item(), ((a - b).norm(dim=-1) / b.norm(dim=-1)).max().item()]


def mistakes(family):
    """name -> (context manager, change of the state a layer reads). ``run`` is the Run in progress."""
    import torch
    reference = family.reference
    window = reference.create_sliding_window_causal_mask
    attention, forward = reference.eager_attention_forward, reference.GlmLoopAttention.forward
    blend, names = model.damp_blend, model.gate_names
    size = family.config.loop_swa_window
    start, layers = family.config.loop_prelude_layers, family.config.loop_layers

    def window_rows(change):
        def mask(**kwargs):
            value = window(**kwargs)
            rows = torch.arange(value.shape[-1])
            change(value, rows, torch.finfo(value.dtype).min)
            return value
        return lambda: replaced(reference, "create_sliding_window_causal_mask", mask)

    def short(value, rows, floor):
        value[..., rows[size - 1:], rows[size - 1:] - size + 1] = floor

    def long(value, rows, _floor):
        value[..., rows[size:], rows[size:] - size] = 0

    def shifted(value, rows, floor):
        long(value, rows, floor)
        value[..., rows, rows] = floor

    def banks(combine):
        """Second pass only: ``combine`` sees the tile's two halves."""
        def changed(module, query, key, value, attention_mask, scaling, **kwargs):
            if family.running.step.cycle != 1:
                return attention(module, query, key, value, attention_mask, scaling, **kwargs)
            half = key.shape[-2] // 2
            return combine(lambda s, m: attention(module, query, key[..., s, :], value[..., s, :], m, scaling, **kwargs),
                           attention_mask, half)
        return lambda: replaced(reference, "eager_attention_forward", changed)

    def first_pass_records(module, query, key, value, attention_mask, scaling, **kwargs):
        if family.running.step.cycle == 1:
            half = key.shape[-2] // 2
            key, value = (torch.cat([v[..., :half, :]] * 2, dim=-2) for v in (key, value))
        return attention(module, query, key, value, attention_mask, scaling, **kwargs)

    def two_softmaxes(call, mask, half):
        a, b = (call(s, mask[..., s])[0] for s in (slice(0, half), slice(half, None)))
        return (a + b) / 2, None

    def once(drop):
        def combine(call, mask, half):
            floor = torch.finfo(mask.dtype).min
            parts = [mask[..., :half], mask[..., half:]]
            both = (parts[0] > floor) & (parts[1] > floor)
            parts[drop] = parts[drop].masked_fill(both, floor)
            return call(slice(None), torch.cat(parts, dim=-1))
        return combine

    def anew(self, hidden_states, position_embeddings, attention_mask, **kwargs):
        if kwargs.get("loop_prefix_key_values") is not None and self.indexer is not None:
            query = self.q_a_layernorm(self.q_a_proj(hidden_states))
            kwargs["prev_topk_indices"] = self.indexer(hidden_states, query, position_embeddings, attention_mask[:, 0])
        return forward(self, hidden_states, position_embeddings, attention_mask, **kwargs)

    def neighbour(step, carry):
        if step.cycle != 1:
            return carry
        return {**carry, f"kv{step.physical}": carry[f"kv{start + (step.physical - start + 1) % layers}"]}

    def no_second_gate(gate, anchor, hidden):
        return hidden if family.running.step.cycle == 1 else blend(gate, anchor, hidden)
    return {
        "window one row too short": (window_rows(short), None),
        "window one row too long": (window_rows(long), None),
        "window shifted by one, without the row itself": (window_rows(shifted), None),
        "overlap counted once, dropped from the window": (banks(once(1)), None),
        "overlap counted once, dropped from the selection": (banks(once(0)), None),
        "two softmaxes, averaged": (banks(two_softmaxes), None),
        "second gate left out": (lambda: replaced(model, "damp_blend", no_second_gate), None),
        "gates swapped": (lambda: replaced(model, "gate_names", lambda cycle: names(1 - cycle)), None),
        "second pass reads the next layer's keys": (nullcontext, neighbour),
        "window rows read the first pass's keys and values": (
            lambda: replaced(reference, "eager_attention_forward", first_pass_records), None),
        "second pass selects anew": (lambda: replaced(reference.GlmLoopAttention, "forward", anew), None),
    }


def run(family, tokens, **options):
    result = Run.__new__(Run)
    family.running = result
    result.__init__(family, tokens, **options)
    return result


def flips(result, wanted):
    """How often BF16 rounding alone changes a choice, and how far that moves single rows."""
    counts = {}
    for i, (ids, _) in result.routes.items():
        counts.setdefault(f"{i:02d}", {})["rows with another expert"] = (ids != wanted.routes[i][0]).any(-1).sum().item()
    for i in result.selection:
        a, b = (positions(r.selection[i]) for r in (result, wanted))
        counts.setdefault(f"{i:02d}", {}).update({"rows with another selection": (a != b).any(-1).sum().item(),
                                                  "positions exchanged at most": (a & ~b).sum(-1).max().item()})
    rows = {}
    for i, value in result.hidden.items():
        change = (value.double() - wanted.hidden[i]).norm(dim=-1) / wanted.hidden[i].double().norm(dim=-1)
        rows[f"{i:02d}"] = [change.quantile(q).item() for q in (0.5, 0.99, 1.0)]
    return {"logical layer": counts, "row error of hidden.NN: median, 99%, worst": rows}


def image_text(family, count, grid, seed=0):
    """Random text around one image of ``grid`` merged rows and columns, with its official positions."""
    import numpy as np
    import torch
    generator = np.random.default_rng(seed)
    height, width = grid
    size, start = height * width, count // 4
    tokens = generator.integers(16, family.config.vocab_size, count)
    tokens[start - 1], tokens[start + size] = SPECIAL["image_start_token_id"], SPECIAL["image_end_token_id"]
    tokens[start:start + size] = SPECIAL["image_token_id"]
    merge = family.full_config.vision_config.spatial_merge_size
    window = {"tokens": tokens.tolist(), "media": [{"start": start, "len": size, "grid": [1, height * merge, width * merge]}]}
    rows = torch.randn(size, family.config.hidden_size, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)
    return window["tokens"], {"start": start, "rows": rows, "positions": family.initial_carry(window)["positions"]}


def image_mistakes(family, picture):
    """name -> (context manager, change of the state a layer reads), as in ``mistakes``."""
    import torch
    right = picture["positions"]
    row = torch.arange(right.shape[-1])[None]
    after = right.clone()
    end = picture["start"] + len(picture["rows"])
    after[..., end:] = row[..., end:]
    pairs = len(family.rotary.mrope_axes)

    def positions(wrong):
        return nullcontext, lambda _step, carry: {**carry, "positions": wrong}
    return {
        "row numbers instead of positions": positions(row.expand(3, 1, -1).clone()),
        "height and width swapped": positions(right[[0, 2, 1]]),
        "text after the image counts on by rows": positions(after),
        "axes strictly by turns": (lambda: replaced(family.rotary, "mrope_axes", torch.arange(pairs) % 3), None),
    }


def write(path, save):
    """``save(temporary path)``, then the name: a file is there whole or not at all, and single/ holds no others."""
    partial = path.parents[path.parent.name == "single"] / "partial"
    save(partial)
    os.replace(partial, path)


def same(a, b):
    """Equal to the bit: torch.equal takes 0.0 for -0.0, and one dtype for another."""
    import torch
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(
        *(v.contiguous().reshape(-1).view(torch.uint8) for v in (a, b)))


def compare(out, family, tokens, wanted, planted, whole, single, picture=None):
    """Errors of every mistake and of the BF16 model, whole and layer by layer."""
    import torch
    from safetensors.torch import load_file, save_file
    reference, computed = wanted.states(), layer_major.digest(out / "reference.safetensors")
    kinds = ("mistakes", "mistakes_single", "bf16")
    done = json.loads((out / "done.json").read_bytes()) if (out / "done.json").exists() else {}
    if (done.get("version"), done.get("reference")) != (VERSION, computed):
        done = {"version": VERSION, "reference": computed, "passes": {}}
        shutil.rmtree(out / "single", ignore_errors=True)
    done.pop("complete", None)
    layer_major.atomic_json(out / "done.json", done)
    results = {kind: json.loads((out / f"{kind}.json").read_bytes()) if done["passes"] and (out / f"{kind}.json").exists()
               else {} for kind in kinds}
    (out / "single").mkdir(exist_ok=True)

    def attempt(target, name, file=None, keep=None, context=nullcontext, **options):
        """One pass, unless its values and its file are those of its mark. ``keep``: what of the run goes into ``file``."""
        mark, label = f"{target}: {name}", "layer by layer" if options.get("single") else "whole"

        def state():
            """The mark that fits what is there now: all values of this pass, and its file."""
            values = [results[target].get(name), results["bf16"].get(label) if name == "bf16" else None]
            return {"values": hashlib.sha256(layer_major.canonical(values)).hexdigest(),
                    "files": {file: layer_major.digest(out / file) if (out / file).exists() else None} if file else {}}
        if done["passes"].get(mark) == state():
            return
        with context():
            result = run(family, tokens, picture=picture, **options)
        if file:
            write(out / file, lambda partial: save_file(
                {k: v.contiguous().clone() for k, v in keep(result).items()}, partial))
        results[target][name] = result.errors(wanted)
        if name == "bf16":
            results["bf16"][label] = flips(result, wanted)
        for kind in kinds:
            layer_major.atomic_json(out / f"{kind}.json", results[kind])
        done["passes"][mark] = state()
        layer_major.atomic_json(out / "done.json", done)
        print(mark, {k: "%.1e/%.1e" % tuple(v) for k, v in results[target][name].items()}, flush=True)

    def changed(result):
        return {k: v for k, v in result.states().items() if not torch.equal(v, reference[k])}
    fp8 = "experts' input in FP8"
    attempt("mistakes", fp8, "reference_fp8_experts.safetensors", lambda result: result.tensors(tokens), fp8=True)
    attempt("mistakes_single", fp8, fp8=True, source=wanted, single=True)
    last = max(wanted.raw)
    for target in ("mistakes", "mistakes_single"):
        results[target]["second blend's input taken for its output"] = {
            ("hidden." if target.endswith("single") else "") + f"{last:02d}": relative(wanted.raw[last], wanted.hidden[last])}
    attempt("mistakes", "untiled F32", tiled=False, source=wanted)
    attempt("mistakes_single", "untiled F32", tiled=False, source=wanted, single=True)
    files = {name: "single/" + re.sub("[^a-z0-9]+", "-", name) + ".safetensors" for name in planted}
    for name, (context, reads) in planted.items():
        attempt("mistakes", name, context=context, reads=reads, source=wanted, **whole)
        attempt("mistakes_single", name, files[name], changed, context, reads=reads, source=wanted, single=True,
                **single)
    # Last, because BF16 products are slow on a CPU: more than 20 minutes a pass at the release's widths.
    attempt("mistakes", "bf16", bf16=True, source=wanted)
    attempt("mistakes_single", "bf16", "bf16_single.safetensors", Run.states, bf16=True, source=wanted, single=True)
    # From the files, and every time: nothing of an older rule or of an interrupted run can stay.
    states = load_file(out / "bf16_single.safetensors")
    layer_major.atomic_json(out / "shares.json", {
        name: {k: share(states[k], v, reference[k]) for k, v in load_file(out / file).items()}
        for name, file in files.items()})
    done["complete"] = {
        str(path.relative_to(out)): layer_major.digest(path) for path in sorted(out.rglob("*"))
        if path.is_file() and path.relative_to(out).parts[0] not in ("image", "partial", "done.json")}
    layer_major.atomic_json(out / "done.json", done)


def share(value, mistake, wanted):
    """How much of a mistake is in ``value``: 1 if it makes it, near 0 if it only rounds differently.

    The upper median over the rows the mistake changes, NaN if there are none; see the module's docstring.
    """
    e, d = value.double() - wanted, mistake.double() - wanted
    size = (d * d).sum(-1)
    rows = ((e * d).sum(-1)[size != 0] / size[size != 0]).sort().values
    return rows[len(rows) // 2].item() if len(rows) else math.nan


def positions(ids):
    """Causal selection as a [T, T] mask."""
    import torch
    count = len(ids)
    return torch.zeros(count, count, dtype=torch.bool).scatter_(1, ids.long(), True).tril()


def build(out, text, tokens, image=None):
    import torch
    from safetensors.torch import load_file, save_file
    from transformers.models.glm_loop import modeling_glm_loop
    layer_major.DEVICE = "cpu"
    with stand_in(modeling_glm_loop):
        if not (out / "checkpoint").exists():
            shutil.rmtree(out / "checkpoint.partial", ignore_errors=True)
            write_checkpoint(out / "checkpoint.partial", text)
            os.replace(out / "checkpoint.partial", out / "checkpoint")
        family = Family(out / "checkpoint", "cpu")
        family.configure()
        if image:
            out = out / "image"
            out.mkdir(exist_ok=True)
            tokens, picture = image_text(family, len(tokens), image)
            planted, whole, single = image_mistakes(family, picture), {}, {}
        else:
            picture, planted = None, mistakes(family)
            # None reaches further back than the first blend; layer by layer none reaches the coda.
            first, last = (i for i, step in enumerate(family.steps) if step.last)
            whole, single = {"first": first}, {"first": first, "stop": last + 1}
        wanted = run(family, tokens, picture=picture)
        path, tensors = out / "reference.safetensors", wanted.tensors(tokens)
        if path.exists():
            # Never replaced: others compare against it. Another CPU type rounds differently.
            stored = load_file(path)
            if set(stored) != set(tensors) or not all(same(stored[k], v) for k, v in tensors.items()):
                raise ValueError(f"{path} was not computed by this code on this type of machine")
        else:
            write(path, lambda partial: save_file(tensors, partial))
            print("reference.safetensors written", flush=True)
        compare(out, family, tokens, wanted, planted, whole, single, picture)
    return family


def main():
    import numpy as np
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=2300)
    parser.add_argument("--image", type=int, nargs=2, metavar=("ROWS", "COLUMNS"), help="merged image tokens, not square")
    args = parser.parse_args()
    build(args.out, TEXT, np.random.default_rng(0).integers(16, TEXT["vocab_size"], args.tokens).tolist(), args.image)


if __name__ == "__main__":
    main()
