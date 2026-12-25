"""Hy4-flash and Hy4.1-flash (``hy_v4_flash``): one FITQ 2.0 package with a quantized core.

The block arithmetic is our own F32 reference, ``python/reference/families/hy4_flash``, whose logits were checked against
the official Transformers implementation (issue #2478); the pinned Transformers fork does not carry this family. The
calibration calls the reference's functions unchanged and records each core projection's input where the reference
projects it (``_recording``). Everything is FP32: the stream between layers, the core and the routed experts.

Quantized at the core width, per layer: ``q_a_proj``, ``q_b_proj``, ``kv_b_proj``, ``linear_gate``, ``o_proj``, the shared
expert (layer 0: the dense FFN) and the latent projections around the routed experts. ``kv_b_proj`` is decoded while the
engine loads. Native because no FITQ 2.0 program of the engine runs them: ``kv_a_proj_with_mqa`` (576 outputs, no
multiple of 128), ``lm_head`` and the DFly drafter. Native as in every family: embeddings, norms, routers,
hyper-connections, the sparse-attention indexer, the Engram tables with their projections, and the vision tower.

``engram_fp8_embedding`` in ``config.json`` decides what the forward reads from an Engram table. Where it is true
(Hy4-flash) every fetched row goes through the FP8 form the engine stores (``engram_fp8.pack_rows``, the official
rounding in BF16); where it is false (Hy4.1-flash) the BF16 row is used as it is. A table is one 32 GB tensor: it is read
and written in parts, and only the rows the prompts look up are kept.

Units: ``embed`` (token embedding, vision tower), ``layer-00`` .. ``layer-NN`` and ``head`` (final mixer and norm,
``lm_head``, the drafter), which is copied only. ``routed_expert_up_proj`` reads the routed sum, so it is captured after the
experts' replay (``late_stages``).
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, replace
import json
from pathlib import Path
import shutil
import sys
import threading

import torch
import torch.nn.functional as F

from .. import calibrate, encode, engram_fp8, journal as journaling, source as sourcing
from ..fork import REPOSITORY
from . import Module, ling3
from .glm5_flash import _fresh, _joined_windows

REFERENCE = REPOSITORY / "python/reference"
if str(REFERENCE) not in sys.path:
    sys.path.append(str(REFERENCE))
import shape_invariant  # noqa: E402
from families import hy4_common as common  # noqa: E402
from families.hy4_flash import dfly, model as reference, sources, vision  # noqa: E402

PREFIX = "model.layers."
EMBEDDING, HEAD = common.OUTER_NAMES[0], common.OUTER_NAMES[-1]
TABLE = reference.TABLE
GATE_UP, DOWN = common.EXPERTS
PARTS = ("gate_proj", "up_proj", "down_proj")
EXPERT_STAGES = (("gate_proj", "up_proj"), ("down_proj",))
SHARED, UP = "mlp.shared_experts.", "mlp.routed_expert_up_proj"
# The core projections by shared input: (the projection whose input is recorded, the projections that read it).
ATTENTION = (("self_attn.q_a_proj", ("self_attn.q_a_proj", "self_attn.linear_gate")),
             ("self_attn.q_b_proj", ("self_attn.q_b_proj",)),
             ("self_attn.kv_b_proj", ("self_attn.kv_b_proj",)),
             ("self_attn.o_proj", ("self_attn.o_proj",)))
DENSE = (("mlp.gate_proj", ("mlp.gate_proj", "mlp.up_proj")), ("mlp.down_proj", ("mlp.down_proj",)))
ROUTED = ((SHARED + "gate_proj", (SHARED + "gate_proj", SHARED + "up_proj", "mlp.routed_expert_down_proj")),
          (SHARED + "down_proj", (SHARED + "down_proj",)))
GROUP_SIZE = 16                                # experts per read unit: orchestration, not numerics
CHUNK_ROWS = 2048
TABLE_PART_BYTES = 2 << 30                     # of an Engram table in one lease
PROBE_TOKENS, PROBES = 256, 6
REFERENCE_BAR = 1e-9                           # FP32 on both sides: only the routed sum's order differs
LIMIT_DOUBLINGS = 24                           # of the probe's MLP input, to make the SwiGLU limit act
ASSETS = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json",
          "processor_config.json")
# Panel v5's setting for hy_v4_flash (panel_v5.FAMILIES); its rendering puts "no_think" in the header of conversations
# without reasoning.
CHAT = dict(tokenize=True, add_generation_prompt=True, return_dict=False, padding=False, truncation=False,
            reasoning_effort="high", preserved_thinking=True)

_tap = threading.local()


def _recorded_project(x, w, name, bias=False, *, project=common.project):
    seen = getattr(_tap, "seen", None)
    if seen is not None and name in seen:
        seen[name] = x
    return project(x, w, name, bias)


# The reference's two modules look ``project`` up by name: this is their forward pre-hook, a plain call outside
# ``_recording``.
common.project = reference.project = _recorded_project


@contextlib.contextmanager
def _recording(names):
    """The inputs of the projections ``names`` in the reference calls of this thread, by name."""
    _tap.seen = seen = dict.fromkeys(names)
    try:
        yield seen
    finally:
        _tap.seen = None


def engram_round_trip(rows):
    """What the engine reads for FP32 copies of BF16 table rows: the official FP8 rounding, done in BF16."""
    flat = rows.reshape(-1, rows.shape[-1]).to(torch.bfloat16)
    return engram_fp8.unpack_rows(engram_fp8.pack_rows(flat)).float().view(rows.shape)


class _Rows:
    """The rows of one Engram table that the prompts look up, on the host, filled from the table's parts. The reference
    indexes it as it would the table."""
    device = torch.device("cpu")

    def __init__(self, ids, shape):
        self.ids, self.rows, self.filled = ids, shape[0], 0
        self.values = torch.empty((len(ids), shape[1]), dtype=torch.bfloat16)

    def fill(self, start, part):
        if start != self.filled:
            raise ValueError(f"an Engram table part starts at row {start}, after row {self.filled}")
        self.filled = stop = start + len(part)
        low, high = (int(torch.searchsorted(self.ids, bound)) for bound in (start, stop))
        self.values[low:high] = part.index_select(0, self.ids[low:high] - start)

    def index_select(self, dim, ids):
        if dim != 0 or self.filled != self.rows:
            raise ValueError(f"an Engram table is complete to row {self.filled} of {self.rows}")
        position = torch.searchsorted(self.ids, ids).clamp_(max=len(self.ids) - 1)
        if not torch.equal(self.ids[position], ids):
            raise ValueError("an Engram lookup is outside the gathered rows")
        return self.values.index_select(0, position)


@dataclass
class _Layer:
    """One decoder layer's tensors by their names in the layer: FP32 on the device, the routed experts absent until the
    reference forward loads them, the Engram table as ``_Rows``."""
    index: int
    w: dict


class _Workspace(ling3._Workspace):
    @staticmethod
    def _limited(gate, up, limit):
        """This family limits the gate before SiLU."""
        gate.clamp_(max=limit)
        F.silu(gate, inplace=True)
        up.clamp_(min=-limit, max=limit)


class _Experts(ling3._Experts):
    """The routed experts on latent FP32 rows. Their source weights stay BF16 on the device; the workspace widens one
    expert at a time."""

    def workspace(self, device):
        return _Workspace(self.width, self.intermediate, device)

    def weights(self, tensors, expert):
        found = {}
        for name, value in tensors.items():
            stacked, start, stop = _span(name)
            if start <= expert < stop:
                found[stacked.removeprefix(self.prefix)] = value[expert - start]
        gate, up = found[GATE_UP].chunk(2, dim=0)
        return {part: value.to(self.device, copy=True) for part, value in zip(PARTS, (gate, up, found[DOWN]))}


def _span(name):
    """``(tensor, first row, end row)`` of an ``Extent.rows`` name."""
    whole, _, span = name.removesuffix("]").rpartition("[")
    start, stop = map(int, span.split(":"))
    return whole, start, stop


class Adapter:
    name = "hy4_flash"
    assets = ASSETS
    chat = CHAT
    reference_bar = REFERENCE_BAR
    # The reference's own attention computes a whole record in blocks of 128 queries: the sliding window reads 511 rows
    # back, the indexer selects its groups per block. The block is part of the arithmetic, so it stays fixed. What one
    # record holds grows with its length (512 KiB a token of queries, keys, values and gates), and ``working_set``
    # counts it, so admission refuses a document that does not fit.
    whole_documents = True
    fitq_names = dict(embedding=EMBEDDING, head=HEAD, layers="model.layers", experts="mlp.experts")

    @property
    def numeric_files(self):
        return (__file__, ling3.__file__, engram_fp8.__file__, reference.__file__, common.__file__,
                shape_invariant.__file__)

    def pins(self):
        """The Transformers revision the reference was ported from and checked against."""
        for module in (reference, common, shape_invariant):
            if not Path(module.__file__).resolve().is_relative_to(REFERENCE.resolve()):
                raise ValueError(f"{module.__name__} is not imported from this checkout")
        return dict(transformers=dict(revision=sources.TRANSFORMERS_REVISION, files=sources.TRANSFORMERS_FILES))

    def __init__(self, source, prompts, *, core_widths=(6,), expert_bits=4, units=None):
        """``prompts`` are the calibration token rows in corpus order; ``units`` restricts the pass (a pilot's leading
        layers)."""
        self.source, self.inventory = source, source.inventory()
        self.document = json.loads((source.snapshot / "config.json").read_text())
        self.config = c = reference.Config.parse(self.document)
        if len(core_widths) != 1:
            raise ValueError(f"Hy4-flash is quantized as a FITQ 2.0 package with one core width, not {list(core_widths)}")
        self.core_widths, self.expert_bits = tuple(core_widths), expert_bits
        self.layers, self.width, self.latent = c.num_hidden_layers, c.hidden_size, c.routed_expert_hidden_size
        self.prompts = [ids.reshape(-1).to(torch.int64) for ids in prompts]
        self._all = ["embed", *[f"layer-{index:02d}" for index in range(self.layers)], "head"]
        self._units = list(self._all if units is None else units)
        if not self._units or self._units != self._all[:len(self._units)]:
            raise ValueError(f"units must be a causal prefix of the checkpoint's units, starting at the embedding with "
                             f"no unit skipped: {self._units[:6]}")
        self._roles, self._owned = self._assign_roles()

    # The layer graph.
    @staticmethod
    def _index(unit):
        return int(unit.removeprefix("layer-")) if unit.startswith("layer-") else None

    def _routed(self, index):
        return index is not None and self.config.mlp_layer_types[index] == "sparse"

    def _engram(self, index):
        return index + 1 in self.config.engram_layer_ids

    def _taps(self, index):
        return ATTENTION + (ROUTED if self._routed(index) else DENSE)

    def units(self):
        return list(self._units)

    @property
    def complete(self):
        return self._units == self._all

    def tokens(self, unit):
        return sum(ids.numel() for ids in self.prompts)

    def _core(self, index):
        """The layer's core projections in the order they are captured."""
        leaves = [leaf for _, readers in self._taps(index) for leaf in readers]
        return leaves + ([UP] if self._routed(index) else [])

    def modules(self, unit):
        index = self._index(unit)
        if index is None:
            return []
        prefix, c = f"{PREFIX}{index}.", self.config
        rows = []
        for leaf in self._core(index):
            out_features, in_features = self.inventory[f"{prefix}{leaf}.weight"].shape
            rows.append(Module(prefix + leaf, in_features, out_features, self.core_widths))
        if self._routed(index):
            shapes = dict(gate_proj=(self.latent, c.moe_intermediate_size), up_proj=(self.latent, c.moe_intermediate_size),
                          down_proj=(c.moe_intermediate_size, self.latent))
            rows += [Module(f"{prefix}mlp.experts.{expert}.{part}", *shapes[part], (self.expert_bits,), True)
                     for expert in range(c.n_routed_experts) for part in PARTS]
        return rows

    # Audit: every source tensor gets exactly one role and one owning unit.
    def _assign_roles(self):
        roles, owned = {}, {unit: [] for unit in self._all}
        core = {f"{PREFIX}{index}.{leaf}.weight" for index in range(self.layers) for leaf in self._core(index)}
        for name in self.inventory:
            if name.startswith(PREFIX):
                index = name.removeprefix(PREFIX).partition(".")[0]
                if not index.isdigit() or int(index) >= self.layers:
                    raise ValueError(f"source tensor outside the layer schedule: {name}")
                unit = self._all[1 + int(index)]
            elif name == EMBEDDING or name.startswith(vision.PREFIX):
                unit = "embed"
            elif name in common.OUTER_NAMES or name.startswith(dfly.PREFIX):
                unit = "head"
            else:
                raise ValueError(f"source tensor has no role: {name}")
            roles[name] = "core" if name in core else "expert" if name.endswith(common.EXPERTS) else "native"
            owned[unit].append(name)
        return roles, owned

    def role(self, name):
        return self._roles[name]

    def audit(self):
        """Fail-closed inventory: names, shapes and stored dtypes are exactly what ``config.json`` implies for the text
        layers, the vision tower and the drafter."""
        c = self.config
        vision.validate_config(self.document)
        expected = {name: (tuple(shape), dtype) for index in (None, *range(self.layers))
                    for name, (shape, dtype) in reference.tensor_contract(c, index).items()}
        expected |= {name: (tuple(shape), "BF16") for name, shape in vision.contract().items()}
        drafter = dfly.Drafter.parse(self.document, c)
        expected |= {dfly.PREFIX + name: (tuple(shape), "BF16")
                     for name, shape in dfly.tensor_contract(drafter, c).items()}
        actual = {name: (tuple(extent.shape), extent.dtype) for name, extent in self.inventory.items()}
        if actual != expected:
            wrong = sorted(name for name in actual.keys() & expected.keys() if actual[name] != expected[name])
            raise ValueError(f"source tensors differ from the Hy4-flash contract: "
                             f"missing={sorted(expected.keys() - actual.keys())[:4]} "
                             f"extra={sorted(actual.keys() - expected.keys())[:4]} differs={wrong[:4]}")
        counts, sizes = {}, {}
        for name, role in self._roles.items():
            counts[role] = counts.get(role, 0) + 1
            sizes[role] = sizes.get(role, 0) + self.inventory[name].nbytes
        return dict(adapter=self.name, layers=self.layers, units=len(self._all), tensors=counts, source_bytes=sizes,
                    prompts=len(self.prompts), tokens=self.tokens("embed"),
                    engram_fp8_embedding=bool(c.engram_fp8_embedding))

    def working_set(self, workers):
        """Peak owners by name, from geometry. The core's encodes and the experts' never run together, so ``core_encode``
        is what the larger of the two adds. The forward's attention is gone before either: ``attention`` is what it adds
        to them."""
        c, tokens, latent, inner = self.config, self.tokens("embed"), self.latent, self.config.moe_intermediate_size
        experts = encode.group_bytes(latent, inner, workers=workers, group_size=GROUP_SIZE, chunk_rows=CHUNK_ROWS,
                                     row_bytes=4 * (2 * latent + 4 * inner))
        # As in Ling: gate_proj and up_proj fused in FP32 per slot, and one full two-part stage in flight.
        experts["workspace"] += ((workers + 1) * 3 * latent * inner * 4
                                 + encode.batch_bytes(latent, inner, encode.EXPERT_BATCH - 16))
        layers = [index for unit in self._units if (index := self._index(unit)) is not None]
        core = hessians = largest = 0
        for index in layers:
            prefix = f"{PREFIX}{index}."
            shapes = [self.inventory[f"{prefix}{leaf}.weight"].shape for leaf in self._core(index)]
            core = max(core, sum(4 * extent.nbytes // sourcing.ITEM_BYTES[extent.dtype] for extent in self._held(index)))
            widths = [self.inventory[f"{prefix}{tap}.weight"].shape[1] for tap, _ in self._taps(index)]
            hessians = max(hessians, sum(4 * width * width for width in widths))
            largest = max(largest, *(2 * 4 * n * k + 4 * 8 * k * k for n, k in shapes))
        output_sum, core_encode = tokens * latent * 4, max(0, 2 * largest - sum(experts.values()))
        attention = max(0, self._forward_bytes() - output_sum - core_encode - sum(experts.values()))
        device = dict(input_bank=tokens * latent * 4, output_sum=output_sum,
                      routes=tokens * c.num_experts_per_tok * (12 + 2 * (4 + 8 + 8 + 8 + 4 + 4)), core=core,
                      attention=attention, core_hessians=hessians,
                      core_encode=core_encode, **experts)
        tables = [self.inventory[f"{PREFIX}{index}.{TABLE}"] for index in layers if self._engram(index)]
        gathered = max((min(extent.shape[0], tokens * len(c.vocab_sizes(index))) * (extent.shape[1] * 2 + 8)
                        for index, extent in zip((i for i in layers if self._engram(i)), tables)), default=0)
        attended = tokens * self.width * 4
        # ``finish`` reads this layer's edge and its attention and writes the next edge, each through buffers of its own.
        # The held-out records go the same way, and their core inputs to disk.
        longest, stream = self._busiest(1), 4 * c.hc_mult * self.width
        beside = min(longest, self.reference_tokens)
        records = [longest * stream, longest * stream, longest * 4 * self.width, beside * stream, beside * stream,
                   beside * self._kept_bytes()]
        staging = journaling.STAGE_DEPTH * sum(map(self._buffer, records)) if longest else 0
        return dict(device=device, host=dict(engram_rows=gathered, record_staging=staging), attention=attended,
                    disk=dict(edge=2 * tokens * c.hc_mult * self.width * 4, scratch=attended))

    def _forward_bytes(self):
        """What the recorded forwards of a layer hold beside its weights and its expert bank."""
        # A record in flight, over every layer kind: its streams and twice its queries, keys, values and gates (the
        # projections with their split copies, then the output beside them). A block's scores span the window, or in
        # an indexed layer the whole record: four copies, with the indexer's own queries and scores.
        c, held, tile = self.config, 0, 0
        for index in range(c.num_hidden_layers):
            count, nope, rope, value = c.attention(index)
            floats = count * (4 * (nope + rope) + 4 * value) + c.hc_mult * self.width
            if c.layer_types[index] == common.SPARSE:
                floats += 4 * common.ROWS * count + c.compressed_indexer_num_attention_heads * (
                    4 * c.compressed_indexer_head_dim + 2 * common.ROWS)
            held = max(held, 4 * floats)
            tile = max(tile, 4 * common.ROWS * count * (4 * (c.sliding_window + 2 * common.ROWS)
                                                        + 4 * (nope + rope) + 4 * value))
        # Finished records wait for the caller and for the Hessian feed with their core inputs.
        queued = calibrate.FORWARD_AHEAD + calibrate.FEED_DEPTH + 2
        return (self._busiest(calibrate.FORWARD_WORKERS) * held + calibrate.FORWARD_WORKERS * tile
                + self._busiest(queued) * (self._kept_bytes() + 4 * c.hc_mult * self.width))

    def _kept_bytes(self):
        """What a finished record holds a token: its core inputs, the attention output and the latent row."""
        return 4 * (self.width + self.latent + max(
            sum(self.inventory[f"{PREFIX}{index}.{tap}.weight"].shape[1] for tap, _ in self._taps(index))
            for index in range(self.config.num_hidden_layers)))

    @staticmethod
    def _buffer(nbytes):
        """The journal's staging buffer for a record of this size (``journal._Buffer.reserve``)."""
        return max(journaling.STAGE_BYTES, 1 << (journaling._aligned(nbytes) - 1).bit_length())

    def _busiest(self, count):
        """The most tokens in ``count`` consecutive records."""
        lengths = [ids.numel() for ids in self.prompts]
        return max((sum(lengths[start:start + count]) for start in range(len(lengths))), default=0)

    # Reading.
    def _held(self, index):
        """The extents of a layer's core read: all of it but the routed experts and the Engram table."""
        return [self.inventory[name] for name in self._owned[self._all[1 + index]]
                if self._roles[name] != "expert" and not name.endswith(TABLE)]

    def read_plan(self, unit):
        index = self._index(unit)
        core = self._held(index) if index is not None else [self.inventory[name] for name in self._owned[unit]]
        plan = [sourcing.ReadUnit(f"{unit}/core", tuple(sorted(core, key=lambda e: (e.file, e.offset))), unit)]
        if index is None:
            return plan
        prefix = f"{PREFIX}{index}."
        if self._engram(index):
            plan += [sourcing.ReadUnit(f"{unit}/engram-{number:03d}", (part,), unit, native=True) for number, part in
                     enumerate(self.inventory[prefix + TABLE].parts(TABLE_PART_BYTES))]
        spec = self.expert_groups(unit)
        for start in range(0, 0 if spec is None else spec.count, GROUP_SIZE):
            stop = min(start + GROUP_SIZE, spec.count)
            plan.append(sourcing.ReadUnit(f"{unit}/experts-{start:03d}", tuple(
                self.inventory[prefix + name].rows(start, stop) for name in common.EXPERTS), unit))
        return plan

    # Building one unit from its lease.
    def build(self, unit, tensors, context):
        if unit == "embed":
            return tensors[EMBEDDING].to(context.device, copy=True)
        index = self._index(unit)
        if index is None:
            return None                    # the head and the drafter are copied by the writer
        prefix = f"{PREFIX}{index}."
        w = {name.removeprefix(prefix): value.to(
                context.device, dtype=torch.float32 if value.is_floating_point() else value.dtype, copy=True)
             for name, value in tensors.items()}
        if self._engram(index):
            lookup = tensors[prefix + "engram_layer.lookup_table"]
            ids = torch.cat([reference.engram_rows(tokens, lookup, self.config, index).flatten().unique()
                             for tokens in self.prompts]).unique()
            w[TABLE] = _Rows(ids, self.inventory[prefix + TABLE].shape)
        return _Layer(index, w)

    def gather(self, module, tensors, context):
        for name, value in tensors.items():
            module.w[TABLE].fill(_span(name)[1], value)

    # The forward, in the reference's functions.
    def _entered(self, module, hidden, tokens):
        """The stream the layer's attention reads: with the Engram output where the layer has one."""
        if not self._engram(module.index):
            return hidden
        return hidden + reference.engram(hidden, tokens, module.w, self.config, module.index, round_trip=engram_round_trip)

    def _attend(self, module, stream):
        """``(attention output, its gate into the streams)``."""
        w, c = module.w, self.config
        collapsed, post = reference.hyper(stream, w, "hc_attn_layer", c)
        return reference.attention(reference.norm(collapsed, w["input_layernorm.weight"], c.rms_norm_eps), w, c,
                                   module.index), post

    def _mlp_input(self, module, stream):
        """``(the FFN's or MoE's input, its gate into the streams)``."""
        w, c = module.w, self.config
        collapsed, post = reference.hyper(stream, w, "hc_mlp_layer", c)
        return reference.norm(collapsed, w["post_attention_layernorm.weight"], c.rms_norm_eps), post

    def _forward(self, module, hidden, tokens):
        """One record up to the routed experts: the core inputs by tap, the attention output and, in a routed layer, the
        latent rows and their routes."""
        w, c, taps = module.w, self.config, [tap for tap, _ in self._taps(module.index)]
        with _recording(taps) as seen:
            stream = self._entered(module, hidden, tokens)
            attention, post = self._attend(module, stream)
            x, _ = self._mlp_input(module, post * attention.unsqueeze(1) + stream)
            record = dict(attention=attention)
            if self._routed(module.index):
                reference.dense(x, w, SHARED)
                record.update(normalized=reference.project(x, w, "mlp.routed_expert_down_proj"),
                              routes=reference.routing(x, w, c))
            else:
                reference.dense(x, w, "mlp.")
        return dict(record, taps=seen)

    def _prompts(self, context):
        return (ids.to(context.device) for ids in self.prompts)

    def stages(self, module, context):
        if not isinstance(module, _Layer):
            return
        device, taps, routes = context.device, self._taps(module.index), []
        prefix, routed = f"{PREFIX}{module.index}.", self._routed(module.index)
        kept = context.routed_inputs() if routed else context.scratch("mlp")
        # The held-out records' forward has no accumulator: their core inputs go to disk.
        inputs = None if context.hessian is not None else context.scratch("core-inputs")
        hessians = {} if inputs is not None else {
            tap: context.hessian(module.w[tap + ".weight"].shape[1]) for tap, _ in taps}
        items = ((state["hidden"], ids) for (_, state), ids in
                 zip(context.edge("hidden"), self._prompts(context), strict=True))
        with (calibrate.HessianFeed(hessians, device) if hessians else contextlib.nullcontext() as feed,
              contextlib.closing(calibrate.ordered_streams(lambda item: self._forward(module, *item), items,
                                                           device)) as records):
            for record in records:
                seen = {tap: _fresh(rows) for tap, rows in record.pop("taps").items()}
                if inputs is None:
                    feed.add(seen)
                else:
                    inputs.append(seen)
                if routed:
                    routes.append(record.pop("routes"))
                kept.append(record)
                del record, seen
        kept.complete()
        if device.type == "cuda":
            torch.cuda.empty_cache()           # the encodes and the routed sum take the attention's place
        context.state.update(kept=kept, routes=routes)
        if inputs is not None:
            inputs.complete()
        for tap, readers in taps:
            weights = {prefix + leaf: module.w[leaf + ".weight"] for leaf in readers}
            if inputs is None:
                yield calibrate.Capture(modules=weights, widths=self.core_widths, hessian=hessians.pop(tap))
            else:
                yield calibrate.Capture(modules=weights, widths=self.core_widths, rows=lambda tap=tap: (
                    record[tap] for _, record in inputs.records(tap, device=device)))
        if inputs is not None:
            shutil.rmtree(inputs.directory)

    def late_stages(self, module, context, combined):
        """``routed_expert_up_proj`` reads the routed sum."""
        yield calibrate.Capture(modules={f"{PREFIX}{module.index}.{UP}": module.w[UP + ".weight"]}, widths=self.core_widths,
                                rows=lambda: iter(combined.split([ids.numel() for ids in self.prompts])))

    def expert_groups(self, unit):
        if not self._routed(self._index(unit)):
            return None
        c = self.config
        return calibrate.ExpertSpec(
            count=c.n_routed_experts, top_k=c.num_experts_per_tok, width=self.latent, group_size=GROUP_SIZE,
            stages=EXPERT_STAGES, bits=self.expert_bits, input_dtype=torch.float32, chunk_rows=CHUNK_ROWS)

    def routes(self, module, context):
        """The latent rows with the reference's top-k and routing weights, from the recording forward."""
        routes = context.state.pop("routes")
        routes.reverse()
        for _, record in context.state["kept"].records("normalized", device=context.device):
            yield record["normalized"], *routes.pop()

    def expert_math(self, module, context):
        c = self.config
        return _Experts(f"{PREFIX}{self._index(context.unit)}.", self.latent, c.moe_intermediate_size, c.swiglu_limit,
                        context.device)

    def finish(self, module, context, combined, bank):
        c = self.config
        if context.unit == "embed":
            for ids in self._prompts(context):
                yield dict(hidden=F.embedding(ids, module).float()[:, None].expand(-1, c.hc_mult, -1).contiguous())
            return
        if not isinstance(module, _Layer):
            return
        w, offset = module.w, 0
        for (_, state), (_, kept), ids in zip(context.edge("hidden"), context.state["kept"].records(
                "attention", device=context.device), self._prompts(context), strict=True):
            stream = self._entered(module, state["hidden"], ids)
            _, post = reference.hyper(stream, w, "hc_attn_layer", c)
            stream = post * kept["attention"].unsqueeze(1) + stream
            x, post = self._mlp_input(module, stream)
            if combined is None:
                output = reference.feed_forward(x, w, c, module.index)
            else:
                routed = combined.narrow(0, offset, len(ids))
                offset += len(ids)
                output = reference.norm(reference.project(routed, w, UP) + reference.dense(x, w, SHARED),
                                        w["mlp.combine_output_norm.weight"], c.rms_norm_eps)
            yield dict(hidden=post * output.unsqueeze(1) + stream)

    # The layer probe's reference forward and the held-out records.
    @property
    def reference_tokens(self):
        """Past the token budget of the sparse attention by two query blocks: the indexer selects."""
        return self.config.compressed_indexer_candidate_topk + 2 * common.ROWS

    def probes(self, records):
        """Real held-out prompt tails, and one record past the sparse attention's token budget where the panel has one
        (agentic-quant-panel-v2 has none)."""
        rows = [torch.tensor(record["input_ids"][-PROBE_TOKENS:]) for record in records[:PROBES]]
        witness = _joined_windows(records, self.reference_tokens)
        return rows if witness is None else [*rows, torch.tensor(witness[-self.reference_tokens:])]

    def kind(self, unit):
        index = self._index(unit)
        if index is None:
            return None
        attention = "indexed" if self.config.layer_types[index] == common.SPARSE else "sliding"
        return f"{attention}, {'routed' if self._routed(index) else 'dense'}" + (
            ", engram" if self._engram(index) else "")

    def exact(self, unit):
        return self.expert_groups(unit) is None

    def load_experts(self, module, tensors):
        c, device = self.config, module.w["input_layernorm.weight"].device
        for name, value in tensors.items():
            stacked, start, stop = _span(name)
            leaf = stacked.removeprefix(f"{PREFIX}{module.index}.")
            if leaf not in module.w:
                module.w[leaf] = torch.empty((c.n_routed_experts, *value.shape[1:]), dtype=value.dtype, device=device)
            module.w[leaf][start:stop] = value

    def reference(self, unit, module, context):
        """The reference's own ``layer_forward``. Its Engram output is added first, with the same BF16 rounding as the
        pass: the reference rounds in FP32 by default."""
        if not isinstance(module, _Layer):
            return None
        plain = replace(self.config, text=dict(self.config.text, engram_layer_ids=()))
        return (dict(hidden=reference.layer_forward(self._entered(module, state["hidden"], ids), ids, module.w, plain,
                                                    module.index))
                for (_, state), ids in zip(context.edge("hidden"), self._prompts(context), strict=True))

    def act_limits(self, module, context, scale=None):
        """Scale the MLP input, through its norm's weight, by doublings until the routed experts' SwiGLU limit acts on the
        probe's input. Returns the scale; with ``scale`` only applies it. The experts are loaded."""
        w, c, name = module.w, self.config, "post_attention_layernorm.weight"
        if not self._routed(module.index):
            return 1.0
        weight = w[name]
        if scale is not None:
            w[name] = weight * scale
            return scale
        hidden, ids = next(iter(context.edge("hidden")))[1]["hidden"], next(self._prompts(context))
        stream = self._entered(module, hidden, ids)
        attention, post = self._attend(module, stream)
        stream = post * attention.unsqueeze(1) + stream
        for doubling in range(LIMIT_DOUBLINGS + 1):
            w[name] = weight * 2.0 ** doubling
            x, _ = self._mlp_input(module, stream)
            latent, routes = reference.project(x, w, "mlp.routed_expert_down_proj"), reference.routing(x, w, c)[0]
            for expert in routes.unique().tolist():
                rows = latent[(routes == expert).any(1)]
                gate, up = reference.linear(rows, w[GATE_UP][expert].float()).chunk(2, dim=-1)
                if bool((gate > c.swiglu_limit).any()) and bool((up.abs() > c.swiglu_limit).any()):
                    return 2.0 ** doubling
        raise ValueError(f"{context.unit}: the probe could not make the SwiGLU limit act")

    # Package metadata: only the EXL3 writer asks for these, and it takes no single-core recipe of this family.
    def view_config(self, view, config, index):
        raise ValueError("Hy4-flash is quantized as a FITQ 2.0 package only")

    def expert_patterns(self):
        raise ValueError("Hy4-flash is quantized as a FITQ 2.0 package only")
