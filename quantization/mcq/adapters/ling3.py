"""Ling-3.2-flash: a plain EXL3 package from the official FP8 release (D1).

Only the routed experts of the decoder's MoE layers are quantized. Everything else is kept byte
for byte: the FP8 core with its 128x128 block scales, the whole MTP layer (its experts and their
scales included), and the BF16 embeddings, head, routers, vision tower and projector. A routed
expert's FP8 block scales are read with its weight for the calibration forward and never stored.
An MC recipe (any core width) is refused.

No vendor module can be imported for this family (the upstream modeling file is remote code), so
the inventory is audited against the exact tensor contract derived from ``config.json`` and the
block arithmetic is ``ling3_ops``: FP32, formula for formula the L1 reference (#497), with its
numerical switches (``Adapter.numerics``) frozen by L1b (#514).

Units, in causal order: ``embed`` (embedding, vision tower, projector), ``layer-00`` ..
``layer-NN`` (decoder layers), ``head`` (final norm and vocabulary head) and ``layer-<N+1>``
(the MTP layer). ``head`` and the MTP layer are copied only: nothing in them is calibrated, so
they compute nothing and write an empty boundary.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re

import torch
import torch.nn.functional as F

from .. import calibrate, encode, grouped, kda, ling3_ops as ops, source as sourcing
from ..fork import REPOSITORY
from . import Module

PREFIX = "model.layers."
EMBEDDING, NORM, HEAD = "model.word_embeddings.weight", "model.norm.weight", "lm_head.weight"
VISUAL, PROJECTOR = "model.visual.", ("linear_proj.0", "linear_proj.2")
PARTS = ("gate_proj", "up_proj", "down_proj")
EXPERT_STAGES = (("gate_proj", "up_proj"), ("down_proj",))
SCALE = sourcing.FP8_SCALE_SUFFIX
GROUP_SIZE = 16                                # experts per read unit: orchestration, not numerics
CHUNK_ROWS = 2048
PROBE_TOKENS = 256
PROBES = 6
REFERENCE_BAR = 1e-9                           # FP32 on both sides: only the routed sum's order differs
CLAMP_PROBE_TOKENS = 32                        # rows of one standalone clamped-layer probe
CLAMP_PROBE_DOUBLINGS = 24
ASSETS = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja",
          "generation_config.json", "preprocessor_config.json")
# How the panel is rendered for this family: thinking on, as chat_template.jinja defaults (D4).
CHAT = dict(tokenize=True, add_generation_prompt=True, return_dict=False, padding=False, truncation=False,
            enable_thinking=True)
ORIGINAL_CORE_DTYPE = "F8_E4M3"
_EXPERT = re.compile(r"mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight(?:_scale_inv)?")


def _projection(add, c, module, out_features, in_features):
    if c.fp8_module(module):
        add(module + ".weight", out_features, in_features, dtype="F8_E4M3")
        add(module + ".weight" + SCALE, -(-out_features // ops.FP8_BLOCK), -(-in_features // ops.FP8_BLOCK),
            dtype="F32")
    else:
        add(module + ".weight", out_features, in_features)


def _mlp_contract(add, c, prefix, intermediate):
    _projection(add, c, prefix + "gate_proj", intermediate, c.hidden_size)
    _projection(add, c, prefix + "up_proj", intermediate, c.hidden_size)
    _projection(add, c, prefix + "down_proj", c.hidden_size, intermediate)


def tensor_contract(c, index=None):
    """Exact names -> (shape, stored dtype) of the outer text tensors (``index=None``) or of one
    layer; ``index == num_hidden_layers`` is the MTP layer."""
    items = {}

    def add(name, *shape, dtype="BF16"):
        items[name] = (tuple(shape), dtype)

    h, heads = c.hidden_size, c.num_attention_heads
    if index is None:
        add(EMBEDDING, c.vocab_size, h)
        add(NORM, h)
        add(HEAD, c.vocab_size, h)
        return items
    p = f"{PREFIX}{index}."
    add(p + "input_layernorm.weight", h)
    add(p + "post_attention_layernorm.weight", h)
    if index == c.num_hidden_layers:
        for name in ("enorm", "hnorm", "final_layernorm"):
            add(p + name + ".weight", h)
        _projection(add, c, p + "eh_proj", h, 2 * h)
    a = p + "attention."
    if c.is_mla(index):
        _projection(add, c, a + "q_a_proj", c.q_lora_rank, h)
        add(a + "q_a_layernorm.weight", c.q_lora_rank)
        _projection(add, c, a + "q_b_proj", heads * c.qk_head_dim, c.q_lora_rank)
        _projection(add, c, a + "kv_a_proj_with_mqa", c.kv_lora_rank + c.qk_rope_head_dim, h)
        add(a + "kv_a_layernorm.weight", c.kv_lora_rank)
        _projection(add, c, a + "kv_b_proj", heads * (c.qk_nope_head_dim + c.v_head_dim), c.kv_lora_rank)
        _projection(add, c, a + "g_proj", heads, h)
        _projection(add, c, a + "dense", h, heads * c.v_head_dim)
    else:
        width = heads * c.head_dim
        for name in ("q_proj", "k_proj", "v_proj", "f_proj", "g_proj"):
            _projection(add, c, a + name, width, h)
        for name in ("q_conv1d", "k_conv1d", "v_conv1d"):
            add(a + name + ".weight", width, 1, c.short_conv_kernel_size)
        add(a + "A_log", heads, dtype="F32")
        add(a + "dt_bias", width, dtype="F32")
        _projection(add, c, a + "b_proj", heads, h)
        add(a + "o_norm.weight", c.head_dim)
        _projection(add, c, a + "o_proj", h, width)
    if not c.is_moe(index):
        _mlp_contract(add, c, p + "mlp.", c.intermediate_size)
        return items
    _projection(add, c, p + "mlp.gate", c.num_experts, h)
    add(p + "mlp.gate.expert_bias", c.num_experts, dtype="F32")
    _mlp_contract(add, c, p + "mlp.shared_experts.", c.moe_shared_expert_intermediate_size * c.num_shared_experts)
    for expert in range(c.num_experts):
        _mlp_contract(add, c, f"{p}mlp.experts.{expert}.", c.moe_intermediate_size)
    return items


def vision_contract(c):
    """Exact names -> (shape, dtype) of the Qwen3-VL tower (norm-only merger) and the projector."""
    v, h = c.vision, c.vision["hidden_size"]
    merge, patch = v["spatial_merge_size"], v["patch_size"]
    items = {
        VISUAL + "patch_embed.proj.weight": (h, v["in_channels"], v["temporal_patch_size"], patch, patch),
        VISUAL + "patch_embed.proj.bias": (h,),
        VISUAL + "pos_embed.weight": (v["num_position_embeddings"], h),
        VISUAL + "merger.norm.weight": (h,),
        VISUAL + "merger.norm.bias": (h,),
        PROJECTOR[0] + ".weight": (c.hidden_size, h * merge * merge),
        PROJECTOR[0] + ".bias": (c.hidden_size,),
        PROJECTOR[1] + ".weight": (c.hidden_size, c.hidden_size),
        PROJECTOR[1] + ".bias": (c.hidden_size,),
    }
    for block in range(v["depth"]):
        b, inter = f"{VISUAL}blocks.{block}.", v["intermediate_size"]
        items.update({b + "norm1.weight": (h,), b + "norm1.bias": (h,), b + "norm2.weight": (h,),
                      b + "norm2.bias": (h,), b + "attn.qkv.weight": (3 * h, h), b + "attn.qkv.bias": (3 * h,),
                      b + "attn.proj.weight": (h, h), b + "attn.proj.bias": (h,),
                      b + "mlp.linear_fc1.weight": (inter, h), b + "mlp.linear_fc1.bias": (inter,),
                      b + "mlp.linear_fc2.weight": (h, inter), b + "mlp.linear_fc2.bias": (h,)})
    return {name: (shape, "BF16") for name, shape in items.items()}


@dataclass
class _Block:
    """One decoder layer for the calibration forward: its FP32 core weights on the device and,
    for the reference forward only, its routed experts as stored (FP8 with their scales)."""
    index: int
    w: dict
    stored: dict = field(default_factory=dict)

    def expert(self, expert):
        prefix = f"mlp.experts.{expert}."
        return tuple(sourcing.dequantized(self.stored, f"{prefix}{part}.weight") for part in PARTS)


class _Workspace:
    """One worker's FP32 SwiGLU buffers, shared by fitting, replay and held-out rows."""

    def __init__(self, width, intermediate, device, rows=CHUNK_ROWS):
        def bank(features):
            return torch.empty((rows, features), dtype=torch.float32, device=device)
        self.fused, self.activated, self.scaled = bank(intermediate * 2), bank(intermediate), bank(intermediate)
        self.outputs = bank(width)
        self._gate = self._gate_up = self._down = self._down_f32 = None

    def activate(self, chunk, weights, limit):
        if self._gate is not weights["gate_proj"]:
            # One fused GEMM per chunk; the source weights are widened once per expert.
            self._gate_up = torch.cat((weights["gate_proj"], weights["up_proj"]), dim=0).float()
            self._gate = weights["gate_proj"]
        count = len(chunk)
        fused = self.fused[:count]
        torch.mm(chunk, self._gate_up.T, out=fused)
        gate, up = fused.chunk(2, dim=-1)
        # The deployed order: SiLU first, then the limit on both factors.
        F.silu(gate, inplace=True)
        if limit is not None:
            gate.clamp_(max=limit)
            up.clamp_(min=-limit, max=limit)
        torch.mul(gate, up, out=self.activated[:count])
        return self.activated[:count]

    def down(self, weights):
        if self._down is not weights["down_proj"]:
            self._down_f32, self._down = weights["down_proj"].float(), weights["down_proj"]
        return self._down_f32


class _Experts:
    """Ling expert arithmetic: ``gate_proj`` and ``up_proj`` share the input, ``down_proj`` sees SwiGLU."""

    def __init__(self, prefix, width, intermediate, limit, device):
        self.prefix, self.width, self.intermediate, self.limit = prefix, width, intermediate, limit
        self.device = device

    def workspace(self, device):
        return _Workspace(self.width, self.intermediate, device)

    def name(self, expert, part):
        return f"{self.prefix}mlp.experts.{expert}.{part}"

    def weights(self, tensors, expert):
        """The FP32 value of the expert's FP8 projections: what EXL3 encodes and held-out rows compare.
        The stored bytes go to the device and are widened there."""
        return {part: sourcing.dequantized(tensors, self.name(expert, part) + ".weight", device=self.device)
                for part in PARTS}

    def capture(self, stage, chunk, weights, gamma, workspace):
        if stage == 0:
            return chunk
        # The linear down output is route weighted. Its Hessian observations carry the same
        # weight, including the hypothetical candidate routes of low-row recovery.
        activation = workspace.activate(chunk, weights, self.limit)
        scaled = workspace.scaled[:len(chunk)]
        torch.mul(activation, gamma[:, None], out=scaled)
        return scaled

    def down_input(self, chunk, weights, workspace):
        return workspace.activate(chunk, weights, self.limit)

    def down(self, activation, weights, workspace):
        out = workspace.outputs[:len(activation)]
        torch.mm(activation, workspace.down(weights).T, out=out)
        return out

    def forward(self, chunk, weights, workspace):
        return self.down(self.down_input(chunk, weights, workspace), weights, workspace)


class Adapter:
    name = "ling3"
    assets = ASSETS
    chat = CHAT
    original_core_dtype = ORIGINAL_CORE_DTYPE
    reference_bar = REFERENCE_BAR
    whole_documents = False             # windowed calibration only (see _template.Adapter.whole_documents)
    split_inputs = None                 # undeclared: FITQ rotation stays 128 (see _template.Adapter.split_inputs)
    numerics = ops.Numerics()
    """The L1b-frozen switches of the calibration forward; part of the numeric identity."""
    candidate_gamma_contract = grouped.CANDIDATE_GAMMA_CONTRACT
    """How low-row recovery picks candidates for this group-limited router; the writer records it
    with every expert's selection, and it is part of the numeric identity."""

    @property
    def numeric_files(self):
        """This file, the block arithmetic, the grouped recovery, the chunked KDA with the pinned
        vendor function it runs, and the FP8 dequantization."""
        return (__file__, ops.__file__, grouped.__file__, kda.__file__, sourcing.__file__,
                self._vendor_module().__file__)

    @staticmethod
    def _vendor_module():
        from transformers.models.glm5_next import modeling_glm5_next
        return modeling_glm5_next

    def pins(self):
        """The pinned Transformers source whose chunked KDA ``kda.chunk_kda`` runs, and the numerical
        switches. Part of the numeric identity; an import from anywhere else is refused."""
        lock = json.loads((REPOSITORY / "third_party/transformers.lock.json").read_text())
        tree = (REPOSITORY / "third_party/transformers").resolve()
        module = self._vendor_module()
        if not Path(module.__file__).resolve().is_relative_to(tree):
            raise ValueError(f"{module.__name__} is not imported from the pinned Transformers source")
        return dict(transformers=dict(revision=lock["revision"], source_tree_sha256=lock["source_tree_sha256"]),
                    numerics=self.numerics.as_dict(), candidate_gamma_contract=self.candidate_gamma_contract)

    def __init__(self, source, prompts, *, core_widths=(), expert_bits=4, units=None):
        """``prompts`` are the calibration token rows in corpus order; ``units`` restricts the pass
        (a pilot's leading layers, or the preflight's representative ones)."""
        self.source, self.inventory = source, source.inventory()
        self.document = json.loads((source.snapshot / "config.json").read_text())
        self.config = c = ops.Geometry(self.document)
        if tuple(core_widths):
            raise ValueError("Ling-3.2-flash is a plain package: its FP8 core is kept native "
                             "(core_widths must be empty)")
        self.core_widths, self.expert_bits = (), expert_bits
        self.layers, self.width = c.num_hidden_layers, c.hidden_size
        self.prompts = [ids.reshape(-1).to(torch.int64) for ids in prompts]
        self._all = ["embed", *[self._unit(i) for i in range(self.layers)], "head", self._unit(self.layers)]
        self._units = list(self._all if units is None else units)
        if not self._units or self._units != self._all[:len(self._units)]:
            # A sparse subset would feed a layer the wrong boundary, and a preflight prefix built
            # from it would run units outside the scope.
            raise ValueError(f"units must be a causal prefix of the checkpoint's units, starting at the "
                             f"embedding with no unit skipped: {self._units[:6]}")
        self._roles, self._owned = self._assign_roles()

    # The layer graph.
    @staticmethod
    def _unit(index):
        return f"layer-{index:02d}"

    def _index(self, unit):
        return int(unit.removeprefix("layer-")) if unit.startswith("layer-") else None

    def _routed(self, index):
        """Decoder MoE layers. The MTP layer's experts stay native."""
        return index is not None and index < self.layers and self.config.is_moe(index)

    def units(self):
        return list(self._units)

    @property
    def complete(self):
        """Whether this pass covers the whole checkpoint: only then is there a package."""
        return self._units == self._all

    def tokens(self, unit):
        return sum(ids.numel() for ids in self.prompts)

    def modules(self, unit):
        """The routed experts of a decoder MoE layer, ascending, each in ``PARTS`` order."""
        index = self._index(unit)
        if not self._routed(index):
            return []
        prefix = f"{PREFIX}{index}.mlp.experts."
        return [self._module(f"{prefix}{expert}.{part}") for expert in range(self.config.num_experts)
                for part in PARTS]

    def _module(self, name):
        extent, scale = self.inventory.get(name + ".weight"), self.inventory.get(name + ".weight" + SCALE)
        if (extent is None or scale is None or extent.dtype != "F8_E4M3" or len(extent.shape) != 2
                or extent.shape[1] % 128):
            raise ValueError(f"missing or unreviewed routed projection: {name}")
        return Module(name, extent.shape[1], extent.shape[0], (self.expert_bits,), True)

    # Audit: every source tensor gets exactly one role and one owning unit.
    def _assign_roles(self):
        roles, owned = {}, {unit: [] for unit in self._all}
        for name in self.inventory:
            role, unit = "native", None
            if name == EMBEDDING or name.startswith((VISUAL, PROJECTOR[0] + ".", PROJECTOR[1] + ".")):
                unit = "embed"
            elif name in (NORM, HEAD):
                unit = "head"
            elif name.startswith(PREFIX):
                index, _, leaf = name.removeprefix(PREFIX).partition(".")
                if not index.isdigit() or int(index) > self.layers:
                    raise ValueError(f"source tensor outside the layer schedule: {name}")
                unit = self._unit(int(index))
                if self._routed(int(index)) and _EXPERT.fullmatch(leaf):
                    role = "expert"
            if unit is None:
                raise ValueError(f"source tensor has no role: {name}")
            roles[name] = role
            owned[unit].append(name)
        return roles, owned

    def role(self, name):
        """``expert`` (a routed projection or its FP8 scales: quantized, the scales dropped) or
        ``native`` (kept byte for byte). A plain package has no ``core`` role."""
        return self._roles[name]

    def audit(self):
        """Fail-closed inventory: every tensor has a role, and names, shapes and stored dtypes are
        exactly the contract ``config.json`` implies (text layers, MTP layer, vision, projector)."""
        c = self.config
        expected = {**tensor_contract(c), **vision_contract(c)}
        for index in range(self.layers + 1):
            expected.update(tensor_contract(c, index))
        actual = {name: (tuple(extent.shape), extent.dtype) for name, extent in self.inventory.items()}
        if actual != expected:
            wrong = sorted(name for name in actual.keys() & expected.keys() if actual[name] != expected[name])
            raise ValueError(f"source tensors differ from the Ling-3.2-flash contract: "
                             f"missing={sorted(expected.keys() - actual.keys())[:4]} "
                             f"extra={sorted(actual.keys() - expected.keys())[:4]} differs={wrong[:4]}")
        counts, sizes = {}, {}
        for name, role in self._roles.items():
            counts[role] = counts.get(role, 0) + 1
            sizes[role] = sizes.get(role, 0) + self.inventory[name].nbytes
        return dict(adapter=self.name, layers=self.layers, mtp_layer=self.layers, units=len(self._all),
                    tensors=counts, source_bytes=sizes, prompts=len(self.prompts),
                    tokens=sum(ids.numel() for ids in self.prompts), numerics=self.numerics.as_dict())

    def working_set(self, workers):
        """Peak owners by name, from geometry: device bytes of a routed layer and local disk bytes."""
        c, tokens, width = self.config, self.tokens("embed"), self.width
        intermediate = c.moe_intermediate_size
        widen = {"F8_E4M3": 4, "BF16": 2, "F32": 1}        # a layer's core is held in FP32
        core = max((sum(widen[self.inventory[name].dtype] * self.inventory[name].nbytes
                        for name in self._owned[unit] if self._roles[name] == "native" and not name.endswith(SCALE))
                    for unit in self._units if unit.startswith("layer-") and self._index(unit) < self.layers),
                   default=0)
        chunk = CHUNK_ROWS * 4 * (2 * width + 4 * intermediate)
        trellis = 2 * 4 * width * intermediate + 4 * 8 * width * width
        device = dict(input_bank=tokens * width * 4, output_sum=tokens * width * 4,
                      routes=tokens * 2 * c.num_experts_per_tok * (4 + 8 + 8 + 8 + 4 + 4),
                      core=core, weights=workers * GROUP_SIZE * 3 * width * intermediate * 4,
                      hessians=workers * width * width * 16, workspace=(workers + 1) * chunk + workers * trellis)
        return dict(device=device, disk=dict(edge=2 * tokens * width * 4, scratch=tokens * width * 4))

    # Reading.
    def read_plan(self, unit):
        core = sorted((self.inventory[name] for name in self._owned[unit] if self._roles[name] != "expert"),
                      key=lambda extent: (extent.file, extent.offset))
        plan = [sourcing.ReadUnit(f"{unit}/core", tuple(core), unit)]
        spec = self.expert_groups(unit)
        if spec is not None:
            prefix = f"{PREFIX}{self._index(unit)}.mlp.experts."
            for start in range(0, spec.count, spec.group_size):
                extents = tuple(self.inventory[f"{prefix}{expert}.{part}.weight{leaf}"]
                                for expert in range(start, min(start + spec.group_size, spec.count))
                                for part in PARTS for leaf in ("", SCALE))
                plan.append(sourcing.ReadUnit(f"{unit}/experts-{start:03d}", extents, unit))
        return plan

    # Building one unit from its lease.
    def build(self, unit, tensors, context):
        index = self._index(unit)
        if unit == "embed":
            return tensors[EMBEDDING].to(context.device, copy=True)
        if index is None or index == self.layers:
            return None                    # head and MTP: copied by the writer, nothing computed
        prefix = f"{PREFIX}{index}."
        return _Block(index, {name.removeprefix(prefix): sourcing.dequantized(tensors, name, device=context.device)
                              for name in tensors if not name.endswith(SCALE)})

    # Calibration, in causal order.
    def stages(self, module, context):
        """A plain package fits no core projection: this only runs the attention half of the layer
        and keeps its residual stream for the routes and the next boundary."""
        if isinstance(module, _Block):
            attended = context.scratch("attended")
            for _, state in context.edge("hidden"):
                attended.append(dict(residual=ops.attend(state["hidden"], module.w, self.config, module.index,
                                                         self.numerics)))
            attended.complete()
            context.state["attended"] = attended
        yield from ()

    def expert_groups(self, unit):
        if not self._routed(self._index(unit)):
            return None
        c = self.config
        return calibrate.ExpertSpec(
            count=c.num_experts, top_k=c.num_experts_per_tok, width=self.width, group_size=GROUP_SIZE,
            stages=EXPERT_STAGES, bits=self.expert_bits, input_dtype=torch.float32, chunk_rows=CHUNK_ROWS)

    def _residuals(self, module, context):
        """(residual stream after attention, the MLP input) per prompt, in corpus order."""
        for _, record in context.state["attended"].records("residual", device=context.device):
            yield record["residual"], ops.mlp_input(record["residual"], module.w, self.config)

    def routes(self, module, context):
        """The native group-limited top-k, then candidates from the token's own eligible groups."""
        c = self.config
        for _, x in self._residuals(module, context):
            scores, choice, ids, gamma = ops.route(x, module.w, c)
            near, near_gamma = grouped.grouped_candidate_routes(
                scores, choice, ids, groups=c.n_group, topk_group=c.topk_group, group_top=ops.GROUP_TOP,
                norm_topk_prob=True, scale=c.routed_scaling_factor)
            yield x, ids, gamma, near, near_gamma

    def expert_math(self, module, context):
        index, c = self._index(context.unit), self.config
        return _Experts(f"{PREFIX}{index}.", self.width, c.moe_intermediate_size,
                        c.swiglu_limits(index, self.numerics.swiglu_limit)[0], context.device)

    def finish(self, module, context, combined, bank):
        if context.unit == "embed":
            for ids in self.prompts:
                yield dict(hidden=F.embedding(ids.to(context.device), module).float())
            return
        if not isinstance(module, _Block):
            return
        c, offset = self.config, 0
        shared_limit = c.swiglu_limits(module.index, self.numerics.swiglu_limit)[1]
        for residual, x in self._residuals(module, context):
            if combined is None:
                output = ops.mlp(x, module.w, "mlp.")
            else:
                # The shared expert is added to the routed sum unscaled, then the residual.
                output = combined.narrow(0, offset, len(x)) + ops.mlp(x, module.w, "mlp.shared_experts.",
                                                                      shared_limit)
                offset += len(x)
            yield dict(hidden=residual + output)

    # Package metadata.
    def expert_patterns(self):
        """One anchored pattern for every routed expert projection of the pass."""
        layers = [self._index(unit) for unit in self._units if self.expert_groups(unit) is not None]
        if not layers:
            return []
        experts = "|".join(map(str, range(self.config.num_experts)))
        return [rf"^model\.layers\.(?:{'|'.join(map(str, layers))})\.mlp\.experts"
                rf"\.(?:{experts})\.(?:{'|'.join(PARTS)})$"]

    def view_config(self, view, config, index):
        """The source declares its FP8 quantization at the top level only; the writer keeps it as
        ``native_quantization_config``. There is nothing family-specific to add."""
        if view != "plain":
            raise ValueError("Ling-3.2-flash has no MC views")
        return config

    # Reference-forward preflight and held-out probes.
    def probes(self, records):
        """Real held-out prompt tails, each several KDA chunks long."""
        return [torch.tensor(record["input_ids"][-PROBE_TOKENS:]) for record in records[:PROBES]]

    def preflight_units(self):
        """The shortest causal prefix, inside this pass's own units, that reaches every layer kind
        found there: attention, dense or routed MLP, and which SwiGLU limits (routed, shared) act
        under the numerics in force. ``head`` and the MTP layer compute nothing and are left out.

        For the whole checkpoint that prefix runs through the first clamped layer of each attention
        kind (late in the release: nearly the whole decoder), which is the preflight a full run
        starts with. A pilot's prefix stays inside the pilot; ``standalone_checks`` then covers the
        clamped kinds past it."""
        kinds, last = set(), -1          # an embedding-only scope has no layer to represent
        for index in self._decoder_layers():
            if self._kind(index) not in kinds:
                kinds.add(self._kind(index))
                last = index
        return ["embed", *[self._unit(i) for i in range(last + 1)]]

    def _decoder_layers(self):
        return [self._index(unit) for unit in self._units if unit.startswith("layer-") and self._index(unit) < self.layers]

    def _kind(self, index):
        c = self.config
        routed, shared = c.swiglu_limits(index, self.numerics.swiglu_limit) if c.is_moe(index) else (None, None)
        return c.is_mla(index), c.is_moe(index), routed is not None, shared is not None

    def standalone_checks(self, scratch, device):
        """Bounded probes of the clamped layer kinds this pass's preflight prefix does not reach:
        the first decoder layer of each such kind, alone, on its real weights (``_clamp_probe``).
        Empty when the prefix reaches them all."""
        reached = {self._kind(index) for index in self._decoder_layers()}
        rows = []
        for index in range(self.layers):
            kind = self._kind(index)
            if (kind[2] or kind[3]) and kind not in reached:
                reached.add(kind)
                rows.append(self._clamp_probe(index, scratch / self._unit(index), torch.device(device)))
        return rows

    @torch.inference_mode()
    def _clamp_probe(self, index, scratch, device):
        """One clamped MoE layer without its causal input: staged expert math against the reference.

        No boundary exists for a late layer in a pilot, so the MLP input is constructed: seeded
        normal rows, scaled up by doublings until every limit the layer configures provably acts
        (the routed and the shared limit are independent: each configured one is counted on its own
        pre-clamp factors, and the probe fails if a configured limit's count stays zero; a limit
        that is not configured is not probed and reports None). On that one input the staged path (the bank, ``_Experts.forward`` and the
        ordered reduction, plus the shared expert) must meet the reference sum within
        ``reference_bar``, and the limit must change the result. Only the routed experts' read
        groups are read."""
        c, unit = self.config, self._unit(index)
        routed_limit, shared_limit = c.swiglu_limits(index, self.numerics.swiglu_limit)
        if routed_limit is None and shared_limit is None:
            raise ValueError(f"{unit}: the clamped probe needs a configured SwiGLU limit")
        context = calibrate.UnitContext(unit, device, None, None)
        plan = self.read_plan(unit)
        with self.source.open(plan[:1], scratch / "core") as prefetcher, prefetcher.take(plan[0].id) as lease:
            block = self.build(unit, lease.tensors, context)
        w, spec, math = block.w, self.expert_groups(unit), self.expert_math(block, context)
        base = torch.randn((CLAMP_PROBE_TOKENS, self.width), generator=torch.Generator().manual_seed(index)).to(device)

        def active(gate, up, limit):
            return int((F.silu(gate) > limit).sum()) + int((up.abs() > limit).sum())

        loaded, scale = set(), 1.0
        for attempt in range(CLAMP_PROBE_DOUBLINGS + 1):
            x = base * scale
            scores, choice, ids, gamma = ops.route(x, w, c)
            groups = sorted({int(expert) // spec.group_size for expert in ids.unique().tolist()} - loaded)
            if groups:
                units = [plan[1 + group] for group in groups]
                with self.source.open(units, scratch / f"experts-{attempt}") as prefetcher:
                    for group in units:
                        with prefetcher.take(group.id) as lease:
                            self.load_experts(block, lease.tensors)
                loaded.update(groups)
            near, near_gamma = grouped.grouped_candidate_routes(
                scores, choice, ids, groups=c.n_group, topk_group=c.topk_group, group_top=ops.GROUP_TOP,
                norm_topk_prob=True, scale=c.routed_scaling_factor)
            bank = calibrate.ExpertBank(iter([(x, ids, gamma, near, near_gamma)]), tokens=len(x), width=self.width,
                                        experts=spec.count, top_k=spec.top_k, device=device,
                                        input_dtype=spec.input_dtype, minimum=0)
            routed_active = shared_active = None
            if routed_limit is not None:
                routed_active = 0
                for expert in ids.unique().tolist():
                    gate, up, _ = block.expert(expert)
                    rows = x[bank.natural(expert)[0]]
                    routed_active += active(ops.linear(rows, gate), ops.linear(rows, up), routed_limit)
            p = "mlp.shared_experts."
            if shared_limit is not None:
                shared_active = active(ops.linear(x, w[p + "gate_proj.weight"]),
                                       ops.linear(x, w[p + "up_proj.weight"]), shared_limit)
            if routed_active != 0 and shared_active != 0:      # None: that limit is not configured
                break
            scale *= 2.0
        else:
            raise ValueError(f"{unit}: the clamped probe could not make every configured SwiGLU limit act "
                             f"(clamp-active counts: routed {routed_active}, shared {shared_active})")
        buffers, workspace = encode.GatherBuffers.allocate(spec, device), math.workspace(device)

        def staged(expert, rows):
            if len(rows):
                restored = dict(zip(PARTS, block.expert(expert)))
                for chunk in bank.chunks(rows, buffers.gather, native_buffer=buffers.native):
                    yield math.forward(chunk, restored, workspace)
        ours = bank.combine(staged) + ops.mlp(x, w, p, shared_limit)
        reference = ops.routed_experts(x, ids, gamma, block.expert, c, routed_limit) + ops.mlp(x, w, p, shared_limit)
        unclamped = ops.routed_experts(x, ids, gamma, block.expert, c, None) + ops.mlp(x, w, p, None)

        def nmse(actual, expected):
            expected = expected.double()
            return float((actual.double() - expected).square().sum() / expected.square().sum().clamp_min(1e-300))
        error, effect = nmse(ours, reference), nmse(unclamped, reference)
        if not bool(torch.isfinite(ours).all()) or not error <= self.reference_bar:
            raise ValueError(f"{unit}: the clamped probe's staged path differs from the reference: NMSE {error:.3e}")
        if not effect > 0:
            raise ValueError(f"{unit}: the SwiGLU limit did not change the clamped probe's output")
        return dict(unit=unit, kind="mla" if c.is_mla(index) else "kda", tokens=len(x), input_scale=scale,
                    routed_clamp_active=routed_active, shared_clamp_active=shared_active, nmse=error,
                    bar=self.reference_bar, clamp_effect_nmse=effect, expert_groups_read=len(loaded))

    def exact(self, unit):
        """A dense layer must equal the whole-layer forward bit for bit. A routed layer sums expert
        outputs in a different order, so it is held to ``reference_bar``."""
        return self.expert_groups(unit) is None

    def load_experts(self, module, tensors):
        """Reference only: keep one read unit's experts as stored (FP8 and scales) on the device."""
        prefix = f"{PREFIX}{module.index}."
        device = module.w["input_layernorm.weight"].device
        for name, value in tensors.items():
            module.stored[name.removeprefix(prefix)] = value.to(device, copy=True)

    def reference(self, unit, module, context):
        """The whole-layer forward of ``unit`` for each input record, or None when it computes nothing."""
        if not isinstance(module, _Block):
            return None
        return (dict(hidden=ops.block_forward(state["hidden"], module.w, self.config, module.index, self.numerics,
                                              module.expert))
                for _, state in context.edge("hidden"))
