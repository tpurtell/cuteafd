"""GLM-5.3-Flash: the first MCQ family adapter and the worked example.

Everything GLM Flash specific is here: the layer graph (KDA or MLA attention,
dense or routed MLP, mHC streams), module naming, expert grouping, the bundled
MTP drafter and the vocabulary head. The block arithmetic itself is the pinned
fork's ``utils.glm5_flash_core`` and ``utils.glm5_flash_mtp`` over the pinned
Transformers decoder, as in the ``glm5_flash/mul1_mc`` pipeline this replaces.

Geometry comes from the source ``config.json`` and the safetensors headers, so
the same code runs the published 45-layer checkpoint and a small test snapshot.

Units, in causal order: ``embed`` (embedding and the bundled vision tower),
``layer-00`` .. ``layer-NN`` (target decoder layers), ``head`` (final norm and
vocabulary head; it writes the shifted normalized target hidden boundary) and
``layer-<N+1>`` (the MTP envelope and decoder layer). Original retains the BF16
MTP projections. The compact views and FITQ 2.0 store its block core (attention
and shared experts) at the core bitrate and its routed experts under the expert
allocation (#1079). The envelope projection ``eh_proj`` stays native, BF16 byte
for byte, at every core bitrate (shared role ``mtp_envelope``,
``adapters.NATIVE_ROLES``: TJ, Ask #349; its hidden half is a scaled identity,
diagonal mean 1.78, #1091), as do the envelope norms, the other norms and the
routers.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from .. import calibrate, kda, source as sourcing
from ..fork import REPOSITORY, fork_module
from . import MTP_ENVELOPE as ENVELOPE_ROLE, Module, stays_native
from ._working_set import bf16_swiglu_bytes

PREFIX = "model.language_model."
PARTS = ("gate_proj", "up_proj", "down_proj")
EXPERT_STAGES = (("gate_proj", "up_proj"), ("down_proj",))
KDA, MLA = "linear_attention", "deepseek_sparse_attention"
MTP_ENVELOPE = ("enorm", "hnorm", "eh_proj")   # the MTP input envelope: owned by the MTP unit, all native (the
                                               # norms, and eh_proj by its shared role)
ENVELOPE = "eh_proj"                           # the envelope projection, a leaf of the MTP layer
SHARED_ROLES = {ENVELOPE: ENVELOPE_ROLE}        # by MTP-layer leaf: the MTP layer's index is the config's layer count
GROUP_SIZE = 16                                # experts per read unit: orchestration, not numerics
CHUNK_ROWS = 2048
QUERY_BLOCK = 2048                             # sparse-attention queries per vendor call on a longer record; fixed, as
                                               # which of two pools with tied scores is selected can depend on it
PROBE_TOKENS = 256
PROBES = 6
WITNESS_BUDGETS = 4                            # the long probe's length, in indexer budgets (index_topk)
REFERENCE_BAR = 1e-4
ASSETS = ("LICENSE", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
          "generation_config.json", "processor_config.json")
# How the panel is rendered for this family (panel_corpus does the rest).
CHAT = dict(tokenize=True, add_generation_prompt=True, return_dict=False, padding=False, truncation=False,
            reasoning_effort="max", date_string="2026-11-23")
ORIGINAL_CORE_DTYPE = "BF16"

flash = fork_module("utils.glm5_flash_core")


def _joined_windows(records, cutoff):
    """The first run of consecutive windows (``<source>/wNN``, NN counting up) of one windowed
    held-out record reaching ``cutoff`` tokens, joined. Windows tile the rendered source with no gap
    or overlap, so the run is a real held-out prompt prefix; a windowed corpus has no single record
    longer than its 2,048-token window."""
    run, previous = [], None
    for record in records:
        source, marker, window = record["id"].rpartition("/w")
        key = (source, int(window)) if marker and source and window.isdigit() else None
        if key is None:
            run, previous = [], None
            continue
        if previous is None or key != (previous[0], previous[1] + 1):
            run = []
        run, previous = run + list(record["input_ids"]), key
        if len(run) >= cutoff:
            return run
    return None


def _fresh(value):
    """``value`` contiguous in its own aligned allocation, as a record store hands it back: the Hessian accumulator
    picks its kernel by layout and alignment."""
    if value.is_contiguous() and value.data_ptr() % 256 == 0:
        return value
    return value.clone(memory_format=torch.contiguous_format)


class _LeaseSource(flash.GlmFlashBF16Source):
    """The fork's block materialization, reading one lease's tensors instead of shards."""

    def __init__(self, document, tensors):
        self.document, self.config = document, document["text_config"]
        self.tensors = tensors
        # The fork orders a block's loads by shard; one lease has no shards.
        self.weight_map = dict.fromkeys(tensors, "")

    def tensor(self, name, device="cpu"):
        # Always an owned copy: the leased buffer is refilled after release.
        return self.tensors[name].to(device, copy=True)

    def close(self):
        pass


class _Rows(torch.nn.Module):
    """Stands in for a projection whose rows over the whole record are known: each call returns the next query block's."""

    def __init__(self, projection, x):
        super().__init__()
        self.weight, self.rows, self.start = projection.weight, projection(x), 0

    def forward(self, hidden):
        start, self.start = self.start, self.start + hidden.shape[1]
        return self.rows[:, start:self.start]


def _o_input(block, x, position_ids):
    """The rows that enter ``o_proj`` for one record's normalized attention input ``x``: the vendor's own attention,
    stopped there.

    Linear attention runs over the whole record. Sparse attention takes a record of more than QUERY_BLOCK tokens
    QUERY_BLOCK queries at a time through the vendor's own cache, as its chunked prefill does: each block's queries see
    every earlier key and the indexer pools of the whole prefix, so the selection is the vendor's over the whole
    record, and no [queries, heads, pools] score tensor or [queries, keys] mask is built for a whole document (36K
    tokens: 43 GB of scores). The BF16 projections of ``x`` run once over the whole record: the product's kernel, and
    with it the rounding, depends on the number of rows, and at 2,048 rows the indexer's 32-wide head weights are five
    times less precise. A record of at most QUERY_BLOCK tokens is one vendor call."""
    attention, length = block.self_attn, x.shape[1]
    context = flash.prepare_context(x, position_ids=position_ids)
    if block.block_type == KDA or length <= QUERY_BLOCK:
        return flash.capture_linear_input(attention.o_proj, flash.attention_forward, block, x, context)
    indexer = attention.indexer
    if indexer is None or QUERY_BLOCK % indexer.index_kpool:
        raise ValueError("query blocks need a layer with its own indexer and whole pools per block")
    from transformers.cache_utils import DynamicCache
    cache, rows = DynamicCache(config=attention.config), []
    projections = [(owner, name, getattr(owner, name)) for owner, name in (
        (attention, "q_a_proj"), (attention, "kv_a_proj_with_mqa"), (indexer, "wk"), (indexer, "weights_proj"))]
    try:
        for owner, name, projection in projections:
            setattr(owner, name, _Rows(projection, x))
        for start in range(0, length, QUERY_BLOCK):
            part = slice(start, start + QUERY_BLOCK)
            rows.append(flash.capture_linear_input(
                attention.o_proj, attention, x[:, part], attention_mask=context["attention_mask"][:, part],
                past_key_values=cache))
    finally:
        for owner, name, projection in projections:
            setattr(owner, name, projection)
    return torch.cat(rows, dim=1)


class _Workspace:
    """One worker's native SwiGLU buffers, shared by fitting, replay and held-out rows."""

    def __init__(self, width, intermediate, device, rows=CHUNK_ROWS):
        def bank(features, dtype):
            return torch.empty((rows, features), dtype=dtype, device=device)
        # Stage-0 FP32 gamma-scaled inputs reuse the exact bytes of BF16 inputs + outputs
        # (two disjoint halves); stage 0 never touches inputs/outputs, and stage 1/replay never
        # touch scaled_in.
        self.scaled_in = bank(width, torch.float32)
        io = self.scaled_in.view(torch.bfloat16).view(2, rows, width)
        self.inputs, self.outputs = io[0], io[1]
        self.fused = bank(intermediate * 2, torch.bfloat16)
        self.activated, self.scaled = bank(intermediate, torch.bfloat16), bank(intermediate, torch.float32)
        self._owner = self._gate_up = None

    def activate(self, chunk, weights, limit):
        if self._owner is not weights["gate_proj"]:
            # One fused GEMM per chunk, as the native expert module computes it.
            self._gate_up = torch.cat((weights["gate_proj"], weights["up_proj"]), dim=0)
            self._owner = weights["gate_proj"]
        count = len(chunk)
        inputs, fused = self.inputs[:count], self.fused[:count]
        inputs.copy_(chunk)
        torch.mm(inputs, self._gate_up.T, out=fused)
        gate, up = fused.chunk(2, dim=-1)
        # Native order: clamp before SiLU, then multiply in BF16.
        F.silu(gate.clamp_(max=limit), inplace=True)
        torch.mul(gate, up.clamp_(min=-limit, max=limit), out=self.activated[:count])
        return self.activated[:count]


class _Experts:
    """GLM Flash expert arithmetic: ``gate_proj`` and ``up_proj`` share the input, ``down_proj`` sees SwiGLU."""

    def __init__(self, prefix, width, intermediate, limit):
        self.prefix, self.width, self.intermediate, self.limit = prefix, width, intermediate, limit

    def workspace(self, device):
        return _Workspace(self.width, self.intermediate, device)

    def name(self, expert, part):
        return f"{self.prefix}mlp.experts.{expert}.{part}"

    def weights(self, tensors, expert):
        return {part: tensors[self.name(expert, part) + ".weight"] for part in PARTS}

    def capture(self, stage, chunk, weights, gamma, workspace):
        # All routed-expert stages (gate_proj/up_proj and down_proj) weight observations by native
        # routing weight gamma so H_nat = sum_t g_t^2 x_t x_t^T (recovery passes ones).
        if stage == 0:
            scaled = workspace.scaled_in[:len(chunk)]
            torch.mul(chunk, gamma[:, None], out=scaled)
            return scaled
        activation = workspace.activate(chunk, weights, self.limit)
        scaled = workspace.scaled[:len(chunk)]
        torch.mul(activation, gamma[:, None], out=scaled)
        return scaled

    def down_input(self, chunk, weights, workspace):
        return workspace.activate(chunk, weights, self.limit)

    def down(self, activation, weights, workspace):
        out = workspace.outputs[:len(activation)]
        torch.mm(activation, weights["down_proj"].T, out=out)
        return out

    def forward(self, chunk, weights, workspace):
        return self.down(self.down_input(chunk, weights, workspace), weights, workspace)


class Adapter:
    name = "glm5_flash"
    assets = ASSETS
    chat = CHAT
    original_core_dtype = ORIGINAL_CORE_DTYPE
    reference_bar = REFERENCE_BAR
    # Whole documents: linear attention over the whole record, the indexer's selection in query blocks (``_o_input``).
    whole_documents = True

    @property
    def numeric_files(self):
        """This file, the exact chunked KDA and the vendor implementation it executes, as imported."""
        return (__file__, kda.__file__, *(module.__file__ for module in self._vendor_modules()))

    @staticmethod
    def _vendor_modules():
        from transformers.models.glm5_next import configuration_glm5_next, modeling_glm5_next
        return configuration_glm5_next, modeling_glm5_next

    def pins(self):
        """The pinned Transformers source whose decoder and attention arithmetic this adapter runs.
        Part of the numeric identity; an import from anywhere else is refused."""
        lock = json.loads((REPOSITORY / "third_party/transformers.lock.json").read_text())
        tree = (REPOSITORY / "third_party/transformers").resolve()
        for module in self._vendor_modules():
            if not Path(module.__file__).resolve().is_relative_to(tree):
                raise ValueError(f"{module.__name__} is not imported from the pinned Transformers source")
        return dict(transformers=dict(revision=lock["revision"], source_tree_sha256=lock["source_tree_sha256"]))

    def __init__(self, source, prompts, *, core_widths=(8, 6), expert_bits=4, units=None):
        """``prompts`` are the calibration token rows in corpus order; ``units`` restricts the pass
        (a pilot's leading layers)."""
        self.source, self.inventory = source, source.inventory()
        self.document = json.loads((source.snapshot / "config.json").read_text())
        text = self.config = self.document["text_config"]
        if self.document.get("model_type") != "glm5_next" or self.document.get("quantization_config") \
                or text.get("quantization_config"):
            raise ValueError("expected a native BF16 GLM Flash checkpoint")
        if text.get("qk_rope_head_dim") != 0 or text.get("hc_mult") != 4:
            raise ValueError("unreviewed GLM Flash attention or mHC geometry")
        if (text["n_group"], text["topk_group"], text["num_experts_per_tok"], text["norm_topk_prob"],
                text["routed_scaling_factor"]) != (1, 1, 8, True, 2.5) or text["num_nextn_predict_layers"] != 1:
            raise ValueError("unreviewed GLM Flash router or MTP contract")
        self.layers, self.width = text["num_hidden_layers"], text["hidden_size"]
        self.kinds, self.mlps = list(text["layer_types"]), list(text["mlp_layer_types"])
        if len(self.kinds) != self.layers or len(self.mlps) != self.layers or set(self.kinds) - {KDA, MLA} \
                or set(self.mlps) - {"dense", "sparse"}:
            raise ValueError("unreviewed GLM Flash layer schedule")
        self.core_widths, self.expert_bits = tuple(core_widths), expert_bits
        self.prompts = [ids.reshape(1, -1).to(torch.int64) for ids in prompts]
        self._all = ["embed", *[self._unit(i) for i in range(self.layers)], "head", self._unit(self.layers)]
        self._units = list(self._all if units is None else units)
        if [unit for unit in self._all if unit in self._units] != self._units or self._units[:1] != ["embed"]:
            raise ValueError("units must start at the embedding and keep the causal order")
        if self._unit(self.layers) in self._units and any(ids.numel() < 2 for ids in self.prompts):
            raise ValueError("the MTP drafter pairs each position with the next token: every prompt needs two or more")
        self._roles = self._assign_roles()

    # The layer graph.
    @staticmethod
    def _unit(index):
        return f"layer-{index:02d}"

    def _index(self, unit):
        return int(unit.removeprefix("layer-"))

    def _kind(self, index):
        return MLA if index == self.layers else self.kinds[index]      # the MTP layer is MLA

    def _sparse(self, index):
        return index == self.layers or self.mlps[index] == "sparse"

    def _core_leaves(self, index):
        """A layer's quantized core projections, in the order they are captured and sealed."""
        return [leaf for leaves in self._taps(index).values() for leaf in leaves]

    def _layer_prefix(self, index):
        return f"{PREFIX}layers.{index}."

    def units(self):
        return list(self._units)

    @property
    def complete(self):
        """Whether this pass covers the whole checkpoint: only then is there a package."""
        return self._units == self._all

    def tokens(self, unit):
        # The MTP layer pairs each target with the next token: one row fewer per prompt.
        shift = int(unit == self._unit(self.layers))
        return sum(ids.numel() - shift for ids in self.prompts)

    def modules(self, unit):
        """Every quantized module of ``unit`` in sealing order: core captures, then experts ascending."""
        if unit == "embed":
            return []
        if unit == "head":
            return [self._module("lm_head", self.core_widths)]
        index = self._index(unit)
        prefix = self._layer_prefix(index)
        rows = [self._module(prefix + leaf, self.core_widths) for leaf in self._core_leaves(index)]
        if self._sparse(index):
            rows += [self._module(f"{prefix}mlp.experts.{expert}.{part}", (self.expert_bits,),
                                  expert=True, drafter=index == self.layers)
                     for expert in range(self.config["n_routed_experts"]) for part in PARTS]
        return rows

    def _module(self, name, bits, expert=False, drafter=False):
        extent = self.inventory.get(name + ".weight")
        if extent is None or extent.dtype != "BF16" or len(extent.shape) != 2 or extent.shape[1] % 128:
            raise ValueError(f"missing or unreviewed projection: {name}")
        return Module(name, extent.shape[1], extent.shape[0], tuple(bits), expert, drafter)

    # Audit: every source tensor gets exactly one role and one owning unit.
    def _assign_roles(self):
        roles, owners = {}, {}
        selected = {module.source: module for unit in self._all for module in self.modules(unit)}
        for name in self.inventory:
            if name.startswith("model.visual.") or name == PREFIX + "embed_tokens.weight":
                roles[name], owners[name] = "native", "embed"
            elif name in (PREFIX + "norm.weight", "lm_head.weight"):
                roles[name], owners[name] = "core" if name in selected else "native", "head"
            elif name.startswith(PREFIX + "layers."):
                index, leaf = name.removeprefix(PREFIX + "layers.").split(".", 1)
                if not index.isdigit() or int(index) > self.layers:
                    raise ValueError(f"source tensor outside the layer schedule: {name}")
                owners[name] = self._unit(int(index))
                module = selected.get(name)
                roles[name] = ("native" if module is None else "drafter" if module.drafter
                               else "expert" if module.expert else "core")
            else:
                raise ValueError(f"source tensor has no role: {name}")
        missing = selected.keys() - roles.keys()
        if missing:
            raise ValueError(f"quantized projection is absent from the source: {sorted(missing)[:4]}")
        self._owners = owners
        return roles

    def role(self, name):
        """``core`` (quantized per view), ``drafter`` (MTP experts), ``expert`` (shared) or ``native`` (kept, shared)."""
        return self._roles[name]

    def audit(self):
        """Fail-closed inventory: roles for every tensor, and each layer's native leaves against the
        vendor module's own state (needs the pinned Transformers source)."""
        for index in range(self.layers + 1):
            prefix = self._layer_prefix(index)
            block = self._meta_block(index)
            expected = {prefix + name for key in block.state_dict() if not key.startswith("mlp.experts.")
                        for name in flash.checkpoint_names(key)}
            if index == self.layers:
                expected |= {prefix + leaf + ".weight" for leaf in (*MTP_ENVELOPE, "shared_head.norm")}
            actual = {name for name in self.inventory
                      if name.startswith(prefix) and self._roles[name] not in ("expert", "drafter")}
            if actual != expected:
                raise ValueError(f"layer {index} tensors differ from the vendor module: "
                                 f"missing={sorted(expected - actual)[:4]} extra={sorted(actual - expected)[:4]}")
        self._audit_visual()
        counts, sizes = {}, {}
        for name, role in self._roles.items():
            counts[role] = counts.get(role, 0) + 1
            sizes[role] = sizes.get(role, 0) + self.inventory[name].nbytes
        return dict(adapter=self.name, layers=self.layers, mtp_layer=self.layers, units=len(self._all),
                    tensors=counts, source_bytes=sizes, prompts=len(self.prompts),
                    tokens=sum(ids.numel() for ids in self.prompts))

    def _audit_visual(self):
        """The vision tower is kept natively: its names and shapes must be the vendor module's."""
        from transformers.models.glm5_next.configuration_glm5_next import Glm5NextVisionConfig
        from transformers.models.glm5_next.modeling_glm5_next import Glm5NextVisionModel
        fields = {key: value for key, value in self.document["vision_config"].items() if key != "model_type"}
        with torch.device("meta"):
            tower = Glm5NextVisionModel._from_config(Glm5NextVisionConfig(**fields))
        expected = {"model.visual." + key: tuple(value.shape) for key, value in tower.state_dict().items()}
        actual = {name: tuple(extent.shape) for name, extent in self.inventory.items()
                  if name.startswith("model.visual.")}
        if actual != expected:
            wrong = sorted(name for name in actual.keys() & expected.keys() if actual[name] != expected[name])
            raise ValueError(f"vision tensors differ from the vendor module: "
                             f"missing={sorted(expected.keys() - actual.keys())[:4]} "
                             f"extra={sorted(actual.keys() - expected.keys())[:4]} shape={wrong[:4]}")

    def _routed_core_bytes(self):
        """Largest resident block during expert fitting. The probe visits all kinds even for a pilot."""
        sizes = {unit: 0 for unit in self._all if self.expert_groups(unit) is not None}
        for name, unit in self._owners.items():
            if unit not in sizes or self._roles[name] in ("expert", "drafter") or name.endswith(".shared_head.norm.weight"):
                continue
            # Match GlmFlashBF16Source.materialize_block's keep-in-FP32 policy.
            extent = self.inventory[name]
            widen = extent.dtype == "BF16" and any(key in name for key in (
                "conv1d", "dt_bias", "A_log", "e_score_correction_bias"))
            sizes[unit] += extent.nbytes * (2 if widen else 1)
        return max(sizes.values(), default=0)

    def working_set(self, workers):
        """Peak owners by name, from geometry: device bytes of a routed layer and local disk bytes."""
        tokens, width, streams = self.tokens("embed"), self.width, self.config["hc_mult"]
        intermediate = self.config["moe_intermediate_size"]
        edge = tokens * streams * width * 2
        device = dict(input_bank=tokens * width * 2, output_sum=tokens * width * 4,
                      routes=tokens * 2 * 8 * (4 + 8 + 8 + 8 + 4 + 4),
                      core=self._routed_core_bytes(),
                      **bf16_swiglu_bytes(width, intermediate, workers=workers, group_size=GROUP_SIZE,
                                         chunk_rows=CHUNK_ROWS))
        # A dense layer's attention output and MLP input of every record (a routed one's MLP input is the input bank, and its
        # attention output waits in host memory where that fits); the core Hessians are fed during the forward.
        disk = dict(edge=2 * edge, scratch=2 * tokens * width * 2)
        return dict(device=device, disk=disk, attention=tokens * width * 2)

    # Reading.
    def read_plan(self, unit):
        core = sorted((extent for name, extent in self.inventory.items()
                       if self._owners[name] == unit and self._roles[name] not in ("expert", "drafter")),
                      key=lambda extent: (extent.file, extent.offset))
        if unit == self._unit(self.layers):
            # The MTP input envelope pairs the target's hidden state with the next token's embedding; written once by ``embed``.
            core.append(self.inventory[PREFIX + "embed_tokens.weight"])
        plan = [sourcing.ReadUnit(f"{unit}/core", tuple(core), unit)]
        spec = self.expert_groups(unit)
        if spec is not None:
            prefix = self._layer_prefix(self._index(unit))
            for start in range(0, spec.count, spec.group_size):
                extents = tuple(self.inventory[f"{prefix}mlp.experts.{expert}.{part}.weight"]
                                for expert in range(start, min(start + spec.group_size, spec.count))
                                for part in PARTS)
                plan.append(sourcing.ReadUnit(f"{unit}/experts-{start:03d}", extents, unit,
                                              keep_original=unit == self._unit(self.layers)))
        return plan

    # Building the vendor modules from one lease.
    def _native_config(self, index):
        config = _LeaseSource(self.document, {}).native_config()
        if index < self.layers:
            return config
        # The MTP decoder is one more non-mHC MLA layer with its own full indexer and routed MLP.
        for attribute, kind in (("layer_types", MLA), ("mlp_layer_types", "sparse"), ("indexer_types", "full")):
            setattr(config, attribute, [*getattr(config, attribute), kind])
        config.num_hidden_layers += 1
        return config

    def _meta_block(self, index):
        from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextDecoderLayer
        kda.install()
        config = self._native_config(index)
        with torch.device("meta"):
            if index == self.layers:
                return fork_module("utils.glm5_flash_mtp").FlashMTPDecoder(config, index)
            return Glm5NextTextDecoderLayer(config, index)

    def _norm(self, weight):
        from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextRMSNorm
        norm = Glm5NextTextRMSNorm(self.width, self.config["rms_norm_eps"]).to(weight.device)
        norm.weight = torch.nn.Parameter(weight, requires_grad=False)
        return norm

    def build(self, unit, tensors, context):
        device = context.device
        def owned(name):
            return tensors[name].to(device, copy=True)
        if unit == "embed":
            return SimpleNamespace(embedding=owned(PREFIX + "embed_tokens.weight"))
        if unit == "head":
            return SimpleNamespace(norm=self._norm(owned(PREFIX + "norm.weight")), head=owned("lm_head.weight"))
        index = self._index(unit)
        block = self._meta_block(index)
        _LeaseSource(self.document, tensors).materialize_block(block, index, device)
        if index == self.layers:
            mtp = self._layer_prefix(self.layers)
            block.enorm = self._norm(owned(mtp + "enorm.weight"))
            block.hnorm = self._norm(owned(mtp + "hnorm.weight"))
            eh_proj = torch.nn.Linear(2 * self.width, self.width, bias=False, device="meta")
            eh_proj.weight = torch.nn.Parameter(owned(mtp + "eh_proj.weight"), requires_grad=False)
            block.eh_proj = eh_proj
            # Keep the token embedding on the host outside ``state_dict`` so it never sits beside the expert bank on GPU.
            object.__setattr__(block, "_embedding", tensors[PREFIX + "embed_tokens.weight"].cpu().clone())
        return block

    # Calibration, in causal order.
    def _mlp(self, block):
        """The MLP whose core projections are quantized: the shared experts of a routed layer, else the dense MLP."""
        index = block.layer_idx
        return block.mlp.shared_experts if self._sparse(index) else block.mlp

    def _taps(self, index):
        """A layer's core projections by the input they share, in capture (and sealing) order."""
        mlp = "mlp.shared_experts." if self._sparse(index) else "mlp."
        attention = (dict(x=("q_proj", "k_proj", "v_proj"), o=("o_proj",)) if self._kind(index) == KDA else
                     dict(x=("q_a_proj", "kv_a_proj_with_mqa"), q_b=("q_b_proj",), o=("o_proj",)))
        # A projection whose shared role stays native is no core module and is not tapped.
        tapped = index == self.layers and not stays_native(SHARED_ROLES[ENVELOPE])
        envelope = dict(eh=(ENVELOPE,)) if tapped else {}
        return {**envelope, **{tap: tuple("self_attn." + leaf for leaf in leaves) for tap, leaves in attention.items()},
                "normalized": (mlp + "gate_proj", mlp + "up_proj"), "down": (mlp + "down_proj",)}

    def _mtp_aligned(self, block, state, ids):
        """Aligned MTP inputs from the shifted normalized target hidden state and next-token embeddings."""
        target, positions = state["hidden"], state["position_ids"]
        shifted = ids[:, 1:].contiguous()
        if shifted.shape != target.shape[:2] or positions.shape != target.shape[:2]:
            raise ValueError("Flash MTP requires matching shifted tokens, positions and target hidden states")
        embedded = F.embedding(shifted, block._embedding).to(target.device)
        if embedded.shape != target.shape or embedded.dtype != target.dtype:
            raise ValueError("Flash MTP embedding and target norm geometry differs")
        embedded = torch.where(positions.unsqueeze(-1) == 0, torch.zeros_like(embedded), embedded)
        return dict(target_hidden=target, inputs_embeds=embedded, position_ids=positions)

    def _mtp_envelope(self, block, state, ids):
        aligned = self._mtp_aligned(block, state, ids)
        return torch.cat((block.enorm(aligned["inputs_embeds"]), block.hnorm(aligned["target_hidden"])), dim=-1)

    def _inputs(self, block, state, ids=None):
        """One record's core inputs by tap (``_taps``), in causal order, and its attention output."""
        attention = block.self_attn
        seen = {}
        if block.layer_idx == self.layers:
            envelope = self._mtp_envelope(block, state, ids)
            if "eh" in self._taps(block.layer_idx):
                seen["eh"] = envelope
            hidden = block.eh_proj(envelope)
        else:
            hidden = state["hidden"]
        x = flash.attention_inputs(block, hidden)
        seen["x"] = x
        if block.block_type == MLA:
            seen["q_b"] = attention.q_a_layernorm(attention.q_a_proj(x))
        seen["o"] = _o_input(block, x, state.get("position_ids"))
        seen["attention"] = attention.o_proj(seen["o"])
        seen["normalized"] = flash.attention_finish(block, hidden, seen["attention"])[1]
        seen["down"] = flash.shared_down_input(self._mlp(block), seen["normalized"])
        return seen

    def stages(self, module, context):
        unit, device = context.unit, context.device
        if unit == "embed":
            return
        if unit == "head":
            yield calibrate.Capture(
                modules={"lm_head": module.head}, widths=self.core_widths,
                rows=lambda: (module.norm(record["hidden"].mean(2)) for _, record in context.edge("hidden")))
            return
        block, prefix = module, self._layer_prefix(self._index(unit))
        mtp = block.layer_idx == self.layers
        captures = {tap: {prefix + leaf: flash.module(block, leaf).weight for leaf in leaves}
                    for tap, leaves in self._taps(block.layer_idx).items()}
        mlp = context.state["mlp"] = context.routed_inputs()
        # Only what the routed phase and ``finish`` read again is kept: the attention output (not the mHC streams it
        # expands to, four times the bytes) and the MLP input.
        kept = ("attention", "normalized")

        def records():
            if mtp:
                for (_, state), ids in zip(context.edge(), self.prompts, strict=True):
                    yield state, ids
                return
            for _, state in context.edge():
                yield state, None
        if context.hessian is not None:
            # An encoding pass feeds each core Hessian during its one forward, one add per record in corpus order.
            hessians = {tap: context.hessian(next(iter(weights.values())).shape[1]) for tap, weights in captures.items()}
            with calibrate.HessianFeed(hessians, device) as feed:
                for state, ids in records():
                    seen = self._inputs(block, state, ids)
                    feed.add({tap: _fresh(seen[tap]) for tap in hessians})
                    mlp.append({key: seen[key] for key in kept})
                    del seen, state
            mlp.complete()
            for tap, weights in captures.items():
                yield calibrate.Capture(modules=weights, widths=self.core_widths, hessian=hessians.pop(tap))
            return
        for state, ids in records():
            seen = self._inputs(block, state, ids)
            mlp.append({key: seen[key] for key in kept})
            del seen, state
        mlp.complete()

        def rows(tap):
            # Verification: the few held-out records' inputs, computed again when they are asked for.
            return lambda: (self._inputs(block, state, ids)[tap] for state, ids in records())
        for tap, weights in captures.items():
            yield calibrate.Capture(modules=weights, rows=rows(tap), widths=self.core_widths)

    def expert_groups(self, unit):
        if not unit.startswith("layer-") or not self._sparse(self._index(unit)):
            return None
        return calibrate.ExpertSpec(
            count=self.config["n_routed_experts"], top_k=self.config["num_experts_per_tok"], width=self.width,
            group_size=GROUP_SIZE, stages=EXPERT_STAGES, bits=self.expert_bits, input_dtype=torch.bfloat16,
            chunk_rows=CHUNK_ROWS)

    def routes(self, module, context):
        """The native unsorted top eight and per-token rank-k cutoff in the bias-corrected score space."""
        gate = module.mlp.gate
        for _, record in context.state["mlp"].records("normalized", device=context.device):
            hidden = record["normalized"].reshape(-1, self.width)
            logits, gamma, ids = gate(hidden)
            choice = logits.sigmoid() + gate.e_score_correction_bias
            yield hidden, ids, gamma, calibrate.route_cutoff(choice, ids)

    def cold_scores(self, module, context):
        """Score only cold experts in GLM Flash's bias-corrected sigmoid ranking space."""
        gate = module.mlp.gate

        def score(inputs, cold):
            weight = gate.weight[cold].float()
            bias = gate.e_score_correction_bias[cold].float()
            for chunk in inputs.split(CHUNK_ROWS):
                yield F.linear(chunk.float(), weight).sigmoid() + bias
        return score

    def expert_math(self, module, context):
        return _Experts(self._layer_prefix(self._index(context.unit)), self.width,
                        self.config["moe_intermediate_size"], module.mlp.experts.swiglu_limit)

    def finish(self, module, context, combined, bank):
        unit, device = context.unit, context.device
        if unit == "embed":
            for ids in self.prompts:
                hidden = F.embedding(ids.to(device), module.embedding)
                yield dict(hidden=hidden.unsqueeze(2).expand(-1, -1, self.config["hc_mult"], -1))
            return
        if unit == "head":
            for (_, record), ids in zip(context.edge("hidden"), self.prompts, strict=True):
                frontier = record["hidden"]
                if frontier.ndim != 4 or frontier.shape[1] < 2 or ids.shape != frontier.shape[:2]:
                    raise ValueError("Flash MTP requires matching [B,S,HC,H] and int64 [B,S] tokens")
                yield dict(hidden=module.norm(frontier.mean(dim=2))[:, :-1].contiguous(),
                           position_ids=torch.arange(1, ids.shape[1], device=device).unsqueeze(0))
            return
        block = module
        shared = self._mlp(block)
        offset = 0
        mtp = block.layer_idx == self.layers
        items = (zip(context.edge("hidden", "position_ids"), context.state["mlp"].records(device=device),
                     self.prompts, strict=True) if mtp else
                 ((state, kept, None) for state, kept in zip(context.edge("hidden"),
                                                             context.state["mlp"].records(device=device),
                                                             strict=True)))
        for (_, state), (_, kept), ids in items:
            hidden = block.eh_proj(self._mtp_envelope(block, state, ids)) if mtp else state["hidden"]
            residual, x = flash.attention_finish(block, hidden, kept["attention"])
            if not torch.equal(x, kept["normalized"]):
                raise ValueError(f"{unit} attention boundary is not reproducible on this device")
            output = shared(x)
            if combined is not None:
                length = x.shape[1]
                output = combined.narrow(0, offset, length).view_as(x).to(output.dtype) + output
                offset += length
            yield dict(hidden=flash._expand(block.ffn_hc, residual, output) if hasattr(block, "ffn_hc")
                       else residual + output)

    # Package metadata.
    def expert_patterns(self):
        """Only target experts are shared. The writer adds MTP patterns to compact views."""
        layers = [self._index(unit) for unit in self._units if self.expert_groups(unit) is not None
                  and self._index(unit) != self.layers]
        if not layers:
            return []
        experts = "|".join(map(str, range(self.config["n_routed_experts"])))
        return [rf"^model\.language_model\.layers\.(?:{'|'.join(map(str, layers))})\.mlp\.experts"
                rf"\.(?:{experts})\.(?:{'|'.join(PARTS)})$"]

    def view_config(self, view, config, index):
        """GLM Flash reads its quantization declaration from the text config too."""
        declaration = config["quantization_config"]
        declaration["safetensors_index"] = index
        if view != "original":
            # MTP stores K4 routed experts beside its compact matrices; the loader applies this
            # width to every EXL3 core module of that layer.
            declaration["head_bits"] = declaration["core_bits"]
        config["text_config"]["quantization_config"] = dict(declaration)
        return config

    # The layer probe's vendor forward and the held-out records.
    @property
    def reference_tokens(self):
        """Past the DSA budget several times, so that the indexer drops most earlier pools and the query blocks are
        held to the vendor's one-call forward."""
        return max(self.config["index_topk"] + self.config["index_kpool"], WITNESS_BUDGETS * self.config["index_topk"])

    def probes(self, records):
        """Real held-out prompt tails; one is past the DSA budget, up to ``reference_tokens``."""
        cutoff = self.config["index_topk"] + self.config["index_kpool"]
        rows = [torch.tensor(record["input_ids"][-PROBE_TOKENS:]) for record in records[:PROBES]]
        witness = next((record["input_ids"] for record in records if len(record["input_ids"]) >= cutoff), None)
        if witness is None:
            witness = _joined_windows(records, cutoff)
        if witness is None:
            raise ValueError(f"no held-out record reaches the {cutoff}-token DSA witness length")
        return [*rows, torch.tensor(witness[-self.reference_tokens:])]

    def kind(self, unit):
        if unit in ("embed", "head"):
            return None if unit == "embed" else "head"
        index = self._index(unit)
        return "mtp" if index == self.layers else f"{self.kinds[index]}, {self.mlps[index]}"

    def exact(self, unit):
        """Dense layers and the MTP envelope must equal the vendor forward bit for bit. A routed
        layer sums expert outputs in FP32 in ascending expert order, so it is held to a bar."""
        return self.expert_groups(unit) is None

    def load_experts(self, module, tensors):
        """Reference only: copy one read unit's native experts into the vendor module."""
        experts, intermediate = module.mlp.experts, self.config["moe_intermediate_size"]
        if experts.gate_up_proj.is_meta:
            device = module.mlp.gate.weight.device
            for key, value in list(experts.state_dict().items()):
                experts._parameters[key] = torch.nn.Parameter(
                    torch.empty(value.shape, dtype=torch.bfloat16, device=device), requires_grad=False)
        for name, value in tensors.items():
            expert, part = name.removesuffix(".weight").rsplit(".", 2)[-2:]
            target = (experts.down_proj[int(expert)] if part == "down_proj" else
                      experts.gate_up_proj[int(expert), :intermediate] if part == "gate_proj" else
                      experts.gate_up_proj[int(expert), intermediate:])
            target.copy_(value)

    def reference(self, unit, module, context):
        """The vendor forward of ``unit`` for each input record, or None when it has no input."""
        if unit == "embed":
            return None
        if unit == "head":
            def frontier():
                for (_, record), ids in zip(context.edge("hidden"), self.prompts, strict=True):
                    target = module.norm(record["hidden"].mean(2))
                    yield dict(hidden=target[:, :-1].contiguous(),
                               position_ids=torch.arange(1, ids.shape[1], device=context.device).unsqueeze(0))
            return frontier()
        if unit == self._unit(self.layers):
            mtp = fork_module("utils.glm5_flash_mtp").GlmFlashMTP(
                module, module.enorm, module.hnorm, module.eh_proj, torch.nn.Identity())
            return (dict(hidden=mtp.forward_aligned(self._mtp_aligned(module, state, ids))["hidden"])
                    for (_, state), ids in zip(context.edge("hidden", "position_ids"), self.prompts, strict=True))
        return (dict(hidden=flash.native_forward(module, state)["hidden"]) for _, state in context.edge())

