"""Muse-Glimmer-1.5-30B (``MuseGlimmerForConditionalGeneration``, ``muse_glimmer``): dense-only MCQ family adapter.

The block arithmetic is the pinned Transformers source's own ``MuseGlimmerTextNormedEmbedding``,
``MuseGlimmerTextDecoderLayer`` and ``MuseGlimmerTextRotaryEmbedding`` (``third_party/transformers``).
Nothing here re-derives attention, rotary, centered RMSNorm or SwiGLU math.

Every decoder layer is a dense causal block (zero routed experts): 3:1 ``sliding_attention`` (window 2,048,
RoPE theta 500,000) and ``full_attention`` (NoPE, ``layer_rope_theta == 0``), weightless QK-norm with
``qk_scale_factor``, sigmoid-gated attention output (``self_attn.gate_proj``, no ``o_norm``), weighted
centered RMSNorms (``1.0 + weight.float()`` with ``rms_norm_eps`` pre and ``post_norm_eps`` post), plain
residual adds and a dense SwiGLU MLP.

All 8 linear projections of every decoder layer (``self_attn.{q,k,v,gate,o}_proj`` and
``mlp.{gate,up,down}_proj``; 52 x 8 = 416 projections on the 30B checkpoint) take role ``core`` and are
quantized at the recipe's FITQ 2.0 core width (``fq6`` by default). ``embed_tokens``, ``lm_head``
(``vocab_size = 202,048``, not a multiple of 128), all norms and the bundled 50-layer ``vision_tower`` +
``vision_adapter`` + ``vision_projection`` stay strictly ``native`` BF16 byte for byte.

Units, in causal order: ``embed`` (normed token embedding and the native vision tower + projector),
``layer-00`` .. ``layer-NN`` (decoder layers) and ``head`` (final norm and ``lm_head``, copied natively).
Whole documents: attention over records longer than ``QUERY_BLOCK`` runs in fixed ``QUERY_BLOCK`` query
blocks with head chunking bounded by ``ATTENTION_BYTES`` and window-sliced KV, never materializing a
``[T, T]`` score or mask tensor.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from .. import calibrate, source as sourcing
from ..fork import REPOSITORY
from . import Module

PREFIX = "model.language_model."
EMBEDDING = PREFIX + "embed_tokens.weight"
FINAL_NORM = PREFIX + "norm.weight"
HEAD = "lm_head.weight"
VISION_PREFIXES = ("model.vision_tower.", "model.vision_adapter.", "model.vision_projection.")
SLIDING, FULL = "sliding_attention", "full_attention"
# A decoder layer's quantized projections, grouped by shared input in capture (and sealing) order.
CAPTURES = (
    ("x", ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj")),
    ("o", ("self_attn.o_proj",)),
    ("mlp", ("mlp.gate_proj", "mlp.up_proj")),
    ("down", ("mlp.down_proj",)),
)
QUERY_BLOCK = 2048             # queries per attention call on a longer record: part of the arithmetic, so fixed
ATTENTION_BYTES = 1 << 30      # largest FP32 score tensor of one attention call: sets heads per call from length alone
PROBE_TOKENS = 256
PROBES = 6
REFERENCE_BAR = 1e-4
ASSETS = ("LICENSE", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
          "generation_config.json", "processor_config.json")
# Deterministic rendering at the template's default reasoning_effort ("xhigh" = 512) with a pinned current_date
# so corpus rendering never depends on wall-clock time.
CHAT = dict(tokenize=True, add_generation_prompt=True, return_dict=False, padding=False, truncation=False,
            reasoning_effort="xhigh", current_date="2026-12-21")
ORIGINAL_CORE_DTYPE = "BF16"
DTYPES = {torch.bfloat16: "BF16", torch.float32: "BF16"}


def _vendor():
    from transformers import masking_utils
    from transformers.models.muse_glimmer import configuration_muse_glimmer, modeling_muse_glimmer
    return configuration_muse_glimmer, modeling_muse_glimmer, masking_utils


def _joined_windows(records, cutoff):
    """First run of consecutive ``<source>/wNN`` windows reaching ``cutoff`` tokens, joined."""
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
    """``value`` contiguous in its own aligned allocation, as the Hessian accumulator expects."""
    if value.is_contiguous() and value.data_ptr() % 256 == 0:
        return value
    return value.clone(memory_format=torch.contiguous_format)


class _With:
    """``module`` with attributes replaced for one vendor call without mutating the shared module."""

    def __init__(self, module, **replaced):
        self.__dict__.update(replaced, _module=module)

    def __getattr__(self, name):
        return getattr(self._module, name)


def _heads_per_call(kv_length, query_block):
    """How many heads' FP32 attention weights over ``kv_length`` keys fit ``ATTENTION_BYTES``."""
    return max(1, ATTENTION_BYTES // (4 * query_block * max(1, kv_length)))


def _query_blocks(eager, masking):
    """Vendor eager attention over a whole document in bounded memory: ``QUERY_BLOCK`` queries at a time against
    only the visible key window (``[max(0, start - W + 1) : stop]`` for sliding attention, ``[0 : stop]`` for full
    attention), with head chunking per KV head bounded by ``ATTENTION_BYTES``. At most ``QUERY_BLOCK`` tokens with an
    explicit mask run one undivided vendor call."""
    def attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        q_block = QUERY_BLOCK
        length = query.shape[2]
        if length <= q_block and attention_mask is not None:
            return eager(module, query, key, value, attention_mask, scaling, dropout, **kwargs)
        heads, groups = query.shape[1], module.num_key_value_groups
        window = getattr(module, "sliding_window", None)
        mask_fn = (masking.causal_mask_function if window is None else
                   masking.and_masks(masking.causal_mask_function, masking.sliding_window_overlay(window)))
        blocks = []
        for start in range(0, length, q_block):
            stop = min(start + q_block, length)
            k_start = 0 if window is None else max(0, start - window + 1)
            k_stop = stop
            kv_len = k_stop - k_start
            block_mask = masking.eager_mask(
                query.shape[0], stop - start, kv_len, q_offset=start, kv_offset=k_start,
                mask_function=mask_fn, dtype=query.dtype, device=query.device)
            fit = _heads_per_call(kv_len, q_block)
            calls = ([(slice(None), slice(None), groups)] if fit >= heads else
                     [(slice(head, min(head + fit, shared + groups)), slice(shared // groups, shared // groups + 1),
                       min(fit, shared + groups - head))
                      for shared in range(0, heads, groups) for head in range(shared, shared + groups, fit)])
            q_part = query[:, :, start:stop]
            k_part = key[:, :, k_start:k_stop]
            v_part = value[:, :, k_start:k_stop]
            blocks.append(torch.cat([
                eager(_With(module, num_key_value_groups=shared), q_part[:, part], k_part[:, owner],
                      v_part[:, owner], block_mask, scaling, dropout, **kwargs)[0]
                for part, owner, shared in calls], dim=2))
        return torch.cat(blocks, dim=1), None
    attention.vendor = eager
    return attention


def _blocked_attention(modeling, masking):
    """Route the vendor eager attention through bounded query blocks, once per process."""
    if not hasattr(modeling.eager_attention_forward, "vendor"):
        modeling.eager_attention_forward = _query_blocks(modeling.eager_attention_forward, masking)


@contextlib.contextmanager
def _one_call(modeling):
    """The vendor's undivided eager attention: what the layer probe compares query blocks against."""
    blocked = modeling.eager_attention_forward
    modeling.eager_attention_forward = blocked.vendor
    try:
        yield
    finally:
        modeling.eager_attention_forward = blocked


@dataclass
class _Layer:
    index: int
    block: torch.nn.Module
    rotary: torch.nn.Module | None


class Adapter:
    name = "muse_glimmer"
    dense_only = True
    # The bundled 50-layer vision tower (~3.7 GB) and embed_tokens (~2.7 GB) both belong to unit "embed";
    # opting into outer-vision splitting keeps every FITQ 2.0 shard inside the 2..5 GB file-layout bounds.
    split_outer_vision = True
    assets = ASSETS
    chat = CHAT
    original_core_dtype = ORIGINAL_CORE_DTYPE
    reference_bar = REFERENCE_BAR
    whole_documents = True
    # Matrices whose input a TP2 split divides across GPUs (configuration_muse_glimmer base_model_tp_plan:
    # rowwise projections). Every other decoder projection reads the whole hidden width on each GPU.
    split_inputs = (r".*\.self_attn\.o_proj", r".*\.mlp\.down_proj")

    @property
    def numeric_files(self):
        """This file and the pinned Transformers model/masking files whose arithmetic runs."""
        return (__file__, *(module.__file__ for module in _vendor()))

    def pins(self):
        """The pinned Transformers source whose decoder and masking arithmetic this adapter runs, plus the pinned
        chat-template options (``current_date`` and ``reasoning_effort``) so calibration rendering is reproducible."""
        lock = json.loads((REPOSITORY / "third_party/transformers.lock.json").read_text())
        tree = (REPOSITORY / "third_party/transformers").resolve()
        for module in _vendor():
            if not Path(module.__file__).resolve().is_relative_to(tree):
                raise ValueError(f"{module.__name__} is not imported from the pinned Transformers source")
        return dict(transformers=dict(revision=lock["revision"], source_tree_sha256=lock["source_tree_sha256"]),
                    chat=dict(self.chat))

    def __init__(self, source, prompts, *, core_widths=(6,), expert_bits=6, units=None):
        self.source, self.inventory = source, source.inventory()
        self.document = json.loads((source.snapshot / "config.json").read_text())
        document = self.document
        text = document.get("text_config")
        if (document.get("model_type") != "muse_glimmer"
                or document.get("architectures") != ["MuseGlimmerForConditionalGeneration"]
                or not isinstance(text, dict)
                or document.get("quantization_config") or text.get("quantization_config")):
            raise ValueError("expected a native BF16 MuseGlimmerForConditionalGeneration checkpoint")
        configuration, modeling, masking = _vendor()
        _blocked_attention(modeling, masking)
        self.vendor_config = configuration.MuseGlimmerConfig.from_dict(document)
        c = self.config = self.vendor_config.text_config
        c._attn_implementation = "eager"
        self.layers, self.width = c.num_hidden_layers, c.hidden_size
        self.kinds = list(c.layer_types)
        self.rope_thetas = list(c.layer_rope_theta)
        base_theta = c.rope_parameters["rope_theta"]
        if (self.layers <= 0 or len(self.kinds) != self.layers or len(self.rope_thetas) != self.layers
                or set(self.kinds) - {SLIDING, FULL}
                or any(theta not in (0, 0.0, base_theta) for theta in self.rope_thetas)
                or c.hidden_activation != "silu" or c.attention_bias or c.tie_word_embeddings
                or (SLIDING in self.kinds and (c.sliding_window is None or c.sliding_window <= 0))
                or not (c.qk_scale_factor > 0 and c.output_multiplier > 0
                        and c.post_norm_eps > 0 and c.final_logit_softcapping > 0)):
            raise ValueError("unreviewed Muse-Glimmer layer, attention, RoPE or logit contract")
        self.core_widths, self.expert_bits = tuple(core_widths), expert_bits
        self.prompts = [ids.reshape(1, -1).to(torch.int64) for ids in prompts]
        self._all = ["embed", *[self._unit(i) for i in range(self.layers)], "head"]
        self._units = list(self._all if units is None else units)
        if [unit for unit in self._all if unit in self._units] != self._units or self._units[:1] != ["embed"]:
            raise ValueError("units must start at the embedding and keep the causal order")
        self._roles, self._owners = self._assign_roles()

    # 1. What the checkpoint holds.
    @staticmethod
    def _unit(index):
        return f"layer-{index:02d}"

    @staticmethod
    def _index(unit):
        return int(unit.removeprefix("layer-")) if unit.startswith("layer-") else None

    @staticmethod
    def _layer_prefix(index):
        return f"{PREFIX}layers.{index}."

    @staticmethod
    def _core_leaves():
        return [leaf for _, leaves in CAPTURES for leaf in leaves]

    def units(self):
        return list(self._units)

    @property
    def complete(self):
        return self._units == self._all

    def tokens(self, unit):
        return sum(ids.numel() for ids in self.prompts)

    def modules(self, unit):
        """Every quantized module of ``unit`` in capture/sealing order. ``embed`` and ``head`` stay native BF16."""
        index = self._index(unit)
        if index is None or not self.core_widths:
            return []
        prefix = self._layer_prefix(index)
        return [self._module(prefix + leaf) for leaf in self._core_leaves()]

    def _module(self, name):
        extent = self.inventory.get(name + ".weight")
        if (extent is None or extent.dtype != "BF16" or len(extent.shape) != 2
                or extent.shape[0] % 128 or extent.shape[1] % 128):
            raise ValueError(f"missing or unreviewed projection: {name}")
        return Module(name, extent.shape[1], extent.shape[0], self.core_widths)

    def _assign_roles(self):
        roles, owners = {}, {}
        selected = {module.source: module for unit in self._all for module in self.modules(unit)}
        for name in self.inventory:
            if name == EMBEDDING or name.startswith(VISION_PREFIXES):
                roles[name], owners[name] = "native", "embed"
            elif name in (FINAL_NORM, HEAD):
                roles[name], owners[name] = "native", "head"
            elif name.startswith(PREFIX + "layers."):
                index, _ = name.removeprefix(PREFIX + "layers.").split(".", 1)
                if not index.isdigit() or int(index) >= self.layers:
                    raise ValueError(f"source tensor outside the layer schedule: {name}")
                owners[name] = self._unit(int(index))
                roles[name] = "core" if name in selected else "native"
            else:
                raise ValueError(f"source tensor has no role: {name}")
        missing = selected.keys() - roles.keys()
        if missing:
            raise ValueError(f"quantized projection is absent from the source: {sorted(missing)[:4]}")
        return roles, owners

    def role(self, name):
        """``core`` (quantized decoder projections) or ``native`` (embeddings, lm_head, norms, vision tower)."""
        return self._roles[name]

    def _expected(self):
        """Every source tensor implied by ``MuseGlimmerForConditionalGeneration`` on meta."""
        _, modeling, _ = _vendor()
        with torch.device("meta"):
            model = modeling.MuseGlimmerForConditionalGeneration(self.vendor_config)
        return {key: (tuple(value.shape), DTYPES[value.dtype]) for key, value in model.state_dict().items()}

    def audit(self):
        """Fail-closed inventory: roles for every tensor, and names, shapes and dtypes against the vendor
        ``MuseGlimmerForConditionalGeneration`` (text decoder, norms, embeddings, lm_head, vision tower and projector)."""
        expected = self._expected()
        actual = {name: (tuple(extent.shape), extent.dtype) for name, extent in self.inventory.items()}
        if actual != expected:
            wrong = sorted(name for name in actual.keys() & expected.keys() if actual[name] != expected[name])
            raise ValueError(f"source tensors differ from the vendor module: "
                             f"missing={sorted(expected.keys() - actual.keys())[:4]} "
                             f"extra={sorted(actual.keys() - expected.keys())[:4]} differs={wrong[:4]}")
        counts, sizes = {}, {}
        for name, role in self._roles.items():
            counts[role] = counts.get(role, 0) + 1
            sizes[role] = sizes.get(role, 0) + self.inventory[name].nbytes
        return dict(adapter=self.name, dense_only=True, layers=self.layers, units=len(self._all),
                    tensors=counts, source_bytes=sizes, prompts=len(self.prompts),
                    tokens=sum(ids.numel() for ids in self.prompts), chat=dict(self.chat))

    def working_set(self, workers):
        """Peak device and local disk owners from geometry (dense-only: resident layer, four FP64 Hessians,
        bounded attention score block, largest core LDLQ/Cholesky scratch, and boundary/output scratch on disk)."""
        c, tokens, width = self.config, self.tokens("embed"), self.width
        inter, q_width = c.intermediate_size, c.num_attention_heads * c.head_dim
        max_prompt = max((ids.numel() for ids in self.prompts), default=0)
        edge = tokens * width * 2
        core = max((sum(self.inventory[n].nbytes for n, u in self._owners.items() if u == unit)
                    for unit in self._all if unit.startswith("layer-")), default=0)
        hessians = (2 * width * width + q_width * q_width + inter * inter) * 8
        attention = min(ATTENTION_BYTES, c.num_attention_heads * min(QUERY_BLOCK, max(1, max_prompt))
                        * max(1, max_prompt) * 4)
        encode_scratch = inter * inter * 8 + inter * width * 4
        device = dict(core=core, hessians=hessians, attention=attention, encode=encode_scratch)
        disk = dict(edge=2 * edge, scratch=edge)
        return dict(device=device, disk=disk)

    def read_plan(self, unit):
        core = sorted((self.inventory[name] for name, owner in self._owners.items() if owner == unit),
                      key=lambda extent: (extent.file, extent.offset))
        return [sourcing.ReadUnit(f"{unit}/core", tuple(core), unit)]

    # 2. How one unit is computed, in causal order.
    @staticmethod
    def _load(module, state):
        missing, unexpected = module.load_state_dict(state, strict=False, assign=True)
        if missing or unexpected:
            raise ValueError(f"vendor module state differs: missing={sorted(missing)[:4]} unexpected={unexpected[:4]}")

    def build(self, unit, tensors, context):
        device = context.device
        _, modeling, _ = _vendor()

        def owned(name):
            return tensors[name].to(device, copy=True)

        if unit == "embed":
            with torch.device("meta"):
                embed = modeling.MuseGlimmerTextNormedEmbedding(
                    self.config.vocab_size, self.width, self.config.pad_token_id, self.config.rms_norm_eps)
            self._load(embed, {"weight": owned(EMBEDDING)})
            return SimpleNamespace(embed_tokens=embed)
        if unit == "head":
            # Purely native (norm + lm_head copied byte for byte by the writer; no drafter follows).
            return None
        index = self._index(unit)
        prefix = self._layer_prefix(index)
        with torch.device("meta"):
            block = modeling.MuseGlimmerTextDecoderLayer(self.config, index)
        self._load(block, {key: owned(prefix + key) for key in block.state_dict()})
        rotary = modeling.MuseGlimmerTextRotaryEmbedding(self.config).to(device) if self.rope_thetas[index] else None
        return _Layer(index, block, rotary)

    def head_logits(self, norm_weight, lm_head_weight, hidden):
        """Exact vendor head arithmetic (``MuseGlimmerRMSNorm`` -> ``lm_head`` -> ``output_multiplier`` ->
        tanh ``final_logit_softcapping``), for reference and end-to-end verification tests."""
        _, modeling, _ = _vendor()
        c = self.config
        with torch.device("meta"):
            norm = modeling.MuseGlimmerRMSNorm(self.width, eps=c.rms_norm_eps, with_scale=True)
        self._load(norm, {"weight": norm_weight})
        logits = F.linear(norm(hidden), lm_head_weight)
        logits = logits * c.output_multiplier
        logits = logits / c.final_logit_softcapping
        logits = torch.tanh(logits)
        logits = logits * c.final_logit_softcapping
        return logits

    def _layer_inputs(self, layer, hidden, *, one_call=False):
        _, _, masking = _vendor()
        length = hidden.shape[1]
        position_ids = torch.arange(length, device=hidden.device).unsqueeze(0)
        position_embeddings = layer.rotary(hidden, position_ids) if layer.rotary is not None else None
        if one_call or length <= QUERY_BLOCK:
            mask_fn = (masking.create_sliding_window_causal_mask if self.kinds[layer.index] == SLIDING
                       else masking.create_causal_mask)
            attention_mask = mask_fn(config=self.config, inputs_embeds=hidden, attention_mask=None,
                                     past_key_values=None, position_ids=position_ids)
        else:
            attention_mask = None
        return dict(position_embeddings=position_embeddings, attention_mask=attention_mask,
                    position_ids=position_ids, past_key_values=None)

    def _forward_with_taps(self, layer, hidden):
        """Run one decoder layer once and return ``(output_hidden, taps_dict)``."""
        block = layer.block
        seen = {}
        hooks = [
            block.self_attn.q_proj.register_forward_pre_hook(lambda _, args: seen.__setitem__("x", args[0])),
            block.self_attn.o_proj.register_forward_pre_hook(lambda _, args: seen.__setitem__("o", args[0])),
            block.mlp.gate_proj.register_forward_pre_hook(lambda _, args: seen.__setitem__("mlp", args[0])),
            block.mlp.down_proj.register_forward_pre_hook(lambda _, args: seen.__setitem__("down", args[0])),
        ]
        try:
            output = block(hidden, **self._layer_inputs(layer, hidden))
        finally:
            for hook in hooks:
                hook.remove()
        return output, seen

    def stages(self, module, context):
        unit, device = context.unit, context.device
        if unit in ("embed", "head") or module is None:
            return
        layer = module
        prefix = self._layer_prefix(layer.index)
        captures = [(tap, {prefix + leaf: layer.block.get_submodule(leaf).weight for leaf in leaves})
                    for tap, leaves in CAPTURES]
        out_store = context.state["output"] = context.scratch("output")
        if self.core_widths and context.hessian is not None:
            hessians = {tap: context.hessian(next(iter(weights.values())).shape[1]) for tap, weights in captures}
            with calibrate.HessianFeed(hessians, device) as feed:
                for _, state in context.edge("hidden"):
                    output, seen = self._forward_with_taps(layer, state["hidden"])
                    feed.add({tap: _fresh(seen[tap]) for tap in hessians})
                    out_store.append(dict(hidden=output))
                    del output, seen, state
            out_store.complete()
            for tap, weights in captures:
                yield calibrate.Capture(modules=weights, widths=self.core_widths, hessian=hessians.pop(tap))
            return
        for _, state in context.edge("hidden"):
            output = layer.block(state["hidden"], **self._layer_inputs(layer, state["hidden"]))
            out_store.append(dict(hidden=output))
            del output, state
        out_store.complete()
        if not self.core_widths:
            return

        def rows(tap):
            return lambda: (self._forward_with_taps(layer, state["hidden"])[1][tap]
                            for _, state in context.edge("hidden"))
        for tap, weights in captures:
            yield calibrate.Capture(modules=weights, rows=rows(tap), widths=self.core_widths)

    def expert_groups(self, unit):
        return None

    def routes(self, module, context):
        raise NotImplementedError("Muse-Glimmer is dense-only and has no routed experts")

    def expert_math(self, module, context):
        raise NotImplementedError("Muse-Glimmer is dense-only and has no routed experts")

    def finish(self, module, context, combined, bank):
        unit, device = context.unit, context.device
        if unit == "embed":
            image_id, video_id = self.vendor_config.image_token_id, self.vendor_config.video_token_id
            for ids in self.prompts:
                token_ids = ids.to(device)
                multimodal = (token_ids == image_id) | (token_ids == video_id)
                if bool(multimodal.any()):
                    token_ids = token_ids.clone()
                    token_ids[multimodal] = 0
                yield dict(hidden=module.embed_tokens(token_ids))
            return
        if unit == "head" or module is None:
            return
        if combined is not None:
            raise ValueError(f"{unit} is dense-only and takes no routed sum")
        out_store = context.state.pop("output")
        try:
            for _, record in out_store.records("hidden", device=device):
                yield dict(hidden=record["hidden"])
        finally:
            shutil.rmtree(out_store.directory, ignore_errors=True)

    # 3. The layer probe's vendor forward and held-out records.
    def kind(self, unit):
        index = self._index(unit)
        if index is None:
            return None
        return f"{self.kinds[index]}, {'rope' if self.rope_thetas[index] else 'nope'}"

    @property
    def reference_tokens(self):
        """Past both ``sliding_window`` and one ``QUERY_BLOCK`` so sliding truncation and query-block
        splitting are both exercised against the vendor's undivided forward."""
        window = self.config.sliding_window or 0
        return max(window + 1, 2 * QUERY_BLOCK)

    def probes(self, records):
        """Real held-out prompt tails plus one record past both ``sliding_window`` and ``QUERY_BLOCK``."""
        cutoff = max((self.config.sliding_window or 0) + 1, QUERY_BLOCK + 1)
        rows = [torch.tensor(record["input_ids"][-PROBE_TOKENS:]) for record in records[:PROBES]]
        witness = next((record["input_ids"] for record in records if len(record["input_ids"]) >= cutoff), None)
        if witness is None:
            witness = _joined_windows(records, cutoff)
        if witness is None:
            raise ValueError(f"no held-out record reaches the {cutoff}-token Muse-Glimmer witness length")
        return [*rows, torch.tensor(witness[-self.reference_tokens:])]

    def reference(self, unit, module, context):
        """The vendor's undivided forward of ``unit`` for each input record, or None for ``embed``/``head``."""
        if unit in ("embed", "head") or module is None:
            return None
        _, modeling, _ = _vendor()
        with _one_call(modeling):
            return [dict(hidden=module.block(state["hidden"], **self._layer_inputs(module, state["hidden"], one_call=True)))
                    for _, state in context.edge("hidden")]

    def load_experts(self, module, tensors):
        return None

    def exact(self, unit):
        """Query-blocked BF16 attention matches the vendor's undivided forward bit for bit on CPU, while on CUDA
        cuBLAS matmul tiling across ``QUERY_BLOCK`` vs full length may differ by 1 ULP; hold to ``reference_bar``."""
        return False

    # 4. Package metadata.
    def view_config(self, view, config, index):
        declaration = config["quantization_config"]
        declaration["safetensors_index"] = index
        config["text_config"]["quantization_config"] = dict(declaration)
        return config

    def expert_patterns(self):
        return []
