"""NemoChonk Flash (Mistral 5, ``mistralai/NemoChonk-Flash-422B-A24B-Preview``): the MCQ family adapter.

The checkpoint is Mistral-native: ``params.json``, ``consolidated-*.safetensors`` and ``tekken.json``. Its blocks run
on the repository's own NemoChonk reference (``python/reference/families/nemochonk``), reviewed against Mistral's vLLM
implementation, with every GEMM in the fixed row geometry of ``shape_invariant``: a row's product does not depend on
how many rows share its call, so query blocks and expert chunks give the one-call bytes. The reference's split points
(``forward_mixer`` / ``forward_ffn``, ``route`` / ``latent_input`` / ``expert_forward`` / ``finish_routed``) are the
pieces the pass calls; nothing here re-derives the block arithmetic.

A decoder block is a GDP (gated delta product) or a DSA (indexed sparse MQA) mixer over three wide-residual streams,
then nothing, a dense clamped-ReLU2 FFN or the latent shortcut MoE: 512 MXFP4 routed experts (``w1``: latent 1,536 to
7,168; ``w2`` back) between a native latent down/up projection and norm, beside a BF16 shared expert. The routed input
is read from the block's input streams, before the mixer. Units, in causal order: ``embed`` (token embedding and the
native vision tower), ``layer-00`` .. ``layer-51`` (blocks, numbered as ``params.json``'s pattern resolves them; a
block's dense FFN lies at the next consolidated sublayer index), ``head`` (readout, final norm and ``output``; it
writes the target's normed output at positions 0..T-2) and ``layer-52`` (the MTP envelope and block: ``mtp_linear``
over the normed next-token embedding beside the normed target output, DSA attention and a latent MoE on one stream,
then ``mtp_norm``; ``NemoChonkMTP.forward``).

Calibration (agy, mail 31258): the routed experts are encoded from their dequantized MXFP4 value. Their Hessians take
BF16 rows: ``w1`` the BF16 latent input and ``w2`` the vendor's W4A16 activation of it (``round_before_relu``), both
route weighted. The boundary after each layer is the vendor's W4A8 forward (MXFP8 activations into the source experts), the
routed sum in FP32 in ascending expert order as the reference sums it. Core: every attention projection but the
indexer, the GDP decay/beta and the latent projections; the shared expert, the dense FFN and ``output``; in the MTP
unit its attention and shared expert (#1079: a bundled drafter's eligible projections follow the core bitrate).
Everything else is native, byte for byte: the envelope norms ``mtp_norm_e``/``mtp_norm_h`` and the envelope projection
``mtp_linear`` too (shared role ``mtp_envelope``, ``adapters.NATIVE_ROLES``: TJ, Ask #349). The MTP
block's routed experts are the drafter's: packed in the compact views and FITQ 2.0, MXFP4 in ``original``.

Whole documents: GDP runs over the whole record (chunked, as the engine prefills); DSA runs ``QUERY_BLOCK`` queries at
a time through the reference's own KV and indexer state, its chunked prefill, so the indexer's top-2,048 selection is
the one-call selection over the whole prefix.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from .. import calibrate, source as sourcing, tekken
from ..fork import REPOSITORY
from . import MTP_ENVELOPE as ENVELOPE_ROLE, Module, stays_native

REFERENCE = REPOSITORY / "python/reference"
EXPERT_STAGES = (("w1",), ("w2",))
PARTS = ("w1", "w2")
MTP_UNIT_PREFIX = "mtp_layers.0."
HEAD_NATIVE = ("wide_residual_readout.read_logit", "norm.weight")
# The MTP input envelope (``NemoChonkMTP.forward``): owned by the MTP unit, all native (the norms, and ``mtp_linear`` by
# its shared role).
MTP_ENVELOPE = ("mtp_norm_e.weight", "mtp_norm_h.weight", "mtp_linear.weight")
ENVELOPE = "mtp_linear"            # the envelope projection: on the MTP unit's module, beside (not in) its block
SHARED_ROLES = {ENVELOPE + ".weight": ENVELOPE_ROLE}
EMBED_NATIVE = ("tok_embeddings.", "vision_encoder.", "patch_merger.", "vision_language_adapter.",
                "pre_mm_projector_norm.")
GROUP_SIZE = 16                    # experts per read unit: orchestration, not numerics
CHUNK_ROWS = 2048
QUERY_BLOCK = 2048                 # DSA queries per reference call: any size gives the one-call bytes
GDP_CHUNK = 64                     # the reference's chunked GDP prefill
PROBE_TOKENS = 256
PROBES = 6
REFERENCE_BUDGETS = 2              # the probe's one-call record, in indexer budgets (top-k)
REFERENCE_BAR = 1e-4
ASSETS = ("LICENSE.md", "params.json", "tekken.json")
TOKENIZER_ASSETS = ("params.json", "tekken.json")
# The panel rendered at the family's default reasoning effort: "Reasoning effort | Low / High / Max (default: High)"
# (the checkpoint's README.md:85).
CHAT = dict(tokenize=True, add_generation_prompt=True, return_dict=False, padding=False, truncation=False,
            reasoning_effort="high")
ORIGINAL_CORE_DTYPE = "BF16"


def _reference():
    """The NemoChonk reference modules, imported from this checkout, with ``shape_invariant`` in force."""
    if str(REFERENCE) not in sys.path:
        sys.path.insert(0, str(REFERENCE))
    import shape_invariant
    from families.nemochonk import config, model, ops
    for module in (shape_invariant, config, model, ops):
        if not Path(module.__file__).resolve().is_relative_to(REFERENCE.resolve()):
            raise ValueError(f"{module.__name__} is not imported from {REFERENCE}")
    if ops._linear is not shape_invariant.linear:
        raise ValueError("the NemoChonk reference fell back to F.linear: its GEMMs would depend on the row count")
    return SimpleNamespace(config=config, model=model, ops=ops, shape_invariant=shape_invariant)


def _joined_windows(records, cutoff):
    """The first run of consecutive windows (``<source>/wNN``) of one windowed held-out record reaching ``cutoff``
    tokens, joined: a real held-out prompt prefix (the rule of ``glm5_flash._joined_windows``)."""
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
    """``value`` contiguous in its own aligned allocation: the Hessian accumulator picks its kernel by layout."""
    if value.is_contiguous() and value.data_ptr() % 256 == 0:
        return value
    return value.clone(memory_format=torch.contiguous_format)


def _attribute(module, path):
    for part in path.split("."):
        module = getattr(module, part)
    return module


class _Tap(torch.nn.Module):
    """Stands in for one reference projection and keeps what it saw and returned."""

    def __init__(self, linear):
        super().__init__()
        self.linear, self.inputs, self.outputs = linear, [], []

    @property
    def weight(self):
        return self.linear.weight

    def forward(self, x, **options):
        out = self.linear(x, **options)
        self.inputs.append(x)
        self.outputs.append(out)
        return out


class _Taps:
    """The reference projections at ``paths`` replaced by taps for one forward."""

    def __init__(self, module, paths):
        self.module, self.paths, self.taps = module, list(paths), {}

    def __enter__(self):
        for path in self.paths:
            owner, _, leaf = path.rpartition(".")
            parent = _attribute(self.module, owner)
            self.taps[path] = _Tap(getattr(parent, leaf))
            setattr(parent, leaf, self.taps[path])
        return self

    def __exit__(self, *_):
        for path, tap in self.taps.items():
            owner, _, leaf = path.rpartition(".")
            setattr(_attribute(self.module, owner), leaf, tap.linear)

    def inputs(self, path):
        return torch.cat(self.taps[path].inputs)

    def outputs(self, path):
        return torch.cat(self.taps[path].outputs)


class _Workspace:
    """One worker's FP32 copies of the expert in hand (the reference multiplies FP32 weights)
    and reusable ``sqrt(gamma)`` row weights."""

    def __init__(self, device, rows=CHUNK_ROWS):
        self.gamma_sqrt = torch.empty((rows,), dtype=torch.float32, device=device)
        self.owner = self.w1 = self.w2 = None

    def scale(self, gamma):
        weights = self.gamma_sqrt[:len(gamma)]
        torch.clamp_min(gamma, 0.0, out=weights)
        return weights.sqrt_()

    def fp32(self, weights):
        if self.owner is not weights["w1"]:
            self.w1, self.w2, self.owner = weights["w1"].float(), weights["w2"].float(), weights["w1"]
        return self.w1, self.w2


class _Experts:
    """NemoChonk routed-expert arithmetic over one layer's latent rows: the reference's own pieces.

    ``weights`` dequantizes the MXFP4 source to BF16 (exact: E2M1 times a power of two). The Hessian rows are BF16:
    ``w1`` sees the latent input and ``w2`` sees the W4A16 activation (the reference's ``routed_act_quant="bf16"``),
    both scaled by ``sqrt(gamma)`` so ``H_nat = sum_t g_t x_t x_t^T``. The replay is W4A8: MXFP8 activations into
    the source weights, as the vendor computes the layer."""

    def __init__(self, prefix, moe, ops):
        self.prefix, self.moe, self.ops = prefix, moe, ops
        self.intermediate = moe.moe.expert_hidden_dim

    def workspace(self, device):
        return _Workspace(device)

    def name(self, expert, part):
        return f"{self.prefix}experts.{expert}.{part}"

    def weights(self, tensors, expert):
        return {part: self.ops.dequantize_mxfp4_e8m0(tensors[self.name(expert, part) + ".weight"],
                                                     tensors[self.name(expert, part) + ".weight_scale"],
                                                     out_dtype=torch.bfloat16)
                for part in PARTS}

    def capture(self, stage, chunk, weights, gamma, workspace):
        # All routed-expert stages (w1 and w2) scale observations by sqrt(gamma) so
        # H_nat = sum_t g_t x_t x_t^T (stage-1 prior passes unit ones).
        scale = workspace.scale(gamma)
        if stage == 0:
            return torch.mul(chunk.float(), scale[:, None])
        w1, _ = workspace.fp32(weights)
        activation = self.moe.expert_activation(chunk, w1, dtype=torch.bfloat16, routed_act_quant="bf16")
        return activation.mul_(scale[:, None])

    def down_input(self, chunk, weights, workspace):
        w1, _ = workspace.fp32(weights)
        rows = self.ops.dequantize_mxfp8_activations(chunk.to(torch.bfloat16))
        return self.moe.expert_activation(rows, w1, dtype=torch.bfloat16, routed_act_quant="mxfp8")

    def down(self, activation, weights, workspace):
        _, w2 = workspace.fp32(weights)
        return self.moe.expert_output(activation, w2, dtype=torch.bfloat16)

    def forward(self, chunk, weights, workspace):
        return self.down(self.down_input(chunk, weights, workspace), weights, workspace)


class Adapter:
    name = "nemochonk"
    assets = ASSETS
    tokenizer_assets = TOKENIZER_ASSETS
    chat = CHAT
    original_core_dtype = ORIGINAL_CORE_DTYPE
    reference_bar = REFERENCE_BAR
    whole_documents = True
    fitq_names = dict(embedding="tok_embeddings.weight", experts="experts", head="output.weight", layers="layers.")

    @property
    def numeric_files(self):
        """This file and the reference files whose arithmetic it executes, as imported."""
        r = _reference()
        return (__file__, r.config.__file__, r.model.__file__, r.ops.__file__, r.shape_invariant.__file__)

    def pins(self):
        """The reference runs from this checkout (``numeric_files``); its row geometry is part of the numbers."""
        return dict(shape_invariant_rows=_reference().shape_invariant.ROWS)

    @staticmethod
    def tokenizer(snapshot):
        return tekken.ChatTokenizer(snapshot)

    @staticmethod
    def standard_encoder(snapshot):
        return tekken.RawText(snapshot)

    def __init__(self, source, prompts, *, core_widths=(8, 6), expert_bits=4, units=None):
        """``prompts`` are the calibration token rows in corpus order; ``units`` a causal prefix of the units."""
        # FITQ 2.0 passes one core width here. NemoChonk exports only fq6 and plain8 dense programs.
        self.core_widths = tuple(core_widths)
        if not self.core_widths or any(width not in (6, 8) for width in self.core_widths):
            raise ValueError(f"NemoChonk supports core widths 6 and 8 (FITQ 2.0 fq6 and plain8), got {self.core_widths}")
        self.source, self.inventory = source, source.inventory()
        self.document = json.loads((source.snapshot / "params.json").read_text())
        r = self._r = _reference()
        c = self.config = r.config.NemoChonkConfig.from_dict(self.document)
        moe, mtp = c.moe, c.mtp
        if c.quantization is not None or not c.packed_mxfp4_routed_experts or moe.experts_fake_quant != "mxfp4":
            raise ValueError("expected the BF16-core NemoChonk Flash checkpoint with MXFP4 routed experts")
        if (moe.renorm_strategy, moe.router_bias_space, moe.num_expert_groups, moe.num_shared_experts,
                moe.expert_latent_rms_norm, moe.use_load_balancing_bias) != ("NORMALIZED_SIGMOID", "logit", 1, 1,
                                                                              True, True):
            raise ValueError("unreviewed NemoChonk router or latent MoE contract")
        if mtp is None or (mtp.n_layers, mtp.is_moe, mtp.shortcut_moe, mtp.norm_strategy) != (1, True, False,
                                                                                              "megatron"):
            raise ValueError("unreviewed NemoChonk MTP contract")
        if c.tied_embeddings or not c.unemb_logits_in_fp32 or c.wide_residual.num_residuals != 3:
            raise ValueError("unreviewed NemoChonk head or residual contract")
        if any(spec.is_dsa and not (spec.use_sparse and spec.has_indexer) for spec in c.blocks):
            raise ValueError("every DSA block must select with its own indexer")
        self.layers, self.width = c.num_blocks, c.dim
        self.expert_bits = expert_bits
        self.prompts = [ids.reshape(-1).to(torch.int64) for ids in prompts]
        if any(len(ids) < 2 for ids in self.prompts):
            raise ValueError("the MTP block pairs each position with the next token: prompts need two tokens")
        self._all = ["embed", *[self._unit(i) for i in range(self.layers)], "head", self._unit(self.layers)]
        self._units = list(self._all if units is None else units)
        if not self._units or self._units != self._all[:len(self._units)]:
            raise ValueError("units must be a causal prefix of the checkpoint's units")
        self._sublayers = {}
        for spec in c.blocks:
            self._sublayers[spec.mixer_sublayer_idx] = spec.block_idx
            if spec.ffn_sublayer_idx is not None:
                self._sublayers[spec.ffn_sublayer_idx] = spec.block_idx
        self._paths, self._taps = self._bind()
        self._roles, self._owners = self._assign_roles()

    # The layer graph.
    @staticmethod
    def _unit(index):
        return f"layer-{index:02d}"

    def _index(self, unit):
        return int(unit.removeprefix("layer-")) if unit.startswith("layer-") else None

    def _mtp(self, unit):
        return self._index(unit) == self.layers

    def _spec(self, index):
        return self.config.blocks[index]

    def _moe(self, unit):
        index = self._index(unit)
        return index is not None and (index == self.layers or self._spec(index).is_moe)

    def _expert_prefix(self, unit):
        index = self._index(unit)
        return MTP_UNIT_PREFIX if index == self.layers else f"layers.{self._spec(index).mixer_sublayer_idx}."

    def record_layer(self, unit):
        """A FITQ 2.0 record's ``layer``: each decoder block's consolidated mixer sublayer index (the sublayer its
        routed experts live under), ``config.n_sublayers`` (``params.json``'s ``n_layers``) for MTP, else -1."""
        index = self._index(unit)
        if index is None:
            return -1
        if index == self.layers:
            return self.config.n_sublayers
        return self._spec(index).mixer_sublayer_idx

    def _meta(self, index):
        """A fresh reference module of one block (``layers`` is the MTP block), on the meta device."""
        m = self._r.model
        with torch.device("meta"):
            if index == self.layers:
                return m.NemoChonkMTPDecoderLayer(self.config, self.config.mtp)
            return m.NemoChonkDecoderLayer(self.config, self._spec(index))

    def _bind(self):
        """Each unit's checkpoint names, by the reference's own bindings, as parameter paths in its block module, and
        the block's core projections by the input they share, in capture (and sealing) order."""
        with torch.device("meta"):
            whole = self._r.model.NemoChonkForConditionalGeneration(self.config, include_mtp=True, include_vision=False)
        bindings = whole.checkpoint_tensor_bindings()
        paths, taps = {}, {}
        blocks = [*whole.language_model.model.layers, whole.mtp.layers[0]]
        for index, block in enumerate(blocks):
            unit, owned = self._unit(index), {id(value): path for path, value in block.named_parameters()}
            prefixes = ((MTP_UNIT_PREFIX,) if index == self.layers else
                        tuple(f"layers.{i}." for i, b in self._sublayers.items() if b == index))
            paths[unit] = {name: owned[id(value)] for name, value in bindings.items()
                           if name.startswith(prefixes) and ".experts." not in name}
            if len(paths[unit]) != len(owned):
                raise ValueError(f"{unit}: reference parameters without a checkpoint binding")
            weight = {path.removesuffix(".weight"): name.removesuffix(".weight") for name, path in paths[unit].items()}
            spec = None if index == self.layers else self._spec(index)
            mixer = "self_attn" if spec is None else "mixer"
            attention = (("wq", "wk", "wv", "wo_gate") if spec is not None and spec.is_gdp else ("wq", "wk", "wv"))
            ffn = (None if spec is not None and not spec.has_ffn else
                   "mlp.shared_experts" if spec is None or spec.is_moe else "mlp")
            groups = dict(x=[f"{mixer}.{leaf}" for leaf in attention], o=[f"{mixer}.wo"])
            if ffn is not None:
                groups.update(ffn=[f"{ffn}.w1"], ffn_down=[f"{ffn}.w2"])
            taps[unit] = {tap: {weight[path]: path for path in leaves} for tap, leaves in groups.items()}
            if index == self.layers:
                # The envelope runs first: its output is the block's input.
                taps[unit] = dict(envelope={ENVELOPE: ENVELOPE}, **taps[unit])
            # A projection whose shared role stays native is no core module and is not tapped.
            taps[unit] = {tap: kept for tap, leaves in taps[unit].items()
                          if (kept := {name: path for name, path in leaves.items()
                                       if not stays_native(SHARED_ROLES.get(name + ".weight"))})}
        return paths, taps

    def units(self):
        return list(self._units)

    @property
    def complete(self):
        return self._units == self._all

    def tokens(self, unit):
        shift = int(self._mtp(unit))
        return sum(len(ids) - shift for ids in self.prompts)

    def modules(self, unit):
        """Core projections in capture order, then each expert's ``w1`` and ``w2``, experts ascending."""
        if unit == "embed":
            return []
        if unit == "head":
            return [self._core("output")]
        rows = [self._core(name) for leaves in self._taps[unit].values() for name in leaves]
        if self._moe(unit):
            prefix, drafter = self._expert_prefix(unit), self._mtp(unit)
            rows += [self._expert(f"{prefix}experts.{expert}.{part}", drafter)
                     for expert in range(self.config.moe.num_experts) for part in PARTS]
        return rows

    def _core(self, name):
        extent = self.inventory.get(name + ".weight")
        if extent is None or extent.dtype != "BF16" or len(extent.shape) != 2 or extent.shape[1] % 128:
            raise ValueError(f"missing or unreviewed projection: {name}")
        return Module(name, extent.shape[1], extent.shape[0], self.core_widths)

    def _expert(self, name, drafter):
        weight, scale = self.inventory.get(name + ".weight"), self.inventory.get(name + ".weight_scale")
        if (weight is None or scale is None or weight.dtype != "U8" or scale.dtype != "U8" or len(weight.shape) != 2
                or tuple(scale.shape) != (weight.shape[0], weight.shape[1] // 16) or weight.shape[1] % 64):
            raise ValueError(f"missing or unreviewed MXFP4 expert: {name}")
        return Module(name, weight.shape[1] * 2, weight.shape[0], (self.expert_bits,), True, drafter)

    # Audit: every source tensor gets exactly one role and one owning unit.
    def _assign_roles(self):
        roles, owners = {}, {}
        core = {module.source for unit in self._all for module in self.modules(unit) if not module.expert}
        mtp = self._unit(self.layers)
        for name in self.inventory:
            if name.startswith(EMBED_NATIVE):
                roles[name], owners[name] = "native", "embed"
            elif name in HEAD_NATIVE or name == "output.weight":
                roles[name], owners[name] = "core" if name in core else "native", "head"
            elif name in MTP_ENVELOPE or name == "mtp_norm.weight" or name.startswith(MTP_UNIT_PREFIX):
                owners[name] = mtp
                roles[name] = "drafter" if ".experts." in name else "core" if name in core else "native"
            elif name.startswith("layers."):
                sublayer = name.split(".")[1]
                if not sublayer.isdigit() or int(sublayer) not in self._sublayers:
                    raise ValueError(f"source tensor outside the block schedule: {name}")
                owners[name] = self._unit(self._sublayers[int(sublayer)])
                roles[name] = "expert" if ".experts." in name else "core" if name in core else "native"
            else:
                raise ValueError(f"source tensor has no role: {name}")
        missing = core - roles.keys()
        if missing:
            raise ValueError(f"quantized projection is absent from the source: {sorted(missing)[:4]}")
        return roles, owners

    def role(self, name):
        """``core``, ``expert``, ``drafter`` (the MTP block's MXFP4 experts) or ``native``."""
        return self._roles[name]

    def audit(self):
        """The inventory must be exactly the reference's tensor contract for this ``params.json``: every name, dtype
        and shape, the vision tower included."""
        expected = self.config.expected_tensor_contract(include_mtp=True, include_vision=self.config.vision is not None)
        actual = {name: (extent.dtype, tuple(extent.shape)) for name, extent in self.inventory.items()}
        if actual != expected:
            wrong = sorted(name for name in actual.keys() & expected.keys() if actual[name] != expected[name])
            raise ValueError(f"source tensors differ from the reference contract: "
                             f"missing={sorted(expected.keys() - actual.keys())[:4]} "
                             f"extra={sorted(actual.keys() - expected.keys())[:4]} dtype/shape={wrong[:4]}")
        counts, sizes = {}, {}
        for name, role in self._roles.items():
            counts[role] = counts.get(role, 0) + 1
            sizes[role] = sizes.get(role, 0) + self.inventory[name].nbytes
        return dict(adapter=self.name, layers=self.layers, mtp_layer=self.layers, units=len(self._all),
                    kinds={unit: self.kind(unit) for unit in self._all}, tensors=counts, source_bytes=sizes,
                    prompts=len(self.prompts), tokens=sum(len(ids) for ids in self.prompts))

    def working_set(self, workers):
        """Peak owners by name, from geometry: a routed layer's device bytes and local disk bytes. Unlike a SwiGLU
        family's, the widest expert input is ``w2``'s (7,168): its Hessians and encode set the per-slot size.
        Stage 0 shares one layer-level read-only ``H_all`` (``latent**2 * 4``); stage 1 uses per-worker strided
        ``h_prior`` (``hidden**2 * 4``) over shared ``PRIOR_SAMPLES`` int64 indices."""
        moe, tokens, width = self.config.moe, self.tokens("embed"), self.width
        latent, hidden, top_k = moe.expert_latent_dim, moe.expert_hidden_dim, moe.num_experts_per_tok
        stage_width = max(latent, hidden)
        chunk = CHUNK_ROWS * (latent * (4 + 2) + 4 + 4 + max(latent * 4, hidden * 4 * 3))
        batch = GROUP_SIZE * (3 * 4 * latent * hidden + 2 * 4 * hidden * hidden)
        exact_live_hessians = (latent * latent
                               + workers * (GROUP_SIZE * (latent * latent + hidden * hidden) + hidden * hidden)) * 4
        hessians = max(workers * (2 * GROUP_SIZE * stage_width * stage_width + hidden * hidden) * 4,
                       exact_live_hessians)
        device = dict(input_bank=tokens * latent * 2, output_sum=tokens * latent * 4,
                      routes=tokens * 2 * top_k * (4 + 4 + 4 + 3 * 8),
                      weights=2 * workers * GROUP_SIZE * 2 * latent * hidden * 2 + workers * 2 * latent * hidden * 4,
                      hessians=hessians,
                      workspace=(workers + 1) * chunk + calibrate.PRIOR_SAMPLES * 8
                      + workers * (batch + calibrate.hessian_blend_scratch_bytes(stage_width)))
        edge = tokens * self.config.wide_residual.num_residuals * width * 2
        return dict(device=device, disk=dict(edge=2 * edge, scratch=tokens * width * 2))

    # Reading.
    def read_plan(self, unit):
        core = sorted((self.inventory[name] for name, owner in self._owners.items()
                       if owner == unit and self._roles[name] not in ("expert", "drafter")),
                      key=lambda extent: (extent.file, extent.offset))
        if self._mtp(unit):
            # The MTP envelope needs the next token's embedding; ``embed`` writes it.
            core.append(self.inventory["tok_embeddings.weight"])
        plan = [sourcing.ReadUnit(f"{unit}/core", tuple(core), unit)]
        spec = self.expert_groups(unit)
        if spec is not None:
            prefix = self._expert_prefix(unit)
            for start in range(0, spec.count, spec.group_size):
                extents = tuple(self.inventory[f"{prefix}experts.{expert}.{part}.{leaf}"]
                                for expert in range(start, min(start + spec.group_size, spec.count))
                                for part in PARTS for leaf in ("weight", "weight_scale"))
                plan.append(sourcing.ReadUnit(f"{unit}/experts-{start:03d}", extents, unit,
                                              keep_original=self._mtp(unit)))
        return plan

    # Building the reference modules from one lease.
    def build(self, unit, tensors, context):
        device = context.device

        def owned(name):
            return torch.nn.Parameter(tensors[name].to(device, copy=True), requires_grad=False)
        m = self._r.model
        if unit == "embed":
            return SimpleNamespace(embedding=owned("tok_embeddings.weight"))
        if unit == "head":
            readout = m.WideResidualReadout(self.config.wide_residual.num_residuals)
            readout.read_logit = owned("wide_residual_readout.read_logit")
            return SimpleNamespace(readout=readout, norm=owned("norm.weight"), output=owned("output.weight"))
        index = self._index(unit)
        block = self._meta(index)
        for name, path in self._paths[unit].items():
            owner, _, leaf = path.rpartition(".")
            setattr(_attribute(block, owner) if owner else block, leaf, owned(name))
        if index != self.layers:
            return SimpleNamespace(block=block, index=index, norm=None)
        with torch.device("meta"):
            envelope = m.ScaledLinear(2 * self.width, self.width)
        envelope.weight = owned("mtp_linear.weight")
        # The token embedding stays on the host: only the rows of a record are gathered, never the table beside the
        # expert bank (a gather is exact on either device).
        return SimpleNamespace(block=block, index=index, norm=owned("mtp_norm.weight"), envelope=envelope,
                               norm_e=owned("mtp_norm_e.weight"), norm_h=owned("mtp_norm_h.weight"),
                               embedding=tensors["tok_embeddings.weight"].cpu().clone())

    def load_experts(self, module, tensors):
        """Reference only: copy one read unit's MXFP4 experts into the block's expert buffers."""
        moe = module.block.mlp
        device = moe.gate.weight.device
        for leaf in ("w1_weight", "w1_scale", "w2_weight", "w2_scale"):
            buffer = getattr(moe, f"experts_{leaf}")
            if buffer.is_meta:
                setattr(moe, f"experts_{leaf}", torch.zeros(buffer.shape, dtype=buffer.dtype, device=device))
        for name, value in tensors.items():
            expert, part, leaf = name.split(".experts.")[1].split(".")
            target = getattr(moe, f"experts_{part}_{'weight' if leaf == 'weight' else 'scale'}")
            target[int(expert)].copy_(value)

    # Calibration, in causal order.
    def _forward(self, module, hidden, ids=None):
        """One record through the block up to its FFN input, with the core projections tapped: ``(rows by tap,
        kept)``. ``kept`` is what the routed phase and ``finish`` read again: the mixer output, or for the MTP block
        the residual and the routed input. The FFN's shared or dense output is computed for its taps only. The MTP
        unit's ``hidden`` is the target's normed output and ``ids`` the record's tokens: its envelope comes first."""
        block, unit = module.block, self._unit(module.index)
        leaves = {tap: list(names.values()) for tap, names in self._taps[unit].items() if tap != "envelope"}
        seen = {}
        with _Taps(block, [path for paths in leaves.values() for path in paths]) as taps:
            if module.index == self.layers:
                hidden = self._envelope(module, hidden, ids, seen)
                residual, routed = self._mtp_mixer(block, hidden)
                block.mlp.forward_shared(block.ffn_input(residual))
                kept = dict(residual=residual, routed=routed)
            else:
                mixed = self._mixer(block, hidden)
                if block.mlp is not None:
                    ffn_in = block.ffn_input(mixed)
                    block.mlp.forward_shared(ffn_in) if block.spec.is_moe else block.mlp(ffn_in)
                kept = dict(mixer=taps.outputs(leaves["o"][0]))
            seen.update({tap: taps.inputs(paths[0]) for tap, paths in leaves.items()})
        return seen, kept

    def _mixer(self, block, streams):
        """The mixer and its stream write over a whole record: GDP in one chunked call, DSA ``QUERY_BLOCK`` queries at a
        time through the reference's KV and indexer state (its chunked prefill)."""
        if block.spec.is_gdp:
            return block.forward_mixer(streams, gdp_mode="chunked", gdp_chunk_size=GDP_CHUNK)[0]
        cache = self._r.model.NemoChonkKVCache()
        return torch.cat([block.forward_mixer(streams[start:start + QUERY_BLOCK], cache=cache)[0]
                          for start in range(0, len(streams), QUERY_BLOCK)])

    def _mtp_mixer(self, block, hidden):
        """The MTP block's attention and residual over a whole record, in query blocks: ``(residual, routed input)``."""
        state, residual, routed = None, [], []
        for start in range(0, len(hidden), QUERY_BLOCK):
            part, routed_in, state = block.forward_mixer(hidden[start:start + QUERY_BLOCK], state=state)
            residual.append(part)
            routed.append(routed_in)
        return torch.cat(residual), torch.cat(routed)

    def stages(self, module, context):
        unit, device = context.unit, context.device
        if unit == "embed":
            return
        if unit == "head":
            yield calibrate.Capture(modules={"output": module.output}, widths=self.core_widths,
                                    rows=lambda: (self._readout(module, record["hidden"])
                                                  for _, record in context.edge("hidden")))
            return
        weights = {tap: {name: self._projection(module, path).weight for name, path in leaves.items()}
                   for tap, leaves in self._taps[unit].items()}
        kept = context.state["kept"] = context.scratch("kept")

        def records():
            # The MTP unit pairs each record with its tokens (the envelope's next-token embedding).
            if self._mtp(unit):
                yield from ((state["hidden"], ids) for (_, state), ids in zip(context.edge("hidden"), self.prompts,
                                                                               strict=True))
            else:
                yield from ((state["hidden"], None) for _, state in context.edge("hidden"))
        if context.hessian is not None:
            # An encoding pass feeds each core Hessian during its one forward, one add per record in corpus order.
            hessians = {tap: context.hessian(next(iter(values.values())).shape[1]) for tap, values in weights.items()}
            with calibrate.HessianFeed(hessians, device) as feed:
                for hidden, ids in records():
                    seen, keep = self._forward(module, hidden, ids)
                    feed.add({tap: _fresh(seen[tap]) for tap in hessians})
                    kept.append(keep)
                    del seen, keep, hidden
            kept.complete()
            for tap, values in weights.items():
                yield calibrate.Capture(modules=values, widths=self.core_widths, hessian=hessians.pop(tap))
            return
        for hidden, ids in records():
            kept.append(self._forward(module, hidden, ids)[1])
        kept.complete()

        def rows(tap):
            # Verification: the few held-out records' inputs, computed again when they are asked for.
            return lambda: (self._forward(module, hidden, ids)[0][tap] for hidden, ids in records())
        for tap, values in weights.items():
            yield calibrate.Capture(modules=values, rows=rows(tap), widths=self.core_widths)

    def expert_groups(self, unit):
        if not self._moe(unit):
            return None
        moe = self.config.moe
        return calibrate.ExpertSpec(count=moe.num_experts, top_k=moe.num_experts_per_tok, width=moe.expert_latent_dim,
                                    group_size=GROUP_SIZE, stages=EXPERT_STAGES, bits=self.expert_bits,
                                    input_dtype=torch.bfloat16, chunk_rows=CHUNK_ROWS)

    def _routed_inputs(self, module, context):
        block = module.block
        if module.index == self.layers:
            return (record["routed"] for _, record in context.state["kept"].records("routed", device=context.device))
        return (block.shortcut_input(record["hidden"]) for _, record in context.edge("hidden"))

    def routes(self, module, context):
        """The reference's top-k, FP32 routing weights, and the BF16 latent rows the experts read."""
        moe = module.block.mlp
        for routed in self._routed_inputs(module, context):
            _, _, gamma, ids = moe.route(routed)
            latent, _ = moe.latent_input(routed, routed_act_quant="bf16")
            yield latent, ids, gamma

    def expert_math(self, module, context):
        return _Experts(self._expert_prefix(context.unit), module.block.mlp, self._r.ops)

    def _readout(self, module, streams):
        return module.readout.read_normed(streams, module.norm, self.config.norm_eps)

    def _target(self, module, streams, ids):
        """The head's boundary: the target's normed output at positions 0..T-2, the rows the drafter reads."""
        if len(streams) != len(ids):
            raise ValueError("the head's record and its tokens differ in length")
        return self._readout(module, streams)[:-1].contiguous()

    def _projection(self, module, path):
        return module.envelope if path == ENVELOPE else _attribute(module.block, path)

    def _embedded(self, module, ids, like):
        """The embedding of tokens 1..T-1 (the token each position drafts from), gathered on the host."""
        return F.embedding(ids[1:].cpu(), module.embedding).to(like.device)

    def _envelope(self, module, target, ids, seen):
        """The MTP block's input from the target's normed output at 0..T-2 (``target``, the head's boundary):
        ``mtp_linear`` over the normed next-token embedding beside the normed target, as ``NemoChonkMTP.forward``
        computes it (python/reference/families/nemochonk/model.py:1505-1511; no position is masked, and the block's
        residual and ``mtp_norm`` follow at :1527-1528). Where ``mtp_linear`` is a tapped core projection, its input goes
        to ``seen["envelope"]``, taken by a pre-hook on the projection itself; its shared role keeps it native now."""
        ops, eps = self._r.ops, self.config.norm_eps
        if len(ids) - 1 != len(target):
            raise ValueError("the MTP envelope pairs the target's rows 0..T-2 with tokens 1..T-1")
        e = ops.rms_norm(self._embedded(module, ids, target), module.norm_e, eps)
        h = ops.rms_norm(target, module.norm_h, eps)
        if "envelope" not in self._taps[self._unit(module.index)]:
            return module.envelope(torch.cat([e, h], dim=-1))
        hook = module.envelope.register_forward_pre_hook(lambda _, args: seen.__setitem__("envelope", args[0]))
        try:
            return module.envelope(torch.cat([e, h], dim=-1))
        finally:
            hook.remove()

    def _drafter(self, module):
        """``NemoChonkMTP`` over the unit's own envelope, block and ``mtp_norm``: the vendor's drafting step."""
        with torch.device("meta"):
            drafter = self._r.model.NemoChonkMTP(self.config)
        drafter.layers = torch.nn.ModuleList([module.block])
        if drafter.norm_e_weight is not None:          # its norm strategy decides whether the inputs are normed
            drafter.norm_e_weight, drafter.norm_h_weight = module.norm_e, module.norm_h
        drafter.mtp_linear, drafter.mtp_norm_weight = module.envelope, module.norm
        return drafter

    def finish(self, module, context, combined, bank):
        unit, device = context.unit, context.device
        if unit == "embed":
            for ids in self.prompts:
                yield dict(hidden=F.embedding(ids.to(device), module.embedding).repeat(
                    1, self.config.wide_residual.num_residuals))
            return
        if unit == "head":
            for (_, record), ids in zip(context.edge("hidden"), self.prompts, strict=True):
                yield dict(hidden=self._target(module, record["hidden"], ids))
            return
        block, offset = module.block, 0

        def routed(length):
            nonlocal offset
            if combined is None:
                raise ValueError(f"{unit} needs its routed sum")
            part, offset = combined.narrow(0, offset, length), offset + length
            return block.mlp.finish_routed(part, dtype=torch.bfloat16)
        kept = context.state["kept"].records(device=device)
        if module.index == self.layers:
            for _, record in kept:
                residual = record["residual"]
                out = block.forward_ffn(residual, routed(len(residual)))
                yield dict(hidden=self._r.ops.rms_norm((out.float() + residual.float()).to(residual.dtype),
                                                       module.norm, self.config.norm_eps))
            return
        for (_, state), (_, record) in zip(context.edge("hidden"), kept, strict=True):
            mixed = block.attention_wide_residual.write(state["hidden"], record["mixer"])
            if block.mlp is not None:
                mixed = block.forward_ffn(mixed, block.ffn_input(mixed),
                                          routed(len(mixed)) if block.spec.is_moe else None)
            yield dict(hidden=mixed)

    # Package metadata.
    def expert_patterns(self):
        """Only target experts are shared. The writer adds the drafter's to the compact views."""
        units = [unit for unit in self._units if self._moe(unit) and not self._mtp(unit)]
        if not units:
            return []
        sublayers = "|".join(str(self._spec(self._index(unit)).mixer_sublayer_idx) for unit in units)
        experts = "|".join(map(str, range(self.config.moe.num_experts)))
        return [rf"^layers\.(?:{sublayers})\.experts\.(?:{experts})\.(?:w1|w2)$"]

    def view_config(self, view, config, index):
        """``params.json`` with the view's declaration, and ``converted.PackMxfp4RoutedExperts`` false in every view,
        ``original`` too (agy, mail 31288): the loader and the reference read it as one global "stock all-MXFP4
        checkpoint" switch, so a stock loader fails closed on the package. ``tensor_storage`` and the safetensors
        headers decide per module: listed modules are EXL3; ``original``'s unlisted MTP experts (U8 ``weight`` and
        ``weight_scale``) are the source MXFP4 bytes."""
        config["quantization_config"]["safetensors_index"] = index
        config["converted"] = dict(config.get("converted", {}), PackMxfp4RoutedExperts=False)
        return config

    # The layer probe's reference forward and the held-out records.
    @property
    def reference_tokens(self):
        """Past the indexer's top-k several times, and longer than one query block."""
        topk = self.config.dsa.topk
        return max(REFERENCE_BUDGETS * topk, QUERY_BLOCK + topk)

    def probes(self, records):
        """Real held-out prompt tails; one is longer than the indexer's top-k and a query block even in the drafter, which
        sees one row fewer, so every DSA block selects a sparse subset across query blocks."""
        cutoff = max(self.config.dsa.topk, QUERY_BLOCK) + 2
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
        if self._mtp(unit):
            return "mtp"
        spec = self._spec(self._index(unit))
        return f"{'gdp' if spec.is_gdp else 'dsa'}, {spec.ffn_type}"

    def exact(self, unit):
        """Every unit: the reference sums the routed experts in FP32 in ascending expert order, ascending rows within
        each, exactly as the pass does, and its GEMMs do not depend on how rows are split."""
        return True

    def reference(self, unit, module, context):
        """The reference's one-call forward of ``unit`` for each input record (experts loaded)."""
        if unit == "embed":
            return None
        device = context.device
        if unit == "head":
            return (dict(hidden=module.readout.read_normed(record["hidden"], module.norm, self.config.norm_eps)[:-1])
                    for (_, record), ids in zip(context.edge("hidden"), self.prompts, strict=True))
        block = module.block
        if module.index == self.layers:
            # ``NemoChonkMTP.forward`` itself, envelope included, from the head's boundary and the next tokens.
            drafter = self._drafter(module)
            return (dict(hidden=drafter(self._embedded(module, ids, record["hidden"]), record["hidden"]))
                    for (_, record), ids in zip(context.edge("hidden"), self.prompts, strict=True))
        return (dict(hidden=block(record["hidden"], cache=self._r.model.NemoChonkKVCache(), gdp_mode="chunked",
                                  gdp_chunk_size=GDP_CHUNK)[0])
                for _, record in context.edge("hidden"))
