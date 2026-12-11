"""Amazon Ergo: the source (BF16) forward on MCQ's calibration contract, for the reply-reference pass.

``reply_ref.py --family ergo`` drives it like any MCQ adapter: ``units``, ``read_plan``,
``build``, ``stages``, ``expert_groups``, ``routes``, ``expert_math`` and ``finish``. It encodes
nothing: there are no capture stages, no package metadata and no reference preflight, so an MCQ
encode recipe cannot use it yet (``capture`` refuses).

The layer arithmetic is the pinned vendor decoder (Transformers 5.25.0 ``modeling_ergo``,
verified by ``families.ergo.golden.configured_vendor``): exact pre-``o_proj`` attention from the
vendor's own projections, norms, RoPE, mask and eager attention, the residual gates and the
FFN finish. Routes are the vendor router's native top eight; weights come from the pinned tensor
mapping (``golden.native_state_entry``). Experts are streamed per group as row slices of the
stacked ``feed_forward.{up,down}_proj`` tensors.

Ported from the legacy ``ergo.source_pass`` (#573, job 9767) with the same arithmetic, so it
writes the byte-identical sidecar for Ergo-bf16@f47e685e (#588).

Units, in causal order: ``embed`` and ``layer-00`` .. ``layer-63``. Layer 0 is dense (no routed
experts); layers 1..63 are routed.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from panel_corpus import HeldoutLengthWitness, V3_PANEL

from .. import calibrate, source as sourcing
from ..fork import REPOSITORY

REFERENCE = REPOSITORY / "python/reference"
SOURCE_REPO = "Amazon-FMR/Ergo-bf16"
SOURCE_REVISION = "f47e685ec4b5095a0880e05cc514a4026859f9ed"
TEMPLATE_SHA256 = "e97f1384e4a5379843a16a329a5eb049e1ee51d4018525bd96685cfe389e871a"
VOCABULARY = 262144
EXPERT_PARTS = ("up_proj", "down_proj")
GROUP_SIZE = 16                                # experts per read unit: orchestration, not numerics
CHUNK_ROWS = 2048
# How the panel is rendered for this family (panel_corpus does the rest).
CHAT = dict(enable_thinking=True, date_string="2026-12-02", tokenize=True, add_generation_prompt=True,
            return_dict=False, padding=False, truncation=False)


# The held-out 32K source the corpus must render to exactly, with the source's own tokenizer.
LENGTH_WITNESS = HeldoutLengthWitness(
    SOURCE_REPO, SOURCE_REVISION, V3_PANEL.revision, "lc-32k-hold-02", "32k",
    "79581a199ef8a4fcacf08b3bcc99faf7e6aed404261ecb1f1eef756a363876d9",
    45581, "c9f70f4cc09c64bd1672fc478eea6be39ee9febcb05ba004da266c1ea9735339",
)


def native_tokenizer(snapshot):
    """The checkpoint's own ErgoTokenizer under the pinned Transformers, with its chat template checked."""
    import transformers

    snapshot = Path(snapshot)
    if snapshot.name != SOURCE_REVISION or transformers.__version__ != "5.25.0":
        raise ValueError("Ergo calibration requires its pinned source and Transformers 5.25.0")
    tokenizer = transformers.AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    if (tokenizer.__class__.__name__ != "ErgoTokenizer" or len(tokenizer) != VOCABULARY
            or hashlib.sha256(tokenizer.chat_template.encode()).hexdigest() != TEMPLATE_SHA256):
        raise ValueError("Ergo vocabulary, tokenizer class or chat template differs from the source")
    return tokenizer


def reference():
    """The pinned Ergo reference modules: the tensor mapping, the vendor loader and the source contract."""
    if str(REFERENCE) not in sys.path:
        sys.path.insert(0, str(REFERENCE))
    from families.ergo import golden, sources
    return golden, sources


# The vendor decoder layer, split at the routed boundary.
class AttentionContext:
    """One layer's causal mask and RoPE cache, built once for the longest prompt.

    ``pre_o`` is the vendor's eager attention up to the input of ``self_attn.o_proj``, bit for bit:
    no per-record mask or FP64 RoPE recomputation and no forward hooks.
    """

    def __init__(self, family, index, max_len):
        from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        self.max_len = int(max_len)
        self.kind = family.config.layer_types[index]
        self.apply_rotary_pos_emb = family.vendor.apply_rotary_pos_emb
        self.attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface("eager", family.vendor.eager_attention_forward)
        positions = torch.arange(self.max_len, device=family.device).unsqueeze(0)
        dummy = torch.empty((1, self.max_len, 1), dtype=torch.float32, device=family.device)
        mask_fn = create_causal_mask if self.kind == "full_attention" else create_sliding_window_causal_mask
        previous = family.config._attn_implementation
        try:
            family.config._attn_implementation = "eager"
            self.mask = mask_fn(config=family.config, inputs_embeds=dummy, attention_mask=None, cache=None,
                                position_ids=positions)
        finally:
            family.config._attn_implementation = previous
        self.rope = family.rotary(dummy, positions, self.kind) if self.kind in family.rotary.rope_type else None

    def pre_o(self, module, hidden):
        """The exact input of ``self_attn.o_proj`` for one record."""
        seq_len = hidden.shape[1]
        if seq_len > self.max_len:
            raise ValueError(f"Ergo sequence length {seq_len} exceeds the attention context's {self.max_len}")
        attn = module.self_attn
        hidden_states = module.input_layernorm(hidden).to(attn.o_proj.weight.dtype)
        input_shape = hidden_states.shape[:-1]
        qkv_states = attn.qkv_proj(hidden_states).view(*input_shape, -1, attn.head_dim)
        kv_heads = attn.config.num_key_value_heads
        query_states, key_states, value_states = qkv_states.split(
            (attn.config.num_attention_heads, kv_heads, kv_heads), dim=-2)
        query_states = attn.q_norm(query_states).transpose(1, 2)
        key_states = attn.k_norm(key_states).transpose(1, 2)
        value_states = value_states.transpose(1, 2)
        if self.rope is not None:
            cos, sin = self.rope
            query_states, key_states = self.apply_rotary_pos_emb(query_states, key_states, cos[:, :seq_len],
                                                                 sin[:, :seq_len])
        if attn.qk_scale is not None:
            qk_scale = attn.qk_scale.to(query_states.dtype)
            query_states = query_states * qk_scale
            key_states = key_states * qk_scale
        mask = None if self.mask is None else self.mask[:, :, :seq_len, :seq_len]
        attn_output, _ = self.attention_interface(attn, query_states, key_states, value_states, mask, dropout=0.0,
                                                  scaling=attn.scaling, sliding_window=attn.sliding_window)
        return attn_output.reshape(*input_shape, -1).contiguous()


def attention_residual(module, hidden, output_input):
    projected = module.self_attn.o_proj(output_input)
    return module.attention_residual_gate(module.post_attention_layernorm(projected.float()), hidden)


def feed_forward_input(module, residual):
    return module.pre_feedforward_layernorm(residual).to(module.self_attn.o_proj.weight.dtype)


def feed_forward_from_inputs(module, residual, inputs, routed=None):
    """Finish one record from its normalized BF16 FFN input.

    ``routed`` is the summed routed output, already cast to BF16 as the vendor does before the
    shared add; None runs the vendor MLP (the dense layer 0).
    """
    x = inputs.reshape(*residual.shape[:-1], inputs.shape[-1])
    if routed is None:
        output = module.mlp(x)
    else:
        output = routed.reshape_as(x) + module.mlp.shared_experts(x)
    return module.feedforward_residual_gate(module.post_feedforward_layernorm(output.float()), residual)


def candidates(gate, logits, ids, branch_dtype):
    """The next eight experts by the corrected ranking, each substituted for the lowest-ranked native
    route (native slot order kept), with the vendor's normalization and BF16 route weight."""
    scores = logits.sigmoid()
    ranking = scores + gate.e_score_correction_bias
    weakest = ranking.gather(1, ids).argsort(dim=1, descending=True, stable=True)[:, -1:]
    near = ranking.scatter_(1, ids, -torch.inf).topk(gate.top_k, dim=1, sorted=True).indices
    probabilities = scores.gather(1, near)
    native = scores.gather(1, ids)
    hypothetical = native[:, None, :].expand(-1, gate.top_k, -1).clone()
    hypothetical.scatter_(2, weakest[:, None, :].expand(-1, gate.top_k, -1), probabilities[:, :, None])
    gamma = probabilities / (hypothetical.sum(-1) + 1e-20) * gate.routed_scaling_factor
    return near.to(torch.int32), gamma.to(branch_dtype).float()


class _Workspace:
    def __init__(self, width, intermediate, device, rows=CHUNK_ROWS):
        self.inputs = torch.empty((rows, width), dtype=torch.bfloat16, device=device)
        self.active = torch.empty((rows, intermediate), dtype=torch.bfloat16, device=device)
        self.outputs = torch.empty((rows, width), dtype=torch.bfloat16, device=device)


class _Experts:
    """Ergo expert arithmetic: ReLU² of the input-major up projection, then down and the expert's RMS norm."""

    def __init__(self, prefix, width, intermediate, norm):
        self.prefix, self.width, self.intermediate, self.norm = prefix, width, intermediate, norm

    def workspace(self, device):
        return _Workspace(self.width, self.intermediate, device)

    def name(self, expert, part):
        return f"{self.prefix}feed_forward.experts.{expert}.{part}"

    def weights(self, tensors, expert):
        parts = {part: tensors[self.name(expert, part)][0] for part in EXPERT_PARTS}
        return dict(parts, norm=self.norm.weight[expert])

    def capture(self, stage, chunk, restored, gamma, workspace):
        raise NotImplementedError("the Ergo adapter runs the reply-reference source pass only; it encodes nothing")

    def down_input(self, chunk, restored, workspace):
        count = len(chunk)
        inputs, active = workspace.inputs[:count], workspace.active[:count]
        inputs.copy_(chunk)
        torch.mm(inputs, restored["up_proj"], out=active)
        # The vendor branch applies ReLU, then the square, in BF16.
        return active.relu_().square_()

    def down(self, activation, restored, workspace):
        out = workspace.outputs[:len(activation)]
        torch.mm(activation, restored["down_proj"], out=out)
        # ErgoExpertNorm: FP32 RMS norm, the expert's learned scale, back to the branch dtype.
        normalized = F.rms_norm(out.float(), (self.width,), eps=self.norm.eps)
        return (normalized * restored["norm"]).to(out.dtype)

    def forward(self, chunk, restored, workspace):
        return self.down(self.down_input(chunk, restored, workspace), restored, workspace)


class Adapter:
    name = "ergo"
    chat = CHAT
    heldout_length_witness = LENGTH_WITNESS
    combined_dtype = torch.bfloat16     # the vendor casts the routed sum to BF16 before the shared add

    @staticmethod
    def corpus_options(snapshot):
        return dict(tokenizer=native_tokenizer(snapshot))

    def __init__(self, source, prompts, *, units=None):
        """``source`` is a ``SnapshotSource`` of the pinned Ergo-bf16 revision; ``prompts`` the
        calibration token rows in corpus order; ``units`` a causal prefix starting at ``embed``."""
        golden, sources = reference()
        self.golden, self.sources = golden, sources
        self.source, self.inventory = source, source.inventory()
        self.config, self.vendor = golden.configured_vendor(sources.validate_metadata(source.snapshot))
        self.layers, self.width = sources.LAYERS, sources.HIDDEN
        self.experts, self.top_k, self.intermediate = sources.EXPERTS, sources.TOPK, sources.INTERMEDIATE
        self.prompts = [ids.reshape(-1).to(torch.int64) for ids in prompts]
        self.max_len = max((ids.numel() for ids in self.prompts), default=1)
        self._all = ["embed", *[self._unit(i) for i in range(self.layers)]]
        self._units = list(self._all if units is None else units)
        if [unit for unit in self._all if unit in self._units] != self._units or self._units[:1] != ["embed"]:
            raise ValueError("units must start at the embedding and keep the causal order")
        self._rotary = {}

    @property
    def numeric_files(self):
        """This file, the reference mapping and source contract, and the vendor model it executes."""
        return (__file__, self.golden.__file__, self.sources.__file__, self.vendor.__file__)

    def pins(self):
        """The pinned Transformers release whose Ergo files ``configured_vendor`` verified by hash."""
        return dict(transformers=dict(version=self.sources.TRANSFORMERS_VERSION,
                                      revision=self.sources.TRANSFORMERS_REVISION,
                                      files=self.sources.TRANSFORMERS_FILES))

    @staticmethod
    def _unit(index):
        return f"layer-{index:02d}"

    @staticmethod
    def _index(unit):
        return int(unit.removeprefix("layer-"))

    def units(self):
        return list(self._units)

    def tokens(self, unit):
        return sum(ids.numel() for ids in self.prompts)

    # Reading.
    def _stacks(self, index):
        return {part: f"layers.{index}.feed_forward.{part}" for part in EXPERT_PARTS}

    def read_plan(self, unit):
        if unit == "embed":
            return [sourcing.ReadUnit("embed/core", (self.inventory["tok_embeddings.weight"],), unit)]
        index = self._index(unit)
        stacks = set(self._stacks(index).values())
        core = sorted((extent for name, extent in self.inventory.items()
                       if name.startswith(f"layers.{index}.") and name not in stacks),
                      key=lambda extent: (extent.file, extent.offset))
        plan = [sourcing.ReadUnit(f"{unit}/core", tuple(core), unit)]
        spec = self.expert_groups(unit)
        if spec is not None:
            math = _Experts(f"layers.{index}.", self.width, self.intermediate, None)
            for start in range(0, spec.count, spec.group_size):
                extents = tuple(self.inventory[stack].rows(expert, expert + 1, math.name(expert, part))
                                for expert in range(start, min(start + spec.group_size, spec.count))
                                for part, stack in self._stacks(index).items())
                plan.append(sourcing.ReadUnit(f"{unit}/experts-{start:03d}", extents, unit))
        return plan

    # Building the vendor layer from one lease.
    def _attention_family(self, device):
        if device not in self._rotary:
            rotary = self.vendor.ErgoRotaryEmbedding(self.config, device="cpu").to(device).eval()
            self._rotary[device] = SimpleNamespace(config=self.config, vendor=self.vendor, rotary=rotary,
                                                   device=device)
        return self._rotary[device]

    def build(self, unit, tensors, context):
        device = context.device
        if unit == "embed":
            return SimpleNamespace(embedding=tensors["tok_embeddings.weight"].to(device, copy=True))
        index = self._index(unit)
        prefix = f"layers.{index}."
        with torch.device("meta"):
            layer = self.vendor.ErgoDecoderLayer(self.config, index)
        state = {}
        for name, value in tensors.items():
            target, tensor = self.golden.native_state_entry(name.removeprefix(prefix), value.to(device, copy=True))
            state[target] = tensor
        missing, unexpected = layer.load_state_dict(state, strict=False, assign=True)
        routed = {f"mlp.experts.{part}" for part in EXPERT_PARTS} if index else set()
        if set(missing) != routed or unexpected:
            raise ValueError(f"Ergo layer {index} core state differs from the vendor inventory")
        for part in EXPERT_PARTS if index else ():
            # Streamed: the stacks stay on the meta device with their checkpoint dtype.
            meta = getattr(layer.mlp.experts, part)
            setattr(layer.mlp.experts, part, torch.nn.Parameter(meta.to(torch.bfloat16), requires_grad=False))
        attention = AttentionContext(self._attention_family(device), index, self.max_len)
        return SimpleNamespace(layer=layer.eval(), attention=attention, index=index)

    # The source forward, in causal order.
    def _residual(self, module, hidden):
        return attention_residual(module.layer, hidden, module.attention.pre_o(module.layer, hidden))

    def stages(self, module, context):
        """No captures: only the routed input boundary, kept on layer scratch for ``routes``/``finish``."""
        if context.unit == "embed":
            return
        store = context.scratch("mlp")
        for _, state in context.edge("hidden"):
            store.append(dict(normalized=feed_forward_input(module.layer, self._residual(module, state["hidden"]))))
        store.complete()
        context.state["mlp"] = store
        yield from ()

    def expert_groups(self, unit):
        if unit == "embed" or self._index(unit) == 0:
            return None
        return calibrate.ExpertSpec(count=self.experts, top_k=self.top_k, width=self.width, group_size=GROUP_SIZE,
                                    stages=(("up_proj",), ("down_proj",)), input_dtype=torch.bfloat16,
                                    chunk_rows=CHUNK_ROWS)

    def routes(self, module, context):
        """The vendor's native unsorted top eight, then the next eight by the corrected ranking."""
        gate = module.layer.mlp.gate
        for _, record in context.state["mlp"].records("normalized", device=context.device):
            hidden = record["normalized"].reshape(-1, self.width)
            logits, gamma, ids = gate(hidden)
            near, near_gamma = candidates(gate, logits, ids, hidden.dtype)
            yield hidden, ids, gamma, near, near_gamma

    def expert_math(self, module, context):
        return _Experts(f"layers.{module.index}.", self.width, self.intermediate,
                        module.layer.mlp.experts.post_expert_norm)

    def finish(self, module, context, combined, bank):
        device = context.device
        if context.unit == "embed":
            for ids in self.prompts:
                yield dict(hidden=F.embedding(ids.to(device), module.embedding).unsqueeze(0))
            return
        offset = 0
        records = zip(context.edge("hidden"), context.state["mlp"].records("normalized", device=device), strict=True)
        for (_, state), (_, kept) in records:
            residual = self._residual(module, state["hidden"])
            x = feed_forward_input(module.layer, residual)
            if not torch.equal(x, kept["normalized"]):
                raise ValueError(f"{context.unit} attention boundary is not reproducible on this device")
            routed = None
            if combined is not None:
                count = x.shape[-2]
                routed = combined.narrow(0, offset, count)
                offset += count
            yield dict(hidden=feed_forward_from_inputs(module.layer, residual, x, routed))
