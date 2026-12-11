"""Ergo's source (BF16) forward on MCQ's calibration contract, for passes that encode nothing.

``reply_ref.py`` drives it like an MCQ adapter: ``units``, ``read_plan``, ``build``,
``stages``, ``expert_groups``, ``routes``, ``expert_math`` and ``finish``. The layer
arithmetic is the pinned official decoder through ``ergo.forward`` (exact pre-o_proj
attention, the residual gates and the FFN finish) and the vendor router with
``ergo.routing.candidates``; weights come from the pinned tensor mapping
(``families.ergo.golden.native_state_entry``). Experts are streamed per group as
row slices of the stacked ``feed_forward.{up,down}_proj`` tensors. Encoding Ergo
still runs ``ergo/run.py``: this adapter has no capture stages.
"""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from ergo import forward, routing
from ergo.prepare_corpus import LENGTH_WITNESS, native_tokenizer
from mcq import calibrate, source as sourcing

REFERENCE = Path(__file__).resolve().parents[2] / "python/reference"
EXPERT_PARTS = ("up_proj", "down_proj")
GROUP_SIZE = 16
CHUNK_ROWS = 2048
CHAT = dict(enable_thinking=True, date_string="2026-12-02", tokenize=True, add_generation_prompt=True,
            return_dict=False, padding=False, truncation=False)


def reference():
    if str(REFERENCE) not in sys.path:
        sys.path.insert(0, str(REFERENCE))
    from families.ergo import golden, sources
    return golden, sources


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
        raise NotImplementedError("the Ergo source pass encodes nothing; Ergo encodes with ergo/run.py")

    def down_input(self, chunk, restored, workspace):
        count = len(chunk)
        inputs, active = workspace.inputs[:count], workspace.active[:count]
        inputs.copy_(chunk)
        torch.mm(inputs, restored["up_proj"], out=active)
        # The pinned Ergo branch applies ReLU then square in BF16.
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
        return dict(tokenizer=native_tokenizer(Path(snapshot)))

    def __init__(self, source, prompts, *, units=None):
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
        return (__file__, forward.__file__, routing.__file__, self.golden.__file__, self.sources.__file__,
                self.vendor.__file__)

    def pins(self):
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
        attention = forward.AttentionContext(self._attention_family(device), index, self.max_len)
        return SimpleNamespace(layer=layer.eval(), attention=attention, index=index)

    # The source forward, in causal order.
    def _residual(self, module, hidden):
        return forward.attention_residual(module.layer, hidden, module.attention.pre_o(module.layer, hidden))

    def stages(self, module, context):
        """No captures: only the routed input boundary, kept on layer scratch for ``routes``/``finish``."""
        if context.unit == "embed":
            return
        store = context.scratch("mlp")
        for _, state in context.edge("hidden"):
            store.append(dict(normalized=forward.feed_forward_input(module.layer, self._residual(module, state["hidden"]))))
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
            near, near_gamma = routing.candidates(gate, logits, ids, hidden.dtype)
            yield hidden, ids, gamma, near, near_gamma

    def expert_math(self, module, context):
        return _Experts(f"layers.{module.index}.", self.width, self.intermediate, module.layer.mlp.experts.post_expert_norm)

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
            x = forward.feed_forward_input(module.layer, residual)
            if not torch.equal(x, kept["normalized"]):
                raise ValueError(f"{context.unit} attention boundary is not reproducible on this device")
            routed = None
            if combined is not None:
                count = x.shape[-2]
                routed = combined.narrow(0, offset, count)
                offset += count
            yield dict(hidden=forward.feed_forward_from_inputs(module.layer, residual, x, routed))
