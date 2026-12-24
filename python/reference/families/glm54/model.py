"""GLM-5.4 (``glm_loop``) text decoder from the pinned official Transformers source.

The official ``modeling_glm_loop`` classes, built one physical layer at a time and
filled from the BF16 checkpoint promoted losslessly to IEEE F32. This module owns
what the official text model's forward does around its layers: the order of the
106 logical layers, the damp gates, and which keys, values and top-k lists a later
layer reads. Execution geometry is adapted (fixed-M128 linears and norms, 128-row
attention and indexer query tiles); the arithmetic per row stays the official one.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

CHECKPOINT = "zai-org/GLM-5.4-BF16"
REVISION = "a546af7b525aac32187222e5fcff6a67ed960a08"
SNAPSHOT_PINS = {
    "config.json": "ba027299a802475dab5c850239736383e191098fe92ab003166aa18e67ea8ff0",
    "model.safetensors.index.json": "a5bf1d80e3bd13d0d3009512c8757010d05adf0cd8573247d2d38d59c5d49b15",
    "tokenizer.json": "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d",
}
# huggingface/transformers#52355; not in a release yet.
TRANSFORMERS_REVISION = "253bd4a79290501c0b8872347e2ce5a15a237566"
SOURCE_PINS = {
    "models/glm_loop/modeling_glm_loop.py": "2d5160fcabc47d26b7e97d932111cf12a40b8d9313cbbb87d2f096cf7063b413",
    "models/glm_loop/configuration_glm_loop.py": "fd5b9aae0e58d90fd347cfbc15c729f95091c8c93171c1cafdc3942b5aecc5b2",
    "masking_utils.py": "02b57054f1090f847466869d7e7d4d73b2a43ed7ac36c4d97dd4bc52ac70bce3",
    "modeling_rope_utils.py": "5b3fbc516d1448db9d8b4bc0539377e07729b4c9c2fd58a1a7dde2a54284bcca",
    "activations.py": "898ec4040e653ba829a6d7503b165b41355eca51eace036ac22c2e5e8f40e09b",
    "integrations/latent_attention.py": "55c08f929cd85a5f82eff2a0395d2fc87691eef2bccfe8a45e6585b1b4ebd4fb",
}
CAST_LEDGER = Path(__file__).with_name("f32-cast-ledger.json")
PREFIX = "model.language_model."
EMBED, NORM, HEAD = PREFIX + "embed_tokens.weight", PREFIX + "norm.weight", "lm_head.weight"
ROWS = 128
SPAN = 1024  # key extent step of the attention tiles


def sha256(path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_snapshot_pins(snapshot):
    snapshot = Path(snapshot)
    if snapshot.name != REVISION:
        raise ValueError(f"GLM-5.4 reference requires revision {REVISION}, got {snapshot.name}")
    for name, expected in SNAPSHOT_PINS.items():
        if sha256(snapshot / name) != expected:
            raise ValueError(f"GLM-5.4 snapshot file differs from its pin: {name}")


def source_identity() -> dict:
    """The imported official source, byte for byte, plus the reviewed cast ledger."""
    import transformers
    root = Path(transformers.__file__).resolve().parent
    for name, expected in SOURCE_PINS.items():
        if not (root / name).is_file() or sha256(root / name) != expected:
            raise ValueError(f"GLM-5.4 reference requires transformers {TRANSFORMERS_REVISION}: {name} differs")
    if json.loads(CAST_LEDGER.read_bytes())["modeling_sha256"] != SOURCE_PINS["models/glm_loop/modeling_glm_loop.py"]:
        raise ValueError("the F32 cast ledger was written for another modeling file")
    return {"transformers": transformers.__version__, "transformers_revision": TRANSFORMERS_REVISION,
            **{Path(name).stem + "_sha256": value for name, value in SOURCE_PINS.items()},
            "cast_ledger_sha256": sha256(CAST_LEDGER), "reference_adapter_sha256": sha256(__file__)}


def load_official(snapshot):
    """The official modeling module and its full config, eager and without cache."""
    source_identity()
    from transformers.models.glm_loop import configuration_glm_loop, modeling_glm_loop
    raw = json.loads((Path(snapshot) / "config.json").read_bytes())
    if raw.get("model_type") != "glm_loop":
        raise ValueError("GLM-5.4 reference requires model_type glm_loop")
    config = configuration_glm_loop.GlmLoopConfig(**raw)
    text = config.text_config
    text._attn_implementation = "eager"
    text._experts_implementation = "eager"
    if text.index_topk % ROWS or text.indexer_types[0] != "full" or text.moe_router_dtype != "float32":
        raise ValueError("unsupported GLM-5.4 indexer or router configuration")
    return modeling_glm_loop, config


# --- logical layers ---------------------------------------------------------------


@dataclass(frozen=True)
class Step:
    """One logical layer: which physical layer runs, and its place in the loop."""
    physical: int
    cycle: int | None  # None in prelude and coda
    first: bool        # first layer of a cycle: its input is the damp gate's anchor
    last: bool         # last layer of a cycle: its output is blended with the anchor
    selector: int      # physical layer whose indexer chose the tokens this layer reads

    @property
    def selects(self):
        return not self.cycle and self.physical == self.selector

    def writes(self):
        names = [f"topk{self.selector}"] if self.selects else []
        if self.cycle == 0:
            names.append(f"kv{self.physical}")
        if self.first:
            names.append(f"anchor{self.cycle}")
        return names

    def reads(self):
        names = [] if self.selects else [f"topk{self.selector}"]
        if self.cycle:
            names.append(f"kv{self.physical}")
        if self.last:
            names.append(f"anchor{self.cycle}")
        return names


def plan(config) -> list[Step]:
    """The official order: prelude, each cycle over the same layers, coda.

    A shared layer reads the selection of the last full layer before it; later
    cycles never select, so the coda continues cycle 0's chain by the same rule.
    """
    selectors = []
    for physical, kind in enumerate(config.indexer_types):
        selectors.append(physical if kind == "full" else selectors[-1])
    start, stop = config.loop_prelude_layers, config.loop_prelude_layers + config.loop_layers

    def step(physical, cycle=None):
        return Step(physical, cycle, cycle is not None and physical == start,
                    cycle is not None and physical == stop - 1, selectors[physical])
    steps = [step(i) for i in range(start)]
    for cycle in range(config.loop_cycles):
        steps += [step(i, cycle) for i in range(start, stop)]
    steps += [step(i) for i in range(stop, config.num_hidden_layers)]
    if len(steps) != config.effective_num_hidden_layers:
        raise ValueError("logical layer count differs from the official config")
    return steps


def live_after(steps, index) -> list[str]:
    """Carried tensors written up to logical layer ``index`` that a later one still reads."""
    later = {name for step in steps[index + 1:] for name in step.reads()}
    return [name for step in steps[:index + 1] for name in step.writes() if name in later]


# --- checkpoint -------------------------------------------------------------------


def gate_names(cycle):
    return {leaf: f"loop_region_gate_1_{cycle}.{leaf}" for leaf in ("weight", "bias")}


def meta_layer(reference, config, physical):
    import torch
    with torch.device("meta"):
        return reference.GlmLoopDecoderLayer(config, physical)


def layer_sources(layer, physical):
    """Official state name -> checkpoint tensor, or one tuple of tensors per expert."""
    prefix = f"{PREFIX}layers.{physical}."
    sources = {}
    for name, value in layer.state_dict().items():
        expert = prefix + "mlp.experts.{}.{}_proj.weight"
        if name == "mlp.experts.gate_up_proj":
            sources[name] = [(expert.format(e, "gate"), expert.format(e, "up")) for e in range(len(value))]
        elif name == "mlp.experts.down_proj":
            sources[name] = [(expert.format(e, "down"),) for e in range(len(value))]
        else:
            sources[name] = prefix + name
    return sources


def layer_contract(reference, config, step) -> dict:
    """Checkpoint name -> (shape, dtype) for everything logical layer ``step`` reads."""
    layer = meta_layer(reference, config, step.physical)
    state, contract = layer.state_dict(), {}
    for name, source in layer_sources(layer, step.physical).items():
        shape = list(state[name].shape)
        if isinstance(source, str):
            contract[source] = (shape, "F32" if name.endswith("e_score_correction_bias") else "BF16")
            continue
        for parts in source:
            for part in parts:
                contract[part] = ([shape[1] // len(parts), shape[2]], "BF16")
    if step.last:
        names = gate_names(step.cycle)
        contract[names["weight"]] = ([1, config.hidden_size], "BF16")
        contract[names["bias"]] = ([1], "BF16")
    return contract


def outer_contract(config) -> dict:
    return {EMBED: ([config.vocab_size, config.hidden_size], "BF16"), NORM: ([config.hidden_size], "BF16"),
            HEAD: ([config.vocab_size, config.hidden_size], "BF16")}


def check_all(checkpoint, reference, config) -> int:
    """Headers only: exact inventory, shapes and dtypes. The tower and the MTP layer are not read here."""
    contract = outer_contract(config)
    for step in plan(config):
        contract.update(layer_contract(reference, config, step))
    checkpoint.check(contract)
    mtp = tuple(f"{PREFIX}layers.{config.num_hidden_layers + i}." for i in range(config.num_nextn_predict_layers))
    rest = {n for n in checkpoint.index if not n.startswith(("model.visual.", *mtp))}
    if rest != set(contract):
        raise ValueError(f"unexpected GLM-5.4 tensor inventory: {sorted(rest ^ set(contract))[:6]}")
    return len(contract)


def set_tensor(module, name, value):
    import torch
    parent, _, leaf = name.rpartition(".")
    owner = module.get_submodule(parent)
    if leaf in owner._parameters:
        owner._parameters[leaf] = torch.nn.Parameter(value, requires_grad=False)
    else:
        owner._buffers[leaf] = value


def load_layer(checkpoint, reference, config, step):
    """The official layer in F32, plus this cycle's damp gate when the layer ends a cycle."""
    import torch
    layer = meta_layer(reference, config, step.physical)
    state = layer.state_dict()
    for name, source in layer_sources(layer, step.physical).items():
        if isinstance(source, str):
            set_tensor(layer, name, checkpoint.load(source))
            continue
        # One slot at a time, so only one expert exists twice while the stack fills.
        stack = torch.empty(state[name].shape, dtype=torch.float32, device=checkpoint.device)
        for slot, parts in zip(stack, source, strict=True):
            for target, part in zip(slot.chunk(len(parts), dim=0), parts, strict=True):
                target.copy_(checkpoint.load(part))
        set_tensor(layer, name, stack)
    gate = None
    if step.last:
        with torch.device("meta"):
            gate = reference.GlmLoopDampGate(config)
        for leaf, source in gate_names(step.cycle).items():
            set_tensor(gate, leaf, checkpoint.load(source))
    checkpoint.close()
    for module in (layer, gate):
        for name, value in (module.state_dict() if module is not None else {}).items():
            if value.is_meta or value.dtype != torch.float32:
                raise ValueError(f"layer {step.physical} {name} is not a loaded F32 tensor")
    return layer.eval(), gate


# --- forward ----------------------------------------------------------------------


def rope_index(reference, config, window):
    """Official T, H, W positions [3, 1, tokens] of a window with images."""
    import torch
    from types import MethodType, SimpleNamespace
    official = reference.GlmLoopModel
    owner = SimpleNamespace(config=config)
    owner.get_vision_position_ids = MethodType(official.get_vision_position_ids, owner)
    ids = torch.tensor([window["tokens"]])
    kinds = torch.zeros_like(ids)
    for span in window["media"]:
        kinds[0, span["start"]:span["start"] + span["len"]] = 1
    grids = torch.tensor([span["grid"] for span in window["media"]])
    return official.get_rope_index(owner, ids, kinds, image_grid_thw=grids)[0]


def additive_mask(create, config, hidden, positions):
    """GlmLoopTextModel.forward's masks for one unpadded, uncached window."""
    import torch
    mask = create(config=config, inputs_embeds=hidden, attention_mask=None, cache=None, position_ids=positions,
                  allow_is_causal_skip=False)
    if mask.dtype != torch.bool:
        return mask
    return torch.zeros_like(mask, dtype=hidden.dtype).masked_fill_(~mask, torch.finfo(hidden.dtype).min)


def damp_blend(gate, anchor, hidden):
    import torch
    import torch.nn.functional as F
    # No eps argument, as in the official code: torch adds the FP32 epsilon for BF16 and F32 inputs alike.
    beta = torch.sigmoid(gate(F.rms_norm(anchor, (anchor.shape[-1],))))
    return anchor + beta * (hidden - anchor)


def step_forward(reference, config, step, module, rotary, hidden, carry):
    """Run logical layer ``step`` on one window [1, T, H]; returns hidden and what it produced."""
    import torch
    layer, gate = module
    sequence = torch.arange(hidden.shape[1], device=hidden.device)[None]
    positions = carry.get("positions", sequence)
    written = {f"anchor{step.cycle}": hidden} if step.first else {}
    prefix = window_mask = None
    if step.cycle:
        prefix = carry[f"kv{step.physical}"].split([config.kv_lora_rank, config.qk_rope_head_dim], dim=-1)
        window_mask = additive_mask(reference.create_sliding_window_causal_mask, config, hidden, sequence)
    output, selection, key_values = layer(
        hidden, attention_mask=additive_mask(reference.create_causal_mask, config, hidden, sequence),
        position_ids=positions, position_embeddings=rotary(hidden, positions), cache=None,
        prev_topk_indices=None if step.selects else carry[f"topk{step.selector}"],
        loop_prefix_key_values=prefix, loop_window_mask=window_mask)
    if step.selects:
        written[f"topk{step.selector}"] = selection
    if step.cycle == 0:
        written[f"kv{step.physical}"] = torch.cat(key_values, dim=-1)
    if step.last:
        written["unblended"] = output
        output = damp_blend(gate, {**carry, **written}[f"anchor{step.cycle}"], output)
    return output, written


# --- fixed geometry ---------------------------------------------------------------


def causal_tiles(official):
    """Official eager attention per 128-row query tile over the keys below the next multiple of 1024.

    A tile's shape depends only on its position, never on the window length, and the
    banks are cut once per 1024 rows. Cycle 1 passes two banks of the window's length
    side by side; every tile keeps both, still under one softmax.
    """
    def forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        import torch
        import torch.nn.functional as F
        length = query.shape[-2]
        banks, rest = divmod(key.shape[-2], length)
        if module.training or dropout or rest or banks not in (1, 2) or attention_mask.shape[-1] != key.shape[-2]:
            raise ValueError("tiled attention expects masked, uncached inference")
        floor = torch.finfo(attention_mask.dtype).min

        def below(tensor, extent, fill=0.0):
            parts = [part[..., :extent, :] for part in tensor.split(length, dim=-2)]
            if extent > length:
                parts = [F.pad(part, (0, 0, 0, extent - length), value=fill) for part in parts]
            return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-2)
        outputs = []
        for first in range(0, length, SPAN):
            keys, values = below(key, first + SPAN), below(value, first + SPAN)
            masks = below(attention_mask[..., first:first + SPAN, :].transpose(-1, -2), first + SPAN, floor)
            for start in range(first, min(first + SPAN, length), ROWS):
                count = min(ROWS, length - start)
                mask = masks[..., start - first:start - first + count].transpose(-1, -2)
                result, _ = official(module, F.pad(query[..., start:start + count, :], (0, 0, 0, ROWS - count)),
                                     keys, values, F.pad(mask, (0, 0, 0, ROWS - count), value=floor), scaling,
                                     dropout=0.0, **kwargs)
                outputs.append(result[:, :count])
        return torch.cat(outputs, dim=1), None
    return forward


class _Keys(Exception):
    """Carries the indexer keys out of the official forward."""


class _CaptureKeys:
    def update_compressed_states(self, keys, *_):
        raise _Keys(keys)


class _WindowKeys:
    def __init__(self, keys):
        self.keys = keys

    def update_compressed_states(self, *_):
        return self.keys


def tiled_indexer(official):
    """The unchanged official indexer on 128 query rows at a time; no shape depends on the text's length.

    Keys come from one pass over the window whose linears and norm run on fixed rows.
    Each query tile is padded to 128 rows and meets the keys below the next multiple of
    1024, like the attention tiles, through the official cache hook. Otherwise a longer
    text could round its scores differently and select other tokens at the cutoff.
    """
    from families.mistral_large4.model import stable_index_selection

    def forward(self, hidden_states, q_resid, position_embeddings, attention_mask, compression_mask=None, cache=None):
        import torch
        import torch.nn.functional as F
        if cache is not None:
            raise ValueError("tiled indexer expects uncached inference")
        length = hidden_states.shape[1]
        width = min(self.index_topk, length)
        floor = torch.finfo(attention_mask.dtype).min
        selected = []
        with stable_index_selection():
            try:
                official(self, hidden_states, q_resid, position_embeddings, attention_mask, cache=_CaptureKeys())
            except _Keys as captured:
                keys = captured.args[0]
            for start in range(0, length, ROWS):
                count = min(ROWS, length - start)
                extent = (start // SPAN + 1) * SPAN

                def rows(tensor):
                    return F.pad(tensor[:, start:start + count], (0, 0, 0, ROWS - count))
                mask = F.pad(attention_mask[:, start:start + count, :extent],
                             (0, max(0, extent - length), 0, ROWS - count), value=floor)
                ids = official(self, rows(hidden_states), rows(q_resid), tuple(rows(p) for p in position_embeddings),
                               mask, cache=_WindowKeys(F.pad(keys[:, :extent], (0, 0, 0, max(0, extent - length)))))
                # Ascending ids. Later positions fill a list only when every earlier one is in it,
                # so the row's own position can stand in for them.
                own = torch.arange(start, start + count, device=ids.device, dtype=ids.dtype)[None, :, None]
                ids = torch.minimum(ids[:, :count, :width], own)
                selected.append(torch.cat([ids, own.expand(1, -1, width - ids.shape[-1])], dim=-1))
        return torch.cat(selected, dim=1)
    return forward


def stable_indexer(official):
    """Untiled official indexer; only the order of exact ties is fixed (to the lower position)."""
    from families.mistral_large4.model import stable_index_selection

    def forward(*args, **kwargs):
        with stable_index_selection():
            return official(*args, **kwargs)
    return forward


@contextmanager
def official_geometry(reference):
    previous = reference.GlmLoopIndexer.forward
    reference.GlmLoopIndexer.forward = stable_indexer(previous)
    try:
        yield
    finally:
        reference.GlmLoopIndexer.forward = previous


@contextmanager
def geometry(reference):
    import torch.nn.functional as F
    import shape_invariant
    from families.mistral_large4.model import fixed_rows
    previous = (F.linear, F.rms_norm, F.layer_norm, reference.eager_attention_forward,
                reference.GlmLoopIndexer.forward, reference.GlmLoopRMSNorm.forward)

    def rms_norm(x, shape):
        return fixed_rows(lambda _, rows: previous[1](rows, shape))(None, x)

    def layer_norm(x, *args):
        return fixed_rows(lambda _, rows: previous[2](rows, *args))(None, x)
    F.linear, F.rms_norm, F.layer_norm = shape_invariant.linear, rms_norm, layer_norm
    reference.eager_attention_forward = causal_tiles(previous[3])
    reference.GlmLoopIndexer.forward = tiled_indexer(previous[4])
    reference.GlmLoopRMSNorm.forward = fixed_rows(previous[5])
    try:
        yield
    finally:
        (F.linear, F.rms_norm, F.layer_norm, reference.eager_attention_forward,
         reference.GlmLoopIndexer.forward, reference.GlmLoopRMSNorm.forward) = previous


def check_gate_epsilon(device):
    """The gate norm has no eps argument: prove which one this torch build adds on this device."""
    import torch
    import torch.nn.functional as F
    generator = torch.Generator().manual_seed(0)
    x = (torch.randn(4, 6144, generator=generator) * 1e-3).to(device)
    epsilon = torch.finfo(torch.float32).eps
    for dtype in (torch.bfloat16, torch.float32):
        value = x.to(dtype)
        wanted = value.double() * (value.double().square().mean(-1, keepdim=True) + epsilon).rsqrt()
        error = ((F.rms_norm(value, (6144,)).double() - wanted).abs() / wanted.abs().clamp_min(1e-30)).max().item()
        # Half a BF16 step, or F32 noise. The BF16 epsilon would be off by a factor of 80 here.
        if error > (2 ** -8 if dtype == torch.bfloat16 else 1e-5):
            raise ValueError(f"F.rms_norm does not add the FP32 epsilon for {dtype} on {device}: {error}")
