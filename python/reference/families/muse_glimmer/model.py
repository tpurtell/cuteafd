"""Muse-Glimmer-1.5-30B text decoder from the pinned official Transformers source.

One implementation shared by the fidelity golden and pure-CPU contract tests:
the official ``modeling_muse_glimmer`` classes, built one layer at a time on the
meta device and filled from the checkpoint's own BF16 safetensors. Every BF16
weight is promoted losslessly to IEEE F32 (including all four per-layer centered
RMSNorm weights, because ``MuseGlimmerTextCenteredRMSNorm`` computes
``1.0 + self.weight.float()`` in F32 rather than BF16). Only execution geometry
is adapted (fixed-M128 linears and norms, bounded 128-row eager attention tiles);
the official arithmetic is unchanged.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import struct

LOCK_PATH = Path(__file__).with_name("reference-lock.json")
CAST_LEDGER_PATH = Path(__file__).with_name("f32-cast-ledger.json")
LOCK = json.loads(LOCK_PATH.read_bytes())

CHECKPOINT = LOCK["checkpoint"]
REVISION = LOCK["snapshot_revision"]
TRANSFORMERS_VERSION = LOCK["transformers_version"]
TRANSFORMERS_REVISION = LOCK["transformers_revision"]
HEADERS_SHA256 = LOCK["headers_sha256"]
SHARDS = tuple(sorted(LOCK["shards"]))
SNAPSHOT_FILES = dict(LOCK["snapshot_files"])
TRANSFORMERS_FILES = dict(LOCK["transformers_files"])
SOURCE_PINS = {
    name: TRANSFORMERS_FILES[name]
    for name in (
        "models/muse_glimmer/modeling_muse_glimmer.py",
        "models/muse_glimmer/configuration_muse_glimmer.py",
        "masking_utils.py",
    )
}
PREFIX = "model.language_model."
HEAD = "lm_head.weight"
VISION_PREFIXES = (
    "model.vision_tower.",
    "model.vision_adapter.",
    "model.vision_projection.",
)
ROWS = 128
NORMS = ("MuseGlimmerRMSNorm", "MuseGlimmerTextCenteredRMSNorm")

ROOT_ARITHMETIC = {
    "source": (
        f"official pinned transformers {TRANSFORMERS_VERSION} ({TRANSFORMERS_REVISION[:12]}) "
        "muse_glimmer modeling (pinned SHA256), checkpoint BF16 tensors"
    ),
    "arithmetic": (
        "Reference computed strictly in IEEE F32 from the native BF16 checkpoint: every BF16 "
        "tensor (including centered RMSNorm weights, since official MuseGlimmerTextCenteredRMSNorm "
        "computes 1.0 + self.weight.float() in F32) upcast losslessly to F32; F32 activations, "
        "norms (pow(-0.5) on MuseGlimmerRMSNorm, rsqrt with post_norm_eps=1e-8 on centered post-norms), "
        "gated sliding-2048/NoPE-full eager attention, dense SwiGLU MLP, and output_multiplier + "
        "tanh-20 softcapped head; TF32 disabled, highest matmul precision; fixed-M128 linears/norms "
        "and 128-row causal attention tiles; MTP/cache off."
    ),
    "checkpoint_dtype": "bfloat16",
    "compute_dtype": "float32",
    "geometry": "tiled",
}


def sha256(path: Path | str) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_cast_ledger(expected_modeling_sha256: str | None = None) -> dict:
    """Ensure the F32 cast ledger matches the pinned modeling file with zero unreviewed casts."""
    ledger = json.loads(CAST_LEDGER_PATH.read_bytes())
    target_sha = expected_modeling_sha256 or SOURCE_PINS["models/muse_glimmer/modeling_muse_glimmer.py"]
    if (ledger.get("schema") != "cuteafd.muse_glimmer.f32-cast-ledger/1"
            or ledger.get("modeling_sha256") != target_sha
            or not ledger.get("casts")):
        raise ValueError("Muse-Glimmer F32 cast ledger schema or modeling digest differs")
    for section in ("casts", "vision_casts"):
        for row in ledger.get(section, []):
            if not row.get("output") or row["output"] == "review required":
                raise ValueError(f"Muse-Glimmer F32 cast ledger contains unreviewed row at line {row.get('line')}")
    return ledger


def source_identity() -> dict:
    """Bind the imported official modeling source and cast ledger to the pinned release bytes."""
    import transformers

    root = Path(transformers.__file__).resolve().parent
    if transformers.__version__ != TRANSFORMERS_VERSION:
        raise ValueError(
            f"Muse-Glimmer reference requires transformers {TRANSFORMERS_VERSION}, got {transformers.__version__}"
        )
    actual = {}
    for name in SOURCE_PINS:
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"official Muse-Glimmer source missing: {name}")
        actual[name] = sha256(path)
    if actual != SOURCE_PINS:
        raise ValueError("official Muse-Glimmer modeling source differs from the pinned release")
    verify_cast_ledger(actual["models/muse_glimmer/modeling_muse_glimmer.py"])
    return {
        "transformers": transformers.__version__,
        "transformers_revision": TRANSFORMERS_REVISION,
        **{Path(name).stem + "_sha256": value for name, value in actual.items()},
        "reference_lock_sha256": sha256(LOCK_PATH),
        "cast_ledger_sha256": sha256(CAST_LEDGER_PATH),
        "reference_adapter_sha256": sha256(__file__),
    }


def verify_checkpoint_lock(snapshot: Path | str, *, full_weights: bool = False) -> dict:
    """Verify snapshot metadata, safetensors headers, and (optionally) every shard payload."""
    from checkpoint_tokenizer import tokenizer_identity

    snapshot = Path(snapshot)
    if snapshot.name != REVISION:
        raise ValueError(
            f"Muse-Glimmer reference requires pinned revision {REVISION}, got {snapshot.name}"
        )
    for name, expected in SNAPSHOT_FILES.items():
        path = snapshot / name
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Muse-Glimmer snapshot file differs from lock: {name}")

    present_shards = {p.name for p in snapshot.glob("*.safetensors")}
    if present_shards != set(SHARDS):
        raise ValueError("Muse-Glimmer shard inventory differs from reference lock")

    index = json.loads((snapshot / "model.safetensors.index.json").read_bytes())["weight_map"]
    header_digest = hashlib.sha256()
    counts: Counter[str] = Counter()
    found: dict[str, str] = {}
    total_bytes = 0
    for name in SHARDS:
        path = snapshot / name
        expected_shard = LOCK["shards"][name]
        size = path.stat().st_size
        if size != expected_shard["bytes"]:
            raise ValueError(f"Muse-Glimmer shard size differs from lock: {name}")
        total_bytes += size
        with path.open("rb") as stream:
            width = struct.unpack("<Q", stream.read(8))[0]
            if not 0 < width <= min(100_000_000, size - 8):
                raise ValueError(f"invalid safetensors header length: {name}")
            raw = stream.read(width)
        header_digest.update(f"{name}:{size}:{hashlib.sha256(raw).hexdigest()}\n".encode())
        header = json.loads(raw)
        header.pop("__metadata__", None)
        cursor = 0
        for tensor, spec in sorted(header.items(), key=lambda pair: pair[1]["data_offsets"]):
            start, end = spec["data_offsets"]
            elem_width = {"BF16": 2, "F32": 4}.get(spec["dtype"])
            if (tensor in found or elem_width is None or start != cursor
                    or end - start != math.prod(spec["shape"]) * elem_width):
                raise ValueError(f"invalid tensor extent or dtype in {name}: {tensor}")
            found[tensor] = name
            counts[spec["dtype"]] += 1
            cursor = end
        if 8 + width + cursor != size:
            raise ValueError(f"safetensors payload extent mismatch: {name}")
        if full_weights and sha256(path) != expected_shard["sha256"]:
            raise ValueError(f"Muse-Glimmer shard payload SHA256 mismatch: {name}")

    if (header_digest.hexdigest() != HEADERS_SHA256
            or found != index
            or len(found) != LOCK["tensor_count"]
            or dict(counts) != LOCK["tensor_dtypes"]
            or total_bytes != LOCK["total_shard_bytes"]):
        raise ValueError("Muse-Glimmer checkpoint headers or tensor inventory differ from reference lock")

    tok = tokenizer_identity(snapshot)
    if tok.get("tokenizer_sha256") != SNAPSHOT_FILES["tokenizer.json"]:
        raise ValueError("Muse-Glimmer tokenizer digest differs from reference lock")

    return {
        "checkpoint": CHECKPOINT,
        "snapshot_revision": snapshot.name,
        "config_sha256": SNAPSHOT_FILES["config.json"],
        "headers_sha256": header_digest.hexdigest(),
        "shards": len(SHARDS),
        "total_shard_bytes": total_bytes,
        "tensor_count": len(found),
        "tensor_dtypes": dict(counts),
        "weight_payloads_verified": full_weights,
        **tok,
    }


def validate_config(config) -> None:
    """Validate the pinned Muse-Glimmer-1.5-30B text decoder geometry."""
    full = [i for i, kind in enumerate(config.layer_types) if kind == "full_attention"]
    nope = [i for i, theta in enumerate(config.layer_rope_theta) if not theta]
    if (config.num_hidden_layers != 52
            or config.hidden_size != 6656
            or config.intermediate_size != 19968
            or config.vocab_size != 202048
            or full != list(range(3, 52, 4))
            or nope != full
            or set(config.layer_types) != {"sliding_attention", "full_attention"}
            or config.num_attention_heads != 32
            or config.num_key_value_heads != 2
            or config.head_dim != 128
            or config.sliding_window != 2048
            or config.hidden_activation != "silu"
            or config.attention_bias
            or config.tie_word_embeddings
            or config.rms_norm_eps != 1e-5
            or config.post_norm_eps != 1e-8
            or config.qk_scale_factor != 3.87
            or config.output_multiplier != 0.19611613513818404
            or config.final_logit_softcapping != 20.0):
        raise ValueError("Muse-Glimmer text geometry differs from the pinned checkpoint")
    if (config.rope_parameters.get("rope_type") != "default"
            or config.rope_parameters.get("rope_theta") != 500000.0
            or any(theta not in (0, config.rope_parameters["rope_theta"]) for theta in config.layer_rope_theta)):
        raise ValueError("per-layer RoPE theta differs from the single shared rotary table")


def load_official(snapshot: Path | str, *, verify_lock: bool = True, full_weights: bool = False):
    """Return the official modeling module and text config (eager attention, no cache)."""
    snapshot = Path(snapshot)
    if snapshot.name != REVISION:
        raise ValueError("Muse-Glimmer reference requires the pinned official checkpoint revision")
    source_identity()
    if verify_lock:
        verify_checkpoint_lock(snapshot, full_weights=full_weights)
    from transformers.models.muse_glimmer import configuration_muse_glimmer as configuration
    from transformers.models.muse_glimmer import modeling_muse_glimmer as reference

    raw = json.loads((snapshot / "config.json").read_bytes())
    if raw.get("model_type") != "muse_glimmer":
        raise ValueError("Muse-Glimmer reference requires model_type='muse_glimmer'")
    config = configuration.MuseGlimmerTextConfig(**raw["text_config"])
    config._attn_implementation = "eager"
    config.use_cache = False
    validate_config(config)
    return reference, config


def configure_f32() -> dict:
    """Strict IEEE F32 arithmetic for the reference (TF32 off everywhere)."""
    import torch

    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return {
        "dtype": "float32",
        "matmul_precision": torch.get_float32_matmul_precision(),
        "torch_matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
    }


class Checkpoint:
    """Map the official safetensors by name; read one tensor at a time."""

    def __init__(self, snapshot: Path | str):
        self.snapshot = Path(snapshot)
        self.index = json.loads((self.snapshot / "model.safetensors.index.json").read_bytes())["weight_map"]
        self.headers: dict[str, dict] = {}
        self.files: dict[str, object] = {}
        self.read_bytes = 0
        self.read_seconds = 0.0

    def descriptor(self, name: str):
        shard = self.index[name]
        if shard not in self.headers:
            with (self.snapshot / shard).open("rb") as stream:
                count = struct.unpack("<Q", stream.read(8))[0]
                self.headers[shard] = json.loads(stream.read(count))
        return shard, self.headers[shard][name]

    def shards(self, names):
        return sorted({self.index[name] for name in names})

    def missing(self, names):
        return [s for s in self.shards(names) if not (self.snapshot / s).is_file()]

    def get(self, name: str, device: str = "cpu"):
        import time
        from safetensors import safe_open

        shard, descriptor = self.descriptor(name)
        started = time.monotonic()
        if shard not in self.files:
            self.files[shard] = safe_open(str(self.snapshot / shard), framework="pt", device="cpu")
        value = self.files[shard].get_tensor(name).to(device=device, copy=True)
        self.read_seconds += time.monotonic() - started
        self.read_bytes += descriptor["data_offsets"][1] - descriptor["data_offsets"][0]
        return value

    def close(self):
        self.files.clear()


def _module():
    from transformers.models.muse_glimmer import modeling_muse_glimmer as reference

    return reference


def outer_tensor_names(stage: str = "final") -> list[str]:
    """Checkpoint tensor names required by outer embedding or final head stages."""
    embed = [PREFIX + "embed_tokens.weight"]
    return embed if stage == "embed" else embed + [PREFIX + "norm.weight", HEAD]


def layer_tensor_names(checkpoint: Checkpoint, index: int) -> list[str]:
    """Sorted checkpoint tensor names belonging to decoder layer ``index``."""
    prefix = f"{PREFIX}layers.{index}."
    return sorted(k for k in checkpoint.index if k.startswith(prefix))


def check_layer(checkpoint: Checkpoint, config, index: int):
    """Shape/dtype preflight against headers only; no tensor bytes are read."""
    import torch

    reference = _module()
    with torch.device("meta"):
        layer = reference.MuseGlimmerTextDecoderLayer(config, index)
    expected = {**dict(layer.named_parameters()), **dict(layer.named_buffers())}
    stored = set(layer_tensor_names(checkpoint, index))
    names = {f"{PREFIX}layers.{index}.{name}" for name in expected}
    if stored != names:
        raise ValueError(
            f"layer {index} tensors differ from the official module: "
            f"extra {sorted(stored - names)[:4]} missing {sorted(names - stored)[:4]}"
        )
    for name, value in expected.items():
        _, descriptor = checkpoint.descriptor(f"{PREFIX}layers.{index}.{name}")
        if list(descriptor["shape"]) != list(value.shape) or descriptor["dtype"] not in ("BF16", "F32"):
            raise ValueError(
                f"layer {index} {name}: checkpoint {descriptor['dtype']} {descriptor['shape']} "
                f"differs from expected {list(value.shape)}"
            )
    return layer


def check_all(checkpoint: Checkpoint, config) -> int:
    """Header-only preflight for outer LM tensors, every decoder layer, and vision exclusion."""
    expected = set(outer_tensor_names("final"))
    for name, shape in (
        (PREFIX + "embed_tokens.weight", [config.vocab_size, config.hidden_size]),
        (PREFIX + "norm.weight", [config.hidden_size]),
        (HEAD, [config.vocab_size, config.hidden_size]),
    ):
        _, descriptor = checkpoint.descriptor(name)
        if list(descriptor["shape"]) != shape or descriptor["dtype"] not in ("BF16", "F32"):
            raise ValueError(f"outer tensor {name}: checkpoint {descriptor['dtype']} {descriptor['shape']}")
    for index in range(config.num_hidden_layers):
        check_layer(checkpoint, config, index)
        expected.update(layer_tensor_names(checkpoint, index))
    excluded = {k for k in checkpoint.index if k.startswith(VISION_PREFIXES)}
    if expected & excluded or (expected | excluded) != set(checkpoint.index):
        extra = sorted(set(checkpoint.index) - (expected | excluded))[:4]
        missing = sorted(expected - set(checkpoint.index))[:4]
        raise ValueError(f"unexpected Muse-Glimmer tensor inventory: extra={extra} missing={missing}")
    return len(expected)


def load_layer(checkpoint: Checkpoint, config, index: int, *, device: str = "cuda", dtype=None):
    """Build the official layer on meta and fill it from the checkpoint.

    ``dtype=torch.float32`` promotes every BF16 weight losslessly to IEEE F32
    (including the four centered RMSNorm weights, because official
    ``MuseGlimmerTextCenteredRMSNorm`` computes ``1.0 + self.weight.float()`` in F32).
    ``dtype=None`` keeps checkpoint dtypes (BF16).
    """
    import torch

    layer = check_layer(checkpoint, config, index)
    for name, _ in list(layer.named_parameters()) + list(layer.named_buffers()):
        value = checkpoint.get(f"{PREFIX}layers.{index}.{name}", device)
        if dtype is not None and value.is_floating_point():
            value = value.to(dtype)
        parent, _, leaf = name.rpartition(".")
        owner = layer.get_submodule(parent) if parent else layer
        if leaf in owner._parameters:
            owner._parameters[leaf] = torch.nn.Parameter(value, requires_grad=False)
        else:
            owner._buffers[leaf] = value
    checkpoint.close()
    if any(t.is_meta for t in (*layer.parameters(), *layer.buffers())):
        raise ValueError(f"layer {index} contains unmaterialized meta tensors")
    if dtype is not None and any(
        t.is_floating_point() and t.dtype != dtype for t in (*layer.parameters(), *layer.buffers())
    ):
        raise ValueError(f"layer {index} contains non-{dtype} floating tensors")
    return layer.eval()


def load_outer(checkpoint: Checkpoint, config, *, device: str = "cuda", dtype=None, head: bool = True):
    """Embedding (with weightless RMSNorm), rotary table, and optional final norm + untied head."""
    import torch

    reference = _module()
    with torch.device("meta"):
        embed = reference.MuseGlimmerTextNormedEmbedding(
            config.vocab_size, config.hidden_size, config.pad_token_id, config.rms_norm_eps
        )
        norm = reference.MuseGlimmerRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
    with torch.device(device):
        rotary = reference.MuseGlimmerTextRotaryEmbedding(config)
    modules = {}
    targets = [(embed, "weight", PREFIX + "embed_tokens.weight")]
    if head:
        targets.append((norm, "weight", PREFIX + "norm.weight"))
    for module, name, key in targets:
        value = checkpoint.get(key, device)
        if dtype is not None:
            value = value.to(dtype)
        module._parameters[name] = torch.nn.Parameter(value, requires_grad=False)
    modules.update(embed=embed.eval(), rotary=rotary.eval())
    if head:
        weight = checkpoint.get(HEAD, device)
        modules.update(norm=norm.eval(), head=weight.to(dtype) if dtype is not None else weight)
    checkpoint.close()
    return modules


def logits(hidden, head, config, linear=None):
    """Official head: lm_head, x output_multiplier, tanh softcap 20 (final norm applied before)."""
    import torch
    import torch.nn.functional as F

    value = (linear or F.linear)(hidden, head)
    value = value * config.output_multiplier
    value = value / config.final_logit_softcapping
    value = torch.tanh(value)
    return value * config.final_logit_softcapping


def layer_mask(config, index: int, length: int, *, device, dtype, rows=None):
    """Official eager additive mask (causal, plus kv > q - sliding_window on sliding layers)."""
    import torch

    rows = rows if rows is not None else (0, length)
    q = torch.arange(*rows, device=device)[:, None]
    k = torch.arange(length, device=device)[None, :]
    allowed = k <= q
    if config.layer_types[index] == "sliding_attention":
        allowed &= k > q - config.sliding_window
    mask = torch.zeros(allowed.shape, device=device, dtype=dtype)
    return mask.masked_fill_(~allowed, torch.finfo(dtype).min)[None, None]


def layer_forward(layer, config, index: int, hidden, rotary, *, mask=None):
    """Run the unchanged official decoder layer on one unpadded window [1, T, H]."""
    import torch

    length = hidden.shape[1]
    positions = torch.arange(length, device=hidden.device)[None]
    embeddings = rotary(hidden, positions) if config.layer_rope_theta[index] else None
    if mask is None:
        mask = layer_mask(config, index, length, device=hidden.device, dtype=hidden.dtype)
    return layer(
        hidden,
        position_embeddings=embeddings,
        attention_mask=mask,
        position_ids=positions,
        past_key_values=None,
    )


def causal_tiles(official):
    """Official eager attention per 128-row query tile with fixed key extent start+128.

    A row's matmul and softmax shapes depend only on its position, never on the
    window length, while preserving the exact causal + sliding-window mask.
    """
    def forward(module, query, key, value, attention_mask=None, scaling=1.0, dropout=0.0, **kwargs):
        import torch
        import torch.nn.functional as F

        if module.training or dropout or attention_mask is None:
            raise ValueError("tiled attention expects masked inference")
        length = query.shape[-2]
        outputs = []
        for start in range(0, length, ROWS):
            count = min(ROWS, length - start)
            extent = start + ROWS
            pad = max(0, extent - length)
            q = F.pad(query[..., start:start + count, :], (0, 0, 0, ROWS - count))
            k = F.pad(key[..., :extent, :], (0, 0, 0, pad))
            v = F.pad(value[..., :extent, :], (0, 0, 0, pad))
            mask = attention_mask[..., start:start + count, :extent]
            mask = F.pad(mask, (0, pad, 0, ROWS - count), value=torch.finfo(mask.dtype).min)
            result, weights = official(module, q, k, v, mask, scaling, dropout=0.0, **kwargs)
            outputs.append(result[:, :count])
            del weights
        return torch.cat(outputs, dim=1), None

    return forward


def fixed_rows(forward):
    """Run a row-local norm module on 128-row tiles for prefix-invariant CUDA reductions."""
    def tiled(self, x):
        import torch

        flat = x.reshape(-1, x.shape[-1])
        outputs = []
        for start in range(0, flat.shape[0], ROWS):
            chunk = flat[start:start + ROWS]
            count = chunk.shape[0]
            if count != ROWS:
                padded = chunk.new_zeros((ROWS, chunk.shape[-1]))
                padded[:count].copy_(chunk)
                chunk = padded
            outputs.append(forward(self, chunk)[:count])
        out = torch.cat(outputs) if outputs else forward(self, x)
        return out.reshape(*x.shape[:-1], out.shape[-1])

    return tiled


@contextmanager
def geometry(reference):
    """Fixed-M128 linears and norms plus 128-row causal eager attention tiles."""
    import torch
    import torch.nn.functional as F
    import shape_invariant

    previous = (F.linear, torch.einsum, reference.eager_attention_forward)
    norms = {name: getattr(reference, name).forward for name in NORMS}
    F.linear = shape_invariant.linear
    torch.einsum = shape_invariant.einsum
    reference.eager_attention_forward = causal_tiles(previous[2])
    for name, forward in norms.items():
        getattr(reference, name).forward = fixed_rows(forward)
    try:
        yield
    finally:
        F.linear, torch.einsum, reference.eager_attention_forward = previous
        for name, forward in norms.items():
            getattr(reference, name).forward = forward


def generation_stop_ids(snapshot: Path | str) -> tuple[tuple[int, ...], int]:
    """Read pinned (eos_token_ids, pad_token_id) from generation_config.json."""
    cfg = json.loads((Path(snapshot) / "generation_config.json").read_text())
    raw_eos = cfg.get("eos_token_id")
    eos = (raw_eos,) if isinstance(raw_eos, int) else tuple(raw_eos or ())
    pad = cfg.get("pad_token_id")
    if not eos or not all(isinstance(t, int) for t in eos) or not isinstance(pad, int):
        raise ValueError(f"invalid Muse-Glimmer generation_config.json stop tokens: {cfg}")
    return eos, pad


def load_model_bf16(
    snapshot: Path | str,
    *,
    device: str = "cuda:0",
    full_weights: bool = False,
    attn_implementation: str = "sdpa",
    load_vision: bool = True,
):
    """Load verified MuseGlimmerForConditionalGeneration in native BF16 for local HF generation."""
    import torch
    from transformers.models.muse_glimmer import MuseGlimmerForConditionalGeneration

    snapshot = Path(snapshot)
    source_identity()
    verify_checkpoint_lock(snapshot, full_weights=full_weights)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, info = MuseGlimmerForConditionalGeneration.from_pretrained(
        str(snapshot),
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation=attn_implementation,
        use_kernels=False,
        output_loading_info=True,
    )
    if any(info.values()):
        raise ValueError(f"incomplete official Muse-Glimmer BF16 load: {info}")
    if any(p.dtype != torch.bfloat16 for p in model.parameters()):
        raise ValueError("expected all official Muse-Glimmer parameters to load as BF16")
    model.eval()
    if load_vision:
        return model.to(device)
    model.model.language_model.to(device)
    model.lm_head.to(device)
    return model


def greedy_ids(
    model,
    prompt_ids: list[int],
    max_tokens: int,
    *,
    eos_token_ids: tuple[int, ...] | list[int],
    prefill_chunk: int = 1024,
) -> list[int]:
    """Bounded-memory chunked prefill + logits_to_keep=1 greedy decode for Muse-Glimmer."""
    import torch

    if not prompt_ids:
        raise ValueError("empty prompt_ids")
    if prefill_chunk <= 0:
        raise ValueError("prefill_chunk must be positive")
    eos_set = set(eos_token_ids)
    device = next(model.lm_head.parameters()).device
    total = len(prompt_ids)
    full_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    positions = torch.arange(total + max_tokens, dtype=torch.long, device=device).unsqueeze(0)
    cache = None
    generated: list[int] = []
    try:
        with torch.inference_mode():
            start = 0
            while start + prefill_chunk < total:
                end = start + prefill_chunk
                out = model.model.language_model(
                    input_ids=full_ids[:, start:end],
                    position_ids=positions[:, start:end],
                    past_key_values=cache,
                    use_cache=True,
                )
                cache = out.past_key_values
                start = end
            output = model(
                input_ids=full_ids[:, start:total],
                position_ids=positions[:, start:total],
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            cache = output.past_key_values
            for i in range(max_tokens):
                step = output.logits[:, -1].argmax(dim=-1, keepdim=True)
                token = int(step.item())
                generated.append(token)
                if token in eos_set or i + 1 == max_tokens:
                    break
                output = model(
                    input_ids=step,
                    position_ids=positions[:, total + i : total + i + 1],
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                cache = output.past_key_values
    finally:
        del cache
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return generated
