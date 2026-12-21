"""Qwen4-35B-A3B (``Qwen4MoeForConditionalGeneration``, ``qwen4_moe``): the MCQ family adapter.

The block arithmetic is the vendor's own: Transformers 5.26.0 (the release whose model files
``python/reference/families/qwen4_moe/reference-lock.json`` pins), which the pinned
``third_party/transformers`` fork does not carry. It runs from the overlay that
``qwen4_moe_vendor.sh`` installs, on ``PYTHONPATH`` in place of the fork; ``pins()`` refuses any
other source.

Every decoder layer is the vendor ``Qwen4MoeTextDecoderLayer`` run whole: a gated DeltaNet
(``linear_attention``) or QSA-indexed attention (``indexed_attention``) between two
hyper-connection mixers, then the routed MoE with its sigmoid-gated shared expert. Calibration
records the core inputs with forward hooks in one vendor forward per prompt (activations are the
original model's), and the next boundary is the vendor forward again with the attention output
and the routed sum supplied: the attention as recorded, the routed sum as the pass's ascending
FP32 sum of source experts. Layer 1 also carries the per-layer n-gram embedding (PLE): its 41 GB
table is read in native units, only the rows the prompts look up are gathered (``gather``), and
the vendor PLE arithmetic runs on them unchanged. The package stores that table as the official
FP8 release does (``stored``, ``extras``).

Units, in causal order: ``embed`` (token embedding and the native vision tower), ``layer-00`` ..
``layer-NN``, ``head`` (the final hyper-connection mixer and the vocabulary head) and, in an MC
or FITQ 2.0 recipe, ``mtp`` (the MTP drafter, ask #250). Boundaries are the vendor's flattened
stream layout ``[1, T, hc_count * hidden]`` in BF16. ``head`` passes the target's last decoder
output on to ``mtp``, which runs the vendor ``MtpLayerHC`` as its drafting step does (that output
at positions 0..T-2 beside the embedding of tokens 1..T-1) and writes the drafter's output. The
drafter's core projections (``fc_embedding``, ``fc_hidden``, attention, indexer ``index_qk_proj``,
and shared expert) follow the core bitrate (``core_widths`` / ``core_code``; kept BF16 in MC
``original``), its routed experts follow the expert allocation (``drafter=True``; kept BF16 in MC
``original``), and norms, routers, and hyper-connection mixers stay native. A plain recipe has no
compact view: there ``head`` also holds the whole drafter, native, and writes an empty boundary.
"""
from __future__ import annotations

import contextlib
import copy
from dataclasses import dataclass
from functools import cached_property
import hashlib
import json
from pathlib import Path
import shutil
import struct
import threading
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from .. import calibrate, source as sourcing
from ..fork import REPOSITORY
from . import Module, Stored
from ._working_set import bf16_swiglu_bytes

PREFIX = "model.language_model."
MTP = "mtp."
MTP_LAYER = MTP + "layers.0."
DRAFTER = "mtp"                    # the drafter's unit
VISUAL = "model.visual."
EMBEDDING, HEAD = PREFIX + "embed_tokens.weight", "lm_head.weight"
MIXER = PREFIX + "hyper_connection_mixer."
PARTS = ("gate_proj", "up_proj", "down_proj")
EXPERT_STAGES = (("gate_proj", "up_proj"), ("down_proj",))
STACKED = ("mlp.experts.gate_up_proj", "mlp.experts.down_proj")
GDN, ATTENTION = "linear_attention", "indexed_attention"     # the vendor config renames full_attention
# The engine contract's quantized core, in capture (and sealing) order. Everything else is native.
CORE = {GDN: (("linear_attn.in_proj_qkv", "linear_attn.in_proj_z"), ("linear_attn.out_proj",)),
        ATTENTION: (("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.indexer.index_qk_proj"),
                    ("self_attn.o_proj",))}
SHARED = (("mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"), ("mlp.shared_expert.down_proj",))
PLE_TABLE = "ple.ple_embedding.ngram_embedding."
PLE_WEIGHT, PLE_SCALE = PLE_TABLE + "weight", PLE_TABLE + "weight_scale"
# The MTP envelope's checkpoint names for the vendor ``MtpLayerHC`` leaves (5.26 has no mapping).
MTP_ENVELOPE = {"e_proj": "fc_embedding", "h_proj": "fc_hidden", "enorm": "pre_fc_norm_embedding",
                "hnorm": "pre_fc_norm_hidden", "hyper_connection_mixer": "hyper_connection_mixer"}
MTP_ENVELOPE_CORE = (("fc_embedding",), ("fc_hidden",))
GROUP_SIZE = 16                    # experts per read unit: orchestration, not numerics
NATIVE_UNIT_BYTES = 4 << 30        # PLE shards per native read unit, inside the 16 GiB RAM window
CHUNK_ROWS = 2048
PROBE_TOKENS = 256
PROBES = 6
REFERENCE_BUDGETS = 4              # the layer probe's record for the vendor's one-call forward, in indexer budgets
REFERENCE_BAR = 1e-4
LOCK = REPOSITORY / "python/reference/families/qwen4_moe/reference-lock.json"
# The official FP8 release whose PLE table format the package stores: its latest commit (Hub main on
# 2026-12-11). Its shard holding the table's BF16 weight_scale is the same blob as at the reference lock's
# 7e689cc8, so the scale is unchanged; the reference lock's revision stays the engine's (#610).
PLE_SCALE_SOURCE = ("Qwen/Qwen4-35B-A3B-FP8", "96ea0a8503cae69ab63ba4710bce595e50d2998e")
ASSETS = ("LICENSE", "README-tokenizer.md", "configuration.json", "encoding_qwen4.py", "generation_config.json",
          "preprocessor_config.json", "processing_qwen4.py", "processor_config.json", "qwen4_detector.py",
          "tiktoken.model", "tokenization_qwen4.py", "tokenizer_config.json", "video_preprocessor_config.json",
          # The official compatibility tokenizer (tokenizer.json and chat template) for fast-tokenizer readers.
          "tokenizer-compat/chat_template.jinja", "tokenizer-compat/merges.txt", "tokenizer-compat/tokenizer.json",
          "tokenizer-compat/tokenizer_config.json", "tokenizer-compat/vocab.json")
TOKENIZER_ASSETS = ("config.json", "tokenizer_config.json", "tokenization_qwen4.py", "encoding_qwen4.py",
                    "tiktoken.model", "tokenizer-compat/tokenizer.json", "tokenizer-compat/tokenizer_config.json")
# The raw-text exl3_standard rows are packed by ExLlamaV3's tokenizer, which reads a fast tokenizer.json:
# the official compatibility tokenizer, which encodes the same ids as tiktoken (test_mcq_qwen4_moe).
STANDARD_TOKENIZER = "tokenizer-compat"
# The panel is rendered as the official README-tokenizer.md example and golden.py do: no tools,
# thinking on at the family's high effort, earlier reasoning preserved.
CHAT = dict(tokenize=True, add_generation_prompt=True, return_dict=False, padding=False, truncation=False,
            tools=[], reasoning_effort="high", preserve_thinking=True)
ORIGINAL_CORE_DTYPE = "BF16"
DTYPES = {torch.bfloat16: "BF16", torch.float32: "BF16", torch.int64: "I64"}   # meta modules build in FP32


def _mtp_name(key):
    """The checkpoint name under ``mtp.`` of one vendor ``MtpLayerHC`` state key."""
    head, _, rest = key.partition(".")
    return f"layers.0.{rest}" if head == "mtp_block" else f"{MTP_ENVELOPE[head]}.{rest}"


def _vendor():
    from transformers.models.qwen4_moe import configuration_qwen4_moe, modeling_qwen4_moe
    return configuration_qwen4_moe, modeling_qwen4_moe


def _masking():
    from transformers import masking_utils
    return masking_utils


QUERY_BLOCK = 2048              # queries per attention call on a longer record: part of the arithmetic, so fixed
ATTENTION_BYTES = 1 << 30       # largest tensor of one attention call: it sets the heads per call, so fixed as well


class _With:
    """``module`` with some attributes replaced, for one call of a vendor method. The module itself is left alone: the
    forwards of two records share it."""

    def __init__(self, module, **replaced):
        self.__dict__.update(replaced, _module=module)

    def __getattr__(self, name):
        return getattr(self._module, name)


class _PoolKeys:
    """What the vendor indexer asks of a cache, holding the pool keys of the whole record: the first call keeps the
    keys it is given and ends there, before any score; every later call gets them back in place of its block's."""
    keys = None

    def get_compression_tail(self, layer):
        return None

    def update_compressed_states(self, keys, *args, **kwargs):
        if self.keys is None:
            self.keys = keys
            raise _Stop
        return self.keys


def _indexer_blocks(vendor):
    """The vendor indexer's selection, scored QUERY_BLOCK queries at a time: its one call holds the scores of every
    query against every pool twice (a 36K-token record: 2 x 4.8 GiB). Projections and pool keys are those of the whole
    record and each query is scored in its own matrix product, so on the CPU
    the selected tokens are the one call's. On CUDA that is not checked (#853)."""
    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        length = hidden_states.shape[1]
        if length <= QUERY_BLOCK:
            return vendor(self, hidden_states, position_embeddings, attention_mask, cache, **kwargs)
        if cache is not None or attention_mask.ndim != 2 or attention_mask.shape[1] != length + 1:
            raise ValueError("query blocks take one whole unpadded record")
        (cos, sin), projected, pools = position_embeddings, self.index_qk_proj(hidden_states), _PoolKeys()
        with contextlib.suppress(_Stop):
            vendor(_With(self, index_qk_proj=lambda _: projected), hidden_states, position_embeddings, attention_mask,
                   pools)
        selected = []
        for start in range(0, length, QUERY_BLOCK):
            part = slice(start, min(start + QUERY_BLOCK, length))
            selected.append(vendor(_With(self, index_qk_proj=lambda _: projected[:, part]), hidden_states[:, part],
                                   (cos[:, part], sin[:, part]), attention_mask[:, :part.stop + 1], pools))
        return torch.cat(selected, dim=1)
    forward.vendor = vendor
    return forward


def _heads_per_call(length):
    """How many heads' FP32 attention weights over ``length`` keys fit ATTENTION_BYTES. On CUDA the split reaches the
    encoded bytes, so it follows from the record's length alone: never from the card, its free memory or its cap."""
    return max(1, ATTENTION_BYTES // (4 * QUERY_BLOCK * length))


def _query_blocks(eager, mask):
    """The vendor's eager attention over a whole document in bounded memory: QUERY_BLOCK queries at a time against every
    key, and within a block as many heads per call as keep the attention weights within ATTENTION_BYTES (all sixteen
    heads of a 36K-token record: 4.4 GiB). Every head's matrix products keep their shape, and on the CPU the heads per
    call change no bit. On CUDA they and the indexer's blocks together do: from #853 on the attention layers encode to
    slightly different bytes than before (quantization/README.md). The queries per call matter too (#861).
    ``mask`` is the vendor's mask builder, which runs per block on the indexer's selection. At most QUERY_BLOCK tokens
    are one call, unchanged."""
    def attention(module, query, key, value, attention_mask, scaling, dropout=0.0, *, indices=None, **kwargs):
        length = query.shape[2]
        if length <= QUERY_BLOCK:
            return eager(module, query, key, value, attention_mask, scaling, dropout, **kwargs)
        heads, groups = query.shape[1], module.num_key_value_groups
        fit = _heads_per_call(key.shape[2])
        # A call takes every head, or heads that share one key head.
        calls = ([(slice(None), slice(None), groups)] if fit >= heads else
                 [(slice(head, min(head + fit, shared + groups)), slice(shared // groups, shared // groups + 1),
                   min(fit, shared + groups - head))
                  for shared in range(0, heads, groups) for head in range(shared, shared + groups, fit)])
        blocks = []
        for start in range(0, length, QUERY_BLOCK):
            block = query[:, :, start:start + QUERY_BLOCK]
            visible = mask(module.config, topk_indices=indices[:, start:start + QUERY_BLOCK], query_states=block,
                           kv_length=key.shape[2])
            blocks.append(torch.cat([
                eager(_With(module, num_key_value_groups=shared), block[:, part], key[:, owner], value[:, owner], visible,
                      scaling, dropout, **kwargs)[0] for part, owner, shared in calls], dim=2))
        return torch.cat(blocks, dim=1), None
    attention.vendor = eager
    return attention


def _block_masks(vendor):
    """The vendor's mask builder, left to ``_query_blocks`` on a longer record: no [T, T] mask of a whole document."""
    def build(config, topk_indices, query_states, kv_length):
        return vendor(config, topk_indices, query_states, kv_length) if query_states.shape[2] <= QUERY_BLOCK else None
    build.vendor = vendor
    return build


def _blocked_attention(modeling):
    """Route the vendor's indexer and eager attention through query blocks, once per process."""
    if not hasattr(modeling.eager_attention_forward, "vendor"):
        builder, indexer = modeling.build_attention_mask_from_topk, modeling.Qwen4MoeTextQSAIndexer
        modeling.eager_attention_forward = _query_blocks(modeling.eager_attention_forward, builder)
        modeling.build_attention_mask_from_topk = _block_masks(builder)
        indexer.forward = _indexer_blocks(indexer.forward)


@contextlib.contextmanager
def _one_call(modeling):
    """The vendor's own indexer and attention, undivided: what the query blocks are compared with."""
    indexer = modeling.Qwen4MoeTextQSAIndexer
    blocked = modeling.eager_attention_forward, modeling.build_attention_mask_from_topk, indexer.forward
    modeling.eager_attention_forward, modeling.build_attention_mask_from_topk, indexer.forward = (
        function.vendor for function in blocked)
    try:
        yield
    finally:
        modeling.eager_attention_forward, modeling.build_attention_mask_from_topk, indexer.forward = blocked


# The vendor Gated DeltaNet functions whose implementation Transformers picks at import: the installed
# package (FLA, causal-conv1d) on CUDA, else its PyTorch reference.
GDN_FUNCTIONS = ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn",
                 "causal_conv1d_update")
GDN_DISTRIBUTIONS = ("flash-linear-attention", "fla-core", "causal-conv1d", "triton")


def _cells(function):
    return dict(zip(function.__code__.co_freevars, (cell.cell_contents for cell in function.__closure__ or ())))


def _dispatch(function):
    """The function a hub-kernel wrapper calls: Transformers wraps each one in a ``Func`` module whose
    ``forward`` closes over ``func``, which closes over the chosen ``implementation``."""
    start = function
    for _ in range(4):
        if not hasattr(function, "__code__"):
            function = type(function).forward
        cells = _cells(function)
        if "implementation" in cells:
            return cells["implementation"]
        if "func" not in cells:
            break
        function = cells["func"]
    if hasattr(start, "__code__"):          # a plain function set in place of the wrapper: itself
        return start
    raise ValueError(f"cannot tell which implementation {start!r} dispatches to")


def gdn_kernels():
    """Which implementation each vendor GDN function dispatches to on CUDA (its module), and the
    installed versions of the packages that provide them. Part of the numeric identity: the fast
    kernels and the PyTorch reference agree to rounding, not bit for bit."""
    import importlib.metadata
    _, modeling = _vendor()
    implementations = {}
    for name in GDN_FUNCTIONS:
        chosen = _dispatch(getattr(modeling, name))
        implementations[name] = f"{chosen.__module__}.{chosen.__qualname__}"
    versions = {}
    for distribution in GDN_DISTRIBUTIONS:
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = None
    return dict(implementations=implementations, versions=versions)


def _sha256(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _joined_windows(records, cutoff):
    """The first run of consecutive windows (``<source>/wNN``) of one held-out record reaching
    ``cutoff`` tokens, joined: a windowed corpus has no record longer than its window. The same
    rule as ``glm5_flash._joined_windows``."""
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
    """``value`` as the scratch store hands it back: contiguous, in its own aligned allocation (the
    Hessian accumulator picks its kernel by layout and alignment)."""
    if value.is_contiguous() and value.data_ptr() % 256 == 0:
        return value
    return value.clone(memory_format=torch.contiguous_format)


class _Stop(Exception):
    """Ends a calibration forward at the router: what follows needs the routed experts."""


class _Given(torch.nn.Module):
    """Stands in for a vendor submodule whose output is already known (the attention output as
    recorded, the routed sum of the pass), so the rest of the vendor layer runs unchanged."""

    def __init__(self, value, pair=False):
        super().__init__()
        self.value, self.pair = value, pair

    def forward(self, *args, **kwargs):
        return (self.value, None) if self.pair else self.value


class _LookedUp(torch.nn.Module):
    """Records the n-gram ids the vendor ``Qwen4MoeTextNGramEmbedding`` computes; returns no rows."""

    def __init__(self, dim, device):
        super().__init__()
        self.weight = torch.empty((0, dim), device=device)      # where the vendor sends the ids
        self.ids = []

    def forward(self, ids):
        self.ids.append(ids.reshape(-1).cpu())
        return self.weight.new_zeros(()).expand(*ids.shape, self.weight.shape[1])


class _Rows(torch.nn.Module):
    """The rows of one PLE table this pass looks up, gathered from the table's native read units.

    Stands in for the vendor ``nn.Embedding``: a lookup of a gathered row is the same gather of
    the same bytes, so the vendor PLE arithmetic around it is unchanged. Kept on the host, where
    the vendor also keeps the table (``_no_placement_params``)."""

    def __init__(self, ids, dim, shards):
        super().__init__()
        self.ids = ids
        self.weight = torch.empty((len(ids), dim), dtype=torch.bfloat16)
        self.pending = dict(shards)            # shard name -> (first row, end row) of the table

    def fill(self, name, table):
        if name not in self.pending:
            raise ValueError(f"{name} is not an ungathered shard of this PLE table")
        start, stop = self.pending.pop(name)
        if tuple(table.shape) != (stop - start, self.weight.shape[1]):
            raise ValueError(f"{name} has shape {tuple(table.shape)}, not the planned rows {start}:{stop}")
        low, high = (int(torch.searchsorted(self.ids, bound)) for bound in (start, stop))
        self.weight[low:high] = table.index_select(0, self.ids[low:high] - start)

    def forward(self, ids):
        if self.pending:
            raise ValueError(f"PLE table shards not gathered: {sorted(self.pending)[:4]}")
        flat = ids.reshape(-1)
        position = torch.searchsorted(self.ids, flat).clamp_(max=len(self.ids) - 1)
        if not torch.equal(self.ids[position], flat):
            raise ValueError("a PLE lookup is outside the gathered rows")
        return F.embedding(position.view(ids.shape), self.weight)


@dataclass
class _Layer:
    """One built decoder layer: the vendor block (routed experts on meta until loaded), its rotary
    embedding and, for the PLE layer, the gathered table rows."""
    index: int
    block: torch.nn.Module
    rotary: torch.nn.Module
    rows: _Rows | None = None


@dataclass
class _Drafter:
    """The built MTP drafter: the vendor ``MtpLayerHC`` (its decoder block's routed experts on meta
    until loaded), the target's rotary embedding and token embedding, which the drafter shares."""
    envelope: torch.nn.Module
    block: torch.nn.Module
    rotary: torch.nn.Module
    embedding: torch.Tensor


class _Workspace:
    """One worker's native SwiGLU buffers, shared by fitting, replay and held-out rows."""

    def __init__(self, width, intermediate, device, rows=CHUNK_ROWS):
        def bank(features, dtype):
            return torch.empty((rows, features), dtype=dtype, device=device)
        self.inputs, self.fused = bank(width, torch.bfloat16), bank(intermediate * 2, torch.bfloat16)
        self.activated, self.scaled = bank(intermediate, torch.bfloat16), bank(intermediate, torch.float32)
        self.outputs = bank(width, torch.bfloat16)
        self._owner = self._gate_up = None

    def activate(self, chunk, weights):
        if self._owner is not weights["gate_proj"]:
            # The vendor's fused gate_up GEMM, then chunk(2): gate rows first.
            self._gate_up = torch.cat((weights["gate_proj"], weights["up_proj"]), dim=0)
            self._owner = weights["gate_proj"]
        count = len(chunk)
        inputs, fused = self.inputs[:count], self.fused[:count]
        inputs.copy_(chunk)
        torch.mm(inputs, self._gate_up.T, out=fused)
        gate, up = fused.chunk(2, dim=-1)
        # act_fn(gate) * up in BF16, as Qwen4MoeTextExperts computes it.
        F.silu(gate, inplace=True)
        torch.mul(gate, up, out=self.activated[:count])
        return self.activated[:count]


class _Experts:
    """Qwen4 expert arithmetic over source weights sliced from the stacked tensors."""

    def __init__(self, prefix, width, intermediate, count):
        self.prefix, self.width, self.intermediate, self.count = prefix, width, intermediate, count

    def workspace(self, device):
        return _Workspace(self.width, self.intermediate, device)

    def name(self, expert, part):
        return f"{self.prefix}mlp.experts.{expert}.{part}"

    def weights(self, tensors, expert):
        start = expert // GROUP_SIZE * GROUP_SIZE
        stop = min(start + GROUP_SIZE, self.count)
        gate_up = tensors[_slice(self.prefix + STACKED[0], start, stop)][expert - start]
        down = tensors[_slice(self.prefix + STACKED[1], start, stop)][expert - start]
        return dict(gate_proj=gate_up[:self.intermediate], up_proj=gate_up[self.intermediate:], down_proj=down)

    def capture(self, stage, chunk, weights, gamma, workspace):
        if stage == 0:
            return chunk
        # The linear down output is route weighted; so are its Hessian observations.
        scaled = workspace.scaled[:len(chunk)]
        torch.mul(workspace.activate(chunk, weights), gamma[:, None], out=scaled)
        return scaled

    def down_input(self, chunk, weights, workspace):
        return workspace.activate(chunk, weights)

    def down(self, activation, weights, workspace):
        out = workspace.outputs[:len(activation)]
        torch.mm(activation, weights["down_proj"].T, out=out)
        return out

    def forward(self, chunk, weights, workspace):
        return self.down(self.down_input(chunk, weights, workspace), weights, workspace)


def _slice(name, start, stop):
    """The read-unit name of experts ``start:stop`` of a stacked tensor (``Extent.rows``)."""
    return f"{name}[{start}:{stop}]"


class Adapter:
    name = "qwen4_moe"
    assets = ASSETS
    chat = CHAT
    tokenizer_assets = TOKENIZER_ASSETS
    standard_tokenizer = STANDARD_TOKENIZER
    original_core_dtype = ORIGINAL_CORE_DTYPE
    reference_bar = REFERENCE_BAR
    # Whole documents: the indexer's top-2,048 selection over whole records, attention in query blocks (#836).
    whole_documents = True
    # rotation = "wide" (#843) rotates every input over the hidden width, 2,048. The inputs a tensor-parallel layout
    # splits across GPUs keep 128 per shard: the attention heads and linear-attention channels that enter the output
    # projections (4,096), and the inner axis of the shared and the routed experts (512; the Spark TP2 / TP4 expert
    # worlds split the routed one, docs/models/qwen4_moe.md).
    split_inputs = (r".*\.self_attn\.o_proj", r".*\.linear_attn\.out_proj",
                    r".*\.mlp\.(shared_expert|experts\.\d+)\.down_proj")

    @staticmethod
    def tokenizer(snapshot):
        """The checkpoint's own Python tokenizer (tiktoken), with its file identity checked."""
        import sys
        sys.path.insert(0, str(REPOSITORY / "python/reference"))
        from checkpoint_tokenizer import load_tokenizer
        return load_tokenizer(snapshot)

    @property
    def numeric_files(self):
        """This file and the vendor files whose arithmetic it executes, as imported."""
        configuration, modeling = _vendor()
        return (__file__, configuration.__file__, modeling.__file__, _masking().__file__)

    def pins(self):
        """The pinned Transformers release (every file reference-lock.json hashes, checked on disk)
        and the official FP8 PLE scale the package stores. Part of the numeric identity."""
        import transformers
        lock = self._lock
        root = Path(transformers.__file__).resolve().parent
        if transformers.__version__ != lock["transformers_version"]:
            raise ValueError(f"Transformers {transformers.__version__} is imported, the adapter pins "
                             f"{lock['transformers_version']}")
        for module in (*_vendor(), _masking()):
            if not Path(module.__file__).resolve().is_relative_to(root):
                raise ValueError(f"{module.__name__} is not imported from the pinned Transformers source")
        for name, digest in lock["transformers_files"].items():
            if _sha256(root / name) != digest:
                raise ValueError(f"transformers/{name} differs from the pinned Transformers "
                                 f"{lock['transformers_version']}")
        pins = dict(transformers=dict(version=lock["transformers_version"], revision=lock["transformers_revision"],
                                      files=dict(sorted(lock["transformers_files"].items()))))
        pins["gdn_kernels"] = gdn_kernels()
        if self.ple is not None:
            pins["ple_scale"] = self._scale_record
        return pins

    def __init__(self, source, prompts, *, core_widths=(8, 6), expert_bits=4, units=None):
        """``prompts`` are the calibration token rows in corpus order; ``units`` restricts the pass
        (a pilot's leading layers)."""
        self.source, self.inventory = source, source.inventory()
        self.document = json.loads((source.snapshot / "config.json").read_text())
        document = self.document
        if (document.get("model_type") != "qwen4_moe" or document.get("architectures") != [
                "Qwen4MoeForConditionalGeneration"] or document.get("quantization_config")
                or document["text_config"].get("quantization_config")):
            raise ValueError("expected a native BF16 Qwen4MoeForConditionalGeneration checkpoint")
        configuration, modeling = _vendor()
        _blocked_attention(modeling)
        self.vendor_config = configuration.Qwen4MoeConfig.from_dict(document)
        c = self.config = self.vendor_config.text_config
        c._attn_implementation, c._experts_implementation = "eager", "eager"
        self.layers, self.width = c.num_hidden_layers, c.hidden_size
        self.kinds = list(c.layer_types)
        if (set(self.kinds) - {GDN, ATTENTION} or len(self.kinds) != self.layers or c.hc_count < 2
                or c.tie_word_embeddings or self.vendor_config.tie_word_embeddings or c.num_mtp_layers != 1
                or list(c.mtp_layer_types) != [ATTENTION] or len(c.ple_layer_ids) > 1
                or c.num_experts < 2 * c.num_experts_per_tok or c.indexer_n_heads is None):
            raise ValueError("unreviewed Qwen4 MoE layer, hyper-connection, PLE, MTP or router contract")
        # One-indexed in the config: decoder layer ple_layer_ids[0] - 1 carries the PLE.
        self.ple = c.ple_layer_ids[0] - 1 if c.ple_layer_ids else None
        self.core_widths, self.expert_bits = tuple(core_widths), expert_bits
        # An MC or FITQ 2.0 recipe quantizes the drafter's core and routed experts; a plain one keeps it native.
        self.drafter = bool(self.core_widths)
        self.prompts = [ids.reshape(1, -1).to(torch.int64) for ids in prompts]
        self._all = ["embed", *[self._unit(i) for i in range(self.layers)], "head",
                     *([DRAFTER] if self.drafter else [])]
        self._units = list(self._all if units is None else units)
        if [unit for unit in self._all if unit in self._units] != self._units or self._units[:1] != ["embed"]:
            raise ValueError("units must start at the embedding and keep the causal order")
        if DRAFTER in self._units and any(ids.numel() < 2 for ids in self.prompts):
            raise ValueError("the MTP drafter pairs each position with the next token: every prompt needs two or more")
        self._shards = self._ple_shards()
        self._roles, self._owners = self._assign_roles()

    @cached_property
    def _lock(self):
        return json.loads(LOCK.read_text())

    # The layer graph.
    @staticmethod
    def _unit(index):
        return f"layer-{index:02d}"

    @staticmethod
    def _index(unit):
        return int(unit.removeprefix("layer-")) if unit.startswith("layer-") else None

    def _prefix(self, index):
        return f"{PREFIX}layers.{index}."

    def _unit_prefix(self, unit):
        """The tensor prefix of a routed unit: a decoder layer's or the drafter's."""
        return MTP_LAYER if unit == DRAFTER else self._prefix(self._index(unit))

    def _captures(self, index):
        """A layer's quantized core, grouped by shared input, in capture order."""
        return (*CORE[self.kinds[index]], *SHARED) if self.core_widths else ()

    def _mtp_captures(self):
        """The drafter's quantized core, grouped by shared input, in capture (and sealing) order."""
        if not self.core_widths:
            return ()
        return (*(tuple(MTP + leaf for leaf in leaves) for leaves in MTP_ENVELOPE_CORE),
                *(tuple(MTP_LAYER + leaf for leaf in leaves) for leaves in (*CORE[ATTENTION], *SHARED)))

    def units(self):
        return list(self._units)

    @property
    def complete(self):
        """Whether this pass covers the whole checkpoint: only then is there a package."""
        return self._units == self._all

    def tokens(self, unit):
        # The drafter pairs each target position with the next token: one row fewer per prompt.
        shift = int(unit == DRAFTER)
        return sum(ids.numel() - shift for ids in self.prompts)

    def modules(self, unit):
        """Every quantized module of ``unit`` in sealing order: core captures, then experts ascending."""
        if unit == "embed":
            return []
        if unit == "head":
            return [self._core("lm_head")] if self.core_widths else []
        if unit == DRAFTER:
            rows = [self._core(name) for names in self._mtp_captures() for name in names]
            return rows + [self._expert(MTP_LAYER, expert, part, drafter=True)
                           for expert in range(self.config.num_experts) for part in PARTS]
        index = self._index(unit)
        prefix = self._prefix(index)
        rows = [self._core(prefix + leaf) for leaves in self._captures(index) for leaf in leaves]
        return rows + [self._expert(prefix, expert, part) for expert in range(self.config.num_experts)
                       for part in PARTS]

    def _core(self, name):
        extent = self.inventory.get(name + ".weight")
        if extent is None or extent.dtype != "BF16" or len(extent.shape) != 2 or extent.shape[1] % 128:
            raise ValueError(f"missing or unreviewed projection: {name}")
        return Module(name, extent.shape[1], extent.shape[0], self.core_widths)

    def _expert(self, prefix, expert, part, drafter=False):
        c = self.config
        shapes = {STACKED[0]: (c.num_experts, 2 * c.moe_intermediate_size, c.hidden_size),
                  STACKED[1]: (c.num_experts, c.hidden_size, c.moe_intermediate_size)}
        for leaf, shape in shapes.items():
            extent = self.inventory.get(prefix + leaf)
            if extent is None or extent.dtype != "BF16" or tuple(extent.shape) != shape:
                raise ValueError(f"missing or unreviewed stacked experts: {prefix + leaf}")
        width, intermediate = c.hidden_size, c.moe_intermediate_size
        if width % 128 or intermediate % 128:
            raise ValueError("unreviewed routed expert geometry")
        inputs, outputs = (intermediate, width) if part == "down_proj" else (width, intermediate)
        return Module(f"{prefix}mlp.experts.{expert}.{part}", inputs, outputs, (self.expert_bits,), True, drafter)

    # Audit: every source tensor gets exactly one role and one owning unit.
    def _assign_roles(self):
        roles, owners = {}, {}
        mtp_core = {name for names in self._mtp_captures() for name in names}
        for name in self.inventory:
            if name.startswith(VISUAL) or name == EMBEDDING:
                roles[name], owners[name] = "native", "embed"
            elif name == HEAD:
                roles[name], owners[name] = "core" if self.core_widths else "native", "head"
            elif name.startswith(MTP) and self.drafter:
                roles[name] = ("drafter" if name.removeprefix(MTP_LAYER) in STACKED else
                               "core" if name.endswith(".weight") and name.removesuffix(".weight") in mtp_core else
                               "native")
                owners[name] = DRAFTER
            elif name.startswith((MIXER, MTP)):
                roles[name], owners[name] = "native", "head"
            elif name.startswith(PREFIX + "layers."):
                index, leaf = name.removeprefix(PREFIX + "layers.").split(".", 1)
                if not index.isdigit() or int(index) >= self.layers:
                    raise ValueError(f"source tensor outside the layer schedule: {name}")
                core = {leaf for leaves in self._captures(int(index)) for leaf in leaves}
                owners[name] = self._unit(int(index))
                roles[name] = ("expert" if leaf in STACKED else
                               "core" if leaf.removesuffix(".weight") in core and leaf.endswith(".weight") else
                               "native")
            else:
                raise ValueError(f"source tensor has no role: {name}")
        return roles, owners

    def role(self, name):
        """``core`` (quantized per view), ``expert`` (a stacked routed tensor: quantized per expert,
        never stored), ``drafter`` (the drafter's stacked routed tensors: quantized per expert in the
        compact views, kept in original) or ``native`` (kept, shared)."""
        return self._roles[name]

    def _ple_shards(self):
        """The PLE table's checkpoint shards in index order: name -> (first row, end row) of the
        vendor's concatenated table (conversion_mapping: Concatenate(dim=0) of ``shard_*``)."""
        if self.ple is None:
            return {}
        prefix = self._prefix(self.ple) + PLE_TABLE
        shards = sorted((int(name.removeprefix(prefix + "shard_").removesuffix(".weight")), name)
                        for name in self.inventory
                        if name.startswith(prefix + "shard_") and name.endswith(".weight")
                        and name.removeprefix(prefix + "shard_").removesuffix(".weight").isdigit())
        if [number for number, _ in shards] != list(range(self.config.split_ngram_parts)):
            raise ValueError(f"the PLE table needs shards 0..{self.config.split_ngram_parts - 1} of {prefix}")
        rows, start = {}, 0
        for _, name in shards:
            count = self.inventory[name].shape[0]
            rows[name] = (start, start + count)
            start += count
        return rows

    def _expected(self):
        """Every source tensor the vendor modules imply: name -> (shape, dtype), from meta modules."""
        _, modeling = _vendor()
        from transformers.modeling_layers import MtpLayerHC
        expected = {}

        def add(prefix, module, rename):
            for key, value in module.state_dict().items():
                for name, shape in rename(key, tuple(value.shape)):
                    expected[prefix + name] = (shape, DTYPES[value.dtype])

        def plain(key, shape):
            return [(key, shape)]

        def checkpoint(key, shape):
            # The table is one tensor in the vendor module and split_ngram_parts in the checkpoint
            # (conversion_mapping's Concatenate, saved back with Chunk along dim 0).
            if key != PLE_WEIGHT:
                return [(key, shape)]
            parts = torch.empty(shape[0], device="meta").chunk(self.config.split_ngram_parts)
            return [(f"{PLE_TABLE}shard_{k}.weight", (len(part), *shape[1:])) for k, part in enumerate(parts)]

        with torch.device("meta"):
            for index in range(self.layers):
                add(self._prefix(index), modeling.Qwen4MoeTextDecoderLayer(self.config, index), checkpoint)
            add(MIXER, modeling.Qwen4MoeTextGatedResidual(self.config, use_combine=False), plain)
            envelope = MtpLayerHC(self._mtp_config, modeling.Qwen4MoeTextDecoderLayer, modeling.Qwen4MoeTextRMSNorm,
                                  mixer_cls=modeling.Qwen4MoeTextGatedResidual, layer_idx=0)
            add(MTP, envelope, lambda key, shape: [(_mtp_name(key), shape)])
            add(VISUAL, modeling.Qwen4MoeVisionModel._from_config(self.vendor_config.vision_config), plain)
        c = self.config
        expected[EMBEDDING] = ((c.vocab_size, c.hidden_size), "BF16")
        expected[HEAD] = ((c.vocab_size, c.hidden_size), "BF16")
        return expected

    @cached_property
    def _mtp_config(self):
        """The drafter's decoder config: one indexed-attention layer without PLE."""
        drafter = copy.deepcopy(self.config)
        drafter.layer_types, drafter.num_hidden_layers = list(self.config.mtp_layer_types), 1
        drafter.ple_layer_ids = []
        return drafter

    def audit(self):
        """Fail-closed inventory: one role per tensor, and names, shapes and dtypes exactly the vendor
        modules' (decoder layers, final mixer, MTP drafter, vision tower) after checkpoint-name
        mapping. Records how the PLE table is stored."""
        expected = self._expected()
        actual = {name: (tuple(extent.shape), extent.dtype) for name, extent in self.inventory.items()}
        if actual != expected:
            wrong = sorted(name for name in actual.keys() & expected.keys() if actual[name] != expected[name])
            raise ValueError(f"source tensors differ from the vendor modules: "
                             f"missing={sorted(expected.keys() - actual.keys())[:4]} "
                             f"extra={sorted(actual.keys() - expected.keys())[:4]} differs={wrong[:4]}")
        counts, sizes = {}, {}
        for name, role in self._roles.items():
            counts[role] = counts.get(role, 0) + 1
            sizes[role] = sizes.get(role, 0) + self.inventory[name].nbytes
        report = dict(adapter=self.name, layers=self.layers, units=len(self._all), tensors=counts,
                      drafter=DRAFTER if self.drafter else None,
                      source_bytes=sizes, prompts=len(self.prompts), tokens=sum(ids.numel() for ids in self.prompts))
        if self.ple is not None:
            report["ple"] = dict(layer=self.ple, shards=len(self._shards), stored="F8_E4M3",
                                 source_bytes=sum(self.inventory[name].nbytes for name in self._shards),
                                 scale=self._scale_record)
        return report

    def working_set(self, workers):
        """Peak owners by name, from geometry: device bytes of a routed layer, local disk bytes and
        the gathered PLE rows on the host (an upper bound: every looked-up row distinct)."""
        c, tokens, width = self.config, self.tokens("embed"), self.width
        intermediate = c.moe_intermediate_size
        edge = tokens * c.hc_count * width * 2
        # The pass keeps the attention output, in host memory where that fits; the MoE input is the input bank, and the
        # core Hessians are fed during the forward.
        attention = tokens * 2 * width
        device = dict(input_bank=tokens * width * 2, output_sum=tokens * width * 4,
                      routes=tokens * 2 * c.num_experts_per_tok * (4 + 8 + 8 + 8 + 4 + 4),
                      # each record's routes from its recording forward (int64 ids, FP32 weights, int32
                      # candidates, FP32 candidate weights), held until the bank takes them
                      recorded_routes=tokens * c.num_experts_per_tok * (8 + 4 + 4 + 4),
                      **bf16_swiglu_bytes(width, intermediate, workers=workers, group_size=GROUP_SIZE,
                                         chunk_rows=CHUNK_ROWS))
        heads = (c.ngram_size - 1) * c.heads_per_ngram
        host = {} if self.ple is None else dict(
            ple_rows=tokens * heads * (c.ple_embed_dim // heads * 2 + 2 * 8))
        return dict(device=device, disk=dict(edge=2 * edge, scratch=attention), host=host, attention=attention)

    # Reading.
    def read_plan(self, unit):
        core = sorted((self.inventory[name] for name, owner in self._owners.items()
                       if owner == unit and self._roles[name] != "expert" and name not in self._shards),
                      key=lambda extent: (extent.file, extent.offset))
        if unit == DRAFTER:
            # The drafter's input pairs the target's hidden state with the next token's embedding; the
            # embedding is written once, by ``embed``.
            core.append(self.inventory[EMBEDDING])
        plan = [sourcing.ReadUnit(f"{unit}/core", tuple(core), unit)]
        index = self._index(unit)
        if index is not None and index == self.ple:
            # The table in shard order, in native units that fit the RAM window.
            batch, size = [], 0
            for name in self._shards:
                extent = self.inventory[name]
                if batch and size + extent.nbytes > NATIVE_UNIT_BYTES:
                    plan.append(sourcing.ReadUnit(f"{unit}/ple-{len(plan) - 1:03d}", tuple(batch), unit, native=True))
                    batch, size = [], 0
                batch.append(extent)
                size += extent.nbytes
            plan.append(sourcing.ReadUnit(f"{unit}/ple-{len(plan) - 1:03d}", tuple(batch), unit, native=True))
        spec = self.expert_groups(unit)
        if spec is not None:
            prefix = self._unit_prefix(unit)
            for start in range(0, spec.count, spec.group_size):
                stop = min(start + spec.group_size, spec.count)
                extents = tuple(self.inventory[prefix + leaf].rows(start, stop, _slice(prefix + leaf, start, stop))
                                for leaf in STACKED)
                plan.append(sourcing.ReadUnit(f"{unit}/experts-{start:03d}", extents, unit))
        return plan

    # Package storage of the PLE table: the official FP8 release's format.
    def stored(self, name):
        """Each PLE shard as F8_E4M3, divided by the official scale in BF16; every other native tensor
        is the source's bytes."""
        if name not in self._shards:
            return None
        scale = self._scale

        def convert(table):
            return (table / scale.to(table.device)).to(torch.float8_e4m3fn)
        return Stored(dtype="F8_E4M3", shape=tuple(self.inventory[name].shape), convert=convert)

    def extras(self, unit):
        """The PLE table's scale, which the source does not hold, for the PLE layer's unit."""
        if self.ple is None or self._index(unit) != self.ple:
            return {}
        return {self._prefix(self.ple) + PLE_SCALE: self._scale.clone()}

    @cached_property
    def _scale_source(self):
        """The official FP8 sibling snapshot (``PLE_SCALE_SOURCE``), beside the source."""
        repo, revision = PLE_SCALE_SOURCE
        snapshot = self.source.snapshot.parents[2] / f"models--{repo.replace('/', '--')}" / "snapshots" / revision
        name = self._prefix(self.ple) + PLE_SCALE
        index = snapshot / "model.safetensors.index.json"
        if not index.is_file():
            raise ValueError(f"the PLE table's scale needs the pinned {repo}@{revision} beside the source: {snapshot}")
        shard = json.loads(index.read_text())["weight_map"].get(name)
        if shard is None:
            raise ValueError(f"{repo}@{revision} has no {name}")
        with open(snapshot / shard, "rb") as file:
            length, = struct.unpack("<Q", file.read(8))
            header = json.loads(file.read(length))
            spec = header.get(name)
            if spec is None or spec["dtype"] != "BF16" or spec["shape"] != [1]:
                raise ValueError(f"{repo}@{revision} {name} is not one BF16 value: {spec}")
            file.seek(8 + length + spec["data_offsets"][0])
            data = file.read(2)
        value = torch.frombuffer(bytearray(data), dtype=torch.bfloat16).clone()
        if not bool(torch.isfinite(value).all()) or not float(value) > 0:
            raise ValueError(f"{repo}@{revision} {name} is not a positive scale: {float(value)}")
        return dict(repo=repo, revision=revision, file=shard, tensor=name, value=float(value),
                    bf16=data.hex()), value

    @property
    def _scale(self):
        return self._scale_source[1]

    @property
    def _scale_record(self):
        return self._scale_source[0]

    # Building the vendor modules from one lease.
    def build(self, unit, tensors, context):
        device = context.device

        def owned(name):
            return tensors[name].to(device, copy=True)
        _, modeling = _vendor()
        if unit == "embed":
            return SimpleNamespace(embedding=owned(EMBEDDING))
        if unit == "head":
            with torch.device("meta"):
                mixer = modeling.Qwen4MoeTextGatedResidual(self.config, use_combine=False)
            self._load(mixer, {key: owned(MIXER + key) for key in mixer.state_dict()}, set())
            return SimpleNamespace(mixer=mixer, head=owned(HEAD))
        if unit == DRAFTER:
            from transformers.modeling_layers import MtpLayerHC
            with torch.device("meta"):
                envelope = MtpLayerHC(self._mtp_config, modeling.Qwen4MoeTextDecoderLayer,
                                      modeling.Qwen4MoeTextRMSNorm, mixer_cls=modeling.Qwen4MoeTextGatedResidual,
                                      layer_idx=0)
            left = {"mtp_block." + leaf for leaf in STACKED}
            self._load(envelope, {key: owned(MTP + _mtp_name(key)) for key in envelope.state_dict()
                                  if key not in left}, left)
            # MtpModel shares the target's rotary embedding and token embedding.
            return _Drafter(envelope, envelope.mtp_block, modeling.Qwen4MoeTextRotaryEmbedding(self.config).to(device),
                            owned(EMBEDDING))
        index = self._index(unit)
        prefix = self._prefix(index)
        with torch.device("meta"):
            block = modeling.Qwen4MoeTextDecoderLayer(self.config, index)
        left = {*STACKED, *([PLE_WEIGHT] if block.ple is not None else [])}
        self._load(block, {key: owned(prefix + key) for key in block.state_dict() if key not in left}, left)
        layer = _Layer(index, block, modeling.Qwen4MoeTextRotaryEmbedding(self.config).to(device))
        if block.ple is not None:
            layer.rows = self._lookups(block.ple.ple_embedding, device)
            block.ple.ple_embedding.ngram_embedding = layer.rows
        return layer

    @staticmethod
    def _load(module, state, left):
        missing, unexpected = module.load_state_dict(state, strict=False, assign=True)
        if set(missing) != left or unexpected:
            raise ValueError(f"vendor module state differs: missing={sorted(missing)[:4]} unexpected={unexpected[:4]}")

    def _lookups(self, embedding, device):
        """The table rows the prompts look up, by the vendor's own n-gram id arithmetic; the
        checkpoint's hash buffers must be the ones the vendor derives from the config."""
        _, modeling = _vendor()
        multipliers = modeling._build_layer_multipliers(embedding.unigram_vocab_size, embedding.ngram_size,
                                                        embedding.ple_layer_index, embedding.seed)
        if (not torch.equal(embedding.layer_multipliers.cpu(), multipliers)
                or embedding.ngram_heads_vocab_sizes.cpu().tolist() != embedding.head_vocab_sizes
                or embedding.ngram_heads_offsets.cpu().tolist() != embedding.head_offsets):
            raise ValueError("the checkpoint's PLE hash buffers differ from the vendor's for this config")
        dim = self.config.ple_embed_dim // embedding.ngram_heads
        recorder = _LookedUp(dim, device)
        embedding.ngram_embedding = recorder
        for ids in self.prompts:
            embedding(ids.to(device), None)
        ids = torch.cat(recorder.ids).unique() if recorder.ids else torch.empty(0, dtype=torch.int64)
        return _Rows(ids, dim, self._shards)

    def gather(self, module, tensors, context):
        """One native lease of the PLE table: keep the rows this pass looks up."""
        for name, table in tensors.items():
            module.rows.fill(name, table)

    # Calibration, in causal order.
    def _inputs(self, layer, hidden):
        """What Qwen4MoeTextModel.forward passes every decoder layer for a text prompt without
        padding or cache: rotary embeddings of the text 3D positions and the compression mask."""
        masking = _masking()
        batch, length = hidden.shape[:2]
        position_ids = torch.arange(length, device=hidden.device).view(1, 1, -1).expand(4, batch, -1)[1:]
        if masking.create_recurrent_attention_mask(config=self.config, inputs_embeds=hidden,
                                                   attention_mask=None, cache=None) is not None:
            raise ValueError("an unpadded prompt has no linear-attention mask")
        return dict(position_embeddings=layer.rotary(hidden, position_ids),
                    attention_mask=masking.create_compression_mask(config=self.config, inputs_embeds=hidden,
                                                                   attention_mask=None, cache=None),
                    conv_mask=None, cache=None)

    def _drafter_inputs(self, drafter, hidden, ids):
        """What ``MtpModel.forward_layer`` passes the vendor ``MtpLayerHC`` for one text prompt in
        prefill: the target's last decoder output at positions 0..T-2 beside the embedding of tokens
        1..T-1, the rotary embedding of those tokens' 3D text positions, and the compression mask of
        an empty cache. Returns the positional and keyword arguments."""
        embeds = F.embedding(ids[:, 1:], drafter.embedding)
        batch, length = embeds.shape[:2]
        positions = torch.arange(1, length + 1, device=embeds.device).view(1, 1, -1).expand(4, batch, -1)
        mask = _masking().create_compression_mask(config=self._mtp_config, inputs_embeds=embeds, attention_mask=None,
                                                  cache=None)
        return (embeds, hidden[:, :-1]), dict(position_embeddings=drafter.rotary(embeds, positions[1:]),
                                              attention_mask=mask, position_ids=positions[0], cache=None)

    def _run(self, module, hidden, ids):
        """The vendor forward of one built unit (a decoder layer or the drafter) for one prompt."""
        if isinstance(module, _Drafter):
            args, kwargs = self._drafter_inputs(module, hidden, ids)
            return lambda: module.envelope(*args, **kwargs)
        return lambda: module.block(hidden, ple_input_ids=ids, **self._inputs(module, hidden))

    @staticmethod
    def _attention(block):
        return ("linear_attn", block.linear_attn) if block.layer_type == GDN else ("self_attn", block.self_attn)

    @contextlib.contextmanager
    def _recorder(self, module):
        """Hooks for vendor forwards of one built unit (a decoder layer or the drafter) up to the router,
        recording the attention output and the MoE input, and with core widths every core projection's
        input (decoder layer or drafter); then the record's routes (``_route``). Yields
        ``record(hidden, ids) -> seen``; each calling thread records into its own ``seen``, so forwards
        of different records may run at once."""
        block, local = module.block, threading.local()
        core = bool(self.core_widths)
        _, attention = self._attention(block)
        first = attention.in_proj_qkv if block.layer_type == GDN else attention.q_proj
        last = attention.out_proj if block.layer_type == GDN else attention.o_proj

        def keep(key):
            return lambda _, args: local.seen.__setitem__(key, args[0])

        def stop(_, args):
            raise _Stop
        hooks = [attention.register_forward_hook(lambda _, args, output: local.seen.__setitem__(
                     "attention", output[0] if isinstance(output, tuple) else output)),
                 block.mlp.register_forward_pre_hook(keep("normalized")),
                 block.mlp.gate.register_forward_pre_hook(stop)]
        if core:
            if isinstance(module, _Drafter):
                hooks += [module.envelope.e_proj.register_forward_pre_hook(keep("fc_embedding")),
                          module.envelope.h_proj.register_forward_pre_hook(keep("fc_hidden"))]
            hooks += [first.register_forward_pre_hook(keep("x")), last.register_forward_pre_hook(keep("o")),
                      block.mlp.shared_expert.down_proj.register_forward_pre_hook(keep("down"))]

        def record(hidden, ids):
            local.seen = seen = {}
            try:
                self._run(module, hidden, ids)()
                raise ValueError("the vendor layer did not reach its router")
            except _Stop:
                pass
            finally:
                local.seen = None
            seen["routes"] = self._route(block.mlp.gate, seen["normalized"])
            return seen
        try:
            yield record
        finally:
            for hook in hooks:
                hook.remove()

    def _route(self, gate, normalized):
        """The vendor router's top-k and BF16 routing weights, then the next k by the same softmax:
        ``(ids, gamma, near, near_gamma)`` of one record's MoE input. Calls the gate's ``forward``, which
        the recorder's stop hook on the gate module does not see."""
        logits, gamma, ids = gate.forward(normalized.reshape(-1, self.width))
        probs = F.softmax(logits, dtype=torch.float, dim=-1)       # the router's own probabilities
        near, near_gamma = calibrate.candidate_routes(probs, probs, ids,
                                                      norm_topk_prob=self.config.norm_topk_prob, scale=1.0)
        return ids, gamma.float(), near, near_gamma

    def _recorded(self, module, context, stores, keys, feed=None):
        """Every record's recording forward, two at once (``calibrate.ordered_streams``), in corpus
        order: ``keys`` of each record to ``stores`` (name -> (store, key)), the core taps to ``feed``,
        the routes kept in ``context.state["routes"]`` for ``routes``."""
        device = context.device
        records = ((state["hidden"], ids) for (_, state), ids in zip(context.edge("hidden"),
                                                                     self._device_prompts(device), strict=True))
        routes = []
        # The forwards are closed (their threads joined) before the recorder removes its hooks.
        with (self._recorder(module) as record,
              contextlib.closing(calibrate.ordered_streams(lambda item: record(*item), records, device)) as forwards):
            for seen in forwards:
                if feed is not None:
                    feed.add({tap: _fresh(seen[tap]) for tap in feed.accumulators})
                for name, store in stores.items():
                    store.append({key: seen[key] for key in keys[name]})
                routes.append(seen["routes"])
                del seen
        for store in stores.values():
            store.complete()
        context.state["mlp"] = stores["mlp"]
        context.state["routes"] = routes

    def _device_prompts(self, device):
        """The prompt ids on ``device``, copied once per pass rather than once per record and layer."""
        device = torch.device(device)
        if getattr(self, "_prompts_on", (None,))[0] != device:
            self._prompts_on = (device, [ids.to(device) for ids in self.prompts])
        return self._prompts_on[1]

    def _forward(self, module, hidden, ids, kept, routed):
        """The vendor forward of a decoder layer or the drafter with the recorded attention output and
        the given routed sum."""
        block = module.block
        name, attention = self._attention(block)
        experts = block.mlp.experts
        label = "the MTP drafter" if isinstance(module, _Drafter) else f"layer {module.index}"

        def same(_, args):
            if not torch.equal(args[0], kept["normalized"]):
                raise ValueError(f"{label} MoE input is not reproducible on this device")
        setattr(block, name, _Given(kept["attention"], pair=name == "self_attn"))
        block.mlp.experts = _Given(routed)
        hook = block.mlp.register_forward_pre_hook(same)
        try:
            return self._run(module, hidden, ids)()
        finally:
            hook.remove()
            setattr(block, name, attention)
            block.mlp.experts = experts

    def stages(self, module, context):
        unit, device = context.unit, context.device
        if unit == "embed":
            return
        if unit == "head":
            if self.core_widths:
                yield calibrate.Capture(
                    modules={"lm_head": module.head}, widths=self.core_widths,
                    rows=lambda: (module.mixer(record["hidden"]) for _, record in context.edge("hidden")))
            return
        routed = ("attention", "normalized")
        block = module.block
        core = bool(self.core_widths)
        if not core:
            # Without core widths only the routed phase's inputs are kept: no core capture reads the rest.
            self._recorded(module, context, dict(mlp=context.routed_inputs()), dict(mlp=routed))
            return
        if unit == DRAFTER:
            taps = ("fc_embedding", "fc_hidden", "x", "o", "normalized", "down")
            captures = [{MTP + "fc_embedding": module.envelope.e_proj.weight},
                        {MTP + "fc_hidden": module.envelope.h_proj.weight},
                        *({MTP_LAYER + leaf: block.get_submodule(leaf).weight for leaf in leaves}
                          for leaves in (*CORE[ATTENTION], *SHARED))]
        else:
            prefix = self._prefix(module.index)
            taps = ("x", "o", "normalized", "down")
            captures = [{prefix + leaf: block.get_submodule(leaf).weight for leaf in leaves}
                        for leaves in self._captures(module.index)]
        if context.hessian is not None:
            # A pass that encodes feeds each core Hessian during the forward, one add per record in corpus
            # order (on the feed's thread): the rows the scratch stores would hand back, without writing
            # and reading them.
            hessians = {tap: context.hessian(next(iter(weights.values())).shape[1])
                        for tap, weights in zip(taps, captures)}
            with calibrate.HessianFeed(hessians, device) as feed:
                self._recorded(module, context, dict(mlp=context.routed_inputs()), dict(mlp=routed), feed)
            for tap, weights in zip(taps, captures):
                yield calibrate.Capture(modules=weights, widths=self.core_widths, hessian=hessians.pop(tap))
            return
        # Verification: the core inputs are kept for ``rows()``.
        stores = dict(x=context.scratch("attention-input"), o=context.scratch("o-input"), mlp=context.scratch("mlp"))
        keys = dict(x=("x",), o=("o",), mlp=(*routed, "down"))
        if unit == DRAFTER:
            stores["fc_embedding"] = context.scratch("fc-embedding-input")
            stores["fc_hidden"] = context.scratch("fc-hidden-input")
            keys["fc_embedding"], keys["fc_hidden"] = ("fc_embedding",), ("fc_hidden",)
        self._recorded(module, context, stores, keys)

        def rows(store, key):
            return lambda: (record[key] for _, record in store.records(key, device=device))
        by_tap = dict(fc_embedding=(stores.get("fc_embedding"), "fc_embedding", stores.get("fc_embedding")),
                      fc_hidden=(stores.get("fc_hidden"), "fc_hidden", stores.get("fc_hidden")),
                      x=(stores["x"], "x", stores["x"]), o=(stores["o"], "o", stores["o"]),
                      normalized=(stores["mlp"], "normalized", None), down=(stores["mlp"], "down", None))
        for tap, weights in zip(taps, captures):
            store, key, kept = by_tap[tap]
            yield calibrate.Capture(modules=weights, rows=rows(store, key), widths=self.core_widths)
            if kept is not None:
                shutil.rmtree(kept.directory)

    def expert_groups(self, unit):
        if self._index(unit) is None and unit != DRAFTER:
            return None
        c = self.config
        return calibrate.ExpertSpec(
            count=c.num_experts, top_k=c.num_experts_per_tok, width=self.width, group_size=GROUP_SIZE,
            stages=EXPERT_STAGES, bits=self.expert_bits, input_dtype=torch.bfloat16, chunk_rows=CHUNK_ROWS)

    def routes(self, module, context):
        """The vendor router's top-k and BF16 routing weights, then the next k by the same softmax."""
        # Computed in the recording forward (``_route``); ``_recorded`` appends a record's routes and its MoE
        # input together, so both are in corpus order. Each record's routes are dropped once yielded.
        routes, inputs = context.state.pop("routes"), context.state["mlp"]
        if len(routes) != len(inputs.index):
            raise ValueError(f"{len(routes)} recorded routes for {len(inputs.index)} MoE inputs")
        routes.reverse()
        for _, record in inputs.records("normalized", device=context.device):
            yield record["normalized"].reshape(-1, self.width), *routes.pop()

    def expert_math(self, module, context):
        c = self.config
        return _Experts(self._unit_prefix(context.unit), self.width, c.moe_intermediate_size, c.num_experts)

    def finish(self, module, context, combined, bank):
        unit, device = context.unit, context.device
        if unit == "embed":
            for ids in self.prompts:
                # Qwen4MoeTextModel.forward: the embedding repeated into every stream.
                yield dict(hidden=F.embedding(ids.to(device), module.embedding).repeat(1, 1, self.config.hc_count))
            return
        if unit == "head":
            # The drafter's input: the target's last decoder output, before the final mixer.
            if self.drafter:
                for _, record in context.edge("hidden"):
                    yield dict(hidden=record["hidden"])
            return
        if combined is None:
            raise ValueError(f"{unit} is routed and needs the routed sum")
        offset, shift = 0, int(unit == DRAFTER)
        for (_, state), (_, kept), ids in zip(context.edge("hidden"), context.state["mlp"].records("attention", "normalized", device=device),
                                              self.prompts, strict=True):
            length = ids.numel() - shift
            routed = combined.narrow(0, offset, length).to(torch.bfloat16)
            offset += length
            yield dict(hidden=self._forward(module, state["hidden"], ids.to(device), kept, routed))

    # Package metadata.
    def expert_patterns(self):
        """One anchored pattern for every decoder layer's routed expert projection of the pass (the
        drafter's are named by the writer in the compact views)."""
        layers = [self._index(unit) for unit in self._units if unit.startswith("layer-")]
        if not layers:
            return []
        experts = "|".join(map(str, range(self.config.num_experts)))
        return [rf"^model\.language_model\.layers\.(?:{'|'.join(map(str, layers))})\.mlp\.experts"
                rf"\.(?:{experts})\.(?:{'|'.join(PARTS)})$"]

    def view_config(self, view, config, index):
        """Qwen4 reads its quantization declaration from the text config too."""
        declaration = config["quantization_config"]
        declaration["safetensors_index"] = index
        config["text_config"]["quantization_config"] = dict(declaration)
        return config

    # The layer probe's vendor forward and the held-out records.
    @property
    def reference_tokens(self):
        """Past the indexer's budget several times, and more than one query block of the calibration path."""
        c = self.config
        return max(c.indexer_budget + c.indexer_compress_ratio, REFERENCE_BUDGETS * c.indexer_budget)

    def probes(self, records):
        """Real held-out prompt tails; one is longer than the QSA token budget, so the indexer
        selects a sparse subset of the complete compressed blocks."""
        c = self.config
        cutoff = c.indexer_budget + c.indexer_compress_ratio
        rows = [torch.tensor(record["input_ids"][-PROBE_TOKENS:]) for record in records[:PROBES]]
        witness = next((record["input_ids"] for record in records if len(record["input_ids"]) >= cutoff), None)
        if witness is None:
            witness = _joined_windows(records, cutoff)
        if witness is None:
            raise ValueError(f"no held-out record reaches the {cutoff}-token QSA witness length")
        return [*rows, torch.tensor(witness[-cutoff:])]

    def kind(self, unit):
        index = self._index(unit)
        if index is None:
            return None if unit == "embed" else unit
        return self.kinds[index] + (", PLE" if index == self.ple else "")

    def exact(self, unit):
        """Every decoder layer and the drafter is routed: its ordered FP32 routed sum is held to
        ``reference_bar``."""
        return self.expert_groups(unit) is None

    def load_experts(self, module, tensors):
        """Reference only: copy one read unit's stacked experts into the vendor module."""
        experts = module.block.mlp.experts
        if experts.gate_up_proj.is_meta:
            device = module.block.mlp.gate.weight.device
            for key, value in list(experts.state_dict().items()):
                experts._parameters[key] = torch.nn.Parameter(
                    torch.empty(value.shape, dtype=torch.bfloat16, device=device), requires_grad=False)
        for name, value in tensors.items():
            stacked, _, span = name.removesuffix("]").rpartition("[")
            start, stop = map(int, span.split(":"))
            getattr(experts, stacked.rsplit(".", 1)[-1])[start:stop].copy_(value)

    def reference(self, unit, module, context):
        """The vendor forward of each input record (a decoder layer's or the drafter's, routed experts
        loaded). The head passes its input on to the drafter, or writes an empty boundary without one
        (its input is still kept for the held-out ``lm_head`` rows)."""
        if unit == "embed":
            return None
        if unit == "head":
            return (dict(hidden=record["hidden"]) for _, record in context.edge("hidden")) if self.drafter else iter(())
        with _one_call(_vendor()[1]):
            return [dict(hidden=self._run(module, state["hidden"], ids.to(context.device))())
                    for (_, state), ids in zip(context.edge("hidden"), self.prompts, strict=True)]
