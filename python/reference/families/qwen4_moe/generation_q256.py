"""Review-bound long BF16 eager query tiling; no QSA/K/cache math changes.

Only the native attention interface is tiled, after the vendor has computed
Q/K/V, QSA selection and its original additive mask. Each tile calls the
pinned vendor eager function with full K/V and the corresponding mask rows.
Attention weights are semantically unused in the text-only greedy route.
"""
from contextlib import contextmanager
import sys
import time

QTILE = 256
MIN_TILED_Q = 4096
SCHEMA = "cuteafd.qwen4_moe.generation-identity/2"
ROUTE = "vendor-eager-native-bf16-resident-text-lazy-ple-q256-v1"


def use_q256(query_length, cache):
    """Only initial long prefill; never alter decode or short vendor calls."""
    if cache is not None and query_length != 1:
        raise ValueError("Q256 identity requires single-token cache continuation")
    return cache is None and query_length >= MIN_TILED_Q


def tile_ranges(query_length):
    if type(query_length) is not int or query_length <= 0:
        raise ValueError("invalid Q256 query extent")
    for lo in range(0, query_length, QTILE):
        yield lo, min(lo+QTILE, query_length)


def allocation_sample(cuda):
    """Read counters only after context exists; no synchronize/reset/init."""
    if cuda is None or not cuda.is_initialized():
        return {"cuda_initialized": False}
    return {"cuda_initialized": True,
            "cuda_allocated_bytes": int(cuda.memory_allocated()),
            "cuda_reserved_bytes": int(cuda.memory_reserved()),
            "cuda_peak_allocated_bytes": int(cuda.max_memory_allocated()),
            "cuda_peak_reserved_bytes": int(cuda.max_memory_reserved())}


@contextmanager
def phase(trace, cuda, name, **fields):
    if trace is None or trace.path is None:
        yield
        return
    # Existing PhaseTrace emits host proc/PSI/page-cache and IO snapshots.
    span_id, started = trace.next_id, time.monotonic_ns()
    trace.next_id += 1
    trace.emit("begin", name, span_id, **fields, **allocation_sample(cuda))
    try:
        yield
    except BaseException as first:
        # A telemetry failure must never replace the native first exception.
        try:
            trace.emit("error", name, span_id, elapsed_ns=time.monotonic_ns()-started,
                       error_type=type(first).__name__, **fields, **allocation_sample(cuda))
        except BaseException:
            pass
        raise
    else:
        trace.emit("end", name, span_id, elapsed_ns=time.monotonic_ns()-started,
                   **fields, **allocation_sample(cuda))


def tiled_eager(original, module, query, key, value, attention_mask, scaling,
                dropout=0.0, *, trace=None, cuda=None, **kwargs):
    """Invoke genuine native eager over Q rows only; don't retain full weights."""
    import torch
    attention_capture = kwargs.get("output_attentions")
    if (module.training or dropout != 0.0 or (attention_capture is not None and attention_capture is not False)
            or module.config._attn_implementation != "eager"):
        raise ValueError("Q256 requires evaluation eager attention with weights unobserved")
    if (query.ndim != 4 or key.ndim != 4 or value.shape != key.shape
            or query.shape[0] != 1 or key.shape[0] != 1
            or query.shape[-1] != key.shape[-1]
            or not key.shape[1] or query.shape[1] != key.shape[1]*module.num_key_value_groups
            or query.dtype != torch.bfloat16 or key.dtype != query.dtype or value.dtype != query.dtype
            or key.device != query.device or value.device != query.device):
        raise ValueError("Q256 requires native batch-one BF16 grouped attention")
    _, heads, qlen, dim = query.shape
    klen = key.shape[-2]
    if not 0 < qlen <= klen:
        raise ValueError("invalid native full-K extent")
    indices = kwargs.get("indices")
    if (attention_mask is None or tuple(attention_mask.shape) != (1, 1, qlen, klen)
            or attention_mask.dtype != query.dtype or attention_mask.device != query.device
            or not isinstance(indices, torch.Tensor) or indices.ndim != 3
            or tuple(indices.shape[:2]) != (1, qlen)
            or indices.dtype not in (torch.int32, torch.int64) or indices.device != query.device):
        raise ValueError("native additive mask or QSA selection extent differs")
    # Full output only; no [H,T,K] score/weight or concatenation allocation.
    out = query.new_empty((1, qlen, heads, dim))
    for lo, hi in tile_ranges(qlen):
        controls = {**kwargs, "indices": indices[:, lo:hi]}
        with phase(trace, cuda, "q256_native_eager_tile", layer=module.layer_idx,
                   query_start=lo, query_end=hi, full_k_tokens=klen,
                   score_bf16_logical_bytes=heads*(hi-lo)*klen*2,
                   score_f32_logical_bytes=heads*(hi-lo)*klen*4):
            # No K truncation, no rewritten QSA/mask, no alternative softmax.
            tile, weights = original(module, query[:, :, lo:hi], key, value,
                                     attention_mask[:, :, lo:hi], scaling,
                                     dropout=dropout, **controls)
            if (tuple(tile.shape) != (1, hi-lo, heads, dim) or tile.dtype != query.dtype
                    or tuple(weights.shape) != (1, heads, hi-lo, klen) or weights.dtype != query.dtype):
                raise ValueError("native eager tile output extent/dtype differs")
            out[:, lo:hi].copy_(tile)
            del weights, tile
    # Decoder explicitly discards the weights; no attention-recording request
    # is permitted in this route. Returning None is intentional, never a full
    # materialized tensor or fake sparse weights.
    return out, None


@contextmanager
def long_prefill(reference, text, trace, cuda):
    """Isolate temporary native interface replacement and passive phase scopes."""
    attention_capture = getattr(text.config, "output_attentions", False)
    if (text.config._attn_implementation != "eager"
            or (attention_capture is not None and attention_capture is not False)):
        raise ValueError("Q256 requires native eager text with no attention capture")
    original = reference.eager_attention_forward
    if (getattr(original, "_qwen559_q256", False)
            or reference.ALL_ATTENTION_FUNCTIONS.get_interface("eager", original) is not original):
        raise ValueError("Q256 requires the pinned native eager interface")
    # The vendor normalizes the checkpoint's raw "full_attention" label
    # to "indexed_attention" before constructing decoder layers. Bind the
    # actual native layer instances and ordered component indices to that
    # normalized config before installing any temporary replacement.
    topology = tuple(text.config.layer_types)
    if (len(topology) != text.config.num_hidden_layers
            or len(text.layers) != len(topology)
            or any(kind not in ("linear_attention", "indexed_attention") for kind in topology)):
        raise ValueError("Q256 requires normalized native text topology")
    expected_layers = []
    for index, (layer, kind) in enumerate(zip(text.layers, topology)):
        if (not isinstance(layer, reference.Qwen4MoeTextDecoderLayer)
                or layer.layer_type != kind):
            raise ValueError("Q256 native layer topology differs from config")
        if kind == "linear_attention":
            component = getattr(layer, "linear_attn", None)
            if (not isinstance(component, reference.Qwen4MoeTextGatedDeltaNet)
                    or component.layer_idx != index):
                raise ValueError("Q256 native linear layer order differs")
        else:
            component = getattr(layer, "self_attn", None)
            indexer = getattr(component, "indexer", None)
            if (not isinstance(component, reference.Qwen4MoeTextAttention)
                    or component.layer_idx != index
                    or not isinstance(indexer, reference.Qwen4MoeTextQSAIndexer)
                    or indexer.layer_idx != index):
                raise ValueError("Q256 native indexed layer order or indexer differs")
            expected_layers.append(index)
    if not expected_layers:
        raise ValueError("Q256 scope lacks native indexed attention layers")
    observed_layers = []
    wrapped_instances = []

    def wrap(instance, label, layer):
        saved = instance.forward
        own = "forward" in instance.__dict__
        def observed(*args, **kwargs):
            with phase(trace, cuda, label, layer=layer):
                return saved(*args, **kwargs)
        instance.forward = observed
        wrapped_instances.append((instance, own, saved))

    def interface(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        if (query.shape[-2] < MIN_TILED_Q or len(observed_layers) >= len(expected_layers)
                or module is not text.layers[expected_layers[len(observed_layers)]].self_attn):
            raise ValueError("unexpected native attention extent or layer order in Q256 scope")
        result = tiled_eager(original, module, query, key, value, attention_mask, scaling,
                             dropout=dropout, trace=trace, cuda=cuda, **kwargs)
        observed_layers.append(module.layer_idx)
        return result
    interface._qwen559_q256 = True
    try:
        reference.eager_attention_forward = interface
        if reference.ALL_ATTENTION_FUNCTIONS.get_interface("eager", interface) is not interface:
            raise ValueError("Q256 eager interface substitution not honored")
        for index, layer in enumerate(text.layers):
            wrap(layer, "q256_layer", index)
            if layer.layer_type == "linear_attention":
                wrap(layer.linear_attn, "q256_native_gdn", index)
            elif layer.layer_type == "indexed_attention":
                wrap(layer.self_attn, "q256_native_full_attention", index)
                wrap(layer.self_attn.indexer, "q256_native_qsa", index)
            else:
                raise ValueError("unexpected native text layer type")
        yield
        if observed_layers != expected_layers:
            raise ValueError("Q256 native attention interface coverage incomplete")
    finally:
        first = sys.exc_info()[1]
        restore_error = None
        for instance, own, saved in reversed(wrapped_instances):
            try:
                if own:
                    instance.forward = saved
                else:
                    del instance.forward
            except BaseException as error:
                restore_error = restore_error or error
        try:
            reference.eager_attention_forward = original
        except BaseException as error:
            restore_error = restore_error or error
        if first is None and restore_error is not None:
            raise restore_error
