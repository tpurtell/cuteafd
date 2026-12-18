"""Native target and sliding-window cache programs for the selected serving geometries."""

import dataclasses
import importlib
import inspect
from functools import partial
from pathlib import Path
import sys

# The placement worker also loads exporters by file path, not just as scripts.
_aot_dir = str(Path(__file__).resolve().parent)
if _aot_dir not in sys.path:
    sys.path.insert(0, _aot_dir)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import _pinned_sparkinfer

INTEGER_FORMATS = ("i8", "i8:i4", "i4")
MINIMAX_FORMATS = (*INTEGER_FORMATS, "bf16")
# Opt-in BMS page values of MiniMax's planes (`GQA_KV_CACHE=i4m`, `i8:i4m`).
MINIMAX_BMS_FORMATS = ("i4m", "i8:i4m")
# Private opt-in rotated BMS page value for MiniMax-M3 (#493 Wave 2: `i4mr` only;
# `i8:i4mr` has no MiniMax kernels and stays unexported/fail-closed).
MINIMAX_RHT128_BMS_FORMATS = ("i4mr",)
# Opt-in unrotated BMS page values of Qwen4 and dense Qwen (`GQA_KV_CACHE=i4m`, `i8:i4m`).
QWEN_BMS_FORMATS = ("i4m", "i8:i4m")
# Private opt-in rotated BMS page values for Qwen4 and dense Qwen (#493 PR 1: `i4mr` only;
# `i8:i4mr` stays unexported/fail-closed until its own wiring and qualification pass).
QWEN_RHT128_BMS_FORMATS = ("i4mr",)
FAMILIES = ("qwen4", "inkling2", "inkling2_mini", "minimax", "qwen35", "qwen38")


def require_p3d_k3(geometries):
    """Refuse incomplete/pre-K3 pins for the selected candidate families."""
    selected = set(geometries).intersection(FAMILIES)
    if not selected:
        return
    try:
        from b12x.attention._shared.gqa_int_cache import GQA_INT_FORMATS, SWA_INT_FORMATS
        from b12x.integration import cuteafd as c
        ok = GQA_INT_FORMATS == INTEGER_FORMATS and SWA_INT_FORMATS == ("i8",)
        if "qwen4" in selected:
            ok = ok and all(c.QWEN38_FLASH_NEXT.kv_record_bytes(fmt) > 0
                            for fmt in INTEGER_FORMATS)
        if selected.intersection(("qwen35", "qwen38")):
            from b12x.integration.cuteafd import qwen_dense as dense
            owners = (getattr(c, symbol) for name, symbol in
                      (("qwen35", "QWEN35_9B"), ("qwen38", "QWEN38_27B"))
                      if name in selected)
            ok = ok and all(g.kv_record_bytes(fmt) > 0 for g in owners for fmt in INTEGER_FORMATS)
            ok = ok and "kv_format" in inspect.signature(dense.compile_qwen_dense_post_aot).parameters
            reader = inspect.signature(dense.compile_qwen_dense_full_gqa_aot).parameters
            ok = ok and {"kv_format", "max_splits", "split_chunk"}.issubset(reader)
        if selected.intersection(("inkling2", "inkling2_mini")):
            from b12x.integration.cuteafd.inkling2_attention import record_bytes
            owners = (getattr(c, symbol) for name, symbol in
                      (("inkling2", "INKLING2_SMALL"), ("inkling2_mini", "INKLING2_MINI"))
                      if name in selected)
            ok = ok and all(record_bytes(g, fmt) > 0 for g in owners for fmt in INTEGER_FORMATS)
        if "minimax" in selected:
            from b12x.integration.cuteafd.minimax import compile_minimax_kv_pack_aot
            from b12x.integration.cuteafd.minimax_attention import compile_minimax_attention_aot
            # #54 adds a native BF16 writer; the older K3 pin has only FP8
            # and integer plane packers even though its signatures match.
            from b12x.integration.cuteafd.pointwise import PackBf16KvPlane
            ok = ok and callable(PackBf16KvPlane) and all("kv_format" in inspect.signature(fn).parameters
                            for fn in (compile_minimax_kv_pack_aot, compile_minimax_attention_aot))
    except (ImportError, AttributeError, TypeError, ValueError):
        ok = False
    if not ok:
        raise SystemExit("native target KV exports need the K3 kernels in the verified sparkinfer pin")


def programs(geometries, decode_rows, prefill_rows):
    """Append target writers/readers for the selected families, with legacy row bounds."""
    from b12x.integration import cuteafd as c

    work = []

    def add(family, stem, op, compiler, params, *positional):
        metadata = dict(params)
        work.append((family, stem, op, metadata, partial(compiler, *positional, **params)))

    for family in FAMILIES:
        if family not in geometries:
            continue
        if family == "qwen4":
            from b12x.integration.cuteafd import qwen4_attention as a, qwen4_index_tail as index_tail
            for fmt in INTEGER_FORMATS:
                tag = fmt.replace(":", "_")
                add(family, f"attn_post_c_kv_{tag}", "attn_post_c", index_tail.compile_qwen4_attn_post_c_aot,
                    dict(max_rows=prefill_rows, kv_format=fmt), c.QWEN38_FLASH_NEXT)
                routes = [("decode", decode_rows), ("prefill", prefill_rows)]
                if 128 not in (decode_rows, prefill_rows):
                    routes.append(("decode", 128))
                for route, rows in routes:
                    add(family, f"sparse_gqa_kv_{tag}_m{rows}", "sparse_gqa",
                        a.compile_qwen4_sparse_gqa_aot,
                        dict(max_rows=rows, kv_format=fmt, route=route), c.QWEN38_FLASH_NEXT)
            work += qwen4_bms_programs(c.QWEN38_FLASH_NEXT, a, index_tail, decode_rows, prefill_rows)
        elif family in ("qwen35", "qwen38"):
            from b12x.integration.cuteafd import qwen_dense as dense
            g = c.QWEN35_9B if family == "qwen35" else c.QWEN38_27B
            for fmt in INTEGER_FORMATS:
                tag = fmt.replace(":", "_")
                add(family, f"attn_post_kv_{tag}", "attn_post", dense.compile_qwen_dense_post_aot,
                    dict(max_rows=prefill_rows, kv_format=fmt), g)
                # Enable per-row split-K only for hardware-qualified Qwen 3.8 27B i8 decode
                # (rows <= 64); 9B (qwen35), non-i8 KV formats, and prefill stay single-split.
                for rows in dict.fromkeys((decode_rows, prefill_rows)):
                    params = (dict(max_rows=rows, max_splits=32, split_chunk=512, kv_format=fmt)
                              if family == "qwen38" and fmt == "i8" and rows <= 64
                              else dict(max_rows=rows, max_splits=1, kv_format=fmt))
                    add(family, f"full_gqa_kv_{tag}_m{rows}", "full_gqa",
                        dense.compile_qwen_dense_full_gqa_aot,
                        params, g)
            work += qwen_dense_bms_programs(family, g, dense, decode_rows, prefill_rows)
        elif family in ("inkling2", "inkling2_mini"):
            import torch
            from b12x.integration.cuteafd.inkling2_attention import compile_inkling2_attention_aot
            from b12x.integration.cuteafd.inkling2_glue import compile_inkling2_kv_pack_aot
            g = c.INKLING2_SMALL if family == "inkling2" else c.INKLING2_MINI
            parts = (1, 2) if family == "inkling2" else (1,)
            for part in parts:
                owner = dataclasses.replace(g, heads=24, kv_heads=4) if part == 2 else g
                suffix = "_tp2" if part == 2 else ""
                routes = [("decode", decode_rows), ("prefill", prefill_rows)]
                if decode_rows < 128:
                    routes.append(("decode", 128))
                for kind, formats in (("global", INTEGER_FORMATS), ("local", ("i8",))):
                    for fmt in formats:
                        tag = fmt.replace(":", "_")
                        for route, rows in routes:
                            add(family, f"{kind}_attention_{route}_{tag}_v2_m{rows}{suffix}", "attention",
                                compile_inkling2_attention_aot,
                                dict(kind=kind, route=route, max_rows=rows, kv_format=fmt), owner)
                for fmt in INTEGER_FORMATS:
                    for dtype, dtype_tag in ((torch.bfloat16, "bf16"), (torch.float32, "f32")):
                        tag = fmt.replace(":", "_")
                        params = dict(heads=owner.kv_heads, dim=128, input_dtype=dtype,
                                      max_rows=prefill_rows, kv_format=fmt)
                        add(family, f"kv_pack_{tag}_{dtype_tag}_v2{suffix}", "kv_pack",
                            compile_inkling2_kv_pack_aot, params)
                        work[-1][3]["input_dtype"] = str(dtype).removeprefix("torch.")
            from export_b12x_inkling_bms import programs as inkling_bms_programs
            work.extend(inkling_bms_programs(family, decode_rows, prefill_rows))
        else:
            from b12x.integration.cuteafd import minimax
            from b12x.integration.cuteafd.minimax import compile_minimax_kv_pack_aot
            from b12x.integration.cuteafd.minimax_attention import compile_minimax_attention_aot
            for fmt in MINIMAX_FORMATS:
                tag = fmt.replace(":", "_")
                for qh, kvh, suffix in ((64, 4, ""), (32, 2, "_h32")):
                    pack_suffix = "_h2" if kvh == 2 else ""
                    add(family, f"kv_pack{pack_suffix}_kv_{tag}", "minimax_kv_pack",
                        compile_minimax_kv_pack_aot, dict(heads=kvh, kv_format=fmt))
                    work[-1][3]["max_rows"] = prefill_rows
                    for mode, rows in (("decode", decode_rows), ("extend", prefill_rows)):
                        add(family, f"attention_{mode}{suffix}_kv_{tag}", "minimax_attention",
                            compile_minimax_attention_aot,
                            dict(max_rows=rows, max_batch=decode_rows, mode=mode,
                                 query_heads=qh, kv_heads=kvh, kv_format=fmt))
                    if decode_rows < 128:
                        add(family, f"attention_decode{suffix}_kv_{tag}_m128", "minimax_attention",
                            compile_minimax_attention_aot,
                            dict(max_rows=128, max_batch=128, mode="decode",
                                 query_heads=qh, kv_heads=kvh, kv_format=fmt))
            work += minimax_bms_programs(minimax, compile_minimax_kv_pack_aot, compile_minimax_attention_aot,
                                         decode_rows, prefill_rows)
    return work


def _supports_minimax_rht128(minimax, pack, attention) -> bool:
    """Return True when the SparkInfer pin exposes S2 MiniMax RHT_128 `i4mr` compilers.

    Pre-S2 pins and stub fixtures without `_KvPackBmsRht`/`_AttentionRht` return False;
    a partial pin exposing only one side or missing `live_rows` fails loudly.
    """
    has_pack_rht = "_KvPackBmsRht" in vars(minimax)
    attn_mod = sys.modules.get("b12x.integration.cuteafd.minimax_attention")
    has_attn_rht = attn_mod is not None and "_AttentionRht" in vars(attn_mod)
    if not (has_pack_rht or has_attn_rht):
        return False
    if not (has_pack_rht and has_attn_rht):
        raise AttributeError("MiniMax RHT_128 pin has incomplete _KvPackBmsRht / _AttentionRht support")
    if (
        "live_rows" not in inspect.signature(pack).parameters
        or "live_rows" not in inspect.signature(attention).parameters
    ):
        raise AttributeError("MiniMax RHT_128 compilers lack S2 live_rows=False ABI")
    return True


def minimax_bms_programs(minimax, pack, attention, decode_rows, prefill_rows):
    """Opt-in BMS pages (RFC #402, #493 Wave 2): per unrotated value (`i4m`, `i8:i4m`) and rank
    geometry (whole layers of 4 KV heads, a TP2 heads rank of 2), the plane writer, the decode
    and extend readers and both seals, exactly the names the daemon binds (`minimax_m3/bms.rs`
    `program_names`). On S2 RHT-capable pins, also exports the private rotated `i4mr` exact-row
    writer and decode/extend readers (+6 programs across h64/4 & h32/2, reusing the base `i4m`
    sealer cubins with zero duplicate sealers; `i8:i4mr` stays unexported). BMS caps
    `DECODE_ROWS` at 64, so there is no `_m128` reader and no `*_live` twin. A pin without the
    MiniMax BMS kernels exports none of them; on a pin that has them a missing seal is an export
    error."""
    if not hasattr(minimax, "minimax_bms_seal_programs"):
        return []
    work = []
    for qh, kvh, suffix in ((64, 4, ""), (32, 2, "_h32")):
        pack_suffix, seal_prefix = ("_h2", "h2_") if kvh == 2 else ("", "")
        seals = minimax.minimax_bms_seal_programs(heads=kvh)
        for fmt in MINIMAX_BMS_FORMATS:
            tag = fmt.replace(":", "_")
            work.append(("minimax", f"kv_pack{pack_suffix}_kv_{tag}", "minimax_kv_pack",
                         dict(heads=kvh, kv_format=fmt, max_rows=prefill_rows),
                         partial(pack, heads=kvh, kv_format=fmt)))
            for mode, rows in (("decode", decode_rows), ("extend", prefill_rows)):
                params = dict(max_rows=rows, max_batch=decode_rows, mode=mode, query_heads=qh, kv_heads=kvh,
                              kv_format=fmt)
                work.append(("minimax", f"attention_{mode}{suffix}_kv_{tag}", "minimax_attention", params,
                             partial(attention, **params)))
            for stem in ("bms_seal", "bms_seal_from"):
                name = f"{seal_prefix}{stem}_kv_{tag}"
                work.append(("minimax", name, stem, dict(heads=kvh, kv_format=fmt), seals[f"minimax_{name}"]))
    if _supports_minimax_rht128(minimax, pack, attention):
        bms_decode_rows = min(decode_rows, 64)
        for qh, kvh, suffix in ((64, 4, ""), (32, 2, "_h32")):
            pack_suffix = "_h2" if kvh == 2 else ""
            for fmt in MINIMAX_RHT128_BMS_FORMATS:
                tag = fmt.replace(":", "_")
                work.append(("minimax", f"kv_pack{pack_suffix}_kv_{tag}", "minimax_kv_pack",
                             dict(heads=kvh, kv_format=fmt, max_rows=prefill_rows),
                             partial(pack, heads=kvh, kv_format=fmt, live_rows=False)))
                for mode, rows in (("decode", bms_decode_rows), ("extend", prefill_rows)):
                    params = dict(max_rows=rows, max_batch=bms_decode_rows, mode=mode, query_heads=qh, kv_heads=kvh,
                                  kv_format=fmt)
                    work.append(("minimax", f"attention_{mode}{suffix}_kv_{tag}", "minimax_attention", params,
                                 partial(attention, live_rows=False, **params)))
    return work


def _supports_qwen_bms(g) -> bool:
    """Return True when the SparkInfer pin's Qwen geometry exposes unrotated BMS layouts.

    Pre-BMS pins lack ``kv_page_stride_bytes`` and return ``False``; on a BMS-capable pin,
    any layout failure in ``kv_record_bytes`` or ``kv_page_stride_bytes`` propagates rather
    than silently dropping BMS exports.
    """
    if not hasattr(g, "kv_page_stride_bytes"):
        return False
    for fmt in QWEN_BMS_FORMATS:
        if g.kv_record_bytes(fmt) <= 0 or g.kv_page_stride_bytes(fmt) <= 0:
            raise ValueError(f"broken Qwen BMS layout for {getattr(g, 'name', g)!r} format {fmt!r}")
    return True


def _require_gqa_bms_seal():
    """Load the shared Option (a) GQA BMS sealer module; a BMS pin lacking it is an export error."""
    seals = importlib.import_module("b12x.integration.cuteafd.gqa_bms_seal")
    if not (
        callable(getattr(seals, "compile_gqa_bms_seal_aot", None))
        and callable(getattr(seals, "compile_gqa_bms_seal_from_launch_rows_aot", None))
    ):
        raise AttributeError("b12x.integration.cuteafd.gqa_bms_seal lacks BMS seal compilers")
    return seals


def _load_qwen4_rht128():
    """Load SparkInfer's Qwen4 RHT_128 module when present on the pin; None on pre-RHT128 pins.

    A pin exposing `qwen4_rht128` without the S1 exact-row (`live_rows=False`) compilers fails
    loudly rather than silently dropping rotated exports.
    """
    try:
        rht = importlib.import_module("b12x.integration.cuteafd.qwen4_rht128")
    except ModuleNotFoundError as exc:
        if exc.name == "b12x.integration.cuteafd.qwen4_rht128":
            return None
        raise
    post = getattr(rht, "compile_qwen4_rht128_post_aot", None)
    reader = getattr(rht, "compile_qwen4_rht128_selected_attention_aot", None)
    if not (callable(post) and callable(reader)):
        raise AttributeError("b12x.integration.cuteafd.qwen4_rht128 lacks exact-row RHT compilers")
    if (
        "live_rows" not in inspect.signature(post).parameters
        or "live_rows" not in inspect.signature(reader).parameters
    ):
        raise AttributeError("b12x.integration.cuteafd.qwen4_rht128 lacks S1 live_rows=False exact-row ABI")
    return rht


def _require_qwen_dense_rht128(dense):
    """Return `(post, full_gqa)` compilers from `qwen_dense` when present on the pin, else None.

    Uses `vars(dense)` so stub modules with `__getattr__` on pre-RHT pins are not misdetected as
    RHT-capable; on an S1 pin exposing either RHT symbol, a missing companion or missing `live_rows`
    parameter fails loudly.
    """
    ns = vars(dense)
    has_post = "compile_qwen_dense_rht128_post_aot" in ns
    has_reader = "compile_qwen_dense_rht128_full_gqa_aot" in ns
    if not (has_post or has_reader):
        return None
    post = ns.get("compile_qwen_dense_rht128_post_aot")
    reader = ns.get("compile_qwen_dense_rht128_full_gqa_aot")
    if not (callable(post) and callable(reader)):
        raise AttributeError("b12x.integration.cuteafd.qwen_dense has incomplete RHT_128 compilers")
    if (
        "live_rows" not in inspect.signature(post).parameters
        or "live_rows" not in inspect.signature(reader).parameters
    ):
        raise AttributeError("b12x.integration.cuteafd.qwen_dense RHT_128 compilers lack S1 live_rows=False ABI")
    return post, reader


def qwen4_bms_programs(g, attention, index_tail, decode_rows, prefill_rows):
    """Opt-in Qwen4 BMS pages (#412, #493): per unrotated BMS format (`i4m`, `i8:i4m`), the
    Option (a) attn_post_c writer, decode (`m64` only: BMS caps DECODE_ROWS at 64, no `_m128`) and
    prefill (`m4096`) sparse GQA readers, and both shared GQA BMS sealers (`bms_seal` at capacity
    64, `bms_seal_from` at capacity `prefill_rows`). On S1 RHT-capable pins, also exports the
    private rotated `i4mr` exact-row writer and `m64`/`m4096` readers (+3 programs, reusing the
    base `i4m` sealer cubins with zero duplicate sealers). Exact-row only (no `*_live` twins). A
    pin without Qwen4 BMS layouts exports none; on a pin that has them a missing sealer is an
    export error."""
    if not _supports_qwen_bms(g):
        return []
    seals = _require_gqa_bms_seal()
    bms_decode_rows = min(decode_rows, 64)
    if prefill_rows <= bms_decode_rows:
        raise ValueError(
            f"qwen4 BMS sparse_gqa requires prefill_rows ({prefill_rows}) > min(decode_rows, 64) "
            f"({bms_decode_rows}) so decode and prefill route symbols cannot collide"
        )
    routes = (("decode", bms_decode_rows), ("prefill", prefill_rows))
    work = []
    for fmt in QWEN_BMS_FORMATS:
        tag = fmt.replace(":", "_")
        post_params = dict(max_rows=prefill_rows, kv_format=fmt)
        work.append(("qwen4", f"attn_post_c_kv_{tag}", "attn_post_c", post_params,
                     partial(index_tail.compile_qwen4_attn_post_c_aot, g, **post_params)))
        for route, rows in routes:
            reader_params = dict(max_rows=rows, kv_format=fmt, route=route)
            work.append(("qwen4", f"sparse_gqa_kv_{tag}_m{rows}", "sparse_gqa", reader_params,
                         partial(attention.compile_qwen4_sparse_gqa_aot, g, **reader_params)))
        work.append(("qwen4", f"bms_seal_kv_{tag}", "bms_seal",
                     dict(max_rows=64, kv_format=fmt, mode="staging"),
                     partial(seals.compile_gqa_bms_seal_aot, kv_heads=g.kv_heads, head_dim=g.head_dim,
                             kv_format=fmt, name=f"qwen4_bms_seal_kv_{tag}")))
        work.append(("qwen4", f"bms_seal_from_kv_{tag}", "bms_seal_from",
                     dict(max_rows=prefill_rows, kv_format=fmt, mode="launch_rows"),
                     partial(seals.compile_gqa_bms_seal_from_launch_rows_aot, kv_heads=g.kv_heads,
                             head_dim=g.head_dim, kv_format=fmt, name=f"qwen4_bms_seal_from_kv_{tag}")))
    rht = _load_qwen4_rht128()
    if rht is not None:
        for fmt in QWEN_RHT128_BMS_FORMATS:
            tag = fmt.replace(":", "_")
            post_params = dict(max_rows=prefill_rows, kv_format=fmt)
            work.append(("qwen4", f"attn_post_c_kv_{tag}", "attn_post_c", post_params,
                         partial(index_tail.compile_qwen4_attn_post_c_aot, g, **post_params)))
            for route, rows in routes:
                reader_params = dict(max_rows=rows, kv_format=fmt, route=route)
                work.append(("qwen4", f"sparse_gqa_kv_{tag}_m{rows}", "sparse_gqa", reader_params,
                             partial(rht.compile_qwen4_rht128_selected_attention_aot, g, live_rows=False,
                                     **reader_params)))
    return work


def qwen_dense_bms_programs(family, g, dense, decode_rows, prefill_rows):
    """Opt-in dense Qwen (`qwen35`/`qwen38`) BMS pages (#412, #493): per unrotated BMS format
    (`i4m`, `i8:i4m`), the Option (a) attn_post writer (capacity 4096), single-split `full_gqa`
    readers (`m64` and `m4096`, no `route` key, no `_m128`), and both shared GQA BMS sealers
    (`bms_seal` at capacity 64, `bms_seal_from` at capacity 4096). On S1 RHT-capable pins, also
    exports the private rotated `i4mr` exact-row writer (capacity 4096) and single-split
    (`max_splits=1`) `m64`/`m4096` readers (+3 programs per family, reusing the base `i4m` sealer
    cubins with zero duplicate sealers). Exact-row only (no `*_live` twins). Always emits the
    fixed dense Qwen runtime capacities (`64` and `4096`) regardless of caller `decode_rows` /
    `prefill_rows` overrides so non-4096 prefill or equal capacities never drop `m4096` or collide.
    A pin without dense Qwen BMS layouts exports none; on a pin that has them a missing sealer is
    an export error."""
    if not _supports_qwen_bms(g):
        return []
    seals = _require_gqa_bms_seal()
    bms_decode_rows = 64
    bms_prefill_rows = 4096
    reader_capacities = (bms_decode_rows, bms_prefill_rows)
    work = []
    for fmt in QWEN_BMS_FORMATS:
        tag = fmt.replace(":", "_")
        post_params = dict(max_rows=bms_prefill_rows, kv_format=fmt)
        work.append((family, f"attn_post_kv_{tag}", "attn_post", post_params,
                     partial(dense.compile_qwen_dense_post_aot, g, **post_params)))
        for rows in reader_capacities:
            reader_params = dict(max_rows=rows, max_splits=1, kv_format=fmt)
            work.append((family, f"full_gqa_kv_{tag}_m{rows}", "full_gqa", reader_params,
                         partial(dense.compile_qwen_dense_full_gqa_aot, g, **reader_params)))
        work.append((family, f"bms_seal_kv_{tag}", "bms_seal",
                     dict(max_rows=bms_decode_rows, kv_format=fmt, mode="staging"),
                     partial(seals.compile_gqa_bms_seal_aot, kv_heads=g.kv_heads, head_dim=g.head_dim,
                             kv_format=fmt, name=f"{family}_bms_seal_kv_{tag}")))
        work.append((family, f"bms_seal_from_kv_{tag}", "bms_seal_from",
                     dict(max_rows=bms_prefill_rows, kv_format=fmt, mode="launch_rows"),
                     partial(seals.compile_gqa_bms_seal_from_launch_rows_aot, kv_heads=g.kv_heads,
                             head_dim=g.head_dim, kv_format=fmt, name=f"{family}_bms_seal_from_kv_{tag}")))
    rht = _require_qwen_dense_rht128(dense)
    if rht is not None:
        rht_post, rht_reader = rht
        for fmt in QWEN_RHT128_BMS_FORMATS:
            tag = fmt.replace(":", "_")
            post_params = dict(max_rows=bms_prefill_rows, kv_format=fmt)
            work.append((family, f"attn_post_kv_{tag}", "attn_post", post_params,
                         partial(rht_post, g, live_rows=False, **post_params)))
            for rows in reader_capacities:
                reader_params = dict(max_rows=rows, max_splits=1, kv_format=fmt)
                work.append((family, f"full_gqa_kv_{tag}_m{rows}", "full_gqa", reader_params,
                             partial(rht_reader, g, live_rows=False, **reader_params)))
    return work
