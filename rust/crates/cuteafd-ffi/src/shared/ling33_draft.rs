//! The programs of Ling-3.3-flash's official dSpark drafter (`ling33_dspark_*`, sparkinfer
//! `b12x/integration/cuteafd/ling33_dspark.py`), checked against the manifest before anything is loaded: target fuse,
//! context records, attention producer, attention, gated output, add and norm, router, routed and shared experts,
//! vanilla Markov and confidence.
//!
//! The routed experts are not a program of the drafter's own kernels: `ling33_dspark_moe_grouped_*` is `fp8_moe`'s
//! decode program for BF16 experts (`LING33_DSPARK_EXPERTS`), which reads each expert a launch uses once.
//!
//! One launch of the block programs takes at most 64 rows of whole blocks; fuse and context records also come for
//! 4,096 rows (a prefill's tapped rows). The `_live` twins are not bound: the draft pass runs as single launches.
use crate::{programs::{Program, ProgramSpec, Programs, Scalar}, CuteafdDeviceBuffer as Buffer};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::MlaKvLayout;
use std::ffi::c_void;

pub const HIDDEN: usize = 4096;
pub const TAPS: [u64; 3] = [55, 63, 71];
pub const HEADS: usize = 64;
pub const Q_RANK: usize = 1536;
pub const KV_RANK: usize = 512;
pub const NOPE: usize = 128;
pub const ROPE: usize = 64;
pub const VALUE: usize = 128;
/// A ring record's latent and rotary part, as the producer and the attention read it.
pub const LATENT: usize = KV_RANK + ROPE;
pub const EXPERTS: usize = 128;
pub const TOP_K: usize = 4;
pub const INTERMEDIATE: usize = 1280;
pub const VOCAB: usize = 157_184;
pub const MARKOV_RANK: usize = 256;
pub const BLOCK: usize = 5;
pub const WINDOW: usize = 2048;
pub const PAGE: usize = 64;
/// Rows of one launch of the block programs (`_m64`).
pub const ROWS: usize = 64;
/// Rows of one launch of the prefill forms of fuse and context records (`_m4096`).
pub const PREFILL_ROWS: usize = 4096;
/// Requests of one Markov or confidence launch (`_s64`).
pub const SEQUENCES: usize = 64;
/// Parts the attention splits its keys into. Constant: a lower count silently drops the newest rows.
pub const SPLITS: usize = 16;

const FUSE: &[&str] = &["taps", "w_target_proj", "target_norm_w", "context", "scratch"];
const CONTEXT_KV: &[&str] = &["context", "w_kv_a", "kv_a_norm", "kv_slots", "positions", "inv_freq", "kv_cache", "scratch"];
const PRODUCER: &[&str] = &["x", "kv_slots", "positions", "inv_freq", "w_qkv_a", "q_a_norm", "kv_a_norm", "w_q_b",
    "w_uk", "w_g", "kv_cache", "query", "q_resid", "g_logits", "scratch"];
const ATTENTION: &[&str] = &["query", "kv_cache", "page_table", "cache_seqlens", "cu_seqlens_q", "attn", "lse", "scratch"];
const OUTPUT: &[&str] = &["attn", "g_logits", "w_uv", "w_o", "out", "scratch"];
const ADD_NORM: &[&str] = &["residual", "delta0", "delta1", "weight", "out"];
const ROUTER: &[&str] = &["x", "w_gate", "expert_bias", "topk_ids", "topk_weights", "scratch"];
/// `fp8_moe`'s operands: gate, up and down stacks (`w1`, `w3`, `w2`); BF16 experts have no scales (`s1`, `s3`, `s2`).
const MOE: &[&str] = &["x", "ids", "weights", "w1", "s1", "w3", "s3", "w2", "s2", "out", "scratch"];
const SHARED_FFN: &[&str] = &["x", "w_gate_up", "w_down", "out", "scratch"];
const MARKOV: &[&str] = &["base_logits", "w1", "w2", "anchors", "drafts", "scratch"];
const CONFIDENCE: &[&str] = &["hidden", "w1", "weight", "bias", "anchors", "drafts", "confidence", "confidence_raw"];

fn align(bytes: usize) -> usize { bytes.div_ceil(1024) * 1024 }

/// The scratch each program needs for `rows` rows (`ling33_dspark_*_scratch_bytes`).
pub fn fuse_scratch(rows: usize) -> usize { align(rows * HIDDEN * 2) }
pub fn context_kv_scratch(rows: usize) -> usize { align(rows * LATENT * 2) }
pub fn producer_scratch(rows: usize) -> usize { align(rows * (Q_RANK + LATENT) * 2) + align(rows * HEADS * (NOPE + ROPE) * 2) }
pub fn attention_scratch(rows: usize) -> usize { align(rows * HEADS * SPLITS * KV_RANK * 2) + align(rows * HEADS * SPLITS * 4) }
pub fn output_scratch(rows: usize) -> usize { align(rows * HEADS * VALUE * 2) }
pub fn router_scratch(rows: usize) -> usize { align(rows * EXPERTS * 4) }
/// `fp8_moe_scratch_bytes` of the decode route: the grouping table, a row and a place for each route, and for each
/// route its input row (later its down row), its gate|up row and its activation.
pub fn moe_scratch(rows: usize) -> usize {
    let routes = rows * TOP_K;
    align((4 + 3 * EXPERTS + 1) * 4) + 2 * align(routes * 4) + align(routes * HIDDEN * 2)
        + align(routes * 2 * INTERMEDIATE * 2) + align(routes * INTERMEDIATE * 2)
}
pub fn shared_ffn_scratch(rows: usize) -> usize { align(rows * 2 * INTERMEDIATE * 2) + align(rows * INTERMEDIATE * 2) }
pub fn markov_scratch(sequences: usize) -> usize { 2 * align(sequences * (VOCAB / 512) * 4) }

/// The ring formats the drafter's programs are exported for.
fn record(cache_format: MlaKvLayout) -> Result<(&'static str, &'static str, usize)> {
    match cache_format {
        MlaKvLayout::Bf16 | MlaKvLayout::Fp8 | MlaKvLayout::I8 =>
            Ok((cache_format.program_tag(), cache_format.kernel_kv_cache(true), cache_format.record_bytes())),
        other => bail!("Ling-3.3's drafter has no programs for {other:?} ring records"),
    }
}

/// The names of the programs for one ring format, in the order of [`Ling33Draft`]'s fields.
pub fn names(cache_format: MlaKvLayout) -> Result<[String; 13]> {
    let (tag, _, _) = record(cache_format)?;
    Ok([format!("ling33_dspark_target_fuse_m{ROWS}"), format!("ling33_dspark_target_fuse_m{PREFILL_ROWS}"),
        format!("ling33_dspark_context_kv_{tag}_m{ROWS}"), format!("ling33_dspark_context_kv_{tag}_m{PREFILL_ROWS}"),
        format!("ling33_dspark_attn_producer_h{HEADS}_{tag}_m{ROWS}"), format!("ling33_dspark_attn_h{HEADS}_{tag}_m{ROWS}"),
        format!("ling33_dspark_attn_output_h{HEADS}_m{ROWS}"), "ling33_dspark_add_rmsnorm".into(),
        format!("ling33_dspark_router_m{ROWS}"), format!("ling33_dspark_moe_grouped_m{ROWS}"),
        format!("ling33_dspark_shared_ffn_m{ROWS}"), format!("ling33_dspark_markov_greedy_s{SEQUENCES}"),
        format!("ling33_dspark_confidence_s{SEQUENCES}")])
}

fn same_f64(value: &serde_json::Value, expected: f64) -> bool {
    value.as_f64().is_some_and(|found| (found - expected).abs() <= expected.abs() * 1e-6)
}

/// What a launch of one program's entry takes: pointers in order, scalar kinds, capacity and scratch at capacity.
fn check_launch(spec: &ProgramSpec, pointers: &[&str], scalars: &[u8], capacity: usize, scratch: Option<usize>) -> Result<()> {
    let name = &spec.name;
    ensure!(spec.pointers.iter().map(String::as_str).eq(pointers.iter().copied()),
        "{name}: pointers {:?}, the drafter passes {pointers:?}", spec.pointers);
    ensure!(spec.scalar_kinds == scalars, "{name}: scalars {:?}, the drafter passes {:?}",
        String::from_utf8_lossy(&spec.scalar_kinds), String::from_utf8_lossy(scalars));
    ensure!(spec.capacity_rows as usize == capacity, "{name}: capacity {}, not {capacity}", spec.capacity_rows);
    match scratch {
        Some(bytes) => ensure!(spec.scratch.len() == 1 && spec.scratch.get("scratch").copied() == Some(bytes as u64),
            "{name}: scratch {:?} at capacity, not {bytes}", spec.scratch),
        None => ensure!(spec.scratch.is_empty(), "{name}: scratch {:?} where the program takes none", spec.scratch),
    }
    Ok(())
}

/// The geometry an entry was compiled for, key by key.
fn check_geometry(spec: &ProgramSpec, numbers: &[(&str, f64)], texts: &[(&str, &str)], flags: &[(&str, bool)]) -> Result<()> {
    let (name, g) = (&spec.name, &spec.geometry);
    ensure!(g.get("live_rows").is_none_or(|live| live == false), "{name}: a live-rows twin under an exact name");
    for (key, expected) in numbers {
        ensure!(same_f64(&g[*key], *expected), "{name}: {key} is {}, not {expected}", g[*key]);
    }
    for (key, expected) in texts {
        ensure!(g[*key].as_str() == Some(*expected), "{name}: {key} is {}, not {expected}", g[*key]);
    }
    for (key, expected) in flags { ensure!(g[*key] == *expected, "{name}: {key} is {}, not {expected}", g[*key]); }
    Ok(())
}

/// An entry of the drafter's own programs: [`check_launch`], then the geometry it was compiled for.
#[allow(clippy::too_many_arguments)]
fn check_spec(spec: &ProgramSpec, pointers: &[&str], scalars: &[u8], capacity: usize, scratch: Option<usize>,
    numbers: &[(&str, f64)], texts: &[(&str, &str)], flags: &[&str]) -> Result<()> {
    check_launch(spec, pointers, scalars, capacity, scratch)?;
    let g = &spec.geometry;
    ensure!(g["family"] == "ling33" && g["component"] == "dspark", "{}: not a program of Ling-3.3's drafter", spec.name);
    check_geometry(spec, numbers, texts, &flags.iter().map(|key| (*key, true)).collect::<Vec<_>>())
}

/// The routed experts' entry, in `fp8_moe`'s words: the decode route over BF16 rows and BF16 experts, whole on one
/// card, with the activation that rounds where the checkpoint's reference does and no clamp.
fn check_grouped_experts(spec: &ProgramSpec) -> Result<()> {
    check_launch(spec, MOE, b"i", ROWS, Some(moe_scratch(ROWS)))?;
    check_geometry(spec, &[("hidden", HIDDEN as f64), ("experts", EXPERTS as f64), ("top_k", TOP_K as f64),
        ("intermediate", INTERMEDIATE as f64), ("slice", INTERMEDIATE as f64), ("tp", 1.0), ("swiglu_limit", 0.0),
        ("max_rows", ROWS as f64)],
        &[("route", "decode"), ("requested_route", "decode"), ("weights", "bf16"), ("activations", "a16"),
            ("activation", "silu_bf16_product"), ("projection", "bf16")],
        // `prefill` is not checked: it picks the form of the stream and prefill routes, which a decode program has not.
        &[("wire", false), ("row_addresses", false), ("mxfp4_down_a8", false)])?;
    ensure!(spec.geometry.get("core_only").is_none(), "{}: a program without the routes' sum", spec.name);
    Ok(())
}

/// One entry of a `PROGRAMS.json` as the program table holds it once a library is open. Metadata that is not what the
/// exporter writes is refused, not read as a default.
fn spec_of(entry: &serde_json::Value) -> Result<ProgramSpec> {
    let name = entry["name"].as_str().context("a program without a name")?;
    let list = |key: &str| entry[key].as_array().with_context(|| format!("{name}: no {key}"));
    let scratch = match entry.get("scratch_bytes_at_capacity") {
        None => std::collections::HashMap::new(),
        Some(scratch) => scratch.as_object().with_context(|| format!("{name}: scratch_bytes_at_capacity is no object"))?.iter()
            .map(|(pointer, bytes)| Ok((pointer.clone(), bytes.as_u64().with_context(|| format!("{name}: scratch {pointer} of {bytes} bytes"))?)))
            .collect::<Result<_>>()?,
    };
    Ok(ProgramSpec { name: name.to_owned(),
        pointers: list("pointers")?.iter().map(|pointer| pointer["name"].as_str().map(str::to_owned)
            .with_context(|| format!("{name}: a pointer without a name"))).collect::<Result<_>>()?,
        scalar_kinds: list("scalars")?.iter().map(|s| match s["type"].as_str() {
            Some("int32") => Ok(b'i'), Some("int64") => Ok(b'l'), Some("float32") => Ok(b'f'),
            other => bail!("{name}: scalar of type {other:?}") }).collect::<Result<_>>()?,
        scratch,
        capacity_rows: entry["capacity_rows"].as_u64().and_then(|rows| rows.try_into().ok())
            .with_context(|| format!("{name}: capacity_rows is {}", entry["capacity_rows"]))?,
        geometry: entry["geometry"].clone() })
}

/// [`validate_manifest`] for the thirteen programs that `cache_format` rings select from `list`, a `PROGRAMS.json`:
/// for a plan, where no library is open. A missing entry is named, so that it ends the plan and not the load; so is
/// one that the list has twice, which a library refuses when the list is attached.
pub fn validate_list(list: &serde_json::Value, cache_format: MlaKvLayout) -> Result<usize> {
    let entries = list["programs"].as_array().context("the program list has no programs")?;
    let specs = names(cache_format)?.iter().map(|name| {
        let mut found = entries.iter().filter(|entry| entry["name"] == name.as_str());
        let entry = found.next().with_context(|| format!("the program list has no {name}"))?;
        ensure!(found.next().is_none(), "the program list has {name} more than once");
        spec_of(entry)
    }).collect::<Result<Vec<_>>>()?;
    let specs: Vec<&ProgramSpec> = specs.iter().collect();
    validate_manifest(specs.try_into().map_err(|_| anyhow::anyhow!("thirteen programs"))?, cache_format)
}

/// Checks the thirteen entries of [`names`], in that order, and returns the context the attention was compiled for.
pub fn validate_manifest(specs: [&ProgramSpec; 13], cache_format: MlaKvLayout) -> Result<usize> {
    let (tag, kernel, record_bytes) = record(cache_format)?;
    for (spec, name) in specs.iter().zip(names(cache_format)?) {
        ensure!(spec.name == name, "{}: not the export {name}", spec.name);
    }
    let h = ("hidden", HIDDEN as f64);
    let eps = ("norm_eps", 1e-6);
    let kv = [("kv_cache", kernel), ("kv_cache_tag", tag)];
    let rotary = [kv[0], kv[1], ("mrope_layout", "video_rope"), ("rope_pairing", "interleaved"), ("rope_phase_round", "bf16")];
    let sections = |spec: &ProgramSpec| -> Result<()> {
        ensure!(spec.geometry["mrope_section"] == serde_json::json!([8, 12, 12]),
            "{}: rotary sections {}, not [8, 12, 12]", spec.name, spec.geometry["mrope_section"]);
        Ok(())
    };
    for (spec, rows) in [(specs[0], ROWS), (specs[1], PREFILL_ROWS)] {
        check_spec(spec, FUSE, b"i", rows, Some(fuse_scratch(rows)), &[h, eps, ("max_rows", rows as f64),
            ("target_concat_dim", (TAPS.len() * HIDDEN) as f64)], &[], &[])?;
        ensure!(spec.geometry["target_layers"] == serde_json::json!(TAPS), "{}: taps {}, not {TAPS:?}",
            spec.name, spec.geometry["target_layers"]);
    }
    for (spec, rows) in [(specs[2], ROWS), (specs[3], PREFILL_ROWS)] {
        check_spec(spec, CONTEXT_KV, b"if", rows, Some(context_kv_scratch(rows)), &[h, ("kv_lora_rank", KV_RANK as f64),
            ("qk_rope_dim", ROPE as f64), ("record_bytes", record_bytes as f64), ("max_rows", rows as f64)], &rotary, &[])?;
        sections(spec)?;
    }
    check_spec(specs[4], PRODUCER, b"if", ROWS, Some(producer_scratch(ROWS)), &[("heads", HEADS as f64),
        ("q_lora_rank", Q_RANK as f64), ("kv_lora_rank", KV_RANK as f64), ("qk_nope_dim", NOPE as f64),
        ("qk_rope_dim", ROPE as f64), ("record_bytes", record_bytes as f64), ("max_rows", ROWS as f64)],
        &[rotary[0], rotary[1], rotary[2], rotary[3], rotary[4], ("output_gate", "head_wise")], &[])?;
    sections(specs[4])?;
    let partial = align(ROWS * HEADS * SPLITS * KV_RANK * 2);
    let lse = align(ROWS * HEADS * SPLITS * 4);
    check_spec(specs[5], ATTENTION, b"iilif", ROWS, Some(attention_scratch(ROWS)), &[("heads", HEADS as f64),
        ("record_bytes", record_bytes as f64), ("page_rows", PAGE as f64), ("page_stride_bytes", (PAGE * record_bytes) as f64),
        ("window_size", WINDOW as f64), ("softmax_scale", ((NOPE + ROPE) as f64).sqrt().recip()), ("max_rows", ROWS as f64),
        ("num_splits", SPLITS as f64), ("partial_output_bytes", partial as f64), ("partial_lse_bytes", lse as f64),
        ("scratch_bytes", (partial + lse) as f64)], &kv, &["noncausal_block", "block_window"])?;
    // The ring of a request: the window, a block, and the rest of the last page.
    let ring = (WINDOW + BLOCK).div_ceil(PAGE) * PAGE;
    let context = specs[5].geometry["max_context"].as_u64().filter(|&n| n >= ring as u64 && n <= 1_048_576)
        .ok_or_else(|| anyhow::anyhow!("{}: max_context {} does not hold a ring of {ring} rows", specs[5].name,
            specs[5].geometry["max_context"]))? as usize;
    check_spec(specs[6], OUTPUT, b"i", ROWS, Some(output_scratch(ROWS)), &[("heads", HEADS as f64), h,
        ("max_rows", ROWS as f64)], &[("output_gate", "head_wise")], &[])?;
    // One export for every row count of a launch; its capacity is the largest decode launch.
    check_spec(specs[7], ADD_NORM, b"ii", specs[7].capacity_rows as usize, None, &[h, eps], &[("norm_round", "f32")], &[])?;
    ensure!(specs[7].capacity_rows as usize >= ROWS, "{}: capacity {} below {ROWS}", specs[7].name, specs[7].capacity_rows);
    check_spec(specs[8], ROUTER, b"i", ROWS, Some(router_scratch(ROWS)), &[h, ("num_experts", EXPERTS as f64),
        ("top_k", TOP_K as f64), ("n_group", 8.0), ("topk_group", 4.0), ("routed_scaling", 2.5), ("max_rows", ROWS as f64)],
        &[], &[])?;
    check_grouped_experts(specs[9])?;
    check_spec(specs[10], SHARED_FFN, b"i", ROWS, Some(shared_ffn_scratch(ROWS)), &[h, ("shared_inter", INTERMEDIATE as f64),
        ("swiglu_limit", 0.0), ("max_rows", ROWS as f64)], &[], &[])?;
    check_spec(specs[11], MARKOV, b"i", SEQUENCES, Some(markov_scratch(SEQUENCES)), &[("vocab_size", VOCAB as f64),
        ("markov_rank", MARKOV_RANK as f64), ("block_size", BLOCK as f64), ("max_sequences", SEQUENCES as f64)],
        &[("markov_head_type", "vanilla")], &[])?;
    check_spec(specs[12], CONFIDENCE, b"i", SEQUENCES, None, &[h, ("markov_rank", MARKOV_RANK as f64),
        ("confidence_dim", (HIDDEN + MARKOV_RANK) as f64), ("block_size", BLOCK as f64), ("vocab_size", VOCAB as f64),
        ("max_sequences", SEQUENCES as f64)], &[], &["confidence_head_with_markov", "confidence_head_pre_norm"])?;
    Ok(context)
}

/// What a launch reads and what it writes, with the bytes of each: all live on one device, and nothing written
/// overlaps another operand.
fn check_buffers(program: &str, reads: &[(Buffer, usize)], writes: &[(Buffer, usize)]) -> Result<()> {
    let device = writes.first().or(reads.first()).map_or(-1, |(buffer, _)| buffer.device_id);
    ensure!(device >= 0, "{program}: no device");
    let range = |(buffer, bytes): &(Buffer, usize)| -> Result<(usize, usize)> {
        ensure!(!buffer.ptr.is_null() && buffer.bytes >= *bytes && buffer.device_id == device,
            "{program}: an operand of {} bytes on GPU {} where {bytes} bytes on GPU {device} are needed",
            buffer.bytes, buffer.device_id);
        let start = buffer.ptr as usize;
        Ok((start, start.checked_add(*bytes).ok_or_else(|| anyhow::anyhow!("{program}: operand address overflow"))?))
    };
    let read = reads.iter().map(range).collect::<Result<Vec<_>>>()?;
    let written = writes.iter().map(range).collect::<Result<Vec<_>>>()?;
    for (index, (start, end)) in written.iter().enumerate() {
        ensure!(written[..index].iter().chain(&read).all(|(other, other_end)| start >= other_end || other >= end),
            "{program}: an operand it writes overlaps another operand");
    }
    Ok(())
}

/// Check a launch's operands and scalars only, as before a round, or check and launch on a stream.
#[derive(Clone, Copy)]
pub enum Run { Check, Launch(*mut c_void) }

impl Run {
    /// # Safety
    /// `pointers` are the program's operands, live on the stream's device with the extents the program reads and
    /// writes for `scalars`, until the stream has run.
    unsafe fn launch(self, program: &Program<'_>, pointers: &[*mut c_void], scalars: &[Scalar]) -> Result<()> {
        match self {
            Self::Check => Ok(()),
            // SAFETY: the caller's contract.
            Self::Launch(stream) => unsafe { program.launch(pointers, scalars, stream) },
        }
    }
}

fn rows_in(program: &str, rows: usize, most: usize) -> Result<i32> {
    ensure!((1..=most).contains(&rows), "{program}: {rows} rows outside 1..={most}");
    Ok(rows as i32)
}

/// `target_proj` over the three tapped streams of a row, then `target_norm`.
#[derive(Clone, Copy)]
pub struct Fuse { pub taps: Buffer, pub weight: Buffer, pub norm: Buffer, pub context: Buffer, pub scratch: Buffer }

/// Ring records of one layer from fused rows. `slots` are ring rows (I64, -1 writes nothing), `positions` the rotary
/// position of a row on three axes (I64 `[rows, 3]`); `qkv_a` is the layer's packed q_a|kv_a matrix.
#[derive(Clone, Copy)]
pub struct ContextKv { pub context: Buffer, pub qkv_a: Buffer, pub kv_norm: Buffer, pub slots: Buffer,
    pub positions: Buffer, pub inv_freq: Buffer, pub cache: Buffer, pub scratch: Buffer }

/// Queries of the block rows, their ring records, the low-rank query rows and the head gate's logits.
#[derive(Clone, Copy)]
pub struct Producer { pub x: Buffer, pub slots: Buffer, pub positions: Buffer, pub inv_freq: Buffer, pub qkv_a: Buffer,
    pub q_norm: Buffer, pub kv_norm: Buffer, pub q_b: Buffer, pub uk: Buffer, pub gate: Buffer, pub cache: Buffer,
    pub query: Buffer, pub q_residual: Buffer, pub gate_logits: Buffer, pub scratch: Buffer }

/// Attention of the block rows over their request's ring and block. `lengths` is the visible context plus the block.
#[derive(Clone, Copy)]
pub struct Attention { pub query: Buffer, pub cache: Buffer, pub page_table: Buffer, pub lengths: Buffer,
    pub query_offsets: Buffer, pub attention: Buffer, pub lse: Buffer, pub scratch: Buffer }

/// Values, head gate and output projection.
#[derive(Clone, Copy)]
pub struct Output { pub attention: Buffer, pub gate_logits: Buffer, pub uv: Buffer, pub weight: Buffer, pub out: Buffer,
    pub scratch: Buffer }

/// `residual += delta0 (+ delta1)` for the first `deltas` of them, then its RMS norm into `out`.
#[derive(Clone, Copy)]
pub struct AddNorm { pub residual: Buffer, pub deltas: [Option<Buffer>; 2], pub weight: Buffer, pub out: Buffer }

#[derive(Clone, Copy)]
pub struct Router { pub x: Buffer, pub gate: Buffer, pub bias: Buffer, pub ids: Buffer, pub weights: Buffer, pub scratch: Buffer }

/// The routed experts of a launch's rows: `gate`, `up` and `down` are the 128 experts' matrices, expert after expert.
#[derive(Clone, Copy)]
pub struct Moe { pub x: Buffer, pub ids: Buffer, pub weights: Buffer, pub gate: Buffer, pub up: Buffer, pub down: Buffer,
    pub out: Buffer, pub scratch: Buffer }

#[derive(Clone, Copy)]
pub struct SharedFfn { pub x: Buffer, pub gate_up: Buffer, pub down: Buffer, pub out: Buffer, pub scratch: Buffer }

/// Greedy tokens of every block row: row 0 biased by the anchor, row k by draft k - 1.
#[derive(Clone, Copy)]
pub struct Markov { pub logits: Buffer, pub w1: Buffer, pub w2: Buffer, pub anchors: Buffer, pub drafts: Buffer, pub scratch: Buffer }

/// One score a draft, from the rows after the final norm.
#[derive(Clone, Copy)]
pub struct Confidence { pub hidden: Buffer, pub w1: Buffer, pub weight: Buffer, pub bias: Buffer, pub anchors: Buffer,
    pub drafts: Buffer, pub confidence: Buffer, pub raw: Buffer }

/// The drafter's programs for one ring format, resolved before admission and never on a request.
pub struct Ling33Draft<'a> {
    fuse: [Program<'a>; 2], context_kv: [Program<'a>; 2], producer: Program<'a>, attention: Program<'a>,
    output: Program<'a>, add_norm: Program<'a>, router: Program<'a>, moe: Program<'a>, shared_ffn: Program<'a>,
    markov: Program<'a>, confidence: Program<'a>,
    cache_format: MlaKvLayout,
    max_context: usize,
    /// Rows of the largest launch `add_norm` takes.
    add_norm_rows: usize,
}

impl<'a> Ling33Draft<'a> {
    /// The manifest's entries against what this file launches, without loading a kernel.
    pub fn validate(programs: &Programs<'_>, cache_format: MlaKvLayout) -> Result<usize> {
        let names = names(cache_format)?;
        let specs = names.iter().map(|name| programs.spec(name)).collect::<Result<Vec<_>>>()?;
        validate_manifest(specs.try_into().map_err(|_| anyhow::anyhow!("thirteen programs"))?, cache_format)
    }

    pub fn load(programs: &'a Programs<'a>, cache_format: MlaKvLayout) -> Result<Self> {
        let max_context = Self::validate(programs, cache_format)?;
        let n = names(cache_format)?;
        Ok(Self { fuse: [programs.program(&n[0], FUSE)?, programs.program(&n[1], FUSE)?],
            context_kv: [programs.program(&n[2], CONTEXT_KV)?, programs.program(&n[3], CONTEXT_KV)?],
            producer: programs.program(&n[4], PRODUCER)?, attention: programs.program(&n[5], ATTENTION)?,
            output: programs.program(&n[6], OUTPUT)?, add_norm: programs.program(&n[7], ADD_NORM)?,
            router: programs.program(&n[8], ROUTER)?, moe: programs.program(&n[9], MOE)?,
            shared_ffn: programs.program(&n[10], SHARED_FFN)?, markov: programs.program(&n[11], MARKOV)?,
            confidence: programs.program(&n[12], CONFIDENCE)?,
            add_norm_rows: programs.spec(&n[7])?.capacity_rows as usize, cache_format, max_context })
    }

    pub fn cache_format(&self) -> MlaKvLayout { self.cache_format }
    /// Keys one request's attention can address.
    pub fn max_context(&self) -> usize { self.max_context }

    fn cache_pages(&self, program: &str, cache: Buffer) -> Result<usize> {
        let page = PAGE * self.cache_format.record_bytes();
        ensure!(cache.bytes >= page && cache.bytes % page == 0, "{program}: a ring of {} bytes is not whole pages of {page}",
            cache.bytes);
        Ok(cache.bytes / page)
    }

    pub fn fuse(&self, b: Fuse, rows: usize, run: Run) -> Result<()> {
        let count = rows_in("target_fuse", rows, PREFILL_ROWS)?;
        check_buffers("target_fuse", &[(b.taps, rows * TAPS.len() * HIDDEN * 2), (b.weight, TAPS.len() * HIDDEN * HIDDEN * 2),
            (b.norm, HIDDEN * 2)], &[(b.context, rows * HIDDEN * 2), (b.scratch, fuse_scratch(rows))])?;
        // SAFETY: extents, device and overlaps are checked; the owner keeps the buffers until the stream has run.
        unsafe { run.launch(&self.fuse[usize::from(rows > ROWS)], &[b.taps.ptr, b.weight.ptr, b.norm.ptr, b.context.ptr,
            b.scratch.ptr], &[Scalar::I32(count)]) }
    }

    pub fn context_kv(&self, b: ContextKv, rows: usize, rotary_scale: f32, run: Run) -> Result<()> {
        let count = rows_in("context_kv", rows, PREFILL_ROWS)?;
        ensure!(rotary_scale.is_finite() && rotary_scale > 0.0, "context_kv: rotary scale {rotary_scale}");
        self.cache_pages("context_kv", b.cache)?;
        check_buffers("context_kv", &[(b.context, rows * HIDDEN * 2), (b.qkv_a, (Q_RANK + LATENT) * HIDDEN * 2),
            (b.kv_norm, KV_RANK * 2), (b.slots, rows * 8), (b.positions, rows * 3 * 8), (b.inv_freq, ROPE / 2 * 4)],
            &[(b.cache, b.cache.bytes), (b.scratch, context_kv_scratch(rows))])?;
        // SAFETY: the kv_a rows are the last `LATENT` rows of the checked q_a|kv_a matrix.
        let kv_a = unsafe { b.qkv_a.ptr.cast::<u8>().add(Q_RANK * HIDDEN * 2) }.cast();
        // SAFETY: extents, device and overlaps are checked; the owner staged ring rows inside the ring.
        unsafe { run.launch(&self.context_kv[usize::from(rows > ROWS)], &[b.context.ptr, kv_a, b.kv_norm.ptr, b.slots.ptr,
            b.positions.ptr, b.inv_freq.ptr, b.cache.ptr, b.scratch.ptr], &[Scalar::I32(count), Scalar::F32(rotary_scale)]) }
    }

    pub fn producer(&self, b: Producer, rows: usize, rotary_scale: f32, run: Run) -> Result<()> {
        let count = rows_in("attn_producer", rows, ROWS)?;
        ensure!(rotary_scale.is_finite() && rotary_scale > 0.0, "attn_producer: rotary scale {rotary_scale}");
        self.cache_pages("attn_producer", b.cache)?;
        check_buffers("attn_producer", &[(b.x, rows * HIDDEN * 2), (b.slots, rows * 8), (b.positions, rows * 3 * 8),
            (b.inv_freq, ROPE / 2 * 4), (b.qkv_a, (Q_RANK + LATENT) * HIDDEN * 2), (b.q_norm, Q_RANK * 2),
            (b.kv_norm, KV_RANK * 2), (b.q_b, HEADS * (NOPE + ROPE) * Q_RANK * 2), (b.uk, HEADS * KV_RANK * NOPE * 2),
            (b.gate, HEADS * HIDDEN * 2)],
            &[(b.cache, b.cache.bytes), (b.query, rows * HEADS * LATENT * 2), (b.q_residual, rows * Q_RANK * 2),
                (b.gate_logits, rows * HEADS * 2), (b.scratch, producer_scratch(rows))])?;
        // SAFETY: extents, device and overlaps are checked; the owner staged ring rows inside the ring.
        unsafe { run.launch(&self.producer, &[b.x.ptr, b.slots.ptr, b.positions.ptr, b.inv_freq.ptr, b.qkv_a.ptr, b.q_norm.ptr,
            b.kv_norm.ptr, b.q_b.ptr, b.uk.ptr, b.gate.ptr, b.cache.ptr, b.query.ptr, b.q_residual.ptr, b.gate_logits.ptr,
            b.scratch.ptr], &[Scalar::I32(count), Scalar::F32(rotary_scale)]) }
    }

    /// `rows` block rows of `requests` requests, whole blocks; a page table of `page_table_width` entries a request.
    pub fn attention(&self, b: Attention, rows: usize, requests: usize, page_table_width: usize, attention_scale: f32,
        run: Run) -> Result<()> {
        let count = rows_in("attn", rows, ROWS)?;
        ensure!(requests > 0 && rows % BLOCK == 0 && requests == rows / BLOCK, "attn: {rows} rows are not whole blocks of {requests} requests");
        ensure!(page_table_width > 0 && page_table_width <= self.max_context.div_ceil(PAGE) + 1,
            "attn: a page table of {page_table_width} entries for a context of {}", self.max_context);
        ensure!(attention_scale.is_finite() && attention_scale > 0.0, "attn: attention scale {attention_scale}");
        self.cache_pages("attn", b.cache)?;
        check_buffers("attn", &[(b.query, rows * HEADS * LATENT * 2), (b.cache, b.cache.bytes),
            (b.page_table, requests * page_table_width * 4), (b.lengths, requests * 4), (b.query_offsets, (requests + 1) * 4)],
            &[(b.attention, rows * HEADS * KV_RANK * 2), (b.lse, rows * HEADS * 4), (b.scratch, attention_scratch(ROWS))])?;
        // SAFETY: extents, device and overlaps are checked; the owner staged tables and lengths inside the ring.
        unsafe { run.launch(&self.attention, &[b.query.ptr, b.cache.ptr, b.page_table.ptr, b.lengths.ptr, b.query_offsets.ptr,
            b.attention.ptr, b.lse.ptr, b.scratch.ptr], &[Scalar::I32(count), Scalar::I32(requests as i32),
            Scalar::I64(page_table_width as i64), Scalar::I32(SPLITS as i32), Scalar::F32(attention_scale)]) }
    }

    pub fn output(&self, b: Output, rows: usize, run: Run) -> Result<()> {
        let count = rows_in("attn_output", rows, ROWS)?;
        check_buffers("attn_output", &[(b.attention, rows * HEADS * KV_RANK * 2), (b.gate_logits, rows * HEADS * 2),
            (b.uv, HEADS * VALUE * KV_RANK * 2), (b.weight, HIDDEN * HEADS * VALUE * 2)],
            &[(b.out, rows * HIDDEN * 2), (b.scratch, output_scratch(rows))])?;
        // SAFETY: extents, device and overlaps are checked; the owner keeps the buffers until the stream has run.
        unsafe { run.launch(&self.output, &[b.attention.ptr, b.gate_logits.ptr, b.uv.ptr, b.weight.ptr, b.out.ptr, b.scratch.ptr],
            &[Scalar::I32(count)]) }
    }

    pub fn add_norm(&self, b: AddNorm, rows: usize, run: Run) -> Result<()> {
        let count = rows_in("add_rmsnorm", rows, self.add_norm_rows)?;
        let bytes = rows * HIDDEN * 2;
        ensure!(b.deltas[0].is_some() || b.deltas[1].is_none(), "add_rmsnorm: a second delta without a first");
        let deltas = b.deltas.iter().flatten().map(|delta| (*delta, bytes)).collect::<Vec<_>>();
        let mut reads = deltas.clone();
        reads.push((b.weight, HIDDEN * 2));
        check_buffers("add_rmsnorm", &reads, &[(b.residual, bytes), (b.out, bytes)])?;
        // A delta the program does not add is never read; it gets the residual's address.
        let pointer = |index: usize| b.deltas[index].map_or(b.residual.ptr, |delta| delta.ptr);
        // SAFETY: extents, device and overlaps are checked; the owner keeps the buffers until the stream has run.
        unsafe { run.launch(&self.add_norm, &[b.residual.ptr, pointer(0), pointer(1), b.weight.ptr, b.out.ptr],
            &[Scalar::I32(count), Scalar::I32(deltas.len() as i32)]) }
    }

    pub fn router(&self, b: Router, rows: usize, run: Run) -> Result<()> {
        let count = rows_in("router", rows, ROWS)?;
        check_buffers("router", &[(b.x, rows * HIDDEN * 2), (b.gate, EXPERTS * HIDDEN * 2), (b.bias, EXPERTS * 4)],
            &[(b.ids, rows * TOP_K * 4), (b.weights, rows * TOP_K * 4), (b.scratch, router_scratch(rows))])?;
        // SAFETY: extents, device and overlaps are checked; the owner keeps the buffers until the stream has run.
        unsafe { run.launch(&self.router, &[b.x.ptr, b.gate.ptr, b.bias.ptr, b.ids.ptr, b.weights.ptr, b.scratch.ptr],
            &[Scalar::I32(count)]) }
    }

    pub fn moe(&self, b: Moe, rows: usize, run: Run) -> Result<()> {
        let count = rows_in("moe", rows, ROWS)?;
        let stack = EXPERTS * INTERMEDIATE * HIDDEN * 2;
        check_buffers("moe", &[(b.x, rows * HIDDEN * 2), (b.ids, rows * TOP_K * 4), (b.weights, rows * TOP_K * 4),
            (b.gate, stack), (b.up, stack), (b.down, stack)], &[(b.out, rows * HIDDEN * 2), (b.scratch, moe_scratch(rows))])?;
        // BF16 experts have no scales: the program takes the three pointers and reads none of them.
        let none = std::ptr::null_mut();
        // SAFETY: extents, device and overlaps are checked; the owner keeps the buffers until the stream has run.
        unsafe { run.launch(&self.moe, &[b.x.ptr, b.ids.ptr, b.weights.ptr, b.gate.ptr, none, b.up.ptr, none, b.down.ptr, none,
            b.out.ptr, b.scratch.ptr], &[Scalar::I32(count)]) }
    }

    pub fn shared_ffn(&self, b: SharedFfn, rows: usize, run: Run) -> Result<()> {
        let count = rows_in("shared_ffn", rows, ROWS)?;
        check_buffers("shared_ffn", &[(b.x, rows * HIDDEN * 2), (b.gate_up, 2 * INTERMEDIATE * HIDDEN * 2),
            (b.down, HIDDEN * INTERMEDIATE * 2)], &[(b.out, rows * HIDDEN * 2), (b.scratch, shared_ffn_scratch(rows))])?;
        // SAFETY: extents, device and overlaps are checked; the owner keeps the buffers until the stream has run.
        unsafe { run.launch(&self.shared_ffn, &[b.x.ptr, b.gate_up.ptr, b.down.ptr, b.out.ptr, b.scratch.ptr],
            &[Scalar::I32(count)]) }
    }

    pub fn markov(&self, b: Markov, sequences: usize, run: Run) -> Result<()> {
        let count = rows_in("markov_greedy", sequences, SEQUENCES)?;
        check_buffers("markov_greedy", &[(b.logits, sequences * BLOCK * VOCAB * 4), (b.w1, VOCAB * MARKOV_RANK * 2),
            (b.w2, VOCAB * MARKOV_RANK * 2), (b.anchors, sequences * 4)],
            &[(b.drafts, sequences * BLOCK * 4), (b.scratch, markov_scratch(sequences))])?;
        // SAFETY: extents, device and overlaps are checked; the owner keeps the buffers until the stream has run.
        unsafe { run.launch(&self.markov, &[b.logits.ptr, b.w1.ptr, b.w2.ptr, b.anchors.ptr, b.drafts.ptr, b.scratch.ptr],
            &[Scalar::I32(count)]) }
    }

    pub fn confidence(&self, b: Confidence, sequences: usize, run: Run) -> Result<()> {
        let count = rows_in("confidence", sequences, SEQUENCES)?;
        check_buffers("confidence", &[(b.hidden, sequences * BLOCK * HIDDEN * 2), (b.w1, VOCAB * MARKOV_RANK * 2),
            (b.weight, (HIDDEN + MARKOV_RANK) * 2), (b.bias, 2), (b.anchors, sequences * 4), (b.drafts, sequences * BLOCK * 4)],
            &[(b.confidence, sequences * BLOCK * 4), (b.raw, sequences * BLOCK * 4)])?;
        // SAFETY: extents, device and overlaps are checked; the owner keeps the buffers until the stream has run.
        unsafe { run.launch(&self.confidence, &[b.hidden.ptr, b.w1.ptr, b.weight.ptr, b.bias.ptr, b.anchors.ptr, b.drafts.ptr,
            b.confidence.ptr, b.raw.ptr], &[Scalar::I32(count)]) }
    }
}

/// The manifest entries of the thirteen programs as the exporter writes them, for the CPU stand-in of the library.
#[cfg(any(test, feature = "test-support"))]
pub fn manifest_entries(cache_format: MlaKvLayout, max_context: usize) -> Result<Vec<serde_json::Value>> {
    use serde_json::json;
    let (tag, kernel, record_bytes) = record(cache_format)?;
    let names = names(cache_format)?;
    let entry = |name: &str, pointers: &[&str], scalars: &[(&str, &str)], capacity: usize, scratch: Option<usize>,
        mut geometry: serde_json::Value| {
        geometry["family"] = "ling33".into();
        geometry["component"] = "dspark".into();
        json!({"name": name, "capacity_rows": capacity,
            "pointers": pointers.iter().map(|name| json!({"name": name})).collect::<Vec<_>>(),
            "scalars": scalars.iter().map(|(name, kind)| json!({"name": name, "type": kind})).collect::<Vec<_>>(),
            "scratch_bytes_at_capacity": scratch.map_or(json!({}), |bytes| json!({"scratch": bytes})),
            "geometry": geometry})
    };
    let rows = [("rows", "int32")];
    let scaled = [("rows", "int32"), ("rope_mscale", "float32")];
    let sequences = [("sequences", "int32")];
    let rotary = |mut geometry: serde_json::Value| {
        for (key, value) in [("kv_cache", json!(kernel)), ("kv_cache_tag", json!(tag)), ("record_bytes", json!(record_bytes)),
            ("mrope_layout", json!("video_rope")), ("mrope_section", json!([8, 12, 12])),
            ("rope_pairing", json!("interleaved")), ("rope_phase_round", json!("bf16"))] { geometry[key] = value; }
        geometry
    };
    let partial = align(ROWS * HEADS * SPLITS * KV_RANK * 2);
    let lse = align(ROWS * HEADS * SPLITS * 4);
    let mut entries = Vec::new();
    for (name, capacity) in [(&names[0], ROWS), (&names[1], PREFILL_ROWS)] {
        entries.push(entry(name, FUSE, &rows, capacity, Some(fuse_scratch(capacity)), json!({"hidden": HIDDEN,
            "target_layers": TAPS, "target_concat_dim": TAPS.len() * HIDDEN, "norm_eps": 1e-6, "max_rows": capacity})));
    }
    for (name, capacity) in [(&names[2], ROWS), (&names[3], PREFILL_ROWS)] {
        entries.push(entry(name, CONTEXT_KV, &scaled, capacity, Some(context_kv_scratch(capacity)), rotary(json!({
            "hidden": HIDDEN, "kv_lora_rank": KV_RANK, "qk_rope_dim": ROPE, "max_rows": capacity}))));
    }
    entries.push(entry(&names[4], PRODUCER, &scaled, ROWS, Some(producer_scratch(ROWS)), rotary(json!({"heads": HEADS,
        "q_lora_rank": Q_RANK, "kv_lora_rank": KV_RANK, "qk_nope_dim": NOPE, "qk_rope_dim": ROPE,
        "output_gate": "head_wise", "max_rows": ROWS}))));
    entries.push(entry(&names[5], ATTENTION, &[("rows", "int32"), ("batch", "int32"), ("page_table_width", "int64"),
        ("active_splits", "int32"), ("attention_scale", "float32")], ROWS, Some(attention_scratch(ROWS)), json!({
        "heads": HEADS, "kv_cache": kernel, "kv_cache_tag": tag, "record_bytes": record_bytes, "page_rows": PAGE,
        "page_stride_bytes": PAGE * record_bytes, "window_size": WINDOW, "noncausal_block": true, "block_window": true,
        "softmax_scale": ((NOPE + ROPE) as f64).sqrt().recip(), "max_rows": ROWS, "max_context": max_context,
        "num_splits": SPLITS, "chunks_per_split": max_context.div_ceil(PAGE).div_ceil(SPLITS),
        "partial_output_bytes": partial, "partial_lse_bytes": lse, "scratch_bytes": partial + lse})));
    entries.push(entry(&names[6], OUTPUT, &rows, ROWS, Some(output_scratch(ROWS)), json!({"heads": HEADS, "hidden": HIDDEN,
        "output_gate": "head_wise", "max_rows": ROWS})));
    entries.push(entry(&names[7], ADD_NORM, &[("rows", "int32"), ("deltas", "int32")], 128, None, json!({"hidden": HIDDEN,
        "norm_eps": 1e-6, "norm_round": "f32"})));
    entries.push(entry(&names[8], ROUTER, &rows, ROWS, Some(router_scratch(ROWS)), json!({"hidden": HIDDEN,
        "num_experts": EXPERTS, "top_k": TOP_K, "n_group": 8, "topk_group": 4, "routed_scaling": 2.5, "max_rows": ROWS})));
    // `fp8_moe`'s entry: no family or component, and its own keys.
    let mut grouped = entry(&names[9], MOE, &rows, ROWS, Some(moe_scratch(ROWS)), json!({}));
    grouped["geometry"] = json!({"requested_route": "decode", "route": "decode", "hidden": HIDDEN, "experts": EXPERTS,
        "top_k": TOP_K, "intermediate": INTERMEDIATE, "tp": 1, "slice": INTERMEDIATE, "swiglu_limit": 0.0, "max_rows": ROWS,
        "wire": false, "weights": "bf16", "activations": "a16", "activation": "silu_bf16_product", "projection": "bf16",
        "prefill": "auto", "mxfp4_down_a8": false, "row_addresses": false});
    entries.push(grouped);
    entries.push(entry(&names[10], SHARED_FFN, &rows, ROWS, Some(shared_ffn_scratch(ROWS)), json!({"hidden": HIDDEN,
        "shared_inter": INTERMEDIATE, "swiglu_limit": 0.0, "max_rows": ROWS})));
    entries.push(entry(&names[11], MARKOV, &sequences, SEQUENCES, Some(markov_scratch(SEQUENCES)), json!({
        "vocab_size": VOCAB, "markov_rank": MARKOV_RANK, "block_size": BLOCK, "markov_head_type": "vanilla",
        "max_sequences": SEQUENCES})));
    entries.push(entry(&names[12], CONFIDENCE, &sequences, SEQUENCES, None, json!({"hidden": HIDDEN,
        "markov_rank": MARKOV_RANK, "confidence_dim": HIDDEN + MARKOV_RANK, "block_size": BLOCK, "vocab_size": VOCAB,
        "confidence_head_with_markov": true, "confidence_head_pre_norm": true, "max_sequences": SEQUENCES})));
    Ok(entries)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn specs(cache_format: MlaKvLayout) -> Vec<ProgramSpec> {
        manifest_entries(cache_format, 4096).unwrap().iter().map(|entry| spec_of(entry).unwrap()).collect()
    }

    fn validate(specs: &[ProgramSpec], cache_format: MlaKvLayout) -> Result<usize> {
        let borrowed: Vec<&ProgramSpec> = specs.iter().collect();
        validate_manifest(borrowed.try_into().unwrap(), cache_format)
    }

    #[test]
    fn the_exports_of_each_ring_format_are_named_and_accepted() {
        for (format, tag, label, record) in [(MlaKvLayout::Fp8, "fp8", "fp8", 656), (MlaKvLayout::Bf16, "bf16", "bf16", 1152),
            (MlaKvLayout::I8, "i8", "i8:bf16", 672)] {
            let names = names(format).unwrap();
            assert_eq!(names[3], format!("ling33_dspark_context_kv_{tag}_m4096"));
            assert_eq!(names[4], format!("ling33_dspark_attn_producer_h64_{tag}_m64"));
            assert_eq!(names[5], format!("ling33_dspark_attn_h64_{tag}_m64"));
            let specs = specs(format);
            assert_eq!(specs[5].geometry["kv_cache"], label);
            assert_eq!(specs[5].geometry["page_stride_bytes"], 64 * record);
            assert_eq!(validate(&specs, format).unwrap(), 4096);
            // Another format's programs are not this one's.
            let other = if format == MlaKvLayout::Fp8 { MlaKvLayout::Bf16 } else { MlaKvLayout::Fp8 };
            assert!(validate(&specs, other).is_err());
        }
        assert_eq!(names(MlaKvLayout::Fp8).unwrap()[..2], ["ling33_dspark_target_fuse_m64", "ling33_dspark_target_fuse_m4096"]);
        assert_eq!(names(MlaKvLayout::Fp8).unwrap()[6..], ["ling33_dspark_attn_output_h64_m64", "ling33_dspark_add_rmsnorm",
            "ling33_dspark_router_m64", "ling33_dspark_moe_grouped_m64", "ling33_dspark_shared_ffn_m64",
            "ling33_dspark_markov_greedy_s64", "ling33_dspark_confidence_s64"]);
        for format in [MlaKvLayout::I8RopeI8, MlaKvLayout::I4, MlaKvLayout::I4m] { assert!(names(format).is_err()); }
    }

    /// A kit that lacks one of the selected programs ends the plan, by that program's name.
    #[test]
    fn a_list_without_one_selected_program_is_refused_by_name() {
        for format in [MlaKvLayout::Fp8, MlaKvLayout::Bf16, MlaKvLayout::I8] {
            let entries = manifest_entries(format, 4096).unwrap();
            assert_eq!(validate_list(&json!({"programs": entries}), format).unwrap(), 4096);
            for name in names(format).unwrap() {
                let rest: Vec<_> = entries.iter().filter(|entry| entry["name"] != name.as_str()).collect();
                let error = validate_list(&json!({"programs": rest}), format).unwrap_err();
                assert!(format!("{error:#}").contains(&format!("no {name}")), "{error:#}");
            }
        }
        // Twice in the list, or with metadata that the exporter does not write: refused, not read as something else.
        let entries = manifest_entries(MlaKvLayout::Fp8, 4096).unwrap();
        let twice: Vec<_> = entries.iter().chain(&entries[..1]).collect();
        assert!(format!("{:#}", validate_list(&json!({"programs": twice}), MlaKvLayout::Fp8).unwrap_err()).contains("more than once"));
        for (key, value, says) in [("capacity_rows", json!(1u64 << 32), "capacity_rows"), ("capacity_rows", json!("64"), "capacity_rows"),
            ("scratch_bytes_at_capacity", json!({"scratch": -1}), "scratch"), ("pointers", json!([{"dtype": "uint8"}]), "pointer without a name")] {
            let mut bad = entries.clone();
            bad[0][key] = value;
            assert!(format!("{:#}", validate_list(&json!({"programs": bad}), MlaKvLayout::Fp8).unwrap_err()).contains(says), "{key}");
        }
        // The programs of other rings are no substitute.
        let fp8 = json!({"programs": manifest_entries(MlaKvLayout::Fp8, 4096).unwrap()});
        assert!(format!("{:#}", validate_list(&fp8, MlaKvLayout::I8).unwrap_err()).contains("ling33_dspark_context_kv_i8_m64"));
    }

    #[test]
    fn scratch_is_what_the_exports_compute() {
        // `ling33_dspark_*_scratch_bytes` at 64 rows, 2,048 context rows and 64 requests.
        assert_eq!((fuse_scratch(2048), context_kv_scratch(2048)), (16_777_216, 2_359_296));
        assert_eq!(producer_scratch(64), 270_336 + 1_572_864);
        assert_eq!(attention_scratch(64), 67_108_864 + 262_144);
        assert_eq!((output_scratch(64), router_scratch(64)), (1_048_576, 32_768));
        // `fp8_moe_scratch_bytes(LING33_DSPARK_EXPERTS, "decode", 64, wire=False)`.
        assert_eq!(moe_scratch(64), 2_048 + 2 * 1_024 + 2_097_152 + 1_310_720 + 655_360);
        assert_eq!(shared_ffn_scratch(64), 327_680 + 163_840);
        assert_eq!(markov_scratch(64), 2 * 78_848);
    }

    #[test]
    fn a_manifest_that_differs_is_refused_by_what_differs() {
        let good = specs(MlaKvLayout::Fp8);
        let refused = |change: &dyn Fn(&mut Vec<ProgramSpec>), what: &str| {
            let mut wrong = good.clone();
            change(&mut wrong);
            let error = format!("{:#}", validate(&wrong, MlaKvLayout::Fp8).expect_err(what));
            assert!(error.contains(what), "{what}: {error}");
        };
        // Operands in another order, one missing, and a twin's extra pointer.
        refused(&|s| s[4].pointers.swap(4, 5), "pointers");
        refused(&|s| s[2].pointers.swap(3, 4), "pointers");
        refused(&|s| { s[9].pointers.remove(3); }, "pointers");
        refused(&|s| s[6].pointers.push("live_rows_ptr".into()), "pointers");
        refused(&|s| s[10].geometry["live_rows"] = true.into(), "live-rows twin");
        // Scalars: the page table's width is 64 bits, the rotary scale is there.
        refused(&|s| s[5].scalar_kinds = b"iiiif".to_vec(), "scalars");
        refused(&|s| s[3].scalar_kinds = b"i".to_vec(), "scalars");
        refused(&|s| s[7].scalar_kinds = b"i".to_vec(), "scalars");
        // Capacities.
        refused(&|s| s[1].capacity_rows = 2048, "capacity");
        refused(&|s| s[4].capacity_rows = 128, "capacity");
        refused(&|s| s[11].capacity_rows = 16, "capacity");
        refused(&|s| s[7].capacity_rows = 32, "capacity");
        // Scratch.
        refused(&|s| { s[5].scratch.insert("scratch".into(), 1024); }, "scratch");
        refused(&|s| { s[12].scratch.insert("scratch".into(), 1024); }, "scratch");
        // Names: a program of another format or capacity in a place.
        refused(&|s| s[5].name = "ling33_dspark_attn_h64_bf16_m64".into(), "not the export");
        refused(&|s| s.swap(8, 9), "not the export");
        // Geometry, one key at a time.
        for (index, key, bad) in [
            (0usize, "hidden", json!(7168)), (0, "norm_eps", json!(1e-5)), (1, "target_layers", json!([54, 62, 70])),
            (0, "target_concat_dim", json!(8192)), (2, "kv_cache", json!("bf16")), (2, "record_bytes", json!(1152)),
            (3, "mrope_section", json!([16, 8, 8])), (3, "mrope_layout", json!("text")), (2, "rope_phase_round", json!("f32")),
            (4, "heads", json!(32)), (4, "q_lora_rank", json!(0)), (4, "output_gate", json!("none")),
            (4, "qk_nope_dim", json!(64)), (5, "window_size", json!(4096)), (5, "noncausal_block", json!(false)),
            (5, "block_window", json!(false)), (5, "num_splits", json!(8)), (5, "softmax_scale", json!(0.125)),
            (5, "page_stride_bytes", json!(64 * 1152)), (5, "max_context", json!(2048)), (5, "max_context", json!(null)),
            (6, "output_gate", json!(false)), (7, "norm_round", json!("bf16")), (8, "routed_scaling", json!(1.0)),
            (8, "n_group", json!(1)), (8, "topk_group", json!(8)), (9, "swiglu_limit", json!(10.0)),
            (9, "intermediate", json!(2560)), (9, "slice", json!(640)), (9, "tp", json!(2)), (9, "experts", json!(512)),
            (9, "top_k", json!(8)), (9, "weights", json!("fp8")), (9, "activation", json!("silu_post_clamp_fp32_product")),
            (9, "projection", json!("fp32")), (9, "route", json!("stream")), (9, "requested_route", json!("auto")),
            (9, "wire", json!(true)), (9, "row_addresses", json!(true)), (9, "core_only", json!(true)),
            (9, "activations", json!("a8")), (9, "mxfp4_down_a8", json!(true)),
            (9, "live_rows", json!(true)), (10, "swiglu_limit", json!(7.0)), (11, "markov_head_type", json!("rnn")),
            (11, "markov_rank", json!(512)), (11, "block_size", json!(8)), (12, "confidence_dim", json!(4096)),
            (12, "confidence_head_pre_norm", json!(false)), (12, "confidence_head_with_markov", json!(false)),
            (6, "family", json!("ling32")), (6, "component", json!("core")),
        ] {
            let mut wrong = good.clone();
            wrong[index].geometry[key] = bad.clone();
            assert!(validate(&wrong, MlaKvLayout::Fp8).is_err(), "{} with {key} = {bad}", good[index].name);
        }
    }

    #[test]
    fn a_launch_checks_extents_devices_and_what_it_overwrites() {
        let memory = vec![0u8; 1 << 16];
        let at = |offset: usize, bytes: usize| Buffer { ptr: memory[offset..].as_ptr().cast_mut().cast(), bytes, device_id: 1,
            ..Default::default() };
        assert!(check_buffers("p", &[(at(0, 64), 64)], &[(at(64, 64), 64)]).is_ok());
        // The same input twice is fine; an output over an input or over another output is not.
        assert!(check_buffers("p", &[(at(0, 64), 64), (at(0, 64), 64)], &[(at(64, 64), 64)]).is_ok());
        assert!(check_buffers("p", &[(at(0, 64), 64)], &[(at(32, 64), 64)]).is_err());
        assert!(check_buffers("p", &[], &[(at(0, 64), 64), (at(63, 64), 64)]).is_err());
        // Too short, on another card, or not there.
        assert!(check_buffers("p", &[(at(0, 63), 64)], &[(at(64, 64), 64)]).is_err());
        assert!(check_buffers("p", &[(Buffer { device_id: 0, ..at(0, 64) }, 64)], &[(at(64, 64), 64)]).is_err());
        assert!(check_buffers("p", &[(Buffer::default(), 64)], &[(at(64, 64), 64)]).is_err());
        assert!(rows_in("p", 0, 64).is_err() && rows_in("p", 65, 64).is_err() && rows_in("p", 64, 64).is_ok());
    }
}
