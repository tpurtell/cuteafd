//! One coordinator rank's lane planes: every activation a layer step reads or
//! writes, as one exact extent the planner charges and the device allocates
//! (plan == runtime). Planes live for one hook at the unit's rows, except the
//! ones a unit carries across hooks while other units are in flight (the
//! residual stream, the attention residual, the routes and the expert wire the
//! transport reads after `send`): those are sized at the span (`waves` units)
//! and each in-flight unit uses its slot's rows (`PrefillHooks`: anything a
//! hook leaves for a later hook lives in the unit's slot).
//!
//! Head-split TP2: q/k/v, attention output and gate hold this rank's heads; the
//! residual stream and everything outside attention is whole on each GPU.
use super::MuseSparkConfig;
use anyhow::{ensure, Context, Result};
use std::collections::BTreeMap;

/// The step metadata the attention programs read, in banks: one per
/// in-flight prefill slot (units interleave, so each keeps its own until it
/// commits) and one for decode/verify steps. A bank holds each row's
/// position and sliding ring slot (i64), its sequence's first step row (i32),
/// its full-layer and sliding record slots (i64) and the page table: one
/// shared row for a prefill unit, a row per decode/verify row, each
/// `ceil(context / 64)` i32 pages wide. Planes are `ALIGN`-aligned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepTables {
    pub rows: usize,
    pub decode_rows: usize,
    pub stride: usize,
    /// Prefill slot banks (the decode bank follows them).
    pub waves: usize,
    /// BMS full pages: every bank ends with each row's open-page staging slot.
    pub bms_staging: bool,
}

/// The planes of one bank, in order.
pub const STEP_PLANES: [&str; 6] = ["positions", "ring_slots", "seq_first", "page_slots", "step_slots", "page_table"];

/// The `i32` per-row open-page staging slot plane a BMS bank appends (`-1`: not staged).
pub const BMS_STAGING_PLANE: &str = "bms_staging_slots";

/// The decode bank's step header plane: the 16-byte `DecodeStepHeader`
/// (`cuteafd_decode_step.h`) whose first word is the `*d_live_rows` every
/// zero-waste kernel of a bucketed decode section reads (#649). Uploaded on the
/// rank stream with the step metadata, at a stable address the graphs capture.
pub const STEP_HEADER_PLANE: &str = "step_header";
pub const STEP_HEADER_BYTES: usize = 16;

impl StepTables {
    pub fn new(rows: usize, decode_rows: usize, context: u64, waves: usize) -> Result<Self> {
        ensure!((1..=rows).contains(&decode_rows) && context > 0 && (1..=4).contains(&waves),
            "Muse step table geometry");
        let stride = usize::try_from(context.div_ceil(super::cache::PAGE_ROWS))?;
        Ok(Self { rows, decode_rows, stride, waves, bms_staging: false })
    }

    /// These tables with the BMS staging-slot plane in every bank.
    pub fn with_bms_staging(self) -> Self { Self { bms_staging: true, ..self } }
    pub fn banks(&self) -> usize { self.waves + 1 }
    /// The decode/verify bank's index.
    pub fn decode_bank(&self) -> usize { self.waves }
    /// Byte (offset, extent) of each plane of `bank`, relative to the bank.
    pub fn planes(&self, bank: usize) -> Vec<(&'static str, usize, usize)> {
        let decode = bank == self.decode_bank();
        let table_rows = if decode { self.decode_rows } else { 1 };
        let extents = [self.rows * 8, self.rows * 8, self.rows * 4, self.rows * 8, self.rows * 8,
            table_rows * self.stride * 4];
        let staging = self.bms_staging.then_some((BMS_STAGING_PLANE, self.rows * 4));
        let header = decode.then_some((STEP_HEADER_PLANE, STEP_HEADER_BYTES));
        let mut at = 0;
        STEP_PLANES.iter().copied().zip(extents).chain(staging).chain(header).map(|(name, bytes)| {
            let plane = (name, at, bytes);
            at += bytes.next_multiple_of(ALIGN);
            plane
        }).collect()
    }
    pub fn bank_bytes(&self, bank: usize) -> usize {
        self.planes(bank).iter().map(|(_, _, bytes)| bytes.next_multiple_of(ALIGN)).sum()
    }
    /// Byte offset of `bank` in the step storage.
    pub fn bank_offset(&self, bank: usize) -> usize { (0..bank).map(|b| self.bank_bytes(b)).sum() }
    pub fn bytes(&self) -> usize { self.bank_offset(self.banks()) }
}

/// Rows the K6/BF16/FP8 head scores per launch (its program's capacity; wider
/// steps run in chunks of this).
pub const HEAD_ROWS: usize = 64;
/// Widest admitted decode/verify row budget for Muse Spark (`DECODE_ROWS`).
pub const MAX_DECODE_ROWS: usize = 128;
/// Compiled per-row split-K cap and chunk size for Muse decode attention
/// (`export_b12x_muse_aot.py`).
pub const ATTENTION_DECODE_MAX_SPLITS: usize = 32;
pub const ATTENTION_DECODE_SPLIT_CHUNK: usize = 1024;

/// Exact per-rank attention split-K scratch bytes (`_muse_attention.attention_scratch_bytes`),
/// 1024-byte aligned. Single-split programs (`max_splits == 1`) take a 1 KiB placeholder.
pub fn attention_scratch_bytes(heads: usize, rows: usize, max_splits: usize) -> Result<usize> {
    ensure!(heads > 0 && rows > 0 && (1..=ATTENTION_DECODE_MAX_SPLITS).contains(&max_splits),
        "Muse attention scratch geometry outside bounds (heads={heads}, rows={rows}, max_splits={max_splits})");
    if max_splits == 1 {
        return Ok(1024);
    }
    let align = |n: usize| n.checked_add(1023).map(|v| v / 1024 * 1024);
    let partials = rows.checked_mul(max_splits)
        .and_then(|n| n.checked_mul(heads))
        .and_then(|n| n.checked_mul(64 * 4))
        .and_then(align)
        .context("Muse attention partial scratch overflow")?;
    let lse = rows.checked_mul(max_splits)
        .and_then(|n| n.checked_mul(heads))
        .and_then(|n| n.checked_mul(4))
        .and_then(align)
        .context("Muse attention LSE scratch overflow")?;
    partials.checked_add(lse).context("Muse attention scratch overflow")
}

/// Dedicated per-rank attention split-K scratch sized to `decode_rows`
/// (never prefill `unit_rows`) and the compiled decode `max_splits`.
pub fn attention_scratch_for_rank(cfg: &MuseSparkConfig, ranks: usize, decode_rows: usize,
    max_splits: usize) -> Result<usize> {
    ensure!(matches!(ranks, 1 | 2) && (1..=MAX_DECODE_ROWS).contains(&decode_rows),
        "Muse attention scratch rank {ranks} or decode_rows {decode_rows} outside bounds");
    ensure!(cfg.head_dim == 64 && cfg.heads % ranks == 0, "Muse attention head geometry");
    attention_scratch_bytes(cfg.heads / ranks, decode_rows, max_splits)
}

/// Effective decode split cap for `(full, sliding)` KV formats, matching
/// `export_b12x_muse_aot.py` (`DECODE_SPLIT_KV_FORMATS = ("bf16", "i8")`).
/// Unqualified formats (`fp8`, `i4`, `i8:i4`) remain single-split so the planner
/// and startup allocate only the 1 KiB placeholder unless a qualified split path
/// is active.
pub fn attention_decode_max_splits(cfg: &MuseSparkConfig, full: cuteafd_core::GqaRowServingLayout,
    sliding: cuteafd_core::GqaRowServingLayout) -> usize {
    use cuteafd_core::GqaRowServingLayout::{Bf16, I8};
    let full_splits = if matches!(full, Bf16 | I8) { ATTENTION_DECODE_MAX_SPLITS } else { 1 };
    let swa_splits = if matches!(sliding, Bf16 | I8) {
        cfg.window.div_ceil(ATTENTION_DECODE_SPLIT_CHUNK).clamp(1, ATTENTION_DECODE_MAX_SPLITS)
    } else {
        1
    };
    full_splits.max(swa_splits)
}

/// Dedicated per-rank attention split-K scratch sized to the active KV formats'
/// decode split policy (shared by offline planning and startup allocation).
pub fn attention_scratch_for_formats(cfg: &MuseSparkConfig, ranks: usize, decode_rows: usize,
    full: cuteafd_core::GqaRowServingLayout, sliding: cuteafd_core::GqaRowServingLayout) -> Result<usize> {
    attention_scratch_for_rank(cfg, ranks, decode_rows, attention_decode_max_splits(cfg, full, sliding))
}

/// The head rank's logits planes for `rows` decode/verify rows: the head's F32
/// output at its stored (N128-padded) width, and the softcapped logits trimmed
/// to the vocabulary, each `rows` rows, `ALIGN`-aligned.
pub fn head_planes_for_rows(rows: usize, stored: usize, vocab: usize) -> Result<(usize, usize)> {
    ensure!((1..=MAX_DECODE_ROWS).contains(&rows), "Muse head rows {rows} outside 1..={MAX_DECODE_ROWS}");
    ensure!(stored >= vocab && vocab > 0, "Muse head stored width below the vocabulary");
    Ok((rows * stored * 4, rows * vocab * 4))
}

/// The head rank's logits planes at the default 64-row decode budget.
pub fn head_planes(stored: usize, vocab: usize) -> Result<(usize, usize)> {
    head_planes_for_rows(HEAD_ROWS, stored, vocab)
}

#[cfg(test)]
#[test]
fn scoring_reuses_bounded_head_planes() {
    assert_eq!(head_planes(202112, 202048).unwrap(), (64 * 202112 * 4, 64 * 202048 * 4));
    assert_eq!(head_planes_for_rows(128, 202112, 202048).unwrap(), (128 * 202112 * 4, 128 * 202048 * 4));
    assert!(head_planes_for_rows(0, 202112, 202048).is_err());
    assert!(head_planes_for_rows(129, 202112, 202048).is_err());
    assert!(head_planes(0, 202048).is_err());
}

/// Plane name -> bytes, in a fixed order (BTreeMap) so the device's offsets
/// are deterministic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LanePlanes {
    /// One unit's rows.
    pub rows: usize,
    /// Units in flight: span planes hold `waves * rows` rows.
    pub waves: usize,
    pub planes: BTreeMap<&'static str, usize>,
}

pub const ALIGN: usize = 256;

impl LanePlanes {
    /// `rows`: one unit's capacity; `waves`: units in flight (span = `rows * waves`).
    pub fn new(cfg: &MuseSparkConfig, ranks: usize, rows: usize) -> Result<Self> {
        Self::with_waves(cfg, ranks, rows, 1)
    }

    /// Planes carried across hooks, sized at the span.
    pub const SPAN: [&'static str; 5] = ["hidden", "residual", "route_ids", "route_weights", "expert_wire"];

    pub fn with_waves(cfg: &MuseSparkConfig, ranks: usize, rows: usize, waves: usize) -> Result<Self> {
        Self::with_sliding_format(cfg, ranks, rows, waves, super::cache::DEFAULT_KV)
    }

    pub fn with_format(cfg: &MuseSparkConfig, ranks: usize, rows: usize, waves: usize,
        format: cuteafd_core::GqaRowKvLayout) -> Result<Self> {
        Self::with_sliding_format(cfg, ranks, rows, waves, format.into())
    }

    pub fn with_sliding_format(cfg: &MuseSparkConfig, ranks: usize, rows: usize, waves: usize,
        format: cuteafd_core::GqaRowServingLayout) -> Result<Self> {
        ensure!(!matches!(format, cuteafd_core::GqaRowServingLayout::I4 | cuteafd_core::GqaRowServingLayout::I8I4),
            "Muse sliding record may not contain i4");
        ensure!(matches!(ranks, 1 | 2) && (1..=4096).contains(&rows) && (1..=4).contains(&waves), "Muse lane geometry");
        let (h, e, d) = (cfg.hidden, cfg.expert_hidden, cfg.head_dim);
        let (q, kv) = (cfg.heads * d / ranks, cfg.kv_heads * d / ranks);
        let k = cfg.topk;
        let wire = e + e / 32;
        let bf16 = |cols: usize| rows * cols * 2;
        let f32 = |cols: usize| rows * cols * 4;
        let mut planes = BTreeMap::from([
            // Residual stream, its normed copies and the gated residual outputs.
            ("hidden", bf16(h)), ("normed", bf16(h)), ("residual", bf16(h)),
            // Attention: raw projections, normed/RoPEd q and k, the step's K|V records,
            // attention output, gate, gated output and the o_proj result.
            ("q_raw", bf16(q)), ("k_raw", bf16(kv)), ("q", bf16(q)),
            ("kv_step", rows * format.record_bytes(cfg.kv_heads / ranks, d)), ("attention", bf16(q)), ("gate", bf16(q)), ("gated", bf16(q)),
            ("attended", bf16(h)),
            // MoE: router logits, selected routes, the expert-width stream and its wire,
            // the combined experts and the post-projection.
            ("router_logits", f32(cfg.experts)), ("route_ids", rows * k * 4), ("route_weights", f32(k)),
            ("expert_input", bf16(e)), ("expert_wire", rows * wire), ("combined", bf16(e)), ("moe", bf16(h)),
            // Step metadata.
            // The step's token ids (the embedding gather's input); the step's
            // metadata lives in `StepTables` banks.
            ("token_ids", rows * 4),
        ]);
        if ranks == 2 {
            // TP2 o_proj (the shared K-split rule): this GPU's core retained as F32
            // (pushed to the peer) and the rank-ordered F32 sum before the one egress.
            // The peer's core lands in the exchange's receive slot.
            planes.insert("o_core", f32(h));
            planes.insert("o_reduced", f32(h));
            // This rank's half of the expert width (pre_expert output split, post_expert K-split input).
            planes.insert("expert_half", bf16(e / 2));
        }
        for name in Self::SPAN {
            let unit = planes[name];
            planes.insert(name, unit.checked_mul(waves).context("Muse span plane overflow")?);
        }
        let lane = Self { rows, waves, planes };
        lane.bytes()?;
        Ok(lane)
    }

    /// Byte offsets of each plane in one allocation, each `ALIGN`-aligned.
    pub fn offsets(&self) -> Result<BTreeMap<&'static str, (usize, usize)>> {
        let mut at = 0usize;
        let mut out = BTreeMap::new();
        for (&name, &bytes) in &self.planes {
            out.insert(name, (at, bytes));
            at = at.checked_add(bytes.next_multiple_of(ALIGN)).context("Muse lane plane overflow")?;
        }
        Ok(out)
    }

    pub fn bytes(&self) -> Result<usize> {
        self.planes.values().try_fold(0usize, |n, b| n.checked_add(b.next_multiple_of(ALIGN)))
            .context("Muse lane bytes overflow")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_banks_per_prefill_slot_and_one_for_decode() -> Result<()> {
        let tables = StepTables::new(2752, 1024, 1 << 20, 3)?;
        assert_eq!((tables.stride, tables.banks(), tables.decode_bank()), (16384, 4, 3));
        let row_planes = |t: &StepTables, b| t.planes(b)[..5].iter().map(|(_, _, n)| n.next_multiple_of(ALIGN)).sum::<usize>();
        assert_eq!(tables.bank_bytes(0), row_planes(&tables, 0) + 16384 * 4);
        assert_eq!(tables.bank_bytes(3), row_planes(&tables, 3) + 1024 * 16384 * 4 + ALIGN);
        // Only the decode bank ends with the step header, 16 bytes at an aligned offset.
        let header = tables.planes(3).into_iter().find(|(name, ..)| *name == STEP_HEADER_PLANE).unwrap();
        assert_eq!((header.1 % ALIGN, header.2), (0, STEP_HEADER_BYTES));
        assert!((0..3).all(|bank| tables.planes(bank).iter().all(|(name, ..)| *name != STEP_HEADER_PLANE)));
        assert_eq!(tables.bytes(), 3 * tables.bank_bytes(0) + tables.bank_bytes(3));
        assert_eq!(tables.bank_offset(2), 2 * tables.bank_bytes(0));
        // Planes tile each bank without overlap.
        for bank in 0..4 {
            let planes = tables.planes(bank);
            for pair in planes.windows(2) { assert!(pair[0].1 + pair[0].2 <= pair[1].1); }
        }
        assert!(StepTables::new(64, 65, 1 << 20, 1).is_err() && StepTables::new(64, 1, 0, 1).is_err());
        assert!(StepTables::new(64, 1, 1 << 20, 5).is_err());
        Ok(())
    }

    #[test]
    fn release_lane_planes() -> Result<()> {
        let cfg = MuseSparkConfig::from_hf(&crate::plan::testing::muse_spark_config())?;
        let whole = LanePlanes::new(&cfg, 1, 2752)?;
        let pair = LanePlanes::new(&cfg, 2, 2752)?;
        assert_eq!(whole.planes["q"], 2752 * 8192 * 2);
        assert_eq!(pair.planes["q"] * 2, whole.planes["q"]);
        assert_eq!(pair.planes["kv_step"], 2752 * crate::families::muse_spark::cache::DEFAULT_KV.record_bytes(8, 64));
        assert_eq!(whole.planes["expert_wire"], 2752 * 4224);
        assert!(!whole.planes.contains_key("o_core") && !whole.planes.contains_key("o_reduced"));
        assert_eq!((pair.planes["o_core"], pair.planes["o_reduced"]), (2752 * 8192 * 4, 2752 * 8192 * 4));
        let offsets = pair.offsets()?;
        assert!(offsets.values().all(|(at, _)| at % ALIGN == 0));
        let end = offsets.values().map(|(at, n)| at + n).max().unwrap();
        assert!(end <= pair.bytes()?);
        assert!(LanePlanes::new(&cfg, 3, 64).is_err() && LanePlanes::new(&cfg, 1, 4097).is_err());
        // Three waves: span planes triple, per-hook planes stay one unit.
        let span = LanePlanes::with_waves(&cfg, 2, 2752, 3)?;
        assert_eq!(span.planes["hidden"], 3 * pair.planes["hidden"]);
        assert_eq!(span.planes["expert_wire"], 3 * pair.planes["expert_wire"]);
        assert_eq!(span.planes["q"], pair.planes["q"]);
        Ok(())
    }

    #[test]
    fn attention_scratch_matches_decode_capacity_and_split_contract() -> Result<()> {
        let cfg = MuseSparkConfig::from_hf(&crate::plan::testing::muse_spark_config())?;
        // Single-split keeps the 1 KiB placeholder regardless of row count.
        assert_eq!(attention_scratch_bytes(128, 1, 1)?, 1024);
        assert_eq!(attention_scratch_bytes(128, 4096, 1)?, 1024);
        // Full decode (max_splits=32): 1,064,960 B/row on 1 GPU, half on TP2.
        assert_eq!(attention_scratch_for_rank(&cfg, 1, 1, 32)?, 1_048_576 + 16_384);
        assert_eq!(attention_scratch_for_rank(&cfg, 1, 64, 32)?, 64 * 1_064_960);
        assert_eq!(attention_scratch_for_rank(&cfg, 1, 128, 32)?, 128 * 1_064_960);
        assert_eq!(attention_scratch_for_rank(&cfg, 2, 64, 32)?, 64 * 532_480);
        assert_eq!(attention_scratch_for_rank(&cfg, 2, 128, 32)?, 128 * 532_480);
        // SWA window=2048 -> 2 splits (66,560 B/row), window=4096 -> 4 splits (133,120 B/row).
        assert_eq!(attention_scratch_for_rank(&cfg, 1, 1, 2)?, 65_536 + 1_024);
        assert_eq!(attention_scratch_for_rank(&cfg, 1, 1, 4)?, 131_072 + 2_048);
        assert!(attention_scratch_for_rank(&cfg, 1, 64, 32)? >= attention_scratch_for_rank(&cfg, 1, 64, 2)?);
        // Format-aware decode split sizing: bf16/i8 split up to 32 (full) or 2 (SWA);
        // fp8 and unqualified integer formats stay single-split (1 KiB placeholder).
        use cuteafd_core::GqaRowServingLayout::{Bf16, Fp8, I4, I8, I8I4};
        assert_eq!(attention_decode_max_splits(&cfg, I8, I8), 32);
        assert_eq!(attention_decode_max_splits(&cfg, Bf16, Bf16), 32);
        assert_eq!(attention_decode_max_splits(&cfg, Fp8, Fp8), 1);
        assert_eq!(attention_decode_max_splits(&cfg, I8I4, Fp8), 1);
        assert_eq!(attention_decode_max_splits(&cfg, I4, Fp8), 1);
        assert_eq!(attention_decode_max_splits(&cfg, I8I4, I8), 2);
        assert_eq!(attention_decode_max_splits(&cfg, I4, Bf16), 2);
        assert_eq!(attention_scratch_for_formats(&cfg, 1, 64, Fp8, Fp8)?, 1024);
        assert_eq!(attention_scratch_for_formats(&cfg, 1, 64, I8I4, Fp8)?, 1024);
        assert_eq!(attention_scratch_for_formats(&cfg, 1, 64, I8I4, I8)?, 64 * 66_560);
        assert_eq!(attention_scratch_for_formats(&cfg, 1, 64, I8, I8)?, 64 * 1_064_960);
        assert_eq!(attention_scratch_for_formats(&cfg, 2, 64, Bf16, Bf16)?, 64 * 532_480);
        assert!(attention_scratch_for_rank(&cfg, 1, 0, 32).is_err());
        assert!(attention_scratch_for_rank(&cfg, 1, 129, 32).is_err());
        assert!(attention_scratch_for_rank(&cfg, 1, 64, 0).is_err());
        assert!(attention_scratch_for_rank(&cfg, 1, 64, 33).is_err());
        assert!(attention_scratch_for_rank(&cfg, 3, 64, 32).is_err());
        Ok(())
    }
}
