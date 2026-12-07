//! Muse Spark cache storage: full (NoPE) layers page complete K|V records in the
//! shared pool; sliding layers keep a per-sequence append-only ring of the
//! window plus one step (exact restores: a mark retains each ring's visible
//! window). Head-split TP2 halves both per GPU. Storage only: workspaces,
//! graphs and weights are separate reservations.
//!
//! The opt-in Design B BMS values (`GQA_KV_CACHE=i4m`, `i8:i4m`; RFC #402) page the full layers
//! only: their pages carry four block-mean headers after the 64 K1 records
//! ([`cuteafd_core::BmsPageLayout::gqa_rows`]), each rank stages its open pages
//! ([`MuseBmsPlan`]) and a mark carries the open-page segment of its slot. The sliding rings
//! never take a BMS record (`SWA_KV_CACHE` has no `i4` value). The RHT-128 values (`i4mr`,
//! `i8:i4mr`) rotate whole 128-dim blocks, which Muse's 64-dim heads do not have: they refuse
//! ([`Rht128Heads`]).
use super::{MuseAttention, MuseSparkConfig};
use crate::serving_capacity::{CacheGeometryError, FamilyCacheGeometry, KvPlacement, RankCacheGeometry};
use cuteafd_core::{BmsError, BmsLaunchRows, BmsMarkSegment, BmsPageLayout, BmsSealList, BmsStaging, GqaBmsKvLayout,
    GqaRowKvLayout, GqaRowServingLayout};

/// Every Muse Spark head's width (`MuseSparkConfig::release_geometry`; the programs bind 64).
pub const HEAD_DIM: usize = 64;

/// Dims the RHT-128 BMS values (`i4mr`, `i8:i4mr`) rotate as one block.
pub const RHT_BLOCK: usize = 128;

/// An RHT-128 BMS value over heads that are not whole 128-dim blocks.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("Muse Spark GQA_KV_CACHE={choice} rotates every BMS head by the 128-point RHT, which needs head_dim % {RHT_BLOCK} == 0; \
    Muse heads are {head_dim}-dim: use i4m or i8:i4m")]
pub struct Rht128Heads {
    pub choice: &'static str,
    pub head_dim: usize,
}

/// Refuse a rotated BMS layout whose heads are not whole RHT-128 blocks.
pub fn check_rht128(layout: GqaBmsKvLayout, head_dim: usize) -> Result<(), Rht128Heads> {
    if layout.rotated() && (head_dim == 0 || head_dim % RHT_BLOCK != 0) {
        return Err(Rht128Heads { choice: layout.label(), head_dim });
    }
    Ok(())
}

/// A Muse KV choice no layout serves.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum MuseKvError {
    #[error(transparent)]
    Format(#[from] cuteafd_core::KvFormatError),
    #[error(transparent)]
    Rht128(#[from] Rht128Heads),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MuseKvFormats {
    pub full: GqaRowServingLayout,
    pub sliding: GqaRowServingLayout,
}

impl From<GqaRowKvLayout> for MuseKvFormats {
    fn from(format: GqaRowKvLayout) -> Self { Self { full: format.into(), sliding: format.into() } }
}

impl MuseKvFormats {
    pub const DEFAULT: Self = Self { full: DEFAULT_KV, sliding: DEFAULT_KV };

    /// The full layers take every GQA value, BMS pages included (`i4m`, `i8:i4m`); the sliding
    /// rings keep their own value (`defaults.sliding` unless `SWA_KV_CACHE` names one), never `i4`
    /// and never BMS.
    pub fn resolve(defaults: Self, full: Option<cuteafd_core::GqaKvFormat>,
        sliding: Option<cuteafd_core::KvPrecision>) -> Result<Self, MuseKvError> {
        use cuteafd_core::{GqaKvFormat, PhysicalKvLayout};
        let full = full.map(GqaRowServingLayout::resolve_with_bms).transpose()?.unwrap_or(defaults.full);
        if let Some(bms) = full.bms_layout() { check_rht128(bms, HEAD_DIM)?; }
        let sliding = sliding.map(|p| GqaRowServingLayout::resolve(GqaKvFormat::uniform(p)))
            .transpose()?.unwrap_or(defaults.sliding);
        if matches!(sliding, GqaRowServingLayout::I4 | GqaRowServingLayout::I8I4) || sliding.bms_layout().is_some() {
            return Err(cuteafd_core::KvFormatError::Unsupported { cache: "Muse SWA (windowed)",
                choice: sliding.label().into(), supported: "bf16, fp8, i8" }.into());
        }
        Ok(Self { full, sliding })
    }
}

impl Default for MuseKvFormats {
    fn default() -> Self { Self::DEFAULT }
}

pub const PAGE_ROWS: u64 = 64;

/// Rows a sliding ring holds beyond its window: the widest step appended past
/// the committed frontier that may roll back (decode/verify, at most 64 rows).
/// A prefill unit needs no slack: the attention reads its own rows from the
/// step's records (`kv_step`) and only earlier keys from the ring, and the
/// ring commit runs after the layer's attention (later rows of the same step
/// win a shared slot), so any unit length leaves exactly the last `window`
/// rows in the ring. The exported SWA programs bake the same `ring_rows`
/// (`export_b12x_muse_aot.py`: `window + SWA_RING_STEP`, page aligned).
pub const SWA_RING_STEP: u64 = 64;

/// The one sliding ring geometry of the cache, the planner and the kernels
/// ([`cuteafd_core::prefix::swa_ring`]: window + one step, page aligned).
pub fn swa_ring(cfg: &MuseSparkConfig) -> Result<cuteafd_core::prefix::AppendRing, CacheGeometryError> {
    cuteafd_core::prefix::swa_ring(cfg.window as u64, SWA_RING_STEP, PAGE_ROWS)
        .ok_or_else(|| invalid("sliding ring geometry"))
}

fn invalid(what: &'static str) -> CacheGeometryError {
    CacheGeometryError::Unsupported { family: "muse_spark", what }
}

/// Target KV records when a launch names none (`GQA_KV_CACHE=i8`, `SWA_KV_CACHE=i8`).
pub const DEFAULT_KV: GqaRowServingLayout = GqaRowServingLayout::I8;


#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MuseCacheLayout {
    pub ranks: usize,
    pub full_format: GqaRowServingLayout,
    pub sliding_format: GqaRowServingLayout,
    /// Complete K|V record of one full-attention token on one rank.
    pub record_bytes: u64,
    /// One full layer's 64-row page on one rank: 64 records, plus the four block-mean
    /// headers of a BMS page (its stride).
    pub page_bytes: u64,
    /// The open-page segment a mark of a BMS full format carries on each rank (RFC #402 C6).
    pub open_page: Option<BmsMarkSegment>,
    /// Complete K|V record of one sliding-window token on one rank.
    pub sliding_record_bytes: u64,
    /// Ring rows per sliding layer per sequence.
    pub ring: cuteafd_core::prefix::AppendRing,
    pub geometry: FamilyCacheGeometry,
}

impl MuseCacheLayout {
    pub fn new(cfg: &MuseSparkConfig, ranks: usize) -> Result<Self, CacheGeometryError> {
        Self::with_formats(cfg, ranks, DEFAULT_KV, DEFAULT_KV)
    }

    pub fn with_format(cfg: &MuseSparkConfig, ranks: usize, format: GqaRowKvLayout) -> Result<Self, CacheGeometryError> {
        Self::with_formats(cfg, ranks, format.into(), format.into())
    }

    /// Physical geometry only. Launch settings still refuse all unqualified
    /// combinations until independent reader, writer and admission integration.
    pub fn with_formats(cfg: &MuseSparkConfig, ranks: usize, full_format: GqaRowServingLayout,
        sliding_format: GqaRowServingLayout) -> Result<Self, CacheGeometryError> {
        if matches!(sliding_format, GqaRowServingLayout::I4 | GqaRowServingLayout::I8I4) {
            return Err(invalid("sliding-window records may not contain i4"));
        }
        if sliding_format.bms_layout().is_some() {
            return Err(invalid("sliding-window rings never take a BMS record"));
        }
        if full_format.bms_layout().is_some_and(|bms| check_rht128(bms, cfg.head_dim).is_err()) {
            return Err(invalid("RHT-128 BMS records need head_dim % 128 == 0"));
        }
        if ![1, 2].contains(&ranks) || cfg.kv_heads % ranks != 0 {
            return Err(invalid("one GPU or a head-split pair over whole KV heads"));
        }
        if (full_format.integer().is_some()
            || sliding_format.integer().is_some())
            && (cfg.head_dim == 0 || cfg.head_dim % cuteafd_core::KV_INT_GROUP != 0) {
            return Err(invalid("integer KV heads require whole 64-dimension groups"));
        }
        let record_bytes = full_format.record_bytes(cfg.kv_heads / ranks, cfg.head_dim) as u64;
        let sliding_record_bytes = sliding_format.record_bytes(cfg.kv_heads / ranks, cfg.head_dim) as u64;
        if record_bytes % 16 != 0 || sliding_record_bytes % 16 != 0 { return Err(invalid("KV record must be 16-byte aligned")); }
        let ring = swa_ring(cfg)?;
        let full = cfg.attention.iter().filter(|kind| **kind == MuseAttention::Full).count() as u64;
        let sliding = cfg.layers as u64 - full;
        let overflow = || CacheGeometryError::Overflow("Muse Spark cache storage");
        let heads = cfg.kv_heads / ranks;
        let page_bytes = full_format.page_bytes(heads, cfg.head_dim, PAGE_ROWS as usize) as u64;
        let unit = full.checked_mul(page_bytes).ok_or_else(overflow)?;
        let rings = sliding.checked_mul(ring.rows).and_then(|b| b.checked_mul(sliding_record_bytes)).ok_or_else(overflow)?;
        // A mark keeps each sliding layer's visible window (full layers mark through pool pages),
        // then, for BMS pages, its slot's open-page staging rows.
        let open_page = open_page_segment(cfg, ranks, full_format);
        let windows = sliding.checked_mul(cfg.window as u64).and_then(|b| b.checked_mul(sliding_record_bytes)).ok_or_else(overflow)?;
        let marks = mark_with_open_page(windows, open_page).ok_or_else(overflow)?;
        let rank = RankCacheGeometry { persistent_unit_bytes: unit, active_state_per_sequence_bytes: rings + 16,
            retained_mark_bytes: marks + 16, ..Default::default() };
        Ok(Self { ranks, full_format, sliding_format, record_bytes, page_bytes, open_page, sliding_record_bytes, ring,
            geometry: FamilyCacheGeometry {
            logical_unit_rows: PAGE_ROWS,
            placement: if ranks == 1 { KvPlacement::SingleDevice } else { KvPlacement::PartitionedHeads },
            ranks: vec![rank; ranks],
        } })
    }

    /// Prefix-cache identity of a snapshot: the full layers' K|V rows, the sliding layers'
    /// windows in the marks, head-split across the ranks. The DFlash ring restores cold.
    pub fn prefix_identity(&self, cfg: &MuseSparkConfig) -> cuteafd_core::PrefixIdentity {
        let full = cuteafd_core::KvRecords::gqa_serving_rows(self.full_format, cfg.kv_heads, cfg.head_dim);
        let sliding = cuteafd_core::KvRecords::gqa_serving_rows(self.sliding_format, cfg.kv_heads, cfg.head_dim);
        let identity = cuteafd_core::PrefixIdentity::new("muse_swa_windows_v1", full)
            .with_split(self.geometry.kv_split());
        if full != sliding { identity.with_swa(sliding) } else { identity }
    }
}

/// The open-page segment one rank's mark carries when the full layers page BMS records
/// `full` (RFC #402 C6): every full layer's 64 staged rows of this rank's channels.
pub fn open_page_segment(cfg: &MuseSparkConfig, ranks: usize, full: GqaRowServingLayout) -> Option<BmsMarkSegment> {
    full.bms_layout().map(|bms| BmsMarkSegment { layers: cfg.full_layers(),
        channels: bms.channels(cfg.kv_heads / ranks, cfg.head_dim, cfg.head_dim) })
}

/// Bytes of a mark of `windows` sliding-window bytes, with the BMS open-page segment after
/// them (16 B aligned) when the full layers page BMS records.
pub(crate) fn mark_with_open_page(windows: u64, open_page: Option<BmsMarkSegment>) -> Option<u64> {
    match open_page {
        None => Some(windows),
        Some(segment) => u64::try_from(segment.extend(usize::try_from(windows).ok()?)?.1).ok(),
    }
}

/// One coordinator rank's BMS open-page owners (RFC #402 C4, C8), stated once for the
/// planner, admission and the runtime allocation (plan == runtime): the open-page staging
/// of every request slot and full layer, the seal list a seal launch reads, and the launch
/// rows a writer leaves for the prefill seals. `None` for every non-BMS full format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MuseBmsPlan {
    pub layout: GqaBmsKvLayout,
    /// One full layer's page on this rank: 64 K1 records, then four block-mean headers.
    pub page: BmsPageLayout,
    /// BF16 channels one token stages per full layer on this rank (`C`).
    pub channels: usize,
    /// Of those, the keys' (0 for `i8:i4m`): the launch rows' keys block per row.
    pub key_channels: usize,
    pub staging: BmsStaging,
    pub seal_list: BmsSealList,
    pub launch_rows: BmsLaunchRows,
}

impl MuseBmsPlan {
    /// `slots` request slots verifying at most `decode_rows` rows a step (at most 64: the
    /// verify clamp), and prefill launches of at most `unit_rows` rows.
    pub fn new(cfg: &MuseSparkConfig, cache: &MuseCacheLayout, slots: usize, decode_rows: usize, unit_rows: usize)
        -> Result<Option<Self>, BmsError> {
        let Some(layout) = cache.full_format.bms_layout() else { return Ok(None) };
        let heads = cfg.kv_heads / cache.ranks;
        let channels = layout.channels(heads, cfg.head_dim, cfg.head_dim);
        let launch = unit_rows.max(decode_rows);
        Ok(Some(Self { layout, page: BmsPageLayout::gqa_rows(layout, heads, cfg.head_dim, cfg.head_dim, PAGE_ROWS as usize),
            channels, key_channels: if layout.key_means() { heads * cfg.head_dim } else { 0 },
            staging: BmsStaging::new(slots, cfg.full_layers(), channels, decode_rows)?,
            seal_list: BmsSealList::new(slots, launch)?, launch_rows: BmsLaunchRows { rows: launch, channels } }))
    }

    /// The three named owners one rank charges: open pages, seal list, launch rows.
    pub fn owners(&self) -> Result<[cuteafd_core::memory_policy::ReserveComponent; 3], BmsError> {
        Ok([self.staging.owner()?, self.seal_list.owner()?, self.launch_rows.owner()?])
    }
}

/// One rank's active sliding state and its mark arena, as byte offsets: the
/// device engine allocates one plane of `active_bytes` per sequence-slot set
/// and one of `mark_bytes` per mark slot, and every copy the prefix cache
/// enqueues comes from [`MuseStateLayout::capture`] / [`MuseStateLayout::restore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MuseStateLayout {
    pub ring: cuteafd_core::prefix::AppendRing,
    /// Bytes of one ring row (one token's K|V on this rank).
    pub row_bytes: u64,
    /// Sliding layers in model order (their index among all layers).
    pub sliding: Vec<usize>,
    pub sequences: u64,
    /// A BMS full format's open-page segment, after the windows of every mark.
    pub open_page: Option<BmsMarkSegment>,
}

/// One device copy: `bytes` from `source` to `destination`, offsets into the
/// rank's active-ring plane (`Ring`) or mark arena (`Mark`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateAt { Ring(u64), Mark(u64) }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateCopy { pub source: StateAt, pub destination: StateAt, pub bytes: u64 }

impl MuseStateLayout {
    pub fn new(cfg: &MuseSparkConfig, cache: &MuseCacheLayout, sequences: u64) -> Result<Self, CacheGeometryError> {
        if sequences == 0 { return Err(invalid("no sequence slots")); }
        let sliding = cfg.attention.iter().enumerate()
            .filter_map(|(layer, kind)| (*kind == MuseAttention::Sliding).then_some(layer)).collect();
        Ok(Self { ring: cache.ring, row_bytes: cache.sliding_record_bytes, sliding, sequences, open_page: cache.open_page })
    }

    fn ring_bytes(&self) -> u64 { self.ring.rows * self.row_bytes }

    /// Bytes of every sequence's rings on this rank: `[sliding layer][sequence][ring row]`.
    pub fn active_bytes(&self) -> u64 { self.sliding.len() as u64 * self.sequences * self.ring_bytes() }

    /// Bytes of one mark's sliding windows: each sliding layer's visible window, in position order.
    pub fn window_bytes(&self) -> u64 { self.sliding.len() as u64 * self.ring.window * self.row_bytes }

    /// Bytes of one mark: the sliding windows, then a BMS full format's open-page segment.
    pub fn mark_bytes(&self) -> u64 {
        mark_with_open_page(self.window_bytes(), self.open_page).expect("open-page segment checked by the cache layout")
    }

    /// Offset of the open-page segment in mark `slot` (`None` without BMS pages).
    pub fn open_page_offset(&self, slot: u64) -> Option<u64> {
        let (offset, _) = self.open_page?.extend(usize::try_from(self.window_bytes()).ok()?)?;
        slot.checked_mul(self.mark_bytes())?.checked_add(u64::try_from(offset).ok()?)
    }

    /// Offset of `(sliding index, sequence)`'s ring in the active plane.
    pub fn ring_offset(&self, sliding: usize, sequence: u64) -> u64 {
        (sliding as u64 * self.sequences + sequence) * self.ring_bytes()
    }

    fn check(&self, sequence: u64) -> Result<(), CacheGeometryError> {
        if sequence >= self.sequences { return Err(invalid("sequence slot outside the admitted rings")); }
        Ok(())
    }

    /// Copies that retain `sequence`'s visible window at `frontier` into mark `slot`.
    /// Position `p`'s row lands at mark row `p - (frontier - min(frontier, window))`.
    pub fn capture(&self, sequence: u64, frontier: u64, slot: u64) -> Result<Vec<StateCopy>, CacheGeometryError> {
        self.copies(sequence, frontier, slot, false)
    }

    /// Copies that put mark `slot` (taken at `frontier`) back into `sequence`'s
    /// rings at the same ring slots a prefill to `frontier` writes.
    pub fn restore(&self, sequence: u64, frontier: u64, slot: u64) -> Result<Vec<StateCopy>, CacheGeometryError> {
        self.copies(sequence, frontier, slot, true)
    }

    fn copies(&self, sequence: u64, frontier: u64, slot: u64, restore: bool) -> Result<Vec<StateCopy>, CacheGeometryError> {
        self.check(sequence)?;
        let overflow = || CacheGeometryError::Overflow("Muse Spark mark copy");
        let base = slot.checked_mul(self.mark_bytes()).ok_or_else(overflow)?;
        let mut copies = Vec::new();
        for index in 0..self.sliding.len() {
            let ring = self.ring_offset(index, sequence);
            let mark = base + index as u64 * self.ring.window * self.row_bytes;
            for run in self.ring.visible(frontier) {
                let at_ring = StateAt::Ring(ring + run.slot * self.row_bytes);
                let at_mark = StateAt::Mark(mark + run.offset * self.row_bytes);
                let bytes = run.rows * self.row_bytes;
                copies.push(if restore { StateCopy { source: at_mark, destination: at_ring, bytes } }
                    else { StateCopy { source: at_ring, destination: at_mark, bytes } });
            }
        }
        Ok(copies)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distinct_full_records_and_sliding_marks_use_their_own_bytes() {
        let cfg = MuseSparkConfig::from_hf(&crate::plan::testing::muse_spark_config()).unwrap();
        for ranks in [1, 2] {
            let heads = cfg.kv_heads / ranks;
            for sliding in [GqaRowServingLayout::Bf16, GqaRowServingLayout::Fp8,
                GqaRowServingLayout::I8] {
                for full in [GqaRowServingLayout::I8, GqaRowServingLayout::I8I4, GqaRowServingLayout::I4] {
                    let integer = full.integer().unwrap();
                    let cache = MuseCacheLayout::with_formats(&cfg, ranks, full, sliding).unwrap();
                    let page_row = integer.record_bytes(heads, cfg.head_dim, cfg.head_dim) as u64;
                    let ring_row = sliding.record_bytes(heads, cfg.head_dim) as u64;
                    let geometry = cache.geometry.ranks[0];
                    assert_eq!(cache.record_bytes, page_row);
                    assert_eq!(cache.sliding_record_bytes, ring_row);
                    assert_eq!(geometry.persistent_unit_bytes, cfg.full_layers() as u64 * PAGE_ROWS * page_row);
                    let state = MuseStateLayout::new(&cfg, &cache, 3).unwrap();
                    assert_eq!(state.row_bytes, ring_row);
                    assert_eq!(state.active_bytes(), cfg.sliding_layers() as u64 * 3 * cache.ring.rows * ring_row);
                    assert_eq!(state.mark_bytes(), cfg.sliding_layers() as u64 * cfg.window as u64 * ring_row);
                    let frontier = cache.ring.rows + 7;
                    assert_eq!(state.capture(1, frontier, 0).unwrap().iter().map(|copy| copy.bytes).sum::<u64>(),
                        state.mark_bytes());
                    let identity = cache.prefix_identity(&cfg);
                    assert_eq!(identity.kv, cuteafd_core::KvRecords::gqa_serving_rows(full, cfg.kv_heads, cfg.head_dim));
                    if full != sliding {
                        assert_eq!(identity.swa, Some(cuteafd_core::KvRecords::gqa_serving_rows(sliding, cfg.kv_heads, cfg.head_dim)));
                    } else { assert_eq!(identity.swa, None); }
                }
            }
            for blocked in [GqaRowServingLayout::I4, GqaRowServingLayout::I8I4] {
                assert!(MuseCacheLayout::with_formats(&cfg, ranks, GqaRowServingLayout::I8, blocked).is_err());
            }
        }
    }

    /// `GQA_KV_CACHE=i4m` / `i8:i4m` page the full layers only; the sliding rings keep their own
    /// value; the RHT-128 values refuse with a typed error (Muse heads are 64-dim).
    #[test]
    fn bms_values_take_the_full_layers_and_rotated_values_refuse() {
        use cuteafd_core::{GqaKvFormat, KvPrecision};
        let cfg = MuseSparkConfig::from_hf(&crate::plan::testing::muse_spark_config()).unwrap();
        for (value, full) in [("i4m", GqaRowServingLayout::I4m), ("i8:i4m", GqaRowServingLayout::I8I4m)] {
            let format = value.parse::<GqaKvFormat>().unwrap();
            let resolved = MuseKvFormats::resolve(MuseKvFormats::DEFAULT, Some(format), None).unwrap();
            assert_eq!(resolved, MuseKvFormats { full, sliding: DEFAULT_KV });
            let fp8 = MuseKvFormats::resolve(MuseKvFormats::DEFAULT, Some(format), Some(KvPrecision::Fp8)).unwrap();
            assert_eq!(fp8, MuseKvFormats { full, sliding: GqaRowServingLayout::Fp8 });
            for ranks in [1, 2] { assert!(MuseCacheLayout::with_formats(&cfg, ranks, full, DEFAULT_KV).is_ok()); }
            // A BMS value never reaches the rings.
            assert!(MuseCacheLayout::with_formats(&cfg, 1, DEFAULT_KV, full).is_err());
        }
        for sliding in [KvPrecision::I4m, KvPrecision::I4mr] {
            assert!(MuseKvFormats::resolve(MuseKvFormats::DEFAULT, None, Some(sliding)).is_err(), "{sliding:?}");
        }
        for (value, full) in [("i4mr", GqaRowServingLayout::I4mr), ("i8:i4mr", GqaRowServingLayout::I8I4mr)] {
            let format = value.parse::<GqaKvFormat>().unwrap();
            let error = MuseKvFormats::resolve(MuseKvFormats::DEFAULT, Some(format), None).unwrap_err();
            assert_eq!(error, MuseKvError::Rht128(Rht128Heads { choice: full.label(), head_dim: 64 }));
            assert!(error.to_string().contains("head_dim % 128 == 0"), "{error}");
            assert!(MuseCacheLayout::with_formats(&cfg, 1, full, DEFAULT_KV).is_err());
        }
        assert_eq!(check_rht128(GqaBmsKvLayout::I4mr, 128), Ok(()));
        assert_eq!(check_rht128(GqaBmsKvLayout::I4m, 64), Ok(()));
    }

    /// A BMS full layer's page is its stride (64 K1 records, four block-mean headers), each mark
    /// grows by exactly its slot's open-page segment after the windows, and the owners are exact;
    /// the K1 formats keep their bytes and carry no segment.
    #[test]
    fn bms_pages_size_the_pool_marks_and_open_page_owners() {
        let cfg = MuseSparkConfig::from_hf(&crate::plan::testing::muse_spark_config()).unwrap();
        for ranks in [1usize, 2] {
            let heads = cfg.kv_heads / ranks;
            let k1 = MuseCacheLayout::with_formats(&cfg, ranks, GqaRowServingLayout::I4, DEFAULT_KV).unwrap();
            assert_eq!((k1.page_bytes, k1.open_page), (PAGE_ROWS * k1.record_bytes, None));
            assert_eq!(MuseBmsPlan::new(&cfg, &k1, 4, 64, 2048).unwrap(), None);
            let k1_state = MuseStateLayout::new(&cfg, &k1, 4).unwrap();
            assert_eq!((k1_state.mark_bytes(), k1_state.open_page_offset(0)), (k1_state.window_bytes(), None));
            for (full, bms) in [(GqaRowServingLayout::I4m, GqaBmsKvLayout::I4m), (GqaRowServingLayout::I8I4m, GqaBmsKvLayout::I8I4m)] {
                let cache = MuseCacheLayout::with_formats(&cfg, ranks, full, DEFAULT_KV).unwrap();
                let page = BmsPageLayout::gqa_rows(bms, heads, 64, 64, 64);
                assert_eq!(cache.record_bytes, page.record as u64);
                assert_eq!(cache.page_bytes, page.stride() as u64);
                assert_eq!(cache.geometry.ranks[0].persistent_unit_bytes, 16 * page.stride() as u64);
                let channels = bms.channels(heads, 64, 64);
                assert_eq!(channels, if bms.key_means() { heads * 128 } else { heads * 64 });
                assert_eq!(cache.open_page, Some(BmsMarkSegment { layers: 16, channels }));
                let state = MuseStateLayout::new(&cfg, &cache, 4).unwrap();
                let segment = (64 * channels * 2 * 16) as u64;
                assert_eq!(state.window_bytes(), k1_state.window_bytes());
                assert_eq!(state.mark_bytes(), state.window_bytes() + segment);
                assert_eq!(cache.geometry.ranks[0].retained_mark_bytes, state.mark_bytes() + 16);
                assert_eq!(state.open_page_offset(3), Some(3 * state.mark_bytes() + state.window_bytes()));
                // Ring copies stay inside each mark's windows; the segment follows them.
                for copy in state.capture(1, 5000, 2).unwrap() {
                    let StateAt::Mark(at) = copy.destination else { panic!("capture lands in the mark") };
                    assert!(at >= 2 * state.mark_bytes() && at + copy.bytes <= state.open_page_offset(2).unwrap());
                }
                let plan = MuseBmsPlan::new(&cfg, &cache, 4, 64, 2048).unwrap().unwrap();
                assert_eq!((plan.layout, plan.page, plan.channels), (bms, page, channels));
                assert_eq!(plan.owners().unwrap().map(|owner| owner.bytes),
                    [(4 * 16 * 64 * channels * 2) as u64, ((4 + 2048 / 64) * 16) as u64, (2048 * channels * 2) as u64]);
                assert_eq!(plan.staging.mark_segment(), cache.open_page.unwrap());
                // The verify clamp bounds BMS decode rows to one page.
                assert!(MuseBmsPlan::new(&cfg, &cache, 4, 128, 2048).is_err());
            }
        }
        // Concrete: one RTX, 16 KV heads x 64: i4m pages 64 x 1,120 + 4 x (2 x 544) = 76,032 B.
        let whole = MuseCacheLayout::with_formats(&cfg, 1, GqaRowServingLayout::I4m, DEFAULT_KV).unwrap();
        assert_eq!((whole.record_bytes, whole.page_bytes), (1120, 76_032));
    }

    #[test]
    fn scaled_records_charge_payload_and_scale_alias_once() {
        let cfg = MuseSparkConfig::from_hf(&crate::plan::testing::muse_spark_config()).unwrap();
        assert_eq!(DEFAULT_KV, GqaRowServingLayout::I8);
        assert_eq!(MuseKvFormats::DEFAULT, MuseKvFormats { full: GqaRowServingLayout::I8, sliding: GqaRowServingLayout::I8 });
        let identity = |ranks, format| MuseCacheLayout::with_format(&cfg, ranks, format).unwrap().prefix_identity(&cfg);
        assert_ne!(identity(1, GqaRowKvLayout::Bf16), identity(1, GqaRowKvLayout::Fp8));
        assert_ne!(identity(1, GqaRowKvLayout::Fp8), identity(2, GqaRowKvLayout::Fp8));
        assert_eq!(identity(2, GqaRowKvLayout::Fp8).split, cuteafd_core::KvSplit::Heads { ranks: 2 });
        assert_eq!(identity(1, GqaRowKvLayout::Bf16).kv.record_bytes(), Some(cfg.kv_heads * cfg.head_dim * 4));
        for (ranks, bytes) in [(1, 2176), (2, 1088)] {
            let format = GqaRowKvLayout::Fp8;
            let cache = MuseCacheLayout::with_format(&cfg, ranks, format).unwrap();
            let heads = cfg.kv_heads / ranks;
            assert_eq!(cache.record_bytes, bytes);
            assert_eq!(bytes % 16, 0);
            assert_eq!(bytes, (format.payload_bytes(heads, 64) + format.scale_bytes(heads)) as u64);
            assert_eq!(cache.geometry.ranks[0].persistent_unit_bytes, 16 * 64 * bytes);
            assert_eq!(cache.geometry.ranks[0].active_state_per_sequence_bytes, 46 * 2112 * bytes + 16);
            assert_eq!(cache.geometry.ranks[0].retained_mark_bytes, 46 * 2048 * bytes + 16);
            assert_eq!("fp8".parse::<GqaRowKvLayout>().unwrap(), format);
        }
        assert!("e4m3".parse::<GqaRowKvLayout>().is_err());
    }

    #[test]
    fn release_records_rings_and_marks() {
        let cfg = MuseSparkConfig::from_hf(&crate::plan::testing::muse_spark_config()).unwrap();
        let whole = MuseCacheLayout::new(&cfg, 1).unwrap();
        // Default i8: 16 KV heads x 64 x (K+V) + per-64 FP16 scales and u8 zero points = 2144 B/tok.
        assert_eq!(whole.record_bytes, 2144);
        assert_eq!(whole.geometry.ranks[0].persistent_unit_bytes, 16 * 2144 * 64);
        // Ring: window 2048 + the 64-row verify step, page-aligned.
        assert_eq!(whole.ring.rows, 2112);
        assert_eq!(whole.geometry.ranks[0].retained_mark_bytes, 46 * 2048 * 2144 + 16);
        let split = MuseCacheLayout::new(&cfg, 2).unwrap();
        assert_eq!(split.record_bytes * 2, whole.record_bytes);
        assert_eq!(split.geometry.placement, KvPlacement::PartitionedHeads);
        // Explicit BF16 retains 4096 B/tok on 1 rank.
        let bf16 = MuseCacheLayout::with_format(&cfg, 1, GqaRowKvLayout::Bf16).unwrap();
        assert_eq!(bf16.record_bytes, 4096);
        assert_eq!(bf16.geometry.ranks[0].persistent_unit_bytes, 16 * 4096 * 64);
        assert_eq!(bf16.geometry.ranks[0].retained_mark_bytes, 46 * 2048 * 4096 + 16);
        assert!(MuseCacheLayout::new(&cfg, 3).is_err());
    }

    /// A host model of the rings: a prefill writes position `p`'s row at ring
    /// slot `p % rows`. Capturing at any frontier and restoring into a fresh
    /// (garbage-filled) ring of another sequence reproduces every row the
    /// attention reads (the visible window) byte for byte.
    #[test]
    fn mark_restore_reproduces_the_visible_window_of_a_fresh_prefill() {
        let mut config = crate::plan::testing::muse_spark_config();
        let text = &mut config["text_config"];
        text["sliding_window"] = serde_json::json!(5);
        text["num_hidden_layers"] = serde_json::json!(4);
        text["layer_types"] = serde_json::json!(["sliding_attention", "full_attention", "sliding_attention",
            "sliding_attention"]);
        text["layer_rope_theta"] = serde_json::json!([500000.0, 0, 500000.0, 500000.0]);
        text["mlp_layer_types"] = serde_json::json!(vec!["sparse"; 4]);
        let cfg = MuseSparkConfig::from_hf(&config).unwrap();
        for format in [GqaRowKvLayout::Bf16, GqaRowKvLayout::Fp8] {
            for ranks in [1, 2] {
                let cache = MuseCacheLayout::with_format(&cfg, ranks, format).unwrap();
                let state = MuseStateLayout::new(&cfg, &cache, 3).unwrap();
                assert_eq!(state.sliding, [0, 2, 3]);
                let row = state.row_bytes as usize;
                let token = |layer: usize, p: u64| -> Vec<u8> {
                    (0..row).map(|i| (layer as u64 * 131 + p * 7 + i as u64 % 251) as u8).collect()
                };
                let prefill = |active: &mut [u8], sequence: u64, len: u64| {
                    for (index, &layer) in state.sliding.iter().enumerate() {
                        for p in 0..len {
                            let at = (state.ring_offset(index, sequence) + (p % state.ring.rows) * state.row_bytes) as usize;
                            active[at..at + row].copy_from_slice(&token(layer, p));
                        }
                    }
                };
                let apply = |copies: &[StateCopy], active: &mut [u8], marks: &mut [u8]| {
                    for copy in copies {
                        let n = copy.bytes as usize;
                        let bytes = match copy.source {
                            StateAt::Ring(at) => active[at as usize..at as usize + n].to_vec(),
                            StateAt::Mark(at) => marks[at as usize..at as usize + n].to_vec(),
                        };
                        match copy.destination {
                            StateAt::Ring(at) => active[at as usize..at as usize + n].copy_from_slice(&bytes),
                            StateAt::Mark(at) => marks[at as usize..at as usize + n].copy_from_slice(&bytes),
                        }
                    }
                };
                for frontier in [1u64, 4, 5, 6, 63, 64, 65, 200, 1000] {
                    let mut active = vec![0xA5u8; state.active_bytes() as usize];
                    let mut marks = vec![0x5Au8; 2 * state.mark_bytes() as usize];
                    prefill(&mut active, 0, frontier);
                    apply(&state.capture(0, frontier, 1).unwrap(), &mut active, &mut marks);
                    apply(&state.restore(2, frontier, 1).unwrap(), &mut active, &mut marks);
                    let mut fresh = vec![0x33u8; state.active_bytes() as usize];
                    prefill(&mut fresh, 2, frontier);
                    for (index, _) in state.sliding.iter().enumerate() {
                        for run in state.ring.visible(frontier) {
                            let at = (state.ring_offset(index, 2) + run.slot * state.row_bytes) as usize;
                            let n = (run.rows * state.row_bytes) as usize;
                            assert_eq!(active[at..at + n], fresh[at..at + n], "frontier {frontier}");
                        }
                    }
                    // Sequence 1 is never touched by another sequence's restore.
                    for index in 0..state.sliding.len() {
                        assert!(active[state.ring_offset(index, 1) as usize..state.ring_offset(index, 2) as usize]
                            .iter().all(|b| *b == 0xA5));
                    }
                }
                assert!(state.capture(3, 10, 0).is_err());
            }
        }
    }

    /// The kernels' order on the host: a step's attention reads keys at or past
    /// its first position from the step's records and older in-window keys from
    /// ring slot `k % rows`; then the commit writes each row at `p % rows`,
    /// later rows of the step winning a shared slot. Prefill units of any
    /// length (longer than the ring included) read exactly the keys a fresh
    /// full-context computation reads, and leave the last `window` positions
    /// in the ring; a verify step past the frontier never disturbs the window.
    #[test]
    fn any_unit_length_reads_the_right_keys_and_leaves_the_window() {
        let cfg = MuseSparkConfig::from_hf(&crate::plan::testing::muse_spark_config()).unwrap();
        let ring = swa_ring(&cfg).unwrap();
        let (window, rows) = (ring.window as i64, ring.rows as i64);
        assert_eq!((window, rows), (2048, 2112));
        for units in [vec![1i64; 3], vec![64, 64, 5000], vec![2752; 4], vec![4096, 1, 4096], vec![7, 2111, 2112, 2113]] {
            let mut slots = vec![-1i64; rows as usize];
            let mut start = 0i64;
            for len in units {
                for p in start..start + len {
                    for k in (p - window + 1).max(0)..=p {
                        let key = if k >= start { k } else { slots[(k % rows) as usize] };
                        assert_eq!(key, k, "unit at {start}+{len}: row {p} reads key {k}");
                    }
                }
                // Commit: later rows of the step win a shared slot.
                for p in start..start + len {
                    if p + rows >= start + len { slots[(p % rows) as usize] = p; }
                }
                start += len;
                for k in (start - window).max(0)..start {
                    assert_eq!(slots[(k % rows) as usize], k, "window after {start}");
                }
                // A verify step (<= the ring step) written past the frontier leaves the window intact.
                let mut proposal = slots.clone();
                for p in start..start + SWA_RING_STEP as i64 { proposal[(p % rows) as usize] = -7; }
                for k in (start - window).max(0)..start {
                    assert_eq!(proposal[(k % rows) as usize], k);
                }
            }
        }
    }

}
