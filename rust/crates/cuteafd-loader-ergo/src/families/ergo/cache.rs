//! Ergo KV cache and append-only SWA-512 ring storage.
//!
//! Full NoPE layers page complete K|V records into the shared pool (`page=64`);
//! SWA-512 sliding layers keep per-sequence rings (`ring=576`, `window=512`, `step=64`).
use super::{ErgoAttention, ErgoConfig};
use cuteafd_loader_placement::{serving_capacity::CacheGeometryError, serving_capacity::FamilyCacheGeometry, serving_capacity::KvPlacement, serving_capacity::RankCacheGeometry};
use cuteafd_core::{BmsStaging, GqaRowKvLayout, GqaRowServingLayout};

/// Full and sliding KV record layouts. Ergo defaults both to `i8` (`2144/1072` B/tok).
pub use cuteafd_loader_placement::{family_options::ErgoKvFormats, family_options::ERGO_DEFAULT_KV as DEFAULT_KV};

pub const PAGE_ROWS: u64 = 64;
/// Per-sequence SWA rollback tail (`512 + 64 = 576` ring rows in `ergo_attention.py`).
/// Intentionally decoupled from multi-sequence batch `lane::MAX_DECODE_ROWS` (`128`).
pub const SWA_RING_STEP: u64 = 64;

pub fn swa_ring(cfg: &ErgoConfig) -> Result<cuteafd_core::prefix::AppendRing, CacheGeometryError> {
    cuteafd_core::prefix::swa_ring(cfg.window as u64, SWA_RING_STEP, PAGE_ROWS)
        .ok_or_else(|| invalid("sliding ring geometry"))
}

fn invalid(what: &'static str) -> CacheGeometryError {
    CacheGeometryError::Unsupported {
        family: "ergo",
        what,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ErgoCacheLayout {
    pub ranks: usize,
    pub full_format: GqaRowServingLayout,
    pub sliding_format: GqaRowServingLayout,
    pub record_bytes: u64,
    pub sliding_record_bytes: u64,
    /// One physical layer page. Ordinary pages hold only the token records.
    /// BMS pages also carry trailing block headers.
    pub page_bytes: usize,
    /// Admitted full-attention open pages, separate from the SWA rings.
    pub staging: Option<BmsStaging>,
    /// SWA and open-page payload across all ranks, excluding per-rank bookkeeping.
    pub total_mark_bytes: u64,
    pub ring: cuteafd_core::prefix::AppendRing,
    pub geometry: FamilyCacheGeometry,
}

impl ErgoCacheLayout {
    pub fn new(cfg: &ErgoConfig, ranks: usize) -> Result<Self, CacheGeometryError> {
        Self::with_formats(cfg, ranks, DEFAULT_KV, DEFAULT_KV)
    }

    pub fn with_format(
        cfg: &ErgoConfig,
        ranks: usize,
        format: GqaRowKvLayout,
    ) -> Result<Self, CacheGeometryError> {
        Self::with_formats(cfg, ranks, format.into(), format.into())
    }

    pub fn with_formats(
        cfg: &ErgoConfig,
        ranks: usize,
        full_format: GqaRowServingLayout,
        sliding_format: GqaRowServingLayout,
    ) -> Result<Self, CacheGeometryError> {
        if ErgoKvFormats::native_label(full_format).is_none() {
            return Err(invalid("full-attention records support only bf16, fp8, i8"));
        }
        Self::storage(cfg, ranks, full_format, sliding_format, None)
    }

    /// Storage for the TP1 exact-row writer and prefix cache only. This does
    /// not admit a deployment. Placement and launch must use `with_formats`
    /// until the native writer, seals and reader have qualified together.
    pub fn for_bms_writer(
        cfg: &ErgoConfig,
        full_format: GqaRowServingLayout,
        sliding_format: GqaRowServingLayout,
        slots: usize,
        decode_rows: usize,
    ) -> Result<Self, CacheGeometryError> {
        let layout = full_format.bms_layout().filter(|v| !v.rotated())
            .ok_or_else(|| invalid("expected unrotated BMS full-attention pages"))?;
        if (cfg.heads, cfg.kv_heads, cfg.head_dim) != (64, 8, 128)
            || cfg.attention.len() != cfg.layers || cfg.full_layers() == 0
            || !(1..=64).contains(&slots) || decode_rows == 0
        {
            return Err(invalid("unsupported Ergo TP1 BMS writer geometry"));
        }
        let channels = layout.channels(cfg.kv_heads, cfg.head_dim, cfg.head_dim);
        let bank = BmsStaging::new(slots, cfg.full_layers(), channels, decode_rows)
            .map_err(|error| match error {
                cuteafd_core::BmsError::Overflow { .. } => CacheGeometryError::Overflow("Ergo open-page staging"),
                cuteafd_core::BmsError::DecodeRows(_) => invalid("Ergo BMS decode rows exceed the 64-row seal"),
                _ => invalid("invalid Ergo open-page staging"),
            })?;
        Self::storage(cfg, 1, full_format, sliding_format, Some(bank))
    }

    fn storage(
        cfg: &ErgoConfig,
        ranks: usize,
        full_format: GqaRowServingLayout,
        sliding_format: GqaRowServingLayout,
        staging: Option<BmsStaging>,
    ) -> Result<Self, CacheGeometryError> {
        if ErgoKvFormats::native_label(sliding_format).is_none() {
            return Err(invalid("sliding-window records support only bf16, fp8, i8"));
        }
        if ![1, 2].contains(&ranks) || cfg.kv_heads % ranks != 0 {
            return Err(invalid("one GPU or a head-split pair over whole KV heads"));
        }
        if (full_format.integer().is_some() || sliding_format.integer().is_some())
            && (cfg.head_dim == 0 || cfg.head_dim % cuteafd_core::KV_INT_GROUP != 0)
        {
            return Err(invalid("integer KV heads require whole 64-dimension groups"));
        }
        let record_bytes = full_format.record_bytes(cfg.kv_heads / ranks, cfg.head_dim) as u64;
        let sliding_record_bytes = sliding_format.record_bytes(cfg.kv_heads / ranks, cfg.head_dim) as u64;
        if record_bytes % 16 != 0 || sliding_record_bytes % 16 != 0 {
            return Err(invalid("KV record must be 16-byte aligned"));
        }
        let ring = swa_ring(cfg)?;
        if cfg.layers != cfg.attention.len() {
            return Err(invalid("Ergo attention layer count differs from configuration"));
        }
        let full = cfg.full_layers() as u64;
        let sliding = cfg.sliding_layers() as u64;
        let overflow = || CacheGeometryError::Overflow("Ergo cache storage");
        let page_bytes = if staging.is_some() {
            full_format.page_bytes(cfg.kv_heads / ranks, cfg.head_dim, PAGE_ROWS as usize)
        } else {
            (record_bytes as usize).checked_mul(PAGE_ROWS as usize).ok_or_else(overflow)?
        };
        let unit = full.checked_mul(page_bytes as u64).ok_or_else(overflow)?;
        let open_bytes = staging.map(|bank| bank.slot_bytes()).transpose()
            .map_err(|_| overflow())?.unwrap_or(0) as u64;
        let rings = sliding
            .checked_mul(ring.rows)
            .and_then(|b| b.checked_mul(sliding_record_bytes))
            .ok_or_else(overflow)?;
        let marks = sliding
            .checked_mul(cfg.window as u64)
            .and_then(|b| b.checked_mul(sliding_record_bytes))
            .ok_or_else(overflow)?;
        let marks = marks.checked_add(open_bytes).ok_or_else(overflow)?;
        let rank = RankCacheGeometry {
            persistent_unit_bytes: unit,
            active_state_per_sequence_bytes: rings.checked_add(open_bytes).and_then(|v| v.checked_add(16)).ok_or_else(overflow)?,
            retained_mark_bytes: marks.checked_add(16).ok_or_else(overflow)?,
            ..Default::default()
        };
        Ok(Self {
            ranks,
            full_format,
            sliding_format,
            record_bytes,
            sliding_record_bytes,
            page_bytes,
            staging,
            total_mark_bytes: marks.checked_mul(ranks as u64).ok_or_else(overflow)?,
            ring,
            geometry: FamilyCacheGeometry {
                logical_unit_rows: PAGE_ROWS,
                placement: if ranks == 1 {
                    KvPlacement::SingleDevice
                } else {
                    KvPlacement::PartitionedHeads
                },
                ranks: vec![rank; ranks],
            },
        })
    }

    pub fn prefix_identity(&self, cfg: &ErgoConfig) -> cuteafd_core::PrefixIdentity {
        let full = cuteafd_core::KvRecords::gqa_serving_rows(self.full_format, cfg.kv_heads, cfg.head_dim);
        let sliding = cuteafd_core::KvRecords::gqa_serving_rows(self.sliding_format, cfg.kv_heads, cfg.head_dim);
        let identity = cuteafd_core::PrefixIdentity::new("ergo_swa_windows_v1", full)
            .with_split(self.geometry.kv_split());
        if full != sliding {
            identity.with_swa(sliding)
        } else {
            identity
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ErgoStateLayout {
    pub ring: cuteafd_core::prefix::AppendRing,
    pub row_bytes: u64,
    pub sliding: Vec<usize>,
    pub sequences: u64,
    pub staging: Option<BmsStaging>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateAt {
    Ring(u64),
    Mark(u64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateCopy {
    pub source: StateAt,
    pub destination: StateAt,
    pub bytes: u64,
}

impl ErgoStateLayout {
    pub fn new(
        cfg: &ErgoConfig,
        cache: &ErgoCacheLayout,
        sequences: u64,
    ) -> Result<Self, CacheGeometryError> {
        if sequences == 0 {
            return Err(invalid("no sequence slots"));
        }
        match (cache.full_format.bms_layout(), cache.staging) {
            (Some(_), None) => return Err(invalid("Ergo BMS full-attention format requires open-page staging")),
            (None, Some(_)) => return Err(invalid("Ergo ordinary full-attention format cannot use open-page staging")),
            (Some(format), Some(bank)) => {
                if cache.ranks != 1 || format.rotated()
                    || bank.channels != format.channels(cfg.kv_heads, cfg.head_dim, cfg.head_dim)
                {
                    return Err(invalid("Ergo staging does not match the TP1 BMS writer format"));
                }
                if bank.slots as u64 != sequences || bank.layers != cfg.full_layers() {
                    return Err(invalid("Ergo open pages differ from admitted slots or layers"));
                }
            }
            (None, None) => {}
        }
        let sliding = cfg
            .attention
            .iter()
            .enumerate()
            .filter_map(|(layer, kind)| (*kind == ErgoAttention::Sliding).then_some(layer))
            .collect();
        let layout = Self {
            ring: cache.ring,
            row_bytes: cache.sliding_record_bytes,
            sliding,
            sequences,
            staging: cache.staging,
        };
        layout.active_bytes()?;
        if layout.mark_bytes()?.checked_mul(cache.ranks as u64) != Some(cache.total_mark_bytes) {
            return Err(invalid("Ergo mark size differs from admitted layout"));
        }
        Ok(layout)
    }

    fn ring_bytes(&self) -> Result<u64, CacheGeometryError> {
        self.ring
            .rows
            .checked_mul(self.row_bytes)
            .ok_or(CacheGeometryError::Overflow("Ergo sliding ring"))
    }

    /// SWA ring allocation only. The named BMS owner charges its own staging.
    pub fn active_bytes(&self) -> Result<u64, CacheGeometryError> {
        let ring = self.ring_bytes()?;
        (self.sliding.len() as u64)
            .checked_mul(self.sequences)
            .and_then(|rings| rings.checked_mul(ring))
            .ok_or(CacheGeometryError::Overflow("Ergo active sliding rings"))
    }

    pub fn mark_bytes(&self) -> Result<u64, CacheGeometryError> {
        let open = self.staging.map(|bank| bank.slot_bytes()).transpose()
            .map_err(|_| CacheGeometryError::Overflow("Ergo open-page mark"))?.unwrap_or(0);
        self.sliding_mark_bytes()?.checked_add(open as u64)
            .ok_or(CacheGeometryError::Overflow("Ergo positional mark"))
    }

    pub fn sliding_mark_bytes(&self) -> Result<u64, CacheGeometryError> {
        (self.sliding.len() as u64)
            .checked_mul(self.ring.window)
            .and_then(|rows| rows.checked_mul(self.row_bytes))
            .ok_or(CacheGeometryError::Overflow("Ergo sliding marks"))
    }

    pub fn ring_offset(&self, sliding: usize, sequence: u64) -> Result<u64, CacheGeometryError> {
        let ring = self.ring_bytes()?;
        (sliding as u64)
            .checked_mul(self.sequences)
            .and_then(|base| base.checked_add(sequence))
            .and_then(|index| index.checked_mul(ring))
            .ok_or(CacheGeometryError::Overflow("Ergo sliding ring offset"))
    }

    pub fn capture(
        &self,
        sequence: u64,
        frontier: u64,
        slot: u64,
    ) -> Result<Vec<StateCopy>, CacheGeometryError> {
        self.copies(sequence, frontier, slot, false)
    }

    pub fn restore(
        &self,
        sequence: u64,
        frontier: u64,
        slot: u64,
    ) -> Result<Vec<StateCopy>, CacheGeometryError> {
        self.copies(sequence, frontier, slot, true)
    }

    fn copies(
        &self,
        sequence: u64,
        frontier: u64,
        slot: u64,
        restore: bool,
    ) -> Result<Vec<StateCopy>, CacheGeometryError> {
        if sequence >= self.sequences {
            return Err(invalid("sequence slot outside the admitted rings"));
        }
        let overflow = || CacheGeometryError::Overflow("Ergo mark copy");
        let mark_bytes = self.mark_bytes()?;
        let base = slot.checked_mul(mark_bytes).ok_or_else(overflow)?;
        base.checked_add(mark_bytes).ok_or_else(overflow)?;
        let mut copies = Vec::new();
        for index in 0..self.sliding.len() {
            let ring = self.ring_offset(index, sequence)?;
            let layer_mark = (index as u64)
                .checked_mul(self.ring.window)
                .and_then(|rows| rows.checked_mul(self.row_bytes))
                .ok_or_else(overflow)?;
            let mark = base.checked_add(layer_mark).ok_or_else(overflow)?;
            for run in self.ring.visible(frontier) {
                let ring_delta = run
                    .slot
                    .checked_mul(self.row_bytes)
                    .ok_or_else(overflow)?;
                let mark_delta = run
                    .offset
                    .checked_mul(self.row_bytes)
                    .ok_or_else(overflow)?;
                let bytes = run
                    .rows
                    .checked_mul(self.row_bytes)
                    .ok_or_else(overflow)?;
                let at_ring = StateAt::Ring(ring.checked_add(ring_delta).ok_or_else(overflow)?);
                let at_mark = StateAt::Mark(mark.checked_add(mark_delta).ok_or_else(overflow)?);
                copies.push(if restore {
                    StateCopy {
                        source: at_mark,
                        destination: at_ring,
                        bytes,
                    }
                } else {
                    StateCopy {
                        source: at_ring,
                        destination: at_mark,
                        bytes,
                    }
                });
            }
        }
        Ok(copies)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_record_bytes_and_swa_ring_match_contract() {
        let cfg = ErgoConfig::from_hf(&crate::plan::testing::ergo_config()).unwrap();
        assert_eq!(swa_ring(&cfg).unwrap().rows, 576);
        assert_eq!(swa_ring(&cfg).unwrap().window, 512);
        for (ranks, format, expected) in [
            (1, GqaRowServingLayout::Bf16, 4096),
            (2, GqaRowServingLayout::Bf16, 2048),
            (1, GqaRowServingLayout::Fp8, 2112),
            (2, GqaRowServingLayout::Fp8, 1056),
            (1, GqaRowServingLayout::I8, 2144),
            (2, GqaRowServingLayout::I8, 1072),
        ] {
            let cache = ErgoCacheLayout::with_formats(&cfg, ranks, format, format).unwrap();
            assert_eq!(cache.record_bytes, expected, "ranks={ranks} {format:?}");
            assert_eq!(cache.sliding_record_bytes, expected, "ranks={ranks} {format:?}");
            assert_eq!(cache.geometry.ranks[0].persistent_unit_bytes, 16 * 64 * expected);
            let state = ErgoStateLayout::new(&cfg, &cache, 2).unwrap();
            assert_eq!(state.active_bytes().unwrap(), 48 * 2 * 576 * expected);
            assert_eq!(state.mark_bytes().unwrap(), 48 * 512 * expected);
            let mixed = ErgoCacheLayout::with_formats(&cfg, ranks, DEFAULT_KV, format).unwrap();
            assert_eq!(mixed.total_mark_bytes, state.mark_bytes().unwrap() * ranks as u64);
        }
        let cache = ErgoCacheLayout::with_formats(
            &cfg,
            2,
            GqaRowServingLayout::Fp8,
            GqaRowServingLayout::Fp8,
        )
        .unwrap();
        assert!(matches!(
            ErgoStateLayout::new(&cfg, &cache, 1_152_921_504_606_846_977),
            Err(CacheGeometryError::Overflow(_))
        ));
        let mut mutated = ErgoStateLayout::new(&cfg, &cache, 2).unwrap();
        mutated.sequences = 1_152_921_504_606_846_977;
        assert!(matches!(
            mutated.active_bytes(),
            Err(CacheGeometryError::Overflow(_))
        ));
        assert!(matches!(
            mutated.ring_offset(1, 0),
            Err(CacheGeometryError::Overflow(_))
        ));
        let good = ErgoStateLayout::new(&cfg, &cache, 2).unwrap();
        let boundary_slot = u64::MAX / good.mark_bytes().unwrap();
        assert!(matches!(
            good.capture(0, 64, boundary_slot),
            Err(CacheGeometryError::Overflow(_))
        ));
        assert!(matches!(
            good.restore(0, 64, boundary_slot),
            Err(CacheGeometryError::Overflow(_))
        ));
        assert!(good.capture(0, 64, boundary_slot - 1).is_ok());
        assert_eq!(DEFAULT_KV, GqaRowServingLayout::I8);
        assert_eq!(
            ErgoKvFormats::resolve(ErgoKvFormats::DEFAULT, None, None).unwrap(),
            ErgoKvFormats {
                full: GqaRowServingLayout::I8,
                sliding: GqaRowServingLayout::I8,
            }
        );
        assert_eq!(
            ErgoKvFormats::resolve(
                ErgoKvFormats::DEFAULT,
                Some(cuteafd_core::GqaKvFormat::uniform(cuteafd_core::KvPrecision::Fp8)),
                Some(cuteafd_core::KvPrecision::Bf16),
            )
            .unwrap(),
            ErgoKvFormats {
                full: GqaRowServingLayout::Fp8,
                sliding: GqaRowServingLayout::Bf16,
            }
        );
        let default_cache = ErgoCacheLayout::new(&cfg, 1).unwrap();
        assert_eq!(
            (default_cache.full_format, default_cache.sliding_format, default_cache.record_bytes, default_cache.sliding_record_bytes),
            (GqaRowServingLayout::I8, GqaRowServingLayout::I8, 2144, 2144)
        );
        for bad in [
            cuteafd_core::GqaKvFormat::uniform(cuteafd_core::KvPrecision::I4),
            cuteafd_core::GqaKvFormat {
                k: cuteafd_core::KvPrecision::I8,
                v: cuteafd_core::KvPrecision::I4,
            },
        ] {
            assert!(ErgoKvFormats::resolve(ErgoKvFormats::DEFAULT, Some(bad), None).is_err());
        }
        assert!(
            ErgoKvFormats::resolve(ErgoKvFormats::DEFAULT, None, Some(cuteafd_core::KvPrecision::I4))
                .is_err()
        );
    }

    #[test]
    fn exact_writer_charges_open_pages_and_marks_separately() {
        use GqaRowServingLayout::*;
        let cfg = ErgoConfig::from_hf(&crate::plan::testing::ergo_config()).unwrap();
        let ordinary = ErgoCacheLayout::new(&cfg, 1).unwrap();
        let slots = 3;
        let writer = |format, sliding, slots, rows| ErgoCacheLayout::for_bms_writer(&cfg, format, sliding, slots, rows);
        for (format, channels) in [(I4m, 2048), (I8I4m, 1024)] {
            let cache = writer(format, I8, slots, 64).unwrap();
            let state = ErgoStateLayout::new(&cfg, &cache, slots as u64).unwrap();
            let rank = &cache.geometry.ranks[0];
            let open = cfg.full_layers() as u64 * PAGE_ROWS * channels * 2;
            let swa_row = cfg.sliding_layers() as u64 * cache.sliding_record_bytes;
            let mark = swa_row * cfg.window as u64 + open;
            assert_eq!(state.staging.unwrap().owner().unwrap().bytes, slots as u64 * open);
            assert_eq!(state.mark_bytes().unwrap(), mark);
            assert_eq!(cache.total_mark_bytes, mark * cache.ranks as u64);
            assert_eq!(rank.retained_mark_bytes, mark + 16);
            assert_eq!(rank.active_state_per_sequence_bytes, swa_row * cache.ring.rows + open + 16);
            let page = cuteafd_core::BmsPageLayout::gqa_rows(format.bms_layout().unwrap(),
                cfg.kv_heads, cfg.head_dim, cfg.head_dim, PAGE_ROWS as usize);
            assert_eq!(rank.persistent_unit_bytes, cfg.full_layers() as u64 * page.stride() as u64);
            assert_ne!(cache.prefix_identity(&cfg), ordinary.prefix_identity(&cfg));
            let mismatch = |layout: &ErgoCacheLayout, n| ErgoStateLayout::new(&cfg, layout, n).unwrap_err().to_string();
            assert!(mismatch(&cache, slots as u64 + 1).contains("slots or layers"));
            let mut missing = cache.clone();
            missing.staging = None;
            assert!(mismatch(&missing, slots as u64).contains("requires open-page staging"));
            let mut unexpected = ordinary.clone();
            unexpected.staging = cache.staging;
            assert!(mismatch(&unexpected, slots as u64).contains("cannot use open-page staging"));
            let mut wrong = cache.clone();
            wrong.staging.as_mut().unwrap().channels /= 2;
            assert!(mismatch(&wrong, slots as u64).contains("TP1 BMS writer format"));
            assert!(writer(format, I4m, slots, 64).is_err());
            assert!(writer(format, I8, slots, 65).unwrap_err().to_string().contains("64-row seal"));
            assert!(writer(format, I8, 0, 64).is_err());
        }
        for format in [Bf16, I8, I4, I8I4, I4mr, I8I4mr] {
            assert!(writer(format, I8, 3, 64).is_err());
        }
    }

    #[test]
    fn four_bit_records_cannot_bypass_native_admission_through_typed_layouts() {
        use GqaRowServingLayout::{I4, I4m, I4mr, I8I4, I8I4m, I8I4mr};
        use super::super::lane::LanePlanes;

        let cfg = ErgoConfig::from_hf(&crate::plan::testing::ergo_config()).unwrap();
        for bad in [I4, I8I4, I4m, I8I4m, I4mr, I8I4mr] {
            for (full, sliding) in [(bad, DEFAULT_KV), (DEFAULT_KV, bad)] {
                let formats = ErgoKvFormats { full, sliding };
                assert!(ErgoKvFormats::resolve(formats, None, None).is_err(), "{formats:?}");
                for ranks in [1, 2] {
                    let err = ErgoCacheLayout::with_formats(&cfg, ranks, full, sliding).unwrap_err();
                    assert!(err.to_string().contains("bf16, fp8, i8"), "{formats:?}: {err}");
                }
            }
            let err = LanePlanes::with_sliding_format(&cfg, 1, 4096, 3, bad).unwrap_err();
            assert!(err.to_string().contains("bf16, fp8, i8"), "{bad:?}: {err}");
        }
    }

    #[test]
    fn swa_ring_step_remains_64_when_max_decode_rows_is_128() {
        let cfg = ErgoConfig::from_hf(&crate::plan::testing::ergo_config()).unwrap();
        let ring = swa_ring(&cfg).unwrap();
        assert_eq!(super::super::lane::MAX_DECODE_ROWS, 128);
        assert_eq!((SWA_RING_STEP, ring.window, ring.step, ring.rows), (64, 512, 64, 576));
    }
}
