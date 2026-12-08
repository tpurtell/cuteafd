//! Ergo KV cache and append-only SWA-512 ring storage.
//!
//! Full NoPE layers page complete K|V records into the shared pool (`page=64`);
//! SWA-512 sliding layers keep per-sequence rings (`ring=576`, `window=512`, `step=64`).
use super::{ErgoAttention, ErgoConfig};
use crate::serving_capacity::{CacheGeometryError, FamilyCacheGeometry, KvPlacement, RankCacheGeometry};
use cuteafd_core::{GqaRowKvLayout, GqaRowServingLayout};

/// Full and sliding KV record layouts. Ergo defaults both to `fp8` (`2112/1056` B/tok).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ErgoKvFormats {
    pub full: GqaRowServingLayout,
    pub sliding: GqaRowServingLayout,
}

impl From<GqaRowKvLayout> for ErgoKvFormats {
    fn from(format: GqaRowKvLayout) -> Self {
        Self {
            full: format.into(),
            sliding: format.into(),
        }
    }
}

impl ErgoKvFormats {
    pub const DEFAULT: Self = Self {
        full: DEFAULT_KV,
        sliding: DEFAULT_KV,
    };

    pub fn resolve(
        defaults: Self,
        full: Option<cuteafd_core::GqaKvFormat>,
        sliding: Option<cuteafd_core::KvPrecision>,
    ) -> Result<Self, cuteafd_core::KvFormatError> {
        use cuteafd_core::{GqaKvFormat, PhysicalKvLayout};
        let full = full
            .map(GqaRowServingLayout::resolve)
            .transpose()?
            .unwrap_or(defaults.full);
        let sliding = sliding
            .map(|p| GqaRowServingLayout::resolve(GqaKvFormat::uniform(p)))
            .transpose()?
            .unwrap_or(defaults.sliding);
        if matches!(full, GqaRowServingLayout::I4 | GqaRowServingLayout::I8I4) {
            return Err(cuteafd_core::KvFormatError::Unsupported {
                cache: "Ergo full GQA",
                choice: full.label().into(),
                supported: "bf16, fp8, i8",
            });
        }
        if matches!(sliding, GqaRowServingLayout::I4 | GqaRowServingLayout::I8I4) {
            return Err(cuteafd_core::KvFormatError::Unsupported {
                cache: "Ergo SWA (windowed)",
                choice: sliding.label().into(),
                supported: "bf16, fp8, i8",
            });
        }
        Ok(Self { full, sliding })
    }
}

impl Default for ErgoKvFormats {
    fn default() -> Self {
        Self::DEFAULT
    }
}

pub const PAGE_ROWS: u64 = 64;
/// Per-sequence SWA rollback tail (`512 + 64 = 576` ring rows in `ergo_attention.py`).
/// Intentionally decoupled from multi-sequence batch `lane::MAX_DECODE_ROWS` (`128`).
pub const SWA_RING_STEP: u64 = 64;
pub const DEFAULT_KV: GqaRowServingLayout = GqaRowServingLayout::Fp8;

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
        if matches!(full_format, GqaRowServingLayout::I4 | GqaRowServingLayout::I8I4) {
            return Err(invalid("full-attention records may not contain i4"));
        }
        if matches!(sliding_format, GqaRowServingLayout::I4 | GqaRowServingLayout::I8I4) {
            return Err(invalid("sliding-window records may not contain i4"));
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
        let full = cfg
            .attention
            .iter()
            .filter(|kind| **kind == ErgoAttention::Full)
            .count() as u64;
        let sliding = cfg.layers as u64 - full;
        let overflow = || CacheGeometryError::Overflow("Ergo cache storage");
        let unit = full
            .checked_mul(record_bytes)
            .and_then(|b| b.checked_mul(PAGE_ROWS))
            .ok_or_else(overflow)?;
        let rings = sliding
            .checked_mul(ring.rows)
            .and_then(|b| b.checked_mul(sliding_record_bytes))
            .ok_or_else(overflow)?;
        let marks = sliding
            .checked_mul(cfg.window as u64)
            .and_then(|b| b.checked_mul(sliding_record_bytes))
            .ok_or_else(overflow)?;
        let rank = RankCacheGeometry {
            persistent_unit_bytes: unit,
            active_state_per_sequence_bytes: rings + 16,
            retained_mark_bytes: marks + 16,
            ..Default::default()
        };
        Ok(Self {
            ranks,
            full_format,
            sliding_format,
            record_bytes,
            sliding_record_bytes,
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
        };
        layout.active_bytes()?;
        layout.mark_bytes()?;
        Ok(layout)
    }

    fn ring_bytes(&self) -> Result<u64, CacheGeometryError> {
        self.ring
            .rows
            .checked_mul(self.row_bytes)
            .ok_or(CacheGeometryError::Overflow("Ergo sliding ring"))
    }

    pub fn active_bytes(&self) -> Result<u64, CacheGeometryError> {
        let ring = self.ring_bytes()?;
        (self.sliding.len() as u64)
            .checked_mul(self.sequences)
            .and_then(|rings| rings.checked_mul(ring))
            .ok_or(CacheGeometryError::Overflow("Ergo active sliding rings"))
    }

    pub fn mark_bytes(&self) -> Result<u64, CacheGeometryError> {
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
        for bad in [GqaRowServingLayout::I4, GqaRowServingLayout::I8I4] {
            assert!(ErgoCacheLayout::with_formats(&cfg, 1, bad, GqaRowServingLayout::Fp8).is_err());
            assert!(ErgoCacheLayout::with_formats(&cfg, 2, GqaRowServingLayout::Fp8, bad).is_err());
        }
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
    fn swa_ring_step_remains_64_when_max_decode_rows_is_128() {
        let cfg = ErgoConfig::from_hf(&crate::plan::testing::ergo_config()).unwrap();
        let ring = swa_ring(&cfg).unwrap();
        assert_eq!(super::super::lane::MAX_DECODE_ROWS, 128);
        assert_eq!((SWA_RING_STEP, ring.window, ring.step, ring.rows), (64, 512, 64, 576));
    }
}
