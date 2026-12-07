//! Target-owned full pages, SWA append rings, and BF16 short-convolution history.
use super::{Config, Layer};
use crate::serving_capacity::{
    CacheGeometryError, FamilyCacheGeometry, KvPlacement, RankCacheGeometry,
};
use cuteafd_core::{GqaKvFormat, GqaRowServingLayout, KvPrecision, PhysicalKvLayout};

pub const PAGE_ROWS: u64 = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvFormats {
    pub full: GqaRowServingLayout,
    sliding: GqaRowServingLayout,
}

impl Default for KvFormats {
    fn default() -> Self {
        Self {
            full: GqaRowServingLayout::Fp8,
            sliding: GqaRowServingLayout::Fp8,
        }
    }
}

impl KvFormats {
    pub fn resolve(
        full: Option<GqaKvFormat>,
        sliding: Option<KvPrecision>,
    ) -> Result<Self, cuteafd_core::KvFormatError> {
        if sliding == Some(KvPrecision::I4) {
            return Err(cuteafd_core::KvFormatError::Unsupported {
                cache: "LFM3 SWA_KV_CACHE (windowed)",
                choice: "i4".into(),
                supported: "bf16, fp8, i8",
            });
        }
        let defaults = Self::default();
        Ok(Self {
            full: full
                .map(GqaRowServingLayout::resolve)
                .transpose()?
                .unwrap_or(defaults.full),
            sliding: sliding
                .map(|precision| GqaRowServingLayout::resolve(GqaKvFormat::uniform(precision)))
                .transpose()?
                .unwrap_or(defaults.sliding),
        })
    }
    pub fn sliding(self) -> GqaRowServingLayout {
        self.sliding
    }
}

impl Config {
    /// Whole GQA heads and whole convolution channels per RTX rank. Each live
    /// slot needs an append ring; the retained mark stores only its visible
    /// rows. The convolution state contains B*x, before applying the 7 taps.
    pub fn cache_geometry(
        &self,
        formats: KvFormats,
        ranks: usize,
        step: u64,
    ) -> Result<FamilyCacheGeometry, CacheGeometryError> {
        if !matches!(ranks, 1 | 2)
            || self.num_key_value_heads % ranks != 0
            || self.hidden_size % ranks != 0
        {
            return Err(CacheGeometryError::Unsupported {
                family: "lfm3",
                what: "requires one or two RTX ranks with balanced heads and channels",
            });
        }
        if formats.full.bms_layout().is_some() {
            return Err(CacheGeometryError::Unsupported {
                family: "lfm3",
                what: "BMS pages require a page-strided writer, sealer and prefix staging (#413)",
            });
        }
        let overflow = || CacheGeometryError::Overflow("LFM3 cache bytes");
        let count = |kind| {
            self.layer_types
                .iter()
                .filter(|&&layer| layer == kind)
                .count() as u64
        };
        let heads = self.num_key_value_heads / ranks;
        let row = |layout: GqaRowServingLayout| layout.record_bytes(heads, self.head_dim) as u64;
        let conv = count(Layer::Conv)
            .checked_mul(self.conv_width as u64)
            .and_then(|n| n.checked_mul((self.hidden_size / ranks) as u64))
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(overflow)?;
        let full = count(Layer::FullAttention)
            .checked_mul(row(formats.full))
            .ok_or_else(overflow)?;
        let sliding = count(Layer::SlidingAttention)
            .checked_mul(row(formats.sliding))
            .ok_or_else(overflow)?;
        let ring = cuteafd_core::prefix::swa_ring(self.sliding_window as u64, step, PAGE_ROWS)
            .ok_or_else(overflow)?;
        let ring_and_conv = |rows| {
            sliding
                .checked_mul(rows)
                .and_then(|v| v.checked_add(conv))
                .ok_or_else(overflow)
        };
        let rank = RankCacheGeometry {
            persistent_unit_bytes: full.checked_mul(PAGE_ROWS).ok_or_else(overflow)?,
            active_state_per_sequence_bytes: ring_and_conv(ring.rows)?,
            retained_mark_bytes: ring_and_conv(ring.window)?,
            ..Default::default()
        };
        Ok(FamilyCacheGeometry {
            logical_unit_rows: PAGE_ROWS,
            placement: if ranks == 1 {
                KvPlacement::SingleDevice
            } else {
                KvPlacement::PartitionedHeads
            },
            ranks: vec![rank; ranks],
        })
    }
}
