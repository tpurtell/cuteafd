//! Target-owned full pages, SWA append rings, and BF16 short-convolution history.
use super::{Config, Layer};
use crate::serving_capacity::{
    CacheGeometryError, FamilyCacheGeometry, KvPlacement, RankCacheGeometry,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{BmsStaging, GqaKvFormat, GqaRowServingLayout, KvPrecision, PhysicalKvLayout};
use cuteafd_ffi::lfm3::BmsFullLayout;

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

/// Offline CPU plan for the eventual native BMS owner. This does not change
/// public admission; `cache_geometry` still refuses BMS until the runtime
/// allocates and retires these same extents and preserves exact marks.
#[derive(Debug, Clone, Copy)]
pub struct BmsFullPlan {
    pub layout: BmsFullLayout,
    /// Per rank: sum of all full layers' page strides.
    pub page_bytes: usize,
    /// Slot-major BF16 open pages, full layers only.
    pub staging: BmsStaging,
}

impl BmsFullPlan {
    /// BF16 elements between corresponding layers of successive slots, as
    /// required by the native writer's int64 staging_slot_stride scalar.
    pub fn staging_slot_stride(self) -> Result<i64> {
        Ok(i64::try_from(self.staging.slot_bytes()? / 2)?)
    }

    /// Offset and total bytes of a positional mark including all open pages.
    pub fn mark_extent(self, base_bytes: usize) -> Result<(usize, usize)> {
        self.staging.mark_segment().extend(base_bytes).context("LFM3 BMS mark overflow")
    }
}

impl Config {
    pub fn bms_full_plan(
        &self,
        layout: GqaRowServingLayout,
        ranks: usize,
        slots: usize,
        decode_rows: usize,
    ) -> Result<BmsFullPlan> {
        ensure!(
            self.num_key_value_heads == cuteafd_ffi::lfm3::FULL_KV_HEADS
                && self.head_dim == cuteafd_ffi::lfm3::HEAD_DIM,
            "unsupported LFM3 BMS head geometry"
        );
        let layout = BmsFullLayout::new(layout, ranks)?;
        let layers = self.layer_types.iter().filter(|&&layer| layer == Layer::FullAttention).count();
        ensure!(layers > 0 && slots > 0 && decode_rows > 0, "empty LFM3 BMS plan");
        let page_bytes = layout.page.stride().checked_mul(layers).context("LFM3 BMS page bytes overflow")?;
        let staging = BmsStaging::new(slots, layers, layout.channels, decode_rows)?;
        Ok(BmsFullPlan { layout, page_bytes, staging })
    }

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
