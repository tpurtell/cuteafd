//! MiMo's Design B BMS pages (RFC #402) on one rank: the page layout of its full-attention
//! records, the open-page staging it charges and the segment its positional marks carry.
//! Startup admission, the planner and the engine all size BMS storage here, so plan and
//! runtime agree byte for byte. Sliding-window rings never hold BMS pages.
use super::{MimoAttention, MimoKvFormats, MimoV2Config};
use crate::serving_capacity::CacheGeometryError;
use cuteafd_core::serving_capacity::MemoryReservation;
use cuteafd_core::{BmsLaunchRows, BmsMarkSegment, BmsPageLayout, BmsStaging, GqaBmsKvLayout,
    KV_BMS_SEAL_ROWS};

/// Resolve the external MiMo prefill call span independently of unit/wave sizing.
/// The planner and engine bind the same checked value: no implicit unit override.
pub fn prefill_span_rows(rows: usize, unit_rows: usize) -> anyhow::Result<usize> {
    anyhow::ensure!(rows > 0 && rows >= unit_rows && rows <= 16384 && rows % KV_BMS_SEAL_ROWS == 0,
        "MiMo prefill span must be positive, page-aligned, at least one unit, and at most 16384 rows");
    Ok(rows)
}

/// Prepared MiMo call and commit banks, each packed as two i32s per sealed page.
/// Both banks are slices of one device allocation; each has its own pinned upload
/// mirror. A call seals at most one resumed partial page per request plus the
/// complete pages of its bounded span; commit seals at most one page per slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MimoSealBanks {
    pub prefill_bytes: u64,
    pub commit_bytes: u64,
}

impl MimoSealBanks {
    pub fn new(slots: usize, span: usize) -> Result<Self, CacheGeometryError> {
        if slots == 0 || span == 0 || prefill_span_rows(span, 1).is_err() {
            return Err(CacheGeometryError::Unsupported { family: "mimo_v2",
                what: "prepared BMS seal banks require positive request slots and an admitted prefill span" });
        }
        let bytes = |count: usize| count.checked_mul(cuteafd_core::KV_BMS_PREPARED_SEAL_ENTRY_BYTES)
            .and_then(|n| u64::try_from(n).ok())
            .ok_or(CacheGeometryError::Overflow("MiMo prepared BMS seal bank"));
        let entries = slots.checked_add(span / KV_BMS_SEAL_ROWS)
            .ok_or(CacheGeometryError::Overflow("MiMo prepared BMS seal bank"))?;
        let banks = Self { prefill_bytes: bytes(entries)?, commit_bytes: bytes(slots)? };
        banks.bytes()?;
        Ok(banks)
    }

    /// The device allocation size (and aggregate pinned mirror bytes per rank).
    pub fn bytes(self) -> Result<u64, CacheGeometryError> {
        self.prefill_bytes.checked_add(self.commit_bytes)
            .ok_or(CacheGeometryError::Overflow("MiMo prepared BMS seal banks"))
    }
}

/// The BMS geometry of one rank's full-attention pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MimoBmsRank {
    pub layout: GqaBmsKvLayout,
    /// One page of this rank's KV heads.
    pub page: BmsPageLayout,
    /// BF16 channels one token stages per BMS layer on this rank.
    pub channels: usize,
    /// This rank's full-attention KV heads and their key and value dims.
    pub kv_heads: usize,
    pub k_dim: usize,
    pub v_dim: usize,
    /// Full-attention (BMS) layers among the selected layers; every rank holds all of them.
    pub layers: usize,
}

impl MimoBmsRank {
    /// `share` is one rank's head-split config (the whole config on one rank); `None` unless the
    /// full-attention records are BMS pages.
    pub fn new(share: &MimoV2Config, kv: MimoKvFormats, layers: usize) -> Option<Self> {
        let layout = kv.full.bms_layout()?;
        let heads = share.full_kv_heads;
        let (k_dim, v_dim) = (share.head_dim, share.v_head_dim);
        Some(Self {
            layout,
            page: BmsPageLayout::gqa_rows(layout, heads, k_dim, v_dim, KV_BMS_SEAL_ROWS),
            channels: layout.channels(heads, k_dim, v_dim),
            kv_heads: heads,
            k_dim,
            v_dim,
            layers: share.attention.iter().take(layers).filter(|&&a| a == MimoAttention::Full).count(),
        })
    }

    /// Open-page staging of `slots` request slots (one per SWA ring) verifying at most
    /// `decode_rows` rows a step.
    pub fn staging(self, slots: usize, decode_rows: usize) -> Result<BmsStaging, CacheGeometryError> {
        BmsStaging::new(slots, self.layers, self.channels, decode_rows).map_err(overflow)
    }

    /// The open-page segment of this rank's share of a positional mark.
    pub const fn mark_segment(self) -> BmsMarkSegment { BmsMarkSegment { layers: self.layers, channels: self.channels } }

    /// This rank's mark: `base` family bytes, then the 16 B aligned open-page segment.
    pub fn mark_bytes(self, base: u64) -> Result<u64, CacheGeometryError> {
        let base = usize::try_from(base).map_err(|_| CacheGeometryError::Overflow("MiMo BMS mark"))?;
        let (_, bytes) = self.mark_segment().extend(base).ok_or(CacheGeometryError::Overflow("MiMo BMS mark"))?;
        u64::try_from(bytes).map_err(|_| CacheGeometryError::Overflow("MiMo BMS mark"))
    }

    /// The rank's named BMS owners: open-page staging, the seal list and the launch rows of the
    /// widest launch (`launch_rows`, at least the decode rows).
    pub fn owners(self, slots: usize, decode_rows: usize, launch_rows: usize, prefill_span_rows: usize)
        -> Result<Vec<MemoryReservation>, CacheGeometryError> {
        let launch = BmsLaunchRows { rows: launch_rows, channels: self.channels };
        let staging = self.staging(slots, decode_rows)?.owner().map_err(overflow)?;
        let launch = launch.owner().map_err(overflow)?;
        let banks = MimoSealBanks::new(slots, prefill_span_rows)?;
        Ok(vec![
            MemoryReservation { name: staging.name, bytes: staging.bytes },
            MemoryReservation { name: cuteafd_core::KV_BMS_SEAL_LIST_OWNER.into(), bytes: banks.bytes()? },
            MemoryReservation { name: launch.name, bytes: launch.bytes },
        ])
    }
}

fn overflow(_: cuteafd_core::BmsError) -> CacheGeometryError { CacheGeometryError::Overflow("MiMo BMS staging") }

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::testing::{mimo_flash_config, mimo_pro_config};
    use cuteafd_core::{MimoKvLayout, MimoServingKvLayout};

    fn formats(full: MimoServingKvLayout) -> MimoKvFormats { MimoKvFormats { full, sliding: MimoKvLayout::I8.into() } }

    #[test]
    fn prepared_banks_are_exact_two_i32s_per_page() {
        let banks = MimoSealBanks::new(20, 16384).unwrap();
        assert_eq!(banks.prefill_bytes, 2208);
        assert_eq!(banks.commit_bytes, 160);
        assert_eq!(banks.bytes().unwrap(), 2368);
        let narrow = MimoSealBanks::new(1, 16384).unwrap();
        assert_eq!(narrow.prefill_bytes, (1 + 256) * 8);
        assert_eq!(narrow.commit_bytes, 8);
        assert_eq!(narrow.prefill_bytes % std::mem::align_of::<i32>() as u64, 0);
        for invalid in [0, 63, 65, 16448] {
            assert!(MimoSealBanks::new(20, invalid).is_err());
        }
        assert!(MimoSealBanks::new(0, 64).is_err());
        assert!(MimoSealBanks::new(usize::MAX, 64).is_err());
        assert_eq!(prefill_span_rows(6144, 1024).unwrap(), 6144);
        assert!(prefill_span_rows(64, 128).is_err());
        assert!(prefill_span_rows(0, 0).is_err());
    }

    #[test]
    fn ranks_page_stage_and_charge_their_own_kv_heads() {
        for config in [mimo_flash_config(), mimo_pro_config()] {
            let cfg = MimoV2Config::from_hf(&config).unwrap();
            assert!(MimoBmsRank::new(&cfg, MimoKvFormats::default(), cfg.layers).is_none(), "K1 and legacy records stay plain");
            let full_layers = cfg.attention.iter().filter(|&&a| a == MimoAttention::Full).count();
            for layout in [GqaBmsKvLayout::I4m, GqaBmsKvLayout::I8I4m, GqaBmsKvLayout::I8I4mr] {
                for ranks in [1, 2] {
                    let share = cfg.head_split(ranks).unwrap();
                    let heads = share.full_kv_heads;
                    let rank = MimoBmsRank::new(&share, formats(MimoServingKvLayout::Bms(layout)), cfg.layers).unwrap();
                    assert_eq!(rank.page, BmsPageLayout::gqa_rows(layout, heads, 192, 128, 64));
                    assert_eq!(rank.channels, if layout.key_means() { heads * 320 } else { heads * 128 });
                    assert_eq!(rank.layers, full_layers);
                    let owners = rank.owners(20, 64, 4096, 16384).unwrap();
                    assert_eq!(owners.iter().map(|o| o.name.as_str()).collect::<Vec<_>>(),
                        ["kv bms open pages", "kv bms seal list", "kv bms launch rows"]);
                    let channels = rank.channels as u64;
                    assert_eq!(owners.iter().map(|o| o.bytes).collect::<Vec<_>>(),
                        [20 * full_layers as u64 * 64 * channels * 2, (20 + 16384 / 64 + 20) * 8, 4096 * channels * 2]);
                    // A mark grows by the whole fixed-width segment (aligned bases add no padding).
                    assert_eq!(rank.mark_bytes(4096).unwrap(), 4096 + 64 * channels * 2 * full_layers as u64);
                    assert_eq!(rank.mark_bytes(4100).unwrap(), 4112 + 64 * channels * 2 * full_layers as u64);
                }
            }
        }
        // RFC #402 section 2: MiMo 4 x (K192 / V128) `i4m` pages.
        let cfg = MimoV2Config::from_hf(&mimo_flash_config()).unwrap();
        if cfg.full_kv_heads == 4 {
            let rank = MimoBmsRank::new(&cfg, formats(MimoServingKvLayout::Bms(GqaBmsKvLayout::I4m)), cfg.layers).unwrap();
            assert_eq!((rank.page.stride(), rank.page.bytes_per_token()), (47_744, 746));
        }
    }

    /// BMS pages are the full-attention layers' only (MiMo's SWA and sink layers refuse them,
    /// sparkinfer `mimo_attention.py` `_check_kv`): with `i4m`/`i8:i4m` on the full layers, every
    /// sliding layer keeps its own record and programs, and the BMS layers are exactly the full
    /// layers in model order.
    #[test]
    fn bms_applies_to_the_full_layers_and_rings_keep_their_format() {
        let cfg = MimoV2Config::from_hf(&mimo_flash_config()).unwrap();
        let full_layers = cfg.attention.iter().filter(|&&a| a == MimoAttention::Full).count();
        assert!(full_layers > 0 && full_layers < cfg.layers, "the fixture mixes full and sliding layers");
        for layout in [GqaBmsKvLayout::I4m, GqaBmsKvLayout::I8I4m] {
            for sliding in [MimoKvLayout::Bf16, MimoKvLayout::Fp8, MimoKvLayout::I8] {
                let kv = MimoKvFormats { full: MimoServingKvLayout::Bms(layout), sliding: sliding.into() };
                assert_eq!(kv.record_layout(MimoAttention::Full), MimoServingKvLayout::Bms(layout));
                assert_eq!(kv.record_layout(MimoAttention::Sliding), sliding.into(), "rings keep their format");
                assert_eq!(MimoBmsRank::new(&cfg, kv, cfg.layers).unwrap().layers, full_layers);
                // Only full-layer programs take the BMS tag: no sliding program of it exists.
                let tag = layout.program_suffix();
                assert!(kv.program_enabled(&format!("mimof_full_qkv_post{tag}")));
                for stem in [format!("swa_qkv_post{tag}"), format!("swa_attention{tag}_decode_m64")] {
                    assert!(!cuteafd_core::coordinator_programs::p3c_staged_kv_program(&format!("mimof_{stem}")), "{stem}");
                }
            }
        }
    }

    #[test]
    fn verify_rows_past_a_page_refuse_staging() {
        let cfg = MimoV2Config::from_hf(&mimo_flash_config()).unwrap();
        let rank = MimoBmsRank::new(&cfg, formats(MimoServingKvLayout::Bms(GqaBmsKvLayout::I4m)), cfg.layers).unwrap();
        assert!(rank.staging(4, 65).is_err());
        assert!(rank.owners(4, 65, 4096, 16384).is_err());
    }
}
