//! Ling-3.2-flash state and cache owners, rankwise, in exact padded layouts.
//!
//! | Owner (per coordinator rank) | Sized by | Bytes |
//! |---|---|---|
//! | KDA recurrent state | `CONCURRENCY` state slots | `kda_layers x heads/rank x 128 x 128 x {4 FP32, 2 BF16}` per slot |
//! | KDA short-conv state | `CONCURRENCY` state slots | `kda_layers x (kernel-1) x 3 x channels/rank x 2` (BF16) per slot |
//! | KDA retained prefix marks | mark slots (shared prefix policy) | recurrent + conv of one slot per mark |
//! | KDA speculative replay records | `DECODE_ROWS` | `kda_layers x rows x (heads/rank x (3 x 128 + 1) x 4 + 3 x channels/rank x 2)` |
//! | MLA records | pool pages of [`PAGE_ROWS`] tokens | `MlaKvLayout::page_bytes(64 RoPE, 64)` per owned MLA layer |
//! | MTP NextN MLA records | pool pages | one MLA layer, its own backing (never the target's), plus a BF16 hidden sidecar per page |
//!
//! The state slots derive from `CONCURRENCY` (64 supported, 16 default),
//! never from `DECODE_ROWS`; the replay records derive from `DECODE_ROWS`
//! (128 supported, 64 default). The KDA formulas are GLM 5.3 Flash's
//! (`serving_capacity::glm_flash_kda_*`, the same 64 x 128 geometry and
//! programs seam), which the tests cross-check byte for byte. On two RTX the
//! KDA heads split (32 per rank) and every MLA layer has one whole owner, so
//! no MLA record is replicated.
use anyhow::{ensure, Context, Result};
use cuteafd_core::MlaKvLayout;

use super::config::{Ling3Attention, Ling3Config};

/// Tokens per MLA page and per pool unit.
pub const PAGE_ROWS: u64 = 64;
/// Default per-lane verify rows (`DECODE_ROWS=auto`).
pub const DECODE_ROWS: u64 = 64;
/// Largest supported per-lane verify rows (TJ #15283).
pub const WIDE_DECODE_ROWS: u64 = 128;
/// BMS pages stage one 64-row open page per request per step (`kimi_k3/bms.rs:35`).
pub const BMS_DECODE_ROWS: u64 = 64;

/// KDA recurrent-state precision (FP32 default; BF16 is the planned option, L8).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum KdaState {
    #[default]
    F32,
    Bf16,
}

impl KdaState {
    pub(crate) const fn from_storage(state: cuteafd_loader_placement::family_options::KdaStateStorage)
        -> std::result::Result<Self, &'static str> {
        use cuteafd_loader_placement::family_options::KdaStateStorage;
        match state {
            KdaStateStorage::F32 => Ok(Self::F32),
            KdaStateStorage::Bf16 => Ok(Self::Bf16),
            KdaStateStorage::Bf16Tile => Err("Ling KDA state must be f32 or bf16"),
        }
    }

    pub const fn bytes(self) -> u64 { match self { Self::F32 => 4, Self::Bf16 => 2 } }
    pub const fn label(self) -> &'static str { match self { Self::F32 => "fp32", Self::Bf16 => "bf16" } }
}

/// Whole MLA owner of each MLA layer on a pair: alternating by MLA ordinal so
/// rank 0 owns the odd count's extra layer.
pub fn mla_owner(cfg: &Ling3Config, layer: usize, ranks: usize) -> Option<usize> {
    if cfg.attention.get(layer) != Some(&Ling3Attention::Mla) { return None; }
    let ordinal = cfg.attention[..layer].iter().filter(|&&a| a == Ling3Attention::Mla).count();
    Some(ordinal % ranks.max(1))
}

/// One coordinator rank's KDA geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KdaLayout {
    pub layers: u64,
    /// Heads on this rank (all heads on one GPU, half under the TP2 head split).
    pub heads: u64,
    pub head_dim: u64,
    /// Short-conv history taps kept per channel (`kernel - 1`).
    pub conv_taps: u64,
    pub state: KdaState,
}

fn product(what: &str, factors: &[u64]) -> Result<u64> {
    factors.iter().try_fold(1u64, |acc, &f| acc.checked_mul(f)).with_context(|| format!("Ling {what} overflows"))
}

impl KdaLayout {
    pub fn new(cfg: &Ling3Config, ranks: usize, state: KdaState) -> Result<Self> {
        ensure!(matches!(ranks, 1 | 2) && cfg.heads % ranks == 0,
            "Ling KDA splits {} heads over one or two coordinator ranks, not {ranks}", cfg.heads);
        Ok(Self { layers: cfg.kda_layers().len() as u64, heads: (cfg.heads / ranks) as u64,
            head_dim: cfg.kda_head_dim as u64, conv_taps: cfg.conv_kernel as u64 - 1, state })
    }

    /// q/k/v (and f/g) channels on this rank.
    pub fn channels(&self) -> u64 { self.heads * self.head_dim }

    /// Recurrent state of one slot across every KDA layer (one device request per slot set).
    pub fn recurrent_slot_bytes(&self) -> Result<u64> {
        product("KDA recurrent state", &[self.layers, self.heads, self.head_dim, self.head_dim, self.state.bytes()])
    }

    /// BF16 short-conv tails of one slot: `taps` rows of the q|k|v channels.
    pub fn conv_slot_bytes(&self) -> Result<u64> {
        product("KDA short-conv state", &[self.layers, self.conv_taps, 3, self.channels(), 2])
    }

    /// Live state of one request slot (and of one retained prefix mark).
    pub fn slot_bytes(&self) -> Result<u64> {
        self.recurrent_slot_bytes()?.checked_add(self.conv_slot_bytes()?).context("Ling KDA slot overflows")
    }

    /// Verify-by-replay records of one `rows`-row decode/verify step: per row
    /// and head the FP32 k | decay | v rows and beta, and the BF16 q|k|v
    /// in-projection row the conv commit replays.
    pub fn replay_bytes(&self, rows: u64) -> Result<u64> {
        let per_layer = product("KDA recurrent replay", &[rows, self.heads, 3, self.head_dim, 4])?
            .checked_add(product("KDA beta replay", &[rows, self.heads, 4])?)
            .and_then(|n| n.checked_add(product("KDA conv replay", &[rows, 3, self.channels(), 2]).ok()?))
            .context("Ling KDA replay overflows")?;
        product("KDA replay", &[self.layers, per_layer])
    }

    /// Width of the packed projected-seam in-projection row on this rank
    /// (`kda_in_width`: q|k|v|f channels, beta logits and the gate pad of the
    /// Prong A `_ProjectedKdaPack`, design audit #503 section 1.6: 32,960 on one
    /// GPU, 16,544 per rank of a head split).
    pub fn in_width(&self) -> u64 { 4 * self.channels() + self.heads + 128 }

    /// The KDA core's decode/verify scratch at `rows` (`glmf.py` `kda_scratch_bytes`
    /// without the chunked prefill workspace): in-projection, f|gate, conv,
    /// o and y rows, each 256-byte aligned. Provisional until the ling3 KDA
    /// programs publish `scratch_bytes_at_capacity` (#503).
    pub fn decode_scratch_bytes(&self, rows: u64) -> Result<u64> {
        let d = self.channels();
        let terms = [rows * self.in_width() * 2, rows * 2 * d * 2, rows * 3 * d * 2, rows * d * 2, rows * d * 2];
        terms.iter().try_fold(0u64, |sum, &bytes| sum.checked_add(align(bytes))).context("Ling KDA scratch overflows")
    }
}

/// 256-byte request alignment of the sparkinfer workspace carve-outs.
pub fn align(bytes: u64) -> u64 { bytes.div_ceil(256) * 256 }

/// Pool bytes of one coordinator rank per [`PAGE_ROWS`]-token page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MlaPages {
    /// Target MLA layers whose records this rank owns.
    pub layers: u64,
    pub record: MlaKvLayout,
}

impl MlaPages {
    pub fn new(cfg: &Ling3Config, rank: usize, ranks: usize, record: MlaKvLayout) -> Self {
        let layers = cfg.mla_layers().into_iter().filter(|&layer| mla_owner(cfg, layer, ranks) == Some(rank)).count();
        Self { layers: layers as u64, record }
    }

    /// One layer's page: 64 records (plus BMS block headers).
    pub fn layer_page_bytes(&self) -> u64 {
        self.record.page_bytes(cuteafd_core::MLA_ROPE_DIMS, PAGE_ROWS as usize) as u64
    }

    /// One open BF16 latent page per owned layer in each retained prefix mark.
    pub fn mark_bytes(&self) -> u64 {
        if !self.record.is_bms() { return 0; }
        self.layers * PAGE_ROWS * cuteafd_core::KV_BMS_MLA_CHANNELS as u64 * 2
    }

    /// This rank's bytes per pool page: one backing per owned layer.
    pub fn page_bytes(&self) -> u64 { self.layers * self.layer_page_bytes() }
}

/// Total host and device mark size across the KDA head split and whole MLA owners.
pub fn prefix_mark_bytes(cfg: &Ling3Config, ranks: usize, state: KdaState, record: MlaKvLayout) -> Result<u64> {
    let kda = KdaLayout::new(cfg, ranks, state)?.slot_bytes()?;
    Ok(kda * ranks as u64 + MlaPages::new(cfg, 0, 1, record).mark_bytes())
}

/// The BF16 hidden sidecar of one NextN draft page: the target hidden of the page's pending
/// row, which waits for the next token (`shared::speculation::nextn`).
pub fn mtp_sidecar_bytes(cfg: &Ling3Config) -> u64 { align(cfg.hidden as u64 * 2) }

/// One NextN draft page: the MTP layer's 64 records in its own backing (never the target's),
/// then its hidden sidecar. One backing holds every page's records, then every page's sidecar.
pub fn mtp_page_bytes(cfg: &Ling3Config, record: MlaKvLayout) -> u64 {
    MlaPages::new(cfg, 0, 1, record).layer_page_bytes() + mtp_sidecar_bytes(cfg)
}

/// Refuse a record whose writer cannot run at the requested verify rows.
pub fn check_record(record: MlaKvLayout, decode_rows: u64) -> Result<()> {
    ensure!(!record.is_bms() || decode_rows <= BMS_DECODE_ROWS,
        "MLA_KV_CACHE={} BMS pages stage one 64-row open page per request per step: DECODE_ROWS {decode_rows} \
         exceeds {BMS_DECODE_ROWS} (owner {})", record.label(), cuteafd_core::KV_BMS_STAGING_OWNER);
    ensure!(matches!(decode_rows, DECODE_ROWS | WIDE_DECODE_ROWS) || decode_rows < DECODE_ROWS,
        "Ling decode programs cover 64 or 128 verify rows, not {decode_rows}");
    Ok(())
}

/// The plan's cache geometry for one coordinator rank (`cuteafd plan` cache requirements).
pub fn rank_geometry(cfg: &Ling3Config, rank: usize, ranks: usize, record: MlaKvLayout, state: KdaState,
    decode_rows: u64) -> Result<cuteafd_loader_placement::serving_capacity::RankCacheGeometry> {
    check_record(record, decode_rows)?;
    let kda = KdaLayout::new(cfg, ranks, state)?;
    let mla = MlaPages::new(cfg, rank, ranks, record);
    let slot = kda.slot_bytes()?;
    Ok(cuteafd_loader_placement::serving_capacity::RankCacheGeometry {
        persistent_unit_bytes: mla.page_bytes(),
        pool_metadata_unit_bytes: 0,
        active_state_per_sequence_bytes: slot,
        retained_mark_bytes: slot + mla.mark_bytes(),
        speculative_replay_bytes: kda.replay_bytes(decode_rows)?,
        fixed_state_bytes: 0,
        context_table_bytes_per_token: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn official() -> Ling3Config {
        Ling3Config::from_hf(&serde_json::from_str(include_str!("../../../../cuteafd-loader/src/families/ling3/fixtures/config.json")).unwrap()).unwrap()
    }

    /// PLAN memory table: 273,530,880 B per live slot (and per retained mark).
    #[test]
    fn plan_slot_arithmetic_is_bound_exactly() {
        let cfg = official();
        let one = KdaLayout::new(&cfg, 1, KdaState::F32).unwrap();
        assert_eq!(one.recurrent_slot_bytes().unwrap(), 264_241_152);
        assert_eq!(one.conv_slot_bytes().unwrap(), 9_289_728);
        assert_eq!(one.slot_bytes().unwrap(), 273_530_880);
        // C64 + 80 marks: 36.7 GiB on one GPU, half per rank of a head split.
        assert_eq!(144 * one.slot_bytes().unwrap(), 39_388_446_720);
        let half = KdaLayout::new(&cfg, 2, KdaState::F32).unwrap();
        assert_eq!(2 * half.slot_bytes().unwrap(), one.slot_bytes().unwrap());
        // Design audit #503 section 1.6: replay 567.98 / 1,135.97 MiB at m64 / m128 on TP1.
        assert_eq!(one.replay_bytes(64).unwrap(), 63 * 9_453_568);
        assert_eq!(one.replay_bytes(128).unwrap(), 2 * one.replay_bytes(64).unwrap());
        assert_eq!(2 * half.replay_bytes(64).unwrap(), one.replay_bytes(64).unwrap());
        // ... and the Prong A decode scratch: 11,558,912 / 23,117,824 B (TP1), 5,787,648 (TP2 m64).
        assert_eq!((one.in_width(), half.in_width()), (32_960, 16_544));
        assert_eq!(one.decode_scratch_bytes(64).unwrap(), 11_558_912);
        assert_eq!(one.decode_scratch_bytes(128).unwrap(), 23_117_824);
        assert_eq!(half.decode_scratch_bytes(64).unwrap(), 5_787_648);
        let bf16 = KdaLayout::new(&cfg, 1, KdaState::Bf16).unwrap();
        assert_eq!(2 * bf16.recurrent_slot_bytes().unwrap(), one.recurrent_slot_bytes().unwrap());
    }

    /// The same 64 x 128 KDA geometry as GLM 5.3 Flash: its replay formula agrees per layer.
    #[test]
    fn replay_matches_glm_flash_per_layer_formula() {
        let cfg = official();
        for ranks in [1, 2] {
            let kda = KdaLayout::new(&cfg, ranks, KdaState::F32).unwrap();
            for rows in [64, 128] {
                let heads = 64 / ranks as u64;
                let channels = heads * 128;
                let glmf = rows * heads * 3 * 128 * 4 + rows * heads * 4 + rows * 3 * channels * 2;
                assert_eq!(kda.replay_bytes(rows).unwrap(), 63 * glmf);
            }
        }
    }

    #[test]
    fn mla_records_have_one_owner_and_page_strides_per_format() {
        let cfg = official();
        let fp8 = MlaPages::new(&cfg, 0, 1, MlaKvLayout::Fp8);
        assert_eq!(fp8.layers, 9);
        assert_eq!(fp8.layer_page_bytes(), 64 * 656);
        // 2M tokens of FP8 records: 9 x 656 x 2^21 = 11.53 GiB (PLAN ~12.4 GB).
        assert_eq!(fp8.page_bytes() * (2 << 20) / PAGE_ROWS, 12_381_585_408);
        let pair = [MlaPages::new(&cfg, 0, 2, MlaKvLayout::Fp8), MlaPages::new(&cfg, 1, 2, MlaKvLayout::Fp8)];
        assert_eq!((pair[0].layers, pair[1].layers), (5, 4));
        for record in [MlaKvLayout::Bf16, MlaKvLayout::I8, MlaKvLayout::I8RopeI8, MlaKvLayout::I4, MlaKvLayout::I4RopeI8] {
            assert_eq!(MlaPages::new(&cfg, 0, 1, record).layer_page_bytes(), 64 * record.record_bytes() as u64);
        }
        // The NextN page: one layer's records plus the pending row's BF16 hidden.
        assert_eq!(mtp_page_bytes(&cfg, MlaKvLayout::Fp8), 64 * 656 + 4096 * 2);
        let bms = MlaPages::new(&cfg, 0, 1, MlaKvLayout::I4m);
        assert!(bms.layer_page_bytes() > 64 * MlaKvLayout::I4m.record_bytes() as u64);
        assert!(check_record(MlaKvLayout::I4m, 64).is_ok());
        let error = check_record(MlaKvLayout::I4m, 128).unwrap_err().to_string();
        assert!(error.contains("DECODE_ROWS 128") && error.contains(cuteafd_core::KV_BMS_STAGING_OWNER), "{error}");
        assert!(check_record(MlaKvLayout::Fp8, 128).is_ok());
        assert!(check_record(MlaKvLayout::Fp8, 256).is_err());
    }
}
