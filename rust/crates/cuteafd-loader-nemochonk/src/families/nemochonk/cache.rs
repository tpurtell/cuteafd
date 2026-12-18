//! NemoChonk state and cache owners, rankwise, in exact padded layouts (RFC §4.2B).
//!
//! | Owner (per coordinator rank) | Sized by | Bytes |
//! |---|---|---|
//! | GDP recurrent state `S` (FP32) | `CONCURRENCY` state slots | `n_gdp x H/rank x v_dim x qk_dim x 4` per slot |
//! | GDP conv state (BF16) | `CONCURRENCY` state slots | `n_gdp x conv_dim/rank x (kernel-1) x 2` per slot |
//! | GDP retained prefix marks | mark slots (shared prefix policy) | recurrent + conv of one slot per mark |
//! | GDP Rank-R verify replay records | `DECODE_ROWS` | `n_gdp x rows x (H/rank x (R*qk*4 + R*v*4 + (1+R)*4) + conv_dim/rank x 2)` |
//! | DSA trunk KV records | pool pages of [`PAGE_ROWS`] tokens | owned DSA layers (`4/4` Nano, `6/6` Flash on TP2): 528 B FP8 / 1024 B BF16 / K1 `i8`/`i8:i4`/`i4` |
//! | DSA FP8 indexer key cache | pool pages of [`PAGE_ROWS`] tokens | owned indexer layers: `idx_head_dim + 4` = 132 B/tok |
//! | MTP drafter DSA KV + indexer | pool pages of [`PAGE_ROWS`] tokens | 1 layer on head GPU: BF16 default (1024 B) / FP8 (528 B) / I8 (544 B) + 132 B indexer |
use anyhow::{ensure, Context, Result};
use cuteafd_core::{GqaPlaneKvLayout, GqaRowIntKvLayout, GqaRowServingLayout};
use cuteafd_loader_placement::family_options::NemoChonkKvFormats;
use cuteafd_loader_placement::serving_capacity::RankCacheGeometry;

use super::config::{BlockMixer, DsaConfig, NemoChonkConfig};

/// Tokens per DSA page and per pool unit.
pub const PAGE_ROWS: u64 = 64;
/// Default per-lane verify rows (`DECODE_ROWS=auto`).
pub const DECODE_ROWS: u64 = 64;
/// Largest supported per-lane verify rows (`DECODE_ROWS=128`).
pub const WIDE_DECODE_ROWS: u64 = 128;

/// 256-byte alignment for device allocations and workspace carve-outs.
pub const fn align(bytes: u64) -> u64 {
    bytes.div_ceil(256) * 256
}

fn product(what: &str, factors: &[u64]) -> Result<u64> {
    factors
        .iter()
        .try_fold(1u64, |acc, &f| acc.checked_mul(f))
        .with_context(|| format!("NemoChonk {what} overflows"))
}

/// Whole DSA owner of logical block `block_idx` on `ranks` coordinator GPUs:
/// alternating by DSA ordinal so rank 0 and rank 1 hold balanced `4/4` (Nano)
/// or `6/6` (Flash) DSA layers with zero replicated KV.
pub fn dsa_owner(cfg: &NemoChonkConfig, block_idx: usize, ranks: usize) -> Option<usize> {
    let block = cfg.blocks.get(block_idx)?;
    let BlockMixer::Dsa { indexer_source_block, .. } = block.mixer else {
        return None;
    };
    let owner_block = indexer_source_block;
    let ordinal = cfg.blocks[..owner_block]
        .iter()
        .filter(|b| b.has_indexer())
        .count();
    Some(ordinal % ranks.max(1))
}

/// Bytes per token of one DSA trunk KV row (excluding the FP8 indexer key).
///
/// - `fp8` (default): `K_e4m3 (kv_heads*head_dim) + V_e4m3 (kv_heads*head_dim) +
///   FP32 block-128 scales (2 * kv_heads * (head_dim/128) * 4)` = **528 B** for `1 x 256`.
/// - `bf16`: `2 * kv_heads * head_dim * 2` = **1,024 B** for `1 x 256`.
/// - `i8` / `i8:i4` / `i4`: K1 `GqaRowIntKvLayout` = **544 / 416 / 288 B** for `1 x 256`.
pub fn dsa_kv_record_bytes(
    layout: GqaRowServingLayout,
    kv_heads: usize,
    head_dim: usize,
) -> Result<u64> {
    ensure!(
        layout.bms_layout().is_none(),
        "NemoChonk DSA KV does not support BMS layout {} yet; use bf16, fp8, i8, i8:i4, or i4",
        layout.label()
    );
    ensure!(
        head_dim > 0 && head_dim % 128 == 0,
        "NemoChonk DSA head_dim ({head_dim}) must be a positive multiple of 128"
    );
    let bytes = match layout {
        GqaRowServingLayout::Bf16 => 2 * kv_heads * head_dim * 2,
        GqaRowServingLayout::Fp8 => {
            let payload = 2 * kv_heads * head_dim;
            let scales = 2 * kv_heads * (head_dim / 128) * 4;
            payload + scales
        }
        GqaRowServingLayout::I8 | GqaRowServingLayout::I8I4 | GqaRowServingLayout::I4 => {
            layout.record_bytes(kv_heads, head_dim)
        }
        _ => unreachable!("BMS layouts rejected above"),
    };
    Ok(bytes as u64)
}

/// Bytes per token of one MTP drafter DSA KV row (excluding the FP8 indexer key):
/// `bf16` default = 1,024 B, `fp8` = 528 B, `i8` = 544 B for `1 x 256`.
pub fn mtp_kv_record_bytes(
    layout: GqaPlaneKvLayout,
    kv_heads: usize,
    head_dim: usize,
) -> Result<u64> {
    let row_layout = match layout {
        GqaPlaneKvLayout::Bf16 => GqaRowServingLayout::Bf16,
        GqaPlaneKvLayout::Fp8 => GqaRowServingLayout::Fp8,
        GqaPlaneKvLayout::I8 => {
            return Ok(GqaRowIntKvLayout::I8.record_bytes(kv_heads, head_dim, head_dim) as u64);
        }
    };
    dsa_kv_record_bytes(row_layout, kv_heads, head_dim)
}

/// Bytes per token of one FP8 DSA indexer key record: `head_dim` E4M3 bytes + 4 B FP32 scale (= 132 B).
pub fn indexer_record_bytes(dsa: &DsaConfig) -> u64 {
    dsa.head_dim as u64 + 4
}

/// Rank-R Householder Gated Delta Product state & replay geometry for one coordinator rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdpLayout {
    pub layers: u64,
    /// GDP heads owned by this rank (`n_qk_heads / ranks`).
    pub heads: u64,
    pub qk_dim: u64,
    pub v_dim: u64,
    pub householder: u64,
    /// Short-conv history taps kept per channel (`conv_kernel_size - 1`).
    pub conv_taps: u64,
}

impl GdpLayout {
    pub fn new(cfg: &NemoChonkConfig, ranks: usize) -> Result<Self> {
        ensure!(
            matches!(ranks, 1 | 2) && cfg.gdp.n_qk_heads % ranks == 0,
            "NemoChonk GDP splits {} heads over 1 or 2 coordinator GPUs, not {ranks}",
            cfg.gdp.n_qk_heads
        );
        Ok(Self {
            layers: cfg.gdp_blocks().len() as u64,
            heads: (cfg.gdp.n_qk_heads / ranks) as u64,
            qk_dim: cfg.gdp.qk_head_dim as u64,
            v_dim: cfg.gdp.v_head_dim as u64,
            householder: cfg.gdp.num_householder as u64,
            conv_taps: cfg.gdp.conv_kernel_size as u64 - 1,
        })
    }

    /// Convolution channels per head: `qk_dim + R * qk_dim + R * v_dim` (= 704 for R=3, 128, 64).
    pub const fn conv_dim_per_head(&self) -> u64 {
        self.qk_dim + self.householder * self.qk_dim + self.householder * self.v_dim
    }

    /// Total convolution channels owned by this rank (`heads * conv_dim_per_head`).
    pub const fn conv_dim(&self) -> u64 {
        self.heads * self.conv_dim_per_head()
    }

    /// Output channels owned by this rank (`heads * v_dim`).
    pub const fn out_dim(&self) -> u64 {
        self.heads * self.v_dim
    }

    /// FP32 recurrent state `S` of one request slot across all GDP layers:
    /// `layers * heads * v_dim * qk_dim * 4`.
    pub fn recurrent_slot_bytes(&self) -> Result<u64> {
        product("GDP recurrent state", &[self.layers, self.heads, self.v_dim, self.qk_dim, 4])
    }

    /// BF16 short-conv history of one request slot across all GDP layers:
    /// `layers * conv_dim * conv_taps * 2`.
    pub fn conv_slot_bytes(&self) -> Result<u64> {
        product("GDP conv state", &[self.layers, self.conv_dim(), self.conv_taps, 2])
    }

    /// Total live state of one request slot (and one retained prefix mark):
    /// Nano TP1 = 28,409,856 B (27.09 MiB); Flash TP1 = 59,187,200 B (56.45 MiB).
    pub fn slot_bytes(&self) -> Result<u64> {
        self.recurrent_slot_bytes()?
            .checked_add(self.conv_slot_bytes()?)
            .context("NemoChonk GDP slot overflows")
    }

    /// Rank-R Householder verify-by-replay scratch for `rows` decode/verify rows (RFC §4.2B):
    /// `layers * rows * (heads * (R*qk*4 + R*v*4 + (1+R)*4) + conv_dim * 2)`.
    /// Nano @ 128 = 366,477,312 B (349.50 MiB); Flash @ 128 = 763,494,400 B (728.125 MiB).
    pub fn replay_bytes(&self, rows: u64) -> Result<u64> {
        let per_head_fp32 = self
            .householder
            .checked_mul(self.qk_dim)
            .and_then(|n| n.checked_mul(4))
            .and_then(|a| {
                let b = self.householder.checked_mul(self.v_dim)?.checked_mul(4)?;
                let c = self.householder.checked_add(1)?.checked_mul(4)?;
                a.checked_add(b)?.checked_add(c)
            })
            .context("NemoChonk GDP replay per-head overflows")?;
        let per_row = self
            .heads
            .checked_mul(per_head_fp32)
            .and_then(|a| a.checked_add(self.conv_dim().checked_mul(2)?))
            .context("NemoChonk GDP replay per-row overflows")?;
        product("GDP replay", &[self.layers, rows, per_row])
    }

    /// Per-step GDP core scratch at `rows` rows (in-projections q|k|v, conv output,
    /// decay/beta, output gate, normalized output), each 256-byte aligned.
    pub fn decode_scratch_bytes(&self, rows: u64) -> Result<u64> {
        let conv = self.conv_dim();
        let out = self.out_dim();
        let beta = self.heads * self.householder;
        let terms = [
            rows * conv * 2,           // q|k|v pre-conv BF16
            rows * conv * 2,           // q|k|v post-conv BF16
            rows * self.heads * 4,     // decay FP32
            rows * beta * 4,           // betas FP32
            rows * out * 2,            // o_gate BF16
            rows * out * 2,            // y output BF16
        ];
        terms
            .iter()
            .try_fold(0u64, |sum, &b| sum.checked_add(align(b)))
            .context("NemoChonk GDP decode scratch overflows")
    }
}

/// Pool bytes of one coordinator rank per [`PAGE_ROWS`]-token page across owned trunk DSA layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DsaPages {
    pub layers: u64,
    pub indexer_layers: u64,
    pub kv_record_bytes: u64,
    pub indexer_record_bytes: u64,
}

impl DsaPages {
    pub fn new(cfg: &NemoChonkConfig, rank: usize, ranks: usize, kv: GqaRowServingLayout) -> Result<Self> {
        let mut layers = 0u64;
        let mut indexer_layers = 0u64;
        for block in &cfg.blocks {
            if dsa_owner(cfg, block.block_idx, ranks) == Some(rank) {
                layers += 1;
                if block.has_indexer() {
                    indexer_layers += 1;
                }
            }
        }
        Ok(Self {
            layers,
            indexer_layers,
            kv_record_bytes: dsa_kv_record_bytes(kv, cfg.n_kv_heads, cfg.head_dim)?,
            indexer_record_bytes: indexer_record_bytes(&cfg.dsa),
        })
    }

    pub const fn kv_bytes_per_token(&self) -> u64 {
        self.layers * self.kv_record_bytes
    }

    pub const fn indexer_bytes_per_token(&self) -> u64 {
        self.indexer_layers * self.indexer_record_bytes
    }

    pub const fn bytes_per_token(&self) -> u64 {
        self.kv_bytes_per_token() + self.indexer_bytes_per_token()
    }

    pub const fn kv_page_bytes(&self) -> u64 {
        self.kv_bytes_per_token() * PAGE_ROWS
    }

    pub const fn indexer_page_bytes(&self) -> u64 {
        self.indexer_bytes_per_token() * PAGE_ROWS
    }

    pub const fn page_bytes(&self) -> u64 {
        self.bytes_per_token() * PAGE_ROWS
    }

    /// Separate device backings: one per owned DSA KV layer plus one per owned indexer layer.
    pub const fn backings(&self) -> u64 {
        self.layers + self.indexer_layers
    }
}

/// Pool bytes of the 1-layer native MTP drafter per [`PAGE_ROWS`]-token page (on head GPU).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MtpPages {
    pub kv_record_bytes: u64,
    pub indexer_record_bytes: u64,
}

impl MtpPages {
    pub fn new(cfg: &NemoChonkConfig, draft_kv: GqaPlaneKvLayout) -> Result<Option<Self>> {
        let Some(mtp) = &cfg.mtp else {
            return Ok(None);
        };
        Ok(Some(Self {
            kv_record_bytes: mtp_kv_record_bytes(draft_kv, cfg.n_kv_heads, cfg.head_dim)?,
            indexer_record_bytes: indexer_record_bytes(&mtp.dsa),
        }))
    }

    pub const fn bytes_per_token(&self) -> u64 {
        self.kv_record_bytes + self.indexer_record_bytes
    }

    pub const fn page_bytes(&self) -> u64 {
        self.bytes_per_token() * PAGE_ROWS
    }

    pub const fn backings(&self) -> u64 {
        2
    }
}

/// Total KV + indexer bytes per token across all GPUs (trunk DSA + active MTP drafter).
pub fn total_kv_bytes_per_token(
    cfg: &NemoChonkConfig,
    kv: NemoChonkKvFormats,
    mtp: bool,
) -> Result<u64> {
    let trunk = DsaPages::new(cfg, 0, 1, kv.dsa)?.bytes_per_token();
    let draft = if mtp {
        MtpPages::new(cfg, kv.draft)?.map_or(0, |p| p.bytes_per_token())
    } else {
        0
    };
    Ok(trunk + draft)
}

/// Validate verify-row budget for NemoChonk (`1..=128`).
pub fn check_decode_rows(decode_rows: u64) -> Result<()> {
    ensure!(
        (1..=WIDE_DECODE_ROWS).contains(&decode_rows),
        "NemoChonk decode programs cover 1..={WIDE_DECODE_ROWS} verify rows, not {decode_rows}"
    );
    Ok(())
}

/// Per-rank cache geometry for `cuteafd plan` cache requirements.
pub fn rank_geometry(
    cfg: &NemoChonkConfig,
    rank: usize,
    ranks: usize,
    kv: NemoChonkKvFormats,
    mtp: bool,
    decode_rows: u64,
) -> Result<RankCacheGeometry> {
    let gdp = GdpLayout::new(cfg, ranks)?;
    let dsa = DsaPages::new(cfg, rank, ranks, kv.dsa)?;
    let mtp_page = if mtp && rank == super::weights::head_rank(ranks) {
        MtpPages::new(cfg, kv.draft)?.map_or(0, |p| p.page_bytes())
    } else {
        0
    };
    let slot = gdp.slot_bytes()?;
    Ok(RankCacheGeometry {
        persistent_unit_bytes: dsa.page_bytes() + mtp_page,
        pool_metadata_unit_bytes: 0,
        active_state_per_sequence_bytes: slot,
        retained_mark_bytes: slot,
        speculative_replay_bytes: if mtp { gdp.replay_bytes(decode_rows)? } else { 0 },
        fixed_state_bytes: 0,
        context_table_bytes_per_token: 0,
    })
}
