//! NemoChonk state and cache owners, rankwise, in exact padded layouts (RFC §4.2B).
//!
//! Serving supports FP8, BF16 and K1 i8, i8:i4 or i4 targets. MTP uses uniform rows.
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
use cuteafd_core::{BmsPageLayout, GqaPlaneKvLayout, GqaRowIntKvLayout, GqaRowServingLayout};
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

/// Checked 256-byte alignment returning an error instead of wrapping near `u64::MAX`.
pub fn checked_align(bytes: u64) -> Result<u64> {
    bytes
        .div_ceil(256)
        .checked_mul(256)
        .context("NemoChonk 256-byte alignment overflows")
}

pub(crate) fn product(what: &str, factors: &[u64]) -> Result<u64> {
    factors
        .iter()
        .try_fold(1u64, |acc, &f| acc.checked_mul(f))
        .with_context(|| format!("NemoChonk {what} overflows"))
}

fn checked_align_up_usize(value: usize, align: usize) -> Option<usize> {
    value.div_ceil(align).checked_mul(align)
}

fn checked_gqa_row_int_record_bytes(
    int_layout: GqaRowIntKvLayout,
    kv_heads: usize,
    head_dim: usize,
) -> Result<u64> {
    ensure!(kv_heads > 0, "NemoChonk DSA kv_heads must be positive");
    ensure!(
        head_dim > 0 && head_dim % cuteafd_core::KV_INT_GROUP == 0,
        "NemoChonk integer DSA KV head_dim ({head_dim}) must be a positive multiple of {}",
        cuteafd_core::KV_INT_GROUP
    );
    let groups = head_dim / cuteafd_core::KV_INT_GROUP;
    let k_payload_per_head = int_layout.k().payload_bytes(head_dim);
    let v_payload_per_head = int_layout.v().payload_bytes(head_dim);
    let k_zp_per_head = int_layout.k().zp_bytes(groups);
    let v_zp_per_head = int_layout.v().zp_bytes(groups);
    let checked = (|| -> Option<usize> {
        let k_payload = kv_heads.checked_mul(k_payload_per_head)?;
        let v_payload = kv_heads.checked_mul(v_payload_per_head)?;
        let v_end = k_payload.checked_add(v_payload)?;
        let scales_bytes = kv_heads.checked_mul(groups)?.checked_mul(2)?;
        let k_scales_end = checked_align_up_usize(v_end, 2)?.checked_add(scales_bytes)?;
        let v_scales_end = checked_align_up_usize(k_scales_end, 2)?.checked_add(scales_bytes)?;
        let k_zps = kv_heads.checked_mul(k_zp_per_head)?;
        let v_zps = kv_heads.checked_mul(v_zp_per_head)?;
        let unaligned = v_scales_end.checked_add(k_zps)?.checked_add(v_zps)?;
        checked_align_up_usize(unaligned, cuteafd_core::KV_INT_RECORD_ALIGN)
    })()
    .context("NemoChonk integer DSA KV record overflows")?;
    // Every intermediate offset and size above succeeded without overflowing `usize`, so
    // `GqaRowIntKvLayout::record_bytes` cannot overflow.
    let bytes = int_layout.record_bytes(kv_heads, head_dim, head_dim);
    debug_assert_eq!(bytes, checked);
    u64::try_from(bytes).context("NemoChonk integer DSA KV record overflows u64")
}

/// Whole DSA owner of logical block `block_idx` on `ranks` coordinator GPUs:
/// alternating by DSA ordinal so rank 0 and rank 1 hold balanced `4/4` (Nano)
/// or `6/6` (Flash) DSA layers with zero replicated KV. The first `cfg.dsa_moved` layers of
/// rank 1 sit on rank 0 instead (#1634).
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
    let owner = ordinal % ranks.max(1);
    Some(if owner == 1 && ordinal / 2 < cfg.dsa_moved { 0 } else { owner })
}

/// The attention splits a placement may choose from: the balanced one first, then one more layer moved to
/// card 0 each time while card 1 keeps at least one. Without `movable` only the balanced one.
pub fn dsa_splits(cfg: &NemoChonkConfig, movable: bool) -> Vec<NemoChonkConfig> {
    let on_card1 = cfg.blocks.iter().filter(|b| b.has_indexer()).count() / 2;
    let most = if movable { on_card1.saturating_sub(1) } else { 0 };
    (0..=most).map(|dsa_moved| NemoChonkConfig { dsa_moved, ..cfg.clone() }).collect()
}

/// Whole DSA layers on each of two cards.
pub fn dsa_layers_per_card(cfg: &NemoChonkConfig) -> [usize; 2] {
    [0, 1].map(|rank| cfg.blocks.iter().filter(|b| dsa_owner(cfg, b.block_idx, 2) == Some(rank)).count())
}

/// Bytes of one DSA trunk KV record (excluding BMS headers and the FP8 indexer key).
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
    ensure!(kv_heads > 0, "NemoChonk DSA kv_heads must be positive");
    ensure!(
        head_dim > 0 && head_dim % 128 == 0,
        "NemoChonk DSA head_dim ({head_dim}) must be a positive multiple of 128"
    );
    let kv_heads_u64 = u64::try_from(kv_heads).context("NemoChonk DSA kv_heads overflows u64")?;
    let head_dim_u64 = u64::try_from(head_dim).context("NemoChonk DSA head_dim overflows u64")?;
    match layout {
        GqaRowServingLayout::Bf16 => {
            product("DSA BF16 KV record", &[2, kv_heads_u64, head_dim_u64, 2])
        }
        GqaRowServingLayout::Fp8 => {
            let payload = product("DSA FP8 KV payload", &[2, kv_heads_u64, head_dim_u64])?;
            let scales = product("DSA FP8 KV scales", &[2, kv_heads_u64, head_dim_u64 / 128, 4])?;
            payload
                .checked_add(scales)
                .context("NemoChonk DSA FP8 KV record overflows")
        }
        _ => {
            let int_layout = layout.integer().context("unknown NemoChonk DSA KV record layout")?;
            checked_gqa_row_int_record_bytes(int_layout, kv_heads, head_dim)
        }
    }
}

/// Native MTP accepts a plane-format option but writes contiguous DSA rows.
pub const fn mtp_kv_row_layout(layout: GqaPlaneKvLayout) -> GqaRowServingLayout {
    match layout {
        GqaPlaneKvLayout::Bf16 => GqaRowServingLayout::Bf16,
        GqaPlaneKvLayout::Fp8 => GqaRowServingLayout::Fp8,
        GqaPlaneKvLayout::I8 => GqaRowServingLayout::I8,
    }
}

/// Bytes per token of one MTP drafter DSA KV row (excluding the FP8 indexer key):
/// `bf16` default = 1,024 B, `fp8` = 528 B, `i8` = 544 B for `1 x 256`.
pub fn mtp_kv_record_bytes(
    layout: GqaPlaneKvLayout,
    kv_heads: usize,
    head_dim: usize,
) -> Result<u64> {
    dsa_kv_record_bytes(mtp_kv_row_layout(layout), kv_heads, head_dim)
}

/// Bytes per token of one FP8 DSA indexer key record: `head_dim` E4M3 bytes + 4 B FP32 scale (= 132 B).
pub fn indexer_record_bytes(dsa: &DsaConfig) -> Result<u64> {
    u64::try_from(dsa.head_dim)
        .context("NemoChonk DSA indexer head_dim overflows u64")?
        .checked_add(4)
        .context("NemoChonk DSA indexer record overflows")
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
        let conv_taps = u64::try_from(cfg.gdp.conv_kernel_size)
            .context("NemoChonk GDP conv_kernel_size overflows u64")?
            .checked_sub(1)
            .context("NemoChonk GDP conv_kernel_size must be positive")?;
        let layout = Self {
            layers: u64::try_from(cfg.gdp_blocks().len()).context("NemoChonk GDP layers overflow u64")?,
            heads: u64::try_from(cfg.gdp.n_qk_heads / ranks).context("NemoChonk GDP heads overflow u64")?,
            qk_dim: u64::try_from(cfg.gdp.qk_head_dim).context("NemoChonk GDP qk_head_dim overflows u64")?,
            v_dim: u64::try_from(cfg.gdp.v_head_dim).context("NemoChonk GDP v_head_dim overflows u64")?,
            householder: u64::try_from(cfg.gdp.num_householder).context("NemoChonk GDP num_householder overflows u64")?,
            conv_taps,
        };
        // Validate every derived channel product once so const accessors never overflow.
        layout.conv_dim_checked()?;
        layout.out_dim_checked()?;
        layout
            .heads
            .checked_mul(layout.householder)
            .context("NemoChonk GDP heads * householder overflows")?;
        Ok(layout)
    }

    pub fn conv_dim_per_head_checked(&self) -> Result<u64> {
        let k_ch = self
            .householder
            .checked_mul(self.qk_dim)
            .context("NemoChonk GDP k conv channels overflow")?;
        let v_ch = self
            .householder
            .checked_mul(self.v_dim)
            .context("NemoChonk GDP v conv channels overflow")?;
        self.qk_dim
            .checked_add(k_ch)
            .and_then(|n| n.checked_add(v_ch))
            .context("NemoChonk GDP conv_dim_per_head overflows")
    }

    pub fn conv_dim_checked(&self) -> Result<u64> {
        self.heads
            .checked_mul(self.conv_dim_per_head_checked()?)
            .context("NemoChonk GDP conv_dim overflows")
    }

    pub fn out_dim_checked(&self) -> Result<u64> {
        self.heads
            .checked_mul(self.v_dim)
            .context("NemoChonk GDP out_dim overflows")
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
        product("GDP conv state", &[self.layers, self.conv_dim_checked()?, self.conv_taps, 2])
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
        let conv_bytes = self
            .conv_dim_checked()?
            .checked_mul(2)
            .context("NemoChonk GDP replay conv bytes overflow")?;
        let per_row = self
            .heads
            .checked_mul(per_head_fp32)
            .and_then(|a| a.checked_add(conv_bytes))
            .context("NemoChonk GDP replay per-row overflows")?;
        product("GDP replay", &[self.layers, rows, per_row])
    }

    /// Per-step GDP core scratch at `rows` rows (in-projections q|k|v, conv output,
    /// decay/beta, output gate, normalized output), each 256-byte aligned.
    pub fn decode_scratch_bytes(&self, rows: u64) -> Result<u64> {
        let conv = self.conv_dim_checked()?;
        let out = self.out_dim_checked()?;
        let beta = self
            .heads
            .checked_mul(self.householder)
            .context("NemoChonk GDP beta channels overflow")?;
        let terms = [
            product("GDP pre-conv scratch", &[rows, conv, 2])?,
            product("GDP post-conv scratch", &[rows, conv, 2])?,
            product("GDP decay scratch", &[rows, self.heads, 4])?,
            product("GDP beta scratch", &[rows, beta, 4])?,
            product("GDP o_gate scratch", &[rows, out, 2])?,
            product("GDP y scratch", &[rows, out, 2])?,
        ];
        terms
            .iter()
            .try_fold(0u64, |sum, &b| sum.checked_add(checked_align(b)?).context("NemoChonk GDP decode scratch overflows"))
    }
}

/// Pool bytes of one coordinator rank per [`PAGE_ROWS`]-token page across owned trunk DSA layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DsaPages {
    pub layers: u64,
    pub indexer_layers: u64,
    pub kv_record_bytes: u64,
    /// One owned layer, including all block headers after the token records.
    pub kv_page_stride: u64,
    bms_channels: Option<usize>,
    pub indexer_record_bytes: u64,
}

impl DsaPages {
    pub fn new(cfg: &NemoChonkConfig, rank: usize, ranks: usize, kv: GqaRowServingLayout) -> Result<Self> {
        ensure!(matches!(ranks, 1 | 2) && rank < ranks, "NemoChonk DSA rank {rank} of {ranks}");
        let mut layers = 0u64;
        let mut indexer_layers = 0u64;
        for block in &cfg.blocks {
            if dsa_owner(cfg, block.block_idx, ranks) == Some(rank) {
                layers = layers.checked_add(1).context("NemoChonk DSA layer count overflows")?;
                if block.has_indexer() {
                    indexer_layers = indexer_layers
                        .checked_add(1)
                        .context("NemoChonk DSA indexer layer count overflows")?;
                }
            }
        }
        let kv_record_bytes = dsa_kv_record_bytes(kv, cfg.n_kv_heads, cfg.head_dim)?;
        let indexer_record_bytes = indexer_record_bytes(&cfg.dsa)?;
        let kv_page_stride = if let Some(bms) = kv.bms_layout() {
            // Core const layout arithmetic assumes validated dimensions. Both NemoChonk
            // families have a single 256-wide MQA head, including on TP2.
            ensure!(
                (cfg.n_kv_heads, cfg.head_dim) == (1, 256),
                "NemoChonk BMS requires one 256-wide KV head"
            );
            let page = BmsPageLayout::gqa_rows(bms, cfg.n_kv_heads, cfg.head_dim, cfg.head_dim, PAGE_ROWS as usize);
            ensure!(
                page.record as u64 == kv_record_bytes,
                "NemoChonk BMS page and DSA record sizes disagree"
            );
            page.stride() as u64
        } else {
            product("DSA KV page", &[kv_record_bytes, PAGE_ROWS])?
        };
        ensure!(
            kv_page_stride % PAGE_ROWS == 0,
            "NemoChonk DSA page stride does not yield integral bytes per token"
        );
        let kv_bytes = product("DSA KV pages", &[layers, kv_page_stride])?;
        let idx_bytes = product("DSA indexer pages", &[indexer_layers, indexer_record_bytes, PAGE_ROWS])?;
        kv_bytes.checked_add(idx_bytes).context("NemoChonk DSA page bytes overflow")?;
        layers
            .checked_add(indexer_layers)
            .context("NemoChonk DSA backing count overflows")?;
        Ok(Self {
            layers,
            indexer_layers,
            kv_record_bytes,
            kv_page_stride,
            bms_channels: kv.bms_layout().map(|b| b.channels(cfg.n_kv_heads, cfg.head_dim, cfg.head_dim)),
            indexer_record_bytes,
        })
    }

    /// One BF16 open page per owned layer and request slot, independent of the pool.
    pub fn staging(&self, slots: u64, decode_rows: u64) -> Result<Option<cuteafd_core::BmsStaging>> {
        let Some(channels) = self.bms_channels.filter(|_| self.layers != 0) else {
            return Ok(None);
        };
        Ok(Some(cuteafd_core::BmsStaging::new(
            slots.try_into()?, self.layers.try_into()?, channels, decode_rows.try_into()?,
        )?))
    }

    pub const fn kv_bytes_per_token(&self) -> u64 {
        self.kv_page_bytes() / PAGE_ROWS
    }

    pub const fn indexer_bytes_per_token(&self) -> u64 {
        self.indexer_layers * self.indexer_record_bytes
    }

    pub const fn bytes_per_token(&self) -> u64 {
        self.kv_bytes_per_token() + self.indexer_bytes_per_token()
    }

    pub const fn kv_page_bytes(&self) -> u64 {
        self.layers * self.kv_page_stride
    }

    pub const fn indexer_page_bytes(&self) -> u64 {
        self.indexer_bytes_per_token() * PAGE_ROWS
    }

    pub const fn page_bytes(&self) -> u64 {
        self.kv_page_bytes() + self.indexer_page_bytes()
    }

    /// Separate device backings: one per owned DSA KV layer plus one per owned indexer layer.
    pub const fn backings(&self) -> u64 {
        self.layers + self.indexer_layers
    }
}

/// Pool bytes of the 1-layer native MTP drafter per [`PAGE_ROWS`]-token page (on head GPU),
/// including the per-page pending-hidden sidecar (`dim * 2` BF16 bytes) for `NextnPages`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MtpPages {
    pub kv_record_bytes: u64,
    pub indexer_record_bytes: u64,
    pub sidecar_bytes: u64,
}

impl MtpPages {
    pub fn new(cfg: &NemoChonkConfig, draft_kv: GqaPlaneKvLayout) -> Result<Option<Self>> {
        let Some(mtp) = &cfg.mtp else {
            return Ok(None);
        };
        let kv_record_bytes = mtp_kv_record_bytes(draft_kv, cfg.n_kv_heads, cfg.head_dim)?;
        let indexer_record_bytes = indexer_record_bytes(&mtp.dsa)?;
        let sidecar_bytes = u64::try_from(cfg.dim)
            .context("NemoChonk MTP sidecar dim overflows u64")?
            .checked_mul(2)
            .context("NemoChonk MTP sidecar bytes overflow")?;
        kv_record_bytes
            .checked_add(indexer_record_bytes)
            .and_then(|bpt| bpt.checked_mul(PAGE_ROWS))
            .and_then(|bytes| bytes.checked_add(sidecar_bytes))
            .context("NemoChonk MTP page bytes overflow")?;
        Ok(Some(Self {
            kv_record_bytes,
            indexer_record_bytes,
            sidecar_bytes,
        }))
    }

    pub const fn bytes_per_token(&self) -> u64 {
        self.kv_record_bytes + self.indexer_record_bytes
    }

    pub const fn kv_page_bytes(&self) -> u64 {
        self.kv_record_bytes * PAGE_ROWS
    }

    pub const fn indexer_page_bytes(&self) -> u64 {
        self.indexer_record_bytes * PAGE_ROWS
    }

    pub const fn page_bytes(&self) -> u64 {
        self.bytes_per_token() * PAGE_ROWS + self.sidecar_bytes
    }

    pub const fn backings(&self) -> u64 {
        1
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
    trunk
        .checked_add(draft)
        .context("NemoChonk total KV bytes/token overflows")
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
    let open = dsa.staging(1, decode_rows)?.map(|s| s.bytes()).transpose()?.unwrap_or(0);
    let slot = gdp.slot_bytes()?.checked_add(open).context("NemoChonk slot bytes overflow")?;
    let persistent_unit_bytes = dsa
        .page_bytes()
        .checked_add(mtp_page)
        .context("NemoChonk rank persistent unit bytes overflow")?;
    Ok(RankCacheGeometry {
        persistent_unit_bytes,
        pool_metadata_unit_bytes: 0,
        active_state_per_sequence_bytes: slot,
        retained_mark_bytes: slot,
        speculative_replay_bytes: if mtp { gdp.replay_bytes(decode_rows)? } else { 0 },
        fixed_state_bytes: 0,
        context_table_bytes_per_token: 0,
    })
}

/// One retained prefix spans every rank's GDP shard and its owned DSA open pages.
/// The device mark budget and host tier both count the complete snapshot.
pub fn prefix_geometry(
    cfg: &NemoChonkConfig,
    ranks: usize,
    kv: NemoChonkKvFormats,
    mtp: bool,
    decode_rows: u64,
) -> Result<cuteafd_core::prefix::HostCacheGeometry> {
    ensure!(matches!(ranks, 1 | 2), "NemoChonk prefix requires one or two ranks");
    let mut slot_bytes = 0u64;
    let mut total_dsa_page_bytes = 0u64;
    for gpu in 0..ranks {
        let geom = rank_geometry(cfg, gpu, ranks, kv, false, decode_rows)?;
        slot_bytes = slot_bytes.checked_add(geom.retained_mark_bytes)
            .context("NemoChonk aggregate mark bytes overflow")?;
        total_dsa_page_bytes = total_dsa_page_bytes.checked_add(geom.persistent_unit_bytes)
            .context("NemoChonk total DSA page bytes overflow")?;
    }
    let draft_page_bytes = if mtp {
        MtpPages::new(cfg, kv.draft)?.map_or(0, |p| p.page_bytes())
    } else {
        0
    };
    Ok(cuteafd_core::prefix::HostCacheGeometry {
        unit_rows: PAGE_ROWS,
        page_bytes: total_dsa_page_bytes,
        mark_bytes: slot_bytes,
        draft_bytes: 0,
        draft_page_bytes,
    })
}

/// One decision for the offline contract and measured startup. Device marks
/// are staging slots when the retained GDP frontier lives on the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixBudget {
    pub marks: u64,
    pub host_prefix: Option<(u64, u64)>,
}

pub struct PrefixRequest {
    pub context: u64,
    pub slots: u64,
    pub entries: u64,
    pub mark_budget: u64,
    pub host_bytes: Option<u64>,
    pub placement: cuteafd_core::remote_arena::HostCachePlacementMode,
    /// Opt-in `#1521` exclusive whole-page KV tiering mode (`Off` by default: 0 delta).
    pub kv_tier: cuteafd_core::prefix::KvTierPlanMode,
}

pub fn prefix_budget(
    host_geom: cuteafd_core::prefix::HostCacheGeometry,
    total: u64,
    request: PrefixRequest,
) -> Result<PrefixBudget> {
    ensure!(
        request.placement != cuteafd_core::remote_arena::HostCachePlacementMode::Spark,
        "NemoChonk host prefix placement supports auto or local only"
    );
    if request.kv_tier.is_enabled() {
        ensure!(
            request.entries > 0,
            "NemoChonk KV_TIER={} requires --prefix-cache-entries > 0 (#1521)",
            request.kv_tier.label()
        );
    }
    let slot_bytes = host_geom.mark_bytes;
    let host_prefix = if request.entries > 0 && request.host_bytes != Some(0) {
        let chunk = host_geom.chunk_bytes();
        let quota = host_geom
            .resolve(request.host_bytes, request.context, request.slots, total, chunk)
            .context("NemoChonk host prefix cache refused")?;
        (quota > 0).then_some((quota, chunk))
    } else {
        None
    };
    if request.kv_tier.is_enabled() {
        ensure!(
            host_prefix.is_some(),
            "NemoChonk KV_TIER={} requires positive HOST_CACHE_BYTES for vaulted Rank-3 GDP positional marks (and DDR5 KV when enabled); pass --host-cache-bytes auto|<size> (#1521)",
            request.kv_tier.label()
        );
    }
    // Under KV_TIER != off, v10 HostStore is disabled and GPU snapshots retain live device GDP
    // marks until KvTierRuntime evicts them; keep full device mark slots instead of 2 staging slots.
    let host_stages_marks = host_prefix.is_some() && !request.kv_tier.is_enabled();
    let marks = cuteafd_core::prefix::mark_slots_with_host(
        request.slots,
        request.entries,
        slot_bytes,
        request.mark_budget,
        host_stages_marks,
    );
    ensure!(
        request.entries == 0 || marks > 0,
        "NemoChonk prefix retention requires at least one {slot_bytes}-byte GDP mark"
    );
    Ok(PrefixBudget { marks, host_prefix })
}
