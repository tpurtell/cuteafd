//! ERNIE 5.5 Flash KV admission: every cache term the coordinator holds, in
//! bytes, from the parsed configuration and the physical layouts.
//!
//! | Cache | Kind | Launch key | Bytes |
//! |---|---|---|---|
//! | MLA-DSA records (6 layers) | [`MlaKvLayout`] | `MLA_KV_CACHE` | 656 B FP8 / 1152 B BF16 per token per layer |
//! | DSA indexer keys (6 layers) | fixed | none | 128 E4M3 + one FP32 scale = 132 B per token per layer |
//! | HCA compressed pool (37 layers) | fixed | none | 584 B records (576 payload + 8 scale), 2 per 256-token page padded to 1,728 B |
//! | HCA SWA-128 rings (37 layers) | fixed | none | 128 x 584 B per layer per slot |
//! | HCA compressor pending planes (37 layers) | fixed | none | 2 x 256 x 512 x FP32 = 1 MiB per layer per slot |
//! | dSpark context rings (3 stages) | [`DsparkRingKvLayout`] | `DRAFT_KV_CACHE` | 128 x 528 B per stage per slot, FP8 only |
//!
//! The HCA record and page are b12x `dsv4_compressor` at `H=4096, C=128`
//! (`_cute.py` `PAYLOAD_BYTES`/`SCALE_BYTES`/`main_page_bytes`), the same
//! contract DeepSeek V4 keeps fixed. Per-slot state is charged for every state
//! slot the decode program can admit, never at the default concurrency.
use cuteafd_core::{DsparkRingKvLayout, KvFormatError, KvFormatSet, MlaKvLayout};

use super::config::Ernie55FlashConfig;

/// HCA record payload: 448 E4M3 latent + 64 BF16 RoPE dims.
pub const HCA_PAYLOAD_BYTES: usize = 576;
/// HCA record scales: 8 bytes per record.
pub const HCA_SCALE_BYTES: usize = 8;
/// One HCA compressed record.
pub const HCA_RECORD_BYTES: usize = HCA_PAYLOAD_BYTES + HCA_SCALE_BYTES;
/// Source tokens per HCA page (`SOURCE_PAGE`).
pub const HCA_SOURCE_PAGE: usize = 256;
/// One DSA indexer key: 128 E4M3 dims and one FP32 scale.
pub const INDEXER_KEY_BYTES: usize = 128 + 4;
/// Compressor pending planes per HCA layer and slot: KV and gate.
pub const PENDING_PLANES: usize = 2;
/// Logical KV unit: one HCA source page (a multiple of every record page).
pub const UNIT_TOKENS: u64 = HCA_SOURCE_PAGE as u64;
/// Rows of one dSpark stage's committed context ring (`v41_dspark_attention`).
pub const DSPARK_RING_ROWS: usize = 128;
/// State slots the decode program admits; per-slot state is allocated for each.
pub const SLOT_CAPACITY: u64 = cuteafd_core::concurrency::MAX_CONCURRENCY;

/// One padded HCA page: `ceil(rows x 584 / 576) x 576` over `256 / ratio` records.
pub const fn hca_page_bytes(ratio: usize) -> usize {
    let rows = HCA_SOURCE_PAGE / ratio;
    (rows * HCA_RECORD_BYTES).div_ceil(HCA_PAYLOAD_BYTES) * HCA_PAYLOAD_BYTES
}

/// The physical layouts of the two selectable ERNIE caches. HCA has no key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvFormats {
    pub mla: MlaKvLayout,
    pub draft: DsparkRingKvLayout,
}

impl KvFormats {
    /// Family defaults: FP8 MLA records and FP8 dSpark rings.
    pub const DEFAULT: Self = Self { mla: MlaKvLayout::Fp8, draft: DsparkRingKvLayout::Fp8 };

    /// Resolve a launch's logical choices: the MLA latent from the MLA cache
    /// and the dSpark rings from the drafter cache. A BF16 drafter ring has no
    /// layout (`v41_dspark_attention` reads FP8 only) and fails closed.
    pub fn resolve(set: &KvFormatSet) -> Result<Self, KvFormatError> {
        // ERNIE's MLA-DSA programs read BF16/FP8 records; the K1 integer records are not wired here.
        Ok(Self { mla: set.mla(Self::DEFAULT.mla)?.float()?, draft: set.dspark_ring(Self::DEFAULT.draft)? })
    }
}

/// Exact KV bytes of one coordinator GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvAdmission {
    /// MLA-DSA layers whose records and indexer keys this GPU owns.
    pub owned_mla_layers: usize,
    /// HCA layers (replicated on every coordinator GPU).
    pub hca_layers: usize,
    pub hca_ratio: usize,
    pub sliding_window: usize,
    pub head_dim: usize,
    /// dSpark stages whose rings this GPU holds (0 without the drafter).
    pub dspark_stages: usize,
    pub formats: KvFormats,
}

impl KvAdmission {
    pub fn new(cfg: &Ernie55FlashConfig, gpu: usize, gpus: usize, drafter: bool, formats: KvFormats) -> Self {
        Self {
            owned_mla_layers: cfg.mla_layers().into_iter().filter(|&l| cfg.mla_owner(l, gpus) == Some(gpu)).count(),
            hca_layers: cfg.hca_layers().len(),
            hca_ratio: super::config::HCA_RATIO as usize,
            sliding_window: cfg.sliding_window,
            head_dim: cfg.head_dim,
            dspark_stages: if drafter { cfg.dspark_stages() } else { 0 },
            formats,
        }
    }

    /// MLA-DSA records over `tokens`.
    pub fn mla_bytes(&self, tokens: u64) -> u64 {
        self.owned_mla_layers as u64 * self.formats.mla.record_bytes() as u64 * tokens
    }

    /// DSA indexer keys over `tokens`.
    pub fn indexer_bytes(&self, tokens: u64) -> u64 {
        self.owned_mla_layers as u64 * INDEXER_KEY_BYTES as u64 * tokens
    }

    /// Padded HCA pages over `tokens` (whole pages).
    pub fn hca_bytes(&self, tokens: u64) -> u64 {
        self.hca_layers as u64 * hca_page_bytes(self.hca_ratio) as u64 * tokens.div_ceil(HCA_SOURCE_PAGE as u64)
    }

    /// Pool bytes per [`UNIT_TOKENS`].
    pub fn unit_bytes(&self) -> u64 {
        self.mla_bytes(UNIT_TOKENS) + self.indexer_bytes(UNIT_TOKENS) + self.hca_bytes(UNIT_TOKENS)
    }

    /// Pool bytes for `tokens`, rounded up to whole units.
    pub fn pool_bytes(&self, tokens: u64) -> u64 { tokens.div_ceil(UNIT_TOKENS) * self.unit_bytes() }

    /// The largest whole-unit pool fitting `bytes`.
    pub fn pool_tokens_in(&self, bytes: u64) -> u64 { bytes / self.unit_bytes() * UNIT_TOKENS }

    /// HCA SWA ring bytes per slot.
    pub fn swa_ring_bytes(&self) -> u64 {
        (self.hca_layers * self.sliding_window * HCA_RECORD_BYTES) as u64
    }

    /// HCA compressor pending planes per slot.
    pub fn pending_bytes(&self) -> u64 {
        (self.hca_layers * PENDING_PLANES * HCA_SOURCE_PAGE * self.head_dim * 4) as u64
    }

    /// dSpark context rings per slot.
    pub fn dspark_ring_bytes(&self) -> u64 {
        (self.dspark_stages * DSPARK_RING_ROWS * self.formats.draft.record_bytes()) as u64
    }

    /// Every per-slot term.
    pub fn slot_bytes(&self) -> u64 { self.swa_ring_bytes() + self.pending_bytes() + self.dspark_ring_bytes() }
}
