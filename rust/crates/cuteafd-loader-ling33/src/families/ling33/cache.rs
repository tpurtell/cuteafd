//! Ling-3.3-flash KV cache, CSA index cache, KDA recurrent/conv state, CSA open tails,
//! and verify-by-replay buffers, rankwise, in exact layouts shared by planner and engine.
//!
//! | Owner (per coordinator card) | Sized by | Bytes |
//! |---|---|---|
//! | MLA KV cache (`banks` owned MLA layers) | pool pages of [`PAGE_ROWS`] (64) tokens + 1 padding page | `owned_mla * (history_pages + 1) * page_bytes` |
//! | CSA index cache (`banks` owned MLA layers) | index pages of 64 pools (256 tokens = 4 KV pages) + 1 padding page | `owned_mla * (index_pages + 1) * 8,448` |
//! | KDA recurrent state (63 layers) | `CONCURRENCY` state slots | `63 * slots * (64/gpus) * 128 * 128 * {4 FP32, 2 BF16}` |
//! | KDA short-conv state (63 layers) | `CONCURRENCY` state slots | `63 * slots * 3 * 3 * (8192/gpus) * 2` (BF16) |
//! | CSA open tails (`owned_mla` layers) | `CONCURRENCY` state slots | `owned_mla * slots * 1,680` |
//! | KDA verify replay (63 layers) | decode capacity (64 or 128) | `63 * rows * ((64/gpus)*(3*128+1)*4 + 3*(8192/gpus)*2)` |
//! | CSA index replay (`owned_mla` layers) | decode capacity (64 or 128) | `owned_mla * rows * 640` |
//! | Retained prefix marks | mark slots | `marks * (kda_slot + owned_mla * 1,680 + bms_open_page)` |
//!
//! On TP2, KDA splits heads across both cards (`32` heads/card) while the 9 Sparse MLA layers
//! are whole-owned as [`MlaOwners`] says: alternately (`[7,23,39,55,71]` = 5 layers on GPU 0,
//! `[15,31,47,63]` = 4 layers on GPU 1), or `[15,47]` on GPU 1 and the other seven on GPU 0 when a
//! drafter takes GPU 1's memory and no Spark has experts. KV cache, CSA index cache, CSA open tails, and CSA replay
//! are only on the owner card.
use super::{Ling33Attention, Ling33Config};
use anyhow::{ensure, Context, Result};
use cuteafd_core::MlaKvLayout;
use cuteafd_loader_placement::serving_capacity::RankCacheGeometry;
use std::ops::Range;

/// Tokens per MLA KV page (and per logical pool unit).
pub const PAGE_ROWS: usize = 64;
/// Tokens compressed into one CSA index pool (`index_compress_ratio = 4`).
pub const INDEX_RATIO: usize = 4;
/// Pooled indexer keys per CSA index page (`64` pools = `256` tokens = `4` MLA KV pages).
pub const INDEX_POOLS_PER_PAGE: usize = 64;
/// Tokens covered by one CSA index page.
pub const INDEX_TOKENS_PER_PAGE: usize = INDEX_POOLS_PER_PAGE * INDEX_RATIO;
/// One pooled CSA indexer key: 128 E4M3 values + 4-byte FP32 scale.
pub const INDEX_RECORD_BYTES: usize = 132;
/// One CSA index page: `64 * 132 = 8,448` bytes.
pub const INDEX_PAGE_BYTES: usize = INDEX_POOLS_PER_PAGE * INDEX_RECORD_BYTES;
/// CSA open tail per `(mla_layer, request_slot)`:
/// 16 B header (`i32 count` in `0..3` + pad) + 128 B BF16 block-0 `(cos[32], sin[32])`
/// + `3 * 512 B` BF16 raw `(wk[128], wk_gate[128])` = `1,680` bytes (T2 `LING33_CSA_TAIL_BYTES`).
pub const CSA_TAIL_BYTES: usize = 1680;
/// CSA verify replay record per `(mla_layer, verify_row)`:
/// 512 B BF16 `(wk[128], wk_gate[128])` + 128 B BF16 `(cos[32], sin[32])` = `640` bytes (`[320]` BF16).
pub const CSA_REPLAY_ROW_BYTES: usize = 640;
/// BF16 elements per CSA verify replay row (`320`).
pub const CSA_REPLAY_ROW_ELEMS: usize = CSA_REPLAY_ROW_BYTES / 2;
/// Trailing padding page in every latent and index bank for masked decode rows.
pub const PADDING_PAGES: usize = 1;
/// Default per-lane decode/verify row budget.
pub const DECODE_ROWS: usize = 64;
/// Widest supported per-lane decode/verify row budget.
pub const WIDE_DECODE_ROWS: usize = 128;
/// Maximum decode/verify row budget for BMS MLA KV modes.
pub const BMS_DECODE_ROWS: usize = 64;

/// KDA recurrent-state storage precision (FP32 default, BF16 opt-in via `KDA_STATE`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum KdaState {
    #[default]
    F32,
    Bf16,
}

impl KdaState {
    pub fn from_storage(
        state: cuteafd_loader_placement::family_options::KdaStateStorage,
    ) -> std::result::Result<Self, &'static str> {
        use cuteafd_loader_placement::family_options::KdaStateStorage;
        match state {
            KdaStateStorage::F32 => Ok(Self::F32),
            KdaStateStorage::Bf16 => Ok(Self::Bf16),
            KdaStateStorage::Bf16Tile => Err("Ling-3.3-flash KDA_STATE must be f32 or bf16"),
        }
    }

    pub const fn bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::Bf16 => 2,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::F32 => "fp32",
            Self::Bf16 => "bf16",
        }
    }

    /// Suffix used in T2 `ling33_kda_core` / `ling33_kda_commit_c` program names.
    pub const fn program_suffix(self) -> &'static str {
        match self {
            Self::F32 => "",
            Self::Bf16 => "_bf16",
        }
    }
}

/// Which card owns which whole MLA layer when two cards share the model. The KV pool ends where the
/// fuller card is full, so the card with less room for records gets fewer of the layers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum MlaOwners {
    /// By turns: `[7, 23, 39, 55, 71]` on GPU 0 and `[15, 31, 47, 63]` on GPU 1.
    #[default]
    ByTurns,
    /// Every fourth layer, `[15, 47]`, on GPU 1 and the other seven on GPU 0.
    MostOnFirst,
}

impl MlaOwners {
    /// The owners of a launch. A drafter is whole on the second of two cards ([`super::draft::DraftHome`])
    /// and leaves that card less room. With Sparks the layers stay by turns: several prefill units are in
    /// flight then, and two could wait for GPU 0's layers at once, which nobody has measured (#1483).
    pub const fn of(cards: usize, sparks: usize, drafts: bool) -> Self {
        if cards == 2 && sparks == 0 && drafts { Self::MostOnFirst } else { Self::ByTurns }
    }

    /// The card that owns global MLA bank `bank` (`0..9`) on `cards` cards.
    pub const fn card(self, bank: usize, cards: usize) -> usize {
        match (cards, self) {
            (0 | 1, _) => 0,
            (_, Self::ByTurns) => bank % cards,
            (_, Self::MostOnFirst) => (bank % 4 == 1) as usize,
        }
    }
}

/// Whole MLA owner card of `layer` on `ranks` coordinator GPUs.
pub fn mla_owner(cfg: &Ling33Config, layer: usize, ranks: usize, owners: MlaOwners) -> Option<usize> {
    Some(owners.card(mla_bank(cfg, layer)?, ranks))
}

/// Global MLA bank ordinal (`0..9`) of `layer`, or `None` if `layer` is KDA.
pub fn mla_bank(cfg: &Ling33Config, layer: usize) -> Option<usize> {
    if cfg.attention.get(layer) != Some(&Ling33Attention::SparseMla) {
        return None;
    }
    Some(
        cfg.attention[..layer]
            .iter()
            .filter(|&&a| a == Ling33Attention::SparseMla)
            .count(),
    )
}

/// Global KDA ordinal (`0..63`) of `layer`, or `None` if `layer` is SparseMla.
pub fn kda_ordinal(cfg: &Ling33Config, layer: usize) -> Option<usize> {
    if cfg.attention.get(layer) != Some(&Ling33Attention::Kda) {
        return None;
    }
    Some(
        cfg.attention[..layer]
            .iter()
            .filter(|&&a| a == Ling33Attention::Kda)
            .count(),
    )
}

/// Owned MLA layer numbers on card `gpu` of `gpus`, in rising layer order.
pub fn owned_mla_layers(cfg: &Ling33Config, gpu: usize, gpus: usize, owners: MlaOwners) -> Vec<usize> {
    cfg.mla_layers()
        .into_iter()
        .filter(|&layer| mla_owner(cfg, layer, gpus, owners) == Some(gpu))
        .collect()
}

/// Number of CSA index pages needed by a single sequence covering `kv_pages` MLA KV pages.
/// Each CSA index page stores 64 pools = 256 tokens = 4 MLA KV pages of 64 tokens.
pub const fn index_pages(history_pages: usize) -> usize {
    history_pages.div_ceil(INDEX_RATIO)
}

/// Number of pool-wide CSA index pages covering `history_pages` MLA KV pages.
/// With 256-token cache units (`INDEX_TOKENS_PER_PAGE`), unit `u` pairs record pages
/// `4u..=4u+3` with index page `u`, so `history_pages.div_ceil(4)` is exact (`#45909`).
/// The `_sequences` parameter is retained for signature stability.
pub const fn pool_index_pages(history_pages: usize, _sequences: usize) -> usize {
    index_pages(history_pages)
}

/// Maps a logical MLA KV page id (`kv_page`) to `(logical_index_page, first_pool_in_index_page)`.
/// Logical KV page `p` (tokens `64p..64p+64`) occupies pools `(p % 4) * 16 .. (p % 4) * 16 + 16`
/// inside CSA index page `p / 4`.
pub const fn index_page_for_kv_page(kv_page: usize) -> (usize, usize) {
    (kv_page / INDEX_RATIO, (kv_page % INDEX_RATIO) * (PAGE_ROWS / INDEX_RATIO))
}

/// Refuse a KV format / decode-row combination that no exported program runs.
pub fn check_record(kv_cache: MlaKvLayout, decode_rows: usize) -> Result<()> {
    ensure!(
        (1..=WIDE_DECODE_ROWS).contains(&decode_rows),
        "Ling-3.3-flash decode programs cover 1..={WIDE_DECODE_ROWS} rows, not {decode_rows}"
    );
    ensure!(
        !kv_cache.is_bms() || decode_rows <= BMS_DECODE_ROWS,
        "MLA_KV_CACHE={} BMS pages stage one 64-row open page per request per step: DECODE_ROWS {decode_rows} \
         exceeds {BMS_DECODE_ROWS} (owner {})",
        kv_cache.label(),
        cuteafd_core::KV_BMS_STAGING_OWNER
    );
    Ok(())
}

/// One card's MLA KV cache and CSA index cache layout for the MLA layers it owns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheLayout {
    pub gpu: usize,
    pub gpus: usize,
    pub owners: MlaOwners,
    pub kv_cache: MlaKvLayout,
    /// MLA KV pool pages (64 tokens/page) on this card.
    pub history_pages: usize,
    /// CSA index pool pages (64 pools = 256 tokens = 4 KV pages) on this card.
    pub index_history_pages: usize,
    /// Bytes per MLA KV page of one layer.
    pub page_bytes: usize,
    /// Bytes per CSA index page of one layer (`8,448`).
    pub index_page_bytes: usize,
    /// Number of MLA layers owned by this card (`9` on 1 GPU; on TP2 `5` and `4`, or `7` and `2`: [`MlaOwners`]).
    pub banks: usize,
    /// Number of CSA index banks owned by this card (equals `banks`).
    pub index_banks: usize,
    /// Global MLA bank ordinals (`0..9`) owned by this card, in ascending order.
    pub owned_banks: Vec<usize>,
    /// Global decoder layer numbers of the MLA layers owned by this card.
    pub owned_layers: Vec<usize>,
}

impl CacheLayout {
    pub fn new(
        cfg: &Ling33Config,
        gpus: usize,
        owners: MlaOwners,
        gpu: usize,
        kv_cache: MlaKvLayout,
        history_pages: usize,
        sequences: usize,
    ) -> Result<Self> {
        ensure!(
            matches!(gpus, 1 | 2) && gpu < gpus && history_pages > 0 && sequences > 0,
            "invalid Ling-3.3-flash cache geometry (gpus={gpus}, gpu={gpu}, history_pages={history_pages}, sequences={sequences})"
        );
        let owned_layers = owned_mla_layers(cfg, gpu, gpus, owners);
        let owned_banks: Vec<usize> = owned_layers
            .iter()
            .map(|&layer| mla_bank(cfg, layer).expect("MLA layer has bank ordinal"))
            .collect();
        let banks = owned_banks.len();
        Ok(Self {
            gpu,
            gpus,
            owners,
            kv_cache,
            history_pages,
            index_history_pages: pool_index_pages(history_pages, sequences),
            page_bytes: kv_cache.page_bytes(cfg.qk_rope_dim, PAGE_ROWS),
            index_page_bytes: INDEX_PAGE_BYTES,
            banks,
            index_banks: banks,
            owned_banks,
            owned_layers,
        })
    }

    /// Local bank index (`0..self.banks`) for global MLA bank `global_bank`, if owned by this card.
    pub fn local_bank(&self, global_bank: usize) -> Option<usize> {
        self.owned_banks.iter().position(|&b| b == global_bank)
    }

    /// Page id of the trailing padding page in each MLA KV bank.
    pub const fn padding_page(&self) -> usize {
        self.history_pages
    }

    /// Page id of the trailing padding page in each CSA index bank.
    pub const fn index_padding_page(&self) -> usize {
        self.index_history_pages
    }

    /// Byte range of local MLA KV bank `local_bank` (`0..self.banks`) in the KV allocation.
    pub fn bank(&self, local_bank: usize) -> Range<usize> {
        assert!(local_bank < self.banks, "Ling-3.3-flash card {} has no MLA bank {local_bank}", self.gpu);
        let stride = (self.history_pages + PADDING_PAGES) * self.page_bytes;
        local_bank * stride..(local_bank + 1) * stride
    }

    /// Byte range of local CSA index bank `local_bank` (`0..self.index_banks`) in the index allocation.
    pub fn index_bank(&self, local_bank: usize) -> Range<usize> {
        assert!(
            local_bank < self.index_banks,
            "Ling-3.3-flash card {} has no CSA index bank {local_bank}",
            self.gpu
        );
        let stride = (self.index_history_pages + PADDING_PAGES) * self.index_page_bytes;
        local_bank * stride..(local_bank + 1) * stride
    }

    /// MLA KV bytes added across all owned banks by one pool page (64 tokens).
    pub const fn page_stride(&self) -> usize {
        self.banks * self.page_bytes
    }

    /// CSA index bytes added across all owned index banks by one index page (64 pools = 256 tokens = 4 KV pages).
    pub const fn index_page_stride(&self) -> usize {
        self.index_banks * self.index_page_bytes
    }

    /// Bytes on this card for one 256-token cache unit: 4 MLA KV record pages (`4u..=4u+3`)
    /// plus 1 CSA index page (`u`) across every owned MLA layer (`176,384 B` each with
    /// FP8 records, so `1,587,456 B` on 1 GPU).
    pub fn unit_bytes(&self) -> Result<usize> {
        self.page_stride()
            .checked_mul(INDEX_RATIO)
            .and_then(|kv| kv.checked_add(self.index_page_stride()))
            .context("Ling-3.3-flash 256-token cache unit overflow")
    }

    /// Exact MLA KV allocation size on this card (including 1 padding page per owned bank).
    pub fn bytes(&self) -> Result<usize> {
        self.page_stride()
            .checked_mul(self.history_pages + PADDING_PAGES)
            .context("Ling-3.3-flash MLA KV cache overflow")
    }

    /// Exact CSA index allocation size on this card (including 1 padding page per owned bank).
    pub fn index_bytes(&self) -> Result<usize> {
        self.index_page_stride()
            .checked_mul(self.index_history_pages + PADDING_PAGES)
            .context("Ling-3.3-flash CSA index cache overflow")
    }

    /// Number of `i32` entries in this card's `pool_logical` map (one per CSA index page plus
    /// 1 trailing padding page entry, consumed by `ling33_index_expand` across the whole index pool).
    pub const fn pool_logical_entries(&self) -> usize {
        self.index_history_pages + PADDING_PAGES
    }

    /// Exact device byte size of this card's `pool_logical` (`[pool_pages] i32`) map.
    pub fn pool_logical_bytes(&self) -> Result<usize> {
        self.pool_logical_entries()
            .checked_mul(4)
            .context("Ling-3.3-flash CSA pool_logical overflow")
    }
}

fn product(what: &str, factors: &[usize]) -> Result<usize> {
    factors
        .iter()
        .try_fold(1usize, |acc, &f| acc.checked_mul(f))
        .with_context(|| format!("Ling-3.3-flash {what} overflow"))
}

/// One coordinator card's KDA state geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KdaLayout {
    pub layers: usize,
    /// Heads owned by this card (`64` on 1 GPU, `32` on TP2).
    pub heads: usize,
    pub head_dim: usize,
    /// Short-conv history taps (`conv_kernel - 1 = 3`).
    pub conv_taps: usize,
    pub state: KdaState,
}

impl KdaLayout {
    pub fn new(cfg: &Ling33Config, gpus: usize, state: KdaState) -> Result<Self> {
        ensure!(
            matches!(gpus, 1 | 2) && cfg.heads % gpus == 0,
            "Ling-3.3-flash KDA splits {} heads over 1 or 2 cards, not {gpus}",
            cfg.heads
        );
        Ok(Self {
            layers: cfg.kda_layers().len(),
            heads: cfg.heads / gpus,
            head_dim: cfg.kda_head_dim,
            conv_taps: cfg.conv_kernel - 1,
            state,
        })
    }

    /// `q`/`k`/`v`/`f`/`g` channels on this card (`8192 / gpus`).
    pub const fn channels(&self) -> usize {
        self.heads * self.head_dim
    }

    /// Recurrent state bytes for one `(layer, slot)`.
    pub fn recurrent_layer_slot_bytes(&self) -> Result<usize> {
        product("KDA recurrent layer-slot", &[self.heads, self.head_dim, self.head_dim, self.state.bytes()])
    }

    /// Recurrent state bytes for one slot across all 63 KDA layers.
    pub fn recurrent_slot_bytes(&self) -> Result<usize> {
        product("KDA recurrent slot", &[self.layers, self.recurrent_layer_slot_bytes()?])
    }

    /// Short-conv state bytes for one `(layer, slot)`: `[3, 3 * channels]` BF16.
    pub fn conv_layer_slot_bytes(&self) -> Result<usize> {
        product("KDA conv layer-slot", &[self.conv_taps, 3, self.channels(), 2])
    }

    /// Short-conv state bytes for one slot across all 63 KDA layers.
    pub fn conv_slot_bytes(&self) -> Result<usize> {
        product("KDA conv slot", &[self.layers, self.conv_layer_slot_bytes()?])
    }

    /// Combined KDA recurrent + conv bytes for one request slot (or one retained mark).
    pub fn slot_bytes(&self) -> Result<usize> {
        self.recurrent_slot_bytes()?
            .checked_add(self.conv_slot_bytes()?)
            .context("Ling-3.3-flash KDA slot overflow")
    }

    /// Verify-by-replay bytes for one KDA layer at `rows` decode/verify rows
    /// (matches `kda_replay_layout(heads, 3 * channels, rows)` in T2 `ling33_csa.py`).
    pub fn replay_layer_bytes(&self, rows: usize) -> Result<usize> {
        let kdv = product("KDA k/d/v replay", &[rows, self.heads, 3, self.head_dim, 4])?;
        let beta = product("KDA beta replay", &[rows, self.heads, 4])?;
        let conv = product("KDA conv replay", &[rows, 3, self.channels(), 2])?;
        kdv.checked_add(beta)
            .and_then(|n| n.checked_add(conv))
            .context("Ling-3.3-flash KDA layer replay overflow")
    }

    /// Verify-by-replay bytes across all 63 KDA layers at `rows`.
    pub fn replay_bytes(&self, rows: usize) -> Result<usize> {
        product("KDA replay", &[self.layers, self.replay_layer_bytes(rows)?])
    }
}

/// Complete persistent per-slot & per-step state layout on one coordinator card:
/// KDA recurrent state, KDA short-conv state, CSA open tails (`1,680 B/slot`),
/// KDA verify replay, CSA index replay (`640 B/row`), and retained prefix marks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateLayout {
    pub gpu: usize,
    pub gpus: usize,
    pub owners: MlaOwners,
    pub kda: KdaLayout,
    pub kv_cache: MlaKvLayout,
    /// MLA / CSA index layers owned by this card (as [`CacheLayout::banks`]).
    pub mla_layers: usize,
    pub owned_mla_layers: Vec<usize>,
    /// Live sequence state slots (`CONCURRENCY`).
    pub slots: usize,
    /// Device-resident retained prefix marks.
    pub marks: usize,
    /// Compiled replay capacity (`64` or `128`).
    pub decode_capacity: usize,
}

impl StateLayout {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cfg: &Ling33Config,
        gpus: usize,
        owners: MlaOwners,
        gpu: usize,
        kv_cache: MlaKvLayout,
        kda_state: KdaState,
        slots: usize,
        marks: usize,
        decode_rows: usize,
    ) -> Result<Self> {
        ensure!(
            matches!(gpus, 1 | 2) && gpu < gpus && slots > 0,
            "invalid Ling-3.3-flash state layout (gpus={gpus}, gpu={gpu}, slots={slots})"
        );
        check_record(kv_cache, decode_rows)?;
        let kda = KdaLayout::new(cfg, gpus, kda_state)?;
        let owned = owned_mla_layers(cfg, gpu, gpus, owners);
        let decode_capacity = if decode_rows > DECODE_ROWS { WIDE_DECODE_ROWS } else { DECODE_ROWS };
        Ok(Self {
            gpu,
            gpus,
            owners,
            kda,
            kv_cache,
            mla_layers: owned.len(),
            owned_mla_layers: owned,
            slots,
            marks,
            decode_capacity,
        })
    }

    /// Total KDA recurrent state bytes across `[63, slots, heads/gpus, 128, 128]`.
    pub fn kda_state_bytes(&self) -> Result<usize> {
        product("KDA state buffer", &[self.slots, self.kda.recurrent_slot_bytes()?])
    }

    /// Total KDA short-conv state bytes across `[63, slots, 3, 3 * W]` BF16.
    pub fn kda_conv_bytes(&self) -> Result<usize> {
        product("KDA conv buffer", &[self.slots, self.kda.conv_slot_bytes()?])
    }

    /// Total CSA open-tail bytes across `[owned_mla_layers, slots, 1680]`.
    pub fn tails_bytes(&self) -> Result<usize> {
        product("CSA open tails", &[self.mla_layers, self.slots, CSA_TAIL_BYTES])
    }

    /// Total KDA verify replay buffer bytes across `[63, replay_layer_bytes]`.
    pub fn kda_replay_bytes(&self) -> Result<usize> {
        self.kda.replay_bytes(self.decode_capacity)
    }

    /// Total CSA index replay buffer bytes across `[owned_mla_layers, decode_capacity, 640]`.
    pub fn index_replay_bytes(&self) -> Result<usize> {
        product("CSA index replay", &[self.mla_layers, self.decode_capacity, CSA_REPLAY_ROW_BYTES])
    }

    /// Extra BMS open-page bytes carried in one prefix mark on this card (0 for non-BMS).
    pub fn bms_open_mark_bytes(&self) -> Result<usize> {
        if !self.kv_cache.is_bms() {
            return Ok(0);
        }
        product(
            "BMS open mark",
            &[self.mla_layers, PAGE_ROWS, cuteafd_core::KV_BMS_MLA_CHANNELS, 2],
        )
    }

    /// Layout and byte ranges of one retained prefix mark on this card.
    pub fn mark_layout(&self) -> Result<MarkLayout> {
        let kda_state_layer_bytes = self.kda.recurrent_layer_slot_bytes()?;
        let kda_conv_layer_bytes = self.kda.conv_layer_slot_bytes()?;
        let kda_state_bytes = self.kda.recurrent_slot_bytes()?;
        let kda_conv_bytes = self.kda.conv_slot_bytes()?;
        let kda_bytes = kda_state_bytes
            .checked_add(kda_conv_bytes)
            .context("Ling-3.3-flash KDA mark bytes overflow")?;
        let csa_tail_bytes = product("CSA mark tails", &[self.mla_layers, CSA_TAIL_BYTES])?;
        let bms_open_bytes = self.bms_open_mark_bytes()?;
        let layout = MarkLayout {
            kda_layers: self.kda.layers,
            mla_layers: self.mla_layers,
            kda_state_layer_bytes,
            kda_conv_layer_bytes,
            kda_state_bytes,
            kda_conv_bytes,
            kda_bytes,
            csa_tail_bytes,
            bms_open_bytes,
        };
        let _ = layout.bytes()?;
        Ok(layout)
    }

    /// Bytes of one retained prefix mark on this card:
    /// one slot's KDA state + KDA conv + owned MLA CSA tails (+ BMS open pages when BMS).
    pub fn mark_bytes(&self) -> Result<usize> {
        self.mark_layout()?.bytes()
    }

    /// Total device-resident retained prefix mark bytes on this card (`marks * mark_bytes()`).
    pub fn marks_bytes(&self) -> Result<usize> {
        product("prefix marks", &[self.marks, self.mark_bytes()?])
    }

    /// Byte range of retained prefix mark `mark` (`0..self.marks`) in `ling33.r{gpu}.marks`.
    pub fn mark(&self, mark: usize) -> Range<usize> {
        assert!(mark < self.marks, "prefix mark {mark} >= {}", self.marks);
        self.mark_layout().expect("checked").mark(mark)
    }

    /// Byte ranges of retained prefix mark `mark` (`0..self.marks`) and its four contiguous parts
    /// in fixed order (`kda_state`, `kda_conv`, `csa_tails`, `bms_rows`) inside `ling33.r{gpu}.marks`.
    pub fn mark_parts(&self, mark: usize) -> MarkRanges {
        assert!(mark < self.marks, "prefix mark {mark} >= {}", self.marks);
        self.mark_layout().expect("checked").mark_parts(mark)
    }

    /// Byte range of KDA layer `kda_layer` (`0..63`) recurrent state inside retained mark `mark`.
    pub fn mark_kda_state(&self, mark: usize, kda_layer: usize) -> Range<usize> {
        assert!(mark < self.marks, "prefix mark {mark} >= {}", self.marks);
        self.mark_layout().expect("checked").mark_kda_state(mark, kda_layer)
    }

    /// Byte range of KDA layer `kda_layer` (`0..63`) convolution tail inside retained mark `mark`.
    pub fn mark_kda_conv(&self, mark: usize, kda_layer: usize) -> Range<usize> {
        assert!(mark < self.marks, "prefix mark {mark} >= {}", self.marks);
        self.mark_layout().expect("checked").mark_kda_conv(mark, kda_layer)
    }

    /// Byte range of local MLA layer `local_mla_layer` CSA open tail inside retained mark `mark`.
    pub fn mark_csa_tail(&self, mark: usize, local_mla_layer: usize) -> Range<usize> {
        assert!(mark < self.marks, "prefix mark {mark} >= {}", self.marks);
        self.mark_layout().expect("checked").mark_csa_tail(mark, local_mla_layer)
    }

    /// Byte range of local MLA layer `local_mla_layer` BMS open-page rows inside retained mark `mark`.
    pub fn mark_bms_rows(&self, mark: usize, local_mla_layer: usize) -> Range<usize> {
        assert!(mark < self.marks, "prefix mark {mark} >= {}", self.marks);
        self.mark_layout().expect("checked").mark_bms_rows(mark, local_mla_layer)
    }

    /// Byte range of KDA layer `kda_layer` (`0..63`) in the `kda_state` allocation (`[layers, slots, ...]`).
    pub fn layer_state(&self, kda_layer: usize) -> Range<usize> {
        assert!(kda_layer < self.kda.layers, "no KDA layer ordinal {kda_layer}");
        let per_slot = self.kda.recurrent_layer_slot_bytes().expect("checked");
        let per_layer = self.slots * per_slot;
        kda_layer * per_layer..(kda_layer + 1) * per_layer
    }

    /// Byte range of `(kda_layer, slot)` in the `kda_state` allocation.
    pub fn slot(&self, kda_layer: usize, slot: usize) -> Range<usize> {
        assert!(slot < self.slots, "KDA slot {slot} >= {}", self.slots);
        let layer = self.layer_state(kda_layer);
        let per_slot = self.kda.recurrent_layer_slot_bytes().expect("checked");
        let start = layer.start + slot * per_slot;
        start..start + per_slot
    }

    /// Byte range of KDA layer `kda_layer` (`0..63`) in the `kda_conv` allocation (`[layers, slots, ...]`).
    pub fn conv_layer(&self, kda_layer: usize) -> Range<usize> {
        assert!(kda_layer < self.kda.layers, "no KDA layer ordinal {kda_layer}");
        let per_slot = self.kda.conv_layer_slot_bytes().expect("checked");
        let per_layer = self.slots * per_slot;
        kda_layer * per_layer..(kda_layer + 1) * per_layer
    }

    /// Byte range of `(kda_layer, slot)` in the `kda_conv` allocation.
    pub fn conv_slot(&self, kda_layer: usize, slot: usize) -> Range<usize> {
        assert!(slot < self.slots, "KDA conv slot {slot} >= {}", self.slots);
        let layer = self.conv_layer(kda_layer);
        let per_slot = self.kda.conv_layer_slot_bytes().expect("checked");
        let start = layer.start + slot * per_slot;
        start..start + per_slot
    }

    /// Byte range of `(local_index_layer, slot)` in the CSA `tails` allocation (`[mla_layers, slots, 1680]`).
    pub fn tail(&self, local_index_layer: usize, slot: usize) -> Range<usize> {
        assert!(
            local_index_layer < self.mla_layers,
            "card {} has no local CSA index layer {local_index_layer}",
            self.gpu
        );
        assert!(slot < self.slots, "CSA tail slot {slot} >= {}", self.slots);
        let start = (local_index_layer * self.slots + slot) * CSA_TAIL_BYTES;
        start..start + CSA_TAIL_BYTES
    }

    /// Byte range of KDA layer `kda_layer` (`0..63`) in `kda_replay`.
    pub fn kda_replay_layer(&self, kda_layer: usize) -> Range<usize> {
        assert!(kda_layer < self.kda.layers, "no KDA replay layer ordinal {kda_layer}");
        let per_layer = self.kda.replay_layer_bytes(self.decode_capacity).expect("checked");
        kda_layer * per_layer..(kda_layer + 1) * per_layer
    }

    /// Byte range of `local_index_layer` (`0..self.mla_layers`) in `index_replay` (`[mla_layers, decode_capacity, 640]`).
    pub fn index_replay_layer(&self, local_index_layer: usize) -> Range<usize> {
        assert!(
            local_index_layer < self.mla_layers,
            "card {} has no local CSA replay layer {local_index_layer}",
            self.gpu
        );
        let per_layer = self.decode_capacity * CSA_REPLAY_ROW_BYTES;
        local_index_layer * per_layer..(local_index_layer + 1) * per_layer
    }
}

/// Contiguous byte ranges of one retained prefix mark and its four parts in fixed order:
/// KDA recurrent states, KDA short-conv tails, CSA open tails, and BMS open-page rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MarkRanges {
    pub total: Range<usize>,
    pub kda_state: Range<usize>,
    pub kda_conv: Range<usize>,
    pub csa_tails: Range<usize>,
    pub bms_rows: Range<usize>,
}

/// Snapshot layout of one retained prefix mark on one card, with its four parts packed
/// contiguously in fixed order: KDA recurrent states, KDA short-conv tails, CSA open tails,
/// and BMS open-page rows (`#45909`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MarkLayout {
    pub kda_layers: usize,
    pub mla_layers: usize,
    pub kda_state_layer_bytes: usize,
    pub kda_conv_layer_bytes: usize,
    pub kda_state_bytes: usize,
    pub kda_conv_bytes: usize,
    /// Combined KDA recurrent + conv bytes (`kda_state_bytes + kda_conv_bytes`).
    pub kda_bytes: usize,
    pub csa_tail_bytes: usize,
    pub bms_open_bytes: usize,
}

impl MarkLayout {
    pub fn new(
        cfg: &Ling33Config,
        gpus: usize,
        owners: MlaOwners,
        gpu: usize,
        kv_cache: MlaKvLayout,
        kda_state: KdaState,
    ) -> Result<Self> {
        StateLayout::new(cfg, gpus, owners, gpu, kv_cache, kda_state, 1, 1, DECODE_ROWS)?.mark_layout()
    }

    pub fn bytes(&self) -> Result<usize> {
        self.kda_state_bytes
            .checked_add(self.kda_conv_bytes)
            .and_then(|n| n.checked_add(self.csa_tail_bytes))
            .and_then(|n| n.checked_add(self.bms_open_bytes))
            .context("Ling-3.3-flash mark layout overflow")
    }

    /// Byte ranges of one mark's four parts relative to `base` in fixed order:
    /// KDA recurrent states, KDA short-conv tails, CSA open tails, BMS open-page rows.
    pub fn ranges_at(&self, base: usize) -> MarkRanges {
        let state_end = base + self.kda_state_bytes;
        let conv_end = state_end + self.kda_conv_bytes;
        let tails_end = conv_end + self.csa_tail_bytes;
        let bms_end = tails_end + self.bms_open_bytes;
        MarkRanges {
            total: base..bms_end,
            kda_state: base..state_end,
            kda_conv: state_end..conv_end,
            csa_tails: conv_end..tails_end,
            bms_rows: tails_end..bms_end,
        }
    }

    /// Byte ranges of one mark's four parts relative to `0` (`0..bytes()`).
    pub fn parts(&self) -> MarkRanges {
        self.ranges_at(0)
    }

    /// Byte range of mark `slot` inside a contiguous marks buffer.
    pub fn mark(&self, slot: usize) -> Range<usize> {
        let stride = self.bytes().expect("checked");
        slot * stride..(slot + 1) * stride
    }

    /// Byte ranges of mark `slot` and its four parts inside a contiguous marks buffer.
    pub fn mark_parts(&self, slot: usize) -> MarkRanges {
        let stride = self.bytes().expect("checked");
        self.ranges_at(slot * stride)
    }

    /// Byte range of KDA layer `kda_layer` (`0..self.kda_layers`) recurrent state inside mark `slot`.
    pub fn mark_kda_state(&self, slot: usize, kda_layer: usize) -> Range<usize> {
        assert!(kda_layer < self.kda_layers, "no KDA layer ordinal {kda_layer}");
        let start = self.mark_parts(slot).kda_state.start + kda_layer * self.kda_state_layer_bytes;
        start..start + self.kda_state_layer_bytes
    }

    /// Byte range of KDA layer `kda_layer` (`0..self.kda_layers`) short-conv tail inside mark `slot`.
    pub fn mark_kda_conv(&self, slot: usize, kda_layer: usize) -> Range<usize> {
        assert!(kda_layer < self.kda_layers, "no KDA layer ordinal {kda_layer}");
        let start = self.mark_parts(slot).kda_conv.start + kda_layer * self.kda_conv_layer_bytes;
        start..start + self.kda_conv_layer_bytes
    }

    /// Byte range of local MLA layer `local_mla_layer` CSA open tail inside mark `slot`.
    pub fn mark_csa_tail(&self, slot: usize, local_mla_layer: usize) -> Range<usize> {
        assert!(local_mla_layer < self.mla_layers, "no local MLA layer {local_mla_layer}");
        let start = self.mark_parts(slot).csa_tails.start + local_mla_layer * CSA_TAIL_BYTES;
        start..start + CSA_TAIL_BYTES
    }

    /// Byte range of local MLA layer `local_mla_layer` BMS open-page rows inside mark `slot`.
    pub fn mark_bms_rows(&self, slot: usize, local_mla_layer: usize) -> Range<usize> {
        assert!(local_mla_layer < self.mla_layers, "no local MLA layer {local_mla_layer}");
        let per_layer = if self.mla_layers == 0 { 0 } else { self.bms_open_bytes / self.mla_layers };
        let start = self.mark_parts(slot).bms_rows.start + local_mla_layer * per_layer;
        start..start + per_layer
    }
}

/// Host prefix cache geometry shared by offline admission and live prefix retention (`T8b`):
/// - `unit_rows = 256` (`INDEX_TOKENS_PER_PAGE`: 4 MLA record pages `4u..=4u+3` + 1 CSA index page `u`)
/// - `page_bytes = sum_gpu CacheLayout::unit_bytes()` (`1,587,456 B` across all 9 MLA layers with FP8 records)
/// - `mark_bytes = sum_gpu MarkLayout::bytes()` (`273,546,000 B` FP32 KDA / `141,425,424 B` BF16 KDA, non-BMS), and
///   `draft_mark`, the drafter's part of a mark, if the launch drafts
pub fn host_cache_geometry(
    cfg: &Ling33Config,
    gpus: usize,
    kv_cache: MlaKvLayout,
    kda_state: KdaState,
    draft_mark: usize,
) -> Result<cuteafd_core::prefix::HostCacheGeometry> {
    // A copy has the bytes of every layer, so its size is the same whichever card owns them.
    let owners = MlaOwners::ByTurns;
    let mut unit_bytes = 0u64;
    let mut mark_bytes = draft_mark as u64;
    for gpu in 0..gpus {
        let cache = CacheLayout::new(cfg, gpus, owners, gpu, kv_cache, INDEX_RATIO, 1)?;
        unit_bytes = unit_bytes
            .checked_add(cache.unit_bytes()? as u64)
            .context("Ling-3.3-flash host prefix unit bytes overflow")?;
        let mark = MarkLayout::new(cfg, gpus, owners, gpu, kv_cache, kda_state)?.bytes()? as u64;
        mark_bytes = mark_bytes
            .checked_add(mark)
            .context("Ling-3.3-flash host prefix mark bytes overflow")?;
    }
    Ok(cuteafd_core::prefix::HostCacheGeometry {
        unit_rows: INDEX_TOKENS_PER_PAGE as u64,
        page_bytes: unit_bytes,
        mark_bytes,
        draft_bytes: 0,
        draft_page_bytes: 0,
    })
}

/// Total per-rank cache geometry reported by `FamilyModel::cache_geometry`: that of the target alone, without a drafter.
pub fn rank_geometry(
    cfg: &Ling33Config,
    gpu: usize,
    gpus: usize,
    kv_cache: MlaKvLayout,
    kda_state: KdaState,
    decode_rows: usize,
) -> Result<RankCacheGeometry> {
    check_record(kv_cache, decode_rows)?;
    let cache = CacheLayout::new(cfg, gpus, MlaOwners::ByTurns, gpu, kv_cache, 1, 1)?;
    let state = StateLayout::new(cfg, gpus, MlaOwners::ByTurns, gpu, kv_cache, kda_state, 1, 1, decode_rows)?;
    // 1 KV page (64 tokens) = 1/4 CSA index page = 16 pools * 132 B = 2,112 B per owned MLA layer.
    let index_per_kv_page = cache.index_banks * (PAGE_ROWS / INDEX_RATIO) * INDEX_RECORD_BYTES;
    Ok(RankCacheGeometry {
        persistent_unit_bytes: (cache.page_stride() + index_per_kv_page) as u64,
        pool_metadata_unit_bytes: 0,
        active_state_per_sequence_bytes: (state.kda.slot_bytes()? + state.mla_layers * CSA_TAIL_BYTES) as u64,
        retained_mark_bytes: state.mark_bytes()? as u64,
        speculative_replay_bytes: (state.kda_replay_bytes()? + state.index_replay_bytes()?) as u64,
        fixed_state_bytes: 0,
        context_table_bytes_per_token: 0,
    })
}
