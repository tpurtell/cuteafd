//! Named physical cache, prefix-mark, and packed scratch arena layouts for Hy4-flash.
//!
//! Shared by `cuteafd plan --layout` and runtime admission so planned and
//! allocated bytes match owner for owner.
use std::collections::BTreeMap;

use anyhow::{ensure, Context, Result};

use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;

use super::Hy4FlashConfig;
use cuteafd_core::{MlaKvLayout, PhysicalKvLayout};

/// KV page quantum for the 12 DSA layers (64-token pages).
pub const PAGE_ROWS: usize = 64;
/// Minimum per-sequence SWA-512 circular ring rows: 10 pages = 640 rows
/// (`512` window + up to `64` decode/verify rows + page wrap alignment).
pub const SWA_RING_PAGES: usize = 10;
pub const SWA_RING_ROWS: usize = SWA_RING_PAGES * PAGE_ROWS;
/// Fixed byte offset of peer routed-expert F32 partials inside `PeerExchange` FFN receive slot 1.
/// Shared-expert (or dense FFN) F32 partials sit at offset 0; routed F32 partials sit at this
/// 256-byte-aligned offset so both transfer in one `push_planes` exchange with invariant graph pointers.
pub fn hy4_peer_ffn_routed_offset(cfg: &Hy4FlashConfig, max_rows: usize) -> usize {
    (max_rows * cfg.hidden * 4).div_ceil(256) * 256
}

/// Receive-slot byte sizes for Hy4-flash TP2 `PeerExchange` (`[SLOT_ATTN, SLOT_FFN]`).
/// - Slot 0 (`ATTN`): attention `o_proj` F32 partials (`[max_rows, hidden]`).
/// - Slot 1 (`FFN`): dense FFN or combined `[shared_f32, routed_f32]` F32 partials.
pub fn hy4_peer_slot_sizes(cfg: &Hy4FlashConfig, max_rows: usize) -> [usize; 2] {
    let attn = (max_rows * cfg.hidden * 4).max(256);
    let routed_off = hy4_peer_ffn_routed_offset(cfg, max_rows);
    let ffn = (routed_off + max_rows * cfg.routed_expert_hidden * 4).max(256);
    [attn, ffn]
}

/// Physical partial O (BF16) and LSE (F32) planes for the capped MLA decode exports.
/// The export strides scratch by the compiled split capacity, not active splits.
pub fn mla_split_scratch_bytes(decode_rows: usize, head_parts: usize) -> usize {
    decode_rows * 16 * (64 / head_parts) * (512 * 2 + 4)
}

/// Scratch bytes required by `hy4f2_mla_dsa_partial_{bf16,fp8}_h{0,16}` (chunked at 64 rows,
/// 16 heads, 16 splits; mirrors `hy4_dsa_partial_scratch_bytes` in `hy4_mla.py`).
pub fn hy4_dsa_partial_scratch_bytes(rows: usize) -> usize {
    let chunk = rows.clamp(1, 64);
    let n = chunk * 16 * 16;
    let part = (n * 512 * 2).div_ceil(1024) * 1024;
    let lse = (n * 4).div_ceil(1024) * 1024;
    part + lse
}

/// Shared `ContextExchange` buffer specification for Hy4-flash 2-GPU ContextSplit DSA layers
/// (16 heads/GPU, 576-dim absorbed query, 512 scored group candidates, 2 alternating slots).
/// Prefill uses gathered staging (`ContextStagingLayout`), so ContextExchange stays decode-sized.
pub fn hy4_context_buffers(cfg: &Hy4FlashConfig, decode_rows: usize) -> cuteafd_loader_placement::placement::ContextBuffers {
    let half_heads = (cfg.sparse_heads / 2) as u64;
    let kv_a_dim = (cfg.kv_lora_rank + cfg.qk_rope_dim) as u64;
    let group_topk = cfg.indexer_group_topk as u64;
    cuteafd_loader_placement::placement::ContextBuffers {
        staging_unit_bytes: 0,
        staging_unit_rows: 1,
        query_row_bytes: half_heads * kv_a_dim * 2,
        partial_row_bytes: half_heads * (cfg.kv_lora_rank as u64 * 2 + 4),
        candidate_row_bytes: group_topk * 8,
        compiled_extent: 0,
        decode_rows: decode_rows as u64,
        lanes: 1,
        workspace_bytes: 0,
    }
}

/// Maximum parity-owned pages one prefill member of up to `max_rows` can commit.
pub fn context_commit_limit(max_rows: usize) -> usize {
    (max_rows.div_ceil(PAGE_ROWS) + 2).div_ceil(2) + 1
}

/// Number of commit planes in Hy4-flash gathered ContextSplit prefill: KV records + group index records.
pub const CONTEXT_COMMIT_PLANES: usize = 2;

/// One packed staging arena per coordinator GPU for 2-GPU ContextSplit gathered prefill.
/// Charged once per GPU by admission and aliased by runtime views (`kv`, `index`, `identity_pt`,
/// plus DFly2 empty-half sentinels).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextStagingLayout {
    pub arena: WeightArenaLayout,
    pub pages: usize,
    pub kv_page_bytes: usize,
    pub index_page_bytes: usize,
}

impl ContextStagingLayout {
    pub fn arena_id(gpu: usize) -> String {
        format!("hy4_flash.context_staging.{gpu}")
    }

    pub fn new(
        cfg: &Hy4FlashConfig,
        kv_format: MlaKvLayout,
        gpu: usize,
        max_seq_pages: usize,
    ) -> Result<Self> {
        let pages = max_seq_pages.max(16);
        let kv_page_bytes = kv_format.page_bytes(cuteafd_core::MLA_ROPE_DIMS, PAGE_ROWS);
        let index_page_bytes = (PAGE_ROWS / cfg.indexer_compress_ratio)
            .checked_mul(INDEX_GROUP_RECORD_BYTES)
            .context("Hy4-flash ContextStaging index page overflow")?;
        let kv_bytes = pages
            .checked_mul(kv_page_bytes)
            .context("Hy4-flash ContextStaging KV overflow")?;
        let index_bytes = pages
            .checked_mul(index_page_bytes)
            .context("Hy4-flash ContextStaging index overflow")?;
        let arena = WeightArenaLayout::new(
            Self::arena_id(gpu),
            vec![
                ("kv".into(), kv_bytes.max(256)),
                ("index".into(), index_bytes.max(256)),
                ("identity_pt".into(), (pages * 4).max(256)),
                ("empty_cand_scores".into(), (cfg.indexer_group_topk * 4).max(256)),
                ("empty_cand_indices".into(), (cfg.indexer_group_topk * 4).max(256)),
            ],
        )?;
        Ok(Self {
            arena,
            pages,
            kv_page_bytes,
            index_page_bytes,
        })
    }
}

/// Compressed indexer group-cache record bytes: 128 E4M3 dims + 4B F32 scale.
pub const INDEX_GROUP_RECORD_BYTES: usize = 132;
/// Maximum rows projected through `lm_head` in one tile.
pub const HEAD_TILE_ROWS: usize = 64;

/// Contiguous row capacity reserved in rank 0's `head_logits_f32` scratch view.
/// Stays at `HEAD_TILE_ROWS` (`64`) for `decode_rows <= 64` and widens to `decode_rows`
/// (`65..=128`) so multi-tile decode/verify emits one complete ordered `DeviceLogits`
/// slice with zero extra host hops or uncharged device allocations.
pub const fn head_logits_rows(decode_rows: usize) -> usize {
    if decode_rows > HEAD_TILE_ROWS {
        decode_rows
    } else {
        HEAD_TILE_ROWS
    }
}
/// Cap `idx_scores` at 64 MiB (16M floats); long-context prefill tiles rows automatically.
pub const MAX_IDX_SCORE_FLOATS: usize = 16 * 1024 * 1024;
/// Padded `kv_a` width required by compact core projections (128-aligned >= 576).
pub const KV_A_PADDED: usize = 640;
/// Active-split-1 MLA scratch size matching `PROGRAMS.json` (`hy4f_mla_*`).
pub const ATTN_SCRATCH_BYTES: usize = 1024;

/// Per-sequence SWA circular ring pages required to hold the live `sliding_window`
/// plus one full prefill unit without overwriting any token still needed by queries
/// earlier in the same unit.
pub fn swa_ring_pages(sliding_window: usize, unit_rows: usize) -> usize {
    ((sliding_window + unit_rows).div_ceil(PAGE_ROWS) + 1).max(SWA_RING_PAGES)
}

/// Persistent per-sequence SWA-512 ring & prefix-mark bytes for one GPU.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheLayout {
    /// Per-sequence SWA ring pages (`>= SWA_RING_PAGES`).
    pub swa_ring_pages: usize,
    /// Per-sequence SWA ring rows (`swa_ring_pages * PAGE_ROWS`).
    pub swa_ring_rows: usize,
    /// Active SWA-512 rings across all admitted sequences and owned SWA layers.
    pub active_swa_ring_bytes: usize,
    /// Pending incomplete compressed-indexer token keys (`compress_ratio - 1 = 3`
    /// tokens × `128` F32) across admitted sequences and owned DSA layers.
    pub active_indexer_pending_bytes: usize,
    /// Exact per-snapshot prefix-mark bytes (30 SWA-512 windows + 12 DSA pending
    /// indexer tokens, then a BMS launch's open-page segment).
    pub mark_bytes_per_slot: usize,
    /// A BMS launch's open-page mark segment of the owned DSA layers and its offset in a mark
    /// (RFC #402 C6); `None` for every other record.
    pub bms_marks: Option<(cuteafd_core::BmsMarkSegment, usize)>,
    /// Per-page bytes of one DSA layer's KV records (`64 * record_bytes`).
    pub dsa_kv_page_bytes: usize,
    /// Per-page bytes of one DSA layer's compressed-indexer group keys
    /// (`(64 / compress_ratio) * INDEX_GROUP_RECORD_BYTES = 16 * 132 = 2112 B`).
    pub dsa_index_page_bytes: usize,
}

impl CacheLayout {
    pub fn new(
        cfg: &Hy4FlashConfig,
        kv_format: MlaKvLayout,
        swa_format: MlaKvLayout,
        sequences: usize,
        owned_dsa_layers: usize,
        owned_swa_layers: usize,
    ) -> Result<Self> {
        Self::for_unit(cfg, kv_format, swa_format, sequences, owned_dsa_layers, owned_swa_layers, 0)
    }

    /// `kv_format` stores the DSA layers' pages, `swa_format` the SWA-512 rings and their marks
    /// (an MLA record of its own: `SWA_KV_CACHE` latent with `kv_format`'s RoPE key).
    #[allow(clippy::too_many_arguments)]
    pub fn for_unit(
        cfg: &Hy4FlashConfig,
        kv_format: MlaKvLayout,
        swa_format: MlaKvLayout,
        sequences: usize,
        owned_dsa_layers: usize,
        owned_swa_layers: usize,
        unit_rows: usize,
    ) -> Result<Self> {
        ensure!(sequences > 0, "Hy4-flash requires at least one admitted sequence");
        ensure!(swa_format.format().rope == kv_format.format().rope,
            "Hy4-flash SWA records keep the MLA layers' RoPE key ({swa_format} vs {kv_format})");
        let swa_rec = swa_format.record_bytes();
        // BMS pages carry their block headers after the 64 records (RFC #402 C3).
        let dsa_kv_page_bytes = kv_format.page_bytes(cuteafd_core::MLA_ROPE_DIMS, PAGE_ROWS);
        let groups_per_page = PAGE_ROWS / cfg.indexer_compress_ratio;
        let dsa_index_page_bytes = groups_per_page
            .checked_mul(INDEX_GROUP_RECORD_BYTES)
            .context("DSA index page overflow")?;

        let swa_ring_pages = swa_ring_pages(cfg.sliding_window, unit_rows);
        let swa_ring_rows = swa_ring_pages
            .checked_mul(PAGE_ROWS)
            .context("SWA ring rows overflow")?;
        let swa_ring_per_seq = owned_swa_layers
            .checked_mul(swa_ring_rows)
            .and_then(|v| v.checked_mul(swa_rec))
            .context("SWA ring overflow")?;
        let active_swa_ring_bytes = swa_ring_per_seq
            .checked_mul(sequences)
            .context("active SWA ring overflow")?;

        // Exact prefix mark keeps the last `sliding_window` (512) SWA records per SWA layer
        // plus `compress_ratio - 1` (3) pending token keys (F32[128]) per DSA layer.
        let swa_mark_per_seq = owned_swa_layers
            .checked_mul(cfg.sliding_window)
            .and_then(|v| v.checked_mul(swa_rec))
            .context("SWA mark overflow")?;
        let pending_per_seq = owned_dsa_layers
            .checked_mul(cfg.indexer_compress_ratio - 1)
            .and_then(|v| v.checked_mul(cfg.indexer_head_dim))
            .and_then(|v| v.checked_mul(4))
            .context("indexer pending overflow")?;
        let active_indexer_pending_bytes = pending_per_seq
            .checked_mul(sequences)
            .context("active indexer pending overflow")?;
        let mark_bytes_per_slot = swa_mark_per_seq
            .checked_add(pending_per_seq)
            .context("mark bytes overflow")?;
        // BMS pages: a mark also keeps the open page's staged rows of every owned DSA layer.
        let bms_marks = kv_format.is_bms().then(|| {
            let segment = cuteafd_core::BmsMarkSegment { layers: owned_dsa_layers, channels: cuteafd_core::KV_BMS_MLA_CHANNELS };
            segment.extend(mark_bytes_per_slot).map(|(offset, bytes)| (segment, offset, bytes)).context("BMS mark overflow")
        }).transpose()?;
        let mark_bytes_per_slot = bms_marks.map_or(mark_bytes_per_slot, |(.., bytes)| bytes);
        let bms_marks = bms_marks.map(|(segment, offset, _)| (segment, offset));

        Ok(Self {
            swa_ring_pages,
            swa_ring_rows,
            active_swa_ring_bytes,
            active_indexer_pending_bytes,
            mark_bytes_per_slot,
            bms_marks,
            dsa_kv_page_bytes,
            dsa_index_page_bytes,
        })
    }
}

/// Metadata uploaded to each rank before it consumes a wave. One pinned
/// source backs both ranks, with the same capacities as the device views.
/// `step_header` carries the 16-byte `DecodeStepHeader` of a bucketed decode
/// step (`--decode-graph-buckets`); exact-row steps upload nothing into it.
pub const WAVE_METADATA: [&str; 13] = [
    "step_header",
    "positions_i64", "positions_i32", "dsa_slots_i64", "swa_slots_i64",
    "dsa_page_table", "swa_page_table", "dsa_cu_seqlens", "swa_cu_seqlens",
    "swa_seqlens", "idx_limits", "idx_group_pos", "idx_group_slots",
];

/// Wave metadata planes when `context_split == true` (adds gathered prefill tables).
pub const WAVE_METADATA_CONTEXT: [&str; 15] = [
    "step_header",
    "positions_i64", "positions_i32", "dsa_slots_i64", "swa_slots_i64",
    "dsa_page_table", "swa_page_table", "dsa_cu_seqlens", "swa_cu_seqlens",
    "swa_seqlens", "idx_limits", "idx_group_pos", "idx_group_slots",
    "ctx_gather_tables", "ctx_commit_tables",
];

/// Device bytes of the per-wave decode step header plane: the 16-byte
/// `DecodeStepHeader`, padded to the 256-byte staging granularity.
pub const STEP_HEADER_BYTES: usize = 256;

pub fn wave_metadata_layout(slot: usize, wave: &WeightArenaLayout) -> Result<WeightArenaLayout> {
    wave_metadata_layout_for_rank(0, slot, wave)
}

pub fn wave_metadata_layout_for_rank(rank: usize, slot: usize, wave: &WeightArenaLayout) -> Result<WeightArenaLayout> {
    let names: &[&str] = if wave.view("ctx_gather_tables").is_some() {
        &WAVE_METADATA_CONTEXT
    } else {
        &WAVE_METADATA
    };
    let views = names.iter().map(|&name| {
        let bytes = wave.view(name).with_context(|| format!("Hy4 metadata view {name} missing"))?.bytes();
        Ok((name.to_owned(), bytes))
    }).collect::<Result<Vec<_>>>()?;
    let id = if rank == 0 {
        format!("hy4_flash.wave.host_metadata.{slot}")
    } else {
        format!("hy4_flash.wave.host_metadata.{rank}.{slot}")
    };
    WeightArenaLayout::new(id, views)
}

/// One packed scratch arena per coordinator GPU per in-flight prefill wave slot.
/// Holds every buffer that must survive across `PrefillHooks` boundaries for that slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WaveScratchLayout {
    pub arena: WeightArenaLayout,
}

impl WaveScratchLayout {
    pub fn arena_id(gpu: usize, slot: usize) -> String {
        format!("hy4_flash.wave.{gpu}.{slot}")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cfg: &Hy4FlashConfig,
        gpu: usize,
        slot: usize,
        tp: usize,
        max_rows: usize,
        max_seq_pages: usize,
        max_sequences: usize,
    ) -> Result<Self> {
        Self::new_with_context(cfg, gpu, slot, tp, max_rows, max_seq_pages, max_sequences, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_context(
        cfg: &Hy4FlashConfig,
        gpu: usize,
        slot: usize,
        tp: usize,
        max_rows: usize,
        max_seq_pages: usize,
        max_sequences: usize,
        context_split: bool,
    ) -> Result<Self> {
        ensure!(
            matches!(tp, 1 | 2) && max_rows > 0 && max_sequences > 0 && (!context_split || tp == 2),
            "invalid Hy4-flash WaveScratchLayout shape"
        );
        let h = cfg.hidden;
        let hc = cfg.hc_mult;
        let wire_row = cfg.routed_expert_hidden + cfg.routed_expert_hidden / 32;
        let pages = max_seq_pages.max(16);
        let max_batch_groups = max_rows / cfg.indexer_compress_ratio + max_sequences + 2;
        let tp2_f32_bytes = if tp == 2 { max_rows * h * 4 } else { 256 };
        let engram_concat = cfg.engram_concat_width();

        let mut views: Vec<(String, usize)> = vec![
            ("step_header".into(), STEP_HEADER_BYTES),
            ("positions_i64".into(), (max_rows * 24).max(256)),
            ("positions_i32".into(), (max_rows * 4).max(256)),
            ("dsa_slots_i64".into(), (max_rows * 8).max(256)),
            ("swa_slots_i64".into(), (max_rows * 8).max(256)),
            ("r_a".into(), (max_rows * hc * h * 2).max(256)),
        ];
        if gpu == 0 {
            // Mid-arena (never at the arena tail): rank-0 prefill waves send FP8 rows in place
            // via `RequestPlane::new`, which requires every host page covering `wire_in` to lie
            // inside the arena allocation. `r_a` (>= 24 KiB) precedes and `r_b` + trailing views
            // (>= 38 KiB) follow even at `max_rows = 1`, guaranteeing 4 KiB page containment for
            // `2752 * 1584 = 1024 mod 4096` and all odd diagnostic row counts.
            views.push(("wire_in".into(), (max_rows * wire_row).max(256)));
        }
        views.extend([
            ("r_b".into(), (max_rows * hc * h * 2).max(256)),
            ("post_ffn".into(), (max_rows * hc * 4).max(256)),
            ("y".into(), (max_rows * h * 2).max(256)),
            ("shared_out".into(), (max_rows * h * 2).max(256)),
            ("shared_f32".into(), tp2_f32_bytes.max(256)),
            ("dsa_page_table".into(), (max_rows * pages * 4).max(256)),
            ("swa_page_table".into(), (max_sequences * pages * 4).max(256)),
            ("swa_seqlens".into(), (max_sequences * 4).max(256)),
            ("dsa_cu_seqlens".into(), ((max_rows + 1) * 4).max(256)),
            ("swa_cu_seqlens".into(), ((max_sequences + 1) * 4).max(256)),
            ("idx_limits".into(), (max_rows * 4).max(256)),
            ("idx_group_pos".into(), (max_batch_groups * 24).max(256)),
            ("idx_group_slots".into(), (max_batch_groups * 8).max(256)),
        ]);
        if context_split {
            let gather_per_member = 2 * pages.div_ceil(2) * 4;
            let commit_limit = context_commit_limit(max_rows);
            let commit_per_member = CONTEXT_COMMIT_PLANES * 3 * commit_limit * 8;
            views.push(("ctx_gather_tables".into(), (max_sequences * gather_per_member).max(256)));
            views.push(("ctx_commit_tables".into(), (max_sequences * commit_per_member).max(256)));
        }
        for i in 0..cfg.engram_layers.len() {
            views.push((format!("engram_raw.{i}"), (max_rows * engram_concat * 2).max(256)));
            views.push((format!("engram_masked.{i}"), (max_rows.div_ceil(16) * 16).max(256)));
        }
        let arena = WeightArenaLayout::new(Self::arena_id(gpu, slot), views)?;
        Ok(Self { arena })
    }
}

/// One packed hook-local scratch arena per coordinator GPU, shared across all wave slots
/// on that rank's ordered stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SharedScratchLayout {
    pub arena: WeightArenaLayout,
    pub idx_score_floats: usize,
}

impl SharedScratchLayout {
    pub fn arena_id(gpu: usize) -> String {
        format!("hy4_flash.scratch.{gpu}")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cfg: &Hy4FlashConfig,
        rank: usize,
        tp: usize,
        max_rows: usize,
        decode_rows: usize,
        max_seq_pages: usize,
        max_sequences: usize,
        local_vocab: usize,
    ) -> Result<Self> {
        Self::new_with_context(
            cfg,
            rank,
            tp,
            max_rows,
            decode_rows,
            max_seq_pages,
            max_sequences,
            local_vocab,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_context(
        cfg: &Hy4FlashConfig,
        rank: usize,
        tp: usize,
        max_rows: usize,
        decode_rows: usize,
        max_seq_pages: usize,
        max_sequences: usize,
        local_vocab: usize,
        context_split: bool,
    ) -> Result<Self> {
        ensure!(
            matches!(tp, 1 | 2) && rank < tp && max_rows > 0 && decode_rows > 0 && max_sequences > 0
                && (!context_split || tp == 2),
            "invalid Hy4-flash SharedScratchLayout shape"
        );
        let h = cfg.hidden;
        let hc = cfg.hc_mult;
        let max_heads = cfg.swa_heads.max(cfg.sparse_heads) / tp;
        let max_inter = cfg.intermediate / tp;
        let pages = max_seq_pages.max(16);
        let max_seq_groups = pages * (PAGE_ROWS / cfg.indexer_compress_ratio);
        let idx_score_floats = max_rows
            .saturating_mul(max_seq_groups.max(1))
            .min(MAX_IDX_SCORE_FLOATS)
            .max(max_seq_groups.max(1));
        let wire_row = cfg.routed_expert_hidden + cfg.routed_expert_hidden / 32;
        let tp2_f32_bytes = if tp == 2 { max_rows * h * 4 } else { 256 };
        let kv_a_dim = cfg.kv_lora_rank + cfg.qk_rope_dim;
        let qk_dim = cfg.qk_nope_dim + cfg.qk_rope_dim;
        let idx_h = cfg.indexer_heads;
        let idx_d = cfg.indexer_head_dim;
        let engram_concat = cfg.engram_concat_width();

        let mut views: Vec<(String, usize)> = vec![
            ("ids".into(), (max_rows * 4).max(256)),
            ("r_head_in".into(), (HEAD_TILE_ROWS * hc * h * 2).max(256)),
            ("post".into(), (max_rows * hc * 4).max(256)),
            ("delta".into(), (max_rows * h * 2).max(256)),
            ("delta_f32".into(), tp2_f32_bytes.max(256)),
            ("delta_sum_f32".into(), tp2_f32_bytes.max(256)),
            ("delta_norm".into(), (max_rows * h * 2).max(256)),
            ("engram_normed".into(), (max_rows * engram_concat * 2).max(256)),
            ("engram_val".into(), (max_rows * h * 2).max(256)),
            ("engram_keys".into(), (max_rows * hc * h * 2).max(256)),
            ("q_a".into(), (max_rows * cfg.q_lora_rank * 2).max(256)),
            ("kv_a".into(), (max_rows * kv_a_dim * 2).max(256)),
            ("kv_a_padded".into(), (max_rows * KV_A_PADDED * 2).max(256)),
            ("q_resid".into(), (max_rows * cfg.q_lora_rank * 2).max(256)),
            ("q_raw".into(), (max_rows * max_heads * qk_dim * 2).max(256)),
            ("gate".into(), (max_rows * max_heads * cfg.v_head_dim * 2).max(256)),
            ("query".into(), (max_rows * max_heads * kv_a_dim * 2).max(256)),
            ("attn_out".into(), (max_rows * max_heads * cfg.kv_lora_rank * 2).max(256)),
            ("lse_out".into(), (max_rows * max_heads * 4).max(256)),
            ("uv_out".into(), (max_rows * max_heads * cfg.v_head_dim * 2).max(256)),
            (
                "attn_scratch".into(),
                mla_split_scratch_bytes(decode_rows, tp)
                    .max(if context_split { hy4_dsa_partial_scratch_bytes(decode_rows) } else { 0 })
                    .max(ATTN_SCRATCH_BYTES)
                    .max(256),
            ),
            ("idx_q_raw".into(), (max_rows * idx_h * idx_d * 2).max(256)),
            ("idx_q_rot".into(), (max_rows * idx_h * idx_d * 2).max(256)),
            ("idx_w_raw".into(), (max_rows * idx_h * 2).max(256)),
            ("idx_w_out".into(), (max_rows * idx_h * 4).max(256)),
            ("idx_tk_raw".into(), (max_rows * idx_d * 2).max(256)),
            ("idx_tk".into(), (max_rows * idx_d * 2).max(256)),
            ("idx_group_tok".into(), ((max_rows + cfg.indexer_compress_ratio * max_sequences) * idx_d * 2).max(256)),
            ("idx_scores".into(), (idx_score_floats * 4).max(256)),
            ("idx_cand_slots".into(), (max_rows * cfg.indexer_candidate_topk * 4).max(256)),
            ("idx_cand_lens".into(), (max_rows * 4).max(256)),
            ("ffn_gate".into(), (max_rows * max_inter * 2).max(256)),
            ("ffn_up".into(), (max_rows * max_inter * 2).max(256)),
            ("ffn_act".into(), (max_rows * max_inter * 2).max(256)),
            ("router_logits".into(), (max_rows * cfg.experts * 4).max(256)),
            ("router_select".into(), (max_rows * cfg.experts * 4).max(256)),
            ("route_ids".into(), (max_rows * cfg.topk * 4).max(256)),
            ("route_weights".into(), (max_rows * cfg.topk * 4).max(256)),
            ("latent_in".into(), (max_rows * cfg.routed_expert_hidden * 2).max(256)),
            ("routed_latent".into(), (max_rows * cfg.routed_expert_hidden * 2).max(256)),
            ("routed_out".into(), (max_rows * h * 2).max(256)),
            (
                "logits_tile".into(),
                if tp == 2 { (HEAD_TILE_ROWS * local_vocab * 4).max(256) } else { 256 },
            ),
        ];
        if rank != 0 {
            // Rank 0 owns `wire_in` per wave in `WaveScratchLayout` for in-place Spark prefill
            // ingress (`#839`); TP2 rank 1 only uses `wire_in` for synchronous local EXL3 experts.
            views.push(("wire_in".into(), (max_rows * wire_row).max(256)));
        }
        if context_split {
            let half_dsa_heads = cfg.sparse_heads / 2;
            views.push(("ctx_cand_scores".into(), (decode_rows * cfg.indexer_group_topk * 4).max(256)));
            views.push(("ctx_cand_indices".into(), (decode_rows * cfg.indexer_group_topk * 4).max(256)));
            views.push(("ctx_partial_own".into(), (decode_rows * half_dsa_heads * cfg.kv_lora_rank * 2).max(256)));
            views.push(("ctx_lse_own".into(), (decode_rows * half_dsa_heads * 4).max(256)));
            views.push(("ctx_partial_peer".into(), (decode_rows * half_dsa_heads * cfg.kv_lora_rank * 2).max(256)));
            views.push(("ctx_lse_peer".into(), (decode_rows * half_dsa_heads * 4).max(256)));
            views.push(("ctx_draft_slots".into(), (decode_rows * cfg.indexer_candidate_topk * 4).max(256)));
        }
        if rank == 0 {
            views.push((
                "head_logits_f32".into(),
                (head_logits_rows(decode_rows) * cfg.vocab_size * 4).max(256),
            ));
        }
        let arena = WeightArenaLayout::new(Self::arena_id(rank), views)?;
        Ok(Self { arena, idx_score_floats })
    }
}

/// Named scratch buffers owned by one in-flight execution unit (kept for unit-level inspection).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnitLayout {
    pub buffers: BTreeMap<String, usize>,
}

impl UnitLayout {
    pub fn new(
        cfg: &Hy4FlashConfig,
        kv_format: MlaKvLayout,
        rows: usize,
        head_parts: usize,
    ) -> Result<Self> {
        let _ = kv_format;
        let max_seq_pages = cfg.max_position.div_ceil(PAGE_ROWS);
        let shared = SharedScratchLayout::new(cfg, 0, head_parts, rows, rows.min(64), max_seq_pages, 16, cfg.vocab_size / head_parts)?;
        let wave = WaveScratchLayout::new(cfg, 0, 0, head_parts, rows, max_seq_pages, 16)?;
        let mut buffers = BTreeMap::new();
        for (k, v) in shared.arena.views() {
            buffers.insert(format!("shared.{k}"), v.bytes());
        }
        for (k, v) in wave.arena.views() {
            buffers.insert(format!("wave.{k}"), v.bytes());
        }
        Ok(Self { buffers })
    }

    pub fn total_bytes(&self) -> usize {
        self.buffers.values().sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_metadata_covers_the_same_views_at_both_ranks() -> Result<()> {
        let cfg = test_cfg();
        let wave0 = WaveScratchLayout::new(&cfg, 0, 2, 2, 2752, 16_384, 16)?;
        let wave1 = WaveScratchLayout::new(&cfg, 1, 2, 2, 2752, 16_384, 16)?;
        let host = wave_metadata_layout(2, &wave0.arena)?;
        assert_eq!(host.id(), "hy4_flash.wave.host_metadata.2");
        assert_eq!(host.views().len(), WAVE_METADATA.len());
        for name in WAVE_METADATA {
            let view = host.view(name).expect("metadata plane");
            assert_eq!(view.bytes(), wave0.arena.view(name).unwrap().bytes());
            assert_eq!(view.bytes(), wave1.arena.view(name).unwrap().bytes());
            assert!(view.offset() + view.bytes() <= host.bytes());
        }
        assert!(host.bytes() < wave0.arena.bytes());
        Ok(())
    }

    #[test]
    fn mla_split_partials_scale_with_resolved_rows_and_head_parts() {
        let full = super::mla_split_scratch_bytes(64, 1);
        assert_eq!(full, 64 * 16 * 64 * 1028);
        assert_eq!(super::mla_split_scratch_bytes(32, 1), full / 2);
        assert_eq!(super::mla_split_scratch_bytes(32, 2), full / 4);
    }

    fn test_cfg() -> Hy4FlashConfig {
        Hy4FlashConfig {
            vocab_size: 120_832,
            hidden: 3072,
            layers: 42,
            intermediate: 13_824,
            max_position: 262_144,
            rms_norm_eps: 1e-5,
            hc_mult: 4,
            hc_eps: 1e-6,
            hc_magnitude: 2.0,
            q_lora_rank: 1024,
            kv_lora_rank: 512,
            qk_nope_dim: 192,
            qk_rope_dim: 64,
            v_head_dim: 256,
            sparse_heads: 32,
            swa_heads: 64,
            swa_qk_nope_dim: 192,
            swa_qk_rope_dim: 64,
            swa_v_head_dim: 256,
            sliding_window: 512,
            sparse_rope_theta: 10_000_000.0,
            swa_rope_theta: 10_000.0,
            sparse_layer: (0..42).map(|i| i % 4 == 0).collect(),
            indexer_heads: 16,
            indexer_head_dim: 128,
            indexer_compress_ratio: 4,
            indexer_group_topk: 512,
            indexer_candidate_topk: 2048,
            dense_layer: (0..42).map(|i| i == 0).collect(),
            experts: 512,
            topk: 16,
            moe_intermediate: 1536,
            routed_expert_hidden: 1536,
            shared_experts: 1,
            n_group: 1,
            topk_group: 1,
            norm_topk_prob: true,
            routed_scaling_factor: 3.998,
            swiglu_limit: 10.0,
            engram_layers: vec![1, 11, 21, 31],
            engram_vocab_sizes: BTreeMap::new(),
            engram_max_ngram_size: 3,
            engram_n_embed_per_ngram: 768,
            engram_n_head_per_ngram: 8,
            engram_pad_id: 120_002,
            engram_seed: 10_007,
            engram_fp8_embedding: true,
            engram_lookup_table_size: 120_818,
            image_token_id: 120_120,
            video_token_id: 120_124,
            eos: vec![120_025],
        }
    }

    #[test]
    fn packed_scratch_arenas_are_aligned_and_disjoint() -> Result<()> {
        let cfg = test_cfg();
        for tp in [1usize, 2] {
            for rank in 0..tp {
                let shared = SharedScratchLayout::new(&cfg, rank, tp, 2752, 64, 4096, 16, cfg.vocab_size / tp)?;
                assert_eq!(shared.arena.views().contains_key("head_logits_f32"), rank == 0);
                for (name, view) in shared.arena.views() {
                    assert_eq!(view.offset() % 256, 0, "shared {name} unaligned");
                    assert!(view.bytes() >= 256);
                }
                let mut wave_ids = std::collections::BTreeSet::new();
                for slot in 0..3 {
                    let wave = WaveScratchLayout::new(&cfg, rank, slot, tp, 2752, 4096, 16)?;
                    let id = wave.arena.id().to_string();
                    assert_eq!(id, format!("hy4_flash.wave.{rank}.{slot}"));
                    assert!(wave_ids.insert(id), "duplicate wave arena id across slots");
                    let mut spans = Vec::new();
                    for (name, view) in wave.arena.views() {
                        assert_eq!(view.offset() % 256, 0, "wave {name} unaligned");
                        assert!(view.bytes() >= 256);
                        spans.push((view.offset(), view.offset() + view.bytes(), name.as_str()));
                    }
                    spans.sort_by_key(|&(s, _, _)| s);
                    for pair in spans.windows(2) {
                        assert!(
                            pair[0].1 <= pair[1].0,
                            "wave views overlap: {} [{}..{}) vs {} [{}..{})",
                            pair[0].2, pair[0].0, pair[0].1, pair[1].2, pair[1].0, pair[1].1
                        );
                    }
                    for i in 0..cfg.engram_layers.len() {
                        assert!(wave.arena.view(&format!("engram_raw.{i}")).is_some());
                        assert!(wave.arena.view(&format!("engram_masked.{i}")).is_some());
                    }
                }
            }
        }
        let cache = CacheLayout::for_unit(&cfg, MlaKvLayout::Fp8, MlaKvLayout::Fp8, 16, 12, 30, 2752)?;
        assert_eq!(cache.swa_ring_pages, swa_ring_pages(512, 2752));
        assert_eq!(cache.swa_ring_rows, cache.swa_ring_pages * PAGE_ROWS);
        Ok(())
    }

    #[test]
    fn attn_scratch_view_covers_runtime_split_k_cap_across_tp_and_rows() -> Result<()> {
        let cfg = test_cfg();
        for tp in [1usize, 2] {
            for decode_rows in [1usize, 32, 64] {
                let runtime_split_k_cap =
                    mla_split_scratch_bytes(decode_rows, tp).max(ATTN_SCRATCH_BYTES);
                for unit_rows in [1usize, 64, 128, 512, 2752, 4096] {
                    let capacity_rows = unit_rows.max(decode_rows);
                    for rank in 0..tp {
                        let shared = SharedScratchLayout::new(
                            &cfg,
                            rank,
                            tp,
                            capacity_rows,
                            decode_rows,
                            64,
                            16,
                            cfg.vocab_size / tp,
                        )?;
                        let view = shared
                            .arena
                            .view("attn_scratch")
                            .expect("SharedScratchLayout missing attn_scratch");
                        assert!(
                            view.bytes() >= runtime_split_k_cap,
                            "tp={tp} rank={rank} unit_rows={unit_rows} decode_rows={decode_rows}: admitted attn_scratch {} < runtime split_k_cap {runtime_split_k_cap}",
                            view.bytes()
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn context_split_scratch_and_exchange_layout_match_bounds() -> Result<()> {
        let cfg = test_cfg();
        let decode_rows = 64usize;
        let partial_req = hy4_dsa_partial_scratch_bytes(decode_rows);
        assert!(partial_req > 0);
        assert_eq!(hy4_dsa_partial_scratch_bytes(4096), 16_842_752);

        for rank in 0..2 {
            let shared = SharedScratchLayout::new_with_context(
                &cfg,
                rank,
                2,
                2752,
                decode_rows,
                64,
                16,
                cfg.vocab_size / 2,
                true,
            )?;
            for view_name in [
                "ctx_cand_scores",
                "ctx_cand_indices",
                "ctx_partial_own",
                "ctx_lse_own",
                "ctx_partial_peer",
                "ctx_lse_peer",
                "ctx_draft_slots",
            ] {
                assert!(shared.arena.view(view_name).is_some(), "missing {view_name} view");
            }
            let attn_bytes = shared.arena.view("attn_scratch").unwrap().bytes();
            assert!(
                attn_bytes >= partial_req,
                "ContextSplit attn_scratch {attn_bytes} < hy4_dsa_partial_scratch_bytes({decode_rows}) = {partial_req}"
            );
        }

        let ex = hy4_context_buffers(&cfg, decode_rows);
        let layout = cuteafd_loader_placement::placement::ContextExchangeLayout::new(&ex);
        assert_eq!(layout.rows, decode_rows as u64);
        assert!(layout.bytes().is_some());
        let narrow = SharedScratchLayout::new_with_context(&cfg, 0, 2, 64, 64, 64, 16, cfg.vocab_size / 2, true)?;
        let wide_scratch = SharedScratchLayout::new_with_context(&cfg, 0, 2, 2752, 64, 64, 16, cfg.vocab_size / 2, true)?;
        let ctx_bytes = |layout: &SharedScratchLayout| layout.arena.views().iter()
            .filter(|(name, _)| name.starts_with("ctx_")).map(|(_, v)| v.bytes()).sum::<usize>();
        assert_eq!(ctx_bytes(&wide_scratch), ctx_bytes(&narrow));
        assert_eq!(wide_scratch.arena.view("attn_scratch").unwrap().bytes(), narrow.arena.view("attn_scratch").unwrap().bytes());
        let staging = ContextStagingLayout::new(&cfg, MlaKvLayout::Fp8, 0, 4096)?;
        assert_eq!(staging.arena.view("kv").unwrap().bytes(), 4096 * 64 * 656);
        assert_eq!(staging.arena.view("index").unwrap().bytes(), 4096 * 16 * 132);
        Ok(())
    }

    /// BMS pages (#421) grow only the DSA pages (by their headers) and the marks (by the open-page
    /// segment); every other record and the SWA rings keep their bytes.
    #[test]
    fn bms_grows_dsa_pages_and_marks_only() -> Result<()> {
        use cuteafd_core::PhysicalKvLayout;
        let cfg = test_cfg();
        let (dsa, swa) = (cfg.sparse_layers().len(), cfg.swa_layers().len());
        for &layout in MlaKvLayout::ALL {
            let swa_format = if layout.int().is_some() { MlaKvLayout::resolve(cuteafd_core::MlaKvFormat {
                content: cuteafd_core::KvPrecision::I8, rope: layout.format().rope }).unwrap() } else { layout };
            let cache = CacheLayout::for_unit(&cfg, layout, swa_format, 8, dsa, swa, 2752)?;
            assert_eq!(cache.dsa_kv_page_bytes, PAGE_ROWS * layout.record_bytes(), "{layout:?}");
            assert_eq!(cache.bms_marks, None, "{layout:?}");
            assert_eq!(ContextStagingLayout::new(&cfg, layout, 0, 64)?.kv_page_bytes, PAGE_ROWS * layout.record_bytes());
        }
        for (plain, bms, ring) in [(MlaKvLayout::I4, MlaKvLayout::I4m, MlaKvLayout::I8),
            (MlaKvLayout::I4RopeI8, MlaKvLayout::I4mRopeI8, MlaKvLayout::I8RopeI8)] {
            let base = CacheLayout::for_unit(&cfg, plain, ring, 8, dsa, swa, 2752)?;
            let cache = CacheLayout::for_unit(&cfg, bms, ring, 8, dsa, swa, 2752)?;
            assert_eq!(cache.dsa_kv_page_bytes, bms.page_bytes(cuteafd_core::MLA_ROPE_DIMS, PAGE_ROWS));
            assert_eq!(cache.dsa_kv_page_bytes, base.dsa_kv_page_bytes + 4 * 272);
            assert_eq!((cache.active_swa_ring_bytes, cache.swa_ring_rows, cache.active_indexer_pending_bytes),
                (base.active_swa_ring_bytes, base.swa_ring_rows, base.active_indexer_pending_bytes));
            let (segment, offset) = cache.bms_marks.unwrap();
            assert_eq!((segment.layers, segment.channels), (dsa, 512));
            assert_eq!(offset, base.mark_bytes_per_slot.div_ceil(16) * 16);
            assert_eq!(cache.mark_bytes_per_slot, offset + 64 * 512 * 2 * dsa);
        }
        assert_eq!(CacheLayout::for_unit(&cfg, MlaKvLayout::I4m, MlaKvLayout::I8, 8, dsa, swa, 2752)?.dsa_kv_page_bytes, 27_712);
        Ok(())
    }

    #[test]
    fn shared_scratch_widens_head_logits_for_wide_decode_rows() -> Result<()> {
        let cfg = test_cfg();
        assert_eq!(head_logits_rows(1), 64);
        assert_eq!(head_logits_rows(64), 64);
        assert_eq!(head_logits_rows(65), 65);
        assert_eq!(head_logits_rows(128), 128);
        for (tp, ctx) in [(1usize, false), (2, false), (2, true)] {
            for rank in 0..tp {
                let s64 = SharedScratchLayout::new_with_context(&cfg, rank, tp, 2752, 64, 64, 16, cfg.vocab_size / tp, ctx)?;
                let s65 = SharedScratchLayout::new_with_context(&cfg, rank, tp, 2752, 65, 64, 16, cfg.vocab_size / tp, ctx)?;
                let s128 = SharedScratchLayout::new_with_context(&cfg, rank, tp, 2752, 128, 64, 16, cfg.vocab_size / tp, ctx)?;
                if rank == 0 {
                    assert_eq!(s64.arena.view("head_logits_f32").unwrap().bytes(), 64 * cfg.vocab_size * 4);
                    assert_eq!(s65.arena.view("head_logits_f32").unwrap().bytes(), 65 * cfg.vocab_size * 4);
                    assert_eq!(s128.arena.view("head_logits_f32").unwrap().bytes(), 128 * cfg.vocab_size * 4);
                } else {
                    assert!(s64.arena.view("head_logits_f32").is_none());
                    assert!(s128.arena.view("head_logits_f32").is_none());
                }
                let expected_tile = if tp == 2 { 64 * (cfg.vocab_size / 2) * 4 } else { 256 };
                assert_eq!(s64.arena.view("logits_tile").unwrap().bytes(), expected_tile);
                assert_eq!(s128.arena.view("logits_tile").unwrap().bytes(), expected_tile);
            }
        }
        Ok(())
    }

    #[test]
    fn rank0_wave_wire_in_is_4k_page_contained_and_accounts_for_exact_scratch_delta() -> Result<()> {
        const PAGE: usize = 4096;
        let cfg = test_cfg();
        let wire_row = cfg.routed_expert_hidden + cfg.routed_expert_hidden / 32;
        assert_eq!(wire_row, 1584);
        assert_eq!((2752 * wire_row) % PAGE, 1024);
        for (tp, ctx) in [(1usize, false), (2, false), (2, true)] {
            for max_rows in [1usize, 3, 7, 13, 64, 65, 127, 128, 1023, 2048, 2751, 2752, 2753, 4095, 4096] {
                let expected_wire = (max_rows * wire_row).max(256);
                let expected_aligned = expected_wire.next_multiple_of(WeightArenaLayout::ALIGNMENT);
                let shared0 = SharedScratchLayout::new_with_context(
                    &cfg, 0, tp, max_rows, 64, 16, 1, cfg.vocab_size / tp, ctx,
                )?;
                assert!(shared0.arena.view("wire_in").is_none(), "rank 0 shared must not own wire_in");
                let wave0 = WaveScratchLayout::new_with_context(
                    &cfg, 0, 0, tp, max_rows, 16, 1, ctx,
                )?;
                let wire = wave0.arena.view("wire_in").expect("rank 0 wave missing wire_in");
                assert_eq!(wire.bytes(), expected_wire);
                assert!(wire.offset() >= PAGE, "wire_in must not start on the arena's first page");
                let end = wire.offset() + wire.bytes();
                assert!(
                    end.next_multiple_of(PAGE) <= wave0.arena.bytes(),
                    "tp={tp} ctx={ctx} max_rows={max_rows}: wire_in end {end} rounded to 4 KiB exceeds arena {}",
                    wave0.arena.bytes()
                );
                assert!(
                    wave0.arena.bytes() - end >= PAGE,
                    "tp={tp} ctx={ctx} max_rows={max_rows}: trailing bytes {} < 4096",
                    wave0.arena.bytes() - end
                );
                if tp == 2 {
                    let shared1 = SharedScratchLayout::new_with_context(
                        &cfg, 1, tp, max_rows, 64, 16, 1, cfg.vocab_size / tp, ctx,
                    )?;
                    let s1_wire = shared1.arena.view("wire_in").expect("rank 1 shared missing wire_in");
                    assert_eq!(s1_wire.bytes(), expected_wire);
                    let wave1 = WaveScratchLayout::new_with_context(
                        &cfg, 1, 0, tp, max_rows, 16, 1, ctx,
                    )?;
                    assert!(wave1.arena.view("wire_in").is_none(), "rank 1 wave must not own wire_in");
                    assert_eq!(
                        wave0.arena.bytes() - wave1.arena.bytes(),
                        expected_aligned,
                        "rank-0 per-wave delta must equal aligned wire_in bytes (max_rows={max_rows})"
                    );
                }
            }
        }
        // Exact 3-wave rank-0 delta at default 2752 rows: +2 * (2752 * 1584) = +8,718,336 B (~8.31 MiB).
        let w0 = WaveScratchLayout::new_with_context(&cfg, 0, 0, 2, 2752, 4096, 16, true)?;
        let w1 = WaveScratchLayout::new_with_context(&cfg, 1, 0, 2, 2752, 4096, 16, true)?;
        let delta_per_wave = w0.arena.bytes() - w1.arena.bytes();
        assert_eq!(delta_per_wave, 2752 * 1584);
        assert_eq!(2 * delta_per_wave, 8_718_336);
        Ok(())
    }
}
