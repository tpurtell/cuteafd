//! Full 42-layer Hy4-flash coordinator forward pass (1x RTX TP1 and 2x RTX TP2)
//! supporting golden single-sequence verification and batched multi-sequence serving
//! through the shared `run_prefill_units` (`PrefillHooks`) executor and zero-host-hop
//! `DeviceLogits` vocabulary head handoff.
use super::cache::{slice_buf, Hy4CacheRank, Hy4Placement, Hy4Prefix};
use super::graphs::{Hy4Graphs, Key as GraphKey, Section as GraphSection};
use super::native::Hy4NativeScratch;
use super::partial_cache::PartialExpertCache;
use super::programs::{Hy4Programs, MlaSplitPlan};
use super::weights::{Hy4EngramHost, Hy4EngramWave, Hy4RankWeights};
use crate::families::hy4_common::bms::{self as bms, call_ends, prefill_sealer, BmsRank, BmsRanks, ContextBms, GatheredBms, SealMember};
use crate::families::hy4_common::drain::StreamDrain;
use crate::families::hy4_common::live::{self, LivePrograms};
use crate::families::hy4_common::{head_tile_plan, StepPhase};
use crate::shared::bms_seal::PrefillSealer;
use crate::shared::decode_graph::device::{self as graph_device, Cycle as GraphCycle};
use crate::shared::decode_graph::{DecodeGraphBuckets, DecodeGraphState, LiveDecodeRequirements, ProjectionThreshold};
use crate::shared::distributed_head::Handoff;
use crate::shared::experts::rtx::exl3::{Exl3Lane, Exl3Tp2};
use crate::shared::experts::rtx::{ExpertInput, Routes, RtxExpertLayer};
use crate::shared::experts::staging::RouteStaging;
use crate::shared::launch_grid::Fp8QuantizeGrid;
use crate::shared::memory::device::{Allocation, Device, Event, Stream};
use crate::shared::memory::receipts::Inventory;
use crate::shared::memory::{HostAllocation, Tag};
use crate::shared::memory::weight_arena::DeviceArena;
use crate::shared::peer_split::{
    context::{self, commit_blocks, gathered_prefill_with, CommitPlane, ContextExchange, GatheredKernels},
    PeerExchange, RankDevice, DIRECT,
};
use crate::shared::prefill_pipeline::{run_prefill_units, FfnRoute, PrefillHooks, Unit, UnitSegment};
use crate::shared::spark_intake::SparkLink;
use crate::shared::spark_waves::{self, WaveTicket, Waves};
use crate::shared::target_head::{self, TargetHead};
use crate::shared::token_io::DeviceLogits;
use crate::shared::token_table::{enqueue as enqueue_table_h2d, CopyPlane};
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::{arena_class, ArenaTag};
use cuteafd_ffi::expert_usage::{ExpertUsage, UsageDevice, UsagePhase, UsageStorage};
use cuteafd_ffi::peer_exchange::PeerPlane;
use cuteafd_ffi::programs::{Program, Programs, Scalar};
use cuteafd_ffi::{
    Bf16Add, Bf16F32Add, CuteafdDeviceBuffer, CuteafdHostBuffer, DecodeStepHeaderDeviceRef, F32Add, F32Bf16Narrow,
};
use cuteafd_loader_hy4::families::hy4_flash::engram::advance_tail;
use cuteafd_loader_hy4::{families::hy4_flash::execution::context_commit_limit, families::hy4_flash::execution::hy4_context_buffers, families::hy4_flash::execution::hy4_dsa_partial_scratch_bytes, families::hy4_flash::execution::hy4_peer_ffn_routed_offset, families::hy4_flash::execution::hy4_peer_slot_sizes, families::hy4_flash::execution::mla_split_scratch_bytes, families::hy4_flash::execution::wave_metadata_layout_for_rank, families::hy4_flash::execution::ContextStagingLayout, families::hy4_flash::execution::SharedScratchLayout, families::hy4_flash::execution::WaveScratchLayout, families::hy4_flash::execution::CONTEXT_COMMIT_PLANES, families::hy4_flash::execution::HEAD_TILE_ROWS, families::hy4_flash::execution::INDEX_GROUP_RECORD_BYTES, families::hy4_flash::execution::PAGE_ROWS, families::hy4_flash::execution::WAVE_METADATA, families::hy4_flash::execution::WAVE_METADATA_CONTEXT};
use cuteafd_loader_placement::placement::{AttentionPlacement, LayerMode};
use cuteafd_loader_hy4::placement::families::hy4_flash as placement;
use cuteafd_loader_hy4::{placement::families::hy4_flash::DECODE_ROWS, placement::families::hy4_flash::WIDE_DECODE_ROWS};
use cuteafd_loader_hy4::families::hy4_flash::Hy4FlashConfig;
use cuteafd_core::MlaKvLayout;
use cuteafd_loader_hy4::families::hy4_flash::{fitq2::dense::DensePrograms, records::KvFormats};
use cuteafd_loader_io::formats::mapped_table::ReadPriority;
use cuteafd_loader_placement::formats::trellis_core::ProjectionScratchLayout;
use cuteafd_loader_placement::plan::checkpoint::Checkpoint;
use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
use cuteafd_transport::{
    expert::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16, ExpertProtocolV2Request,
    ExpertProtocolV2RouteEntry, ExpertProtocolV2RowDescriptor, ExpertV2Dtype, ExpertV2SourceKind,
};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

const H: usize = 3072;
const HC: usize = 4;
const Q_LORA: usize = 1024;
const KV_A_DIM: usize = 576;
const KV_A_PADDED: usize = 640;
const LATENT_H: usize = 1536;
const EXPERTS: usize = 512;
const TOPK: usize = 16;
const IDX_HEADS: usize = 16;
const IDX_DIM: usize = 128;
const IDX_KEY_BYTES: usize = IDX_DIM * 2;
const CANDIDATE_TOPK: usize = 2048;
const GROUP_TOPK: usize = 512;
const PEER_SLOT_ATTN: usize = 0;
const PEER_SLOT_FFN: usize = 1;

/// Number of complete 4-token compressed-indexer groups in `[0, pos / 4)` owned by parity `rank`.
fn local_complete_groups(pos: usize, rank: usize) -> usize {
    let total_groups = pos / 4;
    let full_pairs = total_groups / 32;
    let rem = total_groups % 32;
    if rank == 0 {
        full_pairs * 16 + rem.min(16)
    } else {
        full_pairs * 16 + rem.saturating_sub(16)
    }
}

/// Which rows of a batch compute terminal `hc_head` + `lm_head` FP32 logits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadMode {
    /// Skip terminal `hc_head` + `lm_head` (intermediate prefill units).
    None,
    /// Compute logits only for the final token row of each sequence in the batch.
    LastPerSeq,
    /// Stream logits for every row in `first_row..total_rows` in `<= 64`-row `DeviceLogits` tiles
    /// reusing row 0 of `head_logits_f32` (consumer must drain/copy each tile before the next).
    Suffix(usize),
    /// Project all `0..batch.rows` (`<= decode_rows <= head_logits_rows`) in `<= 64`-row tiles
    /// into disjoint contiguous slices `head_logits_f32[tile_off .. tile_off + count]`.
    Contiguous,
}

fn routed_f32_input(
    rank: &RankRuntime<'_>,
    rows: usize,
    skip_routed: bool,
) -> Result<CuteafdDeviceBuffer> {
    if skip_routed {
        Ok(rank.shared.delta_f32.buffer)
    } else {
        let experts = rank.onboarded_experts.borrow();
        Ok(CuteafdDeviceBuffer {
            ptr: experts.as_ref().context("Hy4 TP2 routed expert output missing")?.output(),
            bytes: rows * LATENT_H * 4,
            device_id: rank.device.id,
            flags: 0,
        })
    }
}

/// One packed per-wave scratch arena per coordinator GPU rank holding every buffer
/// that remains live across `PrefillHooks` boundaries for that wave slot.
struct WaveScratch<'a> {
    _arena: DeviceArena<'a, arena_class::ReadWrite>,
    /// The bucketed decode step header plane (`--decode-graph-buckets`), uploaded with the
    /// wave metadata; `step_header_ref` is its validated device reference.
    step_header: Allocation<'a>,
    step_header_ref: DecodeStepHeaderDeviceRef,
    positions_i64: Allocation<'a>,
    positions_i32: Allocation<'a>,
    dsa_slots_i64: Allocation<'a>,
    swa_slots_i64: Allocation<'a>,
    r_a: Allocation<'a>,
    r_b: Allocation<'a>,
    post_ffn: Allocation<'a>,
    y: Allocation<'a>,
    shared_out: Allocation<'a>,
    shared_f32: Allocation<'a>,
    dsa_page_table: Allocation<'a>,
    swa_page_table: Allocation<'a>,
    swa_seqlens: Allocation<'a>,
    dsa_cu_seqlens: Allocation<'a>,
    swa_cu_seqlens: Allocation<'a>,
    idx_limits: Allocation<'a>,
    idx_group_pos: Allocation<'a>,
    idx_group_slots: Allocation<'a>,
    ctx_gather_tables: Option<Allocation<'a>>,
    ctx_commit_tables: Option<Allocation<'a>>,
    engram_raw: Vec<Allocation<'a>>,
    engram_masked: Vec<Allocation<'a>>,
}

impl<'a> WaveScratch<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        device: Device<'a>,
        cfg: &Hy4FlashConfig,
        rank: usize,
        slot: usize,
        tp: usize,
        max_rows: usize,
        max_seq_pages: usize,
        max_sequences: usize,
        context_split: bool,
    ) -> Result<Self> {
        let layout = WaveScratchLayout::new_with_context(
            cfg,
            rank,
            slot,
            tp,
            max_rows,
            max_seq_pages,
            max_sequences,
            context_split,
        )?;
        let arena = DeviceArena::new(
            device,
            layout.arena.clone(),
            ArenaTag::workspace("hy4_flash/wave-scratch"),
        )?;
        let view = |name: &str| -> Result<Allocation<'a>> {
            let bytes = arena
                .layout()
                .view(name)
                .with_context(|| format!("Hy4 wave scratch missing view {name}"))?
                .bytes();
            arena.view(name, bytes)
        };
        let (ctx_gather_tables, ctx_commit_tables) = if context_split {
            (Some(view("ctx_gather_tables")?), Some(view("ctx_commit_tables")?))
        } else {
            (None, None)
        };
        let mut engram_raw = Vec::with_capacity(cfg.engram_layers.len());
        let mut engram_masked = Vec::with_capacity(cfg.engram_layers.len());
        for i in 0..cfg.engram_layers.len() {
            engram_raw.push(view(&format!("engram_raw.{i}"))?);
            engram_masked.push(view(&format!("engram_masked.{i}"))?);
        }
        let step_header = view("step_header")?;
        Ok(Self {
            step_header_ref: DecodeStepHeaderDeviceRef::from_buffer(step_header.buffer)?,
            step_header,
            positions_i64: view("positions_i64")?,
            positions_i32: view("positions_i32")?,
            dsa_slots_i64: view("dsa_slots_i64")?,
            swa_slots_i64: view("swa_slots_i64")?,
            r_a: view("r_a")?,
            r_b: view("r_b")?,
            post_ffn: view("post_ffn")?,
            y: view("y")?,
            shared_out: view("shared_out")?,
            shared_f32: view("shared_f32")?,
            dsa_page_table: view("dsa_page_table")?,
            swa_page_table: view("swa_page_table")?,
            swa_seqlens: view("swa_seqlens")?,
            dsa_cu_seqlens: view("dsa_cu_seqlens")?,
            swa_cu_seqlens: view("swa_cu_seqlens")?,
            idx_limits: view("idx_limits")?,
            idx_group_pos: view("idx_group_pos")?,
            idx_group_slots: view("idx_group_slots")?,
            ctx_gather_tables,
            ctx_commit_tables,
            engram_raw,
            engram_masked,
            _arena: arena,
        })
    }

    fn inventory(&self, inventory: &mut Inventory<'_>, rank: usize, slot: usize) -> Result<()> {
        let prefix = format!("hy4_flash.wave.{rank}.{slot}");
        for (name, alloc) in [
            ("step_header", &self.step_header),
            ("positions_i64", &self.positions_i64),
            ("positions_i32", &self.positions_i32),
            ("dsa_slots_i64", &self.dsa_slots_i64),
            ("swa_slots_i64", &self.swa_slots_i64),
            ("r_a", &self.r_a),
            ("r_b", &self.r_b),
            ("post_ffn", &self.post_ffn),
            ("y", &self.y),
            ("shared_out", &self.shared_out),
            ("shared_f32", &self.shared_f32),
            ("dsa_page_table", &self.dsa_page_table),
            ("swa_page_table", &self.swa_page_table),
            ("swa_seqlens", &self.swa_seqlens),
            ("dsa_cu_seqlens", &self.dsa_cu_seqlens),
            ("swa_cu_seqlens", &self.swa_cu_seqlens),
            ("idx_limits", &self.idx_limits),
            ("idx_group_pos", &self.idx_group_pos),
            ("idx_group_slots", &self.idx_group_slots),
        ] {
            alloc.inventory(inventory, &format!("{prefix}.{name}"))?;
        }
        if let Some(alloc) = &self.ctx_gather_tables {
            alloc.inventory(inventory, &format!("{prefix}.ctx_gather_tables"))?;
        }
        if let Some(alloc) = &self.ctx_commit_tables {
            alloc.inventory(inventory, &format!("{prefix}.ctx_commit_tables"))?;
        }
        for (i, alloc) in self.engram_raw.iter().enumerate() {
            alloc.inventory(inventory, &format!("{prefix}.engram_raw.{i}"))?;
        }
        for (i, alloc) in self.engram_masked.iter().enumerate() {
            alloc.inventory(inventory, &format!("{prefix}.engram_masked.{i}"))?;
        }
        Ok(())
    }
}

struct MetadataUpload<'a> {
    backing: HostAllocation<'a>,
    layout: WeightArenaLayout,
    completion: Vec<Event<'a>>,
    pending: bool,
}

impl<'a> MetadataUpload<'a> {
    fn new(devices: &[Device<'a>], layout: WeightArenaLayout) -> Result<Self> {
        let completion = devices.iter().copied().map(Event::new).collect::<Result<_>>()?;
        let backing = HostAllocation::new(devices[0].library, layout.bytes(), Tag::staging("hy4_flash/wave-metadata"))?;
        Ok(Self { backing, layout, completion, pending: false })
    }

    fn upload(&mut self, ranks: &[RankRuntime<'a>], slot: usize, planes: [&[u8]; WAVE_METADATA_CONTEXT.len()]) -> Result<()> {
        ensure!(!self.pending, "Hy4 wave metadata still in flight");
        ensure!(ranks.len() == self.completion.len(), "Hy4 metadata rank count changed");
        let mut sources = [CuteafdHostBuffer::default(); WAVE_METADATA_CONTEXT.len()];
        let mut lengths = [0; WAVE_METADATA_CONTEXT.len()];
        let source = self.backing.buffer;
        let bytes = self.backing.bytes_mut();
        let mut count = 0;
        let names: &[&str] = if self.layout.view("ctx_gather_tables").is_some() {
            &WAVE_METADATA_CONTEXT
        } else {
            &WAVE_METADATA
        };
        for (&name, contents) in names.iter().zip(planes) {
            if contents.is_empty() {
                continue;
            }
            let view = self.layout.view(name).with_context(|| format!("Hy4 missing metadata view {name}"))?;
            ensure!(contents.len() <= view.bytes(), "Hy4 metadata {name} exceeds its admitted view");
            let at = view.offset();
            bytes[at..at + contents.len()].copy_from_slice(contents);
            sources[count] = CuteafdHostBuffer { ptr: source.ptr.wrapping_byte_add(at), bytes: contents.len(), ..source };
            lengths[count] = contents.len();
            count += 1;
        }
        self.pending = true;
        for (r, event) in ranks.iter().zip(&mut self.completion) {
            let wave = &r.waves[slot];
            let mut dst = [CuteafdDeviceBuffer::default(); WAVE_METADATA_CONTEXT.len()];
            let bufs = [
                Some(wave.step_header.buffer),
                Some(wave.positions_i64.buffer),
                Some(wave.positions_i32.buffer),
                Some(wave.dsa_slots_i64.buffer),
                Some(wave.swa_slots_i64.buffer),
                Some(wave.dsa_page_table.buffer),
                Some(wave.swa_page_table.buffer),
                Some(wave.dsa_cu_seqlens.buffer),
                Some(wave.swa_cu_seqlens.buffer),
                Some(wave.swa_seqlens.buffer),
                Some(wave.idx_limits.buffer),
                Some(wave.idx_group_pos.buffer),
                Some(wave.idx_group_slots.buffer),
                wave.ctx_gather_tables.as_ref().map(|a| a.buffer),
                wave.ctx_commit_tables.as_ref().map(|a| a.buffer),
            ];
            let mut dst_count = 0;
            for (buf_opt, plane) in bufs.into_iter().take(names.len()).zip(planes) {
                if plane.is_empty() {
                    continue;
                }
                dst[dst_count] = buf_opt.context("Hy4 wave missing target metadata buffer")?;
                dst_count += 1;
            }
            ensure!(dst_count == count, "Hy4 metadata destination count mismatch");
            r.device.run(|| {
                // SAFETY: the pinned source is private to this slot and stays immutable
                // until both events complete (or terminal retirement drains the streams).
                unsafe { r.device.library.copy_host_buffers_h2d_batch_async(
                    &dst[..count], &sources[..count], &lengths[..count], r.stream.raw,
                ) }
            })?;
            event.record(&r.stream)?;
        }
        Ok(())
    }

    fn retire(&mut self) -> Result<()> {
        if self.pending {
            for event in &self.completion {
                // SAFETY: these are this slot's recorded source-completion events.
                event.device.run(|| unsafe { event.device.library.cuda_event_synchronize(event.raw) })?;
            }
            self.pending = false;
        }
        Ok(())
    }
}

/// Optional per-rank ContextSplit DSA scratch views (allocated inside `SharedScratch`).
struct ContextScratch<'a> {
    cand_scores: Allocation<'a>,
    cand_indices: Allocation<'a>,
    partial_own: Allocation<'a>,
    lse_own: Allocation<'a>,
    partial_peer: Allocation<'a>,
    lse_peer: Allocation<'a>,
    draft_slots: Allocation<'a>,
}

/// Optional per-rank packed staging arena for 2-GPU ContextSplit gathered prefill.
struct ContextStaging<'a> {
    _arena: DeviceArena<'a, arena_class::ReadWrite>,
    kv: Allocation<'a>,
    index: Allocation<'a>,
    identity_pt: Allocation<'a>,
    empty_cand_scores: Allocation<'a>,
    empty_cand_indices: Allocation<'a>,
    pages: usize,
}

impl<'a> ContextStaging<'a> {
    fn new(
        device: Device<'a>,
        cfg: &Hy4FlashConfig,
        kv_format: MlaKvLayout,
        rank: usize,
        max_seq_pages: usize,
    ) -> Result<Self> {
        let layout = ContextStagingLayout::new(cfg, kv_format, rank, max_seq_pages)?;
        let arena = DeviceArena::new(
            device,
            layout.arena.clone(),
            ArenaTag::staging("hy4_flash/context-staging"),
        )?;
        let view = |name: &str| -> Result<Allocation<'a>> {
            let bytes = arena
                .layout()
                .view(name)
                .with_context(|| format!("Hy4-flash context staging missing view {name}"))?
                .bytes();
            arena.view(name, bytes)
        };
        let kv = view("kv")?;
        let index = view("index")?;
        let identity_pt = view("identity_pt")?;
        let empty_cand_scores = view("empty_cand_scores")?;
        let empty_cand_indices = view("empty_cand_indices")?;
        let id_bytes: Vec<u8> = (0..layout.pages as i32).flat_map(i32::to_le_bytes).collect();
        let neg_inf_bytes: Vec<u8> = (0..cfg.indexer_group_topk)
            .flat_map(|_| f32::NEG_INFINITY.to_le_bytes())
            .collect();
        let neg_one_bytes: Vec<u8> = (0..cfg.indexer_group_topk)
            .flat_map(|_| (-1i32).to_le_bytes())
            .collect();
        device.run(|| {
            device.library.copy_h2d(slice_buf(identity_pt.buffer, 0, id_bytes.len())?, &id_bytes)?;
            device.library.copy_h2d(slice_buf(empty_cand_scores.buffer, 0, neg_inf_bytes.len())?, &neg_inf_bytes)?;
            device.library.copy_h2d(slice_buf(empty_cand_indices.buffer, 0, neg_one_bytes.len())?, &neg_one_bytes)
        })?;
        Ok(Self {
            kv,
            index,
            identity_pt,
            empty_cand_scores,
            empty_cand_indices,
            pages: layout.pages,
            _arena: arena,
        })
    }

    fn inventory(&self, inventory: &mut Inventory<'_>, rank: usize) -> Result<()> {
        let prefix = ContextStagingLayout::arena_id(rank);
        for (name, alloc) in [
            ("kv", &self.kv),
            ("index", &self.index),
            ("identity_pt", &self.identity_pt),
            ("empty_cand_scores", &self.empty_cand_scores),
            ("empty_cand_indices", &self.empty_cand_indices),
        ] {
            alloc.inventory(inventory, &format!("{prefix}.{name}"))?;
        }
        Ok(())
    }
}

/// One packed hook-local scratch arena per coordinator GPU rank, shared across all wave slots.
struct SharedScratch<'a> {
    _arena: DeviceArena<'a, arena_class::ReadWrite>,
    ids: Allocation<'a>,
    r_head_in: Allocation<'a>,
    post: Allocation<'a>,
    delta: Allocation<'a>,
    delta_f32: Allocation<'a>,
    delta_sum_f32: Allocation<'a>,
    delta_norm: Allocation<'a>,
    engram_normed: Allocation<'a>,
    engram_val: Allocation<'a>,
    engram_keys: Allocation<'a>,
    q_a: Allocation<'a>,
    kv_a: Allocation<'a>,
    kv_a_padded: Allocation<'a>,
    q_resid: Allocation<'a>,
    q_raw: Allocation<'a>,
    gate: Allocation<'a>,
    query: Allocation<'a>,
    attn_out: Allocation<'a>,
    lse_out: Allocation<'a>,
    uv_out: Allocation<'a>,
    attn_scratch: Allocation<'a>,
    idx_q_raw: Allocation<'a>,
    idx_q_rot: Allocation<'a>,
    idx_w_raw: Allocation<'a>,
    idx_w_out: Allocation<'a>,
    idx_tk_raw: Allocation<'a>,
    idx_tk: Allocation<'a>,
    idx_group_tok: Allocation<'a>,
    idx_scores: Allocation<'a>,
    idx_score_floats: usize,
    idx_cand_slots: Allocation<'a>,
    idx_cand_lens: Allocation<'a>,
    ctx: Option<ContextScratch<'a>>,
    ffn_gate: Allocation<'a>,
    ffn_up: Allocation<'a>,
    ffn_act: Allocation<'a>,
    router_logits: Allocation<'a>,
    router_select: Allocation<'a>,
    route_ids: Allocation<'a>,
    route_weights: Allocation<'a>,
    latent_in: Allocation<'a>,
    wire_in: Allocation<'a>,
    routed_latent: Allocation<'a>,
    routed_out: Allocation<'a>,
    logits_tile: Allocation<'a>,
    head_logits_f32: Option<Allocation<'a>>,
    native: Option<Hy4NativeScratch<'a>>,
}

impl<'a> SharedScratch<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        device: Device<'a>,
        cfg: &Hy4FlashConfig,
        rank: usize,
        tp: usize,
        max_rows: usize,
        decode_rows: usize,
        max_seq_pages: usize,
        max_sequences: usize,
        local_vocab: usize,
        terminal: bool,
        attn_scratch_bytes: usize,
        context_split: bool,
        native_layout: Option<&ProjectionScratchLayout>,
        native_head_layout: Option<&super::native::Hy4HeadScratchSpec>,
    ) -> Result<Self> {
        let layout = SharedScratchLayout::for_target(
            cfg,
            rank,
            tp,
            max_rows,
            decode_rows,
            max_seq_pages,
            max_sequences,
            local_vocab,
            context_split,
            terminal,
        )?;
        let arena = DeviceArena::new(
            device,
            layout.arena.clone(),
            ArenaTag::workspace("hy4_flash/rank-scratch"),
        )?;
        let view = |name: &str| -> Result<Allocation<'a>> {
            let bytes = arena
                .layout()
                .view(name)
                .with_context(|| format!("Hy4 shared scratch missing view {name}"))?
                .bytes();
            arena.view(name, bytes)
        };
        let attn_scratch = view("attn_scratch")?;
        ensure!(
            attn_scratch_bytes <= attn_scratch.buffer.bytes,
            "Hy4 MLA scratch {attn_scratch_bytes} exceeds admitted {}",
            attn_scratch.buffer.bytes
        );
        let ctx = if context_split {
            Some(ContextScratch {
                cand_scores: view("ctx_cand_scores")?,
                cand_indices: view("ctx_cand_indices")?,
                partial_own: view("ctx_partial_own")?,
                lse_own: view("ctx_lse_own")?,
                partial_peer: view("ctx_partial_peer")?,
                lse_peer: view("ctx_lse_peer")?,
                draft_slots: view("ctx_draft_slots")?,
            })
        } else {
            None
        };
        let native = if native_layout.is_some() || native_head_layout.is_some() {
            Some(super::native::allocate_native_scratch(device, native_layout, native_head_layout)?)
        } else {
            None
        };
        let head_logits_f32 = if terminal {
            Some(view("head_logits_f32")?)
        } else {
            None
        };
        Ok(Self {
            ids: view("ids")?,
            r_head_in: view("r_head_in")?,
            post: view("post")?,
            delta: view("delta")?,
            delta_f32: view("delta_f32")?,
            delta_sum_f32: view("delta_sum_f32")?,
            delta_norm: view("delta_norm")?,
            engram_normed: view("engram_normed")?,
            engram_val: view("engram_val")?,
            engram_keys: view("engram_keys")?,
            q_a: view("q_a")?,
            kv_a: view("kv_a")?,
            kv_a_padded: view("kv_a_padded")?,
            q_resid: view("q_resid")?,
            q_raw: view("q_raw")?,
            gate: view("gate")?,
            query: view("query")?,
            attn_out: view("attn_out")?,
            lse_out: view("lse_out")?,
            uv_out: view("uv_out")?,
            attn_scratch,
            idx_q_raw: view("idx_q_raw")?,
            idx_q_rot: view("idx_q_rot")?,
            idx_w_raw: view("idx_w_raw")?,
            idx_w_out: view("idx_w_out")?,
            idx_tk_raw: view("idx_tk_raw")?,
            idx_tk: view("idx_tk")?,
            idx_group_tok: view("idx_group_tok")?,
            idx_scores: view("idx_scores")?,
            idx_score_floats: layout.idx_score_floats,
            idx_cand_slots: view("idx_cand_slots")?,
            idx_cand_lens: view("idx_cand_lens")?,
            ctx,
            ffn_gate: view("ffn_gate")?,
            ffn_up: view("ffn_up")?,
            ffn_act: view("ffn_act")?,
            router_logits: view("router_logits")?,
            router_select: view("router_select")?,
            route_ids: view("route_ids")?,
            route_weights: view("route_weights")?,
            latent_in: view("latent_in")?,
            wire_in: view("wire_in")?,
            routed_latent: view("routed_latent")?,
            routed_out: view("routed_out")?,
            logits_tile: view("logits_tile")?,
            head_logits_f32,
            native,
            _arena: arena,
        })
    }

    fn inventory(&self, inventory: &mut Inventory<'_>, rank: usize) -> Result<()> {
        let prefix = format!("hy4_flash.scratch.{rank}");
        for (name, alloc) in [
            ("ids", &self.ids),
            ("r_head_in", &self.r_head_in),
            ("post", &self.post),
            ("delta", &self.delta),
            ("delta_f32", &self.delta_f32),
            ("delta_sum_f32", &self.delta_sum_f32),
            ("delta_norm", &self.delta_norm),
            ("engram_normed", &self.engram_normed),
            ("engram_val", &self.engram_val),
            ("engram_keys", &self.engram_keys),
            ("q_a", &self.q_a),
            ("kv_a", &self.kv_a),
            ("kv_a_padded", &self.kv_a_padded),
            ("q_resid", &self.q_resid),
            ("q_raw", &self.q_raw),
            ("gate", &self.gate),
            ("query", &self.query),
            ("attn_out", &self.attn_out),
            ("lse_out", &self.lse_out),
            ("uv_out", &self.uv_out),
            ("attn_scratch", &self.attn_scratch),
            ("idx_q_raw", &self.idx_q_raw),
            ("idx_q_rot", &self.idx_q_rot),
            ("idx_w_raw", &self.idx_w_raw),
            ("idx_w_out", &self.idx_w_out),
            ("idx_tk_raw", &self.idx_tk_raw),
            ("idx_tk", &self.idx_tk),
            ("idx_group_tok", &self.idx_group_tok),
            ("idx_scores", &self.idx_scores),
            ("idx_cand_slots", &self.idx_cand_slots),
            ("idx_cand_lens", &self.idx_cand_lens),
            ("ffn_gate", &self.ffn_gate),
            ("ffn_up", &self.ffn_up),
            ("ffn_act", &self.ffn_act),
            ("router_logits", &self.router_logits),
            ("router_select", &self.router_select),
            ("route_ids", &self.route_ids),
            ("route_weights", &self.route_weights),
            ("latent_in", &self.latent_in),
            ("wire_in", &self.wire_in),
            ("routed_latent", &self.routed_latent),
            ("routed_out", &self.routed_out),
            ("logits_tile", &self.logits_tile),
        ] {
            alloc.inventory(inventory, &format!("{prefix}.{name}"))?;
        }
        if let Some(ctx) = &self.ctx {
            for (name, alloc) in [
                ("ctx_cand_scores", &ctx.cand_scores),
                ("ctx_cand_indices", &ctx.cand_indices),
                ("ctx_partial_own", &ctx.partial_own),
                ("ctx_lse_own", &ctx.lse_own),
                ("ctx_partial_peer", &ctx.partial_peer),
                ("ctx_lse_peer", &ctx.lse_peer),
                ("ctx_draft_slots", &ctx.draft_slots),
            ] {
                alloc.inventory(inventory, &format!("{prefix}.{name}"))?;
            }
        }
        if let Some(head) = &self.head_logits_f32 {
            head.inventory(inventory, &format!("{prefix}.head_logits_f32"))?;
        }
        if let Some(native) = &self.native {
            native.inventory(inventory, rank)?;
        }
        Ok(())
    }
}

fn launch_proj_out(
    r: &RankRuntime<'_>,
    stem: &str,
    bf16_prog: &Program<'_>,
    rows: usize,
    phase: StepPhase,
    input: CuteafdDeviceBuffer,
    output: CuteafdDeviceBuffer,
) -> Result<()> {
    if let Some(linear) = r.weights.native.get(stem) {
        let native = r.shared.native.as_ref().context("Hy4 native core missing scratch")?;
        let scratch = native.scratch.as_ref().context("Hy4 native core missing chain")?;
        return match r.live.step_header() {
            header @ Some(_) => linear.launch_live(rows, input, output, scratch, header, r.stream.raw),
            None => native.launch_target(linear, rows, phase, input, output, r.stream.raw),
        };
    }
    // SAFETY: caller ensures device active and all buffers live through stream drain.
    unsafe {
        r.live.launch(
            bf16_prog,
            &[input.ptr, r.weights.weight(stem)?.ptr, output.ptr],
            &[Scalar::I32(rows as i32)],
            r.stream.raw,
        )
    }
}

fn launch_proj_kv_a(
    r: &RankRuntime<'_>,
    stem: &str,
    rows: usize,
    phase: StepPhase,
    input: CuteafdDeviceBuffer,
    output_576: CuteafdDeviceBuffer,
) -> Result<()> {
    if let Some(linear) = r.weights.native.get(stem) {
        let native = r.shared.native.as_ref().context("Hy4 native core missing scratch")?;
        let scratch = native.scratch.as_ref().context("Hy4 native core missing chain")?;
        match r.live.step_header() {
            header @ Some(_) => linear.launch_live(rows, input, r.shared.kv_a_padded.buffer, scratch, header, r.stream.raw)?,
            None => native.launch_target(linear, rows, phase, input, r.shared.kv_a_padded.buffer, r.stream.raw)?,
        }
        // SAFETY: kv_a_padded [rows, 640] BF16 and output_576 [rows, 576] BF16 are disjoint admitted buffers.
        // Inside a bucketed section `rows` is the bucket: a plain row-local copy within both
        // scratch planes whose masked rows no later live launch reads.
        return unsafe {
            r.device.library.copy_d2d_2d_async(
                output_576,
                KV_A_DIM * 2,
                r.shared.kv_a_padded.buffer,
                KV_A_PADDED * 2,
                KV_A_DIM * 2,
                rows,
                r.stream.raw,
            )
        };
    }
    // SAFETY: caller ensures device active and all buffers live through stream drain.
    unsafe {
        r.live.launch(
            &r.programs.proj_kv_a,
            &[input.ptr, r.weights.weight(stem)?.ptr, output_576.ptr],
            &[Scalar::I32(rows as i32)],
            r.stream.raw,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_proj_split(
    r: &RankRuntime<'_>,
    gpus: usize,
    stem: &str,
    bf16_prog: &Program<'_>,
    rows: usize,
    phase: StepPhase,
    input: CuteafdDeviceBuffer,
    out_tp1_bf16: CuteafdDeviceBuffer,
    out_tp2_f32: CuteafdDeviceBuffer,
) -> Result<()> {
    if let Some(linear) = r.weights.native.get(stem) {
        let native = r.shared.native.as_ref().context("Hy4 native core missing scratch")?;
        let scratch = native.scratch.as_ref().context("Hy4 native core missing chain")?;
        return match (r.live.step_header(), gpus) {
            (header @ Some(_), 1) => linear.launch_live(rows, input, out_tp1_bf16, scratch, header, r.stream.raw),
            (header @ Some(_), _) => linear.partial_live(rows, input, out_tp2_f32, scratch, header, r.stream.raw),
            (None, 1) => native.launch_target(linear, rows, phase, input, out_tp1_bf16, r.stream.raw),
            (None, _) => native.launch_target_partial(linear, rows, phase, input, out_tp2_f32, r.stream.raw),
        };
    }
    let out = if gpus == 1 { out_tp1_bf16.ptr } else { out_tp2_f32.ptr };
    // SAFETY: caller ensures device active and all buffers live through stream drain.
    unsafe {
        r.live.launch(
            bf16_prog,
            &[input.ptr, r.weights.weight(stem)?.ptr, out],
            &[Scalar::I32(rows as i32)],
            r.stream.raw,
        )
    }
}

fn launch_rank_lm_head(
    r: &RankRuntime<'_>,
    count: usize,
    x_buf: CuteafdDeviceBuffer,
    out_buf: CuteafdDeviceBuffer,
) -> Result<()> {
    if let Some(native_head) = r.weights.native.get("lm_head") {
        let head_scratch = r
            .shared
            .native
            .as_ref()
            .and_then(|n| n.head_scratch.as_ref())
            .context("Hy4 native lm_head missing scratch")?;
        return native_head.launch_head(count, x_buf, out_buf, head_scratch, r.stream.raw);
    }
    let head = r.weights.head.as_ref().context("missing VocabularyHead")?;
    let lm_head_w = r.weights.weight("lm_head")?;
    // SAFETY: caller ensures device active and buffers live through stream drain/handoff.
    unsafe {
        target_head::launch(
            TargetHead::configured(),
            head,
            x_buf.ptr,
            lm_head_w.ptr,
            out_buf.ptr.cast(),
            count,
            r.stream.raw,
        )
    }
}

/// Every AOT program a bucketed target section launches on one rank: iHC, Engram, the MLA
/// writers/absorbs/decode attention/sink-UV, the DSA indexer key and query chains, the norms,
/// router scores and expert input quant, the FFN activations and every BF16 projection. The
/// head (`hc_head`), prefill attention, the eager indexer pool/score/top-k, ContextSplit
/// combine and the DFly2 programs run outside the bucketed sections.
fn live_section_programs<'p, 'a>(p: &'p Hy4Programs<'a>) -> Vec<&'p Program<'a>> {
    vec![
        &p.ihc_pre, &p.ihc_post, &p.ihc_post_pre,
        &p.engram_head_norm, &p.engram_gate_add, &p.proj_engram_value, &p.proj_engram_key,
        &p.mla_rank_norm_pack_dsa, &p.mla_rank_norm_pack_swa, &p.mla_q_absorb_dsa, &p.mla_q_absorb_swa,
        p.mla_sink_gate_uv_dsa(StepPhase::Decode), p.mla_sink_gate_uv_swa(StepPhase::Decode),
        &p.mla_dsa_decode, &p.mla_swa_decode,
        &p.proj_indexer_wk, &p.rms_norm_128, &p.proj_indexer_wq_b, &p.proj_indexer_weights, &p.indexer_query_rope,
        &p.rms_norm_3072, p.proj_router(StepPhase::Decode), &p.route_weights, &p.expert_input_quant,
        &p.post_silu_split_dense, &p.post_silu_split_shared,
        &p.proj_q_a, &p.proj_kv_a, &p.proj_q_b_dsa, &p.proj_q_b_swa, &p.proj_linear_gate_dsa, &p.proj_linear_gate_swa,
        &p.proj_o_dsa, &p.proj_o_swa, &p.proj_latent_down, &p.proj_latent_up,
        &p.proj_dense_gate_up, &p.proj_dense_down, &p.proj_shared_gate_up, &p.proj_shared_down,
    ]
}

struct RankRuntime<'a> {
    /// Must stay first: drains `stream` before anything below is released.
    _drain: StreamDrain<'a>,
    /// Must be next so CUDA graphs drain and destroy before any captured storage
    /// or `RankCompletion` event in `onboarded_experts` drops.
    graphs: Hy4Graphs<'a>,
    device: Device<'a>,
    stream: Rc<Stream<'a>>,
    programs: Hy4Programs<'a>,
    /// The `*_live` twins every bucketed section launches (`--decode-graph-buckets on`)
    /// and the header of the bucketed section being recorded; empty otherwise.
    live: LivePrograms<'a>,
    mla_splits: MlaSplitPlan,
    weights: Hy4RankWeights<'a>,
    l2_prefetch: Option<crate::shared::l2_prefetch::L2Prefetch>,
    cache: Rc<Hy4CacheRank<'a>>,
    shared: SharedScratch<'a>,
    context_staging: Option<ContextStaging<'a>>,
    waves: Vec<WaveScratch<'a>>,
    bf16_add: Bf16Add<'a>,
    f32_add: F32Add<'a>,
    bf16_f32_add: Bf16F32Add<'a>,
    /// The F32 -> BF16 narrow (RNE, as `cuda_f32_to_bf16_async`) for live TP2 egress; bound only
    /// once buckets resolve active, so exact-row launches never require its symbol.
    narrow: Option<F32Bf16Narrow<'a>>,
    quantize_grid: Fp8QuantizeGrid,
    /// The lane keeps `stream` for these experts, which drop after the rank's own handles.
    onboarded_experts: RefCell<Option<Exl3Lane<'a>>>,
    /// A BMS launch's writer operands (RFC #402 C4); `None` for every other record.
    bms: Option<RankBms<'a>>,
}

/// One rank's view of a BMS launch: its writer and seal and each DSA layer's BMS ordinal (the
/// SWA layers store no BMS pages).
struct RankBms<'a> {
    rank: Rc<BmsRank<'a>>,
    dsa_index_of: BTreeMap<usize, usize>,
}

impl RankBms<'_> {
    /// DSA layer `layer`'s BMS layer.
    fn layer(&self, layer: usize) -> Result<usize> {
        self.dsa_index_of.get(&layer).copied().with_context(|| format!("Hy4-flash layer {layer} is not a DSA layer"))
    }
}

impl<'a> RankRuntime<'a> {
    /// Runs one decode section's launches on this rank's device. `header` is this rank's
    /// wave step header in a bucketed step (every launch takes its live form at the bucket
    /// rows); `None` keeps the exact launches.
    fn section(&self, header: Option<DecodeStepHeaderDeviceRef>, work: impl FnOnce() -> Result<()>) -> Result<()> {
        self.device.run(|| self.live.with_header(header, work))
    }

    /// A rung without full live expert coverage keeps one exact-row `LocalExperts` section at the live `rows`, enqueued right after
    /// the bucketed section that routed them (the same stream order as the fused exact-row
    /// sections).
    #[allow(clippy::too_many_arguments)]
    fn local_experts_exact(
        &self,
        layer: usize,
        gpus: usize,
        rows: usize,
        skip_routed: bool,
        usage: Option<&ExpertUsage<'a>>,
        count_usage: bool,
        usage_phase: UsagePhase,
        record_usage: bool,
    ) -> Result<()> {
        self.graphs.run(GraphKey::new(layer, rows, GraphSection::LocalExperts), &self.stream, || {
            self.section(None, || {
                self.local_exl3(layer, gpus, usage_phase, rows, skip_routed)?;
                if record_usage {
                    self.record_expert_usage_local(usage, count_usage, skip_routed, false, layer, usage_phase, rows)?;
                }
                Ok(())
            })
        })
    }

    fn engram_compute(&self, p: &str, slot: usize, wave_slot: usize, rows: usize, use_a: bool) -> Result<()> {
        let w = &self.waves[wave_slot];
        let r_cur = if use_a { w.r_a.buffer } else { w.r_b.buffer };
        let ep = format!("{p}.engram_layer");
        let s = [Scalar::I32(rows as i32)];
        // SAFETY: admitted arena weight views & rank scratch live through stream drain.
        unsafe {
            self.live.launch(
                &self.programs.engram_head_norm,
                &[
                    w.engram_raw[slot].buffer.ptr,
                    self.weights.buf(&format!("{ep}.lookup_per_head_norms.packed"))?.ptr,
                    self.shared.engram_normed.buffer.ptr,
                ],
                &s, self.stream.raw,
            )?;
            self.live.launch(
                &self.programs.proj_engram_value,
                &[self.shared.engram_normed.buffer.ptr, self.weights.weight(&format!("{ep}.value_proj"))?.ptr, self.shared.engram_val.buffer.ptr],
                &s, self.stream.raw,
            )?;
            self.live.launch(
                &self.programs.proj_engram_key,
                &[self.shared.engram_normed.buffer.ptr, self.weights.buf(&format!("{ep}.key_projs.packed.weight"))?.ptr, self.shared.engram_keys.buffer.ptr],
                &s, self.stream.raw,
            )?;
            self.live.launch(
                &self.programs.engram_gate_add,
                &[
                    r_cur.ptr,
                    self.shared.engram_keys.buffer.ptr,
                    self.weights.buf(&format!("{ep}.key_projs.packed.bias"))?.ptr,
                    self.shared.engram_val.buffer.ptr,
                    self.weights.buf(&format!("{ep}.value_proj.bias"))?.ptr,
                    self.weights.buf(&format!("{ep}.norm_key.packed"))?.ptr,
                    self.weights.buf(&format!("{ep}.norm_query.packed"))?.ptr,
                    self.weights.buf(&format!("{ep}.unified_pre_gamma"))?.ptr,
                    self.weights.buf(&format!("{ep}.unified_per_hc_scales.packed"))?.ptr,
                    w.engram_masked[slot].buffer.ptr,
                ],
                &s, self.stream.raw,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_pre(
        &self,
        p: &str,
        layer: usize,
        is_sparse: bool,
        local_heads: usize,
        wave_slot: usize,
        rows: usize,
        phase: StepPhase,
        use_a: bool,
        fused_prev_post: Option<bool>,
        kv_cache_buf: CuteafdDeviceBuffer,
    ) -> Result<()> {
        let w = &self.waves[wave_slot];
        let r_cur = if use_a { w.r_a.buffer } else { w.r_b.buffer };
        let s_rows = [Scalar::I32(rows as i32)];
        let inv_freq = if is_sparse { self.weights.inv_freq_dsa.buffer.ptr } else { self.weights.inv_freq_swa.buffer.ptr };
        let kv_slots_ptr = if is_sparse {
            w.dsa_slots_i64.buffer.ptr
        } else {
            w.swa_slots_i64.buffer.ptr
        };
        let (w_uk, _) = self.weights.kv_b_absorbed(layer, local_heads)?;
        let pack = if is_sparse { &self.programs.mla_rank_norm_pack_dsa } else { &self.programs.mla_rank_norm_pack_swa };
        let (proj_qb, proj_gate, q_abs) = if is_sparse {
            (&self.programs.proj_q_b_dsa, &self.programs.proj_linear_gate_dsa, &self.programs.mla_q_absorb_dsa)
        } else {
            (&self.programs.proj_q_b_swa, &self.programs.proj_linear_gate_swa, &self.programs.mla_q_absorb_swa)
        };
        // SAFETY: all arena weight views, cache planes, and scratch stay live through stream drain.
        unsafe {
            if let Some(prev_use_a) = fused_prev_post {
                let r_in = if prev_use_a { w.r_a.buffer } else { w.r_b.buffer };
                self.live.launch(
                    &self.programs.ihc_post_pre,
                    &[
                        self.shared.delta_norm.buffer.ptr,
                        r_in.ptr,
                        w.post_ffn.buffer.ptr,
                        self.weights.buf(&format!("{p}.hc_attn_layer.hc_pre.hc_fn"))?.ptr,
                        self.weights.buf(&format!("{p}.hc_attn_layer.hc_pre.hc_scale"))?.ptr,
                        self.weights.buf(&format!("{p}.hc_attn_layer.hc_pre.hc_base"))?.ptr,
                        self.weights.buf(&format!("{p}.input_layernorm.weight"))?.ptr,
                        r_cur.ptr,
                        self.shared.post.buffer.ptr,
                        w.y.buffer.ptr,
                    ],
                    &s_rows, self.stream.raw,
                )?;
            } else {
                self.live.launch(
                    &self.programs.ihc_pre,
                    &[
                        r_cur.ptr,
                        self.weights.buf(&format!("{p}.hc_attn_layer.hc_pre.hc_fn"))?.ptr,
                        self.weights.buf(&format!("{p}.hc_attn_layer.hc_pre.hc_scale"))?.ptr,
                        self.weights.buf(&format!("{p}.hc_attn_layer.hc_pre.hc_base"))?.ptr,
                        self.weights.buf(&format!("{p}.input_layernorm.weight"))?.ptr,
                        self.shared.post.buffer.ptr,
                        w.y.buffer.ptr,
                    ],
                    &s_rows, self.stream.raw,
                )?;
            }
            launch_proj_out(
                self,
                &format!("{p}.self_attn.q_a_proj"),
                &self.programs.proj_q_a,
                rows,
                phase,
                w.y.buffer,
                self.shared.q_a.buffer,
            )?;
            launch_proj_kv_a(
                self,
                &format!("{p}.self_attn.kv_a_proj_with_mqa"),
                rows,
                phase,
                w.y.buffer,
                self.shared.kv_a.buffer,
            )?;
            let q_a = self.shared.q_a.buffer.ptr;
            let kv_a = self.shared.kv_a.buffer.ptr;
            let q_norm = self.weights.buf(&format!("{p}.self_attn.q_a_layernorm.weight"))?.ptr;
            let kv_norm = self.weights.buf(&format!("{p}.self_attn.kv_a_layernorm.weight"))?.ptr;
            let positions = w.positions_i64.buffer.ptr;
            let q_resid = self.shared.q_resid.buffer.ptr;
            match self.bms.as_ref().filter(|_| is_sparse) {
                // A BMS DSA layer (RFC #402 C4): the pre-pass leaves BF16 latent and RoPE rows, and
                // the open-page writer stores the records and stages each open page's rows.
                Some(bms) => {
                    let [latent, rope] = bms.rank.latent_rope()?;
                    self.live.launch(pack, &[q_a, kv_a, q_norm, kv_norm, positions, inv_freq, q_resid, latent, rope], &s_rows,
                        self.stream.raw)?;
                    bms.rank.open_write(bms.layer(layer)?, wave_slot, kv_slots_ptr, rows)?;
                }
                None => self.live.launch(pack, &[q_a, kv_a, q_norm, kv_norm, kv_slots_ptr, positions, inv_freq, q_resid, kv_cache_buf.ptr],
                    &s_rows, self.stream.raw)?,
            }
            launch_proj_out(
                self,
                &format!("{p}.self_attn.q_b_proj"),
                proj_qb,
                rows,
                phase,
                self.shared.q_resid.buffer,
                self.shared.q_raw.buffer,
            )?;
            launch_proj_out(
                self,
                &format!("{p}.self_attn.linear_gate"),
                proj_gate,
                rows,
                phase,
                w.y.buffer,
                self.shared.gate.buffer,
            )?;
            self.live.launch(
                q_abs,
                &[self.shared.q_raw.buffer.ptr, w_uk, w.positions_i64.buffer.ptr, inv_freq, self.shared.query.buffer.ptr],
                &s_rows, self.stream.raw,
            )
        }
    }

    /// Sequence-independent DSA attention front for 2-GPU gathered ContextSplit prefill:
    /// runs iHC pre (or fused previous-FFN iHC post+pre), `q_a_proj`, `kv_a_proj_with_mqa`,
    /// `linear_gate_dsa`, and `dsa_index_wk` once across all `rows` before per-member `gathered_prefill_with`.
    #[allow(clippy::too_many_arguments)]
    fn attn_pre_gathered_dsa_front(
        &self,
        p: &str,
        wave_slot: usize,
        rows: usize,
        use_a: bool,
        fused_prev_post: Option<bool>,
    ) -> Result<()> {
        let w = &self.waves[wave_slot];
        let r_cur = if use_a { w.r_a.buffer } else { w.r_b.buffer };
        let s_rows = [Scalar::I32(rows as i32)];
        // SAFETY: arena weight views and scratch live through stream drain.
        unsafe {
            if let Some(prev_use_a) = fused_prev_post {
                let r_in = if prev_use_a { w.r_a.buffer } else { w.r_b.buffer };
                self.live.launch(
                    &self.programs.ihc_post_pre,
                    &[
                        self.shared.delta_norm.buffer.ptr,
                        r_in.ptr,
                        w.post_ffn.buffer.ptr,
                        self.weights.buf(&format!("{p}.hc_attn_layer.hc_pre.hc_fn"))?.ptr,
                        self.weights.buf(&format!("{p}.hc_attn_layer.hc_pre.hc_scale"))?.ptr,
                        self.weights.buf(&format!("{p}.hc_attn_layer.hc_pre.hc_base"))?.ptr,
                        self.weights.buf(&format!("{p}.input_layernorm.weight"))?.ptr,
                        r_cur.ptr,
                        self.shared.post.buffer.ptr,
                        w.y.buffer.ptr,
                    ],
                    &s_rows,
                    self.stream.raw,
                )?;
            } else {
                self.live.launch(
                    &self.programs.ihc_pre,
                    &[
                        r_cur.ptr,
                        self.weights.buf(&format!("{p}.hc_attn_layer.hc_pre.hc_fn"))?.ptr,
                        self.weights.buf(&format!("{p}.hc_attn_layer.hc_pre.hc_scale"))?.ptr,
                        self.weights.buf(&format!("{p}.hc_attn_layer.hc_pre.hc_base"))?.ptr,
                        self.weights.buf(&format!("{p}.input_layernorm.weight"))?.ptr,
                        self.shared.post.buffer.ptr,
                        w.y.buffer.ptr,
                    ],
                    &s_rows,
                    self.stream.raw,
                )?;
            }
            launch_proj_out(
                self,
                &format!("{p}.self_attn.q_a_proj"),
                &self.programs.proj_q_a,
                rows,
                StepPhase::Prefill,
                w.y.buffer,
                self.shared.q_a.buffer,
            )?;
            launch_proj_kv_a(
                self,
                &format!("{p}.self_attn.kv_a_proj_with_mqa"),
                rows,
                StepPhase::Prefill,
                w.y.buffer,
                self.shared.kv_a.buffer,
            )?;
            launch_proj_out(
                self,
                &format!("{p}.self_attn.linear_gate"),
                &self.programs.proj_linear_gate_dsa,
                rows,
                StepPhase::Prefill,
                w.y.buffer,
                self.shared.gate.buffer,
            )?;
        }
        self.dsa_index_wk(p, wave_slot, rows)
    }

    fn dsa_index_wk(&self, p: &str, wave_slot: usize, rows: usize) -> Result<()> {
        let w = &self.waves[wave_slot];
        let ip = format!("{p}.self_attn.compressed_indexer");
        let s_rows = [Scalar::I32(rows as i32)];
        // SAFETY: arena weight views and scratch live through stream drain.
        unsafe {
            self.live.launch(
                &self.programs.proj_indexer_wk,
                &[w.y.buffer.ptr, self.weights.weight(&format!("{ip}.token_key_projection"))?.ptr, self.shared.idx_tk_raw.buffer.ptr],
                &s_rows, self.stream.raw,
            )?;
            let tk_w = self.weights.buf(&format!("{ip}.token_key_norm.weight"))?.ptr;
            self.live.launch(
                &self.programs.rms_norm_128,
                &[self.shared.idx_tk_raw.buffer.ptr, tk_w, tk_w, tk_w, tk_w, tk_w, self.shared.idx_tk.buffer.ptr],
                &s_rows, self.stream.raw,
            )
        }
    }

    fn dsa_index_q(&self, p: &str, wave_slot: usize, rows: usize) -> Result<()> {
        let w = &self.waves[wave_slot];
        let ip = format!("{p}.self_attn.compressed_indexer");
        let s_rows = [Scalar::I32(rows as i32)];
        let inv_freq = self.weights.inv_freq_dsa.buffer.ptr;
        // SAFETY: arena weight views and scratch live through stream drain.
        unsafe {
            self.live.launch(
                &self.programs.proj_indexer_wq_b,
                &[self.shared.q_resid.buffer.ptr, self.weights.weight(&format!("{ip}.query_projection"))?.ptr, self.shared.idx_q_raw.buffer.ptr],
                &s_rows, self.stream.raw,
            )?;
            self.live.launch(
                &self.programs.proj_indexer_weights,
                &[w.y.buffer.ptr, self.weights.weight(&format!("{ip}.head_weight_projection"))?.ptr, self.shared.idx_w_raw.buffer.ptr],
                &s_rows, self.stream.raw,
            )?;
            self.live.launch(
                &self.programs.indexer_query_rope,
                &[
                    self.shared.idx_q_raw.buffer.ptr,
                    self.shared.idx_w_raw.buffer.ptr,
                    w.positions_i64.buffer.ptr,
                    inv_freq,
                    self.shared.idx_q_rot.buffer.ptr,
                    self.shared.idx_w_out.buffer.ptr,
                ],
                &s_rows, self.stream.raw,
            )
        }
    }

    fn dsa_attn_context_partials(
        &self,
        rank: usize,
        assembled_query: *mut std::ffi::c_void,
        kv_cache_buf: CuteafdDeviceBuffer,
        wave_slot: usize,
        rows: usize,
        decode: bool,
    ) -> Result<()> {
        let ctx_progs = self.programs.context.as_ref().context("Hy4 ContextSplit programs missing")?;
        let ctx = self.shared.ctx.as_ref().context("Hy4 ContextSplit scratch missing")?;
        let w = &self.waves[wave_slot];
        let splits = if decode { self.mla_splits.dsa_partial } else { 2 };
        // Every rank computes ALL 32 heads over its local parity pages by launching both h0 and h16:
        // rank 0 keeps h0 locally and pushes h16; rank 1 keeps h16 locally and pushes h0.
        let (own_prog, peer_prog) = if rank == 0 {
            (&ctx_progs.dsa_partial_h0, &ctx_progs.dsa_partial_h16)
        } else {
            (&ctx_progs.dsa_partial_h16, &ctx_progs.dsa_partial_h0)
        };
        let scalars = [
            Scalar::I32(rows as i32),
            Scalar::I64(CANDIDATE_TOPK as i64),
            Scalar::I32(splits),
        ];
        // SAFETY: assembled_query, local kv_cache, cand_slots/lens, and partial buffers live through stream drain.
        unsafe {
            own_prog.launch(
                &[
                    assembled_query,
                    kv_cache_buf.ptr,
                    self.shared.idx_cand_slots.buffer.ptr,
                    self.shared.idx_cand_lens.buffer.ptr,
                    w.dsa_cu_seqlens.buffer.ptr,
                    ctx.partial_own.buffer.ptr,
                    ctx.lse_own.buffer.ptr,
                    self.shared.attn_scratch.buffer.ptr,
                ],
                &scalars,
                self.stream.raw,
            )?;
            peer_prog.launch(
                &[
                    assembled_query,
                    kv_cache_buf.ptr,
                    self.shared.idx_cand_slots.buffer.ptr,
                    self.shared.idx_cand_lens.buffer.ptr,
                    w.dsa_cu_seqlens.buffer.ptr,
                    ctx.partial_peer.buffer.ptr,
                    ctx.lse_peer.buffer.ptr,
                    self.shared.attn_scratch.buffer.ptr,
                ],
                &scalars,
                self.stream.raw,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dsa_context_combine(
        &self,
        rank: usize,
        p: &str,
        received_partial: *mut std::ffi::c_void,
        received_lse: *mut std::ffi::c_void,
        chunk_start: usize,
        chunk_rows: usize,
    ) -> Result<()> {
        let ctx_progs = self.programs.context.as_ref().context("Hy4 ContextSplit programs missing")?;
        let ctx = self.shared.ctx.as_ref().context("Hy4 ContextSplit scratch missing")?;
        let [o0, o1] = context::combine_order(rank, ctx.partial_own.buffer.ptr, received_partial);
        let [l0, l1] = context::combine_order(rank, ctx.lse_own.buffer.ptr, received_lse);
        let sink = self.weights.buf(&format!("{p}.self_attn.learnable_sink_param"))?.ptr;
        let out_ptr = self
            .shared
            .attn_out
            .buffer
            .ptr
            .cast::<u8>()
            .wrapping_add(chunk_start * 16 * 512 * 2)
            .cast();
        // SAFETY: ContextExchange::wait_partial ordered received_partial/lse before this kernel;
        // combine_order guarantees fixed GPU0-then-GPU1 order and applies natural-log sink once.
        unsafe {
            ctx_progs.lse_combine2.launch(
                &[o0, l0, o1, l1, sink, out_ptr],
                &[Scalar::I32(chunk_rows as i32)],
                self.stream.raw,
            )
        }
    }

    fn dsa_context_gate_uv_o(
        &self,
        p: &str,
        layer: usize,
        local_heads: usize,
        rows: usize,
        phase: StepPhase,
    ) -> Result<()> {
        let ctx_progs = self.programs.context.as_ref().context("Hy4 ContextSplit programs missing")?;
        let (_, w_uv) = self.weights.kv_b_absorbed(layer, local_heads)?;
        // SAFETY: attn_out already has sink folded by lse_combine2; mla_gate_uv_dsa applies UV + sigmoid(gate) only.
        unsafe {
            ctx_progs.mla_gate_uv_dsa.launch(
                &[
                    self.shared.attn_out.buffer.ptr,
                    w_uv,
                    self.shared.gate.buffer.ptr,
                    self.shared.uv_out.buffer.ptr,
                ],
                &[Scalar::I32(rows as i32)],
                self.stream.raw,
            )?;
        }
        launch_proj_split(
            self,
            2,
            &format!("{p}.self_attn.o_proj"),
            &self.programs.proj_o_dsa,
            rows,
            phase,
            self.shared.uv_out.buffer,
            self.shared.delta.buffer,
            self.shared.delta_f32.buffer,
        )
    }

    fn dsa_attn(&self, kv_cache_buf: CuteafdDeviceBuffer, wave_slot: usize, rows: usize, decode: bool) -> Result<()> {
        let w = &self.waves[wave_slot];
        // SAFETY: cache and scratch live through stream drain.
        unsafe {
            self.live.launch(
                &self.programs.mla_dsa_decode,
                &[
                    self.shared.query.buffer.ptr,
                    kv_cache_buf.ptr,
                    self.shared.idx_cand_slots.buffer.ptr,
                    self.shared.idx_cand_lens.buffer.ptr,
                    w.dsa_cu_seqlens.buffer.ptr,
                    self.shared.attn_out.buffer.ptr,
                    self.shared.lse_out.buffer.ptr,
                    self.shared.attn_scratch.buffer.ptr,
                ],
                &[Scalar::I32(rows as i32), Scalar::I32(rows as i32), Scalar::I64(CANDIDATE_TOPK as i64),
                    Scalar::I32(if decode { self.mla_splits.dsa } else { 1 })],
                self.stream.raw,
            )
        }
    }

    fn swa_attn(
        &self,
        kv_cache_buf: CuteafdDeviceBuffer,
        wave_slot: usize,
        rows: usize,
        members_len: usize,
        swa_pt_stride: usize,
        decode: bool,
    ) -> Result<()> {
        let w = &self.waves[wave_slot];
        let (swa_prog, splits) = if decode {
            (&self.programs.mla_swa_decode, self.mla_splits.swa)
        } else {
            (&self.programs.mla_swa_extend, 1)
        };
        // SAFETY: cache and scratch live through stream drain.
        unsafe {
            self.live.launch(
                swa_prog,
                &[
                    self.shared.query.buffer.ptr,
                    kv_cache_buf.ptr,
                    w.swa_page_table.buffer.ptr,
                    w.swa_seqlens.buffer.ptr,
                    w.swa_cu_seqlens.buffer.ptr,
                    self.shared.attn_out.buffer.ptr,
                    self.shared.lse_out.buffer.ptr,
                    self.shared.attn_scratch.buffer.ptr,
                ],
                &[
                    Scalar::I32(rows as i32),
                    Scalar::I32(members_len as i32),
                    Scalar::I64(swa_pt_stride as i64),
                    Scalar::I32(splits),
                ],
                self.stream.raw,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_out(
        &self,
        p: &str,
        layer: usize,
        is_sparse: bool,
        gpus: usize,
        local_heads: usize,
        rows: usize,
        phase: StepPhase,
    ) -> Result<()> {
        let (_, w_uv) = self.weights.kv_b_absorbed(layer, local_heads)?;
        let (sink_uv, proj_o) = if is_sparse {
            (self.programs.mla_sink_gate_uv_dsa(phase), &self.programs.proj_o_dsa)
        } else {
            (self.programs.mla_sink_gate_uv_swa(phase), &self.programs.proj_o_swa)
        };
        let s_rows = [Scalar::I32(rows as i32)];
        // SAFETY: arena weights and scratch live through stream drain.
        unsafe {
            self.live.launch(
                sink_uv,
                &[
                    self.shared.attn_out.buffer.ptr,
                    w_uv,
                    self.shared.gate.buffer.ptr,
                    self.shared.lse_out.buffer.ptr,
                    self.weights.buf(&format!("{p}.self_attn.learnable_sink_param"))?.ptr,
                    self.shared.uv_out.buffer.ptr,
                ],
                &s_rows, self.stream.raw,
            )?;
        }
        launch_proj_split(
            self,
            gpus,
            &format!("{p}.self_attn.o_proj"),
            proj_o,
            rows,
            phase,
            self.shared.uv_out.buffer,
            self.shared.delta.buffer,
            self.shared.delta_f32.buffer,
        )
    }

    fn post_attn_ihc(&self, p: &str, wave_slot: usize, rows: usize, use_a: bool) -> Result<()> {
        let w = &self.waves[wave_slot];
        let (r_in, r_out) = if use_a {
            (w.r_a.buffer, w.r_b.buffer)
        } else {
            (w.r_b.buffer, w.r_a.buffer)
        };
        let s_rows = [Scalar::I32(rows as i32)];
        // SAFETY: arena weights and scratch live through stream drain.
        unsafe {
            let ppn = self.weights.buf(&format!("{p}.self_attn.post_proj_norm.weight"))?.ptr;
            self.live.launch(
                &self.programs.rms_norm_3072,
                &[self.shared.delta.buffer.ptr, ppn, ppn, ppn, ppn, ppn, self.shared.delta_norm.buffer.ptr],
                &s_rows, self.stream.raw,
            )?;
            self.live.launch(
                &self.programs.ihc_post_pre,
                &[
                    self.shared.delta_norm.buffer.ptr,
                    r_in.ptr,
                    self.shared.post.buffer.ptr,
                    self.weights.buf(&format!("{p}.hc_mlp_layer.hc_pre.hc_fn"))?.ptr,
                    self.weights.buf(&format!("{p}.hc_mlp_layer.hc_pre.hc_scale"))?.ptr,
                    self.weights.buf(&format!("{p}.hc_mlp_layer.hc_pre.hc_base"))?.ptr,
                    self.weights.buf(&format!("{p}.post_attention_layernorm.weight"))?.ptr,
                    r_out.ptr,
                    w.post_ffn.buffer.ptr,
                    w.y.buffer.ptr,
                ],
                &s_rows, self.stream.raw,
            )
        }
    }

    /// The gate and up projections of `block` on `input`. `held`: the launch before converted `input` for INT8 decode.
    fn gate_up(&self, block: &str, bf16_prog: &Program<'_>, rows: usize, phase: StepPhase, input: CuteafdDeviceBuffer, held: bool)
        -> Result<()> {
        let [gate, up] = ["gate_proj", "up_proj"].map(|name| format!("{block}.{name}"));
        let (gate_out, up_out) = (self.shared.ffn_gate.buffer, self.shared.ffn_up.buffer);
        if phase == StepPhase::Decode && self.live.step_header().is_none() {
            if let Some(scratch) = self.shared.native.as_ref().and_then(|native| native.scratch.as_ref()) {
                if self.weights.native.launch_int8_pair([(&gate, gate_out), (&up, up_out)], rows, input, held, scratch, self.stream.raw)? {
                    return Ok(());
                }
            }
        }
        launch_proj_out(self, &gate, bf16_prog, rows, phase, input, gate_out)?;
        launch_proj_out(self, &up, bf16_prog, rows, phase, input, up_out)
    }

    fn dense_ffn(&self, p: &str, gpus: usize, wave_slot: usize, rows: usize, phase: StepPhase) -> Result<()> {
        let w = &self.waves[wave_slot];
        let s_rows = [Scalar::I32(rows as i32)];
        self.gate_up(&format!("{p}.mlp"), &self.programs.proj_dense_gate_up, rows, phase, w.y.buffer, false)?;
        // SAFETY: arena weights and scratch live through stream drain.
        unsafe {
            self.live.launch(
                &self.programs.post_silu_split_dense,
                &[self.shared.ffn_gate.buffer.ptr, self.shared.ffn_up.buffer.ptr, self.shared.ffn_act.buffer.ptr],
                &s_rows, self.stream.raw,
            )?;
        }
        launch_proj_split(
            self,
            gpus,
            &format!("{p}.mlp.down_proj"),
            &self.programs.proj_dense_down,
            rows,
            phase,
            self.shared.ffn_act.buffer,
            self.shared.delta.buffer,
            self.shared.delta_f32.buffer,
        )
    }

    fn moe_router_shared(
        &self,
        p: &str,
        gpus: usize,
        wave_slot: usize,
        rows: usize,
        routed_scaling_factor: f32,
        phase: StepPhase,
    ) -> Result<()> {
        self.moe_router(p, wave_slot, rows, routed_scaling_factor, phase)?;
        // The router ends with the latent down projection, which reads the rows of the shared expert.
        self.shared_ffn(p, gpus, wave_slot, rows, phase, true)
    }

    fn moe_router(
        &self,
        p: &str,
        wave_slot: usize,
        rows: usize,
        routed_scaling_factor: f32,
        phase: StepPhase,
    ) -> Result<()> {
        let w = &self.waves[wave_slot];
        let s_rows = [Scalar::I32(rows as i32)];
        // SAFETY: all buffers live through stream drain.
        unsafe {
            self.live.launch(
                self.programs.proj_router(phase),
                &[w.y.buffer.ptr, self.weights.weight(&format!("{p}.mlp.gate"))?.ptr, self.shared.router_logits.buffer.ptr],
                &s_rows, self.stream.raw,
            )?;
            let bias = self.weights.buf(&format!("{p}.mlp.gate.e_score_correction_bias"))?.ptr;
            let live_rows = self.live.live_rows();
            if live_rows.is_null() {
                self.device.library.copy_d2d_async(
                    self.shared.router_select.buffer,
                    self.shared.router_logits.buffer,
                    rows * EXPERTS * 4,
                    self.stream.raw,
                )?;
                self.device.library.router_select(
                    self.shared.router_select.buffer.ptr,
                    bias,
                    std::ptr::null(),
                    std::ptr::null(),
                    self.shared.route_ids.buffer.ptr,
                    self.shared.route_weights.buffer.ptr,
                    rows,
                    EXPERTS,
                    TOPK,
                    routed_scaling_factor,
                    true,
                    self.stream.raw,
                )?;
            } else {
                // Bucketed section: copy the live rows only, and the selector masks padded
                // rows (ids = UINT32_MAX, weight 0) inside this rank's own route planes.
                self.device.library.copy_rows_live_async(
                    self.shared.router_select.buffer,
                    self.shared.router_logits.buffer,
                    EXPERTS * 4,
                    rows,
                    live_rows,
                    self.stream.raw,
                )?;
                self.device.library.router_select_live(
                    self.shared.router_select.buffer.ptr,
                    bias,
                    std::ptr::null(),
                    std::ptr::null(),
                    self.shared.route_ids.buffer.ptr,
                    self.shared.route_weights.buffer.ptr,
                    rows,
                    EXPERTS,
                    TOPK,
                    routed_scaling_factor,
                    true,
                    live_rows,
                    self.stream.raw,
                )?;
            }
            self.live.launch(
                &self.programs.route_weights,
                &[self.shared.router_logits.buffer.ptr, bias, self.shared.route_ids.buffer.ptr, self.shared.route_weights.buffer.ptr],
                &s_rows, self.stream.raw,
            )?;
            launch_proj_out(
                self,
                &format!("{p}.mlp.routed_expert_down_proj"),
                &self.programs.proj_latent_down,
                rows,
                phase,
                w.y.buffer,
                self.shared.latent_in.buffer,
            )?;
            let grid = self.quantize_grid.blocks(rows, LATENT_H);
            self.live.launch(
                &self.programs.expert_input_quant,
                &[
                    self.shared.latent_in.buffer.ptr,
                    self.shared.wire_in.buffer.ptr,
                    self.shared.wire_in.buffer.ptr.wrapping_byte_add(LATENT_H),
                    self.shared.wire_in.buffer.ptr,
                ],
                &[Scalar::I32(rows as i32), Scalar::I32(grid as i32)],
                self.stream.raw,
            )?;
        }
        Ok(())
    }

    fn shared_ffn(&self, p: &str, gpus: usize, wave_slot: usize, rows: usize, phase: StepPhase, held: bool) -> Result<()> {
        let w = &self.waves[wave_slot];
        let s_rows = [Scalar::I32(rows as i32)];
        // SAFETY: all buffers live through stream drain.
        unsafe {
            self.gate_up(&format!("{p}.mlp.shared_experts"), &self.programs.proj_shared_gate_up, rows, phase, w.y.buffer, held)?;
            self.live.launch(
                &self.programs.post_silu_split_shared,
                &[self.shared.ffn_gate.buffer.ptr, self.shared.ffn_up.buffer.ptr, self.shared.ffn_act.buffer.ptr],
                &s_rows, self.stream.raw,
            )?;
            launch_proj_split(
                self,
                gpus,
                &format!("{p}.mlp.shared_experts.down_proj"),
                &self.programs.proj_shared_down,
                rows,
                phase,
                self.shared.ffn_act.buffer,
                w.shared_out.buffer,
                w.shared_f32.buffer,
            )
        }
    }

    /// Called inside the already-open router section. Cache hits submit no
    /// host expert work. Use the same retained header as the router.
    fn fused_exl3(&self, layer: usize, gpus: usize, batch: &ActiveBatch, skip: bool) -> Result<()> {
        if !batch.bucketed { return self.local_exl3(layer, gpus, batch.usage_phase, batch.rows, skip); }
        ensure!(!skip, "Hy4 live experts cannot run with --skip-routed-experts");
        let header = self.live.step_header().context("missing Hy4 expert header")?;
        let (rows, bucket, stream) = (batch.rows, batch.graph_rows, self.stream.raw);
        let mut guard = self.onboarded_experts.borrow_mut();
        let experts = guard.as_mut().context("missing Hy4 live expert lane")?;
        let inputs = [self.shared.wire_in.buffer, self.shared.route_ids.buffer, self.shared.route_weights.buffer];
        // SAFETY: the entire rung selected canonical m80 on every rank.
        // The rank graph bank drains before scratch, modules and event drop.
        unsafe {
            experts.enqueue_hy4_header(layer, rows, bucket, header, inputs, stream)?;
            if gpus == 1 {
                self.narrow.as_ref().context("missing Hy4 live expert narrow")?.launch_live(
                    experts.output(), self.shared.routed_latent.buffer.ptr, bucket, LATENT_H,
                    header.live_rows_ptr(), stream)?;
            }
        }
        Ok(())
    }

    fn local_exl3_masked(
        &self,
        layer: usize,
        phase: UsagePhase,
        rows: usize,
        rtx_ids: CuteafdDeviceBuffer,
        hot_latent: CuteafdDeviceBuffer,
        skip_routed_experts: bool,
    ) -> Result<()> {
        // SAFETY: all buffers live through stream drain on this rank's compute stream.
        unsafe {
            if !skip_routed_experts {
                let mut guard = self.onboarded_experts.borrow_mut();
                let experts = guard.as_mut().context("missing Hy4 partial expert lane")?;
                experts.enqueue_phase(
                    phase,
                    layer,
                    rows,
                    ExpertInput::Fp8K32(self.shared.wire_in.buffer.ptr),
                    Routes {
                        ids: rtx_ids.ptr,
                        weights: self.shared.route_weights.buffer.ptr,
                    },
                    self.stream.raw,
                    &mut || (),
                )?;
                let exp_out = CuteafdDeviceBuffer {
                    ptr: experts.output(),
                    bytes: rows * LATENT_H * 4,
                    device_id: self.device.id,
                    flags: 0,
                };
                self.device.library.cuda_f32_to_bf16_async(
                    exp_out,
                    hot_latent,
                    rows * LATENT_H,
                    self.stream.raw,
                )?;
            } else {
                self.device.library.cuda_zero_bytes_async(hot_latent, rows * LATENT_H * 2, self.stream.raw)?;
            }
        }
        Ok(())
    }

    fn local_exl3(&self, layer: usize, gpus: usize, phase: UsagePhase, rows: usize, skip_routed_experts: bool) -> Result<()> {
        // SAFETY: all buffers live through stream drain.
        unsafe {
            if !skip_routed_experts {
                let mut guard = self.onboarded_experts.borrow_mut();
                if let Some(experts) = guard.as_mut() {
                    experts.enqueue_phase(
                        phase,
                        layer,
                        rows,
                        ExpertInput::Fp8K32(self.shared.wire_in.buffer.ptr),
                        Routes {
                            ids: self.shared.route_ids.buffer.ptr,
                            weights: self.shared.route_weights.buffer.ptr,
                        },
                        self.stream.raw,
                        &mut || (),
                    )?;
                    if gpus == 1 {
                        let exp_out = CuteafdDeviceBuffer {
                            ptr: experts.output(),
                            bytes: rows * LATENT_H * 4,
                            device_id: self.device.id,
                            flags: 0,
                        };
                        self.device.library.cuda_f32_to_bf16_async(
                            exp_out,
                            self.shared.routed_latent.buffer,
                            rows * LATENT_H,
                            self.stream.raw,
                        )?;
                    }
                } else {
                    anyhow::bail!(
                        "layer {layer}: no onboarded hy4f:exl3-k45-mul1 expert package loaded (pass --expert-package or --skip-routed-experts for non-expert diagnostics)"
                    );
                }
            } else {
                self.device.library.cuda_zero_bytes_async(self.shared.routed_latent.buffer, rows * LATENT_H * 2, self.stream.raw)?;
                if gpus == 2 {
                    self.device.library.cuda_zero_bytes_async(self.shared.delta_f32.buffer, rows * LATENT_H * 4, self.stream.raw)?;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn reduce_f32_to_bf16_local(
        &self,
        rank: usize,
        rows: usize,
        width: usize,
        egress_stem: Option<&str>,
        local_f32: CuteafdDeviceBuffer,
        peer_f32_ptr: *mut std::ffi::c_void,
        out_bf16: CuteafdDeviceBuffer,
    ) -> Result<()> {
        let elems = rows * width;
        let bytes = elems * 4;
        ensure!(local_f32.bytes >= bytes && !peer_f32_ptr.is_null(), "Hy4 TP2 local reduce operand invalid");
        let local = CuteafdDeviceBuffer { bytes, ..local_f32 };
        let peer = CuteafdDeviceBuffer {
            ptr: peer_f32_ptr,
            bytes,
            device_id: self.device.id,
            flags: 0,
        };
        let (a, b) = if rank == 0 { (local, peer) } else { (peer, local) };
        if let Some(header) = self.live.step_header() {
            let narrow = self.narrow.as_ref().context("bucketed Hy4-flash capture requires the live F32 narrow")?;
            // Bucketed section: the live residual add and egress (or RNE narrow) of `rows` = bucket.
            // SAFETY: PeerExchange::wait ordered peer_f32_ptr before this kernel; all operands are
            // disjoint; the wave arena keeps the step header alive through every replay.
            unsafe {
                self.f32_add.launch_live(a, b, self.shared.delta_sum_f32.buffer, rows, width, header.live_rows_ptr(),
                    self.stream.raw)?;
            }
            return match egress_stem.and_then(|s| self.weights.native.get(s)) {
                Some(linear) => linear.egress_live(rows, self.shared.delta_sum_f32.buffer, out_bf16, Some(header),
                    narrow, self.stream.raw),
                // SAFETY: f32_add precedes narrowing into the disjoint BF16 consumer buffer.
                None => unsafe {
                    narrow.launch_live(self.shared.delta_sum_f32.buffer.ptr, out_bf16.ptr, rows, width,
                        header.live_rows_ptr(), self.stream.raw)
                },
            };
        }
        // SAFETY: PeerExchange::wait ordered peer_f32_ptr before this kernel; all operands are disjoint.
        unsafe {
            self.f32_add.launch(a, b, self.shared.delta_sum_f32.buffer, elems, self.stream.raw)?;
        }
        if let Some(linear) = egress_stem.and_then(|s| self.weights.native.get(s)) {
            linear.egress(rows, self.shared.delta_sum_f32.buffer, out_bf16, self.stream.raw)
        } else {
            // SAFETY: f32_add precedes narrowing into the disjoint BF16 consumer buffer.
            unsafe {
                self.device.library.cuda_f32_to_bf16_async(
                    self.shared.delta_sum_f32.buffer,
                    out_bf16,
                    elems,
                    self.stream.raw,
                )
            }
        }
    }

    /// Narrow just the wire partial, before native svh egress. The destination
    /// is the existing final BF16 output view, reused after the exchange.
    fn narrow_peer_partial(&self, rows: usize, width: usize, src: CuteafdDeviceBuffer,
        dst: CuteafdDeviceBuffer) -> Result<()> {
        // SAFETY: both buffers belong to this rank; the projection producer precedes
        // this conversion, and the peer push precedes overwriting dst on this stream.
        unsafe { self.device.library.cuda_f32_to_bf16_async(src, dst, rows * width, self.stream.raw) }
    }

    fn reduce_peer_bf16(&self, rank: usize, rows: usize, width: usize, stem: Option<&str>,
        local_and_output: CuteafdDeviceBuffer, peer: *mut std::ffi::c_void) -> Result<()> {
        let elems = rows * width;
        let peer = CuteafdDeviceBuffer { ptr: peer, bytes: elems * 2, device_id: self.device.id, flags: 0 };
        let (a, b) = if rank == 0 { (local_and_output, peer) } else { (peer, local_and_output) };
        // SAFETY: the peer wait orders both partials; the F32 sum is disjoint from them.
        unsafe { self.bf16_f32_add.launch(a, b, self.shared.delta_sum_f32.buffer, elems, self.stream.raw)?; }
        if let Some(linear) = stem.and_then(|s| self.weights.native.get(s)) {
            linear.egress(rows, self.shared.delta_sum_f32.buffer, local_and_output, self.stream.raw)
        } else {
            self.narrow_peer_partial(rows, width, self.shared.delta_sum_f32.buffer, local_and_output)
        }
    }

    /// Materialize the deferred previous layer's post-FFN normalized delta into
    /// `self.shared.delta_norm` without running `ihc_post`, so a non-Engram next layer can fuse
    /// `ihc_post` + `ihc_pre` into a single `ihc_post_pre` launch.
    #[allow(clippy::too_many_arguments)]
    fn prepare_deferred_ffn_delta_norm(
        &self,
        rank: usize,
        gpus: usize,
        prev: DeferredFfn,
        wave_slot: usize,
        rows: usize,
        phase: StepPhase,
        skip_routed: bool,
        ffn_recv_ptr: *mut std::ffi::c_void,
        routed_recv_offset: usize,
    ) -> Result<()> {
        let prev_p = format!("model.layers.{}", prev.layer);
        if gpus == 2 {
            if prev.bf16_wire {
                if prev.is_dense {
                    self.reduce_peer_bf16(
                        rank,
                        rows,
                        H,
                        Some(&format!("{prev_p}.mlp.down_proj")),
                        self.shared.delta.buffer,
                        ffn_recv_ptr,
                    )?;
                } else {
                    if prev.reduce_routed_tp2 {
                        self.reduce_peer_bf16(
                            rank,
                            rows,
                            LATENT_H,
                            None,
                            self.shared.routed_latent.buffer,
                            ffn_recv_ptr.wrapping_byte_add(routed_recv_offset),
                        )?;
                    }
                    self.reduce_peer_bf16(
                        rank,
                        rows,
                        H,
                        Some(&format!("{prev_p}.mlp.shared_experts.down_proj")),
                        self.waves[wave_slot].shared_out.buffer,
                        ffn_recv_ptr,
                    )?;
                }
            } else if prev.is_dense {
                self.reduce_f32_to_bf16_local(
                    rank,
                    rows,
                    H,
                    Some(&format!("{prev_p}.mlp.down_proj")),
                    self.shared.delta_f32.buffer,
                    ffn_recv_ptr,
                    self.shared.delta.buffer,
                )?;
            } else {
                if prev.reduce_routed_tp2 {
                    let routed_in = routed_f32_input(self, rows, skip_routed)?;
                    self.reduce_f32_to_bf16_local(
                        rank,
                        rows,
                        LATENT_H,
                        None,
                        routed_in,
                        ffn_recv_ptr.wrapping_byte_add(routed_recv_offset),
                        self.shared.routed_latent.buffer,
                    )?;
                }
                self.reduce_f32_to_bf16_local(
                    rank,
                    rows,
                    H,
                    Some(&format!("{prev_p}.mlp.shared_experts.down_proj")),
                    self.waves[wave_slot].shared_f32.buffer,
                    ffn_recv_ptr,
                    self.waves[wave_slot].shared_out.buffer,
                )?;
            }
        }
        let w = &self.waves[wave_slot];
        if !prev.is_dense {
            launch_proj_out(
                self,
                &format!("{prev_p}.mlp.routed_expert_up_proj"),
                &self.programs.proj_latent_up,
                rows,
                phase,
                self.shared.routed_latent.buffer,
                self.shared.routed_out.buffer,
            )?;
            let live_rows = self.live.live_rows();
            // SAFETY: routed_out and shared_out finished in stream order into disjoint delta; a
            // bucketed section's header outlives every replay.
            unsafe {
                if live_rows.is_null() {
                    self.bf16_add.launch(
                        self.shared.routed_out.buffer,
                        w.shared_out.buffer,
                        self.shared.delta.buffer,
                        rows * H,
                        self.stream.raw,
                    )?;
                } else {
                    self.bf16_add.launch_live(
                        self.shared.routed_out.buffer,
                        w.shared_out.buffer,
                        self.shared.delta.buffer,
                        rows,
                        H,
                        live_rows,
                        self.stream.raw,
                    )?;
                }
            }
        }
        let ffn_norm_name = if prev.is_dense {
            format!("{prev_p}.mlp.post_fc2_norm.weight")
        } else {
            format!("{prev_p}.mlp.combine_output_norm.weight")
        };
        // SAFETY: arena weights and scratch live through stream drain.
        unsafe {
            let nw = self.weights.buf(&ffn_norm_name)?.ptr;
            self.live.launch(
                &self.programs.rms_norm_3072,
                &[self.shared.delta.buffer.ptr, nw, nw, nw, nw, nw, self.shared.delta_norm.buffer.ptr],
                &[Scalar::I32(rows as i32)], self.stream.raw,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_deferred_ffn_local(
        &self,
        rank: usize,
        gpus: usize,
        prev: DeferredFfn,
        wave_slot: usize,
        rows: usize,
        phase: StepPhase,
        use_a: bool,
        skip_routed: bool,
        ffn_recv_ptr: *mut std::ffi::c_void,
        routed_recv_offset: usize,
    ) -> Result<()> {
        self.prepare_deferred_ffn_delta_norm(
            rank,
            gpus,
            prev,
            wave_slot,
            rows,
            phase,
            skip_routed,
            ffn_recv_ptr,
            routed_recv_offset,
        )?;
        let w = &self.waves[wave_slot];
        let (r_in, r_out) = if use_a {
            (w.r_a.buffer, w.r_b.buffer)
        } else {
            (w.r_b.buffer, w.r_a.buffer)
        };
        // SAFETY: arena weights and scratch live through stream drain.
        unsafe {
            self.live.launch(
                &self.programs.ihc_post,
                &[self.shared.delta_norm.buffer.ptr, r_in.ptr, w.post_ffn.buffer.ptr, r_out.ptr],
                &[Scalar::I32(rows as i32)], self.stream.raw,
            )
        }
    }

    /// Finish any deferred previous-layer FFN post, apply Engram when present, and run `attn_pre`.
    /// On non-Engram layers, fuses previous-FFN `ihc_post` with this layer's attention `ihc_pre`
    /// into a single `ihc_post_pre` launch.
    #[allow(clippy::too_many_arguments)]
    fn finish_prev_and_attn_pre(
        &self,
        rank: usize,
        gpus: usize,
        prev_ffn: Option<DeferredFfn>,
        prev_use_a: bool,
        skip_routed: bool,
        ffn_recv: *mut std::ffi::c_void,
        routed_recv_offset: usize,
        engram_slot: Option<usize>,
        p: &str,
        layer: usize,
        is_sparse: bool,
        local_heads: usize,
        wave_slot: usize,
        rows: usize,
        phase: StepPhase,
        use_a: bool,
        kv_cache_buf: CuteafdDeviceBuffer,
    ) -> Result<()> {
        if let Some(prev) = prev_ffn {
            if let Some(slot) = engram_slot {
                self.finish_deferred_ffn_local(
                    rank, gpus, prev, wave_slot, rows, phase, prev_use_a, skip_routed, ffn_recv, routed_recv_offset,
                )?;
                self.engram_compute(p, slot, wave_slot, rows, use_a)?;
                self.attn_pre(p, layer, is_sparse, local_heads, wave_slot, rows, phase, use_a, None, kv_cache_buf)
            } else {
                self.prepare_deferred_ffn_delta_norm(
                    rank, gpus, prev, wave_slot, rows, phase, skip_routed, ffn_recv, routed_recv_offset,
                )?;
                self.attn_pre(
                    p, layer, is_sparse, local_heads, wave_slot, rows, phase, use_a, Some(prev_use_a), kv_cache_buf,
                )
            }
        } else {
            if let Some(slot) = engram_slot {
                self.engram_compute(p, slot, wave_slot, rows, use_a)?;
            }
            self.attn_pre(p, layer, is_sparse, local_heads, wave_slot, rows, phase, use_a, None, kv_cache_buf)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_expert_usage_local(
        &self,
        usage: Option<&ExpertUsage<'a>>,
        count_expert_usage: bool,
        skip_routed: bool,
        is_dense: bool,
        layer: usize,
        phase: UsagePhase,
        rows: usize,
    ) -> Result<()> {
        if !count_expert_usage || skip_routed || is_dense {
            return Ok(());
        }
        let usage = usage.context("Hy4 expert usage owner missing")?;
        let tally = usage.routes(self.device.id, layer, phase)?;
        // A bucketed section counts its live rows only.
        let live_rows = self.live.live_rows();
        let real_rows = (!live_rows.is_null()).then(|| live_rows.cast::<i32>());
        // SAFETY: canonical router wrote route_ids on this stream; engine drains before dropping counters.
        unsafe { tally.record(self.shared.route_ids.buffer.ptr, rows, real_rows, u32::MAX, true, self.stream.raw) }
    }
}

/// Per-member gathered ContextSplit prefill plan staged in `begin_batch`.
#[derive(Clone, Copy, Debug)]
struct GatheredMemberPlan {
    shards: [usize; 2],
    commit_counts: [[usize; CONTEXT_COMMIT_PLANES]; 2],
    group_start: usize,
    complete_groups: usize,
}

/// Active batch metadata staged once per unit in `begin_batch` and consumed across layers.
#[derive(Clone, Debug)]
struct ActiveMember {
    sequence: usize,
    slot: usize,
    pos_start: usize,
    row_start: usize,
    row_len: usize,
    next_engram_tail: [u32; 2],
    gathered: Option<GatheredMemberPlan>,
    /// A gathered BMS member's staging seals and seam page (#483).
    bms: Option<GatheredBms>,
}

#[derive(Clone, Copy, Debug)]
struct DeferredFfn {
    layer: usize,
    is_dense: bool,
    reduce_routed_tp2: bool,
    bf16_wire: bool,
}

/// Physical participants in the target projections. RTX routed experts
/// retain their own TP2 placement even when the target layer is whole.
pub(super) fn target_ranks(mode: LayerMode) -> std::ops::Range<usize> {
    match mode {
        LayerMode::Whole { gpu, .. } => usize::from(gpu)..usize::from(gpu) + 1,
        LayerMode::HeadSplit | LayerMode::ContextSplit => 0..2,
    }
}

struct ActiveBatch {
    residual_rank: usize,
    wave_slot: usize,
    rows: usize,
    /// The rows every target section keys at and launches with: the bucket rung
    /// (`live::graph_rows`) in a bucketed step, else `rows`.
    graph_rows: usize,
    /// A bucketed step (`--decode-graph-buckets on`): target sections launch their live
    /// twins at `graph_rows` with the wave's uploaded step header.
    bucketed: bool,
    max_seq_end: usize,
    pt_stride: usize,
    ctx_pt_stride: usize,
    ctx_slot_counter: usize,
    context_gathered: bool,
    swa_pt_stride: usize,
    graphed: bool,
    can_defer_ffn: bool,
    ffn_fused_layer: Option<usize>,
    router_fused_layer: Option<usize>,
    post_attn_deferred: bool,
    reduce_attn_pending: bool,
    prev_ffn_deferred: Option<DeferredFfn>,
    final_layer: usize,
    rank0_only_tail: bool,
    decode_attention: bool,
    usage_phase: UsagePhase,
    dump_rows: usize,
    use_a: bool,
    members: Vec<ActiveMember>,
    engram_wave: Hy4EngramWave,
    /// A BMS prefill unit's page seals around each DSA layer's attention (RFC #402 C4).
    seals: PrefillSealer,
    /// True during capture-only startup prewarm (`GRAPH_PREWARM=on`): skip host joins,
    /// Engram H2D/P2P, eager indexer runs, peer exchanges, and head projections.
    prewarm: bool,
}

impl ActiveBatch {
    /// The step header `r`'s target sections run under: its wave's header plane in a
    /// bucketed step, `None` (exact launches) otherwise.
    fn header(&self, r: &RankRuntime<'_>) -> Option<DecodeStepHeaderDeviceRef> {
        self.bucketed.then(|| r.waves[self.wave_slot].step_header_ref)
    }
}

/// Fixed graphed SWA `batch` scalar for `rows` active rows under `max_sequences`.
///
/// Padding `swa_cu_seqlens` (trailing `rows`) and `swa_seqlens` (trailing `0`) from
/// `members_len` up to `rows.min(max_sequences)` keeps every SWA decode/verify launch
/// bitwise-identical while removing live sequence count `members_len` from the graph key.
pub fn graphed_swa_batch(rows: usize, max_sequences: usize) -> usize {
    rows.min(max_sequences)
}

/// Pad `swa_cu_bytes` (`[members_len + 1]` i32s) and `swa_seqlens_bytes` (`[members_len]` i32s)
/// with empty trailing requests (`cu = rows`, `seqlen = 0`) up to
/// `graphed_swa_batch(graph_rows, max_sequences)`. `rows` are the live rows; `graph_rows` the
/// rows the SWA decode launches with (`rows`, or the bucket rung in a bucketed step, whose
/// masked rows `rows..graph_rows` exit before resolving a member).
pub fn pad_swa_metadata(
    swa_cu_bytes: &mut Vec<u8>,
    swa_seqlens_bytes: &mut Vec<u8>,
    members_len: usize,
    rows: usize,
    graph_rows: usize,
    max_sequences: usize,
) -> usize {
    debug_assert!(rows <= graph_rows);
    let batch = graphed_swa_batch(graph_rows, max_sequences);
    debug_assert!(members_len <= batch);
    for _ in members_len..batch {
        swa_cu_bytes.extend_from_slice(&(rows as i32).to_le_bytes());
        swa_seqlens_bytes.extend_from_slice(&0i32.to_le_bytes());
    }
    batch
}

/// Coordinator Hy4-flash execution engine (1x RTX TP1 or 2x RTX TP2, 0-Spark or Spark-backed).
pub struct Hy4Engine<'a> {
    pub cfg: Hy4FlashConfig,
    pub max_rows: usize,
    pub decode_rows: usize,
    pub prefill_waves: usize,
    pub max_pages: usize,
    pub max_sequences: usize,
    pub max_context: usize,
    pub engram: Hy4EngramHost,
    /// Digest of the second checkpoint the Engram tables come from, if any.
    engram_source: Option<[u8; 32]>,
    pub skip_routed_experts: bool,
    pub dump_dir: Option<std::path::PathBuf>,
    max_seq_pages: usize,
    context_split: bool,
    graphs_enabled: Cell<bool>,
    /// What `configure_graphs` resolved (the flag and every rank's graph reserve).
    graph_state: DecodeGraphState,
    /// The bucketed decode width when `--decode-graph-buckets` resolved active, else `None`.
    live_width: Option<usize>,
    live_experts: super::expert_routes::LiveExperts,
    /// Whether `configure_graphs` charged the bucketed census (#648).
    buckets_charged: bool,
    graph_cycles: RefCell<Option<graph_device::EventCycles<'a>>>,
    swa_pt_host: Vec<i32>,
    metadata_uploads: Vec<Vec<MetadataUpload<'a>>>,
    /// Declared BEFORE `ranks`: `OnlineStepDriver` / `GpuRepackExecutor` drops before `Exl3Lane` and CUDA streams!
    partial_cache: Option<PartialExpertCache<'a>>,
    ranks: Vec<RankRuntime<'a>>,
    modes: Vec<LayerMode>,
    whole_pair: bool,
    head_rank: usize,
    /// Only valid between partial golden calls, until the next reuse of wave slots.
    partial_residual: Option<CuteafdDeviceBuffer>,
    // ContextExchange borrows PeerExchange's abort words, so it must drop before peer_exchange.
    context_exchange: Option<ContextExchange<'a>>,
    peer_exchange: Option<PeerExchange<'a>>,
    ffn_routed_recv_offset: usize,
    head_handoff: Option<Handoff<'a>>,
    spark: Option<SparkLink<'a>>,
    onboarded_layers: BTreeSet<usize>,
    next_identity: u64,
    placement_version: u64,
    engram_index_of: BTreeMap<usize, usize>,
    golden_placement: Hy4Placement,
    expert_usage: Option<ExpertUsage<'a>>,
    count_expert_usage: bool,
    terminal: bool,
    // Provisional key rows; the committed incomplete group remains untouched
    // until target acceptance tells us which prefix of each member survived.
    verify_keys: Option<Vec<Allocation<'a>>>,
    verifying: bool,
    draft: Option<super::draft::Drafter<'a>>,
    /// A BMS launch's ranks (`MLA_KV_CACHE=i4m`, `i4m:i8`); `None` otherwise.
    bms: Option<Rc<BmsRanks<'a>>>,
}

/// Only the golden runner can exercise whole-layer splits.
#[derive(Clone, Copy)]
pub(super) enum EnginePlacement {
    Serving(AttentionPlacement),
    Golden(AttentionPlacement),
}

impl EnginePlacement {
    fn attention(self) -> AttentionPlacement {
        match self {
            Self::Serving(p) | Self::Golden(p) => p,
        }
    }

    pub(super) fn context_split(self, gpus: usize, formats: KvFormats) -> Result<bool> {
        formats.validate()?;
        let attention = self.attention();
        formats.check_attention_placement(gpus, attention)?;
        match (gpus, attention) {
            (1 | 2, AttentionPlacement::Heads) => Ok(false),
            (2, AttentionPlacement::Context) => Ok(true),
            (2, AttentionPlacement::Layers) if matches!(self, Self::Golden(_)) => Ok(false),
            _ => anyhow::bail!("Hy4Engine does not support attention placement {attention:?} on {gpus} GPU(s)"),
        }
    }
}

impl<'a> Hy4Engine<'a> {
    /// Single-sequence constructor used by `hy4f-golden`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_golden(
        devices: &[Device<'a>],
        programs: &'a Programs<'a>,
        checkpoint: &Checkpoint,
        cfg: Hy4FlashConfig,
        formats: KvFormats,
        attention: AttentionPlacement,
        max_rows: usize,
        decode_rows: usize,
        prefill_waves: usize,
        max_pages: usize,
        skip_routed_experts: bool,
        onboarded_experts: Vec<Option<Exl3Tp2<'a>>>,
        target_prefill: Option<&cuteafd_loader_hy4::families::hy4_common::prefill::TargetPrefill>,
        fitq2: Option<&DensePrograms>,
    ) -> Result<Self> {
        let context_split = devices.len() == 2 && attention == AttentionPlacement::Context;
        let max_context = crate::families::hy4_common::served_context_tokens(
            max_pages, if context_split { devices.len() } else { 1 });
        Self::new_serving_with_engram(
            devices,
            programs,
            None,
            checkpoint,
            cfg,
            formats,
            EnginePlacement::Golden(attention),
            max_rows,
            decode_rows,
            prefill_waves,
            max_pages,
            1,
            max_context,
            max_context,
            0,
            skip_routed_experts,
            onboarded_experts,
            0,
            Default::default(),
            None,
            false,
            target_prefill,
            fitq2,
            None,
        )
    }

    /// Multi-sequence golden constructor with exact prefix mark slots, COW page pool,
    /// and packed per-wave scratch arenas matching `Hy4Inputs` admission (local Engram, warm off).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_multi_golden(
        devices: &[Device<'a>],
        programs: &'a Programs<'a>,
        preloaded_programs: Option<Vec<Hy4Programs<'a>>>,
        checkpoint: &Checkpoint,
        cfg: Hy4FlashConfig,
        formats: KvFormats,
        attention: AttentionPlacement,
        unit_rows: usize,
        decode_rows: usize,
        prefill_waves: usize,
        max_pages: usize,
        max_sequences: usize,
        max_context: usize,
        admitted_context: usize,
        mark_slots: usize,
        skip_routed_experts: bool,
        onboarded_experts: Vec<Option<Exl3Tp2<'a>>>,
        draft_peer_rows: usize,
        media: crate::shared::vision::push::Contribution,
        fitq2: Option<&DensePrograms>,
    ) -> Result<Self> {
        Self::new_serving_with_engram(
            devices,
            programs,
            preloaded_programs,
            checkpoint,
            cfg,
            formats,
            EnginePlacement::Golden(attention),
            unit_rows,
            decode_rows,
            prefill_waves,
            max_pages,
            max_sequences,
            max_context,
            admitted_context,
            mark_slots,
            skip_routed_experts,
            onboarded_experts,
            draft_peer_rows,
            media,
            None,
            false,
            None,
            fitq2,
            None,
        )
    }

    /// Serving & multi-sequence constructor supporting optional Spark RemoteArena Engram serving
    /// (`engram_session`) or local `ENGRAM_WARM=on` background page-cache warming (`engram_warm`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_serving_with_engram(
        devices: &[Device<'a>],
        programs: &'a Programs<'a>,
        preloaded_programs: Option<Vec<Hy4Programs<'a>>>,
        checkpoint: &Checkpoint,
        cfg: Hy4FlashConfig,
        formats: KvFormats,
        placement: EnginePlacement,
        unit_rows: usize,
        decode_rows: usize,
        prefill_waves: usize,
        max_pages: usize,
        max_sequences: usize,
        max_context: usize,
        admitted_context: usize,
        mark_slots: usize,
        skip_routed_experts: bool,
        onboarded_experts: Vec<Option<Exl3Tp2<'a>>>,
        draft_peer_rows: usize,
        media: crate::shared::vision::push::Contribution,
        engram_session: Option<crate::shared::remote_arena_session::SparkEngramServingSession>,
        engram_warm: bool,
        target_prefill: Option<&cuteafd_loader_hy4::families::hy4_common::prefill::TargetPrefill>,
        fitq2: Option<&DensePrograms>,
        pushed: Option<Vec<crate::shared::memory::weight_arena::DeviceWeightArena<'a>>>,
    ) -> Result<Self> {
        Self::new_serving_with_engram_and_dmabuf(
            devices,
            programs,
            preloaded_programs,
            checkpoint,
            cfg,
            formats,
            placement,
            unit_rows,
            decode_rows,
            prefill_waves,
            max_pages,
            max_sequences,
            max_context,
            admitted_context,
            mark_slots,
            skip_routed_experts,
            onboarded_experts,
            draft_peer_rows,
            media,
            engram_session,
            engram_warm,
            target_prefill,
            fitq2,
            pushed,
            false,
        )
    }

    /// Serving & multi-sequence constructor with optional dma-buf exportable DSA KV/index pools
    /// (`dmabuf_kv == true` strictly under `KV_TIER=spark|spark-ddr5`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_serving_with_engram_and_dmabuf(
        devices: &[Device<'a>],
        programs: &'a Programs<'a>,
        mut preloaded_programs: Option<Vec<Hy4Programs<'a>>>,
        checkpoint: &Checkpoint,
        cfg: Hy4FlashConfig,
        formats: KvFormats,
        placement: EnginePlacement,
        unit_rows: usize,
        decode_rows: usize,
        prefill_waves: usize,
        max_pages: usize,
        max_sequences: usize,
        max_context: usize,
        admitted_context: usize,
        mark_slots: usize,
        skip_routed_experts: bool,
        mut onboarded_experts: Vec<Option<Exl3Tp2<'a>>>,
        draft_peer_rows: usize,
        media: crate::shared::vision::push::Contribution,
        engram_session: Option<crate::shared::remote_arena_session::SparkEngramServingSession>,
        engram_warm: bool,
        target_prefill: Option<&cuteafd_loader_hy4::families::hy4_common::prefill::TargetPrefill>,
        fitq2: Option<&DensePrograms>,
        pushed: Option<Vec<crate::shared::memory::weight_arena::DeviceWeightArena<'a>>>,
        dmabuf_kv: bool,
    ) -> Result<Self> {
        ensure!((1..=WIDE_DECODE_ROWS as usize).contains(&decode_rows),
            "Hy4-flash split-K decode exports cover at most {WIDE_DECODE_ROWS} rows; got {decode_rows}");
        let max_rows = unit_rows.max(decode_rows);
        let gpus = devices.len();
        ensure!(matches!(gpus, 1 | 2), "Hy4Engine supports 1 or 2 GPUs, got {gpus}");
        let context_split = placement.context_split(gpus, formats)?;
        if gpus == 2 && placement.attention() == AttentionPlacement::Heads && formats.has_int() {
            let area = match placement { EnginePlacement::Golden(_) => "golden", EnginePlacement::Serving(_) => "serve" };
            cuteafd_core::unqualified_work::warn_unqualified_work(area, "hy4_flash", "tp2_heads_integer_kv",
                &format!("Replicated MLA={} SWA={} KV awaits two-RTX qualification (#1595)", formats.dsa, formats.swa));
        }
        let parts = placement::target_parts(gpus, placement.attention());
        let modes = placement::layer_modes(&cfg, gpus, placement.attention());
        let whole_pair = parts == 1 && gpus == 2;
        let head_rank = target_ranks(*modes.last().context("Hy4 target has no layers")?).start;
        ensure!(onboarded_experts.len() == gpus, "onboarded_experts rank count mismatch");
        ensure!(
            max_sequences > 0 && max_pages > 0 && unit_rows > 0 && (1..=4).contains(&prefill_waves),
            "invalid Hy4Engine extents"
        );
        if let Some(pre) = &preloaded_programs {
            ensure!(pre.len() == gpus, "preloaded Hy4Programs rank count mismatch");
        }
        if gpus == 2 {
            let probed = crate::shared::peer_split::probed_device(
                devices[0].library,
                devices[0].id,
                Some(devices[1].id),
            )?;
            ensure!(
                probed == Some(devices[1].id),
                "Hy4Engine TP2 requires bidirectional GPU-to-GPU peer access between devices {} and {}",
                devices[0].id,
                devices[1].id
            );
        }

        let prefill_waves = prefill_waves.max(1);
        // Prefill scoring can project a full head tile, independently of the
        // configured decode-row budget.
        let head_rows = max_rows.min(DECODE_ROWS as usize);
        let weights_all =
            Hy4RankWeights::load_all(devices, programs, checkpoint, &cfg, placement.attention(),
                max_rows, decode_rows, head_rows, fitq2, media, pushed)?;
        // SAFETY: checkpoint shard files remain immutable for the duration of the engine.
        let engram = unsafe {
            Hy4EngramHost::open_with_options(
                devices[0].library,
                checkpoint,
                &cfg,
                unit_rows,
                prefill_waves,
                decode_rows,
                engram_session,
                engram_warm,
            )?
        };
        let max_seq_pages = admitted_context.div_ceil(PAGE_ROWS).max(16);

        let metadata_uploads = if context_split {
            (0..gpus)
                .map(|rank| {
                    (0..prefill_waves)
                        .map(|slot| {
                            let wave = WaveScratchLayout::new_with_context(
                                &cfg, rank, slot, parts, max_rows, max_seq_pages, max_sequences, true,
                            )?;
                            MetadataUpload::new(&[devices[rank]], wave_metadata_layout_for_rank(rank, slot, &wave.arena)?)
                        })
                        .collect::<Result<Vec<_>>>()
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            vec![(0..prefill_waves)
                .map(|slot| {
                    let wave = WaveScratchLayout::new_with_context(
                        &cfg, 0, slot, parts, max_rows, max_seq_pages, max_sequences, false,
                    )?;
                    MetadataUpload::new(devices, wave_metadata_layout_for_rank(0, slot, &wave.arena)?)
                })
                .collect::<Result<Vec<_>>>()?]
        };
        let mut ranks = Vec::with_capacity(gpus);
        for (rank, weights) in weights_all.into_iter().enumerate() {
            ensure!(weights.layout.arena.view("model.norm.weight").is_some() == (rank == head_rank),
                "Hy4 terminal owner and target arena disagree on rank {rank}");
            let device = devices[rank];
            let stream = Rc::new(Stream::new(device)?);
            let progs = match preloaded_programs.as_mut() {
                Some(pre) => pre.remove(0),
                None => device.run(|| Hy4Programs::load(programs, parts, formats, context_split, decode_rows))?,
            };
            ensure!(progs.tp == parts, "Hy4 target program and projection widths differ");
            let sms = device.run(|| device.library.sm_count())?;
            let mla_splits = MlaSplitPlan::new(&progs, max_context, decode_rows, sms)?;
            if let Some(ctx) = &progs.context {
                for program in [&ctx.dsa_partial_h0, &ctx.dsa_partial_h16, &ctx.lse_combine2,
                    &ctx.indexer_scored_topk, &ctx.indexer_merge_expand_owned] {
                    ensure!(decode_rows <= program.spec().capacity_rows as usize,
                        "{} cannot cover admitted {decode_rows}-row context exchange", program.spec().name);
                }
            }
            // Split-capable launches never exceed the admitted decode/verify rows.
            let attn_scratch = mla_split_scratch_bytes(decode_rows, parts)
                .max(if context_split { hy4_dsa_partial_scratch_bytes(decode_rows) } else { 0 });
            let cache = Rc::new(Hy4CacheRank::new_with_dmabuf(
                vec![stream.clone()],
                &cfg,
                &weights.layout.layers,
                formats,
                max_pages,
                max_sequences,
                max_rows,
                mark_slots,
                decode_rows,
                dmabuf_kv,
            )?);
            let chain_rows = target_prefill.map(|plan| plan.chain_rows(parts, unit_rows, decode_rows))
                .transpose()?.unwrap_or(max_rows);
            let native_layout = weights.native.scratch_layout(chain_rows)?;
            let native_head_layout = weights.native.head_scratch_spec(head_rows)?;
            let mut shared = SharedScratch::new(
                device,
                &cfg,
                rank,
                parts,
                max_rows,
                decode_rows,
                max_seq_pages,
                max_sequences,
                weights.local_vocab,
                rank == head_rank,
                attn_scratch,
                context_split,
                native_layout.as_ref(),
                native_head_layout.as_ref(),
            )?;
            if let Some(plan) = target_prefill {
                shared.native.as_mut().context("Hy4 target prefill needs compact weights")?
                    .bind_prefill(device, programs, &weights.native, plan)?;
            }
            let context_staging = if context_split {
                Some(ContextStaging::new(device, &cfg, formats.dsa, rank, max_seq_pages)?)
            } else {
                None
            };
            let mut waves = Vec::with_capacity(prefill_waves);
            for slot in 0..prefill_waves {
                waves.push(WaveScratch::new(
                    device,
                    &cfg,
                    rank,
                    slot,
                    parts,
                    max_rows,
                    max_seq_pages,
                    max_sequences,
                    context_split,
                )?);
            }
            let bf16_add = device.run(|| device.library.bf16_add())?;
            let f32_add = device.run(|| device.library.f32_add())?;
            let bf16_f32_add = device.run(|| device.library.bf16_f32_add())?;
            let quantize_grid = Fp8QuantizeGrid::new(sms, None)?;
            let onboarded = onboarded_experts[rank].take().map(|experts| Exl3Lane::new(experts, &stream));
            ranks.push(RankRuntime {
                _drain: StreamDrain::new(&stream, "Hy4-flash rank"),
                graphs: Hy4Graphs::new(),
                device,
                stream,
                programs: progs,
                live: LivePrograms::default(),
                mla_splits,
                weights,
                l2_prefetch: None,
                cache,
                shared,
                context_staging,
                waves,
                bf16_add,
                f32_add,
                bf16_f32_add,
                narrow: None,
                quantize_grid,
                onboarded_experts: RefCell::new(onboarded),
                bms: None,
            });
        }
        let bms = Self::bind_bms_ranks(&mut ranks, programs, &cfg, formats, context_split, max_sequences, decode_rows,
            max_rows, prefill_waves)?;

        let peer_rows = max_rows.max(draft_peer_rows);
        let ffn_routed_recv_offset = hy4_peer_ffn_routed_offset(&cfg, peer_rows);
        let peer_exchange = if gpus == 2 {
            let sizes = hy4_peer_slot_sizes(&cfg, peer_rows);
            let decode_lane_bytes = (decode_rows * HC * H * 2)
                .max(decode_rows * (H + LATENT_H) * 4)
                .max(draft_peer_rows.min(96) * H * 4);
            let exchange = PeerExchange::new_abortable_sized(
                devices[0].library,
                [
                    RankDevice { device: ranks[0].device.id, stream: ranks[0].stream.raw },
                    RankDevice { device: ranks[1].device.id, stream: ranks[1].stream.raw },
                ],
                &sizes,
                decode_lane_bytes,
            )?;
            exchange.trace_identity("hy4_flash.tp2");
            Some(exchange)
        } else {
            None
        };
        let context_exchange = if context_split {
            let peer = peer_exchange.as_ref().context("Hy4 ContextSplit requires TP2 PeerExchange")?;
            let abort = [
                peer.abort_word(0)?.context("Hy4 rank 0 exchange not abortable")?,
                peer.abort_word(1)?.context("Hy4 rank 1 exchange not abortable")?,
            ];
            let buffers = hy4_context_buffers(&cfg, decode_rows);
            Some(ContextExchange::new(
                devices[0].library,
                [
                    RankDevice { device: ranks[0].device.id, stream: ranks[0].stream.raw },
                    RankDevice { device: ranks[1].device.id, stream: ranks[1].stream.raw },
                ],
                &buffers,
                Some(abort),
            )?)
        } else {
            None
        };
        let head_handoff = if parts == 2 {
            Some(Handoff::new(ranks[0].stream.clone(), ranks[1].stream.clone())?)
        } else {
            None
        };

        let engram_index_of: BTreeMap<usize, usize> = cfg
            .engram_layers
            .iter()
            .copied()
            .enumerate()
            .map(|(i, l)| (l, i))
            .collect();
        let golden_pages = if context_split { max_pages * 2 } else { max_pages };
        let golden_placement = Hy4Placement::new((0..golden_pages as u32).collect(), 0, cfg.engram_pad_id);

        let onboarded_layers: BTreeSet<usize> = cfg.routed_layers().into_iter().collect();
        let swa_pt_host = vec![0i32; max_sequences * max_seq_pages.max(16)];
        let engine = Self {
            cfg,
            max_rows,
            decode_rows,
            prefill_waves,
            max_pages,
            max_sequences,
            max_context,
            engram,
            engram_source: checkpoint.view.as_ref().and_then(|view| view.companion()).map(|source| source.digest()),
            skip_routed_experts,
            dump_dir: None,
            max_seq_pages: max_seq_pages.max(16),
            context_split,
            graphs_enabled: Cell::new(false),
            graph_state: DecodeGraphState::Off,
            live_width: None,
            live_experts: Default::default(),
            buckets_charged: false,
            graph_cycles: RefCell::new(None),
            swa_pt_host,
            metadata_uploads,
            partial_cache: None,
            ranks,
            modes,
            whole_pair,
            head_rank,
            partial_residual: None,
            context_exchange,
            peer_exchange,
            ffn_routed_recv_offset,
            head_handoff,
            spark: None,
            onboarded_layers,
            next_identity: 1,
            placement_version: 1,
            engram_index_of,
            golden_placement,
            expert_usage: None,
            count_expert_usage: false,
            terminal: false,
            verify_keys: None,
            verifying: false,
            draft: None,
            bms,
        };
        engine.assert_disjoint_wave_engram_buffers()?;
        Ok(engine)
    }

    pub fn prefill_waves(&self) -> usize {
        self.prefill_waves
    }

    /// Configure decode-exchange L2 prefetch per coordinator rank from the
    /// runtime `cudaDevAttrL2CacheSize` / `cudaDevAttrMultiProcessorCount`
    /// query on each rank's device. Defaults to `"auto"` (3/4 of device L2).
    pub fn configure_l2_prefetch(
        &mut self,
        args: &crate::shared::l2_prefetch::L2PrefetchArgs,
    ) -> Result<()> {
        let layers = self.cfg.layers;
        for r in &mut self.ranks {
            let order = r.weights.decode_read_order(layers);
            r.l2_prefetch = r.device.run(|| {
                let Some(budget) =
                    args.budget(r.device.library, crate::shared::l2_prefetch::GLM_DEFAULT)?
                else {
                    return Ok(None);
                };
                Ok(Some(crate::shared::l2_prefetch::L2Prefetch::new(
                    r.device.library,
                    budget,
                    &order,
                )?))
            })?;
        }
        Ok(())
    }

    fn prefetch_l2(&self, layer: usize) -> Result<()> {
        for r in &self.ranks {
            if let Some(l2) = &r.l2_prefetch {
                r.device
                    .run(|| l2.issue(r.device.library, layer, r.stream.raw))?;
            }
        }
        Ok(())
    }

    pub fn golden_engram_tail(&self) -> [u32; 2] {
        self.golden_placement.engram_tail
    }

    /// Assert that across every rank and every live wave slot, `engram_raw` and `engram_masked`
    /// device byte ranges (and backing `WaveScratch` arenas) are strictly disjoint.
    pub fn assert_disjoint_wave_engram_buffers(&self) -> Result<()> {
        for (rank, r) in self.ranks.iter().enumerate() {
            let mut spans: Vec<(usize, usize, String)> = Vec::new();
            let mut arena_spans: Vec<(usize, usize, usize)> = Vec::new();
            for (slot, w) in r.waves.iter().enumerate() {
                let abase = w.positions_i64.buffer.ptr as usize;
                let aend = abase.checked_add(w._arena.layout().bytes()).context("wave arena ptr overflow")?;
                arena_spans.push((abase, aend, slot));
                for (i, buf) in w.engram_raw.iter().enumerate() {
                    let start = buf.buffer.ptr as usize;
                    let end = start.checked_add(buf.buffer.bytes).context("engram_raw ptr overflow")?;
                    ensure!(start != 0 && buf.buffer.bytes > 0, "rank {rank} wave {slot} engram_raw.{i} null/empty");
                    spans.push((start, end, format!("rank{rank}.wave{slot}.engram_raw.{i}")));
                }
                for (i, buf) in w.engram_masked.iter().enumerate() {
                    let start = buf.buffer.ptr as usize;
                    let end = start.checked_add(buf.buffer.bytes).context("engram_masked ptr overflow")?;
                    ensure!(start != 0 && buf.buffer.bytes > 0, "rank {rank} wave {slot} engram_masked.{i} null/empty");
                    spans.push((start, end, format!("rank{rank}.wave{slot}.engram_masked.{i}")));
                }
            }
            arena_spans.sort_by_key(|&(s, _, _)| s);
            for pair in arena_spans.windows(2) {
                ensure!(
                    pair[0].1 <= pair[1].0,
                    "rank {rank} wave arenas overlap: wave {} [{:#x}..{:#x}) vs wave {} [{:#x}..{:#x})",
                    pair[0].2, pair[0].0, pair[0].1, pair[1].2, pair[1].0, pair[1].1
                );
            }
            spans.sort_by_key(|&(s, _, _)| s);
            for pair in spans.windows(2) {
                ensure!(
                    pair[0].1 <= pair[1].0,
                    "per-wave Engram buffers overlap: {} [{:#x}..{:#x}) vs {} [{:#x}..{:#x})",
                    pair[0].2, pair[0].0, pair[0].1, pair[1].2, pair[1].0, pair[1].1
                );
            }
        }
        Ok(())
    }

    /// Human-readable device pointer ranges for per-wave `engram_raw` and `engram_masked` buffers.
    pub fn wave_engram_buffer_summary(&self) -> Vec<String> {
        let mut out = Vec::new();
        for (rank, r) in self.ranks.iter().enumerate() {
            for (slot, w) in r.waves.iter().enumerate() {
                let raws: Vec<String> = w
                    .engram_raw
                    .iter()
                    .map(|b| format!("{:#x}+{}", b.buffer.ptr as usize, b.buffer.bytes))
                    .collect();
                let masks: Vec<String> = w
                    .engram_masked
                    .iter()
                    .map(|b| format!("{:#x}+{}", b.buffer.ptr as usize, b.buffer.bytes))
                    .collect();
                out.push(format!(
                    "rank={rank} wave={slot} engram_raw=[{}] engram_masked=[{}]",
                    raws.join(","),
                    masks.join(",")
                ));
            }
        }
        out
    }

    /// Attach a bootstrapped Spark expert link for routed layers not onboarded onto the RTX GPUs.
    pub fn allocate_verify_keys(&mut self) -> Result<()> {
        ensure!(self.verify_keys.is_none(), "Hy4 DFly2 verify keys already allocated");
        self.verify_keys = Some(self.ranks.iter().map(|rank| {
            Allocation::new(rank.device,
                cuteafd_loader_hy4::families::hy4_flash::draft::verify_key_bytes(&self.cfg, self.decode_rows, rank.cache.dsa_layers),
                Tag::workspace("hy4_flash/dfly2/verify-keys"))
        }).collect::<Result<Vec<_>>>()?);
        Ok(())
    }

    pub fn set_provisional(&mut self, enabled: bool) -> Result<()> {
        ensure!(!enabled || self.verify_keys.is_some(), "Hy4 speculative verify is not admitted");
        self.verifying = enabled;
        Ok(())
    }

    /// The scheduler selects the logical length. Publish only that prefix of
    /// the verify batch to the pending index keys and Engram history.
    pub(super) fn commit_verified(
        &self, placement: &mut Hy4Placement, start: usize, first_row: usize, rows: &[u32], keep: usize,
    ) -> Result<()> {
        ensure!(keep > 0 && keep <= rows.len()
            && placement.len == start + keep && placement.state_len == start,
            "Hy4 provisional acceptance moved outside the committed prefix");
        let slot = placement.slot;
        let keys = self.verify_keys.as_ref().context("Hy4 missing provisional DSA keys")?;
        ensure!(first_row + keep <= self.decode_rows, "Hy4 accepted verify extent differs");
        let pending_range = accepted_pending_copy(start, keep);
        for (rank, owner) in self.ranks.iter().zip(keys) {
            rank.device.run(|| {
                let mut counts = rank.cache.pending_counts.borrow_mut();
                for (layer, count) in counts[slot].iter_mut().enumerate() {
                    ensure!(*count == start % 4, "Hy4 committed DSA frontier moved during verify");
                    if let Some((src, dst, rows)) = pending_range {
                        let src_off = (layer * self.decode_rows + first_row + src) * IDX_KEY_BYTES;
                        let src = slice_buf(owner.buffer, src_off, rows * IDX_KEY_BYTES)?;
                        let dst = slice_buf(rank.cache.pending_key_slot(slot, layer)?, dst * IDX_KEY_BYTES, src.bytes)?;
                        // SAFETY: both views are on this stream's device. The
                        // committed owner and provisional source are disjoint.
                        unsafe { rank.device.library.copy_d2d_async(dst, src, src.bytes, rank.stream.raw)?; }
                    }
                    *count = (start + keep) % 4;
                }
                Ok(())
            })?;
        }
        placement.engram_tail = cuteafd_loader_hy4::families::hy4_flash::advance_tail(
            placement.engram_tail, rows, keep);
        placement.state_len = placement.len;
        Ok(())
    }

    pub(super) fn attach_drafter(&mut self, draft: super::draft::Drafter<'a>) -> Result<()> {
        ensure!(!self.whole_pair, "Hy4 Layers draft recall requires owner-aware KV access");
        self.allocate_verify_keys()?;
        self.draft = Some(draft);
        Ok(())
    }

    pub(super) fn invalidate_draft(&self, slot: usize) {
        if let Some(draft) = &self.draft { draft.invalidate(slot); }
    }

    pub(super) fn draft_valid(&self, placement: &Hy4Placement) -> bool {
        self.draft.as_ref().is_some_and(|d| d.valid(placement.slot, placement.len))
    }

    pub(super) fn draft_propose(&self, placement: &Hy4Placement, bonus: u32, depth: usize) -> Result<Vec<u32>> {
        if depth == 0 || !self.draft_valid(placement) { return Ok(Vec::new()); }
        let batch = [super::draft::Member { slot: placement.slot, pos: placement.len, bonus, depth,
            rope_delta: placement.rope.delta() }];
        Ok(self.draft_batch(&batch)?.pop().unwrap_or_default())
    }

    pub(super) fn draft_batch(&self, members: &[super::draft::Member]) -> Result<Vec<Vec<u32>>> {
        let Some(draft) = &self.draft else { return Ok(Vec::new()); };
        let r0 = &self.ranks[0];
        let embedding = r0.weights.embedding.as_ref().context("DFly2 target embedding missing")?;
        let streams: Vec<&Stream<'a>> = self.ranks.iter().map(|r| r.stream.as_ref()).collect();
        let graphs_vec: Vec<&Hy4Graphs<'a>> = self.ranks.iter().map(|r| &r.graphs).collect();
        let graphs = self.graphs_active().then_some(graphs_vec.as_slice());
        let ropes: Vec<CuteafdDeviceBuffer> = self.ranks.iter().map(|r| r.weights.inv_freq_dsa.buffer).collect();
        if graphs.is_some() {
            self.begin_graph_cycle()?;
            self.set_graph_cycle(ReadPriority::Decode);
        }
        let result = draft.propose(
            &streams,
            embedding,
            members,
            graphs,
            &ropes,
            self.peer_exchange.as_ref(),
            self.context_split,
            |rank, layer| {
                let cache = &self.ranks[rank].cache;
                cache.dsa_kv_layer(cache.layers.dsa_index(layer)?)
            },
            |hidden, rows| self.project_vocab_tile(0, hidden, rows),
        );
        if graphs.is_some() {
            if result.is_ok() { self.end_graph_cycle()?; }
            else if let Some(cycles) = self.graph_cycles.borrow_mut().as_mut() { cycles.abandon(); }
        }
        result
    }

    /// The most tokens one proposal drafts.
    pub(super) fn draft_length(&self) -> usize { self.draft.as_ref().map_or(0, |draft| draft.cfg.num_speculative_tokens) }

    pub(super) fn dump_draft(&self, dir: &std::path::Path, member: super::draft::Member, drafts: &[u32]) -> Result<()> {
        ensure!(!self.context_split, "DFly2 inputs are written for one GPU");
        let r0 = &self.ranks[0];
        self.draft.as_ref().context("no drafter")?.dump_inputs(dir, member, drafts, r0.stream.as_ref(),
            |layer| r0.cache.dsa_kv_layer(r0.cache.layers.dsa_index(layer)?))
    }

    pub(super) fn accept_draft(&self, slot: usize, row: usize, pos: usize) -> Result<()> {
        if let Some(draft) = &self.draft {
            let streams: Vec<&Stream<'a>> = self.ranks.iter().map(|r| r.stream.as_ref()).collect();
            draft.accept(slot, row, pos, &streams)?;
        }
        Ok(())
    }

    pub fn attach_spark(&mut self, link: SparkLink<'a>, onboarded_layers: impl IntoIterator<Item = usize>) {
        self.spark = Some(link);
        self.onboarded_layers = onboarded_layers.into_iter().collect();
    }

    /// Attach a `#1572` single-GPU partial/online expert cache (`EXPERT_SWAP_BOUNDARY=static|on`)
    /// after [`Self::attach_spark`]. Every partial layer must be absent from whole-pinned
    /// `onboarded_layers` and present in GPU 0's mounted `onboarded_experts` lane.
    pub(super) fn attach_partial_cache(&mut self, partial: PartialExpertCache<'a>) -> Result<()> {
        ensure!(
            self.ranks.len() == 1,
            "Hy4-flash partial expert cache requires 1 coordinator GPU"
        );
        ensure!(
            self.spark.is_some(),
            "Hy4-flash partial expert cache requires an attached SparkLink"
        );
        {
            let guard = self.ranks[0].onboarded_experts.borrow();
            let lane = guard
                .as_ref()
                .context("Hy4-flash partial expert cache requires mounted GPU 0 expert lane")?;
            let installed: BTreeSet<usize> = lane.layers().iter().copied().collect();
            for &layer in &self.onboarded_layers {
                ensure!(
                    installed.contains(&layer),
                    "pinned Hy4-flash layer {layer} missing from installed GPU 0 expert lane"
                );
            }
            for layer in partial.layer_ids() {
                ensure!(
                    !self.onboarded_layers.contains(&layer),
                    "Hy4-flash layer {layer} cannot be both whole-pinned and partial-cached"
                );
                ensure!(
                    installed.contains(&layer),
                    "partial Hy4-flash layer {layer} missing from installed GPU 0 expert lane"
                );
            }
        }
        self.partial_cache = Some(partial);
        Ok(())
    }

    pub fn has_online_expert_cache(&self) -> bool {
        self.partial_cache.as_ref().is_some_and(PartialExpertCache::has_online)
    }

    pub fn online_expert_cache_telemetry(&self) -> Option<crate::shared::experts::cache::OnlineCacheTelemetry> {
        self.partial_cache.as_ref().and_then(PartialExpertCache::telemetry)
    }

    /// Pin the active resident-expert map snapshot across one draft + verify + commit round
    /// (`#1520` Step 4 Option C3).
    pub fn begin_online_expert_round(&mut self) -> Result<()> {
        self.require_live()?;
        if let Some(partial) = self.partial_cache.as_mut() {
            partial.begin_round();
        }
        Ok(())
    }

    /// Non-blocking mid-round `#1518` pull/repack transfer pump invoked between draft and verify
    /// while keeping the pinned resident-expert map immutable.
    pub fn pump_online_expert_transfers(&mut self) -> Result<()> {
        self.require_live()?;
        if self.partial_cache.is_none() {
            return Ok(());
        }
        let lead_device = self.ranks[0].device;
        let partial = self.partial_cache.as_mut().expect("partial cache present");
        if let Err(err) = lead_device.run(|| partial.pump_transfers()) {
            self.terminate();
            return Err(err);
        }
        Ok(())
    }

    /// Release the active round-level map pin before `accept` (or on error/cancel drop).
    pub fn end_online_expert_round(&mut self) {
        if let Some(partial) = self.partial_cache.as_mut() {
            partial.end_round();
        }
    }

    /// Prefill-boundary hook (`#1746`/`#1743`/`#1649`, non-blocking): advances already-ordered
    /// `#1518` pulls and async GPU repacks, frees staging slots, and commits ready swaps when
    /// unpinned without draining decode route deltas or ordering new swaps. Fails closed if the
    /// engine is already terminal, and marks the engine terminal + drains cleanly on any error.
    pub fn land_online_expert_transfers(&mut self) -> Result<()> {
        self.require_live()?;
        if self.partial_cache.is_none() {
            return Ok(());
        }
        let lead_device = self.ranks[0].device;
        let partial = self.partial_cache.as_mut().expect("partial cache present");
        if let Err(err) = lead_device.run(|| partial.land_transfers()) {
            self.terminate();
            return Err(err);
        }
        Ok(())
    }

    /// Legal step-boundary hook (`#1520` / `#1572`, non-blocking): drains route deltas, polls
    /// finished fences, commits ready swaps, and schedules new `#1518` pulls. Fails closed if the
    /// engine is already terminal, and marks the engine terminal + drains cleanly on any error.
    pub fn tick_online_expert_cache(&mut self) -> Result<()> {
        self.require_live()?;
        if self.partial_cache.is_none() {
            return Ok(());
        }
        let lead_device = self.ranks[0].device;
        let partial = self.partial_cache.as_mut().expect("partial cache present");
        if let Err(err) = lead_device.run(|| partial.tick()) {
            self.terminate();
            return Err(err);
        }
        Ok(())
    }

    /// Orderly terminal retirement: quiesce Spark link, drain device streams and caches, clear graphs, release link.
    pub fn terminate(&mut self) {
        if self.terminal {
            return;
        }
        self.terminal = true;
        if let Some(spark) = &mut self.spark {
            let _ = spark.terminal_quiesce();
        }
        if let Some(exchange) = &self.peer_exchange {
            let _ = exchange.publish_abort();
        }
        let drained = self.drain();
        if let Some(exchange) = &self.peer_exchange {
            exchange.finish_terminal(drained.is_ok());
        }
        if drained.is_err() {
            self.ranks[0].device.library.quarantine_module_after_failed_drain();
        }
        crate::shared::decode_graph::fatal_drain(drained, "Hy4-flash terminal owners");
        if let Some(partial) = &self.partial_cache {
            let repack_drained = self.ranks[0].device.run(|| partial.drain_repack_shutdown());
            if repack_drained.is_err() {
                self.ranks[0].device.library.quarantine_module_after_failed_drain();
            }
            crate::shared::decode_graph::fatal_drain(repack_drained, "Hy4-flash online repack");
        }
        for r in &self.ranks {
            r.graphs.clear_drained();
        }
        if let Some(spark) = &mut self.spark {
            let _ = spark.terminal_drain_copies();
            let _ = spark.terminal_release();
        }
    }

    pub fn configure_graphs(
        &mut self,
        layout: Option<cuteafd_loader_hy4::serving_capacity::hy4_graphs::Hy4GraphLayout>,
        decode_graphs: bool,
        buckets: bool,
    ) -> Result<()> {
        ensure!(!self.whole_pair || !decode_graphs, "Hy4 Layers graph dispatch is not available");
        let tp2_dfly2 = self.draft.as_ref().is_some_and(|d| d.tp() == 2);
        let ranks = self.ranks.len();
        // The census admission charged (#648, `buckets_charged`): bucketed where it proved the
        // launch resolves buckets.
        self.buckets_charged = buckets;
        let policies: Vec<_> = (0..ranks)
            .map(|rank| cuteafd_loader_hy4::serving_capacity::hy4_graphs::reserve_policy_for_rows(
                layout, ranks, rank, tp2_dfly2, self.decode_rows as u32, decode_graphs, buckets,
            ))
            .collect::<std::result::Result<_, _>>()?;
        for (r, &policy) in self.ranks.iter_mut().zip(&policies) {
            r.graphs.attach(r.device.library, r.device.id, policy)?;
        }
        self.graph_state = DecodeGraphState::effective(decode_graphs, policies.iter().copied());
        let enabled = policies.iter().any(|policy| policy.bytes > 0);
        if enabled {
            let streams = self.ranks.iter().map(|r| (r.device.id, r.stream.raw)).collect::<Vec<_>>();
            *self.graph_cycles.borrow_mut() = Some(graph_device::EventCycles::new(self.library(), &streams)?);
        } else {
            *self.graph_cycles.borrow_mut() = None;
        }
        self.graphs_enabled.set(enabled);
        Ok(())
    }

    pub fn graphs_active(&self) -> bool {
        self.graphs_enabled.get() && self.ranks.iter().all(|r| r.graphs.attached())
    }

    /// Resolves `--decode-graph-buckets` after [`Self::configure_graphs`] through the shared
    /// Hy4 resolver (`hy4_common::live::resolve`). Unset/auto on the unqualified family and
    /// `off` load no twin and keep the exact-row sections. `on` fails closed on eager decode,
    /// an all-zero graph reserve, `DECODE_ROWS` past 64, a BMS (`i4m`) DSA record,
    /// `--skip-routed-experts`, any missing `*_live` program, projection twin or native live
    /// symbol on any rank, or a straddled route edge; when active it loads every rank's
    /// twins of the programs its bucketed target sections launch.
    pub fn configure_live_buckets(&mut self, mode: DecodeGraphBuckets, programs: &'a Programs<'a>) -> Result<()> {
        let mut ineligible = Vec::new();
        if self.bms.is_some() {
            ineligible.push("BMS (i4m) DSA pages have no live decode twins".to_owned());
        }
        if self.skip_routed_experts {
            ineligible.push("--skip-routed-experts decodes eagerly".to_owned());
        }
        if self.ranks.iter().any(|r| r.weights.native.int8_decode.is_some()) {
            ineligible.push(crate::families::hy4_common::native::EXACT_ROWS.to_owned());
        }
        let ranks = RefCell::new(&mut self.ranks);
        let native_edges: Cell<Vec<usize>> = Cell::new(Vec::new());
        let width = live::resolve(
            "hy4_flash",
            mode,
            cuteafd_loader_hy4::serving_capacity::hy4_graphs::BUCKETS_QUALIFIED,
            self.graph_state,
            self.decode_rows,
            |rungs| {
                let width = rungs.last().copied().unwrap_or(1);
                let mut missing = Vec::new();
                let mut edges = Vec::new();
                for r in ranks.borrow_mut().iter_mut() {
                    missing.extend(LivePrograms::missing(programs, &live_section_programs(&r.programs)));
                    let native = &mut r.weights.native;
                    match r.device.run(|| Ok(native.bind_live_target(programs, rungs))) {
                        Ok(lacking) => missing.extend(lacking),
                        Err(error) => ineligible.push(format!("rank device {}: {error:#}", r.device.id)),
                    }
                    match r.weights.native.live_thresholds(width) {
                        Ok(rank_edges) => edges.extend(rank_edges),
                        Err(error) => ineligible.push(format!("{error:#}")),
                    }
                    missing.extend(live::missing_abi(r.device.library, &r.f32_add));
                }
                missing.sort();
                missing.dedup();
                native_edges.set(edges);
                LiveDecodeRequirements::checked(ineligible, missing)
            },
            |rungs| {
                let width = rungs.last().copied().unwrap_or(1);
                let ranks = ranks.borrow();
                let program_edges = ranks.iter()
                    .flat_map(|r| LivePrograms::edges(&live_section_programs(&r.programs), width));
                program_edges.map(|rows| ProjectionThreshold { name: "hy4_flash.program_route", skinny_rows: rows })
                    .chain(native_edges.take().into_iter()
                        .map(|rows| ProjectionThreshold { name: "hy4_flash.native_projection", skinny_rows: rows }))
                    .collect()
            },
        )?;
        self.live_experts = Default::default();
        if let Some(width) = width {
            if mode == DecodeGraphBuckets::On {
                self.live_experts = super::expert_routes::LiveExperts::plan(width, |rows| {
                    for r in &self.ranks {
                        let guard = r.onboarded_experts.borrow();
                        let Some(experts) = guard.as_ref() else { return Ok(false); };
                        if !experts.hy4_header_available(rows)? { return Ok(false); }
                    }
                    Ok(!self.ranks.is_empty())
                })?;
            }
            for r in &mut self.ranks {
                let live = r.device.run(|| LivePrograms::load(programs, &live_section_programs(&r.programs)))?;
                r.live = live;
                r.narrow = Some(r.device.run(|| r.device.library.f32_bf16_narrow())?);
            }
            let expert_rungs: Vec<_> = live::ladder(width).into_iter()
                .filter(|&bucket| self.live_experts.folds(bucket)).collect();
            tracing::info!(width, rungs = ?live::ladder(width), ?expert_rungs, "Hy4-flash bucketed decode graphs active");
        }
        // Admission charged the bucketed census only for a launch whose installed twins it
        // proved; exact rows under that smaller reserve would evict, so refuse instead.
        ensure!(width.is_some() || !self.buckets_charged,
            "Hy4-flash admission charged the bucketed decode-graph census but buckets did not resolve; \
             rebuild the coordinator programs or set DECODE_GRAPH_BUCKETS=off");
        if width.is_some() && !self.buckets_charged {
            tracing::warn!("Hy4-flash decode-graph buckets resolved under the exact-row graph census (over-reserved)");
        }
        self.live_width = width;
        Ok(())
    }

    /// The bucket rung a bucketed decode/verify step of `rows` rows runs its target sections
    /// at (`live::graph_rows`); exact rows when buckets are off or graphs inactive.
    pub fn verify_bucket_rows(&self, rows: usize) -> usize {
        if self.graphs_active() { live::graph_rows(self.live_width, rows) } else { rows }
    }

    pub(super) fn retained_draft_graph_rows(&self, members: usize) -> usize {
        self.draft.as_ref().map_or(0, |draft| {
            // Lead rank owns the graphed DraftFusion and DraftCorrection sections
            // (plus DraftLayer on TP1); TP2 keeps the 5-layer draft body eager on
            // both ranks so rank 1 preserves 100% of its bounded target graph cache.
            let rows = members * draft.cfg.block_rows();
            self.ranks[0].graphs.retained_draft_rows(rows)
        })
    }

    /// Retained target sections a `rows`-row step replays: its exact-row sections and, in a
    /// bucketed engine, the sections keyed at its rung.
    pub fn retained_graph_rows(&self, rows: usize) -> Vec<(i32, usize)> {
        let rung = live::graph_rows(self.live_width, rows);
        self.ranks
            .iter()
            .map(|r| {
                let bucketed = if rung == rows { 0 } else { r.graphs.retained_rows(rung) };
                (r.device.id, r.graphs.retained_rows(rows) + bucketed)
            })
            .collect()
    }

    /// Bind a BMS launch's writer and seals on each rank (two GPUs: the ContextSplit ranks of its
    /// DSA layers, #483); `None` for every other record. The BMS programs were required at
    /// admission (`hy4_records::require_installed`), so a build without them never gets here.
    #[allow(clippy::too_many_arguments)]
    fn bind_bms_ranks(ranks: &mut [RankRuntime<'a>], programs: &'a Programs<'a>, cfg: &Hy4FlashConfig, formats: KvFormats,
        context_split: bool, sequences: usize, decode_rows: usize, rows: usize, waves: usize)
        -> Result<Option<Rc<BmsRanks<'a>>>> {
        use cuteafd_loader_hy4::families::hy4_bms::BmsOwners;
        if !formats.dsa.is_bms() { return Ok(None); }
        ensure!(ranks.len() == 1 || context_split, "Hy4-flash MLA_KV_CACHE={} on two GPUs needs ATTENTION_PLACEMENT=context",
            formats.dsa);
        let layers = cfg.sparse_layers().len();
        let prefix = if ranks.len() == 1 { "hy4f" } else { "hy4f2" };
        let dsa_index_of: BTreeMap<usize, usize> = cfg.sparse_layers().into_iter().enumerate().map(|(i, layer)| (layer, i)).collect();
        let mut bound = Vec::with_capacity(ranks.len());
        for (gpu, r) in ranks.iter_mut().enumerate() {
            let owners = BmsOwners::new("hy4_flash", gpu, layers, sequences, decode_rows, rows, waves)?;
            let context = match &r.context_staging {
                Some(staging) => Some(ContextBms { rank: gpu, staging: staging.kv.buffer }),
                None => None,
            };
            let rank = Rc::new(r.device.run(|| BmsRank::new("hy4_flash", prefix, gpu, r.stream.clone(), r.cache.clone(), layers,
                programs, formats.dsa, owners, context))?);
            r.bms = Some(RankBms { rank: rank.clone(), dsa_index_of: dsa_index_of.clone() });
            bound.push(rank);
        }
        Ok(Some(Rc::new(BmsRanks::new(bound)?)))
    }

    /// The seal launch of a BMS launch, for the scheduler's commit seals.
    pub fn bms_sealer(&self) -> Option<Rc<BmsRanks<'a>>> { self.bms.clone() }

    /// BMS: upload the unit's per-row staging slots before its writers run and, in prefill,
    /// build its page seals (RFC #402 C4). Decode and verify rows and the prefill rows
    /// `prefill_stages` keeps stage in the request slot; the pages a prefill unit seals from its
    /// own latent rows are not staged.
    fn bind_unit_bms(&self, batch: &mut ActiveBatch, placements: &[Hy4Placement], call_ends: &[usize],
        priority: ReadPriority) -> Result<()> {
        let Some(ranks) = &self.bms else { return Ok(()) };
        let prefill = priority != ReadPriority::Decode;
        let slots = crate::shared::bms_kernels::mla_staging_slots(batch.members.iter().map(|m| (m.slot,
            m.pos_start..m.pos_start + m.row_len, prefill.then(|| call_ends[m.sequence]))))?;
        for r in &self.ranks {
            let rank = &r.bms.as_ref().context("Hy4-flash BMS launch rank without its BMS state")?.rank;
            r.device.run(|| rank.upload_slots(batch.wave_slot, &slots))?;
        }
        // A gathered ContextSplit prefill (#483): each member's staging seals and seam page, and
        // each seam page's staged rows pulled to its peer.
        if prefill && batch.context_gathered {
            for m in batch.members.iter_mut() {
                let units = &placements.get(m.sequence).context("Hy4-flash BMS member placement out of range")?.units;
                m.bms = Some(GatheredBms::plan(m.slot, units, m.pos_start..m.pos_start + m.row_len, call_ends[m.sequence],
                    m.row_start)?);
            }
            return ranks.pull_seams(batch.members.iter().filter_map(|m| m.bms.as_ref()?.seam.as_ref()));
        }
        if prefill {
            batch.seals = prefill_sealer(batch.members.iter().map(|m| SealMember { slot: m.slot as i32,
                units: &placements[m.sequence].units, tokens: m.pos_start..m.pos_start + m.row_len, end: call_ends[m.sequence],
                launch_row: m.row_start }), PAGE_ROWS)?;
            // Seals are direct launches: a unit that seals never runs a captured graph.
            ensure!(!batch.graphed || batch.seals.is_empty(), "Hy4-flash graphed unit would seal BMS pages");
        }
        Ok(())
    }

    pub fn without_graphs<T>(&mut self, work: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let prev = self.graphs_enabled.replace(false);
        let result = work(self);
        self.graphs_enabled.set(prev);
        result
    }

    fn set_graph_cycle(&self, priority: ReadPriority) {
        let cycle = match priority {
            ReadPriority::Decode | ReadPriority::DecodeFirst if self.verifying => GraphCycle::Verify,
            ReadPriority::Decode | ReadPriority::DecodeFirst => GraphCycle::Decode,
            ReadPriority::Prefill | ReadPriority::PrefillFirst => GraphCycle::Prefill,
        };
        for r in &self.ranks {
            r.graphs.cycle(cycle);
        }
    }

    fn begin_graph_cycle(&self) -> Result<()> {
        let mut cycles = self.graph_cycles.borrow_mut();
        let Some(cycles) = cycles.as_mut() else { return Ok(()) };
        // SAFETY: all graph sections borrow persistent engine storage.
        unsafe { cycles.begin_persistent(|visit| {
            for r in &self.ranks { r.graphs.visit(visit)?; }
            Ok(())
        }) }
    }

    fn end_graph_cycle(&self) -> Result<()> {
        let mut cycles = self.graph_cycles.borrow_mut();
        let Some(cycles) = cycles.as_mut() else { return Ok(()) };
        for r in &self.ranks { r.graphs.tick(); }
        // SAFETY: every rank's launches for this submission are queued.
        unsafe { cycles.complete()?; }
        if self.ranks.iter().any(|r| r.graphs.first_touch_pending()) {
            // First touch can allocate module/workspace storage. Settle it before
            // the next capture baseline; ordinary capture/eviction needs no drain.
            let wait = std::time::Instant::now();
            self.drain()?;
            cycles.record_drain(wait.elapsed());
            cycles.poll()?;
            for r in &self.ranks { r.graphs.observed(); }
        }
        Ok(())
    }

    pub(super) fn graph_completed(&self) -> Result<()> {
        // Golden diagnostics may poll between proposals, never submit a fake cycle.
        if let Some(cycles) = self.graph_cycles.borrow_mut().as_mut() { cycles.poll()?; }
        Ok(())
    }

    pub fn library(&self) -> &'a cuteafd_ffi::NativeLibrary {
        self.ranks[0].device.library
    }

    pub(super) fn logits_device_id(&self) -> i32 {
        self.ranks[self.head_rank].device.id
    }

    pub fn lead_device_id(&self) -> i32 {
        self.ranks[0].device.id
    }

    fn abandon_graph_cycle(&self) {
        if let Some(cycles) = self.graph_cycles.borrow_mut().as_mut() {
            cycles.abandon();
        }
    }

    fn settle_prewarm_cycle(&self) -> Result<()> {
        self.end_graph_cycle()?;
        self.drain()?;
        if let Some(cycles) = self.graph_cycles.borrow_mut().as_mut() {
            cycles.poll()?;
        }
        Ok(())
    }

    fn all_ranks_reserve_exhausted(&self) -> bool {
        self.ranks.iter().all(|r| r.graphs.prewarm_reserve_exhausted())
    }

    fn is_local_ffn(&self, layer: usize) -> bool {
        self.cfg.dense_layer[layer]
            || self.spark.is_none()
            || self.onboarded_layers.contains(&layer)
    }

    /// Capture one target verify/decode width across all layers and Tail on all
    /// non-exhausted ranks.
    ///
    /// Hy4-flash graph keys carry no `pt_stride`/`table_width` (`swa_pt_stride = max_seq_pages`
    /// is fixed and DSA indexer top-k runs eagerly outside capture). On TP1 Spark DSA layers,
    /// `max_seq_end = 1` scopes startup prewarm to short-context `DsaPre` (`<= CANDIDATE_TOPK`
    /// = 2,048 tokens); long-context `DsaPreScored` (`> 2,048` tokens) captures lazily on first
    /// use while SWA, `DsaSparkPost`, local/TP2, Tail, and DFly2 stay prewarmed at every context.
    fn prewarm_target_row(&mut self, rows: usize) -> Result<()> {
        const _: () = assert!(CANDIDATE_TOPK == super::graphs::PREWARM_SHORT_CONTEXT_TOKENS);
        let engram_wave = self.engram.begin_wave(&(0..0), &[], ReadPriority::Decode)?;
        // Bucketed sections key at the rung of `rows` (the same `live::graph_rows` a serving
        // step uses), so the first width reaching a rung captures it and every later width
        // finds it cached; exact-row sections (`LocalExperts`, `Tail`) capture at every width.
        let bucketed = live::header(self.live_width, rows, false)?.is_some();
        let mut batch = ActiveBatch {
            residual_rank: 0,
            wave_slot: 0,
            rows,
            graph_rows: if bucketed { live::graph_rows(self.live_width, rows) } else { rows },
            bucketed,
            max_seq_end: 1,
            pt_stride: 1,
            ctx_pt_stride: 1,
            ctx_slot_counter: 0,
            context_gathered: false,
            swa_pt_stride: self.max_seq_pages,
            graphed: true,
            can_defer_ffn: true,
            ffn_fused_layer: None,
            router_fused_layer: None,
            post_attn_deferred: false,
            reduce_attn_pending: false,
            prev_ffn_deferred: None,
            final_layer: self.cfg.layers.saturating_sub(1),
            rank0_only_tail: self.ranks.len() == 2,
            decode_attention: true,
            usage_phase: UsagePhase::Decode,
            dump_rows: 0,
            use_a: true,
            members: Vec::new(),
            engram_wave,
            seals: PrefillSealer::default(),
            prewarm: true,
        };
        for layer in 0..self.cfg.layers {
            let local_route = self.is_local_ffn(layer);
            self.begin_graph_cycle()?;
            let step = (|| -> Result<()> {
                self.run_layer_attention(layer, &mut batch, local_route)?;
                if local_route {
                    self.run_layer_local_ffn(layer, &mut batch)?;
                } else {
                    self.run_moe_frontend(layer, &mut batch, false)?;
                    self.finish_ffn_combine_and_post(layer, &mut batch, false)?;
                }
                Ok(())
            })();
            if let Err(err) = step {
                self.abandon_graph_cycle();
                return Err(err);
            }
            self.settle_prewarm_cycle()?;
            if self.all_ranks_reserve_exhausted() {
                return Ok(());
            }
        }
        self.begin_graph_cycle()?;
        let tail = self.finish_head(&mut batch, HeadMode::Suffix(0), &mut |_, _| Ok(()));
        if let Err(err) = tail {
            self.abandon_graph_cycle();
            return Err(err);
        }
        self.settle_prewarm_cycle()
    }

    /// Capture every reachable rank-local decode/verify (short-context `DsaPre` on TP1
    /// Spark DSA layers) and DFly2 graph section at startup without executing kernels
    /// (`GRAPH_PREWARM=on`). Under `GRAPH_PREWARM=off`, `sites::startup` returns `None`
    /// and sections capture lazily on first use.
    pub fn prewarm_graphs(&mut self, effective_draft_depth: usize) -> Result<()> {
        if !self.graphs_active() || self.skip_routed_experts || self.dump_dir.is_some() {
            return Ok(());
        }
        let Some(_startup) = crate::shared::decode_graph::sites::startup(
            super::graph_sites::spans("hy4_flash.section", false),
        ) else {
            return Ok(());
        };
        let started = std::time::Instant::now();
        let draft_depth = self
            .draft
            .as_ref()
            .map_or(0, |d| effective_draft_depth.min(d.cfg.num_speculative_tokens));
        let target_limit = super::graphs::prewarm_target_row_limit(
            self.decode_rows,
            self.max_sequences,
            draft_depth,
        );
        let draft_limit = self.draft.as_ref().map_or(0, |d| {
            if draft_depth == 0 {
                0
            } else {
                super::graphs::prewarm_draft_count_limit(self.max_sequences, d.batch_capacity())
            }
        });
        let rank_count = self.ranks.len();
        for r in &self.ranks {
            r.graphs.cycle(GraphCycle::Other);
            r.graphs.set_prewarm_capture_only(true);
        }
        let result = super::graphs::run_prewarm_phases(
            self,
            rank_count,
            draft_limit,
            target_limit,
            |engine, rank| engine.ranks[rank].graphs.prewarm_reserve_exhausted(),
            |engine, rank| engine.ranks[rank].graphs.take_prewarm_phase_summary(),
            |engine, count| {
                let draft = engine.draft.as_ref().expect("draft present");
                let r0 = &engine.ranks[0];
                let emb = r0
                    .weights
                    .embedding
                    .as_ref()
                    .context("Hy4-flash rank 0 missing TokenEmbedding for DFly2 prewarm")?;
                let rope0 = r0.weights.inv_freq_dsa.buffer;
                draft.prewarm_count(
                    &r0.stream,
                    emb,
                    &r0.graphs,
                    rope0,
                    count,
                    draft_depth,
                    |body| {
                        engine.ranks[0].graphs.clear_last_prewarm_outcome();
                        engine.begin_graph_cycle()?;
                        if let Err(err) = body() {
                            engine.abandon_graph_cycle();
                            return Err(err);
                        }
                        engine.settle_prewarm_cycle()?;
                        Ok(engine.ranks[0]
                            .graphs
                            .last_prewarm_outcome()
                            .unwrap_or(super::graphs::PrewarmOutcome::AlreadyCached))
                    },
                )
            },
            |engine, rows| engine.prewarm_target_row(rows),
        );
        for r in &self.ranks {
            r.graphs.set_prewarm_capture_only(false);
        }
        let (draft_summary, target_summaries) = result?;
        let captured: Vec<usize> = self.ranks.iter().map(|r| r.graphs.retained_count()).collect();
        let reserve_exhausted: Vec<bool> = self
            .ranks
            .iter()
            .map(|r| r.graphs.prewarm_reserve_exhausted())
            .collect();
        tracing::info!(
            target_rows = target_limit,
            draft_counts = draft_limit,
            draft_depth,
            ?captured,
            ?draft_summary,
            ?target_summaries,
            ?reserve_exhausted,
            elapsed_ms = started.elapsed().as_millis() as u64,
            "Hy4-flash decode graph prewarm completed"
        );
        Ok(())
    }

    /// Tokens this launch serves: `max_pages` on each rank the context is split over (#483).
    pub fn served_context_tokens(&self) -> usize {
        crate::families::hy4_common::served_context_tokens(
            self.max_pages, if self.context_split { self.ranks.len() } else { 1 })
    }

    pub fn prefix(&self) -> Result<Hy4Prefix<'a>> {
        let caches: Vec<Rc<Hy4CacheRank<'a>>> = self.ranks.iter().map(|r| r.cache.clone()).collect();
        Ok(Hy4Prefix::new(caches, self.cfg.engram_pad_id, self.context_split)?.with_engram_source(self.engram_source))
    }

    pub fn dump_state(&self, placement: &Hy4Placement) -> Result<Vec<super::cache::Hy4RankStateSnapshot>> {
        self.ranks
            .iter()
            .enumerate()
            .map(|(rank, r)| r.cache.dump_state(placement, self.context_split.then_some(rank)))
            .collect()
    }

    pub fn mark_slots(&self) -> usize {
        self.ranks[0].cache.mark_slots
    }

    pub fn require_live(&self) -> Result<()> {
        ensure!(!self.terminal, "Hy4-flash execution is terminal");
        if let Some(exchange) = &self.peer_exchange {
            exchange.require_live()?;
        }
        Ok(())
    }

    pub fn drain(&self) -> Result<()> {
        for r in &self.ranks {
            r.stream.drain()?;
            r.cache.drain()?;
        }
        self.engram.drain()
    }

    pub fn configure_expert_usage(&mut self, geometry: Option<&cuteafd_core::expert_usage::Geometry>,
        reader: cuteafd_core::expert_usage::Reader) -> Result<()> {
        if let Some(geometry) = geometry {
            self.expert_usage = Some(ExpertUsage::new(self.library(), geometry.clone(),
                &[UsageDevice { logical: 0, cuda: self.lead_device_id() }], reader)?);
        }
        Ok(())
    }

    pub fn enable_expert_usage(&mut self) {
        self.count_expert_usage = self.expert_usage.is_some();
    }

    fn record_expert_usage(&self, layer: usize, batch: &ActiveBatch) -> Result<()> {
        if !self.count_expert_usage || self.skip_routed_experts || self.cfg.dense_layer[layer] {
            return Ok(());
        }
        let rank = &self.ranks[0];
        let usage = self.expert_usage.as_ref().context("Hy4 expert usage owner missing")?;
        let tally = usage.routes(rank.device.id, layer, batch.usage_phase)?;
        // SAFETY: the canonical router wrote the exact row width on this stream;
        // the engine drains all ranks before releasing counters and route storage.
        rank.device.run(|| unsafe { tally.record(rank.shared.route_ids.buffer.ptr,
            batch.rows, None, u32::MAX, true, rank.stream.raw) })
    }

    pub fn inventory(&self, weights_inv: &mut Inventory<'_>, retained_inv: &mut Inventory<'_>) -> Result<()> {
        if let Some(usage) = &self.expert_usage {
            for owner in usage.allocation_receipts() {
                match owner.storage {
                    UsageStorage::Device(buffer) => retained_inv.device(&owner.owner, buffer)?,
                    UsageStorage::Pinned(buffer) => retained_inv.pinned(&owner.owner, buffer)?,
                }
            }
        }
        if let Some(draft) = &self.draft {
            draft.inventory(weights_inv, retained_inv)?;
        }
        if let Some(keys) = &self.verify_keys {
            for (rank, keys) in keys.iter().enumerate() {
                retained_inv.device(&format!("hy4_flash/dfly2/verify-keys/gpu{rank}"), keys.buffer)?;
            }
        }
        for group in &self.metadata_uploads {
            for upload in group {
                retained_inv.pinned(upload.layout.id(), upload.backing.buffer)?;
            }
        }
        if let Some(exchange) = &self.peer_exchange {
            for (rank, name, buf) in exchange.allocation_buffers() {
                retained_inv.device(&format!("hy4_flash.peer.{rank}.{name}"), buf)?;
            }
        }
        if let Some(exchange) = &self.context_exchange {
            for (rank, buf) in exchange.allocation_buffers().into_iter().enumerate() {
                retained_inv.device(&format!("hy4_flash.context_exchange.{rank}"), buf)?;
            }
        }
        for bms in self.ranks.iter().filter_map(|r| r.bms.as_ref()) {
            bms.rank.inventory(retained_inv)?;
        }
        if let Some(partial) = &self.partial_cache {
            partial.inventory(retained_inv)?;
        }
        for (rank, r) in self.ranks.iter().enumerate() {
            r.weights.inventory(weights_inv, retained_inv)?;
            r.cache.inventory(retained_inv)?;
            r.shared.inventory(retained_inv, rank)?;
            if let Some(staging) = &r.context_staging {
                staging.inventory(retained_inv, rank)?;
            }
            for (slot, wave) in r.waves.iter().enumerate() {
                wave.inventory(retained_inv, rank, slot)?;
            }
            if let Some(experts) = r.onboarded_experts.borrow().as_ref() {
                experts.allocation_receipts(weights_inv, &format!("hy4_flash.experts.{rank}"))?;
            }
        }
        Ok(())
    }

    fn copy_diagnostic(&self, buf: CuteafdDeviceBuffer, out: &mut [u8]) -> Result<()> {
        let rank = self.ranks.iter().find(|r| r.device.id == buf.device_id)
            .context("Hy4 diagnostic buffer has no producing rank")?;
        rank.stream.copy_d2h(out, slice_buf(buf, 0, out.len())?)
    }

    fn dump_bf16(&self, name: &str, buf: CuteafdDeviceBuffer, elems: usize) -> Result<()> {
        let Some(dir) = &self.dump_dir else { return Ok(()); };
        std::fs::create_dir_all(dir)?;
        let mut raw = vec![0u8; elems * 2];
        self.copy_diagnostic(buf, &mut raw)?;
        let f32_bytes: Vec<u8> = raw
            .chunks_exact(2)
            .flat_map(|b| (u32::from(u16::from_le_bytes([b[0], b[1]])) << 16).to_le_bytes())
            .collect();
        std::fs::write(dir.join(format!("{name}.f32")), f32_bytes)?;
        Ok(())
    }

    fn dump_f32(&self, name: &str, buf: CuteafdDeviceBuffer, elems: usize) -> Result<()> {
        let Some(dir) = &self.dump_dir else { return Ok(()); };
        std::fs::create_dir_all(dir)?;
        let mut raw = vec![0u8; elems * 4];
        self.copy_diagnostic(buf, &mut raw)?;
        std::fs::write(dir.join(format!("{name}.f32")), raw)?;
        Ok(())
    }

    pub fn reset(&mut self) -> Result<()> {
        self.partial_residual = None;
        for r in &mut self.ranks {
            r.cache.zero_all()?;
        }
        let golden_pages = if self.context_split { self.max_pages * 2 } else { self.max_pages };
        self.golden_placement = Hy4Placement::new((0..golden_pages as u32).collect(), 0, self.cfg.engram_pad_id);
        Ok(())
    }

    fn peer_exchange(&self) -> Result<&PeerExchange<'a>> {
        self.peer_exchange.as_ref().context("Hy4 TP2 PeerExchange missing")
    }

    /// Order the next direct write after the destination stream's last reader,
    /// including readers from a previous wave that reused the same slot.
    fn release_peer_destination(&self, from: usize) -> Result<()> {
        let exchange = self.peer_exchange()?;
        exchange.signal(1 - from, DIRECT)?;
        exchange.wait(from, DIRECT)
    }

    fn move_plane(&self, from: usize, src: CuteafdDeviceBuffer, dst: CuteafdDeviceBuffer, bytes: usize) -> Result<()> {
        ensure!(src.device_id == self.ranks[from].device.id && dst.device_id == self.ranks[1 - from].device.id
            && bytes <= src.bytes && bytes <= dst.bytes, "Hy4 Layers peer plane exceeds its owner");
        self.release_peer_destination(from)?;
        let exchange = self.peer_exchange()?;
        exchange.push_to(from, DIRECT, src.ptr, dst.ptr, bytes)?;
        exchange.wait(1 - from, DIRECT)
    }

    fn move_residual(&self, batch: &ActiveBatch, to: usize) -> Result<()> {
        let residual = |rank: usize| {
            let wave = &self.ranks[rank].waves[batch.wave_slot];
            if batch.use_a { wave.r_a.buffer } else { wave.r_b.buffer }
        };
        self.move_plane(batch.residual_rank, residual(batch.residual_rank), residual(to), batch.rows * HC * H * 2)
    }

    /// Only the target owner computes router weights and packs the expert input.
    /// The other device consumes those exact planes for its RTX shard or Spark intake.
    fn move_routes(&self, from: usize, rows: usize) -> Result<()> {
        let src = &self.ranks[from].shared;
        let dst = &self.ranks[1 - from].shared;
        let route_bytes = rows * TOPK * 4;
        let wire_bytes = rows * ExpertV2Dtype::Fp8E4m3Ue8m0K32.row_bytes(LATENT_H)?;
        self.release_peer_destination(from)?;
        self.peer_push_two_planes(from, DIRECT,
            (dst.route_ids.buffer.ptr, src.route_ids.buffer.ptr, route_bytes),
            (dst.route_weights.buffer.ptr, src.route_weights.buffer.ptr, route_bytes))?;
        let exchange = self.peer_exchange()?;
        exchange.wait(1 - from, DIRECT)?;
        exchange.push_to(from, DIRECT, src.wire_in.buffer.ptr, dst.wire_in.buffer.ptr, wire_bytes)?;
        exchange.wait(1 - from, DIRECT)
    }

    /// Target FFN weights are whole, but the planner still places each onboarded
    /// routed expert on both RTX devices. Reduce only that expert's latent output.
    fn run_owner_experts(&self, layer: usize, owner: usize, usage_phase: UsagePhase, rows: usize) -> Result<()> {
        self.move_routes(owner, rows)?;
        for rank in &self.ranks {
            rank.device.run(|| rank.local_exl3(layer, 2, usage_phase, rows, false))?;
        }
        let peer = 1 - owner;
        let rank = &self.ranks[owner];
        let elems = rows * LATENT_H;
        let bytes = elems * 4;
        let local = routed_f32_input(rank, rows, false)?;
        let remote = routed_f32_input(&self.ranks[peer], rows, false)?;
        let exchange = self.peer_exchange()?;
        // The route publication above follows the owner's previous reduction,
        // protecting this receive slot before the peer publishes its new output.
        exchange.push(peer, PEER_SLOT_FFN, remote.ptr, bytes)?;
        exchange.wait(owner, PEER_SLOT_FFN)?;
        let received = CuteafdDeviceBuffer {
            ptr: exchange.recv(owner, PEER_SLOT_FFN)?, bytes, device_id: rank.device.id, flags: 0,
        };
        let (a, b) = if owner == 0 { (local, received) } else { (received, local) };
        // The later latent-up projection overwrites routed_out only after the
        // sum has been narrowed into routed_latent on the same owner stream.
        let sum = slice_buf(rank.shared.routed_out.buffer, 0, bytes)?;
        rank.device.run(|| {
            // SAFETY: the rank-ordered F32 inputs are ready after the peer wait.
            // The two admitted output planes are disjoint from both inputs.
            unsafe {
                rank.f32_add.launch(a, b, sum, elems, rank.stream.raw)?;
                rank.device.library.cuda_f32_to_bf16_async(
                    sum, rank.shared.routed_latent.buffer, elems, rank.stream.raw,
                )
            }
        })
    }

    fn peer_push_two_planes(
        &self,
        from: usize,
        slot: usize,
        p0: (*mut std::ffi::c_void, *const std::ffi::c_void, usize),
        p1: (*mut std::ffi::c_void, *const std::ffi::c_void, usize),
    ) -> Result<()> {
        let exchange = self.peer_exchange()?;
        let decode_cap = (self.decode_rows * HC * H * 2).max(self.decode_rows * (H + LATENT_H) * 4);
        if p0.2 + p1.2 <= decode_cap {
            let planes = [
                PeerPlane {
                    destination: p0.0,
                    source: p0.1,
                    rows: 1,
                    row_bytes: p0.2 as u64,
                    destination_pitch: p0.2 as u64,
                    source_pitch: p0.2 as u64,
                },
                PeerPlane {
                    destination: p1.0,
                    source: p1.1,
                    rows: 1,
                    row_bytes: p1.2 as u64,
                    destination_pitch: p1.2 as u64,
                    source_pitch: p1.2 as u64,
                },
            ];
            return exchange.push_planes(from, slot, &planes);
        }
        let r = &self.ranks[from];
        let peer_dev = self.ranks[1 - from].device.id;
        r.device.run(|| unsafe {
            for (dst, src, bytes) in [p0, p1] {
                if bytes == 0 {
                    continue;
                }
                let dst_buf = CuteafdDeviceBuffer { ptr: dst, bytes, device_id: peer_dev, flags: 0 };
                let src_buf = CuteafdDeviceBuffer { ptr: src.cast_mut(), bytes, device_id: r.device.id, flags: 0 };
                r.device.library.copy_d2d_async(dst_buf, src_buf, bytes, r.stream.raw)?;
            }
            Ok(())
        })?;
        exchange.signal(from, slot)
    }

    /// Push both ranks' attention F32 partials on `PEER_SLOT_ATTN` outside capture, then wait both.
    fn exchange_attn_tp2(&self, rows: usize) -> Result<()> {
        if self.ranks.len() == 1 {
            return Ok(());
        }
        let bytes = rows * H * 4;
        let exchange = self.peer_exchange()?;
        exchange.push(0, PEER_SLOT_ATTN, self.ranks[0].shared.delta_f32.buffer.ptr, bytes)?;
        exchange.push(1, PEER_SLOT_ATTN, self.ranks[1].shared.delta_f32.buffer.ptr, bytes)?;
        exchange.wait(0, PEER_SLOT_ATTN)?;
        exchange.wait(1, PEER_SLOT_ATTN)
    }

    /// Push FFN partials on `PEER_SLOT_FFN` outside capture (combining local routed + shared into
    /// one `push_planes` exchange on MoE layers), then wait.
    fn exchange_ffn_tp2(
        &self,
        wave_slot: usize,
        rows: usize,
        is_dense: bool,
        reduce_routed_tp2: bool,
        rank0_only_consumer: bool,
    ) -> Result<()> {
        if self.ranks.len() == 1 {
            return Ok(());
        }
        let exchange = self.peer_exchange()?;
        let shared_bytes = rows * H * 4;
        if is_dense {
            if !rank0_only_consumer {
                exchange.push(0, PEER_SLOT_FFN, self.ranks[0].shared.delta_f32.buffer.ptr, shared_bytes)?;
            }
            exchange.push(1, PEER_SLOT_FFN, self.ranks[1].shared.delta_f32.buffer.ptr, shared_bytes)?;
        } else if reduce_routed_tp2 {
            let routed_bytes = rows * LATENT_H * 4;
            let skip = self.skip_routed_experts;
            let routed0 = routed_f32_input(&self.ranks[0], rows, skip)?;
            let routed1 = routed_f32_input(&self.ranks[1], rows, skip)?;
            if !rank0_only_consumer {
                let dst1 = exchange.recv(1, PEER_SLOT_FFN)?;
                self.peer_push_two_planes(
                    0,
                    PEER_SLOT_FFN,
                    (dst1, self.ranks[0].waves[wave_slot].shared_f32.buffer.ptr, shared_bytes),
                    (dst1.wrapping_byte_add(self.ffn_routed_recv_offset), routed0.ptr, routed_bytes),
                )?;
            }
            let dst0 = exchange.recv(0, PEER_SLOT_FFN)?;
            self.peer_push_two_planes(
                1,
                PEER_SLOT_FFN,
                (dst0, self.ranks[1].waves[wave_slot].shared_f32.buffer.ptr, shared_bytes),
                (dst0.wrapping_byte_add(self.ffn_routed_recv_offset), routed1.ptr, routed_bytes),
            )?;
        } else {
            // Spark MoE: rank 0 sends both shared_f32 and BF16 routed_latent in one exchange; rank 1 sends shared_f32.
            if !rank0_only_consumer {
                let dst1 = exchange.recv(1, PEER_SLOT_FFN)?;
                let routed_bf16_bytes = rows * LATENT_H * 2;
                self.peer_push_two_planes(
                    0,
                    PEER_SLOT_FFN,
                    (dst1, self.ranks[0].waves[wave_slot].shared_f32.buffer.ptr, shared_bytes),
                    (self.ranks[1].shared.routed_latent.buffer.ptr, self.ranks[0].shared.routed_latent.buffer.ptr, routed_bf16_bytes),
                )?;
            }
            exchange.push(1, PEER_SLOT_FFN, self.ranks[1].waves[wave_slot].shared_f32.buffer.ptr, shared_bytes)?;
        }
        exchange.wait(0, PEER_SLOT_FFN)?;
        if !rank0_only_consumer {
            exchange.wait(1, PEER_SLOT_FFN)?;
        }
        Ok(())
    }

    /// Same TP2 FFN exchange, but prefill sends BF16 partials (the native F32
    /// accumulator and post-reduction egress remain unchanged). Decode/verify
    /// retain their existing graph-stable F32 receive planes.
    fn exchange_ffn_prefill(&self, wave_slot: usize, rows: usize, is_dense: bool,
        reduce_routed: bool, rank0_only: bool) -> Result<()> {
        let exchange = self.peer_exchange()?;
        let shared_bytes = rows * H * 2;
        let routed_bytes = rows * LATENT_H * 2;
        for (rank, r) in self.ranks.iter().enumerate() {
            let (src, dst) = if is_dense { (r.shared.delta_f32.buffer, r.shared.delta.buffer) }
                else { (r.waves[wave_slot].shared_f32.buffer, r.waves[wave_slot].shared_out.buffer) };
            r.device.run(|| {
                r.narrow_peer_partial(rows, H, src, dst)?;
                if !is_dense && reduce_routed {
                    r.narrow_peer_partial(rows, LATENT_H, routed_f32_input(r, rows, self.skip_routed_experts)?,
                        r.shared.routed_latent.buffer)?;
                }
                Ok(())
            })?;
            if rank == 0 && rank0_only { continue; }
            if is_dense || (!reduce_routed && rank == 1) {
                exchange.push(rank, PEER_SLOT_FFN, dst.ptr, shared_bytes)?;
            } else {
                let recv = exchange.recv(1 - rank, PEER_SLOT_FFN)?;
                let routed_dst = if reduce_routed { recv.wrapping_byte_add(self.ffn_routed_recv_offset) }
                    else { self.ranks[1].shared.routed_latent.buffer.ptr };
                self.peer_push_two_planes(rank, PEER_SLOT_FFN,
                    (recv, dst.ptr, shared_bytes),
                    (routed_dst, r.shared.routed_latent.buffer.ptr, routed_bytes))?;
            }
        }
        exchange.wait(0, PEER_SLOT_FFN)?;
        if !rank0_only { exchange.wait(1, PEER_SLOT_FFN)?; }
        Ok(())
    }

    /// Stage metadata, Engram lookups, and token embeddings for a multi-sequence unit.
    #[allow(clippy::too_many_arguments)]
    fn begin_batch(
        &mut self,
        placements: &[Hy4Placement],
        initial_starts: &[usize],
        staged_frontiers: &mut [usize],
        staged_engram_tails: &mut [[u32; 2]],
        sources: &[&[u32]],
        unit: &Unit,
        priority: ReadPriority,
        head_mode: HeadMode,
        single_wave: bool,
    ) -> Result<ActiveBatch> {
        let wave_slot = unit.slot;
        ensure!(wave_slot < self.prefill_waves, "Hy4 unit wave slot {wave_slot} >= {}", self.prefill_waves);
        let rows = unit.rows.len();
        ensure!(rows > 0 && rows <= self.max_rows, "Hy4 unit rows {rows} outside 1..={}", self.max_rows);
        ensure!(priority != ReadPriority::Decode || rows <= self.decode_rows,
            "Hy4 decode/verify uses {rows} rows, exceeds admitted {}-row split-K owner", self.decode_rows);
        ensure!(!unit.segments.is_empty(), "Hy4 unit must carry explicit segments");
        ensure!(unit.segments.len() <= self.max_sequences, "Hy4 batch exceeds max_sequences {}", self.max_sequences);

        if let Some(draft) = &self.draft {
            for segment in &unit.segments {
                if let Some(p) = placements.get(segment.sequence) { draft.invalidate(p.slot); }
            }
        }

        let swa_ring_pages = self.ranks[0].cache.swa_ring_pages;
        let swa_ring_rows = self.ranks[0].cache.swa_ring_rows;

        let usage_phase = match priority {
            ReadPriority::Decode | ReadPriority::DecodeFirst => UsagePhase::Decode,
            ReadPriority::Prefill | ReadPriority::PrefillFirst => UsagePhase::Prefill,
        };
        let context_gathered = self.context_split && usage_phase == UsagePhase::Prefill;
        let context_decode = self.context_split && !context_gathered;
        let kv_rec_bytes = self.ranks[0].cache.formats.dsa.record_bytes();
        // A BMS page carries its block headers after its records.
        let kv_page_bytes = self.ranks[0].cache.layout.dsa_kv_page_bytes;
        let groups_per_page = PAGE_ROWS / self.cfg.indexer_compress_ratio;
        let idx_page_bytes = groups_per_page * INDEX_GROUP_RECORD_BYTES;
        let gather_half = self.max_seq_pages.div_ceil(2);
        let commit_limit = context_commit_limit(self.max_rows);

        let mut flat_tokens = Vec::with_capacity(rows);
        // Rope coordinates are [rows, 3] (T, H, W) interleaved M-RoPE; KV and SWA
        // slots, indexer limits and group ids stay slot-based (`pos`).
        let mut pos_i64 = Vec::with_capacity(rows * 24);
        let mut media_rows: Vec<(usize, usize, usize)> = Vec::new();
        let mut pos_i32 = Vec::with_capacity(rows * 4);
        let mut dsa_slots_i64 = Vec::with_capacity(rows * 8);
        let mut dsa_slots_ctx: [Vec<u8>; 2] = if context_decode {
            [Vec::with_capacity(rows * 8), Vec::with_capacity(rows * 8)]
        } else {
            [Vec::new(), Vec::new()]
        };
        let mut swa_slots_i64 = Vec::with_capacity(rows * 8);
        let mut limits_bytes = Vec::with_capacity(rows * 4);
        let mut limits_ctx: [Vec<u8>; 2] = if context_decode {
            [Vec::with_capacity(rows * 4), Vec::with_capacity(rows * 4)]
        } else {
            [Vec::new(), Vec::new()]
        };
        let mut swa_seqlens_bytes = Vec::with_capacity(unit.segments.len() * 4);
        let mut swa_cu_bytes = Vec::with_capacity((unit.segments.len() + 1) * 4);
        let mut g_pos_bytes = Vec::new();
        let mut g_slots_bytes = Vec::new();
        let mut g_slots_ctx: [Vec<u8>; 2] = [Vec::new(), Vec::new()];
        let mut ctx_gather_bytes = if context_gathered {
            vec![0u8; unit.segments.len() * 2 * gather_half * 4]
        } else {
            Vec::new()
        };
        let mut ctx_commit_bytes: [Vec<u8>; 2] = if context_gathered {
            let per_member = CONTEXT_COMMIT_PLANES * 3 * commit_limit * 8;
            [
                Vec::with_capacity(unit.segments.len() * per_member),
                Vec::with_capacity(unit.segments.len() * per_member),
            ]
        } else {
            [Vec::new(), Vec::new()]
        };
        let mut engram_members: Vec<([u32; 2], &[u32])> = Vec::with_capacity(unit.segments.len());

        let mut max_seq_end = 0usize;
        let mut members = Vec::with_capacity(unit.segments.len());
        let mut row_cursor = 0usize;
        let mut group_cursor = 0usize;

        for (member_idx, seg) in unit.segments.iter().enumerate() {
            let p = placements
                .get(seg.sequence)
                .with_context(|| format!("Hy4 segment sequence {} out of range", seg.sequence))?;
            let src = sources
                .get(seg.sequence)
                .with_context(|| format!("Hy4 segment tokens {} out of range", seg.sequence))?;
            ensure!(
                seg.rows.start == row_cursor && seg.rows.len() == seg.tokens.len() && !seg.rows.is_empty(),
                "Hy4 segment rows/tokens mismatch"
            );
            let base_start = *initial_starts
                .get(seg.sequence)
                .with_context(|| format!("Hy4 initial start {} out of range", seg.sequence))?;
            let slice_start = seg
                .tokens
                .start
                .checked_sub(base_start)
                .context("Hy4 segment start precedes submission origin")?;
            let tok_slice = src
                .get(slice_start..slice_start + seg.tokens.len())
                .context("Hy4 segment token slice out of bounds")?;
            let (pos_start, pos_end, cur_tail, next_tail) = stage_segment_frontier_and_tail(
                seg.sequence,
                seg.tokens.start,
                tok_slice,
                staged_frontiers,
                staged_engram_tails,
            )?;
            let n = tok_slice.len();
            ensure!(
                pos_end <= self.max_context && pos_end.div_ceil(PAGE_ROWS) <= p.units.len(),
                "Hy4 sequence extent {pos_end} exceeds context {} or reserved pages {}",
                self.max_context,
                p.units.len()
            );
            ensure!(p.slot < self.max_sequences, "Hy4 sequence slot {} out of range", p.slot);
            max_seq_end = max_seq_end.max(pos_end);
            swa_cu_bytes.extend_from_slice(&(row_cursor as i32).to_le_bytes());
            swa_seqlens_bytes.extend_from_slice(&(pos_end as i32).to_le_bytes());
            flat_tokens.extend_from_slice(tok_slice);

            if p.media.as_ref().is_some_and(|media| media.needed(pos_start, pos_start + n).next().is_some()) {
                media_rows.push((seg.sequence, pos_start, row_cursor));
            }
            for (offset, _) in tok_slice.iter().enumerate() {
                let pos = pos_start + offset;
                let logical_page = pos / PAGE_ROWS;
                let local_row = pos % PAGE_ROWS;
                let raw_page = p.units[logical_page] as usize;
                let swa_slot = p.slot * swa_ring_rows + (pos % swa_ring_rows);
                for axis in p.rope_at(pos)? {
                    pos_i64.extend_from_slice(&axis.to_le_bytes());
                }
                pos_i32.extend_from_slice(&(pos as i32).to_le_bytes());
                swa_slots_i64.extend_from_slice(&(swa_slot as i64).to_le_bytes());
                if context_decode {
                    let owner = context::page_owner(logical_page);
                    ensure!(raw_page & 1 == owner, "Hy4 ContextSplit logical page {logical_page} has wrong parity id {raw_page}");
                    let local_slot = ((raw_page >> 1) * PAGE_ROWS + local_row) as i64;
                    for rank in 0..2 {
                        let slot_val = if rank == owner { local_slot } else { -1i64 };
                        dsa_slots_ctx[rank].extend_from_slice(&slot_val.to_le_bytes());
                        limits_ctx[rank].extend_from_slice(&(local_complete_groups(pos, rank) as i32).to_le_bytes());
                    }
                } else if context_gathered {
                    let owner = context::page_owner(logical_page);
                    ensure!(raw_page & 1 == owner, "Hy4 ContextSplit logical page {logical_page} has wrong parity id {raw_page}");
                    // Logical staging coordinates: producers write directly into contiguous staging.
                    dsa_slots_i64.extend_from_slice(&(pos as i64).to_le_bytes());
                    limits_bytes.extend_from_slice(&((pos / 4) as i32).to_le_bytes());
                } else {
                    let dsa_slot = raw_page * PAGE_ROWS + local_row;
                    dsa_slots_i64.extend_from_slice(&(dsa_slot as i64).to_le_bytes());
                    limits_bytes.extend_from_slice(&((pos / 4) as i32).to_le_bytes());
                }
            }

            let pending = pos_start % 4;
            let complete = (pending + n) / 4;
            let first_gid = (pos_start - pending) / 4;
            if complete > 0 {
                for g in 0..complete {
                    let gid = first_gid + g;
                    let logical_page = gid / (PAGE_ROWS / 4);
                    let local_group = gid % (PAGE_ROWS / 4);
                    let raw_page = p.units[logical_page] as usize;
                    // A pooled group carries the rope phase of its first token slot.
                    for axis in p.rope_at(gid * 4)? {
                        g_pos_bytes.extend_from_slice(&axis.to_le_bytes());
                    }
                    if context_decode {
                        let owner = context::page_owner(logical_page);
                        ensure!(raw_page & 1 == owner, "Hy4 ContextSplit group {gid} page {logical_page} has wrong parity id {raw_page}");
                        let local_group_slot = ((raw_page >> 1) * (PAGE_ROWS / 4) + local_group) as i64;
                        for rank in 0..2 {
                            let val = if rank == owner { local_group_slot } else { -1i64 };
                            g_slots_ctx[rank].extend_from_slice(&val.to_le_bytes());
                        }
                    } else if context_gathered {
                        let owner = context::page_owner(logical_page);
                        ensure!(raw_page & 1 == owner, "Hy4 ContextSplit group {gid} page {logical_page} has wrong parity id {raw_page}");
                        g_slots_bytes.extend_from_slice(&(gid as i64).to_le_bytes());
                    } else {
                        let phys_group_slot = raw_page * (PAGE_ROWS / 4) + local_group;
                        g_slots_bytes.extend_from_slice(&(phys_group_slot as i64).to_le_bytes());
                    }
                }
            }

            let gathered = if context_gathered {
                let history_pages = pos_start.div_ceil(PAGE_ROWS);
                ensure!(
                    pos_end.div_ceil(PAGE_ROWS) <= self.max_seq_pages,
                    "Hy4-flash gathered prefill extent {pos_end} exceeds staging pages {}",
                    self.max_seq_pages
                );
                let mut shards = [0usize; 2];
                for (owner, shard) in shards.iter_mut().enumerate() {
                    let local = context::local_pages(&p.units[..history_pages], owner)?;
                    *shard = local.len();
                    let off = (member_idx * 2 + owner) * gather_half * 4;
                    for (j, &lp) in local.iter().enumerate() {
                        ctx_gather_bytes[off + j * 4..off + (j + 1) * 4]
                            .copy_from_slice(&(lp as i32).to_le_bytes());
                    }
                }
                let planes = [
                    // BMS (#483): the pages the member opens commit whole, headers included; its
                    // seam page's rows are copied by their owner after the peer's gather.
                    if self.bms.is_some() {
                        bms::opened_commit_plane(pos_start..pos_end, kv_page_bytes)
                    } else {
                        CommitPlane {
                            first: pos_start,
                            rows: n,
                            rows_per_unit: PAGE_ROWS,
                            row_bytes: kv_rec_bytes,
                            base: 0,
                            unit_bytes: kv_page_bytes,
                        }
                    },
                    CommitPlane {
                        first: first_gid,
                        rows: complete,
                        rows_per_unit: groups_per_page,
                        row_bytes: INDEX_GROUP_RECORD_BYTES,
                        base: 0,
                        unit_bytes: idx_page_bytes,
                    },
                ];
                let mut commit_counts = [[0usize; CONTEXT_COMMIT_PLANES]; 2];
                for rank in 0..2 {
                    let blocks = commit_blocks(rank, &p.units, &planes, commit_limit)?;
                    commit_counts[rank] = [blocks.counts[0], blocks.counts[1]];
                    for word in &blocks.table {
                        ctx_commit_bytes[rank].extend_from_slice(&word.to_le_bytes());
                    }
                }
                Some(GatheredMemberPlan {
                    shards,
                    commit_counts,
                    group_start: group_cursor,
                    complete_groups: complete,
                })
            } else {
                None
            };
            group_cursor += complete;

            engram_members.push((cur_tail, tok_slice));
            members.push(ActiveMember {
                sequence: seg.sequence,
                slot: p.slot,
                pos_start,
                row_start: row_cursor,
                row_len: n,
                next_engram_tail: next_tail,
                gathered,
                bms: None,
            });
            row_cursor += n;
        }
        swa_cu_bytes.extend_from_slice(&(rows as i32).to_le_bytes());

        let graphed = priority == ReadPriority::Decode
            && wave_slot == 0
            && rows <= self.decode_rows
            && single_wave
            && self.graphs_active()
            && !self.skip_routed_experts
            && self.dump_dir.is_none();
        // A graphed step inside the bucketed decode width keys its target sections at the
        // bucket rung (`live::graph_rows`) and uploads its step header with the metadata.
        let step_header = if graphed { live::header(self.live_width, rows, self.verifying)? } else { None };
        let bucketed = step_header.is_some();
        let graph_rows = if bucketed { live::graph_rows(self.live_width, rows) } else { rows };
        if graphed {
            pad_swa_metadata(
                &mut swa_cu_bytes,
                &mut swa_seqlens_bytes,
                members.len(),
                rows,
                graph_rows,
                self.max_sequences,
            );
        }
        let pt_stride = max_seq_end.div_ceil(PAGE_ROWS).max(1);
        let ctx_pt_stride = if self.context_split { pt_stride.div_ceil(2).max(1) } else { pt_stride };
        let swa_pt_stride = if graphed {
            self.max_seq_pages
        } else {
            pt_stride
        };
        let mut dsa_pt_bytes = if self.context_split { Vec::new() } else { Vec::with_capacity(rows * pt_stride * 4) };
        let mut dsa_pt_ctx: [Vec<u8>; 2] = if context_decode {
            [Vec::with_capacity(rows * ctx_pt_stride * 4), Vec::with_capacity(rows * ctx_pt_stride * 4)]
        } else if context_gathered {
            // One compact parity table row per member (read by `indexer_merge_expand_owned` for DFly2 recall).
            [Vec::with_capacity(members.len() * ctx_pt_stride * 4), Vec::with_capacity(members.len() * ctx_pt_stride * 4)]
        } else {
            [Vec::new(), Vec::new()]
        };
        let swa_pt_slice_bytes: Vec<u8> = if graphed {
            let need_ints = if members.len() == 1 {
                pt_stride
            } else {
                (members.len() - 1) * swa_pt_stride + pt_stride
            };
            for (b, m) in members.iter().enumerate() {
                let p = &placements[m.sequence];
                let seq_pages = (m.pos_start + m.row_len).div_ceil(PAGE_ROWS);
                let swa_row = &mut self.swa_pt_host[b * swa_pt_stride..b * swa_pt_stride + pt_stride];
                for lp in 0..pt_stride {
                    swa_row[lp] = (m.slot * swa_ring_pages + (lp % swa_ring_pages)) as i32;
                }
                if self.context_split {
                    for rank in 0..2 {
                        let mut row_pt = Vec::with_capacity(ctx_pt_stride * 4);
                        for local_p in 0..ctx_pt_stride {
                            let lp = local_p * 2 + rank;
                            let phys = if lp < seq_pages { (p.units[lp] >> 1) as i32 } else { 0i32 };
                            row_pt.extend_from_slice(&phys.to_le_bytes());
                        }
                        let repeat = if context_gathered { 1 } else { m.row_len };
                        for _ in 0..repeat {
                            dsa_pt_ctx[rank].extend_from_slice(&row_pt);
                        }
                    }
                } else {
                    let mut row_pt = Vec::with_capacity(pt_stride * 4);
                    for lp in 0..pt_stride {
                        let phys = if lp < seq_pages { p.units[lp] as i32 } else { 0i32 };
                        row_pt.extend_from_slice(&phys.to_le_bytes());
                    }
                    for _ in 0..m.row_len {
                        dsa_pt_bytes.extend_from_slice(&row_pt);
                    }
                }
            }
            self.swa_pt_host[..need_ints]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect()
        } else {
            let mut swa_pt_bytes = Vec::with_capacity(members.len() * pt_stride * 4);
            for m in &members {
                let p = &placements[m.sequence];
                let seq_pages = (m.pos_start + m.row_len).div_ceil(PAGE_ROWS);
                for lp in 0..pt_stride {
                    let swa_phys = (m.slot * swa_ring_pages + (lp % swa_ring_pages)) as i32;
                    swa_pt_bytes.extend_from_slice(&swa_phys.to_le_bytes());
                }
                if self.context_split {
                    for rank in 0..2 {
                        let mut row_pt = Vec::with_capacity(ctx_pt_stride * 4);
                        for local_p in 0..ctx_pt_stride {
                            let lp = local_p * 2 + rank;
                            let phys = if lp < seq_pages { (p.units[lp] >> 1) as i32 } else { 0i32 };
                            row_pt.extend_from_slice(&phys.to_le_bytes());
                        }
                        let repeat = if context_gathered { 1 } else { m.row_len };
                        for _ in 0..repeat {
                            dsa_pt_ctx[rank].extend_from_slice(&row_pt);
                        }
                    }
                } else {
                    let mut row_pt = Vec::with_capacity(pt_stride * 4);
                    for lp in 0..pt_stride {
                        let phys = if lp < seq_pages { p.units[lp] as i32 } else { 0i32 };
                        row_pt.extend_from_slice(&phys.to_le_bytes());
                    }
                    for _ in 0..m.row_len {
                        dsa_pt_bytes.extend_from_slice(&row_pt);
                    }
                }
            }
            swa_pt_bytes
        };
        // A bucketed step's masked rows `rows..graph_rows` write no KV (slot -1) and read no
        // candidates; the singleton cu table covers every launched row.
        if graph_rows > rows {
            live::pad_positions(rows, graph_rows, &mut pos_i64, &mut pos_i32)?;
            for row in rows..graph_rows {
                swa_slots_i64.extend_from_slice(&crate::shared::decode_graph::masked_row(row).kv_slot.to_le_bytes());
            }
            if context_decode {
                for rank in 0..2 {
                    live::pad_dsa_tables(rows, graph_rows, ctx_pt_stride, &mut dsa_slots_ctx[rank],
                        &mut limits_ctx[rank], &mut dsa_pt_ctx[rank])?;
                }
            } else {
                live::pad_dsa_tables(rows, graph_rows, pt_stride, &mut dsa_slots_i64, &mut limits_bytes,
                    &mut dsa_pt_bytes)?;
            }
        }
        let cu_singleton: Vec<u8> = (0..=graph_rows).flat_map(|i| (i as i32).to_le_bytes()).collect();
        let header_bytes: &[u8] = step_header.as_ref().map_or(&[], |header| &header.as_bytes()[..]);

        // Issue background Engram gather (with FP8 rows decoded to BF16) across all Engram layers in this unit
        // BEFORE launching embed/layer 0 so host I/O overlaps with GPU execution.
        let engram_wave = self.engram.begin_wave(&unit.layers, &engram_members, priority)?;

        if context_gathered {
            for rank in 0..2 {
                self.metadata_uploads[rank][wave_slot].upload(&self.ranks[rank..rank + 1], wave_slot, [
                    header_bytes, &pos_i64, &pos_i32, &dsa_slots_i64, &swa_slots_i64,
                    &dsa_pt_ctx[rank], &swa_pt_slice_bytes, &cu_singleton, &swa_cu_bytes,
                    &swa_seqlens_bytes, &limits_bytes, &g_pos_bytes, &g_slots_bytes,
                    &ctx_gather_bytes, &ctx_commit_bytes[rank],
                ])?;
            }
        } else if context_decode {
            for rank in 0..2 {
                self.metadata_uploads[rank][wave_slot].upload(&self.ranks[rank..rank + 1], wave_slot, [
                    header_bytes, &pos_i64, &pos_i32, &dsa_slots_ctx[rank], &swa_slots_i64,
                    &dsa_pt_ctx[rank], &swa_pt_slice_bytes, &cu_singleton, &swa_cu_bytes,
                    &swa_seqlens_bytes, &limits_ctx[rank], &g_pos_bytes, &g_slots_ctx[rank],
                    &[], &[],
                ])?;
            }
        } else {
            self.metadata_uploads[0][wave_slot].upload(&self.ranks, wave_slot, [
                header_bytes, &pos_i64, &pos_i32, &dsa_slots_i64, &swa_slots_i64,
                &dsa_pt_bytes, &swa_pt_slice_bytes, &cu_singleton, &swa_cu_bytes,
                &swa_seqlens_bytes, &limits_bytes, &g_pos_bytes, &g_slots_bytes,
                &[], &[],
            ])?;
        }

        // Embed tokens on rank 0 into waves[wave_slot].r_a [rows, 4, H] BF16, replicate GPU-to-GPU to rank 1 if TP2.
        {
            let r0 = &self.ranks[0];
            let emb = r0.weights.embedding.as_ref().context("rank 0 missing TokenEmbedding")?;
            // Image rows: the gathered placeholder embedding is replaced on all four
            // iHC streams by the tower's cached BF16 features, as in SGLang's
            // prepare_mm_inputs before the stream expansion. r_b and y are dead
            // until layer 0 writes them, so they stage the feature rows and indices.
            let mut chunk = cuteafd_engine::media::MediaChunk::default();
            for &(sequence, start, row) in &media_rows {
                let p = &placements[sequence];
                let media = p.media.as_ref().context("Hy4 media rows without request media")?;
                let n = members.iter().find(|m| m.row_start == row).context("Hy4 media member")?.row_len;
                let mut part = cuteafd_engine::media::MediaChunk::default();
                media.write_chunk(start, start + n, &mut part)?;
                chunk.indices.extend(part.indices.iter().map(|&index| index + row as u32));
                chunk.features.extend(part.features);
            }
            let wave = &r0.waves[wave_slot];
            r0.device.run(|| {
                emb.embed(&flat_tokens, r0.shared.ids.buffer, HC, wave.r_a.buffer, r0.stream.raw)?;
                if !chunk.indices.is_empty() {
                    r0.device.library.embedding_injection()?.inject_host(&chunk.features, &chunk.indices,
                        wave.r_b.buffer, wave.y.buffer, wave.r_a.buffer, rows, H, HC, r0.stream.raw)?;
                }
                Ok(())
            })?;
        }
        if self.ranks.len() == 2 && !self.whole_pair {
            let bytes = rows * HC * H * 2;
            let exchange = self.peer_exchange()?;
            exchange.push_to(
                0,
                DIRECT,
                self.ranks[0].waves[wave_slot].r_a.buffer.ptr,
                self.ranks[1].waves[wave_slot].r_a.buffer.ptr,
                bytes,
            )?;
            exchange.wait(1, DIRECT)?;
        }

        let dump_rows = if self.dump_dir.is_some() && members.len() == 1
            && (members[0].pos_start == 0 || priority == ReadPriority::Decode) {
            rows.min(16)
        } else {
            0
        };
        if dump_rows > 0 {
            let dir = self.dump_dir.as_ref().unwrap();
            std::fs::create_dir_all(dir)?;
            let tok_bytes: Vec<u8> = flat_tokens[..dump_rows].iter().flat_map(|t| t.to_le_bytes()).collect();
            std::fs::write(dir.join("tokens.u32"), tok_bytes)?;
            self.dump_bf16("embed", self.ranks[0].waves[wave_slot].r_a.buffer, dump_rows * HC * H)?;
        }
        let final_layer = unit.layers.end.saturating_sub(1);
        let rank0_only_tail = !self.whole_pair && self.ranks.len() == 2
            && unit.layers.end == self.cfg.layers
            && head_mode != HeadMode::None
            && dump_rows == 0;
        let can_defer_ffn = !self.whole_pair && single_wave && dump_rows == 0;

        Ok(ActiveBatch {
            residual_rank: 0,
            wave_slot,
            rows,
            graph_rows,
            bucketed,
            max_seq_end,
            pt_stride,
            ctx_pt_stride,
            ctx_slot_counter: 0,
            context_gathered,
            swa_pt_stride,
            graphed,
            can_defer_ffn,
            ffn_fused_layer: None,
            router_fused_layer: None,
            post_attn_deferred: false,
            reduce_attn_pending: false,
            prev_ffn_deferred: None,
            final_layer,
            rank0_only_tail,
            decode_attention: priority == ReadPriority::Decode,
            usage_phase,
            dump_rows,
            use_a: true,
            members,
            engram_wave,
            seals: PrefillSealer::default(),
            prewarm: false,
        })
    }

    /// 2-GPU gathered ContextSplit DSA prefill using the shared `gathered_prefill_with` protocol:
    /// gathers history KV and compressed-indexer group pages into rank-local staging, runs producers
    /// and local 16H MLA attention over logical staging (zero `ContextExchange`), commits rank-owned
    /// pages back to the persistent parity pool, and computes `o_proj` partials.
    fn run_dsa_gathered_prefill(
        &self,
        layer: usize,
        dsa_idx: usize,
        p: &str,
        batch: &ActiveBatch,
    ) -> Result<()> {
        let wave_slot = batch.wave_slot;
        let rows = batch.rows;
        let local_heads = self.cfg.sparse_heads / 2;
        let groups_per_page = PAGE_ROWS / self.cfg.indexer_compress_ratio;
        let gather_half = self.max_seq_pages.div_ceil(2);
        let commit_limit = context_commit_limit(self.max_rows);
        let capture_draft = self.draft.as_ref().is_some_and(|d| d.captures_layer(layer));
        let ctx_ex = self
            .context_exchange
            .as_ref()
            .context("Hy4-flash ContextSplit missing ContextExchange")?;
        let kv_pools = [
            self.ranks[0].cache.dsa_kv_layer(dsa_idx)?,
            self.ranks[1].cache.dsa_kv_layer(dsa_idx)?,
        ];
        let idx_pools = [
            self.ranks[0].cache.dsa_index_layer(dsa_idx)?,
            self.ranks[1].cache.dsa_index_layer(dsa_idx)?,
        ];
        let num_members = batch.members.len();
        let kv_rec_bytes = self.ranks[0].cache.formats.dsa.record_bytes();
        let kv_page_bytes = self.ranks[0].cache.layout.dsa_kv_page_bytes;

        struct Bindings<'e, 'a> {
            r: &'e RankRuntime<'a>,
            ctx_progs: &'e super::programs::Hy4ContextPrograms<'a>,
            ctx: &'e ContextScratch<'a>,
            staging: &'e ContextStaging<'a>,
            w: &'e WaveScratch<'a>,
            gather_buf: CuteafdDeviceBuffer,
            commit_buf: CuteafdDeviceBuffer,
            ex_buf: context::SlotBuffers,
            kv_pools: [CuteafdDeviceBuffer; 2],
            idx_pools: [CuteafdDeviceBuffer; 2],
            p: &'e str,
            layer: usize,
            dsa_idx: usize,
            rank: usize,
            local_heads: usize,
            rows: usize,
            groups_per_page: usize,
            ctx_pt_stride: usize,
            gather_half: usize,
            commit_limit: usize,
            member_idx: usize,
            is_last_member: bool,
            capture_draft: bool,
            m: &'e ActiveMember,
            plan: GatheredMemberPlan,
            wave_slot: usize,
            /// A BMS launch's ranks and record geometry (#483).
            bms: Option<(&'e BmsRanks<'a>, usize, usize)>,
        }
        impl GatheredKernels for Bindings<'_, '_> {
            fn gather(&mut self, owner: usize) -> Result<()> {
                let shard = self.plan.shards[owner];
                if shard == 0 {
                    return Ok(());
                }
                let table_off = (self.member_idx * 2 + owner) * self.gather_half * 4;
                let table = slice_buf(self.gather_buf, table_off, shard * 4)?;
                self.r.device.run(|| unsafe {
                    self.ctx_progs.paged_staging_gather_kv.launch(
                        &[self.kv_pools[owner].ptr, table.ptr, self.staging.kv.buffer.ptr],
                        &[
                            Scalar::I32((shard * PAGE_ROWS) as i32),
                            Scalar::I32(2),
                            Scalar::I32(owner as i32),
                        ],
                        self.r.stream.raw,
                    )?;
                    self.ctx_progs.paged_staging_gather_index.launch(
                        &[self.idx_pools[owner].ptr, table.ptr, self.staging.index.buffer.ptr],
                        &[
                            Scalar::I32((shard * self.groups_per_page) as i32),
                            Scalar::I32(2),
                            Scalar::I32(owner as i32),
                        ],
                        self.r.stream.raw,
                    )
                })
            }

            fn produce(&mut self) -> Result<()> {
                let r = self.r;
                let m = self.m;
                let n = m.row_len;
                let s_n = [Scalar::I32(n as i32)];
                let inv_freq = r.weights.inv_freq_dsa.buffer.ptr;
                let (w_uk, _) = r.weights.kv_b_absorbed(self.layer, self.local_heads)?;
                let ip = format!("{}.self_attn.compressed_indexer", self.p);
                let q_a = slice_buf(r.shared.q_a.buffer, m.row_start * Q_LORA * 2, n * Q_LORA * 2)?;
                let kv_a = slice_buf(r.shared.kv_a.buffer, m.row_start * KV_A_DIM * 2, n * KV_A_DIM * 2)?;
                let slots = slice_buf(self.w.dsa_slots_i64.buffer, m.row_start * 8, n * 8)?;
                let pos64 = slice_buf(self.w.positions_i64.buffer, m.row_start * 24, n * 24)?;
                let q_resid = slice_buf(r.shared.q_resid.buffer, m.row_start * Q_LORA * 2, n * Q_LORA * 2)?;
                let q_raw = slice_buf(
                    r.shared.q_raw.buffer,
                    m.row_start * self.local_heads * 256 * 2,
                    n * self.local_heads * 256 * 2,
                )?;
                let query = slice_buf(
                    r.shared.query.buffer,
                    m.row_start * self.local_heads * KV_A_DIM * 2,
                    n * self.local_heads * KV_A_DIM * 2,
                )?;
                let y_slice = slice_buf(self.w.y.buffer, m.row_start * H * 2, n * H * 2)?;

                let q_norm = r.weights.buf(&format!("{}.self_attn.q_a_layernorm.weight", self.p))?.ptr;
                let kv_norm = r.weights.buf(&format!("{}.self_attn.kv_a_layernorm.weight", self.p))?.ptr;
                r.device.run(|| unsafe {
                    match (&r.bms, &m.bms) {
                        // BMS (#483): the pre-pass leaves the member's latent and RoPE rows at its
                        // launch rows; the writer stores its records in the logical staging and
                        // stages the rows of its open pages.
                        (Some(bms), Some(_)) => {
                            let [latent, rope] = bms.rank.latent_rope_at(m.row_start)?;
                            r.programs.mla_rank_norm_pack_dsa.launch(&[q_a.ptr, kv_a.ptr, q_norm, kv_norm, pos64.ptr,
                                inv_freq, q_resid.ptr, latent, rope], &s_n, r.stream.raw)?;
                            bms.rank.open_write_rows(self.dsa_idx, self.wave_slot, self.staging.kv.buffer, slots.ptr,
                                m.row_start..m.row_start + n)?;
                        }
                        (None, None) => r.programs.mla_rank_norm_pack_dsa.launch(
                            &[q_a.ptr, kv_a.ptr, q_norm, kv_norm, slots.ptr, pos64.ptr, inv_freq, q_resid.ptr,
                                self.staging.kv.buffer.ptr],
                            &s_n,
                            r.stream.raw,
                        )?,
                        _ => anyhow::bail!("Hy4-flash gathered BMS member without its plan"),
                    }
                    launch_proj_out(
                        r,
                        &format!("{}.self_attn.q_b_proj", self.p),
                        &r.programs.proj_q_b_dsa,
                        n,
                        StepPhase::Prefill,
                        q_resid,
                        q_raw,
                    )?;
                    r.programs.mla_q_absorb_dsa.launch(
                        &[q_raw.ptr, w_uk, pos64.ptr, inv_freq, query.ptr],
                        &s_n,
                        r.stream.raw,
                    )?;

                    // Pool completed 4-token groups into logical staging `staging.index`.
                    let pending = r.cache.pending_counts.borrow()[m.slot][self.dsa_idx];
                    ensure!(
                        pending == m.pos_start % 4,
                        "Hy4 DSA layer {} slot {} pending count {pending} != {}",
                        self.layer,
                        m.slot,
                        m.pos_start % 4
                    );
                    let total_avail = pending + n;
                    let complete = total_avail / 4;
                    let new_pending = total_avail % 4;
                    ensure!(
                        complete == self.plan.complete_groups,
                        "Hy4 gathered complete groups {complete} != staged {}",
                        self.plan.complete_groups
                    );
                    let pending_buf = r.cache.pending_key_slot(m.slot, self.dsa_idx)?;
                    let tok_src_base = m.row_start * IDX_DIM * 2;
                    if complete > 0 {
                        if pending > 0 {
                            let dst_p = slice_buf(r.shared.idx_group_tok.buffer, 0, pending * IDX_DIM * 2)?;
                            r.device.library.copy_d2d_async(
                                dst_p,
                                pending_buf,
                                pending * IDX_DIM * 2,
                                r.stream.raw,
                            )?;
                        }
                        let copy_from_cur = complete * 4 - pending;
                        let dst_cur = slice_buf(
                            r.shared.idx_group_tok.buffer,
                            pending * IDX_DIM * 2,
                            copy_from_cur * IDX_DIM * 2,
                        )?;
                        let src_cur = slice_buf(
                            r.shared.idx_tk.buffer,
                            tok_src_base,
                            copy_from_cur * IDX_DIM * 2,
                        )?;
                        r.device.library.copy_d2d_async(
                            dst_cur,
                            src_cur,
                            copy_from_cur * IDX_DIM * 2,
                            r.stream.raw,
                        )?;
                        let g_pos = slice_buf(
                            self.w.idx_group_pos.buffer,
                            self.plan.group_start * 24,
                            complete * 24,
                        )?;
                        let g_slots = slice_buf(
                            self.w.idx_group_slots.buffer,
                            self.plan.group_start * 8,
                            complete * 8,
                        )?;
                        r.programs.indexer_pool_group.launch(
                            &[
                                r.shared.idx_group_tok.buffer.ptr,
                                r.weights.weight(&format!("{ip}.key_value_projection"))?.ptr,
                                r.weights.weight(&format!("{ip}.key_gate_projection"))?.ptr,
                                r.weights.buf(&format!("{ip}.intra_group_ape"))?.ptr,
                                r.weights.buf(&format!("{ip}.key_norm.weight"))?.ptr,
                                g_pos.ptr,
                                g_slots.ptr,
                                inv_freq,
                                self.staging.index.buffer.ptr,
                            ],
                            &[Scalar::I32(complete as i32)],
                            r.stream.raw,
                        )?;
                    }
                    if new_pending > 0 {
                        if complete == 0 {
                            let dst = slice_buf(pending_buf, pending * IDX_DIM * 2, n * IDX_DIM * 2)?;
                            let src = slice_buf(r.shared.idx_tk.buffer, tok_src_base, n * IDX_DIM * 2)?;
                            r.device.library.copy_d2d_async(dst, src, n * IDX_DIM * 2, r.stream.raw)?;
                        } else {
                            let tail_off = tok_src_base + (complete * 4 - pending) * IDX_DIM * 2;
                            let src = slice_buf(r.shared.idx_tk.buffer, tail_off, new_pending * IDX_DIM * 2)?;
                            r.device.library.copy_d2d_async(
                                pending_buf,
                                src,
                                new_pending * IDX_DIM * 2,
                                r.stream.raw,
                            )?;
                        }
                    }
                    r.cache.pending_counts.borrow_mut()[m.slot][self.dsa_idx] = new_pending;

                    if m.pos_start + n > CANDIDATE_TOPK {
                        r.programs.proj_indexer_wq_b.launch(
                            &[
                                q_resid.ptr,
                                r.weights.weight(&format!("{ip}.query_projection"))?.ptr,
                                r.shared.idx_q_raw.buffer.ptr,
                            ],
                            &s_n,
                            r.stream.raw,
                        )?;
                        r.programs.proj_indexer_weights.launch(
                            &[
                                y_slice.ptr,
                                r.weights.weight(&format!("{ip}.head_weight_projection"))?.ptr,
                                r.shared.idx_w_raw.buffer.ptr,
                            ],
                            &s_n,
                            r.stream.raw,
                        )?;
                        r.programs.indexer_query_rope.launch(
                            &[
                                r.shared.idx_q_raw.buffer.ptr,
                                r.shared.idx_w_raw.buffer.ptr,
                                pos64.ptr,
                                inv_freq,
                                r.shared.idx_q_rot.buffer.ptr,
                                r.shared.idx_w_out.buffer.ptr,
                            ],
                            &s_n,
                            r.stream.raw,
                        )?;
                    }
                    Ok(())
                })
            }

            fn attention(&mut self) -> Result<()> {
                let r = self.r;
                let m = self.m;
                // BMS (#483): seal the member's staging pages around its attention.
                let seals = match (&r.bms, &m.bms) {
                    (Some(bms), Some(plan)) => Some((bms.rank.staging_sealer()?, &plan.staging)),
                    _ => None,
                };
                if let Some((sealer, seals)) = seals { seals.before_attention(sealer, self.dsa_idx)?; }
                self.attend()?;
                if let Some((sealer, seals)) = seals { seals.after_attention(sealer, self.dsa_idx)?; }
                Ok(())
            }

            fn commit(&mut self) -> Result<()> {
                // BMS (#483, review #1379): the seam page's owner waits for the peer's KV and
                // index gathers of the page before its commit blocks write index rows into it,
                // then commits the page's rows and seals it.
                let seam = match (self.bms, self.m.bms.as_ref().and_then(|plan| plan.seam.as_ref())) {
                    (Some((ranks, record_bytes, page_bytes)), Some(seam)) if seam.owner == self.rank =>
                        Some((ranks.seam_gathered(seam)?, record_bytes, page_bytes)),
                    _ => None,
                };
                self.commit_blocks()?;
                if let Some((gathered, record_bytes, page_bytes)) = seam {
                    gathered.commit(self.dsa_idx, self.staging.kv.buffer, self.kv_pools[self.rank], record_bytes, page_bytes)?;
                }
                Ok(())
            }

            fn output(&mut self) -> Result<()> {
                if !self.is_last_member {
                    return Ok(());
                }
                self.r.device.run(|| {
                    self.r.attn_out(self.p, self.layer, true, 2, self.local_heads, self.rows, StepPhase::Prefill)
                })
            }
        }
        impl Bindings<'_, '_> {
            fn attend(&mut self) -> Result<()> {
                let r = self.r;
                let m = self.m;

                let n = m.row_len;
                let seq_end = m.pos_start + n;
                let need_score = seq_end > CANDIDATE_TOPK;
                let query = slice_buf(
                    r.shared.query.buffer,
                    m.row_start * self.local_heads * KV_A_DIM * 2,
                    n * self.local_heads * KV_A_DIM * 2,
                )?;
                let attn_out = slice_buf(
                    r.shared.attn_out.buffer,
                    m.row_start * self.local_heads * 512 * 2,
                    n * self.local_heads * 512 * 2,
                )?;
                let lse_out = slice_buf(
                    r.shared.lse_out.buffer,
                    m.row_start * self.local_heads * 4,
                    n * self.local_heads * 4,
                )?;
                r.device.run(|| unsafe {
                    if need_score {
                        let max_groups = seq_end / 4;
                        let tile_cap = (r.shared.idx_score_floats / max_groups.max(1)).max(1);
                        for tile_start in (0..n).step_by(tile_cap) {
                            let tile_rows = (n - tile_start).min(tile_cap);
                            let abs_row = m.row_start + tile_start;
                            let q_rot_ptr = r
                                .shared
                                .idx_q_rot
                                .buffer
                                .ptr
                                .cast::<u8>()
                                .wrapping_add(tile_start * IDX_HEADS * IDX_DIM * 2)
                                .cast();
                            let w_out_ptr = r
                                .shared
                                .idx_w_out
                                .buffer
                                .ptr
                                .cast::<u8>()
                                .wrapping_add(tile_start * IDX_HEADS * 4)
                                .cast();
                            let lim_ptr = self
                                .w
                                .idx_limits
                                .buffer
                                .ptr
                                .cast::<u8>()
                                .wrapping_add(abs_row * 4)
                                .cast();
                            let pos_ptr = self
                                .w
                                .positions_i32
                                .buffer
                                .ptr
                                .cast::<u8>()
                                .wrapping_add(abs_row * 4)
                                .cast();
                            let slot_ptr = r
                                .shared
                                .idx_cand_slots
                                .buffer
                                .ptr
                                .cast::<u8>()
                                .wrapping_add(tile_start * CANDIDATE_TOPK * 4)
                                .cast();
                            let len_ptr = r
                                .shared
                                .idx_cand_lens
                                .buffer
                                .ptr
                                .cast::<u8>()
                                .wrapping_add(tile_start * 4)
                                .cast();
                            // `table_stride = 0`: every row reads shared `staging.identity_pt[0..]`.
                            r.programs.indexer_score_groups.launch(
                                &[
                                    q_rot_ptr,
                                    w_out_ptr,
                                    self.staging.index.buffer.ptr,
                                    self.staging.identity_pt.buffer.ptr,
                                    lim_ptr,
                                    r.shared.idx_scores.buffer.ptr,
                                ],
                                &[
                                    Scalar::I32(tile_rows as i32),
                                    Scalar::I32(max_groups as i32),
                                    Scalar::I32(0),
                                ],
                                r.stream.raw,
                            )?;
                            r.programs.indexer_topk_expand.launch(
                                &[
                                    r.shared.idx_scores.buffer.ptr,
                                    pos_ptr,
                                    self.staging.identity_pt.buffer.ptr,
                                    slot_ptr,
                                    len_ptr,
                                ],
                                &[
                                    Scalar::I32(tile_rows as i32),
                                    Scalar::I32(max_groups as i32),
                                    Scalar::I32(0),
                                ],
                                r.stream.raw,
                            )?;
                            if self.capture_draft && tile_start + tile_rows == n {
                                let last_in_tile = tile_rows - 1;
                                let last_abs = m.row_start + n - 1;
                                let score_last = r
                                    .shared
                                    .idx_scores
                                    .buffer
                                    .ptr
                                    .cast::<u8>()
                                    .wrapping_add(last_in_tile * max_groups * 4)
                                    .cast();
                                let pos_last = self
                                    .w
                                    .positions_i32
                                    .buffer
                                    .ptr
                                    .cast::<u8>()
                                    .wrapping_add(last_abs * 4)
                                    .cast();
                                let lim_last = self
                                    .w
                                    .idx_limits
                                    .buffer
                                    .ptr
                                    .cast::<u8>()
                                    .wrapping_add(last_abs * 4)
                                    .cast();
                                let half_bytes = GROUP_TOPK * 4;
                                self.ctx_progs.indexer_scored_topk.launch(
                                    &[
                                        score_last,
                                        pos_last,
                                        lim_last,
                                        self.ex_buf.scores,
                                        self.ex_buf.indices,
                                    ],
                                    &[
                                        Scalar::I32(1),
                                        Scalar::I32(max_groups as i32),
                                        Scalar::I32(1),
                                        Scalar::I32(0),
                                    ],
                                    r.stream.raw,
                                )?;
                                let dst_s_hi = CuteafdDeviceBuffer {
                                    ptr: self.ex_buf.scores.cast::<u8>().wrapping_add(half_bytes).cast(),
                                    bytes: half_bytes,
                                    device_id: r.device.id,
                                    flags: 0,
                                };
                                let dst_i_hi = CuteafdDeviceBuffer {
                                    ptr: self.ex_buf.indices.cast::<u8>().wrapping_add(half_bytes).cast(),
                                    bytes: half_bytes,
                                    device_id: r.device.id,
                                    flags: 0,
                                };
                                r.device.library.copy_d2d_async(
                                    dst_s_hi,
                                    self.staging.empty_cand_scores.buffer,
                                    half_bytes,
                                    r.stream.raw,
                                )?;
                                r.device.library.copy_d2d_async(
                                    dst_i_hi,
                                    self.staging.empty_cand_indices.buffer,
                                    half_bytes,
                                    r.stream.raw,
                                )?;
                            }
                        }
                    } else {
                        let pos_ptr = self
                            .w
                            .positions_i32
                            .buffer
                            .ptr
                            .cast::<u8>()
                            .wrapping_add(m.row_start * 4)
                            .cast();
                        r.programs.indexer_topk_expand.launch(
                            &[
                                r.shared.idx_scores.buffer.ptr,
                                pos_ptr,
                                self.staging.identity_pt.buffer.ptr,
                                r.shared.idx_cand_slots.buffer.ptr,
                                r.shared.idx_cand_lens.buffer.ptr,
                            ],
                            &[Scalar::I32(n as i32), Scalar::I32(1), Scalar::I32(0)],
                            r.stream.raw,
                        )?;
                    }
                    r.programs.mla_dsa_decode.launch(
                        &[
                            query.ptr,
                            self.staging.kv.buffer.ptr,
                            r.shared.idx_cand_slots.buffer.ptr,
                            r.shared.idx_cand_lens.buffer.ptr,
                            self.w.dsa_cu_seqlens.buffer.ptr,
                            attn_out.ptr,
                            lse_out.ptr,
                            r.shared.attn_scratch.buffer.ptr,
                        ],
                        &[
                            Scalar::I32(n as i32),
                            Scalar::I32(n as i32),
                            Scalar::I64(CANDIDATE_TOPK as i64),
                            Scalar::I32(1),
                        ],
                        r.stream.raw,
                    )?;
                    if self.capture_draft {
                        // Emit parity-split physical DFly2 recall slots for the member's last row
                        // after `mla_dsa_decode` has consumed `idx_cand_slots`/`idx_cand_lens`.
                        let last_abs = m.row_start + n - 1;
                        let pos_last = self
                            .w
                            .positions_i32
                            .buffer
                            .ptr
                            .cast::<u8>()
                            .wrapping_add(last_abs * 4)
                            .cast();
                        let pt_ptr = self
                            .w
                            .dsa_page_table
                            .buffer
                            .ptr
                            .cast::<u8>()
                            .wrapping_add(self.member_idx * self.ctx_pt_stride * 4)
                            .cast();
                        let dst_draft = self
                            .ctx
                            .draft_slots
                            .buffer
                            .ptr
                            .cast::<u8>()
                            .wrapping_add(self.member_idx * CANDIDATE_TOPK * 4)
                            .cast();
                        self.ctx_progs.indexer_merge_expand_owned.launch(
                            &[
                                self.ex_buf.scores,
                                self.ex_buf.indices,
                                pos_last,
                                pt_ptr,
                                r.shared.idx_cand_slots.buffer.ptr,
                                r.shared.idx_cand_lens.buffer.ptr,
                                dst_draft,
                            ],
                            &[
                                Scalar::I32(1),
                                Scalar::I32(self.ctx_pt_stride as i32),
                                Scalar::I32(self.rank as i32),
                                Scalar::I32(1),
                            ],
                            r.stream.raw,
                        )?;
                    }
                    Ok(())
                })
            }

            fn commit_blocks(&mut self) -> Result<()> {
                let counts = self.plan.commit_counts[self.rank];
                let member_base =
                    self.member_idx * CONTEXT_COMMIT_PLANES * 3 * self.commit_limit * 8;
                let list = |plane: usize, part: usize| -> Result<*const std::ffi::c_void> {
                    let off = member_base + (plane * 3 + part) * self.commit_limit * 8;
                    Ok(slice_buf(self.commit_buf, off, counts[plane].max(1) * 8)?
                        .ptr
                        .cast_const())
                };
                self.r.device.run(|| unsafe {
                    if counts[0] > 0 {
                        self.r.device.library.cuda_kv_cache_write_blocks_async(
                            self.staging.kv.buffer.ptr,
                            self.kv_pools[self.rank].ptr,
                            list(0, 0)?,
                            list(0, 1)?,
                            list(0, 2)?,
                            counts[0],
                            self.r.stream.raw,
                        )?;
                    }
                    if counts[1] > 0 {
                        self.r.device.library.cuda_kv_cache_write_blocks_async(
                            self.staging.index.buffer.ptr,
                            self.idx_pools[self.rank].ptr,
                            list(1, 0)?,
                            list(1, 1)?,
                            list(1, 2)?,
                            counts[1],
                            self.r.stream.raw,
                        )?;
                    }
                    Ok(())
                })
            }
        }

        let mut all = Vec::with_capacity(2 * num_members);
        for rank in 0..2 {
            let r = &self.ranks[rank];
            let ctx_progs = r
                .programs
                .context
                .as_ref()
                .context("Hy4-flash ContextSplit programs missing")?;
            let ctx = r
                .shared
                .ctx
                .as_ref()
                .context("Hy4-flash ContextSplit scratch missing")?;
            let staging = r
                .context_staging
                .as_ref()
                .context("Hy4-flash ContextSplit staging missing")?;
            let w = &r.waves[wave_slot];
            let gather_buf = w
                .ctx_gather_tables
                .as_ref()
                .context("Hy4-flash wave missing ctx_gather_tables")?
                .buffer;
            let commit_buf = w
                .ctx_commit_tables
                .as_ref()
                .context("Hy4-flash wave missing ctx_commit_tables")?
                .buffer;
            let ex_buf = ctx_ex.buffers(rank, 0)?;

            for (member_idx, m) in batch.members.iter().enumerate() {
                let plan = m
                    .gathered
                    .context("Hy4-flash gathered prefill member missing plan")?;
                ensure!(
                    (m.pos_start + m.row_len).div_ceil(PAGE_ROWS) <= staging.pages,
                    "Hy4-flash gathered prefill extent {} exceeds staging pages {}",
                    m.pos_start + m.row_len,
                    staging.pages
                );
                let bindings = Bindings {
                    r,
                    ctx_progs,
                    ctx,
                    staging,
                    w,
                    gather_buf,
                    commit_buf,
                    ex_buf,
                    kv_pools,
                    idx_pools,
                    p,
                    layer,
                    dsa_idx,
                    rank,
                    local_heads,
                    rows,
                    groups_per_page,
                    ctx_pt_stride: batch.ctx_pt_stride,
                    gather_half,
                    commit_limit,
                    member_idx,
                    is_last_member: member_idx + 1 == num_members,
                    capture_draft,
                    m,
                    plan,
                    wave_slot,
                    bms: self.bms.as_deref().map(|ranks| (ranks, kv_rec_bytes, kv_page_bytes)),
                };
                all.push(bindings);
            }
        }
        match self.bms.as_deref().filter(|bms| bms.split()) {
            // A BMS member in phases: both ranks gather it (each marking its gathers), then each
            // produces, attends and commits; a seam owner's commit waits for its peer's gather (#483).
            Some(_) => for member in 0..num_members {
                for rank in 0..2 {
                    let bindings = &mut all[rank * num_members + member];
                    for owner in 0..2 { bindings.gather(owner)?; }
                    bindings.r.bms.as_ref().context("Hy4-flash BMS rank without its BMS state")?.rank.finish_gather()?;
                }
                for rank in 0..2 {
                    let bindings = &mut all[rank * num_members + member];
                    bindings.produce()?;
                    bindings.attention()?;
                    bindings.commit()?;
                    bindings.output()?;
                }
            },
            None => for bindings in &mut all { gathered_prefill_with(bindings)?; },
        }
        Ok(())
    }

    /// Capture DFly2 dual parity recall after `PEER_SLOT_ATTN` has synchronized both GPUs'
    /// `ctx.draft_slots` from gathered ContextSplit prefill.
    fn capture_draft_recall_gathered(&self, layer: usize, batch: &ActiveBatch) -> Result<()> {
        let Some(draft) = self.draft.as_ref().filter(|d| d.captures_layer(layer)) else {
            return Ok(());
        };
        let row_bytes = CANDIDATE_TOPK * 4;
        for rank in 0..draft.tp() {
            let peer = 1 - rank;
            let r = &self.ranks[rank];
            let own_ctx = r
                .shared
                .ctx
                .as_ref()
                .context("Hy4-flash ContextSplit scratch missing")?;
            let peer_ctx = self.ranks[peer]
                .shared
                .ctx
                .as_ref()
                .context("Hy4-flash peer ContextSplit scratch missing")?;
            r.device.run(|| {
                for (member_idx, m) in batch.members.iter().enumerate() {
                    let own_slots = slice_buf(own_ctx.draft_slots.buffer, member_idx * row_bytes, row_bytes)?;
                    let peer_slots = slice_buf(peer_ctx.draft_slots.buffer, member_idx * row_bytes, row_bytes)?;
                    draft.capture_recall(rank, false, m.slot, layer, own_slots, &r.stream)?;
                    draft.capture_recall_peer(rank, false, m.slot, layer, peer_slots, &r.stream)?;
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    /// 2-GPU ContextSplit DSA body after `DsaPre` has written parity-owned KV rows,
    /// absorbed each rank's 16-head query half, and projected `idx_tk`.
    /// Runs group pooling, query exchange, scored top-k + candidate exchange + owned merge,
    /// dual `h0`+`h16` partials on both ranks, partial exchange, optional DFly2 dual recall
    /// capture, `lse_combine2(heads=16, has_sink=True)`, sink-free `mla_gate_uv_dsa`, and `o_proj`.
    fn run_dsa_context_split_body(
        &self,
        layer: usize,
        dsa_idx: usize,
        p: &str,
        batch: &mut ActiveBatch,
    ) -> Result<()> {
        let ctx_ex = self
            .context_exchange
            .as_ref()
            .context("Hy4 ContextSplit missing ContextExchange")?;
        let wave_slot = batch.wave_slot;
        let rows = batch.rows;
        let ctx_pt_stride = batch.ctx_pt_stride;
        let ip = format!("{p}.self_attn.compressed_indexer");
        let kv_caches = [
            self.ranks[0].cache.dsa_kv_layer(dsa_idx)?,
            self.ranks[1].cache.dsa_kv_layer(dsa_idx)?,
        ];
        let idx_caches = [
            self.ranks[0].cache.dsa_index_layer(dsa_idx)?,
            self.ranks[1].cache.dsa_index_layer(dsa_idx)?,
        ];

        // 1. Pool completed 4-token groups into each rank's parity-owned `dsa_index` (skips slot < 0).
        for (rank, r) in self.ranks.iter().enumerate() {
            let w = &r.waves[wave_slot];
            let idx_cache = idx_caches[rank];
            let inv_freq = r.weights.inv_freq_dsa.buffer.ptr;
            // SAFETY: key scratch, provisional keys and parity group cache stay owned through stream drain.
            r.device.run(|| unsafe {
                if self.verifying {
                    let keys = self.verify_keys.as_ref().context("Hy4 missing provisional keys")?;
                    let dst = slice_buf(keys[rank].buffer, dsa_idx * self.decode_rows * IDX_KEY_BYTES, rows * IDX_KEY_BYTES)?;
                    r.device.library.copy_d2d_async(dst, r.shared.idx_tk.buffer, dst.bytes, r.stream.raw)?;
                }
                let mut batch_groups = 0usize;
                for m in &batch.members {
                    let pending = r.cache.pending_counts.borrow()[m.slot][dsa_idx];
                    ensure!(
                        pending == m.pos_start % 4,
                        "Hy4 DSA layer {layer} slot {} pending count {pending} != {}",
                        m.slot,
                        m.pos_start % 4
                    );
                    let total_avail = pending + m.row_len;
                    let complete = total_avail / 4;
                    let new_pending = total_avail % 4;
                    let pending_buf = r.cache.pending_key_slot(m.slot, dsa_idx)?;
                    let tok_src_base = m.row_start * IDX_DIM * 2;
                    if complete > 0 {
                        let group_dst_off = batch_groups * 4 * IDX_DIM * 2;
                        if pending > 0 {
                            let dst_p = CuteafdDeviceBuffer {
                                ptr: r.shared.idx_group_tok.buffer.ptr.cast::<u8>().wrapping_add(group_dst_off).cast(),
                                bytes: pending * IDX_DIM * 2,
                                ..r.shared.idx_group_tok.buffer
                            };
                            r.device.library.copy_d2d_async(dst_p, pending_buf, pending * IDX_DIM * 2, r.stream.raw)?;
                        }
                        let copy_from_cur = complete * 4 - pending;
                        let dst_cur = CuteafdDeviceBuffer {
                            ptr: r.shared.idx_group_tok.buffer.ptr.cast::<u8>().wrapping_add(group_dst_off + pending * IDX_DIM * 2).cast(),
                            bytes: copy_from_cur * IDX_DIM * 2,
                            ..r.shared.idx_group_tok.buffer
                        };
                        let src_cur = CuteafdDeviceBuffer {
                            ptr: r.shared.idx_tk.buffer.ptr.cast::<u8>().wrapping_add(tok_src_base).cast(),
                            bytes: copy_from_cur * IDX_DIM * 2,
                            ..r.shared.idx_tk.buffer
                        };
                        r.device.library.copy_d2d_async(dst_cur, src_cur, copy_from_cur * IDX_DIM * 2, r.stream.raw)?;
                        batch_groups += complete;
                    }
                    if !self.verifying && new_pending > 0 {
                        if complete == 0 {
                            let dst = CuteafdDeviceBuffer {
                                ptr: pending_buf.ptr.cast::<u8>().wrapping_add(pending * IDX_DIM * 2).cast(),
                                bytes: m.row_len * IDX_DIM * 2,
                                ..pending_buf
                            };
                            let src = CuteafdDeviceBuffer {
                                ptr: r.shared.idx_tk.buffer.ptr.cast::<u8>().wrapping_add(tok_src_base).cast(),
                                bytes: m.row_len * IDX_DIM * 2,
                                ..r.shared.idx_tk.buffer
                            };
                            r.device.library.copy_d2d_async(dst, src, m.row_len * IDX_DIM * 2, r.stream.raw)?;
                        } else {
                            let tail_off = tok_src_base + (complete * 4 - pending) * IDX_DIM * 2;
                            let src = CuteafdDeviceBuffer {
                                ptr: r.shared.idx_tk.buffer.ptr.cast::<u8>().wrapping_add(tail_off).cast(),
                                bytes: new_pending * IDX_DIM * 2,
                                ..r.shared.idx_tk.buffer
                            };
                            r.device.library.copy_d2d_async(pending_buf, src, new_pending * IDX_DIM * 2, r.stream.raw)?;
                        }
                    }
                    if !self.verifying {
                        r.cache.pending_counts.borrow_mut()[m.slot][dsa_idx] = new_pending;
                    }
                }
                if batch_groups > 0 {
                    r.programs.indexer_pool_group.launch(
                        &[
                            r.shared.idx_group_tok.buffer.ptr,
                            r.weights.weight(&format!("{ip}.key_value_projection"))?.ptr,
                            r.weights.weight(&format!("{ip}.key_gate_projection"))?.ptr,
                            r.weights.buf(&format!("{ip}.intra_group_ape"))?.ptr,
                            r.weights.buf(&format!("{ip}.key_norm.weight"))?.ptr,
                            w.idx_group_pos.buffer.ptr,
                            w.idx_group_slots.buffer.ptr,
                            inv_freq,
                            idx_cache.ptr,
                        ],
                        &[Scalar::I32(batch_groups as i32)],
                        r.stream.raw,
                    )?;
                }
                Ok(())
            })?;
        }

        // 2. Indexer query projection + RoPE when any row exceeds 2048 tokens.
        // Runs eagerly (3 kernels) between eager group-pool and ContextExchange hops so
        // Blackwell graph-entry/exit bubbles do not outweigh its launch savings.
        let need_score = batch.max_seq_end > CANDIDATE_TOPK;
        if need_score {
            for r in &self.ranks {
                r.device.run(|| r.dsa_index_q(p, wave_slot, rows))?;
            }
        }

        let write_draft = i32::from(self.draft.as_ref().is_some_and(|d| d.captures_layer(layer)));
        let query_half_bytes = 16 * KV_A_DIM * 2;
        let ctx_chunk = self.decode_rows;

        // 3. Chunked ContextSplit exchange + dual partials + combine (decode/verify;
        // prefill uses `run_dsa_gathered_prefill`).
        for chunk_start in (0..rows).step_by(ctx_chunk) {
            let c_rows = (rows - chunk_start).min(ctx_chunk);
            let slot = if batch.graphed {
                context::slot(dsa_idx, 0)
            } else {
                let s = batch.ctx_slot_counter % 2;
                batch.ctx_slot_counter += 1;
                s
            };

            // (a) Query exchange: each rank pushes its 16-head absorbed query half -> assembled [c_rows, 32, 576].
            for rank in 0..2 {
                let q_ptr = self.ranks[rank]
                    .shared
                    .query
                    .buffer
                    .ptr
                    .cast::<u8>()
                    .wrapping_add(chunk_start * query_half_bytes)
                    .cast();
                ctx_ex.push_query(rank, slot, q_ptr, query_half_bytes, c_rows)?;
            }
            let assembled_q = [ctx_ex.wait_query(0, slot)?, ctx_ex.wait_query(1, slot)?];

            // (b) Scored top-511 candidates + candidate exchange (skipped when max_seq_end <= 2048).
            let (cand_s, cand_i) = if need_score {
                for rank in 0..2 {
                    let r = &self.ranks[rank];
                    let ctx_progs = r.programs.context.as_ref().context("Hy4 ContextSplit programs missing")?;
                    let ctx = r.shared.ctx.as_ref().context("Hy4 ContextSplit scratch missing")?;
                    let w = &r.waves[wave_slot];
                    let max_lg = local_complete_groups(batch.max_seq_end.saturating_sub(1), rank).max(1);
                    let tile_cap = (r.shared.idx_score_floats / max_lg).max(1);
                    // SAFETY: all operand slices lie inside admitted rank/wave arenas.
                    r.device.run(|| unsafe {
                        for sub in (0..c_rows).step_by(tile_cap) {
                            let t_rows = (c_rows - sub).min(tile_cap);
                            let abs_row = chunk_start + sub;
                            let q_rot_ptr = r.shared.idx_q_rot.buffer.ptr.cast::<u8>().wrapping_add(abs_row * IDX_HEADS * IDX_DIM * 2).cast();
                            let w_out_ptr = r.shared.idx_w_out.buffer.ptr.cast::<u8>().wrapping_add(abs_row * IDX_HEADS * 4).cast();
                            let pt_ptr = w.dsa_page_table.buffer.ptr.cast::<u8>().wrapping_add(abs_row * ctx_pt_stride * 4).cast();
                            let lim_ptr = w.idx_limits.buffer.ptr.cast::<u8>().wrapping_add(abs_row * 4).cast();
                            let pos_ptr = w.positions_i32.buffer.ptr.cast::<u8>().wrapping_add(abs_row * 4).cast();
                            let cs_ptr = ctx.cand_scores.buffer.ptr.cast::<u8>().wrapping_add(sub * GROUP_TOPK * 4).cast();
                            let ci_ptr = ctx.cand_indices.buffer.ptr.cast::<u8>().wrapping_add(sub * GROUP_TOPK * 4).cast();
                            r.programs.indexer_score_groups.launch(
                                &[q_rot_ptr, w_out_ptr, idx_caches[rank].ptr, pt_ptr, lim_ptr, r.shared.idx_scores.buffer.ptr],
                                &[Scalar::I32(t_rows as i32), Scalar::I32(max_lg as i32), Scalar::I32(ctx_pt_stride as i32)],
                                r.stream.raw,
                            )?;
                            ctx_progs.indexer_scored_topk.launch(
                                &[r.shared.idx_scores.buffer.ptr, pos_ptr, lim_ptr, cs_ptr, ci_ptr],
                                &[
                                    Scalar::I32(t_rows as i32),
                                    Scalar::I32(max_lg as i32),
                                    Scalar::I32(2),
                                    Scalar::I32(rank as i32),
                                ],
                                r.stream.raw,
                            )?;
                        }
                        Ok(())
                    })?;
                    ctx_ex.push_candidates(
                        rank,
                        slot,
                        ctx.cand_scores.buffer.ptr,
                        ctx.cand_indices.buffer.ptr,
                        c_rows,
                    )?;
                }
                let (s0, i0) = ctx_ex.wait_candidates(0, slot)?;
                let (s1, i1) = ctx_ex.wait_candidates(1, slot)?;
                ([s0, s1], [i0, i1])
            } else {
                let b0 = ctx_ex.buffers(0, slot)?;
                let b1 = ctx_ex.buffers(1, slot)?;
                ([b0.scores, b1.scores], [b0.indices, b1.indices])
            };

            // (c) Bitonic merge + owned slot expansion (plus sparse global draft_slots when tapped).
            for rank in 0..2 {
                let r = &self.ranks[rank];
                let ctx_progs = r.programs.context.as_ref().context("Hy4 ContextSplit programs missing")?;
                let ctx = r.shared.ctx.as_ref().context("Hy4 ContextSplit scratch missing")?;
                let w = &r.waves[wave_slot];
                let pos_ptr = w.positions_i32.buffer.ptr.cast::<u8>().wrapping_add(chunk_start * 4).cast();
                let pt_ptr = w.dsa_page_table.buffer.ptr.cast::<u8>().wrapping_add(chunk_start * ctx_pt_stride * 4).cast();
                // SAFETY: ContextExchange::wait_candidates ordered cand_s/cand_i; outputs live in rank scratch.
                r.device.run(|| unsafe {
                    ctx_progs.indexer_merge_expand_owned.launch(
                        &[
                            cand_s[rank],
                            cand_i[rank],
                            pos_ptr,
                            pt_ptr,
                            r.shared.idx_cand_slots.buffer.ptr,
                            r.shared.idx_cand_lens.buffer.ptr,
                            ctx.draft_slots.buffer.ptr,
                        ],
                        &[
                            Scalar::I32(c_rows as i32),
                            Scalar::I32(ctx_pt_stride as i32),
                            Scalar::I32(rank as i32),
                            Scalar::I32(write_draft),
                        ],
                        r.stream.raw,
                    )
                })?;
            }

            // (d) Dual h0 + h16 partials over each rank's parity-owned local pages (32 heads total/rank).
            // Runs eagerly (4 kernels) between ContextExchange hops to avoid per-graph entry/exit bubbles.
            for rank in 0..2 {
                let r = &self.ranks[rank];
                let q_ptr = assembled_q[rank];
                let kv_buf = kv_caches[rank];
                let decode_attn = batch.decode_attention;
                r.device.run(|| r.dsa_attn_context_partials(rank, q_ptr, kv_buf, wave_slot, c_rows, decode_attn))?;
            }

            // (e) Partial exchange: push peer's 16-head partial + base-2 LSE, wait for our 16-head partial.
            for rank in 0..2 {
                let ctx = self.ranks[rank].shared.ctx.as_ref().context("Hy4 ContextSplit scratch missing")?;
                ctx_ex.push_partial(
                    rank,
                    slot,
                    ctx.partial_peer.buffer.ptr,
                    ctx.lse_peer.buffer.ptr,
                    c_rows,
                )?;
            }
            let (recv_p0, recv_l0) = ctx_ex.wait_partial(0, slot)?;
            let (recv_p1, recv_l1) = ctx_ex.wait_partial(1, slot)?;
            let recv_p = [recv_p0, recv_p1];
            let recv_l = [recv_l0, recv_l1];

            // (f) DFly2 dual recall capture on participating drafter ranks: wait_partial(rank, slot)
            // guarantees the peer's merge_expand_owned already populated its ctx.draft_slots.
            if write_draft != 0 {
                if let Some(draft) = &self.draft {
                    let ctx0 = self.ranks[0].shared.ctx.as_ref().context("Hy4 rank 0 ContextSplit scratch missing")?;
                    let ctx1 = self.ranks[1].shared.ctx.as_ref().context("Hy4 rank 1 ContextSplit scratch missing")?;
                    let chunk_end = chunk_start + c_rows;
                    for rank in 0..draft.tp() {
                        let r = &self.ranks[rank];
                        let (local_ctx, peer_ctx) = if rank == 0 { (ctx0, ctx1) } else { (ctx1, ctx0) };
                        r.device.run(|| {
                            for member in &batch.members {
                                let end = member.row_start + member.row_len;
                                let start = if self.verifying { member.row_start } else { end - 1 };
                                for row in start.max(chunk_start)..end.min(chunk_end) {
                                    let local_row = row - chunk_start;
                                    let dst_row = if self.verifying { row } else { member.slot };
                                    let src_local = slice_buf(local_ctx.draft_slots.buffer, local_row * CANDIDATE_TOPK * 4, CANDIDATE_TOPK * 4)?;
                                    let src_peer = slice_buf(peer_ctx.draft_slots.buffer, local_row * CANDIDATE_TOPK * 4, CANDIDATE_TOPK * 4)?;
                                    draft.capture_recall(rank, self.verifying, dst_row, layer, src_local, &r.stream)?;
                                    draft.capture_recall_peer(rank, self.verifying, dst_row, layer, src_peer, &r.stream)?;
                                }
                            }
                            Ok(())
                        })?;
                    }
                }
            }

            // (g) Combine GPU0-then-GPU1 partials with natural-log sink; stays eager (6 kernels total
            // with gate_uv + o_proj) between ContextExchange::wait_partial and PeerExchange::push_signal.
            for rank in 0..2 {
                let r = &self.ranks[rank];
                let rp = recv_p[rank];
                let rl = recv_l[rank];
                r.device.run(|| r.dsa_context_combine(rank, p, rp, rl, chunk_start, c_rows))?;
            }
        }

        let phase = StepPhase::from_decode(batch.decode_attention);
        for r in &self.ranks {
            r.device.run(|| r.dsa_context_gate_uv_o(p, layer, 16, rows, phase))?;
        }
        Ok(())
    }

    /// Run Engram (when present) + attention iHC pre + absorbed MLA + indexer/SWA + sink/gate/UV
    /// + o_proj + TP2 reduce + post_proj_norm + fused iHC post/pre for `layer`.
    /// On TP1 graphed local-FFN layers (`batch.graphed && gpus == 1 && local_ffn_route`),
    /// fuses the rank-local FFN + post-FFN iHC into the same section graph and marks `batch.ffn_fused_layer`.
    fn run_layer_attention(&mut self, layer: usize, batch: &mut ActiveBatch, local_ffn_route: bool) -> Result<()> {
        let p = format!("model.layers.{layer}");
        let is_sparse = self.cfg.sparse_layer[layer];
        let is_dense = self.cfg.dense_layer[layer];
        let attn = self.cfg.attention(layer);
        let active = target_ranks(self.modes[layer]);
        let gpus = active.len();
        if self.whole_pair {
            ensure!(!batch.graphed && !batch.prewarm && !batch.can_defer_ffn,
                "Hy4 Layers requires eager owner-local layer completion");
            if batch.residual_rank != active.start {
                self.move_residual(batch, active.start)?;
                batch.residual_rank = active.start;
            }
        }
        let mut ordinals = self.ranks[active.clone()].iter().map(|rank| {
            let layers = &rank.cache.layers;
            if is_sparse { layers.dsa_index(layer) } else { layers.swa_index(layer) }
        });
        let local_index = ordinals.next().context("missing Hy4-flash rank")??;
        for index in ordinals {
            ensure!(index? == local_index, "inconsistent Hy4-flash layer {layer} ordinal");
        }
        let local_heads = attn.heads / gpus;
        let rows = batch.rows;
        let use_a = batch.use_a;
        let engram_slot = self.engram_index_of.get(&layer).copied();
        let wave_slot = batch.wave_slot;

        // (A) Engram host-to-device staging (always eager outside graph capture: variable lease ptr + TP2 P2P).
        if !batch.prewarm {
            if let Some(slot) = engram_slot {
                let (mut lease, raw_bytes, masked_bytes) = batch.engram_wave.take_layer(layer)?;
                {
                    let r0 = &mut self.ranks[0];
                    let result = r0.device.run(|| {
                        let pinned = lease.slot_mut().context("empty Hy4 Engram lease")?;
                        // SAFETY: pinned staging lease stays retained through copied_on; rank-0
                        // engram_raw[slot] and engram_masked[slot] are consumed in r0.stream order.
                        let copied = unsafe {
                            enqueue_table_h2d(
                                r0.device.library,
                                pinned.bytes.buffer(),
                                &[
                                    CopyPlane {
                                        destination: r0.waves[wave_slot].engram_raw[slot].buffer,
                                        offset: 0,
                                        bytes: raw_bytes,
                                    },
                                    CopyPlane {
                                        destination: r0.waves[wave_slot].engram_masked[slot].buffer,
                                        offset: raw_bytes,
                                        bytes: masked_bytes,
                                    },
                                ],
                                r0.stream.raw,
                            )
                        };
                        // SAFETY: r0.stream contains all reads from this pinned source.
                        let fenced = unsafe { pinned.bytes.copied_on(r0.stream.raw) };
                        batch.engram_wave.retain_copy(lease);
                        if copied.is_err() || fenced.is_err() {
                            if r0.stream.drain().is_err() {
                                r0.device.library.quarantine_module_after_failed_drain();
                            }
                        }
                        copied?;
                        fenced?;
                        Ok(())
                    });
                    result?;
                }
                if active.contains(&1) {
                    if self.whole_pair {
                        self.release_peer_destination(0)?;
                    }
                    let aligned_masked = masked_bytes.div_ceil(16) * 16;
                    self.peer_push_two_planes(
                        0,
                        DIRECT,
                        (
                            self.ranks[1].waves[wave_slot].engram_raw[slot].buffer.ptr,
                            self.ranks[0].waves[wave_slot].engram_raw[slot].buffer.ptr,
                            raw_bytes,
                        ),
                        (
                            self.ranks[1].waves[wave_slot].engram_masked[slot].buffer.ptr,
                            self.ranks[0].waves[wave_slot].engram_masked[slot].buffer.ptr,
                            aligned_masked,
                        ),
                    )?;
                    self.peer_exchange()?.wait(1, DIRECT)?;
                }
            }
        }

        // Eager indexer group-pool + score/topk helper shared by graphed & eager DSA paths.
        let run_dsa_indexer_eager = |r: &RankRuntime<'a>,
                                     dsa_idx: usize,
                                     max_groups: usize,
                                     pt_stride: usize,
                                     skip_index_q: bool|
         -> Result<()> {
            let w = &r.waves[wave_slot];
            let idx_cache = r.cache.dsa_index_layer(dsa_idx)?;
            let ip = format!("{p}.self_attn.compressed_indexer");
            let inv_freq = r.weights.inv_freq_dsa.buffer.ptr;
            // SAFETY: key scratch, provisional keys and the packed group's cache
            // entries all remain owned across the stream's writes.
            r.device.run(|| unsafe {
                if self.verifying {
                    let keys = self.verify_keys.as_ref().context("Hy4 missing provisional keys")?;
                    let rank = usize::from(r.device.id != self.ranks[0].device.id);
                    let dst = slice_buf(keys[rank].buffer, dsa_idx * self.decode_rows * IDX_KEY_BYTES, rows * IDX_KEY_BYTES)?;
                    r.device.library.copy_d2d_async(dst, r.shared.idx_tk.buffer, dst.bytes, r.stream.raw)?;
                }
                let mut batch_groups = 0usize;
                for m in &batch.members {
                    let pending = r.cache.pending_counts.borrow()[m.slot][dsa_idx];
                    ensure!(
                        pending == m.pos_start % 4,
                        "Hy4 DSA layer {layer} slot {} pending count {pending} != {}",
                        m.slot,
                        m.pos_start % 4
                    );
                    let total_avail = pending + m.row_len;
                    let complete = total_avail / 4;
                    let new_pending = total_avail % 4;
                    let pending_buf = r.cache.pending_key_slot(m.slot, dsa_idx)?;
                    let tok_src_base = m.row_start * IDX_DIM * 2;
                    if complete > 0 {
                        let group_dst_off = batch_groups * 4 * IDX_DIM * 2;
                        if pending > 0 {
                            let dst_p = CuteafdDeviceBuffer {
                                ptr: r.shared.idx_group_tok.buffer.ptr.cast::<u8>().wrapping_add(group_dst_off).cast(),
                                bytes: pending * IDX_DIM * 2,
                                ..r.shared.idx_group_tok.buffer
                            };
                            r.device.library.copy_d2d_async(dst_p, pending_buf, pending * IDX_DIM * 2, r.stream.raw)?;
                        }
                        let copy_from_cur = complete * 4 - pending;
                        let dst_cur = CuteafdDeviceBuffer {
                            ptr: r.shared.idx_group_tok.buffer.ptr.cast::<u8>().wrapping_add(group_dst_off + pending * IDX_DIM * 2).cast(),
                            bytes: copy_from_cur * IDX_DIM * 2,
                            ..r.shared.idx_group_tok.buffer
                        };
                        let src_cur = CuteafdDeviceBuffer {
                            ptr: r.shared.idx_tk.buffer.ptr.cast::<u8>().wrapping_add(tok_src_base).cast(),
                            bytes: copy_from_cur * IDX_DIM * 2,
                            ..r.shared.idx_tk.buffer
                        };
                        r.device.library.copy_d2d_async(dst_cur, src_cur, copy_from_cur * IDX_DIM * 2, r.stream.raw)?;
                        batch_groups += complete;
                    }
                    if !self.verifying && new_pending > 0 {
                        if complete == 0 {
                            let dst = CuteafdDeviceBuffer {
                                ptr: pending_buf.ptr.cast::<u8>().wrapping_add(pending * IDX_DIM * 2).cast(),
                                bytes: m.row_len * IDX_DIM * 2,
                                ..pending_buf
                            };
                            let src = CuteafdDeviceBuffer {
                                ptr: r.shared.idx_tk.buffer.ptr.cast::<u8>().wrapping_add(tok_src_base).cast(),
                                bytes: m.row_len * IDX_DIM * 2,
                                ..r.shared.idx_tk.buffer
                            };
                            r.device.library.copy_d2d_async(dst, src, m.row_len * IDX_DIM * 2, r.stream.raw)?;
                        } else {
                            let tail_off = tok_src_base + (complete * 4 - pending) * IDX_DIM * 2;
                            let src = CuteafdDeviceBuffer {
                                ptr: r.shared.idx_tk.buffer.ptr.cast::<u8>().wrapping_add(tail_off).cast(),
                                bytes: new_pending * IDX_DIM * 2,
                                ..r.shared.idx_tk.buffer
                            };
                            r.device.library.copy_d2d_async(pending_buf, src, new_pending * IDX_DIM * 2, r.stream.raw)?;
                        }
                    }
                    if !self.verifying {
                        r.cache.pending_counts.borrow_mut()[m.slot][dsa_idx] = new_pending;
                    }
                }
                if batch_groups > 0 {
                    r.programs.indexer_pool_group.launch(
                        &[
                            r.shared.idx_group_tok.buffer.ptr,
                            r.weights.weight(&format!("{ip}.key_value_projection"))?.ptr,
                            r.weights.weight(&format!("{ip}.key_gate_projection"))?.ptr,
                            r.weights.buf(&format!("{ip}.intra_group_ape"))?.ptr,
                            r.weights.buf(&format!("{ip}.key_norm.weight"))?.ptr,
                            w.idx_group_pos.buffer.ptr,
                            w.idx_group_slots.buffer.ptr,
                            inv_freq,
                            idx_cache.ptr,
                        ],
                        &[Scalar::I32(batch_groups as i32)],
                        r.stream.raw,
                    )?;
                }
                Ok(())
            })?;

            if batch.max_seq_end > CANDIDATE_TOPK && max_groups > 0 {
                if !skip_index_q {
                    r.device.run(|| r.dsa_index_q(&p, wave_slot, rows))?;
                }
                r.device.run(|| unsafe {
                    let tile_cap = (r.shared.idx_score_floats / max_groups).max(1);
                    for row_start in (0..rows).step_by(tile_cap) {
                        let tile_rows = (rows - row_start).min(tile_cap);
                        let q_rot_ptr = r.shared.idx_q_rot.buffer.ptr.cast::<u8>().wrapping_add(row_start * IDX_HEADS * IDX_DIM * 2).cast();
                        let w_out_ptr = r.shared.idx_w_out.buffer.ptr.cast::<u8>().wrapping_add(row_start * IDX_HEADS * 4).cast();
                        let pt_ptr = w.dsa_page_table.buffer.ptr.cast::<u8>().wrapping_add(row_start * pt_stride * 4).cast();
                        let lim_ptr = w.idx_limits.buffer.ptr.cast::<u8>().wrapping_add(row_start * 4).cast();
                        let pos_ptr = w.positions_i32.buffer.ptr.cast::<u8>().wrapping_add(row_start * 4).cast();
                        let cand_ptr = r.shared.idx_cand_slots.buffer.ptr.cast::<u8>().wrapping_add(row_start * CANDIDATE_TOPK * 4).cast();
                        let len_ptr = r.shared.idx_cand_lens.buffer.ptr.cast::<u8>().wrapping_add(row_start * 4).cast();
                        r.programs.indexer_score_groups.launch(
                            &[
                                q_rot_ptr,
                                w_out_ptr,
                                idx_cache.ptr,
                                pt_ptr,
                                lim_ptr,
                                r.shared.idx_scores.buffer.ptr,
                            ],
                            &[Scalar::I32(tile_rows as i32), Scalar::I32(max_groups as i32), Scalar::I32(pt_stride as i32)],
                            r.stream.raw,
                        )?;
                        r.programs.indexer_topk_expand.launch(
                            &[
                                r.shared.idx_scores.buffer.ptr,
                                pos_ptr,
                                pt_ptr,
                                cand_ptr,
                                len_ptr,
                            ],
                            &[Scalar::I32(tile_rows as i32), Scalar::I32(max_groups as i32), Scalar::I32(pt_stride as i32)],
                            r.stream.raw,
                        )?;
                    }
                    Ok(())
                })
            } else {
                r.device.run(|| unsafe {
                    r.programs.indexer_topk_expand.launch(
                        &[
                            r.shared.idx_scores.buffer.ptr,
                            w.positions_i32.buffer.ptr,
                            w.dsa_page_table.buffer.ptr,
                            r.shared.idx_cand_slots.buffer.ptr,
                            r.shared.idx_cand_lens.buffer.ptr,
                        ],
                        &[Scalar::I32(rows as i32), Scalar::I32(1), Scalar::I32(pt_stride as i32)],
                        r.stream.raw,
                    )
                })
            }?;
            if let Some(draft) = &self.draft {
                let rank_idx = usize::from(r.device.id != self.ranks[0].device.id);
                if rank_idx < draft.tp() {
                    r.device.run(|| {
                        for member in &batch.members {
                            let end = member.row_start + member.row_len;
                            let start = if self.verifying { member.row_start } else { end - 1 };
                            for row in start..end {
                                let src = slice_buf(r.shared.idx_cand_slots.buffer, row * CANDIDATE_TOPK * 4, CANDIDATE_TOPK * 4)?;
                                draft.capture_recall(rank_idx, self.verifying, if self.verifying { row } else { member.slot }, layer, src, &r.stream)?;
                            }
                        }
                        Ok(())
                    })?;
                }
            }
            Ok(())
        };

        let max_groups = batch.max_seq_end / 4;
        let pt_stride = batch.pt_stride;
        let swa_pt_stride = batch.swa_pt_stride;
        let members_len = batch.members.len();
        let swa_batch = if batch.graphed {
            graphed_swa_batch(batch.graph_rows, self.max_sequences)
        } else {
            members_len
        };
        let decode_attention = batch.decode_attention;
        let phase = StepPhase::from_decode(decode_attention);
        let routed_scale = self.cfg.routed_scaling_factor as f32;
        let skip_routed = self.skip_routed_experts;
        let usage = self.expert_usage.as_ref();
        let count_usage = self.count_expert_usage;
        let usage_phase = batch.usage_phase;
        let prev_ffn = batch.prev_ffn_deferred.take();
        let prev_use_a = batch.use_a;
        let use_a = if prev_ffn.is_some() {
            batch.use_a = !batch.use_a;
            batch.use_a
        } else {
            use_a
        };
        let ffn_recv_ptrs = if gpus == 2 {
            let ex = self.peer_exchange()?;
            [ex.recv(0, PEER_SLOT_FFN)?, ex.recv(1, PEER_SLOT_FFN)?]
        } else {
            [std::ptr::null_mut(); 2]
        };
        let routed_recv_offset = self.ffn_routed_recv_offset;

        // Graphed decode fast-path:
        //   Case 1 (TP1 + local FFN): fuse entire SWA layer (1 graph) or DSA pre + post (2 graphs),
        //           deferring post-FFN combine + iHC post into the next layer's `ihc_post_pre` (or `Tail`).
        //   Case 2A (TP1 + Spark-routed): fuse previous layer's deferred FFN finish (`ihc_post_pre` on
        //           non-Engram layers) + this layer's attention + post-attn iHC + router (1 graph on
        //           single-row SWA, 2 on multi-row verify SWA or DSA around the eager join).
        //   Case 2B (TP2): rank-local attention sections, peer join outside capture.
        if batch.graphed {
            let has_prev_ffn = prev_ffn.is_some();
            // Bucketed step: every target section keys at the rung and launches its live
            // twins there under the rank's step header; exact-row steps keep `rows`.
            let grows = batch.graph_rows;
            let split_experts = batch.bucketed && !is_dense && !self.live_experts.folds(grows);
            if gpus == 1 && local_ffn_route {
                let r = &self.ranks[0];
                let hdr = batch.header(r);
                let kv_cache_buf = if is_sparse {
                    r.cache.dsa_kv_layer(local_index)?
                } else {
                    r.cache.swa_layer_bank(local_index)?
                };
                if !is_sparse {
                    r.graphs.run(
                        GraphKey::with_prev_ffn(layer, grows, GraphSection::SwaLocal, has_prev_ffn),
                        &r.stream,
                        || {
                            r.section(hdr, || {
                                r.finish_prev_and_attn_pre(
                                    0, 1, prev_ffn, prev_use_a, skip_routed, std::ptr::null_mut(),
                                    routed_recv_offset, engram_slot, &p, layer, false, local_heads,
                                    wave_slot, grows, phase, use_a, kv_cache_buf,
                                )?;
                                r.swa_attn(kv_cache_buf, wave_slot, grows, swa_batch, swa_pt_stride, decode_attention)?;
                                r.attn_out(&p, layer, false, 1, local_heads, grows, phase)?;
                                r.post_attn_ihc(&p, wave_slot, grows, use_a)?;
                                if is_dense {
                                    r.dense_ffn(&p, 1, wave_slot, grows, phase)?;
                                } else {
                                    r.moe_router_shared(&p, 1, wave_slot, grows, routed_scale, phase)?;
                                    if !split_experts {
                                        r.fused_exl3(layer, 1, batch, skip_routed)?;
                                        r.record_expert_usage_local(usage, count_usage, skip_routed, false, layer, usage_phase, grows)?;
                                    }
                                }
                                Ok(())
                            })
                        },
                    )?;
                    if split_experts {
                        r.local_experts_exact(layer, 1, rows, skip_routed, usage, count_usage, usage_phase, true)?;
                    }
                } else {
                    let dsa_idx = local_index;
                    r.graphs.run(
                        GraphKey::with_prev_ffn(layer, grows, GraphSection::DsaPre, has_prev_ffn),
                        &r.stream,
                        || {
                            r.section(hdr, || {
                                r.finish_prev_and_attn_pre(
                                    0, 1, prev_ffn, prev_use_a, skip_routed, std::ptr::null_mut(),
                                    routed_recv_offset, engram_slot, &p, layer, true, local_heads,
                                    wave_slot, grows, phase, use_a, kv_cache_buf,
                                )?;
                                r.dsa_index_wk(&p, wave_slot, grows)
                            })
                        },
                    )?;
                    if !batch.prewarm {
                        run_dsa_indexer_eager(r, dsa_idx, max_groups, pt_stride, false)?;
                    }
                    r.graphs.run(
                        GraphKey::new(layer, grows, GraphSection::DsaLocalPost),
                        &r.stream,
                        || {
                            r.section(hdr, || {
                                r.dsa_attn(kv_cache_buf, wave_slot, grows, decode_attention)?;
                                r.attn_out(&p, layer, true, 1, local_heads, grows, phase)?;
                                r.post_attn_ihc(&p, wave_slot, grows, use_a)?;
                                if is_dense {
                                    r.dense_ffn(&p, 1, wave_slot, grows, phase)?;
                                } else {
                                    r.moe_router_shared(&p, 1, wave_slot, grows, routed_scale, phase)?;
                                    if !split_experts {
                                        r.fused_exl3(layer, 1, batch, skip_routed)?;
                                        r.record_expert_usage_local(usage, count_usage, skip_routed, false, layer, usage_phase, grows)?;
                                    }
                                }
                                Ok(())
                            })
                        },
                    )?;
                    if split_experts {
                        r.local_experts_exact(layer, 1, rows, skip_routed, usage, count_usage, usage_phase, true)?;
                    }
                }
                batch.use_a = !use_a;
                batch.prev_ffn_deferred = Some(DeferredFfn {
                    layer,
                    is_dense,
                    reduce_routed_tp2: false,
                    bf16_wire: false,
                });
                batch.ffn_fused_layer = Some(layer);
                return Ok(());
            }

            // Case 2A: TP1 Spark-routed layer — fuse prev FFN finish + attention + post-attn + router
            // so the boundary is the Spark NIC exchange (and eager DSA pending D2D/score/topk).
            if gpus == 1 {
                let r = &self.ranks[0];
                let hdr = batch.header(r);
                let kv_cache_buf = if is_sparse {
                    r.cache.dsa_kv_layer(local_index)?
                } else {
                    r.cache.swa_layer_bank(local_index)?
                };
                if !is_sparse {
                    r.graphs.run(
                        GraphKey::with_prev_ffn(layer, grows, GraphSection::SwaSpark, has_prev_ffn),
                        &r.stream,
                        || {
                            r.section(hdr, || {
                                r.finish_prev_and_attn_pre(
                                    0, 1, prev_ffn, prev_use_a, skip_routed, std::ptr::null_mut(),
                                    routed_recv_offset, engram_slot, &p, layer, false, local_heads,
                                    wave_slot, grows, phase, use_a, kv_cache_buf,
                                )?;
                                r.swa_attn(kv_cache_buf, wave_slot, grows, swa_batch, swa_pt_stride, decode_attention)?;
                                r.attn_out(&p, layer, false, 1, local_heads, grows, phase)?;
                                r.post_attn_ihc(&p, wave_slot, grows, use_a)?;
                                r.moe_router(&p, wave_slot, grows, routed_scale, phase)?;
                                r.record_expert_usage_local(usage, count_usage, skip_routed, false, layer, usage_phase, grows)
                            })
                        },
                    )?;
                } else {
                    let dsa_idx = local_index;
                    let need_score = batch.max_seq_end > CANDIDATE_TOPK && max_groups > 0;
                    let pre_section = if need_score {
                        GraphSection::DsaPreScored
                    } else {
                        GraphSection::DsaPre
                    };
                    r.graphs.run(
                        GraphKey::with_prev_ffn(layer, grows, pre_section, has_prev_ffn),
                        &r.stream,
                        || {
                            r.section(hdr, || {
                                r.finish_prev_and_attn_pre(
                                    0, 1, prev_ffn, prev_use_a, skip_routed, std::ptr::null_mut(),
                                    routed_recv_offset, engram_slot, &p, layer, true, local_heads,
                                    wave_slot, grows, phase, use_a, kv_cache_buf,
                                )?;
                                r.dsa_index_wk(&p, wave_slot, grows)?;
                                if need_score {
                                    r.dsa_index_q(&p, wave_slot, grows)?;
                                }
                                Ok(())
                            })
                        },
                    )?;
                    if !batch.prewarm {
                        run_dsa_indexer_eager(r, dsa_idx, max_groups, pt_stride, true)?;
                    }
                    r.graphs.run(
                        GraphKey::new(layer, grows, GraphSection::DsaSparkPost),
                        &r.stream,
                        || {
                            r.section(hdr, || {
                                r.dsa_attn(kv_cache_buf, wave_slot, grows, decode_attention)?;
                                r.attn_out(&p, layer, true, 1, local_heads, grows, phase)?;
                                r.post_attn_ihc(&p, wave_slot, grows, use_a)?;
                                r.moe_router(&p, wave_slot, grows, routed_scale, phase)?;
                                r.record_expert_usage_local(usage, count_usage, skip_routed, false, layer, usage_phase, grows)
                            })
                        },
                    )?;
                }
                batch.use_a = !batch.use_a;
                batch.router_fused_layer = Some(layer);
                return Ok(());
            }

            // Case 2B: TP2 layer — rank-local attention sections, peer join outside capture.
            if !is_sparse {
                for (rank, r) in self.ranks.iter().enumerate() {
                    let hdr = batch.header(r);
                    let kv_cache_buf = r.cache.swa_layer_bank(local_index)?;
                    let ffn_recv = ffn_recv_ptrs[rank];
                    r.graphs.run(
                        GraphKey::with_prev_ffn(layer, grows, GraphSection::SwaAttn, has_prev_ffn),
                        &r.stream,
                        || {
                            r.section(hdr, || {
                                r.finish_prev_and_attn_pre(
                                    rank, gpus, prev_ffn, prev_use_a, skip_routed, ffn_recv,
                                    routed_recv_offset, engram_slot, &p, layer, false, local_heads,
                                    wave_slot, grows, phase, use_a, kv_cache_buf,
                                )?;
                                r.swa_attn(kv_cache_buf, wave_slot, grows, swa_batch, swa_pt_stride, decode_attention)?;
                                r.attn_out(&p, layer, false, gpus, local_heads, grows, phase)
                            })
                        },
                    )?;
                }
            } else {
                let dsa_idx = local_index;
                // Phase-by-phase across ranks so GPU 1 starts DsaPre before GPU 0 queues eager indexer D2D copies.
                for (rank, r) in self.ranks.iter().enumerate() {
                    let hdr = batch.header(r);
                    let kv_cache_buf = r.cache.dsa_kv_layer(dsa_idx)?;
                    let ffn_recv = ffn_recv_ptrs[rank];
                    r.graphs.run(
                        GraphKey::with_prev_ffn(layer, grows, GraphSection::DsaPre, has_prev_ffn),
                        &r.stream,
                        || {
                            r.section(hdr, || {
                                r.finish_prev_and_attn_pre(
                                    rank, gpus, prev_ffn, prev_use_a, skip_routed, ffn_recv,
                                    routed_recv_offset, engram_slot, &p, layer, true, local_heads,
                                    wave_slot, grows, phase, use_a, kv_cache_buf,
                                )?;
                                r.dsa_index_wk(&p, wave_slot, grows)
                            })
                        },
                    )?;
                }
                if !batch.prewarm {
                    if self.context_split {
                        self.run_dsa_context_split_body(layer, dsa_idx, &p, batch)?;
                    } else {
                        for r in &self.ranks {
                            run_dsa_indexer_eager(r, dsa_idx, max_groups, pt_stride, false)?;
                        }
                        for r in &self.ranks {
                            let kv_cache_buf = r.cache.dsa_kv_layer(dsa_idx)?;
                            r.device.run(|| {
                                r.dsa_attn(kv_cache_buf, wave_slot, rows, decode_attention)?;
                                r.attn_out(&p, layer, true, gpus, local_heads, rows, phase)
                            })?;
                        }
                    }
                }
            }
            if !batch.prewarm {
                self.exchange_attn_tp2(rows)?;
            }
            // Defer attention F32 reduce + post-attention norm + iHC post/pre into FfnFrontend.
            batch.post_attn_deferred = true;
            batch.reduce_attn_pending = gpus == 2;
            return Ok(());
        }

        // Eager path (prefill, ungraphed decode/scoring, dump_dir, or skip_routed_experts).
        let fused_prev_post = if engram_slot.is_some() {
            if let Some(prev) = prev_ffn {
                for (rank, r) in self.ranks[active.clone()].iter().enumerate() {
                    let ffn_recv = ffn_recv_ptrs[rank];
                    r.device.run(|| {
                        r.finish_deferred_ffn_local(
                            rank, gpus, prev, wave_slot, rows, phase, prev_use_a, skip_routed, ffn_recv, routed_recv_offset,
                        )
                    })?;
                }
            }
            let slot = engram_slot.unwrap();
            for r in &self.ranks[active.clone()] {
                r.device.run(|| r.engram_compute(&p, slot, wave_slot, rows, use_a))?;
            }
            if batch.dump_rows > 0 && layer <= 3 {
                let w0 = &self.ranks[batch.residual_rank].waves[wave_slot];
                let r_cur = if use_a { w0.r_a.buffer } else { w0.r_b.buffer };
                self.dump_bf16(&format!("l{layer:02}_after_engram"), r_cur, batch.dump_rows * HC * H)?;
            }
            None
        } else if let Some(prev) = prev_ffn {
            for (rank, r) in self.ranks[active.clone()].iter().enumerate() {
                let ffn_recv = ffn_recv_ptrs[rank];
                r.device.run(|| {
                    r.prepare_deferred_ffn_delta_norm(
                        rank, gpus, prev, wave_slot, rows, phase, skip_routed, ffn_recv, routed_recv_offset,
                    )
                })?;
            }
            Some(prev_use_a)
        } else {
            None
        };
        if is_sparse && batch.context_gathered {
            let dsa_idx = local_index;
            for r in &self.ranks[active.clone()] {
                r.device.run(|| {
                    r.attn_pre_gathered_dsa_front(&p, wave_slot, rows, use_a, fused_prev_post)
                })?;
            }
            self.run_dsa_gathered_prefill(layer, dsa_idx, &p, batch)?;
        } else if is_sparse && self.context_split {
            let dsa_idx = local_index;
            for r in &self.ranks[active.clone()] {
                let kv_cache_buf = r.cache.dsa_kv_layer(dsa_idx)?;
                r.device.run(|| {
                    r.attn_pre(
                        &p, layer, true, local_heads, wave_slot, rows, phase, use_a, fused_prev_post, kv_cache_buf,
                    )?;
                    r.dsa_index_wk(&p, wave_slot, rows)
                })?;
            }
            self.run_dsa_context_split_body(layer, dsa_idx, &p, batch)?;
        } else {
            for r in &self.ranks[active.clone()] {
                let kv_cache_buf = if is_sparse {
                    r.cache.dsa_kv_layer(local_index)?
                } else {
                    r.cache.swa_layer_bank(local_index)?
                };
                r.device.run(|| {
                    r.attn_pre(
                        &p, layer, is_sparse, local_heads, wave_slot, rows, phase, use_a, fused_prev_post, kv_cache_buf,
                    )
                })?;
                if is_sparse {
                    let dsa_idx = local_index;
                    r.device.run(|| r.dsa_index_wk(&p, wave_slot, rows))?;
                    run_dsa_indexer_eager(r, dsa_idx, max_groups, pt_stride, false)?;
                    // BMS (one GPU: the sealer's only rank is `r`): pages complete before the
                    // call's last seal after this layer's writer; the call's final page after attention.
                    if let Some(sealer) = &self.bms { batch.seals.before_attention(&**sealer, dsa_idx)?; }
                    r.device.run(|| r.dsa_attn(kv_cache_buf, wave_slot, rows, decode_attention))?;
                    if let Some(sealer) = &self.bms { batch.seals.after_attention(&**sealer, dsa_idx)?; }
                } else {
                    r.device.run(|| r.swa_attn(kv_cache_buf, wave_slot, rows, members_len, swa_pt_stride, decode_attention))?;
                }
                r.device.run(|| r.attn_out(&p, layer, is_sparse, gpus, local_heads, rows, phase))?;
            }
        }
        if gpus == 2 {
            let bf16_wire = batch.usage_phase == UsagePhase::Prefill;
            let exchange = self.peer_exchange()?;
            if bf16_wire {
                for (rank, r) in self.ranks[active.clone()].iter().enumerate() {
                    r.device.run(|| r.narrow_peer_partial(rows, H, r.shared.delta_f32.buffer, r.shared.delta.buffer))?;
                    exchange.push(rank, PEER_SLOT_ATTN, r.shared.delta.buffer.ptr, rows * H * 2)?;
                }
                exchange.wait(0, PEER_SLOT_ATTN)?;
                exchange.wait(1, PEER_SLOT_ATTN)?;
            } else {
                self.exchange_attn_tp2(rows)?;
            }
            if is_sparse && batch.context_gathered {
                self.capture_draft_recall_gathered(layer, batch)?;
            }
            let attn_recv = [exchange.recv(0, PEER_SLOT_ATTN)?, exchange.recv(1, PEER_SLOT_ATTN)?];
            let o_stem = format!("{p}.self_attn.o_proj");
            for (rank, r) in self.ranks[active.clone()].iter().enumerate() {
                r.device.run(|| {
                    if bf16_wire {
                        r.reduce_peer_bf16(rank, rows, H, Some(&o_stem), r.shared.delta.buffer, attn_recv[rank])
                    } else {
                        r.reduce_f32_to_bf16_local(rank, rows, H, Some(&o_stem), r.shared.delta_f32.buffer,
                            attn_recv[rank], r.shared.delta.buffer)
                    }
                })?;
            }
        }
        if batch.dump_rows > 0 && layer <= 3 {
            let s0 = &self.ranks[batch.residual_rank].shared;
            let w0 = &self.ranks[batch.residual_rank].waves[wave_slot];
            let dump_rows = batch.dump_rows;
            self.dump_bf16(&format!("l{layer:02}_attn_y"), w0.y.buffer, dump_rows * H)?;
            self.dump_bf16(&format!("l{layer:02}_attn_q_resid"), s0.q_resid.buffer, dump_rows * Q_LORA)?;
            self.dump_bf16(&format!("l{layer:02}_attn_query"), s0.query.buffer, dump_rows * local_heads * 576)?;
            self.dump_bf16(&format!("l{layer:02}_attn_out"), s0.attn_out.buffer, dump_rows * local_heads * 512)?;
            self.dump_f32(&format!("l{layer:02}_attn_lse"), s0.lse_out.buffer, dump_rows * local_heads)?;
            self.dump_bf16(&format!("l{layer:02}_attn_uv"), s0.uv_out.buffer, dump_rows * local_heads * 256)?;
            self.dump_bf16(&format!("l{layer:02}_attn_delta"), s0.delta.buffer, dump_rows * H)?;
        }

        // (C) post_proj_norm + fused attention iHC post + FFN iHC pre
        for r in &self.ranks[active.clone()] {
            r.device.run(|| r.post_attn_ihc(&p, wave_slot, rows, use_a))?;
        }
        batch.use_a = !batch.use_a;
        Ok(())
    }

    /// Run post-attention and router; include the shared FFN only for local experts.
    fn run_moe_frontend(&mut self, layer: usize, batch: &mut ActiveBatch, local_experts: bool) -> Result<()> {
        if !local_experts && batch.router_fused_layer == Some(layer) {
            batch.router_fused_layer = None;
            return Ok(());
        }
        let p = format!("model.layers.{layer}");
        let o_stem = format!("{p}.self_attn.o_proj");
        let active = target_ranks(self.modes[layer]);
        let gpus = active.len();
        let rows = batch.rows;
        let wave_slot = batch.wave_slot;
        let routed_scale = self.cfg.routed_scaling_factor as f32;
        let deferred = batch.post_attn_deferred;
        let reduce_attn = batch.reduce_attn_pending;
        let use_a = batch.use_a;
        let usage = self.expert_usage.as_ref();
        let count_usage = self.count_expert_usage;
        let skip_routed = self.skip_routed_experts;
        let usage_phase = batch.usage_phase;
        let phase = StepPhase::from_decode(batch.decode_attention);
        let attn_recv = if reduce_attn {
            let ex = self.peer_exchange()?;
            [ex.recv(0, PEER_SLOT_ATTN)?, ex.recv(1, PEER_SLOT_ATTN)?]
        } else {
            [std::ptr::null_mut(); 2]
        };
        if batch.graphed {
            // Bucketed step: keyed at the rung, live launches under the rank's step header.
            let grows = batch.graph_rows;
            for (rank, r) in self.ranks[active.clone()].iter().enumerate() {
                let recv_ptr = attn_recv[rank];
                let hdr = batch.header(r);
                r.graphs.run(
                    GraphKey::new(layer, grows, if local_experts { GraphSection::FfnFrontend } else { GraphSection::SparkRouter }),
                    &r.stream,
                    || {
                        r.section(hdr, || {
                            if reduce_attn {
                                r.reduce_f32_to_bf16_local(
                                    rank, grows, H, Some(&o_stem), r.shared.delta_f32.buffer, recv_ptr, r.shared.delta.buffer,
                                )?;
                            }
                            if deferred {
                                r.post_attn_ihc(&p, wave_slot, grows, use_a)?;
                            }
                            if local_experts {
                                r.moe_router_shared(&p, gpus, wave_slot, grows, routed_scale, phase)?;
                            } else if rank == 0 {
                                r.moe_router(&p, wave_slot, grows, routed_scale, phase)?;
                            } else {
                                // TP2 Spark-routed rank 1 does not run the router or Spark send;
                                // fuse its shared FFN into `SparkRouter` (matching GLM 5.3) so it
                                // overlaps rank 0's router + Spark RTT in one graph executable.
                                r.shared_ffn(&p, gpus, wave_slot, grows, phase, false)?;
                            }
                            if rank == 0 {
                                r.record_expert_usage_local(usage, count_usage, skip_routed, false, layer, usage_phase, grows)?;
                            }
                            Ok(())
                        })
                    },
                )?;
            }
            if deferred {
                batch.post_attn_deferred = false;
                batch.use_a = !batch.use_a;
            }
            batch.reduce_attn_pending = false;
            return Ok(());
        }
        for (rank, r) in self.ranks[active.clone()].iter().enumerate() {
            let recv_ptr = attn_recv[rank];
            r.device.run(|| {
                if reduce_attn {
                    r.reduce_f32_to_bf16_local(
                        rank, rows, H, Some(&o_stem), r.shared.delta_f32.buffer, recv_ptr, r.shared.delta.buffer,
                    )?;
                }
                if deferred {
                    r.post_attn_ihc(&p, wave_slot, rows, use_a)?;
                }
                if local_experts {
                    r.moe_router_shared(&p, gpus, wave_slot, rows, routed_scale, phase)?;
                } else if rank == 0 {
                    r.moe_router(&p, wave_slot, rows, routed_scale, phase)?;
                }
                Ok(())
            })?;
        }
        if deferred {
            batch.post_attn_deferred = false;
            batch.use_a = !batch.use_a;
        }
        batch.reduce_attn_pending = false;
        Ok(())
    }

    /// Enqueue the shared FFN after the Spark request has been staged, before landing its reply.
    ///
    /// On graphed decode (both TP1 and TP2), rank 0 launches eagerly in the Spark RDMA round-trip
    /// shadow (matching GLM 5.3's `moe_exchange`) to eliminate a separate per-layer executable
    /// while keeping full overlap. On TP2 graphed decode, rank 1 already fused its shared FFN
    /// into `SparkRouter`, so only rank 0 runs here.
    fn run_spark_shared_ffn(&self, layer: usize, batch: &ActiveBatch) -> Result<()> {
        let p = format!("model.layers.{layer}");
        let rows = batch.rows;
        let active = target_ranks(self.modes[layer]);
        let gpus = active.len();
        let phase = StepPhase::from_decode(batch.decode_attention);
        for (rank, r) in self.ranks[active.clone()].iter().enumerate() {
            if batch.graphed && rank == 1 {
                continue;
            }
            r.device.run(|| r.shared_ffn(&p, gpus, batch.wave_slot, rows, phase, false))?;
        }
        Ok(())
    }

    /// Finish post-FFN combine (`latent_up` + shared add + norm + iHC post) for dense or MoE layer.
    /// On graphed decode (both TP1 Spark-routed and TP2), defers rank-local reduction + combine
    /// + iHC post into the next layer's rank-local segment (or terminal `Tail` graph).
    fn finish_ffn_combine_and_post(&mut self, layer: usize, batch: &mut ActiveBatch, reduce_routed_tp2: bool) -> Result<()> {
        let active = target_ranks(self.modes[layer]);
        let gpus = active.len();
        let rows = batch.rows;
        let is_dense = self.cfg.dense_layer[layer];
        let wave_slot = batch.wave_slot;
        let rank0_only = batch.rank0_only_tail && layer == batch.final_layer;

        let bf16_wire = gpus == 2 && batch.usage_phase == UsagePhase::Prefill;
        if !batch.prewarm {
            if bf16_wire {
                self.exchange_ffn_prefill(wave_slot, rows, is_dense, reduce_routed_tp2, rank0_only)?;
            } else if gpus == 2 {
                self.exchange_ffn_tp2(wave_slot, rows, is_dense, reduce_routed_tp2, rank0_only)?;
            }
        }

        let deferred_ffn = DeferredFfn { layer, is_dense, reduce_routed_tp2, bf16_wire };
        if batch.can_defer_ffn {
            batch.prev_ffn_deferred = Some(deferred_ffn);
            return Ok(());
        }

        let use_a = batch.use_a;
        let skip_routed = self.skip_routed_experts;
        let ffn_recv = if gpus == 2 {
            let ex = self.peer_exchange()?;
            [ex.recv(0, PEER_SLOT_FFN)?, ex.recv(1, PEER_SLOT_FFN)?]
        } else {
            [std::ptr::null_mut(); 2]
        };
        let routed_off = self.ffn_routed_recv_offset;
        let phase = StepPhase::from_decode(batch.decode_attention);
        for (rank, r) in self.ranks[active.clone()].iter().enumerate() {
            if rank0_only && rank == 1 {
                continue;
            }
            let recv_ptr = ffn_recv[rank];
            if batch.graphed {
                r.graphs.run(
                    GraphKey::new(layer, rows, GraphSection::FfnFinish),
                    &r.stream,
                    || {
                        r.device.run(|| {
                            r.finish_deferred_ffn_local(
                                rank, gpus, deferred_ffn, wave_slot, rows, phase, use_a, skip_routed, recv_ptr, routed_off,
                            )
                        })
                    },
                )?;
            } else {
                r.device.run(|| {
                    r.finish_deferred_ffn_local(
                        rank, gpus, deferred_ffn, wave_slot, rows, phase, use_a, skip_routed, recv_ptr, routed_off,
                    )
                })?;
            }
        }
        batch.use_a = !batch.use_a;

        if batch.dump_rows > 0 {
            let dump_rows = batch.dump_rows;
            let w0 = &self.ranks[batch.residual_rank].waves[wave_slot];
            let r_cur = if batch.use_a { w0.r_a.buffer } else { w0.r_b.buffer };
            self.dump_bf16(&format!("l{layer:02}_out"), r_cur, dump_rows * HC * H)?;
            if layer <= 3 {
                let s0 = &self.ranks[batch.residual_rank].shared;
                let w0 = &self.ranks[batch.residual_rank].waves[wave_slot];
                self.dump_bf16(&format!("l{layer:02}_ffn_y"), w0.y.buffer, dump_rows * H)?;
                self.dump_bf16(&format!("l{layer:02}_ffn_delta"), s0.delta.buffer, dump_rows * H)?;
                self.dump_bf16(&format!("l{layer:02}_ffn_delta_norm"), s0.delta_norm.buffer, dump_rows * H)?;
                if !is_dense {
                    self.dump_bf16(&format!("l{layer:02}_ffn_routed_latent"), s0.routed_latent.buffer, dump_rows * LATENT_H)?;
                    self.dump_bf16(&format!("l{layer:02}_ffn_shared_out"), w0.shared_out.buffer, dump_rows * H)?;
                }
            }
        }
        Ok(())
    }

    /// Run dense FFN (layer 0) or local onboarded LatentMoE (layers 1..=41) + post-FFN norm + iHC post.
    fn run_layer_local_ffn(&mut self, layer: usize, batch: &mut ActiveBatch) -> Result<()> {
        if batch.ffn_fused_layer == Some(layer) {
            batch.ffn_fused_layer = None;
            return Ok(());
        }
        let p = format!("model.layers.{layer}");
        let o_stem = format!("{p}.self_attn.o_proj");
        let active = target_ranks(self.modes[layer]);
        let gpus = active.len();
        let rows = batch.rows;
        let wave_slot = batch.wave_slot;
        let deferred = batch.post_attn_deferred;
        let reduce_attn = batch.reduce_attn_pending;
        let use_a = batch.use_a;
        let routed_scale = self.cfg.routed_scaling_factor as f32;
        let skip_routed = self.skip_routed_experts;
        let usage = self.expert_usage.as_ref();
        let count_usage = self.count_expert_usage;
        let usage_phase = batch.usage_phase;
        let phase = StepPhase::from_decode(batch.decode_attention);
        let attn_recv = if reduce_attn {
            let ex = self.peer_exchange()?;
            [ex.recv(0, PEER_SLOT_ATTN)?, ex.recv(1, PEER_SLOT_ATTN)?]
        } else {
            [std::ptr::null_mut(); 2]
        };

        // Bucketed step: keyed at the rung, live launches under the rank's step header.
        let grows = batch.graph_rows;
        if self.cfg.dense_layer[layer] {
            for (rank, r) in self.ranks[active.clone()].iter().enumerate() {
                let recv_ptr = attn_recv[rank];
                if batch.graphed {
                    let hdr = batch.header(r);
                    r.graphs.run(
                        GraphKey::new(layer, grows, GraphSection::FfnFrontend),
                        &r.stream,
                        || {
                            r.section(hdr, || {
                                if reduce_attn {
                                    r.reduce_f32_to_bf16_local(
                                        rank, grows, H, Some(&o_stem), r.shared.delta_f32.buffer, recv_ptr, r.shared.delta.buffer,
                                    )?;
                                }
                                if deferred {
                                    r.post_attn_ihc(&p, wave_slot, grows, use_a)?;
                                }
                                r.dense_ffn(&p, gpus, wave_slot, grows, phase)
                            })
                        },
                    )?;
                } else {
                    r.device.run(|| {
                        if reduce_attn {
                            r.reduce_f32_to_bf16_local(
                                rank, rows, H, Some(&o_stem), r.shared.delta_f32.buffer, recv_ptr, r.shared.delta.buffer,
                            )?;
                        }
                        if deferred {
                            r.post_attn_ihc(&p, wave_slot, rows, use_a)?;
                        }
                        r.dense_ffn(&p, gpus, wave_slot, rows, phase)
                    })?;
                }
            }
            if deferred {
                batch.post_attn_deferred = false;
                batch.use_a = !batch.use_a;
            }
            batch.reduce_attn_pending = false;
            return self.finish_ffn_combine_and_post(layer, batch, true);
        }

        if batch.graphed {
            let split_experts = batch.bucketed && !self.live_experts.folds(grows);
            for (rank, r) in self.ranks[active.clone()].iter().enumerate() {
                let recv_ptr = attn_recv[rank];
                let hdr = batch.header(r);
                r.graphs.run(
                    GraphKey::new(layer, grows, GraphSection::FfnFrontend),
                    &r.stream,
                    || {
                        r.section(hdr, || {
                            if reduce_attn {
                                r.reduce_f32_to_bf16_local(
                                    rank, grows, H, Some(&o_stem), r.shared.delta_f32.buffer, recv_ptr, r.shared.delta.buffer,
                                )?;
                            }
                            if deferred {
                                r.post_attn_ihc(&p, wave_slot, grows, use_a)?;
                            }
                            r.moe_router_shared(&p, gpus, wave_slot, grows, routed_scale, phase)?;
                            if !split_experts {
                                r.fused_exl3(layer, gpus, batch, skip_routed)?;
                                if rank == 0 {
                                    r.record_expert_usage_local(usage, count_usage, skip_routed, false, layer, usage_phase, grows)?;
                                }
                            }
                            Ok(())
                        })
                    },
                )?;
                if split_experts {
                    r.local_experts_exact(layer, gpus, rows, skip_routed, usage, count_usage, usage_phase, rank == 0)?;
                }
            }
            if deferred {
                batch.post_attn_deferred = false;
                batch.use_a = !batch.use_a;
            }
            batch.reduce_attn_pending = false;
            return self.finish_ffn_combine_and_post(layer, batch, true);
        }

        self.run_moe_frontend(layer, batch, true)?;
        if self.whole_pair && !skip_routed {
            self.run_owner_experts(layer, active.start, usage_phase, rows)?;
            return self.finish_ffn_combine_and_post(layer, batch, false);
        }
        for r in &self.ranks[active] {
            r.device.run(|| r.local_exl3(layer, gpus, usage_phase, rows, skip_routed))?;
        }
        self.finish_ffn_combine_and_post(layer, batch, true)
    }

    /// Project a `<= 64`-row tile of `head.waves[wave_slot].y[y_row_off .. y_row_off + count]` through the
    /// vocabulary head into `head.shared.head_logits_f32[dst_row_off .. dst_row_off + count, vocab]` with zero host hop.
    fn project_head_tile(&self, wave_slot: usize, y_row_off: usize, count: usize) -> Result<DeviceLogits> {
        self.project_head_tile_at(wave_slot, y_row_off, 0, count)
    }

    fn project_head_tile_at(
        &self,
        wave_slot: usize,
        y_row_off: usize,
        dst_row_off: usize,
        count: usize,
    ) -> Result<DeviceLogits> {
        ensure!(count > 0 && count <= 64, "Hy4 head tile count {count} outside 1..=64");
        let head = &self.ranks[self.head_rank];
        let input = slice_buf(head.waves[wave_slot].y.buffer, y_row_off * H * 2, count * H * 2)?;
        self.project_vocab_tile_at(wave_slot, input, dst_row_off, count)
    }

    fn project_vocab_tile(&self, wave_slot: usize, x0_buf: CuteafdDeviceBuffer, count: usize) -> Result<DeviceLogits> {
        self.project_vocab_tile_at(wave_slot, x0_buf, 0, count)
    }

    fn project_vocab_tile_at(
        &self,
        wave_slot: usize,
        x0_buf: CuteafdDeviceBuffer,
        dst_row_off: usize,
        count: usize,
    ) -> Result<DeviceLogits> {
        ensure!(count > 0 && count <= 64, "Hy4 head tile count {count} outside 1..=64");
        let vocab = self.cfg.vocab_size;
        let head = &self.ranks[self.head_rank];
        let head_out = head.shared.head_logits_f32.as_ref().context("terminal rank missing head_logits_f32")?.buffer;
        let dst_pitch = vocab * 4;
        let dst_out = slice_buf(head_out, dst_row_off * dst_pitch, count * dst_pitch)?;
        ensure!(x0_buf.device_id == head.device.id, "Hy4 vocabulary input is off the terminal device");
        if self.ranks.len() == 1 || self.whole_pair {
            ensure!(head.weights.local_vocab == vocab, "Hy4 terminal rank lacks a complete vocabulary");
            head.device.run(|| launch_rank_lm_head(head, count, x0_buf, dst_out))?;
        } else {
            let r1 = &self.ranks[1];
            let w1 = &r1.waves[wave_slot];
            let handoff = self.head_handoff.as_ref().context("TP2 head handoff missing")?;
            let local_v = head.weights.local_vocab;
            let x1_buf = CuteafdDeviceBuffer {
                bytes: count * H * 2,
                ..w1.y.buffer
            };
            let out0_buf = CuteafdDeviceBuffer {
                bytes: count * local_v * 4,
                ..head.shared.logits_tile.buffer
            };
            let out1_buf = CuteafdDeviceBuffer {
                bytes: count * local_v * 4,
                ..r1.shared.logits_tile.buffer
            };
            handoff.project(
                x0_buf,
                x1_buf,
                || launch_rank_lm_head(head, count, x0_buf, out0_buf),
                || launch_rank_lm_head(r1, count, x1_buf, out1_buf),
                || {
                    let src_pitch = local_v * 4;
                    // SAFETY: rank 0 and rank 1 projections finished before gather; disjoint columns
                    // inside the admitted `dst_row_off..dst_row_off + count` slice of `head_logits_f32`.
                    unsafe {
                        head.device.library.copy_d2d_2d_async(
                            dst_out,
                            dst_pitch,
                            out0_buf,
                            src_pitch,
                            src_pitch,
                            count,
                            head.stream.raw,
                        )?;
                    }
                    let dst_right = CuteafdDeviceBuffer {
                        ptr: dst_out.ptr.cast::<u8>().wrapping_add(src_pitch).cast(),
                        bytes: dst_out.bytes - src_pitch,
                        ..dst_out
                    };
                    handoff.copy_columns(dst_right, out1_buf, count, dst_pitch, src_pitch, src_pitch)
                },
            )?;
        }
        Ok(DeviceLogits {
            ptr: dst_out.ptr,
            rows: count,
            vocab,
            stride: vocab,
            stream: head.stream.raw,
            greedy: None,
        })
    }

    fn capture_draft_hidden(&self, batch: &ActiveBatch, first: usize, packed: bool) -> Result<()> {
        let Some(draft) = &self.draft else { return Ok(()); };
        let r = &self.ranks[0];
        r.device.run(|| {
            for (index, member) in batch.members.iter().enumerate() {
                let end = member.row_start + member.row_len;
                let start = if self.verifying { member.row_start.max(first) } else { end - 1 };
                if start < first { continue; }
                for row in start..end {
                    let src = if packed { index } else { row - first };
                    draft.capture_hidden(self.verifying, if self.verifying { row } else { member.slot },
                        slice_buf(r.waves[batch.wave_slot].y.buffer, src * H * 2, H * 2)?, &r.stream)?;
                }
                if !self.verifying { draft.publish(member.slot, member.pos_start + member.row_len); }
            }
            Ok(())
        })
    }

    /// Run terminal `hc_head` + FP32 `lm_head` -> zero-host-hop `DeviceLogits` tiles.
    fn finish_head(
        &self,
        batch: &mut ActiveBatch,
        mode: HeadMode,
        on_tile: &mut dyn FnMut(usize, DeviceLogits) -> Result<()>,
    ) -> Result<()> {
        ensure!(mode == HeadMode::None || batch.residual_rank == self.head_rank,
            "Hy4 terminal residual on rank {}, expected {}", batch.residual_rank, self.head_rank);
        if self.whole_pair {
            ensure!(batch.prev_ffn_deferred.is_none(), "Hy4 Layers cannot defer terminal FFN");
        }
        let wave_slot = batch.wave_slot;
        let gpus = self.ranks.len();
        let head = &self.ranks[self.head_rank];
        let wave = &head.waves[wave_slot];

        // On graphed decode (TP1 Spark-routed or TP2) with full-batch Suffix(0), fuse the final
        // layer's deferred FFN finish with terminal `hc_head` into one rank-0 `Tail` graph.
        if let Some(prev) = batch.prev_ffn_deferred.take() {
            let prev_use_a = batch.use_a;
            batch.use_a = !batch.use_a;
            let ffn_recv0 = if gpus == 2 {
                self.peer_exchange()?.recv(0, PEER_SLOT_FFN)?
            } else {
                std::ptr::null_mut()
            };
            let skip_routed = self.skip_routed_experts;
            let routed_off = self.ffn_routed_recv_offset;
            let phase = StepPhase::from_decode(batch.decode_attention);
            if batch.graphed && matches!(mode, HeadMode::Contiguous | HeadMode::Suffix(0)) && batch.rows > 0 {
                let rows = batch.rows;
                let retain_contiguous = mode == HeadMode::Contiguous;
                if retain_contiguous {
                    ensure!(
                        rows <= self.decode_rows,
                        "Hy4-flash contiguous head rows {rows} exceed admitted decode_rows {}",
                        self.decode_rows
                    );
                }
                let r_cur = if batch.use_a { wave.r_a.buffer } else { wave.r_b.buffer };
                head.graphs.run(
                    GraphKey::with_prev_ffn(prev.layer, rows, GraphSection::Tail, true),
                    &head.stream,
                    || {
                        head.device.run(|| {
                            head.finish_deferred_ffn_local(
                                0, gpus, prev, wave_slot, rows, phase, prev_use_a, skip_routed, ffn_recv0, routed_off,
                            )?;
                            // SAFETY: arena weights and scratch live through stream drain.
                            unsafe {
                                head.programs.hc_head.launch(
                                    &[
                                        r_cur.ptr,
                                        head.weights.buf("model.hc_head.hc_head_fn")?.ptr,
                                        head.weights.buf("model.hc_head.hc_head_scale")?.ptr,
                                        head.weights.buf("model.hc_head.hc_head_base")?.ptr,
                                        head.weights.buf("model.norm.weight")?.ptr,
                                        head.shared.delta_norm.buffer.ptr,
                                        wave.y.buffer.ptr,
                                    ],
                                    &[Scalar::I32(rows as i32)],
                                    head.stream.raw,
                                )
                            }
                        })
                    },
                )?;
                if batch.prewarm {
                    return Ok(());
                }
                self.capture_draft_hidden(batch, 0, false)?;
                if batch.dump_rows > 0 {
                    self.dump_bf16("hc_head_y", wave.y.buffer, batch.dump_rows * H)?;
                }
                for (src_off, dst_off, count) in head_tile_plan(rows, HEAD_TILE_ROWS, retain_contiguous)? {
                    let logits = self.project_head_tile_at(wave_slot, src_off, dst_off, count)?;
                    on_tile(src_off, logits)?;
                }
                return Ok(());
            }
            let ffn_recv = if gpus == 2 {
                let ex = self.peer_exchange()?;
                [ex.recv(0, PEER_SLOT_FFN)?, ex.recv(1, PEER_SLOT_FFN)?]
            } else {
                [std::ptr::null_mut(); 2]
            };
            let rank0_only = batch.rank0_only_tail && prev.layer == batch.final_layer;
            for (rank, r) in self.ranks.iter().enumerate() {
                if rank0_only && rank == 1 {
                    continue;
                }
                r.device.run(|| {
                    r.finish_deferred_ffn_local(
                        rank, gpus, prev, wave_slot, batch.rows, phase, prev_use_a, skip_routed, ffn_recv[rank], routed_off,
                    )
                })?;
            }
        }

        let r_cur = if batch.use_a { wave.r_a.buffer } else { wave.r_b.buffer };
        match mode {
            HeadMode::None => Ok(()),
            HeadMode::LastPerSeq => {
                let count = batch.members.len();
                ensure!(count > 0 && count <= 64, "Hy4 LastPerSeq batch {count} exceeds 64-row head");
                let hc_src_ptr = if count == 1 {
                    let last = batch.rows - 1;
                    r_cur.ptr.cast::<u8>().wrapping_add(last * HC * H * 2).cast()
                } else {
                    let row_bytes = HC * H * 2;
                    head.device.run(|| {
                        for (idx, m) in batch.members.iter().enumerate() {
                            let last = m.row_start + m.row_len - 1;
                            let src = CuteafdDeviceBuffer {
                                ptr: r_cur.ptr.cast::<u8>().wrapping_add(last * row_bytes).cast(),
                                bytes: row_bytes,
                                ..r_cur
                            };
                            let dst = CuteafdDeviceBuffer {
                                ptr: head.shared.r_head_in.buffer.ptr.cast::<u8>().wrapping_add(idx * row_bytes).cast(),
                                bytes: row_bytes,
                                ..head.shared.r_head_in.buffer
                            };
                            // SAFETY: r_cur and r_head_in are disjoint admitted buffers on the terminal rank.
                            unsafe { head.device.library.copy_d2d_async(dst, src, row_bytes, head.stream.raw)?; }
                        }
                        Ok(())
                    })?;
                    head.shared.r_head_in.buffer.ptr
                };
                head.device.run(|| unsafe {
                    head.programs.hc_head.launch(
                        &[
                            hc_src_ptr,
                            head.weights.buf("model.hc_head.hc_head_fn")?.ptr,
                            head.weights.buf("model.hc_head.hc_head_scale")?.ptr,
                            head.weights.buf("model.hc_head.hc_head_base")?.ptr,
                            head.weights.buf("model.norm.weight")?.ptr,
                            head.shared.delta_norm.buffer.ptr,
                            wave.y.buffer.ptr,
                        ],
                        &[Scalar::I32(count as i32)],
                        head.stream.raw,
                    )
                })?;
                self.capture_draft_hidden(batch, 0, true)?;
                let logits = self.project_head_tile(wave_slot, 0, count)?;
                on_tile(0, logits)
            }
            HeadMode::Contiguous => {
                let total = batch.rows;
                ensure!(
                    total > 0 && total <= self.decode_rows,
                    "Hy4-flash contiguous head rows {total} outside 1..={}",
                    self.decode_rows
                );
                head.device.run(|| unsafe {
                    head.programs.hc_head.launch(
                        &[
                            r_cur.ptr,
                            head.weights.buf("model.hc_head.hc_head_fn")?.ptr,
                            head.weights.buf("model.hc_head.hc_head_scale")?.ptr,
                            head.weights.buf("model.hc_head.hc_head_base")?.ptr,
                            head.weights.buf("model.norm.weight")?.ptr,
                            head.shared.delta_norm.buffer.ptr,
                            wave.y.buffer.ptr,
                        ],
                        &[Scalar::I32(total as i32)],
                        head.stream.raw,
                    )
                })?;
                self.capture_draft_hidden(batch, 0, false)?;
                if batch.dump_rows > 0 {
                    self.dump_bf16("hc_head_y", wave.y.buffer, batch.dump_rows * H)?;
                }
                for (src_off, dst_off, count) in head_tile_plan(total, HEAD_TILE_ROWS, true)? {
                    let logits = self.project_head_tile_at(wave_slot, src_off, dst_off, count)?;
                    on_tile(src_off, logits)?;
                }
                Ok(())
            }
            HeadMode::Suffix(first_row) => {
                ensure!(first_row <= batch.rows, "Hy4 head suffix {first_row} > rows {}", batch.rows);
                let total = batch.rows - first_row;
                if total == 0 {
                    return Ok(());
                }
                let hc_src_ptr = r_cur.ptr.cast::<u8>().wrapping_add(first_row * HC * H * 2).cast();
                head.device.run(|| unsafe {
                    head.programs.hc_head.launch(
                        &[
                            hc_src_ptr,
                            head.weights.buf("model.hc_head.hc_head_fn")?.ptr,
                            head.weights.buf("model.hc_head.hc_head_scale")?.ptr,
                            head.weights.buf("model.hc_head.hc_head_base")?.ptr,
                            head.weights.buf("model.norm.weight")?.ptr,
                            head.shared.delta_norm.buffer.ptr,
                            wave.y.buffer.ptr,
                        ],
                        &[Scalar::I32(total as i32)],
                        head.stream.raw,
                    )
                })?;
                self.capture_draft_hidden(batch, first_row, false)?;
                if batch.dump_rows > 0 && first_row == 0 {
                    self.dump_bf16("hc_head_y", wave.y.buffer, batch.dump_rows * H)?;
                }
                for (src_off, dst_off, count) in head_tile_plan(total, HEAD_TILE_ROWS, false)? {
                    let logits = self.project_head_tile_at(wave_slot, src_off, dst_off, count)?;
                    on_tile(first_row + src_off, logits)?;
                }
                Ok(())
            }
        }
    }

    /// Execute one or more causal units through the shared `run_prefill_units` (`PrefillHooks`) driver.
    pub fn run_units(
        &mut self,
        placements: &mut [Hy4Placement],
        sources: &[&[u32]],
        units: &[Unit],
        priority: ReadPriority,
        head_mode: impl Fn(&Unit) -> HeadMode,
        on_tile: &mut dyn FnMut(&Unit, usize, DeviceLogits) -> Result<()>,
    ) -> Result<()> {
        self.require_live()?;
        self.partial_residual = None;
        ensure!(!self.verifying || (units.len() == 1 && units[0].rows.len() <= self.decode_rows),
            "Hy4 provisional verification requires one admitted decode unit");
        let graph_cycle_started = self.graphs_active() && priority == ReadPriority::Decode;
        if graph_cycle_started {
            self.begin_graph_cycle()?;
            self.set_graph_cycle(priority);
        }
        let initial_starts: Vec<usize> = placements.iter().map(|p| p.len).collect();
        let call_ends = call_ends(units, &initial_starts);
        let staged_frontiers = initial_starts.clone();
        let staged_engram_tails: Vec<[u32; 2]> = placements.iter().map(|p| p.engram_tail).collect();
        let run_waves = self.prefill_waves;
        let single_wave = units.len() <= 1 || run_waves <= 1;
        let kind = match priority {
            ReadPriority::Decode => ExpertV2SourceKind::Decode,
            _ => ExpertV2SourceKind::Prefill,
        };
        let lead_device = self.ranks[0].device;
        let lead_stream = self.ranks[0].stream.raw;
        let online_step = begin_online_step_or_terminate(
            self,
            graph_cycle_started,
            |engine| {
                if priority == ReadPriority::Decode {
                    if let Some(partial) = &mut engine.partial_cache {
                        // SAFETY: `lead_stream` is GPU 0's live compute stream owned by
                        // `engine.ranks[0]`, paired with `end_step` below on the exact same
                        // stream, and any error abandons the started graph cycle and drains all
                        // streams via `engine.terminate()` before returning or dropping
                        // `partial_cache`.
                        return lead_device.run(|| unsafe { partial.begin_step(lead_stream) });
                    }
                }
                Ok(None)
            },
            |engine| engine.abandon_graph_cycle(),
            |engine| engine.terminate(),
        )?;
        let mut spark = self.spark.take();
        let result = (|| {
            let waves = spark.as_mut().map(|s| s.exchange()).transpose()?;
            struct Hooks<'e, 'a, 'p, 'w, F> {
                engine: &'e mut Hy4Engine<'a>,
                waves: Option<&'w mut Waves<'a>>,
                placements: &'p mut [Hy4Placement],
                initial_starts: &'p [usize],
                call_ends: &'p [usize],
                staged_frontiers: Vec<usize>,
                staged_engram_tails: Vec<[u32; 2]>,
                sources: &'p [&'p [u32]],
                priority: ReadPriority,
                kind: ExpertV2SourceKind,
                single_wave: bool,
                single_unit: bool,
                head_mode: F,
                on_tile: &'p mut dyn FnMut(&Unit, usize, DeviceLogits) -> Result<()>,
                active: Vec<Option<ActiveBatch>>,
            }
            impl<F: Fn(&Unit) -> HeadMode> PrefillHooks for Hooks<'_, '_, '_, '_, F> {
                type Ticket = Option<WaveTicket>;
                fn route(&self, layer: usize) -> FfnRoute {
                    if self.engine.cfg.dense_layer[layer]
                        || self.waves.is_none()
                        || self.engine.onboarded_layers.contains(&layer)
                    {
                        FfnRoute::Local
                    } else {
                        FfnRoute::Spark
                    }
                }
                fn begin_unit(&mut self, unit: &Unit) -> Result<()> {
                    let slot = unit.slot;
                    ensure!(
                        slot < self.active.len() && self.active[slot].is_none(),
                        "Hy4 begin_unit slot {slot} invalid or already occupied"
                    );
                    let mode = if unit.layers.end == self.engine.cfg.layers {
                        (self.head_mode)(unit)
                    } else {
                        HeadMode::None
                    };
                    let mut batch = self.engine.begin_batch(
                        self.placements,
                        self.initial_starts,
                        &mut self.staged_frontiers,
                        &mut self.staged_engram_tails,
                        self.sources,
                        unit,
                        self.priority,
                        mode,
                        self.single_wave,
                    )?;
                    self.engine.bind_unit_bms(&mut batch, self.placements, self.call_ends, self.priority)?;
                    self.active[slot] = Some(batch);
                    Ok(())
                }
                fn attention(&mut self, layer: usize, unit: &Unit) -> Result<()> {
                    let local_route = self.route(layer) == FfnRoute::Local;
                    let batch = self
                        .active
                        .get_mut(unit.slot)
                        .and_then(Option::as_mut)
                        .context("Hy4 attention without active unit")?;
                    self.engine.run_layer_attention(layer, batch, local_route)
                }
                fn local_ffn(&mut self, layer: usize, unit: &Unit) -> Result<()> {
                    let batch = self
                        .active
                        .get_mut(unit.slot)
                        .and_then(Option::as_mut)
                        .context("Hy4 FFN without active unit")?;
                    self.engine.run_layer_local_ffn(layer, batch)?;
                    if !batch.graphed {
                        self.engine.record_expert_usage(layer, batch)?;
                    }
                    Ok(())
                }
                fn send_experts(&mut self, layer: usize, unit: &Unit) -> Result<Option<WaveTicket>> {
                    let batch = self
                        .active
                        .get_mut(unit.slot)
                        .and_then(Option::as_mut)
                        .context("Hy4 send_experts without active unit")?;
                    self.engine.run_moe_frontend(layer, batch, false)?;
                    // Spark intake and usage counters live on physical rank zero.
                    if batch.residual_rank != 0 {
                        self.engine.move_routes(batch.residual_rank, batch.rows)?;
                    }
                    if self.engine.ranks.len() == 2 && !self.engine.whole_pair && !self.single_wave {
                        // Protect rank 1's PEER_SLOT_ATTN read before another wave starts attention(layer).
                        let exchange = self.engine.peer_exchange()?;
                        exchange.signal(1, DIRECT)?;
                        exchange.wait(0, DIRECT)?;
                    }
                    let rows = batch.rows;
                    let partial_decode = (self.kind == ExpertV2SourceKind::Decode)
                        .then(|| self.engine.partial_cache.as_ref().and_then(|p| p.layer_entry(layer)))
                        .flatten();
                    let ticket = if matches!(partial_decode, Some((_, true))) {
                        // Complete layer filled in partial cache (`skip_spark == true`): execute locally in land_experts.
                        None
                    } else {
                        let waves = self.waves.as_mut().context("Hy4 Spark route without active SparkLink")?;
                        let identity = self.engine.next_identity;
                        self.engine.next_identity = identity.checked_add(1).context("Hy4 Spark identity exhausted")?;
                        let version = self.engine.placement_version;
                        let dtype = ExpertV2Dtype::Fp8E4m3Ue8m0K32;
                        let wire_row_bytes = dtype.row_bytes(LATENT_H)?;
                        let kind = self.kind;
                        let origins: Vec<(u64, u64)> = unit
                            .segments
                            .iter()
                            .flat_map(|seg| seg.tokens.clone().map(move |pos| (seg.sequence as u64 + 1, pos as u64)))
                            .collect();
                        let packed = unit.reply_origins()?;
                        let combined = if kind == ExpertV2SourceKind::Prefill {
                            packed
                                .as_ref()
                                .map_or_else(|| spark_waves::single_reply_eligible(rows, kind), |o| o.combined_reply_eligible())
                        } else {
                            spark_waves::single_reply_eligible(rows, kind)
                        };
                        let source = unit.sequence as u64 + 1;
                        let start = unit.rows.start;
                        let r0 = &self.engine.ranks[0];
                        let build: spark_waves::BuildRequest = Box::new(move |routes, wire| {
                            let mut req = build_hy4_spark_request(identity, version, layer, source, start, rows, dtype, routes, wire)?;
                            if let Some(packed) = packed {
                                packed.apply(&mut req)?;
                            }
                            ensure!(origins.len() == req.rows.len(), "Hy4 Spark origin count differs");
                            for (row, &(src_id, pos)) in req.rows.iter_mut().zip(&origins) {
                                row.source_request_id = src_id;
                                row.token_position = pos;
                                row.source_kind = kind;
                            }
                            Ok(req)
                        });
                        if let Some((bitset_off, false)) = partial_decode {
                            let partial = self.engine.partial_cache.as_ref().expect("partial cache present");
                            let (rtx_ids_slice, cold_masks_slice, _) = partial.split_buffers(rows, TOPK, LATENT_H)?;
                            let bitset_ptr = partial.bitset_ptr(bitset_off);
                            let staging = RouteStaging::with_masks(rows, TOPK, wire_row_bytes)?;
                            Some(r0.device.run(|| {
                                // SAFETY: route_ids, bitset, rtx_ids, cold_masks, route_weights, and wire_in
                                // are live admitted rank-0 device buffers of `rows` rows on `r0.stream`.
                                unsafe {
                                    r0.device.library.split_routes_by_bitset(
                                        r0.shared.route_ids.buffer.ptr,
                                        bitset_ptr,
                                        rtx_ids_slice.ptr,
                                        cold_masks_slice.ptr,
                                        rows,
                                        TOPK,
                                        EXPERTS,
                                        r0.stream.raw,
                                    )?;
                                    waves.send_masked(
                                        rows,
                                        rows * LATENT_H * 2,
                                        staging,
                                        [
                                            r0.shared.route_ids.buffer,
                                            r0.shared.route_weights.buffer,
                                            r0.shared.wire_in.buffer,
                                        ],
                                        cold_masks_slice,
                                        r0.stream.raw,
                                        combined,
                                        build,
                                    )
                                }
                            })?)
                        } else {
                            let staging = RouteStaging::new(rows, TOPK, wire_row_bytes)?;
                            Some(r0.device.run(|| {
                                // SAFETY: admitted rank-0 scratch owns route_ids/route_weights/wire_in on r0.stream.
                                unsafe {
                                    waves.send(
                                        rows,
                                        rows * LATENT_H * 2,
                                        staging,
                                        [
                                            r0.shared.route_ids.buffer,
                                            r0.shared.route_weights.buffer,
                                            r0.shared.wire_in.buffer,
                                        ],
                                        r0.stream.raw,
                                        combined,
                                        build,
                                    )
                                }
                            })?)
                        }
                    };
                    // Waves::send copies route_ids, route_weights and wire_in to slot-owned staging
                    // in stream order, then publishes staged. The shared FFN reads wave.y and writes
                    // ffn_gate/up/act, native projection scratch and wave.shared_out/shared_f32 only.
                    // Queue it now so Spark work overlaps it, before land/reduce and TP2 FFN exchange.
                    self.engine.run_spark_shared_ffn(layer, batch)?;
                    if !batch.graphed {
                        self.engine.record_expert_usage(layer, batch)?;
                    }
                    if self.kind == ExpertV2SourceKind::Decode && self.single_unit {
                        self.engine.prefetch_l2(layer)?;
                    }
                    Ok(ticket)
                }
                fn land_experts(&mut self, layer: usize, unit: &Unit, ticket: Option<WaveTicket>) -> Result<()> {
                    let batch = self
                        .active
                        .get_mut(unit.slot)
                        .and_then(Option::as_mut)
                        .context("Hy4 land_experts without active unit")?;
                    let rows = batch.rows;
                    let partial_decode = (self.kind == ExpertV2SourceKind::Decode)
                        .then(|| self.engine.partial_cache.as_ref().and_then(|p| p.layer_entry(layer)))
                        .flatten();
                    if let Some((_, skip_spark)) = partial_decode {
                        let r0 = &self.engine.ranks[0];
                        if skip_spark {
                            ensure!(
                                ticket.is_none(),
                                "Hy4 complete partial layer {layer} unexpectedly sent Spark wave"
                            );
                            r0.device.run(|| {
                                r0.local_exl3(layer, 1, batch.usage_phase, rows, self.engine.skip_routed_experts)
                            })?;
                            return self.engine.finish_ffn_combine_and_post(layer, batch, false);
                        }
                        let ticket = ticket.context("Hy4 masked land_experts missing WaveTicket")?;
                        let slot = ticket.slot();
                        let (rtx_ids_slice, _, hot_latent_slice) = self
                            .engine
                            .partial_cache
                            .as_ref()
                            .expect("partial cache present")
                            .split_buffers(rows, TOPK, LATENT_H)?;
                        // Overlap hot RTX experts on GPU 0 with the in-flight masked Spark wave before `waves.land`.
                        r0.device.run(|| {
                            r0.local_exl3_masked(
                                layer,
                                batch.usage_phase,
                                rows,
                                rtx_ids_slice,
                                hot_latent_slice,
                                self.engine.skip_routed_experts,
                            )
                        })?;
                        let waves = self.waves.as_mut().context("Hy4 Spark land without active SparkLink")?;
                        r0.device.run(|| {
                            waves.land(ticket, r0.stream.raw)?;
                            // SAFETY: `hot_latent_slice` holds BF16 RTX hot latent sum on `r0.stream`;
                            // Spark cold planes reduce with `hot_latent_slice` into disjoint `routed_latent`.
                            unsafe {
                                waves.reduce(
                                    slot,
                                    hot_latent_slice.ptr.cast(),
                                    r0.shared.routed_latent.buffer.ptr.cast(),
                                    rows,
                                    r0.stream.raw,
                                )
                            }
                        })?;
                        return self.engine.finish_ffn_combine_and_post(layer, batch, false);
                    }
                    let ticket = ticket.context("Hy4 land_experts missing WaveTicket")?;
                    let slot = ticket.slot();
                    let waves = self.waves.as_mut().context("Hy4 Spark land without active SparkLink")?;
                    let r0 = &self.engine.ranks[0];
                    r0.device.run(|| {
                        waves.land(ticket, r0.stream.raw)?;
                        // SAFETY: wave landed on r0.stream before reduction into rank-0 routed_latent.
                        unsafe {
                            waves.reduce(
                                slot,
                                std::ptr::null(),
                                r0.shared.routed_latent.buffer.ptr.cast(),
                                rows,
                                r0.stream.raw,
                            )
                        }
                    })?;
                    if batch.residual_rank != 0 {
                        self.engine.move_plane(0, r0.shared.routed_latent.buffer,
                            self.engine.ranks[batch.residual_rank].shared.routed_latent.buffer, rows * LATENT_H * 2)?;
                    }
                    self.engine.finish_ffn_combine_and_post(layer, batch, false)
                }
                fn end_unit(&mut self, unit: &Unit) -> Result<()> {
                    let batch = self
                        .active
                        .get_mut(unit.slot)
                        .and_then(Option::as_mut)
                        .context("Hy4 end_unit without active unit")?;
                    let mode = if unit.layers.end == self.engine.cfg.layers {
                        (self.head_mode)(unit)
                    } else {
                        HeadMode::None
                    };
                    self.engine.finish_head(batch, mode, &mut |row_off, logits| (self.on_tile)(unit, row_off, logits))?;
                    if unit.layers.end < self.engine.cfg.layers {
                        let wave = &self.engine.ranks[batch.residual_rank].waves[batch.wave_slot];
                        let buf = if batch.use_a { wave.r_a.buffer } else { wave.r_b.buffer };
                        self.engine.partial_residual = Some(slice_buf(buf, 0, batch.rows * HC * H * 2)?);
                    }
                    Ok(())
                }
                fn commit_unit(&mut self, unit: &Unit) -> Result<()> {
                    let batch = self
                        .active
                        .get_mut(unit.slot)
                        .and_then(Option::take)
                        .context("Hy4 commit_unit without active unit")?;
                    // End-of-unit boundary: only wait for the source DMA, not the layers.
                    for group in &mut self.engine.metadata_uploads {
                        group[unit.slot].retire()?;
                    }
                    for m in &batch.members {
                        let p = &mut self.placements[m.sequence];
                        p.len = m.pos_start + m.row_len;
                        if !self.engine.verifying {
                            p.state_len = p.len;
                            p.engram_tail = m.next_engram_tail;
                        }
                    }
                    Ok(())
                }
            }
            let mut hooks = Hooks {
                engine: self,
                waves,
                placements,
                initial_starts: &initial_starts,
                call_ends: &call_ends,
                staged_frontiers,
                staged_engram_tails,
                sources,
                priority,
                kind,
                single_wave,
                single_unit: units.len() == 1,
                head_mode,
                on_tile,
                active: (0..run_waves).map(|_| None).collect(),
            };
            run_prefill_units(&mut hooks, units, run_waves)?;
            if spark.is_some() {
                spark_waves::healthy()?;
            }
            Ok(())
        })();
        self.spark = spark;
        let online_end = if let Some(partial) = &mut self.partial_cache {
            // SAFETY: `lead_stream` is the exact same live GPU 0 compute stream used in `begin_step`,
            // `online_step` is its returned token, and any error drains streams via `self.terminate()`.
            lead_device.run(|| unsafe { partial.end_step(online_step, lead_stream) })
        } else {
            Ok(())
        };
        let completed = if graph_cycle_started {
            if result.is_ok() && online_end.is_ok() { self.end_graph_cycle() } else {
                if let Some(cycles) = self.graph_cycles.borrow_mut().as_mut() { cycles.abandon(); }
                Ok(())
            }
        } else { Ok(()) };
        let result = result.and(online_end).and(completed);
        if result.is_err() {
            self.terminate();
        }
        result
    }

    /// Run a single-token decode step (`ReadPriority::Decode`) through layers `0..=last_layer` (golden API).
    pub fn forward_decode_step(
        &mut self,
        token: u32,
        last_layer: usize,
        compute_head: bool,
    ) -> Result<Vec<f32>> {
        ensure!(last_layer < self.cfg.layers, "last_layer {last_layer} >= {}", self.cfg.layers);
        let pos_start = self.golden_placement.len;
        let unit = Unit {
            index: 0,
            sequence: 0,
            segments: vec![UnitSegment {
                sequence: 0,
                rows: 0..1,
                tokens: pos_start..pos_start + 1,
                prompt_end: true,
                snapshot: false,
                head: compute_head,
            }],
            rows: pos_start..pos_start + 1,
            layers: 0..last_layer + 1,
            slot: 0,
            barrier: false,
        };
        let vocab = self.cfg.vocab_size;
        let mut all_logits = if compute_head && last_layer + 1 == self.cfg.layers {
            vec![0f32; vocab]
        } else {
            Vec::new()
        };
        let mut placement = [self.golden_placement.clone()];
        let library = self.library();
        let mode = if compute_head { HeadMode::Suffix(0) } else { HeadMode::None };
        let tok = [token];
        self.run_units(
            &mut placement,
            &[&tok],
            &[unit],
            ReadPriority::Decode,
            |_| mode,
            &mut |_, _, logits| {
                let tile = logits.to_host(library)?;
                all_logits.copy_from_slice(&tile);
                Ok(())
            },
        )?;
        self.golden_placement = placement.into_iter().next().unwrap();
        if !compute_head || last_layer + 1 < self.cfg.layers {
            self.drain()?;
        }
        Ok(all_logits)
    }

    /// Run a contiguous single-sequence span through layers `0..=last_layer` across `self.prefill_waves`
    /// wave slots (multi-wave golden verification).
    pub fn forward_span(&mut self, tokens: &[u32], unit_rows: usize, last_layer: usize) -> Result<Vec<f32>> {
        use crate::shared::prefill_pipeline::sequence_units;
        ensure!(!tokens.is_empty() && unit_rows > 0 && unit_rows <= self.max_rows, "invalid Hy4 span geometry");
        ensure!(last_layer < self.cfg.layers, "last_layer {last_layer} >= {}", self.cfg.layers);
        let start = self.golden_placement.len;
        let mut units = sequence_units(tokens.len(), unit_rows, self.prefill_waves, last_layer + 1)?;
        let last_idx = units.len() - 1;
        for (i, u) in units.iter_mut().enumerate() {
            let u_start = start + u.rows.start;
            let u_end = start + u.rows.end;
            u.rows = u_start..u_end;
            u.segments = vec![UnitSegment {
                sequence: 0,
                rows: 0..u.rows.len(),
                tokens: u_start..u_end,
                prompt_end: i == last_idx,
                snapshot: false,
                head: last_layer + 1 == self.cfg.layers,
            }];
        }
        let vocab = self.cfg.vocab_size;
        let mut all_logits = if last_layer + 1 == self.cfg.layers {
            vec![0f32; tokens.len() * vocab]
        } else {
            Vec::new()
        };
        let mut placement = [self.golden_placement.clone()];
        let library = self.library();
        let mode = if last_layer + 1 == self.cfg.layers {
            HeadMode::Suffix(0)
        } else {
            HeadMode::None
        };
        self.run_units(
            &mut placement,
            &[tokens],
            &units,
            ReadPriority::Prefill,
            |_| mode,
            &mut |u, row_off, logits| {
                let tile = logits.to_host(library)?;
                let dst = (u.rows.start - start + row_off) * vocab;
                all_logits[dst..dst + tile.len()].copy_from_slice(&tile);
                Ok(())
            },
        )?;
        self.golden_placement = placement.into_iter().next().unwrap();
        if last_layer + 1 < self.cfg.layers {
            self.drain()?;
        }
        Ok(all_logits)
    }

    /// Run a contiguous single-sequence chunk through layers `0..=last_layer` (golden API).
    pub fn forward_chunk(&mut self, tokens: &[u32], last_layer: usize) -> Result<Vec<f32>> {
        self.forward_chunk_opts(tokens, last_layer, true)
    }

    /// Run a contiguous single-sequence chunk through layers `0..=last_layer`, optionally skipping
    /// the terminal vocabulary head when `compute_head == false` (prefix prefill before `N=1` decode).
    pub fn forward_chunk_opts(
        &mut self,
        tokens: &[u32],
        last_layer: usize,
        compute_head: bool,
    ) -> Result<Vec<f32>> {
        let rows = tokens.len();
        ensure!(rows > 0 && rows <= self.max_rows, "Hy4 chunk rows {rows} outside 1..={}", self.max_rows);
        ensure!(last_layer < self.cfg.layers, "last_layer {last_layer} >= {}", self.cfg.layers);
        let pos_start = self.golden_placement.len;
        let unit = Unit {
            index: 0,
            sequence: 0,
            segments: vec![UnitSegment {
                sequence: 0,
                rows: 0..rows,
                tokens: pos_start..pos_start + rows,
                prompt_end: true,
                snapshot: false,
                head: compute_head,
            }],
            rows: pos_start..pos_start + rows,
            layers: 0..last_layer + 1,
            slot: 0,
            barrier: false,
        };
        let vocab = self.cfg.vocab_size;
        let mut all_logits = if compute_head && last_layer + 1 == self.cfg.layers {
            vec![0f32; rows * vocab]
        } else {
            Vec::new()
        };
        let mut placement = [self.golden_placement.clone()];
        let library = self.library();
        let mode = if compute_head { HeadMode::Suffix(0) } else { HeadMode::None };
        self.run_units(
            &mut placement,
            &[tokens],
            &[unit],
            ReadPriority::Prefill,
            |_| mode,
            &mut |_, row_off, logits| {
                let tile = logits.to_host(library)?;
                let dst = row_off * vocab;
                all_logits[dst..dst + tile.len()].copy_from_slice(&tile);
                Ok(())
            },
        )?;
        self.golden_placement = placement.into_iter().next().unwrap();
        if !compute_head || last_layer + 1 < self.cfg.layers {
            self.drain()?;
        }
        Ok(all_logits)
    }

    /// Prove byte-identity of logits and `engram_tail` across multi-wave single-sequence execution
    /// AND concurrent two-sequence execution (`prompt_a` in wave `k`, `prompt_b` in wave `k+1`)
    /// versus solo `waves=1` execution, while asserting disjoint per-wave Engram buffers.
    pub fn verify_concurrent_two_seq_waves(
        &mut self,
        prompt_a: &[u32],
        prompt_b: &[u32],
        unit_rows: usize,
        last_layer: usize,
    ) -> Result<super::super::hy4_common::golden::TwoSeqWaveProof> {
        super::super::hy4_common::golden::verify_concurrent_two_seq_waves(
            self,
            prompt_a,
            prompt_b,
            unit_rows,
            last_layer,
        )
    }

    /// Read only the active rows of the last completed partial golden unit.
    pub fn read_residual_f32(&self) -> Result<Vec<f32>> {
        let buf = self.partial_residual.context("no completed partial Hy4 golden unit")?;
        let mut raw = vec![0u8; buf.bytes];
        self.copy_diagnostic(buf, &mut raw)?;
        Ok(raw
            .chunks_exact(2)
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
            .collect())
    }
}

impl super::super::hy4_common::golden::TwoSeqWaveEngine for Hy4Engine<'_> {
    type Placement = Hy4Placement;

    fn gpus(&self) -> usize { self.ranks.len() }
    fn prefill_waves(&self) -> usize { self.prefill_waves }
    fn max_sequences(&self) -> usize { self.max_sequences }
    fn max_rows(&self) -> usize { self.max_rows }
    fn max_pages(&self) -> usize { self.max_pages }
    fn context_split(&self) -> bool { self.context_split }
    fn layers(&self) -> usize { self.cfg.layers }
    fn vocab_size(&self) -> usize { self.cfg.vocab_size }
    fn check_wave_buffers(&self) -> Result<Vec<String>> {
        self.assert_disjoint_wave_engram_buffers()?;
        Ok(self.wave_engram_buffer_summary())
    }
    fn reset_for_wave_proof(&mut self) -> Result<()> { self.reset() }
    fn make_wave_placement(&self, pages: Vec<u32>, slot: usize) -> Hy4Placement {
        Hy4Placement::new(pages, slot, self.cfg.engram_pad_id)
    }
    fn placement_tail(&self, placement: &Hy4Placement) -> [u32; 2] { placement.engram_tail }
    fn run_wave_units(
        &mut self,
        placements: &mut [Hy4Placement],
        sources: &[&[u32]],
        units: &[Unit],
        on_tile: &mut dyn FnMut(&Unit, usize, &[f32]) -> Result<()>,
    ) -> Result<()> {
        let library = self.library();
        self.run_units(
            placements,
            sources,
            units,
            ReadPriority::Prefill,
            |_| HeadMode::Suffix(0),
            &mut |u, row_off, logits| {
                let tile = logits.to_host(library)?;
                on_tile(u, row_off, &tile)
            },
        )
    }
}

impl Drop for Hy4Engine<'_> {
    fn drop(&mut self) {
        self.terminate();
    }
}

/// Runs the online expert-cache `begin_step` phase after a decode graph cycle may have started.
///
/// `OnlineStepDriver::begin_step` reserves a ring slot and opens a lane epoch before submitting
/// metadata copies in chunks; if a later chunk fails after earlier copies are already queued,
/// propagating the error without retiring the engine would leave it reusable with an active graph
/// cycle, an unfinished lane epoch, and partially updated device metadata. On any error this
/// helper abandons the started graph cycle (if any) and calls `terminate` (draining streams and
/// retiring the engine) before returning the error.
pub(super) fn begin_online_step_or_terminate<S, T>(
    state: &mut S,
    graph_cycle_started: bool,
    begin_step: impl FnOnce(&mut S) -> Result<Option<T>>,
    abandon_graph_cycle: impl FnOnce(&mut S),
    terminate: impl FnOnce(&mut S),
) -> Result<Option<T>> {
    match begin_step(state) {
        Ok(step) => Ok(step),
        Err(err) => {
            if graph_cycle_started {
                abandon_graph_cycle(state);
            }
            terminate(state);
            Err(err)
        }
    }
}

/// Advance staged frontier and rolling Engram tail on `begin_unit` before any predecessor wave commits.
fn stage_segment_frontier_and_tail(
    sequence: usize,
    token_start: usize,
    tok_slice: &[u32],
    staged_frontiers: &mut [usize],
    staged_engram_tails: &mut [[u32; 2]],
) -> Result<(usize, usize, [u32; 2], [u32; 2])> {
    let pos_start = *staged_frontiers
        .get(sequence)
        .with_context(|| format!("Hy4 staged frontier sequence {sequence} out of range"))?;
    ensure!(
        token_start == pos_start,
        "Hy4 segment start {token_start} differs from staged frontier {pos_start}"
    );
    let cur_tail = *staged_engram_tails
        .get(sequence)
        .with_context(|| format!("Hy4 staged Engram tail sequence {sequence} out of range"))?;
    let pos_end = pos_start
        .checked_add(tok_slice.len())
        .context("Hy4 staged frontier overflow")?;
    let next_tail = advance_tail(cur_tail, tok_slice, tok_slice.len());
    staged_frontiers[sequence] = pos_end;
    staged_engram_tails[sequence] = next_tail;
    Ok((pos_start, pos_end, cur_tail, next_tail))
}

#[allow(clippy::too_many_arguments)]
/// `src` is local to this verify member; `dst` is inside its live pending group.
fn accepted_pending_copy(start: usize, accepted: usize) -> Option<(usize, usize, usize)> {
    let old = start % 4;
    let new = (start + accepted) % 4;
    match new {
        0 => None,
        _ if old + accepted < 4 => Some((0, old, accepted)),
        _ => Some((accepted - new, 0, new)),
    }
}

fn build_hy4_spark_request(
    identity: u64,
    version: u64,
    layer: usize,
    source: u64,
    start: usize,
    rows: usize,
    dtype: ExpertV2Dtype,
    routes: Vec<ExpertProtocolV2RouteEntry>,
    wire: bytes::Bytes,
) -> Result<ExpertProtocolV2Request> {
    ensure!(
        identity > 0 && version > 0 && source > 0 && (1..42).contains(&layer) && (1..=4096).contains(&rows),
        "Hy4 Spark request geometry/identity differs (layer={layer}, rows={rows})"
    );
    let descriptors = (0..rows)
        .map(|row| ExpertProtocolV2RowDescriptor {
            row_id: (start + row) as u64,
            source_kind: ExpertV2SourceKind::Prefill,
            source_request_id: source,
            token_position: (start + row) as u64,
            route_offset: (row * TOPK) as u32,
            route_count: TOPK as u32,
        })
        .collect();
    let mut request = ExpertProtocolV2Request::new_bytes(
        identity,
        version,
        u32::try_from(layer)?,
        LATENT_H as u32,
        dtype,
        descriptors,
        routes,
        wire,
    )?;
    request.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
    Ok(request)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rank_drains_before_release_and_keeps_its_stream_for_its_experts() -> anyhow::Result<()> {
        let _: for<'r, 'a> fn(&'r RankRuntime<'a>) -> &'r RefCell<Option<Exl3Lane<'a>>> = |rank| &rank.onboarded_experts;
        crate::families::hy4_common::drain::assert_rank_drains_before_release(include_str!("execution.rs"))
    }

    #[test]
    fn graph_cycles_complete_by_event_and_drain_only_on_first_touch() {
        let source = include_str!("execution.rs").split("\n#[cfg(test)]\nmod tests").next().unwrap();
        assert!(source.contains("graph_device::EventCycles::new("), "Hy4-flash must construct shared EventCycles over rank streams");
        assert!(!source.contains("observe_completed"), "Hy4-flash completion must not credit host-drain epochs");
        let end = source.split("    fn end_graph_cycle(").nth(1).unwrap()
            .split("    pub(super) fn graph_completed(").next().unwrap();
        let complete = end.find("cycles.complete()").unwrap();
        let first_touch = end.find("first_touch_pending()").unwrap();
        assert!(complete < first_touch, "cycle completes by event before the first-touch check");
        assert!(end[first_touch..].contains("self.drain()"), "only first-touch settlement drains");
        assert_eq!(end.matches("self.drain()").count(), 1);
        let completed = source.split("    pub(super) fn graph_completed(").nth(1).unwrap()
            .split("    pub fn library(").next().unwrap();
        assert!(!completed.contains("drain") && !completed.contains("complete()"), "golden polling never submits a cycle");
        let run = source.split("    pub fn run_units(").nth(1).unwrap();
        assert!(run.find("self.begin_graph_cycle()?").unwrap() < run.find("run_prefill_units(").unwrap());
        assert!(run.find("run_prefill_units(").unwrap() < run.find("self.end_graph_cycle()").unwrap());
        assert!(run.contains("cycles.abandon()"));
        let draft = source.split("    pub(super) fn draft_propose(").nth(1).unwrap()
            .split("    fn set_graph_cycle(").next().unwrap();
        assert!(draft.find("self.begin_graph_cycle()?").unwrap() < draft.find("draft.propose(").unwrap());
        assert!(draft.contains("self.end_graph_cycle()?") && draft.contains("cycles.abandon()"));
    }

    #[test]
    fn partial_verify_commits_only_the_accepted_indexer_and_engram_tail() {
        // Exercise every C4 alignment and every rejection position, including
        // history-copy extensions that cross several compressed groups.
        for start in 0..8 {
            for proposed in 1..=16 {
                let tokens = (0..start + proposed).map(|i| i as u32 + 10).collect::<Vec<_>>();
                let old = advance_tail([0, 0], &tokens[..start], start);
                for keep in 1..=proposed {
                    let mut pending = [0u32; 3];
                    pending[..start % 4].copy_from_slice(&tokens[start - start % 4..start]);
                    if let Some((src, dst, rows)) = accepted_pending_copy(start, keep) {
                        pending[dst..dst + rows].copy_from_slice(&tokens[start + src..start + src + rows]);
                    }
                    let end = start + keep;
                    assert_eq!(&pending[..end % 4], &tokens[end - end % 4..end]);
                    assert_eq!(advance_tail(old, &tokens[start..], keep), advance_tail([0, 0], &tokens[..end], end));
                }
            }
        }
    }

    #[test]
    fn hy4_spark_request_uses_latent_1536_k16_fp8k32_compact_bf16() -> Result<()> {
        let routes: Vec<ExpertProtocolV2RouteEntry> = (0..32)
            .map(|i| ExpertProtocolV2RouteEntry {
                row_index: i / 16,
                expert_id: i,
                gate_weight: 0.0625,
            })
            .collect();
        let req = build_hy4_spark_request(
            7,
            1,
            15,
            3,
            100,
            2,
            ExpertV2Dtype::Fp8E4m3Ue8m0K32,
            routes,
            vec![0u8; 2 * (1536 + 1536 / 32)].into(),
        )?;
        assert_eq!(req.header.hidden_dim, 1536);
        assert_eq!(req.header.hidden_dtype, ExpertV2Dtype::Fp8E4m3Ue8m0K32);
        assert_eq!(req.header.hidden_row_stride_bytes, 1584);
        assert_eq!(req.rows[0].route_count, 16);
        assert_eq!(req.rows[1].route_offset, 16);
        assert_ne!(req.header.flags & EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16, 0);
        assert!(build_hy4_spark_request(7, 1, 0, 3, 0, 1, ExpertV2Dtype::Fp8E4m3Ue8m0K32, vec![], vec![].into()).is_err());
        Ok(())
    }

    #[test]
    fn staged_engram_tails_advance_on_stage_across_waves_1_2_3() -> Result<()> {
        use crate::shared::prefill_pipeline::{prefill_schedule, sequence_units, Step};
        use cuteafd_loader_hy4::{families::hy4_flash::engram::Hy4EngramHasher, families::hy4_flash::engram::Hy4EngramHistory};

        let pad = 0u32;
        let prompt_a: Vec<u32> = (0..1536u32).map(|i| 100 + (i * 37) % 1000).collect();
        let prompt_b: Vec<u32> = (0..1536u32).map(|i| 2000 + (i * 53) % 1000).collect();
        let unit_rows = 512usize;
        let layers = 4usize;
        let routes = vec![FfnRoute::Local, FfnRoute::Spark, FfnRoute::Local, FfnRoute::Spark];

        // Synthetic Engram hasher to prove hashed row IDs across wave boundaries match unchunked hashing.
        let mut vocab_map = BTreeMap::new();
        vocab_map.insert(1usize, vec![997u64; 16]);
        let cfg = Hy4FlashConfig {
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
            engram_layers: vec![1],
            engram_vocab_sizes: vocab_map,
            engram_max_ngram_size: 3,
            engram_n_embed_per_ngram: 768,
            engram_n_head_per_ngram: 8,
            engram_pad_id: pad,
            engram_seed: 10_007,
            engram_fp8_embedding: true,
            engram_lookup_table_size: 4096,
            image_token_id: 120_120,
            video_token_id: 120_124,
            eos: vec![120_025],
        };
        let lookup: Vec<i32> = (0..4096i32).collect();
        let hasher = Hy4EngramHasher::new(&cfg, 1, lookup)?;
        let mut expected_rows_a = Vec::new();
        let mut hist_a = Hy4EngramHistory(vec![pad, pad]);
        hasher.hash(&mut hist_a, &prompt_a, &mut expected_rows_a)?;
        let mut expected_rows_b = Vec::new();
        let mut hist_b = Hy4EngramHistory(vec![pad, pad]);
        hasher.hash(&mut hist_b, &prompt_b, &mut expected_rows_b)?;

        // (1) Single-sequence across waves=1, 2, 3: Begin(unit 1) executes BEFORE Commit(unit 0).
        let mut ref_records = Vec::new();
        let mut ref_final_tail = [0u32; 2];
        for waves in [1usize, 2, 3] {
            let mut units = sequence_units(prompt_a.len(), unit_rows, waves, layers)?;
            for u in &mut units {
                let span = u.rows.clone();
                u.segments = vec![UnitSegment {
                    sequence: 0,
                    rows: 0..span.len(),
                    tokens: span,
                    prompt_end: false,
                    snapshot: false,
                    head: false,
                }];
            }
            let steps = prefill_schedule(&routes, &units, waves)?;
            let mut committed_tail = [pad, pad];
            let mut staged_frontiers = vec![0usize];
            let mut staged_tails = vec![[pad, pad]];
            let mut in_flight: Vec<Option<[u32; 2]>> = vec![None; waves];
            let mut unit_records: Vec<([u32; 2], Vec<u32>)> = Vec::new();
            let mut hashed_rows = Vec::new();
            let mut saw_uncommitted_overlap = false;

            for step in steps {
                match step {
                    Step::Begin { unit } => {
                        let u = &units[unit];
                        let seg = &u.segments[0];
                        let tok_slice = &prompt_a[seg.tokens.clone()];
                        if unit > 0 && committed_tail == [pad, pad] {
                            saw_uncommitted_overlap = true;
                        }
                        let (_, _, cur_tail, next_tail) = stage_segment_frontier_and_tail(
                            seg.sequence,
                            seg.tokens.start,
                            tok_slice,
                            &mut staged_frontiers,
                            &mut staged_tails,
                        )?;
                        assert!(in_flight[u.slot].is_none(), "wave slot collision at unit {unit}");
                        in_flight[u.slot] = Some(next_tail);
                        unit_records.push((cur_tail, tok_slice.to_vec()));
                        let mut h = Hy4EngramHistory(cur_tail.to_vec());
                        hasher.hash(&mut h, tok_slice, &mut hashed_rows)?;
                    }
                    Step::Commit { unit } => {
                        let u = &units[unit];
                        committed_tail = in_flight[u.slot].take().expect("active wave on commit");
                    }
                    _ => {}
                }
            }
            if waves > 1 {
                assert!(saw_uncommitted_overlap, "waves={waves} must begin unit 1 before unit 0 commits");
            }
            assert_eq!(hashed_rows, expected_rows_a, "waves={waves} hashed Engram rows diverged across wave boundaries");
            assert_eq!(committed_tail, [prompt_a[prompt_a.len() - 2], prompt_a[prompt_a.len() - 1]]);
            if waves == 1 {
                ref_records = unit_records;
                ref_final_tail = committed_tail;
            } else {
                assert_eq!(unit_records, ref_records, "waves={waves} staged (cur_tail, tokens) diverged from waves=1");
                assert_eq!(committed_tail, ref_final_tail, "waves={waves} committed engram_tail diverged from waves=1");
            }
        }

        // (2) Two sequences interleaved (prompt A in wave k, prompt B in wave k+1) at waves=2 and 3.
        for waves in [2usize, 3] {
            let mut units = Vec::new();
            let mut idx = 0usize;
            for step in 0..(prompt_a.len() / unit_rows) {
                let span = step * unit_rows..(step + 1) * unit_rows;
                for seq in [0usize, 1] {
                    units.push(Unit {
                        index: idx,
                        sequence: seq,
                        segments: vec![UnitSegment {
                            sequence: seq,
                            rows: 0..span.len(),
                            tokens: span.clone(),
                            prompt_end: false,
                            snapshot: false,
                            head: false,
                        }],
                        rows: span.clone(),
                        layers: 0..layers,
                        slot: idx % waves,
                        barrier: false,
                    });
                    idx += 1;
                }
            }
            let steps = prefill_schedule(&routes, &units, waves)?;
            let mut committed = [[pad, pad]; 2];
            let mut staged_frontiers = vec![0usize; 2];
            let mut staged_tails = vec![[pad, pad]; 2];
            let mut in_flight: Vec<Option<(usize, [u32; 2])>> = vec![None; waves];
            let mut hashed = [Vec::new(), Vec::new()];
            let sources = [&prompt_a[..], &prompt_b[..]];

            for step in steps {
                match step {
                    Step::Begin { unit } => {
                        let u = &units[unit];
                        let seg = &u.segments[0];
                        let tok_slice = &sources[seg.sequence][seg.tokens.clone()];
                        let (_, _, cur_tail, next_tail) = stage_segment_frontier_and_tail(
                            seg.sequence,
                            seg.tokens.start,
                            tok_slice,
                            &mut staged_frontiers,
                            &mut staged_tails,
                        )?;
                        assert!(in_flight[u.slot].is_none());
                        in_flight[u.slot] = Some((seg.sequence, next_tail));
                        let mut h = Hy4EngramHistory(cur_tail.to_vec());
                        hasher.hash(&mut h, tok_slice, &mut hashed[seg.sequence])?;
                    }
                    Step::Commit { unit } => {
                        let (seq, tail) = in_flight[units[unit].slot].take().expect("active wave");
                        committed[seq] = tail;
                    }
                    _ => {}
                }
            }
            assert_eq!(hashed[0], expected_rows_a);
            assert_eq!(hashed[1], expected_rows_b);
            assert_eq!(committed[0], [prompt_a[prompt_a.len() - 2], prompt_a[prompt_a.len() - 1]]);
            assert_eq!(committed[1], [prompt_b[prompt_b.len() - 2], prompt_b[prompt_b.len() - 1]]);
        }
        Ok(())
    }

    #[test]
    fn loader_admitted_attn_scratch_covers_runtime_requirement() -> Result<()> {
        let cfg = Hy4FlashConfig {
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
        };
        for tp in [1usize, 2] {
            for decode_rows in [1usize, 32, 64, 128] {
                let required = mla_split_scratch_bytes(decode_rows, tp);
                for unit_rows in [1usize, 64, 128, 512, 2752, 4096] {
                    let capacity_rows = unit_rows.max(decode_rows);
                    for rank in 0..tp {
                        let layout = SharedScratchLayout::new(
                            &cfg,
                            rank,
                            tp,
                            capacity_rows,
                            decode_rows,
                            64,
                            16,
                            cfg.vocab_size / tp,
                        )?;
                        let admitted = layout
                            .arena
                            .view("attn_scratch")
                            .context("missing attn_scratch view")?
                            .bytes();
                        assert!(
                            admitted >= required,
                            "tp={tp} rank={rank} unit_rows={unit_rows} decode_rows={decode_rows}: loader admitted attn_scratch {admitted} < runtime required {required}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn context_split_local_complete_groups_matches_parity_partition() {
        for pos in 0..=512usize {
            let total_complete = pos / 4;
            let mut expected = [0usize; 2];
            for g in 0..total_complete {
                let logical_page = g / (PAGE_ROWS / 4);
                expected[context::page_owner(logical_page)] += 1;
            }
            assert_eq!(local_complete_groups(pos, 0), expected[0], "pos={pos} rank=0");
            assert_eq!(local_complete_groups(pos, 1), expected[1], "pos={pos} rank=1");
            assert_eq!(
                local_complete_groups(pos, 0) + local_complete_groups(pos, 1),
                total_complete,
                "pos={pos} parity sum"
            );
        }
    }

    #[test]
    fn tp2_spark_routed_skips_rank1_duplicate_router_and_quant() {
        // Pin #2604 item 7: only rank 0 runs the Spark router, latent down and quant.
        let prod = include_str!("execution.rs").split("#[cfg(test)]").next().unwrap();
        let frontend = prod.split("fn run_moe_frontend(").nth(1).unwrap()
            .split("fn run_spark_shared_ffn(").next().unwrap();
        assert_eq!(frontend.matches("else if rank == 0 {").count(), 2);
        // Graphed (keyed at the bucket rung under buckets) and eager.
        assert_eq!(frontend.matches("r.moe_router(&p, wave_slot, grows, routed_scale, phase)?;").count(), 1);
        assert_eq!(frontend.matches("r.moe_router(&p, wave_slot, rows, routed_scale, phase)?;").count(), 1);
    }
    #[test]
    fn spark_shared_runs_between_send_and_land() {
        let prod = include_str!("execution.rs").split("#[cfg(test)]").next().unwrap();
        let hook = prod.split("fn send_experts(").nth(1).unwrap()
            .split("fn land_experts(").next().unwrap();
        let router = hook.find("run_moe_frontend(layer, batch, false)").unwrap();
        let send = hook.find("waves.send(").unwrap();
        let shared = hook.find("run_spark_shared_ffn(layer, batch)").unwrap();
        let prefetch = hook.find("prefetch_l2(layer)").unwrap();
        assert!(router < send && send < shared && shared < prefetch);
        assert!(!prod.contains("GraphSection::SparkShared"));
        assert!(hook.contains("self.kind == ExpertV2SourceKind::Decode && self.single_unit"));
    }

    #[test]
    fn tp1_spark_decode_uses_fused_layer_sections() {
        let prod = include_str!("execution.rs").split("#[cfg(test)]").next().unwrap();
        let attn = prod.split("fn run_layer_attention(").nth(1).unwrap()
            .split("fn run_moe_frontend(").next().unwrap();
        let tp1_spark = attn.split("// Case 2A: TP1 Spark-routed layer").nth(1).unwrap()
            .split("// Case 2B: TP2 layer").next().unwrap();
        assert!(tp1_spark.contains("GraphSection::SwaSpark"));
        assert!(tp1_spark.contains("GraphSection::DsaPreScored"));
        assert!(tp1_spark.contains("GraphSection::DsaSparkPost"));
        assert!(tp1_spark.contains("r.finish_prev_and_attn_pre("));
        assert!(tp1_spark.contains("batch.router_fused_layer = Some(layer)"));
        assert!(!tp1_spark.contains("GraphSection::SwaAttn"));
        assert!(!tp1_spark.contains("GraphSection::SparkRouter"));

        let finish = prod.split("fn finish_ffn_combine_and_post(").nth(1).unwrap()
            .split("fn run_layer_local_ffn(").next().unwrap();
        assert!(finish.contains("if batch.can_defer_ffn {\n            batch.prev_ffn_deferred = Some(deferred_ffn);"));

        assert_eq!(
            super::super::graphs::tp1_spark_layer_sections(false, true, false),
            &[GraphSection::SwaSpark]
        );
        assert_eq!(
            super::super::graphs::tp1_spark_layer_sections(false, false, false),
            &[GraphSection::SwaSpark]
        );
        assert_eq!(
            super::super::graphs::tp1_spark_layer_sections(true, true, true),
            &[GraphSection::DsaPreScored, GraphSection::DsaSparkPost]
        );
    }

    #[test]
    fn tp2_spark_decode_eliminates_redundant_graph_boundaries_and_single_wave_barrier() {
        let prod = include_str!("execution.rs").split("#[cfg(test)]").next().unwrap();
        let frontend = prod.split("fn run_moe_frontend(").nth(1).unwrap()
            .split("fn run_spark_shared_ffn(").next().unwrap();
        let graphed_frontend = frontend.split("if batch.graphed {").nth(1).unwrap()
            .split("return Ok(());").next().unwrap();
        assert!(graphed_frontend.contains("r.shared_ffn(&p, gpus, wave_slot, grows, phase, false)?;"),
            "TP2 graphed SparkRouter must fuse rank-1 shared_ffn");

        let shared = prod.split("fn run_spark_shared_ffn(").nth(1).unwrap()
            .split("fn finish_ffn_combine_and_post(").next().unwrap();
        assert!(shared.contains("if batch.graphed && rank == 1"),
            "TP2 graphed run_spark_shared_ffn must skip rank 1 after SparkRouter fusion");
        assert!(!shared.contains("r.graphs.run("),
            "rank-0 shared_ffn must launch eagerly in the Spark RDMA shadow");

        let send = prod.split("fn send_experts(").nth(1).unwrap()
            .split("fn land_experts(").next().unwrap();
        assert!(send.contains("if self.engine.ranks.len() == 2 && !self.engine.whole_pair && !self.single_wave"),
            "single-wave decode must not emit the multi-wave DIRECT PEER_SLOT_ATTN barrier");
        assert!(!send.contains("self.engine.prefill_waves > 1"));

        let ctx_body = prod.split("fn run_dsa_context_split_body(").nth(1).unwrap()
            .split("fn run_layer_attention(").next().unwrap();
        assert!(!ctx_body.contains("r.graphs.run("),
            "short ContextSplit DSA hops stay eager between PeerExchange/ContextExchange boundaries");

        let tp2_attn = prod.split("// Case 2B: TP2 layer").nth(1).unwrap()
            .split("// Eager path").next().unwrap();
        assert!(tp2_attn.contains("GraphKey::with_prev_ffn(layer, grows, GraphSection::SwaAttn, has_prev_ffn)"),
            "TP2 SWA decode (single-row and multi-row verify) must capture swa_attn in one member-count-invariant SwaAttn section");
    }

    #[test]
    fn swa_metadata_padding_matches_b12x_resolve_row_bounds_bit_for_bit() {
        // Mirror b12x/integration/cuteafd/hy4_mla.py `_resolve_row_bounds`:
        // binary search over `cu_seqlens_q[0..=batch]` for each `query_row in 0..rows`.
        fn resolve_row_bounds(cu: &[i32], batch: usize, query_row: i32) -> (usize, i32, i32) {
            let mut lo = 0usize;
            let mut hi = batch;
            while lo < hi {
                let mid = (lo + hi) >> 1;
                if cu[mid + 1] <= query_row {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            (lo, cu[lo], cu[lo + 1])
        }

        fn to_i32s(bytes: &[u8]) -> Vec<i32> {
            bytes
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        }

        // Exact-row graphs pad to `rows`; a bucketed step pads to its rung, whose masked rows
        // `rows..graph_rows` exit before resolving any member.
        for (max_sequences, bucketed) in [1usize, 8, 16].into_iter().flat_map(|m| [(m, None), (m, Some(64))]) {
            for rows in 1..=64usize {
                let graph_rows = crate::families::hy4_common::live::graph_rows(bucketed, rows);
                let padded_batch = graphed_swa_batch(graph_rows, max_sequences);
                assert_eq!(padded_batch, graph_rows.min(max_sequences));
                for members_len in 1..=rows.min(max_sequences) {
                    // Build two distinct partitions of `rows` across `members_len` sequences:
                    // 0 = front-loaded (first sequence takes surplus), 1 = back-loaded (last takes surplus).
                    for skew in 0..2 {
                        let mut lens = vec![1usize; members_len];
                        let extra = rows - members_len;
                        if skew == 0 {
                            lens[0] += extra;
                        } else {
                            lens[members_len - 1] += extra;
                        }
                        let mut cu_bytes = Vec::new();
                        let mut seq_bytes = Vec::new();
                        let mut cursor = 0i32;
                        for (idx, &len) in lens.iter().enumerate() {
                            cu_bytes.extend_from_slice(&cursor.to_le_bytes());
                            let seqlen = (100 + idx * 37 + len) as i32;
                            seq_bytes.extend_from_slice(&seqlen.to_le_bytes());
                            cursor += len as i32;
                        }
                        cu_bytes.extend_from_slice(&(rows as i32).to_le_bytes());

                        let unpadded_cu = to_i32s(&cu_bytes);
                        let unpadded_seq = to_i32s(&seq_bytes);

                        pad_swa_metadata(&mut cu_bytes, &mut seq_bytes, members_len, rows, graph_rows, max_sequences);
                        let padded_cu = to_i32s(&cu_bytes);
                        let padded_seq = to_i32s(&seq_bytes);
                        assert_eq!(&padded_cu[..=members_len], &unpadded_cu[..], "real members unchanged");
                        assert!(padded_cu[members_len..].iter().all(|&cu| cu == rows as i32));
                        assert!(padded_seq[members_len..].iter().all(|&len| len == 0));

                        assert_eq!(padded_cu.len(), padded_batch + 1);
                        assert_eq!(padded_seq.len(), padded_batch);
                        assert!(padded_cu.len() <= max_sequences + 1);
                        assert!(padded_seq.len() <= max_sequences);

                        for row in 0..rows as i32 {
                            let (u_req, u_begin, u_end) = resolve_row_bounds(&unpadded_cu, members_len, row);
                            let (p_req, p_begin, p_end) = resolve_row_bounds(&padded_cu, padded_batch, row);
                            assert_eq!((p_req, p_begin, p_end), (u_req, u_begin, u_end),
                                "max_seq={max_sequences} rows={rows} members={members_len} skew={skew} row={row}");
                            assert!(p_req < members_len, "padded tail must never be addressed");
                            assert_eq!(padded_seq[p_req], unpadded_seq[u_req]);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn every_rank_section_program_has_a_live_twin_or_runs_outside_buckets() {
        let prod = include_str!("execution.rs").split("#[cfg(test)]").next().unwrap();
        let listed = prod.split("fn live_section_programs<").nth(1).unwrap()
            .split("struct RankRuntime<").next().unwrap();
        let ops = prod.split("impl<'a> RankRuntime<'a> {").nth(1).unwrap()
            .split("/// Per-member gathered ContextSplit prefill plan").next().unwrap();
        // Prefill extend attention and the eager ContextSplit body never run in a section.
        let outside = ["mla_swa_extend", "context"];
        let mut seen = std::collections::BTreeSet::new();
        for (at, _) in ops.match_indices("self.programs.") {
            let name: String = ops[at + "self.programs.".len()..].chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
            seen.insert(name);
        }
        assert!(seen.len() > 30, "{seen:?}");
        for name in &seen {
            let in_list = listed.contains(&format!("&p.{name},")) || listed.contains(&format!("p.{name}("));
            assert!(in_list || outside.contains(&name.as_str()), "{name} launches in a section without a live twin");
        }
        // Every rank-local launch of a listed program goes through the live-aware path.
        for name in seen.iter().filter(|name| !outside.contains(&name.as_str())) {
            assert!(!ops.contains(&format!("self.programs.{name}.launch(")), "{name} bypasses LivePrograms");
        }
        // Router selection, the logits row copy, the residual adds and the narrows take their
        // live forms under a section header.
        for live in ["router_select_live(", "copy_rows_live_async(", "f32_add.launch_live(", "bf16_add.launch_live(",
            "narrow.launch_live(", "egress_live(", "real_rows"] {
            assert!(ops.contains(live), "{live}");
        }
    }

    #[test]
    fn unbucketed_engines_load_no_twin_and_keep_exact_sections() {
        let prod = include_str!("execution.rs").split("#[cfg(test)]").next().unwrap();
        let configure = prod.split("pub fn configure_live_buckets(").nth(1).unwrap()
            .split("pub fn verify_bucket_rows(").next().unwrap();
        assert!(configure.contains("hy4_graphs::BUCKETS_QUALIFIED"));
        // A bucketed charge never falls back to exact rows: it refuses before keeping exact rows.
        assert!(configure.find("ensure!(width.is_some() || !self.buckets_charged,").unwrap()
            < configure.find("self.live_width = width;").unwrap());
        let resolved = configure.split("if let Some(width) = width {").nth(1).unwrap();
        assert_eq!(configure.matches("LivePrograms::load(").count(), 1);
        assert!(resolved.contains("LivePrograms::load("), "twins load only once buckets resolved active");
        // Exact-row launches never require the live narrow's symbol (review #2052).
        assert_eq!(prod.matches("f32_bf16_narrow()").count(), 1);
        assert!(resolved.contains("f32_bf16_narrow()") && prod.contains("narrow: None,"));
        assert!(prod.contains("live: LivePrograms::default(),") && prod.contains("live_width: None,"));
        // Only a graphed step inside the resolved width is bucketed; exact steps keep `rows`.
        let begin = prod.split("fn begin_batch(").nth(1).unwrap().split("fn run_dsa_gathered_prefill(").next().unwrap();
        assert!(begin.contains("let step_header = if graphed { live::header(self.live_width, rows, self.verifying)? } else { None };"));
        assert!(begin.contains("let graph_rows = if bucketed { live::graph_rows(self.live_width, rows) } else { rows };"));
        assert!(begin.contains("if graph_rows > rows {"));
        assert!(prod.contains("self.bucketed.then(|| r.waves[self.wave_slot].step_header_ref)"));
        // Every target section keys at `grows` (== rows unbucketed) and runs under the rank header.
        let attn = prod.split("fn run_layer_attention(").nth(1).unwrap().split("// Eager path (prefill").next().unwrap();
        let graphed = attn.split("if batch.graphed {\n            let has_prev_ffn").nth(1).unwrap();
        assert_eq!(graphed.matches("r.graphs.run(").count(), graphed.matches("r.section(hdr, || {").count());
        assert_eq!(graphed.matches("r.graphs.run(").count(), 8);
        assert!(!graphed.contains("GraphKey::new(layer, rows,") && !graphed.contains("GraphKey::with_prev_ffn(layer, rows,"));
        // Local experts leave the fused section only in a bucketed step.
        assert!(graphed.contains("let split_experts = batch.bucketed && !is_dense && !self.live_experts.folds(grows);"));
        assert_eq!(graphed.matches("if !split_experts {\n").count(), 2);
        let local = prod.split("fn run_layer_local_ffn(").nth(1).unwrap().split("fn project_head_tile(").next().unwrap();
        assert!(local.contains("let split_experts = batch.bucketed && !self.live_experts.folds(grows);"));
        assert!(local.contains("r.local_exl3(layer, gpus, usage_phase, rows, skip_routed)"));
        assert!(prod.contains("self.local_exl3(layer, gpus, batch.usage_phase, batch.rows, skip)"));
        // The head and the deferred FFN finish keep exact-row keys.
        let head = prod.split("fn finish_head(").nth(1).unwrap().split("fn run_units(").next().unwrap();
        assert!(head.contains("GraphKey::with_prev_ffn(prev.layer, rows, GraphSection::Tail, true)"));
        assert!(!head.contains("r0.section("));
        let finish = prod.split("fn finish_ffn_combine_and_post(").nth(1).unwrap().split("fn run_layer_local_ffn(").next().unwrap();
        assert!(finish.contains("GraphKey::new(layer, rows, GraphSection::FfnFinish)"));
    }

    #[test]
    fn prewarm_captures_each_rung_once_and_exact_sections_at_every_width() {
        use crate::families::hy4_common::live::{graph_rows, ladder};
        let prod = include_str!("execution.rs").split("#[cfg(test)]").next().unwrap();
        let target_row = prod.split("fn prewarm_target_row(").nth(1).unwrap()
            .split("pub fn prewarm_graphs(").next().unwrap();
        assert!(target_row.contains("let bucketed = live::header(self.live_width, rows, false)?.is_some();"));
        assert!(target_row.contains("graph_rows: if bucketed { live::graph_rows(self.live_width, rows) } else { rows },"));
        // Startup walks widths 1..=limit; bucketed keys dedupe to one capture per rung (the
        // first width reaching it), exact-row sections capture at every width.
        for (width, limit) in [(64, 64), (64, 16), (64, 2), (40, 40), (64, 5)] {
            let mut captures = Vec::new();
            for rows in 1..=limit {
                let rung = graph_rows(Some(width), rows);
                if !captures.contains(&rung) {
                    captures.push(rung);
                }
            }
            let expected: Vec<usize> =
                ladder(width).into_iter().filter(|&rung| rung <= graph_rows(Some(width), limit)).collect();
            assert_eq!(captures, expected, "width={width} limit={limit}");
            let exact: Vec<usize> = (1..=limit).map(|rows| graph_rows(None, rows)).collect();
            assert_eq!(exact, (1..=limit).collect::<Vec<_>>());
        }
    }

    #[test]
    fn startup_prewarm_honors_graph_prewarm_and_records_expert_usage() {
        let prod = include_str!("execution.rs").split("#[cfg(test)]").next().unwrap();
        let prewarm = prod.split("pub fn prewarm_graphs(").nth(1).unwrap()
            .split("pub fn prefix(").next().unwrap();
        assert!(prewarm.contains("sites::startup(\n            super::graph_sites::spans(\"hy4_flash.section\", false)"));
        assert!(prewarm.contains("r.graphs.cycle(GraphCycle::Other)"));
        assert!(prewarm.contains("r.graphs.set_prewarm_capture_only(true)"));
        assert!(prewarm.contains("r.graphs.set_prewarm_capture_only(false)"));
        assert!(prewarm.contains("engine.settle_prewarm_cycle()?"));
        assert!(prewarm.contains("super::graphs::run_prewarm_phases("));
        assert!(prewarm.contains("draft.prewarm_count("));
        assert!(prewarm.contains("engine.prewarm_target_row(rows)"));
        assert!(prewarm.contains("prewarm_reserve_exhausted()"));
        assert!(!prewarm.contains("any_prewarm_declined"));
        let target_row = prod.split("fn prewarm_target_row(").nth(1).unwrap()
            .split("pub fn prewarm_graphs(").next().unwrap();
        assert!(target_row.contains("self.all_ranks_reserve_exhausted()"));

        let serve = include_str!("serve.rs").split("#[cfg(test)]").next().unwrap();
        let enable_at = serve.find("engine.enable_expert_usage();").unwrap();
        let prewarm_at = serve.find("engine.prewarm_graphs(prewarm_draft_depth)?;").unwrap();
        let release_at = serve.find("release_load_staging(&library)?;").unwrap();
        assert!(release_at < enable_at && enable_at < prewarm_at,
            "serve.rs must release load staging and enable expert usage before capture-only prewarm");
    }

    #[test]
    fn run_units_terminates_and_abandons_graph_cycle_on_online_begin_step_error() {
        let prod = include_str!("execution.rs").split("\n#[cfg(test)]\nmod tests").next().unwrap();
        let run = prod
            .split("    pub fn run_units(")
            .nth(1)
            .unwrap()
            .split("    /// Run a single-token decode step")
            .next()
            .unwrap();
        assert!(
            !run.contains("partial.begin_step(lead_stream)?"),
            "run_units must not propagate begin_step error via bare `?` bypassing terminal cleanup"
        );
        let begin_guard = run
            .find("begin_online_step_or_terminate(")
            .expect("run_units must guard begin_step via begin_online_step_or_terminate");
        let begin_call = run
            .find("partial.begin_step(lead_stream)")
            .expect("run_units must invoke partial.begin_step");
        let abandon_cb = run
            .find("|engine| engine.abandon_graph_cycle()")
            .expect("run_units must abandon started graph cycle on begin_step failure");
        let term_cb = run
            .find("|engine| engine.terminate()")
            .expect("run_units must terminate/drain engine on begin_step failure");
        assert!(
            begin_guard < begin_call && begin_call < abandon_cb && abandon_cb < term_cb,
            "begin_online_step_or_terminate must wrap partial.begin_step with abandon + terminate"
        );
        assert!(
            run.contains("if result.is_ok() && online_end.is_ok() { self.end_graph_cycle() }"),
            "end_step failure must also abandon the graph cycle before self.terminate()"
        );

        let tick = prod
            .split("    pub fn tick_online_expert_cache(")
            .nth(1)
            .unwrap()
            .split("    /// Orderly terminal retirement")
            .next()
            .unwrap();
        let live_at = tick
            .find("self.require_live()?;")
            .expect("tick_online_expert_cache must check self.require_live()?");
        let none_at = tick
            .find("self.partial_cache.is_none()")
            .expect("tick_online_expert_cache must check self.partial_cache.is_none()");
        assert!(
            live_at < none_at && tick.contains("self.terminate();"),
            "tick_online_expert_cache must check require_live() before partial_cache.is_none() and terminate on tick failure"
        );
    }

}
