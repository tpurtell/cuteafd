//! Full 78-layer Hy4 (`hy_v4_vl`) coordinator forward pass (1x RTX TP1 and 2x RTX TP2)
//! supporting golden verification and batched multi-sequence serving through the shared
//! `run_prefill_units` (`PrefillHooks`) executor and zero-host-hop `DeviceLogits` head handoff.
//!
//! Architecture contract (#2550, verified against `python/reference/families/hy4/model.py`):
//! - 78 uniform gated DSA MLA layers (64H TP1 / 32H TP2, `q_lora=2048`, `qa_kva_eps=1e-6`,
//!   `kv_lora=512`, `qk=192+64`, `v=256`, learnable F32 sinks, elementwise sigmoid gate,
//!   adjacent-pair RoPE),
//! - 4-stream iHC (`H=6144`, FP32 mixing, NO sandwich norms: no `post_proj_norm`,
//!   no `post_fc2_norm`, no `combine_output_norm`),
//! - 32-head per-token DSA IndexCache: 21 full layers (`0, 1, 5, 9, ..., 77`) run
//!   `indexer.{wq_b, wk, weights_proj}` -> `index_post` -> `index_topk` (or ContextSplit
//!   `scored_index_topk_decode` + candidate exchange + `dsa_candidate_merge`) writing into
//!   `WaveScratch.{idx_cand_slots, idx_cand_lens}`; the 57 shared layers reuse that wave's
//!   selection directly with zero indexer compute,
//! - layer 0 dense FFN (`I=18432`, unclamped SiLU), layers 1..=77 direct MoE at `H=6144`
//!   (256 experts top-8, `I=2048`, `routed_scaling_factor=2.827`, `swiglu_limit=10.0`,
//!   1 shared expert `I=2048`, NO LatentMoE),
//! - pages-only exact prefix cache (`MarkStore::None`), rank-local CUDA graphs.
use super::cache::{slice_buf, Hy4CacheRank, Hy4Placement, Hy4Prefix};
use super::graphs::{Hy4Graphs, Key as GraphKey, Section as GraphSection};
use super::programs::{Hy4Programs, MlaSplitPlan};
use super::weights::Hy4RankWeights;
use crate::families::hy4_common::bms::{self as bms, BmsCache, BmsRank, BmsRanks, ContextBms, GatheredBms, SealMember};
use crate::families::hy4_common::live::{self, LivePrograms};
use cuteafd_loader_hy4::families::hy4_bms::BmsOwners;
use crate::families::hy4_common::native::{Hy4NativeScratch, HY4_NATIVE_TAGS};
use crate::families::hy4_common::{head_tile_plan, StepPhase};
use crate::shared::bms_seal::PrefillSealer;
use crate::shared::decode_graph::device::{self as graph_device, Cycle as GraphCycle};
use crate::shared::decode_graph::{DecodeGraphBuckets, DecodeGraphState, LiveDecodeRequirements, ProjectionThreshold};
use crate::shared::distributed_head::Handoff;
use crate::shared::experts::rtx::exl3::Exl3Tp2;
use crate::shared::experts::rtx::{ExpertInput, Routes, RtxExpertLayer};
use crate::shared::experts::staging::RouteStaging;
use crate::shared::launch_grid::Fp8QuantizeGrid;
use crate::shared::memory::device::{Allocation, Device, Event, Stream};
use crate::shared::memory::receipts::Inventory;
use crate::shared::memory::weight_arena::DeviceArena;
use crate::shared::memory::{HostAllocation, Tag};
use crate::shared::peer_split::{
    context::{self, commit_blocks, gathered_prefill_with, CommitPlane, ContextExchange, GatheredKernels},
    PeerExchange, RankDevice, DIRECT,
};
use crate::shared::prefill_pipeline::{run_prefill_units, FfnRoute, PrefillHooks, Unit, UnitSegment};
use crate::shared::spark_intake::SparkLink;
use crate::shared::spark_waves::{self, RequestPlane, WaveTicket, Waves};
use crate::shared::target_head::{self, TargetHead};
use crate::shared::token_io::DeviceLogits;
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::{arena_class, ArenaTag};
use cuteafd_ffi::expert_usage::{ExpertUsage, UsageDevice, UsagePhase, UsageStorage};
use cuteafd_ffi::peer_exchange::PeerPlane;
use cuteafd_ffi::programs::{Program, Programs, Scalar};
use cuteafd_ffi::{
    Bf16Add, CuteafdDeviceBuffer, CuteafdHostBuffer, DecodeStepHeaderDeviceRef, DeviceRowCopy, F32Add, F32Bf16Narrow,
};
use cuteafd_loader_hy4::{families::hy4::execution::context_commit_limit, families::hy4::execution::hy4_context_buffers, families::hy4::execution::hy4_dsa_partial_scratch_bytes, families::hy4::execution::hy4_peer_ffn_routed_offset, families::hy4::execution::hy4_peer_slot_sizes, families::hy4::execution::mla_split_scratch_bytes, families::hy4::execution::wave_metadata_layout_for_rank, families::hy4::execution::ContextStagingLayout, families::hy4::execution::IndexTopkScratch, families::hy4::execution::SharedScratchLayout, families::hy4::execution::WaveScratchLayout, families::hy4::execution::CONTEXT_COMMIT_PLANES, families::hy4::execution::HEAD_TILE_ROWS, families::hy4::execution::INDEX_PAGE_BYTES, families::hy4::execution::STEP_HEADER_BYTES, families::hy4::execution::WAVE_METADATA, families::hy4::execution::WAVE_METADATA_CONTEXT};
use cuteafd_loader_hy4::families::hy4::Hy4Config;
use cuteafd_core::MlaKvLayout;
use cuteafd_loader_hy4::families::hy4_common::PAGE_ROWS;
use cuteafd_loader_io::formats::mapped_table::ReadPriority;
use cuteafd_loader_placement::formats::trellis_core::ProjectionScratchLayout;
use cuteafd_loader_hy4::{placement::families::hy4::DECODE_ROWS, placement::families::hy4::WIDE_DECODE_ROWS};
use cuteafd_loader_placement::placement::AttentionPlacement;
use cuteafd_loader_placement::plan::checkpoint::Checkpoint;
use cuteafd_loader_placement::serving_capacity::decode_graph_key::decode_page_stride;
use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
use cuteafd_transport::{
    expert::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16, ExpertProtocolV2Request,
    ExpertProtocolV2RouteEntry, ExpertProtocolV2RowDescriptor, ExpertV2Dtype, ExpertV2SourceKind,
};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::rc::Rc;

const H: usize = 6144;
const HC: usize = 4;
const Q_LORA: usize = 2048;
const KV_A_DIM: usize = 576;
const KV_A_PADDED: usize = 640;
const EXPERTS: usize = 256;
const TOPK: usize = 8;
const IDX_HEADS: usize = 32;
const IDX_DIM: usize = 128;
const CANDIDATE_TOPK: usize = 2048;
const PEER_SLOT_ATTN: usize = 0;
const PEER_SLOT_FFN: usize = 1;
const _: () = assert!(STEP_HEADER_BYTES == live::HEADER_BYTES);

/// Which rows of a batch compute terminal `hc_head` + `lm_head` FP32 logits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadMode {
    None,
    LastPerSeq,
    /// Stream `<= HEAD_TILE_ROWS`-row tiles starting from `first_row` through `head_logits_f32[0..count]`
    /// (for prefill scoring / golden spans that consume each tile before the next reuses row 0).
    Suffix(usize),
    /// Project all `0..batch.rows` (`<= decode_rows <= head_logits_rows`) in `<= HEAD_TILE_ROWS`-row
    /// tiles into disjoint contiguous slices `head_logits_f32[tile_off .. tile_off + count]`.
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
            ptr: experts
                .as_ref()
                .context("Hy4 TP2 routed expert output missing")?
                .output(),
            bytes: rows * H * 4,
            device_id: rank.device.id,
            flags: 0,
        })
    }
}

/// Extends the per-row `i32` candidate lengths from `live` to `bucket` rows with the masked
/// row's zero length (a bucketed step's padded rows attend nothing).
fn pad_masked_lengths(live: usize, bucket: usize, lengths: &mut Vec<u8>) -> Result<()> {
    ensure!(live > 0 && live <= bucket && lengths.len() == live * 4, "invalid Hy4 candidate length padding");
    for row in live..bucket {
        lengths.extend_from_slice(&crate::shared::decode_graph::masked_row(row).cache_length.to_le_bytes());
    }
    Ok(())
}

/// One packed per-wave scratch arena per coordinator GPU rank holding every buffer
/// that remains live across `PrefillHooks` boundaries for that wave slot, including
/// `idx_cand_slots` & `idx_cand_lens` for multi-wave-safe IndexCache sharing.
struct WaveScratch<'a> {
    _arena: DeviceArena<'a, arena_class::ReadWrite>,
    positions_i64: Allocation<'a>,
    positions_i32: Allocation<'a>,
    dsa_slots_i64: Allocation<'a>,
    r_a: Allocation<'a>,
    /// Rank-0 per-wave FP8 K32 expert input plane (mid-arena for 4 KiB host-page containment).
    wire_in: Option<Allocation<'a>>,
    /// Rank-0 validated in-place Spark prefill request plane over `wire_in`.
    wire_in_plane: Option<RequestPlane>,
    r_b: Allocation<'a>,
    post_ffn: Allocation<'a>,
    y: Allocation<'a>,
    shared_out: Allocation<'a>,
    shared_f32: Allocation<'a>,
    dsa_page_table: Allocation<'a>,
    idx_seq_page_tables: Allocation<'a>,
    dsa_cu_seqlens: Allocation<'a>,
    idx_cache_lens: Allocation<'a>,
    idx_cand_slots: Allocation<'a>,
    idx_cand_lens: Allocation<'a>,
    /// Zero-waste bucketed decode step header plane (#648), uploaded with the wave metadata.
    step_header: Allocation<'a>,
    /// The validated device reference to `step_header` every bucketed section records.
    header: DecodeStepHeaderDeviceRef,
    ctx_gather_tables: Option<Allocation<'a>>,
    ctx_commit_tables: Option<Allocation<'a>>,
}

impl<'a> WaveScratch<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        device: Device<'a>,
        cfg: &Hy4Config,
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
            ArenaTag::workspace("hy4/wave-scratch"),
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
        let step_header = view("step_header")?;
        let header = DecodeStepHeaderDeviceRef::from_buffer(step_header.buffer)?;
        let (wire_in, wire_in_plane) = if rank == 0 {
            let wire_in = view("wire_in")?;
            // SAFETY: on rank 0, `wire_in` belongs exclusively to this wave slot and is written
            // only by `moe_router` on rank 0's single compute stream (`r0.stream`) before
            // `Waves::send_from`. `run_spark_shared_ffn` writes only `ffn_*`, native scratch, and
            // `wave.shared_out`/`shared_f32`. The shared `run_prefill_units` scheduler never
            // reuses this wave slot until `land_experts` queues `Waves::land` on `r0.stream`.
            // On wave failure or cancellation, `Waves`'s worker stops every Spark queue pair
            // before releasing stream waits (or aborts if a QP cannot stop, #837), so later
            // stream work cannot race a live SEND. `Hy4Engine::terminate` (and `Drop`) quiesces
            // the Spark link, drains rank streams and copies, releases registrations via
            // `fatal_drain`, and drops `self.spark` before `self.ranks` (`_arena`), and field
            // order also places `spark` before `ranks`.
            let plane = unsafe { RequestPlane::new(wire_in.buffer, arena.allocation().buffer)? };
            (Some(wire_in), Some(plane))
        } else {
            (None, None)
        };
        Ok(Self {
            positions_i64: view("positions_i64")?,
            positions_i32: view("positions_i32")?,
            dsa_slots_i64: view("dsa_slots_i64")?,
            r_a: view("r_a")?,
            wire_in,
            wire_in_plane,
            r_b: view("r_b")?,
            post_ffn: view("post_ffn")?,
            y: view("y")?,
            shared_out: view("shared_out")?,
            shared_f32: view("shared_f32")?,
            dsa_page_table: view("dsa_page_table")?,
            idx_seq_page_tables: view("idx_seq_page_tables")?,
            dsa_cu_seqlens: view("dsa_cu_seqlens")?,
            idx_cache_lens: view("idx_cache_lens")?,
            idx_cand_slots: view("idx_cand_slots")?,
            idx_cand_lens: view("idx_cand_lens")?,
            step_header,
            header,
            ctx_gather_tables,
            ctx_commit_tables,
            _arena: arena,
        })
    }

    fn inventory(&self, inventory: &mut Inventory<'_>, rank: usize, slot: usize) -> Result<()> {
        let prefix = format!("hy4.wave.{rank}.{slot}");
        for (name, alloc) in [
            ("positions_i64", &self.positions_i64),
            ("positions_i32", &self.positions_i32),
            ("dsa_slots_i64", &self.dsa_slots_i64),
            ("r_a", &self.r_a),
            ("r_b", &self.r_b),
            ("post_ffn", &self.post_ffn),
            ("y", &self.y),
            ("shared_out", &self.shared_out),
            ("shared_f32", &self.shared_f32),
            ("dsa_page_table", &self.dsa_page_table),
            ("idx_seq_page_tables", &self.idx_seq_page_tables),
            ("dsa_cu_seqlens", &self.dsa_cu_seqlens),
            ("idx_cache_lens", &self.idx_cache_lens),
            ("idx_cand_slots", &self.idx_cand_slots),
            ("idx_cand_lens", &self.idx_cand_lens),
            ("step_header", &self.step_header),
        ] {
            alloc.inventory(inventory, &format!("{prefix}.{name}"))?;
        }
        if let Some(alloc) = &self.wire_in {
            alloc.inventory(inventory, &format!("{prefix}.wire_in"))?;
        }
        if let Some(alloc) = &self.ctx_gather_tables {
            alloc.inventory(inventory, &format!("{prefix}.ctx_gather_tables"))?;
        }
        if let Some(alloc) = &self.ctx_commit_tables {
            alloc.inventory(inventory, &format!("{prefix}.ctx_commit_tables"))?;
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
        let backing = HostAllocation::new(
            devices[0].library,
            layout.bytes(),
            Tag::staging("hy4/wave-metadata"),
        )?;
        Ok(Self {
            backing,
            layout,
            completion,
            pending: false,
        })
    }

    fn upload(
        &mut self,
        ranks: &[RankRuntime<'a>],
        slot: usize,
        planes: [&[u8]; WAVE_METADATA_CONTEXT.len()],
    ) -> Result<()> {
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
            let view = self
                .layout
                .view(name)
                .with_context(|| format!("Hy4 missing metadata view {name}"))?;
            ensure!(
                contents.len() <= view.bytes(),
                "Hy4 metadata {name} exceeds its admitted view"
            );
            let at = view.offset();
            bytes[at..at + contents.len()].copy_from_slice(contents);
            sources[count] = CuteafdHostBuffer {
                ptr: source.ptr.wrapping_byte_add(at),
                bytes: contents.len(),
                ..source
            };
            lengths[count] = contents.len();
            count += 1;
        }
        self.pending = true;
        for (r, event) in ranks.iter().zip(&mut self.completion) {
            let wave = &r.waves[slot];
            let mut dst = [CuteafdDeviceBuffer::default(); WAVE_METADATA_CONTEXT.len()];
            let bufs = [
                Some(wave.positions_i64.buffer),
                Some(wave.positions_i32.buffer),
                Some(wave.dsa_slots_i64.buffer),
                Some(wave.dsa_page_table.buffer),
                Some(wave.dsa_cu_seqlens.buffer),
                Some(wave.idx_cache_lens.buffer),
                Some(wave.idx_seq_page_tables.buffer),
                Some(wave.step_header.buffer),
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
                // SAFETY: pinned source is private to this slot and stays immutable until events complete.
                unsafe {
                    r.device.library.copy_host_buffers_h2d_batch_async(
                        &dst[..count],
                        &sources[..count],
                        &lengths[..count],
                        r.stream.raw,
                    )
                }
            })?;
            event.record(&r.stream)?;
        }
        Ok(())
    }

    fn retire(&mut self) -> Result<()> {
        if self.pending {
            for event in &self.completion {
                // SAFETY: slot's recorded completion events.
                event
                    .device
                    .run(|| unsafe { event.device.library.cuda_event_synchronize(event.raw) })?;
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
    merged_scores: Allocation<'a>,
    merged_indices: Allocation<'a>,
    partial_own: Allocation<'a>,
    lse_own: Allocation<'a>,
    partial_peer: Allocation<'a>,
    lse_peer: Allocation<'a>,
    draft_slots: Allocation<'a>,
    draft_lens: Allocation<'a>,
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
        cfg: &Hy4Config,
        kv_format: MlaKvLayout,
        rank: usize,
        max_seq_pages: usize,
    ) -> Result<Self> {
        let layout = ContextStagingLayout::new(cfg, kv_format, rank, max_seq_pages)?;
        let arena = DeviceArena::new(
            device,
            layout.arena.clone(),
            ArenaTag::staging("hy4/context-staging"),
        )?;
        let view = |name: &str| -> Result<Allocation<'a>> {
            let bytes = arena
                .layout()
                .view(name)
                .with_context(|| format!("Hy4 context staging missing view {name}"))?
                .bytes();
            arena.view(name, bytes)
        };
        let kv = view("kv")?;
        let index = view("index")?;
        let identity_pt = view("identity_pt")?;
        let empty_cand_scores = view("empty_cand_scores")?;
        let empty_cand_indices = view("empty_cand_indices")?;
        let id_bytes: Vec<u8> = (0..layout.pages as i32)
            .flat_map(i32::to_le_bytes)
            .collect();
        let neg_inf_bytes: Vec<u8> = (0..cfg.indexer_topk)
            .flat_map(|_| f32::NEG_INFINITY.to_le_bytes())
            .collect();
        let neg_one_bytes: Vec<u8> = (0..cfg.indexer_topk)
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
    idx_k_raw: Allocation<'a>,
    idx_w_raw: Allocation<'a>,
    idx_q_fp8: Allocation<'a>,
    idx_w_out: Allocation<'a>,
    idx_topk_scratch: Allocation<'a>,
    ctx: Option<ContextScratch<'a>>,
    ffn_gate: Allocation<'a>,
    ffn_up: Allocation<'a>,
    ffn_act: Allocation<'a>,
    router_logits: Allocation<'a>,
    router_select: Allocation<'a>,
    route_ids: Allocation<'a>,
    route_weights: Allocation<'a>,
    /// TP2 rank-1 FP8 K32 expert input scratch (rank 0 owns `wire_in` per wave in `WaveScratch`).
    wire_in: Option<Allocation<'a>>,
    routed_out: Allocation<'a>,
    logits_tile: Allocation<'a>,
    head_logits_f32: Option<Allocation<'a>>,
    native: Option<Hy4NativeScratch<'a>>,
}

impl<'a> SharedScratch<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        device: Device<'a>,
        stream: &Stream<'a>,
        cfg: &Hy4Config,
        rank: usize,
        tp: usize,
        max_rows: usize,
        decode_rows: usize,
        local_vocab: usize,
        attn_scratch_bytes: usize,
        context_split: bool,
        index_topk: IndexTopkScratch,
        native_layout: Option<&ProjectionScratchLayout>,
        native_head_layout: Option<&ProjectionScratchLayout>,
    ) -> Result<Self> {
        let layout = SharedScratchLayout::new(
            cfg,
            rank,
            tp,
            max_rows,
            decode_rows,
            local_vocab,
            context_split,
            index_topk,
        )?;
        let arena = DeviceArena::new(
            device,
            layout.arena.clone(),
            ArenaTag::workspace("hy4/rank-scratch"),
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
        let idx_topk_scratch = view("idx_topk_scratch")?;
        // `glm_index_topk` / `scored_index_topk_decode` require zero-filled scratch once at allocation.
        device.run(|| unsafe {
            device
                .library
                .cuda_zero_bytes_async(idx_topk_scratch.buffer, idx_topk_scratch.buffer.bytes, stream.raw)
        })?;
        stream.drain()?;

        let ctx = if context_split {
            Some(ContextScratch {
                cand_scores: view("ctx_cand_scores")?,
                cand_indices: view("ctx_cand_indices")?,
                merged_scores: view("ctx_merged_scores")?,
                merged_indices: view("ctx_merged_indices")?,
                partial_own: view("ctx_partial_own")?,
                lse_own: view("ctx_lse_own")?,
                partial_peer: view("ctx_partial_peer")?,
                lse_peer: view("ctx_lse_peer")?,
                draft_slots: view("ctx_draft_slots")?,
                draft_lens: view("ctx_draft_lens")?,
            })
        } else {
            None
        };
        let native = if native_layout.is_some() || native_head_layout.is_some() {
            Some(Hy4NativeScratch::allocate_with(
                device,
                HY4_NATIVE_TAGS,
                native_layout,
                native_head_layout,
            )?)
        } else {
            None
        };
        let head_logits_f32 = if rank == 0 {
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
            idx_k_raw: view("idx_k_raw")?,
            idx_w_raw: view("idx_w_raw")?,
            idx_q_fp8: view("idx_q_fp8")?,
            idx_w_out: view("idx_w_out")?,
            idx_topk_scratch,
            ctx,
            ffn_gate: view("ffn_gate")?,
            ffn_up: view("ffn_up")?,
            ffn_act: view("ffn_act")?,
            router_logits: view("router_logits")?,
            router_select: view("router_select")?,
            route_ids: view("route_ids")?,
            route_weights: view("route_weights")?,
            wire_in: if rank != 0 { Some(view("wire_in")?) } else { None },
            routed_out: view("routed_out")?,
            logits_tile: view("logits_tile")?,
            head_logits_f32,
            native,
            _arena: arena,
        })
    }

    fn inventory(&self, inventory: &mut Inventory<'_>, rank: usize) -> Result<()> {
        let prefix = format!("hy4.scratch.{rank}");
        for (name, alloc) in [
            ("ids", &self.ids),
            ("r_head_in", &self.r_head_in),
            ("post", &self.post),
            ("delta", &self.delta),
            ("delta_f32", &self.delta_f32),
            ("delta_sum_f32", &self.delta_sum_f32),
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
            ("idx_k_raw", &self.idx_k_raw),
            ("idx_w_raw", &self.idx_w_raw),
            ("idx_q_fp8", &self.idx_q_fp8),
            ("idx_w_out", &self.idx_w_out),
            ("idx_topk_scratch", &self.idx_topk_scratch),
            ("ffn_gate", &self.ffn_gate),
            ("ffn_up", &self.ffn_up),
            ("ffn_act", &self.ffn_act),
            ("router_logits", &self.router_logits),
            ("router_select", &self.router_select),
            ("route_ids", &self.route_ids),
            ("route_weights", &self.route_weights),
            ("routed_out", &self.routed_out),
            ("logits_tile", &self.logits_tile),
        ] {
            alloc.inventory(inventory, &format!("{prefix}.{name}"))?;
        }
        if let Some(alloc) = &self.wire_in {
            alloc.inventory(inventory, &format!("{prefix}.wire_in"))?;
        }
        if let Some(ctx) = &self.ctx {
            for (name, alloc) in [
                ("ctx_cand_scores", &ctx.cand_scores),
                ("ctx_cand_indices", &ctx.cand_indices),
                ("ctx_merged_scores", &ctx.merged_scores),
                ("ctx_merged_indices", &ctx.merged_indices),
                ("ctx_partial_own", &ctx.partial_own),
                ("ctx_lse_own", &ctx.lse_own),
                ("ctx_partial_peer", &ctx.partial_peer),
                ("ctx_lse_peer", &ctx.lse_peer),
                ("ctx_draft_slots", &ctx.draft_slots),
                ("ctx_draft_lens", &ctx.draft_lens),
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
        let scratch = r
            .shared
            .native
            .as_ref()
            .and_then(|n| n.scratch.as_ref())
            .context("Hy4 native core missing scratch")?;
        return match r.live.step_header() {
            Some(header) => linear.launch_live(rows, input, output, scratch, Some(header), r.stream.raw),
            None => linear.launch(rows, phase, input, output, scratch, r.stream.raw),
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
        let scratch = r
            .shared
            .native
            .as_ref()
            .and_then(|n| n.scratch.as_ref())
            .context("Hy4 native core missing scratch")?;
        let header = r.live.step_header();
        if let Some(header) = header {
            linear.launch_live(rows, input, r.shared.kv_a_padded.buffer, scratch, Some(header), r.stream.raw)?;
            let copy = r.row_copy.as_ref().context("bucketed Hy4 capture requires the live row copy")?;
            // SAFETY: as below; the wave arena owns the header through every replay.
            return unsafe {
                copy.launch_rows_live(
                    output_576,
                    r.shared.kv_a_padded.buffer,
                    KV_A_DIM * 2,
                    rows,
                    KV_A_DIM * 2,
                    KV_A_PADDED * 2,
                    header.live_rows_ptr(),
                    r.stream.raw,
                )
            };
        }
        linear.launch(rows, phase, input, r.shared.kv_a_padded.buffer, scratch, r.stream.raw)?;
        // SAFETY: kv_a_padded [rows, 640] BF16 and output_576 [rows, 576] BF16 are disjoint.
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
    out_bf16: CuteafdDeviceBuffer,
    out_f32: CuteafdDeviceBuffer,
) -> Result<()> {
    if let Some(linear) = r.weights.native.get(stem) {
        let scratch = r
            .shared
            .native
            .as_ref()
            .and_then(|n| n.scratch.as_ref())
            .context("Hy4 native core missing scratch")?;
        return match (gpus, r.live.step_header()) {
            (1, Some(header)) => linear.launch_live(rows, input, out_bf16, scratch, Some(header), r.stream.raw),
            (1, None) => linear.launch(rows, phase, input, out_bf16, scratch, r.stream.raw),
            (_, Some(header)) => linear.partial_live(rows, input, out_f32, scratch, Some(header), r.stream.raw),
            (_, None) => linear.partial(rows, phase, input, out_f32, scratch, r.stream.raw),
        };
    }
    let out = if gpus == 1 { out_bf16 } else { out_f32 };
    // SAFETY: caller ensures device active and all buffers live through stream drain.
    unsafe {
        r.live.launch(
            bf16_prog,
            &[input.ptr, r.weights.weight(stem)?.ptr, out.ptr],
            &[Scalar::I32(rows as i32)],
            r.stream.raw,
        )
    }
}

fn launch_rank_lm_head(
    r: &RankRuntime<'_>,
    count: usize,
    input: CuteafdDeviceBuffer,
    out_f32: CuteafdDeviceBuffer,
) -> Result<()> {
    if let Some(linear) = r.weights.native.get("lm_head") {
        let scratch = r
            .shared
            .native
            .as_ref()
            .and_then(|n| n.head_scratch.as_ref())
            .context("Hy4 native head missing head_scratch")?;
        return linear.launch(count, StepPhase::Decode, input, out_f32, scratch, r.stream.raw);
    }
    let head = r.weights.head.as_ref().context("Hy4 rank missing BF16 VocabularyHead")?;
    let head_w = r.weights.weight("lm_head")?;
    // SAFETY: weights, input, and out_f32 are admitted device buffers alive through stream drain.
    unsafe {
        target_head::launch(
            TargetHead::configured(),
            head,
            input.ptr,
            head_w.ptr,
            out_f32.ptr.cast(),
            count,
            r.stream.raw,
        )
    }
}

struct RankRuntime<'a> {
    graphs: Hy4Graphs<'a>,
    device: Device<'a>,
    stream: Rc<Stream<'a>>,
    programs: Hy4Programs<'a>,
    mla_splits: MlaSplitPlan,
    weights: Hy4RankWeights<'a>,
    l2_prefetch: Option<crate::shared::l2_prefetch::L2Prefetch>,
    cache: Rc<Hy4CacheRank<'a>>,
    shared: SharedScratch<'a>,
    context_staging: Option<ContextStaging<'a>>,
    waves: Vec<WaveScratch<'a>>,
    bf16_add: Bf16Add<'a>,
    f32_add: F32Add<'a>,
    quantize_grid: Fp8QuantizeGrid,
    onboarded_experts: RefCell<Option<Exl3Tp2<'a>>>,
    /// A BMS launch's writer and seal on this rank (RFC #402).
    bms: Option<Rc<BmsRank<'a>>>,
    /// The `*_live` twins bucketed sections launch (#648); empty unless buckets resolved active,
    /// and outside a bucketed section's header scope every launch is the exact program.
    live: LivePrograms<'a>,
    /// Live F32 -> BF16 narrow of the bucketed TP2 reduces (bound only when buckets are active).
    narrow: Option<F32Bf16Narrow<'a>>,
    /// Live pitched row copy of the bucketed native `kv_a` (bound only when buckets are active).
    row_copy: Option<DeviceRowCopy<'a>>,
}

impl<'a> RankRuntime<'a> {
    /// Runs one rank-local graph section at `key`. With `header` the section is bucketed: it is
    /// keyed and recorded at the rung and every launch inside takes its live route with the
    /// wave's step header; `None` keeps the exact-row launches.
    fn section(
        &self,
        key: GraphKey,
        header: Option<DecodeStepHeaderDeviceRef>,
        mut work: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        self.graphs.run(key, &self.stream, || self.live.with_header(header, || self.device.run(&mut work)))
    }

    /// Every AOT program a bucketed target section launches on this rank (`topk_in_section`:
    /// the TP1 Spark-routed `DsaSpark` captures `index_topk_decode`).
    fn bucketed_programs(&self, topk_in_section: bool) -> Vec<&Program<'a>> {
        let p = &self.programs;
        let mut programs = vec![
            &p.ihc_pre,
            &p.ihc_post_pre,
            &p.mla_rank_norm_pack,
            &p.mla_q_absorb_dsa,
            &p.mla_dsa_decode,
            p.mla_sink_gate_uv_dsa(StepPhase::Decode),
            &p.index_post,
            &p.route_weights,
            &p.expert_input_quant,
            &p.post_silu_split_dense,
            &p.post_silu_split_shared,
            p.proj_router(StepPhase::Decode),
            &p.proj_q_a,
            &p.proj_kv_a,
            &p.proj_q_b_dsa,
            &p.proj_linear_gate_dsa,
            &p.proj_o_dsa,
            &p.proj_indexer_wq_b,
            &p.proj_indexer_wk,
            &p.proj_indexer_weights,
            &p.proj_dense_gate_up,
            &p.proj_dense_down,
            &p.proj_shared_gate_up,
            &p.proj_shared_down,
        ];
        if topk_in_section {
            programs.push(&p.index_topk_decode);
        }
        programs
    }

    /// Attention iHC pre (or fused previous-FFN iHC post + attention iHC pre when `fused_prev_post` is `Some`)
    /// + MLA Q/KV projections + rank_norm_pack + q_b + q_absorb + linear_gate.
    /// When `full_idx` is `Some`, also runs `indexer.{wq_b, wk, weights_proj}` + `index_post`.
    #[allow(clippy::too_many_arguments)]
    fn attn_pre(
        &self,
        p: &str,
        layer: usize,
        full_idx: Option<usize>,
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
        let (w_uk, _) = self.weights.kv_b_absorbed(layer, local_heads)?;
        let inv_freq = self.weights.inv_freq.buffer.ptr;

        // SAFETY: arena weights, cache, and scratch live through stream drain.
        unsafe {
            if let Some(prev_use_a) = fused_prev_post {
                let r_in = if prev_use_a { w.r_a.buffer } else { w.r_b.buffer };
                self.live.launch(&self.programs.ihc_post_pre,
                    &[
                        self.shared.delta.buffer.ptr,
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
                self.live.launch(&self.programs.ihc_pre,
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
            match &self.bms {
                // BMS pages (RFC #402 C4): the pre-pass leaves BF16 latent and RoPE rows, and the
                // open-page writer stores the records and stages each open page's rows.
                Some(bms) => {
                    let [latent, rope] = bms.latent_rope()?;
                    self.live.launch(&self.programs.mla_rank_norm_pack, &[q_a, kv_a, q_norm, kv_norm, positions, inv_freq, q_resid,
                        latent, rope], &s_rows, self.stream.raw)?;
                    bms.open_write(layer, wave_slot, w.dsa_slots_i64.buffer.ptr, rows)?;
                }
                None => self.live.launch(&self.programs.mla_rank_norm_pack, &[q_a, kv_a, q_norm, kv_norm, w.dsa_slots_i64.buffer.ptr,
                    positions, inv_freq, q_resid, kv_cache_buf.ptr], &s_rows, self.stream.raw)?,
            }
            launch_proj_out(
                self,
                &format!("{p}.self_attn.q_b_proj"),
                &self.programs.proj_q_b_dsa,
                rows,
                phase,
                self.shared.q_resid.buffer,
                self.shared.q_raw.buffer,
            )?;
            self.live.launch(&self.programs.mla_q_absorb_dsa,
                &[
                    self.shared.q_raw.buffer.ptr,
                    w_uk,
                    w.positions_i64.buffer.ptr,
                    inv_freq,
                    self.shared.query.buffer.ptr,
                ],
                &s_rows,
                self.stream.raw,
            )?;
            launch_proj_out(
                self,
                &format!("{p}.self_attn.linear_gate"),
                &self.programs.proj_linear_gate_dsa,
                rows,
                phase,
                w.y.buffer,
                self.shared.gate.buffer,
            )?;
            if let Some(fidx) = full_idx {
                let ip = format!("{p}.self_attn.indexer");
                let idx_cache = self.cache.dsa_index_layer(fidx)?;
                self.live.launch(&self.programs.proj_indexer_wq_b,
                    &[
                        self.shared.q_resid.buffer.ptr,
                        self.weights.weight(&format!("{ip}.wq_b"))?.ptr,
                        self.shared.idx_q_raw.buffer.ptr,
                    ],
                    &s_rows,
                    self.stream.raw,
                )?;
                self.live.launch(&self.programs.proj_indexer_wk,
                    &[
                        w.y.buffer.ptr,
                        self.weights.weight(&format!("{ip}.wk"))?.ptr,
                        self.shared.idx_k_raw.buffer.ptr,
                    ],
                    &s_rows,
                    self.stream.raw,
                )?;
                self.live.launch(&self.programs.proj_indexer_weights,
                    &[
                        w.y.buffer.ptr,
                        self.weights.weight(&format!("{ip}.weights_proj"))?.ptr,
                        self.shared.idx_w_raw.buffer.ptr,
                    ],
                    &s_rows,
                    self.stream.raw,
                )?;
                self.live.launch(&self.programs.index_post,
                    &[
                        self.shared.idx_q_raw.buffer.ptr,
                        self.shared.idx_k_raw.buffer.ptr,
                        self.shared.idx_w_raw.buffer.ptr,
                        w.positions_i64.buffer.ptr,
                        w.dsa_slots_i64.buffer.ptr,
                        inv_freq,
                        self.weights.buf(&format!("{ip}.k_norm.weight"))?.ptr,
                        self.weights.buf(&format!("{ip}.k_norm.bias"))?.ptr,
                        self.shared.idx_q_fp8.buffer.ptr,
                        self.shared.idx_w_out.buffer.ptr,
                        idx_cache.ptr,
                    ],
                    &s_rows,
                    self.stream.raw,
                )?;
            }
        }
        Ok(())
    }

    /// Sequence-independent attention front for 2-GPU gathered ContextSplit prefill:
    /// runs iHC pre (or fused previous-FFN iHC post+pre), `q_a_proj`, `kv_a_proj_with_mqa`,
    /// `linear_gate`, and on full indexer layers `indexer.wk` + `indexer.weights_proj` once across
    /// all `rows` before per-member `gathered_prefill_with`.
    #[allow(clippy::too_many_arguments)]
    fn attn_pre_gathered_front(
        &self,
        p: &str,
        full_idx: Option<usize>,
        wave_slot: usize,
        rows: usize,
        use_a: bool,
        fused_prev_post: Option<bool>,
    ) -> Result<()> {
        let w = &self.waves[wave_slot];
        let r_cur = if use_a { w.r_a.buffer } else { w.r_b.buffer };
        let s_rows = [Scalar::I32(rows as i32)];
        // SAFETY: arena weights and scratch live through stream drain.
        unsafe {
            if let Some(prev_use_a) = fused_prev_post {
                let r_in = if prev_use_a { w.r_a.buffer } else { w.r_b.buffer };
                self.programs.ihc_post_pre.launch(
                    &[
                        self.shared.delta.buffer.ptr,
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
                self.programs.ihc_pre.launch(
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
            if full_idx.is_some() {
                let ip = format!("{p}.self_attn.indexer");
                self.programs.proj_indexer_wk.launch(
                    &[
                        w.y.buffer.ptr,
                        self.weights.weight(&format!("{ip}.wk"))?.ptr,
                        self.shared.idx_k_raw.buffer.ptr,
                    ],
                    &s_rows,
                    self.stream.raw,
                )?;
                self.programs.proj_indexer_weights.launch(
                    &[
                        w.y.buffer.ptr,
                        self.weights.weight(&format!("{ip}.weights_proj"))?.ptr,
                        self.shared.idx_w_raw.buffer.ptr,
                    ],
                    &s_rows,
                    self.stream.raw,
                )?;
            }
        }
        Ok(())
    }

    fn dsa_attn(
        &self,
        kv_cache_buf: CuteafdDeviceBuffer,
        wave_slot: usize,
        rows: usize,
        decode_attention: bool,
    ) -> Result<()> {
        let w = &self.waves[wave_slot];
        let splits = if decode_attention { self.mla_splits.dsa } else { 1 };
        // SAFETY: arena scratch and wave IndexCache selection live through stream drain.
        unsafe {
            self.live.launch(&self.programs.mla_dsa_decode,
                &[
                    self.shared.query.buffer.ptr,
                    kv_cache_buf.ptr,
                    w.idx_cand_slots.buffer.ptr,
                    w.idx_cand_lens.buffer.ptr,
                    w.dsa_cu_seqlens.buffer.ptr,
                    self.shared.attn_out.buffer.ptr,
                    self.shared.lse_out.buffer.ptr,
                    self.shared.attn_scratch.buffer.ptr,
                ],
                &[
                    Scalar::I32(rows as i32),
                    Scalar::I32(rows as i32),
                    Scalar::I64(CANDIDATE_TOPK as i64),
                    Scalar::I32(splits),
                ],
                self.stream.raw,
            )
        }
    }

    /// ContextSplit dual 32-head partials (`h0` + `h32`) over parity-owned pages for `c_rows <= decode_rows`.
    #[allow(clippy::too_many_arguments)]
    fn dsa_attn_context_partials(
        &self,
        rank: usize,
        assembled_q: *mut std::ffi::c_void,
        kv_cache_buf: CuteafdDeviceBuffer,
        wave_slot: usize,
        chunk_start: usize,
        c_rows: usize,
        decode_attention: bool,
    ) -> Result<()> {
        let ctx_progs = self
            .programs
            .context
            .as_ref()
            .context("Hy4 ContextSplit programs missing")?;
        let ctx = self
            .shared
            .ctx
            .as_ref()
            .context("Hy4 ContextSplit scratch missing")?;
        let w = &self.waves[wave_slot];
        let splits = if decode_attention {
            self.mla_splits.dsa_partial
        } else {
            2
        };
        let (own_prog, peer_prog) = if rank == 0 {
            (&ctx_progs.dsa_partial_h0, &ctx_progs.dsa_partial_h32)
        } else {
            (&ctx_progs.dsa_partial_h32, &ctx_progs.dsa_partial_h0)
        };
        let slots_ptr = w
            .idx_cand_slots
            .buffer
            .ptr
            .cast::<u8>()
            .wrapping_add(chunk_start * CANDIDATE_TOPK * 4)
            .cast();
        let lens_ptr = w
            .idx_cand_lens
            .buffer
            .ptr
            .cast::<u8>()
            .wrapping_add(chunk_start * 4)
            .cast();
        let scalars = [
            Scalar::I32(c_rows as i32),
            Scalar::I64(CANDIDATE_TOPK as i64),
            Scalar::I32(splits),
        ];
        // SAFETY: assembled_q came from ContextExchange::wait_query; scratch lives in rank arena.
        unsafe {
            own_prog.launch(
                &[
                    assembled_q,
                    kv_cache_buf.ptr,
                    slots_ptr,
                    lens_ptr,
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
                    assembled_q,
                    kv_cache_buf.ptr,
                    slots_ptr,
                    lens_ptr,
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

    fn dsa_context_combine(
        &self,
        rank: usize,
        p: &str,
        recv_p: *mut std::ffi::c_void,
        recv_l: *mut std::ffi::c_void,
        chunk_start: usize,
        c_rows: usize,
    ) -> Result<()> {
        let ctx_progs = self
            .programs
            .context
            .as_ref()
            .context("Hy4 ContextSplit programs missing")?;
        let ctx = self
            .shared
            .ctx
            .as_ref()
            .context("Hy4 ContextSplit scratch missing")?;
        let (o0, l0, o1, l1) = if rank == 0 {
            (ctx.partial_own.buffer.ptr, ctx.lse_own.buffer.ptr, recv_p, recv_l)
        } else {
            (recv_p, recv_l, ctx.partial_own.buffer.ptr, ctx.lse_own.buffer.ptr)
        };
        let out_ptr = self
            .shared
            .attn_out
            .buffer
            .ptr
            .cast::<u8>()
            .wrapping_add(chunk_start * 32 * 512 * 2)
            .cast();
        let sink = self
            .weights
            .buf(&format!("{p}.self_attn.learnable_sink_param"))?
            .ptr;
        // SAFETY: partials finished on stream before combine; disjoint output slice.
        unsafe {
            ctx_progs.lse_combine2.launch(
                &[o0, l0, o1, l1, sink, out_ptr],
                &[Scalar::I32(c_rows as i32)],
                self.stream.raw,
            )
        }
    }

    fn dsa_context_gate_uv_o(&self, p: &str, layer: usize, rows: usize, phase: StepPhase) -> Result<()> {
        let ctx_progs = self
            .programs
            .context
            .as_ref()
            .context("Hy4 ContextSplit programs missing")?;
        let (_, w_uv) = self.weights.kv_b_absorbed(layer, 32)?;
        // SAFETY: arena weights and scratch live through stream drain.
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

    fn attn_out(&self, p: &str, layer: usize, gpus: usize, local_heads: usize, rows: usize, phase: StepPhase) -> Result<()> {
        let (_, w_uv) = self.weights.kv_b_absorbed(layer, local_heads)?;
        let sink = self
            .weights
            .buf(&format!("{p}.self_attn.learnable_sink_param"))?
            .ptr;
        // SAFETY: arena weights and scratch live through stream drain.
        unsafe {
            self.live.launch(self.programs.mla_sink_gate_uv_dsa(phase),
                &[
                    self.shared.attn_out.buffer.ptr,
                    w_uv,
                    self.shared.gate.buffer.ptr,
                    self.shared.lse_out.buffer.ptr,
                    sink,
                    self.shared.uv_out.buffer.ptr,
                ],
                &[Scalar::I32(rows as i32)],
                self.stream.raw,
            )?;
        }
        launch_proj_split(
            self,
            gpus,
            &format!("{p}.self_attn.o_proj"),
            &self.programs.proj_o_dsa,
            rows,
            phase,
            self.shared.uv_out.buffer,
            self.shared.delta.buffer,
            self.shared.delta_f32.buffer,
        )
    }

    /// Post-attention iHC update + FFN iHC pre (Hy4 has NO `post_proj_norm`).
    fn post_attn_ihc(&self, p: &str, wave_slot: usize, rows: usize, use_a: bool) -> Result<()> {
        let w = &self.waves[wave_slot];
        let (r_in, r_out) = if use_a {
            (w.r_a.buffer, w.r_b.buffer)
        } else {
            (w.r_b.buffer, w.r_a.buffer)
        };
        // SAFETY: arena weights and scratch live through stream drain.
        unsafe {
            self.live.launch(&self.programs.ihc_post_pre,
                &[
                    self.shared.delta.buffer.ptr,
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
                &[Scalar::I32(rows as i32)],
                self.stream.raw,
            )
        }
    }

    fn dense_ffn(&self, p: &str, gpus: usize, wave_slot: usize, rows: usize, phase: StepPhase) -> Result<()> {
        let w = &self.waves[wave_slot];
        let s_rows = [Scalar::I32(rows as i32)];
        launch_proj_out(
            self,
            &format!("{p}.mlp.gate_proj"),
            &self.programs.proj_dense_gate_up,
            rows,
            phase,
            w.y.buffer,
            self.shared.ffn_gate.buffer,
        )?;
        launch_proj_out(
            self,
            &format!("{p}.mlp.up_proj"),
            &self.programs.proj_dense_gate_up,
            rows,
            phase,
            w.y.buffer,
            self.shared.ffn_up.buffer,
        )?;
        // SAFETY: scratch buffers live through stream drain.
        unsafe {
            self.live.launch(&self.programs.post_silu_split_dense,
                &[
                    self.shared.ffn_gate.buffer.ptr,
                    self.shared.ffn_up.buffer.ptr,
                    self.shared.ffn_act.buffer.ptr,
                ],
                &s_rows,
                self.stream.raw,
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

    /// Local MoE frontend: direct router, FP8 K32 quant and shared expert FFN.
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
        self.shared_ffn(p, gpus, wave_slot, rows, phase)
    }

    fn wire_in(&self, wave_slot: usize) -> Result<CuteafdDeviceBuffer> {
        self.waves[wave_slot]
            .wire_in
            .as_ref()
            .or(self.shared.wire_in.as_ref())
            .map(|alloc| alloc.buffer)
            .context("Hy4 rank missing wire_in scratch")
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
        let wire_in = self.wire_in(wave_slot)?;
        let s_rows = [Scalar::I32(rows as i32)];
        // SAFETY: all buffers live through stream drain.
        unsafe {
            self.live.launch(self.programs.proj_router(phase),
                &[
                    w.y.buffer.ptr,
                    self.weights.weight(&format!("{p}.mlp.gate"))?.ptr,
                    self.shared.router_logits.buffer.ptr,
                ],
                &s_rows,
                self.stream.raw,
            )?;
            let bias = self
                .weights
                .buf(&format!("{p}.mlp.gate.e_score_correction_bias"))?
                .ptr;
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
                // Bucketed capture: copy and select only the live rows of the bucket.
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
            self.live.launch(&self.programs.route_weights,
                &[
                    self.shared.router_logits.buffer.ptr,
                    bias,
                    self.shared.route_ids.buffer.ptr,
                    self.shared.route_weights.buffer.ptr,
                ],
                &s_rows,
                self.stream.raw,
            )?;
            let grid = self.quantize_grid.blocks(rows, H);
            self.live.launch(&self.programs.expert_input_quant,
                &[
                    w.y.buffer.ptr,
                    wire_in.ptr,
                    wire_in.ptr.wrapping_byte_add(H),
                    wire_in.ptr,
                ],
                &[Scalar::I32(rows as i32), Scalar::I32(grid as i32)],
                self.stream.raw,
            )?;
        }
        Ok(())
    }

    fn shared_ffn(&self, p: &str, gpus: usize, wave_slot: usize, rows: usize, phase: StepPhase) -> Result<()> {
        let w = &self.waves[wave_slot];
        let s_rows = [Scalar::I32(rows as i32)];
        // SAFETY: all buffers live through stream drain.
        unsafe {
            launch_proj_out(
                self,
                &format!("{p}.mlp.shared_experts.gate_proj"),
                &self.programs.proj_shared_gate_up,
                rows,
                phase,
                w.y.buffer,
                self.shared.ffn_gate.buffer,
            )?;
            launch_proj_out(
                self,
                &format!("{p}.mlp.shared_experts.up_proj"),
                &self.programs.proj_shared_gate_up,
                rows,
                phase,
                w.y.buffer,
                self.shared.ffn_up.buffer,
            )?;
            self.live.launch(&self.programs.post_silu_split_shared,
                &[
                    self.shared.ffn_gate.buffer.ptr,
                    self.shared.ffn_up.buffer.ptr,
                    self.shared.ffn_act.buffer.ptr,
                ],
                &s_rows,
                self.stream.raw,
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

    fn local_exl3(
        &self,
        layer: usize,
        gpus: usize,
        wave_slot: usize,
        rows: usize,
        skip_routed_experts: bool,
    ) -> Result<()> {
        ensure!(
            self.live.step_header().is_none(),
            "Hy4 local EXL3 experts have no live kernel: they run in the exact-row LocalExperts section"
        );
        let wire_in = self.wire_in(wave_slot)?;
        // SAFETY: all buffers live through stream drain.
        unsafe {
            if !skip_routed_experts {
                let mut guard = self.onboarded_experts.borrow_mut();
                if let Some(experts) = guard.as_mut() {
                    experts.enqueue(
                        layer,
                        rows,
                        ExpertInput::Fp8K32(wire_in.ptr),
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
                            bytes: rows * H * 4,
                            device_id: self.device.id,
                            flags: 0,
                        };
                        self.device.library.cuda_f32_to_bf16_async(
                            exp_out,
                            self.shared.routed_out.buffer,
                            rows * H,
                            self.stream.raw,
                        )?;
                    }
                } else {
                    anyhow::bail!(
                        "Hy4 layer {layer}: no onboarded hy4:exl3-k45-mul1 expert package loaded \
                         (pass --peers, --expert-package, or --skip-routed-experts)"
                    );
                }
            } else {
                self.device.library.cuda_zero_bytes_async(
                    self.shared.routed_out.buffer,
                    rows * H * 2,
                    self.stream.raw,
                )?;
                if gpus == 2 {
                    self.device.library.cuda_zero_bytes_async(
                        self.shared.delta_f32.buffer,
                        rows * H * 4,
                        self.stream.raw,
                    )?;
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
        ensure!(
            local_f32.bytes >= bytes && !peer_f32_ptr.is_null(),
            "Hy4 TP2 local reduce operand invalid"
        );
        let local = CuteafdDeviceBuffer { bytes, ..local_f32 };
        let peer = CuteafdDeviceBuffer {
            ptr: peer_f32_ptr,
            bytes,
            device_id: self.device.id,
            flags: 0,
        };
        let (a, b) = if rank == 0 { (local, peer) } else { (peer, local) };
        if let Some(header) = self.live.step_header() {
            // Bucketed capture: reduce, egress and narrow only the live rows of the bucket.
            let narrow = self.narrow.as_ref().context("bucketed Hy4 capture requires the live F32 narrow")?;
            // SAFETY: as below; the wave arena owns the header through every replay.
            unsafe {
                self.f32_add.launch_live(a, b, self.shared.delta_sum_f32.buffer, rows, width,
                    header.live_rows_ptr(), self.stream.raw)?;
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
            self.f32_add
                .launch(a, b, self.shared.delta_sum_f32.buffer, elems, self.stream.raw)?;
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

    /// Materialize the deferred previous layer's FFN delta into `self.shared.delta` without
    /// applying `ihc_post`, so the next layer's attention can fuse `ihc_post` + `ihc_pre` into
    /// one `ihc_post_pre` launch.
    #[allow(clippy::too_many_arguments)]
    fn prepare_deferred_ffn_delta(
        &self,
        rank: usize,
        gpus: usize,
        prev: DeferredFfn,
        wave_slot: usize,
        rows: usize,
        skip_routed: bool,
        ffn_recv_ptr: *mut std::ffi::c_void,
        routed_recv_offset: usize,
    ) -> Result<()> {
        let prev_p = format!("model.layers.{}", prev.layer);
        if gpus == 2 {
            if prev.is_dense {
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
                        H,
                        None,
                        routed_in,
                        ffn_recv_ptr.wrapping_byte_add(routed_recv_offset),
                        self.shared.routed_out.buffer,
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
        if !prev.is_dense {
            let live_rows = self.live.live_rows();
            // SAFETY: routed_out and shared_out finished in stream order into disjoint delta.
            unsafe {
                if live_rows.is_null() {
                    self.bf16_add.launch(
                        self.shared.routed_out.buffer,
                        self.waves[wave_slot].shared_out.buffer,
                        self.shared.delta.buffer,
                        rows * H,
                        self.stream.raw,
                    )?;
                } else {
                    self.bf16_add.launch_live(
                        self.shared.routed_out.buffer,
                        self.waves[wave_slot].shared_out.buffer,
                        self.shared.delta.buffer,
                        rows,
                        H,
                        live_rows,
                        self.stream.raw,
                    )?;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_deferred_ffn_local(
        &self,
        rank: usize,
        gpus: usize,
        prev: DeferredFfn,
        wave_slot: usize,
        rows: usize,
        use_a: bool,
        skip_routed: bool,
        ffn_recv_ptr: *mut std::ffi::c_void,
        routed_recv_offset: usize,
    ) -> Result<()> {
        self.prepare_deferred_ffn_delta(
            rank,
            gpus,
            prev,
            wave_slot,
            rows,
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
        // SAFETY: scratch buffers live through stream drain.
        unsafe {
            self.live.launch(&self.programs.ihc_post,
                &[
                    self.shared.delta.buffer.ptr,
                    r_in.ptr,
                    w.post_ffn.buffer.ptr,
                    r_out.ptr,
                ],
                &[Scalar::I32(rows as i32)],
                self.stream.raw,
            )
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
        let live_rows = self.live.live_rows();
        // SAFETY: router wrote route_ids on this stream; engine drains before dropping counters.
        unsafe {
            tally.record(
                self.shared.route_ids.buffer.ptr,
                rows,
                (!live_rows.is_null()).then_some(live_rows.cast::<i32>()),
                u32::MAX,
                true,
                self.stream.raw,
            )
        }
    }
}

/// Per-member gathered ContextSplit prefill plan staged in `begin_batch`.
#[derive(Clone, Copy, Debug)]
struct GatheredMemberPlan {
    shards: [usize; 2],
    commit_counts: [[usize; CONTEXT_COMMIT_PLANES]; 2],
}

#[derive(Clone, Debug)]
struct ActiveMember {
    sequence: usize,
    slot: usize,
    pos_start: usize,
    row_start: usize,
    row_len: usize,
    gathered: Option<GatheredMemberPlan>,
    /// A gathered BMS member's staging seals and seam page (#483).
    bms: Option<GatheredBms>,
}

#[derive(Clone, Copy, Debug)]
struct DeferredFfn {
    layer: usize,
    is_dense: bool,
    reduce_routed_tp2: bool,
}

struct ActiveBatch {
    wave_slot: usize,
    rows: usize,
    pt_stride: usize,
    ctx_pt_stride: usize,
    ctx_slot_counter: usize,
    context_gathered: bool,
    graphed: bool,
    /// Zero-waste bucketed decode (#648): the target sections key, record and replay at
    /// `graph_rows` under the wave's step header; host joins stay at `rows`.
    bucketed: bool,
    /// [`live::graph_rows`] of `rows`: the bucket rung when `bucketed`, else `rows`.
    graph_rows: usize,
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
    /// The BMS pages this prefill launch seals around each layer's attention (RFC #402 C4).
    seals: Option<PrefillSealer>,
    /// True during capture-only startup prewarm (`GRAPH_PREWARM=on`): skip host joins,
    /// eager non-captured helpers, peer exchanges, and head projections.
    prewarm: bool,
}

impl ActiveBatch {
    /// The step header a bucketed target section on rank `r` records, or `None` (exact rows).
    fn header(&self, r: &RankRuntime<'_>) -> Option<DecodeStepHeaderDeviceRef> {
        self.bucketed.then(|| r.waves[self.wave_slot].header)
    }
}

/// Coordinator Hy4 execution engine (1x RTX TP1 or 2x RTX TP2, 0-Spark or Spark-backed).
pub struct Hy4Engine<'a> {
    pub cfg: Hy4Config,
    pub max_rows: usize,
    pub decode_rows: usize,
    pub prefill_waves: usize,
    pub max_pages: usize,
    pub max_sequences: usize,
    pub max_context: usize,
    pub skip_routed_experts: bool,
    pub dump_dir: Option<std::path::PathBuf>,
    max_seq_pages: usize,
    context_split: bool,
    admitted_pages: usize,
    graphs_enabled: Cell<bool>,
    graph_cycles: RefCell<Option<graph_device::EventCycles<'a>>>,
    // SparkLink sessions register rank-0 wave `wire_in` request planes; `spark` must drop
    // before `ranks` so its QPs/MRs are destroyed before `WaveScratch` device arenas are freed.
    spark: Option<SparkLink<'a>>,
    metadata_uploads: Vec<Vec<MetadataUpload<'a>>>,
    ranks: Vec<RankRuntime<'a>>,
    // ContextExchange borrows PeerExchange's abort words, so it must drop before peer_exchange.
    context_exchange: Option<ContextExchange<'a>>,
    peer_exchange: Option<PeerExchange<'a>>,
    ffn_routed_recv_offset: usize,
    head_handoff: Option<Handoff<'a>>,
    onboarded_layers: BTreeSet<usize>,
    next_identity: u64,
    placement_version: u64,
    full_index_of: BTreeMap<usize, usize>,
    golden_placement: Hy4Placement,
    draft: Option<super::draft::Drafter<'a>>,
    verifying: bool,
    expert_usage: Option<ExpertUsage<'a>>,
    count_expert_usage: bool,
    terminal: bool,
    /// A BMS launch's ranks (`MLA_KV_CACHE=i4m`, `i4m:i8`; RFC #402).
    bms: Option<Rc<BmsRanks<'a>>>,
    /// The zero-waste bucketed decode width (`--decode-graph-buckets`, #648), or `None` for
    /// exact-row graphs.
    live_width: Option<usize>,
}

impl<'a> Hy4Engine<'a> {
    /// Single-sequence constructor used by `hy4-golden`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        devices: &[Device<'a>],
        programs: &'a Programs<'a>,
        manifest_path: Option<&Path>,
        checkpoint: &Checkpoint,
        cfg: Hy4Config,
        kv_format: MlaKvLayout,
        attention: AttentionPlacement,
        max_rows: usize,
        decode_rows: usize,
        prefill_waves: usize,
        max_pages: usize,
        skip_routed_experts: bool,
        onboarded_experts: Vec<Option<Exl3Tp2<'a>>>,
    ) -> Result<Self> {
        let context_split = devices.len() == 2 && attention == AttentionPlacement::Context;
        let max_context = crate::families::hy4_common::served_context_tokens(
            max_pages, if context_split { devices.len() } else { 1 });
        Self::new_serving(
            devices,
            programs,
            None,
            None,
            manifest_path,
            checkpoint,
            cfg,
            kv_format,
            attention,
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
        )
    }

    /// Serving & multi-sequence constructor with pages-only COW pool and packed scratch arenas
    /// matching `Hy4Inputs` admission.
    #[allow(clippy::too_many_arguments)]
    pub fn new_serving(
        devices: &[Device<'a>],
        programs: &'a Programs<'a>,
        mut preloaded_programs: Option<Vec<Hy4Programs<'a>>>,
        preloaded_weights: Option<Vec<Hy4RankWeights<'a>>>,
        manifest_path: Option<&Path>,
        checkpoint: &Checkpoint,
        cfg: Hy4Config,
        kv_format: MlaKvLayout,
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
        mut onboarded_experts: Vec<Option<Exl3Tp2<'a>>>,
        draft_peer_rows: usize,
        media: crate::shared::vision::push::Contribution,
    ) -> Result<Self> {
        ensure!(
            (1..=WIDE_DECODE_ROWS as usize).contains(&decode_rows),
            "Hy4 split-K decode exports cover at most {WIDE_DECODE_ROWS} rows; got {decode_rows}"
        );
        let max_rows = unit_rows.max(decode_rows);
        let gpus = devices.len();
        ensure!(matches!(gpus, 1 | 2), "Hy4Engine supports 1 or 2 GPUs, got {gpus}");
        let context_split = match (gpus, attention) {
            (1, AttentionPlacement::Heads) => false,
            (2, AttentionPlacement::Heads) => false,
            (2, AttentionPlacement::Context) => true,
            _ => anyhow::bail!(
                "Hy4Engine does not support attention placement {attention:?} on {gpus} GPU(s)"
            ),
        };
        ensure!(onboarded_experts.len() == gpus, "onboarded_experts rank count mismatch");
        ensure!(
            max_sequences > 0 && max_pages > 0 && unit_rows > 0 && (1..=4).contains(&prefill_waves),
            "invalid Hy4Engine extents"
        );
        if let Some(pre) = &preloaded_programs {
            ensure!(pre.len() == gpus, "preloaded Hy4Programs rank count mismatch");
        }
        if let Some(pre) = &preloaded_weights {
            ensure!(pre.len() == gpus, "preloaded Hy4RankWeights rank count mismatch");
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
        // BMS pages on two GPUs run ContextSplit (#483; admission refuses an integer head split).
        ensure!(!kv_format.is_bms() || gpus == 1 || context_split, "Hy4 BMS MLA_KV_CACHE={kv_format} on two GPUs needs \
            ATTENTION_PLACEMENT=context");
        // Its owners on each rank: one staged open page per request slot and layer, the seal
        // lists and the writer operands, as admission charged them.
        let bms_owners = (0..gpus).map(|gpu| kv_format.is_bms()
            .then(|| BmsOwners::new("hy4", gpu, cfg.layers, max_sequences, decode_rows, max_rows, prefill_waves))
            .transpose()).collect::<Result<Vec<_>>>()?;
        let head_rows = max_rows.min(DECODE_ROWS as usize);
        let index_topk =
            IndexTopkScratch::resolve_for_rows(manifest_path, gpus, context_split, admitted_context, decode_rows)?;
        let weights_all = match preloaded_weights {
            Some(pre) => pre,
            None => Hy4RankWeights::load_all(
                devices,
                programs,
                checkpoint,
                &cfg,
                max_rows,
                decode_rows,
                head_rows,
                media,
            )?,
        };
        let max_seq_pages = admitted_context.div_ceil(PAGE_ROWS).max(16);

        let metadata_uploads = if context_split {
            (0..gpus)
                .map(|rank| {
                    (0..prefill_waves)
                        .map(|slot| {
                            let wave = WaveScratchLayout::new_with_context(
                                &cfg,
                                rank,
                                slot,
                                gpus,
                                max_rows,
                                max_seq_pages,
                                max_sequences,
                                true,
                            )?;
                            MetadataUpload::new(
                                &[devices[rank]],
                                wave_metadata_layout_for_rank(rank, slot, &wave.arena)?,
                            )
                        })
                        .collect::<Result<Vec<_>>>()
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            vec![(0..prefill_waves)
                .map(|slot| {
                    let wave = WaveScratchLayout::new_with_context(
                        &cfg,
                        0,
                        slot,
                        gpus,
                        max_rows,
                        max_seq_pages,
                        max_sequences,
                        false,
                    )?;
                    MetadataUpload::new(devices, wave_metadata_layout_for_rank(0, slot, &wave.arena)?)
                })
                .collect::<Result<Vec<_>>>()?]
        };

        let mut ranks = Vec::with_capacity(gpus);
        for (rank, weights) in weights_all.into_iter().enumerate() {
            let device = devices[rank];
            let stream = Rc::new(Stream::new(device)?);
            let progs = match preloaded_programs.as_mut() {
                Some(pre) => pre.remove(0),
                None => device.run(|| Hy4Programs::load(programs, gpus, kv_format, context_split, decode_rows))?,
            };
            let sms = device.run(|| device.library.sm_count())?;
            let mla_splits = MlaSplitPlan::new(&progs, max_context, decode_rows, sms)?;
            let attn_scratch = mla_split_scratch_bytes(decode_rows, gpus)
                .max(if context_split { hy4_dsa_partial_scratch_bytes(decode_rows) } else { 0 });
            let cache = Rc::new(Hy4CacheRank::new(
                vec![stream.clone()],
                &cfg,
                kv_format,
                max_pages,
                max_sequences,
                bms_owners[rank].as_ref().map(|owners| (owners.staging, mark_slots)),
            )?);
            let native_layout = weights.native.scratch_layout(max_rows)?;
            let native_head_layout = weights.native.head_scratch_layout(head_rows)?;
            let shared = SharedScratch::new(
                device,
                &stream,
                &cfg,
                rank,
                gpus,
                max_rows,
                decode_rows,
                weights.local_vocab,
                attn_scratch,
                context_split,
                index_topk,
                native_layout.as_ref(),
                native_head_layout.as_ref(),
            )?;
            let context_staging = if context_split {
                Some(ContextStaging::new(device, &cfg, kv_format, rank, max_seq_pages)?)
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
                    gpus,
                    max_rows,
                    max_seq_pages,
                    max_sequences,
                    context_split,
                )?);
            }
            let bf16_add = device.run(|| device.library.bf16_add())?;
            let f32_add = device.run(|| device.library.f32_add())?;
            let quantize_grid = Fp8QuantizeGrid::new(sms, None)?;
            ranks.push(RankRuntime {
                graphs: Hy4Graphs::new(),
                device,
                stream,
                programs: progs,
                mla_splits,
                weights,
                l2_prefetch: None,
                cache,
                shared,
                context_staging,
                waves,
                bf16_add,
                f32_add,
                quantize_grid,
                onboarded_experts: RefCell::new(onboarded_experts[rank].take()),
                bms: None,
                live: LivePrograms::default(),
                narrow: None,
                row_copy: None,
            });
        }
        let bms = if kv_format.is_bms() {
            let prefix = if gpus == 1 { "hy4" } else { "hy42" };
            let mut bound = Vec::with_capacity(gpus);
            for (rank, (r, owners)) in ranks.iter_mut().zip(bms_owners).enumerate() {
                let owners = owners.context("Hy4 BMS rank without its owners")?;
                let cache: Rc<dyn BmsCache + 'a> = r.cache.clone();
                let context = match &r.context_staging {
                    Some(staging) => Some(ContextBms { rank, staging: staging.kv.buffer }),
                    None => None,
                };
                let bms = Rc::new(r.device.run(|| BmsRank::new("hy4", prefix, rank, r.stream.clone(), cache, cfg.layers,
                    programs, kv_format, owners, context))?);
                r.bms = Some(bms.clone());
                bound.push(bms);
            }
            Some(Rc::new(BmsRanks::new(bound)?))
        } else {
            None
        };

        let peer_rows = max_rows.max(draft_peer_rows);
        let ffn_routed_recv_offset = hy4_peer_ffn_routed_offset(&cfg, peer_rows);
        let peer_exchange = if gpus == 2 {
            let sizes = hy4_peer_slot_sizes(&cfg, peer_rows);
            let decode_lane_bytes = (decode_rows * HC * H * 2).max(decode_rows * 2 * H * 4);
            let exchange = PeerExchange::new_abortable_sized(
                devices[0].library,
                [
                    RankDevice {
                        device: ranks[0].device.id,
                        stream: ranks[0].stream.raw,
                    },
                    RankDevice {
                        device: ranks[1].device.id,
                        stream: ranks[1].stream.raw,
                    },
                ],
                &sizes,
                decode_lane_bytes,
            )?;
            exchange.trace_identity("hy4.tp2");
            Some(exchange)
        } else {
            None
        };
        let context_exchange = if context_split {
            let peer = peer_exchange
                .as_ref()
                .context("Hy4 ContextSplit requires TP2 PeerExchange")?;
            let abort = [
                peer.abort_word(0)?
                    .context("Hy4 rank 0 exchange not abortable")?,
                peer.abort_word(1)?
                    .context("Hy4 rank 1 exchange not abortable")?,
            ];
            let buffers = hy4_context_buffers(&cfg, decode_rows);
            Some(ContextExchange::new(
                devices[0].library,
                [
                    RankDevice {
                        device: ranks[0].device.id,
                        stream: ranks[0].stream.raw,
                    },
                    RankDevice {
                        device: ranks[1].device.id,
                        stream: ranks[1].stream.raw,
                    },
                ],
                &buffers,
                Some(abort),
            )?)
        } else {
            None
        };
        let head_handoff = if gpus == 2 {
            Some(Handoff::new(
                ranks[0].stream.clone(),
                ranks[1].stream.clone(),
            )?)
        } else {
            None
        };

        let mut full_index_of = BTreeMap::new();
        for (idx, &layer) in cfg.full_indexer_layers().iter().enumerate() {
            full_index_of.insert(layer, idx);
        }

        let golden_units: Vec<u32> = if context_split {
            (0..max_pages * 2).map(|p| p as u32).collect()
        } else {
            (0..max_pages).map(|p| p as u32).collect()
        };
        let golden_placement = Hy4Placement::new(golden_units, 0);

        Ok(Self {
            cfg,
            max_rows,
            decode_rows,
            prefill_waves,
            max_pages,
            max_sequences,
            max_context,
            skip_routed_experts,
            dump_dir: None,
            max_seq_pages: max_seq_pages.max(16),
            context_split,
            admitted_pages: index_topk.admitted_pages,
            graphs_enabled: Cell::new(false),
            graph_cycles: RefCell::new(None),
            metadata_uploads,
            ranks,
            context_exchange,
            peer_exchange,
            ffn_routed_recv_offset,
            head_handoff,
            spark: None,
            onboarded_layers: BTreeSet::new(),
            next_identity: 1,
            placement_version: 1,
            full_index_of,
            golden_placement,
            draft: None,
            verifying: false,
            expert_usage: None,
            count_expert_usage: false,
            terminal: false,
            bms,
            live_width: None,
        })
    }

    /// The seal launch of a BMS launch; `None` for every other record.
    pub fn bms_sealer(&self) -> Option<Rc<BmsRanks<'a>>> { self.bms.clone() }

    /// Device mark slots: a BMS launch's open-page marks.
    pub fn mark_slots(&self) -> usize { self.ranks[0].cache.mark_slots() }

    pub fn attach_drafter(&mut self, drafter: super::draft::Drafter<'a>) -> Result<()> {
        ensure!(
            drafter.tp() <= self.ranks.len(),
            "Hy4 DFly2 TP{} exceeds coordinator GPU count {}",
            drafter.tp(),
            self.ranks.len()
        );
        self.draft = Some(drafter);
        Ok(())
    }

    pub fn set_provisional(&mut self, enabled: bool) -> Result<()> {
        self.verifying = enabled;
        Ok(())
    }

    pub fn draft_valid(&self, placement: &Hy4Placement) -> bool {
        self.draft
            .as_ref()
            .is_some_and(|d| d.valid(placement.slot, placement.len))
    }

    pub fn invalidate_draft(&self, slot: usize) {
        if let Some(d) = &self.draft {
            d.invalidate(slot);
        }
    }

    pub fn accept_draft(&self, slot: usize, row: usize, pos: usize) -> Result<()> {
        let Some(draft) = &self.draft else {
            return Ok(());
        };
        let streams: Vec<&Stream<'a>> = self.ranks.iter().map(|r| r.stream.as_ref()).collect();
        draft.accept(slot, row, pos, &streams)
    }

    pub fn draft_propose(
        &self,
        placement: &Hy4Placement,
        bonus: u32,
        depth: usize,
    ) -> Result<Vec<u32>> {
        if !self.draft_valid(placement) || depth == 0 {
            return Ok(Vec::new());
        }
        let member = super::draft::Member {
            slot: placement.slot,
            pos: placement.len,
            bonus,
            depth,
            rope_delta: 0,
        };
        let mut batch = self.draft_batch(&[member])?;
        Ok(batch.pop().unwrap_or_default())
    }

    pub fn draft_batch(&self, members: &[super::draft::Member]) -> Result<Vec<Vec<u32>>> {
        let Some(draft) = &self.draft else {
            return Ok(vec![Vec::new(); members.len()]);
        };
        if members.is_empty() {
            return Ok(Vec::new());
        }
        let draft_tp = draft.tp();
        let decode_cycle = self.graphs_active();
        if decode_cycle {
            for r in &self.ranks[..draft_tp] {
                r.graphs.cycle(GraphCycle::Decode);
            }
            self.begin_graph_cycle()?;
        }
        let streams: Vec<&Stream<'a>> = self.ranks[..draft_tp].iter().map(|r| r.stream.as_ref()).collect();
        let ropes: Vec<CuteafdDeviceBuffer> =
            self.ranks[..draft_tp].iter().map(|r| r.weights.inv_freq.buffer).collect();
        let graph_refs: Vec<&Hy4Graphs<'a>> = self.ranks[..draft_tp].iter().map(|r| &r.graphs).collect();
        let graphs = (self.graphs_active() && self.dump_dir.is_none()).then_some(graph_refs.as_slice());
        let emb = self.ranks[0]
            .weights
            .embedding
            .as_ref()
            .context("Hy4 rank 0 missing TokenEmbedding for DFly2")?;
        let out = draft.propose(
            &streams,
            emb,
            members,
            graphs,
            &ropes,
            self.peer_exchange.as_ref(),
            self.context_split,
            |rank, layer| self.ranks[rank].cache.dsa_kv_layer(layer),
            |buf, count| self.project_head_buf(buf, count),
        );
        match out {
            Ok(proposals) => {
                if decode_cycle {
                    self.graph_completed()?;
                }
                Ok(proposals)
            }
            Err(err) => {
                if decode_cycle {
                    self.abandon_graph_cycle();
                }
                Err(err)
            }
        }
    }

    pub fn retained_draft_graph_rows(&self, members: usize) -> usize {
        let block = self
            .draft
            .as_ref()
            .map_or(7, |d| d.cfg.block_rows());
        let rows = members * block;
        self.ranks
            .iter()
            .map(|r| r.graphs.retained_draft_rows(rows))
            .sum()
    }

    pub fn library(&self) -> &'a cuteafd_ffi::NativeLibrary {
        self.ranks[0].device.library
    }

    pub fn prefill_waves(&self) -> usize {
        self.prefill_waves
    }

    pub fn gpus(&self) -> usize {
        self.ranks.len()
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

    pub fn attach_spark(&mut self, link: SparkLink<'a>, onboarded_layers: Vec<usize>) {
        self.spark = Some(link);
        self.onboarded_layers = onboarded_layers.into_iter().collect();
    }

    pub fn configure_expert_usage(
        &mut self,
        geometry: Option<&cuteafd_core::expert_usage::Geometry>,
        reader: cuteafd_core::expert_usage::Reader,
    ) -> Result<()> {
        let Some(geometry) = geometry else {
            return Ok(());
        };
        let r0 = &self.ranks[0];
        let usage = ExpertUsage::new(
            r0.device.library,
            geometry.clone(),
            &[UsageDevice {
                logical: 0,
                cuda: r0.device.id,
            }],
            reader,
        )?;
        self.expert_usage = Some(usage);
        Ok(())
    }

    pub fn enable_expert_usage(&mut self) {
        self.count_expert_usage = self.expert_usage.is_some();
    }

    pub fn configure_graphs(
        &mut self,
        policies: &[cuteafd_loader_placement::placement::graph_reserve::Resolved],
    ) -> Result<()> {
        ensure!(policies.len() == self.ranks.len(), "Hy4 graph policy rank count mismatch");
        for (r, &policy) in self.ranks.iter_mut().zip(policies) {
            r.graphs.attach(r.device.library, r.device.id, policy)?;
        }
        let enabled = policies.iter().any(|policy| policy.bytes > 0);
        if enabled {
            let streams: Vec<(i32, *mut std::ffi::c_void)> = self
                .ranks
                .iter()
                .map(|r| (r.device.id, r.stream.raw))
                .collect();
            *self.graph_cycles.borrow_mut() = Some(graph_device::EventCycles::new(
                self.ranks[0].device.library,
                &streams,
            )?);
        } else {
            *self.graph_cycles.borrow_mut() = None;
        }
        self.graphs_enabled.set(enabled);
        Ok(())
    }

    /// Resolves `--decode-graph-buckets` (#648) after [`Self::configure_graphs`] attached the
    /// per-rank reserve `policies`. Active, it binds every rank's `*_live` twins, the native
    /// live projections, the live F32 narrow and row copy, and records the bucket width that
    /// [`live::graph_rows`] keys the target sections at. Unqualified `auto` and `off` probe and
    /// load nothing: exact-row graphs exactly as before.
    pub fn configure_live_buckets(
        &mut self,
        requested: DecodeGraphBuckets,
        decode_graphs: bool,
        policies: &[cuteafd_loader_placement::placement::graph_reserve::Resolved],
        charged: bool,
        programs: &'a Programs<'a>,
    ) -> Result<()> {
        let state = DecodeGraphState::effective(decode_graphs, policies.iter().copied());
        // TP1 Spark-routed `DsaSpark` captures `index_topk_decode`; elsewhere it runs between sections.
        let topk_in_section = self.ranks.len() == 1;
        let ineligible: Vec<String> = [
            self.bms.is_some().then_some("BMS (i4m) MLA KV records have no *_live twins"),
            self.skip_routed_experts.then_some("--skip-routed-experts decodes eagerly"),
        ]
        .into_iter()
        .flatten()
        .map(str::to_owned)
        .collect();
        let edges = RefCell::new(Vec::new());
        let ranks = &mut self.ranks;
        let width = live::resolve(
            "hy4",
            requested,
            cuteafd_loader_hy4::families::hy4::graph_reserve::BUCKETS_QUALIFIED,
            state,
            self.decode_rows,
            |rungs| {
                if !ineligible.is_empty() {
                    return LiveDecodeRequirements::checked(ineligible, Vec::new());
                }
                let max = rungs.last().copied().unwrap_or(1);
                let (mut missing, mut ineligible, mut found) = (Vec::new(), Vec::new(), Vec::new());
                let threshold = |name, rows| ProjectionThreshold { name, skinny_rows: rows };
                for r in ranks.iter_mut() {
                    {
                        let exact = r.bucketed_programs(topk_in_section);
                        missing.extend(LivePrograms::missing(programs, &exact));
                        found.extend(LivePrograms::edges(&exact, max).into_iter()
                            .map(|rows| threshold("hy4.program_route", rows)));
                    }
                    missing.extend(live::missing_abi(r.device.library, &r.f32_add));
                    let device = r.device;
                    let native = &mut r.weights.native;
                    match device.run(|| {
                        missing.extend(native.bind_live_target(programs, rungs));
                        native.live_thresholds(max)
                    }) {
                        Ok(rows) => found.extend(rows.into_iter().map(|rows| threshold("hy4.native_projection", rows))),
                        Err(error) => ineligible.push(format!("{error:#}")),
                    }
                }
                *edges.borrow_mut() = found;
                missing.sort();
                missing.dedup();
                LiveDecodeRequirements::checked(ineligible, missing)
            },
            |_| edges.take(),
        )?;
        // Admission charged the bucketed census only for a launch whose installed twins it
        // proved; exact rows under that smaller reserve would evict, so refuse instead.
        ensure!(width.is_some() || !charged,
            "Hy4 admission charged the bucketed decode-graph census but buckets did not resolve; \
             rebuild the coordinator programs or set DECODE_GRAPH_BUCKETS=off");
        if width.is_some() && !charged {
            tracing::warn!("Hy4 decode-graph buckets resolved under the exact-row graph census (over-reserved)");
        }
        let Some(width) = width else {
            return Ok(());
        };
        for r in &mut self.ranks {
            let device = r.device;
            let live = device.run(|| LivePrograms::load(programs, &r.bucketed_programs(topk_in_section)))?;
            r.live = live;
            r.narrow = Some(device.run(|| device.library.f32_bf16_narrow())?);
            r.row_copy = Some(device.run(|| device.library.device_row_copy())?);
        }
        self.live_width = Some(width);
        tracing::info!(width, rungs = ?live::ladder(width), "Hy4 zero-waste bucketed decode graphs active");
        Ok(())
    }

    /// The row count a decode/verify step of `rows` rows keys its target sections at.
    pub fn bucket_rows(&self, rows: usize) -> usize {
        if self.graphs_active() { live::graph_rows(self.live_width, rows) } else { rows }
    }

    pub fn graphs_active(&self) -> bool {
        self.graphs_enabled.get() && self.ranks.iter().all(|r| r.graphs.attached())
    }

    pub fn without_graphs<T>(&self, run: impl FnOnce(&Self) -> Result<T>) -> Result<T> {
        let prev = self.graphs_enabled.replace(false);
        let out = run(self);
        self.graphs_enabled.set(prev);
        out
    }

    pub fn without_graphs_mut<T>(
        &mut self,
        run: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        let prev = self.graphs_enabled.replace(false);
        let out = run(self);
        self.graphs_enabled.set(prev);
        out
    }

    pub fn retained_graph_rows(&self, rows: usize) -> usize {
        let rows = live::graph_rows(self.live_width, rows);
        self.ranks.iter().map(|r| r.graphs.retained_rows(rows)).sum()
    }

    fn set_graph_cycle(&self, priority: ReadPriority) {
        let cycle = match priority {
            ReadPriority::Decode | ReadPriority::DecodeFirst if self.verifying => GraphCycle::Verify,
            ReadPriority::Decode | ReadPriority::DecodeFirst => GraphCycle::Decode,
            _ => GraphCycle::Prefill,
        };
        for r in &self.ranks {
            r.graphs.cycle(cycle);
        }
    }

    fn begin_graph_cycle(&self) -> Result<()> {
        if !self.graphs_active() {
            return Ok(());
        }
        let mut cycles = self.graph_cycles.borrow_mut();
        let Some(cycles) = cycles.as_mut() else {
            return Ok(());
        };
        // SAFETY: every Hy4 graph captures only persistent engine weights, cache, scratch, and EXL3 owners.
        unsafe {
            cycles.begin_persistent(|visit| {
                for r in &self.ranks {
                    r.graphs.visit(visit)?;
                }
                Ok(())
            })
        }
    }

    pub fn graph_completed(&self) -> Result<()> {
        if !self.graphs_active() {
            return Ok(());
        }
        let mut cycles = self.graph_cycles.borrow_mut();
        let Some(cycles) = cycles.as_mut() else {
            return Ok(());
        };
        for r in &self.ranks {
            r.graphs.tick();
        }
        // SAFETY: every rank's launches for the submitted decode step are queued on its stream.
        unsafe { cycles.complete() }
    }

    fn abandon_graph_cycle(&self) {
        if let Some(cycles) = self.graph_cycles.borrow_mut().as_mut() {
            cycles.abandon();
        }
    }

    fn settle_prewarm_cycle(&self) -> Result<()> {
        self.graph_completed()?;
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
    /// On TP1 Spark full-indexer `DsaSpark` layers, prewarm intentionally targets only
    /// the base short-context page-table bucket (`prewarm_base_table_width`, up to 64
    /// pages / 4,096 tokens): each larger `pt_stride` bucket adds 1,280 graphs (~238+ MiB),
    /// which would exceed `Layout::SingleSpark`'s 194 MiB soft-cap headroom (`966 / 1,160 MiB`)
    /// and evict base widths via cold donors. Longer contexts fall back cleanly to lazy
    /// capture while shared-indexer (`table_width = 0`), local/dense, TP2 ContextSplit,
    /// Tail, and DFly2 graphs stay prewarmed at every context length.
    fn prewarm_target_row(&mut self, rows: usize) -> Result<()> {
        let base_table_width = super::graphs::prewarm_base_table_width(
            self.context_split,
            self.max_pages,
            self.max_seq_pages,
        );
        // Bucketed target sections key at the rung: the first width reaching it captures them
        // and the bank skips the rest, while LocalExperts and Tail capture at every width.
        let bucketed = live::header(self.live_width, rows, false)?.is_some();
        let mut batch = ActiveBatch {
            wave_slot: 0,
            rows,
            pt_stride: base_table_width,
            ctx_pt_stride: 1,
            ctx_slot_counter: 0,
            context_gathered: false,
            graphed: true,
            bucketed,
            graph_rows: live::graph_rows(self.live_width, rows),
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
            seals: None,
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

    /// Capture every reachable rank-local decode/verify (base short-context page-table
    /// bucket on TP1 Spark full-indexer `DsaSpark`) and DFly2 graph section at startup
    /// without executing kernels (`GRAPH_PREWARM=on`). Under `GRAPH_PREWARM=off`,
    /// `sites::startup` returns `None` and sections capture lazily on first use.
    pub fn prewarm_graphs(&mut self, effective_draft_depth: usize) -> Result<()> {
        if !self.graphs_active() || self.skip_routed_experts || self.dump_dir.is_some() {
            return Ok(());
        }
        let Some(_startup) = crate::shared::decode_graph::sites::startup(
            super::graph_sites::spans("hy4.section", false),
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
        let base_table_width = super::graphs::prewarm_base_table_width(
            self.context_split,
            self.max_pages,
            self.max_seq_pages,
        );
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
                    .context("Hy4 rank 0 missing TokenEmbedding for DFly2 prewarm")?;
                let rope0 = r0.weights.inv_freq.buffer;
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
            bucket_rungs = ?super::graphs::prewarm_bucket_rungs(self.live_width, target_limit),
            base_table_width,
            draft_counts = draft_limit,
            draft_depth,
            ?captured,
            ?draft_summary,
            ?target_summaries,
            ?reserve_exhausted,
            elapsed_ms = started.elapsed().as_millis() as u64,
            "Hy4 decode graph prewarm completed"
        );
        Ok(())
    }

    pub fn terminate(&mut self) {
        if self.terminal {
            return;
        }
        self.terminal = true;
        self.abandon_graph_cycle();
        let spark_quiesce = if let Some(spark) = &mut self.spark {
            spark.terminal_quiesce()
        } else {
            Ok(())
        };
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
        crate::shared::decode_graph::fatal_drain(drained, "Hy4 terminal owners");
        for r in &self.ranks {
            r.graphs.clear_drained();
        }
        for uploads in &mut self.metadata_uploads {
            for u in uploads {
                let _ = u.retire();
            }
        }
        let spark_release = spark_quiesce.and_then(|()| {
            if let Some(spark) = &mut self.spark {
                spark.terminal_drain_copies()?;
                spark.terminal_release()?;
            }
            Ok(())
        });
        crate::shared::decode_graph::fatal_drain(spark_release, "Hy4 Spark terminal release");
        // Destroy SparkLink QPs/MRs before any `ranks` (`WaveScratch`) arena can be freed.
        drop(self.spark.take());
    }

    pub fn require_live(&self) -> Result<()> {
        ensure!(!self.terminal, "Hy4Engine already terminated");
        if let Some(ex) = &self.peer_exchange {
            ex.require_live()?;
        }
        Ok(())
    }

    /// Tokens this launch serves: `max_pages` on each rank the context is split over (#483).
    pub fn served_context_tokens(&self) -> usize {
        crate::families::hy4_common::served_context_tokens(
            self.max_pages, if self.context_split { self.ranks.len() } else { 1 })
    }

    pub fn prefix(&self) -> Result<Hy4Prefix<'a>> {
        Hy4Prefix::new(
            self.ranks.iter().map(|r| r.cache.clone()).collect(),
            self.context_split,
        )
    }

    pub fn drain(&self) -> Result<()> {
        for r in &self.ranks {
            r.stream.drain()?;
            r.cache.drain()?;
        }
        Ok(())
    }

    pub fn reset_golden(&mut self) -> Result<()> {
        for r in &self.ranks {
            r.cache.zero_all()?;
        }
        self.golden_placement.len = 0;
        Ok(())
    }

    pub fn dump_state(&self, placement: &Hy4Placement) -> Result<Vec<super::cache::Hy4RankStateSnapshot>> {
        self.ranks
            .iter()
            .enumerate()
            .map(|(rank, r)| r.cache.dump_state(placement, self.context_split.then_some(rank)))
            .collect()
    }

    fn peer_exchange(&self) -> Result<&PeerExchange<'a>> {
        self.peer_exchange
            .as_ref()
            .context("Hy4 TP2 PeerExchange missing")
    }

    /// Record every retained target weight arena and request/cache/scratch/transport owner into `inventory`.
    pub fn inventory(
        &self,
        weights_inv: &mut Inventory<'_>,
        retained_inv: &mut Inventory<'_>,
    ) -> Result<()> {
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
        for bms in self.ranks.iter().filter_map(|r| r.bms.as_ref()) {
            bms.inventory(retained_inv)?;
        }
        for group in &self.metadata_uploads {
            for upload in group {
                retained_inv.pinned(upload.layout.id(), upload.backing.buffer)?;
            }
        }
        if let Some(ex) = &self.peer_exchange {
            for (rank, name, buf) in ex.allocation_buffers() {
                retained_inv.device(&format!("hy4.peer.{rank}.{name}"), buf)?;
            }
        }
        if let Some(ctx) = &self.context_exchange {
            for (rank, buf) in ctx.allocation_buffers().into_iter().enumerate() {
                retained_inv.device(&format!("hy4.context_exchange.{rank}"), buf)?;
            }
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
                experts.allocation_receipts(weights_inv, &format!("hy4.experts.{rank}"))?;
            }
        }
        Ok(())
    }

    fn dump_bf16(&self, name: &str, buf: CuteafdDeviceBuffer, elems: usize) -> Result<()> {
        let Some(dir) = &self.dump_dir else {
            return Ok(());
        };
        let r0 = &self.ranks[0];
        r0.stream.drain()?;
        let mut raw = vec![0u8; elems * 2];
        r0.stream.copy_d2h(&mut raw, slice_buf(buf, 0, elems * 2)?)?;
        let mut out = Vec::with_capacity(elems * 4);
        for chunk in raw.chunks_exact(2) {
            let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
            let f = f32::from_bits(u32::from(bits) << 16);
            out.extend_from_slice(&f.to_le_bytes());
        }
        std::fs::write(dir.join(format!("{name}.f32")), out)?;
        Ok(())
    }

    fn dump_f32(&self, name: &str, buf: CuteafdDeviceBuffer, elems: usize) -> Result<()> {
        let Some(dir) = &self.dump_dir else {
            return Ok(());
        };
        let r0 = &self.ranks[0];
        r0.stream.drain()?;
        let mut raw = vec![0u8; elems * 4];
        r0.stream.copy_d2h(&mut raw, slice_buf(buf, 0, elems * 4)?)?;
        std::fs::write(dir.join(format!("{name}.f32")), raw)?;
        Ok(())
    }

    fn peer_push_two_planes(
        &self,
        from: usize,
        slot: usize,
        p0: (*mut std::ffi::c_void, *const std::ffi::c_void, usize),
        p1: (*mut std::ffi::c_void, *const std::ffi::c_void, usize),
    ) -> Result<()> {
        let exchange = self.peer_exchange()?;
        let decode_cap = (self.decode_rows * HC * H * 2).max(self.decode_rows * (H + H) * 4);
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
                let dst_buf = CuteafdDeviceBuffer {
                    ptr: dst,
                    bytes,
                    device_id: peer_dev,
                    flags: 0,
                };
                let src_buf = CuteafdDeviceBuffer {
                    ptr: src.cast_mut(),
                    bytes,
                    device_id: r.device.id,
                    flags: 0,
                };
                r.device
                    .library
                    .copy_d2d_async(dst_buf, src_buf, bytes, r.stream.raw)?;
            }
            Ok(())
        })?;
        exchange.signal(from, slot)
    }

    fn exchange_attn_tp2(&self, rows: usize) -> Result<()> {
        if self.ranks.len() < 2 {
            return Ok(());
        }
        let ex = self.peer_exchange()?;
        let bytes = rows * H * 4;
        ex.push(0, PEER_SLOT_ATTN, self.ranks[0].shared.delta_f32.buffer.ptr, bytes)?;
        ex.push(1, PEER_SLOT_ATTN, self.ranks[1].shared.delta_f32.buffer.ptr, bytes)?;
        ex.wait(0, PEER_SLOT_ATTN)?;
        ex.wait(1, PEER_SLOT_ATTN)
    }

    fn exchange_ffn_tp2(
        &self,
        wave_slot: usize,
        rows: usize,
        is_dense: bool,
        reduce_routed_tp2: bool,
        rank0_only: bool,
    ) -> Result<()> {
        if self.ranks.len() < 2 {
            return Ok(());
        }
        let ex = self.peer_exchange()?;
        let h_f32_bytes = rows * H * 4;
        if is_dense {
            let p0 = self.ranks[0].shared.delta_f32.buffer.ptr;
            let p1 = self.ranks[1].shared.delta_f32.buffer.ptr;
            if !rank0_only {
                ex.push(0, PEER_SLOT_FFN, p0, h_f32_bytes)?;
            }
            ex.push(1, PEER_SLOT_FFN, p1, h_f32_bytes)?;
            ex.wait(0, PEER_SLOT_FFN)?;
            if !rank0_only {
                ex.wait(1, PEER_SLOT_FFN)?;
            }
            return Ok(());
        }
        let s0 = self.ranks[0].waves[wave_slot].shared_f32.buffer.ptr;
        let s1 = self.ranks[1].waves[wave_slot].shared_f32.buffer.ptr;
        if reduce_routed_tp2 {
            let r0_in = routed_f32_input(&self.ranks[0], rows, self.skip_routed_experts)?.ptr;
            let r1_in = routed_f32_input(&self.ranks[1], rows, self.skip_routed_experts)?.ptr;
            let off = self.ffn_routed_recv_offset;
            if !rank0_only {
                let dst1 = ex.recv(1, PEER_SLOT_FFN)?;
                self.peer_push_two_planes(
                    0,
                    PEER_SLOT_FFN,
                    (dst1, s0, h_f32_bytes),
                    (dst1.wrapping_byte_add(off), r0_in, h_f32_bytes),
                )?;
            }
            let dst0 = ex.recv(0, PEER_SLOT_FFN)?;
            self.peer_push_two_planes(
                1,
                PEER_SLOT_FFN,
                (dst0, s1, h_f32_bytes),
                (dst0.wrapping_byte_add(off), r1_in, h_f32_bytes),
            )?;
            ex.wait(0, PEER_SLOT_FFN)?;
            if !rank0_only {
                ex.wait(1, PEER_SLOT_FFN)?;
            }
        } else {
            // Spark experts reduced directly into rank 0's `routed_out` ([rows, H] BF16):
            // replicate to rank 1 via DIRECT (unless rank0_only on final layer) alongside shared FFN.
            if !rank0_only {
                ex.push_to(
                    0,
                    DIRECT,
                    self.ranks[0].shared.routed_out.buffer.ptr,
                    self.ranks[1].shared.routed_out.buffer.ptr,
                    rows * H * 2,
                )?;
                ex.wait(1, DIRECT)?;
                ex.push(0, PEER_SLOT_FFN, s0, h_f32_bytes)?;
            }
            ex.push(1, PEER_SLOT_FFN, s1, h_f32_bytes)?;
            ex.wait(0, PEER_SLOT_FFN)?;
            if !rank0_only {
                ex.wait(1, PEER_SLOT_FFN)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn begin_batch(
        &mut self,
        placements: &[Hy4Placement],
        initial_starts: &[usize],
        staged_frontiers: &mut [usize],
        call_ends: &[usize],
        sources: &[&[u32]],
        unit: &Unit,
        priority: ReadPriority,
        head_mode: HeadMode,
        single_wave: bool,
    ) -> Result<ActiveBatch> {
        let wave_slot = unit.slot;
        let rows = unit.rows.len();
        ensure!(
            rows > 0 && rows <= self.max_rows,
            "Hy4 unit rows {rows} outside 1..={}",
            self.max_rows
        );
        ensure!(
            wave_slot < self.prefill_waves,
            "Hy4 wave slot {wave_slot} outside 0..{}",
            self.prefill_waves
        );

        for uploads in &mut self.metadata_uploads {
            uploads[wave_slot].retire()?;
        }

        let usage_phase = match priority {
            ReadPriority::Decode | ReadPriority::DecodeFirst => UsagePhase::Decode,
            ReadPriority::Prefill | ReadPriority::PrefillFirst => UsagePhase::Prefill,
        };
        let context_gathered = self.context_split && usage_phase == UsagePhase::Prefill;
        let context_decode = self.context_split && !context_gathered;
        let kv_rec_bytes = self.ranks[0].cache.kv_format.record_bytes();
        let kv_page_bytes = self.ranks[0].cache.layout.kv_page_bytes;
        let gather_half = self.max_seq_pages.div_ceil(2);
        let commit_limit = context_commit_limit(self.max_rows);

        let mut flat_tokens = Vec::with_capacity(rows);
        let mut pos_i64 = Vec::with_capacity(rows * 24);
        let mut pos_i32 = Vec::with_capacity(rows * 4);
        let mut dsa_slots_i64 = if context_decode { Vec::new() } else { Vec::with_capacity(rows * 8) };
        let mut dsa_slots_ctx: [Vec<u8>; 2] = if context_decode {
            [Vec::with_capacity(rows * 8), Vec::with_capacity(rows * 8)]
        } else {
            [Vec::new(), Vec::new()]
        };
        let mut idx_cache_lens = if context_decode { Vec::new() } else { Vec::with_capacity(rows * 4) };
        let mut idx_cache_lens_ctx: [Vec<u8>; 2] = if context_decode {
            [Vec::with_capacity(rows * 4), Vec::with_capacity(rows * 4)]
        } else {
            [Vec::new(), Vec::new()]
        };
        let mut idx_cand_lens_host = if context_decode { Vec::new() } else { Vec::with_capacity(rows * 4) };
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

        let mut max_seq_end = 0usize;
        let mut members = Vec::with_capacity(unit.segments.len());
        let mut media_rows: Vec<(usize, usize, usize)> = Vec::new();
        let mut row_cursor = 0usize;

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
            let pos_start = staged_frontiers[seg.sequence];
            ensure!(
                pos_start == seg.tokens.start,
                "Hy4 segment start {} != staged frontier {pos_start}",
                seg.tokens.start
            );
            let n = tok_slice.len();
            let pos_end = pos_start + n;
            staged_frontiers[seg.sequence] = pos_end;
            ensure!(
                pos_end <= self.max_context && pos_end.div_ceil(PAGE_ROWS) <= p.units.len(),
                "Hy4 sequence extent {pos_end} exceeds context {} or reserved pages {}",
                self.max_context,
                p.units.len()
            );
            ensure!(p.slot < self.max_sequences, "Hy4 sequence slot {} out of range", p.slot);
            max_seq_end = max_seq_end.max(pos_end);
            flat_tokens.extend_from_slice(tok_slice);
            if p.media.as_ref().is_some_and(|m| m.needed(pos_start, pos_end).next().is_some()) {
                media_rows.push((seg.sequence, pos_start, row_cursor));
            }

            for offset in 0..n {
                let pos = pos_start + offset;
                let logical_page = pos / PAGE_ROWS;
                let local_row = pos % PAGE_ROWS;
                let raw_page = p.units[logical_page] as usize;
                let rope = p.rope_at(pos)?;
                for axis in rope {
                    pos_i64.extend_from_slice(&axis.to_le_bytes());
                }
                pos_i32.extend_from_slice(&(pos as i32).to_le_bytes());
                if context_decode {
                    let owner = context::page_owner(logical_page);
                    ensure!(
                        raw_page & 1 == owner,
                        "Hy4 ContextSplit logical page {logical_page} has wrong parity id {raw_page}"
                    );
                    let local_slot = ((raw_page >> 1) * PAGE_ROWS + local_row) as i64;
                    for rank in 0..2 {
                        let slot_val = if rank == owner { local_slot } else { -1i64 };
                        dsa_slots_ctx[rank].extend_from_slice(&slot_val.to_le_bytes());
                        let vis = context::shard_rows(pos + 1, PAGE_ROWS, rank) as i32;
                        idx_cache_lens_ctx[rank].extend_from_slice(&vis.to_le_bytes());
                    }
                } else if context_gathered {
                    let owner = context::page_owner(logical_page);
                    ensure!(
                        raw_page & 1 == owner,
                        "Hy4 ContextSplit logical page {logical_page} has wrong parity id {raw_page}"
                    );
                    // Logical staging coordinates: producers write directly into contiguous staging.
                    dsa_slots_i64.extend_from_slice(&(pos as i64).to_le_bytes());
                    let vis = (pos + 1) as i32;
                    idx_cache_lens.extend_from_slice(&vis.to_le_bytes());
                    idx_cand_lens_host.extend_from_slice(&vis.min(CANDIDATE_TOPK as i32).to_le_bytes());
                } else {
                    let dsa_slot = raw_page * PAGE_ROWS + local_row;
                    dsa_slots_i64.extend_from_slice(&(dsa_slot as i64).to_le_bytes());
                    let vis = (pos + 1) as i32;
                    idx_cache_lens.extend_from_slice(&vis.to_le_bytes());
                    idx_cand_lens_host.extend_from_slice(&vis.min(CANDIDATE_TOPK as i32).to_le_bytes());
                }
            }

            let gathered = if context_gathered {
                let history_pages = pos_start.div_ceil(PAGE_ROWS);
                ensure!(
                    pos_end.div_ceil(PAGE_ROWS) <= self.max_seq_pages,
                    "Hy4 gathered prefill extent {pos_end} exceeds staging pages {}",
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
                        first: pos_start,
                        rows: n,
                        rows_per_unit: PAGE_ROWS,
                        row_bytes: 128,
                        base: 0,
                        unit_bytes: INDEX_PAGE_BYTES,
                    },
                    CommitPlane {
                        first: pos_start,
                        rows: n,
                        rows_per_unit: PAGE_ROWS,
                        row_bytes: 4,
                        base: PAGE_ROWS * 128,
                        unit_bytes: INDEX_PAGE_BYTES,
                    },
                ];
                let mut commit_counts = [[0usize; CONTEXT_COMMIT_PLANES]; 2];
                for rank in 0..2 {
                    let blocks = commit_blocks(rank, &p.units, &planes, commit_limit)?;
                    commit_counts[rank] = [blocks.counts[0], blocks.counts[1], blocks.counts[2]];
                    for word in &blocks.table {
                        ctx_commit_bytes[rank].extend_from_slice(&word.to_le_bytes());
                    }
                }
                Some(GatheredMemberPlan {
                    shards,
                    commit_counts,
                })
            } else {
                None
            };

            members.push(ActiveMember {
                sequence: seg.sequence,
                slot: p.slot,
                pos_start,
                row_start: row_cursor,
                row_len: n,
                gathered,
                bms: None,
            });
            row_cursor += n;
        }

        let seals = self.bms_batch(placements, call_ends, wave_slot, usage_phase, &mut members)?;
        let graphed = priority == ReadPriority::Decode
            && wave_slot == 0
            && rows <= self.decode_rows
            && single_wave
            && self.graphs_active()
            && !self.skip_routed_experts
            && self.dump_dir.is_none()
            // A launch that seals pages runs eagerly: its seals are never captured.
            && seals.is_none();
        // Zero-waste buckets (#648): a graphed step within the decode width keys its target
        // sections at the rung and uploads the live count with its metadata.
        let step_header = if graphed { live::header(self.live_width, rows, self.verifying)? } else { None };
        let bucketed = step_header.is_some();
        let graph_rows = if bucketed { live::graph_rows(self.live_width, rows) } else { rows };

        let needed_pages = max_seq_end.div_ceil(PAGE_ROWS).max(1);
        let pt_stride = if graphed && !self.context_split {
            decode_page_stride(needed_pages, self.max_pages, self.max_seq_pages)
        } else {
            needed_pages
        };
        let ctx_pt_stride = if self.context_split {
            pt_stride.div_ceil(2).max(1)
        } else {
            pt_stride
        };
        let mut dsa_pt_bytes = if self.context_split {
            Vec::new()
        } else {
            Vec::with_capacity(rows * pt_stride * 4)
        };
        let mut seq_pt_bytes = if self.context_split {
            Vec::new()
        } else {
            Vec::with_capacity(members.len() * pt_stride * 4)
        };
        let mut dsa_pt_ctx: [Vec<u8>; 2] = if context_decode {
            [
                Vec::with_capacity(rows * ctx_pt_stride * 4),
                Vec::with_capacity(rows * ctx_pt_stride * 4),
            ]
        } else if context_gathered {
            // One compact parity table row per member (read by `dsa_candidate_merge` for DFly2 recall).
            [
                Vec::with_capacity(members.len() * ctx_pt_stride * 4),
                Vec::with_capacity(members.len() * ctx_pt_stride * 4),
            ]
        } else {
            [Vec::new(), Vec::new()]
        };

        for m in &members {
            let p = &placements[m.sequence];
            let seq_pages = (m.pos_start + m.row_len).div_ceil(PAGE_ROWS);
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
                seq_pt_bytes.extend_from_slice(&row_pt);
                for _ in 0..m.row_len {
                    dsa_pt_bytes.extend_from_slice(&row_pt);
                }
            }
        }
        if bucketed {
            // Rows `rows..graph_rows` of every table a bucketed section reads are masked: no KV or
            // index write, zero candidates; live kernels never compute them.
            live::pad_positions(rows, graph_rows, &mut pos_i64, &mut pos_i32)?;
            if context_decode {
                for rank in 0..2 {
                    live::pad_dsa_tables(
                        rows,
                        graph_rows,
                        ctx_pt_stride,
                        &mut dsa_slots_ctx[rank],
                        &mut idx_cache_lens_ctx[rank],
                        &mut dsa_pt_ctx[rank],
                    )?;
                }
            } else {
                live::pad_dsa_tables(rows, graph_rows, pt_stride, &mut dsa_slots_i64, &mut idx_cache_lens, &mut dsa_pt_bytes)?;
                pad_masked_lengths(rows, graph_rows, &mut idx_cand_lens_host)?;
            }
        }
        let header_bytes: &[u8] = step_header.as_ref().map_or(&[], |header| header.as_bytes());
        let cu_singleton: Vec<u8> = (0..=graph_rows).flat_map(|i| (i as i32).to_le_bytes()).collect();

        if context_gathered {
            for rank in 0..2 {
                self.metadata_uploads[rank][wave_slot].upload(
                    &self.ranks[rank..rank + 1],
                    wave_slot,
                    [
                        &pos_i64,
                        &pos_i32,
                        &dsa_slots_i64,
                        &dsa_pt_ctx[rank],
                        &cu_singleton,
                        &idx_cache_lens,
                        &[],
                        &[],
                        &ctx_gather_bytes,
                        &ctx_commit_bytes[rank],
                    ],
                )?;
            }
            for r in &self.ranks {
                let dst = r.waves[wave_slot].idx_cand_lens.buffer;
                r.device.run(|| unsafe {
                    r.device
                        .library
                        .copy_h2d_ordered(dst, &idx_cand_lens_host, r.stream.raw)
                })?;
            }
        } else if context_decode {
            for rank in 0..2 {
                self.metadata_uploads[rank][wave_slot].upload(
                    &self.ranks[rank..rank + 1],
                    wave_slot,
                    [
                        &pos_i64,
                        &pos_i32,
                        &dsa_slots_ctx[rank],
                        &dsa_pt_ctx[rank],
                        &cu_singleton,
                        &idx_cache_lens_ctx[rank],
                        &[],
                        header_bytes,
                        &[],
                        &[],
                    ],
                )?;
            }
        } else {
            self.metadata_uploads[0][wave_slot].upload(
                &self.ranks,
                wave_slot,
                [
                    &pos_i64,
                    &pos_i32,
                    &dsa_slots_i64,
                    &dsa_pt_bytes,
                    &cu_singleton,
                    &idx_cache_lens,
                    &seq_pt_bytes,
                    header_bytes,
                    &[],
                    &[],
                ],
            )?;
            // Non-ContextSplit `idx_cand_lens` is `min(pos + 1, 2048)` for every layer.
            for r in &self.ranks {
                let dst = r.waves[wave_slot].idx_cand_lens.buffer;
                r.device.run(|| unsafe {
                    r.device
                        .library
                        .copy_h2d_ordered(dst, &idx_cand_lens_host, r.stream.raw)
                })?;
            }
        }

        // Embed tokens on rank 0 into waves[wave_slot].r_a [rows, 4, H] BF16,
        // splice any cached ViT image features across all 4 iHC streams, and replicate to rank 1 if TP2.
        {
            let r0 = &self.ranks[0];
            let emb = r0
                .weights
                .embedding
                .as_ref()
                .context("Hy4 rank 0 missing TokenEmbedding")?;
            let mut chunk = cuteafd_engine::media::MediaChunk::default();
            for &(sequence, start, row) in &media_rows {
                let p = &placements[sequence];
                let media = p.media.as_ref().context("Hy4 media rows without request media")?;
                let n = members
                    .iter()
                    .find(|m| m.row_start == row)
                    .context("Hy4 media member")?
                    .row_len;
                let mut part = cuteafd_engine::media::MediaChunk::default();
                media.write_chunk(start, start + n, &mut part)?;
                chunk
                    .indices
                    .extend(part.indices.iter().map(|&index| index + row as u32));
                chunk.features.extend(part.features);
            }
            let wave = &r0.waves[wave_slot];
            r0.device.run(|| {
                emb.embed(&flat_tokens, r0.shared.ids.buffer, HC, wave.r_a.buffer, r0.stream.raw)?;
                if !chunk.indices.is_empty() {
                    r0.device.library.embedding_injection()?.inject_host(
                        &chunk.features,
                        &chunk.indices,
                        wave.r_b.buffer,
                        wave.y.buffer,
                        wave.r_a.buffer,
                        rows,
                        H,
                        HC,
                        r0.stream.raw,
                    )?;
                }
                Ok(())
            })?;
        }
        if self.ranks.len() == 2 {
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

        let dump_rows = if self.dump_dir.is_some()
            && members.len() == 1
            && (members[0].pos_start == 0 || priority == ReadPriority::Decode)
        {
            rows.min(16)
        } else {
            0
        };
        if dump_rows > 0 {
            let dir = self.dump_dir.as_ref().unwrap();
            std::fs::create_dir_all(dir)?;
            let tok_bytes: Vec<u8> = flat_tokens[..dump_rows]
                .iter()
                .flat_map(|t| t.to_le_bytes())
                .collect();
            std::fs::write(dir.join("tokens.u32"), tok_bytes)?;
            self.dump_bf16(
                "embed",
                self.ranks[0].waves[wave_slot].r_a.buffer,
                dump_rows * HC * H,
            )?;
        }

        let final_layer = unit.layers.end.saturating_sub(1);
        let rank0_only_tail = self.ranks.len() == 2
            && unit.layers.end == self.cfg.layers
            && head_mode != HeadMode::None
            && dump_rows == 0;
        let can_defer_ffn = single_wave && dump_rows == 0;

        Ok(ActiveBatch {
            wave_slot,
            rows,
            pt_stride,
            ctx_pt_stride,
            ctx_slot_counter: 0,
            context_gathered,
            graphed,
            bucketed,
            graph_rows,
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
            seals,
            prewarm: false,
        })
    }

    /// A BMS launch's per-batch work before its writers run (RFC #402 C4): upload the staging
    /// slot of each row to every rank (decode and verify rows and the prefill rows
    /// `prefill_stages` keeps stage in the request slot; the pages a prefill unit seals from its
    /// own latent rows are not staged) and, for prefill, the pages each layer seals around
    /// attention. A gathered ContextSplit prefill plans each member's staging seals and seam page
    /// instead and pulls each seam page's staged rows to its peer ([`GatheredBms`], #483).
    fn bms_batch(&self, placements: &[Hy4Placement], call_ends: &[usize], wave_slot: usize, phase: UsagePhase,
        members: &mut [ActiveMember]) -> Result<Option<PrefillSealer>> {
        let Some(ranks) = &self.bms else { return Ok(None) };
        let prefill = phase == UsagePhase::Prefill;
        let end = |m: &ActiveMember| -> Result<usize> {
            call_ends.get(m.sequence).copied().with_context(|| format!("Hy4 call end {} out of range", m.sequence))
        };
        let slots = crate::shared::bms_kernels::mla_staging_slots(members.iter().map(|m| Ok((m.slot,
            m.pos_start..m.pos_start + m.row_len, if prefill { Some(end(m)?) } else { None }))).collect::<Result<Vec<_>>>()?)?;
        for r in &self.ranks {
            let rank = r.bms.as_ref().context("Hy4 BMS launch rank without its BMS state")?;
            r.device.run(|| rank.upload_slots(wave_slot, &slots))?;
        }
        if !prefill { return Ok(None); }
        if self.context_split {
            for m in members.iter_mut() {
                let units = &placements.get(m.sequence).context("Hy4 BMS member placement out of range")?.units;
                m.bms = Some(GatheredBms::plan(m.slot, units, m.pos_start..m.pos_start + m.row_len, end(m)?, m.row_start)?);
            }
            ranks.pull_seams(members.iter().filter_map(|m| m.bms.as_ref()?.seam.as_ref()))?;
            return Ok(None);
        }
        let seals = bms::prefill_sealer(members.iter().map(|m| Ok(SealMember { slot: m.slot as i32,
            units: &placements[m.sequence].units, tokens: m.pos_start..m.pos_start + m.row_len, end: end(m)?,
            launch_row: m.row_start })).collect::<Result<Vec<_>>>()?, PAGE_ROWS)?;
        Ok((!seals.is_empty()).then_some(seals))
    }

    /// Run `hy4*_index_topk_{decode,prefill}` on rank `r` for a full IndexCache layer (TP1 or TP2-Heads)
    /// over `rows` rows: the batch's rows between sections, the bucket rung inside a bucketed
    /// `DsaSpark` capture (whose live twin reads the padded page table).
    fn run_full_indexer_topk(r: &RankRuntime<'_>, full_idx: usize, batch: &ActiveBatch, rows: usize) -> Result<()> {
        let w = &r.waves[batch.wave_slot];
        let idx_cache = r.cache.dsa_index_layer(full_idx)?;
        if batch.decode_attention && rows <= r.programs.index_topk_decode.spec().capacity_rows as usize {
            r.device.run(|| unsafe {
                r.live.launch(
                    &r.programs.index_topk_decode,
                    &[
                        r.shared.idx_q_fp8.buffer.ptr,
                        r.shared.idx_w_out.buffer.ptr,
                        idx_cache.ptr,
                        w.dsa_page_table.buffer.ptr,
                        w.idx_cache_lens.buffer.ptr,
                        w.idx_cand_slots.buffer.ptr,
                        r.shared.idx_topk_scratch.buffer.ptr,
                    ],
                    &[
                        Scalar::I32(rows as i32),
                        Scalar::I32(batch.pt_stride as i32),
                        Scalar::I32(batch.pt_stride as i32),
                    ],
                    r.stream.raw,
                )
            })
        } else {
            r.device.run(|| unsafe {
                for (seq_idx, m) in batch.members.iter().enumerate() {
                    let q_ptr = r
                        .shared
                        .idx_q_fp8
                        .buffer
                        .ptr
                        .cast::<u8>()
                        .wrapping_add(m.row_start * IDX_HEADS * IDX_DIM)
                        .cast();
                    let w_ptr = r
                        .shared
                        .idx_w_out
                        .buffer
                        .ptr
                        .cast::<u8>()
                        .wrapping_add(m.row_start * IDX_HEADS * 4)
                        .cast();
                    let pt_ptr = w
                        .idx_seq_page_tables
                        .buffer
                        .ptr
                        .cast::<u8>()
                        .wrapping_add(seq_idx * batch.pt_stride * 4)
                        .cast();
                    let len_ptr = w
                        .idx_cache_lens
                        .buffer
                        .ptr
                        .cast::<u8>()
                        .wrapping_add(m.row_start * 4)
                        .cast();
                    let out_ptr = w
                        .idx_cand_slots
                        .buffer
                        .ptr
                        .cast::<u8>()
                        .wrapping_add(m.row_start * CANDIDATE_TOPK * 4)
                        .cast();
                    let seq_width = (m.pos_start + m.row_len).div_ceil(PAGE_ROWS).max(1);
                    r.programs.index_topk_prefill.launch(
                        &[
                            q_ptr,
                            w_ptr,
                            idx_cache.ptr,
                            pt_ptr,
                            len_ptr,
                            out_ptr,
                            r.shared.idx_topk_scratch.buffer.ptr,
                        ],
                        &[
                            Scalar::I32(m.row_len as i32),
                            Scalar::I32(seq_width as i32),
                            Scalar::I32(seq_width as i32),
                        ],
                        r.stream.raw,
                    )?;
                }
                Ok(())
            })
        }
    }

    /// 2-GPU gathered ContextSplit prefill body using the shared `gathered_prefill_with` protocol:
    /// gathers history pages into rank-local staging, runs producers and local 32H MLA attention
    /// over logical staging (with zero `ContextExchange`), commits rank-owned pages back to the
    /// persistent parity pool, and computes `o_proj` partials.
    fn run_dsa_gathered_prefill(
        &self,
        layer: usize,
        full_idx: Option<usize>,
        p: &str,
        batch: &ActiveBatch,
    ) -> Result<()> {
        let wave_slot = batch.wave_slot;
        let rows = batch.rows;
        let local_heads = self.cfg.heads / 2;
        let gather_half = self.max_seq_pages.div_ceil(2);
        let commit_limit = context_commit_limit(self.max_rows);
        let capture_draft = full_idx.is_some()
            && self.draft.as_ref().is_some_and(|d| d.captures_layer(layer));
        let ctx_ex = self
            .context_exchange
            .as_ref()
            .context("Hy4 ContextSplit missing ContextExchange")?;
        let kv_pools = [
            self.ranks[0].cache.dsa_kv_layer(layer)?,
            self.ranks[1].cache.dsa_kv_layer(layer)?,
        ];
        let idx_pools = match full_idx {
            Some(fidx) => Some([
                self.ranks[0].cache.dsa_index_layer(fidx)?,
                self.ranks[1].cache.dsa_index_layer(fidx)?,
            ]),
            None => None,
        };
        let num_members = batch.members.len();
        let kv_rec_bytes = self.ranks[0].cache.kv_format.record_bytes();
        let kv_page_bytes = self.ranks[0].cache.layout.kv_page_bytes;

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
            idx_pools: Option<[CuteafdDeviceBuffer; 2]>,
            p: &'e str,
            layer: usize,
            full_idx: Option<usize>,
            rank: usize,
            local_heads: usize,
            rows: usize,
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
                let scalars = [
                    Scalar::I32((shard * PAGE_ROWS) as i32),
                    Scalar::I32(2),
                    Scalar::I32(owner as i32),
                ];
                self.r.device.run(|| unsafe {
                    self.ctx_progs.paged_staging_gather_kv.launch(
                        &[self.kv_pools[owner].ptr, table.ptr, self.staging.kv.buffer.ptr],
                        &scalars,
                        self.r.stream.raw,
                    )?;
                    if let Some(pools) = self.idx_pools {
                        self.ctx_progs.paged_staging_gather_index.launch(
                            &[pools[owner].ptr, table.ptr, self.staging.index.buffer.ptr],
                            &scalars,
                            self.r.stream.raw,
                        )?;
                    }
                    Ok(())
                })
            }

            fn produce(&mut self) -> Result<()> {
                let r = self.r;
                let m = self.m;
                let n = m.row_len;
                let s_n = [Scalar::I32(n as i32)];
                let inv_freq = r.weights.inv_freq.buffer.ptr;
                let (w_uk, _) = r.weights.kv_b_absorbed(self.layer, self.local_heads)?;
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
                let q_norm = r.weights.buf(&format!("{}.self_attn.q_a_layernorm.weight", self.p))?.ptr;
                let kv_norm = r.weights.buf(&format!("{}.self_attn.kv_a_layernorm.weight", self.p))?.ptr;
                r.device.run(|| unsafe {
                    match (&r.bms, &m.bms) {
                        // BMS (#483): the pre-pass leaves the member's latent and RoPE rows at its
                        // launch rows; the writer stores its records in the logical staging and
                        // stages the rows of its open pages.
                        (Some(bms), Some(_)) => {
                            let [latent, rope] = bms.latent_rope_at(m.row_start)?;
                            r.programs.mla_rank_norm_pack.launch(&[q_a.ptr, kv_a.ptr, q_norm, kv_norm, pos64.ptr,
                                inv_freq, q_resid.ptr, latent, rope], &s_n, r.stream.raw)?;
                            bms.open_write_rows(self.layer, self.wave_slot, self.staging.kv.buffer, slots.ptr,
                                m.row_start..m.row_start + n)?;
                        }
                        (None, None) => r.programs.mla_rank_norm_pack.launch(
                            &[q_a.ptr, kv_a.ptr, q_norm, kv_norm, slots.ptr, pos64.ptr, inv_freq, q_resid.ptr,
                                self.staging.kv.buffer.ptr],
                            &s_n,
                            r.stream.raw,
                        )?,
                        _ => anyhow::bail!("Hy4 gathered BMS member without its plan"),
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
                    if self.full_idx.is_some() {
                        let ip = format!("{}.self_attn.indexer", self.p);
                        let idx_q_raw = slice_buf(
                            r.shared.idx_q_raw.buffer,
                            m.row_start * IDX_HEADS * IDX_DIM * 2,
                            n * IDX_HEADS * IDX_DIM * 2,
                        )?;
                        let idx_k_raw = slice_buf(
                            r.shared.idx_k_raw.buffer,
                            m.row_start * IDX_DIM * 2,
                            n * IDX_DIM * 2,
                        )?;
                        let idx_w_raw = slice_buf(
                            r.shared.idx_w_raw.buffer,
                            m.row_start * IDX_HEADS * 2,
                            n * IDX_HEADS * 2,
                        )?;
                        let idx_q_fp8 = slice_buf(
                            r.shared.idx_q_fp8.buffer,
                            m.row_start * IDX_HEADS * IDX_DIM,
                            n * IDX_HEADS * IDX_DIM,
                        )?;
                        let idx_w_out = slice_buf(
                            r.shared.idx_w_out.buffer,
                            m.row_start * IDX_HEADS * 4,
                            n * IDX_HEADS * 4,
                        )?;
                        r.programs.proj_indexer_wq_b.launch(
                            &[
                                q_resid.ptr,
                                r.weights.weight(&format!("{ip}.wq_b"))?.ptr,
                                idx_q_raw.ptr,
                            ],
                            &s_n,
                            r.stream.raw,
                        )?;
                        r.programs.index_post.launch(
                            &[
                                idx_q_raw.ptr,
                                idx_k_raw.ptr,
                                idx_w_raw.ptr,
                                pos64.ptr,
                                slots.ptr,
                                inv_freq,
                                r.weights.buf(&format!("{ip}.k_norm.weight"))?.ptr,
                                r.weights.buf(&format!("{ip}.k_norm.bias"))?.ptr,
                                idx_q_fp8.ptr,
                                idx_w_out.ptr,
                                self.staging.index.buffer.ptr,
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
                    (Some(bms), Some(plan)) => Some((bms.staging_sealer()?, &plan.staging)),
                    _ => None,
                };
                if let Some((sealer, seals)) = seals { seals.before_attention(sealer, self.layer)?; }
                self.attend()?;
                if let Some((sealer, seals)) = seals { seals.after_attention(sealer, self.layer)?; }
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
                    gathered.commit(self.layer, self.staging.kv.buffer, self.kv_pools[self.rank], record_bytes, page_bytes)?;
                }
                Ok(())
            }

            fn output(&mut self) -> Result<()> {
                if !self.is_last_member {
                    return Ok(());
                }
                self.r.device.run(|| {
                    self.r.attn_out(self.p, self.layer, 2, self.local_heads, self.rows, StepPhase::Prefill)
                })
            }
        }
        impl Bindings<'_, '_> {
            fn attend(&mut self) -> Result<()> {
                let r = self.r;
                let m = self.m;

                let n = m.row_len;
                let seq_width = (m.pos_start + n).div_ceil(PAGE_ROWS).max(1);
                let slots_out = slice_buf(
                    self.w.idx_cand_slots.buffer,
                    m.row_start * CANDIDATE_TOPK * 4,
                    n * CANDIDATE_TOPK * 4,
                )?;
                let lens_in = slice_buf(self.w.idx_cand_lens.buffer, m.row_start * 4, n * 4)?;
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
                    if self.full_idx.is_some() {
                        let q_ptr = r
                            .shared
                            .idx_q_fp8
                            .buffer
                            .ptr
                            .cast::<u8>()
                            .wrapping_add(m.row_start * IDX_HEADS * IDX_DIM)
                            .cast();
                        let w_ptr = r
                            .shared
                            .idx_w_out
                            .buffer
                            .ptr
                            .cast::<u8>()
                            .wrapping_add(m.row_start * IDX_HEADS * 4)
                            .cast();
                        let cache_lens_ptr = self
                            .w
                            .idx_cache_lens
                            .buffer
                            .ptr
                            .cast::<u8>()
                            .wrapping_add(m.row_start * 4)
                            .cast();
                        r.programs.index_topk_prefill.launch(
                            &[
                                q_ptr,
                                w_ptr,
                                self.staging.index.buffer.ptr,
                                self.staging.identity_pt.buffer.ptr,
                                cache_lens_ptr,
                                slots_out.ptr,
                                r.shared.idx_topk_scratch.buffer.ptr,
                            ],
                            &[
                                Scalar::I32(n as i32),
                                Scalar::I32(seq_width as i32),
                                Scalar::I32(seq_width as i32),
                            ],
                            r.stream.raw,
                        )?;
                        if self.capture_draft {
                            // Produce exact parity-split physical DFly2 recall slots for the member's
                            // last row using `scored_index_topk_prefill` + `dsa_candidate_merge`
                            // with an empty second half (-inf, -1) — zero ContextExchange, zero sync.
                            let last = m.row_start + n - 1;
                            let q_last = r
                                .shared
                                .idx_q_fp8
                                .buffer
                                .ptr
                                .cast::<u8>()
                                .wrapping_add(last * IDX_HEADS * IDX_DIM)
                                .cast();
                            let w_last = r
                                .shared
                                .idx_w_out
                                .buffer
                                .ptr
                                .cast::<u8>()
                                .wrapping_add(last * IDX_HEADS * 4)
                                .cast();
                            let len_last = self
                                .w
                                .idx_cache_lens
                                .buffer
                                .ptr
                                .cast::<u8>()
                                .wrapping_add(last * 4)
                                .cast();
                            let half_bytes = CANDIDATE_TOPK * 4;
                            self.ctx_progs.scored_index_topk_prefill.launch(
                                &[
                                    q_last,
                                    w_last,
                                    self.staging.index.buffer.ptr,
                                    self.staging.identity_pt.buffer.ptr,
                                    len_last,
                                    self.ex_buf.indices,
                                    self.ex_buf.scores,
                                    r.shared.idx_topk_scratch.buffer.ptr,
                                ],
                                &[
                                    Scalar::I32(1),
                                    Scalar::I32(seq_width as i32),
                                    Scalar::I32(seq_width as i32),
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
                            let pt_ptr = self
                                .w
                                .dsa_page_table
                                .buffer
                                .ptr
                                .cast::<u8>()
                                .wrapping_add(self.member_idx * self.ctx_pt_stride * 4)
                                .cast();
                            let dst_slots = self
                                .ctx
                                .draft_slots
                                .buffer
                                .ptr
                                .cast::<u8>()
                                .wrapping_add(self.member_idx * half_bytes)
                                .cast();
                            let dst_lens = self
                                .ctx
                                .draft_lens
                                .buffer
                                .ptr
                                .cast::<u8>()
                                .wrapping_add(self.member_idx * 4)
                                .cast();
                            self.ctx_progs.dsa_candidate_merge.launch(
                                &[
                                    self.ex_buf.scores,
                                    self.ex_buf.indices,
                                    self.ctx.merged_scores.buffer.ptr,
                                    self.ctx.merged_indices.buffer.ptr,
                                    pt_ptr,
                                    dst_slots,
                                    dst_lens,
                                ],
                                &[
                                    Scalar::I32(1),
                                    Scalar::I32(self.ctx_pt_stride as i32),
                                    Scalar::I32(self.rank as i32),
                                ],
                                r.stream.raw,
                            )?;
                        }
                    }
                    r.programs.mla_dsa_decode.launch(
                        &[
                            query.ptr,
                            self.staging.kv.buffer.ptr,
                            slots_out.ptr,
                            lens_in.ptr,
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
                    )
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
                    if let Some(pools) = self.idx_pools {
                        for plane in [1usize, 2usize] {
                            if counts[plane] > 0 {
                                self.r.device.library.cuda_kv_cache_write_blocks_async(
                                    self.staging.index.buffer.ptr,
                                    pools[self.rank].ptr,
                                    list(plane, 0)?,
                                    list(plane, 1)?,
                                    list(plane, 2)?,
                                    counts[plane],
                                    self.r.stream.raw,
                                )?;
                            }
                        }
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
                .context("Hy4 ContextSplit programs missing")?;
            let ctx = r
                .shared
                .ctx
                .as_ref()
                .context("Hy4 ContextSplit scratch missing")?;
            let staging = r
                .context_staging
                .as_ref()
                .context("Hy4 ContextSplit staging missing")?;
            let w = &r.waves[wave_slot];
            let gather_buf = w
                .ctx_gather_tables
                .as_ref()
                .context("Hy4 wave missing ctx_gather_tables")?
                .buffer;
            let commit_buf = w
                .ctx_commit_tables
                .as_ref()
                .context("Hy4 wave missing ctx_commit_tables")?
                .buffer;
            let ex_buf = ctx_ex.buffers(rank, 0)?;

            for (member_idx, m) in batch.members.iter().enumerate() {
                let plan = m
                    .gathered
                    .context("Hy4 gathered prefill member missing plan")?;
                ensure!(
                    (m.pos_start + m.row_len).div_ceil(PAGE_ROWS) <= staging.pages,
                    "Hy4 gathered prefill extent {} exceeds staging pages {}",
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
                    full_idx,
                    rank,
                    local_heads,
                    rows,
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
                    bindings.r.bms.as_ref().context("Hy4 BMS rank without its BMS state")?.finish_gather()?;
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

    /// Capture DFly2 dual parity recall after `exchange_attn_tp2` has synchronized both GPUs'
    /// `ctx.draft_slots` and `ctx.draft_lens` from gathered ContextSplit prefill.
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
                .context("Hy4 ContextSplit scratch missing")?;
            let peer_ctx = self.ranks[peer]
                .shared
                .ctx
                .as_ref()
                .context("Hy4 peer ContextSplit scratch missing")?;
            r.device.run(|| {
                for (member_idx, m) in batch.members.iter().enumerate() {
                    let own_slots = slice_buf(own_ctx.draft_slots.buffer, member_idx * row_bytes, row_bytes)?;
                    let own_len = slice_buf(own_ctx.draft_lens.buffer, member_idx * 4, 4)?;
                    let peer_slots = slice_buf(peer_ctx.draft_slots.buffer, member_idx * row_bytes, row_bytes)?;
                    let peer_len = slice_buf(peer_ctx.draft_lens.buffer, member_idx * 4, 4)?;
                    draft.capture_recall(rank, false, m.slot, layer, own_slots, Some(own_len), &r.stream)?;
                    draft.capture_recall_peer(rank, false, m.slot, layer, peer_slots, peer_len, &r.stream)?;
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    /// 2-GPU ContextSplit DSA body after `attn_pre` wrote parity-owned KV (and `index_post` on full layers).
    ///
    /// - Full IndexCache layers (`full_idx.is_some()`): run `scored_index_topk_decode` + candidate
    ///   exchange + `dsa_candidate_merge` into `WaveScratch.{idx_cand_slots, idx_cand_lens}`.
    /// - Shared IndexCache layers (`full_idx.is_none()`): skip scoring and candidate exchange
    ///   completely, reusing `WaveScratch.{idx_cand_slots, idx_cand_lens}` from the preceding full layer.
    fn run_dsa_context_split_body(
        &self,
        layer: usize,
        full_idx: Option<usize>,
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
        let kv_caches = [
            self.ranks[0].cache.dsa_kv_layer(layer)?,
            self.ranks[1].cache.dsa_kv_layer(layer)?,
        ];
        let idx_caches = match full_idx {
            Some(fidx) => Some([
                self.ranks[0].cache.dsa_index_layer(fidx)?,
                self.ranks[1].cache.dsa_index_layer(fidx)?,
            ]),
            None => None,
        };
        let query_half_bytes = 32 * KV_A_DIM * 2;
        let ctx_chunk = self.decode_rows;

        for chunk_start in (0..rows).step_by(ctx_chunk) {
            let c_rows = (rows - chunk_start).min(ctx_chunk);
            let slot = if batch.graphed {
                context::slot(layer, 0)
            } else {
                let s = batch.ctx_slot_counter % 2;
                batch.ctx_slot_counter += 1;
                s
            };

            // (a) Query exchange: each rank pushes its 32-head absorbed query -> assembled [c_rows, 64, 576].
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

            // (b) Full IndexCache layers only: scored top-2048 + candidate exchange + merge into WaveScratch.
            if let Some(caches) = idx_caches {
                for rank in 0..2 {
                    let r = &self.ranks[rank];
                    let ctx_progs = r
                        .programs
                        .context
                        .as_ref()
                        .context("Hy4 ContextSplit programs missing")?;
                    let ctx = r
                        .shared
                        .ctx
                        .as_ref()
                        .context("Hy4 ContextSplit scratch missing")?;
                    let w = &r.waves[wave_slot];
                    let q_ptr = r
                        .shared
                        .idx_q_fp8
                        .buffer
                        .ptr
                        .cast::<u8>()
                        .wrapping_add(chunk_start * IDX_HEADS * IDX_DIM)
                        .cast();
                    let w_ptr = r
                        .shared
                        .idx_w_out
                        .buffer
                        .ptr
                        .cast::<u8>()
                        .wrapping_add(chunk_start * IDX_HEADS * 4)
                        .cast();
                    let pt_ptr = w
                        .dsa_page_table
                        .buffer
                        .ptr
                        .cast::<u8>()
                        .wrapping_add(chunk_start * ctx_pt_stride * 4)
                        .cast();
                    let len_ptr = w
                        .idx_cache_lens
                        .buffer
                        .ptr
                        .cast::<u8>()
                        .wrapping_add(chunk_start * 4)
                        .cast();
                    r.device.run(|| unsafe {
                        ctx_progs.scored_index_topk_decode.launch(
                            &[
                                q_ptr,
                                w_ptr,
                                caches[rank].ptr,
                                pt_ptr,
                                len_ptr,
                                ctx.cand_indices.buffer.ptr,
                                ctx.cand_scores.buffer.ptr,
                                r.shared.idx_topk_scratch.buffer.ptr,
                            ],
                            &[
                                Scalar::I32(c_rows as i32),
                                Scalar::I32(ctx_pt_stride as i32),
                                Scalar::I32(ctx_pt_stride as i32),
                                Scalar::I32(2),
                                Scalar::I32(rank as i32),
                                Scalar::I32(self.admitted_pages as i32),
                            ],
                            r.stream.raw,
                        )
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
                let cand_s = [s0, s1];
                let cand_i = [i0, i1];
                for rank in 0..2 {
                    let r = &self.ranks[rank];
                    let ctx_progs = r
                        .programs
                        .context
                        .as_ref()
                        .context("Hy4 ContextSplit programs missing")?;
                    let ctx = r
                        .shared
                        .ctx
                        .as_ref()
                        .context("Hy4 ContextSplit scratch missing")?;
                    let w = &r.waves[wave_slot];
                    let pt_ptr = w
                        .dsa_page_table
                        .buffer
                        .ptr
                        .cast::<u8>()
                        .wrapping_add(chunk_start * ctx_pt_stride * 4)
                        .cast();
                    let local_slots_ptr = w
                        .idx_cand_slots
                        .buffer
                        .ptr
                        .cast::<u8>()
                        .wrapping_add(chunk_start * CANDIDATE_TOPK * 4)
                        .cast();
                    let local_lens_ptr = w
                        .idx_cand_lens
                        .buffer
                        .ptr
                        .cast::<u8>()
                        .wrapping_add(chunk_start * 4)
                        .cast();
                    r.device.run(|| unsafe {
                        ctx_progs.dsa_candidate_merge.launch(
                            &[
                                cand_s[rank],
                                cand_i[rank],
                                ctx.merged_scores.buffer.ptr,
                                ctx.merged_indices.buffer.ptr,
                                pt_ptr,
                                local_slots_ptr,
                                local_lens_ptr,
                            ],
                            &[
                                Scalar::I32(c_rows as i32),
                                Scalar::I32(ctx_pt_stride as i32),
                                Scalar::I32(rank as i32),
                            ],
                            r.stream.raw,
                        )
                    })?;
                }
            }

            // (c) Dual h0 + h32 partials over each rank's parity-owned local pages.
            // Runs eagerly (2 kernels) between ContextExchange hops to avoid per-graph entry/exit bubbles.
            for rank in 0..2 {
                let r = &self.ranks[rank];
                let q_ptr = assembled_q[rank];
                let kv_buf = kv_caches[rank];
                let decode_attn = batch.decode_attention;
                r.device.run(|| {
                    r.dsa_attn_context_partials(
                        rank,
                        q_ptr,
                        kv_buf,
                        wave_slot,
                        chunk_start,
                        c_rows,
                        decode_attn,
                    )
                })?;
            }

            // (d) Partial exchange: push peer's 32-head partial + base-2 LSE, wait for ours.
            for rank in 0..2 {
                let ctx = self.ranks[rank]
                    .shared
                    .ctx
                    .as_ref()
                    .context("Hy4 ContextSplit scratch missing")?;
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

            // (e) Combine GPU0-then-GPU1 partials with learnable sink; stays eager (3 kernels total
            // with gate_uv + o_proj) between ContextExchange::wait_partial and PeerExchange::push.
            for rank in 0..2 {
                let r = &self.ranks[rank];
                let rp = recv_p[rank];
                let rl = recv_l[rank];
                r.device
                    .run(|| r.dsa_context_combine(rank, p, rp, rl, chunk_start, c_rows))?;
            }
        }

        let phase = StepPhase::from_decode(batch.decode_attention);
        for r in &self.ranks {
            r.device.run(|| r.dsa_context_gate_uv_o(p, layer, rows, phase))?;
        }
        if full_idx.is_some() {
            self.capture_draft_recall_context_split(layer, batch)?;
        }
        Ok(())
    }

    fn capture_draft_recall_context_split(&self, layer: usize, batch: &ActiveBatch) -> Result<()> {
        let Some(draft) = self.draft.as_ref().filter(|d| d.captures_layer(layer)) else {
            return Ok(());
        };
        let wave_slot = batch.wave_slot;
        let verify = self.verifying;
        let row_bytes = CANDIDATE_TOPK * 4;
        for rank in 0..draft.tp() {
            let peer = 1 - rank;
            let r = &self.ranks[rank];
            let own_w = &r.waves[wave_slot];
            let peer_w = &self.ranks[peer].waves[wave_slot];
            r.device.run(|| {
                if verify {
                    for row in 0..batch.rows {
                        let own_slots = slice_buf(own_w.idx_cand_slots.buffer, row * row_bytes, row_bytes)?;
                        let own_len = slice_buf(own_w.idx_cand_lens.buffer, row * 4, 4)?;
                        let peer_slots = slice_buf(peer_w.idx_cand_slots.buffer, row * row_bytes, row_bytes)?;
                        let peer_len = slice_buf(peer_w.idx_cand_lens.buffer, row * 4, 4)?;
                        draft.capture_recall(rank, true, row, layer, own_slots, Some(own_len), &r.stream)?;
                        draft.capture_recall_peer(rank, true, row, layer, peer_slots, peer_len, &r.stream)?;
                    }
                } else {
                    for m in &batch.members {
                        let last = m.row_start + m.row_len - 1;
                        let own_slots = slice_buf(own_w.idx_cand_slots.buffer, last * row_bytes, row_bytes)?;
                        let own_len = slice_buf(own_w.idx_cand_lens.buffer, last * 4, 4)?;
                        let peer_slots = slice_buf(peer_w.idx_cand_slots.buffer, last * row_bytes, row_bytes)?;
                        let peer_len = slice_buf(peer_w.idx_cand_lens.buffer, last * 4, 4)?;
                        draft.capture_recall(rank, false, m.slot, layer, own_slots, Some(own_len), &r.stream)?;
                        draft.capture_recall_peer(rank, false, m.slot, layer, peer_slots, peer_len, &r.stream)?;
                    }
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    fn capture_draft_recall_rank(&self, rank: usize, layer: usize, batch: &ActiveBatch) -> Result<()> {
        let Some(draft) = self.draft.as_ref().filter(|d| d.captures_layer(layer)) else {
            return Ok(());
        };
        if rank >= draft.tp() {
            return Ok(());
        }
        let r = &self.ranks[rank];
        let w = &r.waves[batch.wave_slot];
        let verify = self.verifying;
        let row_bytes = CANDIDATE_TOPK * 4;
        r.device.run(|| {
            if verify {
                for row in 0..batch.rows {
                    let src = slice_buf(w.idx_cand_slots.buffer, row * row_bytes, row_bytes)?;
                    draft.capture_recall(rank, true, row, layer, src, None, &r.stream)?;
                }
            } else {
                for m in &batch.members {
                    let last = m.row_start + m.row_len - 1;
                    let src = slice_buf(w.idx_cand_slots.buffer, last * row_bytes, row_bytes)?;
                    draft.capture_recall(rank, false, m.slot, layer, src, None, &r.stream)?;
                }
            }
            Ok(())
        })
    }

    fn capture_draft_hidden_last_per_seq(&self, wave_slot: usize, batch: &ActiveBatch) -> Result<()> {
        let Some(draft) = self.draft.as_ref() else {
            return Ok(());
        };
        let r0 = &self.ranks[0];
        let w0 = &r0.waves[wave_slot];
        let row_bytes = H * 2;
        r0.device.run(|| {
            for (idx, m) in batch.members.iter().enumerate() {
                let src = slice_buf(w0.y.buffer, idx * row_bytes, row_bytes)?;
                draft.capture_hidden(false, m.slot, src, &r0.stream)?;
                draft.publish(m.slot, m.pos_start + m.row_len);
            }
            Ok(())
        })
    }

    fn capture_draft_hidden_full(&self, wave_slot: usize, batch: &ActiveBatch) -> Result<()> {
        let Some(draft) = self.draft.as_ref() else {
            return Ok(());
        };
        let r0 = &self.ranks[0];
        let w0 = &r0.waves[wave_slot];
        let verify = self.verifying;
        let row_bytes = H * 2;
        r0.device.run(|| {
            if verify {
                for row in 0..batch.rows {
                    let src = slice_buf(w0.y.buffer, row * row_bytes, row_bytes)?;
                    draft.capture_hidden(true, row, src, &r0.stream)?;
                }
            } else {
                for m in &batch.members {
                    let last = m.row_start + m.row_len - 1;
                    let src = slice_buf(w0.y.buffer, last * row_bytes, row_bytes)?;
                    draft.capture_hidden(false, m.slot, src, &r0.stream)?;
                    draft.publish(m.slot, m.pos_start + m.row_len);
                }
            }
            Ok(())
        })
    }

    fn run_layer_attention(
        &mut self,
        layer: usize,
        batch: &mut ActiveBatch,
        local_ffn_route: bool,
    ) -> Result<()> {
        let p = format!("model.layers.{layer}");
        let gpus = self.ranks.len();
        let local_heads = self.cfg.heads / gpus;
        let rows = batch.rows;
        let wave_slot = batch.wave_slot;
        let full_idx = self.full_index_of.get(&layer).copied();
        let decode_attention = batch.decode_attention;
        let phase = StepPhase::from_decode(decode_attention);
        let is_dense = self.cfg.dense_layer[layer];
        let routed_scale = self.cfg.routed_scaling_factor as f32;
        let skip_routed = self.skip_routed_experts;
        let usage = self.expert_usage.as_ref();
        let count_usage = self.count_expert_usage;
        let usage_phase = batch.usage_phase;
        let routed_recv_offset = self.ffn_routed_recv_offset;

        let prev_ffn = batch.prev_ffn_deferred.take();
        let prev_use_a = batch.use_a;
        if prev_ffn.is_some() {
            batch.use_a = !batch.use_a;
        }
        let use_a = batch.use_a;
        let ffn_recv_ptrs = if prev_ffn.is_some() && gpus == 2 {
            let ex = self.peer_exchange()?;
            [ex.recv(0, PEER_SLOT_FFN)?, ex.recv(1, PEER_SLOT_FFN)?]
        } else {
            [std::ptr::null_mut(); 2]
        };

        let fused_prev_post = prev_ffn.map(|_| prev_use_a);

        if batch.graphed {
            let has_prev_ffn = prev_ffn.is_some();
            let pre_section = if full_idx.is_some() {
                GraphSection::DsaFullPre
            } else {
                GraphSection::DsaSharedPre
            };
            // Target sections key, record and replay at the bucket rung (`rows` when exact);
            // host joins between them and local EXL3 experts stay at the batch's live rows.
            let live_rows = rows;
            let rows = batch.graph_rows;
            let bucketed = batch.bucketed;
            // Case 1: TP1 local FFN (dense layer 0 or onboarded MoE).
            if gpus == 1 && local_ffn_route {
                let r = &self.ranks[0];
                let header = batch.header(r);
                let kv_cache_buf = r.cache.dsa_kv_layer(layer)?;
                // Bucketed MoE layers leave the onboarded experts to an exact-row section.
                let split_experts = bucketed && !is_dense;
                let ffn = || -> Result<()> {
                    r.dsa_attn(kv_cache_buf, wave_slot, rows, decode_attention)?;
                    r.attn_out(&p, layer, 1, local_heads, rows, phase)?;
                    r.post_attn_ihc(&p, wave_slot, rows, use_a)?;
                    if is_dense {
                        r.dense_ffn(&p, 1, wave_slot, rows, phase)?;
                    } else {
                        r.moe_router_shared(&p, 1, wave_slot, rows, routed_scale, phase)?;
                        if !split_experts {
                            r.local_exl3(layer, 1, wave_slot, rows, skip_routed)?;
                            r.record_expert_usage_local(
                                usage, count_usage, skip_routed, false, layer, usage_phase, rows,
                            )?;
                        }
                    }
                    Ok(())
                };
                if let Some(fidx) = full_idx {
                    r.section(GraphKey::with_prev_ffn(layer, rows, pre_section, has_prev_ffn), header, || {
                        if let Some(prev) = prev_ffn {
                            r.prepare_deferred_ffn_delta(
                                0, 1, prev, wave_slot, rows, skip_routed,
                                std::ptr::null_mut(), routed_recv_offset,
                            )?;
                        }
                        r.attn_pre(
                            &p, layer, Some(fidx), local_heads, wave_slot, rows, phase, use_a,
                            fused_prev_post, kv_cache_buf,
                        )
                    })?;
                    if !batch.prewarm {
                        Self::run_full_indexer_topk(r, fidx, batch, live_rows)?;
                        self.capture_draft_recall_rank(0, layer, batch)?;
                    }
                    r.section(GraphKey::new(layer, rows, GraphSection::DsaLocalPost), header, ffn)?;
                } else {
                    // Shared IndexCache layer: fuse entire layer into ONE graph (zero host joins!).
                    r.section(
                        GraphKey::with_prev_ffn(layer, rows, GraphSection::DsaLocalPost, has_prev_ffn),
                        header,
                        || {
                            if let Some(prev) = prev_ffn {
                                r.prepare_deferred_ffn_delta(
                                    0, 1, prev, wave_slot, rows, skip_routed,
                                    std::ptr::null_mut(), routed_recv_offset,
                                )?;
                            }
                            r.attn_pre(
                                &p, layer, None, local_heads, wave_slot, rows, phase, use_a,
                                fused_prev_post, kv_cache_buf,
                            )?;
                            ffn()
                        },
                    )?;
                }
                if split_experts {
                    self.run_local_experts(layer, batch)?;
                }
                batch.use_a = !use_a;
                batch.prev_ffn_deferred = Some(DeferredFfn {
                    layer,
                    is_dense,
                    reduce_routed_tp2: false,
                });
                batch.ffn_fused_layer = Some(layer);
                return Ok(());
            }

            // Case 2A: TP1 Spark-routed layer — fuse prev FFN finish + attention + bucketed full-indexer
            // top-k (when full) + post-attn iHC + router into ONE `DsaSpark` graph segment per layer.
            if gpus == 1 {
                let r = &self.ranks[0];
                let can_capture_topk = full_idx.is_none()
                    || (decode_attention
                        && rows <= r.programs.index_topk_decode.spec().capacity_rows as usize);
                if can_capture_topk {
                    let kv_cache_buf = r.cache.dsa_kv_layer(layer)?;
                    let table_width = if full_idx.is_some() { batch.pt_stride } else { 0 };
                    r.section(
                        GraphKey::with_table(layer, rows, GraphSection::DsaSpark, table_width, has_prev_ffn),
                        batch.header(r),
                        || {
                            if let Some(prev) = prev_ffn {
                                r.prepare_deferred_ffn_delta(
                                    0, 1, prev, wave_slot, rows, skip_routed,
                                    std::ptr::null_mut(), routed_recv_offset,
                                )?;
                            }
                            r.attn_pre(
                                &p, layer, full_idx, local_heads, wave_slot, rows, phase, use_a,
                                fused_prev_post, kv_cache_buf,
                            )?;
                            if let Some(fidx) = full_idx {
                                Self::run_full_indexer_topk(r, fidx, batch, rows)?;
                            }
                            r.dsa_attn(kv_cache_buf, wave_slot, rows, decode_attention)?;
                            r.attn_out(&p, layer, 1, local_heads, rows, phase)?;
                            r.post_attn_ihc(&p, wave_slot, rows, use_a)?;
                            r.moe_router(&p, wave_slot, rows, routed_scale, phase)?;
                            r.record_expert_usage_local(
                                usage, count_usage, skip_routed, false, layer, usage_phase, rows,
                            )
                        },
                    )?;
                    if !batch.prewarm && full_idx.is_some() {
                        self.capture_draft_recall_rank(0, layer, batch)?;
                    }
                    batch.use_a = !batch.use_a;
                    batch.router_fused_layer = Some(layer);
                    return Ok(());
                }
            }

            // Case 2B: TP2 layer (or fallback when decode rows exceed index_topk_decode capacity).
            for (rank, r) in self.ranks.iter().enumerate() {
                let kv_cache_buf = r.cache.dsa_kv_layer(layer)?;
                let ffn_recv = ffn_recv_ptrs[rank];
                r.section(GraphKey::with_prev_ffn(layer, rows, pre_section, has_prev_ffn), batch.header(r), || {
                    if let Some(prev) = prev_ffn {
                        r.prepare_deferred_ffn_delta(
                            rank, gpus, prev, wave_slot, rows, skip_routed,
                            ffn_recv, routed_recv_offset,
                        )?;
                    }
                    r.attn_pre(
                        &p, layer, full_idx, local_heads, wave_slot, rows, phase, use_a,
                        fused_prev_post, kv_cache_buf,
                    )
                })?;
            }
            // ContextSplit hops, the eager top-k and the attention exchange run at the live rows;
            // every row they read below `live_rows` the pre-section wrote.
            if self.context_split {
                if !batch.prewarm {
                    self.run_dsa_context_split_body(layer, full_idx, &p, batch)?;
                }
            } else {
                if !batch.prewarm {
                    if let Some(fidx) = full_idx {
                        for (rank, r) in self.ranks.iter().enumerate() {
                            Self::run_full_indexer_topk(r, fidx, batch, live_rows)?;
                            self.capture_draft_recall_rank(rank, layer, batch)?;
                        }
                    }
                }
                for r in &self.ranks {
                    let kv_cache_buf = r.cache.dsa_kv_layer(layer)?;
                    r.section(GraphKey::new(layer, rows, GraphSection::DsaAttnOut), batch.header(r), || {
                        r.dsa_attn(kv_cache_buf, wave_slot, rows, decode_attention)?;
                        r.attn_out(&p, layer, gpus, local_heads, rows, phase)
                    })?;
                }
            }
            if !batch.prewarm {
                self.exchange_attn_tp2(live_rows)?;
            }
            batch.post_attn_deferred = true;
            batch.reduce_attn_pending = gpus == 2;
            return Ok(());
        }

        // Eager path (prefill, ungraphed decode/scoring, dump_dir, or skip_routed_experts).
        if let Some(prev) = prev_ffn {
            for (rank, r) in self.ranks.iter().enumerate() {
                let ffn_recv = ffn_recv_ptrs[rank];
                r.device.run(|| {
                    r.prepare_deferred_ffn_delta(
                        rank, gpus, prev, wave_slot, rows, skip_routed,
                        ffn_recv, routed_recv_offset,
                    )
                })?;
            }
        }
        if batch.context_gathered {
            for r in &self.ranks {
                r.device.run(|| {
                    r.attn_pre_gathered_front(&p, full_idx, wave_slot, rows, use_a, fused_prev_post)
                })?;
            }
            self.run_dsa_gathered_prefill(layer, full_idx, &p, batch)?;
        } else if self.context_split {
            for r in &self.ranks {
                let kv_cache_buf = r.cache.dsa_kv_layer(layer)?;
                r.device.run(|| {
                    r.attn_pre(
                        &p, layer, full_idx, local_heads, wave_slot, rows, phase, use_a,
                        fused_prev_post, kv_cache_buf,
                    )
                })?;
            }
            self.run_dsa_context_split_body(layer, full_idx, &p, batch)?;
        } else {
            // A BMS prefill seals its pages around this layer's attention (one GPU: one rank).
            let seals = batch.seals.as_ref().zip(self.bms.as_deref());
            for (rank, r) in self.ranks.iter().enumerate() {
                let kv_cache_buf = r.cache.dsa_kv_layer(layer)?;
                r.device.run(|| {
                    r.attn_pre(
                        &p, layer, full_idx, local_heads, wave_slot, rows, phase, use_a,
                        fused_prev_post, kv_cache_buf,
                    )
                })?;
                if let Some((seals, sealer)) = seals {
                    r.device.run(|| seals.before_attention(sealer, layer))?;
                }
                if let Some(fidx) = full_idx {
                    Self::run_full_indexer_topk(r, fidx, batch, rows)?;
                    self.capture_draft_recall_rank(rank, layer, batch)?;
                }
                r.device.run(|| {
                    r.dsa_attn(kv_cache_buf, wave_slot, rows, decode_attention)?;
                    if let Some((seals, sealer)) = seals { seals.after_attention(sealer, layer)?; }
                    r.attn_out(&p, layer, gpus, local_heads, rows, phase)
                })?;
            }
        }
        if gpus == 2 {
            self.exchange_attn_tp2(rows)?;
            if batch.context_gathered && full_idx.is_some() {
                self.capture_draft_recall_gathered(layer, batch)?;
            }
            let attn_recv = [
                self.peer_exchange()?.recv(0, PEER_SLOT_ATTN)?,
                self.peer_exchange()?.recv(1, PEER_SLOT_ATTN)?,
            ];
            let o_stem = format!("{p}.self_attn.o_proj");
            for (rank, r) in self.ranks.iter().enumerate() {
                r.device.run(|| {
                    r.reduce_f32_to_bf16_local(
                        rank,
                        rows,
                        H,
                        Some(&o_stem),
                        r.shared.delta_f32.buffer,
                        attn_recv[rank],
                        r.shared.delta.buffer,
                    )
                })?;
            }
        }
        if batch.dump_rows > 0 && layer <= 3 {
            let s0 = &self.ranks[0].shared;
            let w0 = &self.ranks[0].waves[wave_slot];
            let dr = batch.dump_rows;
            self.dump_bf16(&format!("l{layer:02}_attn_y"), w0.y.buffer, dr * H)?;
            self.dump_bf16(&format!("l{layer:02}_attn_q_resid"), s0.q_resid.buffer, dr * Q_LORA)?;
            self.dump_bf16(&format!("l{layer:02}_attn_query"), s0.query.buffer, dr * local_heads * 576)?;
            self.dump_bf16(&format!("l{layer:02}_attn_out"), s0.attn_out.buffer, dr * local_heads * 512)?;
            self.dump_f32(&format!("l{layer:02}_attn_lse"), s0.lse_out.buffer, dr * local_heads)?;
            self.dump_bf16(&format!("l{layer:02}_attn_uv"), s0.uv_out.buffer, dr * local_heads * 256)?;
            self.dump_bf16(&format!("l{layer:02}_attn_delta"), s0.delta.buffer, dr * H)?;
        }

        for r in &self.ranks {
            r.device.run(|| r.post_attn_ihc(&p, wave_slot, rows, use_a))?;
        }
        batch.use_a = !batch.use_a;
        Ok(())
    }

    fn run_moe_frontend(
        &mut self,
        layer: usize,
        batch: &mut ActiveBatch,
        local_experts: bool,
    ) -> Result<()> {
        if !local_experts && batch.router_fused_layer == Some(layer) {
            batch.router_fused_layer = None;
            return Ok(());
        }
        let p = format!("model.layers.{layer}");
        let o_stem = format!("{p}.self_attn.o_proj");
        let gpus = self.ranks.len();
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
            // Bucketed: keyed and recorded at the rung (`rows` when exact).
            let rows = batch.graph_rows;
            for (rank, r) in self.ranks.iter().enumerate() {
                let recv_ptr = attn_recv[rank];
                r.section(
                    GraphKey::new(layer, rows, if local_experts { GraphSection::FfnFrontend } else { GraphSection::SparkRouter }),
                    batch.header(r),
                    || {
                        if reduce_attn {
                            r.reduce_f32_to_bf16_local(
                                rank, rows, H, Some(&o_stem),
                                r.shared.delta_f32.buffer, recv_ptr, r.shared.delta.buffer,
                            )?;
                        }
                        if deferred {
                            r.post_attn_ihc(&p, wave_slot, rows, use_a)?;
                        }
                        if local_experts {
                            r.moe_router_shared(&p, gpus, wave_slot, rows, routed_scale, phase)?;
                        } else if rank == 0 {
                            r.moe_router(&p, wave_slot, rows, routed_scale, phase)?;
                        } else {
                            // TP2 Spark-routed rank 1 does not run the router or Spark send;
                            // fuse its shared FFN into `SparkRouter` (matching GLM 5.3) so it
                            // overlaps rank 0's router + Spark RTT in one graph executable.
                            r.shared_ffn(&p, gpus, wave_slot, rows, phase)?;
                        }
                        if rank == 0 {
                            r.record_expert_usage_local(
                                usage, count_usage, skip_routed, false, layer, usage_phase, rows,
                            )?;
                        }
                        Ok(())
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
        for (rank, r) in self.ranks.iter().enumerate() {
            let recv_ptr = attn_recv[rank];
            r.device.run(|| {
                if reduce_attn {
                    r.reduce_f32_to_bf16_local(
                        rank, rows, H, Some(&o_stem),
                        r.shared.delta_f32.buffer, recv_ptr, r.shared.delta.buffer,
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
        let gpus = self.ranks.len();
        let phase = StepPhase::from_decode(batch.decode_attention);
        for (rank, r) in self.ranks.iter().enumerate() {
            if batch.graphed && rank == 1 {
                continue;
            }
            r.device.run(|| r.shared_ffn(&p, gpus, batch.wave_slot, rows, phase))?;
        }
        Ok(())
    }

    fn finish_ffn_combine_and_post(
        &mut self,
        layer: usize,
        batch: &mut ActiveBatch,
        reduce_routed_tp2: bool,
    ) -> Result<()> {
        let gpus = self.ranks.len();
        let rows = batch.rows;
        let is_dense = self.cfg.dense_layer[layer];
        let wave_slot = batch.wave_slot;
        let rank0_only = batch.rank0_only_tail && layer == batch.final_layer;

        if gpus == 2 && !batch.prewarm {
            self.exchange_ffn_tp2(wave_slot, rows, is_dense, reduce_routed_tp2, rank0_only)?;
        }

        let deferred_ffn = DeferredFfn {
            layer,
            is_dense,
            reduce_routed_tp2,
        };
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
        for (rank, r) in self.ranks.iter().enumerate() {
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
                                rank, gpus, deferred_ffn, wave_slot, rows, use_a, skip_routed,
                                recv_ptr, routed_off,
                            )
                        })
                    },
                )?;
            } else {
                r.device.run(|| {
                    r.finish_deferred_ffn_local(
                        rank, gpus, deferred_ffn, wave_slot, rows, use_a, skip_routed,
                        recv_ptr, routed_off,
                    )
                })?;
            }
        }
        batch.use_a = !batch.use_a;

        if batch.dump_rows > 0 {
            let dr = batch.dump_rows;
            let w0 = &self.ranks[0].waves[wave_slot];
            let r_cur = if batch.use_a { w0.r_a.buffer } else { w0.r_b.buffer };
            self.dump_bf16(&format!("l{layer:02}_out"), r_cur, dr * HC * H)?;
            if layer <= 3 {
                let s0 = &self.ranks[0].shared;
                self.dump_bf16(&format!("l{layer:02}_ffn_y"), w0.y.buffer, dr * H)?;
                self.dump_bf16(&format!("l{layer:02}_ffn_delta"), s0.delta.buffer, dr * H)?;
                if !is_dense {
                    self.dump_bf16(&format!("l{layer:02}_ffn_routed_out"), s0.routed_out.buffer, dr * H)?;
                    self.dump_bf16(&format!("l{layer:02}_ffn_shared_out"), w0.shared_out.buffer, dr * H)?;
                }
            }
        }
        Ok(())
    }

    fn run_layer_local_ffn(&mut self, layer: usize, batch: &mut ActiveBatch) -> Result<()> {
        if batch.ffn_fused_layer == Some(layer) {
            batch.ffn_fused_layer = None;
            return Ok(());
        }
        let p = format!("model.layers.{layer}");
        let o_stem = format!("{p}.self_attn.o_proj");
        let gpus = self.ranks.len();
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

        if self.cfg.dense_layer[layer] {
            for (rank, r) in self.ranks.iter().enumerate() {
                let recv_ptr = attn_recv[rank];
                if batch.graphed {
                    let rows = batch.graph_rows;
                    r.section(GraphKey::new(layer, rows, GraphSection::FfnFrontend), batch.header(r), || {
                        if reduce_attn {
                            r.reduce_f32_to_bf16_local(
                                rank, rows, H, Some(&o_stem),
                                r.shared.delta_f32.buffer, recv_ptr, r.shared.delta.buffer,
                            )?;
                        }
                        if deferred {
                            r.post_attn_ihc(&p, wave_slot, rows, use_a)?;
                        }
                        r.dense_ffn(&p, gpus, wave_slot, rows, phase)
                    })?;
                } else {
                    r.device.run(|| {
                        if reduce_attn {
                            r.reduce_f32_to_bf16_local(
                                rank, rows, H, Some(&o_stem),
                                r.shared.delta_f32.buffer, recv_ptr, r.shared.delta.buffer,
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
            // Bucketed: the frontend keys at the rung and the onboarded experts follow in an
            // exact-row `LocalExperts` section; exact rows keep the one fused section.
            let bucketed = batch.bucketed;
            let section_rows = batch.graph_rows;
            for (rank, r) in self.ranks.iter().enumerate() {
                let recv_ptr = attn_recv[rank];
                let rows = section_rows;
                r.section(GraphKey::new(layer, rows, GraphSection::FfnFrontend), batch.header(r), || {
                    if reduce_attn {
                        r.reduce_f32_to_bf16_local(
                            rank, rows, H, Some(&o_stem),
                            r.shared.delta_f32.buffer, recv_ptr, r.shared.delta.buffer,
                        )?;
                    }
                    if deferred {
                        r.post_attn_ihc(&p, wave_slot, rows, use_a)?;
                    }
                    r.moe_router_shared(&p, gpus, wave_slot, rows, routed_scale, phase)?;
                    if !bucketed {
                        r.local_exl3(layer, gpus, wave_slot, rows, skip_routed)?;
                        if rank == 0 {
                            r.record_expert_usage_local(
                                usage, count_usage, skip_routed, false, layer, usage_phase, rows,
                            )?;
                        }
                    }
                    Ok(())
                })?;
            }
            if bucketed {
                self.run_local_experts(layer, batch)?;
            }
            if deferred {
                batch.post_attn_deferred = false;
                batch.use_a = !batch.use_a;
            }
            batch.reduce_attn_pending = false;
            return self.finish_ffn_combine_and_post(layer, batch, true);
        }

        self.run_moe_frontend(layer, batch, true)?;
        for r in &self.ranks {
            r.device.run(|| r.local_exl3(layer, gpus, wave_slot, rows, skip_routed))?;
        }
        self.finish_ffn_combine_and_post(layer, batch, true)
    }

    /// Bucketed batches only (#648): the onboarded EXL3 experts, which have no live kernel, and
    /// their usage tally in an exact-row `LocalExperts` section on every rank, right after the
    /// bucketed section that routed them (the stream order of the fused exact-row section).
    fn run_local_experts(&self, layer: usize, batch: &ActiveBatch) -> Result<()> {
        let gpus = self.ranks.len();
        let rows = batch.rows;
        let wave_slot = batch.wave_slot;
        let skip_routed = self.skip_routed_experts;
        for (rank, r) in self.ranks.iter().enumerate() {
            r.section(GraphKey::new(layer, rows, GraphSection::LocalExperts), None, || {
                r.local_exl3(layer, gpus, wave_slot, rows, skip_routed)?;
                if rank == 0 {
                    r.record_expert_usage_local(
                        self.expert_usage.as_ref(), self.count_expert_usage, skip_routed, false, layer,
                        batch.usage_phase, rows,
                    )?;
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    fn record_expert_usage(&self, layer: usize, batch: &ActiveBatch) -> Result<()> {
        if !self.count_expert_usage || self.skip_routed_experts || self.cfg.dense_layer[layer] {
            return Ok(());
        }
        let r0 = &self.ranks[0];
        r0.device.run(|| {
            r0.record_expert_usage_local(
                self.expert_usage.as_ref(),
                self.count_expert_usage,
                self.skip_routed_experts,
                false,
                layer,
                batch.usage_phase,
                batch.rows,
            )
        })
    }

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
        let r0 = &self.ranks[0];
        let input = slice_buf(r0.waves[wave_slot].y.buffer, y_row_off * H * 2, count * H * 2)?;
        self.project_head_buf_at(input, dst_row_off, count)
    }

    fn project_head_buf(&self, input: CuteafdDeviceBuffer, count: usize) -> Result<DeviceLogits> {
        self.project_head_buf_at(input, 0, count)
    }

    fn project_head_buf_at(
        &self,
        input: CuteafdDeviceBuffer,
        dst_row_off: usize,
        count: usize,
    ) -> Result<DeviceLogits> {
        ensure!(count > 0 && count <= 64, "Hy4 head tile count {count} outside 1..=64");
        let r0 = &self.ranks[0];
        let vocab = self.cfg.vocab_size;
        let head_out = r0
            .shared
            .head_logits_f32
            .as_ref()
            .context("Hy4 rank 0 missing head_logits_f32")?
            .buffer;
        let dst_pitch = vocab * 4;
        let dst_out = slice_buf(head_out, dst_row_off * dst_pitch, count * dst_pitch)?;
        if self.ranks.len() == 1 {
            r0.device.run(|| launch_rank_lm_head(r0, count, input, dst_out))?;
        } else {
            let r1 = &self.ranks[1];
            let w1 = &r1.waves[0];
            let handoff = self
                .head_handoff
                .as_ref()
                .context("Hy4 TP2 head handoff missing")?;
            let local_v = r0.weights.local_vocab;
            let x1_buf = CuteafdDeviceBuffer {
                bytes: count * H * 2,
                ..w1.y.buffer
            };
            let out0_buf = CuteafdDeviceBuffer {
                bytes: count * local_v * 4,
                ..r0.shared.logits_tile.buffer
            };
            let out1_buf = CuteafdDeviceBuffer {
                bytes: count * local_v * 4,
                ..r1.shared.logits_tile.buffer
            };
            handoff.project(
                input,
                x1_buf,
                || launch_rank_lm_head(r0, count, input, out0_buf),
                || launch_rank_lm_head(r1, count, x1_buf, out1_buf),
                || {
                    let src_pitch = local_v * 4;
                    // SAFETY: rank 0 and rank 1 projections finished before gather; disjoint columns
                    // inside the admitted `dst_row_off..dst_row_off + count` slice of `head_logits_f32`.
                    unsafe {
                        r0.device.library.copy_d2d_2d_async(
                            dst_out,
                            dst_pitch,
                            out0_buf,
                            src_pitch,
                            src_pitch,
                            count,
                            r0.stream.raw,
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
            stream: r0.stream.raw,
            greedy: None,
        })
    }

    fn finish_head(
        &self,
        batch: &mut ActiveBatch,
        mode: HeadMode,
        on_tile: &mut dyn FnMut(usize, DeviceLogits) -> Result<()>,
    ) -> Result<()> {
        let wave_slot = batch.wave_slot;
        let gpus = self.ranks.len();
        let r0 = &self.ranks[0];
        let w0 = &r0.waves[wave_slot];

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
            if batch.graphed && matches!(mode, HeadMode::Contiguous | HeadMode::Suffix(0)) && batch.rows > 0 {
                let rows = batch.rows;
                let retain_contiguous = mode == HeadMode::Contiguous;
                if retain_contiguous {
                    ensure!(
                        rows <= self.decode_rows,
                        "Hy4 contiguous head rows {rows} exceed admitted decode_rows {}",
                        self.decode_rows
                    );
                }
                let r_cur = if batch.use_a { w0.r_a.buffer } else { w0.r_b.buffer };
                r0.graphs.run(
                    GraphKey::with_prev_ffn(prev.layer, rows, GraphSection::Tail, true),
                    &r0.stream,
                    || {
                        r0.device.run(|| {
                            r0.finish_deferred_ffn_local(
                                0, gpus, prev, wave_slot, rows, prev_use_a, skip_routed, ffn_recv0, routed_off,
                            )?;
                            // SAFETY: arena weights and scratch live through stream drain.
                            unsafe {
                                r0.programs.hc_head.launch(
                                    &[
                                        r_cur.ptr,
                                        r0.weights.buf("model.hc_head.hc_head_fn")?.ptr,
                                        r0.weights.buf("model.hc_head.hc_head_scale")?.ptr,
                                        r0.weights.buf("model.hc_head.hc_head_base")?.ptr,
                                        r0.weights.buf("model.norm.weight")?.ptr,
                                        r0.shared.delta.buffer.ptr,
                                        w0.y.buffer.ptr,
                                    ],
                                    &[Scalar::I32(rows as i32)],
                                    r0.stream.raw,
                                )
                            }
                        })
                    },
                )?;
                if batch.prewarm {
                    return Ok(());
                }
                if batch.dump_rows > 0 {
                    self.dump_bf16("hc_head_y", w0.y.buffer, batch.dump_rows * H)?;
                }
                self.capture_draft_hidden_full(wave_slot, batch)?;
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
                        rank, gpus, prev, wave_slot, batch.rows, prev_use_a, skip_routed,
                        ffn_recv[rank], routed_off,
                    )
                })?;
            }
        }

        let r_cur = if batch.use_a { w0.r_a.buffer } else { w0.r_b.buffer };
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
                    r0.device.run(|| {
                        for (idx, m) in batch.members.iter().enumerate() {
                            let last = m.row_start + m.row_len - 1;
                            let src = CuteafdDeviceBuffer {
                                ptr: r_cur.ptr.cast::<u8>().wrapping_add(last * row_bytes).cast(),
                                bytes: row_bytes,
                                ..r_cur
                            };
                            let dst = CuteafdDeviceBuffer {
                                ptr: r0.shared.r_head_in.buffer.ptr.cast::<u8>().wrapping_add(idx * row_bytes).cast(),
                                bytes: row_bytes,
                                ..r0.shared.r_head_in.buffer
                            };
                            unsafe {
                                r0.device.library.copy_d2d_async(dst, src, row_bytes, r0.stream.raw)?;
                            }
                        }
                        Ok(())
                    })?;
                    r0.shared.r_head_in.buffer.ptr
                };
                r0.device.run(|| unsafe {
                    r0.programs.hc_head.launch(
                        &[
                            hc_src_ptr,
                            r0.weights.buf("model.hc_head.hc_head_fn")?.ptr,
                            r0.weights.buf("model.hc_head.hc_head_scale")?.ptr,
                            r0.weights.buf("model.hc_head.hc_head_base")?.ptr,
                            r0.weights.buf("model.norm.weight")?.ptr,
                            r0.shared.delta.buffer.ptr,
                            w0.y.buffer.ptr,
                        ],
                        &[Scalar::I32(count as i32)],
                        r0.stream.raw,
                    )
                })?;
                self.capture_draft_hidden_last_per_seq(wave_slot, batch)?;
                let logits = self.project_head_tile(wave_slot, 0, count)?;
                on_tile(0, logits)
            }
            HeadMode::Contiguous => {
                let total = batch.rows;
                ensure!(
                    total > 0 && total <= self.decode_rows,
                    "Hy4 contiguous head rows {total} outside 1..={}",
                    self.decode_rows
                );
                r0.device.run(|| unsafe {
                    r0.programs.hc_head.launch(
                        &[
                            r_cur.ptr,
                            r0.weights.buf("model.hc_head.hc_head_fn")?.ptr,
                            r0.weights.buf("model.hc_head.hc_head_scale")?.ptr,
                            r0.weights.buf("model.hc_head.hc_head_base")?.ptr,
                            r0.weights.buf("model.norm.weight")?.ptr,
                            r0.shared.delta.buffer.ptr,
                            w0.y.buffer.ptr,
                        ],
                        &[Scalar::I32(total as i32)],
                        r0.stream.raw,
                    )
                })?;
                if batch.dump_rows > 0 {
                    self.dump_bf16("hc_head_y", w0.y.buffer, batch.dump_rows * H)?;
                }
                self.capture_draft_hidden_full(wave_slot, batch)?;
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
                r0.device.run(|| unsafe {
                    r0.programs.hc_head.launch(
                        &[
                            hc_src_ptr,
                            r0.weights.buf("model.hc_head.hc_head_fn")?.ptr,
                            r0.weights.buf("model.hc_head.hc_head_scale")?.ptr,
                            r0.weights.buf("model.hc_head.hc_head_base")?.ptr,
                            r0.weights.buf("model.norm.weight")?.ptr,
                            r0.shared.delta.buffer.ptr,
                            w0.y.buffer.ptr,
                        ],
                        &[Scalar::I32(total as i32)],
                        r0.stream.raw,
                    )
                })?;
                if batch.dump_rows > 0 && first_row == 0 {
                    self.dump_bf16("hc_head_y", w0.y.buffer, batch.dump_rows * H)?;
                }
                if first_row == 0 {
                    self.capture_draft_hidden_full(wave_slot, batch)?;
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
        let decode_cycle = matches!(priority, ReadPriority::Decode | ReadPriority::DecodeFirst)
            && self.graphs_active();
        if self.graphs_active() {
            self.set_graph_cycle(priority);
        }
        if decode_cycle {
            self.begin_graph_cycle()?;
        }
        let initial_starts: Vec<usize> = placements.iter().map(|p| p.len).collect();
        let staged_frontiers = initial_starts.clone();
        let call_ends = bms::call_ends(units, &initial_starts);
        let run_waves = self.prefill_waves;
        let single_wave = units.len() <= 1 || run_waves <= 1;
        let kind = match priority {
            ReadPriority::Decode | ReadPriority::DecodeFirst => ExpertV2SourceKind::Decode,
            _ => ExpertV2SourceKind::Prefill,
        };
        let mut spark = self.spark.take();
        let result = (|| {
            let waves = spark.as_mut().map(|s| s.exchange()).transpose()?;
            struct Hooks<'e, 'a, 'p, 'w, F> {
                engine: &'e mut Hy4Engine<'a>,
                waves: Option<&'w mut Waves<'a>>,
                placements: &'p mut [Hy4Placement],
                initial_starts: &'p [usize],
                staged_frontiers: Vec<usize>,
                call_ends: Vec<usize>,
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
                    let batch = self.engine.begin_batch(
                        self.placements,
                        self.initial_starts,
                        &mut self.staged_frontiers,
                        &self.call_ends,
                        self.sources,
                        unit,
                        self.priority,
                        mode,
                        self.single_wave,
                    )?;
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
                    if self.engine.ranks.len() == 2 && !self.single_wave {
                        let exchange = self.engine.peer_exchange()?;
                        exchange.signal(1, DIRECT)?;
                        exchange.wait(0, DIRECT)?;
                    }
                    let waves = self
                        .waves
                        .as_mut()
                        .context("Hy4 Spark route without active SparkLink")?;
                    let rows = batch.rows;
                    let identity = self.engine.next_identity;
                    self.engine.next_identity =
                        identity.checked_add(1).context("Hy4 Spark identity exhausted")?;
                    let version = self.engine.placement_version;
                    let dtype = ExpertV2Dtype::Fp8E4m3Ue8m0K32;
                    let staging = RouteStaging::new(rows, TOPK, dtype.row_bytes(H)?)?;
                    let kind = self.kind;
                    let origins: Vec<(u64, u64)> = unit
                        .segments
                        .iter()
                        .flat_map(|seg| {
                            seg.tokens
                                .clone()
                                .map(move |pos| (seg.sequence as u64 + 1, pos as u64))
                        })
                        .collect();
                    let packed = unit.reply_origins()?;
                    let combined = if kind == ExpertV2SourceKind::Prefill {
                        packed.as_ref().map_or_else(
                            || spark_waves::single_reply_eligible(rows, kind),
                            |o| o.combined_reply_eligible(),
                        )
                    } else {
                        spark_waves::single_reply_eligible(rows, kind)
                    };
                    let source = unit.sequence as u64 + 1;
                    let start = unit.rows.start;
                    let r0 = &self.engine.ranks[0];
                    let wave = &r0.waves[batch.wave_slot];
                    let wire_in = wave
                        .wire_in
                        .as_ref()
                        .context("Hy4 rank-0 wave missing wire_in")?;
                    let wire_in_plane = wave
                        .wire_in_plane
                        .as_ref()
                        .context("Hy4 rank-0 wave missing wire_in RequestPlane")?;
                    let plane = (self.kind == ExpertV2SourceKind::Prefill).then_some(wire_in_plane);
                    let build: spark_waves::BuildRequest = Box::new(move |routes, wire| {
                        let mut req = build_hy4_spark_request(
                            identity, version, layer, source, start, rows, kind, dtype, routes, wire,
                        )?;
                        if let Some(packed) = packed {
                            packed.apply(&mut req)?;
                        }
                        ensure!(
                            origins.len() == req.rows.len(),
                            "Hy4 Spark origin count differs"
                        );
                        for (row, &(src_id, pos)) in req.rows.iter_mut().zip(&origins) {
                            row.source_request_id = src_id;
                            row.token_position = pos;
                            row.source_kind = kind;
                        }
                        Ok(req)
                    });
                    let ticket = r0.device.run(|| {
                        // SAFETY: admitted rank-0 scratch owns `route_ids`/`route_weights` and
                        // per-wave `wave.wire_in` on `r0.stream`. Prefill waves send from
                        // `wave.wire_in_plane` via `Waves::send_from` (`RequestPlane::new`:
                        // `run_moe_frontend` writes `wave.wire_in` on `r0.stream`,
                        // `run_spark_shared_ffn` writes only `ffn_*` / `wave.shared_out`, and this
                        // wave slot is not reused until `land_experts` queues `Waves::land`; on
                        // failure or cancellation, `Waves`'s worker stops all QPs before releasing
                        // stream waits or aborts, #837). Decode / MtpVerify stay staged via
                        // `Waves::send` to preserve `spec == decode` bitwise invariance even at
                        // `DECODE_ROWS=128`.
                        unsafe {
                            match plane {
                                Some(plane) => waves.send_from(
                                    rows,
                                    rows * H * 2,
                                    staging,
                                    [
                                        r0.shared.route_ids.buffer,
                                        r0.shared.route_weights.buffer,
                                    ],
                                    plane,
                                    r0.stream.raw,
                                    combined,
                                    build,
                                ),
                                None => waves.send(
                                    rows,
                                    rows * H * 2,
                                    staging,
                                    [
                                        r0.shared.route_ids.buffer,
                                        r0.shared.route_weights.buffer,
                                        wire_in.buffer,
                                    ],
                                    r0.stream.raw,
                                    combined,
                                    build,
                                ),
                            }
                        }
                    })?;
                    // Prefill waves send `wave.wire_in` in place via `Waves::send_from` (staging
                    // only `route_ids` and `route_weights`); decode waves stage all three via
                    // `Waves::send`. The shared FFN reads `wave.y` and writes `ffn_gate/up/act`,
                    // native projection scratch, and `wave.shared_out`/`shared_f32` only, never
                    // touching `wave.wire_in`. Queue it now so Spark work overlaps it before land.
                    self.engine.run_spark_shared_ffn(layer, batch)?;
                    if !batch.graphed {
                        self.engine.record_expert_usage(layer, batch)?;
                    }
                    if self.kind == ExpertV2SourceKind::Decode && self.single_unit {
                        self.engine.prefetch_l2(layer)?;
                    }
                    Ok(Some(ticket))
                }
                fn land_experts(
                    &mut self,
                    layer: usize,
                    unit: &Unit,
                    ticket: Option<WaveTicket>,
                ) -> Result<()> {
                    let ticket = ticket.context("Hy4 land_experts missing WaveTicket")?;
                    let slot = ticket.slot();
                    let batch = self
                        .active
                        .get_mut(unit.slot)
                        .and_then(Option::as_mut)
                        .context("Hy4 land_experts without active unit")?;
                    let rows = batch.rows;
                    let waves = self
                        .waves
                        .as_mut()
                        .context("Hy4 Spark land without active SparkLink")?;
                    let r0 = &self.engine.ranks[0];
                    r0.device.run(|| {
                        waves.land(ticket, r0.stream.raw)?;
                        // SAFETY: wave landed on r0.stream before reduction into rank-0 routed_out.
                        unsafe {
                            waves.reduce(
                                slot,
                                std::ptr::null(),
                                r0.shared.routed_out.buffer.ptr.cast(),
                                rows,
                                r0.stream.raw,
                            )
                        }
                    })?;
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
                    self.engine.finish_head(batch, mode, &mut |row_off, logits| {
                        (self.on_tile)(unit, row_off, logits)
                    })
                }
                fn commit_unit(&mut self, unit: &Unit) -> Result<()> {
                    let batch = self
                        .active
                        .get_mut(unit.slot)
                        .and_then(Option::take)
                        .context("Hy4 commit_unit without active unit")?;
                    for group in &mut self.engine.metadata_uploads {
                        group[unit.slot].retire()?;
                    }
                    for m in &batch.members {
                        self.placements[m.sequence].len = m.pos_start + m.row_len;
                    }
                    Ok(())
                }
            }
            let mut hooks = Hooks {
                engine: self,
                waves: None,
                placements,
                initial_starts: &initial_starts,
                staged_frontiers,
                call_ends,
                sources,
                priority,
                kind,
                single_wave,
                single_unit: units.len() == 1,
                head_mode,
                on_tile,
                active: (0..run_waves).map(|_| None).collect(),
            };
            if let Some(mut w) = waves {
                hooks.waves = Some(&mut w);
                run_prefill_units(&mut hooks, units, run_waves)?;
            } else {
                run_prefill_units(&mut hooks, units, run_waves)?;
            }
            if spark.is_some() {
                spark_waves::healthy()?;
            }
            Ok(())
        })();
        self.spark = spark;
        let result = match result {
            Ok(()) if decode_cycle => self.graph_completed(),
            Ok(()) => Ok(()),
            Err(err) => {
                if decode_cycle {
                    self.abandon_graph_cycle();
                }
                Err(err)
            }
        };
        if result.is_err() {
            self.terminate();
        }
        result
    }

    /// Single-sequence golden helper: forward `tokens` from `start_pos` through `0..=last_layer`
    /// and read back FP32 logits `[tokens.len(), vocab]` when `last_layer == cfg.layers - 1`.
    pub fn forward_golden(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        last_layer: usize,
        unit_rows: usize,
        decode: bool,
    ) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "Hy4 golden tokens empty");
        ensure!(last_layer < self.cfg.layers, "Hy4 last_layer {last_layer} out of range");
        let vocab = self.cfg.vocab_size;
        let compute_head = last_layer == self.cfg.layers - 1;
        let mut logits = if compute_head {
            vec![0f32; tokens.len() * vocab]
        } else {
            Vec::new()
        };
        let mut placements = [self.golden_placement.clone()];
        placements[0].len = start_pos;
        let priority = if decode {
            ReadPriority::Decode
        } else {
            ReadPriority::Prefill
        };
        let lib = self.library();
        let head_mode = if compute_head {
            HeadMode::Suffix(0)
        } else {
            HeadMode::None
        };
        if decode {
            // Execute one 1-token decode step per `run_units` call so causal token-to-token
            // KV writes and per-step EventCycles graph boundaries match serving exactly.
            for off in 0..tokens.len() {
                let s = start_pos + off;
                let e = s + 1;
                let unit = Unit {
                    index: 0,
                    sequence: 0,
                    segments: vec![UnitSegment {
                        sequence: 0,
                        rows: 0..1,
                        tokens: s..e,
                        prompt_end: e == start_pos + tokens.len(),
                        snapshot: false,
                        head: compute_head,
                    }],
                    rows: s..e,
                    layers: 0..last_layer + 1,
                    slot: 0,
                    barrier: false,
                };
                self.run_units(
                    &mut placements,
                    &[&tokens[off..off + 1]],
                    &[unit],
                    priority,
                    |_| head_mode,
                    &mut |u, row_off, tile| {
                        let global_off = u.rows.start - start_pos + row_off;
                        let dst = &mut logits[global_off * vocab..(global_off + tile.rows) * vocab];
                        let host = tile.to_host(lib)?;
                        dst.copy_from_slice(&host);
                        Ok(())
                    },
                )?;
            }
        } else {
            let step = unit_rows.min(self.max_rows).max(1);
            let mut units = Vec::new();
            for (idx, off) in (0..tokens.len()).step_by(step).enumerate() {
                let len = (tokens.len() - off).min(step);
                let s = start_pos + off;
                let e = s + len;
                units.push(Unit {
                    index: idx,
                    sequence: 0,
                    segments: vec![UnitSegment {
                        sequence: 0,
                        rows: 0..len,
                        tokens: s..e,
                        prompt_end: e == start_pos + tokens.len(),
                        snapshot: false,
                        head: compute_head,
                    }],
                    rows: s..e,
                    layers: 0..last_layer + 1,
                    slot: idx % self.prefill_waves,
                    barrier: false,
                });
            }
            self.run_units(
                &mut placements,
                &[tokens],
                &units,
                priority,
                |_| head_mode,
                &mut |unit, row_off, tile| {
                    let global_off = unit.rows.start - start_pos + row_off;
                    let dst = &mut logits[global_off * vocab..(global_off + tile.rows) * vocab];
                    let host = tile.to_host(lib)?;
                    dst.copy_from_slice(&host);
                    Ok(())
                },
            )?;
        }
        self.golden_placement = placements.into_iter().next().unwrap();
        Ok(logits)
    }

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
    fn reset_for_wave_proof(&mut self) -> Result<()> { self.reset_golden() }
    fn make_wave_placement(&self, pages: Vec<u32>, slot: usize) -> Hy4Placement {
        Hy4Placement::new(pages, slot)
    }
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

#[allow(clippy::too_many_arguments)]
fn build_hy4_spark_request(
    identity: u64,
    version: u64,
    layer: usize,
    source: u64,
    start: usize,
    rows: usize,
    source_kind: ExpertV2SourceKind,
    dtype: ExpertV2Dtype,
    routes: Vec<ExpertProtocolV2RouteEntry>,
    wire: bytes::Bytes,
) -> Result<ExpertProtocolV2Request> {
    ensure!(
        identity > 0 && version > 0 && source > 0 && (1..78).contains(&layer) && (1..=4096).contains(&rows),
        "Hy4 Spark request geometry/identity differs (layer={layer}, rows={rows})"
    );
    let descriptors = (0..rows)
        .map(|row| ExpertProtocolV2RowDescriptor {
            row_id: (start + row) as u64,
            source_kind,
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
        H as u32,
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
    #[test]
    fn hy4_graph_boundary_uses_event_cycles_without_host_drain() {
        let source = include_str!("execution.rs")
            .split("\n#[cfg(test)]\nmod tests")
            .next()
            .unwrap();
        assert!(
            source.contains("EventCycles::new("),
            "Hy4 must construct shared EventCycles across coordinator rank streams"
        );
        let begin = source
            .split("    fn begin_graph_cycle(")
            .nth(1)
            .unwrap()
            .split("    pub fn graph_completed(")
            .next()
            .unwrap();
        assert!(begin.contains("cycles.begin_persistent("));
        let completed = source
            .split("    pub fn graph_completed(")
            .nth(1)
            .unwrap()
            .split("    fn abandon_graph_cycle(")
            .next()
            .unwrap();
        assert!(completed.contains("cycles.complete()"));
        assert!(
            !completed.contains("self.drain()") && !completed.contains("observe_completed"),
            "Hy4 graph_completed must use EventCycles::complete without host drain or observe_completed"
        );
        let run = source
            .split("    pub fn run_units(")
            .nth(1)
            .unwrap()
            .split("    pub fn forward_golden(")
            .next()
            .unwrap();
        assert!(run.find("self.begin_graph_cycle()?").unwrap() < run.find("run_prefill_units(").unwrap());
        assert!(run.find("run_prefill_units(").unwrap() < run.find("self.graph_completed()").unwrap());
        assert!(run.contains("self.abandon_graph_cycle()"));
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
    fn tp1_spark_decode_uses_one_segment_per_layer() {
        let prod = include_str!("execution.rs").split("#[cfg(test)]").next().unwrap();
        let attn = prod.split("fn run_layer_attention(").nth(1).unwrap()
            .split("fn run_moe_frontend(").next().unwrap();
        let tp1_spark = attn.split("// Case 2A: TP1 Spark-routed layer").nth(1).unwrap()
            .split("// Case 2B: TP2 layer").next().unwrap();
        assert!(tp1_spark.contains("GraphSection::DsaSpark"));
        assert!(tp1_spark.contains("r.prepare_deferred_ffn_delta("));
        assert!(tp1_spark.contains("fused_prev_post"));
        assert!(tp1_spark.contains("Self::run_full_indexer_topk(r, fidx, batch, rows)?"));
        assert!(tp1_spark.contains("self.capture_draft_recall_rank(0, layer, batch)?"));
        assert!(tp1_spark.contains("batch.router_fused_layer = Some(layer)"));
        assert!(!tp1_spark.contains("GraphSection::DsaFullPre"));
        assert!(!tp1_spark.contains("GraphSection::DsaSharedPre"));
        assert!(!tp1_spark.contains("GraphSection::DsaAttnOut"));
        assert!(!tp1_spark.contains("GraphSection::SparkRouter"));

        let finish = prod.split("fn finish_ffn_combine_and_post(").nth(1).unwrap()
            .split("fn run_layer_local_ffn(").next().unwrap();
        assert!(finish.contains("if batch.can_defer_ffn {\n            batch.prev_ffn_deferred = Some(deferred_ffn);"));

        assert_eq!(
            super::super::graphs::tp1_spark_layer_sections(true, true),
            &[super::GraphSection::DsaSpark]
        );
        assert_eq!(
            super::super::graphs::tp1_spark_layer_sections(true, false),
            &[super::GraphSection::DsaSpark]
        );
    }

    #[test]
    fn tp2_spark_decode_eliminates_redundant_graph_boundaries_and_single_wave_barrier() {
        let prod = include_str!("execution.rs").split("#[cfg(test)]").next().unwrap();
        let frontend = prod.split("fn run_moe_frontend(").nth(1).unwrap()
            .split("fn run_spark_shared_ffn(").next().unwrap();
        let graphed_frontend = frontend.split("if batch.graphed {").nth(1).unwrap()
            .split("return Ok(());").next().unwrap();
        assert!(graphed_frontend.contains("r.shared_ffn(&p, gpus, wave_slot, rows, phase)?;"),
            "TP2 graphed SparkRouter must fuse rank-1 shared_ffn");

        let shared = prod.split("fn run_spark_shared_ffn(").nth(1).unwrap()
            .split("fn finish_ffn_combine_and_post(").next().unwrap();
        assert!(shared.contains("if batch.graphed && rank == 1"),
            "TP2 graphed run_spark_shared_ffn must skip rank 1 after SparkRouter fusion");
        assert!(!shared.contains("r.graphs.run("),
            "rank-0 shared_ffn must launch eagerly in the Spark RDMA shadow");

        let send = prod.split("fn send_experts(").nth(1).unwrap()
            .split("fn land_experts(").next().unwrap();
        assert!(send.contains("if self.engine.ranks.len() == 2 && !self.single_wave"),
            "single-wave decode must not emit the multi-wave DIRECT PEER_SLOT_ATTN barrier");
        assert!(!send.contains("self.engine.prefill_waves > 1"));

        let ctx_body = prod.split("fn run_dsa_context_split_body(").nth(1).unwrap()
            .split("fn capture_draft_recall_context_split(").next().unwrap();
        assert!(!ctx_body.contains("r.graphs.run("),
            "short ContextSplit DSA hops stay eager between PeerExchange/ContextExchange boundaries");
    }

    #[test]
    fn startup_prewarm_honors_graph_prewarm_and_records_expert_usage() {
        let prod = include_str!("execution.rs").split("#[cfg(test)]").next().unwrap();
        let prewarm = prod.split("pub fn prewarm_graphs(").nth(1).unwrap()
            .split("pub fn terminate(").next().unwrap();
        assert!(prewarm.contains("sites::startup(\n            super::graph_sites::spans(\"hy4.section\", false)"));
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
        assert!(target_row.contains("super::graphs::prewarm_base_table_width("));
        assert!(target_row.contains("self.all_ranks_reserve_exhausted()"));

        let serve = include_str!("serve.rs").split("#[cfg(test)]").next().unwrap();
        let buckets_at = serve.find("engine.configure_live_buckets(").unwrap();
        assert!(serve.find("engine.configure_graphs(&graph_policies)?;").unwrap() < buckets_at);
        let enable_at = serve.find("engine.enable_expert_usage();").unwrap();
        let prewarm_at = serve.find("engine.prewarm_graphs(prewarm_draft_depth)?;").unwrap();
        let release_at = serve.find("release_load_staging(&library)?;").unwrap();
        assert!(release_at < enable_at && enable_at < prewarm_at,
            "serve.rs must release load staging and enable expert usage before capture-only prewarm");
        assert!(buckets_at < prewarm_at, "buckets resolve before prewarm captures the rungs");
    }

    fn body<'s>(source: &'s str, start: &str, end: &str) -> &'s str {
        source.split(start).nth(1).unwrap().split(end).next().unwrap()
    }

    #[test]
    fn unqualified_auto_and_off_load_no_twin_and_keep_exact_sections() {
        let prod = include_str!("execution.rs").split("#[cfg(test)]").next().unwrap();
        // Twins, the live narrow and row copy bind only after the shared resolver returned a
        // width; the native live binder runs only inside its probe (`on` or a qualified `auto`).
        let configure = body(prod, "pub fn configure_live_buckets(", "pub fn bucket_rows(");
        let resolved = configure.find("let Some(width) = width else {\n            return Ok(());").unwrap();
        assert!(configure.contains("graph_reserve::BUCKETS_QUALIFIED"));
        // A bucketed charge never falls back to exact rows: it refuses before the exact exit.
        assert!(configure.find("ensure!(width.is_some() || !charged,").unwrap() < resolved);
        for bind in ["LivePrograms::load(", "f32_bf16_narrow()", "device_row_copy()", "self.live_width = Some(width)"] {
            assert!(configure.find(bind).unwrap() > resolved, "{bind} must follow the resolved width");
        }
        let probe = &configure[..resolved];
        assert!(probe.find("bind_live_target(").unwrap() > probe.find("|rungs| {").unwrap());
        assert_eq!(prod.matches("LivePrograms::load(").count(), 1);
        assert_eq!(prod.matches("live_width = Some(").count(), 1);
        let built = body(prod, "ranks.push(RankRuntime {", "});");
        assert!(built.contains("live: LivePrograms::default(),") && built.contains("narrow: None,")
            && built.contains("row_copy: None,"));
        // Without a width no batch buckets: exact keys, exact metadata, no header upload.
        let begin = body(prod, "    fn begin_batch(", "    fn bms_batch(");
        assert!(begin.contains(
            "let step_header = if graphed { live::header(self.live_width, rows, self.verifying)? } else { None };"));
        assert!(begin.contains(
            "let graph_rows = if bucketed { live::graph_rows(self.live_width, rows) } else { rows };"));
        assert!(begin.contains("step_header.as_ref().map_or(&[], |header| header.as_bytes())"));
        assert!(begin.contains("(0..=graph_rows).flat_map("));
        let pad = body(begin, "        if bucketed {\n", "        let header_bytes");
        assert!(pad.contains("live::pad_positions(") && pad.contains("live::pad_dsa_tables(")
            && pad.contains("pad_masked_lengths("));
        // Exact-row batches keep the fused local experts; only bucketed ones split them out.
        let local = body(prod, "    fn run_layer_local_ffn(", "    fn run_local_experts(");
        assert!(local.contains("if !bucketed {\n                        r.local_exl3(layer, gpus, wave_slot, rows, skip_routed)?;"));
        assert!(local.contains("if bucketed {\n                self.run_local_experts(layer, batch)?;"));
        let attn = body(prod, "    fn run_layer_attention(", "    fn run_moe_frontend(");
        assert!(attn.contains("let split_experts = bucketed && !is_dense;"));
        assert!(attn.contains("if !split_experts {\n                            r.local_exl3(layer, 1, wave_slot, rows, skip_routed)?;"));
        let experts = body(prod, "    fn run_local_experts(", "    fn record_expert_usage(");
        assert!(experts.contains("GraphKey::new(layer, rows, GraphSection::LocalExperts), None,"));
        assert!(experts.contains("let rows = batch.rows;"));
    }

    #[test]
    fn bucketed_sections_launch_only_live_routes() {
        let prod = include_str!("execution.rs").split("#[cfg(test)]").next().unwrap();
        let runtime = body(prod, "impl<'a> RankRuntime<'a> {", "/// Per-member gathered ContextSplit prefill plan");
        // Every program a section body launches goes through the rank's live set, which takes
        // the twin inside a header scope and refuses an exact fallback there.
        for name in ["fn attn_pre(", "fn dsa_attn(", "fn attn_out(", "fn post_attn_ihc(", "fn dense_ffn(",
            "fn moe_router(", "fn shared_ffn(", "fn finish_deferred_ffn_local("] {
            let f = runtime.split(name).nth(1).unwrap().split("\n    fn ").next().unwrap();
            let f = f.split("\n    #[allow").next().unwrap();
            for (at, _) in f.match_indices("self.programs.") {
                let operand = f[at..].split([',', ';', '\n']).next().unwrap();
                assert!(!operand.contains(".launch("), "{name} launches an exact program directly: {operand}");
            }
            assert!(f.contains("self.live.launch("), "{name}");
        }
        let router = body(runtime, "fn moe_router(", "fn shared_ffn(");
        assert!(router.contains("router_select_live(") && router.contains("copy_rows_live_async("));
        let reduce = body(runtime, "fn reduce_f32_to_bf16_local(", "fn prepare_deferred_ffn_delta(");
        assert!(reduce.contains("f32_add.launch_live(") && reduce.contains("egress_live(")
            && reduce.contains("narrow.launch_live("));
        let deferred = body(runtime, "fn prepare_deferred_ffn_delta(", "fn finish_deferred_ffn_local(");
        assert!(deferred.contains("bf16_add.launch_live("));
        let usage = runtime.split("fn record_expert_usage_local(").nth(1).unwrap();
        assert!(usage.contains("then_some(live_rows.cast::<i32>())"));
        let experts = body(runtime, "fn local_exl3(", "fn reduce_f32_to_bf16_local(");
        assert!(experts.contains("self.live.step_header().is_none()"));
        for helper in ["fn launch_proj_out(", "fn launch_proj_kv_a(", "fn launch_proj_split("] {
            let f = body(prod, helper, "\n}\n");
            assert!(f.contains("r.live.step_header()") && f.contains("r.live.launch("), "{helper}");
        }
        // Graphed sections enter through the header-scoped helper, never the bare bank.
        for (start, end) in [("    fn run_layer_attention(", "    fn run_moe_frontend("),
            ("    fn run_moe_frontend(", "    fn run_spark_shared_ffn("),
            ("    fn run_layer_local_ffn(", "    fn record_expert_usage(")] {
            let f = body(prod, start, end);
            assert!(!f.contains("r.graphs.run(") && f.contains("r.section("), "{start}");
        }
    }

    #[test]
    fn padded_candidate_lengths_keep_live_rows_and_zero_the_tail() -> anyhow::Result<()> {
        let mut lengths: Vec<u8> = [7_i32, 2048].into_iter().flat_map(i32::to_le_bytes).collect();
        super::pad_masked_lengths(2, 4, &mut lengths)?;
        let rows: Vec<i32> = lengths.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect();
        assert_eq!(rows, [7, 2048, 0, 0]);
        super::pad_masked_lengths(4, 4, &mut lengths)?;
        assert_eq!(lengths.len(), 16);
        assert!(super::pad_masked_lengths(5, 4, &mut lengths).is_err());
        assert!(super::pad_masked_lengths(3, 4, &mut vec![0; 8]).is_err());
        Ok(())
    }

    #[test]
    fn rank0_wave_wire_in_builds_request_plane_across_standard_and_odd_rows() -> anyhow::Result<()> {
        use super::{RequestPlane, WaveScratchLayout};
        use cuteafd_ffi::CuteafdDeviceBuffer;
        use cuteafd_loader_hy4::families::hy4::{Hy4Config, Hy4IndexerKind, IndexCacheSchedule};
        use std::ffi::c_void;

        let kinds: Vec<Hy4IndexerKind> = (0..78)
            .map(|i| {
                if i == 0 || (i >= 1 && (i - 1) % 4 == 0) {
                    Hy4IndexerKind::Full
                } else {
                    Hy4IndexerKind::Shared
                }
            })
            .collect();
        let cfg = Hy4Config {
            vocab_size: 120_832,
            hidden: 6144,
            layers: 78,
            intermediate: 18_432,
            max_position: 1_048_576,
            rms_norm_eps: 1e-5,
            qa_kva_eps: 1e-6,
            hc_mult: 4,
            hc_eps: 1e-6,
            hc_magnitude: 2.0,
            heads: 64,
            q_lora_rank: 2048,
            kv_lora_rank: 512,
            qk_nope_dim: 192,
            qk_rope_dim: 64,
            v_head_dim: 256,
            rope_theta: 10_000_000.0,
            indexer_heads: 32,
            indexer_head_dim: 128,
            indexer_topk: 2048,
            index_cache: IndexCacheSchedule::from_kinds(kinds)?,
            dense_layer: (0..78).map(|i| i == 0).collect(),
            experts: 256,
            topk: 8,
            moe_intermediate: 2048,
            shared_experts: 1,
            n_group: 1,
            topk_group: 1,
            norm_topk_prob: true,
            routed_scaling_factor: 2.827,
            swiglu_limit: 10.0,
            image_token_id: 120_120,
            video_token_id: 120_124,
            eos: vec![120_025],
        };
        let base = 0x1000_0000usize;
        for (tp, ctx) in [(1usize, false), (2, false), (2, true)] {
            for max_rows in [1usize, 3, 7, 64, 65, 127, 128, 1023, 2048, 2751, 2752, 2753, 4095, 4096] {
                let layout = WaveScratchLayout::new_with_context(&cfg, 0, 0, tp, max_rows, 16, 1, ctx)?;
                let wire = layout.arena.view("wire_in").expect("rank-0 wave wire_in");
                let alloc = CuteafdDeviceBuffer {
                    ptr: base as *mut c_void,
                    bytes: layout.arena.bytes(),
                    device_id: 0,
                    flags: 0,
                };
                let plane_buf = CuteafdDeviceBuffer {
                    ptr: (base + wire.offset()) as *mut c_void,
                    bytes: wire.bytes(),
                    device_id: 0,
                    flags: 0,
                };
                // SAFETY: synthetic aligned addresses; RequestPlane::new checks page containment only.
                let plane = unsafe { RequestPlane::new(plane_buf, alloc)? };
                assert_eq!(plane.buffer().ptr as usize, base + wire.offset());
                assert_eq!(plane.buffer().bytes, max_rows * 6336);
            }
        }
        Ok(())
    }

    #[test]
    fn prefill_sends_from_wave_request_plane_while_decode_stays_staged() {
        let prod = include_str!("execution.rs").split("#[cfg(test)]").next().unwrap();
        let hook = body(prod, "fn send_experts(", "fn land_experts(");
        assert!(
            hook.contains("let plane = (self.kind == ExpertV2SourceKind::Prefill).then_some(wire_in_plane);"),
            "Hy4 send_experts must gate RequestPlane strictly on ExpertV2SourceKind::Prefill"
        );
        let router = hook.find("run_moe_frontend(layer, batch, false)").unwrap();
        let send_from = hook.find("waves.send_from(").unwrap();
        let send_staged = hook.find("waves.send(").unwrap();
        let shared = hook.find("run_spark_shared_ffn(layer, batch)").unwrap();
        assert!(router < send_from && send_from < send_staged && send_staged < shared);
        assert!(hook.contains("let wave = &r0.waves[batch.wave_slot];"));
        assert!(!hook.contains("r0.shared.wire_in"));
    }

    #[test]
    fn spark_drops_before_ranks_and_terminate_enforces_fatal_spark_release() {
        let prod = include_str!("execution.rs").split("#[cfg(test)]").next().unwrap();
        let engine_struct = body(prod, "pub struct Hy4Engine<'a> {", "impl<'a> Hy4Engine<'a> {");
        let spark_at = engine_struct.find("spark: Option<SparkLink<'a>>,").unwrap();
        let ranks_at = engine_struct.find("ranks: Vec<RankRuntime<'a>>,").unwrap();
        assert!(spark_at < ranks_at, "Hy4Engine must drop spark before ranks");

        let drop_impl = body(prod, "impl Drop for Hy4Engine<'_> {", "fn build_hy4_spark_request(");
        assert!(drop_impl.contains("self.terminate();"));

        let terminate = body(prod, "pub fn terminate(&mut self) {", "pub fn require_live(&self)");
        assert!(!terminate.contains("let _ = spark.terminal_quiesce"));
        assert!(!terminate.contains("let _ = spark.terminal_drain_copies"));
        assert!(!terminate.contains("let _ = spark.terminal_release"));
        let quiesce = terminate.find("spark.terminal_quiesce()").unwrap();
        let drain = terminate.find("let drained = self.drain();").unwrap();
        let copies = terminate.find("spark.terminal_drain_copies()?").unwrap();
        let release = terminate.find("spark.terminal_release()?").unwrap();
        let fatal = terminate.find("fatal_drain(spark_release, \"Hy4 Spark terminal release\")").unwrap();
        let take_drop = terminate.find("drop(self.spark.take());").unwrap();
        assert!(quiesce < drain && drain < copies && copies < release && release < fatal && fatal < take_drop);
    }

}
