//! Device [`Execution`] for NemoChonk on 1× or balanced 2× RTX coordinator GPUs:
//! - Prefill units run eagerly on the lane stream via `shared::prefill_pipeline::run_prefill_units`.
//! - Decode / speculative verify run row-count-independent decode kernels at `DECODE_ROWS`
//!   capacity (`request_ids[i] = i`, power-of-two `decode_page_stride`), guaranteeing
//!   100% bitwise `spec == decode` invariance on both 1× and 2× RTX!
//! - Speculative verify leaves committed Rank-3 GDP `(S, conv)` immutable while writing
//!   `replay`; `accept` validates `[3, sequences]` via `shared::qwen::validate_commit_table`
//!   and launches `NemoChonkGdpCommit` across all GDP layers on every rank.
//! - On 2× RTX (`ranks == 2`), all cross-GPU sync and reductions use device-driven P2P
//!   (`PeerExchange`, zero NCCL): embedding on GPU 0, 50/50 split GDP/Dense/Shared/Onboarded
//!   MXFP4 experts reduced in deterministic `rank0 + rank1` FP32 order, alternating whole-layer
//!   DSA (`dsa_owner`, zero KV replication), Spark RDMA on GPU 0 overlapped with split shared
//!   experts, and LM head + native 3-step MTP on GPU 1 (`head_rank`).
use super::{
    experts::{PartialExpertCache, RoutedExperts, SparkWave},
    graphs::{self, JoinedGraphs},
    layers::{
        carve_ffn_stage, check_dsa_indexer_reuse, init_wide_residual, reduce_f32_to_bf16,
        reduce_f32_to_bf16_for, upload_rotated_inputs, DsaBatch, DsaSegment, GdpBatch,
        PendingSpark, StepCtx,
    },
    mtp::{Catchup, MtpPages, NemoChonkMtp, Propose, Source, Target, TargetEmbed, TargetHead},
    options::Resolved,
    plan::{
        prefill_start, JoinOp, LocalOp, PeerPayload, PeerSlot, PrefillStart, Section, StepChunk, StepPlan,
    },
    prefix::Placement,
    programs::{self, MtpPrograms, PhasePrograms},
    scheduler::{Execution, Kept, PackedSegmentRef, Step, VerifyMode},
    split_head::{HeadInput, Side, SplitHead},
    state::{DsaBank, GdpBank},
    weights::RankWeights,
    workspace::{self, Workspace},
};
use crate::shared::experts::cache::{OnlineCacheTelemetry, OnlineStepDriver};
use crate::shared::speculation::nextn::Execution as NextnExecution;
use crate::shared::{
    decode_graph::{self, census::LaunchCoverage, device::Cycle, DecodeGraphState},
    distributed_head::HalfHeads,
    memory::{
        device::{copy_device_ordered, Allocation, Stream},
        Tag,
    },
    peer_split::{drain_all, finish_all, publish_all, PeerExchange, RankDevice, TerminalOwner},
    prefill_pipeline::{FfnRoute, Unit},
    prefix::view,
    qwen::validate_commit_table,
    token_io::{DeviceLogits, TokenSelector},
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_engine::media::{MediaChunk, RequestMedia};
use cuteafd_ffi::{
    expert_usage::UsagePhase,
    nemochonk::{GdpCommitBatch, NemoChonkGdpCommit, NemoChonkMqaMode},
    programs::Programs,
    CuteafdDeviceBuffer as Buffer, NativeLibrary,
};
use cuteafd_loader_nemochonk::families::nemochonk::{
    cache::{self, GdpLayout, PAGE_ROWS},
    config::{BlockFfn, BlockMixer, NemoChonkConfig},
    weights::{head_owner, head_rank, splits_head_with},
    workspace::{self as loader_ws, Phase, RankStep},
};
use cuteafd_loader_placement::{
    placement::graph_reserve,
    serving_capacity::decode_graph_key::decode_page_stride,
};
use cuteafd_transport::ExpertV2SourceKind;
use std::{ops::Range, rc::Rc};

mod bms;

const PAGE: usize = PAGE_ROWS as usize;

/// Everything startup mounts for one coordinator rank.
pub struct Mount<'a> {
    pub programs: &'a Programs<'a>,
    pub weights: RankWeights<'a>,
    pub gdp: Rc<GdpBank<'a>>,
    pub dsa: Rc<DsaBank<'a>>,
    pub stream: Rc<Stream<'a>>,
    /// The graph reserve resolved by placement admission for this rank.
    pub graph_reserve: graph_reserve::Resolved,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct UnitSegmentLayout {
    first: usize,
    rows: usize,
    page_table_offset: usize,
    table_width: usize,
}

struct UnitState {
    /// From attention to the immediately following send hook, in this unit's slot.
    early: Option<Ticket>,
    staged: Option<bms::Batch>,
    rows: usize,
    pages: usize,
    /// Empty for singleton prefill units (uses `ws.plane("page_table")`);
    /// non-empty for packed prefill units (each segment reads from `decode_ws.plane("page_table")`).
    segments: Vec<UnitSegmentLayout>,
}

/// Pack multiple sequences' 1D page tables contiguously into a flat `i32` array,
/// returning `(packed_entries, per_sequence_entry_offsets)`.
pub fn encode_packed_page_tables(
    sequences: &[(&[u32], usize)],
    max_entries: usize,
) -> Result<(Vec<i32>, Vec<usize>)> {
    ensure!(!sequences.is_empty(), "NemoChonk packed page tables without sequences");
    let mut table = Vec::new();
    let mut offsets = Vec::with_capacity(sequences.len());
    for &(pages, end) in sequences {
        let used = end.div_ceil(PAGE);
        ensure!(
            used > 0 && used <= pages.len(),
            "NemoChonk packed page table end {end} ({used} pages) exceeds {} admitted pages",
            pages.len()
        );
        let offset = table.len();
        ensure!(
            offset
                .checked_add(used)
                .is_some_and(|total| total <= max_entries),
            "NemoChonk packed page tables ({offset} + {used}) exceed admitted capacity {max_entries}"
        );
        offsets.push(offset);
        for &p in &pages[..used] {
            table.push(i32::try_from(p)?);
        }
    }
    Ok((table, offsets))
}

/// Host step tables encoded and uploaded into `Workspace` before each prefill unit or decode step.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Tables {
    pub gdp_slots: Vec<i32>,
    pub gdp_first: Vec<i32>,
    pub dsa_slots: Vec<i64>,
    pub request_ids: Vec<i32>,
    pub page_table: Vec<i32>,
    pub table_batch: usize,
    pub table_width: usize,
    pub table_stride: usize,
    pub seqlens: Vec<i32>,
    pub fresh: Vec<usize>,
}

impl Tables {
    /// Single-sequence prefill unit tables (`table_batch = 1`, 1D `page_table[used]`, `table_stride = 0`,
    /// per-row causal `seqlens = [start + 1 ..= start + rows]`).
    pub fn prefill(slot: usize, start: usize, pages: &[u32], rows: usize) -> Result<Self> {
        ensure!(rows > 0, "NemoChonk prefill unit without rows");
        let end = start.checked_add(rows).context("NemoChonk prefill frontier overflow")?;
        let used = end.div_ceil(PAGE);
        ensure!(
            used <= pages.len(),
            "NemoChonk prefill {start}..{end} exceeds {} admitted pages",
            pages.len()
        );
        let mut t = Self {
            table_batch: 1,
            table_width: used,
            table_stride: 0,
            ..Self::default()
        };
        let slot_i32 = i32::try_from(slot)?;
        for pos in start..end {
            t.gdp_slots.push(slot_i32);
            t.gdp_first.push(0);
            t.dsa_slots
                .push(i64::from(pages[pos / PAGE]) * PAGE as i64 + (pos % PAGE) as i64);
            t.request_ids.push(0);
            t.seqlens.push(i32::try_from(pos + 1)?);
        }
        for &p in &pages[..used] {
            t.page_table.push(i32::try_from(p)?);
        }
        if start == 0 {
            t.fresh.push(slot);
        }
        Ok(t)
    }

    /// Packed multi-sequence prefill unit tables: each segment gets its own contiguous
    /// `gdp_slots` & `gdp_first` (starting row inside the unit), per-row 64-bit `dsa_slots`,
    /// zero `request_ids` (each segment runs `sparse_mqa` with `table_batch = 1`), and
    /// per-row causal `seqlens = pos + 1`. Per-sequence 1D page tables live in
    /// `decode_ws.plane("page_table")` uploaded once before `run_prefill_units`.
    pub fn prefill_packed(segments: &[PackedSegmentRef<'_>]) -> Result<Self> {
        ensure!(!segments.is_empty(), "NemoChonk packed prefill unit without segments");
        let mut t = Self {
            table_batch: 1,
            table_width: 0,
            table_stride: 0,
            ..Self::default()
        };
        for seg in segments {
            ensure!(seg.rows > 0, "NemoChonk packed prefill segment without rows");
            let end = seg
                .start
                .checked_add(seg.rows)
                .context("NemoChonk packed prefill frontier overflow")?;
            let used = end.div_ceil(PAGE);
            ensure!(
                used <= seg.pages.len(),
                "NemoChonk packed prefill {}..{end} exceeds {} admitted pages",
                seg.start,
                seg.pages.len()
            );
            let first = i32::try_from(t.gdp_slots.len())?;
            let slot_i32 = i32::try_from(seg.slot)?;
            for pos in seg.start..end {
                t.gdp_slots.push(slot_i32);
                t.gdp_first.push(first);
                t.dsa_slots
                    .push(i64::from(seg.pages[pos / PAGE]) * PAGE as i64 + (pos % PAGE) as i64);
                t.request_ids.push(0);
                t.seqlens.push(i32::try_from(pos + 1)?);
            }
            if seg.start == 0 {
                t.fresh.push(seg.slot);
            }
        }
        Ok(t)
    }

    /// Decode / verify tables: EVERY row is its own DSA entry (`request_ids[i] = i`,
    /// `seqlens[i] = pos + 1`, 2D `page_table[rows, width]` at power-of-two `decode_page_stride`),
    /// while rows of the same sequence share `gdp_first` so speculative verify chains step
    /// sequentially over immutable committed GDP state.
    pub fn decode(
        sequences: &[(usize, usize, &[u32], usize)],
        pool_pages: usize,
        table_pages: usize,
    ) -> Result<Self> {
        ensure!(!sequences.is_empty(), "NemoChonk decode step without sequences");
        let mut t = Self::default();
        let mut entries: Vec<&[u32]> = Vec::new();
        let mut longest = 1usize;
        for &(slot, start, pages, rows) in sequences {
            ensure!(rows > 0, "NemoChonk decode sequence without rows");
            let end = start.checked_add(rows).context("NemoChonk decode frontier overflow")?;
            let max_used = end.div_ceil(PAGE);
            ensure!(
                max_used <= pages.len(),
                "NemoChonk decode {start}..{end} exceeds {} admitted pages",
                pages.len()
            );
            let first = i32::try_from(t.gdp_slots.len())?;
            let slot_i32 = i32::try_from(slot)?;
            for pos in start..end {
                let row_idx = i32::try_from(t.request_ids.len())?;
                let used = (pos + 1).div_ceil(PAGE);
                t.gdp_slots.push(slot_i32);
                t.gdp_first.push(first);
                t.dsa_slots
                    .push(i64::from(pages[pos / PAGE]) * PAGE as i64 + (pos % PAGE) as i64);
                t.request_ids.push(row_idx);
                t.seqlens.push(i32::try_from(pos + 1)?);
                entries.push(&pages[..used]);
                longest = longest.max(used);
            }
            if start == 0 {
                t.fresh.push(slot);
            }
        }
        let width = decode_page_stride(longest, pool_pages, table_pages);
        ensure!(
            width >= longest,
            "NemoChonk decode of {longest} pages exceeds its {width}-page table"
        );
        t.table_batch = entries.len();
        t.table_width = width;
        t.table_stride = width;
        for pages in entries {
            for &p in pages {
                t.page_table.push(i32::try_from(p)?);
            }
            t.page_table.extend(std::iter::repeat_n(0, width - pages.len()));
        }
        Ok(t)
    }

    pub fn rows(&self) -> usize {
        self.gdp_slots.len()
    }

    pub(super) fn encoded(&self) -> [(&'static str, Vec<u8>); 6] {
        let i32s = |v: &[i32]| le_bytes(v, i32::to_le_bytes);
        let i64s = |v: &[i64]| le_bytes(v, i64::to_le_bytes);
        [
            ("gdp.slots", i32s(&self.gdp_slots)),
            ("gdp.first", i32s(&self.gdp_first)),
            ("dsa.slots", i64s(&self.dsa_slots)),
            ("request_ids", i32s(&self.request_ids)),
            ("page_table", i32s(&self.page_table)),
            ("seqlens", i32s(&self.seqlens)),
        ]
    }
}

fn le_bytes<T: Copy, const N: usize>(values: &[T], encode: impl Fn(T) -> [u8; N]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * N);
    for &value in values {
        out.extend_from_slice(&encode(value));
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Terminal {
    Live,
    Retiring,
    Drained,
    Failed(String),
}

impl Terminal {
    fn retire(&mut self) -> Option<Result<()>> {
        match self {
            Self::Live => {
                *self = Self::Retiring;
                None
            }
            Self::Drained => Some(Ok(())),
            Self::Retiring => Some(Err(anyhow::anyhow!(
                "NemoChonk terminal teardown did not complete"
            ))),
            Self::Failed(error) => Some(Err(anyhow::anyhow!(
                "NemoChonk terminal teardown failed: {error}"
            ))),
        }
    }

    fn finish(&mut self, result: Result<()>) -> Result<()> {
        *self = match &result {
            Ok(()) => Self::Drained,
            Err(error) => Self::Failed(format!("{error:#}")),
        };
        result
    }
}

struct Rank<'a> {
    stream: Rc<Stream<'a>>,
    sm_count: usize,
    weights: RankWeights<'a>,
    decode: PhasePrograms<'a>,
    prefill: PhasePrograms<'a>,
    commit: Option<NemoChonkGdpCommit<'a>>,
    gdp: Rc<GdpBank<'a>>,
    dsa: Rc<DsaBank<'a>>,
    bms_decode: Option<super::bms::TargetDecode<'a>>,
    decode_ws: Workspace<'a>,
    units: Vec<Workspace<'a>>,
    gdp_scratch: Allocation<'a>,
}

impl<'a> Rank<'a> {
    fn ws(&self, decode: bool, unit_slot: usize) -> &Workspace<'a> {
        if decode {
            &self.decode_ws
        } else {
            &self.units[unit_slot]
        }
    }

    fn phase(&self, decode: bool) -> &PhasePrograms<'a> {
        if decode {
            &self.decode
        } else {
            &self.prefill
        }
    }
}

/// Optional per-block hook invoked on the head lane stream after each trunk block finishes
/// (used strictly by offline golden bisection; `None` during all serving).
pub type BlockDumpHook<'h> = &'h mut dyn FnMut(usize, Buffer, usize) -> Result<()>;

/// In-flight Spark prefill ticket binding one unit slot and block to its `SparkWave`.
pub struct Ticket {
    slot: usize,
    block_idx: usize,
    wave: SparkWave,
}

enum PendingAcceptance {
    // Ordinary decode updates GDP in place. Wait for the scheduler's
    // cancellation decision before sealing a completed target page.
    Decode(bms::Batch),
    Verify { rows: usize, staged: Option<bms::Batch> },
}

pub struct NemoChonkExecution<'a> {
    /// Declared FIRST so graph executables drain and destroy before captured weights, experts,
    /// workspaces, and KV/state banks drop.
    graphs: Option<JoinedGraphs<'a>>,
    experts: RoutedExperts<'a>,
    cfg: NemoChonkConfig,
    resolved: Resolved,
    library: &'a NativeLibrary,
    ranks: Vec<Rank<'a>>,
    peer: Option<PeerExchange<'a>>,
    step_plan: StepPlan,
    logits: Allocation<'a>,
    /// Both cards' workspaces of a split head.
    halves: Option<HalfHeads<'a>>,
    selector_owners: Vec<cuteafd_loader_placement::placement::planner::Allocation>,
    mtp: Option<NemoChonkMtp<'a>>,
    unit_state: Vec<Option<UnitState>>,
    packed_bms: Option<bms::Packed>,
    verified: Option<PendingAcceptance>,
    graph_active: bool,
    terminal: Terminal,
}

/// Startup page-table strides warmed for DSA & MTP (`[64, 128]` -> `1..=8,192` tokens on full
/// pools, or `[64, cap]` / `[cap]` on smaller caps). Under `GRAPH_PREWARM=on`, `prewarm_graphs`
/// seals the bank after warming these widths so wider contexts (`> 8,192` tokens, e.g. stride `256`
/// or a non-power-of-two cap `> 128`) execute DSA/MTP eagerly with zero steady-state captures.
pub(super) fn warm_widths(pool: usize, table: usize) -> Vec<usize> {
    let cap = pool.min(table).max(1);
    let w0 = decode_page_stride(1, pool, table);
    let w1 = decode_page_stride(w0.saturating_add(1).min(cap), pool, table);
    if w1 > w0 {
        vec![w0, w1]
    } else {
        vec![w0]
    }
}

/// All verify row counts reachable under `shared::qwen::scheduler::exact_row_shape`:
/// `{1..=slots} ∪ {1..=8} ∪ {multiples of 4 in 8..=cap}`.
pub(super) fn verify_warm_rows(slots: usize, capacity: usize, mtp: usize) -> Vec<usize> {
    let limit = capacity.min(slots.saturating_mul(mtp + 1)).max(1);
    (1..=limit)
        .filter(|&r| r <= slots || r <= 8 || r % 4 == 0)
        .collect()
}

/// The head pass over both cards when `halves` are mounted ([`splits_head_with`]).
fn split_head<'r, 'a>(
    halves: Option<&'r HalfHeads<'a>>,
    ranks: &'r [Rank<'a>],
    peer: Option<&'r PeerExchange<'a>>,
    decode_lane: usize,
    logits: Buffer,
    graphs: Option<&'r JoinedGraphs<'a>>,
) -> Result<Option<SplitHead<'r, 'a>>> {
    let Some(heads) = halves else { return Ok(None) };
    Ok(Some(SplitHead {
        heads,
        peer: peer.context("NemoChonk split head without PeerExchange")?,
        slots: [
            NemoChonkExecution::attn_slot(decode_lane),
            NemoChonkExecution::ffn_slot(decode_lane),
        ],
        sides: [0, 1].map(|rank| Side {
            device: ranks[rank].stream.device,
            stream: ranks[rank].stream.raw,
            phase: &ranks[rank].decode,
            weights: &ranks[rank].weights,
            ws: &ranks[rank].decode_ws,
        }),
        logits,
        graphs,
    }))
}

#[allow(clippy::too_many_arguments)]
fn build_target<'r, 'a>(
    cfg: &NemoChonkConfig,
    library: &'a NativeLibrary,
    ranks: &'r [Rank<'a>],
    peer: Option<&'r PeerExchange<'a>>,
    decode_lane: usize,
    halves: Option<&'r HalfHeads<'a>>,
    logits: Buffer,
    graphs: Option<&'r JoinedGraphs<'a>>,
) -> Result<Target<'r, 'a>> {
    let head = head_rank(ranks.len());
    let embedding = ranks[0]
        .weights
        .embedding
        .as_ref()
        .context("NemoChonk MTP requires tok_embeddings on rank 0")?;
    let embed = match peer {
        None => TargetEmbed::Local(embedding),
        Some(peer) => TargetEmbed::Peer {
            rank0_device: ranks[0].stream.device,
            rank0_stream: ranks[0].stream.raw,
            rank0_ws: &ranks[0].decode_ws,
            embedding,
            peer,
            attn_slot: NemoChonkExecution::attn_slot(decode_lane),
            ffn_slot: NemoChonkExecution::ffn_slot(decode_lane),
        },
    };
    Ok(Target {
        library,
        head_rank: head,
        decode_phase: &ranks[head].decode,
        target_weights: &ranks[head].weights,
        embedding: embed,
        head: match split_head(halves, ranks, peer, decode_lane, logits, graphs)? {
            Some(split) => TargetHead::Split(split),
            None => TargetHead::Whole { weight: ranks[head].weights.head()?, logits },
        },
        vocab: cfg.vocab_size,
        verify: ranks[head].decode_ws.plane("x")?,
        sm_count: ranks[head].sm_count,
        graphs,
    })
}

impl<'a> NemoChonkExecution<'a> {
    const fn attn_slot(lane: usize) -> usize {
        lane * 2
    }

    const fn ffn_slot(lane: usize) -> usize {
        lane * 2 + 1
    }

    fn head_rank(&self) -> usize {
        head_rank(self.ranks.len())
    }

    fn decode_lane(&self) -> usize {
        self.ranks[0].units.len()
    }

    pub fn new(
        cfg: &NemoChonkConfig,
        resolved: &Resolved,
        mounts: Vec<Mount<'a>>,
        mut experts: RoutedExperts<'a>,
        selector_owners: Vec<cuteafd_loader_placement::placement::planner::Allocation>,
    ) -> Result<Self> {
        let bms = resolved.kv.dsa.bms_layout().is_some();
        let num_ranks = resolved.ranks();
        ensure!(
            matches!(num_ranks, 1 | 2) && mounts.len() == num_ranks,
            "NemoChonk execution expects 1 or 2 coordinator ranks (got {} mounts for {num_ranks} ranks)",
            mounts.len()
        );
        if bms {
            ensure!(!resolved.decode_graphs, "BMS target requires eager execution");
            ensure!(
                resolved.decode_rows == cuteafd_ffi::nemochonk::DECODE_ROWS,
                "BMS target requires fixed decode capacity"
            );
            // One decode table is uploaded to every rank. Its bounds must be
            // valid for all writers before the first rank submits any work.
            let pool = mounts[0].dsa.layout().pages();
            for mount in &mounts {
                let open = mount.dsa.open.as_ref().context("missing BMS staging")?;
                ensure!(
                    mount.dsa.layout().pages() == pool
                        && open.layout.slots >= resolved.concurrency
                        && mount.gdp.layout().slots() >= resolved.concurrency,
                    "BMS rank cannot address the common decode table"
                );
            }
        }
        let moe_sublayers: Vec<usize> = cfg
            .moe_blocks()
            .into_iter()
            .map(|b| cfg.blocks[b].mixer_sublayer)
            .collect();
        experts.validate_trunk(&moe_sublayers)?;

        let library = mounts[0].stream.device.library;
        let geom = programs::geometry(cfg, num_ranks)?;
        let decode_rows = resolved.decode_rows;
        let unit_rows = usize::try_from(resolved.prefill.unit_rows)?;
        let waves = usize::try_from(resolved.prefill.waves)?;
        let reserves: Vec<graph_reserve::Resolved> =
            mounts.iter().map(|m| m.graph_reserve).collect();
        let graph_state = DecodeGraphState::effective(resolved.decode_graphs, reserves.iter().copied());
        let head_is_trellis = mounts[head_rank(num_ranks)]
            .weights
            .head_trellis_index()
            .is_some();
        let split = splits_head_with(cfg, num_ranks, resolved.core_mode, head_is_trellis);
        let step_plan = StepPlan::build_with_partial(
            cfg,
            num_ranks,
            split,
            |sublayer| experts.has_trunk(sublayer),
            |sublayer| experts.partial_layer_state(sublayer).is_some(),
        )?;

        let body_rows = unit_rows.max(decode_rows);
        let mut ranks = Vec::with_capacity(num_ranks);
        for (rank_idx, mount) in mounts.into_iter().enumerate() {
            let Mount {
                programs,
                weights,
                gdp,
                dsa,
                stream,
                graph_reserve: _,
            } = mount;
            weights.validate_trunk(cfg, num_ranks)?;
            let device = stream.device;
            let sm_count = device.run(|| library.sm_count())? as usize;
            let drafter = gdp.commit_operands().is_ok();
            let (decode, prefill, commit) = device.run(|| {
                let dense_a8_decode = resolved.core_mode.is_fitq2_native()
                    && resolved.fitq_decode.core
                        == cuteafd_loader_placement::plan::fitq_decode::Policy::Int8;
                let trellis = resolved
                    .core_mode
                    .is_trellis()
                    .then(|| {
                        programs::TrellisPrograms::bind_trunk(
                            rank_idx,
                            device,
                            programs,
                            cfg,
                            &weights,
                            body_rows,
                            decode_rows,
                            dense_a8_decode,
                            resolved.dense_a8_prefill,
                        )
                        .map(Rc::new)
                    })
                    .transpose()?;
                let decode = PhasePrograms::bind(
                    programs,
                    cfg,
                    geom,
                    resolved,
                    &weights,
                    trellis.clone(),
                    NemoChonkMqaMode::Decode,
                )?;
                let prefill = PhasePrograms::bind(
                    programs,
                    cfg,
                    geom,
                    resolved,
                    &weights,
                    trellis,
                    NemoChonkMqaMode::Prefill,
                )?;
                let commit = drafter
                    .then(|| programs::bind_gdp_commit(programs, cfg, geom, &decode.gdp_core, decode_rows))
                    .transpose()?;
                Ok((decode, prefill, commit))
            })?;

            let step = RankStep {
                cfg,
                gdp: GdpLayout::new(cfg, num_ranks)?,
                ranks: num_ranks as u64,
                has_dsa: dsa.layout().owned_kv_blocks().next().is_some(),
                context: resolved.context as u64,
                drafter,
            };
            let decode_ws =
                Workspace::allocate(device, rank_idx, "decode", &step, Phase::Decode, decode_rows)?;
            let units = (0..waves)
                .map(|w| {
                    Workspace::allocate(
                        device,
                        rank_idx,
                        &format!("unit.{w}"),
                        &step,
                        Phase::Prefill,
                        unit_rows,
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            for (name, needed) in decode.scratch_needs() {
                decode_ws.require_scratch(name, needed)?;
            }
            for (name, needed) in prefill.scratch_needs() {
                for unit in &units {
                    unit.require_scratch(name, needed)?;
                }
            }
            let gdp_scratch = workspace::gdp_scratch(
                device,
                rank_idx,
                &step,
                decode_rows,
                decode.gdp_core.layout.scratch_bytes,
            )?;
            device.run(|| {
                for ws in std::iter::once(&decode_ws).chain(&units) {
                    // SAFETY: lane stream is live and idle on this device.
                    unsafe { ws.reserve_uploads(library, stream.raw)? };
                }
                Ok(())
            })?;

            ensure!(dsa.layout().kv_layout() == resolved.kv.dsa, "target KV layout mismatch");
            let bms_decode = if bms {
                let target = super::bms::TargetDecode::bind(
                    dsa.clone(), stream.clone(), cfg, programs, rank_idx, num_ranks,
                )?;
                target.check_workspace(&decode_ws, stream.raw)?;
                for unit in &units {
                    target.check_workspace(unit, stream.raw)?;
                }
                Some(target)
            } else {
                None
            };
            ensure!(
                decode.row_attention.is_none() == bms_decode.is_some()
                    && prefill.row_attention.is_none() == bms_decode.is_some(),
                "NemoChonk target requires exactly one DSA mode per rank"
            );
            ranks.push(Rank {
                bms_decode,
                stream,
                sm_count,
                weights,
                decode,
                prefill,
                commit,
                gdp,
                dsa,
                decode_ws,
                units,
                gdp_scratch,
            });
        }

        // Prime onboarded MXFP4 experts BEFORE any peer wait or CUDA graph capture so CUDA lazy
        // module initialization cannot synchronize behind a peer wait or fail stream capture.
        if experts.trunk.is_some() {
            let max_rows = unit_rows.max(decode_rows);
            let shared_w = (cfg.moe.expert_hidden_dim * cfg.moe.num_shared_experts) / num_ranks;
            if num_ranks == 1 {
                let rank = &ranks[0];
                let ws = if unit_rows >= decode_rows {
                    &rank.units[0]
                } else {
                    &rank.decode_ws
                };
                let stage = ws.plane("stage")?;
                rank.stream
                    .device
                    .run(|| library.cuda_zero_bytes(stage, stage.bytes))?;
                let st = carve_ffn_stage(ws, cfg, shared_w, max_rows)?;
                // SAFETY: startup stage plane is zeroed and admitted for `max_rows` on an idle stream.
                unsafe { experts.prime_trunk_whole(st[2], st[5], st[6], rank.stream.raw)? };
            } else {
                let mut prime_args: Vec<(Buffer, Buffer, Buffer, *mut std::ffi::c_void)> =
                    Vec::with_capacity(2);
                for rank in &ranks {
                    let ws = if unit_rows >= decode_rows {
                        &rank.units[0]
                    } else {
                        &rank.decode_ws
                    };
                    let stage = ws.plane("stage")?;
                    rank.stream
                        .device
                        .run(|| library.cuda_zero_bytes(stage, stage.bytes))?;
                    let st = carve_ffn_stage(ws, cfg, shared_w, max_rows)?;
                    prime_args.push((st[2], st[5], st[6], rank.stream.raw));
                }
                let pair: [(Buffer, Buffer, Buffer, *mut std::ffi::c_void); 2] = prime_args
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("expected 2 ranks for TP2 expert priming"))?;
                // SAFETY: startup stage planes are zeroed, admitted for max_rows, and streams have no waits.
                unsafe { experts.prime_trunk_tp2(pair)? };
            }
        }

        let peer = if num_ranks == 2 {
            let slots = usize::try_from(loader_ws::peer_slots(waves as u64))?;
            let slot_bytes = unit_rows
                .max(decode_rows)
                .checked_mul(cfg.dim)
                .and_then(|n| n.checked_mul(4))
                .context("NemoChonk TP2 peer slot bytes overflow")?;
            let decode_lane_bytes = decode_rows
                .checked_mul(cfg.dim)
                .and_then(|n| n.checked_mul(4))
                .context("NemoChonk TP2 decode lane bytes overflow")?;
            let endpoints = [
                RankDevice {
                    device: ranks[0].stream.device.id,
                    stream: ranks[0].stream.raw,
                },
                RankDevice {
                    device: ranks[1].stream.device.id,
                    stream: ranks[1].stream.raw,
                },
            ];
            let exchange = ranks[0].stream.device.run(|| {
                PeerExchange::new_abortable_sized(
                    library,
                    endpoints,
                    &vec![slot_bytes; slots],
                    decode_lane_bytes,
                )
            })?;
            exchange.trace_identity("nemochonk.tp2");
            Some(exchange)
        } else {
            None
        };

        let devices: Vec<_> = ranks.iter().map(|r| r.stream.device).collect();
        let streams: Vec<_> = ranks.iter().map(|r| r.stream.raw).collect();
        let graphs = (graph_state == DecodeGraphState::Captured)
            .then(|| JoinedGraphs::new(&devices, &streams, reserves))
            .transpose()?;

        let head = head_rank(num_ranks);
        let logits = Allocation::new(
            ranks[head].stream.device,
            decode_rows * cfg.vocab_size * 4,
            Tag::workspace("nemochonk.head.logits"),
        )?;
        let halves = split
            .then(|| {
                let tag = |rank| {
                    Tag::workspace(cuteafd_ffi::memory_ledger::intern(&head_owner(rank, 2, "half")))
                };
                HalfHeads::new([devices[0], devices[1]], decode_rows, cfg.vocab_size, [tag(0), tag(1)])
            })
            .transpose()?;

        Ok(Self {
            graphs,
            experts,
            cfg: cfg.clone(),
            resolved: resolved.clone(),
            library,
            ranks,
            peer,
            step_plan,
            logits,
            halves,
            selector_owners,
            mtp: None,
            unit_state: (0..waves).map(|_| None).collect(),
            packed_bms: None,
            verified: None,
            graph_active: false,
            terminal: Terminal::Live,
        })
    }

    pub fn mount_mtp(
        &mut self,
        programs: &'a Programs<'a>,
        weights: RankWeights<'a>,
        pages: Rc<MtpPages<'a>>,
    ) -> Result<()> {
        let head = self.head_rank();
        ensure!(self.mtp.is_none(), "NemoChonk MTP drafter mounted twice");
        ensure!(
            self.ranks.iter().all(|r| r.commit.is_some()),
            "NemoChonk MTP requires GDP replay records and gdp_commit on every rank"
        );
        ensure!(
            self.experts.has_mtp(),
            "NemoChonk MTP requires mounted mtp_layers.0 routed experts"
        );
        ensure!(
            Rc::ptr_eq(pages.stream(), &self.ranks[head].stream),
            "NemoChonk MTP pages must share head rank {head}'s lane stream"
        );
        ensure!(
            pages.pages() == self.ranks[head].dsa.layout().pages(),
            "NemoChonk MTP page pool differs from target DSA page pool"
        );
        let geom = programs::geometry(&self.cfg, self.ranks.len())?;
        let head_dev = self.ranks[head].stream.device;
        let mtp_progs = head_dev.run(|| {
            MtpPrograms::bind(head_dev, programs, geom, &self.resolved, &weights)
        })?;
        let capture = usize::try_from(self.resolved.prefill.unit_rows * self.resolved.prefill.waves)?;
        let mtp = NemoChonkMtp::new(
            &self.cfg,
            weights,
            mtp_progs,
            &self.ranks[head].decode,
            pages,
            self.resolved.decode_rows,
            capture,
            self.resolved.context,
        )?;
        // Prime head-rank `MtpExperts` MXFP4 modules BEFORE any graph capture.
        let stage = mtp.workspace().plane("stage")?;
        self.ranks[head]
            .stream
            .device
            .run(|| self.library.cuda_zero_bytes(stage, stage.bytes))?;
        let shared_w = self.cfg.moe.expert_hidden_dim * self.cfg.moe.num_shared_experts;
        let st = carve_ffn_stage(
            mtp.workspace(),
            &self.cfg,
            shared_w,
            self.resolved.decode_rows,
        )?;
        // SAFETY: startup MTP stage plane is zeroed and admitted for `decode_rows` on an idle stream.
        unsafe {
            self.experts
                .prime_mtp(st[2], st[5], st[6], st[3], self.ranks[head].stream.raw)?;
        }
        self.mtp = Some(mtp);
        Ok(())
    }

    fn step_ctx<'r>(&'r self, rank_idx: usize, decode: bool, unit_slot: usize, rows: usize) -> StepCtx<'r, 'a> {
        let rank = &self.ranks[rank_idx];
        StepCtx {
            cfg: &self.cfg,
            phase: rank.phase(decode),
            weights: &rank.weights,
            ws: rank.ws(decode, unit_slot),
            library: self.library,
            stream: rank.stream.raw,
            rows,
            sm_count: rank.sm_count,
        }
    }

    fn require_bms_idle(&self) -> Result<()> {
        if self.resolved.kv.dsa.bms_layout().is_some() {
            ensure!(
                self.packed_bms.is_none() && self.verified.is_none()
                    && self.unit_state.iter().all(Option::is_none),
                "NemoChonk BMS target tables are still in use"
            );
        }
        Ok(())
    }

    fn upload_tables(&self, decode: bool, unit_slot: usize, tables: &Tables) -> Result<()> {
        let lib = self.library;
        for rank in &self.ranks {
            let ws = rank.ws(decode, unit_slot);
            let mxfp8 = rank.phase(decode).mxfp8.is_some();
            ws.reset_step_state();
            let stream = rank.stream.raw;
            rank.stream.device.run(|| {
                for (plane, data) in tables.encoded() {
                    if !data.is_empty() {
                        // SAFETY: workspace plane ordered on rank's lane stream.
                        unsafe { ws.upload(lib, plane, &data, stream)? };
                    }
                }
                if mxfp8 {
                    // SAFETY: `device.run` selects this rank's device; `ws` and `stream` belong to
                    // this rank, `rotated_inputs` was reserved on `stream`, and readers run on `stream`.
                    unsafe {
                        upload_rotated_inputs(
                            lib,
                            ws,
                            &self.cfg,
                            self.cfg.dsa.n_heads,
                            tables.rows(),
                            stream,
                        )?;
                    }
                }
                for &slot in &tables.fresh {
                    for block in self.cfg.gdp_blocks() {
                        for region in rank.gdp.slot(block, slot)? {
                            // SAFETY: fresh request slot zeroed in stream order before block 0 reads it.
                            unsafe { lib.cuda_zero_bytes_async(region, region.bytes, stream)? };
                        }
                    }
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    fn embed_wide(
        &self,
        decode: bool,
        unit_slot: usize,
        lane: usize,
        tokens: &[u32],
        media: &MediaChunk,
    ) -> Result<()> {
        let lib = self.library;
        let rows = tokens.len();
        let d = self.cfg.dim;
        let wr_dim = self.cfg.wide_residual.num_residuals * d;
        let r0 = &self.ranks[0];
        let ws0 = r0.ws(decode, unit_slot);
        let embedding = r0
            .weights
            .embedding
            .as_ref()
            .context("NemoChonk rank 0 lacks tok_embeddings")?;
        let ids0 = ws0.rows("tokens", 0, rows, 1, 4)?;
        let embed0 = ws0.rows("delta", 0, rows, d, 2)?;
        let wide0 = ws0.rows("wide_residual", 0, rows, wr_dim, 2)?;
        r0.stream.device.run(|| {
            embedding.embed(tokens, ids0, 1, embed0, r0.stream.raw)?;
            if !media.indices.is_empty() {
                // `x` (`[rows, dim]` BF16) and `stage` are unused until block 0.
                let features = ws0.rows("x", 0, rows, d, 2)?;
                let indices = view(ws0.plane("stage")?, 0, rows * 4)?;
                crate::shared::vision::still::inject(
                    &r0.stream,
                    media,
                    features,
                    indices,
                    embed0,
                    rows,
                    d,
                )?;
            }
            // SAFETY: `embed0` (`delta`) and `wide0` are disjoint step planes on rank 0.
            unsafe { init_wide_residual(lib, &self.cfg, embed0, wide0, rows, r0.stream.raw) }
        })?;

        if let Some(peer) = &self.peer {
            let slot = Self::ffn_slot(lane);
            let bytes = rows * d * 2;
            let r1 = &self.ranks[1];
            let ws1 = r1.ws(decode, unit_slot);
            let wide1 = ws1.rows("wide_residual", 0, rows, wr_dim, 2)?;
            peer.push(0, slot, embed0.ptr, bytes)?;
            peer.wait(1, slot)?;
            let recv1 = view(peer.recv_buffer(1, slot)?, 0, bytes)?;
            r1.stream.device.run(|| {
                // SAFETY: `recv1` is ordered by `peer.wait(1, slot)` and disjoint from `wide1`.
                unsafe { init_wide_residual(lib, &self.cfg, recv1, wide1, rows, r1.stream.raw) }
            })?;
            peer.signal(1, slot)?;
            peer.wait(0, slot)?;
        }
        Ok(())
    }

    fn prefill_gdp_batch(&self, rank_idx: usize, block_idx: usize, slot: usize) -> Result<GdpBatch> {
        let rank = &self.ranks[rank_idx];
        let layer = rank.gdp.layer(block_idx)?;
        Ok(GdpBatch {
            state: layer.state,
            conv_state: layer.conv,
            replay: None,
            scratch: rank.units[slot].plane("scratch")?,
            state_slots: rank.gdp.layout().slots(),
            speculative: false,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_dsa_batch<'s>(
        &'s self,
        rank_idx: usize,
        block_idx: usize,
        has_indexer: bool,
        table_batch: usize,
        table_width: usize,
        table_stride: usize,
        segments: &'s [DsaSegment],
    ) -> Result<DsaBatch<'s>> {
        let rank = &self.ranks[rank_idx];
        if let Some(target) = &rank.bms_decode {
            let mut batch = target.batch(block_idx, table_batch, table_width)?;
            batch.table_stride = table_stride;
            batch.segments = segments;
            return Ok(batch);
        }
        let (writer, reader) = rank.prefill.row_attention.as_ref().context("missing row prefill programs")?;
        let layer = rank.dsa.layer(block_idx)?;
        Ok(DsaBatch {
            kv: super::layers::DsaKv::rows(layer.kv, writer, reader)?,
            indexer_cache: has_indexer.then_some(layer.indexer).flatten(),
            table_batch,
            table_width,
            table_stride,
            segments,
        })
    }

    fn dsa_segments_for_rank(
        &self,
        rank_idx: usize,
        layouts: &[UnitSegmentLayout],
    ) -> Result<Vec<DsaSegment>> {
        if layouts.is_empty() {
            return Ok(Vec::new());
        }
        let plane = self.ranks[rank_idx].decode_ws.plane("page_table")?;
        layouts
            .iter()
            .map(|seg| {
                let page_table = view(plane, seg.page_table_offset * 4, seg.table_width * 4)?;
                Ok(DsaSegment {
                    first: seg.first,
                    rows: seg.rows,
                    page_table,
                    table_width: seg.table_width,
                })
            })
            .collect()
    }

    /// After early dispatch, rank 0 has already read its inputs and, when rank 1 owns
    /// DSA, signalled it. All other paths keep their reads with the mixer.
    fn run_prefill_mixer(&self, block_idx: usize, unit: &Unit, sent: bool) -> Result<()> {
        let st = self.unit_info(unit)?;
        let unit_slot = unit.slot;
        let rows = st.rows;
        let block = self
            .cfg
            .blocks
            .get(block_idx)
            .with_context(|| format!("NemoChonk block {block_idx} out of range"))?;
        if self.ranks.len() == 1 {
            let dsa_segs = match block.mixer {
                BlockMixer::Dsa { .. } => self.dsa_segments_for_rank(0, &st.segments)?,
                BlockMixer::Gdp => Vec::new(),
            };
            let (gdp, dsa) = match block.mixer {
                BlockMixer::Gdp => (
                    Some(self.prefill_gdp_batch(0, block_idx, unit_slot)?),
                    None,
                ),
                BlockMixer::Dsa { has_indexer, .. } => (
                    None,
                    Some(self.prefill_dsa_batch(
                        0,
                        block_idx,
                        has_indexer,
                        1,
                        st.pages,
                        0,
                        &dsa_segs,
                    )?),
                ),
            };
            let ctx = self.step_ctx(0, false, unit_slot, rows);
            return self.ranks[0].stream.device.run(|| {
                // SAFETY: `device.run` selects rank 0; `ctx` bundles rank-0 workspace, weights,
                // stream, and bounds-checked GDP/DSA batches retained until `Drop` drains.
                unsafe {
                    if !sent {
                        ctx.wide_read_mixer(block_idx)?;
                    }
                    ctx.finish_mixer(block_idx, gdp, dsa)
                }
            });
        }

        let peer = self.peer.as_ref().context("TP2 mixer without PeerExchange")?;
        let attn = Self::attn_slot(unit_slot);
        let d = self.cfg.dim;
        match block.mixer {
            BlockMixer::Gdp => {
                let f32_bytes = rows * d * 4;
                let mut partials = [Buffer::default(); 2];
                for r in 0..2 {
                    let b = self.prefill_gdp_batch(r, block_idx, unit_slot)?;
                    let ctx = self.step_ctx(r, false, unit_slot, rows);
                    let partial = ctx.ws.rows("partial", 0, rows, d, 4)?;
                    partials[r] = partial;
                    self.ranks[r].stream.device.run(|| {
                        // SAFETY: `device.run` selects rank `r`; `partial`, `b`, and `ctx`
                        // workspace/weights live on rank `r`'s device and execute on `ctx.stream`.
                        unsafe {
                            if r != 0 || !sent {
                                ctx.wide_read_mixer(block_idx)?;
                            }
                            ctx.run_gdp_body(block_idx, b, partial, true)
                        }
                    })?;
                    peer.push(r, attn, partial.ptr, f32_bytes)?;
                }
                for r in 0..2 {
                    peer.wait(r, attn)?;
                    let ctx = self.step_ctx(r, false, unit_slot, rows);
                    let peer_f32 = view(peer.recv_buffer(r, attn)?, 0, f32_bytes)?;
                    let delta = ctx.ws.rows("delta", 0, rows, d, 2)?;
                    let wo = ctx.weights.gdp(&self.cfg, block.mixer_sublayer)?.wo;
                    self.ranks[r].stream.device.run(|| {
                        // SAFETY: `peer.wait` fenced `peer_f32` on rank `r`; `partials[r]`,
                        // `peer_f32`, and `delta` are disjoint bounds-checked buffers on rank `r`.
                        unsafe {
                            reduce_f32_to_bf16_for(
                                ctx.phase,
                                ctx.weights,
                                ctx.ws,
                                r,
                                wo,
                                partials[r],
                                peer_f32,
                                delta,
                                rows,
                                d,
                                ctx.stream,
                            )?;
                            ctx.wide_write_mixer(block_idx, delta)
                        }
                    })?;
                }
            }
            BlockMixer::Dsa { has_indexer, .. } => {
                let owner = cache::dsa_owner(&self.cfg, block_idx, 2)
                    .with_context(|| format!("NemoChonk DSA block {block_idx} lacks TP2 owner"))?;
                let other = 1 - owner;
                let bf16_bytes = rows * d * 2;
                let has_shortcut =
                    matches!(block.ffn, BlockFfn::Moe { .. }) && self.cfg.moe.shortcut_moe_pos1;

                // An early send from the non-owner already signalled the owner.
                if other != 0 || !sent {
                    if has_shortcut {
                        let other_ctx = self.step_ctx(other, false, unit_slot, rows);
                        self.ranks[other].stream.device.run(|| {
                            // SAFETY: the non-owner's workspace and weights live on this stream.
                            unsafe { other_ctx.wide_read_mixer(block_idx) }
                        })?;
                    }
                    peer.signal(other, attn)?;
                }

                let dsa_segs = self.dsa_segments_for_rank(owner, &st.segments)?;
                let dsa = self.prefill_dsa_batch(
                    owner,
                    block_idx,
                    has_indexer,
                    1,
                    st.pages,
                    0,
                    &dsa_segs,
                )?;
                let owner_ctx = self.step_ctx(owner, false, unit_slot, rows);
                let owner_delta = owner_ctx.ws.rows("delta", 0, rows, d, 2)?;
                self.ranks[owner].stream.device.run(|| {
                    // SAFETY: `device.run` selects DSA `owner`; `owner_delta`, `dsa` caches, and
                    // `owner_ctx` workspace/weights reside on `owner` and execute on its stream.
                    unsafe {
                        if owner != 0 || !sent {
                            owner_ctx.wide_read_mixer(block_idx)?;
                        }
                        owner_ctx.run_dsa_body(block_idx, dsa, owner_delta)
                    }
                })?;

                peer.wait(owner, attn)?;
                peer.push(owner, attn, owner_delta.ptr, bf16_bytes)?;
                self.ranks[owner].stream.device.run(|| {
                    // SAFETY: `owner_delta` was populated by `run_dsa_body` earlier on `owner`'s stream.
                    unsafe { owner_ctx.wide_write_mixer(block_idx, owner_delta) }
                })?;

                peer.wait(other, attn)?;
                let other_ctx = self.step_ctx(other, false, unit_slot, rows);
                let other_recv = view(peer.recv_buffer(other, attn)?, 0, bf16_bytes)?;
                self.ranks[other].stream.device.run(|| {
                    // SAFETY: `peer.wait` fenced `other_recv` (`bf16_bytes`) on `other`'s stream;
                    // `other_ctx` workspace/weights live on `other`'s active device.
                    unsafe { other_ctx.wide_write_mixer(block_idx, other_recv) }
                })?;
            }
        }
        Ok(())
    }

    /// Execute TP2 split shared experts across both ranks (`wide_read -> w1 -> clamped_relu2 ->
    /// w2(F32)` -> P2P all-reduce on `ffn` -> single BF16 narrow into `stage[1]` `shared_out`).
    /// When `skip_r0_wide_read == true`, rank 0 reuses `x` already produced by `wide_read`.
    fn run_tp2_shared_all(
        &self,
        sublayer: usize,
        decode: bool,
        unit_slot: usize,
        lane: usize,
        rows: usize,
        skip_r0_wide_read: bool,
    ) -> Result<[Buffer; 2]> {
        let peer = self.peer.as_ref().context("TP2 shared expert without PeerExchange")?;
        let ffn = Self::ffn_slot(lane);
        let d = self.cfg.dim;
        let f32_bytes = rows * d * 4;
        let mut partials = [Buffer::default(); 2];
        let mut shared_outs = [Buffer::default(); 2];

        for r in 0..2 {
            let ctx = self.step_ctx(r, decode, unit_slot, rows);
            let partial = ctx.ws.rows("partial", 0, rows, d, 4)?;
            partials[r] = partial;
            self.ranks[r].stream.device.run(|| {
                // SAFETY: `device.run` selects rank `r`; `partial` and `ctx` workspace/weights
                // live on rank `r`'s device and execute sequentially on `ctx.stream`.
                unsafe {
                    let x = if r == 0 && skip_r0_wide_read {
                        ctx.ws.rows("x", 0, rows, d, 2)?
                    } else {
                        ctx.run_moe_wide_read(sublayer)?
                    };
                    ctx.run_shared_body(sublayer, x, partial, true)
                }
            })?;
            peer.push(r, ffn, partial.ptr, f32_bytes)?;
        }
        for r in 0..2 {
            peer.wait(r, ffn)?;
            let ctx = self.step_ctx(r, decode, unit_slot, rows);
            let st = carve_ffn_stage(ctx.ws, &self.cfg, ctx.ffn_act_width(false)?, rows)?;
            let shared_out = st[1];
            shared_outs[r] = shared_out;
            let peer_f32 = view(peer.recv_buffer(r, ffn)?, 0, f32_bytes)?;
            let shared_w2 = ctx.weights.moe_core(&self.cfg, sublayer)?.shared.w2;
            self.ranks[r].stream.device.run(|| {
                // SAFETY: `peer.wait` fenced `peer_f32` on rank `r`; `partials[r]`, `peer_f32`,
                // and `shared_out` are disjoint bounds-checked buffers on rank `r`'s stream.
                unsafe {
                    reduce_f32_to_bf16_for(
                        ctx.phase,
                        ctx.weights,
                        ctx.ws,
                        r,
                        shared_w2,
                        partials[r],
                        peer_f32,
                        shared_out,
                        rows,
                        d,
                        ctx.stream,
                    )
                }
            })?;
        }
        Ok(shared_outs)
    }

    /// Finish a TP2 Spark-hosted MoE layer after both ranks have already reduced `shared_out`
    /// into `stage[1]` in the prefill send hook.
    #[allow(clippy::too_many_arguments)]
    fn finish_spark_tp2(
        &mut self,
        block_idx: usize,
        sublayer: usize,
        decode: bool,
        unit_slot: usize,
        lane: usize,
        rows: usize,
        wave: SparkWave,
    ) -> Result<()> {
        let mut pending = Some(wave);
        let result = (|| -> Result<()> {
            {
                let w = pending.as_ref().expect("pending wave");
                ensure!(
                    w.layer == sublayer && w.rows == rows,
                    "NemoChonk TP2 Spark wave (sublayer={}, rows={}) differs from block {block_idx} (sublayer={sublayer}, rows={rows})",
                    w.layer,
                    w.rows
                );
            }
            let d = self.cfg.dim;
            let latent = self.cfg.moe.expert_latent_dim;
            let latent_bytes = rows * latent * 2;
            let attn = Self::attn_slot(lane);
            let ffn = Self::ffn_slot(lane);
            let shared_w = (self.cfg.moe.expert_hidden_dim * self.cfg.moe.num_shared_experts) / 2;

            let st0 = carve_ffn_stage(self.ranks[0].ws(decode, unit_slot), &self.cfg, shared_w, rows)?;
            let (shared_out_0, latent_sum_0) = (st0[1], st0[3]);
            let st1 = carve_ffn_stage(self.ranks[1].ws(decode, unit_slot), &self.cfg, shared_w, rows)?;
            let (shared_out_1, latent_sum_1) = (st1[1], st1[3]);

            // 1. Rank 0 lands Spark RDMA wave into `latent_sum_0` (on 2×RTX split prefill,
            //    first gathering GPU 1's FP32 hot partial over `attn` and reducing GPU 0 + GPU 1
            //    into `prefill.hot_reduced`), then pushes BF16 latent sum to Rank 1.
            let r0_stream = self.ranks[0].stream.raw;
            let hot_f32_0 = pending.as_mut().expect("pending wave").take_hot();
            if let Some(hot_f32_0) = hot_f32_0 {
                let latent_count = rows * latent;
                let latent_f32_bytes = latent_count * 4;
                let hot_f32_1 = self.experts.prefill_hot_slot_on_card(1, unit_slot, rows)?;
                let peer = self.peer.as_ref().context("TP2 split prefill without PeerExchange")?;
                peer.push(1, attn, hot_f32_1.ptr, latent_f32_bytes)?;
                let r1_device = self.ranks[1].stream.device;
                let r1_stream = self.ranks[1].stream.raw;
                let wave_ref = pending.as_ref().expect("pending wave");
                // SAFETY: `r1_stream` is GPU 1's live lane stream, already past `peer.push(1, attn)`
                // of its split-prefill hot partial and immediately before `peer.wait(1, attn)` for
                // GPU 0's landed Spark latent sum; queued before `land_spark_with_residual` on GPU 0.
                unsafe {
                    self.experts.spark_card_done(wave_ref, 1, r1_device, r1_stream)?;
                }
                peer.wait(0, attn)?;
                let peer_f32 = view(peer.recv_buffer(0, attn)?, 0, latent_f32_bytes)?;
                let hot_reduced = self.experts.prefill_hot_reduced_slice(rows)?;
                let ws0 = self.ranks[0].ws(decode, unit_slot);
                let phase0 = self.ranks[0].phase(decode);
                self.ranks[0].stream.device.run(|| {
                    // SAFETY: `peer.wait` fenced `peer_f32` on rank 0; `hot_f32_0`, `peer_f32`,
                    // and `hot_reduced` are disjoint bounds-checked views on rank 0's stream.
                    unsafe {
                        reduce_f32_to_bf16(
                            phase0,
                            ws0,
                            0,
                            hot_f32_0,
                            peer_f32,
                            hot_reduced,
                            latent_count,
                            r0_stream,
                        )
                    }
                })?;
                let wave = pending.take().expect("pending wave");
                self.ranks[0].stream.device.run(|| {
                    // SAFETY: `hot_reduced` and `latent_sum_0` are disjoint BF16 views on rank 0
                    // ordered on `r0_stream`.
                    unsafe {
                        self.experts.land_spark_with_residual(
                            wave,
                            Some(hot_reduced),
                            latent_sum_0,
                            r0_stream,
                        )
                    }
                })?;
            } else {
                let wave = pending.take().expect("pending wave");
                self.ranks[0].stream.device.run(|| {
                    // SAFETY: `device.run` selects rank 0; `latent_sum_0` is a disjoint carved stage
                    // view on rank 0 retained through completion of `land_spark`.
                    unsafe { self.experts.land_spark(wave, latent_sum_0, r0_stream) }
                })?;
            }

            let peer = self.peer.as_ref().context("TP2 Spark land without PeerExchange")?;
            peer.push(0, attn, latent_sum_0.ptr, latent_bytes)?;
            peer.wait(1, attn)?;

            // 2. Rank 1 consumes `recv[attn]` and immediately signals `ffn` (overlapped behind up_proj/write!).
            let recv1 = view(peer.recv_buffer(1, attn)?, 0, latent_bytes)?;
            let ctx1 = self.step_ctx(1, decode, unit_slot, rows);
            let delta1 = ctx1.ws.rows("delta", 0, rows, d, 2)?;
            if self.cfg.moe.expert_latent_rms_norm {
                let normed1 = self.ranks[1].stream.device.run(|| {
                    // SAFETY: `peer.wait` fenced `recv1` on rank 1; `latent_sum_1` is a carved
                    // stage view on rank 1's active device ordered on `ctx1.stream`.
                    unsafe { ctx1.run_moe_latent_norm(sublayer, recv1, latent_sum_1) }
                })?;
                peer.signal(1, ffn)?;
                self.ranks[1].stream.device.run(|| {
                    // SAFETY: `normed1` (`latent_sum_1`), `delta1`, and `shared_out_1` are live
                    // workspace views on rank 1 populated earlier on `ctx1.stream`.
                    unsafe {
                        ctx1.run_moe_up_proj(sublayer, normed1, delta1)?;
                        ctx1.wide_write_ffn(block_idx, delta1, Some(shared_out_1))
                    }
                })?;
            } else {
                self.ranks[1].stream.device.run(|| {
                    // SAFETY: `peer.wait` fenced `recv1` on rank 1; `delta1` and `ctx1` weights
                    // live on rank 1's active device and run on `ctx1.stream`.
                    unsafe { ctx1.run_moe_up_proj(sublayer, recv1, delta1) }
                })?;
                peer.signal(1, ffn)?;
                self.ranks[1].stream.device.run(|| {
                    // SAFETY: `delta1` and `shared_out_1` are live workspace views on rank 1
                    // populated earlier on `ctx1.stream`.
                    unsafe { ctx1.wide_write_ffn(block_idx, delta1, Some(shared_out_1)) }
                })?;
            }

            // 3. Rank 0 runs latent norm + up_proj + wide_write_extra, then consumes Rank 1's reuse ack.
            let ctx0 = self.step_ctx(0, decode, unit_slot, rows);
            let delta0 = ctx0.ws.rows("delta", 0, rows, d, 2)?;
            self.ranks[0].stream.device.run(|| {
                // SAFETY: `latent_sum_0` was landed on rank 0 above; `delta0`, `shared_out_0`,
                // and `ctx0` weights live on rank 0 and execute sequentially on `ctx0.stream`.
                unsafe {
                    let normed0 = ctx0.run_moe_latent_norm(sublayer, latent_sum_0, latent_sum_0)?;
                    ctx0.run_moe_up_proj(sublayer, normed0, delta0)?;
                    ctx0.wide_write_ffn(block_idx, delta0, Some(shared_out_0))
                }
            })?;
            peer.wait(0, ffn)?;
            Ok(())
        })();
        if result.is_err() {
            if let Some(wave) = pending.take() {
                self.experts.abort_spark(wave);
            }
        }
        result
    }

    fn run_ffn_all(
        &mut self,
        block_idx: usize,
        decode: bool,
        unit_slot: usize,
        lane: usize,
        rows: usize,
        kind: ExpertV2SourceKind,
    ) -> Result<()> {
        let block = self
            .cfg
            .blocks
            .get(block_idx)
            .with_context(|| format!("NemoChonk block {block_idx} out of range"))?;
        let slot = (!decode).then_some(unit_slot);
        if self.ranks.len() == 1 {
            let ctx = StepCtx {
                cfg: &self.cfg,
                phase: self.ranks[0].phase(decode),
                weights: &self.ranks[0].weights,
                ws: self.ranks[0].ws(decode, unit_slot),
                library: self.library,
                stream: self.ranks[0].stream.raw,
                rows,
                sm_count: self.ranks[0].sm_count,
            };
            return self.ranks[0].stream.device.run(|| {
                // SAFETY: `device.run` selects rank 0; `ctx` workspace, weights, and `self.experts`
                // reside on rank 0 and outlive queued work on `ctx.stream`.
                unsafe { ctx.run_ffn(block_idx, kind, slot, &mut self.experts) }
            });
        }

        let attn = Self::attn_slot(lane);
        let ffn = Self::ffn_slot(lane);
        let d = self.cfg.dim;
        match block.ffn {
            BlockFfn::None => {
                let peer = self.peer.as_ref().context("TP2 bare FFN without PeerExchange")?;
                // Bare mixer block: clear `attn` slot reuse before the next block's mixer.
                peer.signal(0, ffn)?;
                peer.signal(1, ffn)?;
                peer.wait(0, ffn)?;
                peer.wait(1, ffn)?;
                Ok(())
            }
            BlockFfn::Dense { sublayer } => {
                let peer = self.peer.as_ref().context("TP2 dense FFN without PeerExchange")?;
                let f32_bytes = rows * d * 4;
                let mut partials = [Buffer::default(); 2];
                for r in 0..2 {
                    let ctx = self.step_ctx(r, decode, unit_slot, rows);
                    let partial = ctx.ws.rows("partial", 0, rows, d, 4)?;
                    partials[r] = partial;
                    self.ranks[r].stream.device.run(|| {
                        // SAFETY: `device.run` selects rank `r`; `partial` and `ctx` workspace/weights
                        // reside on rank `r`'s device and run on `ctx.stream`.
                        unsafe { ctx.run_dense_body(block_idx, partial, true) }
                    })?;
                    peer.push(r, ffn, partial.ptr, f32_bytes)?;
                }
                for r in 0..2 {
                    peer.wait(r, ffn)?;
                    let ctx = self.step_ctx(r, decode, unit_slot, rows);
                    let peer_f32 = view(peer.recv_buffer(r, ffn)?, 0, f32_bytes)?;
                    let delta = ctx.ws.rows("delta", 0, rows, d, 2)?;
                    let dense_w2 = ctx.weights.dense_ffn(&self.cfg, sublayer)?.w2;
                    self.ranks[r].stream.device.run(|| {
                        // SAFETY: `peer.wait` fenced `peer_f32` on rank `r`; `partials[r]`,
                        // `peer_f32`, and `delta` are disjoint bounds-checked buffers on rank `r`.
                        unsafe {
                            reduce_f32_to_bf16_for(
                                ctx.phase,
                                ctx.weights,
                                ctx.ws,
                                r,
                                dense_w2,
                                partials[r],
                                peer_f32,
                                delta,
                                rows,
                                d,
                                ctx.stream,
                            )?;
                            ctx.wide_write_ffn(block_idx, delta, None)
                        }
                    })?;
                }
                Ok(())
            }
            BlockFfn::Moe { sublayer } if self.experts.has_trunk(sublayer) => {
                // 1. Split shared experts (50/50) -> F32 partial exchange on `ffn` -> `shared_out`.
                //    This bidirectional `ffn` handshake also proves `attn` is free on both ranks!
                let shared_outs =
                    self.run_tp2_shared_all(sublayer, decode, unit_slot, lane, rows, false)?;

                // 2. Balanced 50/50 onboarded routed experts (`Fp8MoeTp2` BF16 partials or
                //    `Exl3Tp2` FP32 partials) exchanged on `attn` -> deterministic `rank0 + rank1`
                //    FP32 sum -> single BF16 narrow.
                let latent = self.cfg.moe.expert_latent_dim;
                let latent_count = rows * latent;
                let shared_w =
                    (self.cfg.moe.expert_hidden_dim * self.cfg.moe.num_shared_experts) / 2;
                let mut local_outs = [Buffer::default(); 2];
                for r in 0..2 {
                    let ws = self.ranks[r].ws(decode, unit_slot);
                    let routed_in = if self.cfg.moe.shortcut_moe_pos1 {
                        ws.rows("update", 0, rows, d, 2)?
                    } else {
                        ws.rows("x", 0, rows, d, 2)?
                    };
                    let (latent_down, ids, weights, _) = {
                        let ctx = self.step_ctx(r, decode, unit_slot, rows);
                        self.ranks[r].stream.device.run(|| {
                            // SAFETY: `device.run` selects rank `r`; `routed_in` and `ctx`
                            // workspace/weights live on rank `r` and execute on `ctx.stream`.
                            unsafe { ctx.run_moe_route_and_down(sublayer, routed_in) }
                        })?
                    };
                    let peer_ref = self.peer.as_ref().context("TP2 MoE without PeerExchange")?;
                    let stream = self.ranks[r].stream.raw;
                    let mut abort = || {
                        let _ = peer_ref.publish_abort();
                    };
                    // SAFETY: `latent_down`, `ids`, and `weights` are live stage views on rank `r`
                    // populated above on `stream`; `run_trunk_tp2_rank` switches to rank `r`'s device
                    // and retains its output plane across the peer push below.
                    let out = unsafe {
                        self.experts.run_trunk_tp2_rank(
                            r,
                            self.ranks[r].phase(decode).usage_phase(),
                            sublayer,
                            rows,
                            latent,
                            latent_down,
                            ids,
                            weights,
                            stream,
                            &mut abort,
                        )?
                    };
                    local_outs[r] = out;
                    peer_ref.push(r, attn, out.ptr, out.bytes)?;
                }

                let peer = self.peer.as_ref().context("TP2 MoE without PeerExchange")?;
                let tp2_f32 = self.experts.trunk_tp2_is_f32();
                for r in 0..2 {
                    peer.wait(r, attn)?;
                    let ctx = self.step_ctx(r, decode, unit_slot, rows);
                    let st = carve_ffn_stage(ctx.ws, &self.cfg, shared_w, rows)?;
                    let latent_sum = st[3];
                    if tp2_f32 {
                        let peer_f32 = view(peer.recv_buffer(r, attn)?, 0, latent_count * 4)?;
                        self.ranks[r].stream.device.run(|| {
                            // SAFETY: `peer.wait` fenced `peer_f32` on rank `r`; `local_outs[r]`,
                            // `peer_f32`, and `latent_sum` are disjoint bounds-checked buffers on `ctx.stream`.
                            unsafe {
                                reduce_f32_to_bf16(
                                    ctx.phase,
                                    ctx.ws,
                                    r,
                                    local_outs[r],
                                    peer_f32,
                                    latent_sum,
                                    latent_count,
                                    ctx.stream,
                                )
                            }
                        })?;
                    } else {
                        let sum_f32 = view(ctx.ws.plane("sum")?, 0, latent_count * 4)?;
                        let recv_ptr = peer.recv(r, attn)?;
                        peer.reduce_partial_narrow_on(
                            r,
                            local_outs[r],
                            recv_ptr,
                            sum_f32,
                            latent_sum,
                            latent_count,
                            ctx.stream,
                        )?;
                    }
                    // Reuse fence immediately after consuming `recv[attn]`, overlapped behind norm+up+write!
                    peer.signal(r, ffn)?;
                    let delta = ctx.ws.rows("delta", 0, rows, d, 2)?;
                    self.ranks[r].stream.device.run(|| {
                        // SAFETY: `latent_sum` was reduced on `ctx.stream` above; `delta`,
                        // `shared_outs[r]`, and `ctx` weights live on rank `r`'s active device.
                        unsafe {
                            let normed = ctx.run_moe_latent_norm(sublayer, latent_sum, latent_sum)?;
                            ctx.run_moe_up_proj(sublayer, normed, delta)?;
                            ctx.wide_write_ffn(block_idx, delta, Some(shared_outs[r]))
                        }
                    })?;
                }
                peer.wait(0, ffn)?;
                peer.wait(1, ffn)?;
                Ok(())
            }
            BlockFfn::Moe { .. } => bail!("Spark block {block_idx} routed to local FFN"),
        }
    }

    fn dispatch_prefill(&mut self, block_idx: usize, unit: &Unit, signal: bool) -> Result<SparkWave> {
        let rows = self.unit_info(unit)?.rows;
        let origins = unit.reply_origins()?;
        let ctx0 = StepCtx {
            cfg: &self.cfg,
            phase: &self.ranks[0].prefill,
            weights: &self.ranks[0].weights,
            ws: &self.ranks[0].units[unit.slot],
            library: self.library,
            stream: self.ranks[0].stream.raw,
            rows,
            sm_count: self.ranks[0].sm_count,
        };
        self.ranks[0].stream.device.run(|| {
            if self.cfg.moe.shortcut_moe_pos1 {
                // SAFETY: rank 0 owns the slot's x and shortcut planes on this lane stream.
                unsafe { ctx0.wide_read_mixer(block_idx)? };
                if signal {
                    self.peer.as_ref().context("TP2 mixer without PeerExchange")?
                        .signal(0, Self::attn_slot(unit.slot))?;
                }
            }
            let peer_ref = self.peer.as_ref();
            let mut abort = || {
                if let Some(peer) = peer_ref {
                    let _ = peer.publish_abort();
                }
            };
            // SAFETY: `device.run` selects rank 0; `ctx0` owns unit `unit.slot`'s workspace on
            // rank 0 and `self.experts` retains the Spark link until `land_experts`/teardown.
            unsafe { ctx0.send_spark_ffn(block_idx, unit.slot, origins, &mut self.experts, &mut abort) }
        })
    }

    fn unit_info(&self, unit: &Unit) -> Result<&UnitState> {
        let st = self
            .unit_state
            .get(unit.slot)
            .and_then(Option::as_ref)
            .with_context(|| {
                format!("NemoChonk unit {} slot {} was not begun", unit.index, unit.slot)
            })?;
        ensure!(
            st.rows == unit.rows.len(),
            "NemoChonk unit {} rows differ from begin",
            unit.index
        );
        Ok(st)
    }

    fn head_in_slot(
        &mut self,
        slot: usize,
        unit_rows: usize,
        rows: Range<usize>,
    ) -> Result<DeviceLogits> {
        let count = rows.len();
        ensure!(
            slot < self.ranks[0].units.len()
                && count > 0
                && rows.end <= unit_rows
                && unit_rows <= self.ranks[0].units[slot].rows
                && count <= self.resolved.decode_rows,
            "NemoChonk head rows {rows:?} out of bounds (slot={slot}, unit={unit_rows}, decode_rows={})",
            self.resolved.decode_rows
        );
        let head = self.head_rank();
        let ctx = self.step_ctx(head, false, slot, unit_rows);
        let x_rows = ctx.ws.rows("x", rows.start, count, self.cfg.dim, 2)?;
        self.project_eagerly(&ctx, count, x_rows)
    }

    /// The vocabulary head over `count` hidden rows on the head rank, outside any graph cycle.
    fn project_eagerly(&self, ctx: &StepCtx<'_, 'a>, count: usize, x_rows: Buffer) -> Result<DeviceLogits> {
        let (halves, logits) = (self.halves.as_ref(), self.logits.buffer);
        if let Some(split) =
            split_head(halves, &self.ranks, self.peer.as_ref(), self.decode_lane(), logits, None)?
        {
            // SAFETY: `x_rows` is live on the head card and ordered on its lane stream; steps leave the
            // decode lane's slots free.
            return unsafe { split.run(HeadInput::Target, count, x_rows, None) };
        }
        let out_logits = view(logits, 0, count * self.cfg.vocab_size * 4)?;
        self.ranks[self.head_rank()].stream.device.run(|| {
            // SAFETY: `device.run` selects the head rank; `x_rows` and `out_logits` are bounds-checked
            // views on its device retained through stream completion.
            unsafe { ctx.lm_head(count, x_rows, out_logits) }
        })?;
        Ok(self.whole_rows(out_logits, count))
    }

    fn whole_rows(&self, logits: Buffer, rows: usize) -> DeviceLogits {
        DeviceLogits {
            ptr: logits.ptr,
            rows,
            vocab: self.cfg.vocab_size,
            stride: self.cfg.vocab_size,
            stream: self.ranks[self.head_rank()].stream.raw,
            greedy: None,
        }
    }

    fn target(&self) -> Result<Target<'_, 'a>> {
        build_target(
            &self.cfg,
            self.library,
            &self.ranks,
            self.peer.as_ref(),
            self.decode_lane(),
            self.halves.as_ref(),
            self.logits.buffer,
            self.graphs.as_ref().filter(|_| self.graph_active),
        )
    }

    /// Execute one rank-local `LocalOp` inside a decode/verify step on `rank`'s lane stream.
    #[allow(clippy::too_many_arguments)]
    fn run_decode_local_op(
        cfg: &NemoChonkConfig,
        library: &'a NativeLibrary,
        ranks: &[Rank<'a>],
        peer: Option<&PeerExchange<'a>>,
        logits_buf: Buffer,
        lane: usize,
        rows: usize,
        width: usize,
        speculative: bool,
        kind: ExpertV2SourceKind,
        rank_idx: usize,
        op: LocalOp,
        experts: &mut RoutedExperts<'a>,
    ) -> Result<()> {
        let rank = &ranks[rank_idx];
        let ws = &rank.decode_ws;
        let phase = &rank.decode;
        let stream = rank.stream.raw;
        let d = cfg.dim;
        let ctx = StepCtx {
            cfg,
            phase,
            weights: &rank.weights,
            ws,
            library,
            stream,
            rows,
            sm_count: rank.sm_count,
        };
        let attn = Self::attn_slot(lane);
        let ffn = Self::ffn_slot(lane);
        let shared_w = ctx.ffn_act_width(false)?;

        rank.stream.device.run(|| match op {
            LocalOp::WideReadMixer { block } => {
                // SAFETY: `device.run` selects `rank_idx`; `ctx` holds live rank workspace/weights ordered on `stream`.
                unsafe { ctx.wide_read_mixer(block) }
            }
            LocalOp::GdpBody { block, f32_out } => {
                let layer = rank.gdp.layer(block)?;
                let replay = match layer.replay {
                    Some(r) => r,
                    None if speculative => {
                        bail!("NemoChonk speculative verify requires GDP replay buffer")
                    }
                    None => ws.plane("gdp.replay")?,
                };
                let b = GdpBatch {
                    state: layer.state,
                    conv_state: layer.conv,
                    replay: Some(replay),
                    scratch: rank.gdp_scratch.buffer,
                    state_slots: rank.gdp.layout().slots(),
                    speculative,
                };
                let out = if f32_out {
                    ws.rows("partial", 0, rows, d, 4)?
                } else {
                    ws.rows("delta", 0, rows, d, 2)?
                };
                // SAFETY: `device.run` selects `rank_idx`; `b` and `out` are bounds-checked views on `rank_idx` ordered on `stream`.
                unsafe { ctx.run_gdp_body(block, b, out, f32_out) }
            }
            LocalOp::DsaBody {
                block,
                has_indexer,
                ..
            } => {
                let dsa = if let Some(target) = &rank.bms_decode {
                    target.batch(block, rows, width)?
                } else {
                    let (writer, reader) = phase.row_attention.as_ref().context("missing target row programs")?;
                    let layer = rank.dsa.layer(block)?;
                    DsaBatch {
                        kv: super::layers::DsaKv::rows(layer.kv, writer, reader)?,
                        indexer_cache: has_indexer.then_some(layer.indexer).flatten(),
                        table_batch: rows,
                        table_width: width,
                        table_stride: width,
                        segments: &[],
                    }
                };
                let delta = ws.rows("delta", 0, rows, d, 2)?;
                // SAFETY: `device.run` selects `rank_idx`; `dsa` caches and `delta` belong to `rank_idx` ordered on `stream`.
                unsafe { ctx.run_dsa_body(block, dsa, delta) }
            }
            LocalOp::ReduceAttnToDelta { sublayer } => {
                let peer = peer.context("TP2 ReduceAttnToDelta without PeerExchange")?;
                let f32_bytes = rows * d * 4;
                let partial = ws.rows("partial", 0, rows, d, 4)?;
                let peer_f32 = view(peer.recv_buffer(rank_idx, attn)?, 0, f32_bytes)?;
                let delta = ws.rows("delta", 0, rows, d, 2)?;
                let wo = rank.weights.gdp(cfg, sublayer)?.wo;
                // SAFETY: `device.run` selects `rank_idx`; `partial`, `peer_f32`, and `delta` are bounds-checked buffers on `rank_idx` ordered on `stream`.
                unsafe {
                    reduce_f32_to_bf16_for(
                        phase,
                        &rank.weights,
                        ws,
                        rank_idx,
                        wo,
                        partial,
                        peer_f32,
                        delta,
                        rows,
                        d,
                        stream,
                    )
                }
            }
            LocalOp::WideWriteMixer { block, from_peer } => {
                let src = if from_peer {
                    let peer = peer.context("TP2 WideWriteMixer(from_peer) without PeerExchange")?;
                    view(peer.recv_buffer(rank_idx, attn)?, 0, rows * d * 2)?
                } else {
                    ws.rows("delta", 0, rows, d, 2)?
                };
                // SAFETY: `device.run` selects `rank_idx`; `src` is a bounds-checked BF16 view on `rank_idx` ordered on `stream`.
                unsafe { ctx.wide_write_mixer(block, src) }
            }
            LocalOp::DenseBody { block, f32_out } => {
                let out = if f32_out {
                    ws.rows("partial", 0, rows, d, 4)?
                } else {
                    ws.rows("delta", 0, rows, d, 2)?
                };
                // SAFETY: `device.run` selects `rank_idx`; `out` is a bounds-checked view on `rank_idx` ordered on `stream`.
                unsafe { ctx.run_dense_body(block, out, f32_out) }
            }
            LocalOp::ReduceFfnToDelta { sublayer } => {
                let peer = peer.context("TP2 ReduceFfnToDelta without PeerExchange")?;
                let f32_bytes = rows * d * 4;
                let partial = ws.rows("partial", 0, rows, d, 4)?;
                let peer_f32 = view(peer.recv_buffer(rank_idx, ffn)?, 0, f32_bytes)?;
                let delta = ws.rows("delta", 0, rows, d, 2)?;
                let dense_w2 = rank.weights.dense_ffn(cfg, sublayer)?.w2;
                // SAFETY: `device.run` selects `rank_idx`; `partial`, `peer_f32`, and `delta` are bounds-checked views on `rank_idx` ordered on `stream`.
                unsafe {
                    reduce_f32_to_bf16_for(
                        phase,
                        &rank.weights,
                        ws,
                        rank_idx,
                        dense_w2,
                        partial,
                        peer_f32,
                        delta,
                        rows,
                        d,
                        stream,
                    )
                }
            }
            LocalOp::WideWriteDense { block } => {
                let delta = ws.rows("delta", 0, rows, d, 2)?;
                // SAFETY: `device.run` selects `rank_idx`; `delta` is a bounds-checked BF16 view on `rank_idx` ordered on `stream`.
                unsafe { ctx.wide_write_ffn(block, delta, None) }
            }
            LocalOp::MoeOnboardedTp1 { block } => {
                // SAFETY: `device.run` selects `rank_idx`; `ctx` and `experts` own live buffers on `rank_idx` ordered on `stream`.
                unsafe { ctx.run_ffn(block, kind, None, experts) }
            }
            LocalOp::MoeWideRead { sublayer } => {
                // SAFETY: `device.run` selects `rank_idx`; `ctx` holds live rank workspace/weights ordered on `stream`.
                unsafe {
                    let _ = ctx.run_moe_wide_read(sublayer)?;
                    Ok(())
                }
            }
            LocalOp::MoeRouteAndDown {
                sublayer,
                from_shortcut,
            } => {
                let routed_in = if from_shortcut {
                    ws.rows("update", 0, rows, d, 2)?
                } else {
                    ws.rows("x", 0, rows, d, 2)?
                };
                // SAFETY: `device.run` selects `rank_idx`; `routed_in` is a bounds-checked view on `rank_idx` ordered on `stream`.
                unsafe {
                    let _ = ctx.run_moe_route_and_down(sublayer, routed_in)?;
                }
                Ok(())
            }
            LocalOp::MoeSharedBody { sublayer, f32_out } => {
                let x = ws.rows("x", 0, rows, d, 2)?;
                let out = if f32_out {
                    ws.rows("partial", 0, rows, d, 4)?
                } else {
                    carve_ffn_stage(ws, cfg, shared_w, rows)?[1]
                };
                // SAFETY: `device.run` selects `rank_idx`; `x` and `out` are bounds-checked views on `rank_idx` ordered on `stream`.
                unsafe { ctx.run_shared_body(sublayer, x, out, f32_out) }
            }
            LocalOp::ReduceSharedFfn { sublayer } => {
                let peer = peer.context("TP2 ReduceSharedFfn without PeerExchange")?;
                let f32_bytes = rows * d * 4;
                let partial = ws.rows("partial", 0, rows, d, 4)?;
                let shared_out = carve_ffn_stage(ws, cfg, shared_w, rows)?[1];
                let peer_f32 = view(peer.recv_buffer(rank_idx, ffn)?, 0, f32_bytes)?;
                let shared_w2 = rank.weights.moe_core(cfg, sublayer)?.shared.w2;
                // SAFETY: `device.run` selects `rank_idx`; `partial`, `peer_f32`, and `shared_out` are bounds-checked views on `rank_idx` ordered on `stream`.
                unsafe {
                    reduce_f32_to_bf16_for(
                        phase,
                        &rank.weights,
                        ws,
                        rank_idx,
                        shared_w2,
                        partial,
                        peer_f32,
                        shared_out,
                        rows,
                        d,
                        stream,
                    )
                }
            }
            LocalOp::MoeTp2Routed { sublayer } => {
                let peer_ref = peer.context("TP2 MoeTp2Routed without PeerExchange")?;
                let st = carve_ffn_stage(ws, cfg, shared_w, rows)?;
                let (latent_down, ids, weights) = (st[2], st[5], st[6]);
                let mut abort = || {
                    let _ = peer_ref.publish_abort();
                };
                // SAFETY: `device.run` selects `rank_idx`; `latent_down`, `ids`, `weights`, and expert shards reside on `rank_idx` ordered on `stream`.
                unsafe {
                    let _ = experts.run_trunk_tp2_rank(
                        rank_idx,
                        phase.usage_phase(),
                        sublayer,
                        rows,
                        cfg.moe.expert_latent_dim,
                        latent_down,
                        ids,
                        weights,
                        stream,
                        &mut abort,
                    )?;
                }
                Ok(())
            }
            LocalOp::ReduceLatentAttn => {
                let peer = peer.context("TP2 ReduceLatentAttn without PeerExchange")?;
                let latent = cfg.moe.expert_latent_dim;
                let latent_count = rows * latent;
                let st = carve_ffn_stage(ws, cfg, shared_w, rows)?;
                let latent_sum = st[3];
                let local_out = experts.trunk_tp2_output(rank_idx, rows, latent)?;
                if experts.trunk_tp2_is_f32() {
                    let peer_f32 = view(peer.recv_buffer(rank_idx, attn)?, 0, latent_count * 4)?;
                    // SAFETY: `device.run` selects `rank_idx`; `PeerWait` fenced `peer_f32`;
                    // `local_out`, `peer_f32`, and `latent_sum` are disjoint bounds-checked buffers on `stream`.
                    unsafe {
                        reduce_f32_to_bf16(
                            phase,
                            ws,
                            rank_idx,
                            local_out,
                            peer_f32,
                            latent_sum,
                            latent_count,
                            stream,
                        )
                    }
                } else {
                    let sum_f32 = view(ws.plane("sum")?, 0, latent_count * 4)?;
                    let recv_ptr = peer.recv(rank_idx, attn)?;
                    peer.reduce_partial_narrow_on(
                        rank_idx,
                        local_out,
                        recv_ptr,
                        sum_f32,
                        latent_sum,
                        latent_count,
                        stream,
                    )
                }
            }
            LocalOp::MoePostLatent {
                block,
                sublayer,
                from_peer_attn,
            } => {
                let st = carve_ffn_stage(ws, cfg, shared_w, rows)?;
                let (shared_out, latent_sum) = (st[1], st[3]);
                let latent_in = if from_peer_attn {
                    let peer = peer.context("TP2 MoePostLatent(from_peer_attn) without PeerExchange")?;
                    let latent_bytes = rows * cfg.moe.expert_latent_dim * 2;
                    view(peer.recv_buffer(rank_idx, attn)?, 0, latent_bytes)?
                } else {
                    latent_sum
                };
                let delta = ws.rows("delta", 0, rows, d, 2)?;
                // SAFETY: `device.run` selects `rank_idx`; `latent_in`, `latent_sum`, `delta`, and `shared_out` are bounds-checked views on `rank_idx` ordered on `stream`.
                unsafe {
                    let normed = ctx.run_moe_latent_norm(sublayer, latent_in, latent_sum)?;
                    ctx.run_moe_up_proj(sublayer, normed, delta)?;
                    ctx.wide_write_ffn(block, delta, Some(shared_out))
                }
            }
            LocalOp::ReadoutAndHead => {
                let x_rows = ws.rows("x", 0, rows, d, 2)?;
                let out_logits = view(logits_buf, 0, rows * cfg.vocab_size * 4)?;
                // SAFETY: `device.run` selects `rank_idx`; `x_rows` and `out_logits` are bounds-checked views on `rank_idx` ordered on `stream`.
                unsafe {
                    ctx.readout_final()?;
                    ctx.lm_head(rows, x_rows, out_logits)
                }
            }
            // SAFETY: `device.run` selects `rank_idx`; the readout writes this rank's `x` on `stream`.
            LocalOp::Readout => unsafe { ctx.readout_final() },
        })
    }

    /// Execute the static decode/verify `StepPlan`: rank-local sections replay/capture through
    /// `self.graphs`, while peer and Spark joins execute eagerly outside capture (and are skipped
    /// during startup warming).
    fn execute_decode_plan(
        &mut self,
        rows: usize,
        width: usize,
        speculative: bool,
        kind: ExpertV2SourceKind,
    ) -> Result<DeviceLogits> {
        let lane = self.decode_lane();
        let whole = self.whole_rows(self.logits.buffer, rows);
        let attn = Self::attn_slot(lane);
        let ffn = Self::ffn_slot(lane);
        let cfg = &self.cfg;
        let library = self.library;
        let ranks = &self.ranks;
        let peer = self.peer.as_ref();
        let logits_buf = self.logits.buffer;
        let plan = &self.step_plan;
        let active_graphs = self.graphs.as_ref().filter(|_| self.graph_active);
        let warming = active_graphs.is_some_and(JoinedGraphs::warming);
        let split = split_head(self.halves.as_ref(), ranks, peer, lane, logits_buf, active_graphs)?;
        let experts = &mut self.experts;
        let mut wave: Option<SparkWave> = None;
        let mut skip_spark_sublayer: Option<usize> = None;
        let online_streams: Vec<*mut std::ffi::c_void> =
            ranks.iter().map(|r| r.stream.raw).collect();
        let online_step_token = if !warming && experts.has_online_expert_cache() {
            // Do not bare-`?` before the caller's error/teardown boundary: return immediately
            // so `verify` abandons graphs and shuts down/drains the execution cleanly.
            // SAFETY: `online_streams` are each card's permanent decode lane stream; paired with
            // `end_online_expert_step_multi` below (including on error) and drained in `terminal_teardown`.
            match unsafe { experts.begin_online_expert_step_multi(&online_streams) } {
                Ok(token) => token,
                Err(err) => return Err(err),
            }
        } else {
            None
        };

        let result = (|| -> Result<DeviceLogits> {
            for chunk in &plan.chunks {
                match chunk {
                    StepChunk::Join(join) => {
                        if warming {
                            continue;
                        }
                        match *join {
                            JoinOp::PeerPush { from, slot, payload } => {
                                let peer = peer.context("TP2 PeerPush without PeerExchange")?;
                                let slot_idx = match slot {
                                    PeerSlot::Attn => attn,
                                    PeerSlot::Ffn => ffn,
                                };
                                let ws = &ranks[from].decode_ws;
                                let d = cfg.dim;
                                let latent = cfg.moe.expert_latent_dim;
                                let src = match payload {
                                    PeerPayload::PartialF32 => ws.rows("partial", 0, rows, d, 4)?,
                                    PeerPayload::DeltaBf16 => ws.rows("delta", 0, rows, d, 2)?,
                                    PeerPayload::Tp2RoutedLatent => {
                                        experts.trunk_tp2_output(from, rows, latent)?
                                    }
                                    PeerPayload::LatentSumBf16 => {
                                        let shared_w = (cfg.moe.expert_hidden_dim
                                            * cfg.moe.num_shared_experts)
                                            / ranks.len();
                                        carve_ffn_stage(ws, cfg, shared_w, rows)?[3]
                                    }
                                };
                                peer.push(from, slot_idx, src.ptr, src.bytes)?;
                            }
                            JoinOp::PeerSignal { from, slot } => {
                                let peer = peer.context("TP2 PeerSignal without PeerExchange")?;
                                let slot_idx = match slot {
                                    PeerSlot::Attn => attn,
                                    PeerSlot::Ffn => ffn,
                                };
                                peer.signal(from, slot_idx)?;
                            }
                            JoinOp::PeerWait { at, slot } => {
                                let peer = peer.context("TP2 PeerWait without PeerExchange")?;
                                let slot_idx = match slot {
                                    PeerSlot::Attn => attn,
                                    PeerSlot::Ffn => ffn,
                                };
                                peer.wait(at, slot_idx)?;
                            }
                            JoinOp::SparkDispatch { sublayer, .. } => {
                                ensure!(
                                    wave.is_none() && skip_spark_sublayer.is_none(),
                                    "NemoChonk SparkDispatch sublayer {sublayer} over unlanded wave"
                                );
                                let r0 = &ranks[0];
                                let ws0 = &r0.decode_ws;
                                let shared_w = (cfg.moe.expert_hidden_dim
                                    * cfg.moe.num_shared_experts)
                                    / ranks.len();
                                let st0 = carve_ffn_stage(ws0, cfg, shared_w, rows)?;
                                let (latent_down, ids, weights, wire_quant) =
                                    (st0[2], st0[5], st0[6], st0[7]);
                                if let Some((_, skip_spark)) = experts.partial_layer_state(sublayer) {
                                    ensure!(
                                        matches!(ranks.len(), 1 | 2),
                                        "NemoChonk partial expert cache supports 1 or 2 coordinator GPUs"
                                    );
                                    if ranks.len() == 2 {
                                        let peer_ref = peer.context("TP2 partial SparkDispatch without PeerExchange")?;
                                        let mut abort = || {
                                            let _ = peer_ref.publish_abort();
                                        };
                                        let latent = cfg.moe.expert_latent_dim;
                                        if skip_spark {
                                            r0.stream.device.run(|| {
                                                // SAFETY: `device.run` selects GPU 0; `latent_down`,
                                                // `ids`, `weights` are live stage views populated
                                                // by `MoeRouteAndDown`, and `Exl3Tp2[0].output()`
                                                // is independent of `stage` until `SparkLand`.
                                                unsafe {
                                                    let _ = experts.run_trunk_tp2_rank(
                                                        0,
                                                        UsagePhase::Decode,
                                                        sublayer,
                                                        rows,
                                                        latent,
                                                        latent_down,
                                                        ids,
                                                        weights,
                                                        r0.stream.raw,
                                                        &mut abort,
                                                    )?;
                                                    Ok(())
                                                }
                                            })?;
                                            skip_spark_sublayer = Some(sublayer);
                                        } else {
                                            let dispatched = r0.stream.device.run(|| {
                                                // SAFETY: `device.run` selects GPU 0; splits routes
                                                // on card 0, dispatches masked Spark wave FIRST,
                                                // then runs `Exl3Tp2[0]` into its FP32 output.
                                                unsafe {
                                                    let (rtx_ids, cold_masks) = experts
                                                        .split_partial_routes_on_card(
                                                            0,
                                                            library,
                                                            sublayer,
                                                            rows,
                                                            ids,
                                                            r0.stream.raw,
                                                        )?;
                                                    let dispatched = experts.dispatch_spark_masked(
                                                        &r0.decode.expert_input_quant,
                                                        r0.sm_count,
                                                        sublayer,
                                                        rows,
                                                        kind,
                                                        latent_down,
                                                        (ids, weights),
                                                        cold_masks,
                                                        wire_quant,
                                                        r0.stream.raw,
                                                    )?;
                                                    if let Err(err) = experts.run_trunk_tp2_rank(
                                                        0,
                                                        UsagePhase::Decode,
                                                        sublayer,
                                                        rows,
                                                        latent,
                                                        latent_down,
                                                        rtx_ids,
                                                        weights,
                                                        r0.stream.raw,
                                                        &mut abort,
                                                    ) {
                                                        experts.abort_spark(dispatched);
                                                        return Err(err);
                                                    }
                                                    Ok(dispatched)
                                                }
                                            })?;
                                            wave = Some(dispatched);
                                        }
                                    } else if skip_spark {
                                        r0.stream.device.run(|| {
                                            // SAFETY: `device.run` selects GPU 0; `latent_down`, `ids`,
                                            // `weights` are live stage views populated by `MoeRouteAndDown`,
                                            // and `partial.hot_latent` is independent of `stage` so it
                                            // survives mixer + shared execution until `SparkLand`.
                                            unsafe {
                                                let _ = experts.run_partial_rtx_into_hot_latent(
                                                    sublayer,
                                                    rows,
                                                    latent_down,
                                                    ids,
                                                    weights,
                                                    r0.stream.raw,
                                                )?;
                                                Ok(())
                                            }
                                        })?;
                                        skip_spark_sublayer = Some(sublayer);
                                    } else {
                                        let dispatched = r0.stream.device.run(|| {
                                            // SAFETY: `device.run` selects GPU 0; `split_routes_by_bitset`
                                            // splits `ids` into `(rtx_ids, cold_masks)`, masked Spark RDMA
                                            // launches FIRST, and RTX hot experts overlap in `partial.hot_latent`
                                            // while `latent_down` and `weights` remain live before mixer/shared.
                                            unsafe {
                                                let (rtx_ids, cold_masks) = experts
                                                    .split_partial_routes(
                                                        library,
                                                        sublayer,
                                                        rows,
                                                        ids,
                                                        r0.stream.raw,
                                                    )?;
                                                let dispatched = experts.dispatch_spark_masked(
                                                    &r0.decode.expert_input_quant,
                                                    r0.sm_count,
                                                    sublayer,
                                                    rows,
                                                    kind,
                                                    latent_down,
                                                    (ids, weights),
                                                    cold_masks,
                                                    wire_quant,
                                                    r0.stream.raw,
                                                )?;
                                                if let Err(err) = experts
                                                    .run_partial_rtx_into_hot_latent(
                                                        sublayer,
                                                        rows,
                                                        latent_down,
                                                        rtx_ids,
                                                        weights,
                                                        r0.stream.raw,
                                                    )
                                                {
                                                    experts.abort_spark(dispatched);
                                                    return Err(err);
                                                }
                                                Ok(dispatched)
                                            }
                                        })?;
                                        wave = Some(dispatched);
                                    }
                                } else {
                                    let dispatched = r0.stream.device.run(|| {
                                        // SAFETY: `device.run` selects rank 0; decode kinds copy these stage views into the link's
                                        // staging on `r0.stream` here, outside any graph, before a later section rewrites the stage.
                                        unsafe {
                                            experts.dispatch_spark(
                                                &r0.decode.expert_input_quant,
                                                r0.sm_count,
                                                sublayer,
                                                rows,
                                                kind,
                                                None,
                                                latent_down,
                                                (ids, weights),
                                                wire_quant,
                                                r0.stream.raw,
                                            )
                                        }
                                    })?;
                                    wave = Some(dispatched);
                                }
                            }
                            JoinOp::PartialTp2Dispatch { sublayer, .. } => {
                                ensure!(
                                    ranks.len() == 2,
                                    "NemoChonk PartialTp2Dispatch requires 2 coordinator GPUs"
                                );
                                let (_, skip_spark) = experts.partial_layer_state(sublayer)
                                    .with_context(|| {
                                        format!("NemoChonk PartialTp2Dispatch sublayer {sublayer} lacks partial cache state")
                                    })?;
                                let r1 = &ranks[1];
                                let ws1 = &r1.decode_ws;
                                let shared_w = (cfg.moe.expert_hidden_dim
                                    * cfg.moe.num_shared_experts)
                                    / 2;
                                let st1 = carve_ffn_stage(ws1, cfg, shared_w, rows)?;
                                let (latent_down, ids, weights) = (st1[2], st1[5], st1[6]);
                                let latent = cfg.moe.expert_latent_dim;
                                let peer_ref = peer.context("TP2 PartialTp2Dispatch without PeerExchange")?;
                                let mut abort = || {
                                    let _ = peer_ref.publish_abort();
                                };
                                r1.stream.device.run(|| {
                                    // SAFETY: `device.run` selects GPU 1; `latent_down`, `ids`, and
                                    // `weights` are live stage views populated by rank 1's
                                    // `MoeRouteAndDown`, and `Exl3Tp2[1].output()` is independent
                                    // of `stage` until `PeerPush(1, Attn, Tp2RoutedLatent)`.
                                    unsafe {
                                        let rtx_ids = if skip_spark {
                                            ids
                                        } else {
                                            experts
                                                .split_partial_routes_on_card(
                                                    1,
                                                    library,
                                                    sublayer,
                                                    rows,
                                                    ids,
                                                    r1.stream.raw,
                                                )?
                                                .0
                                        };
                                        let _ = experts.run_trunk_tp2_rank(
                                            1,
                                            UsagePhase::Decode,
                                            sublayer,
                                            rows,
                                            latent,
                                            latent_down,
                                            rtx_ids,
                                            weights,
                                            r1.stream.raw,
                                            &mut abort,
                                        )?;
                                        Ok(())
                                    }
                                })?;
                            }
                            JoinOp::SparkLand {
                                block,
                                sublayer,
                                partial_tp2,
                            } => {
                                let r0 = &ranks[0];
                                let ws0 = &r0.decode_ws;
                                let shared_w = (cfg.moe.expert_hidden_dim
                                    * cfg.moe.num_shared_experts)
                                    / ranks.len();
                                let latent_sum = carve_ffn_stage(ws0, cfg, shared_w, rows)?[3];
                                if partial_tp2 {
                                    let peer = peer.context("TP2 partial SparkLand without PeerExchange")?;
                                    let latent = cfg.moe.expert_latent_dim;
                                    let latent_count = rows * latent;
                                    let local_out = experts.trunk_tp2_output(0, rows, latent)?;
                                    let peer_f32 =
                                        view(peer.recv_buffer(0, attn)?, 0, latent_count * 4)?;
                                    if let Some(skipped) = skip_spark_sublayer.take() {
                                        ensure!(
                                            skipped == sublayer && wave.is_none(),
                                            "NemoChonk complete cached TP2 sublayer {skipped} landed on block {block} sublayer {sublayer}"
                                        );
                                        r0.stream.device.run(|| {
                                            // SAFETY: `PeerWait(0, Attn)` fenced `peer_f32`; `local_out`,
                                            // `peer_f32`, and `latent_sum` are disjoint buffers on GPU 0.
                                            unsafe {
                                                reduce_f32_to_bf16(
                                                    &r0.decode,
                                                    ws0,
                                                    0,
                                                    local_out,
                                                    peer_f32,
                                                    latent_sum,
                                                    latent_count,
                                                    r0.stream.raw,
                                                )
                                            }
                                        })?;
                                    } else {
                                        let landed = wave.as_ref().with_context(|| {
                                            format!("NemoChonk TP2 partial SparkLand block {block} sublayer {sublayer} without wave")
                                        })?;
                                        ensure!(
                                            landed.layer == sublayer && landed.rows == rows,
                                            "NemoChonk Spark wave (sublayer={}, rows={}) differs from block {block} (sublayer={sublayer}, rows={rows})",
                                            landed.layer,
                                            landed.rows
                                        );
                                        let r1 = &ranks[1];
                                        // SAFETY: `r1.stream` is GPU 1's live decode lane stream,
                                        // already past `PeerPush(1, Attn, Tp2RoutedLatent)` and
                                        // immediately before `PeerWait(1, Attn)` for GPU 0's landed
                                        // Spark latent sum; queued before `Waves::land` on GPU 0.
                                        unsafe {
                                            experts.spark_card_done(
                                                landed,
                                                1,
                                                r1.stream.device,
                                                r1.stream.raw,
                                            )?;
                                        }
                                        let hot = experts.hot_latent_slice(rows)?;
                                        r0.stream.device.run(|| {
                                            // SAFETY: `PeerWait(0, Attn)` fenced `peer_f32`; `hot`
                                            // (`partial.hot_latent`) and `latent_sum` (`stage[3]`)
                                            // are disjoint BF16 buffers on GPU 0 ordered on `r0.stream`.
                                            unsafe {
                                                reduce_f32_to_bf16(
                                                    &r0.decode,
                                                    ws0,
                                                    0,
                                                    local_out,
                                                    peer_f32,
                                                    hot,
                                                    latent_count,
                                                    r0.stream.raw,
                                                )?;
                                                let landed = wave.take().expect("checked wave present above");
                                                experts.land_spark_with_hot_latent(
                                                    landed,
                                                    rows,
                                                    latent_sum,
                                                    r0.stream.raw,
                                                )
                                            }
                                        })?;
                                    }
                                } else if let Some(skipped) = skip_spark_sublayer.take() {
                                    ensure!(
                                        skipped == sublayer && wave.is_none(),
                                        "NemoChonk complete cached sublayer {skipped} landed on block {block} sublayer {sublayer}"
                                    );
                                    let hot = experts.hot_latent_slice(rows)?;
                                    r0.stream.device.run(|| {
                                        // SAFETY: `hot` (`partial.hot_latent`) and `latent_sum` (`stage[3]`)
                                        // are disjoint BF16 latent buffers on GPU 0 ordered on `r0.stream`.
                                        unsafe {
                                            copy_device_ordered(
                                                library,
                                                latent_sum,
                                                hot,
                                                hot.bytes,
                                                r0.stream.raw,
                                            )
                                        }
                                    })?;
                                } else {
                                    let landed = wave.take().with_context(|| {
                                        format!("NemoChonk SparkLand block {block} sublayer {sublayer} without wave")
                                    })?;
                                    ensure!(
                                        landed.layer == sublayer && landed.rows == rows,
                                        "NemoChonk Spark wave (sublayer={}, rows={}) differs from block {block} (sublayer={sublayer}, rows={rows})",
                                        landed.layer,
                                        landed.rows
                                    );
                                    if experts.partial_layer_state(sublayer).is_some() {
                                        ensure!(
                                            ranks.len() == 1,
                                            "NemoChonk 2xRTX partial sublayer {sublayer} must land via partial_tp2 SparkLand"
                                        );
                                        r0.stream.device.run(|| {
                                            // SAFETY: `device.run` selects GPU 0; `latent_sum` is disjoint from
                                            // `partial.hot_latent` populated at `SparkDispatch`, both ordered on `r0.stream`.
                                            unsafe {
                                                experts.land_spark_with_hot_latent(
                                                    landed,
                                                    rows,
                                                    latent_sum,
                                                    r0.stream.raw,
                                                )
                                            }
                                        })?;
                                    } else {
                                        r0.stream.device.run(|| {
                                            // SAFETY: `device.run` selects rank 0; `latent_sum` is a live disjoint BF16 buffer ordered on `r0.stream`.
                                            unsafe { experts.land_spark(landed, latent_sum, r0.stream.raw) }
                                        })?;
                                    }
                                }
                            }
                        }
                    }
                    StepChunk::Section(sec) => {
                        Self::execute_section(
                            cfg,
                            library,
                            ranks,
                            peer,
                            logits_buf,
                            lane,
                            rows,
                            width,
                            speculative,
                            kind,
                            sec,
                            active_graphs,
                            warming,
                            experts,
                        )?;
                    }
                }
            }
            ensure!(
                wave.is_none() && skip_spark_sublayer.is_none(),
                "NemoChonk decode step finished with an unlanded Spark wave"
            );
            let Some(split) = &split else { return Ok(whole) };
            let x = ranks[1].decode_ws.rows("x", 0, rows, cfg.dim, 2)?;
            // SAFETY: the plan's readout ordered `x` on the head card's lane stream and its joins released
            // both decode-lane slots.
            unsafe { split.run(HeadInput::Target, rows, x, None) }
        })();
        if result.is_err() {
            if let Some(w) = wave.take() {
                experts.abort_spark(w);
            }
        }
        if online_step_token.is_some() {
            // SAFETY: paired with `begin_online_expert_step_multi` on the exact same card streams.
            let end_res =
                unsafe { experts.end_online_expert_step_multi(online_step_token, &online_streams) };
            if result.is_ok() {
                end_res?;
            }
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_section(
        cfg: &NemoChonkConfig,
        library: &'a NativeLibrary,
        ranks: &[Rank<'a>],
        peer: Option<&PeerExchange<'a>>,
        logits_buf: Buffer,
        lane: usize,
        rows: usize,
        width: usize,
        speculative: bool,
        kind: ExpertV2SourceKind,
        sec: &Section,
        graphs: Option<&JoinedGraphs<'a>>,
        warming: bool,
        experts: &mut RoutedExperts<'a>,
    ) -> Result<()> {
        if !sec.capturable {
            if warming {
                return Ok(());
            }
            for &op in &sec.ops {
                Self::run_decode_local_op(
                    cfg, library, ranks, peer, logits_buf, lane, rows, width, speculative, kind,
                    sec.rank, op, experts,
                )?;
            }
            return Ok(());
        }

        let ws = &ranks[sec.rank].decode_ws;
        if !warming {
            if let Some((block, has_indexer, indexer_source)) = sec.dsa_indexer {
                // Enforce shared-indexer reuse contract even when this DSA section replays from cache.
                let _ = check_dsa_indexer_reuse(
                    ws.last_indexer_block(),
                    block,
                    has_indexer,
                    indexer_source,
                )?;
            }
        }

        let run_ops = |experts: &mut RoutedExperts<'a>| -> Result<()> {
            if warming {
                if let Some((_, false, indexer_source)) = sec.dsa_indexer {
                    ws.set_last_indexer_block(indexer_source);
                }
            }
            for &op in &sec.ops {
                Self::run_decode_local_op(
                    cfg, library, ranks, peer, logits_buf, lane, rows, width, speculative, kind,
                    sec.rank, op, experts,
                )?;
            }
            Ok(())
        };

        match graphs {
            None => run_ops(experts)?,
            Some(graphs) => {
                let key = sec.key(rows, width, speculative);
                let stream = ranks[sec.rank].stream.raw;
                // SAFETY: `sec` holds only `sec.rank`'s rank-local launches over fixed persistent
                // operands (decode workspace, weights, KV/GDP banks, TP2 receive slots, and experts);
                // all pointers and launch scalars are deterministic functions of `key`.
                unsafe {
                    graphs.run(
                        sec.rank,
                        key,
                        stream,
                        experts,
                        |_| ws.last_indexer_block(),
                        run_ops,
                        |_, saved| ws.restore_last_indexer_block(saved),
                    )?;
                }
            }
        }

        if !warming {
            if let Some((block, true, _)) = sec.dsa_indexer {
                ws.set_last_indexer_block(block);
            }
        }
        Ok(())
    }

    /// Startup capture-only prewarm of the admitted rank-local decode, verify, and MTP graph
    /// working set (`warm_widths`, `<= 8,192` tokens on full pools) over final persistent operands.
    /// Under `GRAPH_PREWARM=on`, seals the graph bank upon completion so any unwarmed shape
    /// (e.g. token `8193+` / stride `> 128`) executes eagerly with zero steady-state captures.
    /// Respects `GRAPH_PREWARM=off` (no-op; leaves the bank unsealed for lazy first-miss capture).
    pub fn prewarm_graphs(&mut self) -> Result<()> {
        if !self.graphs.as_ref().is_some_and(JoinedGraphs::attached) {
            return Ok(());
        }
        let Some(_startup) = decode_graph::sites::startup(graphs::spans()) else {
            tracing::info!("NemoChonk startup graph prewarm skipped (GRAPH_PREWARM=off)");
            return Ok(());
        };
        let pool = self
            .ranks
            .iter()
            .map(|r| r.dsa.layout().pages())
            .min()
            .unwrap_or(0);
        let table = self.resolved.context.div_ceil(PAGE);
        let widths = warm_widths(pool, table);
        let slots = self.resolved.concurrency.min(pool.max(1));
        let capacity = self.resolved.decode_rows;
        let mtp_depth = self.drafter();
        let verify_rows = verify_warm_rows(slots, capacity, mtp_depth);
        let head = self.head_rank();

        self.drain()?;
        for (w_idx, &width) in widths.iter().enumerate() {
            // 1. Target decode (`1..=slots`) + MTP `DraftStep` (`1..=slots`) + MTP `DraftRecords` (`1..=slots`).
            for rows in 1..=slots {
                // SAFETY: permanent lane streams and persistent operands before readiness.
                unsafe {
                    self.graphs
                        .as_mut()
                        .context("NemoChonk graph owner absent")?
                        .begin_warm(Cycle::Decode)?;
                }
                self.graph_active = true;
                self.execute_decode_plan(rows, width, false, ExpertV2SourceKind::Decode)?;
                if self.mtp.is_some() {
                    let decode_lane = self.decode_lane();
                    let target = build_target(
                        &self.cfg,
                        self.library,
                        &self.ranks,
                        self.peer.as_ref(),
                        decode_lane,
                        self.halves.as_ref(),
                        self.logits.buffer,
                        self.graphs.as_ref().filter(|_| self.graph_active),
                    )?;
                    let mtp = self.mtp.as_ref().expect("checked mtp");
                    let experts = &mut self.experts;
                    self.ranks[head].stream.device.run(|| {
                        mtp.prewarm(&target, experts, rows, width, w_idx == 0, true)
                    })?;
                }
                self.complete()?;
            }

            // 2. Target speculative verify (`verify_warm_rows(slots, capacity, mtp_depth)`).
            if mtp_depth > 0 {
                for &rows in &verify_rows {
                    // SAFETY: permanent lane streams and persistent operands before readiness.
                    unsafe {
                        self.graphs
                            .as_mut()
                            .context("NemoChonk graph owner absent")?
                            .begin_warm(Cycle::Verify)?;
                    }
                    self.graph_active = true;
                    self.execute_decode_plan(rows, width, true, ExpertV2SourceKind::MtpVerify)?;
                    self.complete()?;
                }
                // 3. Remaining MTP `DraftRecords` row counts (`slots+1..=capacity`) once on base width
                //    so random accepted-token sums `1..=decode_rows` never trigger steady-state captures.
                if w_idx == 0 && self.mtp.is_some() {
                    for rows in (slots + 1)..=capacity {
                        // SAFETY: startup warm captures only persistent rank storage on each rank's local lane stream.
                        unsafe {
                            self.graphs
                                .as_mut()
                                .context("NemoChonk graph owner absent")?
                                .begin_warm(Cycle::Decode)?;
                        }
                        self.graph_active = true;
                        let decode_lane = self.decode_lane();
                        let target = build_target(
                            &self.cfg,
                            self.library,
                            &self.ranks,
                            self.peer.as_ref(),
                            decode_lane,
                            self.halves.as_ref(),
                            self.logits.buffer,
                            self.graphs.as_ref().filter(|_| self.graph_active),
                        )?;
                        let mtp = self.mtp.as_ref().expect("checked mtp");
                        let experts = &mut self.experts;
                        self.ranks[head].stream.device.run(|| {
                            mtp.prewarm(&target, experts, rows, width, true, false)
                        })?;
                        self.complete()?;
                    }
                }
            }
        }
        if let Some(graphs) = &self.graphs {
            graphs.seal_prewarmed();
        }
        tracing::info!(
            captures = self.graphs.as_ref().map_or(0, JoinedGraphs::progress),
            widths = ?widths,
            slots,
            verify_shapes = verify_rows.len(),
            sealed = true,
            "NemoChonk graph prewarm complete"
        );
        Ok(())
    }

    /// Run a single-sequence prefill forward with an optional per-block `wide_residual` dump
    /// hook (used strictly by `nemochonk-golden --bisect-layers` for M0-GPU layer bisection).
    pub fn run_prefill_with_block_dump(
        &mut self,
        p: &Placement,
        tokens: &[u32],
        mut on_block: Option<BlockDumpHook<'_>>,
    ) -> Result<Vec<f32>> {
        self.require_live()?;
        ensure!(self.resolved.kv.dsa.bms_layout().is_none(), "BMS block dumps unavailable");
        let rows = tokens.len();
        ensure!(
            rows > 0 && rows <= self.ranks[0].units[0].rows,
            "bisect rows {rows} out of unit range"
        );
        let unit = Unit::single(0..rows, self.cfg.blocks.len());
        self.begin_prefill_unit(&unit, p, p.len + rows, tokens, &MediaChunk::default())?;
        let head = self.head_rank();
        self.with_prefill_expert_step(|this| {
            for block_idx in unit.layers.clone() {
                this.attention(block_idx, &unit)?;
                match this.route(block_idx) {
                    FfnRoute::Local => this.local_ffn(block_idx, &unit)?,
                    FfnRoute::Spark => {
                        let ticket = this.send_experts(block_idx, &unit)?;
                        this.land_experts(block_idx, &unit, ticket)?;
                    }
                }
                if let Some(hook) = on_block.as_deref_mut() {
                    this.drain_and_check_spark()?;
                    let wr = this.ranks[head].units[0].rows(
                        "wide_residual",
                        0,
                        rows,
                        this.cfg.wide_residual.num_residuals * this.cfg.dim,
                        2,
                    )?;
                    hook(block_idx, wr, rows)?;
                }
            }
            Ok(())
        })?;
        let ctx = self.step_ctx(head, false, 0, rows);
        let last_x = ctx.ws.rows("x", rows - 1, 1, self.cfg.dim, 2)?;
        self.ranks[head].stream.device.run(|| {
            // SAFETY: `device.run` selects `head`; `ctx` holds its live workspace and readout weights.
            unsafe { ctx.readout_final() }
        })?;
        let logits = self.project_eagerly(&ctx, 1, last_x)?;
        if let Some(peer) = &self.peer {
            peer.signal(1, Self::attn_slot(0))?;
            peer.wait(0, Self::attn_slot(0))?;
        }
        self.drain_and_check_spark()?;
        self.commit_unit(&unit)?;
        logits.row_host(self.library, 0)
    }

    /// Drain all rank streams and immediately check `spark_waves::healthy()` before reading
    /// device state or emitting bisect dumps / logits (a failed remote Spark wave can release
    /// device waits over invalid data; `shared/spark_waves.rs`).
    fn drain_and_check_spark(&self) -> Result<()> {
        drain_then_check_spark(
            || self.drain(),
            self.experts.has_spark(),
            crate::shared::spark_waves::healthy,
        )
    }

    fn terminal_teardown(&mut self) -> Result<()> {
        if let Some(graphs) = &mut self.graphs {
            graphs.abandon();
        }
        self.graph_active = false;
        struct LiveHooks<'r, 'a> {
            device0: crate::shared::memory::device::Device<'a>,
            ranks: &'r [Rank<'a>],
            partial: &'r Option<super::experts::PartialExpertCache<'a>>,
            spark: &'r mut Option<super::experts::SparkExperts<'a>>,
            graphs: &'r mut Option<JoinedGraphs<'a>>,
        }
        impl TerminalHooks for LiveHooks<'_, '_> {
            fn quiesce_spark(&mut self) -> Result<()> {
                if let Some(spark) = self.spark.as_mut() {
                    self.device0.run(|| spark.link().terminal_quiesce())?;
                }
                Ok(())
            }
            fn drain_local(&mut self) -> Result<()> {
                for rank in self.ranks {
                    rank.stream.drain()?;
                }
                Ok(())
            }
            fn finish_post_compute(&mut self) -> Result<()> {
                let device0 = self.device0;
                let partial = self.partial;
                let spark = &mut self.spark;
                let graphs = &mut self.graphs;
                finish_post_compute_steps(
                    || {
                        if let Some(partial) = partial.as_ref() {
                            device0.run(|| partial.drain_repack_shutdown())?;
                        }
                        Ok(())
                    },
                    || {
                        if let Some(spark) = spark.as_mut() {
                            let link = spark.link();
                            device0.run(|| {
                                link.terminal_drain_copies()?;
                                link.terminal_release()
                            })?;
                        }
                        Ok(())
                    },
                    || {
                        if let Some(graphs) = graphs.as_mut() {
                            // SAFETY: every lane stream, repack stream, and Spark consumer drained above.
                            unsafe { graphs.clear_drained()? };
                        }
                        Ok(())
                    },
                )
            }
        }
        let mut hooks = LiveHooks {
            device0: self.ranks[0].stream.device,
            ranks: &self.ranks,
            partial: &self.experts.partial,
            spark: &mut self.experts.spark,
            graphs: &mut self.graphs,
        };
        run_terminal_teardown(
            self.peer.as_ref(),
            &mut hooks,
            self.mtp.as_ref().map(NemoChonkMtp::draft_staging),
        )
    }

    fn drain(&self) -> Result<()> {
        for rank in &self.ranks {
            rank.stream.drain()?;
        }
        Ok(())
    }
}

pub(super) trait TerminalHooks {
    fn quiesce_spark(&mut self) -> Result<()>;
    fn drain_local(&mut self) -> Result<()>;
    fn finish_post_compute(&mut self) -> Result<()>;
}

/// Independent post-compute terminal cleanup sequence:
/// 1. Drain the partial expert cache repack stream.
/// 2. Always attempt independent Spark copy draining and registration release even if repack
///    draining failed (compute lanes have already drained), preserving both errors if both fail.
/// 3. Clear drained CUDA graphs only after both repack and Spark cleanup succeed.
fn finish_post_compute_steps(
    drain_repack: impl FnOnce() -> Result<()>,
    cleanup_spark: impl FnOnce() -> Result<()>,
    clear_graphs: impl FnOnce() -> Result<()>,
) -> Result<()> {
    let repack_res = drain_repack();
    let spark_res = cleanup_spark();
    match (repack_res, spark_res) {
        (Ok(()), Ok(())) => clear_graphs(),
        (Err(repack_err), Ok(())) => Err(repack_err),
        (Ok(()), Err(spark_err)) => Err(spark_err),
        (Err(repack_err), Err(spark_err)) => Err(repack_err.context(format!(
            "Spark terminal teardown also failed: {spark_err:#}"
        ))),
    }
}

/// Ordered terminal teardown obeying [`crate::shared::peer_split::TerminalOwner`]:
/// 1. Publish peer abort words (so any blocked TP2 wait unblocks before any compute drain).
/// 2. Quiesce Spark RDMA links before draining compute streams.
/// 3. Drain compute streams (`peer.drain_compute()` on TP2: both `rank 0` and `head`; otherwise
///    `hooks.drain_local()` on 1×RTX).
/// 4. Drain external Spark copies / release registrations and clear drained graphs.
/// 5. Finish peer terminal state and finalize `MtpDraftStaging` (`Idle` after clean drain;
///    permanently `Retained` + library quarantine on any teardown failure so `Drop` never frees
///    pinned host memory backing potentially live GPU DMA).
pub(super) fn run_terminal_teardown(
    peer: Option<&PeerExchange<'_>>,
    hooks: &mut impl TerminalHooks,
    draft_staging: Option<&workspace::MtpDraftStaging<'_>>,
) -> Result<()> {
    let owners: Vec<&dyn TerminalOwner> = peer
        .into_iter()
        .map(|p| p as &dyn TerminalOwner)
        .collect();
    let result = (|| {
        publish_all(&owners)?;
        hooks.quiesce_spark()?;
        drain_all(&owners)?;
        if peer.is_none() {
            hooks.drain_local()?;
        }
        hooks.finish_post_compute()
    })();
    finish_all(&owners, result.is_ok());
    if let Some(staging) = draft_staging {
        staging.finish_terminal(result.is_ok());
    }
    result
}

impl Drop for NemoChonkExecution<'_> {
    fn drop(&mut self) {
        // Quiesce QPs, drain streams/copies, and release Spark registrations before any
        // `RequestPlane` backing allocation or workspace can drop.
        crate::shared::decode_graph::fatal_drain(
            self.shutdown(),
            "NemoChonk execution owner drop",
        );
    }
}

fn drain_then_check_spark(
    drain: impl FnOnce() -> Result<()>,
    has_spark: bool,
    check_healthy: impl FnOnce() -> Result<()>,
) -> Result<()> {
    drain()?;
    if has_spark {
        check_healthy()?;
    }
    Ok(())
}

impl<'a> NextnExecution<'a, Placement> for NemoChonkExecution<'a> {
    type Ticket = Ticket;

    fn library(&self) -> &'a NativeLibrary {
        self.library
    }

    fn require_live(&self) -> Result<()> {
        ensure!(
            self.terminal == Terminal::Live,
            "NemoChonk execution is no longer live ({:?})",
            self.terminal
        );
        if let Some(peer) = &self.peer {
            peer.require_live()?;
        }
        if self.experts.has_spark() {
            crate::shared::spark_waves::healthy()?;
        }
        Ok(())
    }

    fn shutdown(&mut self) -> Result<()> {
        if let Some(outcome) = self.terminal.retire() {
            return outcome;
        }
        // A rejected submission or failed drain may have changed any rank's
        // indexer, KV or staging. Retire shared banks before draining so even
        // surviving prefix owners cannot rebind a partially updated bank.
        for rank in &self.ranks {
            if let Some(target) = &rank.bms_decode {
                target.retire();
            }
        }
        let result = self.terminal_teardown();
        self.terminal.finish(result)
    }

    fn selector_ready(&mut self, selector: &mut TokenSelector<'a>) -> Result<()> {
        super::ready::selector_ready(selector, &self.resolved.devices, &self.selector_owners)
    }

    fn route(&self, block_idx: usize) -> FfnRoute {
        match self.cfg.blocks.get(block_idx).map(|b| b.ffn) {
            Some(BlockFfn::Moe { sublayer }) if !self.experts.has_trunk(sublayer) => FfnRoute::Spark,
            _ => FfnRoute::Local,
        }
    }

    fn verify_bucket_rows(&self, rows: usize) -> usize {
        rows
    }

    fn verify_explore_bucket(&self, _rows: usize) -> Option<usize> {
        None
    }

    fn coverage(&self) -> Option<Rc<LaunchCoverage>> {
        self.graphs.as_ref().map(JoinedGraphs::coverage)
    }

    fn replayed(&self) -> u64 {
        self.graphs.as_ref().map_or(0, JoinedGraphs::replayed)
    }

    fn attention(&mut self, block_idx: usize, unit: &Unit) -> Result<()> {
        let st = self.unit_info(unit)?;
        ensure!(st.early.is_none(), "NemoChonk previous Spark send hook was skipped");
        let PrefillStart::Spark { signal } = prefill_start(
            &self.cfg, block_idx, self.ranks.len(), self.route(block_idx) == FfnRoute::Spark,
        ) else {
            return self.run_prefill_mixer(block_idx, unit, false);
        };
        // The executor schedules Attention and Send together in one admitted slot.
        // Publish all KV/recurrent state here. Only the ticket crosses into Send.
        let wave = self.dispatch_prefill(block_idx, unit, signal)?;
        if let Err(err) = self.run_prefill_mixer(block_idx, unit, true) {
            self.experts.abort_spark(wave);
            return Err(err);
        }
        self.unit_state[unit.slot].as_mut().expect("live unit").early =
            Some(Ticket { slot: unit.slot, block_idx, wave });
        Ok(())
    }

    fn local_ffn(&mut self, block_idx: usize, unit: &Unit) -> Result<()> {
        let rows = self.unit_info(unit)?.rows;
        self.run_ffn_all(
            block_idx,
            false,
            unit.slot,
            unit.slot,
            rows,
            ExpertV2SourceKind::Prefill,
        )
    }

    fn send_experts(&mut self, block_idx: usize, unit: &Unit) -> Result<Ticket> {
        let rows = self.unit_info(unit)?.rows;
        let wave = if self.cfg.moe.shortcut_moe_pos1 {
            let ticket = self.unit_state[unit.slot].as_mut().and_then(|st| st.early.take())
                .context("missing early NemoChonk Spark dispatch")?;
            if ticket.block_idx != block_idx || ticket.slot != unit.slot {
                self.experts.abort_spark(ticket.wave);
                bail!("early NemoChonk Spark dispatch belongs to another block or slot");
            }
            ticket.wave
        } else {
            // Without a shortcut, the router needs the post-mixer residual.
            self.dispatch_prefill(block_idx, unit, false)?
        };
        if self.ranks.len() == 2 {
            let BlockFfn::Moe { sublayer } = self.cfg.blocks[block_idx].ffn else {
                self.experts.abort_spark(wave);
                bail!("NemoChonk send_experts called on non-MoE block {block_idx}");
            };
            // Overlap split shared experts on BOTH ranks with the in-flight Spark RDMA wave;
            // the bidirectional `ffn` exchange also guarantees `attn` is free before `land_experts`.
            let skip_r0_wide_read = !self.cfg.moe.shortcut_moe_pos1;
            if let Err(err) = self.run_tp2_shared_all(
                sublayer,
                false,
                unit.slot,
                unit.slot,
                rows,
                skip_r0_wide_read,
            ) {
                self.experts.abort_spark(wave);
                return Err(err);
            }
            // When 2×RTX split prefill ran GPU 0's TP2 hot-expert half during dispatch, run GPU 1's
            // matching TP2 hot-expert half here while the Spark wave is in flight; `run_moe_route_and_down`
            // writes only `stage[2,4,5,6]` so `stage[1]` (`shared_out_1`) stays intact until `land_experts`.
            if wave.has_hot() {
                let d = self.cfg.dim;
                let card1_res = (|| -> Result<()> {
                    let routed_in = if self.cfg.moe.shortcut_moe_pos1 {
                        self.ranks[1].units[unit.slot].rows("update", 0, rows, d, 2)?
                    } else {
                        self.ranks[1].units[unit.slot].rows("x", 0, rows, d, 2)?
                    };
                    let (latent_down, ids, weights, _) = {
                        let ctx1 = self.step_ctx(1, false, unit.slot, rows);
                        self.ranks[1].stream.device.run(|| {
                            // SAFETY: rank 1 owns `routed_in`, its unit workspace, and weights on its stream.
                            unsafe { ctx1.run_moe_route_and_down(sublayer, routed_in) }
                        })?
                    };
                    let r1_stream = self.ranks[1].stream.raw;
                    let lib = self.library;
                    let peer_ref = self.peer.as_ref().context("TP2 split prefill without PeerExchange")?;
                    let mut abort = || {
                        let _ = peer_ref.publish_abort();
                    };
                    let experts = &mut self.experts;
                    self.ranks[1].stream.device.run(|| {
                        // SAFETY: rank 1 is active; `latent_down`, `ids`, `weights` were populated
                        // above on `r1_stream`, and `prefill.hot[1][unit.slot]` is live until land.
                        unsafe {
                            let _ = experts.run_partial_prefill_tp2_card1(
                                lib,
                                sublayer,
                                unit.slot,
                                rows,
                                latent_down,
                                (ids, weights),
                                r1_stream,
                                &mut abort,
                            )?;
                            Ok(())
                        }
                    })
                })();
                if let Err(err) = card1_res {
                    self.experts.abort_spark(wave);
                    return Err(err);
                }
            }
        }
        Ok(Ticket {
            slot: unit.slot,
            block_idx,
            wave,
        })
    }

    fn land_experts(&mut self, block_idx: usize, unit: &Unit, ticket: Ticket) -> Result<()> {
        if ticket.slot != unit.slot || ticket.block_idx != block_idx {
            self.experts.abort_spark(ticket.wave);
            bail!(
                "NemoChonk Spark wave (slot={}, block={}) landed on (slot={}, block={block_idx})",
                ticket.slot,
                ticket.block_idx,
                unit.slot
            );
        }
        let rows = match self.unit_info(unit) {
            Ok(state) => state.rows,
            Err(err) => {
                self.experts.abort_spark(ticket.wave);
                return Err(err);
            }
        };
        if self.ranks.len() == 1 {
            let ctx = StepCtx {
                cfg: &self.cfg,
                phase: &self.ranks[0].prefill,
                weights: &self.ranks[0].weights,
                ws: &self.ranks[0].units[unit.slot],
                library: self.library,
                stream: self.ranks[0].stream.raw,
                rows,
                sm_count: self.ranks[0].sm_count,
            };
            let mut pending = PendingSpark { experts: &mut self.experts, wave: Some(ticket.wave) };
            return self.ranks[0].stream.device.run(|| {
                // SAFETY: `device.run` selects rank 0; `ticket.wave` was validated for `(slot, block_idx)`
                // above and `ctx` owns unit `unit.slot`'s workspace on rank 0's stream.
                unsafe { ctx.land_spark_ffn(block_idx, &mut pending) }
            });
        }
        let BlockFfn::Moe { sublayer } = self.cfg.blocks[block_idx].ffn else {
            self.experts.abort_spark(ticket.wave);
            bail!("NemoChonk land_experts called on non-MoE block {block_idx}");
        };
        self.finish_spark_tp2(
            block_idx,
            sublayer,
            false,
            unit.slot,
            unit.slot,
            rows,
            ticket.wave,
        )
    }

    fn end_unit(&mut self, unit: &Unit) -> Result<()> {
        let rows = self.unit_info(unit)?.rows;
        // All prefill rows are kept, so the last open page can seal after
        // attention, before logits. Decode must wait for acceptance.
        if let Some(batch) = self.unit_state[unit.slot].as_mut().and_then(|st| st.staged.take()) {
            batch.commit(&self.ranks, None, Some(unit.slot))?;
        }
        let head = self.head_rank();
        let ctx = self.step_ctx(head, false, unit.slot, rows);
        self.ranks[head].stream.device.run(|| {
            // SAFETY: `device.run` selects `head`; `ctx` workspace and final readout weights live on `head`.
            unsafe { ctx.readout_final() }
        })?;
        if let Some(mtp) = &self.mtp {
            let unit_rows = usize::try_from(self.resolved.prefill.unit_rows)?;
            let offset = unit.slot * unit_rows;
            ensure!(
                offset + rows <= mtp.capture_capacity()?,
                "NemoChonk prefill capture {} exceeds MTP capture capacity {}",
                offset + rows,
                mtp.capture_capacity()?
            );
            let src = ctx.ws.rows("x", 0, rows, self.cfg.dim, 2)?;
            let dst = mtp.capture_rows(offset, rows)?;
            self.ranks[head].stream.device.run(|| {
                // SAFETY: `src` (`ws.plane("x")`) and `dst` (`mtp` capture plane) are disjoint,
                // bounds-checked buffers on `head`'s device ordered on `head`'s stream.
                unsafe {
                    copy_device_ordered(
                        self.library,
                        dst,
                        src,
                        src.bytes,
                        self.ranks[head].stream.raw,
                    )
                }
            })?;
        }
        if let Some(peer) = &self.peer {
            // Exit fence proves rank 1 finished reading the last block's `ffn` slot before rank 0
            // can reuse `ffn` in the next unit's `embed_wide` on this slot.
            let attn = Self::attn_slot(unit.slot);
            peer.signal(1, attn)?;
            peer.wait(0, attn)?;
        }
        Ok(())
    }

    fn head(&mut self, unit: &Unit, rows: Range<usize>) -> Result<DeviceLogits> {
        let unit_rows = self.unit_info(unit)?.rows;
        self.head_in_slot(unit.slot, unit_rows, rows)
    }

    fn commit_unit(&mut self, unit: &Unit) -> Result<()> {
        if let Some(slot) = self.unit_state.get_mut(unit.slot) {
            *slot = None;
        }
        Ok(())
    }

    fn accept(&mut self, kept: &[Kept]) -> Result<()> {
        let commit = |batch: bms::Batch| {
            batch.commit(&self.ranks, Some(kept), None)
        };
        let verified_rows = match self.verified.take().context("NemoChonk accept without active step")? {
            PendingAcceptance::Decode(batch) => return commit(batch),
            PendingAcceptance::Verify { rows, staged } => {
                if let Some(batch) = staged {
                    commit(batch)?;
                }
                rows
            }
        };
        let active: Vec<&Kept> = kept
            .iter()
            .filter(|k| k.kept.is_some_and(|n| n > 0))
            .collect();
        if active.is_empty() {
            return Ok(());
        }
        let seqs = active.len();
        let mut table = Vec::with_capacity(seqs * 3);
        for k in &active {
            table.push(i32::try_from(k.slot)?);
        }
        for k in &active {
            table.push(i32::try_from(k.first_row)?);
        }
        for k in &active {
            let keep = k.kept.unwrap_or(0);
            ensure!(
                k.first_row + keep <= verified_rows,
                "NemoChonk gdp_commit keep range exceeds verified rows"
            );
            table.push(i32::try_from(keep)?);
        }
        let bytes = le_bytes(&table, i32::to_le_bytes);

        for rank in &self.ranks {
            let commit = rank
                .commit
                .as_ref()
                .context("NemoChonk accept without bound gdp_commit program")?;
            let [state, conv_state, replay] = rank.gdp.commit_operands()?;
            validate_commit_table(
                &table,
                seqs,
                rank.gdp.layout().slots(),
                commit.layout.replay_rows,
            )?;
            let tables_buf = view(rank.decode_ws.plane("gdp.tables")?, 0, bytes.len())?;
            rank.stream.device.run(|| {
                // SAFETY: `validate_commit_table` verified every slot/row range against `rank.gdp`
                // and `commit.layout.replay_rows`; `gdp.tables` was reserved on `rank.stream` and
                // `state`/`conv_state`/`replay` are owned by `rank.gdp` on `rank.stream.device`.
                unsafe {
                    rank.decode_ws
                        .upload(self.library, "gdp.tables", &bytes, rank.stream.raw)?;
                    commit.launch(
                        GdpCommitBatch {
                            sequences: seqs,
                            layers: rank.gdp.layout().layers(),
                            slots: rank.gdp.layout().slots(),
                            state,
                            conv_state,
                            replay,
                            tables: tables_buf,
                        },
                        rank.stream.raw,
                    )?;
                    Ok(())
                }
            })?;
        }
        Ok(())
    }

    fn cancel(&mut self, _p: &Placement) -> Result<()> {
        self.verified = None;
        if self.graph_active {
            self.complete()?;
        }
        Ok(())
    }

    fn complete(&mut self) -> Result<()> {
        self.complete_inner(false)
    }

    fn drafter(&self) -> usize {
        if self.mtp.is_some() {
            self.resolved.mtp
        } else {
            0
        }
    }

    fn mtp_draft(
        &mut self,
        proposals: &[Propose],
        select: &mut dyn FnMut(&DeviceLogits, &[u64]) -> Result<Vec<u32>>,
    ) -> Result<Vec<Vec<u32>>> {
        ensure!(
            !self.graph_active && self.verified.is_none(),
            "NemoChonk MTP draft inside an open step"
        );
        ensure!(self.mtp.is_some(), "NemoChonk mtp_draft without mounted drafter");
        if self.graphs.as_ref().is_some_and(JoinedGraphs::attached) {
            // SAFETY: lane streams and banks are live and owned exclusively by this execution.
            unsafe {
                self.graphs
                    .as_mut()
                    .context("NemoChonk graph owner absent")?
                    .begin(Cycle::Decode)?;
            }
            self.graph_active = true;
        }
        let head = self.head_rank();
        let decode_lane = self.decode_lane();
        let drafted = build_target(
            &self.cfg,
            self.library,
            &self.ranks,
            self.peer.as_ref(),
            decode_lane,
            self.halves.as_ref(),
            self.logits.buffer,
            self.graphs.as_ref().filter(|_| self.graph_active),
        )
        .and_then(|target| {
            let mtp = self.mtp.as_ref().expect("checked mtp");
            let experts = &mut self.experts;
            self.ranks[head]
                .stream
                .device
                .run(|| mtp.draft(&target, experts, proposals, select))
        });
        match drafted {
            Ok(drafts) => self.complete().map(|()| drafts),
            Err(error) => {
                if let Some(graphs) = &mut self.graphs {
                    graphs.abandon();
                }
                self.graph_active = false;
                Err(error)
            }
        }
    }

    fn mtp_discard(&mut self, slot: usize) -> Result<()> {
        if let Some(mtp) = &self.mtp {
            mtp.pages.discard(slot)?;
        }
        Ok(())
    }
}

impl<'a> Execution<'a> for NemoChonkExecution<'a> {
    fn with_prefill_expert_step(&mut self, run: impl FnOnce(&mut Self) -> Result<()>) -> Result<()> {
        if !self.experts.splits_prefill() {
            return run(self);
        }
        let streams: Vec<*mut std::ffi::c_void> = self.ranks.iter().map(|r| r.stream.raw).collect();
        // SAFETY: `streams` are each card's permanent lane stream, and `terminal_teardown` drains them.
        unsafe {
            super::experts::in_online_expert_step_multi(
                self,
                |this| &mut this.experts,
                &streams,
                run,
            )
        }
    }

    fn exact_row_graphs(&self) -> bool {
        self.graphs.as_ref().is_some_and(JoinedGraphs::attached)
    }

    fn prepare_packed_tables(&mut self, placements: &[(&Placement, usize)]) -> Result<Vec<usize>> {
        let staged = if self.resolved.kv.dsa.bms_layout().is_some() {
            self.require_bms_idle()?;
            let members = placements.iter().map(|(p, end)| {
                Ok((p.slot, p.len, p.pages.as_slice(), end.checked_sub(p.len).context("BMS packed frontier")?))
            }).collect::<Result<Vec<_>>>()?;
            Some(bms::Batch::prefill(&members, self.resolved.concurrency, self.ranks[0].dsa.layout().pages())?)
        } else {
            None
        };
        let capacity_entries = self.ranks[0].decode_ws.plane("page_table")?.bytes / 4;
        let specs: Vec<(&[u32], usize)> = placements
            .iter()
            .map(|(p, end)| (p.pages.as_slice(), *end))
            .collect();
        let (table, offsets) = encode_packed_page_tables(&specs, capacity_entries)?;
        let bytes = le_bytes(&table, i32::to_le_bytes);
        let lib = self.library;
        for rank in &self.ranks {
            let stream = rank.stream.raw;
            rank.stream.device.run(|| {
                // SAFETY: `device.run` selects `rank`; `decode_ws.page_table` was reserved on `rank.stream` and `bytes` fits within capacity.
                unsafe { rank.decode_ws.upload(lib, "page_table", &bytes, stream) }
            })?;
        }
        self.packed_bms = staged.map(|batch| bms::Packed::new(batch, table, offsets.clone()));
        Ok(offsets)
    }

    fn begin_prefill_unit(
        &mut self,
        unit: &Unit,
        p: &Placement,
        call_end: usize,
        tokens: &[u32],
        media: &MediaChunk,
    ) -> Result<()> {
        ensure!(
            unit.slot < self.ranks[0].units.len(),
            "NemoChonk unit slot {} outside admitted waves",
            unit.slot
        );
        let rows = tokens.len();
        ensure!(rows == unit.rows.len(), "NemoChonk unit token count mismatch");
        let start = p.len.checked_add(unit.rows.start).context("prefill start overflow")?;
        let staged = if self.resolved.kv.dsa.bms_layout().is_some() {
            self.require_bms_idle()?;
            ensure!(
                unit.slot == 0 && unit.segments.is_empty()
                    && ((unit.index == 0 && unit.rows.start == 0)
                        || (unit.index > 0 && unit.barrier && unit.rows.start > 0 && start % PAGE == 0)),
                "BMS prefill requires a serialized singleton"
            );
            Some(bms::Batch::singleton(
                (p.slot, start, &p.pages, rows), call_end,
                self.resolved.concurrency, self.ranks[0].dsa.layout().pages(),
            )?)
        } else {
            None
        };
        let tables = Tables::prefill(p.slot, start, &p.pages, rows)?;
        self.upload_tables(false, unit.slot, &tables)?;
        self.embed_wide(false, unit.slot, unit.slot, tokens, media)?;
        if let Some(batch) = &staged {
            // Publish the singleton scope only after every rank is ready.
            batch.upload_interior(&self.ranks, unit.slot)?;
            let scope = workspace::BmsSingleton { start, rows, call_end };
            for rank in &self.ranks {
                rank.units[unit.slot].bms_singleton.set(Some(scope));
            }
        }
        self.unit_state[unit.slot] = Some(UnitState {
            early: None,
            staged,
            rows,
            pages: tables.table_width,
            segments: Vec::new(),
        });
        Ok(())
    }

    fn begin_packed_unit(
        &mut self,
        unit: &Unit,
        segments: &[PackedSegmentRef<'_>],
        tokens: &[u32],
    ) -> Result<()> {
        ensure!(
            unit.slot < self.ranks[0].units.len(),
            "NemoChonk unit slot {} outside admitted waves",
            unit.slot
        );
        let rows = tokens.len();
        ensure!(rows == unit.rows.len(), "NemoChonk packed unit token count mismatch");
        let staged = if self.resolved.kv.dsa.bms_layout().is_some() {
            Some(self.packed_bms.take().context("missing packed BMS table")?.consume(segments)?)
        } else {
            None
        };
        let tables = Tables::prefill_packed(segments)?;
        ensure!(tables.rows() == rows, "NemoChonk packed unit row count mismatch");
        let mut layouts = Vec::with_capacity(segments.len());
        let mut cursor = 0usize;
        for seg in segments {
            let end = seg.start + seg.rows;
            layouts.push(UnitSegmentLayout {
                first: cursor,
                rows: seg.rows,
                page_table_offset: seg.page_table_offset,
                table_width: end.div_ceil(PAGE),
            });
            cursor += seg.rows;
        }
        self.upload_tables(false, unit.slot, &tables)?;
        self.embed_wide(false, unit.slot, unit.slot, tokens, &MediaChunk::default())?;
        if let Some(batch) = &staged {
            batch.upload_interior(&self.ranks, unit.slot)?;
        }
        self.unit_state[unit.slot] = Some(UnitState {
            early: None,
            staged,
            rows,
            pages: 0,
            segments: layouts,
        });
        Ok(())
    }

    fn head_retained(&mut self, unit: &Unit, rows: Range<usize>) -> Result<DeviceLogits> {
        self.head_in_slot(unit.slot, unit.rows.len(), rows)
    }

    fn verify(
        &mut self,
        sequences: &[(&mut Placement, &[u32])],
        step: Step,
        media: &MediaChunk,
    ) -> Result<DeviceLogits> {
        self.require_bms_idle()?;
        ensure!(
            self.verified.is_none(),
            "NemoChonk step started before previous acceptance"
        );
        ensure!(
            !self.graph_active,
            "NemoChonk decode/verify started before previous graph cycle completed"
        );
        ensure!(
            step.rows > 0
                && step.rows <= self.resolved.decode_rows
                && step.capacity == self.resolved.decode_rows,
            "NemoChonk decode/verify step {step:?} exceeds DECODE_ROWS {}",
            self.resolved.decode_rows
        );
        let speculative = step.mode == VerifyMode::Verify;
        let seq_args: Vec<(usize, usize, &[u32], usize)> = sequences
            .iter()
            .map(|(p, toks)| (p.slot, p.len, p.pages.as_slice(), toks.len()))
            .collect();
        let pool = self.ranks[0].dsa.layout().pages();
        let staged = self.resolved.kv.dsa.bms_layout()
            .map(|_| bms::Batch::prepare(&seq_args, self.resolved.concurrency, pool))
            .transpose()?;
        let tables = Tables::decode(
            &seq_args,
            pool,
            self.resolved.context.div_ceil(PAGE),
        )?;
        ensure!(tables.rows() == step.rows, "NemoChonk verify row count mismatch");
        let tokens: Vec<u32> = sequences
            .iter()
            .flat_map(|(_, toks)| toks.iter().copied())
            .collect();
        let lane = self.decode_lane();
        self.upload_tables(true, 0, &tables)?;
        self.embed_wide(true, 0, lane, &tokens, media)?;

        let cycle = step
            .mode
            .graph_cycle(self.graphs.as_ref().is_some_and(JoinedGraphs::attached));
        if let Some(cycle) = cycle {
            // SAFETY: lane streams and banks are live and owned exclusively by this execution.
            unsafe {
                self.graphs
                    .as_mut()
                    .context("NemoChonk graph owner absent")?
                    .begin(cycle)?;
            }
            self.graph_active = true;
        }

        let expert_kind = if speculative {
            ExpertV2SourceKind::MtpVerify
        } else {
            ExpertV2SourceKind::Decode
        };
        if !self.graphs.as_ref().is_some_and(JoinedGraphs::warming) {
            self.experts.decoding(sequences.len());
        }
        let result =
            self.execute_decode_plan(step.rows, tables.table_width, speculative, expert_kind);
        if result.is_err() {
            if self.graph_active {
                if let Some(graphs) = &mut self.graphs {
                    graphs.abandon();
                }
                self.graph_active = false;
            }
            // Terminate and drain on any failure during an active online expert-cache step so
            // direct callers outside `scheduler::submit` cannot reuse an execution with an
            // unfinished epoch or partially submitted metadata copies.
            if self.experts.has_online_expert_cache() {
                let _ = self.shutdown();
            }
        }
        let logits = result?;

        if speculative {
            self.verified = Some(PendingAcceptance::Verify { rows: step.rows, staged });
        } else if let Some(batch) = staged {
            if step.mode == VerifyMode::Score {
                batch.commit(&self.ranks, None, None)?;
            } else {
                self.verified = Some(PendingAcceptance::Decode(batch));
            }
        }
        Ok(logits)
    }

    fn mtp_update(
        &mut self,
        source: Source,
        catchups: &[Catchup],
        slot_media: &[Option<RequestMedia>],
    ) -> Result<()> {
        let head = self.head_rank();
        let target = self.target()?;
        let mtp = self
            .mtp
            .as_ref()
            .context("NemoChonk mtp_update without mounted drafter")?;
        self.ranks[head]
            .stream
            .device
            .run(|| mtp.update(&target, source, catchups, slot_media))
    }

    fn mtp_draft_device(&mut self, proposals: &[Propose]) -> Result<Vec<Vec<u32>>> {
        self.require_live()?;
        ensure!(
            !self.graph_active && self.verified.is_none(),
            "NemoChonk MTP draft inside an open step"
        );
        ensure!(self.mtp.is_some(), "NemoChonk mtp_draft_device without mounted drafter");
        if self.graphs.as_ref().is_some_and(JoinedGraphs::attached) {
            // SAFETY: lane streams and banks are live and owned exclusively by this execution.
            unsafe {
                self.graphs
                    .as_mut()
                    .context("NemoChonk graph owner absent")?
                    .begin(Cycle::Decode)?;
            }
            self.graph_active = true;
        }
        let head = self.head_rank();
        let decode_lane = self.decode_lane();
        let drafted = build_target(
            &self.cfg,
            self.library,
            &self.ranks,
            self.peer.as_ref(),
            decode_lane,
            self.halves.as_ref(),
            self.logits.buffer,
            self.graphs.as_ref().filter(|_| self.graph_active),
        )
        .and_then(|target| {
            let mtp = self.mtp.as_ref().expect("checked mtp");
            let experts = &mut self.experts;
            self.ranks[head]
                .stream
                .device
                .run(|| mtp.draft_device(&target, experts, proposals))
        });
        match drafted {
            Ok(drafts) => self.complete().map(|()| drafts),
            Err(error) => {
                if let Some(graphs) = &mut self.graphs {
                    graphs.abandon();
                }
                self.graph_active = false;
                Err(error)
            }
        }
    }

    fn begin_online_expert_round(&mut self) {
        self.experts.begin_online_expert_round();
    }

    fn pump_online_expert_transfers(&mut self) -> Result<()> {
        self.experts.pump_online_expert_transfers()
    }

    fn end_online_expert_round(&mut self) {
        self.experts.end_online_expert_round();
    }

    fn enable_decode_share(&mut self) -> Result<()> {
        self.experts.enable_decode_share()
    }

    fn complete_prefill(&mut self) -> Result<()> {
        self.complete_inner(true)
    }

    fn tick_online_expert_cache(&mut self) -> Result<()> {
        self.experts.tick_online_expert_cache()
    }

    fn online_expert_telemetry(&self) -> Option<OnlineCacheTelemetry> {
        self.experts.online_expert_cache_telemetry()
    }
}

impl<'a> NemoChonkExecution<'a> {
    fn complete_inner(&mut self, prefill: bool) -> Result<()> {
        ensure!(
            self.packed_bms.is_none() && self.unit_state.iter().all(Option::is_none),
            "NemoChonk step completes with an open prefill unit"
        );
        let mut warming = false;
        if self.graph_active {
            let graphs = self.graphs.as_mut().context("NemoChonk graph owner absent")?;
            warming = graphs.warming();
            // SAFETY: every rank submission of this completed round is queued.
            unsafe { graphs.complete()? };
            self.graph_active = false;
            if warming || (decode_graph::census::enabled() && graphs.needs_boundary()) {
                let started = std::time::Instant::now();
                self.drain()?;
                let graphs = self.graphs.as_mut().context("NemoChonk graph owner absent")?;
                graphs.record_drain(started.elapsed());
                graphs.poll()?;
            }
        }
        if !warming {
            if prefill {
                self.experts.land_online_expert_transfers()?;
            } else {
                self.experts.tick_online_expert_cache()?;
            }
        }
        Ok(())
    }

    /// The online expert map for diagnosis. With `card` it drains and reads the tables on every card too.
    pub fn expert_map_state(&mut self, card: bool) -> Result<Option<crate::shared::experts::cache::ExpertMapState>> {
        if card {
            self.drain()?;
        }
        self.experts.expert_map_state(card)
    }

    /// The driver of the online expert map.
    pub(super) fn online_experts(&mut self) -> Result<&mut OnlineStepDriver<'a>> {
        let online = self.experts.partial.as_mut().and_then(PartialExpertCache::online_mut);
        online.context("this start has no online expert swaps")
    }

    /// Whether prefill computes on the online expert map (`EXPERT_PREFILL_ON_CARD`).
    pub fn splits_prefill(&self) -> bool {
        self.experts.splits_prefill()
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    #[test]
    fn decode_tables_are_row_independent_and_share_sequence_gdp_first() -> Result<()> {
        let p0 = [3u32, 7];
        let p1 = [11u32];
        // Sequence 0 verifies 3 rows starting at pos 63 (crosses page 0 -> page 1); seq 1 decodes 1 row at pos 5.
        let t = Tables::decode(&[(0, 63, &p0, 3), (1, 5, &p1, 1)], 1024, 2048)?;
        assert_eq!(t.rows(), 4);
        assert_eq!(t.gdp_slots, [0, 0, 0, 1]);
        assert_eq!(t.gdp_first, [0, 0, 0, 3]);
        assert_eq!(t.request_ids, [0, 1, 2, 3]);
        assert_eq!(t.seqlens, [64, 65, 66, 6]);
        assert_eq!(t.table_batch, 4);
        assert_eq!(t.table_width, 64);
        assert_eq!(t.table_stride, 64);
        assert_eq!(t.page_table[0..2], [3, 0]);
        assert_eq!(t.page_table[64..66], [3, 7]);
        assert_eq!(t.page_table[128..130], [3, 7]);
        assert_eq!(t.page_table[192..194], [11, 0]);
        assert_eq!(t.dsa_slots, [3 * 64 + 63, 7 * 64, 7 * 64 + 1, 11 * 64 + 5]);
        Ok(())
    }

    #[test]
    fn prefill_tables_use_1d_page_table_and_causal_seqlens() -> Result<()> {
        let pages = [4u32, 9];
        let t = Tables::prefill(2, 62, &pages, 4)?;
        assert_eq!(t.table_batch, 1);
        assert_eq!(t.table_width, 2);
        assert_eq!(t.table_stride, 0);
        assert_eq!(t.page_table, [4, 9]);
        assert_eq!(t.request_ids, [0, 0, 0, 0]);
        assert_eq!(t.seqlens, [63, 64, 65, 66]);
        assert_eq!(t.gdp_slots, [2, 2, 2, 2]);
        assert_eq!(t.gdp_first, [0, 0, 0, 0]);
        assert!(t.fresh.is_empty());
        Ok(())
    }

    #[test]
    fn post_drain_spark_health_check_fails_closed_before_emitting_dumps_or_logits() -> Result<()> {
        // When a remote Spark wave fails, stream drain can complete after waits are released
        // over invalid data; `drain_then_check_spark` must fail closed before reading outputs.
        let mut drained = false;
        let err = drain_then_check_spark(
            || {
                drained = true;
                Ok(())
            },
            true,
            || Err(anyhow::anyhow!("Spark wave failed: peer disconnected")),
        )
        .unwrap_err();
        assert!(drained, "drain must execute before health check");
        assert!(err.to_string().contains("peer disconnected"), "{err:#}");

        // Healthy Spark link passes cleanly.
        assert!(drain_then_check_spark(|| Ok(()), true, || Ok(())).is_ok());
        // Local 0-Spark execution does not invoke Spark health check.
        assert!(drain_then_check_spark(
            || Ok(()),
            false,
            || Err(anyhow::anyhow!("must not be called without Sparks")),
        )
        .is_ok());

        // Real `cuteafd_transport::health::record_failure` + `spark_waves::healthy()` subprocess check
        // (isolated in a child test process so process-global transport health is not poisoned here).
        const CHILD_ENV: &str = "CUTEAFD_TEST_NEMOCHONK_POST_DRAIN_SPARK_FAIL";
        if std::env::var_os(CHILD_ENV).is_some() {
            cuteafd_transport::health::record_failure("injected remote Spark wave failure");
            let err = drain_then_check_spark(
                || Ok(()),
                true,
                crate::shared::spark_waves::healthy,
            )
            .unwrap_err();
            assert!(
                err.to_string().contains("injected remote Spark wave failure"),
                "expected failed remote wave to fail post-drain health check: {err:#}"
            );
            return Ok(());
        }
        let exe = std::env::current_exe()?;
        let out = std::process::Command::new(exe)
            .arg("--exact")
            .arg("families::nemochonk::execution::tests::post_drain_spark_health_check_fails_closed_before_emitting_dumps_or_logits")
            .arg("--nocapture")
            .env(CHILD_ENV, "1")
            .output()?;
        ensure!(
            out.status.success(),
            "post-drain spark health subprocess failed: status={:?}, stderr={}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
        Ok(())
    }

    #[derive(Debug, Clone, Copy)]
    enum WaitMode {
        /// Combined wait + consume payload (`execution.rs` high-level protocol).
        Read,
        /// Combined wait + consume signal-only ack (`execution.rs` high-level protocol).
        Ack,
        /// Standalone wait (`plan.rs` `JoinOp::PeerWait`): marks payload readable ONLY when
        /// the popped publication carried a payload; a later `StreamOp::Read` consumes it.
        Split,
    }

    #[derive(Debug, Clone, Copy)]
    enum StreamOp {
        /// Write peer's `recv[1 - rank][slot]` payload (when `payload == true`) and advance its flag.
        Push { slot: usize, payload: bool },
        /// Wait for local `flag[rank][slot]` to advance.
        Wait { slot: usize, mode: WaitMode },
        /// Consume a previously awaited payload from `recv[rank][slot]` (split `Wait` + `Read` mode).
        Read { slot: usize },
    }

    /// Formal FIFO dual-stream simulator proving BOTH deadlock freedom and zero receive-slot
    /// overwrite hazards (every payload push into `recv[dst][slot]` MUST be causally ordered after
    /// `dst`'s prior read of `recv[dst][slot]` via a `dst -> src` handshake, signal-only waits never
    /// mark a slot readable, and every read clears both readiness and physical unread occupancy).
    /// Shared by `execution.rs` (high-level prefill/decode protocol) and `plan.rs` (`StepPlan`).
    pub(crate) struct Tp2ProtocolSim {
        slots: usize,
        streams: [Vec<StreamOp>; 2],
    }

    impl Tp2ProtocolSim {
        pub(crate) fn new(waves: usize) -> Self {
            Self {
                slots: usize::try_from(loader_ws::peer_slots(waves as u64)).unwrap(),
                streams: [Vec::new(), Vec::new()],
            }
        }

        pub(crate) fn push(&mut self, from: usize, slot: usize) {
            assert!(slot < self.slots);
            self.streams[from].push(StreamOp::Push { slot, payload: true });
        }

        pub(crate) fn signal(&mut self, from: usize, slot: usize) {
            assert!(slot < self.slots);
            self.streams[from].push(StreamOp::Push { slot, payload: false });
        }

        pub(crate) fn wait_read(&mut self, at: usize, slot: usize) {
            assert!(slot < self.slots);
            self.streams[at].push(StreamOp::Wait {
                slot,
                mode: WaitMode::Read,
            });
        }

        pub(crate) fn wait_ack(&mut self, at: usize, slot: usize) {
            assert!(slot < self.slots);
            self.streams[at].push(StreamOp::Wait {
                slot,
                mode: WaitMode::Ack,
            });
        }

        pub(crate) fn wait(&mut self, at: usize, slot: usize) {
            assert!(slot < self.slots);
            self.streams[at].push(StreamOp::Wait {
                slot,
                mode: WaitMode::Split,
            });
        }

        pub(crate) fn read(&mut self, at: usize, slot: usize) {
            assert!(slot < self.slots);
            self.streams[at].push(StreamOp::Read { slot });
        }

        fn emit_entry(&mut self, lane: usize) {
            let ffn = NemoChonkExecution::ffn_slot(lane);
            self.push(0, ffn);
            self.wait_read(1, ffn);
            self.signal(1, ffn);
            self.wait_ack(0, ffn);
        }

        fn emit_mixer(&mut self, cfg: &NemoChonkConfig, block_idx: usize, lane: usize) {
            let attn = NemoChonkExecution::attn_slot(lane);
            match cfg.blocks[block_idx].mixer {
                BlockMixer::Gdp => {
                    self.push(0, attn);
                    self.push(1, attn);
                    self.wait_read(0, attn);
                    self.wait_read(1, attn);
                }
                BlockMixer::Dsa { .. } => {
                    let owner = cache::dsa_owner(cfg, block_idx, 2).unwrap();
                    let other = 1 - owner;
                    self.signal(other, attn);
                    self.wait_ack(owner, attn);
                    self.push(owner, attn);
                    self.wait_read(other, attn);
                }
            }
        }

        fn emit_ffn(&mut self, cfg: &NemoChonkConfig, block_idx: usize, lane: usize, onboard_count: usize) {
            let attn = NemoChonkExecution::attn_slot(lane);
            let ffn = NemoChonkExecution::ffn_slot(lane);
            match cfg.blocks[block_idx].ffn {
                BlockFfn::None => {
                    self.signal(0, ffn);
                    self.signal(1, ffn);
                    self.wait_ack(0, ffn);
                    self.wait_ack(1, ffn);
                }
                BlockFfn::Dense { .. } => {
                    self.push(0, ffn);
                    self.push(1, ffn);
                    self.wait_read(0, ffn);
                    self.wait_read(1, ffn);
                }
                BlockFfn::Moe { sublayer } => {
                    let moe_ord = cfg
                        .moe_blocks()
                        .iter()
                        .position(|&b| cfg.blocks[b].mixer_sublayer == sublayer)
                        .unwrap();
                    // Both onboarded and Spark MoE run split shared experts on `ffn`.
                    self.push(0, ffn);
                    self.push(1, ffn);
                    self.wait_read(0, ffn);
                    self.wait_read(1, ffn);
                    if moe_ord < onboard_count {
                        // Onboarded TP2 routed experts on `attn` + overlapped `ffn` reuse ack.
                        self.push(0, attn);
                        self.push(1, attn);
                        self.wait_read(0, attn);
                        self.signal(0, ffn);
                        self.wait_read(1, attn);
                        self.signal(1, ffn);
                        self.wait_ack(0, ffn);
                        self.wait_ack(1, ffn);
                    } else {
                        // Spark-hosted MoE: R0 lands & pushes `attn` -> R1 reads & signals `ffn` -> R0 waits `ffn`.
                        self.push(0, attn);
                        self.wait_read(1, attn);
                        self.signal(1, ffn);
                        self.wait_ack(0, ffn);
                    }
                }
            }
        }

        fn emit_exit(&mut self, lane: usize) {
            let attn = NemoChonkExecution::attn_slot(lane);
            self.signal(1, attn);
            self.wait_ack(0, attn);
        }

        fn emit_mtp_embed(&mut self, decode_lane: usize) {
            let ffn = NemoChonkExecution::ffn_slot(decode_lane);
            self.push(0, ffn);
            self.wait_read(1, ffn);
            self.signal(1, ffn);
            self.wait_ack(0, ffn);
        }

        /// Verify deadlock freedom and causal slot-reuse safety using vector clocks `[clock0, clock1]`.
        pub(crate) fn verify(self) {
            if let Err(err) = self.try_verify() {
                panic!("{err:#}");
            }
        }

        pub(crate) fn try_verify(self) -> Result<()> {
            #[derive(Debug, Clone, Copy)]
            struct Publication {
                clk: [u64; 2],
                payload: bool,
            }

            let mut pc = [0usize; 2];
            let mut clk = [[0u64; 2]; 2];
            // Per (dst_rank, slot): FIFO queue of published sender vector clocks + payload flag.
            let mut published: [Vec<std::collections::VecDeque<Publication>>; 2] =
                std::array::from_fn(|_| vec![std::collections::VecDeque::new(); self.slots]);
            // Per (dst_rank, slot): sender vector clock of the currently unread payload in
            // `recv[dst][slot]` (physical single-buffer occupancy; cleared ONLY when that exact
            // payload publication is consumed by `WaitMode::Read` or `StreamOp::Read`).
            let mut unread: [Vec<Option<[u64; 2]>>; 2] =
                std::array::from_fn(|_| vec![None; self.slots]);
            // Per (dst_rank, slot): sender vector clock of a payload publication popped by
            // `WaitMode::Split` and awaiting its matching `StreamOp::Read` (never set on signals;
            // cleared on read).
            let mut awaited_payload: [Vec<Option<[u64; 2]>>; 2] =
                std::array::from_fn(|_| vec![None; self.slots]);
            // Per (dst_rank, slot): vector clock of `dst_rank` when it last read `recv[dst][slot]`.
            let mut last_read: [Vec<Option<[u64; 2]>>; 2] =
                std::array::from_fn(|_| vec![None; self.slots]);

            let happens_before = |a: [u64; 2], b: [u64; 2]| a[0] <= b[0] && a[1] <= b[1];

            while pc[0] < self.streams[0].len() || pc[1] < self.streams[1].len() {
                let mut progressed = false;
                for r in 0..2 {
                    if pc[r] >= self.streams[r].len() {
                        continue;
                    }
                    match self.streams[r][pc[r]] {
                        StreamOp::Push { slot, payload } => {
                            let dst = 1 - r;
                            clk[r][r] += 1;
                            if payload {
                                if let Some(prev_clk) = unread[dst][slot] {
                                    bail!(
                                        "SLOT OVERWRITE HAZARD: rank {r} overwrote unread recv[{dst}][{slot}] \
                                         published at clk={prev_clk:?} with new push at clk={:?} \
                                         before dst consumed it",
                                        clk[r]
                                    );
                                }
                                if let Some(reader_clk) = last_read[dst][slot] {
                                    ensure!(
                                        happens_before(reader_clk, clk[r]),
                                        "SLOT REUSE HAZARD: rank {r} overwrote recv[{dst}][{slot}] at clk={:?} \
                                         without causal ordering after dst's prior read at {:?}",
                                        clk[r],
                                        reader_clk
                                    );
                                }
                                unread[dst][slot] = Some(clk[r]);
                            }
                            published[dst][slot].push_back(Publication { clk: clk[r], payload });
                            pc[r] += 1;
                            progressed = true;
                        }
                        StreamOp::Wait { slot, mode } => {
                            if let Some(pub_entry) = published[r][slot].pop_front() {
                                clk[r][r] += 1;
                                clk[r][0] = clk[r][0].max(pub_entry.clk[0]);
                                clk[r][1] = clk[r][1].max(pub_entry.clk[1]);
                                match mode {
                                    WaitMode::Read => {
                                        ensure!(
                                            pub_entry.payload,
                                            "PROTOCOL MISMATCH: rank {r} waited to read recv[{r}][{slot}] \
                                             at clk={:?} but popped a signal-only publication from clk={:?}",
                                            clk[r],
                                            pub_entry.clk
                                        );
                                        ensure!(
                                            awaited_payload[r][slot].is_none(),
                                            "PROTOCOL MISMATCH: rank {r} executed wait_read on recv[{r}][{slot}] \
                                             while a prior awaited payload {:?} was unread",
                                            awaited_payload[r][slot]
                                        );
                                        ensure!(
                                            unread[r][slot] == Some(pub_entry.clk),
                                            "PROTOCOL MISMATCH: rank {r} consumed payload from clk={:?} on \
                                             recv[{r}][{slot}], but unread state was {:?}",
                                            pub_entry.clk,
                                            unread[r][slot]
                                        );
                                        unread[r][slot] = None;
                                        last_read[r][slot] = Some(clk[r]);
                                    }
                                    WaitMode::Ack => {
                                        if pub_entry.payload {
                                            bail!(
                                                "PROTOCOL MISMATCH: rank {r} executed wait_ack on recv[{r}][{slot}] \
                                                 at clk={:?} but popped an unread payload publication from clk={:?}",
                                                clk[r],
                                                pub_entry.clk
                                            );
                                        }
                                    }
                                    WaitMode::Split => {
                                        if pub_entry.payload {
                                            ensure!(
                                                awaited_payload[r][slot].is_none(),
                                                "SLOT OVERWRITE HAZARD: rank {r} waited a second payload on \
                                                 recv[{r}][{slot}] before reading prior payload {:?}",
                                                awaited_payload[r][slot]
                                            );
                                            awaited_payload[r][slot] = Some(pub_entry.clk);
                                        }
                                    }
                                }
                                pc[r] += 1;
                                progressed = true;
                            }
                        }
                        StreamOp::Read { slot } => {
                            let Some(pub_clk) = awaited_payload[r][slot].take() else {
                                bail!(
                                    "READ WITHOUT PAYLOAD WAIT: rank {r} read recv[{r}][{slot}] at clk={:?} \
                                     without an unread awaited payload publication",
                                    clk[r]
                                );
                            };
                            clk[r][r] += 1;
                            ensure!(
                                unread[r][slot] == Some(pub_clk),
                                "PROTOCOL MISMATCH: rank {r} read awaited payload clk={pub_clk:?} on \
                                 recv[{r}][{slot}], but unread state was {:?}",
                                unread[r][slot]
                            );
                            unread[r][slot] = None;
                            last_read[r][slot] = Some(clk[r]);
                            pc[r] += 1;
                            progressed = true;
                        }
                    }
                }
                ensure!(
                    progressed,
                    "DEADLOCK in TP2 PeerExchange protocol at pc={pc:?} (next: r0={:?}, r1={:?})",
                    self.streams[0].get(pc[0]),
                    self.streams[1].get(pc[1])
                );
            }
            for dst in 0..2 {
                for slot in 0..self.slots {
                    ensure!(
                        published[dst][slot].is_empty(),
                        "UNCONSUMED peer publication on dst={dst} slot={slot}"
                    );
                    ensure!(
                        unread[dst][slot].is_none(),
                        "UNREAD payload remaining on dst={dst} slot={slot} from clk={:?}",
                        unread[dst][slot]
                    );
                    ensure!(
                        awaited_payload[dst][slot].is_none(),
                        "UNREAD awaited payload remaining on dst={dst} slot={slot} from clk={:?}",
                        awaited_payload[dst][slot]
                    );
                }
            }
            Ok(())
        }
    }

    #[test]
    fn tp2_protocol_sim_rejects_two_pushes_before_first_read() {
        // 1. Two payload pushes to the same destination slot before its first read
        //    (dst is blocked on another slot so both pushes observe `last_read == None`).
        let mut sim = Tp2ProtocolSim::new(1);
        sim.push(0, 0);
        sim.push(0, 0);
        sim.signal(0, 1);
        sim.wait_ack(1, 1);
        sim.wait_read(1, 0);
        sim.wait_read(1, 0);
        let err = sim.try_verify().unwrap_err();
        assert!(
            err.to_string().contains("SLOT OVERWRITE HAZARD"),
            "expected unread slot overwrite rejection, got: {err:#}"
        );

        // 2. Two payload pushes before first read even with an unrelated dst->src signal in between
        //    (dst waits on slot 1 before reading slot 0, so both pushes observe `last_read == None`).
        let mut sim = Tp2ProtocolSim::new(1);
        sim.push(0, 0);
        sim.signal(1, 1);
        sim.wait_ack(0, 1);
        sim.push(0, 0);
        sim.signal(0, 1);
        sim.wait_ack(1, 1);
        sim.wait_read(1, 0);
        sim.wait_read(1, 0);
        let err = sim.try_verify().unwrap_err();
        assert!(
            err.to_string().contains("SLOT OVERWRITE HAZARD"),
            "expected unread slot overwrite rejection across unrelated ack, got: {err:#}"
        );

        // 3. Even when dst reads the first push before the second push executes, an unrelated
        //    signal issued *before* that read does not establish causal ordering after `last_read`.
        let mut sim = Tp2ProtocolSim::new(1);
        sim.push(0, 0);
        sim.signal(1, 1);
        sim.wait_ack(0, 1);
        sim.push(0, 0);
        sim.wait_read(1, 0);
        sim.wait_read(1, 0);
        let err = sim.try_verify().unwrap_err();
        assert!(
            err.to_string().contains("SLOT REUSE HAZARD"),
            "expected causal slot reuse rejection after prior read without post-read ack, got: {err:#}"
        );

        // 4. A preceding signal-only publication on the same slot consumed by `wait_ack` MUST NOT
        //    clear the unread payload state of a queued payload publication on that slot.
        let mut sim = Tp2ProtocolSim::new(1);
        sim.signal(0, 0);
        sim.push(0, 0);
        sim.signal(0, 1);
        sim.wait_ack(1, 1);
        sim.wait_ack(1, 0); // consumes only the signal-only publication on slot 0
        sim.signal(1, 1);
        sim.wait_ack(0, 1);
        sim.push(0, 0); // overwrites the still-unread payload on slot 0!
        sim.signal(0, 1);
        sim.wait_ack(1, 1);
        sim.wait_read(1, 0);
        sim.wait_read(1, 0);
        let err = sim.try_verify().unwrap_err();
        assert!(
            err.to_string().contains("SLOT OVERWRITE HAZARD"),
            "wait_ack on signal-only publication must not clear unread payload: {err:#}"
        );

        // 5. Positive control: once the matching payload publication IS consumed by `wait_read`
        //    and causally acknowledged back to rank 0, reusing slot 0 succeeds cleanly.
        let mut sim = Tp2ProtocolSim::new(1);
        sim.signal(0, 0);
        sim.push(0, 0);
        sim.wait_ack(1, 0);
        sim.wait_read(1, 0);
        sim.signal(1, 1);
        sim.wait_ack(0, 1);
        sim.push(0, 0);
        sim.wait_read(1, 0);
        sim.verify();
    }

    #[test]
    fn tp2_peer_exchange_protocol_is_deadlock_and_reuse_race_free_on_nano_and_flash() {
        use crate::families::nemochonk::options::tests::{flash_config, nano_config};

        // 1. Nano-95B (all 28 MoE onboarded, 8 DSA 4/4, bare Block 2) across 2 waves + decode + 3× MTP!
        let nano = nano_config();
        let mut sim = Tp2ProtocolSim::new(2);
        for rep in 0..2 {
            // Interleaved 2-wave prefill
            sim.emit_entry(0);
            sim.emit_entry(1);
            for b in 0..nano.blocks.len() {
                sim.emit_mixer(&nano, b, 0);
                sim.emit_ffn(&nano, b, 0, 28);
                sim.emit_mixer(&nano, b, 1);
                sim.emit_ffn(&nano, b, 1, 28);
            }
            sim.emit_exit(0);
            sim.emit_exit(1);
            // Decode/verify + 3-step MTP on decode lane 2
            sim.emit_entry(2);
            for b in 0..nano.blocks.len() {
                sim.emit_mixer(&nano, b, 2);
                sim.emit_ffn(&nano, b, 2, 28);
            }
            sim.emit_exit(2);
            for _ in 0..=3 {
                sim.emit_mtp_embed(2);
            }
            let _ = rep;
        }
        sim.verify();

        // 2. Flash-422B (hybrid 22 onboarded + 14 Spark, 12 DSA 6/6, bare Block 2) with split-phase
        //    2-wave Spark prefill interleaving (send W0 -> send W1 -> land W0 -> land W1) + decode + MTP!
        let flash = flash_config();
        let onboard = 22usize;
        let mut sim = Tp2ProtocolSim::new(2);
        for _ in 0..2 {
            sim.emit_entry(0);
            sim.emit_entry(1);
            for b in 0..flash.blocks.len() {
                let is_spark = matches!(flash.blocks[b].ffn, BlockFfn::Moe { sublayer } if {
                    let ord = flash.moe_blocks().iter().position(|&mb| flash.blocks[mb].mixer_sublayer == sublayer).unwrap();
                    ord >= onboard
                });
                if is_spark {
                    // Exact `run_prefill_units` 2-wave Spark interleaving:
                    // Spark dispatch has no peer payload. Mixer and shared exchanges stay
                    // in the same order on each lane before either wave lands.
                    for lane in 0..2 {
                        sim.emit_mixer(&flash, b, lane);
                        let ffn = NemoChonkExecution::ffn_slot(lane);
                        sim.push(0, ffn);
                        sim.push(1, ffn);
                        sim.wait_read(0, ffn);
                        sim.wait_read(1, ffn);
                    }
                    for lane in 0..2 {
                        let attn = NemoChonkExecution::attn_slot(lane);
                        let ffn = NemoChonkExecution::ffn_slot(lane);
                        sim.push(0, attn);
                        sim.wait_read(1, attn);
                        sim.signal(1, ffn);
                        sim.wait_ack(0, ffn);
                    }
                } else {
                    for lane in 0..2 {
                        sim.emit_mixer(&flash, b, lane);
                        sim.emit_ffn(&flash, b, lane, onboard);
                    }
                }
            }
            sim.emit_exit(0);
            sim.emit_exit(1);
            // Decode + MTP on decode lane 2
            sim.emit_entry(2);
            for b in 0..flash.blocks.len() {
                sim.emit_mixer(&flash, b, 2);
                sim.emit_ffn(&flash, b, 2, onboard);
            }
            sim.emit_exit(2);
            for _ in 0..=3 {
                sim.emit_mtp_embed(2);
            }
        }
        sim.verify();
    }

    #[test]
    fn tp2_split_prefill_partial_protocol_sim_is_deadlock_and_reuse_race_free() {
        use crate::families::nemochonk::options::tests::{flash_config, nano_config};

        // Simulates 2×RTX `EXPERT_SWAP_BOUNDARY=static|on` + `EXPERT_PREFILL_ON_CARD=all` across
        // 2 interleaved prefill waves (partial layers run `run_tp2_shared_all` on `ffn`, then
        // `finish_spark_tp2` gathers GPU 1's FP32 hot partial on `attn` -> reduces on GPU 0 ->
        // lands Spark -> pushes BF16 `latent_sum` back on `attn` -> `signal(1, ffn)` / `wait_ack(0, ffn)`)
        // followed by decode + 3× MTP!
        for (cfg, onboard) in [(nano_config(), 0usize), (flash_config(), 12usize)] {
            let mut sim = Tp2ProtocolSim::new(2);
            for _ in 0..2 {
                sim.emit_entry(0);
                sim.emit_entry(1);
                for b in 0..cfg.blocks.len() {
                    let is_partial_or_spark = matches!(cfg.blocks[b].ffn, BlockFfn::Moe { sublayer } if {
                        let ord = cfg
                            .moe_blocks()
                            .iter()
                            .position(|&mb| cfg.blocks[mb].mixer_sublayer == sublayer)
                            .unwrap();
                        ord >= onboard
                    });
                    if is_partial_or_spark {
                        for lane in 0..2 {
                            sim.emit_mixer(&cfg, b, lane);
                            let ffn = NemoChonkExecution::ffn_slot(lane);
                            sim.push(0, ffn);
                            sim.push(1, ffn);
                            sim.wait_read(0, ffn);
                            sim.wait_read(1, ffn);
                        }
                        for lane in 0..2 {
                            let attn = NemoChonkExecution::attn_slot(lane);
                            let ffn = NemoChonkExecution::ffn_slot(lane);
                            // 2×RTX split prefill gather of GPU 1's FP32 hot partial into GPU 0
                            // before GPU 0 lands the masked Spark wave and pushes `latent_sum` to GPU 1.
                            sim.push(1, attn);
                            sim.wait_read(0, attn);
                            sim.push(0, attn);
                            sim.wait_read(1, attn);
                            sim.signal(1, ffn);
                            sim.wait_ack(0, ffn);
                        }
                    } else {
                        for lane in 0..2 {
                            sim.emit_mixer(&cfg, b, lane);
                            sim.emit_ffn(&cfg, b, lane, onboard);
                        }
                    }
                }
                sim.emit_exit(0);
                sim.emit_exit(1);
                // Decode + MTP on decode lane 2
                sim.emit_entry(2);
                for b in 0..cfg.blocks.len() {
                    sim.emit_mixer(&cfg, b, 2);
                    sim.emit_ffn(&cfg, b, 2, onboard);
                }
                sim.emit_exit(2);
                for _ in 0..=3 {
                    sim.emit_mtp_embed(2);
                }
            }
            sim.verify();
        }
    }

    #[test]
    fn encode_packed_page_tables_packs_contiguously_and_rejects_overflow() -> Result<()> {
        let p0 = [10u32, 11, 12, 13];
        let p1 = [20u32, 21];
        let p2 = [10u32, 30, 31]; // shares page 10 as read-only prefix with p0!
        let (table, offsets) = encode_packed_page_tables(
            &[(&p0, 130), (&p1, 1), (&p2, 129)],
            16,
        )?;
        // p0 needs ceil(130/64)=3 pages, p1 needs 1 page, p2 needs 3 pages -> 7 entries total.
        assert_eq!(offsets, vec![0, 3, 4]);
        assert_eq!(table, vec![10, 11, 12, 20, 10, 30, 31]);

        // Capacity overflow -> fail closed!
        assert!(encode_packed_page_tables(&[(&p0, 130), (&p1, 1), (&p2, 129)], 6).is_err());
        // End exceeding admitted pages -> fail closed!
        assert!(encode_packed_page_tables(&[(&p1, 129)], 16).is_err());
        Ok(())
    }

    #[test]
    fn tables_prefill_packed_isolates_gdp_first_dsa_slots_seqlens_and_fresh_across_split_units()
    -> Result<()> {
        let p0: Vec<u32> = (100..140).collect(); // 40 pages (>= 2560 tokens)
        let p1 = [7u32, 8];
        let p2 = [50u32, 51, 52];

        // Unit 0: seq 0 cold (0..10), seq 1 prefix-hit (64..65, 1 token!), seq 2 cold part 1 (0..70)
        let unit0 = Tables::prefill_packed(&[
            PackedSegmentRef { slot: 2, start: 0, pages: &p0, rows: 10, page_table_offset: 0 },
            PackedSegmentRef { slot: 5, start: 64, pages: &p1, rows: 1, page_table_offset: 40 },
            PackedSegmentRef { slot: 1, start: 0, pages: &p2, rows: 70, page_table_offset: 42 },
        ])?;
        assert_eq!(unit0.rows(), 81);
        assert!(unit0.page_table.is_empty());
        // Fresh slots: only start == 0 (slot 2 and slot 1; NOT slot 5 which is a prefix hit!).
        assert_eq!(unit0.fresh, vec![2, 1]);
        // GDP first row boundaries: 0 for rows 0..10, 10 for row 10, 11 for rows 11..81.
        assert!(unit0.gdp_slots[0..10].iter().all(|&s| s == 2));
        assert!(unit0.gdp_first[0..10].iter().all(|&f| f == 0));
        assert_eq!(unit0.gdp_slots[10], 5);
        assert_eq!(unit0.gdp_first[10], 10);
        assert!(unit0.gdp_slots[11..81].iter().all(|&s| s == 1));
        assert!(unit0.gdp_first[11..81].iter().all(|&f| f == 11));
        // DSA 64-bit slots & causal seqlens:
        assert_eq!(unit0.dsa_slots[0], 100 * 64);
        assert_eq!(unit0.seqlens[0], 1);
        assert_eq!(unit0.dsa_slots[10], 8 * 64); // pos 64 -> p1[1] = 8, offset 0
        assert_eq!(unit0.seqlens[10], 65);
        assert_eq!(unit0.dsa_slots[11 + 64], 51 * 64); // seq 2 crosses page 0 -> page 1 at pos 64!
        assert_eq!(unit0.seqlens[11 + 64], 65);
        assert!(unit0.request_ids.iter().all(|&r| r == 0));

        // Unit 1: seq 2 continuation (start = 70 > 0) -> MUST NOT zero slot 1 again!
        let unit1 = Tables::prefill_packed(&[
            PackedSegmentRef { slot: 1, start: 70, pages: &p2, rows: 30, page_table_offset: 42 },
        ])?;
        assert_eq!(unit1.rows(), 30);
        assert!(unit1.fresh.is_empty(), "straddling continuation unit must not zero GDP slot");
        assert_eq!(unit1.seqlens[0], 71);
        assert_eq!(unit1.seqlens[29], 100);
        assert_eq!(unit1.dsa_slots[0], 51 * 64 + 6);
        Ok(())
    }

    #[test]
    fn tp2_protocol_sim_accepts_real_multi_wave_packed_schedule_on_flash_and_nano() -> Result<()> {
        use crate::families::nemochonk::options::tests::{flash_config, nano_config};
        use crate::shared::{
            prefill_packing::{self, Limits},
            prefill_pipeline::{self, FfnRoute, Step as PipeStep},
        };

        let drive = |cfg: &NemoChonkConfig, onboard: usize, waves: usize, shapes: &[(usize, usize)], unit_rows: usize| -> Result<()> {
            let limits = Limits {
                rows: unit_rows * waves,
                chunk_rows: unit_rows * waves,
                max_context: 1 << 20,
                taps: None,
            };
            let segs = prefill_packing::plan(shapes, &limits)?;
            let terminal = vec![true; shapes.len()];
            let (units, _) = crate::families::nemochonk::scheduler::plan_packed_units(
                &segs,
                &terminal,
                unit_rows,
                waves,
                cfg.blocks.len(),
            )?;
            let routes: Vec<FfnRoute> = (0..cfg.blocks.len())
                .map(|b| match cfg.blocks[b].ffn {
                    BlockFfn::Moe { sublayer } => {
                        let ord = cfg
                            .moe_blocks()
                            .iter()
                            .position(|&mb| cfg.blocks[mb].mixer_sublayer == sublayer)
                            .unwrap();
                        if ord >= onboard {
                            FfnRoute::Spark
                        } else {
                            FfnRoute::Local
                        }
                    }
                    BlockFfn::Dense { .. } | BlockFfn::None => FfnRoute::Local,
                })
                .collect();
            let steps = prefill_pipeline::prefill_schedule(&routes, &units, waves)?;
            let mut sim = Tp2ProtocolSim::new(waves);
            for _ in 0..2 {
                for step in &steps {
                    match *step {
                        PipeStep::Begin { unit } => sim.emit_entry(units[unit].slot),
                        PipeStep::Attention { layer, unit } => {
                            sim.emit_mixer(cfg, layer, units[unit].slot);
                        }
                        PipeStep::Local { layer, unit } => {
                            sim.emit_ffn(cfg, layer, units[unit].slot, onboard);
                        }
                        PipeStep::Send { layer: _, unit } => {
                            let ffn = NemoChonkExecution::ffn_slot(units[unit].slot);
                            sim.push(0, ffn);
                            sim.push(1, ffn);
                            sim.wait_read(0, ffn);
                            sim.wait_read(1, ffn);
                        }
                        PipeStep::Land { layer: _, unit } => {
                            let attn = NemoChonkExecution::attn_slot(units[unit].slot);
                            let ffn = NemoChonkExecution::ffn_slot(units[unit].slot);
                            sim.push(0, attn);
                            sim.wait_read(1, attn);
                            sim.signal(1, ffn);
                            sim.wait_ack(0, ffn);
                        }
                        PipeStep::End { unit } => sim.emit_exit(units[unit].slot),
                        PipeStep::Commit { .. } => {}
                    }
                }
                // Post-pipeline per-unit MTP catch-up embeds + decode on decode lane `waves`.
                for _ in 0..units.len() {
                    sim.emit_mtp_embed(waves);
                }
                sim.emit_entry(waves);
                for b in 0..cfg.blocks.len() {
                    sim.emit_mixer(cfg, b, waves);
                    sim.emit_ffn(cfg, b, waves, onboard);
                }
                sim.emit_exit(waves);
            }
            sim.verify();
            Ok(())
        };

        // Nano 2-wave packed (straddling + disjoint)
        drive(&nano_config(), 28, 2, &[(0, 100), (64, 300), (0, 80)], 256)?;
        // Flash with every expert layer on the cards, wherever the attention layers sit (#1634)
        for cfg in cache::dsa_splits(&flash_config(), true) {
            drive(&cfg, 36, 2, &[(0, 120), (0, 320), (128, 60)], 256)?;
        }
        // Flash 2-wave & 3-wave hybrid Spark packed (straddling + disjoint)
        drive(&flash_config(), 22, 2, &[(0, 120), (0, 320), (128, 60)], 256)?;
        drive(&flash_config(), 22, 3, &[(0, 90), (0, 420), (64, 150), (0, 40)], 256)?;
        Ok(())
    }

    #[test]
    fn mtp_draft_failure_publishes_peer_abort_and_quiesces_spark_before_draining_streams_and_blocks_reuse(
    ) -> Result<()> {
        use crate::families::nemochonk::{
            mtp::{run_device_draft_round, MtpTables, Propose, DRAFTS},
            workspace::{DraftStagingState, MtpDraftStaging},
        };
        use crate::shared::{
            experts::rtx::pair::{submit, StepFailure},
            memory::device::Device,
            peer_split::TerminalState,
            speculation::nextn::{NextnCache, NextnPages, PageOrder},
        };
        use cuteafd_engine::prefix::TailCopy;

        struct NoopOrder;
        impl PageOrder for NoopOrder {
            fn enqueue(&self, _: &[TailCopy]) -> Result<()> {
                Ok(())
            }
            fn drain(&self) -> Result<()> {
                Ok(())
            }
        }

        let cfg = crate::families::nemochonk::options::tests::nano_config();
        let context = 4 * PAGE;
        let decode_rows = 8usize;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.peer_ordering_model(&library)?;
        fixture.peer_wait_timeouts(&library)?;

        let dev0 = Device { library: &library, id: 0 };
        let dev1 = Device { library: &library, id: 1 };
        let stream0 = Stream::new(dev0)?;
        let stream1 = Stream::new(dev1)?;
        let ws0 = Workspace::mtp(dev0, &cfg, context, decode_rows, decode_rows)?;
        let ws1 = Workspace::mtp(dev1, &cfg, context, decode_rows, decode_rows)?;
        let peer = dev0.run(|| {
            PeerExchange::new_abortable_sized(
                &library,
                [
                    RankDevice { device: 0, stream: stream0.raw },
                    RankDevice { device: 1, stream: stream1.raw },
                ],
                &[4096, 4096],
                4096,
            )
        })?;
        let draft_staging = MtpDraftStaging::allocate(&library, &cfg, context, decode_rows)?;

        let table = NextnPages::new(16 * PAGE, 2, context, 0x9988, DRAFTS, decode_rows)?;
        let cache = NextnCache::new(table, NoopOrder);
        cache.table().reset(0)?;
        cache.table().admit(0, 64)?;
        let update = cache.table().update(0, 0, &[10, 11, 12, 13])?;
        cache.table().finish(update, true)?;

        let proposals = [Propose {
            slot: 0,
            frontier: 4,
            anchor: 100,
            depth: 3,
        }];
        let draft_in_use = std::cell::Cell::new(false);
        let terminal = std::cell::RefCell::new(Terminal::Live);
        let trace = std::cell::RefCell::new(Vec::<&'static str>::new());
        let before_draft = fixture.events()?;
        let teardown_start = std::cell::Cell::new(0usize);

        let err = submit(
            || {
                ensure!(*terminal.borrow() == Terminal::Live, "not live");
                peer.require_live()
            },
            || {
                // Capture pre-teardown state BEFORE `run_terminal_teardown` runs:
                // 1) `mtp.rs` MUST NOT have drained either compute stream or published abort.
                let during_failed_draft = &fixture.events()?[before_draft.len()..];
                assert_eq!(
                    during_failed_draft.matches('s').count(),
                    0,
                    "mtp draft failure must not drain head or rank 0 directly: {during_failed_draft}"
                );
                assert_eq!(
                    during_failed_draft.matches('a').count(),
                    0,
                    "mtp draft failure must leave abort publication to execution teardown: {during_failed_draft}"
                );
                assert_eq!(
                    during_failed_draft.matches('t').count(),
                    0,
                    "no peer wait timeout should occur before teardown: {during_failed_draft}"
                );
                // 2) Staging MUST be marked unreleased (`Dirty`) and refuse reuse BEFORE recovery.
                assert_eq!(draft_staging.state(), DraftStagingState::Dirty);
                let reuse_idle = draft_staging.ensure_idle().unwrap_err();
                assert!(
                    reuse_idle.to_string().contains("unreleased after an earlier error"),
                    "unexpected reuse error: {reuse_idle:#}"
                );
                let reuse_used = dev1
                    .run(|| {
                        // SAFETY: fixture device 1, `ws1`, `draft_staging`, and `stream1` are live; call asserts Dirty state rejects reuse.
                        unsafe {
                            draft_staging.upload(
                                &library,
                                0,
                                "seqlens",
                                ws1.plane("seqlens")?,
                                &1i32.to_le_bytes(),
                                stream1.raw,
                            )
                        }
                    })
                    .unwrap_err();
                assert!(
                    reuse_used.to_string().contains("unreleased after an earlier error"),
                    "dirty staging must refuse step-0 reuse: {reuse_used:#}"
                );
                let reuse_untouched = dev1
                    .run(|| {
                        // SAFETY: fixture device 1, `ws1`, `draft_staging`, and `stream1` are live; call asserts Dirty state rejects reuse.
                        unsafe {
                            draft_staging.upload(
                                &library,
                                2,
                                "seqlens",
                                ws1.plane("seqlens")?,
                                &2i32.to_le_bytes(),
                                stream1.raw,
                            )
                        }
                    })
                    .unwrap_err();
                assert!(
                    reuse_untouched.to_string().contains("unreleased after an earlier error"),
                    "dirty staging must refuse untouched step-2 reuse: {reuse_untouched:#}"
                );
                let reenter = run_device_draft_round(
                    &cache,
                    &draft_staging,
                    &draft_in_use,
                    &stream1,
                    true,
                    &proposals,
                    |_, _, _, _, _, _| unreachable!("dirty staging must fail before step 0"),
                    |_| unreachable!(),
                )
                .unwrap_err();
                assert!(
                    reenter.to_string().contains("unreleased after an earlier error"),
                    "second draft round before recovery must fail closed: {reenter:#}"
                );

                // 3) Now run ordered terminal teardown (`publish_abort -> quiesce_spark -> drain_compute -> post_compute`).
                if let Some(outcome) = terminal.borrow_mut().retire() {
                    return outcome;
                }
                let start_len = fixture.events()?.len();
                teardown_start.set(start_len);
                struct TraceHooks<'f, 'a> {
                    fixture: &'f cuteafd_ffi::native_library_lifetime_fixture::Fixture,
                    peer: &'f PeerExchange<'a>,
                    start_len: usize,
                    trace: &'f std::cell::RefCell<Vec<&'static str>>,
                }
                impl TerminalHooks for TraceHooks<'_, '_> {
                    fn quiesce_spark(&mut self) -> Result<()> {
                        self.trace.borrow_mut().push("quiesce_spark");
                        // Peer abort MUST already be published on both ranks BEFORE Spark quiesce,
                        // and NEITHER compute stream may have drained yet (only the 2 independent
                        // abort-publisher stream syncs ran during `publish_abort`).
                        assert_eq!(self.peer.terminal_state(), TerminalState::Aborting);
                        let ev = &self.fixture.events()?[self.start_len..];
                        assert_eq!(
                            ev.matches('a').count(),
                            2,
                            "both peer abort words must be published before Spark quiesce: {ev}"
                        );
                        assert_eq!(
                            ev.matches('s').count(),
                            2,
                            "compute streams must not drain before Spark quiesce: {ev}"
                        );
                        assert_eq!(ev.matches('t').count(), 0, "unexpected timeout: {ev}");
                        Ok(())
                    }
                    fn drain_local(&mut self) -> Result<()> {
                        unreachable!("TP2 teardown drains compute streams via peer.drain_compute()")
                    }
                    fn finish_post_compute(&mut self) -> Result<()> {
                        self.trace.borrow_mut().push("post_compute");
                        // Both rank 0 and head rank 1 compute streams MUST now have drained
                        // cleanly (2 abort-stream syncs + 2 compute-stream syncs = 4 's', 0 't').
                        let ev = &self.fixture.events()?[self.start_len..];
                        assert_eq!(
                            ev.matches('s').count(),
                            4,
                            "both rank 0 and head compute streams must drain after Spark quiesce: {ev}"
                        );
                        assert_eq!(
                            ev.matches('t').count(),
                            0,
                            "peer abort must unblock stranded peer wait without timeout: {ev}"
                        );
                        Ok(())
                    }
                }
                let mut hooks = TraceHooks {
                    fixture: &fixture,
                    peer: &peer,
                    start_len,
                    trace: &trace,
                };
                let r = run_terminal_teardown(Some(&peer), &mut hooks, Some(&draft_staging));
                terminal.borrow_mut().finish(r)
            },
            || {
                run_device_draft_round(
                    &cache,
                    &draft_staging,
                    &draft_in_use,
                    &stream1,
                    true,
                    &proposals,
                    |step, _off, rows, _inputs, prev_rows, _gather_index| {
                        if step == 0 {
                            let tables = MtpTables::build(rows, 16, context / PAGE)?;
                            dev1.run(|| {
                                // SAFETY: fixture device 1, `ws1`, `draft_staging`, and `stream1` are live for this test round.
                                unsafe {
                                    draft_staging.upload(
                                        &library,
                                        step,
                                        "seqlens",
                                        ws1.plane("seqlens")?,
                                        &tables.seqlens[0].to_le_bytes(),
                                        stream1.raw,
                                    )
                                }
                            })?;
                            assert!(prev_rows.is_none());
                            dev0.run(|| {
                                // SAFETY: fixture device 0, `ws0`, `draft_staging`, and `stream0` are live for this test round.
                                unsafe {
                                    draft_staging.upload(
                                        &library,
                                        step,
                                        "tokens",
                                        ws0.plane("tokens")?,
                                        &tables.tokens[0].to_le_bytes(),
                                        stream0.raw,
                                    )
                                }
                            })?;
                            // Queue an unmatched peer wait on head rank 1 (simulating step-0 rank 0
                            // failing before publishing `ffn_slot`); draining head before
                            // `peer.publish_abort()` would stall / time out!
                            peer.wait(1, 0)?;
                            Ok(())
                        } else {
                            bail!("injected step-1 TP2 MTP failure")
                        }
                    },
                    |_| unreachable!("failed step-1 enqueue must not reach download_all"),
                )
            },
        )
        .unwrap_err();

        assert!(StepFailure::is_terminal(&err), "expected terminal failure: {err:#}");
        assert!(err.to_string().contains("injected step-1 TP2 MTP failure"), "{err:#}");
        assert_eq!(*trace.borrow(), ["quiesce_spark", "post_compute"]);
        assert_eq!(*terminal.borrow(), Terminal::Drained);
        assert_eq!(peer.terminal_state(), TerminalState::Drained);
        assert_eq!(draft_staging.state(), DraftStagingState::Idle);
        assert!(!library.is_quarantined_after_failed_drain());

        let teardown_events = &fixture.events()?[teardown_start.get()..];
        assert_eq!(teardown_events, "aassss", "expected 2 abort publishes + 2 abort syncs + 2 compute syncs: {teardown_events}");

        // Cleanly drained staging MUST free its pinned host buffer on drop.
        let frees_before = fixture.events()?.matches('F').count();
        drop(draft_staging);
        assert_eq!(
            fixture.events()?.matches('F').count(),
            frees_before + 1,
            "cleanly drained staging must free pinned host buffer on drop"
        );
        Ok(())
    }

    #[test]
    fn mtp_draft_teardown_drain_failure_retains_and_quarantines_pinned_staging_without_freeing(
    ) -> Result<()> {
        use crate::families::nemochonk::{
            mtp::{run_device_draft_round, MtpTables, Propose, DRAFTS},
            workspace::{DraftStagingState, MtpDraftStaging},
        };
        use crate::shared::{
            memory::device::Device,
            peer_split::TerminalState,
            speculation::nextn::{NextnCache, NextnPages, PageOrder},
        };
        use cuteafd_engine::prefix::TailCopy;

        struct NoopOrder;
        impl PageOrder for NoopOrder {
            fn enqueue(&self, _: &[TailCopy]) -> Result<()> {
                Ok(())
            }
            fn drain(&self) -> Result<()> {
                Ok(())
            }
        }

        let cfg = crate::families::nemochonk::options::tests::nano_config();
        let context = 4 * PAGE;
        let decode_rows = 8usize;

        // Case 1: TP2 `peer.drain_compute()` fails after `publish_abort` + `quiesce_spark`.
        {
            let fixture =
                cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
            let library = fixture.load()?;
            fixture.peer_ordering_model(&library)?;
            let dev0 = Device { library: &library, id: 0 };
            let dev1 = Device { library: &library, id: 1 };
            let stream0 = Stream::new(dev0)?;
            let stream1 = Stream::new(dev1)?;
            let ws0 = Workspace::mtp(dev0, &cfg, context, decode_rows, decode_rows)?;
            let ws1 = Workspace::mtp(dev1, &cfg, context, decode_rows, decode_rows)?;
            let peer = dev0.run(|| {
                PeerExchange::new_abortable_sized(
                    &library,
                    [
                        RankDevice { device: 0, stream: stream0.raw },
                        RankDevice { device: 1, stream: stream1.raw },
                    ],
                    &[4096, 4096],
                    4096,
                )
            })?;
            let draft_staging = MtpDraftStaging::allocate(&library, &cfg, context, decode_rows)?;
            let table = NextnPages::new(16 * PAGE, 2, context, 0x9989, DRAFTS, decode_rows)?;
            let cache = NextnCache::new(table, NoopOrder);
            cache.table().reset(0)?;
            cache.table().admit(0, 64)?;
            let update = cache.table().update(0, 0, &[10, 11, 12, 13])?;
            cache.table().finish(update, true)?;
            let proposals = [Propose { slot: 0, frontier: 4, anchor: 100, depth: 2 }];
            let in_use = std::cell::Cell::new(false);

            let draft_err = run_device_draft_round(
                &cache,
                &draft_staging,
                &in_use,
                &stream1,
                true,
                &proposals,
                |step, _off, rows, _, _, _| {
                    if step == 0 {
                        let tables = MtpTables::build(rows, 16, context / PAGE)?;
                        dev1.run(|| {
                            // SAFETY: fixture device 1, `ws1`, `draft_staging`, and `stream1` are live for this test round.
                            unsafe {
                                draft_staging.upload(
                                    &library,
                                    step,
                                    "seqlens",
                                    ws1.plane("seqlens")?,
                                    &tables.seqlens[0].to_le_bytes(),
                                    stream1.raw,
                                )
                            }
                        })?;
                        dev0.run(|| {
                            // SAFETY: fixture device 0, `ws0`, `draft_staging`, and `stream0` are live for this test round.
                            unsafe {
                                draft_staging.upload(
                                    &library,
                                    step,
                                    "tokens",
                                    ws0.plane("tokens")?,
                                    &tables.tokens[0].to_le_bytes(),
                                    stream0.raw,
                                )
                            }
                        })?;
                        Ok(())
                    } else {
                        bail!("injected step-1 error before TP2 drain failure")
                    }
                },
                |_| unreachable!(),
            )
            .unwrap_err();
            assert!(draft_err.to_string().contains("injected step-1 error"), "{draft_err:#}");
            assert_eq!(draft_staging.state(), DraftStagingState::Dirty);

            // Fail `peer.drain_compute()` right after `publish_abort` and `quiesce_spark` succeed.
            struct FailComputeHooks<'f, 'a> {
                fixture: &'f cuteafd_ffi::native_library_lifetime_fixture::Fixture,
                library: &'a NativeLibrary,
                quiesced: bool,
                post_ran: bool,
            }
            impl TerminalHooks for FailComputeHooks<'_, '_> {
                fn quiesce_spark(&mut self) -> Result<()> {
                    self.quiesced = true;
                    // Force `cuda_set_device` failure inside `PeerExchange::drain_compute`.
                    self.fixture.configure_bind_after(self.library, 0)?;
                    Ok(())
                }
                fn drain_local(&mut self) -> Result<()> {
                    unreachable!()
                }
                fn finish_post_compute(&mut self) -> Result<()> {
                    self.post_ran = true;
                    Ok(())
                }
            }
            let mut hooks = FailComputeHooks {
                fixture: &fixture,
                library: &library,
                quiesced: false,
                post_ran: false,
            };
            let teardown_err =
                run_terminal_teardown(Some(&peer), &mut hooks, Some(&draft_staging)).unwrap_err();
            fixture.configure_bind_after(&library, -1)?;
            assert!(hooks.quiesced);
            assert!(!hooks.post_ran, "post-compute cleanup must not run after failed drain");
            assert!(
                teardown_err.to_string().contains("terminal compute drainage failed"),
                "unexpected teardown err: {teardown_err:#}"
            );

            assert_eq!(peer.terminal_state(), TerminalState::Retained);
            assert_eq!(draft_staging.state(), DraftStagingState::Retained);
            assert!(library.is_quarantined_after_failed_drain());
            // Permanently refuses reuse and cannot be resurrected by `mark_drained` / `finish_terminal(true)`.
            assert!(draft_staging.ensure_idle().is_err());
            assert!(draft_staging.mark_drained().is_err());
            draft_staging.finish_terminal(true);
            assert_eq!(draft_staging.state(), DraftStagingState::Retained);
            assert!(dev1
                .run(|| {
                    // SAFETY: fixture device 1, `ws1`, `draft_staging`, and `stream1` are live; call asserts Retained state rejects reuse.
                    unsafe {
                        draft_staging.upload(
                            &library,
                            1,
                            "seqlens",
                            ws1.plane("seqlens")?,
                            &1i32.to_le_bytes(),
                            stream1.raw,
                        )
                    }
                })
                .is_err());

            // Dropping quarantined staging MUST NOT free pinned host storage.
            let frees_before = fixture.events()?.matches('F').count();
            drop(draft_staging);
            assert_eq!(
                fixture.events()?.matches('F').count(),
                frees_before,
                "failed TP2 drain must retain/quarantine pinned staging instead of calling free_host_buffer"
            );
        }

        // Case 2: 1×RTX local `drain_local()` fails after `quiesce_spark` succeeds.
        {
            let fixture =
                cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
            let library = fixture.load()?;
            let dev0 = Device { library: &library, id: 0 };
            let stream0 = Stream::new(dev0)?;
            let ws0 = Workspace::mtp(dev0, &cfg, context, decode_rows, decode_rows)?;
            let draft_staging = MtpDraftStaging::allocate(&library, &cfg, context, decode_rows)?;
            let table = NextnPages::new(16 * PAGE, 2, context, 0x998a, DRAFTS, decode_rows)?;
            let cache = NextnCache::new(table, NoopOrder);
            cache.table().reset(0)?;
            cache.table().admit(0, 64)?;
            let update = cache.table().update(0, 0, &[10, 11, 12, 13])?;
            cache.table().finish(update, true)?;
            let proposals = [Propose { slot: 0, frontier: 4, anchor: 100, depth: 2 }];
            let in_use = std::cell::Cell::new(false);

            assert!(run_device_draft_round(
                &cache,
                &draft_staging,
                &in_use,
                &stream0,
                false,
                &proposals,
                |step, _off, rows, _, _, _| {
                    if step == 0 {
                        let tables = MtpTables::build(rows, 16, context / PAGE)?;
                        // SAFETY: fixture device 0, `ws0`, `draft_staging`, and `stream0` are live for this test round.
                        unsafe {
                            draft_staging.upload(
                                &library,
                                step,
                                "seqlens",
                                ws0.plane("seqlens")?,
                                &tables.seqlens[0].to_le_bytes(),
                                stream0.raw,
                            )
                        }
                    } else {
                        bail!("injected step-1 local failure")
                    }
                },
                |_| unreachable!(),
            )
            .is_err());
            assert_eq!(draft_staging.state(), DraftStagingState::Dirty);

            // Inject `cuda_stream_synchronize` failure on 1×RTX local drain.
            fixture.configure_pack(&library, 0, 1)?;
            struct LocalFailHooks<'s, 'a> {
                stream: &'s Stream<'a>,
                trace: Vec<&'static str>,
            }
            impl TerminalHooks for LocalFailHooks<'_, '_> {
                fn quiesce_spark(&mut self) -> Result<()> {
                    self.trace.push("quiesce_spark");
                    Ok(())
                }
                fn drain_local(&mut self) -> Result<()> {
                    self.trace.push("drain_local");
                    self.stream.drain()
                }
                fn finish_post_compute(&mut self) -> Result<()> {
                    self.trace.push("post_compute");
                    Ok(())
                }
            }
            let mut hooks = LocalFailHooks {
                stream: &stream0,
                trace: Vec::new(),
            };
            assert!(run_terminal_teardown(None, &mut hooks, Some(&draft_staging)).is_err());
            assert_eq!(hooks.trace, ["quiesce_spark", "drain_local"]);
            assert_eq!(draft_staging.state(), DraftStagingState::Retained);
            assert!(library.is_quarantined_after_failed_drain());
            assert!(draft_staging.ensure_idle().is_err());

            let frees_before = fixture.events()?.matches('F').count();
            drop(draft_staging);
            assert_eq!(
                fixture.events()?.matches('F').count(),
                frees_before,
                "failed 1×RTX drain must retain/quarantine pinned staging instead of calling free_host_buffer"
            );
            // Disarm the injected stream-sync fault so `stream0`'s test-scope drop can finish cleanly.
            fixture.configure_pack(&library, 0, 0)?;
        }

        Ok(())
    }

    #[test]
    fn mtp_terminal_error_ordering_structural_contract() {
        let mtp_src = include_str!("mtp.rs")
            .split("\n#[cfg(test)]\nmod tests")
            .next()
            .unwrap();
        let draft_device_body = mtp_src
            .split("pub fn draft_device(")
            .nth(1)
            .unwrap()
            .split("pub fn draft(")
            .next()
            .unwrap();
        assert!(
            !draft_device_body.contains(".drain(")
                && !draft_device_body.contains("cuda_stream_synchronize")
                && !draft_device_body.contains("quarantine_module_after_failed_drain"),
            "draft_device must delegate round lifecycle without error-path stream drains"
        );
        let round_body = mtp_src
            .split("pub(super) fn run_device_draft_round<")
            .nth(1)
            .unwrap()
            .split("/// Upload MTP table planes")
            .next()
            .unwrap();
        assert_eq!(
            round_body.matches(".drain()").count(),
            1,
            "run_device_draft_round may only drain on the happy path"
        );
        assert!(
            !round_body.contains("cuda_stream_synchronize")
                && !round_body.contains("quarantine_module_after_failed_drain"),
            "run_device_draft_round must propagate errors without draining rank 0 or quarantining directly"
        );

        let exec_src = include_str!("execution.rs")
            .split("\n#[cfg(test)]\npub(super) mod tests")
            .next()
            .unwrap();
        let teardown_body = exec_src
            .split("pub(super) fn run_terminal_teardown(")
            .nth(1)
            .unwrap()
            .split("impl Drop for NemoChonkExecution")
            .next()
            .unwrap();
        let at = |needle: &str| {
            teardown_body
                .find(needle)
                .unwrap_or_else(|| panic!("run_terminal_teardown missing {needle}"))
        };
        assert!(at("publish_all(") < at("quiesce_spark()"));
        assert!(at("quiesce_spark()") < at("drain_all("));
        assert!(at("drain_all(") < at("drain_local()"));
        assert!(at("drain_local()") < at("finish_post_compute()"));
        assert!(at("finish_post_compute()") < at("finish_all("));
        assert!(at("finish_all(") < at("staging.finish_terminal("));

        let drop_body = exec_src
            .split("impl Drop for NemoChonkExecution")
            .nth(1)
            .unwrap()
            .split("fn drain_then_check_spark(")
            .next()
            .unwrap();
        assert!(
            drop_body.contains("fatal_drain(") && drop_body.contains("self.shutdown()"),
            "Drop must route through shutdown under fatal_drain"
        );

        let live_finish = exec_src
            .split("fn finish_post_compute(&mut self) -> Result<()> {")
            .nth(1)
            .unwrap()
            .split("let mut hooks = LiveHooks")
            .next()
            .unwrap();
        assert!(
            live_finish.contains("finish_post_compute_steps(")
                && live_finish.contains("drain_repack_shutdown()")
                && live_finish.contains("terminal_drain_copies()")
                && live_finish.contains("terminal_release()"),
            "LiveHooks::finish_post_compute must route repack and Spark cleanup through finish_post_compute_steps"
        );
    }

    /// Regression test for Review #5415 `[IMPORTANT] 3`:
    /// if repack draining fails during post-compute teardown, independent Spark copy draining and
    /// registration release must still execute before returning the error, and if both fail both
    /// error chains must be preserved while leaving CUDA graphs uncleared.
    #[test]
    fn finish_post_compute_steps_still_cleans_up_spark_when_repack_drain_fails() {
        use std::cell::RefCell;

        // 1. Happy path: repack -> spark -> graphs in order.
        let trace = RefCell::new(Vec::new());
        finish_post_compute_steps(
            || {
                trace.borrow_mut().push("repack");
                Ok(())
            },
            || {
                trace.borrow_mut().push("spark");
                Ok(())
            },
            || {
                trace.borrow_mut().push("graphs");
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(*trace.borrow(), vec!["repack", "spark", "graphs"]);

        // 2. Repack drain fails, Spark cleanup succeeds: Spark MUST still run, graphs stay untouched,
        //    and the repack error is returned.
        let trace = RefCell::new(Vec::new());
        let err = finish_post_compute_steps(
            || {
                trace.borrow_mut().push("repack");
                anyhow::bail!("repack stream synchronize failed")
            },
            || {
                trace.borrow_mut().push("spark");
                Ok(())
            },
            || {
                trace.borrow_mut().push("graphs");
                Ok(())
            },
        )
        .unwrap_err();
        assert_eq!(*trace.borrow(), vec!["repack", "spark"]);
        assert!(
            format!("{err:#}").contains("repack stream synchronize failed"),
            "{err:#}"
        );

        // 3. Repack drain succeeds, Spark cleanup fails: graphs stay untouched, Spark error returned.
        let trace = RefCell::new(Vec::new());
        let err = finish_post_compute_steps(
            || {
                trace.borrow_mut().push("repack");
                Ok(())
            },
            || {
                trace.borrow_mut().push("spark");
                anyhow::bail!("spark copy stream synchronize failed")
            },
            || {
                trace.borrow_mut().push("graphs");
                Ok(())
            },
        )
        .unwrap_err();
        assert_eq!(*trace.borrow(), vec!["repack", "spark"]);
        assert!(
            format!("{err:#}").contains("spark copy stream synchronize failed"),
            "{err:#}"
        );

        // 4. Both repack drain and Spark cleanup fail: Spark still runs, graphs stay untouched, and
        //    BOTH error chains are preserved in the returned error.
        let trace = RefCell::new(Vec::new());
        let err = finish_post_compute_steps(
            || {
                trace.borrow_mut().push("repack");
                anyhow::bail!("repack stream synchronize failed")
            },
            || {
                trace.borrow_mut().push("spark");
                anyhow::bail!("spark terminal release failed")
            },
            || {
                trace.borrow_mut().push("graphs");
                Ok(())
            },
        )
        .unwrap_err();
        assert_eq!(*trace.borrow(), vec!["repack", "spark"]);
        let rendered = format!("{err:#}");
        assert!(
            rendered.contains("repack stream synchronize failed")
                && rendered.contains("spark terminal release failed"),
            "expected both repack and Spark errors in {rendered:?}"
        );
    }

    #[test]
    fn fitq2_dense_a8_decode_startup_binding_gdp_stack_and_dsa_reuse_launches() -> Result<()> {
        use crate::families::nemochonk::{
            layers::{
                carve_dsa_stage, run_dsa_attention, run_dsa_records_only, CompactOverrides,
                DsaBatch, DsaKv, GdpBatch, StepCtx,
            },
            options,
            programs::{
                self, tests::build_complete_nano_fitq2_manifest, MtpPrograms, PhasePrograms,
                TrellisPrograms,
            },
            state::{DsaPageLayout, GdpStateLayout},
            weights::{LinearWeight, RankWeights},
            workspace::Workspace,
        };
        use crate::shared::memory::device::Device;
        use clap::Parser;
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader_io::formats::{exl3_storage::Exl3Codebook, fitq2::slots::SlotClass};
        use cuteafd_loader_nemochonk::{
            families::nemochonk::{config::CoreNumericsMode, weights::RoutedBackend},
            plan::families::nemochonk::tests::{
                nano_params_json, write_fitq2_nemochonk_snapshot_with_sha, Fitq2FixtureOpts,
            },
            serving_capacity::nemochonk_graphs,
        };
        use cuteafd_loader_placement::plan::checkpoint::{Checkpoint, CheckpointView, CoreView};
        use serde_json::json;
        use sha2::{Digest, Sha256};

        #[derive(clap::Parser)]
        struct Cli {
            #[command(flatten)]
            args: options::Args,
        }

        // Keep GDP + dense FFN and full DSA + MoE, then add a second homogeneous GDP
        // code and a mixed ingress block. Small vocab keeps the CPU launch fixture cheap.
        let mut params = nano_params_json();
        params["vocab_size"] = json!(512);
        params["n_layers"] = json!(6);
        params["hybrid_layer_pattern"] = json!("M-*EMM");
        params["dsa"]["sharing"] = json!("off,off,full,off,off,off");

        let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 2usize << 30)?;
        fixture.configure_device_flags(&library, 0)?;
        fixture.immediate_copies(&library)?;
        fixture.accept_program_launches(&library)?;
        let device = Device { library: &library, id: 0 };

        let dir = tempfile::tempdir_in(fixture.directory())?;
        let ckpt_cfg = write_fitq2_nemochonk_snapshot_with_sha(
            dir.path(),
            &params,
            &Fitq2FixtureOpts {
                core_code: "fq6",
                core_code_overrides: ["wq", "wk", "wv", "wo_gate"]
                    .into_iter()
                    .map(|leaf| (format!("layers.4.attention.{leaf}"), "fq4p5"))
                    .chain(std::iter::once(("layers.5.attention.wq".into(), "fq1p5")))
                    .collect(),
                include_mtp: true,
                populate_payloads: false,
                ..Default::default()
            },
            &sha,
        );
        // Execution view without routed MoE blocks so `NemoChonkExecution::new` mounts cleanly on
        // the CPU fixture without needing an installed routed expert package on disk.
        let mut cfg = ckpt_cfg.clone();
        for b in &mut cfg.blocks {
            if matches!(b.ffn, BlockFfn::Moe { .. }) {
                b.ffn = BlockFfn::None;
            }
        }
        let cp_view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let checkpoint = Checkpoint::open_view(&cp_view)?;
        let mode = CoreNumericsMode::Fitq2Native { uniform_width: None };
        let fitq2_backend = RoutedBackend::Exl3 {
            codebook: Exl3Codebook::FitqF32,
            tiers: SlotClass::M.menu().to_vec(),
        };
        let decode_rows = 128usize;
        let (manifest, entries) =
            build_complete_nano_fitq2_manifest(&ckpt_cfg, &cp_view, decode_rows, true)?;
        fixture.register_programs(&library, &entries)?;
        let programs = library.programs()?.with_manifest_value(manifest)?;
        let prog_name = |index: u32| entries[index as usize]["name"].as_str().unwrap();

        let make_resolved = |exl3_decode: &str| -> Result<options::Resolved> {
            let args = Cli::try_parse_from([
                "nemochonk",
                "--host-cache-bytes",
                "0",
                "--device",
                "0",
                "--exl3-decode",
                exl3_decode,
                "--max-sequences",
                "32",
                "--decode-rows",
                "128",
            ])?
            .args;
            let mut r = options::resolve_for_checkpoint_view(
                &args,
                &ckpt_cfg,
                &cp_view,
                true,
                0,
                &fitq2_backend,
            )?;
            r.context = 2048;
            r.decode_graphs = false;
            r.prefill.unit_rows = 64;
            r.prefill.waves = 1;
            Ok(r)
        };
        let resolved_int8 = make_resolved("core:int8")?;
        let resolved_exact = make_resolved("exact")?;
        let geom = programs::geometry(&cfg, 1)?;
        let graph_reserve =
            nemochonk_graphs::reserve_policy_for_rows(1, false, 0, true, decode_rows)?;

        let make_exec = |resolved: &options::Resolved| -> Result<NemoChonkExecution<'_>> {
            let stream = Rc::new(Stream::new(device)?);
            let gdp_layout = GdpStateLayout::new(&cfg, 1, 2, 0, decode_rows, true)?;
            let gdp = Rc::new(gdp_layout.allocate(0, device, vec![stream.clone()])?);
            let dsa_layout = DsaPageLayout::new(&cfg, 0, 1, resolved.kv.dsa, 4)?;
            let dsa = Rc::new(dsa_layout.allocate(0, device, &gdp_layout)?);
            let weights = RankWeights::load(device, &checkpoint, &ckpt_cfg, mode, 0, 1)?;
            NemoChonkExecution::new(
                &cfg,
                resolved,
                vec![Mount {
                    programs: &programs,
                    weights,
                    gdp,
                    dsa,
                    stream,
                    graph_reserve,
                }],
                RoutedExperts {
                    partial: None,
                    trunk: None,
                    spark: None,
                    mtp: None,
                },
                vec![],
            )
        };

        // 1. Startup wiring: `NemoChonkExecution::new` genuinely binds INT8 for target under
        //    `core:int8` (and 16-bit under `exact`), and verifies stacked output fits in `scratch`.
        let exec_exact = make_exec(&resolved_exact)?;
        let exact_trellis = exec_exact.ranks[0]
            .decode
            .trellis
            .as_deref()
            .expect("exact trellis");
        assert!(!exact_trellis.has_a8_decode());
        assert!(!exact_trellis.has_gdp_stack());
        assert!(!exec_exact.ranks[0]
            .decode
            .scratch_needs()
            .iter()
            .any(|(n, _)| *n == "gdp_qkvg_stack_out"));
        drop(exec_exact);

        let exec = make_exec(&resolved_int8)?;
        let rank = &exec.ranks[0];
        let target_trellis = rank.decode.trellis.as_deref().expect("target INT8 trellis");
        assert!(
            target_trellis.has_a8_decode(),
            "NemoChonkExecution::new must bind dense INT8 decode for target under EXL3_DECODE=core:int8"
        );
        assert!(
            target_trellis.has_gdp_stack(),
            "NemoChonkExecution::new must bind 4-matrix GDP stack for target under EXL3_DECODE=core:int8"
        );
        let conv_w = cfg.gdp.conv_dim();
        let out_w = cfg.gdp.out_dim();
        let total_w = conv_w + out_w;
        assert!(
            rank.decode
                .scratch_needs()
                .contains(&("gdp_qkvg_stack_out", decode_rows * total_w * 2)),
            "PhasePrograms::scratch_needs must check stacked GDP output against scratch at startup"
        );
        assert!(
            rank.decode_ws
                .require_scratch("gdp_qkvg_stack_out", rank.decode_ws.plane("scratch")?.bytes + 256)
                .is_err(),
            "oversized stacked GDP output must fail workspace scratch check"
        );

        // 2. Startup wiring: `MtpPrograms::bind` genuinely binds INT8 for drafter under `core:int8`
        //    and 16-bit under `exact`.
        let mtp_rw = RankWeights::load_mtp(device, &checkpoint, &ckpt_cfg, mode, 1)?;
        let mtp_exact = MtpPrograms::bind(device, &programs, geom, &resolved_exact, &mtp_rw)?;
        assert!(!mtp_exact.trellis.as_ref().expect("mtp exact trellis").has_a8_decode());
        drop(mtp_exact);

        let mtp_progs = MtpPrograms::bind(device, &programs, geom, &resolved_int8, &mtp_rw)?;
        let mtp_trellis = mtp_progs.trellis.as_ref().expect("mtp INT8 trellis");
        assert!(
            mtp_trellis.has_a8_decode(),
            "MtpPrograms::bind must bind dense INT8 decode for drafter under EXL3_DECODE=core:int8"
        );

        // 3. `StepCtx::run_gdp_body` at 1, 32, and 96 rows:
        //    - 1 row: zero-copy directly into contiguous `[mixed_qkv | gate]`
        //    - 32 rows: stacked launch into `scratch`, then exact 2D copies verifying EVERY byte
        //      of `mixed_qkv` (`[0..qkv_pitch)`) and `gate` (`[qkv_pitch..total_pitch)`)
        //    - 96 rows: 2-stripe stacked launch checking exact stripe-1 (64 rows) & stripe-2
        //      (32 rows) input/output pointers and row counts + exact byte-by-byte `mixed_qkv` & `gate`!
        let d = cfg.dim;
        let qkv_pitch = conv_w * 2;
        let gate_pitch = out_w * 2;
        let total_pitch = total_w * 2;
        let gdp_state = rank.gdp.layer(0)?;
        let gdp_batch = GdpBatch {
            state: gdp_state.state,
            conv_state: gdp_state.conv,
            replay: gdp_state.replay,
            scratch: rank.gdp_scratch.buffer,
            state_slots: rank.gdp.layout().slots(),
            speculative: false,
        };
        let gdp_out_buf = rank.decode_ws.rows("delta", 0, decode_rows, d, 2)?;
        let x_base = rank.decode_ws.plane("x")?.ptr as usize;
        let scratch_buf = rank.decode_ws.plane("scratch")?;
        let scratch_base = scratch_buf.ptr as usize;

        for rows in [1usize, 32, 96] {
            let st = rank.decode_ws.stage(
                rows,
                &[
                    conv_w * 2,
                    out_w * 2,
                    out_w * 2,
                    cfg.gdp.n_qk_heads * cfg.gdp.num_householder * 2,
                    cfg.gdp.n_qk_heads * 2,
                ],
            )?;
            let (mixed_qkv, gate) = (st[0], st[1]);
            let mut seeded = Vec::new();
            if rows > 1 {
                seeded.resize(rows * total_pitch, 0u8);
                for r in 0..rows {
                    for c in 0..total_w {
                        // Distinct non-zero 16-bit tag encoding both row and column (and distinguishing
                        // QKV columns `[0..conv_w)` from gate columns `[conv_w..total_w)`).
                        let tag: u16 = if c < conv_w {
                            0x1000u16 ^ ((r as u16 & 0x7f) << 5) ^ ((c as u16).wrapping_mul(17) & 0x0fff)
                        } else {
                            0xa000u16 ^ ((r as u16 & 0x7f) << 5) ^ (((c - conv_w) as u16).wrapping_mul(29) & 0x0fff)
                        };
                        let off = r * total_pitch + c * 2;
                        seeded[off..off + 2].copy_from_slice(&tag.to_le_bytes());
                    }
                }
                library.copy_h2d(view(scratch_buf, 0, seeded.len())?, &seeded)?;
                library.cuda_zero_bytes(mixed_qkv, mixed_qkv.bytes)?;
                library.cuda_zero_bytes(gate, gate.bytes)?;
            }

            let out_view = view(gdp_out_buf, 0, rows * d * 2)?;
            let ctx = StepCtx {
                cfg: &cfg,
                phase: &rank.decode,
                weights: &rank.weights,
                ws: &rank.decode_ws,
                library: &library,
                stream: rank.stream.raw,
                rows,
                sm_count: rank.sm_count,
            };
            fixture.record_program_launches(&library)?;
            // SAFETY: fake CPU device buffers and weights belong to `rank.stream` and remain live.
            unsafe { ctx.run_gdp_body(0, gdp_batch, out_view, false)? };
            let launches = fixture.program_launches(&library)?;

            if rows == 1 {
                assert_eq!(
                    launches.len(),
                    8,
                    "1-row GDP INT8 decode must emit 3 stack + gdp_scalars + gdp_core + 3 wo"
                );
                assert!(prog_name(launches[0].index).contains("trellis_input_nemochonk_gdp_"));
                assert!(prog_name(launches[1].index).contains("trellis_nemochonk_gdp_"));
                assert!(prog_name(launches[2].index).contains("trellis_output_nemochonk_gdp_"));
                assert_eq!(launches[0].ptrs[0], x_base);
                assert_eq!(
                    launches[2].ptrs[5], mixed_qkv.ptr as usize,
                    "1-row GDP stack must write zero-copy directly into contiguous [mixed_qkv | gate]"
                );
                assert_eq!(mixed_qkv.ptr as usize + qkv_pitch, gate.ptr as usize);
                for l in &launches[0..3] {
                    assert_eq!(l.scalars[0], 1);
                }
                assert!(prog_name(launches[3].index).starts_with("nemochonk_bf16_pair_"));
                assert!(prog_name(launches[4].index).contains("gdp_core"));
                assert!(prog_name(launches[5].index).contains("trellis_input_k") && prog_name(launches[5].index).ends_with("_a8_decode"));
                assert!(prog_name(launches[6].index).ends_with("_a8_decode"));
                assert!(prog_name(launches[7].index).contains("trellis_output_n"));
            } else if rows == 32 {
                assert_eq!(launches.len(), 8, "32-row GDP INT8 decode launch count");
                assert!(prog_name(launches[0].index).contains("trellis_input_nemochonk_gdp_"));
                assert!(prog_name(launches[1].index).contains("trellis_nemochonk_gdp_"));
                assert!(prog_name(launches[2].index).contains("trellis_output_nemochonk_gdp_"));
                assert_eq!(launches[0].ptrs[0], x_base);
                assert_eq!(launches[2].ptrs[5], scratch_base);
                for l in &launches[0..3] {
                    assert_eq!(l.scalars[0], 32);
                }
                assert!(prog_name(launches[5].index).ends_with("_a8_decode"));
                assert!(prog_name(launches[6].index).ends_with("_a8_decode"));
            } else {
                // 96 rows: 6 stack (2 stripes x 3) + gdp_scalars + gdp_core + 5 wo (2 stripes x 2 + 1 egress) = 13!
                assert_eq!(launches.len(), 13, "96-row GDP INT8 decode launch count");
                // Stripe 1: rows 0..64
                assert!(prog_name(launches[0].index).contains("trellis_input_nemochonk_gdp_"));
                assert!(prog_name(launches[1].index).contains("trellis_nemochonk_gdp_"));
                assert!(prog_name(launches[2].index).contains("trellis_output_nemochonk_gdp_"));
                for l in &launches[0..3] {
                    assert_eq!(l.scalars[0], 64, "96-row GDP stack stripe 1 must run 64 rows");
                }
                assert_eq!(launches[0].ptrs[0], x_base, "stripe 1 input ptr");
                assert_eq!(launches[2].ptrs[5], scratch_base, "stripe 1 output ptr");
                // Stripe 2: rows 64..96
                assert!(prog_name(launches[3].index).contains("trellis_input_nemochonk_gdp_"));
                assert!(prog_name(launches[4].index).contains("trellis_nemochonk_gdp_"));
                assert!(prog_name(launches[5].index).contains("trellis_output_nemochonk_gdp_"));
                for l in &launches[3..6] {
                    assert_eq!(l.scalars[0], 32, "96-row GDP stack stripe 2 must run 32 rows");
                }
                assert_eq!(
                    launches[3].ptrs[0],
                    x_base + 64 * d * 2,
                    "stripe 2 input ptr must advance by 64*D*2"
                );
                assert_eq!(
                    launches[5].ptrs[5],
                    scratch_base + 64 * total_pitch,
                    "stripe 2 output ptr must advance by 64*(conv_w+out_w)*2"
                );
                assert!(prog_name(launches[6].index).starts_with("nemochonk_bf16_pair_"));
                assert!(prog_name(launches[7].index).contains("gdp_core"));
                // `wo` runs 2 INT8 core stripes (64 + 32) plus one 96-row egress!
                assert_eq!(launches[8].scalars[0], 64);
                assert_eq!(launches[10].scalars[0], 32);
                assert_eq!(launches[12].scalars[0], 96);
            }

            if rows > 1 {
                // Verify exact byte-by-byte column demux of BOTH `mixed_qkv` and `gate`!
                let mut got_qkv = vec![0u8; rows * qkv_pitch];
                let mut got_gate = vec![0u8; rows * gate_pitch];
                library.copy_d2h_quiescent(&mut got_qkv, mixed_qkv)?;
                library.copy_d2h_quiescent(&mut got_gate, gate)?;
                for r in 0..rows {
                    let row_src = &seeded[r * total_pitch..(r + 1) * total_pitch];
                    assert_eq!(
                        &got_qkv[r * qkv_pitch..(r + 1) * qkv_pitch],
                        &row_src[..qkv_pitch],
                        "rows={rows} row={r}: mixed_qkv slice mismatch"
                    );
                    assert_eq!(
                        &got_gate[r * gate_pitch..(r + 1) * gate_pitch],
                        &row_src[qkv_pitch..total_pitch],
                        "rows={rows} row={r}: gate column slice mismatch"
                    );
                }
            }

            // A second stack shares the geometry but must select its own codebook.
            // A mixed ingress falls back to four separate projections even at one row.
            for block in [2, 3] {
                let state = rank.gdp.layer(block)?;
                let batch = GdpBatch {
                    state: state.state,
                    conv_state: state.conv,
                    replay: state.replay,
                    ..gdp_batch
                };
                fixture.record_program_launches(&library)?;
                // SAFETY: buffers and rank-local layer state remain live on this stream.
                unsafe { ctx.run_gdp_body(block, batch, out_view, false)? };
                let launches = fixture.program_launches(&library)?;
                let names: Vec<_> = launches.iter().map(|l| prog_name(l.index)).collect();
                let stripes = rows.div_ceil(64);
                let cores = |kind: &str, book: &str| {
                    names.iter().filter(|n| n.contains(kind) && n.ends_with(book)).count()
                };
                if block == 2 {
                    assert_eq!(cores("trellis_nemochonk_gdp_", "_fitq_q3k4p5_a8_decode"), stripes, "{names:?}");
                } else {
                    assert!(!names.iter().any(|n| n.contains("trellis_nemochonk_gdp_")), "{names:?}");
                    assert_eq!(cores("trellis_nemochonk_k", "_fitq_fq1p5_a8_decode"), stripes, "{names:?}");
                    // wk, wv, wo_gate and the output projection wo still use fq6.
                    assert_eq!(cores("trellis_nemochonk_k", "_fitq_q4k6_a8_decode"), 4 * stripes, "{names:?}");
                }
            }
        }

        // Prefill phase control: `run_gdp_body` in Prefill mode must NOT launch INT8 decode!
        {
            use cuteafd_ffi::expert_usage::UsagePhase::{Decode, Prefill};
            assert_eq!([rank.decode.usage_phase(), rank.prefill.usage_phase()], [Decode, Prefill]);
        }
        {
            let prefill_out = rank.units[0].rows("delta", 0, 32, d, 2)?;
            let prefill_ctx = StepCtx {
                cfg: &cfg,
                phase: &rank.prefill,
                weights: &rank.weights,
                ws: &rank.units[0],
                library: &library,
                stream: rank.stream.raw,
                rows: 32,
                sm_count: rank.sm_count,
            };
            fixture.record_program_launches(&library)?;
            // SAFETY: fake CPU device buffers belong to `rank.stream` and remain live.
            unsafe { prefill_ctx.run_gdp_body(0, gdp_batch, prefill_out, false)? };
            let launches = fixture.program_launches(&library)?;
            assert!(
                !launches.iter().any(|l| prog_name(l.index).contains("_a8_decode")),
                "Prefill run_gdp_body cannot use decode programs"
            );
            assert!(
                launches.iter().any(|l| prog_name(l.index).ends_with("_a8")),
                "GDP prefill must use dense INT8 even at 32 rows"
            );
        }

        // 4. `run_dsa_attention` on trunk DSA block 1 (full DSA + indexer):
        //    - 32 rows, matching signs: `wq` Rotate (3), `wk` Reuse (2), `wv` Reuse (2), `wo` Rotate (3)
        //    - 96 rows: all three (`wq`, `wk`, `wv`) take 2-stripe Rotate (6 each, zero Reuse)
        //    - 32 rows, `wk.suh` mutated (sign mismatch): `wk` and `wv` fall back to Rotate (3 each)!
        let dsa_block = 1usize;
        let dsa_sub = cfg.blocks[dsa_block].mixer_sublayer;
        let dsa_w = rank.weights.dsa(&cfg, dsa_sub, true)?;
        let dsa_pages = rank.dsa.layer(dsa_block)?;
        let (kv_writer, kv_reader) = rank.decode.row_attention.as_ref().expect("row attention");
        let dsa_kv = DsaKv::rows(dsa_pages.kv, kv_writer, kv_reader)?;
        let dsa_out = rank.decode_ws.rows("delta", 0, decode_rows, d, 2)?;
        let dsa_st_32 = carve_dsa_stage(&rank.decode_ws, &cfg, cfg.dsa.n_heads, 32)?;

        let run_dsa_at = |phase: &PhasePrograms<'_>, rows: usize| -> Result<Vec<cuteafd_ffi::native_library_lifetime_fixture::RecordedProgramLaunch>> {
            rank.decode_ws.reset_step_state();
            let batch = DsaBatch {
                kv: dsa_kv,
                indexer_cache: dsa_pages.indexer,
                table_batch: rows,
                table_width: 4,
                table_stride: 4,
                segments: &[],
            };
            fixture.record_program_launches(&library)?;
            // SAFETY: fake CPU device buffers and weights belong to `rank.stream` and remain live.
            unsafe {
                run_dsa_attention(
                    &cfg,
                    phase,
                    &rank.weights,
                    CompactOverrides::default(),
                    &rank.decode_ws,
                    &dsa_w,
                    batch,
                    dsa_block,
                    dsa_block,
                    cfg.dsa.n_heads,
                    cfg.dsa.norm_eps as f32,
                    cfg.dsa.topk,
                    rows,
                    rank.sm_count,
                    view(dsa_out, 0, rows * d * 2)?,
                    rank.stream.raw,
                )?;
            }
            fixture.program_launches(&library)
        };

        // 4a. 32 rows matching signs: wq(3) + wk(2 Reuse) + wv(2 Reuse) -> kv_write at index 7!
        let dsa_32 = run_dsa_at(&rank.decode, 32)?;
        assert!(prog_name(dsa_32[0].index).contains("trellis_input_k") && prog_name(dsa_32[0].index).ends_with("_a8_decode"));
        assert_eq!(dsa_32[0].ptrs[0], x_base);
        assert!(prog_name(dsa_32[1].index).ends_with("_a8_decode"));
        assert!(prog_name(dsa_32[2].index).contains("trellis_output_n"));
        assert_eq!(dsa_32[2].ptrs[2], dsa_st_32[0].ptr as usize, "wq output -> q");
        // wk: Reuse (2 launches: core + output, NO a8_decode_input!)
        assert!(prog_name(dsa_32[3].index).ends_with("_a8_decode") && !prog_name(dsa_32[3].index).contains("trellis_input_"));
        assert!(prog_name(dsa_32[4].index).contains("trellis_output_n"));
        assert_eq!(dsa_32[4].ptrs[2], dsa_st_32[1].ptr as usize, "wk output -> k");
        // wv: Reuse (2 launches: core + output, NO a8_decode_input!)
        assert!(prog_name(dsa_32[5].index).ends_with("_a8_decode") && !prog_name(dsa_32[5].index).contains("trellis_input_"));
        assert!(prog_name(dsa_32[6].index).contains("trellis_output_n"));
        assert_eq!(dsa_32[6].ptrs[2], dsa_st_32[2].ptr as usize, "wv output -> v");
        assert!(prog_name(dsa_32[7].index).contains("kv_cache_write"));

        // 4b. 96 rows (> 64): wq(5) + wk(5) + wv(5) -> kv_write at index 15 (zero Reuse above 64 rows)!
        let dsa_96 = run_dsa_at(&rank.decode, 96)?;
        assert!(prog_name(dsa_96[15].index).contains("kv_cache_write"), "96-row DSA must run 3 x 5-launch 2-stripe Rotate");
        for start in [0usize, 5, 10] {
            assert!(prog_name(dsa_96[start].index).contains("trellis_input_k"));
            assert_eq!(dsa_96[start].scalars[0], 64);
            assert!(prog_name(dsa_96[start + 2].index).contains("trellis_input_k"));
            assert_eq!(dsa_96[start + 2].scalars[0], 32);
            assert!(prog_name(dsa_96[start + 4].index).contains("trellis_output_n"));
            assert_eq!(dsa_96[start + 4].scalars[0], 96);
        }

        // 4c. Sign mismatch on `wk.suh`: `wk` and `wv` MUST both fall back to Rotate (3 launches each)!
        let LinearWeight::Trellis { index: wk_idx, .. } = dsa_w.wk else {
            panic!("expected trellis dsa wk");
        };
        let wk_core = rank.weights.trellis_weight(wk_idx)?;
        let mut orig_wk_suh = vec![0u8; wk_core.suh.buffer.bytes];
        library.copy_d2h_quiescent(&mut orig_wk_suh, wk_core.suh.buffer)?;
        let mut bad_wk_suh = orig_wk_suh.clone();
        bad_wk_suh[0] ^= 0xff;
        library.copy_h2d(wk_core.suh.buffer, &bad_wk_suh)?;
        let mismatch_trellis = Rc::new(TrellisPrograms::bind_trunk(
            0, device, &programs, &cfg, &rank.weights, decode_rows, decode_rows, true, false,
        )?);
        let mismatch_phase = PhasePrograms::bind(
            &programs,
            &cfg,
            geom,
            &resolved_int8,
            &rank.weights,
            Some(mismatch_trellis),
            cuteafd_ffi::nemochonk::NemoChonkMqaMode::Decode,
        )?;
        let dsa_mismatch = run_dsa_at(&mismatch_phase, 32)?;
        // wq(3) + wk(3 Rotate!) + wv(3 Rotate!) -> kv_write at index 9!
        assert!(
            prog_name(dsa_mismatch[3].index).contains("trellis_input_k")
                && prog_name(dsa_mismatch[3].index).ends_with("_a8_decode"),
            "DSA wk with mismatched suh must Rotate (launch a8_decode_input), got {}",
            prog_name(dsa_mismatch[3].index)
        );
        assert!(
            prog_name(dsa_mismatch[6].index).contains("trellis_input_k")
                && prog_name(dsa_mismatch[6].index).ends_with("_a8_decode"),
            "DSA wv after mismatched wk must Rotate (launch a8_decode_input), got {}",
            prog_name(dsa_mismatch[6].index)
        );
        assert!(prog_name(dsa_mismatch[9].index).contains("kv_cache_write"));
        library.copy_h2d(wk_core.suh.buffer, &orig_wk_suh)?;

        // 5. `run_dsa_records_only` on MTP drafter (`CompactOverrides` with `mtp_progs.trellis`):
        //    - `wk` MUST Rotate its own input (3 launches: a8_in + a8_core + output), NEVER reusing stale scratch!
        //    - `wv` Reuses `wk`'s rotated scratch (2 launches: a8_core + output) when signs match,
        //      and falls back to Rotate (3 launches) when `wv.suh` differs!
        let mtp_ws = Workspace::mtp(device, &cfg, resolved_int8.context, decode_rows, 64)?;
        let mtp_core = mtp_rw.mtp_core(&cfg)?;
        let mtp_pages = crate::families::nemochonk::mtp::MtpPages::new(
            &cfg,
            resolved_int8.kv.draft,
            4,
            2,
            resolved_int8.context,
            decode_rows,
            rank.stream.clone(),
        )?;
        let mtp_kv = DsaKv::rows(
            crate::families::nemochonk::state::KvRows::new(
                mtp_progs.kv_write.layout.kv_format,
                mtp_pages.pages(),
                view(
                    mtp_pages.owner().buffer,
                    0,
                    mtp_pages.pages() * mtp_progs.kv_write.layout.page_bytes,
                )?,
            )?,
            &mtp_progs.kv_write,
            &mtp_progs.sparse_mqa,
        )?;
        let mtp_batch = DsaBatch {
            kv: mtp_kv,
            indexer_cache: Some(mtp_pages.indexer_cache()?),
            table_batch: 32,
            table_width: 4,
            table_stride: 4,
            segments: &[],
        };
        let mtp_dsa_cfg = &cfg.mtp.as_ref().expect("mtp").dsa;
        let mtp_x_ptr = mtp_ws.plane("x")?.ptr as usize;
        let mtp_st = carve_dsa_stage(&mtp_ws, &cfg, mtp_dsa_cfg.n_heads, 32)?;
        let LinearWeight::Trellis { index: mtp_wk_idx, .. } = mtp_core.dsa.wk else {
            panic!("expected trellis mtp wk");
        };
        let LinearWeight::Trellis { index: mtp_wv_idx, .. } = mtp_core.dsa.wv else {
            panic!("expected trellis mtp wv");
        };
        let mtp_wk_core = mtp_rw.trellis_weight(mtp_wk_idx)?;
        let mtp_wv_core = mtp_rw.trellis_weight(mtp_wv_idx)?;

        fixture.record_program_launches(&library)?;
        // SAFETY: fake CPU device buffers and MTP weights belong to `rank.stream` and remain live.
        unsafe {
            run_dsa_records_only(
                &cfg,
                &rank.decode,
                &mtp_rw,
                CompactOverrides {
                    trellis: Some(mtp_trellis),
                    block_fp8: None,
                },
                &mtp_ws,
                &mtp_core.dsa,
                mtp_batch,
                mtp_dsa_cfg.n_heads,
                mtp_dsa_cfg.norm_eps as f32,
                32,
                rank.sm_count,
                rank.stream.raw,
            )?;
        }
        let rec_launches = fixture.program_launches(&library)?;
        // wk (3 Rotate!) + wv (2 Reuse) + kv_write + idx_wk + index_k_write = 8 launches!
        assert_eq!(
            rec_launches.len(),
            8,
            "MTP run_dsa_records_only must emit wk(3 Rotate) + wv(2 Reuse) + kv_write + idx_wk + index_k_write"
        );
        assert!(
            prog_name(rec_launches[0].index).contains("trellis_input_k")
                && prog_name(rec_launches[0].index).ends_with("_a8_decode"),
            "drafter wk in run_dsa_records_only MUST rotate its own input, got {}",
            prog_name(rec_launches[0].index)
        );
        assert_eq!(rec_launches[0].ptrs[0], mtp_x_ptr, "drafter wk must read mtp_ws.x");
        assert_eq!(rec_launches[0].ptrs[1], mtp_wk_core.suh.buffer.ptr as usize);
        assert!(prog_name(rec_launches[1].index).ends_with("_a8_decode"));
        assert!(prog_name(rec_launches[2].index).contains("trellis_output_n"));
        assert_eq!(rec_launches[2].ptrs[2], mtp_st[1].ptr as usize, "drafter wk output -> k");
        // wv: Reuse (no input launch!)
        assert!(
            prog_name(rec_launches[3].index).ends_with("_a8_decode")
                && !prog_name(rec_launches[3].index).contains("trellis_input_"),
            "drafter wv in run_dsa_records_only should Reuse wk's rotated scratch, got {}",
            prog_name(rec_launches[3].index)
        );
        assert!(prog_name(rec_launches[4].index).contains("trellis_output_n"));
        assert_eq!(rec_launches[4].ptrs[2], mtp_st[2].ptr as usize, "drafter wv output -> v");
        assert!(prog_name(rec_launches[5].index).contains("kv_cache_write"));

        // Mutate MTP `wv.suh`: `wv` in `run_dsa_records_only` must fall back to Rotate (9 launches)!
        let mut orig_mtp_wv_suh = vec![0u8; mtp_wv_core.suh.buffer.bytes];
        library.copy_d2h_quiescent(&mut orig_mtp_wv_suh, mtp_wv_core.suh.buffer)?;
        let mut bad_mtp_wv_suh = orig_mtp_wv_suh.clone();
        bad_mtp_wv_suh[0] ^= 0xff;
        library.copy_h2d(mtp_wv_core.suh.buffer, &bad_mtp_wv_suh)?;
        let mtp_progs_mismatch =
            MtpPrograms::bind(device, &programs, geom, &resolved_int8, &mtp_rw)?;
        fixture.record_program_launches(&library)?;
        // SAFETY: fake CPU device buffers and MTP weights belong to `rank.stream` and remain live.
        unsafe {
            run_dsa_records_only(
                &cfg,
                &rank.decode,
                &mtp_rw,
                CompactOverrides {
                    trellis: mtp_progs_mismatch.trellis.as_ref(),
                    block_fp8: None,
                },
                &mtp_ws,
                &mtp_core.dsa,
                mtp_batch,
                mtp_dsa_cfg.n_heads,
                mtp_dsa_cfg.norm_eps as f32,
                32,
                rank.sm_count,
                rank.stream.raw,
            )?;
        }
        let rec_mismatch = fixture.program_launches(&library)?;
        assert_eq!(rec_mismatch.len(), 9, "mismatched MTP wv.suh must Rotate (3+3+3=9 launches)");
        assert!(
            prog_name(rec_mismatch[3].index).contains("trellis_input_k")
                && prog_name(rec_mismatch[3].index).ends_with("_a8_decode")
        );
        library.copy_h2d(mtp_wv_core.suh.buffer, &orig_mtp_wv_suh)?;
        Ok(())
    }

    #[test]
    fn fitq2_quantized_mtp_pair_projections_dispatch_native_trellis_and_standalone_bf16() -> Result<()> {
        use crate::families::nemochonk::{
            experts::RoutedExperts,
            layers::{
                carve_dsa_stage, carve_ffn_stage, run_dsa_attention, run_dsa_records_only,
                CompactOverrides, DsaBatch, DsaKv, LocalLatentCoord,
            },
            options,
            programs::{
                self, tests::build_complete_nano_fitq2_manifest, MtpPrograms, PhasePrograms,
            },
            weights::{fitq2_core_region_plan, LinearWeight, RankWeights},
            workspace::Workspace,
        };
        use crate::shared::{
            latent_moe::{LatentCoordinator, LatentExpertRoute},
            memory::device::Device,
        };
        use clap::Parser;
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_transport::ExpertV2SourceKind;
        use cuteafd_loader_io::formats::{exl3_storage::Exl3Codebook, fitq2::slots::SlotClass};
        use cuteafd_loader_nemochonk::{
            families::nemochonk::{fitq2, weights::RoutedBackend, workspace},
            plan::families::nemochonk::tests::{
                flash_params_json, write_real_package_ragged_nemochonk_snapshot,
            },
        };
        use cuteafd_loader_placement::plan::checkpoint::{Checkpoint, CheckpointView, CoreView};
        use serde_json::json;

        #[derive(clap::Parser)]
        struct Cli {
            #[command(flatten)]
            args: options::Args,
        }

        // Flash geometry (`dim=5632, index_heads=8, latent=1536, num_experts=512`) with compact
        // layer count and tiny vocab so the fake CPU fixture stays fast while exercising the
        // exact 4 Flash `fq6` MTP shapes: [128,5632], [1024,5632], [1536,5632], [5632,1536].
        let mut params = flash_params_json();
        params["vocab_size"] = json!(512);
        params["n_layers"] = json!(4);
        params["hybrid_layer_pattern"] = json!("M-*E");
        params["dsa"]["sharing"] = json!("off,off,full,off");

        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 2usize << 30)?;
        fixture.configure_device_flags(&library, 0)?;
        fixture.immediate_copies(&library)?;
        fixture.accept_program_launches(&library)?;
        let device = Device { library: &library, id: 0 };

        let dir = tempfile::tempdir_in(fixture.directory())?;
        let cfg = write_real_package_ragged_nemochonk_snapshot(
            dir.path(),
            &params,
            &|_sub_opt, e, full_blocks| if e % 2 == 0 { full_blocks - 1 } else { full_blocks },
            true,
            true,
            false,
            &|_| {},
        );
        let cp_view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let checkpoint = Checkpoint::open_view(&cp_view)?;
        let (mode, mtp_layout, _catalog) = fitq2_core_region_plan(&cfg, &cp_view, 0, 1, true)?;
        let compact = fitq2::core_projections(&cfg, &cp_view, true, 1)?;
        let fitq2_backend = RoutedBackend::Exl3 {
            codebook: Exl3Codebook::FitqF32,
            tiers: SlotClass::X.menu().to_vec(),
        };
        let decode_rows = 64usize;
        let (manifest, entries) =
            build_complete_nano_fitq2_manifest(&cfg, &cp_view, decode_rows, true)?;
        fixture.register_programs(&library, &entries)?;
        let programs = library.programs()?.with_manifest_value(manifest)?;
        let prog_name = |index: u32| entries[index as usize]["name"].as_str().unwrap();

        let make_resolved = |exl3_decode: &str| -> Result<options::Resolved> {
            let args = Cli::try_parse_from([
                "nemochonk",
                "--host-cache-bytes",
                "0",
                "--device",
                "0",
                "--exl3-decode",
                exl3_decode,
                "--max-sequences",
                "16",
                "--decode-rows",
                "64",
            ])?
            .args;
            let mut r = options::resolve_for_checkpoint_view(
                &args,
                &cfg,
                &cp_view,
                true,
                0,
                &fitq2_backend,
            )?;
            assert_eq!(r.mtp, 3, "omitted --mtp must default to 3 with quantized MTP pair projections");
            r.context = 2048;
            r.decode_graphs = false;
            r.prefill.unit_rows = 64;
            r.prefill.waves = 1;
            Ok(r)
        };
        let resolved_exact = make_resolved("exact")?;
        let resolved_int8 = make_resolved("core:int8")?;
        let geom = programs::geometry(&cfg, 1)?;

        let mtp_rw = RankWeights::load_mtp(device, &checkpoint, &cfg, mode, 1)?;
        assert_eq!(mtp_rw.layout().bytes(), mtp_layout.bytes(), "other_bytes must be 0");
        let mtp_core = mtp_rw.mtp_core(&cfg)?;
        let idx_w = mtp_core.dsa.indexer.expect("MTP indexer");

        // Give `idx_w.wk` a distinct `suh` byte pattern (matching real checkpoints where
        // `MTP.in.layers.0.attention.indexer.wk` is distinct from `MTP.in.layers.0.attention.wv`).
        let trellis_idx = |lw: LinearWeight| match lw {
            LinearWeight::Trellis { index, .. } => index,
            other => panic!("expected native LinearWeight::Trellis, got {other:?}"),
        };
        let idx_wk_w = mtp_rw.trellis_weight(trellis_idx(idx_w.wk))?;
        let idx_wqb_w = mtp_rw.trellis_weight(trellis_idx(idx_w.wq_b))?;
        let down_w = mtp_rw.trellis_weight(trellis_idx(mtp_core.moe.down_proj))?;
        let up_w = mtp_rw.trellis_weight(trellis_idx(mtp_core.moe.up_proj))?;
        let shared_w1_w = mtp_rw.trellis_weight(trellis_idx(mtp_core.moe.shared.w1))?;
        let shared_w2_w = mtp_rw.trellis_weight(trellis_idx(mtp_core.moe.shared.w2))?;
        assert_eq!(idx_wk_w.shape, [128, 5632]);
        assert_eq!(idx_wqb_w.shape, [1024, 5632]);
        assert_eq!(down_w.shape, [1536, 5632]);
        assert_eq!(up_w.shape, [5632, 1536]);
        let mut distinct_suh = vec![0u8; idx_wk_w.suh.buffer.bytes];
        distinct_suh[0] = 0x5a;
        library.copy_h2d(idx_wk_w.suh.buffer, &distinct_suh)?;

        let stream = Rc::new(Stream::new(device)?);
        let mtp_ws = Workspace::mtp(device, &cfg, resolved_int8.context, decode_rows, 64)?;
        let mtp_dsa_cfg = &cfg.mtp.as_ref().expect("mtp").dsa;
        let shared_w = cfg.moe.expert_hidden_dim * cfg.moe.num_shared_experts;

        for (label, resolved, is_int8) in [
            ("exact16", &resolved_exact, false),
            ("int8", &resolved_int8, true),
        ] {
            let phase = PhasePrograms::bind(
                &programs,
                &cfg,
                geom,
                resolved,
                &mtp_rw,
                None,
                cuteafd_ffi::nemochonk::NemoChonkMqaMode::Decode,
            )?;
            let mtp_progs = MtpPrograms::bind(device, &programs, geom, resolved, &mtp_rw)?;
            let mtp_trellis = mtp_progs.trellis.as_ref().expect("MTP trellis programs");
            assert_eq!(mtp_trellis.has_a8_decode(), is_int8);
            let expected_scratch = workspace::trellis_scratch_bytes(
                &cfg, &compact, 0, 1, decode_rows, decode_rows, is_int8, false,
            )?;
            assert_eq!(
                mtp_trellis.body_scratch_bytes() as u64,
                expected_scratch.mtp,
                "{label}: MTP trellis scratch must match offline admission byte-for-byte"
            );

            let mtp_pages = crate::families::nemochonk::mtp::MtpPages::new(
                &cfg,
                resolved.kv.draft,
                4,
                2,
                resolved.context,
                decode_rows,
                stream.clone(),
            )?;
            let mtp_kv = DsaKv::rows(
                crate::families::nemochonk::state::KvRows::new(
                    mtp_progs.kv_write.layout.kv_format,
                    mtp_pages.pages(),
                    view(
                        mtp_pages.owner().buffer,
                        0,
                        mtp_pages.pages() * mtp_progs.kv_write.layout.page_bytes,
                    )?,
                )?,
                &mtp_progs.kv_write,
                &mtp_progs.sparse_mqa,
            )?;
            let core_suffix = if is_int8 { "_fitq_q4k6_a8_decode" } else { "_fitq_q4k6" };

            for rows in [1usize, 16] {
                let dsa_st = carve_dsa_stage(&mtp_ws, &cfg, mtp_dsa_cfg.n_heads, rows)?;
                let mtp_batch = DsaBatch {
                    kv: mtp_kv,
                    indexer_cache: Some(mtp_pages.indexer_cache()?),
                    table_batch: rows,
                    table_width: 4,
                    table_stride: 4,
                    segments: &[],
                };
                let compact_ovr = CompactOverrides {
                    trellis: Some(mtp_trellis),
                    block_fp8: None,
                };

                // 1. `run_dsa_records_only`: `idx_w.wk` runs native trellis (NEVER BF16) and Rotates!
                fixture.record_program_launches(&library)?;
                // SAFETY: fake CPU device buffers belong to `stream` and remain live.
                unsafe {
                    run_dsa_records_only(
                        &cfg,
                        &phase,
                        &mtp_rw,
                        compact_ovr,
                        &mtp_ws,
                        &mtp_core.dsa,
                        mtp_batch,
                        mtp_dsa_cfg.n_heads,
                        mtp_dsa_cfg.norm_eps as f32,
                        rows,
                        188,
                        stream.raw,
                    )?;
                }
                let rec = fixture.program_launches(&library)?;
                let rec_names: Vec<_> = rec.iter().map(|l| prog_name(l.index)).collect();
                assert!(
                    !rec_names.iter().any(|n| n.contains("bf16_projection_k5632_n128")),
                    "{label} rows={rows}: quantized MTP indexer.wk must not launch BF16 projection: {rec_names:?}"
                );
                let idx_wk_core = rec
                    .iter()
                    .position(|l| prog_name(l.index) == format!("dense_trellis_k6_trellis_nemochonk_k5632_n128_s1{core_suffix}"))
                    .unwrap_or_else(|| panic!("{label} rows={rows}: missing native trellis indexer.wk in {rec_names:?}"));
                // Distinct `suh` must force an input rotation immediately before indexer.wk core!
                assert!(
                    prog_name(rec[idx_wk_core - 1].index).contains("trellis_input_k5632"),
                    "{label} rows={rows}: distinct-suh indexer.wk must Rotate before core: {rec_names:?}"
                );
                assert_eq!(rec[idx_wk_core - 1].ptrs[0], mtp_ws.plane("x")?.ptr as usize, "records indexer.wk reads plane x");
                assert_eq!(rec[idx_wk_core - 1].ptrs[1], idx_wk_w.suh.buffer.ptr as usize);
                assert_eq!(rec[idx_wk_core + 1].ptrs[2], dsa_st[7].ptr as usize, "indexer.wk -> idx_k");
                assert_ne!(rec[idx_wk_core + 1].ptrs[2], dsa_st[1].ptr as usize, "indexer.wk must not write key plane k");

                // 2. `run_dsa_attention`: native trellis `wq_b` + `wk`, standalone BF16 `weights_proj`!
                mtp_ws.reset_step_state();
                let dsa_out = mtp_ws.rows("delta", 0, rows, cfg.dim, 2)?;
                fixture.record_program_launches(&library)?;
                // SAFETY: fake CPU device buffers belong to `stream` and remain live.
                unsafe {
                    run_dsa_attention(
                        &cfg,
                        &phase,
                        &mtp_rw,
                        compact_ovr,
                        &mtp_ws,
                        &mtp_core.dsa,
                        mtp_batch,
                        0,
                        0,
                        mtp_dsa_cfg.n_heads,
                        mtp_dsa_cfg.norm_eps as f32,
                        mtp_dsa_cfg.topk,
                        rows,
                        188,
                        dsa_out,
                        stream.raw,
                    )?;
                }
                let attn = fixture.program_launches(&library)?;
                let attn_names: Vec<_> = attn.iter().map(|l| prog_name(l.index)).collect();
                assert!(
                    !attn_names.iter().any(|n| *n == "nemochonk_bf16_pair_k5632_n128_n8"),
                    "{label} rows={rows}: quantized MTP indexer.wk must NOT launch fused index_kw: {attn_names:?}"
                );
                let idx_wqb_core = attn
                    .iter()
                    .position(|l| prog_name(l.index) == format!("dense_trellis_k6_trellis_nemochonk_k5632_n1024_s1{core_suffix}"))
                    .unwrap_or_else(|| panic!("{label} rows={rows}: missing native trellis indexer.wq_b in {attn_names:?}"));
                assert!(
                    prog_name(attn[idx_wqb_core - 1].index).contains("trellis_input_k5632"),
                    "{label} rows={rows}: indexer.wq_b must Rotate q_normed before core: {attn_names:?}"
                );
                assert_eq!(attn[idx_wqb_core - 1].ptrs[0], dsa_st[4].ptr as usize, "indexer.wq_b reads q_normed");
                assert_eq!(attn[idx_wqb_core - 1].ptrs[1], idx_wqb_w.suh.buffer.ptr as usize, "indexer.wq_b uses own suh");
                assert_eq!(attn[idx_wqb_core + 1].ptrs[2], dsa_st[5].ptr as usize, "indexer.wq_b -> idx_q");

                let attn_wk_core = attn
                    .iter()
                    .position(|l| prog_name(l.index) == format!("dense_trellis_k6_trellis_nemochonk_k5632_n128_s1{core_suffix}"))
                    .unwrap_or_else(|| panic!("{label} rows={rows}: missing native trellis indexer.wk in {attn_names:?}"));
                assert!(
                    prog_name(attn[attn_wk_core - 1].index).contains("trellis_input_k5632"),
                    "{label} rows={rows}: indexer.wk must Rotate plane x before core: {attn_names:?}"
                );
                assert_eq!(
                    attn[attn_wk_core - 1].ptrs[0],
                    mtp_ws.plane("x")?.ptr as usize,
                    "indexer.wk must read plane x"
                );
                assert_ne!(
                    attn[attn_wk_core - 1].ptrs[0],
                    dsa_st[4].ptr as usize,
                    "indexer.wk must not read q_normed"
                );
                assert_eq!(
                    attn[attn_wk_core - 1].ptrs[1],
                    idx_wk_w.suh.buffer.ptr as usize,
                    "indexer.wk must use its own suh"
                );
                assert_eq!(
                    attn[attn_wk_core + 1].ptrs[2],
                    dsa_st[7].ptr as usize,
                    "indexer.wk -> idx_k (dsa_st[7])"
                );
                assert_ne!(
                    attn[attn_wk_core + 1].ptrs[2],
                    dsa_st[1].ptr as usize,
                    "indexer.wk must not write key plane k (dsa_st[1])"
                );
                let wp = attn
                    .iter()
                    .find(|l| prog_name(l.index) == "nemochonk_bf16_projection_k5632_n8")
                    .unwrap_or_else(|| panic!("{label} rows={rows}: missing standalone weights_proj in {attn_names:?}"));
                assert_eq!(wp.scalars[0], rows as u64);
                assert_eq!(wp.ptrs[0], mtp_ws.plane("x")?.ptr as usize);
                assert_eq!(wp.ptrs[1], idx_w.weights_proj.ptr as usize);
                assert_eq!(wp.ptrs[2], dsa_st[8].ptr as usize, "weights_proj -> idx_w_bf16");

                // 3. `LocalLatentCoord::route` + `prepare_shared` + `latent_up`: standalone BF16 F32
                //    `gate`, native trellis `routed_expert_down_proj`, `shared_experts.{w1,w2}`, and
                //    `routed_expert_up_proj` with distinct `routed_in` (`shortcut`) vs `shared_in` (`x`)!
                let ffn_st = carve_ffn_stage(&mtp_ws, &cfg, shared_w, rows)?;
                let routed_in = mtp_ws.rows("shortcut", 0, rows, cfg.dim, 2)?;
                let shared_in = mtp_ws.rows("x", 0, rows, cfg.dim, 2)?;
                assert_ne!(routed_in.ptr, shared_in.ptr, "routed_in and shared_in must be distinct");
                let routed_out = mtp_ws.rows("delta", 0, rows, cfg.dim, 2)?;
                let mut experts = RoutedExperts {
                    partial: None,
                    trunk: None,
                    spark: None,
                    mtp: None,
                };
                fixture.record_program_launches(&library)?;
                // SAFETY: fake CPU device buffers belong to `stream` and remain live; `route`,
                // `prepare_shared`, and `latent_up` exercise only core weights/programs and do not
                // touch routed experts.
                unsafe {
                    LocalLatentCoord::with_coord(
                        &cfg,
                        &phase,
                        &mtp_progs.clamped_relu2_shared,
                        shared_w,
                        &mtp_rw,
                        compact_ovr,
                        &mtp_ws,
                        mtp_core.moe,
                        &mut experts,
                        true,
                        ExpertV2SourceKind::Decode,
                        None,
                        |coord| {
                            let _ = coord.route(0, LatentExpertRoute::Onboarded)?;
                            coord.prepare_shared(0, true)?;
                            coord.latent_up(0)?;
                            Ok(())
                        },
                        routed_in,
                        shared_in,
                        routed_out,
                        None,
                        rows,
                        188,
                        stream.raw,
                        |_, _| Ok(()),
                    )?;
                }
                let moe = fixture.program_launches(&library)?;
                let moe_names: Vec<_> = moe.iter().map(|l| prog_name(l.index)).collect();
                assert!(
                    !moe_names.iter().any(|n| *n == "nemochonk_bf16_pair_k5632_n512_f32_n1536"),
                    "{label} rows={rows}: quantized MTP down_proj must NOT launch fused route_down: {moe_names:?}"
                );
                let gate = moe
                    .iter()
                    .find(|l| prog_name(l.index) == "nemochonk_bf16_projection_k5632_n512_f32")
                    .unwrap_or_else(|| panic!("{label} rows={rows}: missing standalone gate in {moe_names:?}"));
                assert_eq!(gate.scalars[0], rows as u64);
                assert_eq!(gate.ptrs[0], routed_in.ptr as usize, "gate reads routed_in");
                assert_ne!(gate.ptrs[0], shared_in.ptr as usize, "gate must not read shared_in");
                assert_eq!(gate.ptrs[1], mtp_core.moe.gate.ptr as usize);
                assert_eq!(gate.ptrs[2], ffn_st[4].ptr as usize, "gate -> router_logits");

                let down_core = moe
                    .iter()
                    .position(|l| prog_name(l.index) == format!("dense_trellis_k6_trellis_nemochonk_k5632_n1536_s1{core_suffix}"))
                    .unwrap_or_else(|| panic!("{label} rows={rows}: missing native trellis down_proj in {moe_names:?}"));
                assert_eq!(moe[down_core - 1].ptrs[0], routed_in.ptr as usize, "down_proj reads routed_in");
                assert_ne!(moe[down_core - 1].ptrs[0], shared_in.ptr as usize, "down_proj must not read shared_in");
                assert_eq!(moe[down_core - 1].ptrs[1], down_w.suh.buffer.ptr as usize, "down_proj uses own suh");
                assert_eq!(moe[down_core + 1].ptrs[2], ffn_st[2].ptr as usize, "down_proj -> latent_down");

                let shared_w1_core = moe
                    .iter()
                    .position(|l| prog_name(l.index) == format!("dense_trellis_k6_trellis_nemochonk_k5632_n7168_s1{core_suffix}"))
                    .unwrap_or_else(|| panic!("{label} rows={rows}: missing native trellis shared.w1 in {moe_names:?}"));
                assert_eq!(moe[shared_w1_core - 1].ptrs[0], shared_in.ptr as usize, "shared.w1 reads shared_in");
                assert_ne!(moe[shared_w1_core - 1].ptrs[0], routed_in.ptr as usize, "shared.w1 must not read routed_in");
                assert_eq!(moe[shared_w1_core - 1].ptrs[1], shared_w1_w.suh.buffer.ptr as usize, "shared.w1 uses own suh");
                assert_eq!(moe[shared_w1_core + 1].ptrs[2], ffn_st[0].ptr as usize, "shared.w1 -> act");

                let shared_w2_core = moe
                    .iter()
                    .position(|l| prog_name(l.index) == format!("dense_trellis_k6_trellis_nemochonk_k7168_n5632_s1{core_suffix}"))
                    .unwrap_or_else(|| panic!("{label} rows={rows}: missing native trellis shared.w2 in {moe_names:?}"));
                assert_eq!(moe[shared_w2_core - 1].ptrs[0], ffn_st[0].ptr as usize, "shared.w2 reads act");
                assert_eq!(moe[shared_w2_core - 1].ptrs[1], shared_w2_w.suh.buffer.ptr as usize, "shared.w2 uses own suh");
                assert_eq!(moe[shared_w2_core + 1].ptrs[2], ffn_st[1].ptr as usize, "shared.w2 -> shared_out");

                let up_core = moe
                    .iter()
                    .position(|l| prog_name(l.index) == format!("dense_trellis_k6_trellis_nemochonk_k1536_n5632_s1{core_suffix}"))
                    .unwrap_or_else(|| panic!("{label} rows={rows}: missing native trellis up_proj in {moe_names:?}"));
                assert_eq!(moe[up_core - 1].ptrs[0], ffn_st[3].ptr as usize, "up_proj reads latent_sum");
                assert_eq!(moe[up_core - 1].ptrs[1], up_w.suh.buffer.ptr as usize, "up_proj uses own suh");
                assert_eq!(moe[up_core + 1].ptrs[2], routed_out.ptr as usize, "up_proj -> routed_out");
            }
        }
        Ok(())
    }

    #[test]
    fn fitq2_trunk_routed_expert_proj_dispatches_plain8_fq6_and_bf16_across_step_ctx_and_local_coord() -> Result<()> {
        use crate::families::nemochonk::{
            experts::RoutedExperts,
            layers::{carve_ffn_stage, CompactOverrides, LocalLatentCoord, StepCtx},
            options,
            programs::{
                self, tests::build_complete_nano_fitq2_manifest, PhasePrograms, TrellisPrograms,
            },
            weights::{fitq2_core_region_plan, LinearWeight, RankWeights},
            workspace::Workspace,
        };
        use crate::shared::{
            latent_moe::{LatentCoordinator, LatentExpertRoute},
            memory::device::Device,
        };
        use clap::Parser;
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_ffi::nemochonk::NemoChonkMqaMode;
        use cuteafd_loader_io::formats::{exl3_storage::Exl3Codebook, fitq2::slots::SlotClass};
        use cuteafd_loader_nemochonk::{
            families::nemochonk::{
                cache::GdpLayout,
                weights::RoutedBackend,
                workspace::{Phase, RankStep},
            },
            plan::families::nemochonk::tests::{
                nano_params_json, write_fitq2_nemochonk_snapshot_with_sha, Fitq2FixtureOpts,
            },
        };
        use cuteafd_loader_placement::plan::checkpoint::{Checkpoint, CheckpointView, CoreView};
        use cuteafd_transport::ExpertV2SourceKind;
        use serde_json::json;

        #[derive(clap::Parser)]
        struct Cli {
            #[command(flatten)]
            args: options::Args,
        }

        // Exact Nano geometry (`dim=3072, latent=768, num_experts=512`) with 3 trunk MoE sublayers
        // exercising `plain8`, `fq6`, and exact `BF16` side-by-side in one checkpoint.
        let mut params = nano_params_json();
        params["vocab_size"] = json!(2048);
        params["n_layers"] = json!(8);
        params["hybrid_layer_pattern"] = json!("M-ME*EME");
        params["dsa"]["sharing"] = json!("off,off,off,off,full,off,off,off");

        let preview = NemoChonkConfig::from_params(&params)?;
        let moe_subs: Vec<usize> = preview
            .moe_blocks()
            .into_iter()
            .map(|b| preview.blocks[b].mixer_sublayer)
            .collect();
        assert_eq!(moe_subs.len(), 3);
        let (sub_plain8, sub_fq6, sub_bf16) = (moe_subs[0], moe_subs[1], moe_subs[2]);

        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 2usize << 30)?;
        fixture.configure_device_flags(&library, 0)?;
        fixture.immediate_copies(&library)?;
        fixture.accept_program_launches(&library)?;
        let device = Device { library: &library, id: 0 };

        let dir = tempfile::tempdir_in(fixture.directory())?;
        let sha = |bytes: &[u8]| cuteafd_core::reply_ref_table::table_sha256_hex(bytes);
        let cfg = write_fitq2_nemochonk_snapshot_with_sha(
            dir.path(),
            &params,
            &Fitq2FixtureOpts {
                core_code: "fq6",
                core_code_overrides: vec![
                    (format!("layers.{sub_plain8}.routed_expert_down_proj"), "plain8"),
                    (format!("layers.{sub_plain8}.routed_expert_up_proj"), "plain8"),
                    (format!("layers.{sub_fq6}.routed_expert_down_proj"), "fq6"),
                    (format!("layers.{sub_fq6}.routed_expert_up_proj"), "fq6"),
                    (format!("layers.{sub_bf16}.routed_expert_down_proj"), "exact"),
                    (format!("layers.{sub_bf16}.routed_expert_up_proj"), "exact"),
                ],
                routed_codes: vec!["fq2p5", "fq3p5"],
                mtp_routed_fitq2: true,
                include_mtp: true,
                quantize_extra_mtp: true,
                quantize_trunk_routed_proj: true,
                a8_block_size: Some(Some(128)),
                ..Default::default()
            },
            &sha,
        );
        let cp_view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let checkpoint = Checkpoint::open_view(&cp_view)?;
        let (mode, trunk_layout, _catalog) = fitq2_core_region_plan(&cfg, &cp_view, 0, 1, false)?;
        let fitq2_backend = RoutedBackend::Exl3 {
            codebook: Exl3Codebook::FitqF32,
            tiers: SlotClass::M.menu().to_vec(),
        };
        let decode_rows = 64usize;
        let (manifest, entries) =
            build_complete_nano_fitq2_manifest(&cfg, &cp_view, decode_rows, true)?;
        fixture.register_programs(&library, &entries)?;
        let programs = library.programs()?.with_manifest_value(manifest)?;
        let prog_name = |index: u32| entries[index as usize]["name"].as_str().unwrap();

        let make_resolved = |exl3_decode: &str, exl3_prefill: &str| -> Result<options::Resolved> {
            let args = Cli::try_parse_from([
                "nemochonk",
                "--host-cache-bytes",
                "0",
                "--device",
                "0",
                "--exl3-decode",
                exl3_decode,
                "--exl3-prefill",
                exl3_prefill,
                "--max-sequences",
                "16",
                "--decode-rows",
                "64",
            ])?
            .args;
            let mut r = options::resolve_for_checkpoint_view(
                &args,
                &cfg,
                &cp_view,
                true,
                0,
                &fitq2_backend,
            )?;
            r.context = 2048;
            r.decode_graphs = false;
            r.prefill.unit_rows = 64;
            r.prefill.waves = 1;
            Ok(r)
        };

        let rw = RankWeights::load(device, &checkpoint, &cfg, mode, 0, 1)?;
        assert_eq!(rw.layout().bytes(), trunk_layout.bytes(), "other_bytes must be 0");
        rw.validate_trunk(&cfg, 1)?;

        let trellis_idx = |lw: LinearWeight| match lw {
            LinearWeight::Trellis { index, .. } => index,
            other => panic!("expected native LinearWeight::Trellis, got {other:?}"),
        };
        let plain8_moe = rw.moe_core(&cfg, sub_plain8)?;
        let plain8_down_w = rw.trellis_weight(trellis_idx(plain8_moe.down_proj))?;
        let plain8_up_w = rw.trellis_weight(trellis_idx(plain8_moe.up_proj))?;
        assert_eq!(plain8_down_w.width(), 8);
        assert_eq!(plain8_up_w.width(), 8);

        let fq6_moe = rw.moe_core(&cfg, sub_fq6)?;
        let fq6_down_w = rw.trellis_weight(trellis_idx(fq6_moe.down_proj))?;
        let fq6_up_w = rw.trellis_weight(trellis_idx(fq6_moe.up_proj))?;
        assert_eq!(fq6_down_w.width(), 6);
        assert_eq!(fq6_up_w.width(), 6);

        let bf16_moe = rw.moe_core(&cfg, sub_bf16)?;
        assert!(matches!(bf16_moe.down_proj, LinearWeight::Bf16 { k: 3072, n: 768, .. }));
        assert!(matches!(bf16_moe.up_proj, LinearWeight::Bf16 { k: 768, n: 3072, .. }));

        let geom = programs::geometry(&cfg, 1)?;
        let stream = Stream::new(device)?;
        let gdp = GdpLayout::new(&cfg, 1)?;
        let step = RankStep {
            cfg: &cfg,
            gdp,
            ranks: 1,
            has_dsa: true,
            context: 2048,
            drafter: true,
        };
        let decode_ws = Workspace::allocate(device, 0, "decode", &step, Phase::Decode, decode_rows)?;
        let prefill_ws = Workspace::allocate(device, 0, "unit.0", &step, Phase::Prefill, 64)?;
        let shared_w = cfg.moe.expert_hidden_dim * cfg.moe.num_shared_experts;

        let configs = [
            ("decode_exact16", NemoChonkMqaMode::Decode, make_resolved("exact", "exact")?, false, false),
            ("decode_int8", NemoChonkMqaMode::Decode, make_resolved("core:int8", "exact")?, true, false),
            ("prefill_exact16", NemoChonkMqaMode::Prefill, make_resolved("exact", "exact")?, false, false),
            ("prefill_int8", NemoChonkMqaMode::Prefill, make_resolved("exact", "core:int8")?, false, true),
        ];

        for (label, mqa_mode, resolved, is_a8_decode, is_a8_prefill) in configs {
            let is_decode = mqa_mode == NemoChonkMqaMode::Decode;
            let trellis = Rc::new(TrellisPrograms::bind_trunk(
                0,
                device,
                &programs,
                &cfg,
                &rw,
                64,
                decode_rows,
                is_a8_decode,
                is_a8_prefill,
            )?);
            let phase = PhasePrograms::bind(
                &programs,
                &cfg,
                geom,
                &resolved,
                &rw,
                Some(trellis),
                mqa_mode,
            )?;
            let ws = if is_decode { &decode_ws } else { &prefill_ws };

            for rows in [1usize, 16] {
                let ffn_st = carve_ffn_stage(ws, &cfg, shared_w, rows)?;
                let routed_in = ws.rows("update", 0, rows, cfg.dim, 2)?;
                let shared_in = ws.rows("x", 0, rows, cfg.dim, 2)?;
                assert_ne!(routed_in.ptr, shared_in.ptr);
                let delta = ws.rows("delta", 0, rows, cfg.dim, 2)?;
                let ctx = StepCtx {
                    cfg: &cfg,
                    phase: &phase,
                    weights: &rw,
                    ws,
                    library: &library,
                    stream: stream.raw,
                    rows,
                    sm_count: 188,
                };

                // Exercise BOTH `StepCtx::run_moe_route_and_down` + `StepCtx::run_moe_up_proj`
                // AND `LocalLatentCoord::route` + `LocalLatentCoord::latent_up` for all 3 sublayers.
                for via_coord in [false, true] {
                    let path_tag = if via_coord { "LocalLatentCoord" } else { "StepCtx" };

                    // A. Exact BF16 sublayer keeps fused `route_down` + BF16 `up_proj`.
                    fixture.record_program_launches(&library)?;
                    // SAFETY: fake CPU device buffers live on `stream`.
                    unsafe {
                        if via_coord {
                            let mut experts = RoutedExperts { partial: None, trunk: None, spark: None, mtp: None };
                            LocalLatentCoord::with_coord(
                                &cfg, &phase, &phase.clamped_relu2_shared, shared_w, &rw,
                                CompactOverrides::default(), ws, bf16_moe, &mut experts, false,
                                ExpertV2SourceKind::Decode, None,
                                |coord| {
                                    let _ = coord.route(sub_bf16, LatentExpertRoute::Onboarded)?;
                                    coord.latent_up(sub_bf16)?;
                                    Ok(())
                                },
                                routed_in, shared_in, delta, None, rows, 188, stream.raw,
                                |_, _| Ok(()),
                            )?;
                        } else {
                            let _ = ctx.run_moe_route_and_down(sub_bf16, routed_in)?;
                            ctx.run_moe_up_proj(sub_bf16, ffn_st[3], delta)?;
                        }
                    }
                    let bf16_launches = fixture.program_launches(&library)?;
                    let bf16_names: Vec<_> = bf16_launches.iter().map(|l| prog_name(l.index)).collect();
                    assert!(
                        bf16_names.contains(&"nemochonk_bf16_pair_k3072_n512_f32_n768"),
                        "{label}/{path_tag} rows={rows}: exact BF16 must use fused route_down: {bf16_names:?}"
                    );
                    assert!(
                        bf16_names.contains(&"nemochonk_bf16_projection_k768_n3072"),
                        "{label}/{path_tag} rows={rows}: exact BF16 must use BF16 up_proj: {bf16_names:?}"
                    );
                    assert!(
                        !bf16_names.iter().any(|n| n.starts_with("dense_trellis_k6_")),
                        "{label}/{path_tag} rows={rows}: exact BF16 must not launch trellis: {bf16_names:?}"
                    );

                    // B. Quantized `plain8` and `fq6` sublayers launch standalone BF16 F32 `gate`
                    //    + native trellis `down_proj` and `up_proj` (NEVER fused `route_down`).
                    for (sub, moe_w, down_w, up_w, book, is_plain8) in [
                        (sub_plain8, plain8_moe, plain8_down_w, plain8_up_w, "fitq_plain8", true),
                        (sub_fq6, fq6_moe, fq6_down_w, fq6_up_w, "fitq_q4k6", false),
                    ] {
                        fixture.record_program_launches(&library)?;
                        // SAFETY: fake CPU device buffers live on `stream`.
                        unsafe {
                            if via_coord {
                                let mut experts = RoutedExperts { partial: None, trunk: None, spark: None, mtp: None };
                                LocalLatentCoord::with_coord(
                                    &cfg, &phase, &phase.clamped_relu2_shared, shared_w, &rw,
                                    CompactOverrides::default(), ws, moe_w, &mut experts, false,
                                    ExpertV2SourceKind::Decode, None,
                                    |coord| {
                                        let _ = coord.route(sub, LatentExpertRoute::Onboarded)?;
                                        coord.latent_up(sub)?;
                                        Ok(())
                                    },
                                    routed_in, shared_in, delta, None, rows, 188, stream.raw,
                                    |_, _| Ok(()),
                                )?;
                            } else {
                                let _ = ctx.run_moe_route_and_down(sub, routed_in)?;
                                ctx.run_moe_up_proj(sub, ffn_st[3], delta)?;
                            }
                        }
                        let launches = fixture.program_launches(&library)?;
                        let names: Vec<_> = launches.iter().map(|l| prog_name(l.index)).collect();
                        assert!(
                            !names.contains(&"nemochonk_bf16_pair_k3072_n512_f32_n768"),
                            "{label}/{path_tag}/{book} rows={rows}: quantized down_proj must NOT launch fused route_down: {names:?}"
                        );
                        let gate = launches
                            .iter()
                            .find(|l| prog_name(l.index) == "nemochonk_bf16_projection_k3072_n512_f32")
                            .unwrap_or_else(|| panic!("{label}/{path_tag}/{book} rows={rows}: missing standalone gate in {names:?}"));
                        assert_eq!(gate.scalars[0], rows as u64);
                        assert_eq!(gate.ptrs[0], routed_in.ptr as usize, "gate reads routed_in");
                        assert_ne!(gate.ptrs[0], shared_in.ptr as usize, "gate must not read shared_in");
                        assert_eq!(gate.ptrs[1], moe_w.gate.ptr as usize);
                        assert_eq!(gate.ptrs[2], ffn_st[4].ptr as usize, "gate -> router_logits");

                        let suffix = if !is_decode && is_a8_prefill {
                            "_a8"
                        } else if is_decode && is_a8_decode {
                            "_a8_decode"
                        } else if is_decode && is_plain8 {
                            "_fused"
                        } else {
                            ""
                        };
                        let want_down = format!("dense_trellis_k6_trellis_nemochonk_k3072_n768_s1_{book}{suffix}");
                        let want_up = format!("dense_trellis_k6_trellis_nemochonk_k768_n3072_s1_{book}{suffix}");
                        let down_pos = launches
                            .iter()
                            .position(|l| prog_name(l.index) == want_down)
                            .unwrap_or_else(|| panic!("{label}/{path_tag}/{book} rows={rows}: missing {want_down} in {names:?}"));
                        let up_pos = launches
                            .iter()
                            .position(|l| prog_name(l.index) == want_up)
                            .unwrap_or_else(|| panic!("{label}/{path_tag}/{book} rows={rows}: missing {want_up} in {names:?}"));

                        if suffix == "_fused" {
                            // Fused K8 takes `[input, payload, suh, svh, scratch, output]`.
                            assert_eq!(launches[down_pos].ptrs[0], routed_in.ptr as usize);
                            assert_eq!(launches[down_pos].ptrs[2], down_w.suh.buffer.ptr as usize);
                            assert_eq!(launches[down_pos].ptrs[5], ffn_st[2].ptr as usize);
                            assert_eq!(launches[up_pos].ptrs[0], ffn_st[3].ptr as usize);
                            assert_eq!(launches[up_pos].ptrs[2], up_w.suh.buffer.ptr as usize);
                            assert_eq!(launches[up_pos].ptrs[5], delta.ptr as usize);
                        } else if suffix == "_a8" {
                            // Fused H128 + A8 prefill writes output via `trellis_output` right after.
                            assert_eq!(launches[down_pos + 1].ptrs[2], ffn_st[2].ptr as usize);
                            assert_eq!(launches[up_pos + 1].ptrs[2], delta.ptr as usize);
                        } else {
                            // 3-step (input -> core -> output) for unfused exact16 and A8 decode.
                            assert_eq!(launches[down_pos - 1].ptrs[0], routed_in.ptr as usize);
                            assert_eq!(launches[down_pos - 1].ptrs[1], down_w.suh.buffer.ptr as usize);
                            assert_eq!(launches[down_pos + 1].ptrs[2], ffn_st[2].ptr as usize);
                            assert_eq!(launches[up_pos - 1].ptrs[0], ffn_st[3].ptr as usize);
                            assert_eq!(launches[up_pos - 1].ptrs[1], up_w.suh.buffer.ptr as usize);
                            assert_eq!(launches[up_pos + 1].ptrs[2], delta.ptr as usize);
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
