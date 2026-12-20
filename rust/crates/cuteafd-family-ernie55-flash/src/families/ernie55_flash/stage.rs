//! Three bundled dSpark transformer blocks over one up-to-16-member wave.
use super::projections::ProjectionScratch;
use super::{block::{self, BlockOps}, draft::DraftWeights, draft_context::DraftContext,
    forward::{F32Meet, FfnBuffers, HcaOutput, RouteViews}, native::NativeTarget, projections::RankProjections};
use crate::shared::{experts::rtx::{ExpertInput, Routes, RtxExpertLayer, RtxShard},
    memory::{device::{Device, Stream}, weight_arena::{DeviceArena, workspace_arena}}, peer_split::PeerExchange};
use anyhow::{Context, Result, ensure};
use cuteafd_core::memory_layout::{ArenaTag, arena_class};
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, ernie55_flash::{ErnieTargetOps,
    dspark::{DraftAttention, MEMBERS, WIDTH}}, programs::{BoundProgram, Programs}};
use cuteafd_loader_ernie55_flash::{families::ernie55_flash::Ernie55FlashConfig, families::ernie55_flash::execution::PairTransportAdmission as Pair, families::ernie55_flash::fit::DRAFT_EXPERT_ROWS as CAPACITY_ROWS, families::ernie55_flash::fit::DraftRank, families::ernie55_flash::fit::draft_stage_arena};

pub(super) struct Stages<'a> {
    arena: DeviceArena<'a, arena_class::ReadWrite>,
    device: Device<'a>,
    native: NativeTarget<'a>,
    rowwise: ErnieTargetOps<'a>,
    query: BoundProgram<'a>,
    rank: usize,
    ranks: usize,
}
#[derive(Clone, Copy)]
pub(super) struct WaveOperands {
    /// E2 query and inverse-rotation use valid nonnegative positions even for padded members.
    pub positions: Buffer,
    /// Signed physical slot descriptors suppress every masked member's attention work.
    pub windows: Buffer,
    pub plain_phase: Buffer,
    pub phase_rows: usize,
}

impl<'a> Stages<'a> {
    pub fn new(device: Device<'a>, programs: &Programs<'a>, cfg: &Ernie55FlashConfig,
        rank: usize, ranks: usize, admitted: &DraftRank) -> Result<Self> {
        ensure!(admitted.stages == draft_stage_arena(cfg, rank, ranks)?, "ERNIE stage workspace differs from admission");
        device.run(|| {
            let native = NativeTarget::draft(programs, ranks, CAPACITY_ROWS)?;
            let query = block::load_query(device, programs, ranks, CAPACITY_ROWS)?;
            let rowwise = device.library.ernie_target_ops()?;
            let arena = workspace_arena(device.library, admitted.stages.clone(), ArenaTag::drafter_workspace("ernie55_flash/dspark-stages"))?;
            Ok(Self { arena, device, native, rowwise, query, rank, ranks })
        })
    }
    pub(super) fn b(&self, name: &str) -> Result<Buffer> {
        Ok(self.arena.view(name, self.arena.layout().view(name).with_context(|| format!("ERNIE stage lacks {name}"))?.bytes())?.buffer)
    }
    fn block<'r>(&'r self, w: &'r RankProjections<'a>) -> BlockOps<'r, 'a> {
        BlockOps { weights: w, native: &self.native, device: self.device, rowwise: &self.rowwise, live: None,
            query: &self.query, rank: self.rank, ranks: self.ranks, rows: CAPACITY_ROWS,
            phase: super::StepPhase::Prefill, namespace: "model.mtp" }
    }

    unsafe fn attend(&self, stage: usize, members: usize, w: &RankProjections<'a>, attention: &DraftAttention<'a>,
        scratch: Option<&ProjectionScratch<'_>>, input: Buffer, ring: cuteafd_ffi::DsparkRingView, wave: WaveOperands,
        stream: &Stream<'_>) -> Result<()> {
        let rows = members * WIDTH;
        let b = |name| self.b(name);
        let ops = self.block(w);
        let stem = format!("model.mtp.{stage}.self_attn");
        self.device.run(|| unsafe {
            ops.mhc_pre(stage, false, rows, input, b("post")?, b("comb")?, b("normalized")?, b("mhc_scratch")?, stream)?;
            ops.query(stage, rows, wave.phase_rows, b("normalized")?, b("q_down")?, b("q_latent")?, b("q_raw")?,
                b("query")?, wave.positions, wave.plain_phase, scratch, stream)?;
            w.project(&format!("{stem}.linear_kv_proj"), rows, super::StepPhase::Prefill, b("normalized")?, b("kv_projection")?, scratch, stream)?;
            attention.kv(b("kv_projection")?, w.tensor(&format!("{stem}.kv_layernorm.weight"))?,
                wave.positions, wave.plain_phase, b("kv")?, rows, wave.phase_rows, stream.raw)?;
            attention.attend(b("query")?, ring, b("kv")?, w.tensor(&format!("{stem}.core_attention.attn_sink"))?,
                wave.windows, b("attention")?, members, ring.slots, stream.raw)?;
            ops.hca_vha_partial(stage, rows, b("attention")?, b("vha_partial")?, stream)
        })
    }

    unsafe fn output(&self, stage: usize, rows: usize, w: &RankProjections<'a>, scratch: Option<&ProjectionScratch<'_>>,
        wave: WaveOperands, stream: &Stream<'_>) -> Result<()> {
        let b = |name| self.b(name);
        let ops = self.block(w);
        unsafe {
            ops.hca_vha_apply(stage, rows, b("attention")?, b(if self.ranks == 1 {"vha_partial"} else {"vha_sum"})?,
                wave.positions, wave.plain_phase, b("mixed")?, stream)?;
            ops.hca_output(stage, rows, &HcaOutput { mixed: b("mixed")?, q_latent: b("q_latent")?, group_in: b("group_in")?,
                group_out: b("group_out")?, grouped: b("grouped")?, gate_logits: b("gate_logits")?, gated: b("gated")?,
                output: b(if self.ranks == 1 {"delta"} else {"partial"})? }, scratch, stream)
        }
    }

    unsafe fn route(&self, stage: usize, rows: usize, w: &RankProjections<'a>, scratch: Option<&ProjectionScratch<'_>>,
        input: Buffer, stream: &Stream<'_>) -> Result<RouteViews> {
        let b = |name| self.b(name);
        let ops = self.block(w);
        let route = RouteViews { latent: b("latent")?, ids: b("route_ids")?, weights: b("route_weights")?,
            sum: b(if self.ranks == 1 {"latent_sum"} else {"latent_partial"})? };
        unsafe {
            if self.ranks == 2 {
                w.egress(&format!("model.mtp.{stage}.self_attn.o_proj"), rows, b("sum")?, b("delta")?, stream)?;
            }
            ops.mhc_post_pre(stage, true, rows, b("delta")?, input, b("post")?, b("comb")?,
                b("attention_residual")?, b("normalized")?, b("mhc_scratch")?, stream)?;
            ops.latent_route(stage, rows, b("normalized")?, route.latent, route.ids, route.weights, b("router_scratch")?, scratch, stream)?;
            ops.ffn(stage, true, rows, b("normalized")?, &FfnBuffers { gate: b("ffn_gate")?, up: b("ffn_up")?,
                activated: b("ffn_activated")?, output: b(if self.ranks == 1 {"shared_output"} else {"partial"})? }, scratch, stream)?;
        }
        Ok(route)
    }

    unsafe fn finish(&self, stage: usize, rows: usize, w: &RankProjections<'a>, scratch: Option<&ProjectionScratch<'_>>, stream: &Stream<'_>) -> Result<Buffer> {
        let b = |name| self.b(name);
        let ops = self.block(w);
        let out = b("output_residual")?;
        unsafe {
            if self.ranks == 2 {
                w.egress(&format!("model.mtp.{stage}.block_sparse_moe.shared_experts.w2"), rows, b("sum")?, b("shared_output")?, stream)?;
            }
            ops.latent_finish(stage, rows, b("latent_sum")?, b("latent_norm")?, b("latent_output")?, scratch, stream)?;
            ops.moe_post(rows, b("latent_output")?, b("shared_output")?, b("attention_residual")?,
                b("post")?, b("comb")?, out, stream)?;
        }
        Ok(out)
    }
}

/// One step of the serialized stage chain. The shared expert projection and
/// routed token sum remain independent FP32 partials on TP2.
unsafe fn route_experts(w: &mut DraftWeights<'_>, stage: usize, rows: usize, input: Buffer, stream: &Stream<'_>,
    abort: &mut dyn FnMut()) -> Result<()> {
    let route = unsafe { w.stages.route(stage, rows, &w.projections, w.projection_scratch.as_ref(), input, stream)? };
    let shard = if w.stages.ranks == 1 {RtxShard::Whole} else {RtxShard::Tp2 { rank: w.stages.rank as u8 }};
    super::experts::validate_resident(&w.experts, stage, rows, &route, stream, shard)?;
    unsafe { w.experts.enqueue_sum_into(stage, rows, ExpertInput::Bf16(route.latent.ptr),
        Routes { ids: route.ids.ptr, weights: route.weights.ptr }, route.sum, stream.raw, abort) }
}

/// # Safety
/// Input is the published anchor-plus-noise four-stream embedding for all active `members * WIDTH` rows.
/// Windows describe committed rings, phase and position views stay live, and
/// the enclosing execution owns each stream through completion or terminal drain.
pub(super) unsafe fn run_one<'a>(w: &mut DraftWeights<'a>, ctx: &DraftContext<'a>, wave: WaveOperands,
    members: usize, mut input: Buffer, stream: &Stream<'_>, abort: &mut dyn FnMut()) -> Result<Buffer> {
    ensure!((1..=MEMBERS).contains(&members) && w.stages.ranks == 1 && w.stages.device.id == stream.device.id
        && ctx.stream() == stream.raw, "ERNIE single-rank stage stream");
    let rows = members * WIDTH;
    for stage in 0..3 {
        unsafe {
            w.stages.attend(stage, members, &w.projections, &w.attention, w.projection_scratch.as_ref(), input, ctx.ring_view(stage)?, wave, stream)?;
            w.stages.output(stage, rows, &w.projections, w.projection_scratch.as_ref(), wave, stream)?;
            route_experts(w, stage, rows, input, stream, abort)?;
            input = w.stages.finish(stage, rows, &w.projections, w.projection_scratch.as_ref(), stream)?;
        }
    }
    Ok(input)
}

/// # Safety
/// Both wave views are identical and rank-ordered. Exchange and ring streams
/// retain all sources through completion. Abort/drain both ranks before reuse after an error.
/// Leaves the final stage's FFN finish deferred for fusion into `DraftPrepare`.
pub(super) unsafe fn run_pair<'a>(w: [&mut DraftWeights<'a>; 2], contexts: [&DraftContext<'a>; 2],
    waves: [WaveOperands; 2], members: usize, input: [Buffer; 2], streams: [&Stream<'_>; 2],
    peer: &PeerExchange<'_>, meet: &F32Meet<'_>, graphs: [&super::graphs::TargetGraphs<'a>; 2],
    abort: &mut dyn FnMut()) -> Result<()> {
    use super::graphs::Section;
    ensure!((1..=MEMBERS).contains(&members), "ERNIE pair stage wave extent");
    peer.require_live()?;
    for i in 0..2 {
        ensure!(w[i].stages.ranks == 2 && w[i].stages.rank == i && w[i].stages.device.id == streams[i].device.id
            && peer.device(i) == streams[i].device.id && peer.stream(i) == streams[i].raw
            && contexts[i].state_slots() == contexts[0].state_slots()
            && contexts[i].stream() == streams[i].raw && peer.abort_word(i)?.is_some(), "ERNIE draft TP2 rank/stream");
    }
    let rows = members * WIDTH;
    let sum = |w: &[&mut DraftWeights<'a>; 2], slot, width, src, dst| -> Result<()> {
        unsafe { meet.sum(peer, slot, rows * width, [w[0].stages.b(src)?, w[1].stages.b(src)?],
            [w[0].stages.b(dst)?, w[1].stages.b(dst)?]) }
    };
    for stage in 0..3 {
        let prev_ffn = stage > 0;
        unsafe {
            for i in 0..2 {
                let ring = contexts[i].ring_view(stage)?;
                graphs[i].draft_run(stage, members, Section::DraftAttend, prev_ffn, || {
                    if prev_ffn {
                        let out = w[i].stages.finish(stage - 1, rows, &w[i].projections, w[i].projection_scratch.as_ref(), streams[i])?;
                        debug_assert_eq!(out.ptr, input[i].ptr);
                    }
                    w[i].stages.attend(stage, members, &w[i].projections, &w[i].attention, w[i].projection_scratch.as_ref(), input[i],
                        ring, waves[i], streams[i])
                })?;
            }
            sum(&w, Pair::VHA, 16 * 512, "vha_partial", "vha_sum")?;
            for i in 0..2 {
                graphs[i].draft_run(stage, members, Section::DraftOutput, false, || {
                    w[i].stages.output(stage, rows, &w[i].projections, w[i].projection_scratch.as_ref(), waves[i], streams[i])
                })?;
            }
            sum(&w, Pair::OUTPUT, 4096, "partial", "sum")?;
            for i in 0..2 {
                graphs[i].draft_run(stage, members, Section::DraftRoute, false, || {
                    route_experts(w[i], stage, rows, input[i], streams[i], abort)
                })?;
            }
            sum(&w, Pair::OUTPUT, 4096, "partial", "sum")?;
            sum(&w, Pair::LATENT, 2048, "latent_partial", "latent_sum")?;
        }
    }
    Ok(())
}

/// Complete stage 2's deferred FFN finish inside the rank-local proposal preparation graph.
pub(super) unsafe fn finish_final<'a>(w: &DraftWeights<'a>, rows: usize, stream: &Stream<'_>) -> Result<Buffer> {
    unsafe { w.stages.finish(2, rows, &w.projections, w.projection_scratch.as_ref(), stream) }
}
