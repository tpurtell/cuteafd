//! Private proposal head over up to 16 active members per wave. All seven
//! steps consume the same block's LM logits; Markov feedback and shard meet stay device-side.
use super::{draft::DraftWeights, native::TargetHead, projections::RankProjections};
use crate::shared::{distributed_head::Handoff, memory::{device::{Device, Stream},
    weight_arena::{DeviceArena, workspace_arena}}};
use anyhow::{Context, Result, ensure};
use cuteafd_core::memory_layout::{ArenaTag, arena_class};
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, ernie55_flash::{dspark::{MEMBERS, WIDTH}, draft_head::{DraftHead, HeadShard}}};
use cuteafd_loader::{families::ernie55_flash::fit::DRAFT_EXPERT_ROWS, serving_capacity::WeightArenaLayout};
use cuteafd_ffi::programs::{BoundProgram, Programs, Scalar, VOCABULARY_HEAD_WORKSPACE};

pub(super) struct Proposal<'a> {
    device: Device<'a>,
    native: DraftHead<'a>,
    collapse: BoundProgram<'a>,
    vocabulary: TargetHead<'a>,
    pub pre_norm: Buffer,
    pub normed: Buffer,
    pub logits: Buffer,
    pub ids: Buffer,
    tiles: Buffer,
    choices: Buffer,
    peer_choices: Option<Buffer>,
    pub confidence: Option<Buffer>,
    _workspace: DeviceArena<'a, arena_class::ReadWrite>,
}

impl<'a> Proposal<'a> {
    pub fn load(device: Device<'a>, programs: &Programs<'a>, rank: usize, ranks: usize, layout: &WeightArenaLayout,
        diagnostics: &super::attribution::StartupAttribution) -> Result<Self> {
        let shard = HeadShard::new(rank, ranks)?;
        ensure!(*layout == cuteafd_loader::families::ernie55_flash::fit::proposal_arena(rank, ranks)?,
            "ERNIE proposal workspace differs from admission");
        device.run(|| {
            let native = device.library.ernie_draft_head(shard)?;
            let workspace = workspace_arena(device.library, layout.clone(),
                ArenaTag::drafter_workspace("ernie55_flash/dspark-head"))?;
            let view = |name: &str| -> Result<Buffer> {
                Ok(workspace.view(name, layout.view(name).context("ERNIE proposal owner")?.bytes())?.buffer)
            };
            let contract = super::programs::TARGET_CONTRACTS.iter().copied().find(|c| c.name == "ernie55f_mhc_head")
                .context("ERNIE mHC head contract")?;
            let collapse = super::programs::load_contract(contract, programs, DRAFT_EXPERT_ROWS)?;
            let vocabulary = TargetHead::from_draft_workspace(device, ranks, DRAFT_EXPERT_ROWS,
                workspace.view("vocabulary_workspace", VOCABULARY_HEAD_WORKSPACE)?, diagnostics)?;
            Ok(Self { device, native, collapse, vocabulary, pre_norm: view("pre_norm")?, normed: view("normed")?, logits: view("logits")?,
                ids: view("ids")?, tiles: view("tiles")?, choices: view("choices")?,
                peer_choices: (shard.peer_choices() > 0).then(|| view("peer_choices")).transpose()?,
                confidence: (rank == 0).then(|| view("confidence")).transpose()?, _workspace: workspace })
        })
    }

    unsafe fn prepare(&self, residual: Buffer, weights: &RankProjections<'_>, outer: &RankProjections<'_>,
        rows: usize, stream: &Stream<'_>) -> Result<()> {
        ensure!(stream.device.id == self.device.id && residual.device_id == self.device.id
            && (1..=DRAFT_EXPERT_ROWS).contains(&rows) && residual.bytes >= rows * 4 * 4096 * 2,
            "ERNIE draft final mHC residual");
        let operands = [residual, weights.tensor("model.mtp.mhc_contract.hc_head_fn")?,
            weights.tensor("model.mtp.mhc_contract.hc_head_scale")?, weights.tensor("model.mtp.mhc_contract.hc_head_base")?,
            weights.tensor("model.mtp.norm.weight")?, self.pre_norm, self.normed];
        // SAFETY: the final stage has published its residual. The arena contains separate
        // collapsed features for confidence, normalized features for LM, and rank-local raw logits.
        self.device.run(|| unsafe {
            self.collapse.launch(&operands.map(|b| b.ptr), &[Scalar::I32(rows as i32)], stream.raw)?;
            self.vocabulary.project(self.normed, outer.tensor("lm_head.weight")?, self.logits, rows, stream)
        })
    }

    unsafe fn select(&self, members: usize, position: usize, weights: &RankProjections<'_>, outer: &RankProjections<'_>,
        stream: &Stream<'_>) -> Result<()> {
        ensure!(stream.device.id == self.device.id, "ERNIE proposal stream differs from workspace device");
        let lookup = weights.tensor("model.mtp.markov_head.lookup")?;
        // SAFETY: the enclosing transaction retains the two arenas and serializes this wave on its stream.
        unsafe {
            self.native.select(position, self.logits, lookup, weights.tensor("model.mtp.markov_head.markov_w2.weight")?,
                outer.tensor("model.lm_head.multimax_ranges")?, outer.tensor("model.lm_head.multimax_ts")?,
                self.ids, self.tiles, self.choices, members, stream.raw)?;
            if let Some(confidence) = self.confidence {
                self.native.confidence(position, self.pre_norm, lookup,
                    weights.tensor("model.mtp.confidence_head.projection.weight")?,
                    self.ids, confidence, members, stream.raw)?;
            }
        }
        Ok(())
    }
}

/// # Safety
/// The target/draft arenas and stream outlive this wave. Final residuals and
/// signed device anchors have been published on this stream.
pub(super) unsafe fn propose_one(w: &DraftWeights<'_>, target: &RankProjections<'_>,
    residual: Buffer, anchors: Buffer, members: usize, stream: &Stream<'_>) -> Result<()> {
    let p = &w.proposal;
    ensure!((1..=MEMBERS).contains(&members) && p.device.id == stream.device.id
        && p.peer_choices.is_none() && p.confidence.is_some(),
        "ERNIE single-rank proposal requires the whole vocabulary");
    unsafe { p.prepare(residual, &w.projections, target, members * WIDTH, stream)?; }
    p.device.run(|| unsafe {
        p.native.seed(anchors, p.ids, members, stream.raw)?;
        for position in 0..WIDTH {
            p.select(members, position, &w.projections, target, stream)?;
            p.native.advance(position, p.choices, None, p.ids, members, stream.raw)?;
        }
        Ok(())
    })
}

/// # Safety
/// Each shard's inputs are ready on its handoff stream. The caller retains all
/// weights and buffers through wave completion or terminal drain.
pub(super) unsafe fn propose_pair<'a>(w: [&DraftWeights<'a>; 2], target: [&RankProjections<'a>; 2],
    anchors: Buffer, members: usize, handoff: &Handoff<'_>, graphs: [&super::graphs::TargetGraphs<'a>; 2]) -> Result<()> {
    use super::graphs::Section;
    ensure!((1..=MEMBERS).contains(&members), "ERNIE paired proposal member extent");
    let [lead, peer] = w.map(|w| &w.proposal);
    let [s0, s1] = handoff.streams();
    let remote = lead.peer_choices.context("ERNIE proposal lead needs peer choice storage")?;
    ensure!(lead.device.id == s0.device.id && peer.device.id == s1.device.id && peer.confidence.is_none(),
        "ERNIE proposal rank order");
    let shard = HeadShard::new(0, 2)?;
    let id_bytes = shard.ids_for(members);
    let choice_bytes = shard.choices_for(members);
    let lead_ids = Buffer { bytes: id_bytes, ..lead.ids };
    let peer_ids = Buffer { bytes: id_bytes, ..peer.ids };
    let remote_choices = Buffer { bytes: choice_bytes, ..remote };
    let peer_choices = Buffer { bytes: choice_bytes, ..peer.choices };
    let rows = members * WIDTH;
    unsafe {
        graphs[0].draft_run(0, members, Section::DraftPrepare, true, || {
            let residual = super::stage::finish_final(w[0], rows, s0)?;
            lead.prepare(residual, &w[0].projections, target[0], rows, s0)?;
            lead.device.run(|| lead.native.seed(anchors, lead.ids, members, s0.raw))
        })?;
        graphs[1].draft_run(0, members, Section::DraftPrepare, true, || {
            let residual = super::stage::finish_final(w[1], rows, s1)?;
            peer.prepare(residual, &w[1].projections, target[1], rows, s1)
        })?;
    }
    for position in 0..WIDTH {
        handoff.project(lead_ids, peer_ids,
            || unsafe {
                graphs[0].draft_run(position, members, Section::DraftSelect, false, || {
                    lead.select(members, position, &w[0].projections, target[0], s0)
                })
            },
            || unsafe {
                graphs[1].draft_run(position, members, Section::DraftSelect, false, || {
                    peer.select(members, position, &w[1].projections, target[1], s1)
                })
            },
            || {
                handoff.copy_columns(remote_choices, peer_choices, 1, choice_bytes, choice_bytes, choice_bytes)?;
                unsafe { lead.native.advance(position, lead.choices, Some(remote), lead.ids, members, s0.raw) }
            })?;
    }
    Ok(())
}
