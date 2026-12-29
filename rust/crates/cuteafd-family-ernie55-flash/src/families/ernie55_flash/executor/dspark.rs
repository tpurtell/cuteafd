//! Private rank ownership and shared-scheduler proposal adapter.
use super::{PairExecutor, RankExecutor};
use super::super::{cache::Placement, draft::DraftWeights, draft_context::DraftContext,
    wave::{self, Member, Prediction}};
use crate::shared::qwen::scheduler::{DraftSeq, DraftState, DraftTiming};
use anyhow::{Context, Result, ensure};
use cuteafd_ffi::{ernie55_flash::dspark::{MEMBERS, WIDTH}, programs::Programs};
use cuteafd_loader_ernie55_flash::families::ernie55_flash::fit::DraftRank;
use cuteafd_loader_placement::plan::checkpoint::CoreView;
use cuteafd_loader_plan::plan::PlanInput;
use std::{cell::RefCell, path::Path, rc::Rc, time::Instant};

pub(super) struct DraftLane<'a> {
    pub weights: DraftWeights<'a>,
    pub context: Rc<RefCell<DraftContext<'a>>>,
    pub view: CoreView,
}
impl<'a> DraftLane<'a> {
    pub fn load(target: &RankExecutor<'_, 'a>, programs: &'a Programs<'a>, input: &PlanInput,
        package: &Path, admitted: &DraftRank, modules: super::super::experts::PreloadedExpertModules<'a>,
        diagnostics: &super::super::attribution::StartupAttribution) -> Result<Self> {
        ensure!((admitted.ranks == target.ranks && !admitted.whole_outer) ||
            (target.ranks == 2 && target.rank == 0 && admitted.ranks == 1 && admitted.whole_outer),
            "ERNIE draft ownership differs from target placement");
        ensure!(admitted.state_slots == target.cache.state_slots(), "ERNIE target/draft state slots differ");
        let stream = target.stream.clone();
        let context = DraftContext::new(stream.clone(), target.rank, &admitted.context, &admitted.rings, admitted.ring_layout,
            admitted.write_descriptor_pinned, admitted.state_slots)?;
        let weights = DraftWeights::load(stream.device, programs, input, package, target.rank, admitted.ranks, admitted, modules, diagnostics)?;
        Ok(Self { weights, context: Rc::new(RefCell::new(context)), view: input.checkpoint().core_view() })
    }
}

#[derive(Default)]
pub struct Request {
    pub end: usize,
    pub anchor: Option<u32>,
    scores: Vec<f32>,
}
impl DraftState for Request {
    fn pending_rows(&self) -> usize { usize::from(self.anchor.is_some()) }
    fn close(&mut self, token: u32) { self.anchor = Some(token); }
    fn restored(&mut self, frontier: usize) { self.end = frontier; self.anchor = None; self.scores.clear(); }
}
impl Request {
    pub fn scores(&self) -> Option<&[f32]> { (!self.scores.is_empty()).then_some(&self.scores) }
    pub fn advanced(&mut self, end: usize, next: Option<u32>) {
        self.end = end;
        self.anchor = next;
        self.scores.clear();
    }
}

/// Whether a full block is left behind `placement` in the phase table.
pub(super) fn has_block(placement: &Placement, phase_rows: usize) -> bool {
    placement.len.checked_add(WIDTH).is_some_and(|end| end <= phase_rows)
}

/// The trained head scores each returned ID with a probability. The shared
/// policy determines depth for every member. A full block needs seven phase
/// positions; the final context tail continues through ordinary target rows.
pub(super) fn propose(sequences: &mut [DraftSeq<'_, Placement, Request>], timing: &mut DraftTiming,
    phase_rows: usize, state_slots: usize, mut run: impl FnMut(&[Member]) -> Result<Vec<Prediction>>) -> Result<Vec<Vec<u32>>> {
    ensure!((1..=64).contains(&state_slots), "ERNIE scheduler draft slots");
    let start = Instant::now();
    let mut eligible = Vec::new();
    let mut seen = 0u64;
    for (index, seq) in sequences.iter().enumerate() {
        ensure!(seq.placement.slot < state_slots && seq.depth <= WIDTH, "ERNIE scheduler draft extent");
        let bit = 1u64 << seq.placement.slot;
        ensure!(seen & bit == 0, "ERNIE repeated scheduler draft slot");
        seen |= bit;
        if seq.depth == 0 || !has_block(seq.placement, phase_rows) { continue; }
        ensure!(!seq.placement.pending && seq.placement.state_len == seq.placement.len && seq.seq.end == seq.placement.len,
            "ERNIE target and draft frontiers differ");
        eligible.push((index, Member { slot: seq.placement.slot, end: seq.seq.end as u64,
            anchor: seq.seq.anchor.context("ERNIE scheduler draft lacks an anchor")? }));
    }
    let mut proposals = vec![Vec::new(); sequences.len()];
    let mut scores = vec![Vec::new(); sequences.len()];
    let mut calls = 0;
    for group in eligible.chunks(MEMBERS) {
        let members = group.iter().map(|(_, m)| *m).collect::<Vec<_>>();
        let predictions = run(&members)?;
        ensure!(predictions.len() == group.len(), "ERNIE draft result inventory");
        for ((index, _), p) in group.iter().zip(predictions) {
            // An invalid tail is never verified: the member keeps its valid prefix (#492).
            let depth = sequences[*index].depth.min(p.valid);
            proposals[*index].extend_from_slice(&p.ids[..depth]);
            scores[*index].extend_from_slice(&p.probabilities[..depth]);
        }
        calls += 1;
    }
    for (s, score) in sequences.iter_mut().zip(scores) { s.seq.scores = score; }
    timing.steps += calls;
    timing.seconds += start.elapsed().as_secs_f64();
    Ok(proposals)
}

impl<'w, 'a> PairExecutor<'w, 'a> {
    pub(super) fn propose_draft(&mut self, sequences: &mut [DraftSeq<'_, Placement, Request>], timing: &mut DraftTiming) -> Result<Vec<Vec<u32>>> {
        self.require_live()?;
        ensure!(self.pending.is_none() && self.speculative.is_none(), "ERNIE propose during target verify");
        // The wave reuses the VHA plane and its own meets outside the ledger.
        if self.ranks[1].draft.is_some() { self.enter_external()?; }
        let [left, right] = &mut self.ranks;
        let phases = [left.phases.mla.buffer, right.phases.mla.buffer];
        let [a,b] = [&mut left.draft, &mut right.draft].map(|lane| lane.as_mut());
        let a = a.context("missing ERNIE lead drafter")?;
        if b.is_none() {
            ensure!(a.weights.whole_outer, "ERNIE whole lead draft must own full outer weights");
            let ca = a.context.try_borrow()?;
            let mut abort = || { let _ = self.exchange.publish_abort(); };
            let result = propose(sequences, timing, phases[0].bytes / 256, ca.state_slots(), |members| unsafe {
                wave::one(&mut a.weights, &left.forward, &ca, phases[0], &left.stream, members, &left.graphs, &mut abort)
            });
            drop(ca);
            if result.is_err() { self.terminate(); }
            return result;
        }
        let b = b.unwrap();
        let ca = a.context.try_borrow()?;
        let cb = b.context.try_borrow()?;
        let exchange = &self.exchange;
        let mut abort = || { let _ = exchange.publish_abort(); };
        let result = propose(sequences, timing, phases[0].bytes / 256, ca.state_slots(), |members| unsafe {
            wave::pair([&mut a.weights,&mut b.weights], [&left.forward,&right.forward], [&ca,&cb], phases,
                members, exchange, &self.meet, &self.head, [&left.graphs, &right.graphs], &mut abort)
        });
        drop((ca,cb));
        if result.is_err() { self.terminate(); }
        result
    }
}


impl<'w, 'a> RankExecutor<'w, 'a> {
    /// Open the tap slot of one unit: its ordinary slot during prefill, slot 0 for decode and verify.
    pub(super) fn draft_begin(&self, slot: usize, rows: usize, verify: bool) -> Result<()> {
        if let Some(lane) = &self.draft {
            lane.context.try_borrow_mut()?.begin(slot, rows)?;
        }
        if verify {
            self.deferred.as_ref().context("ERNIE missing target deferred owner")?.try_borrow_mut()?.begin(rows)?;
        }
        Ok(())
    }

    /// Save the unit's positions into its tap slot. The section's position
    /// plane is hook-local: call inside the unit's own layer-40 hooks, before
    /// another unit's attention can upload its metadata.
    pub(super) unsafe fn tap_positions(&self, slot: usize, first: usize, rows: usize) -> Result<()> {
        if let Some(lane) = &self.draft {
            unsafe { lane.context.try_borrow_mut()?.capture_positions(slot, self.section.buffer("positions")?, first, rows)?; }
        }
        Ok(())
    }

    /// Capture the target output after its FFN and mHC residual publication.
    pub(super) unsafe fn tap_residual(&self, slot: usize, layer: usize, residual: cuteafd_ffi::CuteafdDeviceBuffer,
        first: usize, rows: usize) -> Result<()> {
        if let Some(lane) = self.draft.as_ref().filter(|_| (40..=42).contains(&layer)) {
            unsafe { lane.context.try_borrow_mut()?.capture(slot, layer, residual, first, rows)?; }
        }
        Ok(())
    }

    /// Positions and residual of a serialized single unit (decode and verify):
    /// no other unit can rewrite the section between its attention and FFN.
    pub(super) unsafe fn tap_draft(&self, layer: usize, residual: cuteafd_ffi::CuteafdDeviceBuffer,
        first: usize, rows: usize) -> Result<()> {
        if layer == 40 { unsafe { self.tap_positions(0, first, rows)?; } }
        unsafe { self.tap_residual(0, layer, residual, first, rows) }
    }

    pub(super) unsafe fn project_draft(&self, slot: usize) -> Result<()> {
        if let Some(lane) = &self.draft {
            unsafe { lane.context.try_borrow_mut()?.project(slot, &lane.weights, self.phases.mla.buffer)?; }
        }
        Ok(())
    }

}

pub(super) fn full_spans(batch: &super::super::cache::HcaBatch) -> Result<Vec<super::super::draft_context::Append>> {
    let mut first = 0;
    let mut spans = Vec::new();
    while first < batch.compressor.len() {
        let m = batch.compressor[first];
        let last = usize::try_from(m[3])?;
        ensure!(m[2] == first as i32 && last > first && last <= batch.compressor.len(), "ERNIE tap append span");
        spans.push(super::super::draft_context::Append { slot: usize::try_from(m[1])?, start: u64::try_from(m[0])?,
            first, rows: last-first });
        first = last;
    }
    Ok(spans)
}

impl<'w,'a> PairExecutor<'w,'a> {
    /// Project and publish one unit's taps on both ranks. The ring writes
    /// are queued in unit order on each rank's own stream, where every ring
    /// reader and the next unit follow them; a prefill submission settles once.
    pub(super) fn commit_full_draft(&self, slot: usize, batch: &super::super::cache::HcaBatch) -> Result<()> {
        let [a,b] = &self.ranks;
        let Some(left) = &a.draft else { return Ok(()); };
        let spans = full_spans(batch)?;
        for rank in [a,b] { unsafe { rank.project_draft(slot)?; } }
        let mut ca = left.context.try_borrow_mut()?;
        let wa = ca.prepare(slot, &spans)?;
        if let Some(right) = &b.draft {
            let mut cb = right.context.try_borrow_mut()?;
            let wb = cb.prepare(slot, &spans)?;
            self.require_live()?;
            wa.publish()?;
            wb.publish()?;
        } else {
            self.require_live()?;
            wa.publish()?;
        }
        self.require_live()
    }

    pub(super) unsafe fn verify_draft(&mut self, sequences: &mut [(&mut Placement, &[u32])],
        pool: &cuteafd_engine::prefix::RefPagePool) -> Result<crate::shared::token_io::DeviceLogits> {
        use super::super::request::SpecVerify;
        self.require_live()?;
        ensure!(self.pending.is_none() && self.speculative.is_none(), "ERNIE verify already pending");
        let pass = SpecVerify::new(sequences, self.ranks[0].batch_limits(), pool)?;
        let mut guard = super::PairSubmission { owner: self, complete: false };
        // Ends before `guard`, whose failure path drains the prefix copies (#1231).
        let _step = crate::shared::prefix::copy_stream::engine_step();
        let pair = &mut *guard.owner;
        for rank in &pair.ranks { rank.draft_begin(0, pass.rows(), true)?; }
        let waves = pass.waves()?;
        if pair.remote.is_none() && pair.ranks[0].graphs.active() && waves.len() == 1 && waves[0].first == 0 {
            let wave = &waves[0];
            let rows = wave.input.tokens.len();
            for rank in &pair.ranks {
                rank.deferred.as_ref().context("ERNIE missing deferred rank")?.try_borrow_mut()?.start_wave(wave.first, rows)?;
            }
            unsafe {
                pair.execute_resident_graphed(0, &wave.input, true)?
                    .context("ERNIE missing verify wave head")?;
            }
        } else {
            for wave in waves {
                let rows = wave.input.tokens.len();
                for rank in &pair.ranks {
                    rank.deferred.as_ref().context("ERNIE missing deferred rank")?.try_borrow_mut()?.start_wave(wave.first, rows)?;
                }
                pair.begin_resident(0, &wave.input)?;
                for layer in 0..pair.ranks[0].cfg.layers {
                    unsafe {
                        pair.attention_resident_mode(0, &wave.input, layer, true, false,
                            cuteafd_transport::ExpertV2SourceKind::Decode)?;
                        pair.ffn_unit(0, &wave.input, layer, cuteafd_transport::ExpertV2SourceKind::Decode)?;
                        for rank in &pair.ranks { rank.tap_draft(layer, rank.slot(0)?.buffer("residual")?, wave.first, rows)?; }
                    }
                }
                pair.finish_resident_at(0, &wave.input, wave.first)?.context("ERNIE missing verify wave head")?;
            }
        }
        for rank in &pair.ranks { unsafe { rank.project_draft(0)?; } }
        let lead = &pair.ranks[0];
        let logits = super::transformed_view(lead.head_unit.buffer("transformed")?, pass.rows(), lead.cfg.vocab, &lead.stream)?;
        pair.require_live()?;
        pair.speculative = Some(pass);
        guard.complete = true;
        Ok(logits)
    }

    pub(super) fn accept_draft<H>(&mut self, verified: &mut [crate::shared::qwen::scheduler::Verified<'_, Placement, Request,H>]) -> Result<()> {
        let pass = self.speculative.take().context("ERNIE accept without a deferred receipt")?;
        let mut guard = super::PairSubmission { owner: self, complete: false };
        let pair = &mut *guard.owner;
        let [r0,r1] = &pair.ranks;
        let a = r0.draft.as_ref().context("ERNIE missing lead draft")?;
        let b = r1.draft.as_ref();
        pass.accept(verified, |accepted, windows| {
            let mut ca = a.context.try_borrow_mut()?;
            let wa = ca.prepare(0, windows)?;
            let mut cb = b.map(|lane| lane.context.try_borrow_mut()).transpose()?;
            let wb = cb.as_mut().map(|ctx| ctx.prepare(0, windows)).transpose()?;
            let mut da = r0.deferred.as_ref().context("ERNIE missing lead rollback")?.try_borrow_mut()?;
            let mut db = r1.deferred.as_ref().context("ERNIE missing peer rollback")?.try_borrow_mut()?;
            unsafe { super::super::deferred::accept(&mut [(&mut da,&r0.forward,&r0.cache),(&mut db,&r1.forward,&r1.cache)], accepted, || pair.require_live())?; }
            wa.publish()?;
            if let Some(wb) = wb { wb.publish()?; }
            pair.require_live()
        })?;
        for v in verified {
            if let Some((_,next)) = v.kept { v.seq.advanced(v.placement.state_len, Some(next)); }
        }
        guard.complete = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ernie_scheduler_proposals_use_shared_depth_and_preserve_absolute_slot_order() -> Result<()> {
        let placements = (0..64).map(|i| Placement { slot: 63-i, len: if i==0 {1023} else {127}, state_len: if i==0 {1023} else {127},
            pending:false, units:Vec::new() }).collect::<Vec<_>>();
        let mut requests = placements.iter().map(|p| Request { end:p.len, anchor: Some(p.slot as u32), scores:Vec::new() }).collect::<Vec<_>>();
        let mut inputs = requests.iter_mut().zip(&placements).enumerate().map(|(i,(seq,placement))| DraftSeq {
            placement, seq, depth:i%7+1 }).collect::<Vec<_>>();
        let mut timing = DraftTiming::default();
        let ids = propose(&mut inputs, &mut timing, 1024, 64, |members| {
            assert!(members.len() <= MEMBERS);
            Ok(members.iter().map(|m| Prediction { ids:[m.anchor;WIDTH], probabilities:[0.5;WIDTH], valid: WIDTH }).collect())
        })?;
        assert!(ids[0].is_empty() && inputs[0].seq.scores().is_none());
        // The scheduler gives exactly the member without a block no turn.
        assert!(placements.iter().enumerate().all(|(i, placement)| has_block(placement, 1024) == (i > 0)));
        for (i,result) in ids.iter().enumerate().skip(1) {
            assert_eq!(result, &vec![placements[i].slot as u32; inputs[i].depth]);
            assert_eq!(inputs[i].seq.scores().unwrap().len(), inputs[i].depth);
        }
        assert_eq!(timing.steps, 4);
        Ok(())
    }

    #[test]
    fn ernie_scheduler_c16_proposals_complete_in_single_draft_wave() -> Result<()> {
        let placements = (0..16).map(|i| Placement {
            slot: 15 - i, len: 128, state_len: 128, pending: false, units: Vec::new(),
        }).collect::<Vec<_>>();
        let mut requests = placements.iter().map(|p| Request {
            end: p.len, anchor: Some(100 + p.slot as u32), scores: Vec::new(),
        }).collect::<Vec<_>>();
        let mut inputs = requests.iter_mut().zip(&placements).enumerate().map(|(i, (seq, placement))| DraftSeq {
            placement, seq, depth: i % WIDTH + 1,
        }).collect::<Vec<_>>();
        let mut timing = DraftTiming::default();
        let ids = propose(&mut inputs, &mut timing, 1024, 64, |members| {
            assert_eq!(members.len(), 16);
            Ok(members.iter().map(|m| Prediction { ids: [m.anchor; WIDTH], probabilities: [0.75; WIDTH], valid: WIDTH }).collect())
        })?;
        assert_eq!(timing.steps, 1);
        for (i, result) in ids.iter().enumerate() {
            assert_eq!(result, &vec![100 + placements[i].slot as u32; inputs[i].depth]);
        }
        Ok(())
    }

    /// #492: a NaN-poisoned member (non-finite probabilities from NaN taps, or a
    /// corrupt id) proposes only its valid prefix; its wave neighbours keep
    /// their full proposals and nothing fails.
    #[test]
    fn ernie_invalid_member_proposal_keeps_valid_prefix_without_failing_the_wave() -> Result<()> {
        let placements = (0..4).map(|slot| Placement { slot, len: 128, state_len: 128, pending: false, units: Vec::new() })
            .collect::<Vec<_>>();
        let mut requests = placements.iter().map(|p| Request { end: p.len, anchor: Some(10 + p.slot as u32), scores: Vec::new() })
            .collect::<Vec<_>>();
        let mut inputs = requests.iter_mut().zip(&placements).map(|(seq, placement)| DraftSeq { placement, seq, depth: WIDTH })
            .collect::<Vec<_>>();
        let mut timing = DraftTiming::default();
        let ids = propose(&mut inputs, &mut timing, 1024, 64, |members| Ok(members.iter().map(|m| {
            let mut row = Prediction { ids: [m.anchor; WIDTH], probabilities: [0.5; WIDTH], valid: WIDTH };
            match m.slot {
                1 => row.probabilities = [f32::NAN; WIDTH],
                2 => row.probabilities[3] = f32::NAN,
                3 => row.ids[1] = u32::MAX,
                _ => {}
            }
            wave::tests::validated_for_test(row, m.slot)
        }).collect()))?;
        assert_eq!(ids[0], vec![10; WIDTH]);
        assert!(ids[1].is_empty() && inputs[1].seq.scores().is_none(), "an all-NaN member verifies its anchor only");
        assert_eq!(ids[2], vec![12; 3]);
        assert_eq!(inputs[2].seq.scores().unwrap(), &[0.5; 3]);
        assert_eq!(ids[3], vec![13; 1]);
        Ok(())
    }

    #[test]
    fn ernie_hot_path_omits_intra_step_stream_drains() {
        let exec = include_str!("../executor.rs");
        let finish_resident_at = exec.split("fn finish_resident_at(").nth(1).unwrap()
            .split("mod dspark;").next().unwrap();
        assert!(!finish_resident_at.contains(".drain("),
            "finish_resident_at must not synchronously drain streams between verify and select");

        let deferred = include_str!("../deferred.rs");
        let deferred_accept = deferred.split("pub(super) unsafe fn accept<").nth(1).unwrap()
            .split("impl Drop for DeferredHca").next().unwrap();
        assert!(!deferred_accept.contains(".drain("),
            "deferred::accept must not drain rank streams on the happy path");

        let draft_ctx = include_str!("../draft_context.rs");
        let commit_publish = draft_ctx.split("impl Commit<").nth(1).unwrap()
            .split("impl Drop for DraftContext").next().unwrap();
        assert!(!commit_publish.contains(".drain("),
            "DraftContext::Commit::publish must not drain the rank stream");

        let wave = include_str!("../wave.rs");
        let collect = wave.split("unsafe fn collect(").nth(1).unwrap()
            .split("impl Drop for WaveIo").next().unwrap();
        assert!(!collect.contains(".drain(") && collect.contains("self.wait.wait(stream.raw)"),
            "WaveIo::collect must use BlockingWait");
        let pair = wave.split("pub(super) unsafe fn pair<").nth(1).unwrap()
            .split("#[cfg(test)]").next().unwrap();
        assert!(!pair.contains(".drain("),
            "wave::pair must not drain streams[1]");

        let spark = include_str!("spark.rs");
        let verify_draft = spark.split("pub(super) unsafe fn verify_draft(").nth(1).unwrap()
            .split("pub(super) fn accept_draft").next().unwrap();
        assert!(!verify_draft.contains(".drain("),
            "SparkExecutor::verify_draft must not drain stream before selector");
    }
}
