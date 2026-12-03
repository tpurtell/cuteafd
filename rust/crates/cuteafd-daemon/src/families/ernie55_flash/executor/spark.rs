//! Eager, one-slot ordinary target. Each remote routed stage retains its
//! request inputs and the return slot until the final FP32 read on the lane.
use super::*;
use crate::shared::{experts::{rtx::{exl3::Exl3Tp2, RtxExpertLayer}, staging::RouteStaging},
    spark_intake::SparkLink, spark_waves};
use cuteafd_transport::{ExpertProtocolV2Request, ExpertProtocolV2RowDescriptor, ExpertV2Dtype,
    ExpertV2SourceKind, expert::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16};

use std::sync::{Arc, Weak, atomic::{AtomicBool, Ordering}, mpsc::Sender};

/// May be called from another thread while the target is draining a landed
/// wave. Mark the pass terminal before asking the worker to release waits.
#[derive(Clone)]
pub(crate) struct SparkCancellation {
    terminal: Arc<AtomicBool>,
    commands: Weak<Sender<spark_waves::Command>>,
}
impl SparkCancellation {
    pub(crate) fn new(commands: Weak<Sender<spark_waves::Command>>) -> Self {
        Self { terminal: Arc::new(AtomicBool::new(false)), commands }
    }

    pub fn cancel(&self) {
        self.terminal.store(true, Ordering::Release);
        if let Some(commands) = self.commands.upgrade() {
            let _ = commands.send(spark_waves::Command::Cancel);
        }
    }

    pub(crate) fn check(&self) -> Result<()> {
        ensure!(!self.terminal.load(Ordering::Acquire), "ERNIE Spark target is terminal");
        if let Err(error) = spark_waves::healthy() {
            self.cancel();
            return Err(error);
        }
        Ok(())
    }
}

/// Declared after ActiveUnit, so error and panic teardown releases waits
/// before that unit drains its stream and drops its route views.
struct InFlight<'r, 'a> {
    link: &'r mut SparkLink<'a>,
    cancellation: &'r SparkCancellation,
    complete: bool,
}
impl Drop for InFlight<'_, '_> {
    fn drop(&mut self) {
        if !self.complete {
            self.cancellation.cancel();
            if let Err(error) = self.link.terminal_quiesce() {
                tracing::error!(%error, "retaining unquiesced ERNIE Spark owners");
            }
        }
    }
}

pub(crate) struct SparkExecutor<'w, 'a> {
    pub(super) rank: RankExecutor<'w, 'a>,
    local: Option<Exl3Tp2<'a>>,
    link: DeviceOwner<'a, SparkLink<'a>>,
    add: cuteafd_ffi::F32Add<'a>,
    sequence: u64,
    cancellation: SparkCancellation,
    released: bool,
    pending: Option<PendingOrdinaryDecode>,
    speculative: Option<super::super::request::SpecVerify>,
}

impl<'w, 'a> SparkExecutor<'w, 'a> {
    pub fn new(rank: RankExecutor<'w, 'a>, local: Option<Exl3Tp2<'a>>,
        mut link: DeviceOwner<'a, SparkLink<'a>>, remote: &[usize]) -> Result<Self> {
        let device = rank.stream.device;
        ensure!(rank.ranks == 1 && rank.rank == 0 && device.id == link.device.id
            && !remote.is_empty(), "ERNIE Spark target ownership");
        for layer in rank.cfg.routed_layers() {
            let resident = local.as_ref().is_some_and(|owner| owner.layers().contains(&layer));
            ensure!(remote.contains(&layer) != resident, "ERNIE layer {layer} needs one routed owner");
        }
        let add = device.run(|| device.library.f32_add())?;
        let cancellation = SparkCancellation::new(link.exchange()?.cancellation()?);
        Ok(Self { rank, local, link, add, sequence: 0, cancellation, released: false, pending: None, speculative: None })
    }

    pub(super) fn propose_draft(&mut self, sequences: &mut [crate::shared::qwen::scheduler::DraftSeq<'_,
        super::super::cache::Placement, super::dspark::Request>], timing: &mut crate::shared::qwen::scheduler::DraftTiming)
        -> Result<Vec<Vec<u32>>> {
        self.healthy()?;
        ensure!(self.pending.is_none() && self.speculative.is_none(), "ERNIE Spark propose during target verify");
        let phase = self.rank.phases.mla.buffer;
        let lane = self.rank.draft.as_mut().context("missing ERNIE Spark target drafter")?;
        let ctx = lane.context.try_borrow()?;
        let mut abort = || self.cancellation.cancel();
        let result = super::dspark::propose(sequences, timing, phase.bytes / 256, |members| unsafe {
            super::super::wave::one(&mut lane.weights, &self.rank.forward, &ctx, phase, &self.rank.stream, members, &mut abort)
        });
        drop(ctx);
        self.finish(result)
    }

    fn healthy(&self) -> Result<()> {
        self.cancellation.check()
    }

    pub(super) fn cancel_verify(&mut self) -> Result<()> {
        self.healthy()?;
        self.pending = None;
        if self.speculative.take().is_some() {
            let lane = self.rank.draft.as_ref().context("ERNIE missing cancelled draft owner")?;
            lane.deferred.try_borrow_mut()?.cancel()?;
            lane.context.try_borrow_mut()?.cancel_staging()?;
        }
        self.rank.stream.drain()
    }

    /// Terminal teardown cannot reconnect an abandoned exchange. Mark the
    /// pass terminal before the worker releases any outstanding device waits.
    pub fn cancel(&mut self) -> Result<()> {
        if self.released { return Ok(()); }
        self.cancellation.cancel();
        self.pending = None;
        self.speculative = None;
        let device = self.link.device;
        device.run(|| self.link.terminal_quiesce())?;
        self.rank.stream.drain()?;
        device.run(|| {
            self.link.terminal_drain_copies()?;
            self.link.terminal_release()
        })?;
        self.released = true;
        Ok(())
    }

    /// Any failed target pass is terminal, including preflight validation or
    /// a failed consumer. The shared scheduler retires its placement on error;
    /// this executor cannot prove the peer exchange remains reusable.
    /// Keep the link and stream quiescence path identical for every failure.
    fn finish<T>(&mut self, result: Result<T>) -> Result<T> {
        match result {
            Ok(value) => Ok(value),
            Err(error) => {
                self.cancel().with_context(|| format!("ERNIE terminal teardown after {error:#}"))?;
                Err(error)
            }
        }
    }

    /// # Safety
    /// The caller owns the input's admitted cache pages and slot until this
    /// pass drains, and retires its placement on error.
    unsafe fn unit(&mut self, input: &UnitInput, kind: ExpertV2SourceKind,
        consume: &mut dyn FnMut(usize, DeviceLogits) -> Result<()>) -> Result<()> {
        unsafe { self.unit_mode(input, kind, None, consume) }
    }

    unsafe fn unit_mode(&mut self, input: &UnitInput, kind: ExpertV2SourceKind, first: Option<usize>,
        consume: &mut dyn FnMut(usize, DeviceLogits) -> Result<()>) -> Result<()> {
        self.healthy()?;
        let device = self.rank.stream.device;
        let _scope = device.enter()?;
        if first.is_none() { self.rank.draft_begin(input.tokens.len(), false)?; }
        let mut active = self.rank.begin(input)?;
        let mut pass = InFlight { link: &mut self.link, cancellation: &self.cancellation, complete: false };
        let work = (|| -> Result<()> {
            while let Some(stage) = active.next() {
                match stage {
                    Stage::Attention(layer) => unsafe { active.attention_mode(layer, first.is_some())? },
                    Stage::Dense(layer) => active.dense(layer)?,
                    Stage::Route(layer) => {
                        if let Some(local) = self.local.as_mut().filter(|lane| lane.layers().contains(&layer)) {
                            active.local_routed(layer, local)?;
                        } else {
                        let route = active.route(layer)?;
                        let scratch = active.owner.section.ordinary_compute("latent_partial")
                            .unwrap_or_else(|| active.b("latent_partial"))?;
                        let rows = active.rows();
                        let stream = active.stream().raw;
                        let sequence = self.sequence.checked_add(1).context("ERNIE Spark request id overflow")?;
                        self.sequence = sequence;
                        let descriptors = input.batch.positions.iter().zip(&input.batch.sequence_ids).enumerate()
                            .map(|(row, (&position, &sequence))| Ok(ExpertProtocolV2RowDescriptor {
                                row_id: row as u64, source_kind: kind, source_request_id: u64::try_from(sequence)? + 1,
                                token_position: u64::try_from(position)?, route_offset: u32::try_from(row * 10)?,
                                route_count: 10,
                            })).collect::<Result<Vec<_>>>()?;
                        let eligible = spark_waves::combined_reply_eligible(descriptors.iter().map(|r|
                            (r.source_request_id, kind == ExpertV2SourceKind::Prefill)));
                        let exchange = pass.link.exchange()?;
                        let layout = RouteStaging::new(rows, 10, 4096)?;
                        // SAFETY: the active unit owns slot 0, and all copies and math
                        // use its stream. The ticket is consumed before the slot is reused.
                        let ticket = unsafe { exchange.send(rows, exchange.compact_payload(rows), layout,
                            [route.ids, route.weights, route.latent], stream, eligible, Box::new(move |routes, bytes| {
                                let mut request = ExpertProtocolV2Request::new_bytes(sequence, 1, layer as u32,
                                    2048, ExpertV2Dtype::Bf16, descriptors, routes, bytes)?;
                                request.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
                                Ok(request)
                            }))? };
                        unsafe {
                            exchange.land_sum_f32(ticket, route.sum, scratch, &self.add, stream)?;
                            active.land(layer)?;
                        }
                        }
                    }
                    Stage::Land(layer) => anyhow::bail!("ERNIE Spark layer {layer} lacks a producer"),
                    Stage::Head => active.head_at(first.unwrap_or(0))?,
                }
                if let Stage::Dense(layer) | Stage::Route(layer) = stage {
                    if active.owner.draft.is_some() && (40..=42).contains(&layer) {
                        unsafe { active.owner.tap_draft(layer, active.residual()?, first.unwrap_or(0), active.rows())?; }
                    }
                }
            }
            if let Some(lane) = active.owner.draft.as_ref().filter(|_| first.is_none()) {
                let spans = super::dspark::full_spans(&input.batch)?;
                unsafe { active.owner.project_draft()?; }
                let mut ctx = lane.context.try_borrow_mut()?;
                let write = ctx.prepare(&spans)?;
                self.cancellation.check()?;
                write.publish()?;
            }
            if first.is_some() {
                active.complete_async()?;
            } else {
                let members = active.complete_members()?;
                self.cancellation.check()?;
                for (member, logits) in members {
                    self.cancellation.check()?;
                    consume(member, logits)?;
                }
            }
            Ok(())
        })();
        pass.complete = work.is_ok();
        work
    }

    /// # Safety
    /// Every placement is exclusively owned and its visible KV is initialized.
    pub unsafe fn prefill(&mut self, placements: &mut [&mut super::super::cache::Placement],
        sources: &[&[u32]], logit_rows: &[usize], units: &[Unit], pool: &RefPagePool,
        mut consume: impl FnMut(usize, DeviceLogits) -> Result<()>) -> Result<()> {
        let result = (|| {
            self.healthy()?;
            ensure!(self.pending.is_none() && self.speculative.is_none(), "ERNIE prefill during pending verify");
            let mut submission = PrefillSubmission::new(placements, sources, logit_rows, units,
                1, self.rank.batch_limits(), pool)?;
            for unit in units {
                let input = submission.unit_input(unit)?;
                unsafe { self.unit(&input, ExpertV2SourceKind::Prefill, &mut consume)?; }
                submission.complete_unit(unit)?;
            }
            submission.publish(placements, || { self.rank.stream.drain()?; self.healthy() })
        })();
        self.finish(result)
    }

    pub fn cancellation(&self) -> SparkCancellation { self.cancellation.clone() }

    pub fn prefix(&self) -> Result<TargetPrefix<'a>> {
        self.healthy()?;
        match &self.rank.draft {
            None => TargetPrefix::for_spark(self.rank.cache(), self.cancellation.clone()),
            Some(lane) => TargetPrefix::with_draft(vec![self.rank.cache()], lane.view, vec![lane.context.clone()], Some(self.cancellation.clone())),
        }
    }

    /// # Safety
    /// Each placement has exclusive COW pages for the appended row.
    pub unsafe fn verify(&mut self, sequences: &mut [(&mut super::super::cache::Placement, &[u32])],
        pool: &RefPagePool, mut consume: impl FnMut(usize, DeviceLogits) -> Result<()>) -> Result<()> {
        let result = (|| {
            self.healthy()?;
            ensure!(self.pending.is_none() && self.speculative.is_none(), "ERNIE verify already pending");
            let pass = DecodeAppend::new_verify(sequences, self.rank.batch_limits(), pool)?;
            unsafe { self.unit(&pass.input, ExpertV2SourceKind::Decode, &mut consume)?; }
            self.pending = Some(pass.finish_verify(|| { self.rank.stream.drain()?; self.healthy() })?);
            Ok(())
        })();
        self.finish(result)
    }

    pub fn accept<D, H>(&mut self, verified: &mut [crate::shared::qwen::scheduler::Verified<'_,
        super::super::cache::Placement, D, H>]) -> Result<()> {
        let result = (|| {
            self.rank.stream.drain()?;
            self.healthy()?;
            self.pending.take().context("ERNIE Spark accept without verify")?.accept(verified)
        })();
        self.finish(result)
    }

    pub(super) unsafe fn verify_draft(&mut self, seq: &mut [(&mut super::super::cache::Placement, &[u32])],
        pool: &RefPagePool) -> Result<DeviceLogits> {
        let result = (|| {
            self.healthy()?;
            ensure!(self.pending.is_none() && self.speculative.is_none(), "ERNIE Spark verify already pending");
            let pass = super::super::request::SpecVerify::new(seq, self.rank.batch_limits(), pool)?;
            self.rank.draft_begin(pass.rows(), true)?;
            for wave in pass.waves()? {
                self.rank.draft.as_ref().context("ERNIE missing Spark coordinator draft")?.deferred.try_borrow_mut()?
                    .start_wave(wave.first,wave.input.tokens.len())?;
                unsafe { self.unit_mode(&wave.input, ExpertV2SourceKind::Decode, Some(wave.first), &mut |_,_| Ok(()))?; }
            }
            unsafe { self.rank.project_draft()?; }
            self.healthy()?;
            let logits = super::transformed_view(self.rank.head_unit.buffer("transformed")?, pass.rows(), self.rank.cfg.vocab, &self.rank.stream)?;
            self.speculative = Some(pass);
            Ok(logits)
        })();
        self.finish(result)
    }

    pub(super) fn accept_draft<H>(&mut self, verified: &mut [crate::shared::qwen::scheduler::Verified<'_,
        super::super::cache::Placement, super::dspark::Request,H>]) -> Result<()> {
        let result = (|| {
            let pass = self.speculative.take().context("ERNIE Spark missing deferred receipt")?;
            let lane = self.rank.draft.as_ref().context("ERNIE missing Spark coordinator draft")?;
            pass.accept(verified, |accepted, windows| {
                let mut ctx = lane.context.try_borrow_mut()?;
                let write = ctx.prepare(windows)?;
                let mut buffer = lane.deferred.try_borrow_mut()?;
                unsafe { super::super::deferred::accept(&mut [(&mut buffer,&self.rank.forward,&self.rank.cache)], accepted, || self.healthy())?; }
                write.publish()?;
                self.healthy()
            })?;
            for v in verified { if let Some((_,next)) = v.kept { v.seq.advanced(v.placement.state_len,Some(next)); } }
            Ok(())
        })();
        self.finish(result)
    }

    /// Stream teacher-forced host results only after both the expert
    /// exchange and the ordered head download have completed successfully.
    ///
    /// # Safety
    /// The same admitted placement requirements as score apply.
    pub unsafe fn score_host(&mut self, sequences: &mut [(&mut super::super::cache::Placement, &[u32])],
        pool: &RefPagePool, mut consume: impl FnMut(usize, &[f32]) -> Result<()>) -> Result<()> {
        let cancellation = self.cancellation.clone();
        let library = self.rank.stream.device.library;
        unsafe { self.score(sequences, pool, |member, logits| {
            cancellation.check()?;
            let rows = logits.to_host(library)?;
            cancellation.check()?;
            consume(member, &rows)
        }) }
    }

    /// # Safety
    /// Every scoring sequence has exclusive admitted, initialized cache pages.
    pub unsafe fn score(&mut self, sequences: &mut [(&mut super::super::cache::Placement, &[u32])],
        pool: &RefPagePool, mut consume: impl FnMut(usize, DeviceLogits) -> Result<()>) -> Result<()> {
        let result = (|| {
            self.healthy()?;
            ensure!(self.pending.is_none() && self.speculative.is_none(), "ERNIE score during pending verify");
            let pass = DecodeAppend::new_score(sequences, self.rank.batch_limits(), pool)?;
            unsafe { self.unit(&pass.input, ExpertV2SourceKind::Decode, &mut consume)?; }
            pass.publish_score(sequences, || { self.rank.stream.drain()?; self.healthy() })
        })();
        self.finish(result)
    }
}

impl Drop for SparkExecutor<'_, '_> {
    fn drop(&mut self) {
        if !self.released {
            if let Err(error) = self.cancel() {
                tracing::error!(%error, "ERNIE Spark teardown retained unquiesced owners");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancellation_precedes_wait_release_and_survives_owner_exit() {
        let (commands, inbox) = std::sync::mpsc::channel();
        let commands = Arc::new(commands);
        let cancellation = SparkCancellation::new(Arc::downgrade(&commands));
        let observer = cancellation.clone();
        cancellation.cancel();
        assert!(matches!(inbox.recv(), Ok(spark_waves::Command::Cancel)));
        assert!(observer.check().is_err());
        drop(commands);
        assert!(inbox.recv().is_err());
        assert!(observer.check().is_err());
    }
}
