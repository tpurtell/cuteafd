//! Eager ordinary target with remote routed layers on the shared Spark wave
//! exchange. Prefill runs the shared unit executor: each unit in flight owns
//! an ordinary slot, its route views and its tap slot, and its wave's return
//! slot until the final FP32 read on the lane. Decode and verify run one
//! serialized unit on slot 0.
use super::*;
use crate::shared::{experts::{rtx::{exl3::Exl3Tp2, RtxExpertLayer}, staging::RouteStaging},
    spark_intake::SparkLink, spark_waves::{self, WaveTicket}};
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

/// The exchange a submission's waves are outstanding on.
trait Quiesce {
    fn terminal_quiesce(&mut self) -> Result<()>;
}
impl Quiesce for SparkLink<'_> {
    fn terminal_quiesce(&mut self) -> Result<()> { SparkLink::terminal_quiesce(self) }
}

/// The one terminal guard of a submission. It is dropped before every unit of
/// the submission (declared after the serialized ActiveUnit, and before the
/// slots of a prefill), so error and panic teardown cancels the pass and
/// releases the exchange's device waits before any unit drains its stream and
/// drops its slot's route views.
struct InFlight<'r, L: Quiesce> {
    link: &'r mut L,
    cancellation: &'r SparkCancellation,
    complete: bool,
}
impl<L: Quiesce> Drop for InFlight<'_, L> {
    fn drop(&mut self) {
        if !self.complete {
            self.cancellation.cancel();
            if let Err(error) = self.link.terminal_quiesce() {
                tracing::error!(%error, "retaining unquiesced ERNIE Spark owners");
            }
        }
    }
}

/// Route one unit's rows and queue its expert wave into the exchange's next
/// return slot. The engine thread does not wait.
///
/// # Safety
/// `route` views belong to the unit's ordinary slot, were produced on
/// `stream`, and stay retained until the wave has landed and been summed.
unsafe fn send_wave(link: &mut SparkLink<'_>, sequence: &mut u64, kind: ExpertV2SourceKind, layer: usize,
    batch: &super::super::cache::HcaBatch, rows: usize, route: &forward::RouteViews,
    stream: *mut std::ffi::c_void) -> Result<WaveTicket> {
    let request = sequence.checked_add(1).context("ERNIE Spark request id overflow")?;
    *sequence = request;
    let descriptors = batch.positions.iter().zip(&batch.sequence_ids).enumerate()
        .map(|(row, (&position, &sequence))| Ok(ExpertProtocolV2RowDescriptor {
            row_id: row as u64, source_kind: kind, source_request_id: u64::try_from(sequence)? + 1,
            token_position: u64::try_from(position)?, route_offset: u32::try_from(row * 10)?,
            route_count: 10,
        })).collect::<Result<Vec<_>>>()?;
    let eligible = spark_waves::combined_reply_eligible(descriptors.iter().map(|r|
        (r.source_request_id, kind == ExpertV2SourceKind::Prefill)));
    let exchange = link.exchange()?;
    let layout = RouteStaging::new(rows, 10, 4096)?;
    // SAFETY: the caller's contract; all copies and math use the unit's stream.
    unsafe { exchange.send(rows, exchange.compact_payload(rows), layout,
        [route.ids, route.weights, route.latent], stream, eligible, Box::new(move |routes, bytes| {
            let mut request = ExpertProtocolV2Request::new_bytes(request, 1, layer as u32,
                2048, ExpertV2Dtype::Bf16, descriptors, routes, bytes)?;
            request.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
            Ok(request)
        })) }
}

pub(crate) struct SparkExecutor<'w, 'a> {
    pub(super) rank: RankExecutor<'w, 'a>,
    local: Option<Exl3Tp2<'a>>,
    link: DeviceOwner<'a, SparkLink<'a>>,
    add: cuteafd_ffi::F32Add<'a>,
    sequence: u64,
    /// The shared executor's route inventory: remote routed layers are waves.
    routes: Vec<FfnRoute>,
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
        let routes = prefill_routes(rank.cfg, &rank.cfg.routed_layers().into_iter().map(|layer|
            if remote.contains(&layer) { FfnRoute::Spark } else { FfnRoute::Local }).collect::<Vec<_>>())?;
        // Every ordinary slot's wave needs its own return slot on the exchange.
        let exchange = link.exchange()?;
        ensure!(rank.ordinary.len() <= exchange.waves(),
            "ERNIE ordinary slots {} exceed the Spark exchange's {} return slots", rank.ordinary.len(), exchange.waves());
        let cancellation = SparkCancellation::new(exchange.cancellation()?);
        Ok(Self { rank, local, link, add, sequence: 0, routes, cancellation, released: false, pending: None, speculative: None })
    }

    pub(super) fn selected_admission(&self) -> Option<(cuteafd_loader::placement::SparkIntakeMode, bool)> {
        self.link.selected_admission()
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
        let result = super::dspark::propose(sequences, timing, phase.bytes / 256, ctx.state_slots(), |members| unsafe {
            super::super::wave::one(&mut lane.weights, &self.rank.forward, &ctx, phase, &self.rank.stream, members, &self.rank.graphs, &mut abort)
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
            self.rank.deferred.as_ref().context("ERNIE missing Spark deferred owner")?.try_borrow_mut()?.cancel()?;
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
        if first.is_none() { self.rank.draft_begin(0, input.tokens.len(), false)?; }
        let graphed = self.rank.graphs.active()
            && first.unwrap_or(0) == 0
            && contiguous_head_rows(&input.heads, input.tokens.len());
        if graphed {
            return unsafe { self.unit_graphed(input, kind, first.is_some(), consume) };
        }
        let mut active = self.rank.begin(input)?;
        let mut pass = InFlight { link: &mut *self.link, cancellation: &self.cancellation, complete: false };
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
                        let scratch = active.sum_scratch()?;
                        let rows = active.rows();
                        let stream = active.stream().raw;
                        // SAFETY: the active unit owns slot 0, and all copies and math
                        // use its stream. The ticket is consumed before the slot is reused.
                        let ticket = unsafe { send_wave(&mut *pass.link, &mut self.sequence, kind, layer,
                            &input.batch, rows, &route, stream)? };
                        unsafe {
                            pass.link.exchange()?.land_sum_f32(ticket, route.sum, scratch, &self.add, stream)?;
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
                unsafe { active.owner.project_draft(0)?; }
                let mut ctx = lane.context.try_borrow_mut()?;
                let write = ctx.prepare(0, &spans)?;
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

    /// The graph keys `unit_graphed` runs for one bucket, in order: the
    /// section per layer from [`unit_ffns`], each dSpark-tap landing, and the
    /// tail. Shared with the graph census tests.
    pub(crate) fn unit_graph_keys(
        cfg: &Ernie55FlashConfig,
        local: impl Fn(usize) -> bool,
        has_draft: bool,
        deferred: bool,
        bucket_rows: usize,
    ) -> Vec<super::super::graphs::Key> {
        use super::super::graphs::{Key, Section};
        let (ffns, tail) = unit_ffns(cfg.layers, cfg.first_dense, local, has_draft);
        let mut keys = Vec::new();
        for (layer, ffn) in ffns.into_iter().enumerate() {
            let key = |section, prev: bool| Key::new(layer, bucket_rows, section, prev);
            let prev = ffn.prev.is_some();
            if cfg.mla_owner(layer, 1).is_some() {
                keys.push(key(Section::MlaPre, prev));
                keys.push(key(if ffn.local { Section::MlaPostLocal } else { Section::MlaPostSpark }, false));
            } else if deferred {
                keys.push(key(if ffn.local { Section::HcaLocal } else { Section::HcaSpark }, prev));
            } else {
                keys.push(key(Section::HcaPre, prev));
                keys.push(key(if ffn.local { Section::HcaPostLocal } else { Section::HcaPostSpark }, false));
            }
            if let Some((p_layer, _)) = ffn.land {
                keys.push(Key::new(p_layer, bucket_rows, Section::FfnLand, false));
            }
        }
        keys.push(Key::new(0, bucket_rows, Section::Tail, tail.is_some()));
        keys
    }

    unsafe fn unit_graphed(
        &mut self,
        input: &UnitInput,
        kind: ExpertV2SourceKind,
        deferred: bool,
        consume: &mut dyn FnMut(usize, DeviceLogits) -> Result<()>,
    ) -> Result<()> {
        use super::super::graphs::{Key, Section};
        self.rank.check_input(input)?;
        let actual_rows = input.tokens.len();
        let bucket_rows = self.rank.graphs.bucket_rows(actual_rows);
        let step = PreparedStep::new(
            input,
            bucket_rows,
            self.rank.cache.page_count(),
            self.rank.section.context(),
        )?;
        self.rank.upload_step_metadata(&step)?;
        self.rank.embed_tokens(0, &step.tokens, self.rank.slot(0)?.buffer("residual")?)?;
        let descriptors = input
            .batch
            .positions
            .iter()
            .zip(&input.batch.sequence_ids)
            .enumerate()
            .map(|(row, (&position, &sequence))| {
                Ok(ExpertProtocolV2RowDescriptor {
                    row_id: row as u64,
                    source_kind: kind,
                    source_request_id: u64::try_from(sequence)? + 1,
                    token_position: u64::try_from(position)?,
                    route_offset: u32::try_from(row * 10)?,
                    route_count: 10,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let eligible = spark_waves::combined_reply_eligible(
            descriptors
                .iter()
                .map(|r| (r.source_request_id, kind == ExpertV2SourceKind::Prefill)),
        );
        let SparkExecutor { rank, local, link, add, sequence, cancellation, .. } = self;
        let cfg = rank.cfg;
        let has_draft = rank.draft.is_some();
        let mut pass = InFlight {
            link: &mut **link,
            cancellation,
            complete: false,
        };
        let (ffns, tail_ffn) = unit_ffns(cfg.layers, cfg.first_dense,
            |layer| local.as_ref().is_some_and(|lane| lane.layers().contains(&layer)), has_draft);
        let work = (|| -> Result<()> {
            let mut mla_ordinal = 0usize;
            let mut hca_ordinal = 0usize;
            for layer in 0..cfg.layers {
                let dense = layer < cfg.first_dense;
                let UnitFfn { local: is_local, prev, land } = ffns[layer];
                if cfg.mla_owner(layer, 1).is_some() {
                    let owned_layer = mla_ordinal;
                    mla_ordinal += 1;
                    {
                        let attn = rank.rank_view(0, false)?;
                        let ffn = rank.rank_view(0, true)?;
                        unsafe {
                            rank.graphs.run(
                                Key::new(layer, bucket_rows, Section::MlaPre, prev.is_some()),
                                || {
                                    ffn.finish_deferred_ffn_before_attn(prev, layer, bucket_rows, &attn)?;
                                    attn.mla_pre(layer, owned_layer, bucket_rows)
                                },
                            )?;
                            attn.mla_select(owned_layer, bucket_rows, step.mla_width, step.table_stride)?;
                        }
                    }
                    if is_local {
                        let attn = rank.rank_view(0, false)?;
                        let ffn = rank.rank_view(0, true)?;
                        unsafe {
                            rank.graphs.run(
                                Key::new(layer, bucket_rows, Section::MlaPostLocal, false),
                                || {
                                    attn.mla_post(layer, owned_layer, bucket_rows, attn.b("delta")?)?;
                                    attn.post_pre(layer, true, bucket_rows, attn.b("delta")?)?;
                                    finish_local_ffn(local.as_mut(), &ffn, layer, dense, bucket_rows, &rank.stream)
                                },
                            )?;
                        }
                    } else {
                        let attn = rank.rank_view(0, false)?;
                        let ffn = rank.rank_view(0, true)?;
                        let mut views = None;
                        unsafe {
                            rank.graphs.run(
                                Key::new(layer, bucket_rows, Section::MlaPostSpark, false),
                                || {
                                    attn.mla_post(layer, owned_layer, bucket_rows, attn.b("delta")?)?;
                                    attn.post_pre(layer, true, bucket_rows, attn.b("delta")?)?;
                                    views = Some(ffn.route_after_pre(layer, bucket_rows)?);
                                    Ok(())
                                },
                            )?;
                        }
                        let route = spark_route_views(&ffn, views)?;
                        unsafe {
                            send_and_land_spark(
                                rank,
                                pass.link,
                                add,
                                sequence,
                                layer,
                                actual_rows,
                                bucket_rows,
                                route,
                                &descriptors,
                                eligible,
                            )?;
                        }
                    }
                } else {
                    let hca_index = hca_ordinal;
                    hca_ordinal += 1;
                    if deferred {
                        let compress = {
                            let deferred = rank.deferred.as_ref().context("ERNIE Spark deferred rank missing")?;
                            deferred.try_borrow_mut()?.advance_producer(
                                hca_index,
                                actual_rows,
                                bucket_rows,
                                &rank.stream,
                            )?
                        };
                        if is_local {
                            let attn = rank.rank_view(0, false)?;
                            let ffn = rank.rank_view(0, true)?;
                            unsafe {
                                rank.graphs.run(
                                    Key::new(layer, bucket_rows, Section::HcaLocal, prev.is_some()),
                                    || {
                                        ffn.finish_deferred_ffn_before_attn(prev, layer, bucket_rows, &attn)?;
                                        attn.hca_pre_commit(layer, hca_index, compress, bucket_rows, step.table_stride)?;
                                        finish_hca_post_attn(&attn, layer, bucket_rows)?;
                                        attn.post_pre(layer, true, bucket_rows, attn.b("delta")?)?;
                                        finish_local_ffn(local.as_mut(), &ffn, layer, dense, bucket_rows, &rank.stream)
                                    },
                                )?;
                            }
                        } else {
                            let attn = rank.rank_view(0, false)?;
                            let ffn = rank.rank_view(0, true)?;
                            let mut views = None;
                            unsafe {
                                rank.graphs.run(
                                    Key::new(layer, bucket_rows, Section::HcaSpark, prev.is_some()),
                                    || {
                                        ffn.finish_deferred_ffn_before_attn(prev, layer, bucket_rows, &attn)?;
                                        attn.hca_pre_commit(layer, hca_index, compress, bucket_rows, step.table_stride)?;
                                        finish_hca_post_attn(&attn, layer, bucket_rows)?;
                                        attn.post_pre(layer, true, bucket_rows, attn.b("delta")?)?;
                                        views = Some(ffn.route_after_pre(layer, bucket_rows)?);
                                        Ok(())
                                    },
                                )?;
                            }
                            let route = spark_route_views(&ffn, views)?;
                            unsafe {
                                send_and_land_spark(
                                    rank,
                                    pass.link,
                                    add,
                                    sequence,
                                    layer,
                                    actual_rows,
                                    bucket_rows,
                                    route,
                                    &descriptors,
                                    eligible,
                                )?;
                            }
                        }
                    } else {
                        let compress = {
                            let attn = rank.rank_view(0, false)?;
                            [attn.b("compress_kv")?, attn.b("compress_gate")?]
                        };
                        {
                            let attn = rank.rank_view(0, false)?;
                            let ffn = rank.rank_view(0, true)?;
                            unsafe {
                                rank.graphs.run(
                                    Key::new(layer, bucket_rows, Section::HcaPre, prev.is_some()),
                                    || {
                                        ffn.finish_deferred_ffn_before_attn(prev, layer, bucket_rows, &attn)?;
                                        attn.hca_pre_commit(layer, hca_index, compress, bucket_rows, step.table_stride)
                                    },
                                )?;
                                attn.hca_commit(layer, hca_index, compress, actual_rows, &input.batch.swa_commit)?;
                            }
                        }
                        if is_local {
                            let attn = rank.rank_view(0, false)?;
                            let ffn = rank.rank_view(0, true)?;
                            unsafe {
                                rank.graphs.run(
                                    Key::new(layer, bucket_rows, Section::HcaPostLocal, false),
                                    || {
                                        finish_hca_post_attn(&attn, layer, bucket_rows)?;
                                        attn.post_pre(layer, true, bucket_rows, attn.b("delta")?)?;
                                        finish_local_ffn(local.as_mut(), &ffn, layer, dense, bucket_rows, &rank.stream)
                                    },
                                )?;
                            }
                        } else {
                            let attn = rank.rank_view(0, false)?;
                            let ffn = rank.rank_view(0, true)?;
                            let mut views = None;
                            unsafe {
                                rank.graphs.run(
                                    Key::new(layer, bucket_rows, Section::HcaPostSpark, false),
                                    || {
                                        finish_hca_post_attn(&attn, layer, bucket_rows)?;
                                        attn.post_pre(layer, true, bucket_rows, attn.b("delta")?)?;
                                        views = Some(ffn.route_after_pre(layer, bucket_rows)?);
                                        Ok(())
                                    },
                                )?;
                            }
                            let route = spark_route_views(&ffn, views)?;
                            unsafe {
                                send_and_land_spark(
                                    rank,
                                    pass.link,
                                    add,
                                    sequence,
                                    layer,
                                    actual_rows,
                                    bucket_rows,
                                    route,
                                    &descriptors,
                                    eligible,
                                )?;
                            }
                        }
                    }
                }
                if has_draft && (40..=42).contains(&layer) {
                    if let Some((p_layer, p_dense)) = land {
                        let ffn = rank.rank_view(0, true)?;
                        unsafe {
                            rank.graphs.run(
                                Key::new(p_layer, bucket_rows, Section::FfnLand, false),
                                || ffn.finish_deferred_ffn(p_layer, p_dense, bucket_rows),
                            )?;
                        }
                    }
                    unsafe {
                        rank.tap_draft(layer, rank.slot(0)?.buffer("residual")?, 0, actual_rows)?;
                    }
                }
            }
            let final_residual = rank.rank_view(0, false)?.residual;
            unsafe {
                rank.finish_tail_tp1(tail_ffn, final_residual, bucket_rows)?;
            }
            if !deferred {
                if let Some(lane) = rank.draft.as_ref() {
                    let spans = super::dspark::full_spans(&input.batch)?;
                    unsafe { rank.project_draft(0)?; }
                    let mut ctx = lane.context.try_borrow_mut()?;
                    let write = ctx.prepare(0, &spans)?;
                    pass.cancellation.check()?;
                    write.publish()?;
                }
                rank.stream.drain()?;
                pass.cancellation.check()?;
                let logits = super::transformed_view(
                    view(rank.head_unit.buffer("transformed")?, 0, actual_rows * cfg.vocab * 4)?,
                    actual_rows,
                    cfg.vocab,
                    &rank.stream,
                )?;
                for (member, row) in super::member_logits(&input.heads, Some(logits)) {
                    pass.cancellation.check()?;
                    consume(member, row)?;
                }
            }
            Ok(())
        })();
        pass.complete = work.is_ok();
        work
    }

    /// Prefill on the shared unit executor: up to one unit per admitted
    /// ordinary slot in flight, each remote routed layer a Spark wave sent in
    /// one hook and landed in a later one, so the RTX runs the other units'
    /// attention and resident layers while a wave is on the Sparks.
    ///
    /// # Safety
    /// Every placement is exclusively owned and its visible KV is initialized.
    pub unsafe fn prefill(&mut self, placements: &mut [&mut super::super::cache::Placement],
        sources: &[&[u32]], logit_rows: &[usize], units: &[Unit], pool: &RefPagePool,
        mut consume: impl FnMut(usize, DeviceLogits) -> Result<()>) -> Result<()> {
        let result = (|| {
            self.healthy()?;
            ensure!(self.pending.is_none() && self.speculative.is_none(), "ERNIE prefill during pending verify");
            let waves = self.rank.ordinary.len();
            let mut submission = PrefillSubmission::new(placements, sources, logit_rows, units,
                waves, self.rank.batch_limits(), pool)?;
            let device = self.rank.stream.device;
            let _scope = device.enter()?;
            {
                let mut hooks = SparkPrefill {
                    pass: InFlight { link: &mut *self.link, cancellation: &self.cancellation, complete: false },
                    slots: (0..waves).map(|_| None).collect(),
                    rank: &self.rank,
                    local: self.local.as_mut(),
                    add: &self.add,
                    sequence: &mut self.sequence,
                    routes: &self.routes,
                    submission: &mut submission,
                    consume: &mut consume,
                };
                let work = run_prefill_units(&mut hooks, units, waves);
                hooks.pass.complete = work.is_ok();
                work?;
            }
            // The one completion point of the submission: the lane, every
            // ordered draft commit and the wire, before any frontier moves.
            submission.publish(placements, || {
                self.rank.drain_settled()?;
                self.healthy()
            })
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
            self.rank.draft_begin(0, pass.rows(), true)?;
            for wave in pass.waves()? {
                self.rank.deferred.as_ref().context("ERNIE missing Spark deferred owner")?.try_borrow_mut()?
                    .start_wave(wave.first,wave.input.tokens.len())?;
                unsafe { self.unit_mode(&wave.input, ExpertV2SourceKind::Decode, Some(wave.first), &mut |_,_| Ok(()))?; }
            }
            unsafe { self.rank.project_draft(0)?; }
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
                let write = ctx.prepare(0, windows)?;
                let mut buffer = self.rank.deferred.as_ref().context("ERNIE missing Spark deferred owner")?.try_borrow_mut()?;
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

unsafe fn finish_hca_post_attn(attn: &OrdinaryRank<'_, '_, '_>, layer: usize, rows: usize) -> Result<()> {
    unsafe {
        attn.hca_vha_partial_local(layer, rows)?;
        attn.hca_finish_local(layer, rows, attn.b("vha_partial")?, attn.b("delta")?)
    }
}

unsafe fn finish_local_routed(
    local: &mut Exl3Tp2<'_>,
    ffn: &OrdinaryRank<'_, '_, '_>,
    layer: usize,
    rows: usize,
    stream: &Stream<'_>,
) -> Result<()> {
    unsafe {
        let route = ffn.route_after_pre(layer, rows)?;
        super::super::experts::enqueue_resident(local, layer, rows, route, stream)?;
        ffn.land_local(layer, rows)
    }
}

unsafe fn finish_local_ffn(
    local: Option<&mut Exl3Tp2<'_>>,
    ffn: &OrdinaryRank<'_, '_, '_>,
    layer: usize,
    dense: bool,
    rows: usize,
    stream: &Stream<'_>,
) -> Result<()> {
    if dense {
        unsafe { ffn.dense_ffn_after_pre(layer, rows) }
    } else {
        let local = local.context("ERNIE local routed owner missing")?;
        unsafe { finish_local_routed(local, ffn, layer, rows, stream) }
    }
}

fn spark_route_views(ffn: &OrdinaryRank<'_, '_, '_>, computed: Option<RouteViews>) -> Result<RouteViews> {
    match computed {
        Some(v) => Ok(v),
        None => Ok(RouteViews {
            latent: ffn.b("latent")?,
            ids: ffn.b("route_ids")?,
            weights: ffn.b("route_weights")?,
            sum: ffn.b("latent_sum")?,
        }),
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn send_and_land_spark(
    rank: &RankExecutor<'_, '_>,
    link: &mut SparkLink<'_>,
    add: &cuteafd_ffi::F32Add<'_>,
    sequence_counter: &mut u64,
    layer: usize,
    actual_rows: usize,
    bucket_rows: usize,
    route: RouteViews,
    descriptors: &[ExpertProtocolV2RowDescriptor],
    eligible: bool,
) -> Result<()> {
    let scratch = rank
        .section
        .ordinary_compute("latent_partial")
        .unwrap_or_else(|| rank.slot(0)?.buffer("latent_partial"))?;
    let stream = rank.stream.raw;
    let sequence = sequence_counter.checked_add(1).context("ERNIE Spark request id overflow")?;
    *sequence_counter = sequence;
    let descriptors = descriptors.to_vec();
    let exchange = link.exchange()?;
    let layout = RouteStaging::new(actual_rows, 10, 4096)?;
    // SAFETY: the active unit retains slot 0, and all copies and math use its stream.
    let ticket = unsafe {
        exchange.send(
            actual_rows,
            exchange.compact_payload(actual_rows),
            layout,
            [route.ids, route.weights, route.latent],
            stream,
            eligible,
            Box::new(move |routes, bytes| {
                let mut request = ExpertProtocolV2Request::new_bytes(
                    sequence,
                    1,
                    layer as u32,
                    2048,
                    ExpertV2Dtype::Bf16,
                    descriptors,
                    routes,
                    bytes,
                )?;
                request.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
                Ok(request)
            }),
        )?
    };
    unsafe {
        exchange.land_sum_f32(ticket, route.sum, scratch, add, stream)?;
    }
    if actual_rows < bucket_rows {
        let bytes = (bucket_rows - actual_rows) * 2048 * 4;
        let tail = view(route.sum, actual_rows * 2048 * 4, bytes)?;
        rank.stream.device.run(|| unsafe {
            // SAFETY: `route.sum` is sized for `self.rows >= bucket_rows`; zeroing inactive tail prevents NaNs in padded FfnLand.
            rank.stream.device.library.cuda_zero_bytes_async(tail, bytes, stream)
        })?;
    }
    Ok(())
}

/// One prefill submission on the shared unit executor. `pass` is declared
/// before `slots`: on any exit that did not complete, the guard cancels and
/// quiesces the exchange before a unit drains the stream or releases its slot.
struct SparkPrefill<'r, 'w, 'a, 'p> {
    pass: InFlight<'r, SparkLink<'a>>,
    slots: Vec<Option<(usize, Wave<'r, 'w, 'a>)>>,
    rank: &'r RankExecutor<'w, 'a>,
    local: Option<&'r mut Exl3Tp2<'a>>,
    add: &'r cuteafd_ffi::F32Add<'a>,
    sequence: &'r mut u64,
    routes: &'r [FfnRoute],
    submission: &'r mut PrefillSubmission<'p>,
    consume: &'r mut dyn FnMut(usize, DeviceLogits) -> Result<()>,
}

/// A unit in flight and what it keeps across hooks, all in its own slot: the
/// residual pair and FFN operands (its ordinary unit), the route views of the
/// wave it has on the Sparks, and its drafter taps.
struct Wave<'r, 'w, 'a> {
    active: ActiveUnit<'r, 'w, 'a, 'static>,
    /// Set by send, consumed by land: ids, weights, latent and the F32 sum.
    route: Option<forward::RouteViews>,
    ended: bool,
}

impl SparkPrefill<'_, '_, '_, '_> {
    /// Drafter tap of a completed layer, into the unit's own tap slot.
    fn tap(rank: &RankExecutor<'_, '_>, layer: usize, unit: &Unit, active: &ActiveUnit<'_, '_, '_, '_>) -> Result<()> {
        if rank.draft.is_some() && (40..=42).contains(&layer) {
            // SAFETY: the slot's residual is retained on the lane's stream until its commit.
            unsafe { rank.tap_residual(unit.slot, layer, active.residual()?, 0, active.rows())?; }
        }
        Ok(())
    }
}

impl PrefillHooks for SparkPrefill<'_, '_, '_, '_> {
    type Ticket = WaveTicket;

    fn route(&self, layer: usize) -> FfnRoute {
        self.routes[layer]
    }

    fn begin_unit(&mut self, unit: &Unit) -> Result<()> {
        self.pass.cancellation.check()?;
        let input = self.submission.unit_input(unit)?;
        self.rank.draft_begin(unit.slot, input.tokens.len(), false)?;
        let rank = self.rank;
        // Older units' waves may be outstanding: the unit is in its slot before
        // its embed can fail, so a failure quiesces the exchange before any drain.
        install_then(&mut self.slots, unit,
            || Ok(Wave { active: rank.claim(unit.slot, UnitData::Owned(input))?, route: None, ended: false }),
            |wave| wave.active.embed())
    }

    fn attention(&mut self, layer: usize, unit: &Unit) -> Result<()> {
        let wave = slot_unit(&mut self.slots, unit)?;
        // SAFETY: the submission requires admitted initialized cache state; the
        // shared schedule orders this sequence's earlier units at this layer,
        // and one stream carries every unit's reads and writes of the HCA
        // pending planes, SWA rings and MLA records in that order.
        unsafe { wave.active.attention(layer)?; }
        if layer == 40 {
            // SAFETY: the section holds this unit's positions until another attention hook.
            unsafe { self.rank.tap_positions(unit.slot, 0, wave.active.rows())?; }
        }
        Ok(())
    }

    fn local_ffn(&mut self, layer: usize, unit: &Unit) -> Result<()> {
        let wave = slot_unit(&mut self.slots, unit)?;
        match wave.active.next() {
            Some(Stage::Dense(at)) if at == layer => wave.active.dense(layer)?,
            Some(Stage::Route(at)) if at == layer => {
                let local = self.local.as_deref_mut().filter(|lane| lane.layers().contains(&layer))
                    .context("ERNIE resident routed layer lacks its RTX owner")?;
                wave.active.local_routed(layer, local)?;
            }
            stage => anyhow::bail!("ERNIE prefill local layer {layer} at stage {stage:?}"),
        }
        Self::tap(self.rank, layer, unit, &wave.active)
    }

    fn send_experts(&mut self, layer: usize, unit: &Unit) -> Result<WaveTicket> {
        self.pass.cancellation.check()?;
        let wave = slot_unit(&mut self.slots, unit)?;
        ensure!(wave.route.is_none(), "ERNIE unit already has a wave on the Sparks");
        let route = wave.active.route(layer)?;
        let (rows, stream) = (wave.active.rows(), wave.active.stream().raw);
        // SAFETY: the route views are this slot's; they stay in the slot until
        // land_experts consumes them, and the slot is released only at commit.
        let ticket = unsafe { send_wave(&mut *self.pass.link, &mut *self.sequence, ExpertV2SourceKind::Prefill, layer,
            &wave.active.input().batch, rows, &route, stream)? };
        wave.route = Some(route);
        Ok(ticket)
    }

    fn land_experts(&mut self, layer: usize, unit: &Unit, ticket: WaveTicket) -> Result<()> {
        let wave = slot_unit(&mut self.slots, unit)?;
        let route = wave.route.take().context("ERNIE Spark wave lands without its route views")?;
        let scratch = wave.active.sum_scratch()?;
        let stream = wave.active.stream().raw;
        // SAFETY: the wave landed into its own return slot, ordered on this
        // stream; the sum is the unit's slot-owned plane and the scratch is hook-local.
        unsafe {
            self.pass.link.exchange()?.land_sum_f32(ticket, route.sum, scratch, self.add, stream)?;
            wave.active.land(layer)?;
        }
        Self::tap(self.rank, layer, unit, &wave.active)
    }

    fn end_unit(&mut self, unit: &Unit) -> Result<()> {
        let wave = slot_unit(&mut self.slots, unit)?;
        ensure!(!wave.ended && wave.route.is_none(), "ERNIE prefill unit ended with a wave outstanding");
        wave.active.expect(Stage::Head)?;
        wave.ended = true;
        Ok(())
    }

    /// In unit order. The unit's drafter rings are projected and published
    /// before its logits are produced or consumed and before its completion
    /// is acknowledged to the submission; only then is the slot released.
    fn commit_unit(&mut self, unit: &Unit) -> Result<()> {
        let wave = slot_unit(&mut self.slots, unit)?;
        ensure!(wave.ended, "ERNIE prefill unit committed before its last layer");
        let heads = !wave.active.input().heads.is_empty();
        if let Some(lane) = &self.rank.draft {
            let spans = super::dspark::full_spans(&wave.active.input().batch)?;
            // SAFETY: this slot's taps and positions were captured on the lane's stream.
            unsafe { self.rank.project_draft(unit.slot)?; }
            let mut ctx = lane.context.try_borrow_mut()?;
            let write = ctx.prepare(unit.slot, &spans)?;
            self.pass.cancellation.check()?;
            // Queued in unit order on the lane's stream, ahead of this unit's head.
            write.publish()?;
        }
        wave.active.head()?;
        if heads {
            // A unit whose logits are read now: one drain completes its ring
            // writes and its head, and settles the draft, before any consumer.
            self.rank.drain_settled()?;
            let members = member_logits(&wave.active.input().heads, wave.active.completed()?);
            self.pass.cancellation.check()?;
            for (member, logits) in members {
                self.pass.cancellation.check()?;
                (self.consume)(member, logits)?;
            }
        }
        self.submission.complete_unit(unit)?;
        let (_, wave) = self.slots[unit.slot].take().context("ERNIE prefill committed a free slot")?;
        wave.active.release()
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

/// One layer of `unit_graphed`'s deferred-FFN walk: whether its expert FFN
/// runs on the coordinator, the deferred FFN its attention section finishes
/// first, and the one a dSpark tap lands after it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct UnitFfn {
    pub(crate) local: bool,
    pub(crate) prev: Option<(usize, bool)>,
    pub(crate) land: Option<(usize, bool)>,
}

/// The walk `unit_graphed` takes, and the deferred FFN the tail finishes. A
/// dense or Spark layer leaves its FFN for the next section; an RTX expert
/// layer finishes its own; dSpark taps (layers 40-42) land any pending FFN.
pub(crate) fn unit_ffns(
    layers: usize,
    first_dense: usize,
    local: impl Fn(usize) -> bool,
    has_draft: bool,
) -> (Vec<UnitFfn>, Option<(usize, bool)>) {
    let mut pending = None;
    let walk = (0..layers)
        .map(|layer| {
            let dense = layer < first_dense;
            let local = dense || local(layer);
            let prev = pending.take();
            pending = if !local { Some((layer, false)) } else if dense { Some((layer, true)) } else { None };
            let land = if has_draft && (40..=42).contains(&layer) { pending.take() } else { None };
            UnitFfn { local, prev, land }
        })
        .collect();
    (walk, pending)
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

    fn cfg() -> Result<Ernie55FlashConfig> {
        Ok(Ernie55FlashConfig::from_hf(&serde_json::from_str(include_str!(
            "../../../../../cuteafd-loader/src/families/ernie55_flash/fixtures/config.json"))?)?)
    }

    /// Min's route inventory: dense layers and `onboarded` resident routed layers local, the rest waves.
    fn routes(cfg: &Ernie55FlashConfig, onboarded: usize) -> Result<Vec<FfnRoute>> {
        let routed = cfg.layers - cfg.first_dense;
        prefill_routes(cfg, &(0..routed).map(|i| if i < onboarded { FfnRoute::Local } else { FfnRoute::Spark }).collect::<Vec<_>>())
    }

    /// An 8K prompt on min at the shared depth: three 2752-row units in
    /// flight, each remote layer sent and landed in separate steps. The
    /// schedule keeps every order the executor relies on, and other units'
    /// work is queued on the RTX while a wave is on the Sparks.
    #[test]
    fn three_wave_schedule_orders_layers_landings_and_commits() -> Result<()> {
        use crate::shared::prefill_pipeline::{Step, prefill_schedule, sequence_units};
        let cfg = cfg()?;
        for (span, unit_rows, waves, onboarded) in [(8192, 2752, 3, 19), (8192, 2752, 3, 0), (16384, 2752, 3, 19),
            (8192, 2752, 1, 19), (8192, 2048, 4, 19), (3000, 2752, 3, 19), (64, 2752, 3, 19)] {
            let routes = routes(&cfg, onboarded)?;
            let units = sequence_units(span, unit_rows, waves, cfg.layers)?;
            assert!(units.iter().all(|unit| unit.slot == unit.index % waves && unit.rows.len() <= unit_rows));
            let steps = prefill_schedule(&routes, &units, waves)?;
            let remote = routes.iter().filter(|&&route| route == FfnRoute::Spark).count();
            assert_eq!(steps.iter().filter(|step| matches!(step, Step::Send { .. })).count(), units.len() * remote);
            let mut attended = vec![0usize; units.len()];
            let mut live = Vec::<usize>::new();
            let mut slot_owner = vec![None; waves];
            let mut outstanding = std::collections::VecDeque::<(usize, usize)>::new();
            let (mut committed, mut overlapped) = (0, 0);
            for (at, step) in steps.iter().enumerate() {
                match *step {
                    Step::Begin { unit } => {
                        // A slot takes a new unit only after its previous owner committed.
                        assert!(slot_owner[units[unit].slot].replace(unit).is_none());
                        live.push(unit);
                        assert!(live.len() <= waves);
                    }
                    Step::Attention { layer, unit } => {
                        // Same-sequence layer-L state (HCA pending planes, SWA ring, MLA
                        // records): unit k has attended L before unit k+1 does.
                        assert_eq!(attended[unit], layer);
                        assert!(unit == 0 || attended[unit - 1] > layer, "unit {unit} layer {layer}");
                        assert!(!outstanding.iter().any(|&(waiting, _)| waiting == unit));
                        attended[unit] += 1;
                    }
                    Step::Local { layer, unit } => {
                        assert!(routes[layer] == FfnRoute::Local && attended[unit] == layer + 1);
                        if !outstanding.is_empty() { overlapped += 1; }
                    }
                    Step::Send { layer, unit } => {
                        assert!(routes[layer] == FfnRoute::Spark && attended[unit] == layer + 1);
                        assert!(outstanding.len() < waves);
                        outstanding.push_back((unit, layer));
                    }
                    // Waves land in dispatch order, each into its own unit's slot.
                    Step::Land { layer, unit } => assert_eq!(outstanding.pop_front(), Some((unit, layer))),
                    Step::End { unit } => assert!(attended[unit] == cfg.layers
                        && !outstanding.iter().any(|&(waiting, _)| waiting == unit)),
                    Step::Commit { unit } => {
                        // Units commit in order, after their last layer, and free their slot.
                        assert_eq!(unit, committed);
                        assert!(steps[..at].contains(&Step::End { unit }));
                        committed += 1;
                        live.retain(|&other| other != unit);
                        assert_eq!(slot_owner[units[unit].slot].take(), Some(unit));
                    }
                }
            }
            assert!(committed == units.len() && outstanding.is_empty() && live.is_empty());
            // With several units and resident layers, RTX-only work is issued behind outstanding waves.
            if waves > 1 && units.len() > 1 { assert!(overlapped > 0, "{span}/{unit_rows}x{waves}"); }
            if waves == 1 {
                // One wave is the serialized order: a unit finishes before the next begins.
                let begins = steps.iter().enumerate().filter(|(_, s)| matches!(s, Step::Begin { .. })).map(|(i, _)| i);
                for (unit, begin) in begins.enumerate().skip(1) {
                    assert!(steps[..begin].contains(&Step::Commit { unit: unit - 1 }));
                }
            }
        }
        Ok(())
    }

    /// #291 `RTX_EXPERT_SPREAD` on min (18 RTX expert layers spread through the
    /// 42 routed layers, the first routed layer remote) with the unchanged shared
    /// schedule: unit 0 sends its first wave at the first routed layer, before any
    /// RTX expert layer runs, and every RTX expert layer but the call's last runs
    /// while a wave is out. The routed prefix overlaps only 2 of its 54.
    #[test]
    fn spread_routes_send_the_first_wave_at_the_first_routed_layer() -> Result<()> {
        use crate::shared::prefill_pipeline::{Step, prefill_schedule, sequence_units};
        let cfg = cfg()?;
        let routed = cfg.routed_layers();
        let units = sequence_units(8192, 2752, 3, cfg.layers)?;
        for (spread, overlapped) in [(false, 2), (true, 53)] {
            let local = cuteafd_loader::placement::rtx_onboard::onboard_layers(&routed, 18, spread);
            let routes = prefill_routes(&cfg, &routed.iter().map(|layer|
                if local.contains(layer) { FfnRoute::Local } else { FfnRoute::Spark }).collect::<Vec<_>>())?;
            let steps = prefill_schedule(&routes, &units, 3)?;
            let first = steps.iter().position(|step| matches!(step, Step::Send { .. })).unwrap();
            let expert = |step: &Step| matches!(*step, Step::Local { layer, .. } if layer >= cfg.first_dense);
            if spread {
                assert_eq!(routes[cfg.first_dense], FfnRoute::Spark);
                assert_eq!(steps[first], Step::Send { layer: cfg.first_dense, unit: 0 });
                assert!(!steps[..first].iter().any(expert));
            }
            let (mut outstanding, mut behind) = (0usize, 0);
            for step in &steps {
                match *step {
                    Step::Send { .. } => outstanding += 1,
                    Step::Land { .. } => outstanding -= 1,
                    _ if expert(step) && outstanding > 0 => behind += 1,
                    _ => {}
                }
            }
            assert_eq!(steps.iter().filter(|step| expert(step)).count(), units.len() * 18);
            assert_eq!(behind, overlapped, "spread {spread}");
        }
        Ok(())
    }

    struct Recorder<'l>(&'l std::cell::RefCell<Vec<&'static str>>, bool);
    impl Quiesce for Recorder<'_> {
        fn terminal_quiesce(&mut self) -> Result<()> {
            self.0.borrow_mut().push("quiesce");
            ensure!(!self.1, "exchange refused to quiesce");
            Ok(())
        }
    }
    struct SlotOwner<'l>(&'l std::cell::RefCell<Vec<&'static str>>);
    impl Drop for SlotOwner<'_> {
        fn drop(&mut self) { self.0.borrow_mut().push("slot"); }
    }
    /// The field order of the prefill hooks: the guard, then the slots.
    struct Submission<'r, 'l> {
        pass: InFlight<'r, Recorder<'l>>,
        _slots: Vec<Option<SlotOwner<'l>>>,
    }

    /// One guard per submission: an unfinished pass is marked terminal, the
    /// worker is told to release its waits and the exchange is quiesced
    /// before any slot is dropped; a completed pass touches nothing.
    #[test]
    fn unfinished_submission_cancels_and_quiesces_before_dropping_any_slot() {
        for (complete, panic, refuse) in [(false, false, false), (false, true, false), (false, false, true), (true, false, false)] {
            let log = std::cell::RefCell::new(Vec::new());
            let (commands, inbox) = std::sync::mpsc::channel();
            let commands = Arc::new(commands);
            let cancellation = SparkCancellation::new(Arc::downgrade(&commands));
            let mut link = Recorder(&log, refuse);
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut submission = Submission {
                    pass: InFlight { link: &mut link, cancellation: &cancellation, complete: false },
                    _slots: (0..3).map(|_| Some(SlotOwner(&log))).collect(),
                };
                if panic { panic!("hook panicked with waves in flight"); }
                submission.pass.complete = complete;
            }));
            assert_eq!(outcome.is_err(), panic);
            if complete {
                assert_eq!(*log.borrow(), ["slot"; 3]);
                assert!(inbox.try_recv().is_err());
            } else {
                assert_eq!(*log.borrow(), ["quiesce", "slot", "slot", "slot"]);
                assert!(matches!(inbox.try_recv(), Ok(spark_waves::Command::Cancel)));
                assert!(cancellation.check().is_err());
            }
        }
    }

    /// The hooks' field order with the real slot table shape.
    struct Begun<'r, 'l> {
        _pass: InFlight<'r, Recorder<'l>>,
        slots: Vec<Option<(usize, SlotOwner<'l>)>>,
    }

    /// A unit that fails or panics while beginning, with older units' waves
    /// outstanding, is already in the slot table: the guard cancels and
    /// quiesces before that unit or any other drains the lane. A refused
    /// claim never creates an owner.
    #[test]
    fn failed_begin_quiesces_outstanding_waves_before_any_drain() {
        let unit = |index: usize| Unit { index, sequence: 0, segments: Vec::new(), rows: index * 64..(index + 1) * 64,
            layers: 0..1, slot: index % 3, barrier: false };
        for case in ["embed fails", "embed panics", "claim fails", "slot busy"] {
            let log = std::cell::RefCell::new(Vec::new());
            let (commands, inbox) = std::sync::mpsc::channel();
            let commands = Arc::new(commands);
            let cancellation = SparkCancellation::new(Arc::downgrade(&commands));
            let mut link = Recorder(&log, false);
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<()> {
                // The hooks' field order: the guard, then the slot table.
                let mut hooks = Begun {
                    _pass: InFlight { link: &mut link, cancellation: &cancellation, complete: false },
                    slots: (0..3).map(|_| None).collect(),
                };
                let slots = &mut hooks.slots;
                // Unit 0 is in flight with a wave on the Sparks.
                install_then(slots, &unit(0), || Ok(SlotOwner(&log)), |_| Ok(()))?;
                let begun = match case {
                    "embed fails" => install_then(slots, &unit(1), || Ok(SlotOwner(&log)),
                        |_| anyhow::bail!("embed failed")),
                    "embed panics" => install_then(slots, &unit(1), || Ok(SlotOwner(&log)),
                        |_| panic!("embed panicked with waves in flight")),
                    "claim fails" => install_then(slots, &unit(1), || anyhow::bail!("unit geometry refused"), |_| Ok(())),
                    _ => install_then(slots, &unit(3), || -> Result<SlotOwner<'_>> { panic!("busy slot was claimed") }, |_| Ok(())),
                };
                // The failing unit is owned by the table, not by a temporary.
                assert_eq!(slots.iter().flatten().count(), if case.starts_with("embed") { 2 } else { 1 });
                assert!(log.borrow().is_empty(), "{case}: an owner was dropped before the guard");
                begun
            }));
            assert!(!matches!(outcome, Ok(Ok(()))), "{case}");
            assert_eq!(outcome.is_err(), case == "embed panics");
            let drains = if case.starts_with("embed") { 2 } else { 1 };
            let mut expected = vec!["quiesce"];
            expected.extend(std::iter::repeat_n("slot", drains));
            assert_eq!(*log.borrow(), expected, "{case}");
            assert!(matches!(inbox.try_recv(), Ok(spark_waves::Command::Cancel)));
        }
        // The Spark hooks begin through this path, never through a temporary owner.
        let source = include_str!("spark.rs").split("#[cfg(test)]").next().unwrap();
        let begin = source.split("fn begin_unit(&mut self").nth(1).unwrap().split("fn attention(").next().unwrap();
        assert!(begin.contains("install_then(&mut self.slots, unit,") && !begin.contains("begin_input("));
        assert!(begin.find("rank.claim(unit.slot").unwrap() < begin.find("wave.active.embed()").unwrap());
    }

    /// The hooks keep the guard ahead of the slots, take the wave exchange
    /// only through it, and run on the shared executor with no private loop.
    #[test]
    fn prefill_runs_the_shared_executor_with_slot_owned_waves() {
        let source = include_str!("spark.rs").split("#[cfg(test)]").next().unwrap();
        let hooks = source.split("struct SparkPrefill<").nth(1).unwrap().split_once('}').unwrap().0;
        assert!(hooks.find("pass: InFlight<").unwrap() < hooks.find("slots: Vec<").unwrap());
        let prefill = source.split("pub unsafe fn prefill(").nth(1).unwrap().split("pub fn cancellation(").next().unwrap();
        assert!(prefill.contains("run_prefill_units(&mut hooks, units, waves)"));
        assert!(prefill.contains("let waves = self.rank.ordinary.len();"));
        assert!(!prefill.contains("for unit in units") && !prefill.contains("self.unit("));
        // Send and land are separate hooks on the shared wave exchange.
        let send = source.split("fn send_experts(").nth(1).unwrap().split("fn land_experts(").next().unwrap();
        assert!(send.contains("send_wave(&mut *self.pass.link") && !send.contains("land_sum_f32"));
        assert!(send.find("wave.active.route(layer)").unwrap() < send.find("wave.route = Some(route)").unwrap());
        let land = source.split("fn land_experts(").nth(1).unwrap().split("fn end_unit(").next().unwrap();
        assert!(land.find("wave.route.take()").unwrap() < land.find("land_sum_f32(ticket, route.sum").unwrap());
        assert!(land.find("land_sum_f32").unwrap() < land.find("wave.active.land(layer)").unwrap());
        assert!(source.contains("exchange.send(rows, exchange.compact_payload(rows), layout,"));
        // Taps go to the unit's own slot: positions inside its layer-40 attention hook.
        let attention = source.split("fn attention(&mut self").nth(1).unwrap().split("fn local_ffn(").next().unwrap();
        assert!(attention.find("wave.active.attention(layer)").unwrap() < attention.find("tap_positions(unit.slot").unwrap());
        assert!(source.contains("rank.tap_residual(unit.slot, layer, active.residual()?"));
        assert!(!source.split("impl PrefillHooks for SparkPrefill").nth(1).unwrap().contains("tap_draft("));
    }

    /// Commit, in unit order: project and publish this unit's drafter rings,
    /// then produce and hand out its logits, then acknowledge the unit to
    /// the submission (whose frontier and marks follow), then free the slot.
    #[test]
    fn commit_publishes_the_draft_before_logits_and_completion() {
        let source = include_str!("spark.rs").split("#[cfg(test)]").next().unwrap();
        let commit = source.split("fn commit_unit(&mut self").nth(1).unwrap().split("impl Drop for SparkExecutor").next().unwrap();
        let mut rest = commit;
        for step in ["ensure!(wave.ended", "full_spans(", "project_draft(unit.slot)", "ctx.prepare(unit.slot, &spans)",
            "write.publish()", "wave.active.head()", "self.rank.drain_settled()", "wave.active.completed()", "(self.consume)(member, logits)",
            "self.submission.complete_unit(unit)", "self.slots[unit.slot].take()", "wave.active.release()"] {
            rest = rest.split_once(step).unwrap_or_else(|| panic!("commit step missing or out of order: {step}")).1;
        }
        // One drain per head unit, none otherwise: no second drain of the same stream.
        assert!(!commit.contains("complete_members()") && commit.matches(".drain").count() == 1);
        // The submission settles the lane, the ordered commits and the wire before any frontier moves.
        let publish = source.split("submission.publish(placements, || {").nth(1).unwrap();
        let mut rest = publish;
        assert!(!publish.split("self.healthy()").next().unwrap().contains("stream.drain()"));
        for step in ["self.rank.drain_settled()?", "self.healthy()"] {
            rest = rest.split_once(step).unwrap_or_else(|| panic!("publication step missing or out of order: {step}")).1;
        }
    }
}
