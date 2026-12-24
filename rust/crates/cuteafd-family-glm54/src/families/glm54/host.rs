//! What a step needs besides its launches: token and image rows, the experts on the card or on the Sparks, the
//! drafter's copies and the LM head.
use super::{
    draft::Drafter,
    engine::{Engine, ExpertCall, StepHost},
    weights::Loaded,
};
use crate::shared::{
    dense_trellis::CoreHead,
    experts::{rtx::{combine::{ExchangeDtype, FusedCombine}, exl3::{Exl3Lane, Exl3Tp2}, ExpertInput, Routes, RtxExpertLayer}, staging::RouteStaging},
    memory::{device::Stream, Tag},
    prefill_pipeline::ReplyOrigins,
    prefix::view,
    spark_intake::SparkLink,
    spark_waves::{single_reply_eligible, WaveTicket},
    speculation::dflash::TargetHead,
    vision::still,
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_engine::media::MediaChunk;
use cuteafd_ffi::{expert_usage::UsagePhase, programs::Programs, CuteafdDeviceBuffer as Buffer};
use cuteafd_loader_glm54::families::glm54::{DenseCard, GlmLoopConfig};
use cuteafd_transport::{expert::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16, ExpertProtocolV2Request, ExpertProtocolV2RowDescriptor,
    ExpertV2Dtype, ExpertV2SourceKind};
use std::{collections::BTreeSet, ffi::c_void, rc::Rc, sync::Arc};

/// Some rows of a step, and the row they go to in the buffer of their destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rows {
    pub first: usize,
    pub rows: usize,
    pub to: usize,
}

/// The host's side of one decode step or prefill unit.
#[derive(Default)]
pub struct Job {
    pub decode: bool,
    pub tokens: Vec<u32>,
    /// Image rows, which replace the rows of their placeholder tokens.
    pub media: MediaChunk,
    /// Rows the drafter gets.
    pub taps: Vec<Rows>,
    /// Rows whose logits are wanted.
    pub heads: Vec<Rows>,
    /// The requests a packed unit's rows belong to.
    pub origins: Option<Arc<ReplyOrigins>>,
    /// The expert call the Sparks work on.
    pub sent: Option<WaveTicket>,
}

pub struct Host<'a> {
    experts: Option<Exl3Lane<'a>>,
    /// Physical layers whose experts are on the card.
    pub onboard: BTreeSet<usize>,
    combine: FusedCombine<'a>,
    pub spark: Option<SparkLink<'a>>,
    /// The programs of an encoded LM head. One in BF16 needs none.
    head: Option<CoreHead<'a>>,
    pub drafter: Option<Drafter<'a>>,
    requests: u64,
}

impl<'a> Host<'a> {
    pub fn new(programs: &'a Programs<'a>, engine: &Engine<'a>, card: &DenseCard, logit_rows: usize, experts: Option<Exl3Tp2<'a>>,
        spark: Option<SparkLink<'a>>) -> Result<Self> {
        let stream: &Rc<Stream<'a>> = &engine.stream;
        let onboard = experts.iter().flat_map(|experts| experts.layers().iter().copied()).collect::<BTreeSet<_>>();
        let missing = engine.schedule.layers.iter().find(|layer| layer.routed && !onboard.contains(&layer.physical));
        if let Some(layer) = missing.filter(|_| spark.is_none()) { bail!("nobody has the experts of GLM-5.4's layer {}", layer.physical); }
        let head = match engine.weights.head()? {
            Loaded::Bf16(_) => None,
            Loaded::Encoded(weights) => Some(CoreHead::new(programs, weights, logit_rows, stream.device, stream.raw,
                card.head_scratch.as_ref().context("GLM-5.4's plan has no scratch for its LM head")?, Tag::workspace("glm54/head"))?),
        };
        Ok(Self {
            experts: experts.map(|experts| Exl3Lane::new(experts, stream)),
            combine: stream.device.run(|| FusedCombine::new(stream.device.library, ExchangeDtype::Bf16))?,
            onboard, spark, head, drafter: None, requests: 0,
        })
    }

    pub fn on_card(&self, physical: usize) -> bool { self.onboard.contains(&physical) }

    /// Logits of `rows` rows after the final norm, on the engine's stream.
    fn project(&self, engine: &Engine<'a>, input: Buffer, logits: Buffer, rows: usize, stream: *mut c_void) -> Result<()> {
        match (engine.weights.head()?, &self.head) {
            (Loaded::Encoded(weights), Some(head)) => head.launch(weights, input, logits, rows, stream),
            // In FP32 and row by row, so a row's logits do not depend on how many others there are.
            // SAFETY: live buffers of this device with `rows` rows, checked by the callers' views.
            (Loaded::Bf16(weight), None) => unsafe {
                engine.stream.device.library.vocab_head_rows(input.ptr, weight.ptr, logits.ptr.cast(), rows, engine.cfg.hidden,
                    engine.cfg.vocab_size, stream)
            },
            _ => bail!("GLM-5.4's LM head and its programs differ"),
        }
    }

    /// The head for the drafter's rows.
    pub fn target_head<'h>(&'h self, engine: &'h Engine<'a>) -> TargetHead<'h> {
        let device_id = engine.stream.device.id;
        TargetHead::Launch(Box::new(move |input, logits, rows, stream| {
            let buffer = |ptr, bytes| Buffer { ptr, bytes, device_id, flags: 0 };
            self.project(engine, buffer(input.cast_mut(), rows * engine.cfg.hidden * 2),
                buffer(logits.cast(), rows * engine.cfg.vocab_size * 4), rows, stream)
        }))
    }
}

/// The request to the Sparks for `rows` rows, whose routes and FP8 rows the transport has copied.
fn request(cfg: &GlmLoopConfig, id: u64, layer: usize, rows: usize, kind: ExpertV2SourceKind,
    routes: Vec<cuteafd_transport::ExpertProtocolV2RouteEntry>, wire: impl Into<bytes::Bytes>) -> Result<ExpertProtocolV2Request> {
    let topk = u32::try_from(cfg.topk)?;
    let descriptors = (0..u32::try_from(rows)?).map(|row| ExpertProtocolV2RowDescriptor {
        row_id: row.into(), source_kind: kind, source_request_id: 1, token_position: row.into(), route_offset: row * topk, route_count: topk,
    }).collect();
    let mut request = ExpertProtocolV2Request::new_bytes(id, 1, u32::try_from(layer)?, u32::try_from(cfg.hidden)?,
        ExpertV2Dtype::Fp8E4m3Ue8m0K32, descriptors, routes, wire.into())?;
    request.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
    Ok(request)
}

/// One step or unit on the engine, with the host's side of it.
pub struct Call<'c, 'a> {
    pub engine: &'c Engine<'a>,
    pub host: &'c mut Host<'a>,
    pub job: &'c mut Job,
}

impl StepHost for Call<'_, '_> {
    fn embed(&mut self, hidden: Buffer, rows: usize, wave: usize, stream: *mut c_void) -> Result<()> {
        let (engine, job) = (self.engine, &*self.job);
        ensure!(job.tokens.len() == rows, "{} tokens for {rows} rows", job.tokens.len());
        engine.weights.embedding().embed(&job.tokens, engine.wave_buffer(wave, "ids")?, 1, hidden, stream)?;
        // Nothing of the first layer has run yet, so the place of its FFN output is free.
        still::inject(&engine.stream, &job.media, engine.wave_buffer(wave, "delta")?, engine.wave_buffer(wave, "select")?, hidden,
            rows, engine.cfg.hidden)
    }

    fn send(&mut self, call: ExpertCall, stream: *mut c_void) -> Result<()> {
        if self.host.on_card(call.physical) { return Ok(()); }
        let (cfg, job) = (self.engine.cfg.clone(), &mut *self.job);
        ensure!(job.sent.is_none(), "GLM-5.4's step already waits for experts");
        let kind = if job.decode { ExpertV2SourceKind::Decode } else { ExpertV2SourceKind::Prefill };
        self.host.requests += 1;
        let (id, rows, layer) = (self.host.requests, call.rows, call.physical);
        let combined = job.origins.as_ref().map_or_else(|| single_reply_eligible(rows, kind), |origins| origins.combined_reply_eligible());
        let origins = job.origins.clone();
        let waves = self.host.spark.as_mut().context("GLM-5.4 has no Sparks")?.exchange()?;
        let layout = RouteStaging::new(rows, cfg.topk, cfg.hidden + cfg.hidden / 32)?;
        // SAFETY: the three buffers hold this call's rows in stream order, and are copied before later work on the
        // stream writes them again.
        job.sent = Some(unsafe {
            waves.send(rows, waves.compact_payload(rows), layout, [call.route_ids, call.route_weights, call.input], stream, combined,
                Box::new(move |routes, wire| {
                    let mut request = request(&cfg, id, layer, rows, kind, routes, wire)?;
                    if let Some(origins) = origins { origins.apply(&mut request)?; }
                    Ok(request)
                }))?
        });
        Ok(())
    }

    fn land(&mut self, call: ExpertCall, stream: *mut c_void) -> Result<()> {
        let (rows, hidden) = (call.rows, self.engine.cfg.hidden);
        if self.host.on_card(call.physical) {
            let experts = self.host.experts.as_mut().context("GLM-5.4 has no experts on the card")?;
            let phase = if self.job.decode { UsagePhase::Decode } else { UsagePhase::Prefill };
            // SAFETY: the rows and routes were written on this stream, and nothing else uses the experts' output. The
            // sum is rounded to BF16 once, as the Sparks' replies are.
            return unsafe {
                experts.enqueue_phase(phase, call.physical, rows, ExpertInput::Fp8K32(call.input.ptr),
                    Routes { ids: call.route_ids.ptr, weights: call.route_weights.ptr }, stream, &mut || ())?;
                self.host.combine.partial(experts.output().cast(), call.shared.ptr.cast(), call.delta.ptr, rows, hidden, stream)
            };
        }
        let ticket = self.job.sent.take().context("no GLM-5.4 experts were sent")?;
        ensure!(ticket.rows() == rows, "experts of {} rows land in a step of {rows}", ticket.rows());
        let slot = ticket.slot();
        let waves = self.host.spark.as_mut().context("GLM-5.4 has no Sparks")?.exchange()?;
        waves.land(ticket, stream)?;
        // SAFETY: the reply has landed on this stream, and both buffers hold `rows` rows.
        unsafe { waves.reduce(slot, call.shared.ptr.cast(), call.delta.ptr.cast(), rows, stream) }
    }

    fn tap(&mut self, boundary: usize, hidden: Buffer, _: usize, _: *mut c_void) -> Result<()> {
        let drafter = self.host.drafter.as_ref().context("a tap without a drafter")?;
        self.job.taps.iter().try_for_each(|tap| drafter.tap(boundary, hidden.ptr, tap.first, tap.rows, tap.to))
    }

    fn head(&mut self, input: Buffer, _: usize, stream: *mut c_void) -> Result<()> {
        let (hidden, vocab) = (self.engine.cfg.hidden * 2, self.engine.cfg.vocab_size * 4);
        let logits = self.engine.logits()?;
        for head in &self.job.heads {
            self.host.project(self.engine, view(input, head.first * hidden, head.rows * hidden)?,
                view(logits, head.to * vocab, head.rows * vocab)?, head.rows, stream)?;
        }
        Ok(())
    }
}
