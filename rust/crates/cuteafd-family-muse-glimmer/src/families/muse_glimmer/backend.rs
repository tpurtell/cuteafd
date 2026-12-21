//! Shared scheduler adapter. The scheduler owns LaneSet, sampling and
//! acceptance. The only mutable model frontier is Placement::len.
pub(super) use super::startup::worker;
use super::{
    engine::{Engine, StepRow},
    graphs::Key,
    prefix::{Placement, Prefix},
};
use crate::shared::{
    bms_seal::{BmsPageSealer, BmsSeal, SealSite},
    decode_graph::device::Cycle,
    prefill_packing::{self, Limits, MemberOutcome, PackingMode},
    prefill_pipeline::{self, FfnRoute, PrefillHooks, Unit, UnitSegment},
    prefix::{HostCopyEngine, PrefixArgs, Toggle},
    qwen::{
        scheduler::{self, Backend},
        Encoder,
    },
    token_io::{DeviceLogits, TokenSelector},
};
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::NativeRequest;
use cuteafd_engine::{
    media::{EmbeddingCache, EncodeJob, RequestMedia},
    prefix::{PrefixCache, PrefixConfig, PrefixFamily, RefPagePool},
};
use cuteafd_ffi::NativeLibrary;
use std::{cell::RefCell, path::Path};

/// Snapshot-specific prompt processing, before the scheduler starts the
/// shared image encoder or probes its embedding cache.
pub trait Media {
    fn prepare(
        &self,
        job: NativeRequest,
        tokens: Vec<u32>,
        cfg: &cuteafd_loader_muse_glimmer::families::muse_glimmer::Config,
        context: usize,
    ) -> Result<(scheduler::Prompt, RequestMedia, Vec<EncodeJob>)>;
    fn validate(&self, tokens: &[u32], media: &RequestMedia) -> Result<()>;
}

pub struct Glimmer<'a, M> {
    engine: RefCell<Engine<'a>>,
    profile: RefCell<[f64; 2]>,
    media: M,
    marks: usize,
    context: usize,
    prefill: usize,
    packing: PackingMode,
}

impl<'a, M> Glimmer<'a, M> {
    pub fn new(
        engine: Engine<'a>,
        media: M,
        marks: usize,
        context: usize,
        prefill: usize,
        packing: PackingMode,
    ) -> Self {
        Self {
            engine: RefCell::new(engine),
            media,
            marks,
            context,
            prefill,
            packing,
            profile: RefCell::default(),
        }
    }

    pub(super) fn finish_and_observe(&self) -> Result<()> {
        self.engine.borrow().finish()
    }

    pub(super) fn require_decode_graphs_resident(&self) -> Result<usize> {
        self.engine.borrow().require_decode_graphs_resident()
    }
    fn step(
        &self,
        sequences: &mut [(&mut Placement, &[u32])],
        cycle: Cycle,
        pool: &RefPagePool,
        logit_rows: usize,
        segments: Vec<UnitSegment>,
    ) -> Result<Option<DeviceLogits>> {
        let mut engine = self.engine.borrow_mut();
        let vocab = engine.config().vocab_size;
        let prefill = matches!(cycle, Cycle::Prefill);
        if !prefill && engine.ranks()[0].kv.layout.open_page.is_some() {
            ensure!(
                sequences.iter().all(|(p, t)| p.len % 64 + t.len() <= 64),
                "Glimmer BMS verify crossed its open page"
            );
        }
        let mut rows = Vec::new();
        for (placement, tokens) in sequences.iter() {
            rows.extend(step_rows(
                placement,
                tokens,
                pool,
                engine.config().hidden_size,
            )?);
        }
        let count = rows.len();
        if prefill {
            ensure!(
                count <= self.prefill,
                "Glimmer scheduler must chunk prefill to Geometry::prefill_rows (got {count}, admitted {})",
                self.prefill
            );
        } else {
            ensure!(count <= engine.width(), "Glimmer decode exceeds lane width");
        }
        ensure!(
            count > 0 && logit_rows <= count.min(engine.width()),
            "invalid Glimmer step geometry"
        );
        if prefill {
            let mut unit = Unit::single(0..count, engine.layers());
            unit.segments = segments;
            let heads = if !unit.segments.is_empty() {
                ensure!(
                    logit_rows == unit.segments.len(),
                    "packed Glimmer head count"
                );
                unit.segments.iter().map(|s| s.rows.end - 1).collect()
            } else {
                (count - logit_rows..count).collect::<Vec<_>>()
            };
            let mut hooks = Prefill {
                engine: &mut engine,
                rows: &rows,
                heads: &heads,
            };
            prefill_pipeline::run_prefill_units(&mut hooks, &[unit], 1)?;
        } else {
            // SAFETY: the scheduler reserved every page and slot. step_rows
            // checked write ownership, and prior copies join the lane stream.
            unsafe { engine.enqueue(&rows, cycle)? };
        }
        if !matches!(cycle, Cycle::Verify) {
            for (placement, tokens) in sequences {
                placement.len += tokens.len();
            }
        }
        Ok((logit_rows > 0).then(|| DeviceLogits {
            ptr: engine.logits().ptr.wrapping_byte_add(if prefill {
                0
            } else {
                (count - logit_rows) * vocab * 4
            }),
            rows: logit_rows,
            vocab,
            stride: vocab,
            stream: engine.ranks()[0].stream.raw,
            greedy: None,
        }))
    }
}

fn packed_segments(
    sequences: &[scheduler::PrefillSeq<'_, Placement, NoDraft>],
    limits: &Limits,
) -> Result<Vec<UnitSegment>> {
    let mut slots = std::collections::BTreeSet::new();
    ensure!(
        sequences
            .iter()
            .all(|s| !s.neural && s.start == s.placement.len && slots.insert(s.placement.slot)),
        "invalid Glimmer packed frontier"
    );
    let chunks = sequences
        .iter()
        .map(|s| (s.start, s.tokens.len()))
        .collect::<Vec<_>>();
    Ok(prefill_packing::plan(&chunks, limits)?
        .into_iter()
        .enumerate()
        .map(|(sequence, segment)| UnitSegment {
            sequence,
            rows: segment.first..segment.end_row(),
            tokens: segment.start..segment.start + segment.rows,
            prompt_end: sequences[sequence].next.is_none(),
            snapshot: false,
            head: true,
        })
        .collect())
}

fn step_rows<'p>(
    p: &'p Placement,
    tokens: &[u32],
    pool: &RefPagePool,
    hidden: usize,
) -> Result<Vec<StepRow<'p>>> {
    let mut rows = Vec::with_capacity(tokens.len());
    for (i, &token) in tokens.iter().enumerate() {
        let position = p.len.checked_add(i).context("Glimmer position overflow")?;
        let page = *p
            .pages
            .get(position / 64)
            .context("Glimmer append lacks a page")?;
        ensure!(
            (page as usize) < pool.capacity() && pool.refs(page) == 1,
            "Glimmer append requires a private tail page"
        );
        let mut feature = None;
        if let Some(m) = &p.media {
            for (j, span) in m.spans().iter().enumerate() {
                if position >= span.start
                    && position < span.checked_end().context("Glimmer media extent")?
                {
                    let at = (position - span.start) * 2 * hidden;
                    feature = Some(
                        m.span_features(j)
                            .and_then(|b| b.get(at..at + 2 * hidden))
                            .context("missing Glimmer media row")?,
                    );
                    break;
                }
            }
        }
        rows.push(StepRow {
            token,
            position,
            slot: p.slot,
            pages: &p.pages,
            media: feature,
        });
    }
    Ok(rows)
}

struct Prefill<'r, 'a> {
    heads: &'r [usize],
    engine: &'r mut Engine<'a>,
    rows: &'r [StepRow<'r>],
}
impl PrefillHooks for Prefill<'_, '_> {
    type Ticket = std::convert::Infallible;
    fn route(&self, _: usize) -> FfnRoute {
        FfnRoute::Local
    }
    fn begin_unit(&mut self, u: &Unit) -> Result<()> {
        for r in self.engine.ranks() {
            r.upload(&self.rows[u.rows.clone()], u.rows.len())?;
        }
        Ok(())
    }
    fn attention(&mut self, l: usize, _: &Unit) -> Result<()> {
        self.engine.dispatch(
            Key::Attention(l),
            Cycle::Prefill,
            false,
            self.rows,
            self.heads,
        )
    }
    fn local_ffn(&mut self, l: usize, _: &Unit) -> Result<()> {
        self.engine.dispatch(
            Key::FeedForward(l),
            Cycle::Prefill,
            false,
            self.rows,
            self.heads,
        )
    }
    fn send_experts(&mut self, _: usize, _: &Unit) -> Result<Self::Ticket> {
        anyhow::bail!("Glimmer has no routed layers")
    }
    fn land_experts(&mut self, _: usize, _: &Unit, t: Self::Ticket) -> Result<()> {
        match t {}
    }
    fn end_unit(&mut self, _: &Unit) -> Result<()> {
        if self.heads.is_empty() {
            return Ok(());
        }
        self.engine
            .dispatch(Key::Head, Cycle::Prefill, false, self.rows, self.heads)
    }
    fn commit_unit(&mut self, _: &Unit) -> Result<()> {
        Ok(())
    }
}

#[derive(Default)]
pub struct NoDraft;
impl scheduler::DraftState for NoDraft {
    fn pending_rows(&self) -> usize {
        0
    }
    fn close(&mut self, _: u32) {}
}

impl<M> BmsPageSealer for Glimmer<'_, M> {
    fn seal(&self, site: SealSite, seals: &[BmsSeal]) -> Result<()> {
        ensure!(
            site == SealSite::Commit,
            "Glimmer prefill seals inside attention"
        );
        self.engine.borrow().seal_committed(seals)
    }
}

impl<'a, M: Media> Backend<'a> for Glimmer<'a, M> {
    type Placement = Placement;
    type Draft = NoDraft;
    type History = ();
    type Coordinates = ();
    type Encoder = Encoder;
    type Meta = ();
    type Prefix = Prefix<'a>;

    fn bms_sealer(&self) -> Option<&dyn BmsPageSealer> {
        self.engine.borrow().ranks()[0]
            .kv
            .layout
            .open_page
            .map(|_| self as &dyn BmsPageSealer)
    }
    fn geometry(&self) -> scheduler::Geometry {
        let e = self.engine.borrow();
        scheduler::Geometry {
            family: "muse_glimmer",
            vocab_size: e.config().vocab_size,
            max_context: self.context,
            slots: e.ranks()[0].kv.slots,
            prefill_rows: self.prefill,
            decode_rows: e.width(),
        }
    }
    fn selector_ready(&self, selector: &mut TokenSelector<'a>) -> Result<()> {
        selector.reserve_sampler()
    }
    fn message_starts(&self) -> &[&str] {
        &[cuteafd_api::openai::chat::muse::START]
    }
    fn library(&self) -> &'a NativeLibrary {
        self.engine.borrow().ranks()[0].stream.device.library
    }
    fn profile(&self) -> &RefCell<[f64; 2]> {
        &self.profile
    }
    fn prefix_cache(
        &self,
        args: &PrefixArgs,
        lanes: usize,
    ) -> Result<(Self::Prefix, PrefixCache<HostCopyEngine<'a>, ()>)> {
        ensure!(
            args.prefix_partial == Toggle::Off,
            "Glimmer requires exact prefix restores"
        );
        let family = Prefix::new(std::slice::from_ref(&*self.engine.borrow()), self.marks)?;
        let layout = family.layout();
        let host = args
            .resolve_host_config(layout, self.geometry().max_context, lanes)?
            .map(|config| {
                HostCopyEngine::registered_owned(self.library(), family.snapshot_owners())
                    .map(|copy| (config, copy))
            })
            .transpose()?;
        let host_bytes = host.as_ref().map_or(0, |(c, _)| c.bytes);
        let config = PrefixConfig {
            entries: args.prefix_cache_entries,
            mark_slots: self.marks,
            keep_logits: true,
            min_tokens: args.prefix_cache_min_tokens,
        };
        let cache = PrefixCache::new(layout, config, host)?;
        let capacity = (layout.pages * layout.page_rows) as u64;
        cuteafd_bench::context::set_kv(
            capacity,
            Some(capacity),
            layout.pages as u64,
            &family.record_format().to_string(),
            host_bytes,
        );
        Ok((family, cache))
    }
    fn prepare(
        &self,
        job: NativeRequest,
        tokens: Vec<u32>,
    ) -> Result<(scheduler::Prompt, RequestMedia, Vec<EncodeJob>)> {
        self.media
            .prepare(job, tokens, self.engine.borrow().config(), self.context)
    }
    fn probe_features(
        &self,
        prompt: &scheduler::Prompt,
        media: &mut RequestMedia,
        _: &mut EmbeddingCache,
        _: &Path,
    ) -> Result<()> {
        self.media.validate(&prompt.tokens, media)
    }
    fn coordinates(&self, tokens: &[u32], _: &NativeRequest, media: &RequestMedia) -> Result<()> {
        self.media.validate(tokens, media)
    }
    fn placement(&self, pages: Vec<u32>, slot: i32) -> Placement {
        Placement {
            slot: slot as usize,
            pages,
            ..Default::default()
        }
    }
    fn bind_request(
        &self,
        p: &mut Placement,
        _: (),
        media: RequestMedia,
        tokens: &[u32],
        resume: usize,
    ) -> Result<()> {
        self.media.validate(tokens, &media)?;
        ensure!(
            resume <= tokens.len() && p.len == resume,
            "invalid Glimmer resume frontier"
        );
        p.media = Some(media);
        Ok(())
    }
    fn history(&self, _: &Placement) {}
    fn require_live(&self) -> Result<()> {
        // Media handoffs can occur between scheduler loop checks.
        self.library().check_peer_wait_timeout()
    }
    fn prefill_device(
        &self,
        p: &mut Placement,
        tokens: &[u32],
        logit_rows: usize,
        pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        ensure!(logit_rows <= tokens.len(), "invalid Glimmer logits tail");
        if tokens.is_empty() {
            return Ok(None);
        }
        self.step(
            &mut [(p, tokens)],
            Cycle::Prefill,
            pool,
            logit_rows,
            Vec::new(),
        )
    }
    fn coordinator_packed_cap(&self) -> Result<Option<usize>> {
        Ok(self.packing.unattested_route_cap())
    }
    fn packed_limits(&self) -> Option<Limits> {
        Some(Limits {
            rows: self.prefill,
            chunk_rows: self.prefill,
            max_context: self.context,
            taps: None,
        })
    }
    fn prefill_packed(
        &self,
        sequences: &mut [scheduler::PrefillSeq<'_, Placement, NoDraft>],
        pool: &RefPagePool,
        on_logits: &mut dyn FnMut(usize, DeviceLogits) -> MemberOutcome,
    ) -> Result<Vec<Result<()>>> {
        let limits = self
            .checked_packed_limits()?
            .context("Glimmer packing disabled")?;
        let segments = packed_segments(sequences, &limits)?;
        let members = sequences.len();
        let mut inputs = sequences
            .iter_mut()
            .map(|s| (&mut *s.placement, s.tokens))
            .collect::<Vec<_>>();
        let logits = self
            .step(&mut inputs, Cycle::Prefill, pool, members, segments)?
            .context("missing Glimmer packed logits")?;
        prefill_packing::finish_members(
            members,
            |i| {
                Ok(DeviceLogits {
                    ptr: logits.ptr.wrapping_byte_add(i * logits.stride * 4),
                    rows: 1,
                    ..logits
                })
            },
            on_logits,
        )
    }
    fn streamed_prefill_scoring(&self) -> bool {
        true
    }
    fn prefill_scoring(
        &self,
        p: &mut Placement,
        tokens: &[u32],
        logit_rows: usize,
        position: usize,
        probe: &crate::shared::probe::ProbeRef,
        pool: &RefPagePool,
    ) -> Result<Option<crate::shared::probe::ScoreLogits>> {
        use crate::shared::probe::{ScoreLogits, ScoringRows};
        if logit_rows <= 1 {
            return Ok(self
                .prefill_device(p, tokens, logit_rows, pool)?
                .map(ScoreLogits::Device));
        }
        let from = tokens
            .len()
            .checked_sub(logit_rows)
            .context("Glimmer scoring extent")?;
        self.prefill_device(p, &tokens[..from], 0, pool)?;
        let width = self.engine.borrow().width().min(self.prefill);
        for (i, strip) in tokens[from..].chunks(width).enumerate() {
            let logits = self
                .step(
                    &mut [(p, strip)],
                    Cycle::Prefill,
                    pool,
                    strip.len(),
                    Vec::new(),
                )?
                .context("missing scoring rows")?;
            ScoringRows {
                consumer: probe,
                position,
            }
            .record(self.library(), i * width, &logits)?;
        }
        Ok(Some(ScoreLogits::Recorded))
    }
    fn verify_device(
        &self,
        sequences: &mut [(&mut Placement, &[u32])],
        speculative: bool,
        pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        let rows = sequences.iter().map(|(_, t)| t.len()).sum();
        self.step(
            sequences,
            if speculative {
                Cycle::Verify
            } else {
                Cycle::Decode
            },
            pool,
            rows,
            Vec::new(),
        )
    }
    fn score_device(
        &self,
        sequences: &mut [(&mut Placement, &[u32])],
        pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        let rows = sequences.iter().map(|(_, t)| t.len()).sum();
        self.step(sequences, Cycle::Other, pool, rows, Vec::new())
    }
    fn verify_bucket_rows(&self, _: usize, _: bool) -> usize {
        self.engine.borrow().width()
    }
    fn verify_attention_trace(
        &self,
        contexts: &[Vec<usize>],
        rows: usize,
    ) -> crate::shared::speculation_trace::Deferred {
        let contexts = contexts.to_vec();
        crate::shared::speculation_trace::Deferred::new(
            move || serde_json::json!({"kind":"glimmer_gqa_swa2048_full","rows":rows,"contexts":contexts}),
        )
    }
    fn prefill_draft(
        &self,
        _: &Placement,
        _: usize,
        _: &[u32],
        _: Option<u32>,
        _: &mut NoDraft,
    ) -> Result<()> {
        Ok(())
    }
    fn draft(
        &self,
        _: &mut [scheduler::DraftSeq<'_, Placement, NoDraft>],
        _: &mut scheduler::DraftTiming,
        _: &mut TokenSelector<'_>,
    ) -> Result<Vec<Vec<u32>>> {
        anyhow::bail!("Glimmer has no neural drafter")
    }
    fn accept(
        &self,
        verified: &mut [scheduler::Verified<'_, Placement, NoDraft, ()>],
        _: bool,
    ) -> Result<()> {
        for seq in verified {
            let keep = seq.kept.map_or(0, |(n, _)| n);
            ensure!(
                keep <= seq.rows.len(),
                "Glimmer accept beyond proposed rows"
            );
            seq.placement.len = seq.start + keep;
        }
        // The scheduler has consumed the rank-zero selection after the final peer join.
        self.engine.borrow().observe()
    }
}

impl Media for super::vision::Binding {
    fn prepare(
        &self,
        job: NativeRequest,
        tokens: Vec<u32>,
        cfg: &cuteafd_loader_muse_glimmer::families::muse_glimmer::Config,
        context: usize,
    ) -> Result<(scheduler::Prompt, RequestMedia, Vec<EncodeJob>)> {
        self.prepare(job, tokens, cfg.vocab_size, cfg.hidden_size, context)
    }
    fn validate(&self, tokens: &[u32], media: &RequestMedia) -> Result<()> {
        self.coordinates(tokens, media)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packed_unit_tracks_restored_frontiers_and_terminal_rows() -> Result<()> {
        let limits = Limits {
            rows: 4096,
            chunk_rows: 4096,
            max_context: 8192,
            taps: None,
        };
        let mut first = Placement {
            slot: 1,
            len: 63,
            ..Default::default()
        };
        let mut second = Placement {
            slot: 0,
            len: 2048,
            ..Default::default()
        };
        let (mut a, mut b) = (NoDraft, NoDraft);
        let seqs = [
            scheduler::PrefillSeq {
                placement: &mut first,
                tokens: &[1; 65],
                start: 63,
                next: Some(42),
                draft: &mut a,
                neural: false,
            },
            scheduler::PrefillSeq {
                placement: &mut second,
                tokens: &[2; 4031],
                start: 2048,
                next: None,
                draft: &mut b,
                neural: false,
            },
        ];
        let spans = packed_segments(&seqs, &limits)?;
        assert_eq!(spans[0].tokens, 63..128);
        assert_eq!(spans[1].tokens, 2048..6079);
        assert_eq!(spans[0].rows, 0..65);
        assert_eq!(spans[1].rows, 65..4096);
        assert!(!spans[0].prompt_end && spans[1].prompt_end);
        assert!(packed_segments(
            &seqs,
            &Limits {
                rows: 4095,
                ..limits
            }
        )
        .is_err());
        seqs[1].placement.slot = 1;
        assert!(packed_segments(&seqs, &limits).is_err());
        Ok(())
    }

    #[test]
    fn step_requires_writable_tail_and_preserves_full_shared_prefix() -> Result<()> {
        let mut pool = RefPagePool::new(4, 64);
        let pages = pool.alloc(2)?;
        let mut placement = Placement {
            slot: 0,
            pages: pages.clone(),
            len: 63,
            media: None,
        };
        let rows = step_rows(&placement, &[42, 7], &pool, 6656)?;
        assert_eq!(rows[1].position, 64);
        let _fork = pool.fork(&pages, 64, 2)?;
        assert!(step_rows(&placement, &[42], &pool, 6656).is_err());
        placement.len = 64;
        assert_eq!(step_rows(&placement, &[42], &pool, 6656)?[0].position, 64);
        Ok(())
    }
}
