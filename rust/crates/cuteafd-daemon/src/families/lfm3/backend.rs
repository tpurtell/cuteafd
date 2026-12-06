//! Target-only backend for the common request, sampling, scoring and prefix scheduler.
use super::{
    batch::{Placement as Address, Tables},
    engine::Engine,
    prefix::{Placement, Prefix},
};
use crate::shared::{
    decode_graph::device::Cycle,
    prefill_packing::{Limits, MemberOutcome, PackingMode},
    prefill_pipeline::UnitSegment,
    prefix::{CudaCopyEngine, PrefixArgs, Toggle},
    probe,
    qwen::{
        scheduler::{self, Backend},
        Encoder,
    },
    speculation_trace::Deferred,
    token_io::{DeviceLogits, TokenSelector},
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_api::openai::NativeRequest;
use cuteafd_engine::{
    media::{EmbeddingCache, EncodeJob, MediaKeys, RequestMedia},
    prefix::{PrefixCache, PrefixConfig, PrefixFamily, RefPagePool},
};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use std::{cell::RefCell, collections::HashSet, path::Path, rc::Rc};

#[derive(Default)]
pub struct TargetOnly;
impl scheduler::DraftState for TargetOnly {
    fn pending_rows(&self) -> usize {
        0
    }
    fn close(&mut self, _: u32) {}
}

pub struct Runtime<'a> {
    pub engine: Engine<'a>,
    decode_rows: usize,
    served_context: usize,
    host: Option<cuteafd_hostcache::config::Config>,
    profile: RefCell<[f64; 2]>,
    packing: PackingMode,
}
impl<'a> Runtime<'a> {
    pub fn new(
        engine: Engine<'a>,
        decode_rows: usize,
        served_context: usize,
        host: Option<cuteafd_hostcache::config::Config>,
        packing: PackingMode,
    ) -> Result<Self> {
        ensure!(
            decode_rows > 0
                && engine
                    .ranks
                    .iter()
                    .all(|r| decode_rows <= r.work.capacity && decode_rows <= r.work.head_rows),
            "LFM3 decode head capacity"
        );
        ensure!(
            served_context > 0 && served_context <= engine.ranks[0].work.context,
            "LFM3 served context differs from admission"
        );
        Ok(Self {
            engine,
            decode_rows,
            served_context,
            host,
            profile: RefCell::new([0.0; 2]),
            packing,
        })
    }

    fn packed(
        &self,
        members: &[(&Placement, &[u32])],
        pool: Option<&RefPagePool>,
        for_decode: bool,
        padded_rows: usize,
        cycle: Option<Cycle>,
    ) -> Result<(usize, Vec<UnitSegment>, Tables, Vec<u32>)> {
        let base = &self.engine.ranks[0];
        let cap = &base.cache.layout;
        let mut segments = Vec::with_capacity(members.len());
        let mut tokens = Vec::new();
        let mut written = HashSet::new();
        for (id, (p, input)) in members.iter().enumerate() {
            let start = tokens.len();
            let end = p
                .len
                .checked_add(input.len())
                .context("LFM3 sequence overflow")?;
            ensure!(
                !input.is_empty() && end <= self.served_context,
                "invalid LFM3 append"
            );
            let writes = p
                .pages
                .get(p.len / 64..end.div_ceil(64))
                .context("LFM3 append lacks pages")?;
            for &page in writes {
                ensure!(
                    (page as usize) < cap.pages && written.insert(page),
                    "LFM3 writes overlap across packed members"
                );
                if let Some(pool) = pool {
                    ensure!(
                        (page as usize) < pool.capacity() && pool.refs(page) == 1,
                        "LFM3 append needs private writable pages"
                    )
                }
            }
            tokens.extend_from_slice(input);
            segments.push(UnitSegment {
                sequence: id,
                rows: start..tokens.len(),
                tokens: p.len..end,
                prompt_end: false,
                snapshot: false,
                head: false,
            });
        }
        let count = tokens.len();
        ensure!(padded_rows >= count, "LFM3 padded rows below live token count");
        if padded_rows > count {
            tokens.resize(padded_rows, 0);
        }
        let mut tables = Tables::new(
            &segments,
            padded_rows,
            base.work.context,
            cap.ring,
            cap.pages,
            cap.slots,
            |id| {
                Ok(Address {
                    slot: members[id].0.slot,
                    pages: &members[id].0.pages,
                })
            },
        )?;
        tables.decode = for_decode;
        if for_decode || cycle.is_some() {
            tables.decode_stride(cap.pages, base.work.context)?;
        }
        Ok((count, segments, tables, tokens))
    }
    fn head(&self, range: std::ops::Range<usize>, live: usize) -> Result<DeviceLogits> {
        let rows = range.len();
        Ok(self.head_logits(self.engine.head(range, live)?, rows))
    }
    fn head_logits(&self, buffer: CuteafdDeviceBuffer, rows: usize) -> DeviceLogits {
        DeviceLogits {
            ptr: buffer.ptr,
            rows,
            vocab: 128000,
            stride: 128000,
            stream: self.engine.ranks[0].stream.raw,
            greedy: None,
        }
    }
    /// One target row per sequence: LFM3 has no drafter (`Drafts::None`).
    fn verify(
        &self,
        members: &mut [(&mut Placement, &[u32])],
        pool: &RefPagePool,
        cycle: Option<Cycle>,
    ) -> Result<Option<DeviceLogits>> {
        let raw_count: usize = members.iter().map(|(_, i)| i.len()).sum();
        let padded_rows = if cycle.is_some() {
            self.verify_bucket_rows(raw_count, false)
        } else {
            raw_count
        };
        let (count, segments, tables, tokens) = self.packed(
            &members.iter().map(|(p, i)| (&**p, *i)).collect::<Vec<_>>(),
            Some(pool),
            true,
            padded_rows,
            cycle,
        )?;
        let buffer = self.engine.verify_and_head(
            &tables,
            &tokens,
            &segments,
            0..padded_rows,
            padded_rows,
            cycle,
            "decode",
            members.len(),
            count,
        )?;
        let logits = DeviceLogits {
            ptr: buffer.ptr,
            rows: count,
            vocab: 128000,
            stride: 128000,
            stream: self.engine.ranks[0].stream.raw,
            greedy: None,
        };
        for (p, tokens) in members {
            p.len += tokens.len()
        }
        Ok(Some(logits))
    }
}

impl<'a> Backend<'a> for Runtime<'a> {
    type Placement = Placement;
    type Draft = TargetOnly;
    type History = ();
    type Coordinates = ();
    type Encoder = Encoder;
    type Meta = ();
    type Prefix = Prefix<'a>;
    fn geometry(&self) -> scheduler::Geometry {
        let r = &self.engine.ranks[0];
        scheduler::Geometry {
            family: "lfm3",
            vocab_size: 128000,
            max_context: self.served_context,
            slots: r.cache.layout.slots,
            prefill_rows: r.work.capacity,
            decode_rows: self.decode_rows,
        }
    }
    fn library(&self) -> &'a NativeLibrary {
        self.engine.ranks[0].stream.device.library
    }
    fn selector_ready(&self, selector: &mut TokenSelector<'a>) -> Result<()> {
        selector.reserve_sampler()
    }
    fn profile(&self) -> &RefCell<[f64; 2]> {
        &self.profile
    }
    fn prefix_cache(
        &self,
        args: &PrefixArgs,
        _lanes: usize,
    ) -> Result<(Self::Prefix, PrefixCache<CudaCopyEngine<'a>>)> {
        ensure!(
            args.prefix_partial == Toggle::Off,
            "LFM3 convolution requires exact prefix marks"
        );
        let family = self.engine.prefix()?;
        let layout = family.layout();
        let host = self
            .host
            .clone()
            .map(|config| {
                let owners = self
                    .engine
                    .ranks
                    .iter()
                    .flat_map(|r| {
                        std::iter::once(r.cache.paged.clone())
                            .chain(r.cache.marks.iter().map(Rc::clone))
                    })
                    .collect();
                CudaCopyEngine::registered_owned(self.library(), owners).map(|copy| (config, copy))
            })
            .transpose()?;
        let conf = PrefixConfig {
            entries: args.prefix_cache_entries,
            mark_slots: self.engine.ranks[0].cache.mark_slots,
            keep_logits: true,
            min_tokens: args.prefix_cache_min_tokens,
        };
        Ok((family, PrefixCache::new(layout, conf, host)?))
    }
    fn prepare(
        &self,
        job: NativeRequest,
        tokens: Vec<u32>,
    ) -> Result<(scheduler::Prompt, RequestMedia, Vec<EncodeJob>)> {
        ensure!(job.media.is_empty(), "LFM3 checkpoint accepts text");
        let keys = MediaKeys::new(&tokens, 128000, &[])?;
        let media = RequestMedia::new(Vec::new(), 2048, tokens.len())?;
        Ok((scheduler::Prompt { job, tokens, keys }, media, Vec::new()))
    }
    fn probe_features(
        &self,
        _: &scheduler::Prompt,
        media: &mut RequestMedia,
        _: &mut EmbeddingCache,
        _: &Path,
    ) -> Result<()> {
        ensure!(media.spans().is_empty(), "LFM3 has no media embeddings");
        Ok(())
    }
    fn coordinates(&self, _: &[u32], _: &NativeRequest, _: &RequestMedia) -> Result<()> {
        Ok(())
    }
    fn placement(&self, pages: Vec<u32>, slot: i32) -> Placement {
        Placement {
            pages,
            slot: slot as usize,
            len: 0,
        }
    }
    fn bind_request(
        &self,
        p: &mut Placement,
        _: (),
        _: RequestMedia,
        _: &[u32],
        resume: usize,
    ) -> Result<()> {
        ensure!(p.len == resume, "LFM3 restored frontier mismatch");
        Ok(())
    }
    fn history(&self, _: &Placement) {}
    fn require_live(&self) -> Result<()> {
        self.engine.require_live()
    }
    fn log_table_stats(&self, _: &str) {}
    fn prefill_device(
        &self,
        p: &mut Placement,
        tokens: &[u32],
        logit_rows: usize,
        pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        ensure!(
            logit_rows <= tokens.len(),
            "invalid LFM3 prefill logit range"
        );
        let (n, segments, tables, padded_tokens) =
            self.packed(&[(p, tokens)], Some(pool), false, tokens.len(), None)?;
        self.engine
            .forward_mode(&tables, &padded_tokens, &segments, None)?;
        let logits = (logit_rows > 0)
            .then(|| self.head(n - logit_rows..n, n))
            .transpose()?;
        p.len += n;
        Ok(logits)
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
        probe: &probe::ProbeRef,
        pool: &RefPagePool,
    ) -> Result<Option<probe::ScoreLogits>> {
        ensure!(
            logit_rows <= tokens.len(),
            "invalid LFM3 scored prefill range"
        );
        let (live, segments, tables, padded_tokens) =
            self.packed(&[(p, tokens)], Some(pool), false, tokens.len(), None)?;
        self.engine
            .forward_mode(&tables, &padded_tokens, &segments, None)?;
        p.len += live;
        if logit_rows == 0 {
            return Ok(None);
        }
        let first = live - logit_rows;
        let scoring = probe::ScoringRows {
            consumer: probe,
            position,
        };
        for span in probe::head_spans(logit_rows, self.engine.ranks[0].work.head_rows)? {
            let logits = self.head(first + span.start..first + span.end, live)?;
            scoring.record(self.library(), span.start, &logits)?;
        }
        Ok(Some(probe::ScoreLogits::Recorded))
    }

    /// LFM3 attests no packed-route cap: `exact` prefills each request alone.
    fn coordinator_packed_cap(&self) -> Result<Option<usize>> {
        Ok(self.packing.unattested_route_cap())
    }
    fn packed_limits(&self) -> Option<Limits> {
        let s = self.geometry();
        Some(Limits {
            rows: s.prefill_rows,
            chunk_rows: s.prefill_rows,
            max_context: s.max_context,
            taps: None,
        })
    }
    fn prefill_packed(
        &self,
        sequences: &mut [scheduler::PrefillSeq<'_, Placement, TargetOnly>],
        pool: &RefPagePool,
        on_logits: &mut dyn FnMut(usize, DeviceLogits) -> MemberOutcome,
    ) -> Result<Vec<Result<()>>> {
        ensure!(
            sequences
                .iter()
                .all(|s| s.start == s.placement.len && !s.neural),
            "invalid LFM3 packed member frontier or drafter"
        );
        let total_rows: usize = sequences.iter().map(|s| s.tokens.len()).sum();
        let (count, segments, tables, padded_tokens) = self.packed(
            &sequences
                .iter()
                .map(|s| (&*s.placement, s.tokens))
                .collect::<Vec<_>>(),
            Some(pool),
            false,
            total_rows,
            None,
        )?;
        let outcomes = self.engine.packed_prefill(
            &tables,
            &padded_tokens,
            &segments,
            count,
            |i, buffer| on_logits(i, self.head_logits(buffer, 1)),
        )?;
        for (s, span) in sequences.iter_mut().zip(&segments) {
            s.placement.len = span.tokens.end;
        }
        Ok(outcomes)
    }
    fn verify_device(
        &self,
        s: &mut [(&mut Placement, &[u32])],
        speculative: bool,
        pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        ensure!(!speculative, "LFM3 has no drafter to verify");
        self.verify(s, pool, Some(Cycle::Decode))
    }
    fn score_device(
        &self,
        s: &mut [(&mut Placement, &[u32])],
        pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        self.verify(s, pool, None)
    }
    fn verify_bucket_rows(&self, rows: usize, _: bool) -> usize {
        self.engine.step_rows(rows, self.decode_rows)
    }
    fn max_verify_rows_per_sequence(&self) -> Option<usize> {
        Some(VERIFY_ROWS_PER_SEQUENCE)
    }
    fn verify_attention_trace(&self, contexts: &[Vec<usize>], rows: usize) -> Deferred {
        let contexts = contexts.to_vec();
        Deferred::new(
            move || serde_json::json!({"kind":"lfm3_gqa","rows":rows,"contexts":contexts}),
        )
    }
    fn prefill_draft(
        &self,
        _: &Placement,
        _: usize,
        _: &[u32],
        _: Option<u32>,
        _: &mut TargetOnly,
    ) -> Result<()> {
        Ok(())
    }
    fn draft(
        &self,
        _: &mut [scheduler::DraftSeq<'_, Placement, TargetOnly>],
        _: &mut scheduler::DraftTiming,
        _: &mut TokenSelector<'_>,
    ) -> Result<Vec<Vec<u32>>> {
        bail!("the LFM3 target checkpoint contains no neural drafter")
    }
    /// Decode commits in `verify`; there is no proposal to roll back or replay.
    fn accept(
        &self,
        _: &mut [scheduler::Verified<'_, Placement, TargetOnly, ()>],
        _: bool,
    ) -> Result<()> {
        Ok(())
    }
}

/// Verify rows one sequence contributes to a decode step, anchor included.
/// LFM3 has no drafter (`Drafts::None`), so the scheduler verifies one row per
/// sequence; graph prewarm keys single-segment (stride-zero) tables on it.
pub(crate) const VERIFY_ROWS_PER_SEQUENCE: usize = 1;

/// The padded ladder `[1, 4, 16, 64]` an unbucketed (`auto`/`off`) graphed decode
/// step pads to; `on` pads to the zero-waste ladder instead (`live_rows::step_rows`).
pub(crate) fn bucket_rows(rows: usize, decode_rows: usize) -> usize {
    crate::shared::decode_graph::row_bucket(rows).min(decode_rows)
}

#[cfg(test)]
mod tests {
    use super::bucket_rows;

    #[test]
    fn verify_bucket_rows_quantizes_and_clamps_to_decode_budget() {
        for (rows, expected) in [
            (1, 1),
            (2, 4),
            (4, 4),
            (5, 16),
            (16, 16),
            (17, 64),
            (64, 64),
        ] {
            assert_eq!(bucket_rows(rows, 64), expected, "rows={rows}");
        }
        assert_eq!(bucket_rows(17, 32), 32);
    }
}
