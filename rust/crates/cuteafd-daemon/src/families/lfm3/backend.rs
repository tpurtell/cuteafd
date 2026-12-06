//! Target-only backend for the common request, sampling, scoring and prefix scheduler.
use super::{
    batch::{Placement as Address, Tables},
    engine::Engine,
    prefix::{Placement, Prefix},
    storage::Plane,
};
use crate::shared::{
    decode_graph::device::Cycle,
    memory::device::Allocation,
    prefill_packing::{Limits, MemberOutcome, PackingMode},
    prefill_pipeline::UnitSegment,
    prefix::{view, CudaCopyEngine, PrefixArgs, Toggle},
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
use cuteafd_core::memory_layout::Tag;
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

struct RecurrentBackup<'a> {
    memory: Allocation<'a>,
    bytes_per_slot: usize,
}
pub struct Runtime<'a> {
    pub engine: Engine<'a>,
    decode_rows: usize,
    served_context: usize,
    host: Option<cuteafd_hostcache::config::Config>,
    profile: RefCell<[f64; 2]>,
    backups: Vec<RecurrentBackup<'a>>,
    pending: RefCell<Vec<Placement>>,
    packing: PackingMode,
}
impl<'a> Runtime<'a> {
    /// History proposals use only target tokens. Prior conv bytes are saved;
    /// ring slack already protects the committed window against one append.
    pub fn new(
        engine: Engine<'a>,
        decode_rows: usize,
        served_context: usize,
        host: Option<cuteafd_hostcache::config::Config>,
        history: bool,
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
        let mut backups = Vec::new();
        if history {
            for rank in &engine.ranks {
                let per = rank
                    .cache
                    .layout
                    .layers
                    .iter()
                    .filter_map(|p| match p {
                        Plane::Conv { bytes, .. } => Some(*bytes),
                        _ => None,
                    })
                    .sum::<usize>();
                let bytes = per
                    .checked_mul(rank.cache.layout.slots)
                    .context("LFM3 verify-state capacity overflow")?;
                backups.push(RecurrentBackup {
                    memory: Allocation::new(
                        rank.stream.device,
                        bytes,
                        Tag::workspace("lfm3/verify-conv"),
                    )?,
                    bytes_per_slot: per,
                });
            }
        }
        Ok(Self {
            engine,
            decode_rows,
            served_context,
            host,
            profile: RefCell::new([0.0; 2]),
            backups,
            pending: RefCell::default(),
            packing,
        })
    }

    fn recurrent(&self, placements: &[Placement], capture: bool) -> Result<()> {
        ensure!(
            self.backups.len() == self.engine.ranks.len(),
            "LFM3 history verification lacks a retained convolution workspace"
        );
        for (rank, backup) in self.engine.ranks.iter().zip(&self.backups) {
            rank.stream.device.run(|| {
                for seq in placements {
                    ensure!(
                        seq.slot < rank.cache.layout.slots,
                        "invalid LFM3 proposal slot"
                    );
                    let mut to = seq.slot * backup.bytes_per_slot;
                    for plane in &rank.cache.layout.layers {
                        if let Plane::Conv { start, bytes, .. } = *plane {
                            let live =
                                view(rank.cache.live.buffer, start + seq.slot * bytes, bytes)?;
                            let saved = view(backup.memory.buffer, to, bytes)?;
                            let (dst, src) = if capture {
                                (saved, live)
                            } else {
                                (live, saved)
                            };
                            // SAFETY: distinct admitted backings on the stream's own GPU survive every proposal.
                            unsafe {
                                rank.stream.device.library.copy_d2d_async(
                                    dst,
                                    src,
                                    bytes,
                                    rank.stream.raw,
                                )?
                            };
                            to += bytes;
                        }
                    }
                }
                Ok(())
            })?;
        }
        Ok(())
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
    fn verify(
        &self,
        members: &mut [(&mut Placement, &[u32])],
        speculative: bool,
        pool: &RefPagePool,
        cycle: Option<Cycle>,
    ) -> Result<Option<DeviceLogits>> {
        ensure!(
            self.pending.borrow().is_empty(),
            "LFM3 verify must retire its previous proposal"
        );
        if speculative {
            let snapshots = members
                .iter()
                .map(|(p, _)| (**p).clone())
                .collect::<Vec<_>>();
            self.recurrent(&snapshots, true)?;
            *self.pending.borrow_mut() = snapshots;
        }
        let raw_count: usize = members.iter().map(|(_, i)| i.len()).sum();
        let padded_rows = if cycle.is_some() {
            self.verify_bucket_rows(raw_count, speculative)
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
        let phase = if speculative { "verify" } else { "decode" };
        let buffer = self.engine.verify_and_head(
            &tables,
            &tokens,
            &segments,
            0..padded_rows,
            padded_rows,
            cycle,
            phase,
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
        if !speculative {
            for (p, tokens) in members {
                p.len += tokens.len()
            }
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
        self.engine.require_live()?;
        let mut pending = self.pending.borrow_mut();
        if !pending.is_empty() {
            self.recurrent(&pending, false)?;
            pending.clear();
        }
        Ok(())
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
        self.verify(
            s,
            speculative,
            pool,
            Some(if speculative {
                Cycle::Verify
            } else {
                Cycle::Decode
            }),
        )
    }
    fn score_device(
        &self,
        s: &mut [(&mut Placement, &[u32])],
        pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        self.verify(s, false, pool, None)
    }
    fn verify_bucket_rows(&self, rows: usize, _: bool) -> usize {
        bucket_rows(rows, self.decode_rows)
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
    fn accept(
        &self,
        v: &mut [scheduler::Verified<'_, Placement, TargetOnly, ()>],
        speculative: bool,
    ) -> Result<()> {
        if !speculative {
            return Ok(());
        }
        let mut saved = self.pending.borrow_mut();
        ensure!(v.len() == saved.len(), "unmatched LFM3 proposal count");
        let mut rollback = Vec::new();
        let mut replay = Vec::new();
        for (s, p) in v.iter().zip(saved.iter()) {
            let keep = s.kept.map_or(0, |(n, _)| n);
            ensure!(
                s.placement.slot == p.slot && s.start == p.len && keep <= s.rows.len(),
                "LFM3 proposal frontier mismatch"
            );
            if keep < s.rows.len() {
                rollback.push(p.clone());
                if keep > 0 {
                    replay.push((p, &s.rows[..keep]));
                }
            }
        }
        if !rollback.is_empty() {
            self.recurrent(&rollback, false)?;
        }
        if !replay.is_empty() {
            let replay_rows: usize = replay.iter().map(|(_, t)| t.len()).sum();
            let (_, segments, tables, padded_tokens) =
                self.packed(&replay, None, true, replay_rows, None)?;
            self.engine
                .forward_mode(&tables, &padded_tokens, &segments, None)?;
        }
        for (s, p) in v.iter_mut().zip(saved.iter()) {
            s.placement.len = p.len + s.kept.map_or(0, |(n, _)| n);
        }
        saved.clear();
        Ok(())
    }

    fn cancel(&self, placement: &Placement) -> Result<()> {
        let mut pending = self.pending.borrow_mut();
        if let Some(index) = pending.iter().position(|p| p.slot == placement.slot) {
            self.recurrent(std::slice::from_ref(&pending[index]), false)?;
            pending.swap_remove(index);
        }
        Ok(())
    }
}

/// Verify rows one sequence contributes to a decode step, anchor included.
/// LFM3 has no drafter (`Drafts::None`), so the scheduler verifies one row per
/// sequence; graph prewarm keys single-segment (stride-zero) tables on it.
pub(crate) const VERIFY_ROWS_PER_SEQUENCE: usize = 1;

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
