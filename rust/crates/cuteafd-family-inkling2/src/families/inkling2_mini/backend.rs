//! Inkling 2 Mini adapter for the shared request scheduler (`Backend`).
use super::{
    cache::{MiniPrefix, Placement},
    engine::Execution,
};
use crate::shared::{
    prefix::{HostCopyEngine, PrefixArgs},
    prefill_packing::{Limits, MemberOutcome, PackingMode},
    prefill_pipeline::{Unit, UnitSegment},
    probe,
    qwen::scheduler::{self, Backend},
    token_io::{DeviceLogits, TokenSelector},
};
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::NativeRequest;
use cuteafd_engine::{
    media::{EmbeddingCache, EncodeJob, RequestMedia},
    prefix::{PrefixCache, PrefixConfig, PrefixFamily, RefPagePool},
};
use std::{cell::RefCell, collections::BTreeSet, path::Path};

const HIDDEN: usize = 2304;

fn check_writable(placement: &Placement, rows: usize, context: usize, pool: &RefPagePool) -> Result<()> {
    let end = placement
        .len
        .checked_add(rows)
        .context("Inkling 2 Mini append extent overflow")?;
    ensure!(
        rows > 0 && end <= context && end.div_ceil(64) <= placement.units.len(),
        "Inkling 2 Mini append exceeds reserved pages"
    );
    let mut writable = BTreeSet::new();
    for position in placement.len..end {
        let page = placement.units[position / 64];
        ensure!(
            (page as usize) < pool.capacity() && pool.refs(page) == 1 && writable.insert((page, position % 64)),
            "Inkling 2 Mini append requires private nonaliased COW pages"
        );
    }
    Ok(())
}

fn compact_drafting_batches<T>(items: Vec<T>, batch_size: usize) -> Vec<Vec<T>> {
    if items.is_empty() {
        return Vec::new();
    }
    let step = batch_size.max(1);
    let mut batches = Vec::with_capacity(items.len().div_ceil(step));
    let mut iter = items.into_iter();
    loop {
        let chunk: Vec<T> = iter.by_ref().take(step).collect();
        if chunk.is_empty() {
            break;
        }
        batches.push(chunk);
    }
    batches
}

fn decode_spans(widths: impl IntoIterator<Item = usize>, capacity: usize) -> Result<Vec<std::ops::Range<usize>>> {
    let mut rows = 0usize;
    widths
        .into_iter()
        .map(|width| {
            ensure!(width > 0, "Mini decode member has no rows");
            let end = rows.checked_add(width).context("Mini decode row extent overflow")?;
            ensure!(end <= capacity, "Mini decode exceeds admitted {capacity}-row owner");
            let span = rows..end;
            rows = end;
            Ok(span)
        })
        .collect()
}

#[derive(Default)]
pub struct Draft {
    anchor: Option<u32>,
    confidence: Vec<f32>,
}

impl scheduler::DraftState for Draft {
    fn pending_rows(&self) -> usize {
        usize::from(self.anchor.is_some())
    }
    fn close(&mut self, token: u32) {
        self.anchor = Some(token);
    }
}

/// Absolute call geometry, including the leading partial BMS page. Retained
/// upload banks are completion-held; BMS call bursts never exceed four units.
fn append_units(bms: bool, start: usize, rows: usize, unit_rows: usize, waves: usize,
    visits: usize, projection: Option<super::prefill::HeadProjection>) -> Result<Vec<Vec<Unit>>> {
    let end = start.checked_add(rows).context("Mini append extent overflow")?;
    let units = crate::shared::bms_seal::call_units(bms, start, rows, unit_rows, waves, visits)?;
    let burst = if bms { 4 } else { units.len().max(1) };
    let mut out = Vec::new();
    let mut frontier = start;
    for group in units.chunks(burst) {
        let mut batch = group.to_vec();
        for (index, unit) in batch.iter_mut().enumerate() {
            unit.index = index;
            unit.rows = unit.rows.start + start..unit.rows.end + start;
            let head = match projection {
                None => false,
                Some(super::prefill::HeadProjection::AllHeadRows) => true,
                Some(super::prefill::HeadProjection::MemberLastRow) => unit.rows.end == end,
                Some(super::prefill::HeadProjection::FromPosition(first_pos)) => unit.rows.end >= first_pos,
            };
            unit.segments = vec![UnitSegment {
                sequence: 0, rows: 0..unit.rows.len(), tokens: unit.rows.clone(),
                prompt_end: unit.rows.end == end, snapshot: false, head,
            }];
        }
        if bms {
            super::super::inkling2::bms::CallSchedule::new(&batch, false, &[frontier])?;
        }
        frontier = batch.last().context("Mini empty append burst")?.rows.end;
        out.push(batch);
    }
    ensure!(frontier == end, "Mini append schedule does not cover requested tokens");
    Ok(out)
}

fn accepted_rows(submitted: usize, kept: Option<(usize, u32)>, finished: bool, scoring: bool) -> Result<usize> {
    if scoring { return Ok(submitted); }
    match kept {
        Some((rows, _)) => {
            ensure!(rows > 0 && rows <= submitted, "Mini kept rows outside submitted extent");
            Ok(rows)
        }
        None => {
            ensure!(finished, "Mini unkept decode member is still live");
            Ok(0)
        }
    }
}

enum Pending<'a> {
    Plain { sent: Vec<(usize, usize, Vec<u32>)>, next: Vec<Placement>, scoring: bool },
    Spec {
        mark: super::verify::TargetMark<'a>,
        tokens: Vec<Vec<u32>>,
    },
}

pub struct MiniBackend<'a> {
    execution: RefCell<Execution<'a>>,
    family: MiniPrefix<'a>,
    library: &'a cuteafd_ffi::NativeLibrary,
    context: usize,
    concurrency: usize,
    unit_rows: usize,
    packing: PackingMode,
    waves: usize,
    vocab: usize,
    host: Option<cuteafd_hostcache::config::Config>,
    profile: RefCell<[f64; 2]>,
    pending: RefCell<Option<Pending<'a>>>,
    selector: Vec<cuteafd_loader_placement::placement::planner::Allocation>,
    selector_ready: std::cell::Cell<bool>,
    vision: Option<crate::shared::vision::perception::Binding>,
}

impl<'a> MiniBackend<'a> {
    pub fn new(
        execution: Execution<'a>,
        context: usize,
        packing: PackingMode,
        host: Option<cuteafd_hostcache::config::Config>,
        plan: &cuteafd_loader_placement::placement::planner::ResolvedPlan,
    ) -> Result<Self> {
        let library = execution.requests.decode.stream.device.library;
        let cache = execution.requests.cache.clone();
        ensure!(
            context > 0 && context <= execution.cfg.text.max_position && context <= cache.layout.pool_pages * 64,
            "Inkling 2 Mini served context outside admitted pool/checkpoint"
        );
        let concurrency = cache.layout.sequences;
        let unit_rows = execution.requests.prefill[0].layout.rows;
        let waves = execution.requests.prefill.len();
        let vocab = execution.cfg.text.unpadded_vocab_size;
        let selector: Vec<_> = plan
            .facts
            .allocations
            .iter()
            .filter(|owner| owner.id.starts_with("selector."))
            .cloned()
            .collect();
        ensure!(!selector.is_empty(), "Inkling 2 Mini selector was not admitted before startup");
        let family = MiniPrefix::for_execution(&execution);
        Ok(Self {
            execution: RefCell::new(execution),
            family,
            library,
            context,
            concurrency,
            unit_rows,
            packing,
            waves,
            vocab,
            host,
            profile: RefCell::new([0.; 2]),
            pending: RefCell::new(None),
            selector,
            selector_ready: std::cell::Cell::new(false),
            vision: None,
        })
    }

    /// Complete queued model and prefix-state work before the HTTP ready
    /// boundary. The eager host slab cache has no submitted copies at startup.
    pub fn settle_ready(&self) -> Result<()> {
        let execution = self.execution.borrow();
        execution.require_live()?;
        execution.requests.decode.stream.drain()?;
        self.family.drain().map_err(|error| anyhow::anyhow!("{error}"))
    }

    pub fn with_vision(mut self, binding: crate::shared::vision::perception::Binding) -> Self {
        self.vision = Some(binding);
        self
    }

    fn check(&self, placement: &Placement, tokens: &[u32], pool: &RefPagePool) -> Result<()> {
        ensure!(
            !tokens.is_empty()
                && tokens.iter().all(|&tok| (tok as usize) < self.vocab)
                && placement.len == placement.state_len
                && placement.slot < self.concurrency,
            "Inkling 2 Mini append token/frontier/slot differs"
        );
        check_writable(placement, tokens.len(), self.context, pool)
    }

    fn append(
        &self,
        placement: &mut Placement,
        tokens: &[u32],
        head_projection: Option<super::prefill::HeadProjection>,
        pool: &RefPagePool,
        callback: &mut dyn FnMut(usize, usize, DeviceLogits) -> Result<()>,
    ) -> Result<()> {
        self.check(placement, tokens, pool)?;
        let start = placement.len;
        let execution = self.execution.borrow();
        let visits = execution.cfg.total_visits();
        let bms = execution.requests.cache.bms().is_some();
        drop(execution);
        let batches = append_units(bms, start, tokens.len(), self.unit_rows, self.waves, visits, head_projection)?;
        let mut next = [placement.clone()];
        for units in batches {
            let begin = units.first().context("Mini empty append burst")?.rows.start;
            let end = units.last().context("Mini empty append burst")?.rows.end;
            self.execution.borrow_mut().prefill(
                &mut next,
                &[&tokens[begin - start..end - start]],
                &units,
                head_projection.unwrap_or(super::prefill::HeadProjection::AllHeadRows),
                callback,
            )?; // Execution::prefill drains before the next retained-upload burst.
        }
        *placement = next.into_iter().next().unwrap();
        Ok(())
    }

    fn decode(
        &self,
        sequences: &mut [(&mut Placement, &[u32])],
        speculative: bool,
        scoring: bool,
        pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        ensure!(
            !sequences.is_empty() && sequences.len() <= self.concurrency && self.pending.borrow().is_none(),
            "Inkling 2 Mini decode requires admitted requests and prior commit"
        );
        let spans = decode_spans(
            sequences.iter().map(|(_, tokens)| tokens.len()),
            self.execution.borrow().requests.decode.layout.rows,
        )?;
        let rows = spans.last().context("Mini decode has no rows")?.end;
        let mut slots = BTreeSet::new();
        let mut members = Vec::new();
        let mut placements = Vec::new();
        let mut sources = Vec::new();
        let mut receipt = Vec::new();
        for (index, (placement, tokens)) in sequences.iter().enumerate() {
            self.check(placement, tokens, pool)?;
            let t = &self.execution.borrow().cfg.text;
            let ring = cuteafd_loader_inkling2::families::inkling2::execution::SequenceLayout::new(t, true, 1)?.ring_rows;
            cuteafd_loader_inkling2::families::inkling2::verify::verify_ring(t.window, ring, tokens.len())?;
            ensure!(slots.insert(placement.slot), "Mini decode aliases a request state slot");
            members.push(UnitSegment {
                sequence: index,
                rows: spans[index].clone(),
                tokens: placement.len..placement.len + tokens.len(),
                prompt_end: false,
                snapshot: false,
                head: true,
            });
            receipt.push((placement.slot, placement.len, tokens.to_vec()));
            placements.push((**placement).clone());
            sources.push(*tokens);
        }
        let visits = self.execution.borrow().cfg.total_visits();
        let unit = Unit {
            index: 0,
            sequence: 0,
            segments: members,
            rows: 0..rows,
            layers: 0..visits,
            slot: 0,
            barrier: false,
        };
        if self.execution.borrow().requests.cache.bms().is_some() {
            let starts = receipt.iter().map(|(_, start, _)| *start).collect::<Vec<_>>();
            super::super::inkling2::bms::CallSchedule::new(std::slice::from_ref(&unit), true, &starts)?;
        }
        let (logits, pending) = if speculative {
            use crate::shared::speculation::target::{BlockVerifyTarget, VerifyRequest, VerifyRow};
            let mut execution = self.execution.borrow_mut();
            let taps = execution
                .draft
                .as_ref()
                .context("Mini speculative verify without admitted drafter")?
                .sites
                .clone();
            let ids: Vec<usize> = placements.iter().map(|p| p.slot).collect();
            let rows: Vec<VerifyRow> = receipt
                .iter()
                .flat_map(|(slot, start, tokens)| {
                    tokens.iter().enumerate().map(move |(offset, &token)| VerifyRow {
                        slot: *slot,
                        position: start + offset,
                        token: Some(token),
                    })
                })
                .collect();
            let mut target = super::verify_target::Target::new(&mut execution, &mut placements);
            let mark = target.checkpoint(&ids)?;
            let logits = target.verify(&mark, VerifyRequest { rows: &rows, tap_sites: &taps })?.logits;
            (
                logits,
                Pending::Spec {
                    mark,
                    tokens: receipt.iter().map(|(_, _, tokens)| tokens.clone()).collect(),
                },
            )
        } else {
            (
                self.execution.borrow_mut().decode_uncommitted(&mut placements, &sources, &unit)?,
                Pending::Plain { sent: receipt, next: placements, scoring },
            )
        };
        *self.pending.borrow_mut() = Some(pending);
        Ok(Some(logits))
    }
}

impl<'a> Backend<'a> for MiniBackend<'a> {
    type Placement = Placement;
    type Draft = Draft;
    type History = usize;
    type Coordinates = ();
    type Encoder = crate::shared::qwen::Encoder;
    type Meta = ();
    type Prefix = MiniPrefix<'a>;

    fn geometry(&self) -> scheduler::Geometry {
        scheduler::Geometry {
            family: "inkling2_mini",
            vocab_size: self.vocab,
            max_context: self.context,
            slots: self.concurrency,
            prefill_rows: self.unit_rows * self.waves,
            decode_rows: self.execution.borrow().requests.decode.layout.rows,
        }
    }

    fn scoring_verify_capacity(&self) -> usize {
        let execution = self.execution.borrow();
        scoring_verify_capacity(execution.requests.decode.layout.rows, &execution.cfg.text)
    }

    fn message_starts(&self) -> &[&str] {
        &[
            "<|message_system|>",
            "<|message_user|>",
            "<|message_model|>",
            "<|message_tool|>",
        ]
    }

    fn user_header(&self) -> Option<(&str, &str)> {
        Some(crate::shared::prefix::INKLING_USER)
    }
    fn library(&self) -> &'a cuteafd_ffi::NativeLibrary {
        self.library
    }
    fn profile(&self) -> &RefCell<[f64; 2]> {
        &self.profile
    }

    fn selector_ready(&self, selector: &mut TokenSelector<'a>) -> Result<()> {
        use cuteafd_loader_placement::{placement::planner::CoordinatorDevices, placement::planner::Location};
        ensure!(!self.selector_ready.get(), "Mini selector initialized twice");
        selector.reserve_sampler()?;
        let physical = [self.execution.borrow().requests.decode.stream.device.id];
        let mut inventory = crate::shared::memory::receipts::Inventory::new(
            CoordinatorDevices::new(&physical)?,
            "selector",
            cuteafd_loader_placement::placement::planner::serving::ServingOwners::LIFETIME,
            cuteafd_core::memory_layout::Category::Workspace,
            "Inkling 2 Mini selector",
        );
        selector.allocation_receipts(&mut inventory, "next")?;
        for receipt in &mut inventory.receipts {
            receipt.allocation.id = receipt.allocation.id.replacen("selector.next.", "selector.", 1);
        }
        let actual: std::collections::BTreeMap<_, _> = inventory
            .receipts
            .iter()
            .filter(|r| r.allocation.location != Location::HOST)
            .map(|r| (r.allocation.id.as_str(), r))
            .collect();
        ensure!(actual.len() == self.selector.len(), "Mini selector owner count differs from admission");
        for planned in &self.selector {
            let id = match planned.id.strip_prefix("selector.sampler.") {
                Some(id) => format!(
                    "selector.sampler.{}",
                    cuteafd_core::target_sampler_receipt_key(id)
                        .with_context(|| format!("Mini sampler owner has no shared receipt key {id}"))?
                ),
                None => planned.id.clone(),
            };
            let receipt = actual
                .get(id.as_str())
                .with_context(|| format!("Mini missing selector owner {id}"))?;
            ensure!(
                receipt.allocation.bytes == planned.bytes
                    && receipt.allocation.location == planned.location
                    && receipt.allocation.lifetime == planned.lifetime
                    && receipt.address != 0,
                "Mini selector physical request differs from admission {id}"
            );
        }
        self.selector_ready.set(true);
        Ok(())
    }

    fn prefix_cache(
        &self,
        args: &PrefixArgs,
        concurrency: usize,
    ) -> Result<(Self::Prefix, PrefixCache<HostCopyEngine<'a>>)> {
        ensure!(
            concurrency == self.concurrency && args.prefix_partial == crate::shared::prefix::Toggle::Off,
            "Inkling 2 Mini prefix geometry requires exact admitted frontiers"
        );
        let bank = self.execution.borrow().requests.cache.clone();
        // The scheduler builds the prefix cache before the selector. Sample
        // the already-retained pinned owners once and add only the future
        // selector pins, whole cache chunks and deferred scoring extent.
        let scoring = args.with_scoring(
            self.execution.borrow().requests.decode.layout.rows,
            self.unit_rows, self.vocab)?;
        let future = self.selector.iter()
            .filter(|owner| owner.location == cuteafd_loader_placement::placement::planner::Location::PINNED)
            .map(|owner| (owner.id.as_str(), owner.bytes)).collect::<Vec<_>>();
        let bytes = self.host.as_ref().map_or(0, |config|
            config.bytes / config.chunk_bytes * config.chunk_bytes);
        crate::shared::memory::budget::admit_host_memory(
            bytes, &future, scoring.scoring_host_bytes, scoring.host_cache_headroom_bytes)?;

        let host = self
            .host
            .clone()
            .map(|config| {
                HostCopyEngine::registered_retained(self.library, vec![], self.family.snapshot_owners())
                    .map(|engine| (config, engine))
            })
            .transpose()?;
        let host_bytes = host.as_ref().map_or(0, |(config, _)| config.bytes);
        let layout = self.family.layout();
        let cache = PrefixCache::new(
            layout,
            PrefixConfig {
                entries: args.table_entries(&layout, bank.mark_slots()),
                mark_slots: bank.mark_slots(),
                keep_logits: true,
                min_tokens: args.prefix_cache_min_tokens,
            },
            host,
        )?;
        cuteafd_bench::context::set_kv(
            (layout.pages * layout.page_rows) as u64,
            Some((layout.pages * layout.page_rows) as u64),
            layout.pages as u64,
            &self.family.record_format().to_string(),
            host_bytes,
        );
        Ok((self.family.clone(), cache))
    }

    fn prepare(&self, job: NativeRequest, tokens: Vec<u32>) -> Result<(scheduler::Prompt, RequestMedia, Vec<EncodeJob>)> {
        if self.vision.is_none() {
            ensure!(job.media.is_empty() && job.image_groups.is_empty(), "vision is disabled");
            ensure!(job.audio.is_empty(), "no bundled audio execution owner");
            let keys = cuteafd_engine::media::MediaKeys::new(&tokens, u32::try_from(self.vocab)?, &[])?;
            let media = RequestMedia::new(vec![], HIDDEN, tokens.len())?;
            return Ok((scheduler::Prompt { job, tokens, keys }, media, vec![]));
        }
        self.vision
            .as_ref()
            .context("Mini media binding absent")?
            .prepare(job, tokens, u32::try_from(self.vocab)?, HIDDEN, self.context)
    }

    fn probe_features(&self, _: &scheduler::Prompt, _: &mut RequestMedia, _: &mut EmbeddingCache, _: &Path) -> Result<()> {
        Ok(())
    }
    fn coordinates(&self, _: &[u32], _: &NativeRequest, _: &RequestMedia) -> Result<()> {
        Ok(())
    }
    fn placement(&self, units: Vec<u32>, slot: i32) -> Placement {
        Placement {
            media: None,
            units,
            slot: slot as usize,
            len: 0,
            state_len: 0,
        }
    }
    fn bind_request(&self, placement: &mut Placement, _: (), media: RequestMedia, tokens: &[u32], resume: usize) -> Result<()> {
        ensure!(
            placement.len == resume && placement.state_len == resume && resume <= tokens.len(),
            "Mini restored request frontier differs"
        );
        placement.media = (!media.spans().is_empty()).then_some(media);
        Ok(())
    }
    fn history(&self, placement: &Placement) -> usize {
        placement.slot
    }
    fn require_live(&self) -> Result<()> {
        self.execution.borrow().require_live()
    }
    fn log_table_stats(&self, _: &str) {}

    fn prefill_device(
        &self,
        placement: &mut Placement,
        tokens: &[u32],
        rows: usize,
        pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        ensure!(rows <= 1, "Mini prefill head retains one row; scoring streams tiles");
        let mut last = None;
        let projection = (rows > 0).then_some(super::prefill::HeadProjection::MemberLastRow);
        self.append(placement, tokens, projection, pool, &mut |_, _, logits| {
            let offset = (logits.rows - 1) * logits.stride * 4;
            last = Some(DeviceLogits {
                ptr: logits.ptr.wrapping_byte_add(offset),
                rows: 1,
                ..logits
            });
            Ok(())
        })?;
        Ok(last)
    }

    fn streamed_prefill_scoring(&self) -> bool {
        true
    }

    fn prefill_scoring(
        &self,
        placement: &mut Placement,
        tokens: &[u32],
        rows: usize,
        position: usize,
        probe: &probe::ProbeRef,
        pool: &RefPagePool,
    ) -> Result<Option<probe::ScoreLogits>> {
        ensure!(rows <= tokens.len(), "Mini score suffix exceeds submitted rows");
        let first = placement.len + tokens.len() - rows + 1;
        let scoring = probe::ScoringRows {
            consumer: probe,
            position,
        };
        let projection = (rows > 0).then_some(super::prefill::HeadProjection::FromPosition(first));
        self.append(placement, tokens, projection, pool, &mut |_, at, logits| {
            let end = at.checked_add(logits.rows).context("Mini score tile overflow")?;
            if end > first {
                let skip = first.saturating_sub(at);
                let selected = DeviceLogits {
                    ptr: logits.ptr.wrapping_byte_add(skip * logits.stride * 4),
                    rows: logits.rows - skip,
                    ..logits
                };
                scoring.record(self.library, at + skip - first, &selected)?;
            }
            Ok(())
        })?;
        Ok((rows > 0).then_some(probe::ScoreLogits::Recorded))
    }

    fn coordinator_packed_cap(&self) -> Result<Option<usize>> {
        Ok(self.packing.unattested_route_cap())
    }

    fn packed_limits(&self) -> Option<Limits> {
        Some(Limits {
            rows: self.unit_rows,
            chunk_rows: self.unit_rows,
            max_context: self.context,
            taps: None,
        })
    }

    fn prefill_packed(
        &self,
        sequences: &mut [scheduler::PrefillSeq<'_, Placement, Draft>],
        pool: &RefPagePool,
        on_logits: &mut dyn FnMut(usize, DeviceLogits) -> MemberOutcome,
    ) -> Result<Vec<Result<()>>> {
        ensure!(!sequences.is_empty(), "Mini packed submission is empty");
        let limits = self.checked_packed_limits()?.context("Mini packing disabled")?;
        ensure!(
            sequences.iter().map(|s| s.placement.slot).collect::<BTreeSet<_>>().len() == sequences.len(),
            "Mini packed members alias a request state slot"
        );
        let chunks = sequences
            .iter()
            .map(|s| {
                ensure!(s.start == s.placement.len, "Mini packed start differs");
                ensure!(
                    !s.neural || self.execution.borrow().draft.is_some(),
                    "Mini packed neural prefill needs admitted drafter"
                );
                self.check(s.placement, s.tokens, pool)?;
                Ok((s.start, s.tokens.len()))
            })
            .collect::<Result<Vec<_>>>()?;
        let segments = crate::shared::prefill_packing::plan(&chunks, &limits)?;
        let rows = segments.last().context("Mini pack has no members")?.end_row();
        let mut placements: Vec<Placement> = sequences.iter().map(|s| s.placement.clone()).collect();
        let sources: Vec<&[u32]> = sequences.iter().map(|s| s.tokens).collect();
        let visits = self.execution.borrow().cfg.total_visits();
        let unit = Unit {
            index: 0,
            sequence: 0,
            rows: 0..rows,
            layers: 0..visits,
            slot: 0,
            barrier: false,
            segments: segments
                .iter()
                .enumerate()
                .map(|(sequence, seg)| UnitSegment {
                    sequence,
                    rows: seg.first..seg.end_row(),
                    tokens: seg.start..seg.start + seg.rows,
                    prompt_end: true,
                    snapshot: false,
                    head: true,
                })
                .collect(),
        };
        let mut last: Vec<Option<Result<()>>> = (0..sequences.len()).map(|_| None).collect();
        self.execution.borrow_mut().prefill(
            &mut placements,
            &sources,
            &[unit],
            super::prefill::HeadProjection::MemberLastRow,
            &mut |member, position, logits| {
                if position + logits.rows == chunks[member].0 + chunks[member].1 + 1 {
                    let offset = (logits.rows - 1) * logits.stride * 4;
                    let logits = DeviceLogits {
                        ptr: logits.ptr.wrapping_byte_add(offset),
                        rows: 1,
                        ..logits
                    };
                    last[member] = Some(on_logits(member, logits)?);
                }
                Ok(())
            })?;
        for (sequence, placement) in sequences.iter_mut().zip(placements) {
            *sequence.placement = placement;
            if sequence.neural {
                self.prefill_draft(sequence.placement, sequence.start, sequence.tokens, sequence.next, sequence.draft)?;
            }
        }
        last.into_iter()
            .map(|o| o.context("Mini packed member last-row callback missing"))
            .collect()
    }

    fn verify_device(
        &self,
        sequences: &mut [(&mut Placement, &[u32])],
        speculative: bool,
        pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        self.decode(sequences, speculative, false, pool)
    }

    fn score_device(&self, sequences: &mut [(&mut Placement, &[u32])], pool: &RefPagePool)
        -> Result<Option<DeviceLogits>> {
        let starts = sequences.iter().map(|(placement, _)| placement.len).collect::<Vec<_>>();
        let logits = self.decode(sequences, false, true, pool)?;
        let mut drafts = (0..sequences.len()).map(|_| Draft::default()).collect::<Vec<_>>();
        let mut verified = sequences
            .iter_mut()
            .zip(&mut drafts).zip(starts)
            .scan(0, |first_row, (((placement, rows), seq), start)| {
                let v = scheduler::Verified {
                    start,
                    history: placement.slot,
                    placement: &mut **placement,
                    seq,
                    rows: *rows,
                    first_row: *first_row,
                    kept: None,
                    finished: false,
                    neural: false,
                };
                *first_row += rows.len();
                Some(v)
            })
            .collect::<Vec<_>>();
        self.accept(&mut verified, false)?;
        Ok(logits)
    }

    fn verify_bucket_rows(&self, rows: usize, _: bool) -> usize {
        rows
    }
    fn verify_attention_trace(&self, _: &[Vec<usize>], rows: usize) -> crate::shared::speculation_trace::Deferred {
        crate::shared::speculation_trace::Deferred::new(move || {
            serde_json::json!({"kind": "inkling2_mini", "rows": rows, "attention": "eager"})
        })
    }

    fn draft_head_kind(&self) -> cuteafd_core::HeadScore {
        if self.execution.borrow().draft.is_some() {
            cuteafd_core::HeadScore::CandidateProbability
        } else {
            cuteafd_core::HeadScore::None
        }
    }
    fn configure_draft_scores(&self, traced: bool, scored: bool) {
        if let Some(draft) = &self.execution.borrow().draft {
            draft.set_scores(traced, scored);
        }
    }
    fn draft_head<'d>(&self, draft: &'d Draft) -> Option<&'d [f32]> {
        (!draft.confidence.is_empty()).then_some(draft.confidence.as_slice())
    }

    fn prefill_draft(&self, p: &Placement, _: usize, _: &[u32], next: Option<u32>, state: &mut Draft) -> Result<()> {
        if let Some(draft) = &self.execution.borrow().draft {
            ensure!(
                draft.frontier(p.slot)?.1 == p.len,
                "Mini draft prefill frontier differs"
            );
        }
        state.anchor = next;
        Ok(())
    }

    fn draft(
        &self,
        sequences: &mut [scheduler::DraftSeq<'_, Placement, Draft>],
        timing: &mut scheduler::DraftTiming,
        _: &mut TokenSelector<'_>,
    ) -> Result<Vec<Vec<u32>>> {
        let execution = self.execution.borrow();
        let Some(draft) = &execution.draft else {
            return Ok(vec![vec![]; sequences.len()]);
        };
        let start = std::time::Instant::now();
        let mut output = vec![vec![]; sequences.len()];
        if let [s] = sequences {
            if s.depth > 0 {
                if let Some(anchor) = s.seq.anchor {
                    let unembed = execution.target.operand("model.llm.unembed.weight")?.buffer;
                    let embed = execution.target.operand("model.llm.embed.weight")?.buffer;
                    let embed_norm = execution.target.operand("model.llm.embed_norm.weight")?.buffer;
                    let row = [crate::shared::speculation::dflash::DraftSeq {
                        slot: s.placement.slot,
                        anchor,
                        position: s.placement.len,
                        valid_from: 0,
                    }];
                    let mut proposed = draft.propose(&row, embed, embed_norm, unembed)?;
                    if let Some(tokens) = proposed.pop() {
                        s.seq.confidence = tokens.confidence.into_iter().take(s.depth).collect();
                        output[0] = tokens.tokens.into_iter().take(s.depth).collect();
                    }
                    timing.steps += 1;
                    timing.seconds += start.elapsed().as_secs_f64();
                }
            }
            return Ok(output);
        }
        let drafting: Vec<_> = sequences
            .iter()
            .enumerate()
            .filter(|(_, s)| s.depth > 0)
            .filter_map(|(index, s)| {
                s.seq
                    .anchor
                    .map(|anchor| (index, anchor, s.depth, s.placement.slot, s.placement.len))
            })
            .collect();
        if drafting.is_empty() {
            return Ok(output);
        }
        let unembed = execution.target.operand("model.llm.unembed.weight")?.buffer;
        let embed = execution.target.operand("model.llm.embed.weight")?.buffer;
        let embed_norm = execution.target.operand("model.llm.embed_norm.weight")?.buffer;
        for chunk in compact_drafting_batches(drafting, draft.sequences) {
            let rows: Vec<_> = chunk
                .iter()
                .map(|&(_, anchor, _, slot, position)| crate::shared::speculation::dflash::DraftSeq {
                    slot,
                    anchor,
                    position,
                    valid_from: 0,
                })
                .collect();
            let proposed = draft.propose(&rows, embed, embed_norm, unembed)?;
            for ((index, _, depth, _, _), tokens) in chunk.into_iter().zip(proposed) {
                sequences[index].seq.confidence = tokens.confidence.into_iter().take(depth).collect();
                output[index] = tokens.tokens.into_iter().take(depth).collect();
            }
        }
        timing.steps += 1;
        timing.seconds += start.elapsed().as_secs_f64();
        Ok(output)
    }

    fn accept(&self, verified: &mut [scheduler::Verified<'_, Placement, Draft, usize>], speculative: bool) -> Result<()> {
        let pending = self
            .pending
            .borrow_mut()
            .take()
            .context("Mini accept lacks submitted receipt")?;
        let mut execution = self.execution.borrow_mut();
        let draft = execution.draft.clone();
        let result = (|| -> Result<()> {
            let scoring = matches!(&pending, Pending::Plain { scoring: true, .. });
            let keeps = verified.iter().map(|s| accepted_rows(s.rows.len(), s.kept, s.finished, scoring))
                .collect::<Result<Vec<_>>>()?;
            match pending {
                Pending::Plain { sent, next, .. } => {
                    ensure!(!speculative && sent.len() == verified.len() && next.len() == sent.len(),
                        "Mini plain accept inventory differs");
                    for (((slot, start, tokens), next), (request, &keep)) in sent.iter().zip(next)
                        .zip(verified.iter_mut().zip(&keeps)) {
                        ensure!(*slot == request.history && *slot == request.placement.slot && *start == request.start
                            && tokens == request.rows && next.slot == *slot && next.len == start + tokens.len()
                            && next.state_len == next.len && (keep == 0 || keep == tokens.len()),
                            "Mini plain accept receipt differs");
                        if keep > 0 { *request.placement = next; }
                        else {
                            // No retained frontier is published for a finished
                            // request whose speculative/plain append was abandoned.
                            request.placement.len = *start;
                            request.placement.state_len = *start;
                        }
                    }
                }
                Pending::Spec { mark, tokens } => {
                    use crate::shared::speculation::target::{AcceptedPrefix, BlockVerifyTarget};
                    ensure!(speculative && tokens.len() == verified.len() && mark.placements.len() == verified.len()
                        && tokens.iter().zip(verified.iter()).zip(&mark.placements).all(|((t, s), p)|
                            t == s.rows && p.slot == s.history && p.slot == s.placement.slot && p.len == s.start),
                        "Mini speculative accept receipt differs");
                    let accepted = verified.iter().zip(&keeps).map(|(s, &rows)| AcceptedPrefix {
                        slot: s.placement.slot, rows,
                    }).collect::<Vec<_>>();
                    let mut placements = verified.iter().map(|s| s.placement.clone()).collect::<Vec<_>>();
                    super::verify_target::Target::new(&mut execution, &mut placements).commit(&mark, &accepted)?;
                    for (s, p) in verified.iter_mut().zip(placements) { *s.placement = p; }
                }
            }
            if let Some(rank) = execution.requests.cache.bms() {
                for (s, &keep) in verified.iter().zip(&keeps) {
                    rank.clear_rejected_tail(s.placement.slot, s.start, s.rows.len(), keep)?;
                }
            }
            if let Some(draft) = draft {
                if let [s] = verified {
                    let keep = keeps[0];
                    if keep > 0 { draft.update(&draft.decode, s.placement.slot, s.start, s.first_row, keep)?; }
                } else {
                    let spans = verified.iter().zip(&keeps).filter_map(|(s, &keep)| {
                        (keep > 0).then_some(crate::shared::speculation::recurrent_cache::ContextSpan {
                            slot: s.placement.slot, start: s.start, first_row: s.first_row, rows: keep,
                        })
                    }).collect::<Vec<_>>();
                    if !spans.is_empty() { draft.update_batch(&draft.decode, &spans)?; }
                }
                for s in verified.iter_mut() {
                    if let Some((_, anchor)) = s.kept { s.seq.anchor = Some(anchor); }
                }
            }
            Ok(())
        })();
        if result.is_err() { execution.terminate(); }
        result
    }

    fn bms_sealer(&self) -> Option<&dyn crate::shared::bms_seal::BmsPageSealer> {
        self.execution.borrow().requests.cache.bms().is_some().then_some(self)
    }

    fn cancel(&self, _: &Placement) -> Result<()> {
        let mut execution = self.execution.borrow_mut();
        let pending = self.pending.borrow_mut().take();
        let result = (|| -> Result<()> {
            match pending {
                Some(Pending::Spec { mark, tokens }) => {
                    execution.restore_verify(&mark)?;
                    if let Some(rank) = execution.requests.cache.bms() {
                        for (p, rows) in mark.placements.iter().zip(tokens) {
                            rank.clear_rejected_tail(p.slot, p.len, rows.len(), 0)?;
                        }
                    }
                }
                Some(Pending::Plain { sent, .. }) => {
                    if let Some(rank) = execution.requests.cache.bms() {
                        for (slot, start, rows) in sent { rank.clear_rejected_tail(slot, start, rows.len(), 0)?; }
                    }
                }
                None => {}
            }
            execution.requests.decode.stream.drain()?;
            execution.requests.cache.drain()
        })();
        if result.is_err() { execution.terminate(); }
        result
    }
}

impl crate::shared::bms_seal::BmsPageSealer for MiniBackend<'_> {
    fn seal(&self, site: crate::shared::bms_seal::SealSite, seals: &[crate::shared::bms_seal::BmsSeal]) -> Result<()> {
        let mut execution = self.execution.borrow_mut();
        let result = (|| {
            execution.require_live()?;
            ensure!(site == crate::shared::bms_seal::SealSite::Commit, "Mini scheduler sealer is commit-only");
            let rank = execution.requests.cache.bms().context("Mini BMS rank owner missing")?;
            rank.require_stream(&execution.requests.decode.stream)?;
            rank.seal_commits(seals)
        })();
        // On success the next consumer is ordered on the same stream. Only
        // failures drain/terminate, before any unsealed page can be published.
        if result.is_err() { execution.terminate(); }
        result
    }
}


fn scoring_verify_capacity(
    decode_rows: usize,
    cfg: &cuteafd_loader_inkling2::families::inkling2::Inkling2Config,
) -> usize {
    let ring = cuteafd_loader_inkling2::families::inkling2::execution::SequenceLayout::new(cfg, true, 1)
        .map(|layout| layout.ring_rows.saturating_sub(cfg.window))
        .unwrap_or(cuteafd_loader_inkling2::families::inkling2_mini::execution::DECODE_ROWS);
    decode_rows.min(ring)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::probe::{score_plan, ScorePath};

    #[test]
    fn mini_bms_append_bursts_are_absolute_bounded_and_prevalidated() -> Result<()> {
        use super::super::prefill::HeadProjection;
        for offset in [0, 47, 62, 63] {
            let start = 1536 + offset;
            let input = 641;
            let bursts = append_units(true, start, input, 64, 1, 48, Some(HeadProjection::MemberLastRow))?;
            assert!(bursts.len() >= 3 && bursts.iter().all(|units| !units.is_empty() && units.len() <= 4));
            let all = bursts.iter().flatten().collect::<Vec<_>>();
            assert_eq!(all[0].rows.start, start);
            assert_eq!(all[0].rows.end, start + (64 - offset));
            assert_eq!(all.last().unwrap().rows.end, start + input);
            assert!(all.windows(2).all(|pair| pair[0].rows.end == pair[1].rows.start));
            assert!(all.iter().take(all.len()-1).all(|unit| unit.rows.end % 64 == 0 && !unit.segments[0].head));
            assert!(all.last().unwrap().segments[0].head);
            assert!(bursts.iter().all(|units| units.iter().enumerate().all(|(i,u)| u.index == i)));
        }
        assert!(append_units(true, 1537, 641, 64, 2, 48, None).is_err());
        assert!(append_units(true, usize::MAX, 1, 64, 1, 48, None).is_err());
        Ok(())
    }

    #[test]
    fn mini_keep_matrix_and_score_intent_distinguish_cancelled_rows() -> Result<()> {
        for submitted in [1, 2, 8, 64] {
            assert_eq!(accepted_rows(submitted, None, true, false)?, 0);
            assert!(accepted_rows(submitted, None, false, false).is_err());
            assert_eq!(accepted_rows(submitted, None, false, true)?, submitted);
            for kept in 1..=submitted {
                assert_eq!(accepted_rows(submitted, Some((kept, 42)), false, false)?, kept);
            }
            assert!(accepted_rows(submitted, Some((0, 42)), false, false).is_err());
            assert!(accepted_rows(submitted, Some((submitted+1, 42)), false, false).is_err());
        }
        Ok(())
    }

    #[test]
    fn mini_scheduler_owned_commit_is_kept_only_async_and_cancel_drains() {
        let source = include_str!("backend.rs").split_once("#[cfg(test)]").unwrap().0;
        let seal = source.split_once("impl crate::shared::bms_seal::BmsPageSealer").unwrap().1;
        assert!(seal.contains("rank.seal_commits(seals)"));
        assert!(!seal.contains(".drain()"));
        assert!(seal.contains("if result.is_err() { execution.terminate(); }"));
        let cancel = source.split_once("    fn cancel(").unwrap().1.split_once("impl crate::shared::bms_seal").unwrap().0;
        assert!(cancel.contains("execution.requests.decode.stream.drain()?"));
        let target = include_str!("verify_target.rs");
        assert!(!target.contains("seal_bms_commits("));
        assert!(source.contains(".decode_uncommitted("));
        let engine = include_str!("engine.rs");
        assert!(engine.contains("self.decode_inner(placements, tokens, unit, false, true, false)"));
        assert!(engine.contains("self.requests.decode.finish_bms_launch();"));
        let scheduler = crate::shared::source_paths::read_shared_source("qwen/scheduler.rs");
        let accept = scheduler.split_once("LaneCommit for Accept").unwrap().1.split_once("fn ready(").unwrap().0;
        let (_, appends) = accept.split_once("self.engine.accept(").expect("accept verified rows");
        let (_, kept) = appends.split_once("seal_appends(").expect("seal after acceptance");
        assert!(kept.contains("self.verified.iter().filter_map("));
        assert!(kept.contains("let (kept, _) = v.kept?"));
        assert!(kept.contains("v.start..v.start + kept"));
        let helper = scheduler.split_once("pub fn seal_appends").unwrap().1.split_once("\n}").unwrap().0;
        assert!(helper.contains("seal_commits(sealer, &seals)"));
    }

    #[test]
    fn compact_drafting_batches_packs_sparse_c48_into_single_group() {
        // C48 with 11 sparse drafting requests across slots 0..48 (matching #2804 profile).
        let active: Vec<(usize, usize, Option<u32>)> = (0..48)
            .map(|i| {
                let drafts = i % 4 == 0 && i < 44; // 11 sparse requests spread across all 6 old groups of 8
                (i, usize::from(drafts), Some(100 + i as u32))
            })
            .collect();
        let drafting: Vec<_> = active
            .iter()
            .filter(|(_, depth, anchor)| *depth > 0 && anchor.is_some())
            .map(|&(idx, depth, anchor)| (idx, anchor.unwrap(), depth))
            .collect();
        assert_eq!(drafting.len(), 11);

        // At admitted DECODE_ROWS = 64, all 11 sparse drafting requests fit in 1 batch.
        let batches_64 = compact_drafting_batches(drafting.clone(), 64);
        assert_eq!(batches_64.len(), 1);
        assert_eq!(batches_64[0].len(), 11);
        assert_eq!(
            batches_64[0].iter().map(|&(idx, _, _)| idx).collect::<Vec<_>>(),
            vec![0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40]
        );

        // Scored C48 plans up to 48 drafting requests; all 48 fit in 1 batch at DECODE_ROWS = 64.
        let dense_c48: Vec<_> = (0..48).map(|i| (i, 100 + i as u32, 7usize)).collect();
        let dense_batches = compact_drafting_batches(dense_c48, 64);
        assert_eq!(dense_batches.len(), 1);
        assert_eq!(dense_batches[0].len(), 48);

        // Even with smaller batch_size = 8, 11 sparse requests pack into 2 batches (8 + 3), not 6.
        let batches_8 = compact_drafting_batches(drafting, 8);
        assert_eq!(batches_8.len(), 2);
        assert_eq!(batches_8[0].len(), 8);
        assert_eq!(batches_8[1].len(), 3);

        // C64 with zero drafting requests runs zero batches.
        let empty: Vec<(usize, u32, usize)> = Vec::new();
        assert!(compact_drafting_batches(empty, 64).is_empty());
    }

    #[test]
    fn wide_decode_rows_chunks_mini_scoring_within_swa_ring_allowance() -> Result<()> {
        let cfg = cuteafd_loader_inkling2::families::inkling2::Inkling2Config {
            vocab_size: 201024, unpadded_vocab_size: 200058, hidden: 2304, layers: 24,
            heads: 24, kv_heads: 8, head_dim: 128, d_rel: 16, rel_extent: 1024,
            local: (0..24).map(|l| (l + 1) % 6 != 0).collect(), window: 1024, sconv_kernel: 4,
            rms_norm_eps: 1e-6, qk_l2_clip: 12.0, rel_l2_clip: 12.0, log_scaling: Some((1024, 0.2)),
            res_block: 6, experts: 128, topk: 8, intermediate: 1152,
            gate_softcap: 15.0, up_softcap: 15.0, route_scale: 1.0, final_softcap: 30.0,
            max_position: 1_048_576, eos: vec![200_006],
        };
        let ring = cuteafd_loader_inkling2::families::inkling2::execution::SequenceLayout::new(&cfg, true, 1)?.ring_rows;
        assert_eq!(ring - cfg.window, 64);

        let capacity = scoring_verify_capacity(128, &cfg);
        assert_eq!(capacity, 64);
        assert_eq!(scoring_verify_capacity(32, &cfg), 32);

        let steps = score_plan(583, 64, 4096, capacity, None, ScorePath::Decode, false)?;
        let decode_steps: Vec<_> = steps.iter().filter(|step| step.path == ScorePath::Decode).collect();
        assert!(!decode_steps.is_empty());
        for step in decode_steps {
            assert!(step.tokens.len() <= 64, "scoring chunk {} exceeds 64-row ring step", step.tokens.len());
            cuteafd_loader_inkling2::families::inkling2::verify::verify_ring(cfg.window, ring, step.tokens.len())?;
        }

        let err = score_plan(583, 64, 4096, capacity, Some(65), ScorePath::Decode, false).unwrap_err();
        assert!(err.to_string().contains("1..=64"), "{err:#}");
        let err = score_plan(583, 64, 4096, capacity, Some(128), ScorePath::Decode, false).unwrap_err();
        assert!(err.to_string().contains("1..=64"), "{err:#}");
        Ok(())
    }
}
