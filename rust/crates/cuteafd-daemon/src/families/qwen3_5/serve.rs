//! Dense target adapter for the shared Qwen request lifecycle.
use super::engine::{DenseEngine, DenseMark, ServingConfig, prefix::{DensePrefix, Placement}};
use crate::shared::{prefix::{HostCopyEngine, PrefixArgs, Toggle},
    qwen::scheduler::{self, Backend}, speculation::target::{AcceptedPrefix, BlockVerifyTarget, VerifyRequest, VerifyRow},
    token_io::DeviceLogits};
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::NativeRequest;
use cuteafd_engine::{media::{EncodeJob, EmbeddingCache, MediaAdmission, MediaKeys, RequestMedia},
    prefix::{PrefixCache, PrefixConfig, PrefixFamily}};
use cuteafd_ffi::NativeLibrary;
use std::{cell::RefCell, path::Path, rc::Rc};
use crate::shared::speculation::{
    block_dspark::{self, DsparkDrafter}, dflash::{ContextRow, DraftSeq, TargetHead, TAP_ROWS}};
use cuteafd_ffi::CuteafdDeviceBuffer;

#[derive(Default)]
pub(crate) struct DraftState { anchor: Option<u32>, confidence: Vec<f32> }
impl scheduler::DraftState for DraftState {
    fn pending_rows(&self) -> usize { usize::from(self.anchor.is_some()) }
    fn close(&mut self, token: u32) { self.anchor = Some(token); }
}

struct DenseBmsSealer<'e, 'a> {
    engine: &'e RefCell<DenseEngine<'a>>,
}

impl crate::shared::bms_seal::BmsPageSealer for DenseBmsSealer<'_, '_> {
    fn seal(&self, site: crate::shared::bms_seal::SealSite, seals: &[crate::shared::bms_seal::BmsSeal]) -> Result<()> {
        ensure!(matches!(site, crate::shared::bms_seal::SealSite::Commit), "dense Qwen prepared sealer only accepts commits");
        self.engine.borrow_mut().commit_bms(seals)
    }
}

/// Page-aligned maximum prefill unit width: `TAP_ROWS` when external dSpark taps
/// are live, otherwise dense Qwen's native `PREFILL_ROWS` (`4096`) capacity.
const fn prefill_unit_rows(has_drafter: bool) -> usize {
    if has_drafter {
        TAP_ROWS
    } else {
        cuteafd_loader::placement::families::qwen3_5::PREFILL_ROWS
    }
}

/// Partition one dense prefill call into page-aligned units bounded by
/// [`prefill_unit_rows`]. On BMS pages, a mid-page resume finishes its open
/// page first before page-aligned units.
fn prefill_call_units(
    bms: bool,
    has_drafter: bool,
    start: usize,
    tokens: usize,
) -> Result<Vec<crate::shared::prefill_pipeline::Unit>> {
    crate::shared::bms_seal::call_units(bms, start, tokens, prefill_unit_rows(has_drafter), 1, 1)
}

pub(crate) struct DenseBackend<'e, 'a> {
    pub engine: &'e RefCell<DenseEngine<'a>>,
    pub library: &'a NativeLibrary,
    drafter: Option<Rc<DsparkDrafter<'a>>>,
    mtp: Option<Rc<super::engine::mtp::MtpCache<'a>>>,
    profile: RefCell<[f64; 2]>,
    pending: RefCell<Option<DenseMark<'a>>>,
    packing: crate::shared::prefill_packing::PackingMode,
    bms_sealer: Option<DenseBmsSealer<'e, 'a>>,
}

impl<'e, 'a> DenseBackend<'e, 'a> {
    fn prefill_with(&self, placement: &mut Placement, tokens: &[u32], logit_rows: usize,
        scoring: Option<crate::shared::probe::ScoringRows<'_>>) -> Result<Option<crate::shared::probe::ScoreLogits>> {
        ensure!(!tokens.is_empty() && logit_rows <= tokens.len(), "dense prefill scoring extent");
        ensure!(self.pending.borrow().is_none(), "dense prefill during pending verify");
        let mut engine = self.engine.borrow_mut();
        ensure!(scoring.is_some() || logit_rows <= engine.head_rows(), "dense prefill head rows outside admission");
        ensure!(engine.slot_position(placement.slot)? == placement.len, "dense prefill placement/state frontier differs");
        engine.bind_slot(placement.slot, &placement.units)?;
        let mut output = None;
        let mut written = 0usize;
        // Each tap tile is consumed before the target reuses its residual plane;
        // without a drafter, cap units at the page-aligned native prefill capacity.
        let units = prefill_call_units(self.bms_sealer.is_some(), self.drafter.is_some(), placement.len, tokens.len())?;
        let call_end = placement.len.checked_add(tokens.len()).context("dense prefill call_end overflow")?;
        let head_first = tokens.len() - logit_rows;
        for unit in units {
            let first = unit.rows.start;
            let end = unit.rows.end;
            let chunk = &tokens[first..end];
            let (unit_head, direct) = if scoring.is_none() {
                super::engine::bms_split_unit_head(&unit.rows, tokens.len(), logit_rows, written)
            } else {
                (0, false)
            };
            let last_layer = engine.cfg.attention.len() - 1;
            let unit_logits = engine.prefill_tapped_at(placement.slot, chunk,
                if direct { logit_rows } else { 0 }, call_end, |layer, hidden| {
                    if let Some(draft) = &self.drafter {
                        draft.tap_streams_at(layer, hidden.ptr, 1, 0, chunk.len(), 0)?;
                    }
                    if layer == last_layer {
                        if let Some(mtp) = &self.mtp { mtp.capture_hidden(hidden, chunk.len())?; }
                    }
                    Ok(())
                })?;
            if direct {
                output = Some(unit_logits);
                written += logit_rows;
            } else if unit_head > 0 {
                engine.project_prefill_head_into(chunk.len(), unit_head, written)?;
                written += unit_head;
            }
            if let Some(scoring) = scoring {
                let first_scored = first.max(head_first);
                if first_scored < end {
                    engine.record_prefill_head(chunk.len(), end - first_scored,
                        crate::shared::probe::ScoringRows { position: scoring.position + first_scored - head_first,
                            ..scoring })?;
                }
            }
            if let Some(mtp) = &self.mtp {
                mtp.update_captured(&mut engine, placement.slot, placement.len + first, chunk)?;
            }
            if let Some(draft) = &self.drafter {
                let rows = (0..chunk.len()).map(|tap_row| ContextRow { tap_row, slot: placement.slot,
                    position: placement.len + first + tap_row }).collect::<Vec<_>>();
                draft.update(&rows)?;
            }
        }
        let output = if scoring.is_none() {
            ensure!(written == logit_rows, "dense split prefill produced {written}/{logit_rows} logit rows");
            output.unwrap_or_else(|| engine.device_logits(logit_rows))
        } else {
            engine.device_logits(0)
        };
        placement.len += tokens.len();
        placement.state_len = placement.len;
        Ok((logit_rows > 0).then_some(if scoring.is_some() { crate::shared::probe::ScoreLogits::Recorded }
            else { crate::shared::probe::ScoreLogits::Device(output) }))
    }

    /// Retained weight owners for the opt-in startup census: the target arena
    /// (with its embedding and head) and the separately admitted drafter arena.
    fn weight_census(&self, _device: i32) -> Result<crate::shared::memory::receipts::Census> {
        let physical = self.engine.borrow().devices();
        let devices = cuteafd_loader::placement::planner::CoordinatorDevices::new(&physical)?;
        let mut census = crate::shared::memory::receipts::Census::default();
        census.owners(self.engine.borrow().weight_receipts(devices)?);
        if let Some(drafter) = &self.drafter { census.owners(super::dspark::weight_receipts(drafter, devices)?); }
        if let Some(mtp) = &self.mtp { census.owners(mtp.weight_receipts(devices)?); }
        census.normalize(cuteafd_loader::placement::planner::PhaseOrder::TARGET_THEN_DRAFT)?;
        Ok(census)
    }

    pub(crate) fn check_diagnostic_graph_bypass(&self, tokens: &[u32]) -> Result<()> {
        ensure!(tokens.len() >= 2, "dense diagnostic graph check needs two tokens");
        let pool = cuteafd_engine::prefix::RefPagePool::new(self.engine.borrow().pool_tokens / 64, 64);
        self.engine.borrow_mut().reset_slot(0)?;
        let before = self.engine.borrow().diagnostic_graph_counts()?;
        let mut placement = Placement { units: vec![0], slot: 0, len: 0, state_len: 0 };
        for _ in 0..2 {
            self.score_device(&mut [(&mut placement, &tokens[..2])], &pool)?
                .context("diagnostic needs logits")?.to_host(self.library)?;
        }
        self.engine.borrow_mut().reset_slot(0)?;
        let after = self.engine.borrow().diagnostic_graph_counts()?;
        ensure!(after == before, "dense probe scoring captured or replayed a graph: before={before:?} after={after:?}");
        println!("dense probe scoring: zero captures and zero replays");
        Ok(())
    }

    pub fn new(engine: &'e RefCell<DenseEngine<'a>>, library: &'a NativeLibrary) -> Self {
        let bms_sealer = engine.borrow().has_bms().then_some(DenseBmsSealer { engine });
        Self { engine, library, drafter: None, mtp: None,
            profile: RefCell::new([0.0; 2]), pending: RefCell::new(None),
            packing: Default::default(), bms_sealer }
    }
}

pub(crate) fn packed_check<'a>(engine: &RefCell<DenseEngine<'a>>, library: &'a NativeLibrary,
    tokens: &[u32], members: usize, mode: crate::shared::prefill_packing::PackingMode,
    windows: Option<&[cuteafd_bench::reference::Window]>, precision: &cuteafd_bench::fidelity_precision::Precision,
    mtp: Option<Rc<super::engine::mtp::MtpCache<'a>>>) -> Result<()> {
    let prompts = crate::shared::qwen::packed_check::prompts(tokens, members)?;
    let mut backend = DenseBackend::new(engine, library);
    backend.packing = mode;
    backend.mtp = mtp;
    let neural = backend.mtp.is_some();
    println!("dense packed check: native MTP {neural}");
    let limits = backend.checked_packed_limits()?.context("dense packed limits")?;
    let mut next_page = 0usize;
    let mut admit = |slot: usize, prompt: &[u32]| -> Result<Placement> {
        let pages = (prompt.len() + 1).div_ceil(64);
        let units = (next_page..next_page + pages).map(u32::try_from).collect::<std::result::Result<Vec<_>, _>>()?;
        next_page += pages;
        engine.borrow_mut().reset_slot(slot)?;
        engine.borrow_mut().bind_slot(slot, &units)?;
        if let Some(mtp) = &backend.mtp {
            mtp.reset_context(slot)?;
            mtp.admit_pages(slot, prompt.len())?;
        }
        Ok(Placement { units, slot, len: 0, state_len: 0 })
    };
    let packed = prompts.iter().enumerate().map(|(i, p)| admit(i, p)).collect::<Result<Vec<_>>>()?;
    let alone = prompts.iter().enumerate().map(|(i, p)| admit(i + members, p)).collect::<Result<Vec<_>>>()?;
    let pool = cuteafd_engine::prefix::RefPagePool::new(engine.borrow().pool_tokens / 64, 64);
    crate::shared::qwen::packed_check::check::<_, DraftState>(library, &prompts, packed, alone, limits, neural,
        mode == crate::shared::prefill_packing::PackingMode::Exact,
        |s| backend.prefill_device(s.placement, s.tokens, 1, &pool)?.context("dense check needs head")?.row_host(library, 0),
        |s, callback| backend.prefill_packed(s, &pool, callback), |p| {
            let mut bytes = super::engine::prefix::packed_state(engine, p)?;
            if let Some(mtp) = &backend.mtp { bytes.extend(mtp.packed_state(p.slot, p.len)?); }
            Ok(bytes)
        })?;
    if mode == crate::shared::prefill_packing::PackingMode::Unrestricted {
        let windows = windows.context("dense packed check needs official windows")?;
        drop(admit);
        next_page = 0;
        let mut admit_reference = |slot: usize, w: &cuteafd_bench::reference::Window| {
            let pages = w.tokens.len().div_ceil(64);
            let units = (next_page..next_page + pages).map(u32::try_from).collect::<std::result::Result<Vec<_>, _>>()?;
            next_page += pages;
            ensure!(next_page <= engine.borrow().pool_tokens / 64, "dense packed reference exhausts admitted pages");
            engine.borrow_mut().reset_slot(slot)?;
            engine.borrow_mut().bind_slot(slot, &units)?;
            if let Some(mtp) = &backend.mtp {
                mtp.reset_context(slot)?;
                mtp.admit_pages(slot, w.tokens.len())?;
            }
            Ok(Placement { units, slot, len: 0, state_len: 0 })
        };
        let placements = windows.iter().enumerate().map(|(i, w)| admit_reference(i, w)).collect::<Result<Vec<_>>>()?;
        let controls = windows.iter().enumerate().map(|(i, w)| admit_reference(i + members, w)).collect::<Result<Vec<_>>>()?;
        crate::shared::qwen::packed_check::reference::<_, DraftState>(library, windows, placements, controls, limits, neural, precision,
            |s| backend.prefill_device(s.placement, s.tokens, 1, &pool)?.context("dense reference needs head")?.row_host(library, 0),
            |s, callback| backend.prefill_packed(s, &pool, callback))?;
    }
    Ok(())
}

/// Validate the total live anchor+draft rows before binding any request state.
/// Streamed prefill and internal M64 diagnostics do not use this entry.
fn validate_live_rows(row_counts: impl IntoIterator<Item = usize>, budget: usize) -> Result<()> {
    let rows = row_counts.into_iter().try_fold(0usize, |total, rows| {
        total.checked_add(rows).context("dense verify row count overflow")
    })?;
    ensure!((1..=budget).contains(&rows), "dense verify rows {rows} outside scheduler budget {budget}");
    Ok(())
}

impl<'e, 'a> Backend<'a> for DenseBackend<'e, 'a> {
    type Placement = Placement;
    type Draft = DraftState;
    type History = ();
    type Coordinates = ();
    type Encoder = crate::shared::qwen::Encoder;
    type Meta = ();
    type Prefix = DensePrefix<'e, 'a>;

    fn geometry(&self) -> scheduler::Geometry {
        let engine = self.engine.borrow();
        scheduler::Geometry { family: "qwen3_5", vocab_size: engine.cfg.vocab, max_context: engine.cfg.max_context,
            slots: engine.slot_count(), prefill_rows: prefill_unit_rows(self.drafter.is_some()), decode_rows: engine.decode_rows() }
    }
    fn library(&self) -> &'a NativeLibrary { self.library }
    fn profile(&self) -> &RefCell<[f64; 2]> { &self.profile }
    fn prefix_cache(&self, args: &PrefixArgs, _lanes: usize) -> Result<(Self::Prefix, PrefixCache<HostCopyEngine<'a>>)> {
        ensure!(args.prefix_partial == Toggle::Off, "dense Qwen supports exact prefix frontiers only");
        let family = if let Some(mtp) = &self.mtp { DensePrefix::with_mtp(self.engine, mtp.clone())? }
            else { DensePrefix::with_draft(self.engine, self.drafter.clone())? };
        let layout = family.layout();
        let shape = self.geometry();
        let args = &args.with_scoring(self.engine.borrow().head_rows(),
            shape.prefill_rows, shape.vocab_size)?;
        let host = self.engine.borrow().admitted_host_config.clone().map(|config|
            HostCopyEngine::registered_retained(self.library, family.snapshot_owners(),
                self.drafter.iter().cloned().map(|draft| draft as Rc<dyn crate::shared::prefix::cuda_copy::SnapshotOwner + 'a>)
                    .chain(self.mtp.iter().cloned().map(|mtp| mtp as Rc<dyn crate::shared::prefix::cuda_copy::SnapshotOwner + 'a>))
                    .collect()).map(|copy| (config, copy))).transpose()?;
        let host_bytes = host.as_ref().map_or(0, |(config, _)| config.bytes);
        let config = PrefixConfig { entries: args.prefix_cache_entries, mark_slots: family.slots(),
            keep_logits: true, min_tokens: args.prefix_cache_min_tokens };
        let cache = PrefixCache::new(layout, config, host)?;
        cuteafd_bench::context::set_kv((layout.pages * layout.page_rows) as u64, Some((layout.pages * layout.page_rows) as u64), layout.pages as u64,
            &family.record_format().to_string(), host_bytes);
        Ok((family, cache))
    }
    fn prepare(&self, job: NativeRequest, tokens: Vec<u32>) -> Result<(scheduler::Prompt, RequestMedia, Vec<EncodeJob>)> {
        ensure!(job.media.is_empty(), "dense Qwen vision is not yet qualified");
        let engine = self.engine.borrow();
        let keys = MediaKeys::new(&tokens, u32::try_from(engine.cfg.vocab)?, &[])?;
        let media = RequestMedia::new(Vec::new(), engine.cfg.hidden, tokens.len())?;
        Ok((scheduler::Prompt { job, tokens, keys }, media, Vec::new()))
    }
    fn probe_features(&self, prompt: &scheduler::Prompt, media: &mut RequestMedia,
        _cache: &mut EmbeddingCache, _snapshot: &Path) -> Result<()> {
        ensure!(prompt.job.media.is_empty() && media.spans().is_empty(), "dense target cannot accept unqualified media");
        Ok(())
    }
    fn coordinates(&self, _tokens: &[u32], job: &NativeRequest, media: &RequestMedia) -> Result<()> {
        ensure!(job.media.is_empty() && media.spans().is_empty(), "dense text coordinates require no media");
        Ok(())
    }
    fn placement(&self, units: Vec<u32>, slot: i32) -> Placement {
        Placement { units, slot: slot as usize, len: 0, state_len: 0 }
    }
    fn bind_request(&self, _placement: &mut Placement, _coordinates: (), _media: RequestMedia, _tokens: &[u32], _resume: usize) -> Result<()> { Ok(()) }
    fn history(&self, _placement: &Placement) {}
    fn require_live(&self) -> Result<()> {
        // A selection failure releases the requests without calling accept.
        // The next round boundary must retire that verify before reusing slots.
        if let Some(mark) = self.pending.borrow_mut().take() {
            self.engine.borrow_mut().restore(&mark)?;
        }
        self.engine.borrow().require_live()
    }
    fn log_table_stats(&self, _phase: &str) {}
    fn prefill_device(&self, placement: &mut Placement, tokens: &[u32], logit_rows: usize,
        _pool: &cuteafd_engine::prefix::RefPagePool) -> Result<Option<DeviceLogits>> {
        match self.prefill_with(placement, tokens, logit_rows, None)? {
            Some(crate::shared::probe::ScoreLogits::Device(logits)) => Ok(Some(logits)),
            None => Ok(None),
            Some(_) => unreachable!("ordinary dense prefill returns device logits"),
        }
    }
    fn streamed_prefill_scoring(&self) -> bool { true }
    fn prefill_scoring(&self, placement: &mut Placement, tokens: &[u32], logit_rows: usize,
        position: usize, probe: &crate::shared::probe::ProbeRef, _pool: &cuteafd_engine::prefix::RefPagePool)
        -> Result<Option<crate::shared::probe::ScoreLogits>> {
        let streamed = logit_rows > 1;
        self.prefill_with(placement, tokens, logit_rows,
            streamed.then_some(crate::shared::probe::ScoringRows { consumer: probe, position }))
    }
    fn coordinator_packed_cap(&self) -> Result<Option<usize>> {
        if self.packing == crate::shared::prefill_packing::PackingMode::Exact {
            Ok(Some(self.engine.borrow().coordinator_packed_cap()?))
        } else { Ok(None) }
    }
    fn packed_limits(&self) -> Option<crate::shared::prefill_packing::Limits> {
        if self.bms_sealer.is_some() {
            return None;
        }
        Some(crate::shared::prefill_packing::Limits {
            // The small and prefill FP8 FFNs have different projection arithmetic.
            rows: if self.packing == crate::shared::prefill_packing::PackingMode::Exact { 64 } else { cuteafd_loader::placement::families::qwen3_5::PREFILL_ROWS },
            chunk_rows: self.geometry().prefill_rows, max_context: self.engine.borrow().cfg.max_context,
            taps: self.drafter.as_ref().map(|_| TAP_ROWS),
        })
    }
    fn prefill_packed(&self, sequences: &mut [scheduler::PrefillSeq<'_, Placement, DraftState>],
        _pool: &cuteafd_engine::prefix::RefPagePool,
        on_logits: &mut dyn FnMut(usize, DeviceLogits) -> crate::shared::prefill_packing::MemberOutcome)
        -> Result<Vec<Result<()>>> {
        ensure!(self.pending.borrow().is_none(), "dense packed prefill during pending verify");
        let limits = self.checked_packed_limits()?.context("dense packing limits")?;
        let mut engine = self.engine.borrow_mut();
        for s in sequences.iter() {
            ensure!(engine.slot_position(s.placement.slot)? == s.start && s.placement.len == s.start,
                "dense packed placement/state frontier differs");
            engine.bind_slot(s.placement.slot, &s.placement.units)?;
        }
        let inputs = sequences.iter().map(|s| (s.placement.slot, s.tokens)).collect::<Vec<_>>();
        let last_layer = engine.cfg.attention.len() - 1;
        let segments = engine.prefill_packed(&inputs, &limits, |layer, hidden, rows| {
            if let Some(draft) = &self.drafter { draft.tap_streams_at(layer, hidden.ptr, 1, 0, rows, 0)?; }
            if layer == last_layer {
                if let Some(mtp) = &self.mtp { mtp.capture_hidden(hidden, rows)?; }
            }
            Ok(())
        })?;
        for (s, segment) in sequences.iter_mut().zip(&segments) {
            s.placement.len = s.start + segment.rows;
            s.placement.state_len = s.placement.len;
        }
        let outcomes = crate::shared::prefill_packing::finish_members(sequences.len(),
            |i| engine.packed_head(segments[i].end_row() - 1), on_logits)?;
        for (s, segment) in sequences.iter_mut().zip(&segments) {
            if let Some(mtp) = &self.mtp {
                mtp.update_captured_at(&mut engine, s.placement.slot, s.start, s.tokens, segment.first)?;
            }
            if let Some(draft) = &self.drafter {
                let rows = (0..segment.tap_rows).map(|r| ContextRow { tap_row: segment.tap_offset + r,
                    slot: s.placement.slot, position: s.start + segment.rows - segment.tap_rows + r }).collect::<Vec<_>>();
                draft.update(&rows)?;
            }
            if s.neural { s.draft.anchor = s.next; }
        }
        Ok(outcomes)
    }
    fn verify_device(&self, sequences: &mut [(&mut Placement, &[u32])], speculative: bool,
        _pool: &cuteafd_engine::prefix::RefPagePool) -> Result<Option<DeviceLogits>> {
        ensure!(self.pending.borrow().is_none(), "dense verify requires prior commit");
        let slots = sequences.iter().map(|(placement, _)| placement.slot).collect::<Vec<_>>();
        let mut engine = self.engine.borrow_mut();
        validate_live_rows(sequences.iter().map(|(_, tokens)| tokens.len()), engine.decode_rows())?;
        let mut rows = Vec::new();
        for (placement, tokens) in sequences.iter() {
            ensure!(engine.slot_position(placement.slot)? == placement.len, "dense verify placement/state frontier differs");
            engine.bind_slot(placement.slot, &placement.units)?;
            rows.extend(tokens.iter().enumerate().map(|(offset, &token)| VerifyRow {
                slot: placement.slot, position: placement.len + offset, token: Some(token) }));
        }
        // Preserve current MTP input semantics; its FinalNorm investigation is #2327.
        let tap_sites = if self.mtp.is_some() { vec![cuteafd_core::TapSite::LayerExit(engine.cfg.attention.len()-1)] }
            else { self.drafter.as_ref().map_or_else(Vec::new, |draft|
                draft.cfg.taps.iter().copied().map(cuteafd_core::TapSite::LayerExit).collect()) };
        let request = VerifyRequest { rows: &rows, tap_sites: &tap_sites };
        let output = if speculative {
            let mark = engine.checkpoint(&slots)?;
            let output = match engine.verify(&mark, request) {
                Ok(output) => {
                    if let Some(draft) = &self.drafter {
                        // SAFETY: enqueue reads on the producer stream before commit invalidates taps.
                        unsafe { draft.capture_target_taps(output.taps, 0, rows.len(), 0)?; }
                    }
                    output.logits
                },
                Err(error) => { engine.restore(&mark)?; return Err(error); }
            };
            *self.pending.borrow_mut() = Some(mark);
            output
        } else {
            let output = engine.decode_device(&slots, request)?;
            if let Some(draft) = &self.drafter {
                // SAFETY: the target retains these taps until its next mutable operation.
                unsafe { draft.capture_target_taps(engine.verify_taps(), 0, rows.len(), 0)?; }
            }
            for (placement, tokens) in sequences {
                placement.len += tokens.len();
                placement.state_len = placement.len;
            }
            output
        };
        Ok(Some(output))
    }
    fn score_device(&self, sequences: &mut [(&mut Placement, &[u32])],
        pool: &cuteafd_engine::prefix::RefPagePool) -> Result<Option<DeviceLogits>> {
        let rows = sequences.iter().flat_map(|(placement, tokens)|
            tokens.iter().enumerate().map(|(offset, _)| (placement.slot, placement.len + offset))).collect::<Vec<_>>();
        let output = {
            // The shared Qwen scheduler submits this single lane synchronously;
            // the engine-local override never changes the shared device cache.
            let _bypass = self.engine.borrow().bypass_graphs();
            self.verify_device(sequences, false, pool)?
        };
        if let Some(mtp) = &self.mtp {
            let mut engine = self.engine.borrow_mut();
            let tap = engine.verify_taps()[0];
            let mut first = 0;
            for (placement, tokens) in sequences {
                let width = engine.cfg.hidden * 2;
                let hidden = CuteafdDeviceBuffer { ptr: tap.ptr.cast::<u8>().wrapping_add(first * width).cast_mut().cast(),
                    bytes: tokens.len() * width, device_id: self.library.cuda_get_device()?, ..Default::default() };
                mtp.update(&mut engine, placement.slot, placement.len - tokens.len(), tokens, hidden)?;
                first += tokens.len();
            }
        }
        if let Some(draft) = &self.drafter {
            draft.update(&rows.into_iter().enumerate().map(|(tap_row, (slot, position))|
                ContextRow { tap_row, slot, position }).collect::<Vec<_>>())?;
        }
        Ok(output)
    }
    fn verify_bucket_rows(&self, rows: usize, _speculative: bool) -> usize { rows }
    fn verify_attention_trace(&self, contexts: &[Vec<usize>], rows: usize) -> crate::shared::speculation_trace::Deferred {
        let contexts = contexts.to_vec();
        crate::shared::speculation_trace::Deferred::new(move || serde_json::json!({"kind":"causal_gqa", "rows":rows, "contexts":contexts}))
    }
    fn prefill_draft(&self, _placement: &Placement, _start: usize, _chunk: &[u32], next: Option<u32>, draft: &mut DraftState) -> Result<()> {
        draft.anchor = next;
        Ok(())
    }
    fn draft(&self, sequences: &mut [scheduler::DraftSeq<'_, Placement, DraftState>], timing: &mut scheduler::DraftTiming, selector: &mut crate::shared::token_io::TokenSelector<'_>)
        -> Result<Vec<Vec<u32>>> {
        if let Some(mtp) = &self.mtp {
            use crate::shared::token_io::{RowSelect, SelectBatch};
            let begin = std::time::Instant::now();
            let mut output = vec![Vec::new(); sequences.len()];
            let mut engine = self.engine.borrow_mut();
            for (index, sequence) in sequences.iter().enumerate().filter(|(_, sequence)| sequence.depth > 0) {
                output[index] = mtp.draft_chain(&mut engine, sequence.placement.slot,
                    sequence.seq.anchor.context("dense MTP has no anchor")?, sequence.placement.len,
                    sequence.depth, |logits, step| {
                        let batch = SelectBatch { rows: vec![RowSelect { sampling: cuteafd_core::TargetSamplingParams::greedy(),
                            position: (sequence.placement.len + step) as u64, mask: None, logprob: false }] };
                        Ok(selector.select(&logits, &batch)?.into_iter().next()
                            .context("dense MTP selector returned no row")??.token)
                    })?;
            }
            timing.steps += 1;
            timing.seconds += begin.elapsed().as_secs_f64();
            return Ok(output);
        }
        let draft = self.drafter.as_ref().context("dense serving has no drafter")?;
        let mut proposed = vec![Vec::new(); sequences.len()];
        for sequence in sequences.iter_mut() { sequence.seq.confidence.clear(); }
        let selected = sequences.iter().enumerate().filter(|(_, sequence)| sequence.depth > 0)
            .map(|(index, sequence)| (index, sequence.depth)).collect::<Vec<_>>();
        if selected.is_empty() { return Ok(proposed); }
        let rows = selected.iter().map(|&(index, _)| { let sequence = &sequences[index]; Ok(DraftSeq {
            slot: sequence.placement.slot, anchor: sequence.seq.anchor.context("dense draft has no anchor")?,
            position: sequence.placement.len, valid_from: 0,
        }) }).collect::<Result<Vec<_>>>()?;
        let engine = self.engine.borrow();
        let start = std::time::Instant::now();
        let device_id = engine.target_stream().device.id;
        let head = TargetHead::Launch(Box::new(|hidden, logits, rows, stream| {
            ensure!(stream == engine.target_stream().raw, "dense draft head stream differs");
            for first in (0..rows).step_by(64) {
                let count = (rows - first).min(64);
                engine.target_head(CuteafdDeviceBuffer {
                    ptr: hidden.cast::<u8>().wrapping_add(first * engine.cfg.hidden * 2).cast_mut().cast(),
                    bytes: count * engine.cfg.hidden * 2, device_id, ..Default::default()
                }, CuteafdDeviceBuffer {
                    ptr: logits.wrapping_add(first * engine.cfg.vocab).cast(),
                    bytes: count * engine.cfg.vocab * 4, device_id, ..Default::default()
                }, count)?;
            }
            Ok(())
        }));
        let output = draft.draft_device(&rows, engine.token_embedding(), head)?;
        timing.steps += 1;
        timing.seconds += start.elapsed().as_secs_f64();
        for ((index, depth), output) in selected.into_iter().zip(output) {
            proposed[index] = output.tokens.into_iter().take(depth).collect();
            sequences[index].seq.confidence = output.confidence;
        }
        Ok(proposed)
    }
    // dSpark has a trained confidence head (one sigmoid per position); the MTP chain has none.
    fn draft_head_kind(&self) -> cuteafd_core::HeadScore {
        if self.drafter.is_some() { cuteafd_core::HeadScore::Probability } else { cuteafd_core::HeadScore::None }
    }
    fn draft_head<'d>(&self, draft: &'d DraftState) -> Option<&'d [f32]> {
        self.drafter.as_ref().map(|_| draft.confidence.as_slice())
    }
    fn accept(&self, verified: &mut [scheduler::Verified<'_, Placement, DraftState, ()>], speculative: bool) -> Result<()> {
        if let Some(mtp) = &self.mtp {
            let mut engine = self.engine.borrow_mut();
            let tap = *engine.verify_taps().first().context("dense MTP target hidden tap missing")?;
            let width = engine.cfg.hidden * 2;
            for sequence in verified.iter_mut() {
                let count = if speculative { sequence.kept.map_or(0, |(rows, _)| rows) } else { sequence.rows.len() };
                if count > 0 {
                    let hidden = CuteafdDeviceBuffer { ptr: tap.ptr.cast::<u8>()
                        .wrapping_add(sequence.first_row * width).cast_mut().cast(), bytes: count * width,
                        device_id: self.library.cuda_get_device()?, ..Default::default() };
                    mtp.update(&mut engine, sequence.placement.slot, sequence.start, &sequence.rows[..count], hidden)?;
                }
                if let Some((_, token)) = sequence.kept { sequence.seq.anchor = Some(token); }
            }
        }
        if let Some(draft) = &self.drafter {
            let rows = verified.iter().flat_map(|sequence| {
                let count = if speculative { sequence.kept.map_or(0, |(rows, _)| rows) } else { sequence.rows.len() };
                (0..count).map(move |offset| ContextRow { tap_row: sequence.first_row + offset,
                    slot: sequence.placement.slot, position: sequence.start + offset })
            }).collect::<Vec<_>>();
            draft.update(&rows)?;
            for sequence in verified.iter_mut() {
                if let Some((_, token)) = sequence.kept { sequence.seq.anchor = Some(token); }
            }
        }
        if !speculative {
            ensure!(self.pending.borrow().is_none(), "dense plain accept has pending speculative state");
            for sequence in verified {
                ensure!(sequence.placement.state_len == sequence.start + sequence.rows.len(),
                    "dense plain step did not commit every input");
            }
            return Ok(());
        }
        let mark = self.pending.borrow_mut().take().context("dense accept requires pending verify")?;
        let accepted = verified.iter().map(|sequence| AcceptedPrefix {
            slot: sequence.placement.slot, rows: sequence.kept.map_or(0, |(rows, _)| rows) }).collect::<Vec<_>>();
        let mut engine = self.engine.borrow_mut();
        if let Err(error) = engine.commit(&mark, &accepted) {
            engine.restore(&mark)?;
            return Err(error);
        }
        for sequence in verified {
            sequence.placement.state_len = engine.slot_position(sequence.placement.slot)?;
            if sequence.kept.is_none() { sequence.placement.len = sequence.placement.state_len; }
            ensure!(sequence.placement.len == sequence.placement.state_len, "dense accepted placement/state frontier differs");
        }
        Ok(())
    }
    fn cancel(&self, placement: &Placement) -> Result<()> {
        self.require_live()?;
        if let Some(mtp) = &self.mtp { mtp.discard_context(placement.slot)?; }
        if let Some(draft) = &self.drafter { draft.discard_context(placement.slot)?; }
        Ok(())
    }
    fn bms_sealer(&self) -> Option<&dyn crate::shared::bms_seal::BmsPageSealer> {
        self.bms_sealer.as_ref().map(|s| s as &dyn crate::shared::bms_seal::BmsPageSealer)
    }
}

#[derive(Debug, Clone, clap::Args)]
pub(crate) struct ServeArgs {
    #[arg(long, default_value = "bf16")]
    pub(crate) attention_precision: cuteafd_core::attention::AttentionPrecision,
    /// Bounded rank-local decode/verify graph replay; prefill and residual hops stay eager.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub decode_graphs: bool,
    #[arg(long)]
    pub snapshot: std::path::PathBuf,
    #[arg(long, env = "CUTEAFD_NATIVE_LIB")]
    pub native_lib: std::path::PathBuf,
    #[arg(long, default_value = "/opt/cuteafd/share/PROGRAMS.json")]
    pub manifest: std::path::PathBuf,
    #[arg(long, default_value_t = 0)]
    pub device: i32,
    /// Second RTX for contiguous native whole-layer owners.
    #[arg(long)]
    pub split_device: Option<i32>,
    #[arg(long)]
    pub pool_tokens: Option<u64>,
    /// Served context: auto fits the admitted pool; a positive count pins it.
    #[arg(long = "max-context-tokens", value_parser = crate::shared::context::parse_tokens::<u64>)]
    pub max_context: Option<u64>,
    /// `GQA_KV_CACHE`: full-attention KV storage only (default `i8`); GDN recurrence remains FP32.
    #[arg(long = "gqa-kv-cache", default_value = "i8", value_parser = crate::families::qwen3_5::parse_target_kv)]
    pub kv_cache: cuteafd_core::GqaRowServingLayout,
    /// Drafter KV storage: defaults to i8 for external dSpark and bf16 for native MTP.
    /// Both drafters support fp8 and bf16; external dSpark also supports i8.
    #[arg(long, value_parser = cuteafd_core::parse_single_kv::<cuteafd_core::GqaPlaneKvLayout>)]
    pub draft_kv_cache: Option<cuteafd_core::GqaPlaneKvLayout>,
    /// Bound packed rows to the singleton arithmetic route for exact validation.
    #[arg(long, value_enum, default_value_t = crate::shared::prefill_packing::PackingMode::default())]
    pub prefill_packing: crate::shared::prefill_packing::PackingMode,
    /// External checkpoint-native BF16 block dSpark; the launcher resolves its default.
    #[arg(long)]
    pub draft: Option<std::path::PathBuf>,
    #[command(flatten)]
    pub draft_length: crate::shared::draft::length::DraftLength,
    /// Checkpoint-native one-layer MTP; external dSpark remains the default.
    #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u8).range(0..=3), conflicts_with = "draft")]
    pub mtp: u8,
    #[arg(long, default_value = "0.0.0.0:8000")]
    pub listen: String,
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u8).range(1..=64))]
    pub max_sequences: u8,
    /// Total anchor and draft rows in one live verify step; native M64 owners are unchanged.
    #[arg(long, default_value = "auto")]
    pub decode_rows: cuteafd_loader::plan::decode_rows::DecodeRowsSetting,
    #[arg(long)]
    pub model_id: Option<String>,
    #[command(flatten)]
    pub prefix: PrefixArgs,
    #[command(flatten)]
    pub decode_share: crate::shared::prefill_share::DecodeShareArgs,
    #[command(flatten)]
    pub loop_abort: crate::shared::loop_abort::LoopAbortArgs,
    #[command(flatten)]
    pub token_io: crate::shared::token_io::TokenIoArgs,
    #[command(flatten)]
    pub api: crate::shared::api::ApiArgs,
}

impl ServeArgs {
    fn decode_shape(&self) -> Result<cuteafd_loader::placement::families::qwen3_5::decode::DecodeShape> {
        use cuteafd_loader::{placement::families::qwen3_5::decode::DecodeShape,
            plan::decode_rows::DecodeRowsRequest};
        let decode = DecodeShape::resolve_public(DecodeRowsRequest {
            requested: self.decode_rows.as_option(), concurrency: u64::from(self.max_sequences),
            decode_lanes: 1, rtx_gpus: 1 + usize::from(self.split_device.is_some()),
            draft_length: self.draft_length.draft_length.map(u32::try_from).transpose()?,
        })?;
        decode.validate_public(usize::from(self.max_sequences))?;
        cuteafd_bench::context::set_resolved("decode-rows", &decode.rows().to_string());
        Ok(decode)
    }

    fn serving_config(&self, decode: cuteafd_loader::placement::families::qwen3_5::decode::DecodeShape) -> ServingConfig<'_> {
        ServingConfig { prefix: &self.prefix, concurrency: usize::from(self.max_sequences), decode,
            device_sampling: self.token_io.token_select == crate::shared::token_io::SelectPlacement::Device,
            context: self.max_context }
    }

    pub(crate) fn resolved_draft_kv_cache(&self) -> cuteafd_core::GqaPlaneKvLayout {
        self.draft_kv_cache.unwrap_or(if self.mtp > 0 {
            cuteafd_core::GqaPlaneKvLayout::Bf16
        } else {
            cuteafd_core::GqaPlaneKvLayout::I8
        })
    }
}

pub(crate) async fn run_serve(mut args: ServeArgs) -> Result<()> {
    let decode = args.decode_shape()?;
    let ranks = 1 + usize::from(args.split_device.is_some());
    if args.kv_cache.bms_layout().is_some_and(cuteafd_core::GqaBmsKvLayout::rotated) {
        let allowed = ranks == 1 && args.kv_cache == cuteafd_core::GqaRowServingLayout::I4mr && {
            let cfg = cuteafd_loader::families::qwen3_5::Qwen35Config::read(&args.snapshot)?;
            cuteafd_loader::placement::families::qwen3_5::is_public_rht128_i4mr(&cfg, args.kv_cache, ranks)
        };
        if !allowed {
            cuteafd_core::require_p3d_row_serving("qwen3_5", args.kv_cache, None)?;
        }
    } else {
        cuteafd_core::require_p3d_row_serving("qwen3_5", args.kv_cache, None)?;
    }
    if args.kv_cache.bms_layout().is_some() {
        ensure!(args.mtp == 0,
            "dense Qwen GQA_KV_CACHE={} does not support native MTP (RFC #402 C2)", args.kv_cache);
    }
    let draft_kv_cache = args.resolved_draft_kv_cache();
    let mtp_kv = (args.mtp > 0).then(|| draft_kv_cache.qwen_mtp()).transpose()?;
    args.draft_length.report_inactive(args.draft.is_some() || args.mtp > 0);
    cuteafd_core::concurrency::validate("qwen3_5", args.max_sequences as u64)?;
    args.prefix.resolve_entries(args.max_sequences as usize);
    use cuteafd_api::openai::{chat::qwen4::QwenEncoding, ModelEncoding, ModelProfile};
    use std::sync::{Arc, Mutex};
    let api = args.api.load()?;
    let snapshot = args.snapshot.clone();
    let encoding = Arc::new(QwenEncoding::from_snapshot(&snapshot)?);
    let eos = encoding.tokens().eos.clone();
    let model = args.model_id.clone().or_else(|| snapshot.ancestors().find_map(|path| {
        let name = path.file_name()?.to_str()?.strip_prefix("models--")?;
        let (organization, model) = name.split_once("--")?;
        Some(format!("{organization}/{model}"))
    })).context("dense serving requires --model-id for a snapshot without HF identity")?;
    let profile = ModelProfile::new(model, ModelEncoding::Qwen(encoding));
    ensure!(matches!(args.token_io.embed_placement, crate::shared::token_io::EmbedPlacement::Gpu),
        "dense target currently admits GPU token embeddings only");
    let (queue, mut receive) = tokio::sync::mpsc::channel::<NativeRequest>(cuteafd_core::concurrency::queue_depth(args.max_sequences as u64) as usize);
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let worker_stats = stats.clone();
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel::<Result<usize>>();
    let engine_args = args.clone();
    let worker = tokio::task::spawn_blocking(move || -> Result<()> {
        let mut ready = Some(ready_tx);
        let result = (|| -> Result<()> {
            let header = cuteafd_loader::families::qwen3_5::Qwen35Checkpoint::read(&engine_args.snapshot)?;
            let worker_ranks = 1 + usize::from(engine_args.split_device.is_some());
            if !cuteafd_loader::placement::families::qwen3_5::is_public_rht128_i4mr(
                &header.config, engine_args.kv_cache, worker_ranks,
            ) {
                cuteafd_core::require_p3d_row_serving("qwen3_5", engine_args.kv_cache, None)?;
            }
            cuteafd_bench::context::set_family(header.config.family_id());
            let checkpoint = cuteafd_loader::plan::checkpoint::Checkpoint::open(&engine_args.snapshot)?;
            // SAFETY: library remains loaded until programs, executor and prefix-copy owners drop.
            let library = unsafe { NativeLibrary::load(&engine_args.native_lib)? };
            library.cuda_set_device(engine_args.device)?;
            let programs = library.programs()?.with_manifest(&engine_args.manifest)?;
            let peer_device = engine_args.split_device.map(|id| crate::shared::memory::device::Device { library: &library, id });
            let peer_programs = peer_device.map(|device| device.run(||
                library.programs()?.with_manifest(&engine_args.manifest))).transpose()?;
            let lanes = usize::from(engine_args.max_sequences);
            let slots = cuteafd_core::concurrency::state_slots(lanes as u64) as usize;
            let reader = crate::shared::qwen::weights::WeightReader { library: &library, checkpoint: &checkpoint };
            let mtp_admission = mtp_kv.map(|mtp_kv| {
                super::engine::mtp::Admission::new(&reader, &header.config, &programs, mtp_kv)
            }).transpose()?;
            let draft_config = engine_args.draft.as_ref().map(|snapshot| {
                block_dspark::check_checkpoint(snapshot, header.config.hidden, header.config.vocab, header.config.attention.len())?;
                let config = serde_json::from_slice(&std::fs::read(snapshot.join("config.json"))?)?;
                super::engine::DrafterBytes::block_dspark(snapshot, &config, lanes, library.sm_count()? as u64,
                    header.config.max_context, engine_args.resolved_draft_kv_cache())
            }).transpose()?;
            let startup_audit = crate::shared::inventory::startup_probe_enabled()
                .then(cuteafd_ffi::memory_ledger::AllocationAudit::begin);
            let engine = RefCell::new(DenseEngine::with_owners(&library, &programs, &checkpoint,
                header.config, engine_args.pool_tokens.filter(|&tokens| tokens > 0),
                draft_config.or_else(|| mtp_admission.as_ref().map(|admission| admission.bytes.clone())), slots,
                Some(engine_args.prefix.mark_rule(lanes)), engine_args.kv_cache,
                Some(engine_args.serving_config(decode)), false,
                engine_args.decode_graphs, peer_device.zip(peer_programs.as_ref()))?);
            engine.borrow_mut().warm_decode_graphs()?;
            let mut backend = DenseBackend::new(&engine, &library);
            backend.packing = engine_args.prefill_packing;
            let drafts = if let Some(snapshot) = &engine_args.draft {
                let target = engine.borrow();
                let config = block_dspark::DsparkConfig::read(snapshot)?;
                let mask = target.token_embedding().host_rows(&[config.mask_token])?;
                let draft = Rc::new(super::dspark::load_drafter(&target, &programs, snapshot, lanes, mask,
                    engine_args.resolved_draft_kv_cache())?);
                draft.prepare_workspace()?;
                let depth = config.drafts();
                backend.drafter = Some(draft);
                scheduler::Drafts::Neural { depth }
            } else if let Some(admission) = mtp_admission {
                backend.mtp = Some(Rc::new(super::engine::mtp::MtpCache::load(&engine.borrow(), &reader, admission)?));
                scheduler::Drafts::Neural { depth: usize::from(engine_args.mtp) }
            } else { scheduler::Drafts::None };
            let taps = backend.drafter.as_ref().map_or_else(Vec::new, |draft| draft.cfg.taps.clone());
            let mut taps = taps;
            if backend.mtp.is_some() { taps.push(engine.borrow().cfg.attention.len() - 1); }
            engine.borrow_mut().set_tap_layers(taps)?;
            resolved_prefill_settings(backend.geometry().prefill_rows).publish();
            scheduler::schedule(&backend, &engine_args.snapshot, &mut receive, &worker_stats, lanes,
                drafts, engine_args.draft_length, eos, engine_args.decode_share, &engine_args.prefix,
                engine_args.loop_abort.config(), engine_args.token_io.token_select, &mut text_media(), None, || {
                    let history = startup_audit.map(|audit| audit.finish());
                    let census = crate::shared::inventory::startup_probe_enabled()
                        .then(|| backend.weight_census(engine_args.device)).transpose()?;
                    crate::shared::inventory::startup_probe(&library, &engine.borrow().devices(), "qwen3_5/ready",
                        crate::shared::inventory::StartupEvidence { history: history.as_ref(),
                            census: census.as_ref(), ..Default::default() })?;
                    if let Some(ready) = ready.take() {
                        let _ = ready.send(Ok(backend.geometry().max_context));
                    }
                    Ok(())
                })
        })();
        crate::shared::serve::forward_initialization(result, ready.is_some(), "dense initialization failed", |error| {
            ready.take().expect("pending readiness").send(Err(error)).map_err(|result| match result { Err(error) => error, Ok(_) => unreachable!("sent an error") })
        })
    });
    let max_context = ready_rx.await.context("dense engine failed before readiness")??;
    let limits = args.prefix.reserve.limits(max_context)?;
    let hub = crate::shared::console::hub(false, || console_layout(&args, &profile.id));
    let router = cuteafd_api::openai::router_for_model(queue, limits, stats, std::time::Duration::from_secs(25),
        hub.clone(), api.serve(profile, &snapshot)?);
    let listener = tokio::net::TcpListener::bind(&args.listen).await?;
    cuteafd_bench::ready(&listener);
    crate::shared::memory_report::log("ready");
    let mut worker = Some(worker);
    tokio::select! {
        served = crate::shared::api::serve_http(listener, api.app(router, hub), "qwen3_5") => served?,
        _ = crate::shared::api::watch_scheduler(&mut worker) => unreachable!(),
    }
    crate::shared::api::finish_scheduler(&mut worker, "qwen3_5").await?;
    Ok(())
}

fn resolved_prefill_settings(rows: usize) -> cuteafd_bench::context::ResolvedSettings {
    cuteafd_bench::context::ResolvedSettings::default()
        .value("prefill-rows", rows).value("prefill-units", rows)
}

fn console_layout(args: &ServeArgs, model: &str) -> Result<crate::shared::console::Layout> {
    use crate::shared::console;
    let mut layout = console::Layout::new("qwen3_5", model.into(), args.snapshot.clone());
    layout.hardware = console::hardware(1 + usize::from(args.split_device.is_some()), 0, true);
    layout.concurrency = usize::from(args.max_sequences);
    layout.speculator = args.draft.as_deref().map(|snapshot| {
        let depth = block_dspark::DsparkConfig::read(snapshot)?.drafts();
        Ok::<_, anyhow::Error>(console::Speculator { name: "dSpark".into(), positions: depth,
            policy: args.draft_length.label(depth) })
    }).transpose()?;
    if args.mtp > 0 {
        layout.speculator = Some(console::Speculator { name: "MTP".into(), positions: usize::from(args.mtp), policy: args.draft_length.label(usize::from(args.mtp)) });
    }
    Ok(layout)
}

pub(crate) fn text_media() -> MediaAdmission<scheduler::Prompt, crate::shared::qwen::Encoder> {
    MediaAdmission::new(EmbeddingCache::new(0), crate::shared::qwen::Encoder::Off, 16)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        serve: ServeArgs,
    }

    #[test]
    fn dense_scheduler_budget_contract() -> Result<()> {
        use cuteafd_loader::{plan::decode_rows::DecodeRowsRequest,
            placement::families::qwen3_5::decode::DecodeCapacity};
        for ranks in [1, 2] {
            for (setting, requested, concurrency) in [("auto", None, 16), ("1", Some(1), 1),
                ("16", Some(16), 16), ("32", Some(32), 16), ("32", Some(32), 32),
                ("64", Some(64), 16), ("64", Some(64), 64)] {
                for draft in [None, Some(1), Some(7)] {
                    let mut argv = vec!["serve", "--snapshot", "/model", "--native-lib", "/lib.so",
                        "--decode-rows", setting, "--max-sequences"];
                    let members = concurrency.to_string();
                    argv.push(&members);
                    if ranks == 2 { argv.extend(["--split-device", "1"]); }
                    let length = draft.map(|d: u32| d.to_string());
                    if let Some(length) = length.as_ref() { argv.extend(["--draft-length", length]); }
                    let args = Cli::try_parse_from(argv)?.serve;
                    let decode = args.decode_shape()?;
                    let planned = cuteafd_loader::plan::resolve_decode_rows("qwen3_5", DecodeRowsRequest {
                        requested, concurrency, decode_lanes: 1, rtx_gpus: ranks, draft_length: draft,
                    })?;
                    assert_eq!(decode.rows(), planned as usize);
                    assert_eq!(decode.capacity(), DecodeCapacity::M64);
                    assert_eq!(args.serving_config(decode).selector_facts().decode, decode);
                    validate_live_rows([1, decode.rows() - 1], decode.rows())?;
                    assert!(validate_live_rows([decode.rows(), 1], decode.rows()).is_err());
                    assert!(validate_live_rows([0], decode.rows()).is_err());
                }
            }
            for setting in ["0", "1", "15", "65", "128", "129", "abc"] {
                let mut argv = vec!["serve", "--snapshot", "/model", "--native-lib", "/lib.so",
                    "--decode-rows", setting, "--max-sequences", "16"];
                if ranks == 2 { argv.extend(["--split-device", "1"]); }
                match Cli::try_parse_from(argv) {
                    Err(_) => {},
                    Ok(cli) => assert!(cli.serve.decode_shape().is_err(), "{setting}"),
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires genuine pinned dense checkpoint headers and exact stock PROGRAMS.json; CPU-only"]
    fn dense_scheduler_budget_real_plan_and_daemon_recipe_agree() -> Result<()> {
        use cuteafd_loader::{
            families::qwen3_5::{Qwen35Checkpoint, weight_layout::{self, DenseFormat}},
            plan::{self, checkpoint::Checkpoint, ExpertPlacement, MediaMode, PlanOptions, layout::LayoutOptions},
            placement::{ResidentWeights, families::qwen3_5::{self, DenseFacts, NativeBuffers, NativeWeights},
                planner::{self, Operation, Pin, PrefillShape, Request, Location, Device, Domain}},
        };
        let root = std::path::PathBuf::from(std::env::var("CUTEAFD_QWEN_DENSE_SNAPSHOT_ROOT")?);
        let manifest_path = std::path::PathBuf::from(std::env::var("CUTEAFD_QWEN_DENSE_STOCK_MANIFEST")?);
        let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&manifest_path)?)?;
        let entries = manifest["programs"].as_array().context("stock programs")?;
        for (model, revision, prefix) in [
            ("Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a", "qwen35"),
            ("Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0", "qwen38"),
            ("Qwen3.8-27B-FP8", "017b9c7af6b5689d5dd426a76e0bc077eb5ca20a", "qwen38"),
        ] {
            let snapshot = root.join(format!("models--Qwen--{model}/snapshots/{revision}"));
            let checkpoint = Checkpoint::open(&snapshot)?;
            let cfg = Qwen35Checkpoint::open(&checkpoint)?.config;
            let format = DenseFormat::detect(&checkpoint)?;
            let kv = cuteafd_core::GqaRowServingLayout::Bf16;
            let (scratch, norm) = qwen3_5::validate_program_inventory(&cfg, entries, prefix, kv, format.fp8())?;
            let weights = NativeWeights::native(&checkpoint, &cfg, norm.clone())?;
            let arena = weight_layout::target_arena(&checkpoint, &cfg, norm, format)?;
            // Compare widths with the same live concurrency/slot count,
            // fixed context/pool/quota and simulated physical inventory.
            for ranks in [1, 2] {
                let mut baseline: Option<planner::ResolvedPlan> = None;
                for (setting, requested) in [("auto", None), ("64", Some(64)),
                    ("1", Some(1)), ("16", Some(16)), ("32", Some(32))] {
                    let mut argv = vec!["serve", "--snapshot", snapshot.to_str().unwrap(), "--native-lib", "/lib.so",
                        "--gqa-kv-cache", "bf16", "--host-cache-bytes", "0", "--prefix-cache-entries", "0",
                        "--max-sequences", "1", "--pool-tokens", "65536", "--max-context-tokens", "32768",
                        "--decode-rows", setting];
                    if ranks == 2 { argv.extend(["--split-device", "1"]); }
                    let args = Cli::try_parse_from(argv)?.serve;
                    let decode = args.decode_shape()?;
                    let serving = args.serving_config(decode);
                    let slots = cuteafd_core::concurrency::state_slots(u64::from(args.max_sequences)) as usize;
                    let mark = NativeBuffers::new_for_kv(&cfg, scratch as usize, slots, 0, kv)?.mark_bytes;
                    let marks = args.prefix.mark_rule(serving.concurrency).slots(mark);
                    let buffers = NativeBuffers::new_for_kv(&cfg, scratch as usize, slots, marks, kv)?;
                    assert_eq!(buffers.head_rows, qwen3_5::VERIFY_ROWS);
                    let scoring = args.prefix.with_scoring(buffers.head_rows, prefill_unit_rows(false), cfg.vocab)?;
                    assert_eq!(scoring.scoring_host_bytes, (64 * cfg.vocab * 4) as u64);
                    let options = PlanOptions { decode_rows: requested, placement: ExpertPlacement::Local,
                        vision: MediaMode::Off, audio: MediaMode::Off,
                        layout: Some(LayoutOptions { rtx_bytes: vec![96 << 30; ranks],
                            host_memory: Some(plan::testing::SimulatedHost::raptor().host_ram),
                            concurrency: serving.concurrency as u64, state_slots: Some(slots as u64),
                            mimo_prefix_entries: 0, prefix_slots: Some(marks as u64), host_cache_bytes: Some(0),
                            context_tokens: 32768, pool_tokens: args.pool_tokens,
                            dense_qwen_kv: kv, dense_qwen_mtp: false, native_mtp_layers: 0,
                            workspace_manifest: Some(manifest_path.clone()), ..Default::default() }),
                        ..Default::default() };
                    let report = plan::plan(&snapshot, &options)?;
                    ensure!(report.fits && report.executable(), "{model}/{ranks}/{setting}: {:?}", report.hints);
                    assert_eq!(report.decode_rows as usize, decode.rows());
                    assert_eq!(report.host_budget_bytes, 0);
                    // Dense contract admission owns the combined HOST/PINNED
                    // budget in phase_ledger, not the legacy generic host_ledger.
                    // The physical scoring extent is checked independently above.
                    assert!(report.host_ledger.is_none());
                    let memory = report.memory_layout.as_ref().context("memory layout")?;
                    let ledger = report.phase_ledger.as_ref().context("phase ledger")?;
                    let facts = DenseFacts { cfg: &cfg, weights: &weights, target_arena: &arena, buffers: &buffers, slots,
                        graph_variant: cuteafd_loader::serving_capacity::qwen35_graphs::variant(&cfg, format.fp8(), kv),
                        graphs_enabled: args.decode_graphs, target_pool: None,
                        record_bytes: kv.record_bytes(cfg.kv_heads, cfg.head_dim) as u64, drafter: None,
                        blas_head: planner::serving::BlasHead::TensorLt, serving: Some(serving.selector_facts()),
                        host_prefix: planner::serving::HostPrefixOwners { quota_bytes: 0, chunk_bytes: 0 }, verify_check: false };
                    let request = Request { context: planner::Context::resolve(cfg.max_context as u64, serving.context),
                        pool: Pin::Exact(65536), onboard: Pin::Auto,
                        prefill: Pin::Exact(PrefillShape { rows: qwen3_5::PREFILL_ROWS as u64, waves: 1 }),
                        operation: Operation::Serving, resident_weight_limit: Some(ResidentWeights(u64::MAX)),
                        spark_reply_formats: Default::default() };
                    // Simulated forecast budgets from the exact planner; this
                    // compares the live owner's recipe, not sampled driver occupancy.
                    let live = if ranks == 2 { qwen3_5::dual::admit_dual(request, ledger.budgets.clone(), facts)?.plan }
                        else { qwen3_5::admit(request, ledger.budgets.clone(), facts)? };
                    assert_eq!(live.pool_tokens, memory.pool_tokens);
                    assert_eq!(live.served_context(), ledger.served_context_tokens);
                    assert_eq!(live.phases, ledger.phases);
                    let host = ledger.budgets.iter().find(|budget| budget.id == "host").context("contract host budget")?;
                    assert_eq!(host.locations, vec![Location::HOST, Location::PINNED]);
                    let growth_host = ledger.phases.iter().find(|row| row.budget == "host" && row.phase == planner::Phase::Growth)
                        .context("contract host Growth")?;
                    let pinned_bytes: u64 = live.facts.allocations.iter().filter(|owner| owner.location == Location::PINNED
                        && owner.view.is_none() && owner.lifetime.contains(planner::Phase::Growth, live.facts.phase_order))
                        .map(|owner| owner.bytes).sum();
                    assert!(growth_host.owned >= pinned_bytes);
                    for rank in 0..ranks {
                        let reported = &memory.devices[rank].items;
                        let admitted = live.items(Location::coordinator(rank as u8))?;
                        assert_eq!(&admitted, reported, "{model}/{ranks}/{setting} rank{rank}");
                    }
                    let selector = |id: &str| id.starts_with("selector.") || id.starts_with("rtx0.selector.");
                    let owners = live.facts.allocations.iter().filter(|owner| selector(&owner.id)).collect::<Vec<_>>();
                    assert_eq!(owners.len(), 24);
                    for suffix in ["selector.output", "selector.landing"] {
                        let owner = owners.iter().find(|owner| owner.id.ends_with(suffix)).unwrap();
                        assert_eq!(owner.bytes, decode.rows() as u64 * 12);
                        assert_eq!(owner.location, if suffix == "selector.output" { Location::coordinator(0) } else { Location::PINNED });
                    }
                    for owner in cuteafd_core::target_sampler_allocations(decode.rows(), cfg.vocab).map_err(anyhow::Error::msg)? {
                        let suffix = format!("selector.sampler.{}", owner.id);
                        let actual = owners.iter().find(|a| a.id.ends_with(&suffix)).unwrap();
                        assert_eq!(actual.bytes, owner.bytes as u64);
                        assert_eq!(actual.location, if owner.pinned { Location::PINNED } else { Location::coordinator(0) });
                    }
                    assert!(!live.facts.allocations.iter().any(|owner| owner.id.starts_with("rtx1.selector.")));
                    for owner in owners {
                        if owner.location.domain == Domain::Pinned {
                            let mappings = live.facts.driver_page_tables.iter()
                                .filter(|mapping| mapping.backing == owner.id).collect::<Vec<_>>();
                            assert!(!mappings.is_empty());
                            assert!(mappings.iter().all(|mapping| mapping.mapped_bytes == owner.bytes));
                        } else {
                            assert_eq!(owner.location.device, Device::Coordinator(0));
                            let backing = live.facts.allocation_granularity.iter().flat_map(|a| &a.backings)
                                .find(|backing| backing.backing == owner.id).unwrap();
                            assert_eq!(backing.requests, vec![owner.bytes]);
                        }
                    }
                    if let Some(base) = baseline.as_ref() {
                        if decode.rows() == 64 { assert_eq!(base.facts, live.facts); }
                        // All nonselector owner extents are compared at the
                        // same fixed pool and contiguous cut in this fixture.
                        assert_eq!(base.decisions, live.decisions);
                        let other = |plan: &planner::ResolvedPlan| {
                            let mut owners = plan.facts.clone();
                            owners.allocations.retain(|a| !selector(&a.id));
                            owners.driver_page_tables.retain(|a| !selector(&a.backing));
                            for tail in &mut owners.allocation_granularity {
                                tail.backings.retain(|backing| !selector(&backing.backing));
                            }
                            owners.allocation_granularity.retain(|tail| !tail.backings.is_empty());
                            owners
                        };
                        assert_eq!(other(base), other(&live), "{model}/{ranks}/{setting}");
                    } else {
                        baseline = Some(live);
                    }
                    println!("{model}/{ranks}/{setting}: exact plan/live owners, M64 head and D={} selector", decode.rows());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn streamed_heads_are_consumed_before_mtp_or_next_tap_tile() {
        let source = include_str!("serve.rs");
        let prefill = source.split_once("    fn prefill_with(").unwrap().1
            .split_once("    /// Retained weight owners").unwrap().0;
        assert!(prefill.contains("prefill_call_units(self.bms_sealer.is_some(), self.drafter.is_some(), placement.len, tokens.len())"));
        assert_eq!(prefill_unit_rows(true), TAP_ROWS);
        assert_eq!(prefill_unit_rows(false), cuteafd_loader::placement::families::qwen3_5::PREFILL_ROWS);
        assert!(prefill.contains("if direct { logit_rows } else { 0 }"));
        assert!(prefill.find("engine.prefill_tapped").unwrap() < prefill.find("engine.project_prefill_head_into").unwrap());
        assert!(prefill.find("engine.project_prefill_head_into").unwrap() < prefill.find("mtp.update_captured").unwrap());
        assert!(prefill.find("engine.project_prefill_head_into").unwrap() < prefill.find("draft.update(&rows)").unwrap());
        assert!(prefill.find("engine.prefill_tapped").unwrap() < prefill.find("engine.record_prefill_head").unwrap());
        assert!(prefill.find("engine.record_prefill_head").unwrap() < prefill.find("mtp.update_captured").unwrap());
        assert!(prefill.find("engine.record_prefill_head").unwrap() < prefill.find("draft.update(&rows)").unwrap());
        let engine = include_str!("engine.rs");
        let head = engine.split_once("    pub(crate) fn record_prefill_head(").unwrap().1
            .split_once("    /// Attention keeps").unwrap().0;
        assert!(head.contains("head_spans(logit_rows, HEAD_ROWS)"));
        assert!(head.find("self.target_head(").unwrap() < head.find("scoring.record(").unwrap());
        assert!(!head.contains("alloc"));
    }

    #[test]
    fn split_prefill_device_logits_carry_rows_straddling_unit_boundaries() -> Result<()> {
        // Cover every split source: BMS mid-page resume, drafter TAP_ROWS tile, and both combined,
        // including `logit_rows > last_unit.len()` (which previously failed closed).
        let cases = [
            // (bms, start, span, tile, logit_rows, expected_units)
            (true, 100usize, 30usize, 64usize, 4usize, vec![0..28, 28..30]),
            (true, 100, 30, 64, 30, vec![0..28, 28..30]),
            (false, 0, TAP_ROWS + 2, TAP_ROWS, 4, vec![0..TAP_ROWS, TAP_ROWS..TAP_ROWS + 2]),
            (true, 100, 28 + TAP_ROWS + 60, TAP_ROWS, 64,
                vec![0..28, 28..28 + TAP_ROWS, 28 + TAP_ROWS..28 + TAP_ROWS + 60]),
            (true, 100, 30, 64, 1, vec![0..28, 28..30]),
            (true, 100, 30, 64, 0, vec![0..28, 28..30]),
        ];
        for (bms, start, span, tile, logit_rows, expected_units) in cases {
            let units = crate::shared::bms_seal::call_units(bms, start, span, tile, 1, 1)?;
            let ranges: Vec<_> = units.iter().map(|u| u.rows.clone()).collect();
            assert_eq!(ranges, expected_units, "bms={bms} start={start} span={span} tile={tile}");
            let mut written = 0usize;
            let mut projected_rows = Vec::new();
            let mut direct_used = false;
            for unit in &units {
                let (unit_head, direct) =
                    super::super::engine::bms_split_unit_head(&unit.rows, span, logit_rows, written);
                if direct {
                    assert!(!direct_used && written == 0 && unit.rows.end == span && unit_head == logit_rows);
                    projected_rows.extend(unit.rows.end - logit_rows..unit.rows.end);
                    written += logit_rows;
                    direct_used = true;
                } else if unit_head > 0 {
                    assert!(unit_head <= unit.rows.len());
                    projected_rows.extend(unit.rows.end - unit_head..unit.rows.end);
                    written += unit_head;
                }
            }
            assert_eq!(written, logit_rows, "bms={bms} start={start} span={span} logit_rows={logit_rows}");
            assert_eq!(projected_rows, (span - logit_rows..span).collect::<Vec<_>>());
            let last_len = units.last().unwrap().rows.len();
            assert_eq!(direct_used, logit_rows > 0 && logit_rows <= last_len);
        }
        Ok(())
    }

    #[test]
    fn prefill_call_units_are_page_aligned_for_all_drafter_and_bms_modes() -> Result<()> {
        const PAGE: usize = cuteafd_core::KV_BMS_SEAL_ROWS;
        assert_eq!(prefill_unit_rows(false), cuteafd_loader::placement::families::qwen3_5::PREFILL_ROWS);
        assert_eq!(prefill_unit_rows(true), TAP_ROWS);
        assert_eq!(prefill_unit_rows(false) % PAGE, 0);
        assert_eq!(prefill_unit_rows(true) % PAGE, 0);

        for drafter in [false, true] {
            let max_unit = prefill_unit_rows(drafter);
            for bms in [false, true] {
                for start in [0usize, 17, 64] {
                    for tokens in [1usize, 64, 65, 86, 128, 129, 4096, 4097, 8192] {
                        let units = prefill_call_units(bms, drafter, start, tokens)?;
                        assert!(!units.is_empty(), "drafter={drafter} bms={bms} start={start} tokens={tokens}");
                        let mut covered = 0usize;
                        let call_end = start + tokens;
                        let page_ids: Vec<u32> = (0..call_end.div_ceil(PAGE) as u32).collect();
                        let mut sealed_pages = Vec::new();
                        for (idx, unit) in units.iter().enumerate() {
                            assert_eq!(unit.rows.start, covered, "non-contiguous unit at idx={idx}");
                            assert!(!unit.rows.is_empty() && unit.rows.len() <= max_unit,
                                "unit {:?} exceeds max_unit={max_unit}", unit.rows);
                            covered = unit.rows.end;
                            if bms {
                                let abs = start + unit.rows.start..start + unit.rows.end;
                                if idx + 1 < units.len() {
                                    assert_eq!(abs.end % PAGE, 0,
                                        "non-final BMS unit {abs:?} must end on a {PAGE}-token boundary");
                                }
                                let seals = cuteafd_core::prefill_seals(abs.clone(), call_end)?;
                                sealed_pages.extend(seals.before);
                                if let Some(after) = seals.after {
                                    sealed_pages.push(after);
                                }
                                let _ = super::super::bms::unit_sealer(0, &page_ids, abs.clone(), call_end)?;
                                let positions: Vec<i64> = abs.clone().map(|p| p as i64).collect();
                                let slots = vec![0i32; positions.len()];
                                let _ = super::super::bms::staging_slots(&positions, &slots, Some((&abs, call_end)))?;
                            }
                        }
                        assert_eq!(covered, tokens, "units did not cover tokens={tokens}");
                        assert_eq!(units.iter().map(|u| u.rows.len()).sum::<usize>(), tokens);

                        let ranges: Vec<_> = units.iter().map(|u| u.rows.clone()).collect();
                        if !bms {
                            let expected: Vec<_> = (0..tokens)
                                .step_by(max_unit)
                                .map(|first| first..tokens.min(first + max_unit))
                                .collect();
                            assert_eq!(ranges, expected,
                                "non-BMS chunking changed for drafter={drafter} start={start} tokens={tokens}");
                        } else {
                            if start % PAGE != 0 {
                                let expected_first_end = call_end.min(start.next_multiple_of(PAGE)) - start;
                                assert_eq!(ranges[0], 0..expected_first_end,
                                    "mid-page BMS resume did not finish open page first for start={start} tokens={tokens}");
                            }
                            let expected_sealed: Vec<usize> = (start / PAGE..call_end / PAGE).collect();
                            assert_eq!(sealed_pages, expected_sealed,
                                "BMS sealed pages mismatch for drafter={drafter} start={start} tokens={tokens}");
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn streamed_suffix_positions_cover_serving_tap_cuts_once() {
        for rows in [1usize, 63, 64, 65, 511, 512, 513, 4096] {
            for wanted in [1, rows.div_ceil(2), rows] {
                for tile in [TAP_ROWS, rows] {
                    let head_first = rows - wanted;
                    let mut positions = Vec::new();
                    for first in (0..rows).step_by(tile) {
                        let end = (first + tile).min(rows);
                        let first_scored = first.max(head_first);
                        if first_scored < end {
                            for span in crate::shared::probe::head_spans(end - first_scored, 64).unwrap() {
                                positions.extend(span.map(|row| 1000 + first_scored - head_first + row));
                            }
                        }
                    }
                    assert_eq!(positions, (1000..1000 + wanted).collect::<Vec<_>>());
                }
            }
        }
    }

    #[test]
    fn prefill_configuration_reports_the_resolved_native_chunk() {
        for rows in [TAP_ROWS, 4096] {
            let settings = super::resolved_prefill_settings(rows);
            settings.assert_resolved();
            assert_eq!(settings.0, vec![("prefill-rows".into(), rows.to_string()),
                ("prefill-units".into(), rows.to_string())]);
        }
    }

    #[test]
    fn reconciliation_reads_dense_admitted_owner_rows() -> Result<()> {
        const CHILD: &str = "CUTEAFD_DENSE_RECONCILIATION_TEST_CHILD";
        if std::env::var_os(CHILD).is_none() {
            // Admission inputs and reconciliation snapshots are process-global.
            let output = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "families::qwen3_5::serve::tests::reconciliation_reads_dense_admitted_owner_rows",
                    "--nocapture"])
                .env(CHILD, "1").output()?;
            ensure!(output.status.success(), "isolated dense reconciliation test failed; child status={}\nstdout:\n{}\nstderr:\n{}", output.status, String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
            return Ok(());
        }
        use cuteafd_loader::placement::{families::qwen3_5, planner};
        use cuteafd_core::memory_layout::{Basis, Category, Item};
        let budgets = qwen3_5::sampled_budgets(80 << 30, 96 << 30, None,
            cuteafd_loader::plan::testing::SimulatedHost::raptor().host_ram)?;
        let gpu = &budgets[0];
        assert_eq!(gpu.id, "rtx0");
        assert_eq!(gpu.locations, vec![planner::Location::coordinator(0)]);
        let owners = cuteafd_loader::placement::reserve::breakdown(gpu.id.clone(),
            cuteafd_core::memory_policy::DeviceKind::Gpu, gpu.physical_bytes, gpu.headroom,
            &[Item::new(Category::Weights, "dense target arena", "", 8 << 30, Basis::Exact),
                Item::new(Category::Reserved, "graph reserve", "graph reserve: qwen3_5.graphs.0",
                    128 << 20, Basis::Exact)]);
        cuteafd_ffi::memory_ledger::fault::set_inputs(serde_json::json!({
            "memory_reconciliation_provenance": {"family": "qwen3_5", "devices": [{"device": 0}]},
            format!("device.{}", gpu.id): owners
        }));
        use crate::shared::memory_report::reconcile;
        for stage in ["ready", "first_request"] {
            reconcile::capture(stage);
            let snapshot = reconcile::snapshot();
            let rows = snapshot[stage]["devices"].as_array().expect("reconciled rows");
            assert_eq!(rows.len(), 1, "exactly one physical GPU, no alias rows");
            let row = &rows[0];
            assert_eq!(row["device"], "rtx0");
            assert_eq!(row["owners"]["weights_bytes"].as_u64(), Some(8 << 30));
            assert_eq!(row["graph_reserve_bytes"].as_u64(), Some(128 << 20));
            assert!(row["charged_bytes"].as_u64().is_some_and(|bytes| bytes > 0));
            assert_eq!(row["provenance"]["family"], "qwen3_5");
            assert!(row.get("delta_vs_measured").is_some());
            assert!(row.get("graph_reserve_slack").is_some());
        }
        Ok(())
    }

    #[test]
    fn explicit_plan_and_serve_host_quotas_have_identical_recipe_owners() -> Result<()> {
        use cuteafd_loader::placement::{families::qwen3_5::{self, DenseFacts, NativeBuffers, NativeWeights},
            planner::{self, Operation, Pin, PrefillShape, Request}};
        use cuteafd_loader::families::{qwen::{GdnGeometry, GdnOutputGate, HybridAttention}, qwen3_5::Qwen35Config};
        let cfg = Qwen35Config { hidden: 4096, intermediate: 12288, vocab: 64,
            attention: vec![HybridAttention::Gdn, HybridAttention::Full], heads: 16, kv_heads: 4, head_dim: 256,
            gdn: GdnGeometry { key_heads: 16, value_heads: 32, key_dim: 128, value_dim: 128,
                conv_kernel: 4, output_gate: GdnOutputGate::Silu }, rope_dim: 64, rope_theta: 10000000.,
            rms_norm_eps: 1e-6, max_context: 262144, mtp_layers: 0, tied_embeddings: false };
        let buffers = NativeBuffers::new(&cfg, 1024, 4, 2)?;
        let weights = NativeWeights { layers: vec![256; 2], norm: 256, head: 256, embedding: 256 };
        let target_arena = cuteafd_loader::serving_capacity::WeightArenaLayout::new("qwen3_5/target/gpu0",
            [("target".into(), 5 * 256)])?;
        // A fixed host inventory: the unit test never samples live memory. Full-context draft
        // pages (a native MTP's records and hidden sidecar) take their own slab in both paths.
        let memory = crate::shared::prefix::budget::HostMemory { total: 128 << 30, available: 120 << 30 };
        let mtp = qwen3_5::DrafterBytes { pools: vec![64 * 4096, 4096 * 2], ..Default::default() };
        for (value, context, drafter) in ["auto", "0", "1GiB"].into_iter()
            .flat_map(|value| ["auto", "131072"].map(|context| (value, context)))
            .flat_map(|(value, context)| [None, Some(&mtp)].map(|drafter| (value, context, drafter))) {
            let geometry = qwen3_5::host_prefix_geometry(&cfg, 4096, buffers.mark_bytes as u64, drafter);
            assert_eq!(geometry.draft_page_bytes, drafter.map_or(0, |_| 64 * 4096 + 8192));
            let cli = crate::cli::Cli::try_parse_from(["cuteafd", "plan", "/model", "--host-cache-bytes", value])?;
            let crate::cli::Commands::Plan(plan) = cli.command else { unreachable!() };
            let serve = Cli::try_parse_from(["serve", "--snapshot", "/model", "--native-lib", "/lib.so",
                "--host-cache-bytes", value, "--max-context-tokens", context])?.serve;
            assert_eq!(plan.host_cache_bytes, serve.prefix.host_cache_bytes);
            let live = serve.prefix.resolve_host_config_with(cuteafd_engine::prefix::FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages,
                page_rows: 64, pages: 4096, page_bytes: geometry.page_bytes as usize,
                mark_bytes: buffers.mark_bytes, draft_bytes: 0, rule: cuteafd_core::prefix::ReuseRule::EXACT,
                mark_store: Default::default(), page_owners: Default::default(),
                draft_page_bytes: geometry.draft_page_bytes as usize }, cfg.max_context, 4, || Ok(memory))?;
            let quota = if value == "0" { 0 } else { geometry.resolve(
                if value == "auto" { None } else { Some(plan.host_cache_bytes.explicit_bytes()) },
                cfg.max_context as u64, 4, memory.total, geometry.chunk_bytes()).unwrap() };
            if value == "auto" { assert!(quota < 32 << 30, "below the cap the quota follows every slab"); }
            let owner = planner::serving::HostPrefixOwners { quota_bytes: quota,
                chunk_bytes: geometry.chunk_bytes().min(quota) };
            assert_eq!(live.as_ref().map_or(0, |c| c.bytes), owner.quota_bytes);
            assert_eq!(live.as_ref().map_or(0, |c| c.chunk_bytes), owner.chunk_bytes);
            let requested_context = planner::Context::resolve(cfg.max_context as u64, serve.max_context);
            assert_eq!(requested_context.pin, if context == "auto" { Pin::Auto } else { Pin::Exact(131072) });
            let admitted = qwen3_5::admit(Request { context: requested_context,
                pool: Pin::Exact(cfg.max_context as u64), onboard: Pin::Auto,
                prefill: Pin::Exact(PrefillShape { rows: 4096, waves: 1 }), operation: Operation::Serving,
                resident_weight_limit: None, spark_reply_formats: Default::default() },
                qwen3_5::forecast_budgets(cuteafd_loader::placement::ArchContext::for_device("sm_120", 96 << 30),
                    96 << 30, 0, cuteafd_loader::plan::testing::SimulatedHost::raptor().host_ram)?,
                DenseFacts { target_pool: None, graph_variant: "fixture".into(), graphs_enabled: true, cfg: &cfg, weights: &weights, target_arena: &target_arena, buffers: &buffers, slots: 4,
                    record_bytes: 4096, drafter: None,
                    blas_head: cuteafd_loader::placement::planner::serving::BlasHead::TensorLt, serving: None, host_prefix: owner, verify_check: false })?;
            assert_eq!(admitted.request.context, requested_context);
            assert_eq!(admitted.served_context(), if context == "auto" { cfg.max_context as u64 } else { 131072 });
            let pinned: u64 = admitted.facts.allocations.iter().filter(|a| a.id.starts_with("host.prefix."))
                .map(|a| a.bytes).sum();
            assert_eq!(pinned, if quota == 0 { 0 } else { quota / owner.chunk_bytes * owner.chunk_bytes });
        }
        Ok(())
    }

    #[test]
    fn dense_anchor_enables_drafting_after_prefill_or_restore() {
        use scheduler::DraftState as _;
        let mut state = DraftState::default();
        assert_eq!(state.pending_rows(), 0);
        state.close(42);
        assert_eq!(state.pending_rows(), 1);
        assert_eq!(state.anchor, Some(42));
    }

    #[test]
    #[ignore = "requires dense target/drafter checkpoints, matching native library and allocated GPU"]
    fn dense_dspark_prefix_frontiers_are_byte_exact() -> Result<()> {
        use cuteafd_loader::{families::qwen3_5::Qwen35Config, plan::checkpoint::Checkpoint};
        let snapshot = std::path::PathBuf::from(std::env::var("CUTEAFD_DENSE_TEST_SNAPSHOT")?);
        let draft_snapshot = std::path::PathBuf::from(std::env::var("CUTEAFD_DENSE_TEST_DRAFT")?);
        let manifest = std::path::PathBuf::from(std::env::var("CUTEAFD_DENSE_TEST_MANIFEST")?);
        // SAFETY: the library outlives every stream, program and allocation owner.
        let library = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        library.cuda_set_device(0)?;
        let programs = library.programs()?.with_manifest(&manifest)?;
        let cfg = Qwen35Config::read(&snapshot)?;
        let checkpoint = Checkpoint::open(&snapshot)?;
        let config = serde_json::from_slice(&std::fs::read(draft_snapshot.join("config.json"))?)?;
        let draft_kv: cuteafd_core::GqaPlaneKvLayout = std::env::var("CUTEAFD_DENSE_TEST_DRAFT_KV_CACHE")
            .unwrap_or_else(|_| "bf16".into()).parse()?;
        let bytes = super::super::engine::DrafterBytes::block_dspark(&draft_snapshot, &config, 4,
            library.sm_count()? as u64, cfg.max_context, draft_kv)?;
        let engine = RefCell::new(DenseEngine::with_prefix(&library, &programs, &checkpoint, cfg,
            Some(262144), Some(bytes), 4, Some(crate::shared::prefix::MarkRule {
                lanes: 4, entries: 4, budget_bytes: 1 << 30, host: false }),
            std::env::var("CUTEAFD_DENSE_TEST_KV_CACHE").unwrap_or_else(|_| "fp8".into()).parse()?, None, false, false)?);
        let draft = {
            let target = engine.borrow();
            let cfg = block_dspark::DsparkConfig::read(&draft_snapshot)?;
            let mask = target.token_embedding().host_rows(&[cfg.mask_token])?;
            Rc::new(super::super::dspark::load_drafter(&target, &programs, &draft_snapshot, 4, mask, draft_kv)?)
        };
        draft.prepare_workspace()?;
        let family = DensePrefix::with_draft(&engine, Some(draft.clone()))?;
        let mut backend = DenseBackend::new(&engine, &library);
        backend.drafter = Some(draft);
        super::super::engine::prefix::check_backend_frontiers(&engine, &[1, 2, 3, 4], &backend, family, true)
    }

    #[test]
    #[ignore = "requires dense MTP checkpoint, matching native library and allocated GPU"]
    fn dense_mtp_serving_prefix_frontiers_are_byte_exact() -> Result<()> {
        use cuteafd_loader::{families::qwen3_5::Qwen35Config, plan::checkpoint::Checkpoint};
        use super::super::engine::mtp::{Admission, MtpCache};
        let snapshot = std::path::PathBuf::from(std::env::var("CUTEAFD_DENSE_TEST_SNAPSHOT")?);
        let manifest = std::path::PathBuf::from(std::env::var("CUTEAFD_DENSE_TEST_MANIFEST")?);
        // SAFETY: the library outlives every stream, program and allocation owner.
        let library = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        library.cuda_set_device(0)?;
        let programs = library.programs()?.with_manifest(&manifest)?;
        let cfg = Qwen35Config::read(&snapshot)?;
        let checkpoint = Checkpoint::open(&snapshot)?;
        let reader = crate::shared::qwen::weights::WeightReader { library: &library, checkpoint: &checkpoint };
        let draft_kv: cuteafd_core::GqaRowKvLayout = std::env::var("CUTEAFD_DENSE_TEST_DRAFT_KV_CACHE")
            .unwrap_or_else(|_| "bf16".into()).parse()?;
        let admission = Admission::new(&reader, &cfg, &programs, draft_kv)?;
        let engine = RefCell::new(DenseEngine::with_prefix(&library, &programs, &checkpoint, cfg,
            Some(262144), Some(admission.bytes.clone()), 4, Some(crate::shared::prefix::MarkRule {
                lanes: 4, entries: 4, budget_bytes: 1 << 30, host: false }),
            std::env::var("CUTEAFD_DENSE_TEST_KV_CACHE").unwrap_or_else(|_| "fp8".into()).parse()?, None, false, false)?);
        let mtp = Rc::new(MtpCache::load(&engine.borrow(), &reader, admission)?);
        let family = DensePrefix::with_mtp(&engine, mtp.clone())?;
        let mut backend = DenseBackend::new(&engine, &library);
        backend.mtp = Some(mtp);
        super::super::engine::prefix::check_backend_frontiers(&engine, &[1, 2, 3, 4], &backend, family, true)
    }

    #[test]
    fn native_mtp_reuses_the_scheduler_selector() {
        let source = include_str!("serve.rs");
        let production = source.split("#[cfg(test)]").next().unwrap();
        assert!(!production.contains("TokenSelector::new("));
        assert!(!production.contains("selector: RefCell"));
        assert!(production.contains("selector.select(&logits, &batch)"));
        let scheduler = include_str!("../../shared/qwen/scheduler.rs");
        assert!(scheduler.contains("engine.draft(&mut seqs, &mut lane.timing, selector)"));
    }

    #[test]
    fn dense_dspark_preserves_drafting_through_boot_capacity() {
        for c in [1, 16, 17, 32, 33, 64] {
            let args = Cli::try_parse_from(["dense", "--snapshot", "checkpoint", "--native-lib", "native.so",
                "--draft", "external", "--draft-length", "3", "--max-sequences", &c.to_string()]).unwrap().serve;
            assert_eq!(usize::from(args.max_sequences), c);
            assert!(args.draft.is_some());
            assert_eq!(args.draft_length.draft_length, Some(3));
        }
    }

    #[test]
    fn native_mtp_is_opt_in_and_excludes_external_drafting() {
        let base = ["dense", "--snapshot", "checkpoint", "--native-lib", "native.so"];
        assert_eq!(Cli::try_parse_from(base).unwrap().serve.mtp, 0);
        for depth in ["1", "2", "3"] {
            assert_eq!(Cli::try_parse_from(base.into_iter().chain(["--mtp", depth])).unwrap().serve.mtp,
                depth.parse::<u8>().unwrap());
        }
        assert!(Cli::try_parse_from(base.into_iter().chain(["--mtp", "4"])).is_err());
        assert!(Cli::try_parse_from(base.into_iter().chain(["--mtp", "1", "--draft", "external"])).is_err());
    }

    #[test]
    fn dense_defaults_to_compact_kv_without_full_prefill_arena() {
        let mut parsed = Cli::try_parse_from(["dense", "--snapshot", "checkpoint", "--native-lib", "native.so"])
            .unwrap().serve;
        crate::commands::bench::assert_resolved_family_seam("qwen3_5", &["max-context-tokens", "pool-tokens"], || {
            parsed.prefix.resolve_entries(parsed.max_sequences as usize);
            assert_eq!(parsed.decode_shape()?.rows(), 64);
            Ok(())
        }).unwrap();
        assert_eq!(parsed.kv_cache, cuteafd_core::GqaRowServingLayout::I8);
        assert_eq!(parsed.resolved_draft_kv_cache(), cuteafd_core::GqaPlaneKvLayout::I8);
        let dspark = Cli::try_parse_from(["dense", "--snapshot", "checkpoint", "--native-lib", "native.so",
            "--draft", "external"]).unwrap().serve;
        assert_eq!(dspark.resolved_draft_kv_cache(), cuteafd_core::GqaPlaneKvLayout::I8);
        let mtp = Cli::try_parse_from(["dense", "--snapshot", "checkpoint", "--native-lib", "native.so",
            "--mtp", "1"]).unwrap().serve;
        assert_eq!(mtp.resolved_draft_kv_cache(), cuteafd_core::GqaPlaneKvLayout::Bf16);
        assert_eq!(mtp.resolved_draft_kv_cache().qwen_mtp().unwrap(), cuteafd_core::GqaRowKvLayout::Bf16);
        let mtp_i8 = Cli::try_parse_from(["dense", "--snapshot", "checkpoint", "--native-lib", "native.so",
            "--mtp", "1", "--draft-kv-cache", "i8"]).unwrap().serve;
        assert!(mtp_i8.resolved_draft_kv_cache().qwen_mtp().is_err());
    }

    #[test]
    fn removed_all_row_launch_option_is_unknown() {
        assert!(Cli::try_parse_from(["dense", "--snapshot", "checkpoint", "--native-lib", "native.so",
            "--full-prefill-logits"]).is_err());
    }

    #[test]
    fn wave1_dense_serve_i4mr_gate_admits_1rtx_9b_and_27b_while_refusing_2rtx_mtp_and_uncertified_widths() {
        let make_snapshot = |hidden: usize, intermediate: usize, heads: usize, values: usize| {
            let dir = tempfile::tempdir().unwrap();
            let cfg = serde_json::json!({
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "model_type": "qwen3_5",
                "text_config": {
                    "model_type": "qwen3_5_text",
                    "hidden_size": hidden,
                    "intermediate_size": intermediate,
                    "num_hidden_layers": 4,
                    "vocab_size": 64,
                    "num_attention_heads": heads,
                    "num_key_value_heads": 4,
                    "head_dim": 256,
                    "linear_num_key_heads": 16,
                    "linear_num_value_heads": values,
                    "linear_key_head_dim": 128,
                    "linear_value_head_dim": 128,
                    "linear_conv_kernel_dim": 4,
                    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                    "full_attention_interval": 4,
                    "hidden_act": "silu",
                    "attention_bias": false,
                    "attn_output_gate": true,
                    "output_gate_type": "swish",
                    "mamba_ssm_dtype": "float32",
                    "rms_norm_eps": 1e-6,
                    "max_position_embeddings": 262144,
                    "mtp_num_hidden_layers": 1,
                    "tie_word_embeddings": false,
                    "rope_parameters": {
                        "rope_type": "default",
                        "rope_theta": 10000000,
                        "partial_rotary_factor": 0.25,
                        "mrope_section": [11, 11, 10],
                        "mrope_interleaved": true
                    }
                }
            });
            std::fs::write(dir.path().join("config.json"), cfg.to_string()).unwrap();
            dir
        };

        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let q35 = make_snapshot(4096, 12288, 16, 32);
        let q38 = make_snapshot(5120, 17408, 24, 48);
        let q4b = make_snapshot(2560, 9216, 16, 32);

        for (label, dir) in [("qwen3_5 9B", &q35), ("qwen3_8 27B", &q38)] {
            let snap = dir.path().to_str().unwrap();
            // 1xRTX i4mr clears the P3-D gate and proceeds past it (failing later on missing tokenizer/API config, NOT BMS rollout).
            let ok_args = Cli::try_parse_from([
                "dense", "--snapshot", snap, "--native-lib", "native.so", "--gqa-kv-cache", "i4mr",
            ]).unwrap().serve;
            let err = rt.block_on(run_serve(ok_args)).unwrap_err();
            assert!(!format!("{err:#}").contains("BMS page format"), "{label} 1xRTX i4mr unexpectedly blocked by P3-D: {err:#}");

            // 2xRTX (--split-device 1) fails closed at the P3-D gate before tokenizer/API load.
            let split_args = Cli::try_parse_from([
                "dense", "--snapshot", snap, "--native-lib", "native.so", "--gqa-kv-cache", "i4mr", "--split-device", "1",
            ]).unwrap().serve;
            let split_err = rt.block_on(run_serve(split_args)).unwrap_err();
            assert!(format!("{split_err:#}").contains("BMS page format"), "{label} 2xRTX: {split_err:#}");

            // Native MTP with i4mr fails closed before tokenizer/API load.
            let mtp_args = Cli::try_parse_from([
                "dense", "--snapshot", snap, "--native-lib", "native.so", "--gqa-kv-cache", "i4mr", "--mtp", "1",
            ]).unwrap().serve;
            let mtp_err = rt.block_on(run_serve(mtp_args)).unwrap_err();
            assert!(format!("{mtp_err:#}").contains("does not support native MTP"), "{label} MTP: {mtp_err:#}");
        }

        // Uncertified 4B width fails closed at the P3-D gate on 1xRTX.
        let uncert_args = Cli::try_parse_from([
            "dense", "--snapshot", q4b.path().to_str().unwrap(), "--native-lib", "native.so", "--gqa-kv-cache", "i4mr",
        ]).unwrap().serve;
        let uncert_err = rt.block_on(run_serve(uncert_args)).unwrap_err();
        assert!(format!("{uncert_err:#}").contains("BMS page format"), "4B 1xRTX: {uncert_err:#}");
    }
}
