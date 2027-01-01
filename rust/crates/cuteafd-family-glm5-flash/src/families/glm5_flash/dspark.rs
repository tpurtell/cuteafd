//! dSpark block drafter for GLM 5.3 Flash
//! (RedHatAI/GLM-5.3-Flash-speculator.dspark-preview: Speculators' DSparkDraftModel,
//! five Qwen3 layers of 64 heads x 64, a vanilla rank-256 Markov head and a
//! confidence head).
//!
//! Every target step taps the four-stream mean of the outputs of layers
//! `aux_hidden_state_layer_ids - 1` (vLLM's aux ids name a layer's input:
//! 20, 28, 32, 36, 40, 44 -> outputs of 19, 27, 31, 35, 39, 43) into
//! [`DsparkDrafter::taps`]; [`DsparkDrafter::update`] projects committed rows
//! (`hidden_norm(fc(taps))`) into every draft layer's context K/V, a ring of
//! the sequence's last 2048 positions (the checkpoint's sliding window: every
//! block row sees the same 2048 entries, as in training). A draft step runs
//! the layers over `[anchor, mask x 7]` at the anchor's position, causal
//! inside the block (sliding layers with `sliding_window_non_causal` off),
//! then the target's LM head; block row k predicts token `position + k + 1`
//! (`sample_from_anchor`): the Markov head adds `W2 . W1[previous token]` to
//! each row's logits and the drafts are taken greedily left to right, all on
//! the device. The confidence head predicts each row's acceptance
//! (`sigmoid(w . [h_k, W1[previous]] + b)`) for the draft policy.
//!
//! The embedding and LM head are the target's (the checkpoint's copies are
//! the official GLM 5.3 Flash tensors bit for bit, as in every GLM 5.3 Flash
//! quant), borrowed as the target keeps them ([`TargetHead`]: BF16, or its
//! FP8-only head). The GEMM weights are resident once, BF16 or (default) E4M3
//! packed at load, like the DFlash2 drafter ([`crate::shared::speculation::dflash`]).
//! Drafts only steer speculation: the
//! verify step keeps output identical to plain greedy decoding.
//! python/reference/families/glm5_flash/dspark/reference.py is the oracle.
use crate::shared::speculation::dflash::{ContextRow, Draft, DraftSeq, ReplayDrafter, TargetHead};
use crate::shared::fp8_linear;
use crate::shared::token_io::TokenEmbedding;
use cuteafd_loader_plan::draft_representation::GlmDraftRepresentation;
use cuteafd_ffi::NativeLibrary;
use anyhow::{ensure, Context, Result};
use std::path::Path;
use std::ffi::c_void;
use crate::shared::speculation::dflash::DraftHead;
use cuteafd_core::memory_layout::ArenaTag;
pub use crate::shared::speculation::block_dspark::{
    is_dspark, check_checkpoint, prefetch, DsparkConfig, DsparkDrafter, MAX_SEQUENCES,
};

/// A drafter checkpoint read started ahead of the routed-expert load.
///
/// [`Drafter::load`] reads the drafter's snapshot inline, after the expert
/// packages: the 2.3 GB read then adds its whole duration to readiness. The
/// caller starts it here instead (before the expert load) and hands the handle
/// to [`Drafter::load`], which joins it, so the read runs under the exchange.
pub enum DraftRead {
    Dspark(std::thread::JoinHandle<Result<std::collections::HashMap<String, Vec<u8>>>>),
    Dflash(std::thread::JoinHandle<std::io::Result<Vec<u8>>>),
    /// A SparkNest snapshot: its standalone push group streams the payload, so
    /// nothing is read here (a prefetch would read every byte twice).
    Pushed { dspark: bool },
}

impl DraftRead {
    /// Starts reading the drafter snapshot `snapshot` names (the family's
    /// `prefetch` for whichever drafter it holds), unless it is pushed.
    pub fn start(snapshot: &Path) -> Result<Self> {
        use crate::shared::experts::rtx::push::PushPolicy;
        let dspark = is_dspark(snapshot)?;
        Ok(if PushPolicy::for_snapshot(snapshot)? == PushPolicy::Required { Self::Pushed { dspark } }
            else if dspark { Self::Dspark(prefetch(snapshot)) }
            else { Self::Dflash(crate::shared::speculation::dflash::prefetch(snapshot)) })
    }

    /// The DFlash2 file bytes, for a read started with [`Self::start`] (empty when
    /// pushed); errors when the snapshot is a dSpark drafter.
    pub fn join_dflash(self) -> Result<Vec<u8>> {
        match self {
            Self::Dflash(handle) => Ok(handle.join().map_err(|_| anyhow::anyhow!("drafter read panicked"))??),
            Self::Pushed { dspark: false } => Ok(Vec::new()),
            Self::Dspark(_) | Self::Pushed { dspark: true } =>
                anyhow::bail!("the drafter read was started for dSpark, not DFlash2"),
        }
    }

    /// The prefetched dSpark tensors (empty when pushed).
    fn join_dspark(self) -> Result<Option<std::collections::HashMap<String, Vec<u8>>>> {
        match self {
            Self::Dspark(handle) => Ok(Some(handle.join().map_err(|_| anyhow::anyhow!("drafter read panicked"))??)),
            Self::Pushed { dspark: true } => Ok(Some(Default::default())),
            Self::Dflash(_) | Self::Pushed { dspark: false } => Ok(None),
        }
    }
}

pub(super) fn dflash_arenas<'a>(library: &'a NativeLibrary, snapshot: &Path,
    representation: GlmDraftRepresentation, devices: &[i32])
    -> Result<std::collections::BTreeMap<i32, crate::shared::memory::weight_arena::DeviceWeightArena<'a>>> {
    use crate::shared::memory::{device::Device, weight_arena::DeviceWeightArena};
    crate::shared::speculation::dflash::DflashDrafter::arena_requests(snapshot, representation, devices, 0)?
        .into_iter().map(|(id, requests)| {
            let layout = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(format!("glm5_flash/draft/{id}"), requests)?;
            Ok((id, DeviceWeightArena::new(Device { library, id }, layout, ArenaTag::drafter_weights("glmf/draft"))?))
        }).collect()
}

pub(super) fn draft_allocation<'a>(library: &'a NativeLibrary,
    arenas: &std::collections::BTreeMap<i32, crate::shared::memory::weight_arena::DeviceWeightArena<'a>>,
    device: i32, name: &str, bytes: usize) -> Result<crate::shared::memory::device::Allocation<'a>> {
    crate::shared::memory::weight_arena::weight_allocation(crate::shared::memory::device::Device { library, id: device },
        Some(arenas.get(&device).context("Flash draft arena absent")?), name, bytes, ArenaTag::drafter_weights("glmf/draft"))
}

fn truncate_drafts(mut drafts: Vec<Draft>, depths: &[usize]) -> Result<Vec<Draft>> {
    ensure!(drafts.len() == depths.len(), "{} drafts for {} sequences", drafts.len(), depths.len());
    for (draft, &depth) in drafts.iter_mut().zip(depths) {
        draft.tokens.truncate(depth);
        draft.features.truncate(depth);
        draft.confidence.truncate(depth);
    }
    Ok(drafts)
}

fn check_draft_depths(sequences: usize, depths: &[usize], max_draft: usize) -> Result<()> {
    ensure!(depths.len() == sequences,
        "draft depths count {} differs from {sequences} sequences", depths.len());
    for &depth in depths {
        ensure!((1..=max_draft).contains(&depth), "draft depth {depth} outside 1..={max_draft}");
    }
    Ok(())
}

/// The GLM 5.3 Flash drafter: DFlash2 or dSpark, behind one interface the
/// engine (taps), the serve loop and glmf-golden use.
pub enum Drafter<'a> {
    Dflash2(crate::shared::speculation::dflash::DflashDrafter<'a>),
    RemoteDflash(crate::shared::draft::remote_dflash::RemoteDflash<'a>),
    Dspark(DsparkDrafter<'a>),
}

impl<'a> Drafter<'a> {
    pub(super) fn allocation_receipts(&self,
        devices: cuteafd_loader_placement::placement::planner::CoordinatorDevices<'_>)
        -> Result<Vec<cuteafd_loader_placement::placement::planner::Receipt>> {
        let mut receipts = match self {
            Self::Dflash2(draft) => draft.allocation_receipts(devices, "glm5_flash.draft")?,
            Self::RemoteDflash(draft) => draft.draft.allocation_receipts(devices, "glm5_flash.draft")?,
            Self::Dspark(draft) => {
                let mut inventory = crate::shared::memory::receipts::Inventory::new(devices,
                    "glm5_flash.draft", cuteafd_loader_placement::placement::planner::Lifetime::RESIDENT,
                    cuteafd_core::memory_layout::Category::Weights, "draft weights");
                draft.allocation_receipts(&mut inventory, "weights")?;
                inventory.receipts
            }
        };
        for receipt in &mut receipts {
            use cuteafd_loader_placement::{placement::planner::Lifetime, placement::planner::Phase};
            if receipt.allocation.id.starts_with("glm5_flash/draft/")
                || receipt.allocation.view.as_ref().is_some_and(|view| view.backing.starts_with("glm5_flash/draft/")) {
                receipt.allocation.lifetime = Lifetime { first: Phase::DraftLoad, last: Phase::Growth };
            }
        }
        Ok(receipts)
    }

    pub fn require_live(&self) -> Result<()> {
        match self { Self::RemoteDflash(d) => d.require_live(), Self::Dflash2(d) => d.require_live(), _ => Ok(()) }
    }

    pub fn publish_abort(&self) -> Result<()> {
        match self { Self::RemoteDflash(d) => d.publish_abort(), _ => Ok(()) }
    }

    pub fn synchronize_remote(&self) -> Result<()> {
        match self { Self::RemoteDflash(d) => d.synchronize(), _ => Ok(()) }
    }

    pub fn finish_request(&self) -> Result<()> {
        match self { Self::RemoteDflash(d) => d.finish_request(), _ => Ok(()) }
    }

    pub fn finish_terminal(&self, drained: bool) {
        if let Self::RemoteDflash(d) = self { d.finish_terminal(drained); }
    }

    /// dSpark reports a trained sigmoid; DFlash2 reports raw candidate probability.
    pub fn head_kind(&self) -> cuteafd_core::HeadScore {
        match self {
            Self::Dspark(_) => cuteafd_core::HeadScore::Probability,
            Self::Dflash2(d) => d.score_source(),
            Self::RemoteDflash(d) => d.draft.score_source(),
        }
    }

    /// Loads the drafter `snapshot` names (dSpark when its config says so,
    /// else DFlash2) for a target of `hidden` x `vocab` with `layers` layers:
    /// `slots` ring contexts, draft steps of up to `sequences` sequences.
    #[allow(clippy::too_many_arguments)]
    pub fn load(library: &'a NativeLibrary, programs: &'a cuteafd_ffi::programs::Programs<'a>, target_projection: crate::shared::speculation::dflash::TargetProjection, snapshot: &Path, stream: *mut c_void, slots: usize, sequences: usize,
        embedding: &TokenEmbedding<'_>, hidden: usize, vocab: usize, layers: usize,
        representation: GlmDraftRepresentation, scales: fp8_linear::Fp8Scales, fp8_rows: fp8_linear::Fp8Rows, kv_cache: cuteafd_core::GqaPlaneKvLayout, read: DraftRead)
        -> Result<Self> {
        let read = match read {
            DraftRead::Dspark(_) | DraftRead::Pushed { dspark: true } => Err(read),
            other => Ok(other),
        };
        if let Err(read) = read {
            let cfg = DsparkConfig::read(snapshot)?;
            ensure!(cfg.hidden == hidden && cfg.vocab == vocab && cfg.taps.iter().all(|&l| l < layers),
                "the dSpark drafter does not fit this target");
            let mask = embedding.host_rows(&[cfg.mask_token])?;
            tracing::info!(mask_source = "target mask_token row", mask_token = cfg.mask_token, "drafter mask source");
            let tensors = read.join_dspark()?.context("dSpark drafter read")?;
            let arenas = DsparkDrafter::arena_requests(snapshot, representation, library.cuda_get_device()?)?
                .into_iter().map(|(id, requests)| {
                    let layout = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(
                        format!("glm5_flash/draft/{id}"), requests)?;
                    Ok((id, crate::shared::memory::weight_arena::DeviceWeightArena::new(
                        crate::shared::memory::device::Device { library, id }, layout, ArenaTag::drafter_weights("glmf/draft"))?))
                }).collect::<Result<std::collections::BTreeMap<_, _>>>()?;
            return Ok(Self::Dspark(DsparkDrafter::load_with(library, programs, target_projection, snapshot, tensors, stream, slots,
                sequences.min(MAX_SEQUENCES), mask, representation, scales, fp8_rows, kv_cache,
                |device, name, bytes| draft_allocation(library, &arenas, device, name, bytes))?));
        }
        let cfg = crate::shared::speculation::dflash::DflashConfig::read(snapshot)?;
        ensure!(cfg.hidden == hidden && cfg.vocab == vocab && cfg.taps.iter().all(|&l| l < layers),
            "the DFlash2 drafter does not fit this target");
        let mask = embedding.host_rows(&[cfg.mask_token])?;
        tracing::info!(mask_source = "target mask_token row", mask_token = cfg.mask_token, "drafter mask source");
        let file = read.ok().context("DFlash2 drafter read")?.join_dflash()?;
        let arenas = dflash_arenas(library, snapshot, representation, &[library.cuda_get_device()?])?;
        Ok(Self::Dflash2(crate::shared::speculation::dflash::DflashDrafter::load_with(library, programs, target_projection, snapshot, file, stream, slots,
            sequences, mask, true, representation, scales, fp8_rows, kv_cache,
            |device, name, bytes| draft_allocation(library, &arenas, device, name, bytes))?))
    }

    pub fn prepare_workspace(&self) -> Result<()> {
        match self {
            Self::Dflash2(d) => d.prepare_workspace(),
            Self::RemoteDflash(d) => d.draft.device.run(|| d.draft.prepare_workspace()),
            Self::Dspark(d) => d.prepare_workspace(),
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Dflash2(_) | Self::RemoteDflash(_) => "DFlash2",
            Self::Dspark(_) => "dSpark",
        }
    }

    /// Most sequences one draft step takes.
    pub fn max_batch_sequences(&self) -> usize {
        match self {
            Self::Dflash2(d) => d.max_batch_sequences(),
            Self::RemoteDflash(d) => d.draft.max_batch_sequences(),
            Self::Dspark(d) => d.max_sequences,
        }
    }

    /// How draft steps run the target's BF16 head past one draft block (--draft-head).
    pub fn set_draft_head(&self, mode: DraftHead) {
        match self {
            Self::Dflash2(d) => d.set_draft_head(mode),
            Self::RemoteDflash(d) => d.draft.set_draft_head(mode),
            Self::Dspark(d) => d.set_draft_head(mode),
        }
    }

    /// How the FP8 GEMMs run from now on (--draft-linear): the load's mode or one before it.
    pub fn set_draft_linear(&self, mode: fp8_linear::Fp8Rows) -> Result<()> {
        match self {
            Self::Dflash2(d) => d.set_draft_linear(mode),
            Self::RemoteDflash(d) => d.draft.device.run(|| d.draft.set_draft_linear(mode)),
            Self::Dspark(d) => d.set_draft_linear(mode),
        }
    }

    /// Ring slots (sequences with a drafter context).
    pub fn slots(&self) -> usize {
        match self {
            Self::Dflash2(d) => d.slots,
            Self::RemoteDflash(d) => d.draft.slots,
            Self::Dspark(d) => d.slots,
        }
    }

    /// Arm the selector readback independently for tracing and policy input.
    pub fn set_selector_readback(&self, traced: bool, scored: bool) {
        match self {
            Self::Dflash2(d) => d.set_selector_readback(traced, scored),
            Self::RemoteDflash(d) => d.draft.set_selector_readback(traced, scored),
            Self::Dspark(_) => {}
        }
    }

    pub fn drafts(&self) -> usize {
        match self {
            Self::Dflash2(d) => d.cfg.drafts(),
            Self::RemoteDflash(d) => d.draft.cfg.drafts(),
            Self::Dspark(d) => d.cfg.drafts(),
        }
    }

    /// Rows of one draft block.
    pub fn block(&self) -> usize {
        match self {
            Self::Dflash2(d) => d.cfg.block,
            Self::RemoteDflash(d) => d.draft.cfg.block,
            Self::Dspark(d) => d.cfg.block,
        }
    }

    /// Target layers whose outputs are tapped.
    pub fn taps(&self) -> &[usize] {
        match self {
            Self::Dflash2(d) => &d.cfg.taps,
            Self::RemoteDflash(d) => &d.draft.cfg.taps,
            Self::Dspark(d) => &d.cfg.taps,
        }
    }

    pub fn tap_streams(&self, layer: usize, streams: *const c_void, hc: usize, first: usize, n: usize) -> Result<()> {
        self.tap_streams_at(layer, streams, hc, first, n, 0)
    }

    pub fn tap_streams_at(&self, layer: usize, streams: *const c_void, hc: usize, first: usize, n: usize, to: usize)
        -> Result<()> {
        match self {
            Self::Dflash2(d) => d.tap_streams_at(layer, streams, hc, first, n, to),
            Self::RemoteDflash(d) => d.tap_streams_at(layer, streams, hc, first, n, to),
            Self::Dspark(d) => d.tap_streams_at(layer, streams, hc, first, n, to),
        }
    }

    pub fn retain_context_chunk(&self, positions: std::ops::Range<usize>, end: usize) -> bool {
        let window = match self { Self::Dspark(d) => d.cfg.window, _ => None };
        crate::shared::speculation::retain_context_chunk(window, positions, end)
    }

    /// The drafter whose rings a prefix mark can hold: DFlash2 on the target's cards.
    pub fn kept_rings(&self) -> Option<&crate::shared::speculation::dflash::DflashDrafter<'a>> {
        match self { Self::Dflash2(d) => Some(d), _ => None }
    }

    /// A new sequence takes the rings `slot`.
    pub fn reset_context(&self, slot: usize) -> Result<()> {
        self.kept_rings().map_or(Ok(()), |drafter| drafter.reset_context(slot, 0))
    }

    /// From which of a sequence's first `len` rows on the rings `slot` hold them all.
    pub fn context_start(&self, slot: usize, len: usize) -> Result<Option<usize>> {
        Ok(self.kept_rings().map_or(Ok(None), |drafter| drafter.context_span(slot, len))?.map(|(first, _)| first))
    }

    pub fn update(&self, rows: &[ContextRow]) -> Result<()> {
        match self {
            Self::Dflash2(d) => d.update(rows),
            Self::RemoteDflash(d) => d.update(rows),
            Self::Dspark(d) => d.update(rows),
        }
    }

    pub fn draft_device(&self, sequences: &[DraftSeq], embedding: &TokenEmbedding<'_>, head: TargetHead<'_>)
        -> Result<Vec<Draft>> {
        match self {
            Self::Dflash2(d) => d.draft_device(sequences, embedding, head),
            Self::RemoteDflash(d) => d.draft_device(sequences, embedding, head),
            Self::Dspark(d) => d.draft_device(sequences, embedding, head),
        }
    }

    /// Serving [`Self::draft_device`] compacting `lm_head`, top-k, and candidate selection
    /// to each sequence's live draft depth `depths[i]` (`1..=self.drafts()`) on local DFlash2.
    /// RemoteDflash (which primes full-block head widths) and Dspark fall back to full-block
    /// `draft_device` and truncate each draft to `depths[i]`.
    /// Row-dependent heads (such as FITQ2 K6 trellis or cuBLAS BF16) may vary at rounding ULP
    /// across row counts while target verification remains strictly lossless.
    pub fn draft_device_depths(&self, sequences: &[DraftSeq], depths: &[usize],
        embedding: &TokenEmbedding<'_>, head: TargetHead<'_>) -> Result<Vec<Draft>> {
        check_draft_depths(sequences.len(), depths, self.drafts())?;
        match self {
            Self::Dflash2(d) => d.draft_device_depths(sequences, depths, embedding, head),
            Self::RemoteDflash(d) => truncate_drafts(d.draft_device(sequences, embedding, head)?, depths),
            Self::Dspark(d) => truncate_drafts(d.draft_device(sequences, embedding, head)?, depths),
        }
    }

    pub fn draft_device_diagnostic(&self, sequences: &[DraftSeq], embedding: &TokenEmbedding<'_>,
        head: TargetHead<'_>) -> Result<Vec<Draft>> {
        match self {
            Self::Dflash2(d) => d.draft_device_diagnostic(sequences, embedding, head),
            Self::RemoteDflash(d) => d.draft_device_diagnostic(sequences, embedding, head),
            Self::Dspark(d) => d.draft_device_diagnostic(sequences, embedding, head),
        }
    }

    pub fn put_taps(&self, rows: &[u8]) -> Result<()> {
        match self {
            Self::Dflash2(d) => d.put_taps(rows),
            Self::RemoteDflash(d) => d.put_taps(rows),
            Self::Dspark(d) => d.put_taps(rows),
        }
    }

    pub fn last_hidden(&self, sequences: usize) -> Result<Vec<u8>> {
        match self {
            Self::Dflash2(d) => d.last_hidden(sequences),
            Self::RemoteDflash(d) => d.draft.device.run(|| d.draft.last_hidden(sequences)),
            Self::Dspark(d) => d.last_hidden(sequences),
        }
    }

    /// The drafter as [`ReplayDrafter`] (teacher-forced replays).
    pub fn replay(&self) -> &dyn ReplayDrafter {
        match self {
            Self::Dflash2(d) => d,
            Self::RemoteDflash(d) => d,
            Self::Dspark(d) => d,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn installed_draft_admission_arenas_equal_runtime_requests() -> Result<()> {
        use cuteafd_loader_glm5_flash::{placement::families::glm5_flash::admission::ProcessOwners, placement::families::glm5_flash::drafter_inventory, placement::families::glm5_flash::drafter_tp2_inventory};
        use cuteafd_loader_placement::{placement::planner::allocation_granularity_forecast, serving_capacity::WeightArenaLayout};
        let Some(snapshot) = std::env::var_os("CUTEAFD_FLASH_DRAFT_SNAPSHOT") else { return Ok(()); };
        let snapshot = Path::new(&snapshot);
        let config = serde_json::from_slice(&std::fs::read(snapshot.join("config.json"))?)?;
        let block = is_dspark(snapshot)?;
        let capacity = cuteafd_loader_plan::draft_representation::flash_draft_capacity(&config, Some(8), 8)?;
        for representation in [GlmDraftRepresentation::Fp8Only, GlmDraftRepresentation::Bf16Only] {
            for ranks in 1..=if block { 1 } else { 2 } {
                let mut process = ProcessOwners::new((512 << 30, 512 << 30), 8 << 30).with_spark_capacities(cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes());
                process.draft(snapshot, representation, ranks, ranks == 2)?;
                let charged = process.allocations.iter().find(|owner| owner.id == "glmf.load.draft.file").map(|owner| owner.bytes);
                let read = match DraftRead::start(snapshot)? {
                    DraftRead::Pushed { .. } => None,
                    read @ DraftRead::Dflash(_) => Some(read.join_dflash()?.len() as u64),
                    read @ DraftRead::Dspark(_) => read.join_dspark()?.map(|tensors| tensors.values().map(|t| t.len() as u64).sum()),
                };
                assert_eq!(charged, read, "host memory of the drafter's read");
                let devices = [3, 1];
                let mut runtime = if block { DsparkDrafter::arena_requests(snapshot, representation, devices[0])? }
                    else { crate::shared::speculation::dflash::DflashDrafter::arena_requests(
                        snapshot, representation, &devices[..ranks], 0)? };
                let old = if ranks == 1 {
                    vec![drafter_inventory(&config, capacity.context_slots, capacity.max_batch_sequences,
                        &[188], representation, 2, cuteafd_core::GqaPlaneKvLayout::Bf16)?.0.resident_weights.0]
                } else {
                    drafter_tp2_inventory(snapshot, capacity, &[188, 188], representation, 2,
                        cuteafd_core::GqaPlaneKvLayout::Bf16)?.iter().map(|layout| layout.resident_weights().0).collect()
                };
                for (rank, layout) in process.draft_arenas.iter().enumerate() {
                    let expected = WeightArenaLayout::new(layout.id(), runtime.remove(&devices[rank]).context("runtime draft rank missing")?)?;
                    assert_eq!(*layout, expected, "planner/runtime draft rank {rank}/{ranks}");
                    let bytes = layout.bytes() as u64;
                    let tail = allocation_granularity_forecast(&[bytes])?;
                    eprintln!("FLASH_CHARGE draft={} representation={representation:?} ranks={ranks} rank={rank} old={} B={bytes} tail={tail} new={} delta={} old_rounding=no",
                        if block { "block-dspark" } else { "DFlash" }, old[rank], bytes + tail, i128::from(bytes + tail) - i128::from(old[rank]));
                    assert!(!layout.views().keys().any(|name| name.contains("embed_tokens") || name == "lm_head.weight"));
                }
                assert!(runtime.is_empty());
            }
        }
        Ok(())
    }

    #[test]
    fn drafter_detection_reports_missing_and_corrupt_config() {
        let dir = tempfile::tempdir().unwrap();
        assert!(is_dspark(dir.path()).unwrap_err().to_string().contains("config.json"));
        std::fs::write(dir.path().join("config.json"), b"bad").unwrap();
        assert!(is_dspark(dir.path()).unwrap_err().to_string().contains("parsing drafter"));
    }

    #[test]
    fn reads_the_redhat_config() {
        let dir = std::env::temp_dir().join(format!("cuteafd-dspark-config-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), r#"{
          "aux_hidden_state_layer_ids": [20, 28, 32, 36, 40, 44], "block_size": 8,
          "confidence_head_with_markov": true, "draft_vocab_size": 154880, "enable_confidence_head": true,
          "markov_head_type": "vanilla", "markov_rank": 256, "mask_token_id": 154856, "sample_from_anchor": true,
          "sliding_window_non_causal": false, "speculators_model_type": "dspark",
          "transformer_layer_config": {"head_dim": 64, "hidden_act": "silu", "hidden_size": 4096,
            "intermediate_size": 12288, "layer_types": ["sliding_attention", "sliding_attention",
            "sliding_attention", "sliding_attention", "sliding_attention"], "num_attention_heads": 64,
            "num_hidden_layers": 5, "num_key_value_heads": 64, "rms_norm_eps": 1e-05,
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"}, "sliding_window": 2048,
            "vocab_size": 154880}}"#).unwrap();
        assert!(is_dspark(&dir).unwrap());
        let cfg = DsparkConfig::read(&dir).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(cfg.taps, vec![19, 27, 31, 35, 39, 43]);
        assert_eq!((cfg.block, cfg.drafts(), cfg.qkv_width(), cfg.kv_width()), (8, 8, 12288, 4096));
        assert!(cfg.causal);
        assert_eq!(cfg.mask_token, 154856);
    }

    #[test]
    fn draft_depths_validation_and_truncation_align_all_fields() {
        assert!(check_draft_depths(2, &[1, 7], 7).is_ok());
        assert!(check_draft_depths(2, &[1], 7).unwrap_err().to_string().contains("differs from 2"));
        assert!(check_draft_depths(2, &[0, 3], 7).unwrap_err().to_string().contains("outside 1..=7"));
        assert!(check_draft_depths(2, &[3, 8], 7).unwrap_err().to_string().contains("outside 1..=7"));

        let drafts = vec![
            Draft {
                tokens: vec![10, 11, 12, 13],
                features: vec![[1.0; 4], [2.0; 4], [3.0; 4], [4.0; 4]],
                confidence: vec![0.9, 0.8, 0.7, 0.6],
            },
            Draft {
                tokens: vec![20, 21, 22, 23],
                features: Vec::new(),
                confidence: Vec::new(),
            },
            Draft {
                tokens: vec![30, 31],
                features: vec![[5.0; 4], [6.0; 4]],
                confidence: vec![0.5, 0.4],
            },
        ];
        assert!(truncate_drafts(drafts.clone(), &[1, 2]).is_err());
        let cut = truncate_drafts(drafts, &[2, 1, 4]).unwrap();
        assert_eq!(cut[0].tokens, [10, 11]);
        assert_eq!(cut[0].features.len(), 2);
        assert_eq!(cut[0].confidence, [0.9, 0.8]);
        assert_eq!(cut[1].tokens, [20]);
        assert!(cut[1].features.is_empty());
        assert!(cut[1].confidence.is_empty());
        assert_eq!(cut[2].tokens, [30, 31]);
        assert_eq!(cut[2].features.len(), 2);
        assert_eq!(cut[2].confidence, [0.5, 0.4]);
    }
}
