//! Flash adapter facts; execution and storage remain in the shared native backend.
use super::{engine, fp8, EngineArgs, GlmNextConfig};
use cuteafd_loader_placement::plan::exlr8::dense::requests::NativeDenseRecords;
use crate::shared::token_io::native::VocabularyPlan;
use anyhow::{ensure, Context, Result};
use cuteafd_loader_placement::plan::checkpoint::CheckpointFormat;
use cuteafd_loader_placement::{plan::exlr8, plan::exlr8::dense::DensePlan, plan::exlr8::dense::DenseRecord, plan::exlr8::dense::DenseSelection, plan::exlr8::native::DenseFacts, plan::exlr8::residency::MetadataInput};
use cuteafd_loader_glm5_flash::{families::glm5_flash::exlr8_native::FlashCharges};
use std::collections::BTreeMap;

#[derive(Debug, thiserror::Error)]
#[error("native Flash EXLR8 prefill is A16 (requested {0:?})")]
pub(super) struct PrefillActivationsError(String);

pub(super) fn prefill_activations(value: &str)
    -> Result<exlr8::PrefillActivations, PrefillActivationsError> {
    match value {
        "a16" => Ok(exlr8::PrefillActivations::A16),
        _ => Err(PrefillActivationsError(value.into())),
    }
}

pub(super) fn normalize(args: &mut EngineArgs) {
    args.kda_fp8 = fp8::KdaFp8::Off;
    args.head_format = super::head::GlmfHeadFormat::Bf16;
    args.kda_fp32_partials = false;
    args.kda_output_shard = false;
    args.kda_prefill_expanded = false;
    args.kda_nvfp4_gate = None;
    args.fp8_prefill = cuteafd_loader_plan::plan::fp8_prefill::Policy::Off;
}

pub fn normalize_head(args: &mut EngineArgs, native_head: bool) {
    if native_head {
        if args.head_format != super::head::GlmfHeadFormat::Bf16 {
            tracing::warn!(requested = args.head_format.setting(), "--fp8-head does not apply to the metadata-selected native head");
        }
    }
    args.head_format = args.head_format.resolve(native_head, 1 + usize::from(args.split_device.is_some()));
}

pub(super) fn publish_resolved(args: &EngineArgs) {
    for (name, value) in resolved_settings(args) { cuteafd_bench::context::set_resolved(name, &value); }
}

pub fn resolved_settings(args: &EngineArgs) -> Vec<(&'static str, String)> {
    vec![("kda-output-shard", args.kda_output_shard.to_string()),
        ("kda-prefill-expanded", args.kda_prefill_expanded.to_string()),
        ("kda-fp32-partials", args.kda_fp32_partials.to_string()),
        ("fp8-head", args.head_format.setting().into()),
        ("kda-fp8", match args.kda_fp8 { fp8::KdaFp8::Off => "off", fp8::KdaFp8::Channel => "channel", fp8::KdaFp8::Row128 => "row128" }.into()),
        ("kda-nvfp4-gate", args.kda_nvfp4_gate.clone().unwrap_or_else(|| "off".into())),
        ("fp8-prefill", args.fp8_prefill.to_string()),
        ("exl3-prefill", args.fitq_prefill.to_string())]
}

pub(super) fn validate_headers(format: CheckpointFormat, legacy: impl FnOnce() -> Result<()>) -> Result<()> {
    if format == CheckpointFormat::Exlr8 { Ok(()) } else { legacy() }
}

pub(super) fn legacy_embedding_source(native: bool,
    legacy: impl FnOnce() -> Result<crate::shared::token_io::EmbedSource>)
    -> Result<Option<crate::shared::token_io::EmbedSource>> {
    if native { Ok(None) } else { legacy().map(Some) }
}

fn embedding_source(records: &[DenseRecord], selection: &DenseSelection, hidden: usize, vocab: usize)
    -> Result<crate::shared::token_io::EmbedSource> {
    let name = selection.vocabulary_names()[0].clone();
    let record = records.iter().find(|record| record.tensor == name).context("native Flash embedding")?;
    ensure!(record.encoding == exlr8::dense::DenseEncoding::RowFp8 && record.shape == [vocab, hidden],
        "native Flash embedding requires the manifest row-FP8 vocabulary");
    let payload = record.components.iter().find(|c| c.suffix == "fp8").context("native Flash embedding payload")?;
    ensure!(payload.source.bytes == vocab.checked_mul(hidden).context("native Flash embedding size overflow")?,
        "native Flash embedding payload extent");
    Ok(crate::shared::token_io::EmbedSource { path: payload.source.path.clone(), offset: payload.source.offset,
        vocab, hidden, snapshot: None, tensor_name: name })
}

pub(super) fn whole_mla(cfg: &GlmNextConfig, layers: usize, attention: engine::GlmfAttention)
    -> BTreeMap<usize, usize> {
    let mut owner = attention.first_owner as usize;
    cfg.attention[..layers].iter().enumerate().filter_map(|(layer, kind)| {
        if attention.mode != cuteafd_loader_placement::placement::AttentionPlacement::Layers
            || *kind != cuteafd_loader_glm5_flash::families::glm5_flash::GlmNextAttention::Mla { return None; }
        let assigned = owner; owner ^= 1; Some((layer, assigned))
    }).collect()
}

pub(super) struct Admission {
    pub facts: DenseFacts,
    pub metadata: MetadataInput,
    pub dense: Vec<NativeDenseRecords>,
    pub charges: FlashCharges,
    pub resident: Vec<cuteafd_loader_glm5_flash::families::glm5_flash::resident::GlmfResidentRank>,
}

impl Admission {
    pub(super) fn new(args: &EngineArgs, cfg: &GlmNextConfig, layers: usize, ranks: usize,
        attention: engine::GlmfAttention, index: engine::IndexCache, manifest: &serde_json::Value) -> Result<Self> {
        ensure!(layers == cfg.layers, "native Flash startup requires the complete backbone");
        ensure!(args.kda_state == engine::KdaState::F32, "native Flash requires F32 KDA state programs");
        let metadata = MetadataInput::open(&args.snapshot, args.exlr8_manifest.as_deref()
            .context("native Flash requires --exlr8-manifest k2, k3 or k4")?)?;
        let first = cfg.dense.iter().position(|dense| !dense).context("Flash routed suffix")?;
        let shared = cuteafd_loader_plan::plan::exlr8_native_plan::shared_expert_resident(&metadata, &(first..layers).collect::<Vec<_>>(), ranks)?;
        let records = DenseRecord::inventory(&args.snapshot)?;
        let config = serde_json::from_slice(&std::fs::read(args.snapshot.join("config.json"))?)?;
        let selection = DenseSelection::from_hf(&config)?;
        let owners = whole_mla(cfg, layers, attention);
        let dense = (0..ranks).map(|rank| NativeDenseRecords::new(&args.snapshot, layers, ranks, rank, &owners))
            .collect::<Result<Vec<_>>>()?;
        let facts = DenseFacts::new(records, selection, layers, shared)?;
        let resident = owners_resident(&facts, &dense.iter().map(|r| r.plan.clone()).collect::<Vec<_>>(), cfg)?;
        let canonical = cuteafd_loader_glm5_flash::families::glm5_flash::resident::native_resident(
            &facts.selection, layers, &facts.plans(&owners)?, &facts.shared_bytes)?;
        ensure!(resident.iter().zip(&canonical).all(|(a, b)| a.weights == b.weights && a.embedding == b.embedding),
            "Flash native runtime owners differ from shared planner residency");
        let charges = FlashCharges::from_manifest(&facts, cfg, &owners, args.prefill_rows,
            args.prefill_waves, args.program_decode_rows(), index.into(), manifest)?;
        Ok(Self { facts, metadata, dense, charges, resident })
    }

    pub(super) fn arena_layouts(&self, cfg: &GlmNextConfig, embedding_rank: usize)
        -> Result<Vec<cuteafd_loader_placement::serving_capacity::WeightArenaLayout>> {
        Self::target_layouts(&self.facts, &self.dense, cfg, embedding_rank)
    }

    /// The loader recipe admission charges; this loader binds its views.
    fn target_layouts(facts: &DenseFacts, dense: &[NativeDenseRecords], cfg: &GlmNextConfig, embedding_rank: usize)
        -> Result<Vec<cuteafd_loader_placement::serving_capacity::WeightArenaLayout>> {
        cuteafd_loader_glm5_flash::families::glm5_flash::weight_layout::native_target(facts, dense, cfg, embedding_rank)
    }

    pub(super) fn load_owners(&self, cfg: &GlmNextConfig)
        -> Result<cuteafd_loader_glm5_flash::placement::families::glm5_flash::admission::NativeLoad> {
        use cuteafd_loader_placement::plan::exlr8::residency::ExpertSet;
        let world = self.dense.len();
        let vocabulary = VocabularyPlan::new(&self.facts.records, &self.facts.selection, world, 0,
            cfg.hidden, cfg.vocab_size)?;
        let shared = (0..world).map(|rank| (0..cfg.layers).filter(|&layer| !cfg.dense[layer])
            .map(|layer| self.metadata.plan(layer, world, rank, ExpertSet::Shared))
            .collect::<std::result::Result<Vec<_>, _>>()).collect::<std::result::Result<Vec<_>, _>>()?;
        cuteafd_loader_glm5_flash::placement::families::glm5_flash::admission::NativeLoad::from_plans(
            &self.dense.iter().map(|rank| rank.plan.clone()).collect::<Vec<_>>(), vocabulary.dense_plan(), &shared)
    }

    pub(super) fn load_shared<'a>(&self, args: &EngineArgs, cfg: &GlmNextConfig,
        library: &'a cuteafd_ffi::NativeLibrary, programs: &cuteafd_ffi::programs::Programs<'_>,
        admitted: &cuteafd_loader_glm5_flash::placement::families::glm5_flash::admission::NativeLoad)
        -> Result<Vec<crate::shared::experts::exlr8::NativeExperts<'a>>> {
        use crate::shared::{experts::exlr8::{NativeExperts, NativePlan}, memory::device::Device};
        let first = cfg.dense.iter().position(|dense| !dense).context("Flash routed suffix")?;
        let devices = std::iter::once(args.device).chain(args.split_device).collect::<Vec<_>>();
        ensure!(devices.len() == self.dense.len(), "native Flash shared owner count");
        devices.into_iter().enumerate().map(|(rank, id)| Device { library, id }.run(|| {
            let plan = NativePlan::new(&args.snapshot, args.exlr8_manifest.as_deref().context("native Flash manifest")?,
                first, cfg.layers, programs, cuteafd_ffi::exlr8::KernelFamily::GlmFlash, self.dense.len(), rank)?;
            ensure!(plan.resident == self.facts.shared_bytes[rank]
                && plan.workspace as u64 == self.charges.ranks[rank].shared_workspace,
                "native Flash shared weights/workspace differ from admission");
            let expected = plan.resident;
            let shared = NativeExperts::load_validated(library, plan, |plans| admitted.validate_shared(plans))?;
            ensure!(shared.resident_bytes() as u64 == expected, "native Flash uploaded shared bytes differ from admission");
            Ok(shared)
        })).collect()
    }

    pub(super) fn load<'a>(&self, library: &'a cuteafd_ffi::NativeLibrary,
        programs: &'a cuteafd_ffi::programs::Programs<'a>, loader: &super::weights::GlmfLoader<'a>,
        cfg: &GlmNextConfig, execution: &cuteafd_loader_placement::placement::LayerExecutionPlan, embedding_device: i32,
        admitted: &cuteafd_loader_glm5_flash::placement::families::glm5_flash::admission::NativeLoad)
        -> Result<(crate::shared::token_io::TokenEmbedding<'a>,
            (super::weights::GlmfWeights<'a>, Vec<Vec<super::weights::GlmfLayer<'a>>>))> {
        use crate::shared::token_io::{native::NativeVocabulary, TokenEmbedding};
        ensure!(&self.load_owners(cfg)? == admitted,
            "native Flash body/shared reader extents differ from admission");
        let plan = VocabularyPlan::new(&self.facts.records, &self.facts.selection, self.dense.len(), 0,
            cfg.hidden, cfg.vocab_size)?;
        admitted.validate_vocabulary(plan.staging_bytes() as u64)?;
        let vocabulary = std::rc::Rc::new(NativeVocabulary::load_prepared_with(
            library, programs, plan, admitted.vocabulary, embedding_device,
            |name, bytes| loader.allocate(library.cuda_get_device()?, name, bytes))?
            .context("native Flash rank0 owns vocabulary")?);
        let source = embedding_source(&self.facts.records, &self.facts.selection, cfg.hidden, cfg.vocab_size)?;
        let embedding = TokenEmbedding::row_fp8_with(library, source, vocabulary.clone(),
            |name, bytes| loader.allocate(library.cuda_get_device()?, name, bytes))?;
        let model = loader.native_model(cfg, execution, &self.dense, vocabulary)?;
        Ok((embedding, model))
    }
}

/// Disjoint owners: body/norm, shared arenas, and the one vocabulary owner.
fn owners_resident(facts: &DenseFacts, body: &[DensePlan], cfg: &GlmNextConfig)
    -> Result<Vec<cuteafd_loader_glm5_flash::families::glm5_flash::resident::GlmfResidentRank>> {
    use cuteafd_loader_glm5_flash::families::glm5_flash::resident::GlmfResidentRank;
    ensure!(body.len() == facts.shared_bytes.len(), "native resident rank count");
    body.iter().enumerate().map(|(rank, plan)| {
        ensure!(plan.rank == rank && plan.world == body.len(), "native resident body rank/world");
        ensure!(plan.tensors.iter().all(|t| !facts.selection.vocabulary_names().contains(&t.tensor)),
            "native body must not own vocabulary");
        let vocabulary = VocabularyPlan::new(&facts.records, &facts.selection, body.len(), rank,
            cfg.hidden, cfg.vocab_size)?;
        let mut resident = GlmfResidentRank { embedding: 0, weights: facts.shared_bytes[rank] };
        for (group, _, bytes) in exlr8::dense::resident_native(&facts.selection, facts.layers, plan)?
            .into_iter().chain(vocabulary.resident_groups(&facts.selection, facts.layers)?) {
            let total = if group == "embedding" { &mut resident.embedding } else { &mut resident.weights };
            *total = total.checked_add(bytes).context("native resident owner sum overflow")?;
        }
        Ok(resident)
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn installed_native_admission_arenas_equal_runtime_requests() -> Result<()> {
        use cuteafd_loader_glm5_flash::{placement::families::glm5_flash::admission::ProcessOwners, placement::families::glm5_flash::GlmfInputs};
        use cuteafd_loader_placement::{placement::planner::allocation_granularity_forecast, placement::Baseline, plan::exlr8::residency::ExpertSet};
        let Some(snapshot) = std::env::var_os("CUTEAFD_EXLR8_FLASH_SNAPSHOT") else { return Ok(()); };
        let snapshot = std::path::Path::new(&snapshot);
        let checkpoint = cuteafd_loader_plan::plan::files::open_coordinator_with_families(cuteafd_loader_glm5_flash::FAMILIES, snapshot, false, false)?;
        let cfg = GlmNextConfig::read(snapshot)?;
        let config = serde_json::from_slice(&std::fs::read(snapshot.join("config.json"))?)?;
        for selected in ["k2", "k3", "k4"] {
            let metadata = MetadataInput::open(snapshot, selected)?;
            for ranks in [1, 2] {
                let first = cfg.dense.iter().position(|dense| !dense).context("native routed suffix")?;
                let shared = cuteafd_loader_plan::plan::exlr8_native_plan::shared_expert_resident(&metadata, &(first..cfg.layers).collect::<Vec<_>>(), ranks)?;
                let facts = DenseFacts::new(DenseRecord::inventory(snapshot)?, DenseSelection::from_hf(&config)?, cfg.layers, shared)?;
                for mode in if ranks == 1 { vec![cuteafd_loader_placement::placement::AttentionPlacement::Heads] }
                    else { vec![cuteafd_loader_placement::placement::AttentionPlacement::Heads, cuteafd_loader_placement::placement::AttentionPlacement::Layers] } {
                    let attention = engine::GlmfAttention { mode, ..Default::default() };
                    let owners = whole_mla(&cfg, cfg.layers, attention);
                    let dense = (0..ranks).map(|rank| NativeDenseRecords::new(snapshot, cfg.layers, ranks, rank, &owners))
                        .collect::<Result<Vec<_>>>()?;
                    let resident = cuteafd_loader_glm5_flash::families::glm5_flash::resident::native_resident(
                        &facts.selection, cfg.layers, &facts.plans(&owners)?, &facts.shared_bytes)?;
                    // Only the target recipe fields participate in this header-only check.
                    let input = GlmfInputs { decode_graphs: true, target_pool_tokens: None, cfg: &cfg, layers: cfg.layers, attention, resident: resident.clone(),
                        gpus: vec![(96 << 30, Baseline::Planned { context_bytes: 0, loaded_bytes: 0 }); ranks],
                        ..native_test_inputs(&cfg, ranks) };
                    let mut process = ProcessOwners::new((512 << 30, 512 << 30), 8 << 30).with_spark_capacities(cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes());
                    process.target(&checkpoint, &input, Some((&facts, &metadata)))?;
                    for home in 0..ranks {
                        let runtime = Admission::target_layouts(&facts, &dense, &cfg, home)?;
                        assert_eq!(process.target_arenas[home], runtime);
                        // Rebuilding records cannot change packing through HashMap iteration.
                        let rebuilt = (0..ranks).map(|rank| NativeDenseRecords::new(snapshot, cfg.layers, ranks, rank, &owners))
                            .collect::<Result<Vec<_>>>()?;
                        assert_eq!(runtime, Admission::target_layouts(&facts, &rebuilt, &cfg, home)?);
                        for (rank, layout) in runtime.iter().enumerate() {
                            let mut bytes = layout.bytes() as u64;
                            let mut tail = allocation_granularity_forecast(&[bytes])?;
                            let shared = &process.shared_arenas[rank];
                            for (id, view) in shared.views() {
                                let layer: usize = id.split(".layer.").nth(1).unwrap().split('.').next().unwrap().parse()?;
                                assert_eq!(view.bytes(), metadata.plan(layer, ranks, rank, ExpertSet::Shared)?.resident_bytes);
                            }
                            bytes += shared.bytes() as u64;
                            tail += allocation_granularity_forecast(&[shared.bytes() as u64])?;
                            let old = resident[rank].weights + if rank == home { resident.iter().map(|r| r.embedding).sum() } else { 0 };
                            eprintln!("FLASH_CHARGE native-target manifest={selected} attention={mode:?} embedding={home} ranks={ranks} rank={rank} old={old} B={bytes} tail={tail} new={} delta={} old_rounding=no",
                                bytes + tail, i128::from(bytes + tail) - i128::from(old));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn native_test_inputs(cfg: &GlmNextConfig, ranks: usize) -> cuteafd_loader_glm5_flash::placement::families::glm5_flash::GlmfInputs<'_> {
        use cuteafd_loader_glm5_flash::placement::families::glm5_flash::GlmfInputs;
        use cuteafd_loader_placement::{placement::planner, placement::Onboard};
        GlmfInputs { decode_graphs: true, target_pool_tokens: None, blas_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::Native, cfg, layers: cfg.layers, attention: Default::default(), resident: vec![], gpus: vec![],
            context: planner::Context::pinned(262_144), resident_weight_limit: None,
            spark_reply_format: cuteafd_core::SparkReplyFormat::Bf16, pending_code: vec![0; ranks],
            local_tp2_exl3: false, headroom_bytes: 0, spark_ranks: 4, prefill_lanes: 2, prefill_rows: 4096,
            decode_rows: 64, partial_bytes: 2, max_context: 262_144, sequences: 8, speculation: false,
            state_slots: 8, mark_slots: 8, pool_marks: false, index: Default::default(), kda_state_bytes: 4,
            shared_replay: false, representation: Default::default(), workspace: vec![], local_workspace: vec![],
            experts: vec![], expert_workspace: 0,
            tp2_workspace: [0; 2], drafter_bytes: 0, drafter_weights: Default::default(), drafter_scratch: vec![0; ranks], drafter_requests: None,
            drafter_bridge: None, requested_pool: None, onboard: Onboard::Auto,
        }
    }

    #[test]
    fn native_headers_never_enter_bf16_or_k6_validation() {
        validate_headers(CheckpointFormat::Exlr8, || panic!("legacy header validator called")).unwrap();
        for format in [CheckpointFormat::HfIndexed, CheckpointFormat::HfSingle] {
            let called = std::cell::Cell::new(false);
            assert!(validate_headers(format, || { called.set(true); anyhow::bail!("legacy validation") }).is_err());
            assert!(called.get());
        }
    }

    #[test]
    fn vocabulary_source_uses_native_manifest_or_legacy_bf16_without_crossing() -> Result<()> {
        use crate::shared::token_io::EmbedSource;
        use exlr8::dense::{DenseComponent, DenseEncoding, DenseExecution, DenseOwnership, DenseRange, ShardSide};
        let root = crate::shared::experts::exlr8::dense_weights::tests::fixture("flash");
        let config = serde_json::from_slice(&std::fs::read(root.path().join("config.json"))?)?;
        let selection = DenseSelection::from_hf(&config)?;
        let name = selection.vocabulary_names()[0].clone();
        let (vocab, hidden) = (256, 8);
        let path = root.path().join("native-vocabulary.bin");
        std::fs::write(&path, vec![17u8; vocab * hidden + 32])?;
        let mut records = vec![DenseRecord { tensor: name.clone(), encoding: DenseEncoding::RowFp8,
            shape: vec![vocab, hidden], side: ShardSide::Output,
            ownership: DenseOwnership::new(DenseExecution::RankZero), channels_per_shard: 128,
            rotation_id: 0, rotation: None, hessian_solved: false, native_blocks: 2,
            components: vec![DenseComponent { suffix: "fp8".into(), dtype: "U8".into(),
                shape: vec![vocab, hidden], source: DenseRange { path: path.clone(), offset: 32,
                    bytes: vocab * hidden }, window: None }] }];
        let source = embedding_source(&records, &selection, hidden, vocab)?;
        assert_eq!((source.path, source.offset, source.snapshot), (path, 32, None));
        assert!(legacy_embedding_source(true, || panic!("native startup attempted BF16 source"))?.is_none());
        let mut meta = cuteafd_loader_io::SafetensorsTensorMetadata { name, dtype: cuteafd_core::DType::Bf16,
            shape: vec![vocab, hidden], byte_offset: 64, byte_length: (vocab * hidden * 2) as u64 };
        let legacy = || EmbedSource::new(root.path(), "legacy.safetensors", &meta, hidden);
        let source = legacy_embedding_source(false, legacy)?.context("legacy embedding")?;
        assert_eq!((source.path, source.offset, source.snapshot),
            (root.path().join("legacy.safetensors"), 64, Some(root.path().to_owned())));
        meta.dtype = cuteafd_core::DType::U8;
        assert!(legacy_embedding_source(false, ||
            EmbedSource::new(root.path(), "legacy.safetensors", &meta, hidden)).is_err());
        records[0].encoding = DenseEncoding::Mxfp8;
        assert!(embedding_source(&records, &selection, hidden, vocab).is_err());
        assert!(embedding_source(&[], &selection, hidden, vocab).is_err());
        records[0].encoding = DenseEncoding::RowFp8;
        records[0].components.clear();
        assert!(embedding_source(&records, &selection, hidden, vocab).is_err());
        Ok(())
    }

    #[test]
    fn native_resident_owners_count_body_shared_and_vocabulary_once() -> Result<()> {
        let root = crate::shared::experts::exlr8::dense_weights::tests::fixture("flash");
        let cfg = GlmNextConfig::read(root.path())?;
        let records = DenseRecord::inventory(root.path())?;
        let config = serde_json::from_slice(&std::fs::read(root.path().join("config.json"))?)?;
        let selection = DenseSelection::from_hf(&config)?;
        // Use real row-FP8 layouts without payload: this is an ownership test.
        let mut records = records;
        for name in selection.vocabulary_names() {
            use exlr8::dense::{DenseComponent, DenseEncoding, DenseOwnership, DenseExecution, DenseRange, ShardSide};
            records.push(DenseRecord { tensor: name.clone(), encoding: DenseEncoding::RowFp8,
                shape: vec![cfg.vocab_size, cfg.hidden], side: ShardSide::Output,
                ownership: DenseOwnership::new(DenseExecution::RankZero), channels_per_shard: 128,
                rotation_id: 0, rotation: None, hessian_solved: false, native_blocks: cfg.vocab_size.div_ceil(128),
                components: vec![
                    DenseComponent { suffix: "fp8".into(), dtype: "U8".into(), shape: vec![cfg.vocab_size, cfg.hidden],
                        source: DenseRange { path: "not-read".into(), offset: 0, bytes: cfg.vocab_size * cfg.hidden }, window: None },
                    DenseComponent { suffix: "scale".into(), dtype: "F32".into(), shape: vec![cfg.vocab_size],
                        source: DenseRange { path: "not-read".into(), offset: 0, bytes: cfg.vocab_size * 4 }, window: None }],
            });
        }
        for world in [1, 2] {
            let shared = (0..world).map(|rank| 123456 + rank as u64 * 256).collect::<Vec<_>>();
            let facts = DenseFacts::new(records.clone(), selection.clone(), cfg.layers, shared.clone())?;
            let body = (0..world).map(|rank| NativeDenseRecords::new(root.path(), cfg.layers, world, rank, &BTreeMap::new())
                .map(|r| r.plan)).collect::<Result<Vec<_>>>()?;
            let mut dense = (0..world).map(|rank| NativeDenseRecords::new(root.path(), cfg.layers, world, rank, &BTreeMap::new()))
                .collect::<Result<Vec<_>>>()?;
            // This sparse header fixture represents only its first KDA and MLA layers.
            for rank in &mut dense {
                rank.layers.retain(|layer| !layer.plain.is_empty() || !layer.projections.is_empty() || layer.kv_b.is_some());
            }
            for embedding_rank in 0..world {
                let layouts = Admission::target_layouts(&facts, &dense, &cfg, embedding_rank)?;
                let vocabulary = VocabularyPlan::new(&facts.records, &selection, world, 0, cfg.hidden, cfg.vocab_size)?;
                let embedding_bytes = cuteafd_loader_placement::plan::exlr8::dense::requests::row_requests(&vocabulary.dense_plan().tensors[0])?
                    .into_iter().map(|(_, bytes)| bytes).sum::<usize>();
                for (rank, layout) in layouts.iter().enumerate() {
                    let expected = body[rank].resident_bytes + if rank == 0 { vocabulary.resident_bytes() - embedding_bytes + 256 } else { 0 }
                        + if rank == embedding_rank { embedding_bytes } else { 0 };
                    assert_eq!(layout.payload_bytes(), expected, "native rank {rank}, embedding rank {embedding_rank}");
                    assert_eq!(layout.bytes(), layout.payload_bytes() + layout.padding_bytes());
                    assert!(layout.views().values().all(|view| view.offset() % 256 == 0));
                }
            }
            let actual = owners_resident(&facts, &body, &cfg)?;
            let canonical = cuteafd_loader_glm5_flash::families::glm5_flash::resident::native_resident(
                &selection, cfg.layers, &facts.plans(&BTreeMap::new())?, &shared)?;
            for rank in 0..world {
                let vocabulary = VocabularyPlan::new(&facts.records, &selection, world, rank, cfg.hidden, cfg.vocab_size)?;
                assert_eq!(actual[rank].weights + actual[rank].embedding,
                    body[rank].resident_bytes as u64 + shared[rank] + vocabulary.resident_bytes() as u64);
                assert_eq!((actual[rank].weights, actual[rank].embedding), (canonical[rank].weights, canonical[rank].embedding));
                assert_eq!(vocabulary.resident_bytes() > 0, rank == 0);
            }
            let full = facts.plans(&BTreeMap::new())?;
            assert!(owners_resident(&facts, &full, &cfg).is_err(), "vocabulary in body would be double counted");
        }
        Ok(())
    }
}
