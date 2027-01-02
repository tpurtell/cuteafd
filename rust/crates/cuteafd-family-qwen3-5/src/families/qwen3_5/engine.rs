//! Initial dense target executor over shared admission, token I/O and GDN state.
//! Slot-indexed native execution; shared scheduling owns admission and page lifetimes.
use super::{block::{Blocks, Planes, Step}, programs::DensePrograms, weights::{DenseWeightReader as _, DenseWeights}};
use crate::shared::{memory::device::{Allocation, Device, Stream}, qwen::{GdnBank, GdnLayout, LayerStateMap},
    qwen::weights::WeightReader, target_head::TargetHead, token_io::{DeviceLogits, EmbedPlacement, EmbedSource, TokenEmbedding}};
use crate::shared::memory::Tag;
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{programs::{Programs, Scalar, VocabularyHead}, CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_loader_placement::{plan::checkpoint::Checkpoint, placement::planner::Operation, placement::planner::Pin, placement::planner::PrefillShape, placement::planner::Request};
use cuteafd_loader_io::{qwen::HybridAttention};
use cuteafd_loader_qwen3_5::{families::qwen3_5::Qwen35Config, placement::families::qwen3_5, placement::families::qwen3_5::DenseFacts, placement::families::qwen3_5::NativeBuffers, placement::families::qwen3_5::NativeWeights, placement::families::qwen3_5::ServingFacts};

const _: () = assert!(qwen3_5::HEAD_WORKSPACE
    == cuteafd_ffi::programs::VOCABULARY_HEAD_WORKSPACE);

const ROWS: usize = 4096;
const HEAD_ROWS: usize = 64;
const PREFIX: &str = "model.language_model.";

#[path = "verify.rs"]
mod verify;
#[path = "dual.rs"]
mod dual;
#[path = "rows.rs"]
mod rows;
#[path = "graphs.rs"]
mod graphs;
#[path = "mtp.rs"]
pub mod mtp;
#[path = "prefix.rs"]
pub mod prefix;
pub use verify::DenseMark;
pub use qwen3_5::DrafterBytes;
use qwen3_5::decode::{DecodeCapacity, DecodeShape};

/// The same resolved serving geometry feeds admission and the scheduler.
/// Native/diagnostic constructors use None and retain the M64 default.
#[derive(Clone, Copy)]
pub struct ServingConfig<'p> {
    pub prefix: &'p crate::shared::prefix::PrefixArgs,
    pub concurrency: usize,
    pub device_sampling: bool,
    pub context: Option<u64>,
    pub decode: DecodeShape,
}

impl ServingConfig<'_> {
    pub(super) fn selector_facts(self) -> ServingFacts {
        ServingFacts { decode: self.decode, device_sampling: self.device_sampling }
    }
}

pub struct DenseEngine<'a> {
    // Drain queued work before fields retaining buffers/weights begin dropping.
    stream: Stream<'a>,
    peer: Option<dual::Peer<'a>>,
    graphs: graphs::Graphs<'a>,
    graph_cycles: std::cell::RefCell<Option<crate::shared::decode_graph::device::EventCycles<'a>>>,
    pub cfg: Qwen35Config,
    pub kv_format: cuteafd_core::GqaRowServingLayout,
    programs: &'a Programs<'a>,
    admitted: DensePrograms,
    embedding: TokenEmbedding<'a>,
    weights: DenseWeights<'a>,
    homes: LayerStateMap,
    bank: GdnBank<'a>,
    // Drop BMS sealers before the KV pools they seal (`RankSealer::new`'s contract).
    bms: Option<super::bms::DenseBms<'a>>,
    kv: Vec<Option<std::rc::Rc<Allocation<'a>>>>,
    planes: Planes,
    _planes: Vec<Allocation<'a>>,
    ids: Allocation<'a>,
    logits: Allocation<'a>,
    head: VocabularyHead<'a>,
    head_rows: usize,
    decode: DecodeShape,
    _head_workspace: Allocation<'a>,
    pub pool_tokens: usize,
    pub admitted_host_config: Option<cuteafd_hostcache::config::Config>,
    pub position: usize,
    slots: Vec<rows::Slot>,
    prefix_arena: Option<std::rc::Rc<Allocation<'a>>>,
    prefix_marks: usize,
    healthy: bool,
    tap_layers: Option<Vec<usize>>,
    verification: verify::Verification<'a>,
}

#[cfg(test)]
mod hook_borrow_tests {
    use super::*;

    #[test]
    fn target_head_workspace_owner_is_not_sync() {
        // Inference becomes ambiguous if a future refactor makes DenseEngine Sync.
        trait AmbiguousIfSync<A> { fn check() {} }
        impl<T: ?Sized> AmbiguousIfSync<()> for T {}
        struct IsSync;
        impl<T: ?Sized + Sync> AmbiguousIfSync<IsSync> for T {}
        let _ = <DenseEngine<'static> as AmbiguousIfSync<_>>::check;
    }

    #[test]
    #[ignore = "requires dense BF16 checkpoint, matching native library and an allocated GPU"]
    fn planner_equals_runtime_actual_dense_allocations() -> Result<()> {
        let snapshot = std::path::PathBuf::from(std::env::var("CUTEAFD_DENSE_TEST_SNAPSHOT")?);
        let manifest = std::path::PathBuf::from(std::env::var("CUTEAFD_DENSE_TEST_MANIFEST")?);
        let library_path = std::env::var("CUTEAFD_NATIVE_LIB")?;
        let cfg = Qwen35Config::read(&snapshot)?;
        let checkpoint = Checkpoint::open(&snapshot)?;
        // SAFETY: the library outlives every program, stream and allocation owner.
        let library = unsafe { NativeLibrary::load(library_path)? };
        library.cuda_set_device(std::env::var("CUTEAFD_CACHE_TEST_DEVICE").unwrap_or_else(|_| "0".into()).parse()?)?;
        let programs = library.programs()?.with_manifest(&manifest)?;
        // Startup compares independently loaded allocation owners to offline
        // native admission, including multislot marks and retained prefixes.
        let mut engine = DenseEngine::with_prefix(&library, &programs, &checkpoint, cfg, None, None, 4,
            Some(crate::shared::prefix::MarkRule { lanes: 4, entries: 4, budget_bytes: 1 << 30, host: false }), std::env::var("CUTEAFD_DENSE_TEST_KV_CACHE").unwrap_or_else(|_| "bf16".into()).parse()?, None, true, false)?;
        assert!(engine.pool_tokens >= 262144);
        let tokens = (1..=9).collect::<Vec<_>>();
        engine.verify_check(&tokens)?;
        engine.multislot_verify_check(&tokens)?;
        let engine = std::cell::RefCell::new(engine);
        prefix::check(&engine, &tokens)?;
        let drained = engine.borrow().stream.drain();
        drained
    }

    #[test]
    fn embedding_stream_and_head_can_be_borrowed_together() {
        // Compile the actual binding pattern without requiring a CUDA fixture.
        fn bind(engine: &DenseEngine<'_>, hidden: CuteafdDeviceBuffer, output: CuteafdDeviceBuffer) -> Result<()> {
            let embedding = engine.token_embedding();
            let stream = engine.target_stream();
            let head = |x, logits, rows| engine.target_head(x, logits, rows);
            head(hidden, output, 1)?;
            embedding.check(&[0])?;
            stream.drain()
        }
        let _: fn(&DenseEngine<'_>, CuteafdDeviceBuffer, CuteafdDeviceBuffer) -> Result<()> = bind;
    }
}

fn alloc_bytes(bytes: usize) -> usize { bytes.max(256) }

impl<'a> DenseEngine<'a> {
    pub(super) fn golden_kv_records(&self, draft: Vec<crate::shared::golden_kv::Owner>) -> serde_json::Value {
        let record = cuteafd_core::KvRecords::gqa_serving_rows(self.kv_format, self.cfg.kv_heads, self.cfg.head_dim);
        let split = if self.homes.gdn_layers.len() == 1 { "whole" } else { "layers" };
        let target = self.kv.iter().zip(&self.homes.layers).enumerate().filter_map(|(layer,(kv,home))|
            kv.as_ref().map(|_| crate::shared::golden_kv::owner(home.owner, "kv", layer, split, record))).collect();
        crate::shared::golden_kv::records(target, vec![], draft)
    }

    /// Build and verify the packed-row program classification for `coordinator_packed_cap`.
    /// Note: this checks packed-row role coverage via `crate::shared::prefill_packing::validate_program_inventory`,
    /// which is distinct from `cuteafd_loader_qwen3_5::placement::families::qwen3_5::validate_program_inventory`.
    fn packed_inventory_for(
        prefix: &'static str,
        fp8: bool,
        kv_format: cuteafd_core::GqaRowServingLayout,
        required_names: &[String],
    ) -> Result<Vec<(String, crate::shared::prefill_packing::ProgramRows)>> {
        use crate::shared::prefill_packing::{self, ProgramRows::*};
        // Attention (including its dense projections) runs inside the member loop;
        // FFN projections, norm and add run on the aggregate row span.
        let inventory = cuteafd_loader_qwen3_5::placement::families::qwen3_5::native_program_inventory_for_kv(
            fp8, kv_format)
            .into_iter().map(|(op, rows)| {
                let role = if matches!(op, "norm" | "add" | "ffn") { PackedRows } else { SequenceLocal };
                (cuteafd_loader_qwen3_5::placement::families::qwen3_5::native_program_name(prefix,
                    op, rows, kv_format, fp8), role)
            }).collect::<Vec<_>>();
        let refs = inventory.iter().map(|(name, role)| (name.as_str(), *role)).collect::<Vec<_>>();
        prefill_packing::validate_program_inventory(required_names.iter().map(String::as_str), &refs)?;
        Ok(inventory)
    }

    pub fn coordinator_packed_cap(&self) -> Result<usize> {
        let inventory = Self::packed_inventory_for(
            self.admitted.prefix,
            self.admitted.format.fp8(),
            self.admitted.kv_format,
            &self.admitted.required_names,
        )?;
        let refs = inventory.iter().map(|(name, role)| (name.as_str(), *role)).collect::<Vec<_>>();
        crate::shared::prefill_packing::coordinator_row_cap(self.programs, refs, 64)
    }

    /// Build-time and cross-family check: validate every dense Qwen (`qwen35_*`,
    /// `qwen38_*`) program against the packed inventory, including complete
    /// decode-only banks when present. Older manifests have no M128 bank.
    pub fn validate_manifest_packing_inventory(manifest: &serde_json::Value) -> Result<()> {
        use cuteafd_core::GqaRowServingLayout;
        use cuteafd_loader_qwen3_5::placement::families::qwen3_5::native_program_names;
        use std::collections::BTreeSet;
        let programs = manifest["programs"].as_array().context("Qwen3.5 packing check: manifest has no programs")?;
        let names: BTreeSet<&str> = programs.iter()
            .map(|entry| entry["name"].as_str().context("Qwen3.5 packing check: program without a name"))
            .collect::<Result<_>>()?;
        let layouts = [
            GqaRowServingLayout::Fp8,
            GqaRowServingLayout::Bf16,
            GqaRowServingLayout::I8,
            GqaRowServingLayout::I8I4,
            GqaRowServingLayout::I4,
            GqaRowServingLayout::I4m,
            GqaRowServingLayout::I8I4m,
            GqaRowServingLayout::I4mr,
        ];
        for prefix in ["qwen35", "qwen38"] {
            let ns = format!("{prefix}_");
            let present: BTreeSet<&str> = names.iter().copied()
                .filter(|name| name.starts_with(&ns))
                .collect();
            if present.is_empty() {
                continue;
            }
            let wide = present.iter().any(|name| name.ends_with("_m128") || name.ends_with("_m128_live"));
            let mut classified = BTreeSet::new();
            let fp8_modes: &[bool] = if present.contains(format!("{prefix}_ffn_fp8_m4096").as_str()) {
                &[false, true]
            } else {
                &[false]
            };
            for &fp8 in fp8_modes {
                for layout in layouts {
                    let writer = format!("{prefix}_attn_post{}", layout.program_suffix());
                    let always = !fp8 && matches!(layout, GqaRowServingLayout::Fp8 | GqaRowServingLayout::Bf16);
                    if !always && !present.contains(writer.as_str()) {
                        continue;
                    }
                    let required = native_program_names(prefix, layout, fp8);
                    for name in &required {
                        ensure!(present.contains(name.as_str()),
                            "Qwen3.5 ({prefix}, fp8={fp8}, layout={layout}): required packed program {name} is missing from manifest");
                    }
                    let inv = Self::packed_inventory_for(prefix, fp8, layout, &required)?;
                    classified.extend(inv.into_iter().map(|(name, _)| name));
                    // These are sequence-local decode programs. Keep them out of
                    // coordinator_packed_cap, including the M128 FFN.
                    if wide && layout.bms_layout().is_none() && (!fp8 || prefix == "qwen38") {
                        for op in qwen3_5::wide_decode_ops(fp8) {
                            let name = qwen3_5::native_program_name(prefix, op, 128, layout, fp8);
                            if op == "full_gqa" {
                                classified.insert(format!("{name}_live"));
                            }
                            classified.insert(name);
                        }
                    }
                }
            }
            for name in &classified {
                ensure!(present.contains(name.as_str()), "Qwen3.5 missing packed program {name}");
            }
            let extra: Vec<&str> = present.iter().copied()
                .filter(|name| !classified.contains(*name))
                .collect();
            ensure!(extra.is_empty(),
                "Qwen3.5 ({prefix}) manifest exports unclassified packed programs: {extra:?}");
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_prefix(library: &'a NativeLibrary, programs: &'a Programs<'a>, checkpoint: &'a Checkpoint,
        cfg: Qwen35Config, requested_pool: Option<u64>, drafter: Option<DrafterBytes>, slots: usize,
        prefix: Option<crate::shared::prefix::MarkRule>, kv_format: cuteafd_core::GqaRowServingLayout,
        serving: Option<ServingConfig<'_>>, verify_check: bool,
        decode_graphs: bool) -> Result<Self> {
        Self::with_owners(library, programs, checkpoint, cfg, requested_pool, drafter, slots, prefix,
            kv_format, serving, verify_check, decode_graphs, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_owners(library: &'a NativeLibrary, programs: &'a Programs<'a>, checkpoint: &'a Checkpoint,
        cfg: Qwen35Config, requested_pool: Option<u64>, drafter: Option<DrafterBytes>, slots: usize,
        prefix: Option<crate::shared::prefix::MarkRule>, kv_format: cuteafd_core::GqaRowServingLayout,
        serving: Option<ServingConfig<'_>>, verify_check: bool,
        decode_graphs: bool, peer_programs: Option<(Device<'a>, &'a Programs<'a>)>) -> Result<Self> {
        Self::with_owners_inner(
            library, programs, checkpoint, cfg, requested_pool, drafter, slots, prefix,
            kv_format, serving, verify_check, decode_graphs, peer_programs, false, DecodeCapacity::M64,
        )
    }

    /// Private BMS candidate constructor admitting rotated `i4mr` for still-private dense Qwen
    /// geometries/topologies (`2×RTX`, uncertified widths) while [`Self::with_owners`] publicly
    /// serves `1×RTX` `qwen3_8` (27B) and `qwen3_5` (9B) `i4mr` and keeps `i8:i4mr` and native MTP
    /// refused everywhere. Compiled only with `--features bms-rht128-candidate`.
    #[cfg(feature = "bms-rht128-candidate")]
    #[allow(dead_code, clippy::too_many_arguments)]
    pub fn with_bms_candidate_owners(library: &'a NativeLibrary, programs: &'a Programs<'a>, checkpoint: &'a Checkpoint,
        cfg: Qwen35Config, requested_pool: Option<u64>, drafter: Option<DrafterBytes>, slots: usize,
        prefix: Option<crate::shared::prefix::MarkRule>, kv_format: cuteafd_core::GqaRowServingLayout,
        serving: Option<ServingConfig<'_>>, verify_check: bool,
        decode_graphs: bool, peer_programs: Option<(Device<'a>, &'a Programs<'a>)>) -> Result<Self> {
        Self::with_owners_inner(
            library, programs, checkpoint, cfg, requested_pool, drafter, slots, prefix,
            kv_format, serving, verify_check, decode_graphs, peer_programs, true, DecodeCapacity::M64,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn with_owners_inner(library: &'a NativeLibrary, programs: &'a Programs<'a>, checkpoint: &'a Checkpoint,
        mut cfg: Qwen35Config, requested_pool: Option<u64>, drafter: Option<DrafterBytes>, slots: usize,
        prefix: Option<crate::shared::prefix::MarkRule>, kv_format: cuteafd_core::GqaRowServingLayout,
        serving: Option<ServingConfig<'_>>, verify_check: bool,
        decode_graphs: bool, peer_programs: Option<(Device<'a>, &'a Programs<'a>)>,
        allow_bms_candidate: bool, capacity: DecodeCapacity) -> Result<Self> {
        let wide = capacity == DecodeCapacity::M128;
        let target_rows = capacity.rows();
        if wide {
            ensure!(cfg!(feature = "dev-qwen-wide-golden"), "M128 requires dev-qwen-wide-golden");
            ensure!(serving.is_none() && peer_programs.is_none() && drafter.is_none() && prefix.is_none()
                && slots == 1 && !verify_check && decode_graphs && kv_format.bms_layout().is_none(),
                "private M128 steps require a single-slot TP1 graph golden without drafts, prefix or BMS");
        }
        let decode = match serving {
            Some(serving) => {
                serving.decode.validate_public(serving.concurrency)?;
                serving.decode
            }
            None => DecodeShape::for_rows(target_rows)?,
        };
        ensure!(decode.capacity() == capacity,
            "dense decode capacity {:?} differs from admitted target bank {capacity:?}", decode.capacity());
        let allow_rotated_i4mr = allow_bms_candidate || qwen3_5::is_public_rht128_i4mr(
            &cfg, kv_format, 1 + usize::from(peer_programs.is_some()));
        let rotated_i4mr = allow_rotated_i4mr && kv_format == cuteafd_core::GqaRowServingLayout::I4mr;
        if kv_format.bms_layout().is_some_and(cuteafd_core::GqaBmsKvLayout::rotated) && !rotated_i4mr {
            cuteafd_core::require_p3d_row_serving("qwen3_5", kv_format, None)?;
        }
        ensure!((1..=cuteafd_core::concurrency::state_slots(cuteafd_core::concurrency::MAX_CONCURRENCY) as usize).contains(&slots), "dense state storage must be in 1..=64 slots");
        if kv_format.bms_layout().is_some() {
            ensure!(
                drafter.as_ref().is_none_or(|draft| draft.gemm_head),
                "dense Qwen GQA_KV_CACHE={kv_format} does not support native MTP (RFC #402 C2)"
            );
        }
        let reader = WeightReader { library, checkpoint };
        let format = super::weights::DenseFormat::detect(checkpoint)?;
        let admitted = dense_programs(&cfg, programs, kv_format, format, allow_rotated_i4mr)?.for_target(&cfg, programs, capacity)?;
        let weight_bytes = NativeWeights::native(checkpoint, &cfg, admitted.norm_dtype.clone())?;
        let target_arena = super::weights::target_arena(checkpoint, &cfg, admitted.norm_dtype.clone(), format)?;
        let required = |name: &str| admitted.required_names.iter().any(|n| n == name)
            || drafter.as_ref().is_some_and(|draft| draft.native_programs.iter().any(|n| n == name));
        programs.load_matching(required)?;
        crate::shared::inventory::preload_native_modules(library)?;
        let device = Device { library, id: library.cuda_get_device()? };
        if let Some((peer, programs)) = peer_programs {
            ensure!(peer.id != device.id, "dense split device must differ from primary");
            device.run(|| library.cuda_enable_peer(peer.id))?;
            peer.run(|| {
                library.cuda_enable_peer(device.id)?;
                let peer_admitted = dense_programs(&cfg, programs, kv_format, format, allow_rotated_i4mr)?;
                // Native MTP is bound to rank zero; its independent record
                // layout must not occupy the target-only peer's module bank.
                programs.load_matching(|name| peer_admitted.required_names.iter().any(|n| n == name))?;
                crate::shared::inventory::preload_native_modules(library)?;
                library.peer_exchange_initialize()
            })?;
            device.run(|| library.peer_exchange_initialize())?;
        }
        let stream = Stream::new(device)?;
        let layout = GdnLayout::with_replay_rows(cfg.gdn, target_rows)?;
        let homes = LayerStateMap::new(&cfg.attention, &vec![0; cfg.attention.len()], 1)?;
        let gdn_mark_bytes = homes.gdn_layers[0].checked_mul(layout.conv_slot_bytes + layout.state_slot_bytes)
            .context("dense prefix mark size overflow")?;
        let shared_scratch = admitted.scratch_bytes.max(drafter.as_ref()
            .map(|draft| usize::try_from(draft.shared_scratch).context("dense MTP shared scratch exceeds usize"))
            .transpose()?.unwrap_or(0));
        let mark_bytes = dense_buffers(&cfg, shared_scratch, slots, 0, kv_format, allow_rotated_i4mr)?.mark_bytes;
        // The live sample fixes the physical witness; the typed admission then
        // consumes it without re-solving for a smaller context or pool.
        let (free, total) = library.cuda_memory_info()?;
        let host = cuteafd_loader_io::formats::mapped_preload::host_memory_before_process()?;
        let mut budgets = qwen3_5::sampled_budgets(free as u64, total as u64, None, host)?;
        if let Some((peer, _)) = peer_programs {
            let (free, total) = peer.run(|| library.cuda_memory_info())?;
            let mut budget = qwen3_5::sampled_budgets(free as u64, total as u64, None, host)?.remove(0);
            budget.id = "rtx1".into();
            budget.locations = vec![cuteafd_loader_placement::placement::planner::Location::coordinator(1)];
            budgets.insert(1, budget);
        }
        let request = Request {
            context: cuteafd_loader_placement::placement::planner::Context::resolve(cfg.max_context as u64,
                serving.map_or(Some(cfg.max_context as u64), |serving| serving.context)),
            pool: requested_pool.filter(|&n| n > 0).map(Pin::Exact).unwrap_or(Pin::Auto),
            onboard: Pin::Auto,
            prefill: Pin::Exact(PrefillShape { rows: ROWS as u64, waves: 1 }),
            operation: Operation::Serving,
            resident_weight_limit: Some(crate::shared::memory::budget::resident_weight_limit()),
            spark_reply_formats: cuteafd_core::spark_reply::requested(),
        };
        let geometry = qwen3_5::host_prefix_geometry_for_kv(&cfg, kv_format, mark_bytes as u64, drafter.as_ref());
        let host_config = serving.map(|serving| serving.prefix.resolve_host_config(
            cuteafd_engine::prefix::FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::of(kv_format.bms_layout().is_some(), true), page_rows: 64, pages: cfg.max_context.div_ceil(64),
                page_bytes: geometry.page_bytes as usize, mark_bytes, draft_bytes: 0,
                rule: cuteafd_engine::prefix::ReuseRule::EXACT,
                mark_store: cuteafd_engine::prefix::MarkStore::Arena, page_owners: Default::default(),
                draft_page_bytes: usize::try_from(geometry.draft_page_bytes)? },
            cfg.max_context, serving.concurrency)).transpose()?.flatten();
        let prefix_marks = prefix.map_or(0, |mut rule| {
            if serving.is_some() { rule.host = host_config.is_some(); }
            rule.slots(mark_bytes)
        });
        let prefix_bytes = prefix_marks.checked_mul(mark_bytes).context("dense prefix arena overflow")?;
        let buffers = if wide {
            NativeBuffers::for_decode_candidate(&cfg, None, shared_scratch, slots, prefix_marks, kv_format, decode.capacity())?
        } else {
            dense_buffers(&cfg, shared_scratch, slots, prefix_marks, kv_format, allow_rotated_i4mr)?
        };
        ensure!(buffers.gdn_mark_bytes == gdn_mark_bytes && buffers.mark_bytes == mark_bytes && buffers.prefix == prefix_bytes,
            "dense native prefix admission differs from state layout");
        let logit_bytes = buffers.logits;
        let solve_started = std::time::Instant::now();
        let graph_variant = cuteafd_loader_qwen3_5::serving_capacity::qwen35_graphs::variant(&cfg, format.fp8(), kv_format);
        let draft_kind = drafter.as_ref().map(|draft| if draft.gemm_head {
            crate::shared::draft::report::Kind::Dspark
        } else { crate::shared::draft::report::Kind::Mtp });
        let graph_variant = if wide { format!("{graph_variant}-m128-golden") } else { graph_variant };
        let facts = DenseFacts { target_pool: None, cfg: &cfg,
            graph_variant: graph_variant.clone(), graphs_enabled: decode_graphs, weights: &weight_bytes, target_arena: &target_arena, buffers: &buffers, slots,
            record_bytes: kv_format.record_bytes(cfg.kv_heads, cfg.head_dim) as u64, drafter,
            blas_head: crate::shared::target_head::TargetHead::configured().blas_head(true),
            serving: serving.map(ServingConfig::selector_facts),
            host_prefix: cuteafd_loader_placement::placement::planner::serving::HostPrefixOwners {
                quota_bytes: host_config.as_ref().map_or(0, |config| config.bytes),
                chunk_bytes: host_config.as_ref().map_or(0, |config| config.chunk_bytes) }, verify_check };
        let (admitted_plan, owners, arenas) = if peer_programs.is_some() {
            let admission = dense_admit_dual(request, budgets, facts, allow_rotated_i4mr)?;
            (admission.plan, admission.owners, Vec::from(admission.arenas))
        } else {
            let plan = match capacity {
                DecodeCapacity::M64 => dense_admit(request, budgets, facts, allow_rotated_i4mr)?,
                #[cfg(feature = "dev-qwen-wide-golden")]
                DecodeCapacity::M128 => qwen3_5::admit_wide_golden(request, budgets, facts)?,
                #[cfg(not(feature = "dev-qwen-wide-golden"))]
                DecodeCapacity::M128 => anyhow::bail!("M128 requires dev-qwen-wide-golden"),
            };
            (plan, vec![0; cfg.attention.len()], vec![target_arena])
        };
        let owners_usize: Vec<usize> = owners.iter().map(|&rank| usize::from(rank)).collect();
        let homes = LayerStateMap::new(&cfg.attention, &owners_usize,
            1 + usize::from(peer_programs.is_some()))?;
        let mut local_cfg = cfg.clone();
        local_cfg.attention = cfg.attention.iter().zip(&owners).filter_map(|(&kind, &rank)| (rank == 0).then_some(kind)).collect();
        // Size rank-0 buffers from uncompacted global `cfg` + `owners_usize` so RHT-128 tables
        // never inherit compacted local indices.
        let mut buffers = if wide { buffers } else {
            dense_buffers_for_owners(&cfg, &owners_usize, 0, shared_scratch, slots, prefix_marks, kv_format, allow_rotated_i4mr)?
        };
        buffers.verify[2] = cfg.attention.len() * target_rows * cfg.hidden * 2;
        let sizes = buffers.planes;
        let prefix_bytes = buffers.prefix;
        let graph_variant = if peer_programs.is_some() { format!("{graph_variant}-layers-rtx2-rank0") } else { graph_variant };
        tracing::info!(solve_us = solve_started.elapsed().as_micros() as u64,
            ledger = %serde_json::to_string(&cuteafd_loader_plan::plan::SolvedPhaseLedger::from(&admitted_plan))?,
            "dense Qwen admitted phase ledger");
        if let (Some(kind), true) = (draft_kind, serving.is_some()) {
            let physical = std::iter::once(device.id).chain(peer_programs.map(|(peer, _)| peer.id)).collect::<Vec<_>>();
            crate::shared::draft::report::publish(draft_report(kind, &physical, &admitted_plan)?);
        }
        cuteafd_loader_placement::placement::reserve::log_plan(&admitted_plan, "qwen3_5");
        cuteafd_ffi::memory_ledger::fault::set_inputs(serde_json::json!({
            "memory_reconciliation_provenance": {
                "schema_version": 1, "family": "qwen3_5",
                "source_commit": cuteafd_core::build_identity().commit(),
                "source_dirty": cuteafd_core::build_identity().dirty(),
                "toolchain": crate::shared::BUILD_TOOLCHAIN,
                "layout": graph_variant, "devices": std::iter::once(device.id).chain(peer_programs.map(|(device, _)| device.id)).map(|device| serde_json::json!({"device": device})).collect::<Vec<_>>(),
                "graph_basis": "uncalibrated bytes, rank-local whole-layer segments"
            }
        }));
        let graphs = graphs::Graphs::new(device, graph_variant, decode_graphs)?;
        let pool_tokens = usize::try_from(admitted_plan.pool_tokens)?;
        tracing::info!(pool_tokens, kv_format = %kv_format, slots, prefix_marks,
            head_rows = buffers.head_rows, kv_bytes_per_token = cfg.full_kv_bytes_per_token(kv_format),
            // Basis for the Ready reconciliation: everything already resident
            // after modules, programs, the engine stream and before weights.
            preweight_used = total.saturating_sub(free),
            "dense Qwen admitted before weight/state allocation");
        let tensor = reader.tensor(&format!("{PREFIX}embed_tokens.weight"))?;
        let source = EmbedSource::new(&checkpoint.snapshot, &tensor.shard, &tensor.meta, cfg.hidden)?;
        // One preplanned backing holds every target layer, the final norm, head and embedding.
        let devices = std::iter::once(device).chain(peer_programs.map(|(device, _)| device)).collect::<Vec<_>>();
        let arenas = arenas.into_iter().zip(&devices).map(|(layout, &device)|
            super::weights::ScopeArena::new(device, layout,
                cuteafd_core::memory_layout::ArenaTag::weights("qwen35/target"))).collect::<Result<Vec<_>>>()?;
        let (embedding, weights) = crate::shared::experts::rtx::push::load_alone(
            &checkpoint.snapshot, &devices, || TokenEmbedding::load_with(library, source, EmbedPlacement::Gpu,
                || reader.dense_native_placed(&cfg, admitted.norm_dtype.clone(), format, &owners, &devices, &arenas),
                |name, bytes| arenas[0].allocate(name, bytes)))?;
        for arena in &arenas { arena.complete()?; }
        drop(arenas);
        let mut allocated = sizes.into_iter().map(|bytes|
            Allocation::new(device, alloc_bytes(bytes), Tag::workspace("qwen35/planes")))
            .collect::<Result<Vec<_>>>()?;
        let views: Vec<_> = allocated.iter().map(|allocation| allocation.buffer).collect();
        let planes = Planes { residual: views[0], norm: views[1], delta: views[2], query: views[3],
            gate: views[4], attention: views[5], scratch: views[6], slots: views[7], seq_first: views[8],
            rope_positions: views[9], kv_slots: views[10], positions: views[11], page_table: views[12] };
        let ids = Allocation::new(device, buffers.ids, Tag::workspace("qwen35/ids"))?;
        let logits = Allocation::new(device, logit_bytes, Tag::workspace("qwen35/logits"))?;
        let head_workspace = Allocation::new(device, buffers.head, Tag::workspace("qwen35/head-workspace"))?;
        // SAFETY: owned workspace is retained after the head and stream, including error cleanup.
        let head = unsafe { library.vocabulary_head_rows(head_workspace.buffer.ptr, cfg.hidden as u32,
            buffers.head_rows as u32, cfg.vocab as u32, crate::shared::target_head::TargetHead::configured().native_mode())? };
        let commit = match (admitted.prefix, wide) {
            ("qwen35", false) => "qwen35_gdn_commit", ("qwen38", false) => "qwen38_gdn_commit",
            ("qwen35", true) => "qwen35_gdn_commit_m128", ("qwen38", true) => "qwen38_gdn_commit_m128",
            _ => anyhow::bail!("unadmitted dense prefix") };
        let bank = GdnBank::new_with_replay_rows(library, programs, stream.raw, cfg.gdn, homes.gdn_layers[0], slots, commit, target_rows)?;
        let kv_layer_bytes = (pool_tokens / 64).checked_mul(kv_format.page_bytes(cfg.kv_heads, cfg.head_dim, 64))
            .context("dense KV layer bytes overflow")?;
        let kv: Vec<Option<std::rc::Rc<Allocation<'a>>>> = cfg.attention.iter().zip(&owners).map(|(&kind, &owner)| -> Result<_> {
            if kind == HybridAttention::Gdn { return Ok(None); }
            Ok(Some(std::rc::Rc::new(Allocation::new(devices[owner as usize],
                kv_layer_bytes, Tag::kv("qwen35/kv"))?)))
        }).collect::<Result<_>>()?;
        let verification = verify::Verification::new_placed(device, &cfg, &local_cfg, slots, capacity)?;
        let (peer, peer_bms_plan) = match peer_programs {
            Some((peer_dev, peer_progs)) => {
                // Size rank-1 buffers from uncompacted global `cfg` + `owners_usize` so rank 1
                // preserves global HF layer indices for RHT-128 sign tables.
                let peer_buffers = dense_buffers_for_owners(
                    &cfg, &owners_usize, 1, shared_scratch, slots, prefix_marks, kv_format, allow_rotated_i4mr,
                )?;
                let p = dual::make_peer(peer_dev, peer_progs, &cfg, &admitted, &peer_buffers, &homes, &stream, &owners, slots, decode_graphs)?;
                (Some(p), peer_buffers.bms)
            }
            None => (None, None),
        };
        let bms = if kv_format.bms_layout().is_some() {
            let mut rank_specs = vec![(device, programs, &stream)];
            if let Some(ref p) = peer {
                rank_specs.push((p.stream.device, p.programs, &p.stream));
            }
            let bms = super::bms::DenseBms::new(
                &cfg, admitted.prefix, kv_format, &rank_specs, &owners_usize, &kv, pool_tokens / 64, slots,
            )?;
            bms.verify_allocated(0, buffers.bms)?;
            if peer.is_some() {
                bms.verify_allocated(1, peer_bms_plan)?;
            }
            Some(bms)
        } else {
            None
        };
        let prefix_arena = if prefix_bytes == 0 { None } else {
            Some(std::rc::Rc::new(Allocation::new(device, prefix_bytes, Tag::prefix("qwen35/prefix"))?))
        };
        // Compare actual allocation owners, not a second evaluation of the
        // planner recipe. This gate also runs for every golden/serving startup.
        ensure!(weights.layers.iter().map(|layer| layer.bytes() as u64).collect::<Vec<_>>() == weight_bytes.layers
            && weights.norm.buffer.bytes as u64 == weight_bytes.norm
            && weights.head.buffer.bytes as u64 == weight_bytes.head
            && embedding.device_bytes() as u64 == weight_bytes.embedding,
            "dense native planner weights differ from actual runtime allocations");
        ensure!(allocated.iter().map(|a| a.buffer.bytes).collect::<Vec<_>>() == buffers.planes
            && ids.buffer.bytes == buffers.ids && logits.buffer.bytes == buffers.logits
            && head_workspace.buffer.bytes == buffers.head
            && verification.allocated_bytes() == buffers.verify
            && prefix_arena.as_ref().map_or(0, |a| a.buffer.bytes) == buffers.prefix,
            "dense native planner workspace/prefix differs from actual runtime allocations");
        let gdn_layers = homes.gdn_layers[0];
        ensure!(bank.allocated_bytes() == [buffers.state_per_layer.checked_mul(slots)
            .and_then(|n| n.checked_mul(gdn_layers)).context("dense GDN state inventory overflow")?,
            buffers.replay_per_layer.checked_mul(gdn_layers).context("dense GDN replay inventory overflow")?,
            buffers.commit],
            "dense native planner recurrence/replay differs from actual runtime allocations");
        ensure!(kv.iter().flatten().map(|a| a.buffer.bytes).sum::<usize>()
            == (pool_tokens / 64) * cfg.full_kv_page_bytes(kv_format, 64),
            "dense native planner KV differs from actual runtime allocations");
        tracing::info!("dense native planner equals actual weight, KV, state, replay, workspace and prefix allocations");
        cfg.max_context = usize::try_from(admitted_plan.served_context())?;
        let graph_cycles = if graphs.enabled {
            let streams = std::iter::once((stream.device.id, stream.raw)).chain(peer.iter().map(|p| (p.stream.device.id,p.stream.raw))).collect::<Vec<_>>();
            Some(crate::shared::decode_graph::device::EventCycles::new(device.library, &streams)?)
        } else { None };
        Ok(Self { stream, peer, graphs, graph_cycles: std::cell::RefCell::new(graph_cycles), cfg, kv_format, programs, admitted, embedding, weights, homes, bank, kv, bms, planes,
            _planes: std::mem::take(&mut allocated), ids, logits, head, head_rows: buffers.head_rows, decode, _head_workspace: head_workspace,
            pool_tokens, admitted_host_config: host_config, position: 0, slots: vec![rows::Slot { position: 0, pages: Vec::new() }; slots],
            prefix_arena, prefix_marks, healthy: true, tap_layers: None, verification })
    }

    /// Retained target weight owners: one arena backing plus a view per tensor.
    pub fn weight_receipts(&self, devices: cuteafd_loader_placement::placement::planner::CoordinatorDevices<'_>)
        -> Result<Vec<cuteafd_loader_placement::placement::planner::Receipt>> {
        let mut inventory = crate::shared::memory::receipts::Inventory::new(devices, "qwen3_5.target",
            cuteafd_loader_placement::placement::planner::Lifetime::RESIDENT,
            cuteafd_core::memory_layout::Category::Weights, "dense weights");
        self.weights.inventory(&mut inventory)?;
        let mut receipts = inventory.receipts;
        receipts.extend(self.embedding.allocation_receipts(devices, "qwen3_5.embedding")?);
        Ok(receipts)
    }

    pub fn set_tap_layers(&mut self, layers: Vec<usize>) -> Result<()> {
        ensure!(layers.iter().all(|&layer| layer < self.cfg.attention.len()), "dense tap outside target");
        self.tap_layers = Some(layers);
        Ok(())
    }

    pub fn slot_count(&self) -> usize { self.slots.len() }
    pub fn decode_rows(&self) -> usize { self.decode.rows() }
    pub fn head_rows(&self) -> usize { self.head_rows }
    pub fn device_logits(&self, rows: usize) -> DeviceLogits {
        DeviceLogits { ptr: self.logits.buffer.ptr, rows, vocab: self.cfg.vocab,
            stride: self.cfg.vocab, stream: self.stream.raw, greedy: None }
    }
    pub(super) fn has_bms(&self) -> bool { self.bms.is_some() }

    /// The scheduler calls this only after accepting the host commit. Every
    /// rank's writer has returned; validate the whole list before issuing.
    pub(super) fn commit_bms(&mut self, seals: &[crate::shared::bms_seal::BmsSeal]) -> Result<()> {
        ensure!(self.healthy && self.verification.pending.is_none(), "dense BMS requires committed healthy state");
        let bms = self.bms.as_ref().context("dense Qwen BMS sealer unavailable")?;
        let plan = bms.plan_commit(seals)?;
        self.healthy = false;
        let scope = bms.issue(plan)?;
        scope.seal_commit()?;
        scope.finish()?;
        self.healthy = true;
        Ok(())
    }
    pub(super) fn bms_mark_regions(&self, slot: usize) -> Result<Vec<(CuteafdDeviceBuffer, cuteafd_core::BmsMarkSegment)>> {
        self.bms.as_ref().map_or_else(|| Ok(Vec::new()), |bms| bms.mark_regions(slot))
    }
    pub(super) fn stage_bms_slots(&self, positions: &[i64], slots: &[i32],
        prefill: Option<(&std::ops::Range<usize>, usize)>) -> Result<()> {
        if let Some(bms) = &self.bms {
            bms.upload_staging_slots(positions, slots, prefill)?;
        }
        Ok(())
    }
    pub fn slot_position(&self, slot: usize) -> Result<usize> {
        self.slots.get(slot).map(|state| state.position).context("dense slot outside admission")
    }
    pub fn require_live(&self) -> Result<()> {
        ensure!(self.healthy, "dense target cannot resume after failed native work");
        Ok(())
    }

    /// The one target-owned embedding table; the drafter must not clone its storage.
    pub fn token_embedding(&self) -> &TokenEmbedding<'a> { &self.embedding }

    /// Borrow the target stream, retaining its device scope and drain operations.
    pub fn target_stream(&self) -> &Stream<'a> { &self.stream }

    /// Queue the borrowed target head over already-normalized BF16 hidden rows.
    /// Source and destination storage must remain live until the target stream drains.
    /// The FFI-owned head workspace is reused in target-stream order, so borrowing
    /// the embedding concurrently needs no mutable engine borrow or storage copy.
    pub fn target_head(&self, hidden: CuteafdDeviceBuffer,
        output: CuteafdDeviceBuffer, rows: usize) -> Result<DeviceLogits> {
        ensure!((1..=self.head_rows).contains(&rows), "target head rows outside admission");
        ensure!(hidden.device_id == self.stream.device.id && output.device_id == self.stream.device.id,
            "target head buffers must reside on the target device");
        ensure!(!hidden.ptr.is_null() && hidden.bytes >= rows * self.cfg.hidden * 2,
            "target head hidden extent differs from dense geometry");
        ensure!(!output.ptr.is_null() && output.bytes >= rows * self.cfg.vocab * 4,
            "target head logits extent differs from dense vocabulary");
        self.stream.device.run(|| {
            // SAFETY: checked extents stay live through drain; !Sync engine serializes FFI workspace use on its one target stream.
            unsafe { crate::shared::target_head::launch(TargetHead::configured(), &self.head,
                hidden.ptr, self.weights.head.buffer.ptr, output.ptr.cast(), rows, self.stream.raw) }
        })?;
        Ok(DeviceLogits { ptr: output.ptr, rows, vocab: self.cfg.vocab, stride: self.cfg.vocab,
            stream: self.stream.raw, greedy: None })
    }

    fn put(&self, buffer: CuteafdDeviceBuffer, bytes: &[u8]) -> Result<()> {
        ensure!(bytes.len() <= buffer.bytes, "dense step table exceeds admitted capacity");
        let stream = if buffer.device_id == self.stream.device.id { &self.stream }
            else { &self.peer.as_ref().context("dense upload owner")?.stream };
        // SAFETY: ordered upload owns staging until the destination stream consumes it.
        stream.device.run(|| unsafe { stream.device.library.copy_h2d_ordered(buffer, bytes, stream.raw) })
    }

    fn tables(&self, rows: usize) -> Result<()> {
        let first = self.position;
        let end = first.checked_add(rows).context("dense position overflow")?;
        ensure!(end <= self.cfg.max_context && end <= self.pool_tokens, "dense sequence exceeds admitted cache/context");
        for rank in 0..self.homes.gdn_layers.len() {
            let planes = self.owner_planes(rank);
            self.put(planes.slots, &vec![0; rows * 4])?;
            self.put(planes.seq_first, &vec![0; rows * 4])?;
            let positions = (first..end).map(i64::try_from).collect::<std::result::Result<Vec<_>, _>>()?;
            let position_bytes: Vec<_> = positions.iter().flat_map(|v| v.to_le_bytes()).collect();
            self.put(planes.positions, &position_bytes)?;
            self.put(planes.kv_slots, &position_bytes)?;
            let rope: Vec<_> = (first..end).map(i32::try_from).collect::<std::result::Result<Vec<_>, _>>()?
                .into_iter().flat_map(|p| [p; 3]).flat_map(i32::to_le_bytes).collect();
            self.put(planes.rope_positions, &rope)?;
            let pages: Vec<_> = (0..end.div_ceil(64)).map(i32::try_from).collect::<std::result::Result<Vec<_>, _>>()?
                .into_iter().flat_map(i32::to_le_bytes).collect();
            self.put(planes.page_table, &pages)?;
        }
        Ok(())
    }

    /// Install scheduler-owned pages only at a committed frontier. Empty pages
    /// are reserved for the single-slot qualification executor's identity map.
    pub fn bind_slot(&mut self, slot: usize, pages: &[u32]) -> Result<()> {
        ensure!(slot < self.slots.len() && !pages.is_empty(), "dense slot/page binding outside admission");
        ensure!(pages.len() <= self.cfg.max_context.div_ceil(64)
            && pages.iter().all(|&page| (page as usize) < self.pool_tokens / 64), "dense assigned pages outside pool/context");
        ensure!(self.healthy && self.verification.pending.is_none(), "dense page binding requires committed healthy state");
        let live_pages = self.slots[slot].position.div_ceil(64);
        ensure!(live_pages <= pages.len(), "dense page binding truncates live context");
        ensure!(live_pages == 0 || self.slots[slot].pages.get(..live_pages) == Some(&pages[..live_pages]),
            "dense page binding changes a live KV prefix");
        ensure!(pages.iter().enumerate().all(|(index, page)| !pages[..index].contains(page)),
            "dense page binding aliases physical pages");
        // Host metadata only: the page table reaches the device through an ordered
        // upload on the one target stream, after every queued reader of the old one.
        self.verification.invalidate()?;
        self.slots[slot].pages = pages.to_vec();
        Ok(())
    }

    pub fn reset_slot(&mut self, slot: usize) -> Result<()> {
        ensure!(slot < self.slots.len(), "dense reset outside admitted slots");
        ensure!(self.healthy && self.verification.pending.is_none(), "dense reset requires committed healthy state");
        self.verification.invalidate()?;
        self.healthy = false;
        for region in self.state_regions(slot) {
            let stream = if region.device_id == self.stream.device.id { &self.stream }
                else { &self.peer.as_ref().expect("admitted peer").stream };
            // SAFETY: the region stays owned; zeroing follows prior users on
            // the same rank stream, including its prefix-copy join.
            stream.device.run(|| unsafe {
                self.stream.device.library.cuda_zero_bytes_async(region, region.bytes, stream.raw)
            })?;
        }
        if let Some(bms) = &self.bms {
            bms.zero_slot(slot)?;
        }
        self.drain()?;
        self.slots[slot].position = 0;
        self.slots[slot].pages.clear();
        self.position = self.slots[0].position;
        self.healthy = true;
        Ok(())
    }

    /// Prefill stays on device; the shared selector consumes the last requested
    /// logits before another engine operation reuses the admitted output arena.
    pub fn prefill_device(&mut self, slot: usize, tokens: &[u32], logit_rows: usize) -> Result<DeviceLogits> {
        ensure!(slot < self.slots.len() && !tokens.is_empty(), "dense prefill outside admitted slot/row capacity");
        ensure!(logit_rows <= self.head_rows.min(tokens.len()), "dense prefill head rows outside admission");
        if self.bms.is_some() {
            let start = self.slots[slot].position;
            let units = crate::shared::bms_seal::call_units(true, start, tokens.len(), ROWS, 1, 1)?;
            let call_end = start.checked_add(tokens.len()).context("dense prefill position overflow")?;
            if units.len() > 1 {
                let mut written = 0usize;
                for unit in &units {
                    let chunk = &tokens[unit.rows.clone()];
                    let (unit_head, direct_return) =
                        bms_split_unit_head(&unit.rows, tokens.len(), logit_rows, written);
                    if direct_return {
                        return self.prefill_tapped_at(slot, chunk, logit_rows, call_end, |_, _| Ok(()));
                    }
                    self.prefill_tapped_at(slot, chunk, 0, call_end, |_, _| Ok(()))?;
                    if unit_head > 0 {
                        self.project_prefill_head_into(chunk.len(), unit_head, written)?;
                        written += unit_head;
                    }
                }
                ensure!(written == logit_rows, "dense BMS split prefill produced {written}/{logit_rows} logit rows");
                return Ok(self.device_logits(logit_rows));
            }
        }
        self.prefill_tapped(slot, tokens, logit_rows, |_, _| Ok(()))
    }

    pub fn prefill_tapped(&mut self, slot: usize, tokens: &[u32], logit_rows: usize,
        hook: impl FnMut(usize, CuteafdDeviceBuffer) -> Result<()>) -> Result<DeviceLogits> {
        let start = self.slots.get(slot).context("dense prefill outside admitted slot/row capacity")?.position;
        let call_end = start.checked_add(tokens.len()).context("dense prefill position overflow")?;
        self.prefill_tapped_at(slot, tokens, logit_rows, call_end, hook)
    }

    pub fn prefill_tapped_at(&mut self, slot: usize, tokens: &[u32], logit_rows: usize, call_end: usize,
        mut hook: impl FnMut(usize, CuteafdDeviceBuffer) -> Result<()>) -> Result<DeviceLogits> {
        ensure!(slot < self.slots.len() && !tokens.is_empty() && tokens.len() <= ROWS,
            "dense prefill outside admitted slot/row capacity");
        ensure!(logit_rows <= self.head_rows.min(tokens.len()), "dense prefill head rows outside admission");
        ensure!(self.healthy && self.verification.pending.is_none(), "dense prefill requires committed healthy state");
        self.embedding.check(tokens)?;
        let state = &self.slots[slot];
        let start = state.position;
        let end = start.checked_add(tokens.len()).context("dense prefill position overflow")?;
        ensure!(!state.pages.is_empty() && end <= self.cfg.max_context && end.div_ceil(64) <= state.pages.len(),
            "dense prefill exceeds bound pages/context");
        let positions = (start..end).map(i64::try_from).collect::<std::result::Result<Vec<_>, _>>()?;
        let kv = (start..end).map(|position| {
            i64::try_from(state.pages[position / 64] as usize * 64 + position % 64)
        }).collect::<std::result::Result<Vec<_>, _>>()?;
        let pages = state.pages[..end.div_ceil(64)].iter().copied().map(i32::try_from)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let table = rows::Rows { tokens: Vec::new(), physical: Vec::new(), groups: Vec::new(),
            slots: vec![i32::try_from(slot)?; tokens.len()], first: vec![0; tokens.len()], positions, kv, pages, stride: 0 };
        let bms_sealer = if self.bms.is_some() {
            Some(super::bms::unit_sealer(i32::try_from(slot)?, &state.pages, start..end, call_end)?)
        } else {
            None
        };
        let prepared_plan = self.bms.as_ref().zip(bms_sealer.as_ref())
            .map(|(bms, plan)| bms.plan_prefill(tokens.len(), i32::try_from(slot)?, plan)).transpose()?;
        let unit = start..end;
        let staging = self.bms.as_ref().map(|_| super::bms::staging_slots(&table.positions, &table.slots,
            Some((&unit, call_end)))).transpose()?;
        self.graphs.prefill();
        if let Some(peer) = &self.peer { peer.graphs.prefill(); }
        // Target, MTP and drafter share this one stream: tables, planes and state
        // are reused in stream order, so prefill queues behind earlier work.
        self.verification.invalidate()?;
        self.healthy = false;
        let prepared = self.bms.as_ref().zip(prepared_plan)
            .map(|(bms, plan)| bms.issue(plan)).transpose()?;
        self.row_tables(&table)?;
        if let (Some(bms), Some(slots)) = (&self.bms, staging.as_ref()) {
            bms.upload_computed_slots(slots)?;
        }
        self.embedding.embed(tokens, self.ids.buffer, 1, self.planes.residual, self.stream.raw)?;
        let capacity = if tokens.len() <= HEAD_ROWS { HEAD_ROWS } else { ROWS };
        let step = Step { rows: tokens.len(), capacity,
            table_stride: 0, splits: self.admitted.splits_for_capacity(capacity), speculative: false };
        {
            let prepared_member = bms_sealer.as_ref().zip(prepared.as_ref());
            for (index, layer) in self.weights.layers.iter().enumerate() {
                self.enter_layer(index, step.rows)?;
                let rank = self.homes.layers[index].owner;
                self.owner_stream(rank).device.run(|| self.layer_blocks(index).run_prefill(index, layer,
                    self.owner_planes(rank), self.kv[index].as_ref().map(|v| v.buffer), &step, prepared_member))?;
                if self.tap_layers.as_ref().is_none_or(|layers| layers.contains(&index)) {
                    hook(index, self.primary_tap(index, step.rows)?)?;
                }
            }
        }
        self.finish_layers(step.rows)?;
        if let Some(scope) = prepared { scope.finish()?; }
        let output = if logit_rows == 0 {
            // Scoring may warm a prefix without consuming logits; never launch a zero-row head.
            DeviceLogits { ptr: self.logits.buffer.ptr, rows: 0, vocab: self.cfg.vocab,
                stride: self.cfg.vocab, stream: self.stream.raw, greedy: None }
        } else {
            let norm = self.programs.program(&format!("{}_norm", self.admitted.prefix), &["x", "weight", "out"])?;
            let hidden = CuteafdDeviceBuffer { ptr: self.planes.residual.ptr.cast::<u8>()
                .wrapping_add((tokens.len() - logit_rows) * self.cfg.hidden * 2).cast(),
                bytes: logit_rows * self.cfg.hidden * 2, ..self.planes.residual };
            // SAFETY: selected hidden rows and owned normalized output remain live through drain.
            unsafe { norm.launch(&[hidden.ptr, self.weights.norm.buffer.ptr, self.planes.norm.ptr],
                &[Scalar::I32(i32::try_from(logit_rows)?)], self.stream.raw)?; }
            self.target_head(self.planes.norm, self.logits.buffer, logit_rows)?
        };
        // The returned logits carry this stream; selection waits on it.
        self.slots[slot].position = end;
        self.position = self.slots[0].position;
        self.healthy = true;
        Ok(output)
    }

    /// Project the trailing `unit_head` residual rows of a split prefill unit into
    /// `self.logits` starting at `dst_row` before the next unit or drafter reuses `residual`.
    pub fn project_prefill_head_into(&mut self, rows: usize, unit_head: usize, dst_row: usize) -> Result<()> {
        ensure!(self.healthy && self.verification.pending.is_none(),
            "dense split head requires committed healthy state");
        ensure!(unit_head > 0 && unit_head <= rows && rows <= ROWS, "dense split head extent");
        ensure!(dst_row.checked_add(unit_head).is_some_and(|end| end <= self.head_rows),
            "dense split head rows {dst_row}+{unit_head} exceed admitted {}", self.head_rows);
        self.healthy = false;
        let norm = self.programs.program(&format!("{}_norm", self.admitted.prefix), &["x", "weight", "out"])?;
        let hidden = CuteafdDeviceBuffer {
            ptr: self.planes.residual.ptr.cast::<u8>()
                .wrapping_add((rows - unit_head) * self.cfg.hidden * 2).cast(),
            bytes: unit_head * self.cfg.hidden * 2,
            ..self.planes.residual
        };
        // SAFETY: selected hidden rows and owned norm/logits slices remain live on the target stream.
        unsafe {
            norm.launch(&[hidden.ptr, self.weights.norm.buffer.ptr, self.planes.norm.ptr],
                &[Scalar::I32(i32::try_from(unit_head)?)], self.stream.raw)?;
        }
        let dst = crate::shared::prefix::view(
            self.logits.buffer, dst_row * self.cfg.vocab * 4, unit_head * self.cfg.vocab * 4,
        )?;
        self.target_head(self.planes.norm, dst, unit_head)?;
        self.healthy = true;
        Ok(())
    }

    /// Consume the terminal residual before MTP or the next serving call reuses it.
    pub fn record_prefill_head(&mut self, rows: usize, logit_rows: usize,
        scoring: crate::shared::probe::ScoringRows<'_>) -> Result<()> {
        ensure!(logit_rows > 0 && logit_rows <= rows && rows <= ROWS, "dense scoring head extent");
        self.healthy = false;
        let norm = self.programs.program(&format!("{}_norm", self.admitted.prefix), &["x", "weight", "out"])?;
        let hidden = self.planes.residual.ptr.cast::<u8>()
            .wrapping_add((rows - logit_rows) * self.cfg.hidden * 2).cast();
        // SAFETY: the complete prefill left these residual rows live; normalization
        // and every bounded projection/copy share the target stream before reuse.
        unsafe { norm.launch(&[hidden, self.weights.norm.buffer.ptr, self.planes.norm.ptr],
            &[Scalar::I32(i32::try_from(logit_rows)?)], self.stream.raw)?; }
        for span in crate::shared::probe::head_spans(logit_rows, HEAD_ROWS)? {
            let hidden = CuteafdDeviceBuffer { ptr: self.planes.norm.ptr.cast::<u8>()
                .wrapping_add(span.start * self.cfg.hidden * 2).cast(),
                bytes: span.len() * self.cfg.hidden * 2, ..self.planes.norm };
            let logits = self.target_head(hidden, self.logits.buffer, span.len())?;
            scoring.record(self.stream.device.library, span.start, &logits)?;
        }
        self.healthy = true;
        Ok(())
    }

    /// Attention keeps each member's native row route and state; the dense FFN
    /// sees the adjacent packed rows once. Tables reuse the admitted singleton scratch.
    pub fn prefill_packed(&mut self, sequences: &[(usize, &[u32])],
        limits: &crate::shared::prefill_packing::Limits,
        mut hook: impl FnMut(usize, CuteafdDeviceBuffer, usize) -> Result<()>)
        -> Result<Vec<crate::shared::prefill_packing::Segment>> {
        ensure!(self.bms.is_none(), "dense Qwen packed prefill is unsupported with BMS KV cache");
        ensure!(self.healthy && self.verification.pending.is_none(), "dense packed prefill requires committed healthy state");
        self.graphs.prefill();
        if let Some(peer) = &self.peer { peer.graphs.prefill(); }
        let chunks = sequences.iter().map(|&(slot, tokens)| {
            let state = self.slots.get(slot).context("dense packed slot outside admission")?;
            self.embedding.check(tokens)?;
            Ok((state.position, tokens.len()))
        }).collect::<Result<Vec<_>>>()?;
        let segments = crate::shared::prefill_packing::plan(&chunks, limits)?;
        let mut tables = Vec::with_capacity(sequences.len());
        for (i, (&(slot, _), s)) in sequences.iter().zip(&segments).enumerate() {
            ensure!(!sequences[..i].iter().any(|&(other, _)| other == slot), "dense pack aliases a state slot");
            let state = &self.slots[slot];
            let end = s.start + s.rows;
            ensure!(!state.pages.is_empty() && end.div_ceil(64) <= state.pages.len(), "dense pack exceeds bound pages");
            let positions = (s.start..end).map(i64::try_from).collect::<std::result::Result<Vec<_>, _>>()?;
            let kv = (s.start..end).map(|p| i64::try_from(state.pages[p / 64] as usize * 64 + p % 64))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let pages = state.pages[..end.div_ceil(64)].iter().copied().map(i32::try_from)
                .collect::<std::result::Result<Vec<_>, _>>()?;
            tables.push(rows::Rows { tokens: vec![], physical: vec![], groups: vec![],
                slots: vec![i32::try_from(slot)?; s.rows], first: vec![0; s.rows], positions, kv, pages, stride: 0 });
        }
        let mut all = rows::Rows { tokens: vec![], physical: vec![], groups: vec![], slots: vec![],
            first: vec![], positions: vec![], kv: vec![], pages: vec![], stride: 0 };
        let mut page_offsets = Vec::with_capacity(tables.len());
        for table in &tables {
            page_offsets.push(all.pages.len());
            all.slots.extend_from_slice(&table.slots);
            all.first.extend_from_slice(&table.first);
            all.positions.extend_from_slice(&table.positions);
            all.kv.extend_from_slice(&table.kv);
            all.pages.extend_from_slice(&table.pages);
        }
        let tokens = sequences.iter().flat_map(|(_, tokens)| tokens.iter().copied()).collect::<Vec<_>>();
        self.verification.invalidate()?;
        self.healthy = false;
        self.row_tables(&all)?;
        self.embedding.embed(&tokens, self.ids.buffer, 1, self.planes.residual, self.stream.raw)?;
        for (index, layer) in self.weights.layers.iter().enumerate() {
            self.enter_layer(index, tokens.len())?;
            let rank = self.homes.layers[index].owner;
            let base = self.owner_planes(rank);
            let blocks = self.layer_blocks(index);
            let _owner = self.owner_stream(rank).device.enter()?;
            for ((s, table), &page_offset) in segments.iter().zip(&tables).zip(&page_offsets) {
                let mut planes = base.segment(s.first, s.rows, self.cfg.hidden, self.cfg.heads * self.cfg.head_dim)?;
                let view = crate::shared::prefix::view;
                planes.slots = view(base.slots, s.first * 4, s.rows * 4)?;
                planes.seq_first = view(base.seq_first, s.first * 4, s.rows * 4)?;
                planes.positions = view(base.positions, s.first * 8, s.rows * 8)?;
                planes.rope_positions = view(base.rope_positions, s.first * 12, s.rows * 12)?;
                planes.kv_slots = view(base.kv_slots, s.first * 8, s.rows * 8)?;
                planes.page_table = view(base.page_table, page_offset * 4, table.pages.len() * 4)?;
                let seg_cap = if s.rows <= HEAD_ROWS { HEAD_ROWS } else { ROWS };
                blocks.attention(index, layer, planes,
                    self.kv[index].as_ref().map(|v| v.buffer), &Step { rows: s.rows,
                        capacity: seg_cap,
                        table_stride: 0, splits: self.admitted.splits_for_capacity(seg_cap), speculative: false })?;
            }
            let ffn_cap = if tokens.len() <= HEAD_ROWS { HEAD_ROWS } else { ROWS };
            blocks.ffn(layer, base, &Step { rows: tokens.len(),
                capacity: ffn_cap,
                table_stride: 0, splits: self.admitted.splits_for_capacity(ffn_cap), speculative: false })?;
            drop(_owner);
            if self.tap_layers.as_ref().is_none_or(|layers| layers.contains(&index)) {
                hook(index, self.primary_tap(index, tokens.len())?, tokens.len())?;
            }
        }
        self.finish_layers(tokens.len())?;
        for (&(slot, _), s) in sequences.iter().zip(&segments) { self.slots[slot].position = s.start + s.rows; }
        self.position = self.slots[0].position;
        self.healthy = true;
        Ok(segments)
    }

    pub fn packed_head(&self, row: usize) -> Result<DeviceLogits> {
        let hidden = crate::shared::prefix::view(self.planes.residual, row * self.cfg.hidden * 2, self.cfg.hidden * 2)?;
        let norm = self.programs.program(&format!("{}_norm", self.admitted.prefix), &["x", "weight", "out"])?;
        // SAFETY: selected terminal row and norm scratch stay live on the one target stream.
        unsafe { norm.launch(&[hidden.ptr, self.weights.norm.buffer.ptr, self.planes.norm.ptr],
            &[Scalar::I32(1)], self.stream.raw)?; }
        self.target_head(self.planes.norm, self.logits.buffer, 1)
    }

    fn row_tables(&self, rows: &rows::Rows) -> Result<()> {
        let i32_bytes = |values: &[i32]| values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
        let i64_bytes = |values: &[i64]| values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
        for rank in 0..self.homes.gdn_layers.len() {
            let planes = self.owner_planes(rank);
            self.put(planes.slots, &i32_bytes(&rows.slots))?;
            self.put(planes.seq_first, &i32_bytes(&rows.first))?;
            self.put(planes.positions, &i64_bytes(&rows.positions))?;
            self.put(planes.kv_slots, &i64_bytes(&rows.kv))?;
            let rope = rows.positions.iter().map(|&p| i32::try_from(p)).collect::<std::result::Result<Vec<_>, _>>()?
                .into_iter().flat_map(|p| [p; 3]).collect::<Vec<_>>();
            self.put(planes.rope_positions, &i32_bytes(&rope))?;
            self.put(planes.page_table, &i32_bytes(&rows.pages))?;
        }
        Ok(())
    }

    /// Evaluate causal input rows and return FP32 next-token distributions.
    /// Layer hook sees ordinary post-block BF16 hidden rows, before final norm.
    pub fn evaluate(&mut self, tokens: &[u32], hook: impl FnMut(usize, CuteafdDeviceBuffer) -> Result<()>)
        -> Result<Vec<f32>> {
        let mut output = Vec::new();
        let consumer = crate::shared::probe::CallbackRows::new(|_, values: &[f32]| {
            output.extend_from_slice(values);
            Ok(())
        });
        self.evaluate_consumer(tokens, hook, crate::shared::probe::ScoringRows { consumer: &consumer, position: 0 })?;
        Ok(output)
    }

    pub fn evaluate_consumer(&mut self, tokens: &[u32],
        mut hook: impl FnMut(usize, CuteafdDeviceBuffer) -> Result<()>, scoring: crate::shared::probe::ScoringRows<'_>)
        -> Result<()> {
        ensure!(!tokens.is_empty() && tokens.len() <= ROWS, "dense evaluation needs 1..4096 input rows");
        let units = crate::shared::bms_seal::call_units(self.bms.is_some(), self.position, tokens.len(), ROWS, 1, 1)?;
        let call_end = self.position.checked_add(tokens.len()).context("dense evaluation position overflow")?;
        for unit in units {
            let chunk = &tokens[unit.rows.clone()];
            let sub = crate::shared::probe::ScoringRows {
                position: scoring.position + unit.rows.start,
                ..scoring
            };
            self.evaluate_consumer_unit(chunk, call_end, &mut hook, sub)?;
        }
        Ok(())
    }

    fn evaluate_consumer_unit(&mut self, tokens: &[u32], call_end: usize,
        hook: &mut impl FnMut(usize, CuteafdDeviceBuffer) -> Result<()>, scoring: crate::shared::probe::ScoringRows<'_>)
        -> Result<()> {
        ensure!(!tokens.is_empty() && tokens.len() <= ROWS, "dense evaluation needs 1..4096 input rows");
        ensure!(self.healthy, "dense target cannot resume after a failed evaluation");
        ensure!(self.verification.pending.is_none(), "dense evaluation requires committed verify state");
        self.embedding.check(tokens)?;
        let start = self.position;
        let end = start.checked_add(tokens.len()).context("dense evaluation position overflow")?;
        ensure!(end <= self.cfg.max_context && end <= self.pool_tokens, "dense sequence exceeds admitted cache/context");
        let (bms_sealer, staging) = if self.bms.is_some() {
            let identity_pages: Vec<u32> = (0..u32::try_from(end.div_ceil(64))?).collect();
            let unit = start..end;
            let sealer = super::bms::unit_sealer(0, &identity_pages, unit.clone(), call_end)?;
            let positions: Vec<i64> = (start..end).map(i64::try_from).collect::<std::result::Result<Vec<_>, _>>()?;
            let slots = vec![0i32; tokens.len()];
            let staging = super::bms::staging_slots(&positions, &slots, Some((&unit, call_end)))?;
            (Some(sealer), Some(staging))
        } else {
            (None, None)
        };
        let prepared_plan = self.bms.as_ref().zip(bms_sealer.as_ref())
            .map(|(bms, plan)| bms.plan_prefill(tokens.len(), 0, plan)).transpose()?;
        self.drain()?;
        self.verification.invalidate()?;
        self.healthy = false;
        let prepared = self.bms.as_ref().zip(prepared_plan)
            .map(|(bms, plan)| bms.issue(plan)).transpose()?;
        self.tables(tokens.len())?;
        if let (Some(bms), Some(slots)) = (&self.bms, staging.as_ref()) {
            bms.upload_computed_slots(slots)?;
        }
        self.embedding.embed(tokens, self.ids.buffer, 1, self.planes.residual, self.stream.raw)?;
        let capacity = if tokens.len() <= 64 { 64 } else { ROWS };
        let step = Step { rows: tokens.len(), capacity,
            table_stride: 0, splits: self.admitted.splits_for_capacity(capacity), speculative: false };
        {
            let prepared_member = bms_sealer.as_ref().zip(prepared.as_ref());
            for (index, layer) in self.weights.layers.iter().enumerate() {
                self.enter_layer(index, step.rows)?;
                let rank = self.homes.layers[index].owner;
                self.owner_stream(rank).device.run(|| self.layer_blocks(index).run_prefill(index, layer,
                    self.owner_planes(rank), self.kv[index].as_ref().map(|v| v.buffer), &step, prepared_member))?;
                let hidden = self.primary_tap(index, step.rows)?;
                self.drain()?;
                hook(index, hidden)?;
            }
        }
        self.finish_layers(step.rows)?;
        if let Some(scope) = prepared { scope.finish()?; }
        let norm = self.programs.program(&format!("{}_norm", self.admitted.prefix), &["x", "weight", "out"])?;
        // SAFETY: live norm, weight and output extents match the admitted native geometry.
        unsafe { norm.launch(&[self.planes.residual.ptr, self.weights.norm.buffer.ptr, self.planes.norm.ptr],
            &[Scalar::I32(i32::try_from(tokens.len())?)], self.stream.raw)?; }
        for first in (0..tokens.len()).step_by(HEAD_ROWS) {
            let rows = HEAD_ROWS.min(tokens.len() - first);
            let x = self.planes.norm.ptr.cast::<u8>().wrapping_add(first * self.cfg.hidden * 2);
            // SAFETY: head slices retain their normalized source and owned workspace until drain.
            unsafe { crate::shared::target_head::launch(TargetHead::configured(), &self.head, x.cast(),
                self.weights.head.buffer.ptr, self.logits.buffer.ptr.cast(), rows, self.stream.raw)?; }
            let logits = DeviceLogits { ptr: self.logits.buffer.ptr, rows, vocab: self.cfg.vocab,
                stride: self.cfg.vocab, stream: self.stream.raw, greedy: None };
            scoring.record(self.stream.device.library, first, &logits)?;
        }
        self.position += tokens.len();
        self.slots[0].position = self.position;
        self.healthy = true;
        Ok(())
    }
}

impl Drop for DenseEngine<'_> {
    fn drop(&mut self) {
        crate::shared::decode_graph::fatal_drain(self.drain(), "dense Qwen execution owners");
    }
}

pub(super) fn bms_split_unit_head(
    unit_rows: &std::ops::Range<usize>,
    total_rows: usize,
    logit_rows: usize,
    written: usize,
) -> (usize, bool) {
    let head_first = total_rows - logit_rows;
    let unit_head = unit_rows.end.saturating_sub(head_first.max(unit_rows.start));
    let direct_return = logit_rows > 0
        && unit_rows.end == total_rows
        && unit_head == logit_rows
        && written == 0;
    (unit_head, direct_return)
}

fn draft_report(kind: crate::shared::draft::report::Kind, devices: &[i32],
    plan: &cuteafd_loader_placement::placement::planner::ResolvedPlan) -> Result<crate::shared::draft::report::DrafterLayout> {
    use crate::shared::draft::report::{self, Placement};
    report::admitted(kind, Placement::Whole, 0, devices, plan)
}

#[cfg(feature = "bms-rht128-candidate")]
fn dense_programs(cfg: &Qwen35Config, programs: &Programs<'_>, kv_format: cuteafd_core::GqaRowServingLayout,
    format: super::weights::DenseFormat, allow_rotated_i4mr: bool) -> Result<DensePrograms> {
    if allow_rotated_i4mr {
        DensePrograms::new_bms_candidate(cfg, programs, kv_format, format)
    } else {
        DensePrograms::new(cfg, programs, kv_format, format)
    }
}

#[cfg(not(feature = "bms-rht128-candidate"))]
fn dense_programs(cfg: &Qwen35Config, programs: &Programs<'_>, kv_format: cuteafd_core::GqaRowServingLayout,
    format: super::weights::DenseFormat, _allow_rotated_i4mr: bool) -> Result<DensePrograms> {
    DensePrograms::new(cfg, programs, kv_format, format)
}

#[cfg(feature = "bms-rht128-candidate")]
fn dense_buffers(cfg: &Qwen35Config, scratch: usize, slots: usize, marks: usize,
    kv_format: cuteafd_core::GqaRowServingLayout, allow_rotated_i4mr: bool) -> Result<NativeBuffers> {
    if allow_rotated_i4mr {
        NativeBuffers::new_bms_candidate(cfg, scratch, slots, marks, kv_format)
    } else {
        NativeBuffers::new_for_kv(cfg, scratch, slots, marks, kv_format)
    }
}

#[cfg(not(feature = "bms-rht128-candidate"))]
fn dense_buffers(cfg: &Qwen35Config, scratch: usize, slots: usize, marks: usize,
    kv_format: cuteafd_core::GqaRowServingLayout, _allow_rotated_i4mr: bool) -> Result<NativeBuffers> {
    NativeBuffers::new_for_kv(cfg, scratch, slots, marks, kv_format)
}

#[cfg(feature = "bms-rht128-candidate")]
#[allow(clippy::too_many_arguments)]
fn dense_buffers_for_owners(cfg: &Qwen35Config, owners: &[usize], rank: usize, scratch: usize,
    slots: usize, marks: usize, kv_format: cuteafd_core::GqaRowServingLayout, allow_rotated_i4mr: bool) -> Result<NativeBuffers> {
    if allow_rotated_i4mr {
        NativeBuffers::new_bms_candidate_for_owners(cfg, owners, rank, scratch, slots, marks, kv_format)
    } else {
        NativeBuffers::new_for_owners(cfg, owners, rank, scratch, slots, marks, kv_format)
    }
}

#[cfg(not(feature = "bms-rht128-candidate"))]
#[allow(clippy::too_many_arguments)]
fn dense_buffers_for_owners(cfg: &Qwen35Config, owners: &[usize], rank: usize, scratch: usize,
    slots: usize, marks: usize, kv_format: cuteafd_core::GqaRowServingLayout, _allow_rotated_i4mr: bool) -> Result<NativeBuffers> {
    NativeBuffers::new_for_owners(cfg, owners, rank, scratch, slots, marks, kv_format)
}

#[cfg(feature = "bms-rht128-candidate")]
fn dense_admit(request: Request, budgets: Vec<cuteafd_loader_placement::placement::planner::Budget>,
    facts: DenseFacts<'_>, allow_rotated_i4mr: bool) -> Result<cuteafd_loader_placement::placement::planner::ResolvedPlan> {
    Ok(if allow_rotated_i4mr {
        qwen3_5::admit_bms_candidate(request, budgets, facts)?
    } else {
        qwen3_5::admit(request, budgets, facts)?
    })
}

#[cfg(not(feature = "bms-rht128-candidate"))]
fn dense_admit(request: Request, budgets: Vec<cuteafd_loader_placement::placement::planner::Budget>,
    facts: DenseFacts<'_>, _allow_rotated_i4mr: bool) -> Result<cuteafd_loader_placement::placement::planner::ResolvedPlan> {
    Ok(qwen3_5::admit(request, budgets, facts)?)
}

#[cfg(feature = "bms-rht128-candidate")]
fn dense_admit_dual(request: Request, budgets: Vec<cuteafd_loader_placement::placement::planner::Budget>,
    facts: DenseFacts<'_>, allow_rotated_i4mr: bool) -> Result<qwen3_5::dual::DualAdmission> {
    Ok(if allow_rotated_i4mr {
        qwen3_5::dual::admit_dual_bms_candidate(request, budgets, facts)?
    } else {
        qwen3_5::dual::admit_dual(request, budgets, facts)?
    })
}

#[cfg(not(feature = "bms-rht128-candidate"))]
fn dense_admit_dual(request: Request, budgets: Vec<cuteafd_loader_placement::placement::planner::Budget>,
    facts: DenseFacts<'_>, _allow_rotated_i4mr: bool) -> Result<qwen3_5::dual::DualAdmission> {
    Ok(qwen3_5::dual::admit_dual(request, budgets, facts)?)
}

#[cfg(test)]
#[test]
fn dense_qwen_draft_stays_whole_when_target_layers_split() -> Result<()> {
    use crate::shared::draft::report::{Kind, Placement, Rank, tests::{owner, plan}};
    for kind in [Kind::Dspark, Kind::Mtp] {
        let layout = draft_report(kind, &[5, 4], &plan(vec![owner(0, 1024)]))?;
        assert_eq!((layout.kind, layout.placement, layout.lead), (kind, Some(Placement::Whole), Some(Rank::CudaRank(5))));
        assert_eq!(layout.ranks, [Rank::CudaRank(5)]);
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn dense_bms_split_prefill_never_short_circuits_on_zero_logit_rows() {
    let units = [0..30usize, 30..100usize];
    // logit_rows == 0 must process EVERY unit without returning early on unit 0.
    let mut written = 0usize;
    let mut processed = 0usize;
    for unit in &units {
        let (unit_head, direct) = bms_split_unit_head(unit, 100, 0, written);
        assert!(!direct, "zero-logit split prefill must never early-return on unit {unit:?}");
        assert_eq!(unit_head, 0);
        written += unit_head;
        processed += 1;
    }
    assert_eq!((processed, written), (2, 0));

    // logit_rows == 10 (entirely in unit 1): unit 0 runs with 0 head rows, unit 1 takes direct return.
    assert_eq!(bms_split_unit_head(&units[0], 100, 10, 0), (0, false));
    assert_eq!(bms_split_unit_head(&units[1], 100, 10, 0), (10, true));

    // logit_rows == 80 (straddling units 0 and 1): unit 0 writes 10, unit 1 writes 70 (no direct return).
    assert_eq!(bms_split_unit_head(&units[0], 100, 80, 0), (10, false));
    assert_eq!(bms_split_unit_head(&units[1], 100, 80, 10), (70, false));
}

#[cfg(test)]
#[test]
fn coordinator_packed_inventory_accepts_i4mr_while_loader_public_validator_enforces_geometry_and_prefix() -> Result<()> {
    use crate::shared::prefill_packing::ProgramRows;
    use cuteafd_core::GqaRowServingLayout;
    use cuteafd_loader_io::{qwen::GdnGeometry, qwen::GdnOutputGate};

    let q35 = Qwen35Config {
        hidden: 4096, intermediate: 12288, vocab: 248320,
        attention: vec![HybridAttention::Gdn, HybridAttention::Full],
        heads: 16, kv_heads: 4, head_dim: 256,
        gdn: GdnGeometry {
            key_heads: 16, value_heads: 32, key_dim: 128, value_dim: 128,
            conv_kernel: 4, output_gate: GdnOutputGate::Silu,
        },
        rope_dim: 64, rope_theta: 1e7, rms_norm_eps: 1e-6,
        max_context: 262144, mtp_layers: 0, tied_embeddings: false,
    };
    let q38 = Qwen35Config {
        hidden: 5120, intermediate: 17408, heads: 24,
        gdn: GdnGeometry { value_heads: 48, ..q35.gdn },
        ..q35.clone()
    };
    let uncertified = Qwen35Config { hidden: 2560, intermediate: 9216, ..q35.clone() };

    for (prefix, matching_cfg, wrong_cfg) in [("qwen35", &q35, &q38), ("qwen38", &q38, &q35)] {
        for fp8 in [false, true] {
            let required = qwen3_5::native_program_names(prefix, GqaRowServingLayout::I4mr, fp8);
            let classified = DenseEngine::packed_inventory_for(prefix, fp8, GqaRowServingLayout::I4mr, &required)?;
            assert_eq!(classified.len(), required.len());
            for expected in [
                format!("{prefix}_attn_post_kv_i4mr"),
                format!("{prefix}_full_gqa_kv_i4mr_m64"),
                format!("{prefix}_full_gqa_kv_i4mr_m4096"),
                format!("{prefix}_bms_seal_kv_i4m"),
                format!("{prefix}_bms_seal_from_kv_i4m"),
            ] {
                assert!(
                    classified.iter().any(|(name, role)| name == &expected && *role == ProgramRows::SequenceLocal),
                    "expected {expected} classified as SequenceLocal in {classified:?}"
                );
            }
            assert!(classified.iter().any(|(name, role)| name == &format!("{prefix}_norm") && *role == ProgramRows::PackedRows));
            // Matching Wave 1 geometry+prefix advances to manifest check (BmsKernelsNotExported on empty manifest).
            let missing_err = qwen3_5::validate_program_inventory(matching_cfg, &[], prefix, GqaRowServingLayout::I4mr, fp8)
                .unwrap_err();
            assert!(missing_err.downcast_ref::<cuteafd_core::BmsKernelsNotExported>().is_some(), "{prefix}: {missing_err}");
            // Mismatched prefix and uncertified dense geometry fail closed before manifest lookup.
            let wrong_err = qwen3_5::validate_program_inventory(wrong_cfg, &[], prefix, GqaRowServingLayout::I4mr, fp8)
                .unwrap_err();
            assert!(wrong_err.to_string().contains("not supported yet"), "{prefix} wrong cfg: {wrong_err}");
            let uncert_err = qwen3_5::validate_program_inventory(&uncertified, &[], prefix, GqaRowServingLayout::I4mr, fp8)
                .unwrap_err();
            assert!(uncert_err.to_string().contains("not supported yet"), "{prefix} uncertified: {uncert_err}");
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn wide_decode_packing_requires_exact_and_live_readers() -> Result<()> {
    use cuteafd_core::GqaRowServingLayout::{Bf16, Fp8, I8, I8I4, I4};
    use serde_json::json;
    use std::collections::BTreeSet;

    for prefix in ["qwen35", "qwen38"] {
        let mut names = BTreeSet::new();
        for kv in [Bf16, Fp8, I8, I8I4, I4] {
            names.extend(qwen3_5::native_program_names(prefix, kv, false));
            if prefix == "qwen38" {
                names.extend(qwen3_5::native_program_names(prefix, kv, true));
            }
        }
        let check = |names: &BTreeSet<String>| {
            let programs = names.iter().map(|name| json!({"name": name})).collect::<Vec<_>>();
            DenseEngine::validate_manifest_packing_inventory(&json!({"programs": programs}))
        };
        check(&names)?;
        let mut wide = vec!["gdn", "gdn_commit", "attn_o", "ffn", "full_gqa", "full_gqa_kv_fp8",
            "full_gqa_kv_i8", "full_gqa_kv_i8_i4", "full_gqa_kv_i4"];
        if prefix == "qwen38" {
            wide.extend(["gdn_fp8", "attn_projection_fp8", "attn_o_fp8", "ffn_fp8"]);
        }
        for op in wide {
            names.insert(format!("{prefix}_{op}_m128"));
            if op.starts_with("full_gqa") {
                names.insert(format!("{prefix}_{op}_m128_live"));
            }
        }
        check(&names)?;
        for name in names.iter().filter(|n| n.contains("_m128")) {
            let mut missing = names.clone();
            missing.remove(name);
            assert!(check(&missing).unwrap_err().to_string().contains(name));
        }
        names.insert(format!("{prefix}_full_gqa_kv_i4mr_m128_live"));
        assert!(check(&names).is_err());
    }
    Ok(())
}
