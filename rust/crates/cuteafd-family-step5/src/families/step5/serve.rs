//! Native target, bounded decode sections and default-on MTP over the shared scheduler.
use cuteafd_loader_step5::serving_capacity::step5::Step5KvFormats;
use super::{admission::{self, RuntimeInputs}, backend::{Inputs, Step5Backend}, cache::CacheRank,
    execution::Execution, transaction::Staging};
use crate::shared::{inventory::{InventoryPhase, RuntimeInventory}, memory::device::Device,
    placement::{spark_rings, SparkAdmission}, prefix::PrefixArgs, qwen::scheduler::{self, Backend},
    spark_intake::SparkLink, token_io::{EmbedPlacement, EmbedSource, TokenEmbedding, TokenIoArgs}};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{ExpertGeometry, SparkEndpoint, SparkIngress};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_placement::placement::{GpuBudget, Inventory, ProgramSet, SparkWorkingSet};
#[cfg(test)]
use cuteafd_loader_placement::plan::checkpoint::Checkpoint;
use cuteafd_loader_plan::plan::spec::DraftOwnership;
use cuteafd_loader_step5::plan::families::step5::Config;
use cuteafd_transport::{expert::SparkWorld, worker_selection::ModelAdmission, TcpTransportConfig};
use std::{cell::RefCell, net::SocketAddr, path::PathBuf, sync::{Arc, Mutex}};
use cuteafd_core::memory_layout::ArenaTag;


/// The solved arena an onboarded routed set loads into.
#[derive(Debug, Clone, Copy)]
enum OnboardBudget { Whole(usize), Tp2([usize; 2]) }

impl OnboardBudget {
    fn package(self, format: &super::experts::StepExperts, native_lib: &std::path::Path) -> Result<PathBuf> {
        match (self, format) {
            (Self::Whole(_), super::experts::StepExperts::Native(_)) =>
                anyhow::bail!("Step-5 native whole-layer RTX expert onboarding on one GPU is unimplemented (#2429); use EXL3 whole-layer or native TP2 onboarding"),
            (_, super::experts::StepExperts::Exl3(..)) => Ok(format.package_manifest(native_lib)?
                .parent().context("EXL3 package")?.join(if matches!(self, Self::Whole(_)) { "rtx-tp1" } else { "rtx-tp2" })),
            (Self::Tp2(_), super::experts::StepExperts::Native(expert)) =>
                Ok(crate::shared::experts::fp8::package_directory(native_lib, 2, *expert)),
        }
    }

    fn push_plan(self, catalog: &cuteafd_loader_placement::OfficialV41Catalog, package: &std::path::Path,
        layers: &[usize], rows: usize, gpus: usize) -> Result<crate::shared::experts::rtx::push::CoordinatorExperts> {
        use crate::shared::experts::rtx::{exl3::Exl3Tp2, fp8moe::Fp8MoeTp2, push::CoordinatorExperts, RtxSelectionPolicy};
        use crate::shared::experts::{exl3::execution::Exl3RowPolicy, layer::ExpertLayer};
        match self {
            Self::Whole(peak) => {
                ensure!(gpus == 1, "Step-5 whole expert push requires one coordinator GPU");
                let workspace = Exl3Tp2::whole_workspace_bytes(package, rows, ExpertGeometry::STEP5,
                    RtxSelectionPolicy::CanonicalDecode)?;
                Ok(CoordinatorExperts::Whole { owners: vec![crate::shared::experts::rtx::push::WholeOwner { rank: 0,
                    selections: layers.iter().map(|&layer| ExpertLayer::BackboneFull { layer }).collect(),
                    budget: resident_budget(peak, workspace)? }] })
            }
            Self::Tp2(peaks) => {
                ensure!(gpus == 2, "Step-5 TP2 expert push requires two coordinator GPUs");
                let budgets = (0..2).map(|rank| {
                    let workspace = if catalog.exl3().is_some() {
                        Exl3Tp2::workspace_bytes_for_selection(package, ExpertGeometry::STEP5.hidden as usize,
                            rows, Exl3RowPolicy::for_geometry(ExpertGeometry::STEP5), RtxSelectionPolicy::CanonicalDecode, Exl3Tp2::input_format_for(ExpertGeometry::STEP5),
                            crate::shared::experts::exl3::execution::Exl3Prefill::A16)?
                    } else {
                        Fp8MoeTp2::plan(catalog.fp8().context("Step-5 FP8 expert tensors")?, package, layers, rank, rows)?.workspace_bytes
                    };
                    resident_budget(peaks[rank], workspace)
                }).collect::<Result<Vec<_>>>()?;
                Ok(CoordinatorExperts::Tp2 { layers: layers.to_vec(), budgets })
            }
        }
    }
}

fn resident_budget(peak: usize, workspace: usize) -> Result<usize> {
    peak.checked_sub(workspace).context("Step-5 expert workspace exceeds solved arena")
}

#[derive(Debug, Clone, clap::Args)]
pub struct ServeArgs {
    #[command(flatten)]
    pub vision: crate::shared::vision::still::Options,
    /// Replay bounded persistent decode/verify sections (prefill remains eager).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub decode_graphs: bool,
    /// Zero-waste `*d_live_rows` section graphs (`auto`, `on`, `off`): `on`
    /// keys sections on the shared rung ladder and fails closed when a
    /// `*_live` program, symbol or aligned route is missing; `auto` stays
    /// exact-row until Step-5 qualifies.
    #[arg(long, value_enum, default_value_t = crate::shared::decode_graph::DecodeGraphBuckets::Auto)]
    decode_graph_buckets: crate::shared::decode_graph::DecodeGraphBuckets,
    #[command(flatten)]
    pub draft_length: crate::shared::draft::length::DraftLength,
    #[command(flatten)]
    pub attention: crate::cli::CoreViewArgs,
    #[arg(long)]
    pub snapshot: PathBuf,
    #[arg(long, env = "CUTEAFD_NATIVE_LIB")]
    native_lib: PathBuf,
    #[arg(long, default_value = "/opt/cuteafd/share/PROGRAMS.json")]
    manifest: PathBuf,
    #[arg(long, default_value_t = 0)]
    device: i32,
    #[arg(long)]
    pub split_device: Option<i32>,
    /// Spark expert ranks; empty serves every routed layer on the RTX GPUs.
    #[arg(long, value_delimiter = ',')]
    peers: Vec<SocketAddr>,
    #[arg(long)]
    pool_tokens: Option<u64>,
    /// Full-attention CSA page format.
    #[arg(long = "gqa-kv-cache", default_value = "fp8")]
    kv_cache: cuteafd_core::GqaKvFormat,
    /// Sliding target and native predictor ring format. Direct legacy commands
    /// that name only a uniform full format keep their original ring format.
    #[arg(long)]
    swa_kv_cache: Option<cuteafd_core::KvPrecision>,
    #[arg(long = "max-context-tokens", default_value = "auto", value_parser = crate::shared::context::parse_tokens::<u64>)]
    max_context: u64,
    /// Prefill unit rows (PLAN "Prefill contract"); a prefill call holds
    /// `--prefill-waves` units; zero selects the shared topology shape.
    #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u32).range(0..=4096))]
    prefill_rows: u32,
    /// Prefill units in flight: Spark waves outstanding on the one transport.
    #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u8).range(0..=4))]
    prefill_waves: u8,
    /// Pack queued short prompts, optionally preserving singleton arithmetic routes.
    #[arg(long, value_enum, default_value = "unrestricted")]
    prefill_packing: crate::shared::prefill_packing::PackingMode,
    /// RTX expert layers: auto fills beside the pool, all fixes every routed
    /// target layer, or N fixes exactly N. Two RTX split onboarded layers TP2.
    #[arg(long, default_value = "auto")]
    rtx_expert_layers: cuteafd_loader_placement::placement::OnboardSetting,
    /// Native predictor depth; 0 disables speculation.
    #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u8).range(0..=3))]
    mtp: u8,
    #[arg(long, default_value = "0.0.0.0:8000")]
    listen: String,
    #[arg(long, default_value_t = 16, value_parser = clap::value_parser!(u8).range(1..=64))]
    max_sequences: u8,
    /// Total anchor and draft rows in one live verify step; M64 owners stay compiled.
    #[arg(long, default_value = "auto")]
    decode_rows: cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting,
    #[arg(long)]
    model_id: Option<String>,
    #[command(flatten)]
    pub prefix: PrefixArgs,
    #[command(flatten)]
    decode_share: crate::shared::prefill_share::DecodeShareArgs,
    #[command(flatten)]
    loop_abort: crate::shared::loop_abort::LoopAbortArgs,
    #[command(flatten)]
    token_io: TokenIoArgs,
    #[command(flatten)]
    pub api: crate::shared::api::ApiArgs,
}

fn opens_expert_sessions(working: &SparkWorkingSet) -> bool {
    !working.spark_layers.is_empty()
}

impl ServeArgs {
    fn endpoint(&self, ingress: SparkIngress) -> SparkEndpoint {
        SparkEndpoint { ring_depth: None, capacity: self.prefill_rows, ingress, partial_reply_bytes: None }
    }

    fn shape(&self) -> Result<cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillPlan> {
        use cuteafd_loader_placement::{serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillOverrides};
        let shape = prefill_shape(self.peers.len(), cuteafd_loader_plan::plan::Family::prefill_limits(&cuteafd_loader_step5::plan::families::step5::STEP5), PrefillOverrides {
            unit_rows: (self.prefill_rows != 0).then_some(u64::from(self.prefill_rows)),
            waves: (self.prefill_waves != 0).then_some(u64::from(self.prefill_waves)),
            span_rows: None, reserve_rows: None,
        })?;
        cuteafd_bench::context::ResolvedSettings::prefill(shape).publish();
        Ok(shape)
    }

    fn kv_formats(&self) -> Result<Step5KvFormats> {
        let default = cuteafd_loader_step5::plan::families::step5::DEFAULT_KV;
        let sliding = self.swa_kv_cache.or_else(|| match self.kv_cache {
            cuteafd_core::GqaKvFormat { k, v } if k == v && matches!(k,
                cuteafd_core::KvPrecision::Bf16 | cuteafd_core::KvPrecision::Fp8) => Some(k),
            _ => None,
        });
        Ok(Step5KvFormats::resolve(default.into(), Some(self.kv_cache), sliding)?)
    }

    fn decode_shape(&self) -> Result<cuteafd_loader_step5::plan::families::step5::decode::DecodeShape> {
        use cuteafd_loader_plan::plan::decode_rows::DecodeRowsRequest;
        use cuteafd_loader_step5::plan::families::step5::decode::DecodeShape;
        let decode = DecodeShape::resolve_public(DecodeRowsRequest {
            requested: self.decode_rows.as_option(),
            concurrency: u64::from(self.max_sequences),
            decode_lanes: 1,
            rtx_gpus: if self.split_device.is_some() { 2 } else { 1 },
            draft_length: self.draft_length.draft_length.map(u32::try_from).transpose()?,
        })?;
        cuteafd_bench::context::set_resolved("decode-rows", &decode.rows().to_string());
        Ok(decode)
    }

    fn validate(&self) -> Result<()> {
        self.validate_shape(self.shape()?, self.decode_shape()?)
    }

    fn validate_shape(&self, shape: cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillPlan,
        decode: cuteafd_loader_step5::plan::families::step5::decode::DecodeShape) -> Result<()> {
        self.kv_formats()?;
        cuteafd_core::concurrency::validate("step5", u64::from(self.max_sequences))?;
        decode.validate_public_extent(usize::from(self.max_sequences), usize::try_from(shape.unit_rows)?)?;
        ensure!(self.device >= 0 && self.split_device.is_none_or(|d| d >= 0 && d != self.device),
            "Step-5 needs one GPU or two distinct actual GPUs");
        // Transport check only: the checkpoint's own format and the shared
        // width-class ranges decide the world in admission (spark_recipe).
        ensure!(self.peers.is_empty() || ["exl3", "fp8", "nvfp4"].iter().any(|format|
            cuteafd_core::tp_units::spark_package_worlds("step5", format).contains(&self.peers.len())),
            "Step-5 requires a shared width-class Spark recipe");
        ensure!(self.peers.iter().enumerate().all(|(i, peer)| !self.peers[..i].contains(peer)),
            "Step-5 Spark peers must be distinct");
        ensure!(self.max_context == 0 || (262_144..=1_048_576).contains(&self.max_context),
            "Step-5 request context must be automatic or 256K..=1M");
        ensure!(u64::from(self.max_sequences) <= shape.unit_rows,
            "Step-5 sequence capacity exceeds row capacity");
        ensure!(u64::from(self.mtp) < shape.unit_rows,
            "Step-5 predictor depth exceeds row capacity");
        ensure!(self.token_io.embed_placement == EmbedPlacement::Gpu,
            "Step-5 requires admitted GPU token embeddings");
        ensure!(self.prefix.prefix_partial == crate::shared::prefix::Toggle::Off,
            "Step-5 supports exact prefix frontiers only");
        Ok(())
    }
}

/// The sealed package's exports, which the shared Spark admission covers. All
/// layouts must agree; worker admission independently validates loaded exports.
pub fn package_exports(manifest: &serde_json::Value) -> Result<Vec<u32>> {
    let layouts = manifest["layouts"].as_object().context("Step-5 package layouts missing")?;
    let mut exports = None;
    for layout in layouts.values() {
        ensure!(layout["hidden"] == 4096 && layout["experts"] == 352
            && layout["top_k"] == 8 && layout["intermediate"] == 1536,
            "Step-5 package geometry differs from checkpoint");
        let capacities = layout["capacities"].as_array().context("Step-5 package capacities missing")?
            .iter().map(|v| v["capacity"].as_u64().context("Step-5 package capacity must be integer")
                .and_then(|capacity| Ok(u32::try_from(capacity)?)))
            .collect::<Result<Vec<_>>>()?;
        ensure!(!capacities.is_empty() && exports.as_ref().is_none_or(|known| known == &capacities),
            "Step-5 installed package extents disagree or are empty");
        exports = Some(capacities);
    }
    exports.context("Step-5 installed package has no layouts")
}

/// The one Step-5 Spark admission for serve and golden: the endpoint's unit,
/// typed owners over the sealed package's exports.
pub fn spark_model(exports: &[u32], endpoint: SparkEndpoint, waves: u64, clients: usize,
    max_frame_bytes: usize) -> Result<ModelAdmission> {
    let executions = cuteafd_loader_plan::plan::spark_executions::admit_family("step5", exports, None,
        u64::from(endpoint.capacity), waves)?;
    ModelAdmission::for_clients(ExpertGeometry::STEP5, endpoint, spark_rings(max_frame_bytes)?, clients, executions)
}

// Startup loads the whole selected namespace, not just the current layer route.
// Shared SWA/CSA projections are packed even when CSA finishes per member.
const PACKED_PROGRAM_ROLES: &[(&str, crate::shared::prefill_packing::ProgramRows)] = {
    use crate::shared::prefill_packing::ProgramRows::{PackedRows, SequenceLocal};
    &[
        ("hidden_norm", PackedRows),
        ("attn_q", PackedRows), ("attn_kv", PackedRows), ("attn_gate", PackedRows),
        ("attn_out", PackedRows), ("attn_out_partial", PackedRows),
        ("head_gate", PackedRows),
        ("swa_q_norm_rope", PackedRows), ("swa_k_norm_rope", PackedRows),
        ("csa_q_norm_rope", PackedRows), ("csa_k_norm_rope", PackedRows),
        ("index_q", PackedRows), ("index_kz", PackedRows),
        ("index_q_norm", PackedRows), ("index_k_norm", PackedRows),
        ("index_weight", PackedRows),
        ("dense_gate_up", PackedRows), ("dense_down", PackedRows),
        ("post_silu_w13824_c7", PackedRows), ("post_silu_w13824_c10", PackedRows),
        ("post_silu_split_w13824_c7", PackedRows), ("post_silu_split_w13824_c10", PackedRows),
        ("router", PackedRows), ("route_weights", PackedRows),
        ("shared_gate_up", PackedRows), ("shared_down", PackedRows),
        ("post_silu_w1536_c7", PackedRows), ("post_silu_w1536_c10", PackedRows),
        ("post_silu_split_w1536_c7", PackedRows), ("post_silu_split_w1536_c10", PackedRows),
        ("residual_bf16", PackedRows), ("residual_f32", PackedRows),
        ("expert_input_quant", PackedRows), ("pack_fp8_kv_plane", PackedRows),
        ("sliding_positions", SequenceLocal), ("sliding_commit", SequenceLocal),
        ("swa_attention", SequenceLocal), ("swa_attention_fp8", SequenceLocal),
        ("csa_attention", SequenceLocal), ("csa_attention_fp8", SequenceLocal),
        ("region_compress", SequenceLocal), ("region_scores", SequenceLocal),
        ("region_selection", SequenceLocal), ("region_commit", SequenceLocal),
        // Predictor/head calls retain their member-local row count. RoPE runs at load.
        ("final_norm", SequenceLocal), ("mtp_eh", SequenceLocal),
        ("rope_s192_llama3", SequenceLocal), ("rope_s192_plain", SequenceLocal),
        ("rope_s32_llama3", SequenceLocal), ("rope_s32_plain", SequenceLocal),
        ("rope_s64_llama3", SequenceLocal), ("rope_s64_plain", SequenceLocal),
    ]
};

fn packed_program_inventory(split: bool, formats: Step5KvFormats) -> Vec<(String, crate::shared::prefill_packing::ProgramRows)> {
    use crate::shared::prefill_packing::ProgramRows::{PackedRows, SequenceLocal};
    let candidate_roles = [
        ("pack_int_kv_plane_i8", PackedRows), ("pack_int_kv_plane_i4", PackedRows),
        ("swa_attention_kv_i8", SequenceLocal), ("csa_attention_kv_i8", SequenceLocal),
        ("csa_attention_kv_i8_i4", SequenceLocal), ("csa_attention_kv_i4", SequenceLocal),
        // BMS CSA pages (#417): their readers and seals run per member (a BMS launch never packs).
        ("csa_attention_kv_i4m", SequenceLocal), ("csa_attention_kv_i8_i4m", SequenceLocal),
        ("bms_seal_kv_i4m", SequenceLocal), ("bms_seal_from_kv_i4m", SequenceLocal),
        ("bms_seal_kv_i8_i4m", SequenceLocal), ("bms_seal_from_kv_i8_i4m", SequenceLocal),
    ];
    std::iter::once("step5").chain(split.then_some("step52")).flat_map(|namespace|
        PACKED_PROGRAM_ROLES.iter().chain(&candidate_roles)
            .map(move |&(suffix, role)| (format!("{namespace}_{suffix}"), role)))
        .filter(|(name, _)| formats.program_enabled(name)).collect()
}

/// `*_live` twins launch only inside bucketed decode sections, never in a
/// packed prefill pass, so they carry no packed role. A twin without its base
/// program stays required and fails the inventory check.
fn packed_required<'a>(loaded: &[&'a str]) -> Vec<&'a str> {
    loaded.iter().copied().filter(|name| name.strip_suffix("_live").is_none_or(|base| !loaded.contains(&base))).collect()
}

fn coordinator_packing_cap(programs: &cuteafd_ffi::programs::Programs<'_>, split: bool, formats: Step5KvFormats,
    mode: crate::shared::prefill_packing::PackingMode, rows: usize) -> Result<usize> {
    use crate::shared::prefill_packing::{coordinator_row_cap, validate_program_inventory, PackingMode};
    let selected = cuteafd_core::coordinator_programs::CoordinatorPrograms {
        family: "step5", split_family: split.then_some("step52") };
    let owned = packed_program_inventory(split, formats);
    let inventory = owned.iter().map(|(name, role)| (name.as_str(), *role)).collect::<Vec<_>>();
    let loaded = programs.names().filter(|name| selected.contains(name) && formats.program_enabled(name)).collect::<Vec<_>>();
    validate_program_inventory(packed_required(&loaded), &inventory)?;
    if mode == PackingMode::Exact { coordinator_row_cap(programs, inventory, rows) } else { Ok(rows) }
}

/// Build-time and cross-family check: validate every Step-5 packed-path export
/// in `manifest` against the runtime packing inventory. Returns `Ok(())` when
/// `manifest` carries no Step-5 programs.
pub fn validate_manifest_packing_inventory(manifest: &serde_json::Value) -> Result<()> {
    use crate::shared::prefill_packing::validate_program_inventory;
    use cuteafd_core::GqaPlaneServingLayout;
    let programs = manifest["programs"].as_array().context("Step5 packing check: manifest has no programs")?;
    let names: Vec<&str> = programs.iter()
        .map(|entry| entry["name"].as_str().context("Step5 packing check: program without a name"))
        .collect::<Result<_>>()?;
    if !names.iter().any(|name| name.starts_with("step5_")) {
        return Ok(());
    }
    let split = names.iter().any(|name| name.starts_with("step52_"));
    let selected = cuteafd_core::coordinator_programs::CoordinatorPrograms {
        family: "step5", split_family: split.then_some("step52") };
    let mut format_sets = vec![
        Step5KvFormats { full: GqaPlaneServingLayout::Fp8, sliding: GqaPlaneServingLayout::Fp8 },
        Step5KvFormats { full: GqaPlaneServingLayout::Bf16, sliding: GqaPlaneServingLayout::Bf16 },
    ];
    for (full, sentinel) in [
        (GqaPlaneServingLayout::I8, "step5_csa_attention_kv_i8"),
        (GqaPlaneServingLayout::I8I4, "step5_csa_attention_kv_i8_i4"),
        (GqaPlaneServingLayout::I4, "step5_csa_attention_kv_i4"),
        (GqaPlaneServingLayout::I4m, "step5_csa_attention_kv_i4m"),
        (GqaPlaneServingLayout::I8I4m, "step5_csa_attention_kv_i8_i4m"),
    ] {
        if names.contains(&sentinel) {
            let sliding = if names.contains(&"step5_swa_attention_kv_i8") {
                GqaPlaneServingLayout::I8
            } else {
                GqaPlaneServingLayout::Fp8
            };
            format_sets.push(Step5KvFormats { full, sliding });
        }
    }
    for formats in format_sets {
        let owned = packed_program_inventory(split, formats);
        let inventory = owned.iter().map(|(name, role)| (name.as_str(), *role)).collect::<Vec<_>>();
        let loaded = names.iter().copied()
            .filter(|name| selected.contains(name) && formats.program_enabled(name))
            .collect::<Vec<_>>();
        validate_program_inventory(packed_required(&loaded), &inventory)
            .with_context(|| format!("Step5 packing inventory mismatch (split={split}, formats={formats:?})"))?;
    }
    Ok(())
}

fn with_backend<T>(args: &ServeArgs,
    run: impl FnOnce(&Step5Backend<'_, '_>, usize, crate::shared::vision::still::Ready) -> Result<T>) -> Result<T> {
    let shape = args.shape()?;
    let serving_context = cuteafd_loader_placement::placement::planner::Context::resolve(
        if args.max_context == 0 { 1_048_576 } else { args.max_context }, (args.max_context > 0).then_some(args.max_context));
    let mut resolved = args.clone();
    resolved.max_context = serving_context.maximum;
    resolved.prefill_rows = u32::try_from(shape.unit_rows)?;
    resolved.prefill_waves = u8::try_from(shape.waves)?;
    let args = &resolved;
    let decode = args.decode_shape()?;
    args.validate_shape(shape, decode)?;
    let startup = std::time::Instant::now();
    let view = args.attention.selected_view.clone().map(Ok)
        .unwrap_or_else(|| args.attention.select(&args.snapshot))?;
    args.attention.validate_view(&view)?;
    crate::cli::publish_core_view(&view);
    let mut checkpoint = cuteafd_loader_plan::plan::files::open_coordinator_view_with_families(cuteafd_loader_step5::FAMILIES, &view, false, args.mtp > 0)?;
    if args.vision.vision != cuteafd_loader_plan::plan::MediaMode::Off {
        let vision = cuteafd_loader_plan::plan::files::open_role_view_with_families(cuteafd_loader_step5::FAMILIES, &view,
            cuteafd_loader_plan::plan::files::ReadRole::Vision)?;
        checkpoint.tensors.extend(vision.tensors);
        checkpoint.tensors.sort_by(|a, b| a.meta.name.cmp(&b.meta.name));
        checkpoint.missing_shards.extend(vision.missing_shards);
        checkpoint.missing_shards.sort();
        checkpoint.missing_shards.dedup();
    }
    let cfg = Config::parse(&checkpoint)?;
    cuteafd_bench::context::set_family(cfg.family_id());
    let mut catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(&view, cuteafd_loader_step5::FAMILIES)?;
    cuteafd_loader_plan::plan::expert_catalog::select_catalog_draft_with_family(&mut catalog, &cuteafd_loader_step5::plan::families::step5::STEP5, DraftOwnership::None)?;
    ensure!(catalog.routed_experts().geometry()? == ExpertGeometry::STEP5, "Step-5 routed geometry mismatch");
    let format = super::experts::StepExperts::from_catalog(&catalog)?;
    cuteafd_core::set_expert_geometry(ExpertGeometry::STEP5)
        .map_err(|_| anyhow::anyhow!("Step-5 serving requires an isolated process"))?;
    let metadata = cuteafd_loader_placement::plan::checkpoint::read_json(&format.package_manifest(&args.native_lib)?)?;
    let exports = format.exports(&metadata)?;
    // SAFETY: this owner outlives all programs, native lanes, transports and allocations.
    let library = Arc::new(unsafe { NativeLibrary::load(&args.native_lib)? });
    library.cuda_set_device(args.device)?;
    let ids = std::iter::once(args.device).chain(args.split_device).collect::<Vec<_>>();
    let devices = ids.iter().map(|&id| Device { library: &library, id }).collect::<Vec<_>>();
    let programs = library.programs()?.with_manifest(&args.manifest)?;
    let formats = args.kv_formats()?;
    // BMS CSA pages (RFC #402) need their kernels: refuse before any allocation without them.
    super::bms::require_programs(formats, |name| programs.names().any(|exported| exported == name))?;
    let coordinator_cap = coordinator_packing_cap(&programs, args.split_device.is_some(), formats,
        args.prefill_packing, args.prefill_rows as usize)?;
    let selected = cuteafd_core::coordinator_programs::CoordinatorPrograms {
        family: "step5", split_family: args.split_device.map(|_| "step52") };
    let contract = std::rc::Rc::new(cuteafd_loader_step5::plan::families::step5::coordinator::CoordinatorContract::from_checkpoint(&checkpoint)?);
    let specs = programs.names().map(|name| programs.spec(name)).collect::<Result<Vec<_>>>()?;
    let manifest = cuteafd_loader_placement::placement::inventory::ProgramsManifest::from_specs(specs.into_iter())?;
    let native_selection = std::rc::Rc::new(cuteafd_loader_step5::plan::families::step5::native::NativeSelection::resolve(
        &contract, &cfg, ids.len(), usize::from(args.mtp), args.prefill_rows as usize, Some(&manifest))?);
    let measured = RuntimeInventory::measure(&library, &ids, InventoryPhase::PreWeight, |id| {
        programs.load_matching(|name| (selected.contains(name) && formats.program_enabled(name))
            || native_selection.resolved.programs.iter().any(|selected| selected == name))?;
        if let Some(other) = ids.iter().copied().find(|&other| other != id) {
            library.cuda_enable_peer(other)?;
            library.peer_exchange_initialize()?;
            library.peer_abort_initialize()?;
            if cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics() {
                library.peer_diagnostic_initialize()?;
            }
        }
        Ok(())
    })?;
    let mut selected_programs = ProgramSet::from_names(
        cuteafd_loader_step5::plan::families::step5::native::program_prefixes(ids.len() == 2), programs.names().filter(|name| formats.program_enabled(name)));
    native_selection.augment_programs(&mut selected_programs);
    let pending_code = ids.iter().enumerate().map(|(rank, &id)| crate::shared::inventory::pending_code(
        &library, id, rank, ids.len() == 2, "step5", &format.package_name(), &selected_programs))
        .collect::<Result<Vec<_>>>()?;
    let reserve = cuteafd_loader_placement::placement::reserve::gpu("step5");
    let graph_layout = cuteafd_loader_step5::serving_capacity::step5_graphs::Step5GraphLayout::resolve(
        &catalog, &contract, ids.len(), args.peers.len());
    let mut inputs = RuntimeInputs { decode, vision: None, spark_owners: Vec::new(), spark_bytes: cuteafd_loader_placement::serving_capacity::spark_memory::runtime_bytes(&args.peers.iter().map(ToString::to_string).collect::<Vec<_>>())?, graph_layout, decode_graphs: args.decode_graphs, bf16_target_head: crate::shared::target_head::TargetHead::configured().blas_head(true),
        host: Default::default(), resident_weight_limit: Some(crate::shared::memory::budget::resident_weight_limit()), spark_reply_formats: cuteafd_core::spark_reply::requested(), full_format: formats.full, kv_format: formats.sliding, inventory: Inventory { gpus: measured.baselines(&[]).into_iter()
        .map(|(capacity_bytes, baseline)| GpuBudget { capacity_bytes, baseline, reserve_bytes: reserve }).collect(),
        spark_ranks: args.peers.len(), peer_access: ids.len() == 2 }, rows: usize::try_from(shape.span_rows)?,
        waves: usize::from(args.prefill_waves), unit: args.prefill_rows as usize,
        sequences: usize::from(args.max_sequences), context: args.max_context, serving_context,
        requested_pool: args.pool_tokens, target_pool: None,
        marks: admission::prefix_marks(&args.prefix, usize::from(args.max_sequences)),
        peer_diagnostics: cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics(), pending_code,
        onboard: cuteafd_loader_step5::plan::families::step5::admission::OnboardInputs::new(&catalog,
            Some(&args.manifest), args.prefill_rows as usize, ids.len(), usize::from(args.prefill_waves),
            args.rtx_expert_layers.resolve(catalog.routed_experts().routed_layers()))? };
    inputs.host = cuteafd_loader_step5::plan::families::step5::admission::HostInputs::from_contract(
        &contract, ids.len(), cuteafd_loader_io::formats::mapped_preload::host_memory()?,
        match args.prefix.host_cache_bytes {
            crate::shared::prefix::budget::HostBudget::Auto => None,
            crate::shared::prefix::budget::HostBudget::Bytes(bytes) => Some(bytes),
        }, args.prefix.host_cache_headroom_bytes)?;
    inputs.spark_owners = cuteafd_loader_step5::plan::families::step5::admission::spark_owners(&catalog, &inputs)?;
    inputs.vision = cuteafd_loader_plan::placement::still_encoder::StillEncoder::planned(&checkpoint,
        args.vision.vision, args.vision.vision_replicas, &cuteafd_loader_step5::placement::families::step5::budgets(&inputs)?,
        args.vision.media_cache_bytes.unwrap_or(256 << 20))?;
    tracing::info!(elapsed_s = startup.elapsed().as_secs_f64(), "Step-5 startup inventory complete");
    let planning = std::time::Instant::now();
    // One admission: the contract prices every retained owner, and native ABIs
    // are validated against the ownership it selected.
    let (admission, native_plan) = admission::admit_mtp_with_contract(&programs, &checkpoint, &inputs, usize::from(args.mtp), contract, native_selection)?;
    let mut media = crate::shared::vision::still::Ready::load(&args.vision, &args.snapshot, &args.native_lib,
        &library, &ids, inputs.vision.as_ref().and_then(|vision| vision.admitted(&admission.solved)),
        cuteafd_loader_io::media::ImageFamily::Step5, inputs.vision.as_ref().map_or(0, |vision| vision.media_cache))?;
    publish_reconciliation(args, &ids, &admission.solved)?;
    cuteafd_bench::context::ResolvedSettings::placement(&admission.placement).publish();
    cuteafd_bench::context::set_resolved("max-context-tokens", &admission.solved.served_context().to_string());
    tracing::info!(elapsed_s = planning.elapsed().as_secs_f64(), total_s = startup.elapsed().as_secs_f64(),
        "Step-5 startup planning complete");
    measured.record("step5", &measured.gpus.iter().map(|g| g.free_bytes).collect::<Vec<_>>());
    let endpoint = args.endpoint(format.ingress());
    let clients = admission.ownership.routed_endpoints()?;
    let config = TcpTransportConfig { timing: cuteafd_transport::protocol_v2_timing_from_env(), ..Default::default() };
    // Spark admission is planned (headers only) here and started below, once the
    // coordinator's own allocations are admitted; the coordinator then loads
    // its weights while the Sparks load theirs (and, pushing, in one group).
    let spark_working = SparkWorkingSet {
        rtx_layers: admission.ownership.onboarded_layers().to_vec(),
        spark_layers: (3..91).filter(|layer| !admission.ownership.onboarded(*layer)).collect(), spark_ranks: args.peers.len(),
        prefill_lanes: 1 };
    let bootstrap = super::execution::bootstrap_shape(inputs.unit_rows(), &format)?;
    let spark_admission = if !opens_expert_sessions(&spark_working) { None } else { Some(SparkAdmission::plan_view(&view, ExpertGeometry::STEP5, Some(&catalog), &spark_working, args.peers.len(),
        spark_model(&exports, endpoint, u64::from(args.prefill_waves), clients, config.max_frame_bytes)?)?) };
    let available = inputs.inventory.gpus.iter().map(GpuBudget::available).collect::<Vec<_>>();
    let reserves = (0..ids.len()).map(|rank| {
        let native = Execution::serving_admission_with_plan(&programs, &checkpoint, &admission.ownership, rank, inputs.unit_rows(),
            inputs.rows, inputs.logit_rows(), &native_plan)?;
        let mut native = native;
        if rank == usize::from(admission.ownership.execution().spec().head_gpu) {
            let projection = cuteafd_loader_step5::plan::families::step5::native::native_scratch_bytes(
                &native_plan.layouts[rank], inputs.unit_rows())?;
            native.workspace = cuteafd_loader_step5::plan::families::step5::native::with_arena_phase(
                native.workspace, projection,
                cuteafd_loader_step5::plan::families::step5::native::mtp_forecast_workspace(inputs.unit_rows(), usize::from(args.mtp), inputs.kv_format)?)?;
        }
        let native = native.check(u64::MAX, &[])?;
        let total = future_allocation_bytes(&admission.placement.items[rank], &inputs.inventory.gpus[rank])?;
        total.checked_sub(native).context("Step-5 native allocation missing from solved ledger")
    }).collect::<Result<Vec<_>>>()?;
    let head_rank = usize::from(admission.ownership.execution().spec().head_gpu);
    // The solved expert arenas: TP2 halves over two GPUs, else the entry GPU's whole layers.
    let onboarded_budget = match &admission.placement.tp2 {
        Some(range) => Some(OnboardBudget::Tp2([usize::try_from(range.peak_bytes[0])?, usize::try_from(range.peak_bytes[1])?])),
        None => admission.placement.expert_ranges.get(usize::from(
            admission.ownership.execution().spec().entry_gpu)).filter(|range| range.layers > 0)
            .map(|range| usize::try_from(range.peak_bytes)).transpose()?.map(OnboardBudget::Whole),
    };
    let predictor_budget = if args.mtp > 0 {
        let own = cuteafd_loader_step5::plan::families::step5::coordinator::RankWeightLayout::mtp_weight_charge(
            &checkpoint, &native_plan.contract, usize::from(args.mtp))?;
        let total = future_allocation_bytes(&admission.placement.items[head_rank], &inputs.inventory.gpus[head_rank])?;
        Some((available[head_rank], total.checked_sub(own).context("Step-5 predictor absent from ledger")?))
    } else { None };
    crate::shared::inventory::startup_probe(&library, &ids, "step5/pre-weight", Default::default())?;
    let caches = devices.iter().enumerate().map(|(rank, &device)| Ok(RefCell::new(CacheRank::new(device,
        admission.cache.clone(), rank, inputs.sequences as u64, admission.marks as u64,
        admission.placement.pool_tokens / 64, admission.reservations[rank].total)?
        // The admitted BMS owners (`placement::cuteafd_loader_step5::plan::families::step5::bms_owners`).
        .with_bms(admission.cache.bms_rank(rank, inputs.sequences,
            inputs.rows.min(cuteafd_loader_step5::placement::families::step5::DECODE_ROWS), inputs.unit_rows(), inputs.rows)?)?)))
        .collect::<Result<Vec<_>>>()?;
    let stages = devices.iter().enumerate().map(|(rank, &device)| {
        let cache = caches[rank].borrow();
        Staging::new_for_units(device, &programs, &cache,
            Staging::bytes_for_sequences(&admission.cache, rank, inputs.sequences)?, inputs.sequences, inputs.unit_rows())
    }).collect::<Result<Vec<_>>>()?;
    let target_input = Inputs::allocate(devices[0], inputs.rows, Inputs::bytes(inputs.rows)?)?;
    crate::shared::inventory::startup_probe(&library, &ids, "step5/cache-staging-inputs", Default::default())?;
    let tensor = checkpoint.tensors.iter().find(|t| t.meta.name == "model.embed_tokens.weight")
        .context("Step-5 embedding header missing")?;
    let source = EmbedSource::new(&args.snapshot, &tensor.shard, &tensor.meta, cfg.hidden)?;
    library.cuda_set_device(args.device)?;
    let ownership = admission.ownership;
    let caches_ref: Vec<_> = caches.iter().collect();
    let stages_ref: Vec<_> = stages.iter().collect();
    let bms_sealer = super::bms::program_sealer(&programs, &caches_ref, &stages_ref, 92, inputs.rows)?;
    // Required namespace pushes plan all selected expert payloads before membership.
    use crate::shared::experts::rtx::{dense, push::{CoordinatorPush, PushPolicy}};
    let native_start = std::time::Instant::now();
    let policy = PushPolicy::for_snapshot(&args.snapshot)?;
    // One arena per coordinator GPU: target operands, trellis cores and, on the
    // entry rank, the embedding table.
    let entry = usize::from(ownership.execution().spec().entry_gpu);
    let weight_arenas = devices.iter().enumerate().map(|(rank, &device)|
        crate::shared::memory::weight_arena::DeviceWeightArena::new(device,
            super::weights::target_arena(&native_plan.layouts[rank], Some(&native_plan.contract.rope_tables),
                device.id, 92, rank == entry)?, ArenaTag::weights("step5/target")))
        .collect::<Result<Vec<_>>>()?;
    let load = || TokenEmbedding::load_with(&library, source.clone(), EmbedPlacement::Gpu, || -> Result<_> {
        let native = Execution::load_native_with_plan(&programs, &checkpoint, &ownership, &caches_ref, &stages_ref,
            inputs.unit_rows(), inputs.rows, inputs.logit_rows(), &available, &reserves, 92, &native_plan, Some(&weight_arenas))?;
        crate::shared::inventory::startup_probe(&library, &ids, "step5/target-native-loaded", Default::default())?;
        let mtp = predictor_budget.map(|(available, reserved)| native.load_predictor(
            &programs, &checkpoint, &caches[head_rank].borrow(), stages[head_rank].stream.clone(),
            usize::from(args.mtp), inputs.unit_rows(), available, &[reserved])).transpose()?;
        crate::shared::inventory::startup_probe(&library, &ids, "step5/mtp-loaded", Default::default())?;
        Ok((native, mtp))
    }, |name, bytes| crate::shared::memory::weight_arena::weight_allocation(devices[entry], Some(&weight_arenas[entry]), name, bytes, ArenaTag::weights("step5/target")));
    let planned = policy.plan(|| -> Result<_> {
        ensure!(spark_admission.as_ref().is_none_or(|plan| plan.coordinator_pushes()), "Step-5 Spark admission did not select required push");
        let recorder = dense::Recorder::start(true)?.context("dense recorder")?;
        let loaded = load();
        let mut records = recorder.finish();
        records.extend(media.push.records());
        let loaded = loaded?;
        let (landed, operands, staged, steps, largest, finishes) = records.summary();
        tracing::info!(landed, operands, staged, steps, largest_step_bytes = largest, finishes,
            "Step-5 coordinator dense records planned");
        let expert_world = if spark_admission.is_some() { args.peers.len() } else { 0 };
        let dense = dense::plan_records(&args.snapshot, records.clone(), &devices, expert_world)?;
        let experts = if ownership.onboarded_layers().is_empty() { None } else {
            let budget = onboarded_budget.context("Step-5 onboarded layers without a solved expert arena")?;
            let package = budget.package(&format, &args.native_lib)?;
            Some(budget.push_plan(&catalog, &package, ownership.onboarded_layers(), inputs.unit_rows(), devices.len())?)
        };
        let prepared = if expert_world == 0 {
            (CoordinatorPush::prepare_alone_view(&view, Some(&catalog), devices.len(), experts)?, None)
        } else {
            let (push, streams, ranks) = CoordinatorPush::prepare_view(&view, Some(&catalog), devices.len(), experts)?;
            (push, Some((streams, ranks)))
        };
        Ok((prepared, loaded, records, dense))
    })?;
    let (coordinator, ranks) = match planned {
        Some(((push, ranks), loaded, records, dense)) => (Some((push, loaded, records, dense)), ranks),
        None => (None, None),
    };
    tracing::info!(elapsed_s = native_start.elapsed().as_secs_f64(), total_s = startup.elapsed().as_secs_f64(),
        "Step-5 startup native preparation complete");
    let push_start = std::time::Instant::now();
    let expert_world = if spark_admission.is_some() { args.peers.len() } else { 0 };
    let pending = spark_admission.map(|plan| plan.start_with(&args.peers, ranks)).transpose()?;
    let (embedding, native, mtp) = crate::shared::placement::load_while_admitting(pending, || {
        let ((embedding, (native, mtp)), mut pushed) = match coordinator {
            Some((push, loaded, records, dense)) => {
                let split = crate::shared::memory::load_timing::Split::start();
                let (received, ()) = push.receive_with(devices.clone(), Some(&catalog), expert_world, Some(Ok(dense)), || ());
                let pushed = policy.committed(received)?;
                split.log("step5 dense and onboarded expert push");
                tracing::info!(operands = records.operands.len(), steps = records.steps.len(),
                    "Step-5 coordinator dense operands landed");
                (loaded, pushed)
            }
            None => (load()?, None),
        };
        // Onboarded EXL3 routed layers inside their solved expert arenas:
        // TP2 halves over two GPUs, else whole on the entry GPU.
        let entry = usize::from(ownership.execution().spec().entry_gpu);
        let onboarded = ownership.onboarded_layers();
        if onboarded.is_empty() { return Ok((embedding, native, mtp)); }
        let budget = onboarded_budget.context("Step-5 onboarded layers without a solved expert arena")?;
        let package = budget.package(&format, &args.native_lib)?;
        let native = match budget {
            OnboardBudget::Whole(peak) => {
                let payload = pushed.take().map(|ranks| {
                    ensure!(ranks.len() == 1, "Step-5 whole expert payload requires one coordinator rank");
                    ranks.into_iter().next().context("Step-5 whole expert payload")
                }).transpose()?;
                native.with_onboarded(devices[entry], &catalog, &package, onboarded, inputs.unit_rows(), peak, payload)
            }
            OnboardBudget::Tp2(peaks) => {
                let payload = pushed.take().map(|ranks| <[_; 2]>::try_from(ranks)
                    .map_err(|_| anyhow::anyhow!("Step-5 TP2 payload requires two coordinator ranks"))).transpose()?;
                native.with_onboarded_tp2([devices[0], devices[1]], &catalog, &package, onboarded,
                    inputs.unit_rows(), peaks, payload)
            }
        }?;
        Ok((embedding, native, mtp))
    })?;
    std::mem::take(&mut media.push).commit()?;
    tracing::info!(elapsed_s = push_start.elapsed().as_secs_f64(), total_s = startup.elapsed().as_secs_f64(),
        "Step-5 startup weight delivery complete");
    if crate::shared::inventory::startup_probe_enabled() {
        // Arena receipts exist from Load: one backing per GPU plus a view per owner.
        use crate::shared::memory::receipts::{Census, Inventory};
        let coordinator = cuteafd_loader_placement::placement::planner::CoordinatorDevices::new(&ids)?;
        let mut weights = Inventory::new(coordinator, "step5.target", cuteafd_loader_placement::placement::planner::Lifetime::RESIDENT,
            cuteafd_core::memory_layout::Category::Weights, "step5 weights");
        native.inventory(&mut weights)?;
        if let Some(mtp) = &mtp { mtp.inventory(&mut weights)?; }
        let mut census = Census::default();
        census.owners(weights.receipts);
        census.owners(embedding.allocation_receipts(coordinator, "step5.embedding")?);
        census.normalize(admission.solved.facts.phase_order)?;
        crate::shared::inventory::startup_probe(&library, &ids, "step5/weights-loaded",
            crate::shared::inventory::StartupEvidence { census: Some(&census), ..Default::default() })?;
    }
    let bind_start = std::time::Instant::now();
    if !spark_working.spark_layers.is_empty() {
        cuteafd_transport::worker_selection::require_peer_clients(&args.peers, endpoint, clients)?;
    }
    let transport = if !opens_expert_sessions(&spark_working) { None } else {
        let world = SparkWorld::canonical(args.peers.len())?;
        Some(devices[0].own(|| {
        // One return slot per prefill wave.
        let waves = usize::from(args.prefill_waves);
        let mut link = SparkLink::new_waves(&library, world, &args.peers, args.prefill_rows, config, 4096 * 2,
            waves, args.prefill_rows)?;
        link.enable_terminal_ownership(library.clone())?;
        link.bootstrap(&bootstrap)?;
        Ok(link)
    })?) };
    library.cuda_set_device(args.device)?;
    let mut execution = Execution::bind_native(&checkpoint, ownership, native, caches_ref, stages_ref, inputs.rows,
        transport, 92, 1)?;
    execution.configure_graphs(args.decode_graphs, args.decode_graph_buckets, graph_layout)?;
    let backend = Step5Backend::new(&execution, caches.iter().collect(), &embedding, &target_input, inputs.decode)?
        .with_served_context(usize::try_from(admission.solved.served_context())?)?
        .with_admitted_host(admission.host_cache_bytes, admission.host_geometry)
        .with_prefill_depth(crate::shared::prefill_depth::PrefillDepth::new(usize::from(args.prefill_waves),
            args.prefill_rows as usize)?)?
        .configure_packing(args.prefill_packing, coordinator_cap)?
        .with_bms_sealer(bms_sealer.as_ref())?;
    if mtp.is_some() {
        crate::shared::draft::report::publish(mtp_layout(&ids, u8::try_from(head_rank)?,
            &admission.cache, &admission.solved, inputs.sequences)?);
    }
    let backend = if let Some(mtp) = &mtp { backend.with_mtp(mtp) } else { backend };
    let backend = backend.with_vision(crate::shared::vision::perception::Binding::new(&args.snapshot,
        cuteafd_loader_io::media::ImageFamily::Step5, media.preparer.is_some(), cfg.vocab as u32)?);
    if args.decode_graphs { backend.warm_decode_graphs(graph_layout)?; }
    library.cuda_set_device(args.device)?;
    tracing::info!(elapsed_s = bind_start.elapsed().as_secs_f64(), total_s = startup.elapsed().as_secs_f64(),
        "Step-5 startup native binding complete");
    tracing::info!(rows=inputs.rows, sequences=inputs.sequences, mtp=args.mtp,
        context=backend.geometry().max_context, pool_tokens=admission.placement.pool_tokens,
        "Step-5 admitted target and native predictor depth");
    run(&backend, inputs.sequences, media)
}

pub(super) fn future_allocation_bytes(items: &[cuteafd_core::memory_layout::Item], gpu: &GpuBudget) -> Result<u64> {
    let total = items.iter().try_fold(0u64, |sum, item| sum.checked_add(item.bytes))
        .context("Step-5 solved allocation overflow")?;
    // CUDA free already excludes this occupancy; only future owners belong in
    // native/predictor checks against GpuBudget::available().
    let sampled = match gpu.baseline {
        cuteafd_loader_placement::placement::Baseline::Measured { free_bytes } => gpu.capacity_bytes
            .checked_sub(free_bytes).context("Step-5 sample exceeds physical capacity")?,
        cuteafd_loader_placement::placement::Baseline::Planned { .. } => 0,
    };
    let owners = items.iter().filter(|item| cuteafd_loader_placement::placement::sampled_baseline::is_source(&item.group))
        .collect::<Vec<_>>();
    ensure!(owners.len() == usize::from(sampled > 0), "Step-5 sampled owner must appear exactly once");
    let published = owners.iter().try_fold(0u64, |sum, item| sum.checked_add(item.bytes))
        .context("Step-5 sampled owner overflow")?;
    ensure!(published == sampled, "Step-5 sampled owner differs from measured occupancy");
    total.checked_sub(published).context("Step-5 sampled owner missing from solved ledger")
}

fn mtp_layout(ids: &[i32], head: u8, cache: &cuteafd_loader_step5::serving_capacity::step5::Step5CacheLayout,
    plan: &cuteafd_loader_placement::placement::planner::ResolvedPlan, sequences: usize)
    -> Result<crate::shared::draft::report::DrafterLayout> {
    use crate::shared::draft::report::{self, Kind, Placement};
    let state = &cache.ranks[usize::from(head)];
    let first = state.sliding.iter().find(|ring| ring.mtp).context("Step-5 missing admitted MTP rings")?;
    let mut layout = report::admitted(Kind::Mtp, Placement::Whole, head, ids, plan)?;
    let active = (state.bytes - first.key.offset).checked_mul(sequences as u64).context("Step-5 MTP state overflow")?;
    layout.arena_bytes[0] = layout.arena_bytes[0].checked_add(active).context("Step-5 MTP report overflow")?;
    Ok(layout)
}

fn reconciliation_devices(ids: &[i32]) -> Vec<serde_json::Value> {
    ids.iter().map(|id| serde_json::json!({"device": id})).collect()
}

pub(super) fn publish_reconciliation(args: &ServeArgs, ids: &[i32],
    solved: &cuteafd_loader_placement::placement::planner::ResolvedPlan) -> Result<()> {
    use sha2::{Digest, Sha256};
    cuteafd_loader_placement::placement::reserve::log_plan(solved, "step5");
    let hash = |path: &std::path::Path| -> Result<String> {
        let mut file = std::fs::File::open(path)?;
        let mut digest = Sha256::new();
        std::io::copy(&mut file, &mut digest)?;
        Ok(format!("{:x}", digest.finalize()))
    };
    let formats = args.kv_formats()?;
    cuteafd_ffi::memory_ledger::fault::set_inputs(serde_json::json!({
        "memory_reconciliation_provenance": {
            "schema_version": 1, "family": "step5", "source_commit": cuteafd_core::build_identity().commit(),
            "source_dirty": cuteafd_core::build_identity().dirty(), "toolchain": crate::shared::BUILD_TOOLCHAIN,
            "native_sha256": hash(&args.native_lib)?, "programs_sha256": hash(&args.manifest)?,
            "devices": reconciliation_devices(ids),
            "spark_world": args.peers.len(), "onboard_layers": solved.decisions.onboard_layers,
            "prefill": solved.decisions.prefill, "context": solved.served_context(),
            "kv_cache": format!("{:?}", formats.full), "swa_kv_cache": formats.sliding.label(), "decode_graphs": args.decode_graphs,
            "graph_basis": "per-device bounded byte basis; layout-specific traced rows, or zero untraced base without pins"
        }
    }));
    Ok(())
}

fn worker(args: &ServeArgs, receive: &mut tokio::sync::mpsc::Receiver<cuteafd_api::openai::NativeRequest>,
    stats: &Arc<Mutex<serde_json::Value>>, eos: Vec<u32>, initialized: impl FnOnce(usize, Option<Arc<cuteafd_api::openai::media::MediaPreparer>>) -> Result<()>) -> Result<()> {
    with_backend(args, |backend, sequences, media| {
        let mut media_admission = cuteafd_engine::media::MediaAdmission::new(
            cuteafd_engine::media::EmbeddingCache::new(media.cache_bytes), media.encoder, sequences);
        let drafts = if args.mtp == 0 { scheduler::Drafts::None }
            else { scheduler::Drafts::Neural { depth: usize::from(args.mtp) } };
        scheduler::schedule(backend, &args.snapshot, receive, stats, sequences, drafts, args.draft_length,
            eos, args.decode_share, &args.prefix, args.loop_abort.config(), args.token_io.token_select,
            &mut media_admission, None,
            crate::shared::gpu_turn::primary_process_gpu_turn(args.split_device.is_some()),
            || initialized(backend.geometry().max_context, media.preparer))
    })
}

pub async fn run_serve(mut args: ServeArgs, loading: crate::shared::api::LoadingListener) -> Result<()> {
    args.draft_length.report_inactive(args.mtp > 0);
    use cuteafd_api::openai::{chat::step5::Step5Encoding, ModelEncoding, ModelProfile};
    args.validate()?;
    let view = args.attention.selected_view.clone().map(Ok)
        .unwrap_or_else(|| args.attention.select(&args.snapshot))?;
    args.attention.validate_view(&view)?;
    args.attention.selected_view = Some(view);
    args.prefix.resolve_entries(usize::from(args.max_sequences));
    let api = args.api.load()?;
    let snapshot = args.snapshot.clone();
    let encoding = Arc::new(Step5Encoding::from_snapshot(&snapshot)?);
    let eos = encoding.tokens().eos.clone();
    let model = args.model_id.clone().or_else(|| snapshot.ancestors().find_map(|path| {
        let name = path.file_name()?.to_str()?.strip_prefix("models--")?;
        let (organization, model) = name.split_once("--")?;
        Some(format!("{organization}/{model}"))
    })).context("Step-5 requires --model-id for a snapshot without HF identity")?;
    let profile = ModelProfile::new(model, ModelEncoding::Step5(encoding));
    let (queue, mut receive) = tokio::sync::mpsc::channel(cuteafd_core::concurrency::queue_depth(args.max_sequences as u64) as usize);
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let worker_stats = stats.clone();
    let engine_args = args.clone();
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel::<Result<(usize, Option<Arc<cuteafd_api::openai::media::MediaPreparer>>)>>();
    let handle = tokio::task::spawn_blocking(move || {
        let mut ready = Some(ready_tx);
        let result = worker(&engine_args, &mut receive, &worker_stats, eos, |context, preparer| {
            if let Some(ready) = ready.take() { let _ = ready.send(Ok((context, preparer))); }
            Ok(())
        });
        crate::shared::serve::forward_initialization(result, ready.is_some(), "Step-5 initialization failed", |error| {
            ready.take().expect("pending readiness").send(Err(error)).map_err(|result| match result { Err(error) => error, Ok(_) => unreachable!("sent an error") })
        })
    });
    let (context, preparer) = ready_rx.await.context("Step-5 worker exited before readiness")??;
    let profile = if let Some(preparer) = preparer { profile.with_grouped_vision(preparer) } else { profile };
    let limits = args.prefix.reserve.limits(context)?;
    let hub = crate::shared::console::hub(false, || Ok(crate::shared::console::Layout::new(
        "step5", profile.id.clone(), snapshot.clone())));
    let router = cuteafd_api::openai::router_for_model(queue, limits, stats, std::time::Duration::from_secs(25),
        hub.clone(), api.serve(profile, &snapshot)?);
    let listener = loading.ready().await;
    cuteafd_bench::ready(&listener);
    crate::shared::memory_report::log("ready");
    let mut handle = Some(handle);
    tokio::select! {
        served = crate::shared::api::serve_http(listener, api.app(router, hub), "step5") => served?,
        _ = crate::shared::api::watch_scheduler(&mut handle) => unreachable!(),
    }
    crate::shared::api::finish_scheduler(&mut handle, "step5").await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    fn args() -> ServeArgs {
        let cli = crate::cli::Cli::try_parse_from(["cuteafd", "serve-step5", "--snapshot", "/m",
            "--native-lib", "/lib.so", "--peers", "127.0.0.1:1,127.0.0.1:2,127.0.0.1:3,127.0.0.1:4"]).unwrap();
        let crate::cli::Commands::ServeStep5(args) = cli.command else { panic!("Step-5 dispatch") };
        args
    }

    #[test]
    fn zero_spark_serving_parses_without_peers() {
        let cli = crate::cli::Cli::try_parse_from(["cuteafd", "serve-step5", "--snapshot", "/m",
            "--native-lib", "/lib.so"]).unwrap();
        let crate::cli::Commands::ServeStep5(args) = cli.command else { panic!("Step-5 dispatch") };
        assert!(args.peers.is_empty());
        args.validate().unwrap();
    }

    #[test]
    fn decode_graph_buckets_default_auto_and_parse_every_mode() {
        use crate::shared::decode_graph::DecodeGraphBuckets;
        assert_eq!(args().decode_graph_buckets, DecodeGraphBuckets::Auto);
        for (value, mode) in [("auto", DecodeGraphBuckets::Auto), ("on", DecodeGraphBuckets::On),
            ("off", DecodeGraphBuckets::Off)] {
            let cli = crate::cli::Cli::try_parse_from(["cuteafd", "serve-step5", "--snapshot", "/m",
                "--native-lib", "/lib.so", "--decode-graph-buckets", value]).unwrap();
            let crate::cli::Commands::ServeStep5(args) = cli.command else { panic!("Step-5 dispatch") };
            assert_eq!(args.decode_graph_buckets, mode);
        }
        // Startup resolves the mode through the shared switch; `on` reaches it.
        let serve = include_str!("serve.rs");
        assert!(serve.contains("execution.configure_graphs(args.decode_graphs, args.decode_graph_buckets, graph_layout)?;"));
    }


    #[test]
    fn future_allocation_excludes_only_the_exact_published_sample() -> Result<()> {
        use cuteafd_core::memory_layout::{Basis, Category, Item};
        use cuteafd_loader_placement::placement::Baseline;
        let gpu = GpuBudget { capacity_bytes: 1000, reserve_bytes: 50,
            baseline: Baseline::Measured { free_bytes: 800 } };
        let owner = |bytes| Item::new(Category::Runtime,
            cuteafd_loader_placement::placement::sampled_baseline::source("Step-5 context and selected modules; pre-weight sample"), "", bytes, Basis::Formula);
        let future = Item::new(Category::Workspace, "native", "", 600, Basis::Formula);
        let available = gpu.available();
        assert_eq!(future_allocation_bytes(&[owner(200), future.clone()], &gpu)?, 600);
        assert_eq!(gpu.available(), available);
        assert!(future_allocation_bytes(&[future.clone()], &gpu).is_err());
        assert!(future_allocation_bytes(&[owner(201), future.clone()], &gpu).is_err());
        assert!(future_allocation_bytes(&[owner(100), owner(100), future.clone()], &gpu).is_err());
        let invalid = GpuBudget { baseline: Baseline::Measured { free_bytes: 1001 }, ..gpu };
        assert!(future_allocation_bytes(&[future.clone()], &invalid).is_err());
        let planned = GpuBudget { baseline: Baseline::Planned { context_bytes: 200, loaded_bytes: 0 }, ..gpu };
        assert_eq!(future_allocation_bytes(&[future], &planned)?, 600);
        Ok(())
    }

    #[test]
    fn reconciliation_devices_preserve_tp2_physical_ids_in_rank_order() {
        let devices = reconciliation_devices(&[1, 3]);
        assert_eq!(devices, vec![serde_json::json!({"device": 1}), serde_json::json!({"device": 3})]);
        for (rank, physical) in [1, 3].into_iter().enumerate() {
            assert_eq!(devices[rank]["device"].as_i64(), Some(physical));
        }
        assert_eq!(reconciliation_devices(&[1]), vec![serde_json::json!({"device": 1})]);
        let source = include_str!("serve.rs").split("#[cfg(test)]").next().unwrap();
        assert!(source.contains("\"devices\": reconciliation_devices(ids)"));
        assert!(source.contains("\"spark_world\": args.peers.len()"));
    }

    #[test]
    fn reconciliation_is_registered_and_shared_scheduler_samples_after_join() {
        let serve = include_str!("serve.rs").split("#[cfg(test)]").next().unwrap();
        assert!(serve.contains("publish_reconciliation(args, &ids, &admission.solved)?"));
        assert!(serve.contains("\"memory_reconciliation_provenance\""));
        let scheduler = crate::shared::source_paths::read_shared_source("qwen/scheduler.rs");
        assert!(scheduler.contains("crate::shared::probe::first_request(&FIRST"));
        let execution = include_str!("execution.rs");
        let boundary = execution.split_once("    fn graph_completed(").unwrap().1
            .split_once("    pub(super) fn validate_caches(").unwrap().0;
        assert!(boundary.find("bank.tick()").unwrap() < boundary.find("stage.stream.drain()").unwrap());
        assert!(boundary.find("cycles.complete()").unwrap() < boundary.find("stage.stream.drain()").unwrap());
        assert!(boundary.find("stage.stream.drain()").unwrap() < boundary.find("cycles.poll()").unwrap());
        let enqueue = execution.split_once("    pub fn enqueue<'s").unwrap().1
            .split_once("/// Each unit owns").unwrap().0;
        assert!(enqueue.contains("self.graph_completed()?"));
        assert!(!enqueue.contains("stage.stream.drain()"));
        assert!(!serve.contains("graph_capture_stats"));
    }

    #[test]
    fn graph_prewarm_uses_disposable_state_and_the_joined_execution_path() {
        let backend = include_str!("backend.rs");
        let start = backend.find("pub(super) fn warm_decode_graphs(").unwrap();
        let end = start + backend[start..].find("/// Score retained packed").unwrap();
        let warm = &backend[start..end];
        assert!(warm.contains("RefPagePool::new(page_count, 64)"));
        assert!(warm.contains("reset_sequence(0)?"));
        assert!(warm.contains("self.execute_inner("));
        assert!(warm.contains("drop(step)"));
        assert!(warm.contains("pool.release(&placement.pages)"));
        assert!(warm.contains("observe_graph_startup()?"));
        assert!(!warm.contains("publish_wave"));
        let execution = include_str!("execution.rs");
        assert!(execution.contains("bank.warming(true)"));
        assert!(execution.contains("bank.warming(false)"));
        assert!(include_str!("graphs.rs").contains("Cycle::Other } else { cycle"));
    }

    #[test]
    fn serve_retains_selected_view_through_checkpoint_catalog_admission_and_push() {
        let source = include_str!("serve.rs").split("#[cfg(test)]").next().unwrap();
        assert!(source.contains("census.normalize(admission.solved.facts.phase_order)?"));
        assert!(source.contains("args.attention.selected_view = Some(view)"));
        assert!(source.contains("cuteafd_loader_plan::plan::files::open_coordinator_view_with_families(cuteafd_loader_step5::FAMILIES, &view"));
        assert!(source.contains("read_expert_catalog_view_with_families(&view, cuteafd_loader_step5::FAMILIES)"));
        assert!(source.contains("SparkAdmission::plan_view(&view"));
        assert!(source.contains("CoordinatorPush::prepare_alone_view(&view"));
        assert!(source.contains("CoordinatorPush::prepare_view(&view"));
        assert!(!source.contains("cuteafd_loader_plan::plan::files::open_coordinator_with_families(cuteafd_loader_step5::FAMILIES, &args.snapshot"));
        assert!(!source.contains("read_expert_catalog_with_families_snapshot(&args.snapshot"));
        assert!(!source.contains("CoordinatorPush::prepare_alone("));
        assert!(!source.contains("CoordinatorPush::prepare("));
    }

    #[test]
    fn all_native_modules_load_inside_measured_baseline_even_for_tp1() {
        let source = include_str!("serve.rs");
        let measured = source.split("let measured = RuntimeInventory::measure").nth(1).unwrap()
            .split("let mut selected_programs").next().unwrap();
        assert!(measured.contains("InventoryPhase::PreWeight"));
        let shared = crate::shared::source_paths::read_shared_source("inventory.rs");
        assert!(shared.contains("if phase == InventoryPhase::PreWeight { preload_native_modules(library)?; }"));
        assert!(shared.contains("library.tp2_native_initialize()"));
    }

    #[test]
    fn boot_concurrency_resolves_retention_and_names_native_refusals() -> Result<()> {
        for c in [1u8, 4, 16, 17, 32, 64, 65] {
            let mut args = args();
            args.max_sequences = c;
            if c > 64 {
                let error = args.validate().unwrap_err().to_string();
                assert!(error.contains("step5") && error.contains("decode program capacity 64"));
                continue;
            }
            args.validate()?;
            args.prefix.resolve_entries(usize::from(c));
            assert_eq!(args.prefix.prefix_cache_entries, 20.max((5 * usize::from(c)).div_ceil(4)));
            assert_eq!(cuteafd_core::concurrency::state_slots(u64::from(c)), u64::from(c));
            assert_eq!(cuteafd_core::concurrency::queue_depth(u64::from(c)), u64::from(c));
        }
        Ok(())
    }

    #[test]
    fn step5_cpu_decode_daemon_and_planner_capacity_contract() -> Result<()> {
        use cuteafd_loader_plan::plan::decode_rows::DecodeRowsRequest;
        use cuteafd_loader_step5::plan::families::step5::decode::{DecodeCapacity, DecodeShape};
        for gpus in [1, 2] {
            for (requested, sequences) in [(None, 16u8), (Some(1), 1), (Some(16), 16),
                (Some(32), 16), (Some(32), 32), (Some(64), 16), (Some(64), 64)] {
                for (unit, waves) in [(64, 1), (2048, 3)] {
                    let mut args = args();
                    args.max_sequences = sequences;
                    args.prefill_rows = unit;
                    args.prefill_waves = waves;
                    args.split_device = (gpus == 2).then_some(1);
                    args.decode_rows = cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting(requested);
                    let planned = DecodeShape::resolve_public(DecodeRowsRequest {
                        requested, concurrency: u64::from(sequences), decode_lanes: 1,
                        rtx_gpus: gpus, draft_length: None,
                    })?;
                    args.validate()?;
                    assert_eq!(args.decode_shape()?, planned);
                    assert_eq!(planned.rows(), requested.unwrap_or(64) as usize);
                    assert_eq!(planned.capacity(), DecodeCapacity::M64);
                    assert_eq!(planned.capacity().owner_rows(args.shape()?.span_rows as usize), 64);
                }
            }
            for rows in [0, 1, 15, 65, 96, 128, 129] {
                let mut args = args();
                args.split_device = (gpus == 2).then_some(1);
                args.decode_rows = cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting::explicit(rows);
                assert!(args.validate().is_err(), "{rows}");
            }
        }
        Ok(())
    }

    #[test]
    fn output_limits_use_shared_signed_reservation_options() -> Result<()> {
        let mut args = args();
        for maximum in [-1, 0, 32768, 131072] {
            args.prefix.reserve.max_output_tokens = maximum;
            let expected = cuteafd_api::openai::NativeLimits::new(262_144, maximum)?;
            assert_eq!(args.prefix.reserve.limits(262_144)?.output(), expected.output());
            args.prefix.reserve.config(262_144)?;
        }
        let cli = crate::cli::Cli::try_parse_from(["cuteafd", "serve-step5", "--snapshot", "/m",
            "--native-lib", "/lib.so", "--peers", "127.0.0.1:1,127.0.0.1:2",
            "--max-output-tokens", "-1", "--kv-decode-reserve-chunk", "640"])?;
        let crate::cli::Commands::ServeStep5(args) = cli.command else { panic!("Step-5 dispatch") };
        assert_eq!(args.prefix.reserve.max_output_tokens, -1);
        assert_eq!(args.prefix.reserve.kv_decode_reserve_chunk, 640);
        Ok(())
    }

    #[test]
    fn onboarding_uses_shared_target_layer_grammar() -> Result<()> {
        use cuteafd_loader_placement::{placement::Onboard, placement::OnboardSetting};
        for (text, setting, resolved) in [
            ("auto", OnboardSetting::Auto, Onboard::Auto),
            ("all", OnboardSetting::All, Onboard::Layers(88)),
            ("0", OnboardSetting::Layers(0), Onboard::Layers(0)),
            ("2", OnboardSetting::Layers(2), Onboard::Layers(2)),
        ] {
            let cli = crate::cli::Cli::try_parse_from(["cuteafd", "serve-step5", "--snapshot", "/m",
                "--native-lib", "/lib.so", "--peers", "127.0.0.1:1,127.0.0.1:2",
                "--rtx-expert-layers", text])?;
            let crate::cli::Commands::ServeStep5(args) = cli.command else { panic!("Step-5 dispatch") };
            assert_eq!(args.rtx_expert_layers, setting);
            assert_eq!(args.rtx_expert_layers.resolve(88), resolved);
        }
        Ok(())
    }

    #[test]
    fn spark_count_admission_matches_shared_width_coverage() {
        // Any Step format's shared width-class coverage; the checkpoint's own
        // format decides the exact world in admission.
        let worlds = ["exl3", "fp8", "nvfp4"].iter()
            .flat_map(|format| cuteafd_core::tp_units::spark_package_worlds("step5", format))
            .collect::<std::collections::BTreeSet<_>>();
        assert!(worlds.contains(&2) && worlds.contains(&6) && !worlds.contains(&1));
        for world in 1..=cuteafd_core::MAX_SPARK_WORLD {
            let mut args = args();
            args.peers = (0..world).map(|rank| format!("127.0.0.1:{}", rank + 1).parse().unwrap()).collect();
            let admitted = args.validate();
            assert_eq!(admitted.is_ok(), worlds.contains(&world), "TP{world}: {admitted:?}");
        }
    }

    fn live_mtp_args() -> ServeArgs {
        let mut args = args();
        args.split_device = Some(1);
        args.prefill_rows = 64;
        args.prefill_waves = 1;
        args.max_sequences = 3;
        args.mtp = 3;
        // Smallest supported request context; the checkpoint's 1M compiled extent stays unchanged.
        args.max_context = 262_144;
        args.pool_tokens = Some(args.max_context);
        args.prefix.prefix_cache_entries = 1;
        args.prefix.prefix_cache_min_tokens = 1;
        args
    }

    #[test]
    fn live_mtp_fixture_context_and_explicit_pool_agree() -> Result<()> {
        let args = live_mtp_args();
        args.validate()?;
        assert_eq!(args.max_context, 262_144);
        assert_eq!(args.pool_tokens, Some(args.max_context));
        let policy = cuteafd_loader_placement::placement::prepare_pool(cuteafd_loader_placement::placement::PoolFacts::new(args.max_context, args.pool_tokens, 64)).unwrap();
        policy.validate_explicit()?;
        assert_eq!(policy.compiled_context(), args.max_context);
        assert!(args.max_context >= 640 + u64::from(args.mtp));
        Ok(())
    }

    #[test]
    #[ignore = "CPU-only: requires real checkpoint headers and sealed native export metadata"]
    fn native_mtp_serve_startup_dry_run() -> Result<()> {
        use cuteafd_loader_placement::{placement, placement::Baseline};
        use cuteafd_loader_plan::{plan, plan::layout::LayoutOptions};
        let mut args = args();
        args.snapshot = std::env::var("CUTEAFD_STEP5_SNAPSHOT")?.into();
        args.kv_cache = std::env::var("CUTEAFD_STEP5_KV_CACHE")
            .unwrap_or_else(|_| "bf16".into()).parse()?;
        args.native_lib = std::env::var("CUTEAFD_NATIVE_LIB")?.into();
        args.manifest = std::env::var("CUTEAFD_PROGRAM_MANIFEST")?.into();
        args.split_device = Some(1);
        args.prefill_rows = 256;
        args.prefill_waves = 1;
        args.max_sequences = 16;
        args.prefix.host_cache_bytes = crate::shared::prefix::HostBudget::Auto;
        args.peers = (1..=6).map(|port| format!("127.0.0.1:{port}").parse()).collect::<std::result::Result<_, _>>()?;
        args.max_context = 1_048_576;
        args.pool_tokens = None;
        let checkpoint = cuteafd_loader_plan::plan::files::open_coordinator_with_families(cuteafd_loader_step5::FAMILIES, &args.snapshot, false, true)?;
        let mut catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(&args.snapshot, cuteafd_loader_step5::FAMILIES)?;
        cuteafd_loader_plan::plan::expert_catalog::select_catalog_draft_with_family(&mut catalog, &cuteafd_loader_step5::plan::families::step5::STEP5, DraftOwnership::None)?;
        ensure!(catalog.routed_experts().geometry()? == ExpertGeometry::STEP5, "routed geometry");
        let format = super::super::experts::StepExperts::from_catalog(&catalog)?;
        let metadata = cuteafd_loader_placement::plan::checkpoint::read_json(&format.package_manifest(&args.native_lib)?)?;
        let exports = format.exports(&metadata)?;
        let manifest = cuteafd_loader_placement::plan::checkpoint::read_json(&args.manifest)?;
        ensure!(manifest["programs"].as_array().context("native programs")?.iter()
            .all(|program| program.get("card_plans").is_none()),
            "CPU-only startup needs exports without runtime SM selection");
        // SAFETY: only export metadata is read; no CUDA init, device or allocation calls.
        let library = unsafe { NativeLibrary::load(&args.native_lib)? };
        let programs = library.programs()?.with_manifest(&args.manifest)?;
        let capacity = placement::inventory::PRO_TOTAL_BYTES;
        let arch = placement::inventory::ArchContext::coordinator(capacity, None);
        let selected = ProgramSet::from_names(&["step5", "step52"], programs.names());
        let mut inputs = RuntimeInputs { decode: args.decode_shape()?, vision: None, spark_owners: Vec::new(), spark_bytes: cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().layout().spark_capacities(8), graph_layout: None, decode_graphs: false, bf16_target_head: crate::shared::target_head::TargetHead::configured().blas_head(true),
            host: Default::default(), resident_weight_limit: None, spark_reply_formats: Default::default(),
                full_format: args.kv_formats()?.full, kv_format: args.kv_formats()?.sliding,
            inventory: Inventory { gpus: vec![GpuBudget { capacity_bytes: capacity,
                baseline: Baseline::Measured { free_bytes: capacity - arch.context_bytes },
                reserve_bytes: 0 }; 2], spark_ranks: 6, peer_access: true },
            rows: 256, waves: 1, unit: 0, sequences: 16, context: args.max_context, serving_context: cuteafd_loader_placement::placement::planner::Context::pinned(args.max_context), requested_pool: None, target_pool: None,
            marks: admission::prefix_marks(&args.prefix, 16), peer_diagnostics: false,
            pending_code: (0..2).map(|rank| placement::inventory::loaded_code_allowance(
                "step5", &format.package_name(), true, rank, &arch, Some(&selected)).bytes).collect(),
            onboard: cuteafd_loader_step5::plan::families::step5::admission::OnboardInputs::new(&catalog,
                Some(&args.manifest), 256, 2, 1, args.rtx_expert_layers.resolve(catalog.routed_experts().routed_layers()))?,
        };
        for depth in 1..=3 {
            args.mtp = depth;
            args.validate()?;
            let admitted = admission::admit_mtp(&programs, &checkpoint, &inputs, usize::from(depth))?;
            let endpoint = args.endpoint(format.ingress());
            let clients = admitted.ownership.routed_endpoints()?;
            let working = SparkWorkingSet {
                rtx_layers: admitted.ownership.onboarded_layers().to_vec(),
                spark_layers: (3..91).filter(|layer| !admitted.ownership.onboarded(*layer)).collect(),
                spark_ranks: 6, prefill_lanes: 1 };
            SparkAdmission::plan_view(checkpoint.view.as_ref().context("Step-5 Spark admission requires selected checkpoint view")?, ExpertGeometry::STEP5, Some(&catalog), &working,
                6, spark_model(&exports, endpoint, 1, clients, TcpTransportConfig::default().max_frame_bytes)?)?;
            super::super::execution::bootstrap_shape(inputs.unit_rows(), &format)?;
            let head_rank = usize::from(admitted.ownership.execution().spec().head_gpu);
            for rank in 0..2 {
                let mut native = Execution::serving_admission(&programs, &checkpoint,
                    &admitted.ownership, rank, inputs.unit_rows(), inputs.rows, inputs.logit_rows())?;
                if rank == head_rank {
                    let projection = cuteafd_loader_step5::plan::families::step5::native::native_scratch_bytes(
                        &cuteafd_loader_step5::plan::families::step5::coordinator::RankWeightLayout::for_execution(
                            &checkpoint, rank, &admitted.ownership)?, inputs.unit_rows())?;
                    native.workspace = cuteafd_loader_step5::plan::families::step5::native::with_arena_phase(native.workspace, projection,
                        cuteafd_loader_step5::plan::families::step5::native::mtp_forecast_workspace(inputs.unit_rows(), usize::from(depth), inputs.kv_format)?)?;
                }
                let native = native.check(u64::MAX, &[])?;
                let total = future_allocation_bytes(&admitted.placement.items[rank], &inputs.inventory.gpus[rank])?;
                ensure!(native <= total && total <= inputs.inventory.gpus[rank].available(),
                    "native allocation exceeds solved startup budget at rank {rank}");
            }
            let predictor = cuteafd_loader_step5::plan::families::step5::coordinator::RankWeightLayout::for_mtp(
                &checkpoint, usize::from(depth))?.resident_bytes;
            let total = admitted.placement.items[head_rank].iter().map(|item| item.bytes).sum::<u64>();
            ensure!(predictor <= total
                && admitted.cache.ranks[head_rank].mtp_lengths.len() == usize::from(depth),
                "predictor runtime exceeds admitted owners/cache");
            let contract = cuteafd_loader_step5::plan::families::step5::coordinator::CoordinatorContract::from_checkpoint(&checkpoint)?;
            for stage in 0..usize::from(depth) {
                super::super::mtp::InputPlan::prepare(&programs, &checkpoint, stage, inputs.unit_rows(), &contract)?;
                super::super::head::HeadPlan::for_mtp_stage(&programs, &checkpoint, stage,
                    cuteafd_loader_step5::plan::families::step5::native::head_rows(inputs.rows), &contract)?;
                super::super::ffn::DensePlan::for_mtp_stage(&programs, &checkpoint,
                    stage, inputs.rows, u64::MAX, &[], &contract)?;
            }
            let planned = cuteafd_loader_plan::plan::testing::plan_with_families(&args.snapshot, &plan::PlanOptions {
                placement: plan::ExpertPlacement::from_spark_ranks(6),
                draft_ownership: Some(DraftOwnership::NativeMtp),
                layout: Some(LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![capacity; 2], step5_kv: args.kv_formats()?,
                    native_mtp_layers: usize::from(depth), workspace_manifest: Some(args.manifest.clone()),
                    ..Default::default() }), ..Default::default()
            }, cuteafd_loader_step5::FAMILIES)?;
            ensure!(planned.wip_launchable(), "MTP depth {depth}: {:?}", planned.hints);
            ensure!(planned.solver_placement.as_ref() == Some(&admitted.placement),
                "planned/measured MTP startup differs at depth {depth}");
            eprintln!("Step-5 CPU serve startup: depth={depth} real_headers=true installed_exports=true admission=true CUDA_initialized=false");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires sealed native exports, full target weights and real Spark workers"]
    fn live_mtp_target_abort_restore_and_fresh_marks_are_exact() -> Result<()> {
        use crate::shared::qwen::scheduler::DraftState as _;
        use cuteafd_engine::prefix::{After, PrefixFamily, SnapshotKind};
        use super::super::prefix::Placement;
        let _ = tracing_subscriber::fmt().with_env_filter("info").try_init();
        let mut args = live_mtp_args();
        // The text-only oracle starts routed experts, not remote vision workers.
        args.vision.vision = cuteafd_loader_plan::plan::MediaMode::Off;
        // Golden-run starts every routed layer on the Spark ranks.
        args.rtx_expert_layers = cuteafd_loader_placement::placement::OnboardSetting::Layers(0);
        args.kv_cache = std::env::var("CUTEAFD_STEP5_KV_CACHE")
            .unwrap_or_else(|_| "bf16".into()).parse()?;
        args.snapshot = std::env::var("CUTEAFD_GOLDEN_SNAPSHOT")?.into();
        args.native_lib = std::env::var("CUTEAFD_NATIVE_LIB")?.into();
        args.manifest = std::env::var("CUTEAFD_PROGRAM_MANIFEST")?.into();
        args.peers = std::env::var("CUTEAFD_GOLDEN_PEERS")?.split(',')
            .map(str::parse).collect::<std::result::Result<Vec<_>, _>>()?;
        let windows: serde_json::Value = serde_json::from_slice(&std::fs::read(
            std::path::Path::new(&std::env::var("CUTEAFD_GOLDEN_FIXTURES")?).join("windows.json"))?)?;
        let window = windows["windows"].as_array().context("live exactness windows")?.iter()
            .find(|w| w["tokens"].as_array().is_some_and(|t| t.len() > 577)
                && w["roles"].as_array().is_some_and(|roles| roles.iter().any(|r| r == "gen")))
            .context("live exactness requires a published generated-row window")?;
        let tokens = window["tokens"].as_array().context("live exactness tokens")?
            .iter().map(|v| v.as_u64().context("live token id").and_then(|n| Ok(u32::try_from(n)?)))
            .collect::<Result<Vec<_>>>()?;
        let generated = window["roles"].as_array().context("live exactness roles")?.iter()
            .enumerate().find(|(at, role)| *at > 577 && *at + 1 < tokens.len() && *role == "gen")
            .map(|(at, _)| at - 1).context("live exactness generated continuation")?;
        with_backend(&args, |backend, _, _| {
            let (family, mut pool) = backend.prefix_cache(&args.prefix, 3)?;
            let prefill = |placement: &mut Placement, state: &mut super::super::mtp::DraftState,
                start: usize, end: usize, pool: &cuteafd_engine::prefix::RefPagePool| -> Result<()> {
                for at in (start..end).step_by(64) {
                    let last = (at + 64).min(end);
                    backend.prefill_device(placement, &tokens[at..last], 0, pool)?;
                    backend.prefill_draft(placement, at, &tokens[at..last], tokens.get(last).copied(), state)?;
                }
                Ok(())
            };
            for frontier in [63usize, 64, 65, 575, 576, generated] {
                let mut source = pool.admit_cold(&family, frontier, frontier + 4,
                    |pages| Placement { media: None, pages, sequence: 0, committed: 0 })?.placement;
                let mut source_draft = super::super::mtp::DraftState::default();
                backend.bind_request(&mut source, (), cuteafd_engine::media::RequestMedia::new(Vec::new(), 4096, frontier)?,
                    &tokens, 0)?;
                prefill(&mut source, &mut source_draft, 0, frontier, pool.pool())?;
                source_draft.close(tokens[frontier]);
                let expected = backend.diagnostic_state(&source)?;
                ensure!(pool.capture(&family, SnapshotKind::Prompt, &tokens[..frontier], &source, After::default())?,
                    "live exactness snapshot not retained");
                let mut cold = pool.admit_cold(&family, frontier, frontier + 4,
                    |pages| Placement { media: None, pages, sequence: 1, committed: 0 })?.placement;
                let mut cold_draft = super::super::mtp::DraftState::default();
                backend.bind_request(&mut cold, (), cuteafd_engine::media::RequestMedia::new(Vec::new(), 4096, frontier)?,
                    &tokens, 0)?;
                prefill(&mut cold, &mut cold_draft, 0, frontier, pool.pool())?;
                ensure!(expected == backend.diagnostic_state(&cold)?, "live fresh mark differs at {frontier}");
                let compatible = |saved: &super::super::prefix::Frontier, end|
                    backend.snapshot_compatible(saved, end, true);
                let restored = pool.admit_native_compatible(&family, &tokens[..frontier + 1],
                    &tokens[..frontier + 1], &[], frontier + 4, false, Some(&compatible),
                    |pages| Placement { media: None, pages, sequence: 2, committed: 0 })?;
                ensure!(restored.resume == frontier, "live exact prefix miss at {frontier}");
                let mut restored = restored.placement;
                let mut restored_draft = super::super::mtp::DraftState::default();
                backend.bind_request(&mut restored, (), cuteafd_engine::media::RequestMedia::new(Vec::new(), 4096, frontier)?,
                    &tokens, frontier)?;
                ensure!(expected == backend.diagnostic_state(&restored)?, "live restore mark differs at {frontier}");
                // Each independent continuation gets a private append lease,
                // exactly as the scheduler's page ownership requires.
                for placement in [&mut source, &mut cold, &mut restored] {
                    let old = std::mem::take(&mut placement.pages);
                    placement.pages = pool.fork_step(&family, &old, frontier, frontier + 4)?;
                    pool.release(&family, &old)?;
                }
                let drafts = backend.draft(&mut [scheduler::DraftSeq { placement: &source,
                    seq: &mut source_draft, depth: 3 }], &mut scheduler::DraftTiming::default(), &mut crate::shared::token_io::TokenSelector::new(backend.library(),
                    crate::shared::token_io::SelectPlacement::Device, backend.geometry().vocab_size, 1)?)?.remove(0);
                ensure!(drafts.len() == 3, "live MTP did not propose every admitted stage");
                ensure!(expected == backend.diagnostic_state(&source)?, "draft mutated committed mark at {frontier}");
                let rows = std::iter::once(tokens[frontier]).chain(drafts).collect::<Vec<_>>();
                backend.diagnostic_abort_once();
                ensure!(backend.verify_device(&mut [(&mut source, &rows)], true, pool.pool()).is_err(),
                    "live abort injection did not fire");
                ensure!(expected == backend.diagnostic_state(&source)?, "aborted target changed mark at {frontier}");
                let source_logits = backend.verify_device(&mut [(&mut source, &rows)], true, pool.pool())?
                    .context("live continuation logits")?.to_host(backend.library())?;
                backend.accept(&mut [scheduler::Verified { placement: &mut source, seq: &mut source_draft,
                    start: frontier, history: (), rows: &rows, first_row: 0,
                    kept: Some((1, tokens[frontier + 1])), finished: true, neural: true }], true)?;
                for (placement, draft) in [(&mut cold, &mut cold_draft), (&mut restored, &mut restored_draft)] {
                    let logits = backend.verify_device(&mut [(placement, &rows)], true, pool.pool())?
                        .context("live restored continuation logits")?.to_host(backend.library())?;
                    ensure!(source_logits.len() == logits.len() && source_logits.iter().zip(&logits)
                        .all(|(a,b)| a.is_finite() && a.to_bits() == b.to_bits()),
                        "live target continuation logits differ at {frontier}");
                    backend.accept(&mut [scheduler::Verified { placement, seq: draft, start: frontier,
                        history: (), rows: &rows, first_row: 0, kept: Some((1, tokens[frontier + 1])),
                        finished: true, neural: true }], true)?;
                }
                let continued = backend.diagnostic_state(&source)?;
                ensure!(continued == backend.diagnostic_state(&cold)?, "live replay/fresh continuation differs at {frontier}");
                ensure!(continued == backend.diagnostic_state(&restored)?, "live restored continuation differs at {frontier}");
                ensure!(pool.capture(&family, SnapshotKind::Turn, &tokens[..frontier + 1], &source,
                    After::default())?, "live drafting turn not retained");
                for placement in [&source, &cold, &restored] { pool.release(&family, &placement.pages)?; }
                let next = pool.admit_native_compatible(&family, &tokens[..frontier + 2],
                    &tokens[..frontier + 2], &[], frontier + 4, false, Some(&compatible),
                    |pages| Placement { media: None, pages, sequence: 0, committed: 0 })?;
                ensure!(next.resume == frontier + 1, "live drafting conversation missed its prior turn");
                let mut next = next.placement;
                backend.bind_request(&mut next, (), cuteafd_engine::media::RequestMedia::new(Vec::new(), 4096, frontier + 1)?,
                    &tokens, frontier + 1)?;
                ensure!(continued == backend.diagnostic_state(&next)?, "live drafting turn restore differs");
                let mut fresh = pool.admit_cold(&family, frontier + 1, frontier + 4,
                    |pages| Placement { media: None, pages, sequence: 1, committed: 0 })?.placement;
                let mut fresh_draft = super::super::mtp::DraftState::default();
                backend.bind_request(&mut fresh, (), cuteafd_engine::media::RequestMedia::new(Vec::new(), 4096, frontier + 1)?,
                    &tokens, 0)?;
                prefill(&mut fresh, &mut fresh_draft, 0, frontier, pool.pool())?;
                prefill(&mut fresh, &mut fresh_draft, frontier, frontier + 1, pool.pool())?;
                ensure!(continued == backend.diagnostic_state(&fresh)?, "live prior-turn hit differs from cold prefill");
                backend.require_live()?;
                println!("Step-5 live exactness frontier={frontier} target_kv_csa=real predictor_stages=3 abort_replay=true restore=true fresh_marks=true turn_hit=true continuation_logits_byte_exact=true byte_exact=true");
                for placement in [&next, &fresh] { pool.release(&family, &placement.pages)?; }
                pool.clear(&family)?;
            }
            family.drain().map_err(|e| anyhow::anyhow!("live exactness drain: {e}"))?;
            Ok(())
        })
    }

    fn packing_non_inferior(delta_kl: f64, delta_top1: f64) -> bool {
        delta_kl.is_finite() && delta_top1.is_finite()
            && delta_kl <= 0.005 + 1e-12 && delta_top1 >= -0.01 - 1e-12
    }

    #[test]
    fn packed_fidelity_non_inferiority_bounds_are_inclusive_and_finite() {
        assert!(packing_non_inferior(0.005, -0.01));
        assert!(packing_non_inferior(0.0, 0.0));
        assert!(!packing_non_inferior(0.0051, 0.0));
        assert!(!packing_non_inferior(0.0, -0.0101));
        assert!(!packing_non_inferior(f64::NAN, 0.0));
        assert!(!packing_non_inferior(0.0, f64::INFINITY));
    }

    #[test]
    #[ignore = "requires sealed native exports, target weights and real Spark workers"]
    fn live_packed_prefill_matches_singletons_with_private_mtp() -> Result<()> {
        use super::super::{mtp::DraftState, prefix::Placement};
        use cuteafd_engine::prefix::PrefixFamily;
        let mut args = live_mtp_args();
        args.split_device = std::env::var("CUTEAFD_STEP5_SPLIT_DEVICE").ok().map(|s| s.parse()).transpose()?;
        args.device = std::env::var("CUTEAFD_STEP5_DEVICE").unwrap_or_else(|_| "0".into()).parse()?;
        args.prefill_rows = 256;
        args.max_sequences = 4;
        args.prefill_packing = <crate::shared::prefill_packing::PackingMode as clap::ValueEnum>::from_str(
            &std::env::var("CUTEAFD_STEP5_PACKING").unwrap_or_else(|_| "exact".into()), false)
            .map_err(|e| anyhow::anyhow!(e))?;
        args.kv_cache = std::env::var("CUTEAFD_STEP5_KV_CACHE").unwrap_or_else(|_| "fp8".into()).parse()?;
        args.snapshot = std::env::var("CUTEAFD_GOLDEN_SNAPSHOT")?.into();
        args.native_lib = std::env::var("CUTEAFD_NATIVE_LIB")?.into();
        args.manifest = std::env::var("CUTEAFD_PROGRAM_MANIFEST")?.into();
        args.peers = std::env::var("CUTEAFD_GOLDEN_PEERS")?.split(',')
            .map(str::parse).collect::<std::result::Result<Vec<_>, _>>()?;
        let fixtures = std::path::PathBuf::from(std::env::var("CUTEAFD_GOLDEN_FIXTURES")?);
        let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(fixtures.join("meta.json"))?)?;
        super::super::golden::reference_identity(&meta, false)?;
        use sha2::{Digest, Sha256};
        let tokenizer = format!("{:x}", Sha256::digest(std::fs::read(args.snapshot.join("tokenizer.json"))?));
        ensure!(meta["snapshot_identity"]["tokenizer_sha256"] == tokenizer,
            "packed reference tokenizer differs from target");
        let window = meta["windows"].as_array().context("packed reference windows")?.iter()
            .find(|w| w["id"] == "original-page-leases" && w["path"] == "windows/original-page-leases")
            .context("packed reference window absent")?;
        let positions = window["positions"].as_array().context("packed reference positions")?.iter()
            .map(|p| p.as_u64().map(|p| p as usize).context("invalid packed reference position"))
            .collect::<Result<Vec<_>>>()?;
        ensure!(!positions.is_empty() && positions.windows(2).all(|p| p[0] < p[1]),
            "packed reference positions must increase");
        let folder = fixtures.join("windows/original-page-leases");
        let bytes = std::fs::read(folder.join("tokens.bin"))?;
        ensure!(bytes.len() % 4 == 0, "packed exactness token byte extent");
        let tokens = bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
        ensure!(tokens.len() >= 192, "packed exactness needs 192 real tokens");
        let reference_bytes = std::fs::read(folder.join("logits.bin"))?;
        let vocab = window["vocab"].as_u64().context("packed reference vocabulary")? as usize;
        ensure!(vocab > 0 && reference_bytes.len() == positions.len() * vocab * 4,
            "packed reference logit extent");
        let reference_logits = reference_bytes.chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
        crate::shared::golden_scores::check_reference_logits(&folder.join("logits.bin"), &reference_logits, vocab)?;
        with_backend(&args, |backend, _, _| {
            let (family, mut pool) = backend.prefix_cache(&args.prefix, 4)?;
            let mut placements = (0..4).map(|sequence| pool.admit_cold(&family, 192, 256,
                |pages| Placement { media: None, pages, sequence, committed: 0 }).map(|a| a.placement)).collect::<std::result::Result<Vec<_>, _>>()?;
            let mut drafts = (0..4).map(|_| DraftState::default()).collect::<Vec<_>>();
            ensure!(backend.geometry().vocab_size == vocab, "packed reference vocabulary mismatch");
            let prompts = [&tokens[..128], &tokens[..159]];
            for (i, (p, draft)) in placements.iter_mut().zip(&mut drafts).enumerate() {
                let prompt = prompts[i % 2];
                backend.bind_request(p, (), cuteafd_engine::media::RequestMedia::new(Vec::new(), 4096, prompt.len())?, prompt, 0)?;
                if i % 2 == 1 {
                    backend.prefill_device(p, &prompt[..65], 0, pool.pool())?;
                    backend.prefill_draft(p, 0, &prompt[..65], prompt.get(65).copied(), draft)?;
                }
            }
            let chunks = [&prompts[0][..96], &prompts[1][65..105]];
            let limits = backend.packed_limits().context("Step-5 packing limits missing")?;
            let layout = [(0, chunks[0].len()), (65, chunks[1].len())];
            let groups = crate::shared::prefill_packing::groups(2, |range|
                crate::shared::prefill_packing::plan(&layout[range], &limits).is_ok());
            let mut packed_logits = vec![Vec::new(); 2];
            let mut packed_scores = vec![Vec::new(); 2];
            let mut packs = 0;
            for range in groups {
                if range.len() == 1 {
                    let i = range.start;
                    let start = placements[i].committed;
                    let logits = backend.prefill_device(&mut placements[i], chunks[i], 1, pool.pool())?.context("singleton head")?;
                    packed_logits[i] = logits.row_host(backend.library(), 0)?;
                    backend.prefill_draft(&placements[i], start, chunks[i], None, &mut drafts[i])?;
                } else {
                    packs += 1;
                    let mut sequences = placements[..2].iter_mut().zip(&mut drafts[..2]).enumerate().map(|(i, (p, draft))|
                        scheduler::PrefillSeq { start: p.committed, placement: p, tokens: chunks[i], next: None, draft, neural: true })
                        .collect::<Vec<_>>();
                    let outcomes = backend.prefill_packed(&mut sequences, pool.pool(), &mut |i, logits| {
                        packed_logits[i] = logits.row_host(backend.library(), 0)?;
                        Ok(Ok(()))
                    })?;
                    for outcome in outcomes { outcome?; }
                    // Each stored position p predicts token p from the true prefix [0, p).
                    // MTP/head scratch may change, but the packed residual has its own owner.
                    for i in 0..2 {
                        let (start, rows) = layout[i];
                        let selected = positions.iter().enumerate().filter(|(_, p)|
                            **p > start && **p <= start + rows).collect::<Vec<_>>();
                        ensure!(!selected.is_empty(), "packed member {i} has no official scored rows");
                        let offset = chunks[..i].iter().map(|c| c.len()).sum::<usize>();
                        let packed_rows = selected.iter().map(|(_, p)| offset + **p - start - 1).collect::<Vec<_>>();
                        let actual = backend.diagnostic_packed_logits(&packed_rows)?;
                        packed_scores[i] = actual.into_iter().flatten().collect();
                    }
                }
            }
            let exact = args.prefill_packing == crate::shared::prefill_packing::PackingMode::Exact;
            ensure!(exact || packs == 1, "unrestricted fixture did not exercise packed execution");
            let mut byte_exact = true;
            let mut pooled = [0.0; 5]; // packed KL, singleton KL, packed hits, singleton hits, rows
            let mut non_inferior = true;
            for i in 0..2 {
                let j = i + 2;
                let start = placements[j].committed;
                let logits = backend.prefill_device(&mut placements[j], chunks[i], 1, pool.pool())?.context("alone head")?;
                let alone = logits.row_host(backend.library(), 0)?;
                if !exact {
                    let selected = positions.iter().enumerate().filter(|(_, p)|
                        **p > start && **p <= start + chunks[i].len()).collect::<Vec<_>>();
                    let rows = selected.iter().map(|(_, p)| **p - start - 1).collect::<Vec<_>>();
                    let control = backend.diagnostic_packed_logits(&rows)?.into_iter().flatten().collect::<Vec<_>>();
                    let expected = selected.iter().flat_map(|(row, _)|
                        reference_logits[row * vocab..(row + 1) * vocab].iter().copied()).collect::<Vec<_>>();
                    let score = |actual: &[f32]| -> Result<(f64, usize)> {
                        let (kl, _) = crate::shared::golden_scores::scored_kl(&expected, actual, vocab)?;
                        let argmax = |row: &[f32]| row.iter().enumerate()
                            .max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
                        let hits = expected.chunks_exact(vocab).zip(actual.chunks_exact(vocab))
                            .filter(|(a, b)| argmax(a) == argmax(b)).count();
                        Ok((kl, hits))
                    };
                    let (packed_kl, packed_hits) = score(&packed_scores[i])?;
                    let (control_kl, control_hits) = score(&control)?;
                    let n = rows.len() as f64;
                    let delta_kl = packed_kl - control_kl;
                    let delta_top1 = (packed_hits as f64 - control_hits as f64) / n;
                    non_inferior &= packing_non_inferior(delta_kl, delta_top1);
                    println!("Step-5 packed official member={i} rows={} packed_KL={packed_kl:.9e} singleton_KL={control_kl:.9e} packed_top1={:.6} singleton_top1={:.6} delta_KL={delta_kl:.9e} delta_top1={delta_top1:.6}",
                        rows.len(), packed_hits as f64 / n, control_hits as f64 / n);
                    pooled[0] += packed_kl * n;
                    pooled[1] += control_kl * n;
                    pooled[2] += packed_hits as f64;
                    pooled[3] += control_hits as f64;
                    pooled[4] += n;
                }
                backend.prefill_draft(&placements[j], start, chunks[i], None, &mut drafts[j])?;
                let packed = &packed_logits[i];
                let (kl, _) = crate::shared::golden_scores::scored_kl(&alone, packed, backend.geometry().vocab_size)?;
                let argmax = |row: &[f32]| row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
                let top1 = argmax(packed) == argmax(&alone);
                let logits_equal = packed.iter().map(|v| v.to_bits()).eq(alone.iter().map(|v| v.to_bits()));
                let state = backend.diagnostic_state(&placements[i])?;
                let reference = backend.diagnostic_state(&placements[j])?;
                ensure!(state.len() == reference.len() && state.iter().zip(&reference).all(|(a, b)| a.len() == b.len()),
                    "packed member {i} target/predictor state shape differs from singleton");
                let differing = state.iter().flatten().zip(reference.iter().flatten()).filter(|(a, b)| a != b).count();
                let bytes = state.iter().map(Vec::len).sum::<usize>();
                let frontier = placements[i].committed == placements[j].committed
                    && placements[i].committed == layout[i].0 + chunks[i].len();
                ensure!(frontier, "packed member {i} frontier differs from singleton");
                println!("Step-5 packed member={i} KL(alone||packed)={kl:.9e} top1_agreement={}/1 logits_byte_exact={logits_equal} state_differing_bytes={differing}/{bytes} frontier={frontier}", usize::from(top1));
                byte_exact &= logits_equal && differing == 0;
                if exact {
                    ensure!(logits_equal, "packed member {i} logits differ from singleton");
                    ensure!(differing == 0, "packed member {i} target/predictor state differs from singleton");
                }
            }
            if !exact {
                ensure!(pooled[4] > 0.0, "packed fidelity needs scored rows");
                let delta_kl = (pooled[0] - pooled[1]) / pooled[4];
                let delta_top1 = (pooled[2] - pooled[3]) / pooled[4];
                println!("Step-5 packed pooled rows={} packed_KL={:.9e} singleton_KL={:.9e} packed_top1={:.6} singleton_top1={:.6} delta_KL={delta_kl:.9e} delta_top1={delta_top1:.6}",
                    pooled[4], pooled[0] / pooled[4], pooled[1] / pooled[4], pooled[2] / pooled[4], pooled[3] / pooled[4]);
                ensure!(non_inferior && packing_non_inferior(delta_kl, delta_top1),
                    "packed member or pooled fidelity regresses its same-row singleton control");
            }
            println!("Step-5 packed check mode={:?} members=2 packs={packs} cap={} target_kv_csa=checked predictor_stages=3 logits=checked byte_exact={byte_exact}", args.prefill_packing, limits.rows);
            for p in &placements { pool.release(&family, &p.pages)?; }
            family.drain().map_err(|e| anyhow::anyhow!("packed exactness drain: {e}"))?;
            Ok(())
        })
    }

    #[test]
    fn packed_startup_catalogue_has_explicit_roles_and_rejects_new_programs() -> Result<()> {
        use crate::shared::prefill_packing::{validate_program_inventory, ProgramRows::*};
        for split in [false, true] {
            let default = Step5KvFormats::from(cuteafd_loader_step5::plan::families::step5::DEFAULT_KV);
            let owned = packed_program_inventory(split, default);
            let inventory = owned.iter().map(|(name, role)| (name.as_str(), *role)).collect::<Vec<_>>();
            // Exporter namespace equality is exercised independently by test_step5_reference.py.
            assert_eq!(inventory.len(), if split { 104 } else { 52 });
            let mut required = inventory.iter().map(|(name, _)| *name).collect::<Vec<_>>();
            let selected = ["step5_pack_int_kv_plane_i8", "step5_pack_int_kv_plane_i4",
                "step5_swa_attention_kv_i8", "step5_csa_attention_kv_i8_i4"];
            let unused = "step5_csa_attention_kv_i4";
            assert!(validate_program_inventory(required.iter().copied().chain(selected).chain([unused])
                .filter(|name| default.program_enabled(name)), &inventory).is_ok());
            let mixed = Step5KvFormats { full: cuteafd_core::GqaPlaneServingLayout::I8I4,
                sliding: cuteafd_core::GqaPlaneServingLayout::I8 };
            let mixed_owned = packed_program_inventory(split, mixed);
            let mixed_inventory = mixed_owned.iter().map(|(name, role)| (name.as_str(), *role)).collect::<Vec<_>>();
            let mut additions = selected.to_vec();
            if split {
                additions.extend(["step52_pack_int_kv_plane_i8", "step52_swa_attention_kv_i8"]);
            }
            assert!(validate_program_inventory(required.iter().copied().chain(additions.iter().copied()), &mixed_inventory).is_ok());
            // Missing published P3-C program refuses ONLY the format that needs it; default/other formats still pass!
            let without_i8_i4: Vec<&str> = required.iter().copied()
                .chain(additions.iter().copied().filter(|&n| n != "step5_csa_attention_kv_i8_i4"))
                .collect();
            assert!(validate_program_inventory(without_i8_i4.iter().copied(), &mixed_inventory).is_err());
            assert!(validate_program_inventory(without_i8_i4.iter().copied()
                .filter(|name| default.program_enabled(name)), &inventory).is_ok());
            let swa_only_i8 = Step5KvFormats { full: cuteafd_core::GqaPlaneServingLayout::Fp8,
                sliding: cuteafd_core::GqaPlaneServingLayout::I8 };
            let swa_only_owned = packed_program_inventory(split, swa_only_i8);
            let swa_only_inv = swa_only_owned.iter().map(|(n, r)| (n.as_str(), *r)).collect::<Vec<_>>();
            assert!(validate_program_inventory(without_i8_i4.iter().copied()
                .filter(|name| swa_only_i8.program_enabled(name)), &swa_only_inv).is_ok());
            additions.push(unused);
            assert!(validate_program_inventory(required.iter().copied().chain(additions), &mixed_inventory).is_err());
            required.push("step5_new_projection");
            assert!(validate_program_inventory(required, &inventory).is_err());
            assert!(validate_program_inventory(inventory.iter().skip(1).map(|(name, _)| *name), &inventory).is_err());
            for prefix in std::iter::once("step5").chain(split.then_some("step52")) {
                let role = |suffix| inventory.iter().find(|(name, _)| *name == format!("{prefix}_{suffix}"))
                    .map(|(_, role)| *role).unwrap();
                for suffix in ["router", "attn_q", "index_weight", "pack_fp8_kv_plane", "shared_gate_up",
                    "post_silu_split_w13824_c7", "post_silu_split_w13824_c10",
                    "post_silu_split_w1536_c7", "post_silu_split_w1536_c10"] {
                    assert_eq!(role(suffix), PackedRows);
                }
                for suffix in ["swa_attention", "csa_attention_fp8", "region_compress", "mtp_eh", "final_norm"] {
                    assert_eq!(role(suffix), SequenceLocal);
                }
            }
        }
        Ok(())
    }

    /// #417: a BMS CSA launch loads its reader and both seals (and the readers' `*_live` twins);
    /// each has an explicit sequence-local role, so the inventory check passes for exactly them.
    #[test]
    fn bms_csa_programs_have_sequence_local_roles() {
        use crate::shared::prefill_packing::{validate_program_inventory, ProgramRows::SequenceLocal};
        use cuteafd_core::GqaPlaneServingLayout::{Fp8, I4m, I8I4m};
        for (full, tag, planes) in [(I4m, "i4m", &["i4"][..]), (I8I4m, "i8_i4m", &["i8", "i4"][..])] {
            let formats = Step5KvFormats { full, sliding: Fp8 };
            let owned = packed_program_inventory(false, formats);
            let inventory = owned.iter().map(|(name, role)| (name.as_str(), *role)).collect::<Vec<_>>();
            let bms = [format!("step5_csa_attention_kv_{tag}"), format!("step5_bms_seal_kv_{tag}"),
                format!("step5_bms_seal_from_kv_{tag}")];
            for name in &bms {
                assert_eq!(inventory.iter().find(|(n, _)| n == name).map(|(_, role)| *role), Some(SequenceLocal), "{name}");
            }
            let base = PACKED_PROGRAM_ROLES.iter().map(|(suffix, _)| format!("step5_{suffix}"));
            let writers = planes.iter().map(|code| format!("step5_pack_int_kv_plane_{code}"));
            let twin = format!("step5_csa_attention_kv_{tag}_live");
            let loaded = base.chain(writers).chain(bms.iter().cloned()).chain([twin]).collect::<Vec<_>>();
            let loaded = loaded.iter().map(String::as_str).filter(|name| formats.program_enabled(name)).collect::<Vec<_>>();
            assert!(validate_program_inventory(packed_required(&loaded), &inventory).is_ok(), "{tag}");
        }
    }

    #[test]
    fn live_decode_twins_need_no_packed_role() {
        use crate::shared::prefill_packing::validate_program_inventory;
        for split in [false, true] {
            let default = Step5KvFormats::from(cuteafd_loader_step5::plan::families::step5::DEFAULT_KV);
            let owned = packed_program_inventory(split, default);
            let inventory = owned.iter().map(|(name, role)| (name.as_str(), *role)).collect::<Vec<_>>();
            // A live-rows slot exports a `*_live` twin beside every decode-section base,
            // including twins of other cache records that this format does not load.
            let twins = owned.iter().map(|(name, _)| format!("{name}_live"))
                .chain(["step5_csa_attention_kv_i4_live".to_owned(), "step5_swa_attention_kv_i8_live".to_owned()])
                .collect::<Vec<_>>();
            let loaded = inventory.iter().map(|(name, _)| *name).chain(twins.iter().map(String::as_str))
                .filter(|name| default.program_enabled(name)).collect::<Vec<_>>();
            assert!(loaded.len() > inventory.len());
            assert!(!loaded.contains(&"step5_csa_attention_kv_i4_live"));
            assert!(validate_program_inventory(loaded.iter().copied(), &inventory).is_err());
            assert!(validate_program_inventory(packed_required(&loaded), &inventory).is_ok());
            // An orphan twin (no base in the bank) is not exempt.
            let mut orphan = loaded.clone();
            orphan.push("step5_new_projection_live");
            assert!(validate_program_inventory(packed_required(&orphan), &inventory).is_err());
        }
    }

    #[test]
    fn packed_exact_coordinator_cap_keeps_large_partner_singleton() -> Result<()> {
        use crate::shared::prefill_packing::{groups, plan, Limits};
        let chunks = [(0, 32), (65, 80), (0, 16), (511, 48)];
        let expert_cap = 256usize;
        let limits = Limits { rows: expert_cap.min(64), chunk_rows: 256, max_context: 4096, taps: None };
        assert_eq!(groups(chunks.len(), |range| plan(&chunks[range], &limits).is_ok()),
            [0..1, 1..2, 2..4]);
        assert!(plan(&chunks[..2], &Limits { rows: expert_cap, ..limits }).is_ok());
        assert_eq!(chunks[1].1, 80, "the large member retains its singleton arithmetic");
        let unknown = Limits { rows: 0, ..limits };
        assert_eq!(groups(chunks.len(), |range| plan(&chunks[range], &unknown).is_ok()),
            [0..1, 1..2, 2..3, 3..4]);
        Ok(())
    }

    #[test]
    fn target_serving_defaults_and_invalid_owners() -> Result<()> {
        let mut args = args();
        args.validate()?;
        assert_eq!((args.max_context, args.max_sequences, args.mtp), (0, 16, 3));
        assert_eq!(args.kv_cache.to_string(), "fp8");
        assert_eq!(cuteafd_loader_plan::plan::layout::LayoutOptions::default().step5_kv, args.kv_formats()?);
        // The storage-only cache report sizes the same records serve allocates.
        assert_eq!(cuteafd_loader_placement::serving_capacity::CacheOptions::default().step5_kv, args.kv_formats()?);
        for format in ["bf16", "fp8"] {
            let cli = crate::cli::Cli::try_parse_from(["cuteafd", "serve-step5", "--snapshot", "/m",
                "--native-lib", "/lib.so", "--peers", "127.0.0.1:1,127.0.0.1:2,127.0.0.1:3,127.0.0.1:4",
                "--gqa-kv-cache", format])?;
            let crate::cli::Commands::ServeStep5(explicit) = cli.command else { panic!("Step-5 dispatch") };
            explicit.validate()?;
            assert_eq!(explicit.kv_cache.to_string(), format);
        }
        let cli = crate::cli::Cli::try_parse_from(["cuteafd", "serve-step5", "--snapshot", "/m",
            "--native-lib", "/lib.so", "--peers", "127.0.0.1:1,127.0.0.1:2,127.0.0.1:3,127.0.0.1:4",
            "--mtp", "0"])?;
        let crate::cli::Commands::ServeStep5(off) = cli.command else { panic!("Step-5 dispatch") };
        off.validate()?;
        assert_eq!(off.mtp, 0);
        args.split_device = Some(args.device);
        assert!(args.validate().is_err());
        args.split_device = Some(1);
        args.validate()?;
        args.max_context = 262_143;
        assert!(args.validate().is_err());
        args.max_context = 262_144;
        args.peers[1] = args.peers[0];
        assert!(args.validate().is_err());
        Ok(())
    }

    #[test]
    fn topology_shapes_and_explicit_units_match_admission() -> Result<()> {
        // The fixed three units of the reserve (TJ 2026-10-28).
        for (sparks, unit, waves, span) in [(4, 2752, 3, 8256), (6, 2752, 3, 8256)] {
            let mut args = args();
            args.peers = (1..=sparks).map(|port| format!("127.0.0.1:{port}").parse())
                .collect::<std::result::Result<_, _>>()?;
            args.validate()?;
            let (shape, model) = crate::commands::bench::assert_resolved_family_seam("step5",
                &["max-context-tokens", "pool-tokens", "rtx-expert-layers"], || {
                    args.prefix.resolve_entries(args.max_sequences as usize);
                    let shape = args.shape()?;
                    assert_eq!(args.decode_shape()?.rows(), 64);
                    args.prefill_rows = unit as u32;
                    let exports = [1, 16, 80, 256, 1024, 4096];
                    let model = spark_model(&exports, args.endpoint(SparkIngress::Native), waves, 2, TcpTransportConfig::default().max_frame_bytes)?;
                    Ok((shape, model))
                })?;
            assert_eq!((shape.unit_rows, shape.waves, shape.span_rows), (unit, waves, span));
            // One prefill owner at the selected unit's covering export; the k units only buffer I/O.
            assert_eq!(model.executions.prefill, cuteafd_core::PrefillExecution { capacity: unit as u32,
                compiled_capacity: 4096, unit_rows: unit as u32, buffered_units: waves as u8 });
            assert_eq!(model.executions.decode, [cuteafd_core::DecodeExecution { capacity: 64, compiled_capacity: 80 }]);
            assert_eq!(model.endpoints[0].capacity, unit as u32);
            for (unit, waves) in [(4096, 2), (2752, 3), (2048, 4)] {
                args.prefill_rows = unit;
                args.prefill_waves = waves;
                let shape = args.shape()?;
                assert_eq!((shape.unit_rows, shape.waves), (u64::from(unit), u64::from(waves)));
                args.validate()?;
            }
            args.prefill_rows = 512;
            for waves in 1..=4 {
                args.prefill_waves = waves;
                args.validate()?;
                let shape = args.shape()?;
                assert_eq!((shape.unit_rows, shape.waves, shape.span_rows),
                    (512, u64::from(waves), 512 * u64::from(waves)));
            }
            args.prefill_rows = 4097;
            assert!(args.validate().is_err());
            args.prefill_rows = 2753;
            assert!(args.validate().is_err());
        }
        Ok(())
    }


    fn planned(family: &str, backend: cuteafd_loader_plan::plan::spark_executions::SparkBackend, decode: Option<u32>,
        unit: u64, waves: u64) -> cuteafd_core::SparkExecutions {
        let options = cuteafd_loader_plan::plan::layout::LayoutOptions { prefill_unit_rows: Some(unit),
            prefill_waves: waves, ..Default::default() };
        cuteafd_loader_plan::plan::layout::planned_spark_executions(family, backend, decode, &options).unwrap()
    }

    #[test]
    fn planner_serve_and_golden_admit_identical_spark_owners() -> Result<()> {
        use cuteafd_loader_plan::plan::spark_executions::SparkBackend;
        for (waves, unit) in [(1u64, 4096u32), (2, 4096), (3, 2752), (4, 2048), (3, 640)] {
            let endpoint = SparkEndpoint { ring_depth: None, capacity: unit, ingress: SparkIngress::Bf16, partial_reply_bytes: None };
            // Serve and golden share `spark_model`; the planner charges the same owners.
            assert_eq!(spark_model(&SparkBackend::Fp8.exports(), endpoint, waves, 1, 64 << 20)?.executions,
                planned("step5", SparkBackend::Fp8, None, u64::from(unit), waves));
        }
        Ok(())
    }

    #[test]
    fn installed_capacity_is_not_live_rows_or_assumed_fp8_format() -> Result<()> {
        let mut metadata = serde_json::json!({"layouts":{"tp4":{"hidden":4096,"experts":352,
            "top_k":8,"intermediate":1536,"capacities":[{"capacity":1},{"capacity":1024}]}}});
        assert_eq!(package_exports(&metadata)?, [1, 1024]);
        // A fixed unit inside the package's largest export is admitted there;
        // one beyond it is refused, never stretched.
        let endpoint = |capacity| SparkEndpoint { ring_depth: None, capacity, ingress: SparkIngress::Bf16, partial_reply_bytes: None };
        let admitted = spark_model(&package_exports(&metadata)?, endpoint(256), 1, 1, 64 << 20)?;
        assert_eq!(admitted.executions.prefill.compiled_capacity, 1024);
        let error = spark_model(&package_exports(&metadata)?, endpoint(2048), 1, 1, 64 << 20).unwrap_err();
        assert!(matches!(error.downcast_ref::<cuteafd_core::ExecutionAdmissionError>(),
            Some(cuteafd_core::ExecutionAdmissionError::Uncovered { owner: "prefill", rows: 2048, .. })), "{error:#}");
        metadata["layouts"]["tp6"] = metadata["layouts"]["tp4"].clone();
        metadata["layouts"]["tp6"]["capacities"][1]["capacity"] = 4096.into();
        assert!(package_exports(&metadata).is_err());
        assert!(package_exports(&serde_json::json!({"layouts":{}})).is_err());
        Ok(())
    }
}

#[cfg(test)]
mod push_admission_tests {
    use super::*;

    #[test]
    fn whole_zero_one_admission_matches_required_push_arena() -> Result<()> {
        use cuteafd_loader_placement::placement::Onboard;
        use cuteafd_loader_step5::plan::families::step5::admission::OnboardInputs;
        use crate::shared::{experts::rtx::push::CoordinatorExperts,
            memory::push_coordinator::CoordinatorExpertPlan};
        let root = tempfile::tempdir()?;
        let snapshot = root.path().join("snapshot");
        cuteafd_loader_placement::plan::testing::write_step5_exl3_snapshot(&snapshot);
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(&snapshot, cuteafd_loader_step5::FAMILIES)?;
        let manifest = root.path().join("PROGRAMS.json");
        let package = root.path().join("exl3/exl3-step5-k46/rtx-tp1");
        let rows = 2752;
        let geometry = ExpertGeometry::STEP5;
        for capacity in cuteafd_core::Exl3RowPolicy::for_geometry(geometry).capacities(rows)? {
            let directory = package.join(format!("m{capacity}"));
            std::fs::create_dir_all(&directory)?;
            std::fs::write(directory.join("v41_exl3.json"), serde_json::to_vec(&serde_json::json!({
                "capacity": capacity, "decode_capacity": capacity <= 80, "hidden": geometry.hidden,
                "intermediate": geometry.intermediate, "experts": geometry.experts, "top_k": geometry.topk,
                "tile": [64, 128, 64, 128], "output_dtype": "fp32", "activation": "silu_post_clamp",
                "trellis_lut": {"bytes": 32}, "buffers": {
                    "scratch": {"allocation": "scratch", "dtype": "f32", "bytes": capacity * 256,
                        "zero_on_create": false}
                }
            }))?)?;
        }
        assert!(OnboardInputs::new(&catalog, Some(&manifest), rows, 1, 1, Onboard::Layers(0))?.is_none());
        assert!(CoordinatorExpertPlan::whole(vec![], 0).is_err());
        let admitted = OnboardInputs::new(&catalog, Some(&manifest), rows, 1, 1, Onboard::Layers(1))?
            .context("one whole layer")?;
        let resident = usize::try_from(admitted.costs[0].whole.resident)?;
        let peak = resident + usize::try_from(admitted.workspace)?;
        let push = OnboardBudget::Whole(peak).push_plan(&catalog, &package, &[3], rows, 1)?;
        let CoordinatorExperts::Whole { owners } = push else { anyhow::bail!("whole push expected") };
        assert_eq!(owners[0].budget, resident);
        let residency = catalog.exl3().context("EXL3")?
            .residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(3), 1, 0)?;
        let plan = CoordinatorExpertPlan::whole(vec![residency], owners[0].budget)?;
        assert_eq!(plan.layout.bytes(), resident);
        // The old BF16 charge missed exactly the observed 22,544,384 bytes.
        let missing = rows * geometry.hidden as usize * 2;
        assert_eq!(missing, 22_544_384);
        let underbudget = OnboardBudget::Whole(peak - missing).push_plan(&catalog, &package, &[3], rows, 1)?;
        let CoordinatorExperts::Whole { owners } = underbudget else { anyhow::bail!("whole push expected") };
        let residency = catalog.exl3().context("EXL3")?
            .residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(3), 1, 0)?;
        assert!(CoordinatorExpertPlan::whole(vec![residency], owners[0].budget).is_err());
        Ok(())
    }

    #[test]
    fn push_resident_budget_never_spends_execution_workspace() -> Result<()> {
        assert_eq!(resident_budget(768, 256)?, 512);
        assert_eq!(resident_budget(256, 256)?, 0);
        assert!(resident_budget(255, 256).is_err());
        assert_eq!(resident_budget(usize::MAX, 256)?, usize::MAX - 256);
        Ok(())
    }

    #[test]
    fn required_push_never_turns_planning_or_delivery_failure_into_mount() {
        use crate::shared::experts::rtx::push::{PushPolicy, PushStartupError};
        let policy = PushPolicy::Required;
        assert!(matches!(policy.plan::<()>(|| anyhow::bail!("unsupported expert payload")),
            Err(PushStartupError::Planning(_))));
        assert!(matches!(policy.committed::<()>(Ok(None)), Err(PushStartupError::Uncommitted(None))));
        assert!(matches!(policy.committed::<()>(Err(anyhow::anyhow!("peer failed"))),
            Err(PushStartupError::Delivery(_))));
        assert_eq!(PushPolicy::Mount.plan(|| -> Result<()> { panic!("mounted startup must not plan push") }).unwrap(), None);
    }
}

#[cfg(test)]
mod session_ownership_tests {
    use super::*;

    #[test]
    fn onboarded_layers_open_no_session() {
        let mut working = SparkWorkingSet { rtx_layers: (3..91).collect(), spark_layers: vec![],
            spark_ranks: 6, prefill_lanes: 1 };
        assert!(!opens_expert_sessions(&working));
        working.rtx_layers.pop();
        working.spark_layers.push(90);
        assert!(opens_expert_sessions(&working));
    }
}

#[cfg(test)]
#[test]
fn step5_mtp_report_uses_the_predictor_head_and_cache() -> Result<()> {
    use crate::shared::draft::report::{Kind, Placement, Rank, tests::{owner, plan}};
    use cuteafd_loader_placement::{plan::testing::step5_fixture, plan::testing::write_snapshot};
    use cuteafd_loader_step5::serving_capacity::step5::Step5CacheLayout;
    let root = tempfile::tempdir()?;
    let (json, tensors) = step5_fixture("fp8");
    write_snapshot(root.path(), &json, &tensors, None);
    let cfg = Config::parse(&Checkpoint::open(root.path())?)?;
    let cache = Step5CacheLayout::new(&cfg, 2, 8192, 3, 256, 256, cuteafd_core::GqaPlaneKvLayout::Fp8)?;
    let state = &cache.ranks[0];
    let first = state.sliding.iter().find(|ring| ring.mtp).unwrap();
    let layout = mtp_layout(&[4, 2], 0, &cache, &plan(vec![owner(0, 1024)]), 2)?;
    assert_eq!((layout.kind, layout.placement, layout.lead), (Kind::Mtp, Some(Placement::Whole), Some(Rank::CudaRank(4))));
    assert_eq!(layout.ranks, [Rank::CudaRank(4)]);
    assert_eq!(layout.arena_bytes, [1024 + 2 * (state.bytes - first.key.offset)]);
    Ok(())
}
