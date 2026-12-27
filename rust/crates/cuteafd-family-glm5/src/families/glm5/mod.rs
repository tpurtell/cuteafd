//! GLM 5.x (glm_moe_dsa) on the generic engine: weights, the coordinator
//! programs' layer chain, and the golden comparison command.
use crate::shared::speculation::dflash;
mod graph_sites;
pub use crate::shared::bms_mla::{bms, bms_slots, bms_state};
pub mod engine;
pub mod prefix;
mod packed_check;
pub mod serve;
pub mod ml4_media;
pub mod landing;
pub mod push;
pub mod weights;
pub mod core_runtime;
pub use crate::shared::draft::glm_drafter as drafter;

use anyhow::{ensure, Context, Result};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_glm5::{families::glm5::core::check_view_record_writer, families::glm5::GlmDsaConfig};
use crate::shared::spark_intake::SparkLink;

use std::ffi::c_void;
use std::path::PathBuf;
use std::time::Instant;

/// DFlash needs this startup constant while the target table is still only recorded.
pub use crate::shared::token_io::draft_mask_row;

/// One enum for the engine flag and `cuteafd plan`, so the planner charges what admission charges.
pub use cuteafd_loader_placement::plan::exlr8::PrefillActivations as Exlr8PrefillActivations;

/// A windowed drafter ring's value: no `i4`, and no K:V pair.
fn parse_draft_kv(value: &str) -> Result<cuteafd_core::KvPrecision, cuteafd_core::KvFormatError> {
    value.parse::<cuteafd_core::WindowedPlaneKvLayout>()?;
    value.parse()
}

/// Checks this launch's records, and returns the target's. Serve and golden call it before they
/// load any weights.
fn check_records(args: &EngineArgs, cfg: &GlmDsaConfig) -> Result<cuteafd_core::MlaKvLayout> {
    check_records_with(args, cfg, cuteafd_core::K2_MLA_KV_SERVING)
}

/// [`check_records`] with the switch given.
fn check_records_with(args: &EngineArgs, cfg: &GlmDsaConfig, k2_kernels: bool) -> Result<cuteafd_core::MlaKvLayout> {
    if cfg.variant.ml4().is_some() {
        cuteafd_core::MlaKvLayout::ml4_draft_with(Some(args.draft_kv_cache), k2_kernels)?;
    } else { args.dflash_kv()?; }
    Ok(args.mla_kv_cache.glm_with(cfg.family_id(), k2_kernels)?)
}

/// EXLR8's planned native stages write and read FP8 records only.
fn check_native_record(record: cuteafd_core::MlaKvLayout, native: bool) -> Result<()> {
    ensure!(!native || record == cuteafd_core::MlaKvLayout::Fp8,
        "EXLR8 GLM 5.3 stores fp8 latent records, not {record}");
    Ok(())
}

/// The BMS programs of `cfg`'s latent pages (none for another record): SparkInfer's open-page
/// writer and seal per page geometry of its latent owners.
pub fn bms_programs(cfg: &GlmDsaConfig) -> Vec<bms::PageProgram> {
    bms::page_programs(cfg.program_family(), cfg.kv_cache, (0..cfg.layers).filter(|&l| cfg.owns_kv(l)).map(|l| cfg.rope(l)))
}

/// This launch's program selection, from its only read of the manifest. The loaded programs,
/// admission, context and native bindings all use it, so they can't use different records' programs.
/// A BMS record is refused first, naming its absent programs, while the manifest lacks them.
fn select_launch(args: &EngineArgs, cfg: &GlmDsaConfig, path: &std::path::Path)
    -> Result<cuteafd_core::coordinator_programs::launch::SelectedManifest> {
    use cuteafd_core::coordinator_programs::launch::{launch_manifest, LaunchPrograms, RawManifest};
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    if cfg.kv_cache.is_bms() {
        bms::require_launchable(cfg.family_id(), cfg.kv_cache, &serde_json::from_slice(&bytes)?, &bms_programs(cfg),
            Some(bms_setup(args)))?;
        if args.resolved_decode_rows() > engine::DECODE_ROWS {
            return Err(cuteafd_core::BmsEngineNotWired {
                family: cfg.family_id(),
                key: "MLA_KV_CACHE",
                choice: cfg.kv_cache.label(),
                gap: "its BMS engine decodes at most 64 rows a step (no 128-row BMS writer): set DECODE_ROWS to 64 or auto",
            }.into());
        }
    }
    Ok(launch_manifest(&RawManifest::from_manifest_bytes(&bytes)?, LaunchPrograms {
        family: cfg.family_id(), record: cfg.kv_cache, precision: args.attention.attention_precision })?)
}

/// The launch facts the BMS engine's stage-1 gate reads ([`bms::Setup`]).
fn bms_setup(args: &EngineArgs) -> bms::Setup {
    bms::Setup { gpus: 1 + usize::from(args.split_device.is_some()), decode_graphs: args.decode_graphs,
        graph_buckets_on: args.decode_graph_buckets == crate::shared::decode_graph::DecodeGraphBuckets::On,
        prefill_waves: usize::from(args.prefill_waves), drafter: args.draft.is_some() || args.dspark }
}

/// A BMS launch (#419 stage 1) decodes graphless and prefills one unit at a time: an unset
/// `--prefill-waves` resolves to 1 and decode graphs are switched off (no graph memory is
/// admitted for them). An explicit wider wave count or `--decode-graph-buckets on` stays as
/// given, and the launch gate refuses it naming the setting.
fn resolve_bms(args: &mut EngineArgs) {
    if args.mla_kv_cache.is_bms() {
        if args.prefill_waves == 0 { args.prefill_waves = 1; }
        if args.decode_graphs {
            tracing::info!(record = %args.mla_kv_cache, "BMS latent pages decode without CUDA graphs");
            args.decode_graphs = false;
        }
    }
    cuteafd_bench::context::set_resolved("decode-graphs", if args.decode_graphs { "true" } else { "false" });
}

impl EngineArgs {
    /// GLM 5.3's DFlash2 ring planes.
    fn dflash_kv(&self) -> Result<cuteafd_core::GqaPlaneKvLayout> {
        Ok(cuteafd_core::GqaPlaneKvLayout::parse_float_draft(self.draft_kv_cache.label())?)
    }

    /// Resolved decode/verify row cap (`auto` defaults to 64).
    pub fn resolved_decode_rows(&self) -> usize {
        self.decode_rows.as_option().map_or(engine::DECODE_ROWS, |n| n as usize)
    }

    /// Compiled decode program capacity covering [`Self::resolved_decode_rows`] (`64` or `128`).
    pub fn program_decode_rows(&self) -> usize {
        cuteafd_loader_glm5::placement::families::glm5::decode_program_rows(self.resolved_decode_rows() as u64) as usize
    }
}

/// What every GLM command needs to stand up the engine.
#[derive(Debug, Clone, clap::Args)]
pub struct EngineArgs {
    #[command(flatten)]
    pub attention: crate::cli::CoreViewArgs,
    /// Enable GLM/ML4 decode graphs; false reserves no graph memory.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub decode_graphs: bool,
    /// Decode/verify row capacity (`auto` = 64; explicit values up to 128).
    #[arg(long, default_value = "auto")]
    pub decode_rows: cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting,
    /// Zero-waste `*d_live_rows` decode/verify graph buckets (`auto` default, `on`, `off`):
    /// bucket ladder up to the active decode capacity (`[1, 4, 8, 16, 32, 48, 64]` at 64,
    /// `[..., 96, 128]` at 128) for GLM 5.3 and Mistral Large 4.
    /// Both variants are qualified (#315): `on` captures buckets (failing closed when `*_live`
    /// programs/ABI or aligned thresholds are missing) and `auto` does the same while keeping
    /// exact-row graphs when anything is missing.
    #[arg(long, value_enum, default_value_t = crate::shared::decode_graph::DecodeGraphBuckets::Auto)]
    pub decode_graph_buckets: crate::shared::decode_graph::DecodeGraphBuckets,
    /// Count executed expert routes; --expert-usage=false disables telemetry.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set,
        num_args = 0..=1, default_missing_value = "true", require_equals = true)]
    pub expert_usage: bool,
    #[arg(skip)]
    pub expert_usage_reader: cuteafd_core::expert_usage::Reader,
    /// `DRAFT_KV_CACHE`: drafter-ring storage (independent of weight precision and the target's
    /// records): GLM 5.3's GQA DFlash2 rings take `bf16` or `fp8`, ML4's MLA `mtp_dspark` rings
    /// what [`cuteafd_core::MlaKvLayout::ml4_draft`] serves. [`check_records`] checks it.
    #[arg(long, default_value = "fp8", value_parser = parse_draft_kv)]
    pub draft_kv_cache: cuteafd_core::KvPrecision,
    /// `MLA_KV_CACHE`: the target's latent KV records, the BMS pages included. [`check_records`]
    /// checks it; [`select_launch`] refuses a BMS value whose programs are not exported.
    #[arg(long, default_value = "fp8", value_parser = cuteafd_core::MlaKvLayout::parse_with_bms)]
    pub mla_kv_cache: cuteafd_core::MlaKvLayout,
    /// Checkpoint snapshot (the EXL3 publication carries the dense weights).
    #[arg(long)]
    pub snapshot: PathBuf,
    /// Published native EXLR8 expert manifest (for example, up1).
    #[arg(long, env = "EXLR8_MANIFEST")]
    pub exlr8_manifest: Option<String>,
    /// Native EXLR8 trellis prefill activations; decode/verify always keep A16.
    #[arg(long, value_parser = crate::cli::exlr8_prefill_activations_parser(),
        default_value_t = Exlr8PrefillActivations::A16)]
    pub exlr8_prefill_activations: Exlr8PrefillActivations,
    #[arg(long, env = "CUTEAFD_NATIVE_LIB")]
    pub native_lib: PathBuf,
    #[arg(long, default_value = "/opt/cuteafd/share/PROGRAMS.json")]
    pub manifest: PathBuf,
    #[arg(long, default_value_t = 0)]
    pub device: i32,
    /// Split every layer's attention heads (q_b, kv_b, o_proj; 32 of 64 each)
    /// and the dense / shared-expert MLPs over --device and this second GPU,
    /// with the small latent projection, latent cache and DSA indexer
    /// replicated; the partial sums meet over peer memory. Router, routed
    /// experts and LM head stay on --device; DFlash2 splits across both GPUs
    /// by default (`--tp2-dflash`).
    #[arg(long)]
    pub split_device: Option<i32>,
    /// Run only the first N layers (dense layers need no experts).
    #[arg(long)]
    pub layers: Option<usize>,
    /// Served context: auto fits the admitted pool; a positive count pins it.
    #[arg(long = "max-context-tokens", default_value = "auto", value_parser = crate::shared::context::parse_tokens::<usize>)]
    pub max_context: usize,
    /// Tokens the shared latent/index cache pool holds across sequences; 0
    /// sizes it from what every GPU has left after weights and the planner's
    /// workspace, graph and drafter costs (up to the common 2M-token target).
    #[arg(long, default_value_t = 262_144)]
    pub pool_tokens: usize,
    /// Per-unit rows; 0 selects the shared topology policy.
    #[arg(long, default_value_t = 0)]
    pub prefill_rows: usize,
    /// Shared prefill span; 0 resolves to waves times per-unit rows.
    #[arg(long, default_value_t = 0)]
    pub prefill_span_rows: usize,
    /// Prefill units in flight (0 = shared topology policy, 1 = serial).
    #[arg(long, default_value_t = 0,
        value_parser = clap::value_parser!(u8).range(0..=4))]
    pub prefill_waves: u8,
    /// Pack queued short prompts; exact preserves loaded expert arithmetic routes.
    #[arg(long, value_enum)]
    pub prefill_packing: Option<crate::shared::prefill_packing::PackingMode>,
    /// Pool-first by default; `all` pins every routed-expert layer of the
    /// target model and `N` pins exactly N. Local requests require an
    /// exported RTX backend.
    #[arg(long, env = "RTX_EXPERT_LAYERS", default_value = "auto")]
    pub rtx_expert_layers: cuteafd_loader_placement::placement::OnboardSetting,
    /// Spark expert ranks in TP order (HOST:PORT,...), for MoE layers.
    #[arg(long)]
    pub peers: Option<String>,
    /// DFlash2 drafter snapshot (incoai/GLM-5.3-DFlash2); taps the target
    /// layers and drafts on the coordinator GPU.
    #[arg(long)]
    pub draft: Option<PathBuf>,
    /// Mistral Large 4: draft with the checkpoint's bundled mtp_dspark (params.json
    /// mtp; mtp_dspark.* tensors) on the shared MLA block-draft path.
    #[arg(long, conflicts_with = "draft")]
    pub dspark: bool,
    /// Maximum members of one draft batch, independent of context slots.
    #[arg(long, default_value_t = cuteafd_loader_plan::draft_representation::DEFAULT_DRAFT_SEQUENCES)]
    pub draft_sequences: usize,
    /// Context slots (default max(20, draft_sequences)); target head is shared.
    #[arg(long)]
    pub draft_context_slots: Option<usize>,
    /// Explicit calibration-free E4M3 quantization of own drafter GEMMs.
    /// Unset/true: E4M3 single copy (measured faster); false keeps checkpoint BF16.
    #[arg(long, action = clap::ArgAction::Set)]
    pub draft_fp8: Option<bool>,
    /// Split GQA drafter heads, KV and MLP over the target's peer GPUs (default with two GPUs and DFlash2).
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub tp2_dflash: bool,
    /// Scale rule of the FP8 copies made from BF16 weights at load: amax /
    /// 448, the smallest power of two >= it (pow2), or per block whichever of
    /// the two leaves the smaller error (best).
    #[arg(long, value_enum, default_value_t = crate::shared::fp8_linear::Fp8Scales::Amax)]
    pub fp8_scales: crate::shared::fp8_linear::Fp8Scales,
    #[command(flatten)]
    pub l2: crate::shared::l2_prefetch::L2PrefetchArgs,
    /// Keep every prefill row's logits (glm-golden --nll; 2.5 GiB at 4096 rows).
    #[arg(long, hide = true)]
    /// Prefix-cache mark slots: each holds a window-ring drafter's (mtp_dspark) draft windows
    /// and, on BMS pages (`i4m`, `i4m:i8`), one request slot's open-page staging (#419); serve
    /// sets it from the prefix mark rule (0: snapshots carry no mark).
    #[arg(long, hide = true, default_value_t = 0)]
    pub prefix_mark_slots: usize,
    /// Benchmarks only: MoE layers skip the Spark exchange (routed experts
    /// contribute zero) but keep the route/wire download, the host sync, the
    /// shared expert, the plane uploads and the reduce, timing the
    /// coordinator alone. Outputs are not the model's.
    #[arg(long, hide = true)]
    pub skip_routed_experts: bool,
    #[command(flatten)]
    pub token_io: crate::shared::token_io::TokenIoArgs,
    /// Attention over the two GPUs: auto (the recorded default: context where this build
    /// carries its programs), context (KV pages split by parity, a q/candidate/partial
    /// exchange per layer), or heads (replicated latent, head-split attention).
    #[arg(long, env = "CUTEAFD_ATTENTION_PLACEMENT", default_value = "auto")]
    pub attention_placement: String,
    /// Numerical decode/verify reduction plan rows; automatic uses the active drafter width.
    #[arg(long, env = "CUTEAFD_ATTENTION_PLAN_ROWS")]
    pub attention_plan_rows: Option<usize>,
}

fn resolve_prefill(args: &mut EngineArgs) -> Result<()> {
    use cuteafd_loader_placement::{serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillLimits, serving_capacity::prefill_waves::PrefillOverrides, serving_capacity::prefill_waves::MAX_WAVES};
    resolve_bms(args);
    let ranks = args.peers.as_deref().map_or(0, |peers| peers.split(',').count());
    let layers = cuteafd_loader_placement::placement::attention::parse(&args.attention_placement)
        .map_err(anyhow::Error::msg)? == Some(cuteafd_loader_placement::placement::AttentionPlacement::Layers);
    let family = cuteafd_loader_plan::plan::Family::prefill_limits(&cuteafd_loader_glm5::plan::families::glm::GLM5);
    let shape = prefill_shape(ranks, PrefillLimits {
        max_waves: if ranks == 0 { 1 } else if layers { cuteafd_loader_placement::placement::LAYER_PIPELINE_MAX_LANES } else { MAX_WAVES },
        ..family
    }, PrefillOverrides {
        unit_rows: (args.prefill_rows > 0).then_some(args.prefill_rows as u64),
        waves: (args.prefill_waves > 0).then_some(u64::from(args.prefill_waves)),
        span_rows: (args.prefill_span_rows > 0).then_some(args.prefill_span_rows as u64),
        reserve_rows: None,
    })?;
    args.prefill_rows = usize::try_from(shape.unit_rows)?;
    args.prefill_waves = u8::try_from(shape.waves)?;
    args.prefill_span_rows = usize::try_from(shape.span_rows)?;
    cuteafd_bench::context::ResolvedSettings::prefill(shape).publish();
    Ok(())
}

fn native_activation(args: &EngineArgs, first_moe: usize, layers: usize, serving: bool) -> Result<()> {
    use cuteafd_loader_placement::placement::AttentionPlacement;
    ensure!(!args.skip_routed_experts, "EXLR8 requires real Spark experts");
    let peers = args.peers.as_deref().context("EXLR8 requires Spark peers")?;
    ensure!(!peers.is_empty() && peers.split(',').all(|peer| !peer.trim().is_empty()),
        "EXLR8 requires nonempty Spark peers");
    let partial = args.layers.is_some_and(|count| count > first_moe && count < layers);
    if !serving && partial {
        ensure!(args.split_device.is_none_or(|device| device != args.device),
            "EXLR8 partial execution requires distinct coordinators");
        return Ok(());
    }
    ensure!(matches!(args.exlr8_manifest.as_deref(), Some("up1" | "bit325")),
        "EXLR8 full execution currently admits up1 or bit325 only");
    ensure!(args.split_device.is_none_or(|device| device != args.device)
        && (1..=8).contains(&peers.split(',').count()) && args.layers.is_none_or(|count| count == layers),
        "EXLR8 full execution requires one or two distinct coordinators, 1..=8 Spark ranks and all backbone layers");
    let attention = cuteafd_loader_placement::placement::attention::parse(&args.attention_placement)
        .map_err(anyhow::Error::msg)?;
    ensure!(attention.is_none_or(|placement| placement == AttentionPlacement::Heads
        || (args.split_device.is_some() && matches!(placement, AttentionPlacement::Context | AttentionPlacement::Layers))),
        "EXLR8 full execution requires heads or two-GPU context/layers attention placement");
    Ok(())
}

/// Layouts one coordinator GPU admits for native dense execution before any allocation: decode
/// scratch plus the prefill scratch every slot shares and, with A8 prefill, its MX8 records.
/// `cuteafd plan --layout` charges the same bytes (`plan::layout::glm5::native_layout`).
fn native_dense_layouts(cfg: &GlmDsaConfig, records: &[cuteafd_loader_placement::plan::exlr8::dense::DenseRecord],
    plan: &cuteafd_loader_placement::plan::exlr8::dense::DensePlan, args: &EngineArgs)
    -> Result<[cuteafd_loader_glm5::families::glm5::native::ScratchLayout; 2]> {
    cuteafd_loader_glm5::families::glm5::native::scratch_layouts(cfg, records, plan, engine::DECODE_ROWS,
        args.prefill_rows, args.exlr8_prefill_activations == Exlr8PrefillActivations::A8)
}

use cuteafd_loader_plan::plan::spark_executions::SparkBackend;

/// The decode link plus one prefill link carrying every wave in flight, over
/// typed owners from the shared admission (one prefill scratch at the ladder
/// maximum, waves only buffer per-unit I/O).
fn spark_model(family: &str, backend: SparkBackend, waves: usize, unit_rows: u32, bf16: bool)
    -> Result<cuteafd_transport::worker_selection::ModelAdmission> {
    spark_model_rows(family, backend, waves, engine::DECODE_ROWS as u32, unit_rows, bf16)
}

fn spark_model_rows(family: &str, backend: SparkBackend, waves: usize, decode_rows: u32, unit_rows: u32, bf16: bool)
    -> Result<cuteafd_transport::worker_selection::ModelAdmission> {
    ensure!(waves > 0, "GLM Spark admission requires at least one prefill wave");
    let native = backend == SparkBackend::Exlr8;
    let handoff = backend.decode_handoff_rows(decode_rows);
    let ingress = if native { cuteafd_core::SparkIngress::Fp8K32 }
        else if bf16 { cuteafd_core::SparkIngress::Bf16 } else { cuteafd_core::SparkIngress::Fp8K32 };
    let executions = cuteafd_loader_plan::plan::spark_executions::admit_family(family, &backend.exports(), Some(handoff),
        u64::from(unit_rows), waves as u64)?;
    let rings = crate::shared::placement::spark_rings(if native {
        cuteafd_transport::expert::native_frame_budget(cuteafd_core::ExpertGeometry::GLM5, executions.capacity())?
    } else { 64 << 20 })?;
    let model = cuteafd_transport::worker_selection::ModelAdmission::new(
        vec![cuteafd_core::SparkEndpoint { ring_depth: None, capacity: handoff, ingress, partial_reply_bytes: None },
            cuteafd_core::SparkEndpoint { ring_depth: None, capacity: unit_rows, ingress, partial_reply_bytes: None }], rings, executions)?;
    validate_spark_endpoint_count(family, model.endpoints.len(), waves)?;
    Ok(model)
}

fn validate_spark_endpoint_count(family: &str, endpoints: usize, waves: usize) -> Result<()> {
    ensure!(endpoints == cuteafd_loader_plan::plan::layout::spark_endpoints(family, waves as u64),
        "GLM Spark endpoint count differs from the planner");
    Ok(())
}

#[cfg(test)]
mod draft_cli_tests {
    use super::*;

    #[test]
    fn featureless_drafts_have_no_selector_rank() {
        let mut ranks = [0; 16];
        record_selector_rank(&mut ranks, &[]);
        assert_eq!(ranks, [0; 16]);
        record_selector_rank(&mut ranks, &[[0., 0., 0., 3.]]);
        assert_eq!(ranks[3], 1);
        record_selector_rank(&mut ranks, &[[0., 0., 0., 16.]]);
        assert_eq!(ranks.iter().sum::<usize>(), 1);
    }

    use clap::Parser;

    #[test]
    fn width_diagnostics_fail_closed_and_detect_live_route_changes() {
        let tap = || engine::WidthTap { layer: 3, x: vec![0; 4], routes: vec![0; 16], delta: vec![0; 4] };
        assert!(validate_width_taps(&[], &[3], 2, 1, 1).is_err());
        assert!(validate_width_taps(&[tap()], &[4], 2, 1, 1).is_err());
        assert!(validate_width_taps(&[tap()], &[3], 1, 1, 1).is_err());
        assert!(validate_width_taps(&[tap()], &[3], 2, 1, 1).is_ok());
        let base = engine::WidthTap { layer: 3, x: vec![0; 2], routes: vec![0; 8], delta: vec![0; 2] };
        assert!(tap_split(&[tap()], std::slice::from_ref(&base), 1, 1, 1).is_empty());
        for (offset, label) in [(4, "ids differ"), (12, "weights differ")] {
            let mut changed = tap();
            changed.routes[offset] = 1;
            assert!(tap_split(&[changed], std::slice::from_ref(&base), 1, 1, 1).contains(label));
        }
        let source = include_str!("engine.rs");
        let tap = source.split("fn tap_width(").nth(1).unwrap().split("fn finish_width_tap(").next().unwrap();
        assert!(tap.find("if self.width_taps.borrow().is_none()").unwrap() < tap.find("self.download(").unwrap());
        assert!(tap.contains("self.download(&w.route_ids,") && tap.contains("self.download(&w.route_weights,"));
        assert!(!tap.contains("router_host"));
    }

    #[test]
    fn decode_graph_buckets_defaults_to_auto_and_rejects_on_without_graphs() {
        use crate::shared::decode_graph::DecodeGraphBuckets;
        let parse = |extra: &[&str]| {
            let mut argv = vec!["test", "--snapshot", "/tmp/snap", "--native-lib", "/tmp/lib.so"];
            argv.extend_from_slice(extra);
            Parse::try_parse_from(argv).unwrap().engine
        };
        assert_eq!(parse(&[]).decode_graph_buckets, DecodeGraphBuckets::Auto);
        for (flag, expected) in [
            ("auto", DecodeGraphBuckets::Auto),
            ("on", DecodeGraphBuckets::On),
            ("off", DecodeGraphBuckets::Off),
        ] {
            assert_eq!(parse(&["--decode-graph-buckets", flag]).decode_graph_buckets, expected);
        }
        let on_without_graphs = parse(&["--decode-graphs", "false", "--decode-graph-buckets", "on"]);
        let err = ResolvedEngineArgs::new(&on_without_graphs).err()
            .expect("--decode-graph-buckets on without --decode-graphs must fail");
        assert!(err.to_string().contains("--decode-graph-buckets on requires --decode-graphs true"), "{err:#}");
    }

    #[test]
    fn decode_graph_buckets_on_names_actual_reason_when_graphs_disabled_despite_flag() {
        use crate::shared::decode_graph::DecodeGraphBuckets;
        // All prerequisites met -> passes through.
        check_decode_graph_buckets_graph_prereqs("glm5", DecodeGraphBuckets::On, true, false, 78, 78, true).unwrap();
        // `Auto` / `Off` never fail closed here, and `decode_graphs = false` defers to the flag error.
        for (mode, decode_graphs) in [
            (DecodeGraphBuckets::Auto, true),
            (DecodeGraphBuckets::Off, true),
            (DecodeGraphBuckets::On, false),
        ] {
            check_decode_graph_buckets_graph_prereqs("glm5", mode, decode_graphs, true, 4, 78, false).unwrap();
        }
        // Selection dump active.
        let err = check_decode_graph_buckets_graph_prereqs("glm5", DecodeGraphBuckets::On, true, true, 78, 78, true)
            .unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("selection dump active")
                && msg.contains(crate::shared::selection_dump::ENV_DIR)
                && !msg.contains("requires --decode-graphs true"),
            "{msg}"
        );
        // Partial layer load.
        let err = check_decode_graph_buckets_graph_prereqs("mistral_large4", DecodeGraphBuckets::On, true, false, 4, 88, true)
            .unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("mistral_large4:")
                && msg.contains("partial layer load (4/88 layers loaded)")
                && !msg.contains("requires --decode-graphs true"),
            "{msg}"
        );
        // Zero graph reserves admitted.
        let err = check_decode_graph_buckets_graph_prereqs("glm5", DecodeGraphBuckets::On, true, false, 78, 78, false)
            .unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("no decode graph reserve admitted")
                && !msg.contains("requires --decode-graphs true"),
            "{msg}"
        );
        // Combined reasons all appear.
        let err = check_decode_graph_buckets_graph_prereqs("glm5", DecodeGraphBuckets::On, true, true, 2, 78, false)
            .unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("selection dump active")
                && msg.contains("partial layer load (2/78 layers loaded)")
                && msg.contains("no decode graph reserve admitted"),
            "{msg}"
        );
    }

    /// Engine attach charges the resolved bucket mode's reserve and fails closed
    /// when runtime resolves exact-row graphs after admission budgeted only the
    /// smaller bucketed reserve, naming both byte counts and `DECODE_GRAPH_BUCKETS=off`
    /// unless an explicit `GPU_GRAPH_RESERVE` override already satisfies that rank.
    #[test]
    fn attach_reserve_refuses_exact_row_fallback_under_bucketed_admission() {
        use crate::shared::decode_graph::DecodeGraphBuckets;
        use cuteafd_loader_placement::placement::AttentionPlacement;
        use cuteafd_loader_glm5::{serving_capacity::glm_graphs::glm_resolve, serving_capacity::glm_graphs::GlmBucketEligibility};
        use cuteafd_loader_glm5::serving_capacity::glm_graphs::GlmPrewarmFamily;

        for (family, ranks) in [
            (GlmPrewarmFamily::Glm5, 1usize),
            (GlmPrewarmFamily::Glm5, 2),
            (GlmPrewarmFamily::MistralLarge4, 1),
            (GlmPrewarmFamily::MistralLarge4, 2),
        ] {
            let attn = if ranks == 2 { AttentionPlacement::Context } else { AttentionPlacement::Heads };
            let elig = GlmBucketEligibility {
                decode_graphs: true,
                decode_rows: cuteafd_loader_glm5::placement::families::glm5::DECODE_ROWS as u32,
                attention: attn,
                exlr8_native: false,
                static_w8a8_mlp: false,
            };
            for rank in 0..ranks {
                let reserve = |buckets| glm_resolve(None, None, None, family, ranks, rank, true, buckets).unwrap();
                // Matching planned and active modes succeed with the resolved mode's reserve.
                for (requested, active) in [
                    (DecodeGraphBuckets::Auto, true),
                    (DecodeGraphBuckets::On, true),
                    (DecodeGraphBuckets::Off, false),
                ] {
                    assert_eq!(
                        attach_reserve_with_overrides(None, None, None, family, ranks, rank, elig, requested, active).unwrap(),
                        reserve(active),
                        "{family:?} {ranks}x/{rank} {requested:?} active={active}"
                    );
                }

                // Auto fell back to exact-row graphs while admission budgeted only the bucketed reserve: fail closed.
                let err = attach_reserve_with_overrides(
                    None, None, None, family, ranks, rank, elig, DecodeGraphBuckets::Auto, false,
                ).unwrap_err().to_string();
                for needle in [
                    reserve(false).bytes.to_string(),
                    reserve(true).bytes.to_string(),
                    "DECODE_GRAPH_BUCKETS=off".to_string(),
                ] {
                    assert!(err.contains(&needle), "{family:?} {ranks}x/{rank}: {needle} missing in {err}");
                }

                // Explicit scalar GPU_GRAPH_RESERVE override covers both planned and exact-row fallback.
                let scalar = attach_reserve_with_overrides(
                    Some("512MiB"), None, None, family, ranks, rank, elig, DecodeGraphBuckets::Auto, false,
                ).unwrap();
                assert_eq!(scalar.bytes, 512 << 20);
                assert_eq!(scalar.source, "user total");

                // Partial per-GPU override covers only gpu0; gpu1 still fails closed on fallback.
                let partial = attach_reserve_with_overrides(
                    Some("gpu0=512MiB"), None, None, family, ranks, rank, elig, DecodeGraphBuckets::Auto, false,
                );
                if rank == 0 {
                    assert_eq!(partial.unwrap().bytes, 512 << 20);
                } else {
                    let msg = partial.unwrap_err().to_string();
                    assert!(msg.contains(&reserve(false).bytes.to_string()) && msg.contains("DECODE_GRAPH_BUCKETS=off"), "{msg}");
                }

                // A smaller resolved set than admitted (`Off` planned exact-row, `active = true`) charges as resolved.
                assert_eq!(
                    attach_reserve_with_overrides(
                        None, None, None, family, ranks, rank, elig, DecodeGraphBuckets::Off, true,
                    ).unwrap(),
                    reserve(true),
                );

                // Ineligible layouts (`Layers`, EXLR8 native, W8A8): `Auto` already admitted exact-row, so active=false succeeds; `On` fails closed.
                let mut ineligible_cases = vec![
                    GlmBucketEligibility { exlr8_native: true, ..elig },
                    GlmBucketEligibility { static_w8a8_mlp: true, ..elig },
                ];
                if ranks == 2 {
                    ineligible_cases.push(GlmBucketEligibility { attention: AttentionPlacement::Layers, ..elig });
                }
                for inelig in ineligible_cases {
                    assert_eq!(
                        attach_reserve_with_overrides(
                            None, None, None, family, ranks, rank, inelig, DecodeGraphBuckets::Auto, false,
                        ).unwrap(),
                        reserve(false),
                    );
                    assert!(attach_reserve_with_overrides(
                        None, None, None, family, ranks, rank, inelig, DecodeGraphBuckets::On, false,
                    ).is_err());
                }

                // Graphs off charges zero for Off/Auto and fails closed for On.
                let disabled = GlmBucketEligibility { decode_graphs: false, ..elig };
                for requested in [DecodeGraphBuckets::Off, DecodeGraphBuckets::Auto] {
                    let pol = attach_reserve_with_overrides(
                        None, None, None, family, ranks, rank, disabled, requested, false,
                    ).unwrap();
                    assert_eq!(pol.bytes, 0);
                    assert_eq!(pol.source, "DECODE_GRAPHS=off");
                }
                assert!(attach_reserve_with_overrides(
                    None, None, None, family, ranks, rank, disabled, DecodeGraphBuckets::On, false,
                ).is_err());
            }
        }
    }

    /// Offline planner (`plan::layout::glm5::layout`) and runtime admission
    /// (`ProductionInput::prepare()?.admit(...)`) charge identical per-rank graph
    /// reserves, identical KV pools, and identical bucket flags across `Off`, `Auto`,
    /// and `On` for GLM 5.3 and Mistral Large 4 (1x and 2x).
    #[test]
    fn planner_and_runtime_admit_identical_graph_reserves_across_bucket_modes() {
        use crate::shared::decode_graph::DecodeGraphBuckets;
        use cuteafd_core::memory_policy::MemoryPolicy;
        use cuteafd_loader_glm5::{placement::families::glm5 as glm, placement::families::glm5::admission::production_budgets, placement::families::glm5::admission::production_links, placement::families::glm5::admission::production_request, placement::families::glm5::admission::DraftFacts, placement::families::glm5::admission::ProductionInput, placement::families::glm5::admission::TargetFacts};
        use cuteafd_loader_placement::{placement::AttentionPlacement, placement::planner, placement::planner::serving, placement::planner::EmbeddingHome, placement::planner::Operation, placement::planner::PrefillShape, placement::PoolFacts, placement::PoolMemory};
        use cuteafd_loader_glm5::plan::testing::glm5_native_programs;
        use cuteafd_loader_placement::{plan::testing::fp8, plan::testing::glm5_config, plan::testing::glm5_tensors, plan::testing::write_snapshot};
        use cuteafd_loader_plan::{plan, plan::layout::LayoutOptions, plan::testing::SimulatedHost, plan::ExpertPlacement, plan::PlanInput, plan::PlanOptions};
        use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode;

        let glm_dir = tempfile::tempdir().unwrap();
        write_snapshot(glm_dir.path(), &glm5_config(), &glm5_tensors(|n, r, k| fp8(n, r, k, None)), None);
        let glm_manifest_path = glm_dir.path().join("programs.json");
        let glm_manifest = glm5_native_programs();
        std::fs::write(&glm_manifest_path, glm_manifest.to_string()).unwrap();
        let glm_plan_input = cuteafd_loader_plan::plan::PlanInput::open_with_families(glm_dir.path(), cuteafd_loader_glm5::FAMILIES).unwrap();

        let ml4_dir = tempfile::tempdir().unwrap();
        plan::testing::write_mistral_large4_snapshot(ml4_dir.path(), None, true);
        let ml4_manifest_path = ml4_dir.path().join("PROGRAMS.json");
        let ml4_manifest = {
            let ckpt = plan::Checkpoint::open(ml4_dir.path()).unwrap();
            let cfg = GlmDsaConfig::from_hf(&ckpt.config).unwrap();
            let core = cuteafd_loader_glm5::families::glm5::core::CoreInventory::from_checkpoint(&cfg, &ckpt).unwrap();
            let mut progs = cuteafd_loader_glm5::plan::testing::glm_k6_programs(&cfg, &core).unwrap();
            let entries = progs["programs"].as_array_mut().unwrap();
            let mut context: Vec<String> = glm::context_program_list(&cfg)
                .split(", ").map(|name| name.replace("_s*_", "_s2_")).collect();
            let split = cfg.split_program_family().unwrap();
            for cap in ["m64", "m4096"] {
                context.push(format!("{split}_values_{cap}"));
                for tag in ["", "_nope"] {
                    context.push(format!("{split}_query_scale{tag}_{cap}"));
                    context.push(format!("{split}_absorb{tag}_{cap}"));
                    context.push(format!("{split}_absorb{tag}_context_{cap}"));
                }
                context.push(format!("{split}_query_scale_context_{cap}"));
            }
            for name in context {
                if !entries.iter().any(|e| e["name"] == name) {
                    entries.push(serde_json::json!({"name": name, "scratch_bytes_at_capacity": {"scratch": 256}}));
                }
            }
            std::fs::write(&ml4_manifest_path, progs.to_string()).unwrap();
            progs
        };
        let ml4_plan_input = cuteafd_loader_plan::plan::PlanInput::open_with_families(ml4_dir.path(), cuteafd_loader_glm5::FAMILIES).unwrap();
        let host = SimulatedHost::raptor().host_ram;

        MemoryPolicy::default().scoped(|| {
            for (label, plan_input, manifest_path, manifest, gpus, spark_ranks, attention, expected_off_mib, expected_on_mib) in [
                ("glm53-min", &glm_plan_input, &glm_manifest_path, &glm_manifest, 1usize, 4usize, AttentionPlacement::Heads, vec![278u64], vec![180u64]),
                ("glm53-max", &glm_plan_input, &glm_manifest_path, &glm_manifest, 2, 6, AttentionPlacement::Context, vec![454, 458], vec![250, 246]),
                ("ml4-min", &ml4_plan_input, &ml4_manifest_path, &ml4_manifest, 1, 5, AttentionPlacement::Heads, vec![300], vec![178]),
                ("ml4-max", &ml4_plan_input, &ml4_manifest_path, &ml4_manifest, 2, 6, AttentionPlacement::Context, vec![396, 394], vec![320, 316]),
            ] {
                let checkpoint = plan_input.checkpoint();
                let cfg = GlmDsaConfig::from_hf(&checkpoint.config).unwrap();
                let core_inv = cuteafd_loader_glm5::families::glm5::core::CoreInventory::from_checkpoint(&cfg, checkpoint).unwrap();
                for (mode, expected_mib, expected_bucketed) in [
                    (DecodeGraphBuckets::Off, &expected_off_mib, false),
                    (DecodeGraphBuckets::Auto, &expected_on_mib, true),
                    (DecodeGraphBuckets::On, &expected_on_mib, true),
                ] {
                    // 1. Offline planner path (`cuteafd plan`).
                    let opts = LayoutOptions {
                        rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; gpus],
                        physical_sms: Some(188),
                        context_tokens: 65536,
                        pool_tokens: None,
                        prefill_rows: 2752,
                        prefill_waves: 3,
                        onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0)),
                        glm5_drafter_disabled: true,
                        host_memory: Some(host),
                        host_cache_bytes: Some(0),
                        workspace_manifest: Some(manifest_path.clone()),
                        decode_graphs: true,
                        decode_graph_buckets: mode.into(),
                        ..Default::default()
                    };
                    let report = plan_input.plan(&PlanOptions {
                        placement: ExpertPlacement::Sparks { ranks: spark_ranks },
                        attention_placement: Some(attention),
                        vision: plan::MediaMode::Off,
                        layout: Some(opts.clone()),
                        ..Default::default()
                    }).unwrap();
                    assert!(report.placement_supported, "{label} {mode:?}: {:?}", report.hints);
                    let planned = report.memory_layout.as_ref().unwrap();

                    // 2. Runtime admission path (`ProductionInput` as `Opened::with_engine` builds it).
                    let page_tokens = if attention == AttentionPlacement::Context { 128 } else { 64 };
                    let cache = match cfg.variant.ml4() {
                        Some(ml4) => cuteafd_loader_glm5::serving_capacity::mistral_large4_cache_geometry(ml4, cfg.kv_cache, gpus).unwrap(),
                        None => cuteafd_loader_glm5::serving_capacity::glm_cache_geometry(&cfg, cfg.layers, gpus).unwrap(),
                    };
                    let card_bytes = vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; gpus];
                    let mut pool_facts = PoolFacts::new(
                        planner::Context::resolve(opts.context_tokens, Some(opts.context_tokens)), None, page_tokens,
                    );
                    pool_facts.memory = cache.ranks.iter().zip(&card_bytes).map(|(r, &avail)| PoolMemory {
                        available_bytes: avail, bytes_per_unit: r.persistent_unit_bytes,
                    }).collect();
                    pool_facts.target = opts.target_pool_tokens;
                    let pool = cuteafd_loader_placement::placement::prepare_pool(pool_facts).unwrap();
                    let max_pages = pool.maximum_tokens().div_ceil(page_tokens);
                    let prefill = PrefillShape { rows: opts.prefill_rows, waves: opts.prefill_waves };
                    let core_charges = (!core_inv.projections.is_empty() || !core_inv.native.is_empty()).then(|| {
                        cuteafd_loader_glm5::families::glm5::core::CoreCharges::from_package(
                            &cfg, &core_inv, cfg.layers, gpus, None, opts.prefill_rows as usize,
                            opts.prefill_waves as usize, None, manifest,
                        ).unwrap()
                    });
                    let embeddings = if gpus == 2 {
                        vec![EmbeddingHome::Device(0), EmbeddingHome::Device(1)]
                    } else {
                        vec![EmbeddingHome::Device(0)]
                    };
                    let target = TargetFacts::checkpoint(
                        checkpoint, cfg.layers, gpus, None, true, &embeddings, core_charges.as_ref(), glm::local_physical::LocalStorage::Mount,
                    ).unwrap();
                    let mut selected_manifest = manifest.clone();
                    let attn_plan = cuteafd_core::coordinator_programs::AttentionReductionPlan::new(
                        glm::DECODE_ROWS as usize, None, None,
                    ).unwrap();
                    let family_progs = cuteafd_core::coordinator_programs::CoordinatorPrograms {
                        family: cfg.program_family(),
                        split_family: if gpus == 2 { cfg.split_program_family() } else { None },
                    };
                    cuteafd_core::coordinator_programs::select_core_view_plans(
                        &mut selected_manifest, attn_plan, |name| family_progs.contains(name),
                    ).unwrap();
                    let scratch = glm::manifest_scratch(&cfg, gpus == 2, &selected_manifest).unwrap();
                    let context_scratch = (attention == AttentionPlacement::Context).then(|| {
                        glm::manifest_context_for_cards(&cfg, manifest, &[188], attn_plan).unwrap().unwrap()
                    });
                    let (decode_link, prefill_link) = production_links(
                        &cfg, spark_ranks, prefill,
                        if checkpoint.spark_input_is_bf16() { cuteafd_core::SparkIngress::Bf16 } else { cuteafd_core::SparkIngress::Fp8K32 },
                        cuteafd_loader_plan::plan::layout::spark_rings_for_ranks(spark_ranks).unwrap(),
                        opts.spark_reply_formats,
                    ).unwrap();
                    let serving = serving::ServingOwners {
                        selector: serving::SelectorOwners {
                            location: planner::Location::coordinator(0),
                            capacity: 64, vocab: cfg.vocab_size, device_sampling: true,
                        },
                        prefix: serving::HostPrefixOwners { quota_bytes: 0, chunk_bytes: 0 },
                    };
                    let owners = serving.components(max_pages).unwrap();
                    let budgets = production_budgets(
                        &card_bytes.iter().map(|&n| (n, n)).collect::<Vec<_>>(),
                        cuteafd_loader_placement::placement::reserve::gpu("glm5"),
                        host,
                        cuteafd_loader_placement::placement::reserve::host(host.0, cuteafd_loader_placement::placement::reserve::DEFAULT_HOST_FLOOR),
                        &opts.spark_capacities(spark_ranks),
                    ).unwrap();
                    let req = production_request(
                        planner::Context::resolve(opts.context_tokens, Some(opts.context_tokens)), None,
                        cuteafd_loader_placement::placement::Onboard::Layers(0), prefill, Operation::Serving,
                        cuteafd_loader_placement::placement::ResidentWeights(opts.weight_budget_bytes), opts.spark_reply_formats,
                    );
                    let blas_head = if core_charges.as_ref().is_some_and(|c| c.ranks[0].target_head.is_some() || c.ranks[0].fp8_head_scratch.is_some()) {
                        serving::BlasHead::Native
                    } else { opts.bf16_target_head };
                    let admitted = ProductionInput {
                        storage: glm::local_physical::LocalStorage::Mount,
                        decode_graphs: true,
                        decode_graph_buckets: mode.into(),
                        expert_usage: opts.expert_usage,
                        cfg: &cfg,
                        layers: cfg.layers,
                        context: opts.context_tokens,
                        pool,
                        attention,
                        gpus,
                        prefill,
                        decode_rows: glm::DECODE_ROWS,
                        blas_head,
                        blas: vec![],
                        target,
                        draft: DraftFacts::default(),
                        scratch,
                        context_scratch,
                        exchange_element_bytes: 2,
                        peer_diagnostics: false,
                        local: None,
                        spark_ranks,
                        prefix_host: false,
                        decode_link,
                        prefill_link,
                        skip_routed_experts: false,
                        operation: Operation::Serving,
                        sync_upload_bytes: 0,
                        owners,
                        budgets,
                    }.prepare().unwrap().admit(req).unwrap();

                    assert_eq!(admitted.graphs.buckets(), expected_bucketed, "{label} {mode:?}");
                    assert_eq!(planned.pool_tokens, admitted.placement.pool_tokens,
                        "{label} {mode:?}: planner and runtime pool_tokens must match");
                    let runtime_reserves = admitted.graphs.reserves().unwrap();
                    for rank in 0..gpus {
                        let group = cuteafd_loader_placement::placement::graph_reserve::source(&format!("glm.graphs.{rank}"));
                        let planned_reserve: u64 = planned.devices[rank].items.iter()
                            .filter(|i| i.group == group).map(|i| i.bytes).sum();
                        assert_eq!(planned_reserve, expected_mib[rank] << 20, "{label} rank {rank} {mode:?}");
                        assert_eq!(planned_reserve, runtime_reserves[rank],
                            "{label} rank {rank} {mode:?}: planner vs runtime graph reserve");
                        let attached = attach_reserve(
                            admitted.graphs.family(), gpus, rank, admitted.graphs.eligibility(),
                            mode, expected_bucketed,
                        ).unwrap();
                        assert_eq!(attached.bytes, runtime_reserves[rank]);
                    }
                    assert_eq!(BucketsMode::from(mode), opts.decode_graph_buckets);
                }
            }
        });
    }

    #[derive(Parser)]
    struct Parse {
        #[command(flatten)]
        engine: EngineArgs,
    }


    fn planned(family: &str, backend: cuteafd_loader_plan::plan::spark_executions::SparkBackend, decode: Option<u32>,
        unit: u64, waves: u64) -> cuteafd_core::SparkExecutions {
        let options = cuteafd_loader_plan::plan::layout::LayoutOptions { prefill_unit_rows: Some(unit),
            prefill_waves: waves, ..Default::default() };
        cuteafd_loader_plan::plan::layout::planned_spark_executions(family, backend, decode, &options).unwrap()
    }

    #[test]
    fn planner_and_serve_admit_identical_spark_owners() -> Result<()> {
        let k4 = SparkBackend::Exl3(cuteafd_core::Exl3RowPolicy::Nearest);
        for backend in [SparkBackend::Fp8, SparkBackend::Exlr8, k4] {
            for (waves, unit) in [(1, 4096), (2, 4096), (3, 2752), (4, 2048)] {
                assert_eq!(spark_model("glm5", backend, waves, unit, false)?.executions,
                    planned("glm5", backend, None, u64::from(unit), waves as u64), "{backend:?} k{waves}");
            }
        }
        // Mistral Large 4 runs this engine under its own descriptor.
        for (waves, unit) in [(1, 4096), (3, 2752)] {
            assert_eq!(spark_model("mistral_large4", k4, waves, unit, false)?.executions,
                planned("mistral_large4", k4, None, u64::from(unit), waves as u64), "ml4 k{waves}");
        }
        Ok(())
    }

    #[test]
    fn spark_contract_matches_decode_link_and_parallel_prefill_lanes() -> Result<()> {
        use cuteafd_loader_glm5::placement::families::glm5::admission::production_links;
        use cuteafd_loader_placement::placement::planner::{Lifetime, PrefillShape};
        let cfg = GlmDsaConfig::from_hf(&cuteafd_loader_placement::plan::testing::glm5_config())?;
        let rings = cuteafd_loader_plan::plan::layout::spark_rings_for_ranks(6)?;
        for (waves, unit) in [(1, 4096), (2, 4096), (3, 2752), (4, 2048)] {
            for bf16 in [false, true] {
                let model = spark_model("glm5", SparkBackend::Fp8, waves, unit, bf16)?;
                model.validate(cuteafd_core::ExpertGeometry::GLM5)?;
                // The decode link and one prefill link carrying every wave in flight.
                assert_eq!(model.endpoints.len(), 2);
                assert_eq!(model.endpoints[0].capacity, engine::DECODE_ROWS as u32);
                assert_eq!(model.endpoints[1].capacity, unit);
                assert!(model.endpoints.iter().all(|endpoint| endpoint.ingress == if bf16 { cuteafd_core::SparkIngress::Bf16 }
                        else { cuteafd_core::SparkIngress::Fp8K32 }));
                let (decode, prefill) = production_links(&cfg, 6, PrefillShape {
                    rows: u64::from(unit), waves: waves as u64,
                }, model.endpoints[0].ingress, rings, Default::default())?;
                for (link, ep) in [decode.unwrap(), prefill.unwrap()].iter().zip(&model.endpoints) {
                    let owners = link.geometry().endpoints.allocations("glm.test", Lifetime::TARGET)?;
                    let (send, reply) = cuteafd_transport::protocol_v2::compact_expert_wire_bytes(
                        cuteafd_core::ExpertGeometry::GLM5, ep.capacity, bf16)?;
                    let registered = cuteafd_transport::verbs_host_persistent_ring_bytes(
                        model.rings.max_frame_bytes, send, reply, model.rings.slot_bytes,
                        model.rings.alignment, model.rings.depth)?;
                    assert_eq!(owners.len(), 12);
                    for pair in owners.chunks_exact(2) {
                        assert_eq!(pair[0].bytes + pair[1].bytes, registered as u64);
                    }
                }
                // One prefill owner at the selected unit's covering export; k only buffers units.
                assert_eq!(model.executions.prefill, cuteafd_core::PrefillExecution { capacity: unit,
                    compiled_capacity: 4096, unit_rows: unit, buffered_units: waves as u8 });
                assert_eq!(model.executions.decode, [cuteafd_core::DecodeExecution {
                    capacity: engine::DECODE_ROWS as u32, compiled_capacity: 80 }]);
            }
        }
        for waves in 1..=4 {
            let native = spark_model("glm5", SparkBackend::Exlr8, waves, 4096, false)?;
            native.validate(cuteafd_core::ExpertGeometry::GLM5)?;
            assert_eq!(native.endpoints.len(), 2);
            assert_eq!(native.endpoints[0].capacity, engine::DECODE_ROWS as u32);
            assert_eq!(native.endpoints[1].capacity, 4096);
            assert!(native.endpoints.iter().all(|endpoint|
                endpoint.ingress == cuteafd_core::SparkIngress::Fp8K32));
            assert_eq!(native.executions.decode[0].compiled_capacity,
                cuteafd_core::expert_geometry::EXLR8_EXECUTION_ROWS as u32);
            assert_eq!(native.rings.max_frame_bytes,
                cuteafd_transport::expert::native_frame_budget(cuteafd_core::ExpertGeometry::GLM5, native.capacity())?);
        }
        assert!(spark_model("glm5", SparkBackend::Fp8, 0, 4096, false).is_err());
        assert!(validate_spark_endpoint_count("glm5", 1, 1).is_err());
        assert!(validate_spark_endpoint_count("glm5", 3, 3).is_err());
        assert!(validate_spark_endpoint_count("glm5", 2, 1).is_ok());
        Ok(())
    }

    #[test]
    fn layers_prefill_uses_shared_topology_and_pinned_waves() {
        use cuteafd_loader_placement::{serving_capacity::prefill_waves::unit_rows, serving_capacity::prefill_waves::PrefillError, serving_capacity::prefill_waves::MAX_WAVES};
        for ranks in 0..=8 {
            let peers = (0..ranks).map(|rank| format!("worker{rank}:1")).collect::<Vec<_>>().join(",");
            for requested in std::iter::once(None).chain((1..=MAX_WAVES).map(Some)) {
                let wave_flag = requested.map(|waves| waves.to_string());
                let mut argv = vec!["test", "--snapshot", "/checkpoint", "--native-lib", "/native",
                    "--attention-placement", "layers", "--split-device", "1"];
                if ranks > 0 { argv.extend(["--peers", peers.as_str()]); }
                if let Some(value) = &wave_flag { argv.extend(["--prefill-waves", value.as_str()]); }
                let mut args = Parse::try_parse_from(argv).unwrap().engine;
                let waves = requested.unwrap_or_else(|| cuteafd_loader_placement::serving_capacity::prefill_waves::depth(ranks, Default::default()));
                let result = resolve_prefill(&mut args);
                if ranks == 0 && waves > 1 {
                    assert!(matches!(result.unwrap_err().downcast_ref::<PrefillError>(),
                        Some(PrefillError::ExecutorCapacity { max_waves: 1, .. })));
                } else {
                    result.unwrap();
                    let rows = unit_rows(waves);
                    assert_eq!((args.prefill_rows as u64, u64::from(args.prefill_waves), args.prefill_span_rows as u64),
                        (rows, waves, rows * waves), "ranks={ranks}, requested={requested:?}");
                }
            }
        }
    }

    /// TJ 2026-10-28: an unpinned GLM 5 deployment with Sparks runs three
    /// units of the reserve; an explicit depth pins; a resolved deployment's
    /// shape passed back resolves to itself.
    #[test]
    fn unpinned_prefill_runs_three_units_and_pins_stay() {
        let peers = (0..6).map(|rank| format!("worker{rank}:1")).collect::<Vec<_>>().join(",");
        let resolve = |extra: &[&str]| {
            let mut argv = vec!["test", "--snapshot", "/checkpoint", "--native-lib", "/native", "--peers", peers.as_str()];
            argv.extend_from_slice(extra);
            let mut args = Parse::try_parse_from(argv).unwrap().engine;
            crate::commands::bench::assert_resolved_family_seam("glm5",
                &["max-context-tokens", "pool-tokens", "rtx-expert-layers", "prefix-mark-slots", "attention-plan-rows"], || {
                    crate::commands::bench::fixture_prefix().resolve_entries(16);
                    serve::resolve_serving_capacity(&mut args, 16);
                    serve::resolve_decode_rows("glm5", &mut args, 16, None)?;
                    resolve_prefill(&mut args)?;
                    spark_model("glm5", SparkBackend::Fp8, usize::from(args.prefill_waves), args.prefill_rows as u32, true)?;
                    Ok(())
                }).unwrap();
            (args.prefill_rows, args.prefill_waves, args.prefill_span_rows)
        };
        assert_eq!(resolve(&[]), (2752, 3, 8256));
        assert_eq!(resolve(&["--prefill-waves", "2"]), (4096, 2, 8192));
        assert_eq!(resolve(&["--prefill-waves", "4"]), (2048, 4, 8192));
        assert_eq!(resolve(&["--attention-placement", "layers", "--split-device", "1"]), (2752, 3, 8256));
        assert_eq!(resolve(&["--prefill-rows", "2752", "--prefill-waves", "3", "--prefill-span-rows", "8256"]),
            (2752, 3, 8256));
    }

    #[test]
    fn decode_rows_resolves_auto_and_explicit_128_for_glm5_and_mistral_large4() -> Result<()> {
        for family in ["glm5", "mistral_large4"] {
            let mut auto = Parse::try_parse_from(["test", "--snapshot", "/checkpoint", "--native-lib", "/native"])?.engine;
            assert_eq!(auto.resolved_decode_rows(), engine::DECODE_ROWS);
            assert_eq!(serve::resolve_decode_rows(family, &mut auto, 16, None)?, 64);
            for extra in [
                &["--decode-rows", "128", "--draft", "/dflash"][..],
                &["--decode-rows", "128", "--draft", "/dflash", "--split-device", "1"][..],
                &["--decode-rows", "96", "--draft", "/dflash", "--split-device", "1"][..],
            ] {
                let mut argv = vec!["test", "--snapshot", "/checkpoint", "--native-lib", "/native"];
                argv.extend_from_slice(extra);
                let mut args = Parse::try_parse_from(argv)?.engine;
                let expected = args.decode_rows.as_option().unwrap();
                assert_eq!(serve::resolve_decode_rows(family, &mut args, 16, Some(7))?, expected);
                assert_eq!(args.resolved_decode_rows(), expected as usize);
            }
            let mut over = Parse::try_parse_from([
                "test", "--snapshot", "/checkpoint", "--native-lib", "/native",
                "--decode-rows", "256", "--draft", "/dflash",
            ])?.engine;
            assert!(serve::resolve_decode_rows(family, &mut over, 32, Some(7)).is_err(), "{family} must refuse 256");
        }
        // Spark decode handoff rows: 128 for EXL3 & FP8, 64-chunked for EXLR8 (#434).
        let exl3 = SparkBackend::Exl3(cuteafd_core::Exl3RowPolicy::Nearest);
        for family in ["glm5", "mistral_large4"] {
            let m_exl3 = spark_model_rows(family, exl3, 3, 128, 2752, false)?;
            assert_eq!(m_exl3.endpoints[0].capacity, 128);
            assert_eq!(m_exl3.executions.decode[0].compiled_capacity, 128);
        }
        let m_fp8 = spark_model_rows("glm5", SparkBackend::Fp8, 3, 128, 2752, false)?;
        assert_eq!(m_fp8.endpoints[0].capacity, 128);
        assert_eq!(m_fp8.executions.decode[0].compiled_capacity, 128);
        let m_exlr8 = spark_model_rows("glm5", SparkBackend::Exlr8, 3, 128, 2752, false)?;
        assert_eq!(m_exlr8.endpoints[0].capacity, 64);
        assert_eq!(m_exlr8.executions.decode[0].compiled_capacity,
            cuteafd_core::expert_geometry::EXLR8_EXECUTION_ROWS as u32);
        Ok(())
    }

    #[test]
    fn packed_prefill_mode_cli_and_golden_defaults() {
        use crate::shared::prefill_packing::PackingMode;
        let parse = |extra: &[&str]| {
            let mut argv = vec!["test", "--snapshot", "/checkpoint", "--native-lib", "/native"];
            argv.extend_from_slice(extra);
            Parse::try_parse_from(argv).map(|p| p.engine.prefill_packing)
        };
        assert_eq!(parse(&[]).unwrap().unwrap_or_default(), PackingMode::Unrestricted);
        let source = include_str!("mod.rs");
        let golden = source.split(concat!("fn ", "golden(mut args:")).nth(1).unwrap()
            .split(concat!("fn ", "golden_run(")).next().unwrap();
        assert!(golden.contains("args.engine.prefill_packing.unwrap_or_default()"));
        assert!(!golden.contains("PackingMode::resolve"));
        assert_eq!(parse(&["--prefill-packing", "exact"]).unwrap(), Some(PackingMode::Exact));
        assert_eq!(parse(&["--prefill-packing", "unrestricted"]).unwrap(), Some(PackingMode::Unrestricted));
        assert!(parse(&["--prefill-packing", "off"]).is_err());
    }

    #[test]
    fn bench_verify_mla_tail_binds_and_populates_every_requested_slot() -> Result<()> {
        use cuteafd_loader_io::formats::mla::MlaGeometry;
        use cuteafd_loader_plan::{formats::dflash::MlaDflashConfig, formats::dflash::MlaDraftCacheState, formats::dflash::MlaDraftCacheRequest, formats::block_dspark::DsparkRotaryPlan};
        let cfg = MlaDflashConfig { hidden_stream: Default::default(), mla: MlaGeometry { hidden: 128, heads: 2, q_rank: 0,
            kv_rank: 128, nope: 64, rope: 64, value: 128 }, intermediate: 128, eps: 1e-5,
            block: 3, group: 0, selector_rank: 512, selector_top_k: 0, taps: vec![0, 1],
            vocab: 16, mask_token: 0, max_context: 32768, windows: vec![Some(2048); 2],
            rotary: DsparkRotaryPlan { inv_freq: vec![1.; 32], attention_factor: 1., softmax_factor: 1. },
            kind: cuteafd_core::coordinator_programs::MlaDraftKind::Ml4Dspark, markov_rank: 512 };
        let state = std::cell::RefCell::new(MlaDraftCacheState::new(
            cfg.cache_layout(3, 32768, cuteafd_core::MlaKvLayout::Bf16)?)?);
        for start in [17, dflash::TAP_ROWS + 19] {
            for sequences in [1, 3, 2] {
                let origin = bench_verify_draft_context(start, sequences,
                    |slot, origin| Ok(state.borrow_mut().reset(slot, origin)?),
                    |rows| {
                        let slot = rows[0].slot;
                        let first = rows[0].position;
                        for (offset, row) in rows.iter().enumerate() {
                            assert_eq!((row.slot, row.tap_row, row.position), (slot, offset, first + offset));
                        }
                        let mut state = state.borrow_mut();
                        for layer in 0..2 { state.context_rows(layer, slot, first, rows.len())?; }
                        Ok(state.commit_context(slot, first, rows.len())?)
                    })?;
                assert_eq!(origin, start.saturating_sub(dflash::TAP_ROWS));
                let requests = (0..sequences).map(|slot| {
                    assert_eq!(state.borrow().frontier(slot).unwrap(), (origin, start));
                    MlaDraftCacheRequest { slot, position: start, valid_from: origin }
                }).collect::<Vec<_>>();
                for layer in 0..2 { state.borrow().block_batches(layer, &requests)?; }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires full ML4, CUDA and Spark peers; CUTEAFD_ML4_BENCH_VERIFY_ARGS is a JSON golden argv list"]
    fn bench_verify_mla_drafter_writes_each_requested_batch() -> Result<()> {
        #[derive(Parser)]
        struct Golden { #[command(flatten)] args: GoldenArgs }
        let argv: Vec<String> = serde_json::from_str(&std::env::var("CUTEAFD_ML4_BENCH_VERIFY_ARGS")?)?;
        let mut args = Golden::try_parse_from(std::iter::once("ml4-bench-verify".to_owned()).chain(argv))?.args;
        ensure!(args.engine.dspark && args.engine.peers.is_some() && !args.engine.skip_routed_experts,
            "MLA bench regression requires the bundled ML4 drafter and live experts");
        let output = tempfile::tempdir()?;
        args.bench_verify = Some(1);
        args.bench_rows = vec![1];
        args.bench_sequences = vec![1, 2];
        args.bench_context = Some(dflash::TAP_ROWS + 19);
        args.bench_dump = Some(output.path().to_owned());
        golden(args)?;
        ensure!(!std::fs::read(output.path().join("logits-1.bin"))?.is_empty(), "missing target logits");
        for sequences in [1, 2] {
            let drafts = std::fs::read_to_string(output.path().join(format!("drafts-{sequences}.txt")))?;
            ensure!(drafts.lines().count() == sequences, "missing requested MLA draft slots");
        }
        Ok(())
    }

    #[test]
    fn golden_layer_dump_round_trips_bf16_rows() -> Result<()> {
        let root = tempfile::tempdir()?;
        let output = root.path().join("layers");
        let stream: Vec<u8> = [1.0f32, -2.5, 0.0, 16.0].into_iter()
            .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes()).collect();
        dump_golden_layer(&output, 3, &stream)?;
        let loaded = std::fs::read(output.join("layer03.bin"))?;
        assert_eq!(loaded, stream);
        assert_eq!(bf16s(&loaded), vec![1.0, -2.5, 0.0, 16.0]);
        let (cosine, relative) = similarity(&bf16s(&loaded), &bf16s(&stream));
        assert!(cosine > 0.999999);
        assert_eq!(relative, 0.0);
        assert!(dump_golden_layer(&output, 4, &[0]).is_err());
        assert!(!output.join("layer04.bin").exists());
        Ok(())
    }

    #[test]
    fn golden_rejects_invalid_unit_geometry_before_opening_checkpoint() {
        #[derive(Parser)]
        struct Golden { #[command(flatten)] args: GoldenArgs }
        for rows in ["32", "255", "257"] {
            let args = Golden::try_parse_from(["test", "--snapshot", "/missing-checkpoint",
                "--native-lib", "/missing-library", "--golden", "/missing-fixture",
                "--prefill-rows", rows, "--nll"]).unwrap().args;
            let error = golden(args).unwrap_err().to_string();
            assert!(error.contains("unsupported prefill shape"), "{error}");
        }
    }

    /// The check serve and golden share, with the switch on and off.
    #[test]
    fn serve_and_golden_check_the_drafter_record_with_the_shared_rule() {
        #[derive(Parser)]
        struct Golden { #[command(flatten)] args: GoldenArgs }
        #[derive(Parser)]
        struct Serve { #[command(flatten)] args: serve::ServeArgs }
        let parse = |command: &str, draft: Option<&str>| {
            let mut argv = vec!["test", "--snapshot", "/model", "--native-lib", "/native.so"];
            if let Some(draft) = draft { argv.extend(["--draft-kv-cache", draft]); }
            if command == "golden" {
                argv.extend(["--golden", "/golden"]);
                Golden::try_parse_from(argv).map(|p| p.args.engine)
            } else {
                Serve::try_parse_from(argv).map(|p| p.args.engine)
            }
        };
        let glm = GlmDsaConfig::from_hf(&cuteafd_loader_placement::plan::testing::glm5_config()).unwrap();
        let ml4 = GlmDsaConfig::from_hf(&cuteafd_loader_placement::plan::testing::mistral_large4_config()).unwrap();
        for command in ["serve", "golden"] {
            for (value, on_ml4, off_ml4, on_glm) in [(None, true, true, true), (Some("fp8"), true, true, true),
                (Some("bf16"), true, false, true), (Some("i8"), true, false, false)] {
                let args = parse(command, value).unwrap();
                for (switch, served) in [(true, on_ml4), (false, off_ml4)] {
                    let result = check_records_with(&args, &ml4, switch);
                    assert_eq!(result.is_ok(), served, "{command} {value:?} {switch}");
                    if let Err(error) = result {
                        assert_eq!(error.to_string(), format!("Mistral Large 4 mtp_dspark drafter {} KV isn't available yet: \
                            this build serves only fp8", value.unwrap()));
                    }
                    // GLM 5.3's DFlash2 takes BF16 and FP8, whatever the switch says.
                    assert_eq!(check_records_with(&args, &glm, switch).is_ok(), on_glm, "{command} {value:?} {switch}");
                }
            }
            for bad in ["i4", "fp8:fp8", "int8"] { assert!(parse(command, Some(bad)).is_err(), "{command} {bad}"); }
        }
        // Both commands run the check before the native library, and so any weights, are loaded.
        let (open, serve) = (include_str!("mod.rs"), include_str!("serve.rs"));
        let open = open.split(concat!("pub fn ", "open(")).nth(1).unwrap();
        assert!(open.find("check_records(args, &cfg)?").unwrap() < open.find("NativeLibrary::load").unwrap());
        let serve = serve.split(concat!("async fn ", "run_serve(")).nth(1).unwrap();
        assert!(serve.find("super::check_records(&args.engine, &cfg)?").unwrap()
            < serve.find("serving_concurrency(").unwrap());
    }

    /// With FP8 attention weights, serve refuses every record but FP8 and names the model and
    /// format. Golden's `open` makes the same call. Both do so before loading the native library.
    #[test]
    fn serve_refuses_other_records_with_fp8_attention_weights() {
        use cuteafd_core::{MlaKvLayout, PhysicalKvLayout as _};
        use cuteafd_loader::plan::testing;
        use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};
        for (fp8_weights, tensors) in [(true, testing::glm5_tensors(|n, r, k| testing::fp8(n, r, k, None))),
            (false, testing::glm5_bf16_attention_tensors())] {
            let hub = tempfile::tempdir().unwrap();
            let snapshot = hub.path().join("models--zai-org--GLM-5.3/snapshots/test");
            std::fs::create_dir_all(&snapshot).unwrap();
            testing::write_snapshot(&snapshot, &testing::glm5_config(), &tensors, None);
            let view = CheckpointView::select(&snapshot, CoreView::Original).unwrap();
            for &record in MlaKvLayout::ALL {
                let cfg = GlmDsaConfig::from_hf(&view.config().unwrap()).unwrap().with_kv_cache(record);
                let result = check_view_record_writer(&cfg, &view).map_err(|error| format!("{error:#}"));
                if fp8_weights && record != MlaKvLayout::Fp8 {
                    assert_eq!(result, Err(format!("GLM 5.3 checkpoint zai-org/GLM-5.3 has FP8 attention weights, \
                        and {record} KV isn't available with them yet: use MLA_KV_CACHE=fp8")));
                } else { assert_eq!(result, Ok(()), "{fp8_weights} {record}"); }
            }
        }
        let (open, serve) = (include_str!("mod.rs"), include_str!("serve.rs"));
        let open = open.split(concat!("pub fn ", "open(")).nth(1).unwrap();
        assert!(open.find("check_view_record_writer(&cfg, &view)?").unwrap() < open.find("NativeLibrary::load").unwrap());
        let serve = serve.split(concat!("async fn ", "run_serve(")).nth(1).unwrap();
        assert!(serve.find("check_view_record_writer(").unwrap() < serve.find("serving_concurrency(").unwrap());
    }

    /// Serve and golden share these arguments and this selection. With the switch on, each record
    /// is the target's own, whatever the drafter's is. With it off, only FP8 is allowed, and
    /// EXLR8 always needs FP8. The names and geometry are constructed.
    #[test]
    fn one_selection_takes_the_requested_target_record() {
        use cuteafd_core::{attention::AttentionPrecision, MlaKvLayout, PhysicalKvLayout as _};
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("PROGRAMS.json");
        let glm = GlmDsaConfig::from_hf(&cuteafd_loader_placement::plan::testing::glm5_config()).unwrap();
        let ml4 = GlmDsaConfig::from_hf(&cuteafd_loader_placement::plan::testing::mistral_large4_config()).unwrap();
        let mut programs = Vec::new();
        for &record in MlaKvLayout::ALL {
            for family in ["glm", "ml4"] {
                programs.push(serde_json::json!({"name": format!("{family}_sparse_mla_decode{}_m64", record.fp8_base_program_suffix(true)),
                    "geometry": {"kv_cache": record.program_tag(), "record_bytes": record.record_bytes()}}));
                if record == MlaKvLayout::Fp8 {
                    programs.push(serde_json::json!({"name": format!("{family}_sparse_mla_decode_m64_bf16"),
                        "geometry": {"attention_precision": "bf16"}}));
                }
            }
        }
        std::fs::write(&path, serde_json::json!({"programs": programs}).to_string()).unwrap();
        for (cfg, family) in [(&glm, "glm5"), (&ml4, "mistral_large4")] {
            let route = format!("{}_sparse_mla_decode_m64", cfg.program_family());
            for &record in MlaKvLayout::ALL {
                for draft in ["fp8", "bf16"] {
                    let args = Parse::try_parse_from(["test", "--snapshot", "/model", "--native-lib", "/native.so",
                        "--mla-kv-cache", record.label(), "--draft-kv-cache", draft]).unwrap().engine;
                    assert_eq!(check_records_with(&args, cfg, true).unwrap(), record);
                    assert_eq!(check_records_with(&args, cfg, false).is_ok(),
                        record == MlaKvLayout::Fp8 && (family == "glm5" || draft == "fp8"), "{family} {record} {draft}");
                    let launch = select_launch(&args, &cfg.clone().with_kv_cache(record), &path).unwrap();
                    assert_eq!((launch.launch().family, launch.launch().record, launch.launch().precision),
                        (family, record, AttentionPrecision::Bf16));
                    let program = launch.manifest()["programs"].as_array().unwrap().iter()
                        .find(|program| program["name"] == route.as_str()).unwrap();
                    if record == MlaKvLayout::Fp8 {
                        assert_eq!(program["geometry"]["attention_precision"], "bf16");
                    } else { assert_eq!(program["geometry"]["record_bytes"], record.record_bytes()); }
                }
            }
        }
        for &record in MlaKvLayout::ALL {
            assert!(check_native_record(record, false).is_ok());
            match check_native_record(record, true) {
                Ok(()) => assert_eq!(record, MlaKvLayout::Fp8),
                Err(error) => assert_eq!(error.to_string(), format!("EXLR8 GLM 5.3 stores fp8 latent records, not {record}")),
            }
        }
        let default = Parse::try_parse_from(["test", "--snapshot", "/model", "--native-lib", "/native.so"]).unwrap().engine;
        assert_eq!(default.mla_kv_cache, MlaKvLayout::Fp8);
        assert_eq!(check_records(&default, &glm).unwrap(), MlaKvLayout::Fp8);
        // The BMS pages (#419) parse and pass the record check whatever the K2 switch says; the
        // launch is refused, naming the BMS readers and seals, while the manifest lacks them.
        for (cfg, family) in [(&glm, "glm5"), (&ml4, "mistral_large4")] {
            for record in [MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8] {
                let args = Parse::try_parse_from(["test", "--snapshot", "/model", "--native-lib", "/native.so",
                    "--mla-kv-cache", record.label()]).unwrap().engine;
                for k2 in [false, true] { assert_eq!(check_records_with(&args, cfg, k2).unwrap(), record); }
                let cfg = cfg.clone().with_kv_cache(record);
                let error = format!("{:#}", select_launch(&args, &cfg, &path).unwrap_err());
                let reader = format!("{}_sparse_mla_decode{}_m64", cfg.program_family(), record.fp8_base_program_suffix(true));
                assert!(error.contains(&format!("{family} MLA_KV_CACHE={record} needs BMS kernels this build does not export"))
                    && error.contains(&reader), "{error}");
                for program in bms_programs(&cfg) { assert!(error.contains(&program.name), "{error}"); }
            }
        }
        // Stage 1: a BMS launch resolves graphless with one prefill wave (the gate's setup); an
        // explicit wider wave count, `--decode-graph-buckets on` or a split stays and is refused.
        let parse = |extra: &[&str]| {
            let mut argv = vec!["test", "--snapshot", "/model", "--native-lib", "/native.so"];
            argv.extend_from_slice(extra);
            let mut args = Parse::try_parse_from(argv).unwrap().engine;
            resolve_bms(&mut args);
            args
        };
        let stage_one = bms::Setup { gpus: 1, decode_graphs: false, graph_buckets_on: false, prefill_waves: 1, drafter: false };
        assert_eq!(bms_setup(&parse(&["--mla-kv-cache", "i4m"])), stage_one);
        assert_eq!(bms_setup(&parse(&["--mla-kv-cache", "i4m:i8", "--decode-graphs", "true"])), stage_one);
        assert_eq!(bms_setup(&parse(&["--mla-kv-cache", "i4m", "--prefill-waves", "2"])).prefill_waves, 2);
        assert!(bms_setup(&parse(&["--mla-kv-cache", "i4m", "--decode-graph-buckets", "on"])).graph_buckets_on);
        assert_eq!(bms_setup(&parse(&["--mla-kv-cache", "i4m", "--split-device", "1"])).gpus, 2);
        // A drafter (DFlash2, ML4 mtp_dspark) is named for the gate to refuse (stage 2 aggregates taps).
        for drafter in [&["--draft", "/drafter"][..], &["--dspark"][..]] {
            let setup = bms_setup(&parse(&[&["--mla-kv-cache", "i4m"][..], drafter].concat()));
            assert!(setup.drafter && setup.unsupported().unwrap().contains("SPECULATOR=off"), "{drafter:?}");
        }
        // Every other record resolves as before.
        let fp8 = parse(&[]);
        assert!(fp8.decode_graphs && fp8.prefill_waves == 0);
        let names = |cfg: &GlmDsaConfig| bms_programs(cfg).into_iter().map(|program| program.name).collect::<Vec<_>>();
        assert_eq!(names(&glm.clone().with_kv_cache(MlaKvLayout::I4mRopeI8)),
            ["glm_mla_bms_open_write_kvi4m_i8", "glm_mla_bms_seal_kvi4m_i8", "glm_mla_bms_seal_from_kvi4m_i8"]);
        assert_eq!(names(&ml4.clone().with_kv_cache(MlaKvLayout::I4mRopeI8)), ["ml4_mla_bms_open_write_kvi4m_i8",
            "ml4_mla_bms_seal_kvi4m_i8", "ml4_mla_bms_seal_from_kvi4m_i8", "ml4_mla_bms_open_write_nope_kvi4m",
            "ml4_mla_bms_seal_nope_kvi4m", "ml4_mla_bms_seal_from_nope_kvi4m"]);
        assert!(bms_programs(&glm).is_empty());
    }

    #[test]
    fn native_prefill_activation_cli_defaults_to_a16() {
        let parse = |extra: &[&str]| {
            let mut argv = vec!["test", "--snapshot", "/native", "--native-lib", "/library"];
            argv.extend_from_slice(extra);
            Parse::try_parse_from(argv).map(|p| p.engine.exlr8_prefill_activations)
        };
        assert_eq!(parse(&[]).unwrap(), Exlr8PrefillActivations::A16);
        assert_eq!(parse(&["--exlr8-prefill-activations", "a16"]).unwrap(), Exlr8PrefillActivations::A16);
        assert_eq!(parse(&["--exlr8-prefill-activations", "a8"]).unwrap(), Exlr8PrefillActivations::A8);
        assert!(parse(&["--exlr8-prefill-activations", "fp8"]).is_err());

        #[derive(Parser)]
        struct ExpertDaemon { #[command(flatten)] args: crate::cli::NativeExpertDaemonArgs }
        let parse_expertd = |extra: &[&str]| {
            let mut argv = vec!["test", "--snapshot", "/native", "--native-lib", "/library",
                "--rank", "0", "--device-budget-bytes", "1"];
            argv.extend_from_slice(extra);
            ExpertDaemon::try_parse_from(argv).map(|p| p.args.exlr8_prefill_activations)
        };
        assert_eq!(parse_expertd(&[]).unwrap(), Exlr8PrefillActivations::A16);
        assert_eq!(parse_expertd(&["--exlr8-prefill-activations", "a16"]).unwrap(), Exlr8PrefillActivations::A16);
        assert_eq!(parse_expertd(&["--exlr8-prefill-activations", "a8"]).unwrap(), Exlr8PrefillActivations::A8);
        assert!(parse_expertd(&["--exlr8-prefill-activations", "fp8"]).is_err());
    }

    /// `cuteafd plan --layout` and `serve-glm` admission charge the same native dense bytes for the same
    /// geometry: Ready holds decode scratch; prefill scratch joins it at Growth.
    #[test]
    fn planner_charge_equals_admission_charge_for_the_same_geometry() {
        use cuteafd_loader_placement::plan::exlr8::PrefillActivations;
        const GROUP: &str = "GLM target hooks";
        let dir = tempfile::tempdir().unwrap();
        cuteafd_loader_glm5::plan::testing::exlr8::glm_admission_snapshot(dir.path());
        let manifest = cuteafd_loader_glm5::plan::testing::exlr8::glm_admission_programs();
        let checkpoint = cuteafd_loader_placement::plan::Checkpoint::open(dir.path()).unwrap();
        let cfg = GlmDsaConfig::from_hf(&checkpoint.config).unwrap();
        let records = cuteafd_loader_placement::plan::exlr8::dense::DenseRecord::inventory(dir.path()).unwrap();
        for (gpus, peers, split) in [(1usize, "a:1,b:1,c:1,d:1", None), (2, "a:1,b:1,c:1,d:1,e:1,f:1", Some("1"))] {
            for (rows, waves) in [("4096", "1"), ("4096", "2"), ("2048", "3"), ("1024", "4")] {
                let engine = |activations: &str| {
                    let mut argv = vec!["test", "--snapshot", "/native", "--native-lib", "/library", "--peers", peers,
                        "--prefill-rows", rows, "--prefill-waves", waves, "--exlr8-prefill-activations", activations];
                    if let Some(device) = split { argv.extend(["--split-device", device]); }
                    Parse::try_parse_from(argv).unwrap().engine
                };
                let mut admitted = Vec::new();
                for activations in ["a16", "a8"] {
                    let engine = engine(activations);
                    let charge = (0..gpus).map(|rank| {
                        let plan = cuteafd_loader_placement::plan::exlr8::dense::DensePlan::for_rank(&records, gpus, rank).unwrap();
                        cuteafd_loader_glm5::families::glm5::native::scratch_bytes(
                            &native_dense_layouts(&cfg, &records, &plan, &engine).unwrap()).unwrap()
                    }).collect::<Vec<_>>();
                    // The Ready item contains decode scratch only. Admission also
                    // reserves the prefill scratch allocated at the first request.
                    let layout = cuteafd_loader_plan::plan::layout::LayoutOptions {
                        rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; gpus], prefill_rows: engine.prefill_rows as u64,
                        prefill_lanes: u64::from(engine.prefill_waves), prefill_waves: u64::from(engine.prefill_waves),
                        exlr8_prefill_activations: activations.parse::<PrefillActivations>().unwrap(), context_tokens: 65536,
                        onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0)), glm5_drafter_disabled: true,
                        host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), host_cache_bytes: Some(0), ..Default::default() };
                    let (memory, _) = cuteafd_loader_glm5::plan::layout::glm5::native_layout(&checkpoint, &layout,
                        peers.split(',').count(), &manifest, "k4").unwrap();
                    assert_eq!(memory.devices.len(), gpus);
                    for (rank, device) in memory.devices.iter().enumerate() {
                        let planned: u64 = device.items.iter().filter(|item| item.group == GROUP).map(|item| item.bytes).sum();
                        let dense = cuteafd_loader_placement::plan::exlr8::dense::DensePlan::for_rank(&records, gpus, rank).unwrap();
                        let scratch = native_dense_layouts(&cfg, &records, &dense, &engine).unwrap();
                        assert_eq!(planned, scratch[0].bytes().unwrap() as u64,
                            "Ready: {gpus} RTX/{rows} rows/{waves} waves/{activations}");
                        assert_eq!(charge[rank], planned + scratch[1].bytes().unwrap() as u64,
                            "Growth: {gpus} RTX/{rows} rows/{waves} waves/{activations}");
                    }
                    admitted.push(charge);
                }
                // Every slot shares one prefill scratch and its records (#762).
                for rank in 0..gpus {
                    let plan = cuteafd_loader_placement::plan::exlr8::dense::DensePlan::for_rank(&records, gpus, rank).unwrap();
                    let layouts = native_dense_layouts(&cfg, &records, &plan, &engine("a8")).unwrap();
                    assert_eq!(admitted[1][rank] - admitted[0][rank], layouts[1].linear.records.unwrap() as u64,
                        "{gpus} RTX/{rows}/{waves}");
                }
            }
        }
    }

    #[test]
    fn native_expert_selection_reaches_golden() {
        #[derive(Parser)]
        struct Golden { #[command(flatten)] args: GoldenArgs }
        let args = Golden::try_parse_from(["test", "--snapshot", "/native", "--native-lib", "/library",
            "--golden", "/golden", "--exlr8-manifest", "up1"])
            .unwrap().args.engine;
        assert_eq!(args.exlr8_manifest.as_deref(), Some("up1"));
    }

    #[test]
    fn native_full_activation_is_narrow_and_preserves_component_goldens() {
        let args = Parse::try_parse_from(["test", "--snapshot", "/native", "--native-lib", "/library",
            "--exlr8-manifest", "up1", "--split-device", "1",
            "--peers", "a:1,b:1,c:1,d:1", "--attention-placement", "context", "--rtx-expert-layers", "0"])
            .unwrap().engine;
        for manifest in ["up1", "bit325"] {
            let mut candidate = args.clone();
            candidate.exlr8_manifest = Some(manifest.into());
            assert!(native_activation(&candidate, 3, 78, true).is_ok());
            for mode in ["auto", "heads", "layers"] {
                candidate.attention_placement = mode.into();
                assert!(native_activation(&candidate, 3, 78, true).is_ok());
                assert!(native_activation(&candidate, 3, 78, false).is_ok());
            }
        }
        for mode in ["heads", "auto"] {
            let mut one = args.clone();
            one.split_device = None;
            one.attention_placement = mode.into();
            assert!(native_activation(&one, 3, 78, true).is_ok());
            assert!(native_activation(&one, 3, 78, false).is_ok());
        }
        let mut one_layers = args.clone();
        one_layers.split_device = None;
        one_layers.attention_placement = "layers".into();
        assert!(native_activation(&one_layers, 3, 78, true).is_err());
        for ranks in 1..=8 {
            let mut candidate = args.clone();
            candidate.peers = Some((0..ranks).map(|rank| format!("worker{rank}:1")).collect::<Vec<_>>().join(","));
            assert!(native_activation(&candidate, 3, 78, true).is_ok(), "TP{ranks}");
        }
        let mut drafting = args.clone();
        drafting.draft = Some("/draft".into());
        assert!(native_activation(&drafting, 3, 78, true).is_ok());
        let mut onboard = args.clone();
        onboard.rtx_expert_layers = cuteafd_loader_placement::placement::OnboardSetting::Layers(1);
        assert!(native_activation(&onboard, 3, 78, true).is_ok());
        for bad in 0..8 {
            let mut candidate = args.clone();
            match bad {
                0 => candidate.exlr8_manifest = Some("home".into()),
                1 => candidate.split_device = None,
                2 => candidate.split_device = Some(0),
                3 => candidate.peers = Some("a:1,b:1,c:1,d:1,e:1,f:1,g:1,h:1,i:1".into()),
                4 => candidate.layers = Some(4),
                5 => candidate.attention_placement = "invalid".into(),
                6 => candidate.exlr8_manifest = None,
                _ => candidate.skip_routed_experts = true,
            }
            assert!(native_activation(&candidate, 3, 78, true).is_err(), "case {bad}");
        }
        let mut component = args;
        component.split_device = None;
        component.layers = Some(4);
        assert!(native_activation(&component, 3, 78, false).is_ok());
        assert!(native_activation(&component, 3, 78, true).is_err());

    }

    #[test]
    fn expert_usage_defaults_on_and_explicit_off_or_skip_disables() {
        for (flag, requested) in [(None, true), (Some("--expert-usage"), true),
            (Some("--expert-usage=true"), true), (Some("--expert-usage=false"), false)] {
            for skip in [false, true] {
                let mut argv = vec!["test", "--snapshot", "/checkpoint", "--native-lib", "/native"];
                argv.extend(flag);
                if skip { argv.push("--skip-routed-experts"); }
                let args = Parse::try_parse_from(argv).unwrap().engine;
                assert_eq!(args.expert_usage, requested);
                assert_eq!(args.expert_usage_reader.configure(args.expert_usage,
                    args.skip_routed_experts).unwrap(), requested && !skip);
            }
        }
        assert!(Parse::try_parse_from(["test", "--snapshot", "/checkpoint", "--native-lib", "/native",
            "--expert-usage=invalid"]).is_err());
    }

    #[test]
    fn drafter_defaults_are_checkpoint_bf16_with_independent_capacities() {
        let parsed = Parse::try_parse_from(["test", "--snapshot", "/checkpoint", "--native-lib", "/native"])
            .unwrap().engine;
        assert_eq!(parsed.draft_fp8, None);
        assert_eq!(parsed.draft_sequences, 16);
        assert_eq!(parsed.draft_context_slots.unwrap_or(20.max(parsed.draft_sequences)), 20);
    }

    #[test]
    fn attention_plan_override_is_permanent_and_validated_against_numerical_domain() {
        let parsed = Parse::try_parse_from(["test", "--snapshot", "/checkpoint", "--native-lib", "/native",
            "--attention-plan-rows", "8"]).unwrap().engine;
        assert_eq!(parsed.attention_plan_rows, Some(8));
        for value in ["0", "65"] {
            let parsed = Parse::try_parse_from(["test", "--snapshot", "/checkpoint", "--native-lib", "/native",
                "--attention-plan-rows", value]).unwrap().engine;
            assert!(cuteafd_core::coordinator_programs::AttentionReductionPlan::new(
                engine::DECODE_ROWS, None, parsed.attention_plan_rows).is_err());
        }
    }

    #[test]
    fn explicit_fp8_option_and_context_batch_limits_are_forwarded() {
        for (value, expected) in [("true", true), ("false", false)] {
            let parsed = Parse::try_parse_from(["test", "--snapshot", "/checkpoint", "--native-lib", "/native",
                "--draft-fp8", value, "--draft-context-slots", "20", "--draft-sequences", "16"])
                .unwrap().engine;
            assert_eq!(parsed.draft_fp8, Some(expected));
            assert_eq!((parsed.draft_context_slots, parsed.draft_sequences), (Some(20), 16));
        }
        assert!(Parse::try_parse_from(["test", "--snapshot", "/checkpoint", "--native-lib", "/native",
            "--draft-fp8", "auto"]).is_err());
    }
}

#[derive(Debug, clap::Args)]
pub struct GoldenArgs {
    #[command(flatten)]
    pub engine: EngineArgs,
    /// Directory with tokens.bin, layerNN.bin and logits.bin from
    /// python/reference/families/glm5/golden.py.
    #[arg(long)]
    pub golden: PathBuf,
    /// Write each prefill layer's BF16 residual rows as layerNN.bin for --golden comparisons.
    #[arg(long)]
    pub layer_dump: Option<PathBuf>,
    /// Prefill only the first N tokens, then feed the rest through decode
    /// steps of --step-rows rows (teacher-forced), comparing their rows.
    #[arg(long)]
    pub prefill: Option<usize>,
    #[arg(long, default_value_t = 1)]
    pub step_rows: usize,
    /// Compare only logits during decode (decode then runs its captured graphs).
    #[arg(long)]
    pub no_layer_compare: bool,
    /// With --draft: after the prefill, decode N greedy tokens one row per
    /// step, drafting before each, and report how many drafts the target
    /// reproduced (without it, drafts are scored against tokens.bin).
    #[arg(long)]
    pub generate: Option<usize>,
    /// With --draft: run only the drafter on the golden taps and compare with
    /// python/reference/families/glm5/dflash2/reference.py's output directory.
    #[arg(long)]
    pub draft_oracle: Option<PathBuf>,
    /// With --draft: replay the drafter alone on the golden taps, drafting
    /// after every token from this position on, BF16 and FP8 (acceptance
    /// against the text and the golden greedy picks, draft time).
    #[arg(long)]
    pub draft_replay: Option<usize>,
    /// Teacher-force this many copies of the sequence together (prefilled to
    /// staggered lengths), --step-rows rows each per step, and compare every
    /// copy's logits with the golden logits.
    #[arg(long)]
    pub sequences: Option<usize>,
    /// Compare packed short prompts with standalone passes, including every live cache byte.
    #[arg(long)]
    pub packed_check: Option<usize>,
    /// Score every prefill row's logits against the golden (mean NLL, top-1,
    /// KL); the prefill runs without layer downloads (Spark lanes).
    #[arg(long)]
    pub nll: bool,
    /// With --nll: write tokens.bin and every row's logits.bin (F32) to
    /// this directory for same-engine build or core-view comparisons.
    #[arg(long)]
    pub save_logits: Option<PathBuf>,
    /// Time this many prefills of --bench-prefill-tokens tokens (the golden
    /// prompt repeated, in chunks of the prefill capacity) on fresh sequences.
    #[arg(long, default_value_t = 0)]
    pub bench_prefill: usize,
    #[arg(long, default_value_t = 4096)]
    pub bench_prefill_tokens: usize,
    /// Time teacher-forced verify steps of 1, 2, 4, ... up to N rows of one
    /// sequence after --prefill tokens (default 512) of the golden prompt
    /// (median of 7 after 2 warm-ups; the sequence rewinds between steps),
    /// and with --draft the drafter step for 1, 2, 4, ... sequences.
    #[arg(long)]
    pub bench_verify: Option<usize>,
    /// With --bench-verify: time only these row counts (comma-separated).
    #[arg(long, value_delimiter = ',')]
    pub bench_rows: Vec<usize>,
    /// With --bench-verify and --draft: time only these sequence counts.
    #[arg(long, value_delimiter = ',')]
    pub bench_sequences: Vec<usize>,
    /// With --bench-verify: write each row count's last logits (F32) and,
    /// with --draft, each sequence count's drafts to this directory (A/B
    /// numerics checks between builds).
    #[arg(long)]
    pub bench_dump: Option<PathBuf>,
    /// Row-width invariance after --prefill tokens (default 512): verify the same
    /// teacher-forced rows at each of these widths (comma-separated; 1 runs first and
    /// again last as a determinism check), rewinding between widths, and compare every
    /// shared row's per-layer residual and logits bitwise against width 1's. Reports the
    /// first layer that differs for each (width, row). Layer downloads run the steps
    /// uncaptured, on the same kernels.
    #[arg(long, value_delimiter = ',')]
    pub width_invariance: Vec<usize>,
    /// With --bench-verify: prefill this many tokens (the golden prompt
    /// repeated) instead of --prefill, for long-context step costs.
    #[arg(long)]
    pub bench_context: Option<usize>,
    /// Prefix-cache restore check at token P: prefill the first P tokens (of --prefill, default
    /// all), fork their pages into a second sequence (shared full pages, the copied tail page),
    /// continue both (prefill in --prefill-chunk rows, then --resume-decode greedy steps) and
    /// compare every layer's rows, the logits and the paged rows byte for byte.
    #[arg(long)]
    pub resume_at: Option<usize>,
    /// Prefill chunk rows of --resume-at (default the engine's prefill rows).
    #[arg(long)]
    pub prefill_chunk: Option<usize>,
    #[arg(long, default_value_t = 4)]
    pub resume_decode: usize,
    /// With --resume-at: prefill the second sequence cold on its own pages instead of
    /// restoring it (the floor: what the kernels themselves vary).
    #[arg(long, hide = true)]
    pub resume_cold: bool,
    /// --resume-at attempts on fresh sequences (all must be byte-identical).
    #[arg(long, default_value_t = 1)]
    pub resume_repeat: usize,
    /// Token I/O gate after the golden prompt (--prefill tokens of it), then
    /// stop: the resident embedding table against the shard, device against
    /// host greedy selection over this many decode steps, device against host sampling.
    #[arg(long)]
    pub token_check: Option<usize>,
}

/// The checkpoint and native library, opened on the calling thread.
pub struct Opened {
    pub snapshot: PathBuf,
    pub view: cuteafd_loader_placement::plan::checkpoint::CheckpointView,
    pub catalog: cuteafd_loader_placement::OfficialV41Catalog,
    /// An EXLR8 checkpoint: its own dense records run natively.
    pub native: bool,
    pub cfg: GlmDsaConfig,
    pub library: std::sync::Arc<NativeLibrary>,
    startup_audit: std::cell::RefCell<Option<cuteafd_ffi::memory_ledger::AllocationAudit>>,
}

pub fn validate_selected_attention(view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
    cfg: &GlmDsaConfig) -> Result<()> {
    if let Some(ml4) = cfg.variant.ml4() {
        let checkpoint = cuteafd_loader_placement::plan::Checkpoint::open_view_for_role(view,
            "Mistral Large 4 selected attention", |name| name.contains(".attention.wq.")
                || name.contains(".attention.wo."))?;
        cuteafd_loader_glm5::families::mistral_large4::attention::validate(&checkpoint, ml4)?;
    } else {
        let checkpoint = cuteafd_loader_placement::plan::Checkpoint::inventory_view(view)?;
        cuteafd_loader_glm5::families::glm5::core::validate_native_attention(cfg, &checkpoint)?;
    }
    Ok(())
}

pub fn open(args: &EngineArgs) -> Result<Opened> {
    let startup_audit = crate::shared::inventory::startup_probe_enabled()
        .then(cuteafd_ffi::memory_ledger::AllocationAudit::begin);
    let view = args.attention.selected_view.clone().map(Ok)
        .unwrap_or_else(|| args.attention.select(&args.snapshot))?;
    args.attention.validate_view(&view)?;
    let mut catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(&view, cuteafd_loader_glm5::FAMILIES)?;
    let _fam = {
        let _inv = catalog.inventory()?;
        cuteafd_loader_glm5::FAMILIES.iter().copied().find(|f| f.detect(&_inv)).context("catalog family")?
    };
    let draft_ownership = cuteafd_loader_plan::plan::expert_catalog::bundled_dspark_ownership_with_family(&catalog, _fam, args.dspark)?;
    cuteafd_loader_plan::plan::expert_catalog::select_catalog_draft_with_family(&mut catalog, _fam, draft_ownership)?;
    cuteafd_core::set_expert_geometry(catalog.routed_experts().geometry()?)
        .map_err(|g| anyhow::anyhow!("geometry already {g:?}"))?;
    let cfg = GlmDsaConfig::from_hf(&view.config()?)?;
    let record = check_records(args, &cfg)?;
    let native = catalog.format() == cuteafd_loader_placement::plan::checkpoint::CheckpointFormat::Exlr8;
    check_native_record(record, native)?;
    let cfg = cfg.with_kv_cache(record);
    if !native { check_view_record_writer(&cfg, &view)?; }
    validate_selected_attention(&view, &cfg)?;
    crate::cli::publish_core_view(&view);
    cuteafd_bench::context::set_family(cfg.family_id());
    if native {
        ensure!(args.exlr8_manifest.is_some(), "native EXLR8 requires --exlr8-manifest");
        native_activation(args, cfg.first_moe_layer, cfg.layers, false)?;
    } else {
        ensure!(args.exlr8_manifest.is_none()
            && args.exlr8_prefill_activations == Exlr8PrefillActivations::A16,
            "EXLR8 options require a native EXLR8 checkpoint");
    }
    if args.dspark {
        dflash::check_view_target_head(&view, cfg.head(), cfg.hidden, cfg.vocab_size, false)?;
    }
    if let Some(snapshot) = &args.draft {
        // A native EXLR8 target lends its row-FP8 head through a launcher.
        if !native { dflash::check_view_target_head(&view, cfg.head(), cfg.hidden, cfg.vocab_size, false)?; }
        dflash::check_checkpoint(snapshot, args.draft_fp8, args.draft_context_slots, args.draft_sequences)?;
    }
    let library = std::sync::Arc::new(unsafe { NativeLibrary::load(&args.native_lib) }?);
    library.cuda_set_device(args.device)?;
    let opened = Opened { snapshot: args.snapshot.clone(), view, catalog, native, cfg, library,
        startup_audit: std::cell::RefCell::new(startup_audit) };
    opened.startup_probe(&std::iter::once(args.device).chain(args.split_device).collect::<Vec<_>>(),
        "glm/open", None, false)?;
    Ok(opened)
}

struct ResolvedEngineArgs {
    args: EngineArgs,
    context: cuteafd_loader_placement::placement::planner::Context,
    fp8_prefill: cuteafd_loader_plan::plan::fp8_prefill::Policy,
}

impl ResolvedEngineArgs {
    fn new(args: &EngineArgs) -> Result<Self> {
        ensure!(
            args.decode_graph_buckets != crate::shared::decode_graph::DecodeGraphBuckets::On
                || args.decode_graphs,
            "glm5: --decode-graph-buckets on requires --decode-graphs true"
        );
        let verify_rows = args.resolved_decode_rows();
        ensure!(
            (1..=engine::WIDE_DECODE_ROWS).contains(&verify_rows),
            "glm5: --decode-rows {verify_rows} must be in 1..={}",
            engine::WIDE_DECODE_ROWS
        );
        let fp8_prefill = cuteafd_loader_plan::plan::fp8_prefill::Policy::from_env().map_err(anyhow::Error::msg)?;
        let requested_context = (args.max_context > 0).then_some(args.max_context as u64);
        let mut resolved = args.clone();
        resolve_prefill(&mut resolved)?;
        resolved.max_context = crate::shared::context::checkpoint_context(
            &args.snapshot, &args.manifest, "glm5", args.max_context)?;
        Ok(Self { context: cuteafd_loader_placement::placement::planner::Context::resolve(resolved.max_context as u64, requested_context), args: resolved, fp8_prefill })
    }
}

fn check_decode_graph_buckets_graph_prereqs(
    family: &str,
    mode: crate::shared::decode_graph::DecodeGraphBuckets,
    decode_graphs_arg: bool,
    selection_dump_active: bool,
    loaded_layers: usize,
    total_layers: usize,
    has_graph_reserve: bool,
) -> Result<()> {
    if mode != crate::shared::decode_graph::DecodeGraphBuckets::On || !decode_graphs_arg {
        return Ok(());
    }
    let mut reasons = Vec::new();
    if selection_dump_active {
        reasons.push(format!("selection dump active ({})", crate::shared::selection_dump::ENV_DIR));
    }
    if loaded_layers != total_layers {
        reasons.push(format!("partial layer load ({loaded_layers}/{total_layers} layers loaded)"));
    }
    if !has_graph_reserve {
        reasons.push("no decode graph reserve admitted".to_string());
    }
    ensure!(
        reasons.is_empty(),
        "{family}: --decode-graph-buckets on cannot activate because decode graphs are disabled: {}",
        reasons.join("; ")
    );
    Ok(())
}

/// Resolve one coordinator rank's graph reserve for the bucket mode startup
/// resolved (`active`). Admission budgeted the mode `requested` plans to
/// (`glm_buckets`, pinned to the engine resolver by
/// `planned_bucket_mode_agrees_with_engine_resolver`). If startup resolved a
/// mode whose working set is larger (for example `auto` falling back to
/// exact-row graphs because a `*_live` program/ABI or threshold check failed),
/// fail closed before any graph bank attaches, naming both byte counts and the
/// `DECODE_GRAPH_BUCKETS=off` escape hatch (unless an explicit
/// `GPU_GRAPH_RESERVE` override already covers that rank). A smaller resolved
/// set is charged as resolved and logged.
pub fn attach_reserve(
    family: cuteafd_loader_glm5::serving_capacity::glm_graphs::GlmPrewarmFamily,
    ranks: usize,
    rank: usize,
    eligibility: cuteafd_loader_glm5::serving_capacity::glm_graphs::GlmBucketEligibility,
    requested: crate::shared::decode_graph::DecodeGraphBuckets,
    active: bool,
) -> Result<cuteafd_loader_placement::placement::graph_reserve::Resolved> {
    attach_reserve_with_resolver(
        family,
        rank,
        eligibility,
        requested,
        active,
        |buckets| cuteafd_loader_glm5::serving_capacity::glm_graphs::glm_current_for_rows(
            family, ranks, rank, eligibility.decode_rows, eligibility.decode_graphs, buckets,
        ),
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn attach_reserve_with_overrides(
    override_text: Option<&str>,
    extra_text: Option<&str>,
    cap_text: Option<&str>,
    family: cuteafd_loader_glm5::serving_capacity::glm_graphs::GlmPrewarmFamily,
    ranks: usize,
    rank: usize,
    eligibility: cuteafd_loader_glm5::serving_capacity::glm_graphs::GlmBucketEligibility,
    requested: crate::shared::decode_graph::DecodeGraphBuckets,
    active: bool,
) -> Result<cuteafd_loader_placement::placement::graph_reserve::Resolved> {
    attach_reserve_with_resolver(
        family,
        rank,
        eligibility,
        requested,
        active,
        |buckets| cuteafd_loader_glm5::serving_capacity::glm_graphs::glm_resolve_for_rows(
            override_text, extra_text, cap_text, family, ranks, rank,
            eligibility.decode_rows, eligibility.decode_graphs, buckets,
        ),
    )
}

fn attach_reserve_with_resolver(
    family: cuteafd_loader_glm5::serving_capacity::glm_graphs::GlmPrewarmFamily,
    rank: usize,
    eligibility: cuteafd_loader_glm5::serving_capacity::glm_graphs::GlmBucketEligibility,
    requested: crate::shared::decode_graph::DecodeGraphBuckets,
    active: bool,
    resolve: impl Fn(bool) -> std::result::Result<
        cuteafd_loader_placement::placement::graph_reserve::Resolved,
        cuteafd_loader_placement::placement::graph_reserve::Error,
    >,
) -> Result<cuteafd_loader_placement::placement::graph_reserve::Resolved> {
    let planned = cuteafd_loader_glm5::serving_capacity::glm_graphs::glm_buckets(requested.into(), eligibility)
        .map_err(anyhow::Error::msg)?;
    let policy = resolve(active).map_err(anyhow::Error::msg)?;
    if planned != active {
        let admitted = resolve(planned).map_err(anyhow::Error::msg)?;
        check_attach_reserve_fit(family, rank, requested, planned, active, admitted, policy)?;
    }
    Ok(policy)
}

fn check_attach_reserve_fit(
    family: cuteafd_loader_glm5::serving_capacity::glm_graphs::GlmPrewarmFamily,
    rank: usize,
    requested: crate::shared::decode_graph::DecodeGraphBuckets,
    planned: bool,
    active: bool,
    admitted: cuteafd_loader_placement::placement::graph_reserve::Resolved,
    policy: cuteafd_loader_placement::placement::graph_reserve::Resolved,
) -> Result<()> {
    let mode = |buckets| if buckets { "bucketed" } else { "exact-row" };
    ensure!(
        policy.bytes <= admitted.bytes,
        "{} GPU {rank}: decode graph buckets ({requested:?}) resolved {} graphs needing a {} byte \
         reserve, but admission budgeted the {} reserve of {} bytes; set DECODE_GRAPH_BUCKETS=off \
         to admit exact-row graphs, set an explicit GPU_GRAPH_RESERVE covering exact-row graphs, \
         or load a build exporting every {} *_live program and ABI symbol",
        family.name(),
        mode(active),
        policy.bytes,
        mode(planned),
        admitted.bytes,
        family.name(),
    );
    tracing::warn!(
        family = family.name(),
        ?requested,
        planned,
        active,
        rank,
        admitted_bytes = admitted.bytes,
        charged_bytes = policy.bytes,
        "GLM decode graph buckets resolved unlike admission planned; charging the resolved reserve (fits admission)"
    );
    Ok(())
}

impl Opened {
    fn startup_probe(&self, devices: &[i32], stage: &str,
        census: Option<&crate::shared::memory::receipts::Census>, finish: bool) -> Result<()> {
        use crate::shared::inventory::{startup_probe, StartupEvidence};
        if !crate::shared::inventory::startup_probe_enabled() { return Ok(()); }
        if finish {
            let history = self.startup_audit.borrow_mut().take().map(|audit| audit.finish());
            startup_probe(&self.library, devices, stage,
                StartupEvidence { audit: None, history: history.as_ref(), census })
        } else {
            let audit = self.startup_audit.borrow();
            startup_probe(&self.library, devices, stage,
                StartupEvidence { audit: audit.as_ref(), history: None, census })
        }
    }

    /// Builds the engine (and the Spark transport when peers are given) and
    /// hands them to `body`.
    pub fn with_engine<T>(&self, args: &EngineArgs,
        body: impl FnOnce(&engine::GlmEngine<'_>, Option<&mut SparkLink<'_>>, &tokio::runtime::Runtime) -> Result<T>)
        -> Result<T> {
        self.with_resolved_engine(&ResolvedEngineArgs::new(args)?, body)
    }

    fn with_resolved_engine<T>(&self, resolved: &ResolvedEngineArgs,
        body: impl FnOnce(&engine::GlmEngine<'_>, Option<&mut SparkLink<'_>>, &tokio::runtime::Runtime) -> Result<T>)
        -> Result<T> {
        self.with_resolved_engine_media(resolved, Default::default(), None, (None, 0), body)
    }
    fn with_resolved_engine_media<T>(&self, resolved: &ResolvedEngineArgs,
        media: crate::shared::experts::rtx::dense::Records,
        serving: Option<(&crate::shared::prefix::PrefixArgs, usize)>,
        media_owners: (Option<(i32, u64, u64)>, u64),
        body: impl FnOnce(&engine::GlmEngine<'_>, Option<&mut SparkLink<'_>>, &tokio::runtime::Runtime) -> Result<T>) -> Result<T> {
        let ResolvedEngineArgs { args, context: serving_context, fp8_prefill } = resolved;
        cuteafd_loader_plan::plan::fp8_prefill::validate_glm_groups(fp8_prefill, self.cfg.variant.ml4().is_some())
            .map_err(anyhow::Error::msg)?;
        let expert_usage = args.expert_usage_reader.configure(args.expert_usage, args.skip_routed_experts)
            .map_err(anyhow::Error::msg)?;
        let native = self.native;
        let dense_catalog = &self.catalog;
        ensure!(!args.skip_routed_experts || args.peers.is_none(),
            "--skip-routed-experts is a coordinator-only diagnostic; do not pass --peers");
        let provisional_drafter = args.draft.as_deref().map(dflash::DflashConfig::read).transpose()?;
        if let Some(cfg) = &provisional_drafter {
            ensure!(cfg.hidden == self.cfg.hidden && cfg.vocab == self.cfg.vocab_size
                && cfg.taps.iter().all(|&l| l < self.cfg.layers), "the DFlash2 drafter does not fit this target");
        }
        // The bundled mtp_dspark drafts its whole block (anchor-as-first).
        let ml4_draft = if args.dspark {
            let slots = args.draft_context_slots.unwrap_or(20.max(args.draft_sequences));
            let sms = self.library.sm_count()? as usize;
            let cache_format = cuteafd_core::MlaKvLayout::ml4_draft(Some(args.draft_kv_cache))?;
            Some(if args.tp2_dflash {
                Ml4DraftLayout::Tp2(Box::new(cuteafd_loader_glm5::placement::families::glm5::ml4_tp2_draft_layouts(
                    &args.snapshot, slots, args.draft_sequences, args.max_context, sms, cache_format)?))
            } else {
                Ml4DraftLayout::Whole(cuteafd_loader_glm5::placement::families::glm5::ml4_draft_layout(
                    &args.snapshot, slots, args.draft_sequences, args.max_context, sms, cache_format)?)
            })
        } else { None };
        let draft_width = provisional_drafter.as_ref().map(|cfg| cfg.drafts())
            .or(ml4_draft.as_ref().map(|layout| layout.lead().capacity().block_rows / layout.lead().capacity().max_batch_sequences));
        let attention_plan = cuteafd_core::coordinator_programs::AttentionReductionPlan::new(
            engine::DECODE_ROWS, draft_width, args.attention_plan_rows)?;
        let legacy_manifest = args.manifest.with_file_name("DSV4_PROGRAMS.json");
        let manifest_path = if !args.manifest.exists()
            && args.manifest.file_name() == Some("PROGRAMS.json".as_ref()) && legacy_manifest.exists() {
            &legacy_manifest
        } else { &args.manifest };
        let launch = select_launch(args, &self.cfg, manifest_path)?;
        let manifest = launch.manifest();
        // GLM 5.3's own programs (`glm_*`, and the head split's `glm2_*`), sampled as the runtime
        // inventory; the image's other families are never launched here.
        // Mistral Large 4 runs its own `ml4_*` programs (whole attention on each GPU).
        let selected = cuteafd_core::coordinator_programs::CoordinatorPrograms { family: self.cfg.program_family(),
            split_family: args.split_device.and(self.cfg.split_program_family()) };
        let programs = self.library.programs()?.for_launch(&launch, Some(attention_plan), |name| selected.contains(name))?;
        programs.capacities().require_context("glm5", args.max_context)?;
        if ml4_draft.is_some() {
            cuteafd_ffi::mla_draft::Ml4ContextProjection::validate(&programs)?;
        }
        let stream_owner = std::rc::Rc::new(crate::shared::memory::device::Stream::new(
            crate::shared::memory::device::Device { library: &self.library, id: args.device })?);
        let stream = stream_owner.raw;
        // The head split's second GPU and its stream (load kernels, then the engine's).
        // A head split needs its share's programs (`glm2`) in this build.
        let split_device = match args.split_device {
            // Mistral Large 4 pairs GPUs as whole-layer owners without its share programs.
            Some(device) if !self.cfg.variant.is_glm() => Some(device),
            Some(device) if programs.spec("glm2_o_m64").is_ok() => Some(device),
            Some(device) => {
                tracing::info!(device, "no head-split programs (glm2) in this build; serving from --device alone");
                None
            }
            None => None,
        };
        let split_device = crate::shared::peer_split::probed_device(&self.library, args.device, split_device)?;
        ensure!(!native || args.split_device.is_none() || split_device.is_some(),
            "EXLR8 two-coordinator execution cannot fall back to one GPU");
        let peer_stream_owner = match split_device {
            Some(device) => {
                ensure!(device != args.device, "--split-device must differ from --device");
                self.library.cuda_enable_peer(device)?;
                self.library.cuda_set_device(device)?;
                let peer_enabled = self.library.cuda_enable_peer(args.device);
                self.library.cuda_set_device(args.device)?;
                peer_enabled?;
                let owner = std::rc::Rc::new(crate::shared::memory::device::Stream::new(
                    crate::shared::memory::device::Device { library: &self.library, id: device })?);
                Some((device, owner))
            }
            None => None,
        };
        let peer_stream = peer_stream_owner.as_ref().map(|(device, owner)| (*device, owner.raw));
        let devices: Vec<_> = std::iter::once(args.device).chain(split_device).collect();
        ensure!(!args.tp2_dflash || (split_device.is_some() && (args.draft.is_some() || args.dspark)),
            "TP2 DFlash requires --split-device and a DFlash2 (--draft) or ML4 mtp_dspark (--dspark) drafter");
        cuteafd_bench::context::set_resolved("tp2-dflash", if args.tp2_dflash { "on" } else { "off" });
        self.startup_probe(&devices, "glm/streams-before-programs", None, false)?;
        use cuteafd_loader_glm5::families::glm5::DensePrograms;
        let dense_programs = if native { DensePrograms::Exlr8 } else { DensePrograms::Fp8 };
        let layers = args.layers.unwrap_or(self.cfg.layers).min(self.cfg.layers);
        let verify_rows = args.resolved_decode_rows();
        let decode_rows = args.program_decode_rows();
        let wide_decode = decode_rows > engine::DECODE_ROWS;
        let requested = cuteafd_loader_placement::placement::attention::parse(&args.attention_placement)
            .map_err(anyhow::Error::msg)?;
        let context = if devices.len() == 2 && !matches!(requested,
            Some(cuteafd_loader_placement::placement::AttentionPlacement::Heads | cuteafd_loader_placement::placement::AttentionPlacement::Layers)) {
            let sms = devices.iter().map(|&device| crate::shared::peer_split::on_device(
                &self.library, device, || self.library.sm_count())).collect::<Result<Vec<_>>>()?;
            cuteafd_loader_glm5::placement::families::glm5::manifest_context_for_cards_rows(
                &self.cfg, manifest, &sms, attention_plan, decode_rows as u64)?
        } else { None };
        let requested = cuteafd_loader_glm5::placement::families::glm5::resolve_context_attention(
            &self.cfg, requested, devices.len(), context.is_some(), !native)?;
        ensure!(requested != Some(cuteafd_loader_placement::placement::AttentionPlacement::Layers) || devices.len() == 2,
            "GLM layers attention requires two coordinator GPUs");
        let owners = (requested == Some(cuteafd_loader_placement::placement::AttentionPlacement::Layers))
            .then(|| cuteafd_loader_glm5::placement::families::glm5::attention_owners(&self.cfg, layers)).transpose()?;
        let whole_mla = owners.as_ref().map(|owners| owners.iter().enumerate()
            .map(|(layer, &rank)| (layer, usize::from(rank))).collect()).unwrap_or_default();
        let native_records = native.then(|| cuteafd_loader_placement::plan::exlr8::dense::DenseRecord::inventory(&self.snapshot)).transpose()?;
        let native_dense_records = if native {
            (0..devices.len()).map(|rank| cuteafd_loader_placement::plan::exlr8::dense::requests::NativeDenseRecords::new(
                &self.snapshot, layers, devices.len(), rank, &whole_mla))
                .collect::<Result<Vec<_>>>()?
        } else { Vec::new() };
        let native_selected = if let Some(records) = &native_records {
            let config = serde_json::from_slice(&std::fs::read(self.snapshot.join("config.json"))?)?;
            let selection = cuteafd_loader_placement::plan::exlr8::dense::DenseSelection::from_hf(&config)?;
            let plans = native_dense_records.iter().map(|rank| rank.plan.clone()).collect::<Vec<_>>();
            cuteafd_loader_placement::plan::exlr8::dense::programs::resolve_activations(manifest, &config,
                records, layers, &plans, Some(args.exlr8_prefill_activations), Exlr8PrefillActivations::default())?;
            native_dense_records.iter().map(|rank| cuteafd_loader_placement::plan::exlr8::dense::programs::select(
                &programs, manifest, &selection, records, layers, &rank.plan,
                args.exlr8_prefill_activations == Exlr8PrefillActivations::A8)).collect::<Result<Vec<_>>>()?
        } else { Vec::new() };
        let mut native_load: std::collections::BTreeSet<String> = native_selected.iter().flatten().cloned().collect();
        if native {
            native_load.extend(cuteafd_loader_placement::plan::exlr8::dense::programs::vocabulary(
                &programs, self.cfg.hidden, self.cfg.vocab_size)?);
        }
        // Preserve native primitive split stages, but load only selected base dense
        // backbone geometry and the separately owned vocabulary; optional `*_live`
        // decode twins are validated and loaded per-rank during bucket admission.
        let inventory = crate::shared::inventory::RuntimeInventory::measure(&self.library, &devices, crate::shared::inventory::InventoryPhase::PreWeight, |_| {
            let (loaded, skipped) = programs.load_matching(|name| !name.ends_with("_live")
                && (wide_decode || !engine::is_wide_decode_program(name))
                && (selected.contains(name)
                || (native && (native_load.contains(name) || dense_programs.stage(name, true)
                    || (cuteafd_core::coordinator_programs::program_namespace(name) == Some("exlr8")
                        && !name.starts_with("exlr8_dense_"))))))?;
            tracing::info!(loaded, skipped, "GLM programs loaded");
            // Each layer kind's record size, then every export selected for a record other than FP8.
            // Which of those run depends on the placement and core view: GLM 5.3's original MC core
            // uses `producer_bf16`, and its K6, K8 and fp8-compact cores use `stage_rank_pack`.
            for kind in self.cfg.attention_kinds() {
                let layer = (0..self.cfg.layers).find(|&layer| self.cfg.attention_kind(layer) == *kind)
                    .context("GLM layer kind")?;
                tracing::info!(record = %self.cfg.kv_cache, kind, record_bytes = self.cfg.record_bytes(layer),
                    "GLM MLA KV records");
            }
            let exports = manifest["programs"].as_array().into_iter().flatten()
                .filter_map(|program| program["export_name"].as_str()).collect::<Vec<_>>();
            tracing::info!(record = %self.cfg.kv_cache, ?exports, "GLM MLA KV programs selected (not proof they ran)");
            Ok(())
        })?;
        self.startup_probe(&devices, "glm/programs-before-weights", None, false)?;
        let mut draft_file = None;
        use cuteafd_loader_glm5::placement::families::glm5 as glm;
        use cuteafd_loader_placement::placement::planner::*;
        use glm::{admission::*, local_physical::*};
        let checkpoint = (!native).then(|| {
            let view = dense_catalog.selected_view().context("GLM dense catalog has no selected view")?;
            cuteafd_loader_plan::plan::files::open_coordinator_view_with_families(cuteafd_loader_glm5::FAMILIES, view, false, ml4_draft.is_some())
        }).transpose()?;
        // The EXLR8 checkpoint's own dense records, per coordinator rank.
        let mut native_plans = if native {
            (0..devices.len()).map(|rank| crate::shared::experts::exlr8::NativePlan::new(&self.snapshot,
                args.exlr8_manifest.as_deref().context("EXLR8 manifest")?,
                self.cfg.first_moe_layer, layers, &programs, cuteafd_ffi::exlr8::KernelFamily::Glm,
                devices.len(), rank))
                .collect::<Result<Vec<_>>>()?
        } else { Vec::new() };
        // Shared admission below charges native loader owners and the host tier together.
        let host_embedding = args.token_io.embed_placement == crate::shared::token_io::EmbedPlacement::Host;
        ensure!(!native || !host_embedding, "the EXLR8 row-FP8 embedding is device-resident (its owner holds the head too)");
        if let Some(checkpoint) = &checkpoint {
            if host_embedding { checkpoint.require_untied_embedding(self.cfg.embedding())?; }
        }
        let spark_bf16 = checkpoint.as_ref().is_some_and(|c| c.spark_input_is_bf16());
        // Native dense: decode plus every prefill lane's scratch and opt-in A8 records.
        let native_scratch = native_dense_records.iter().map(|owned|
            native_dense_layouts(&self.cfg, native_records.as_ref().context("native records")?, &owned.plan, args))
            .collect::<Result<Vec<_>>>()?;
        if !native_scratch.is_empty() {
            use cuteafd_loader_placement::{plan::exlr8::dense::DenseSelection, plan::exlr8::dense::scratch::LinearScratchLayout};
            let config = serde_json::from_slice(&std::fs::read(self.snapshot.join("config.json"))?)?;
            let selection = DenseSelection::from_hf(&config)?;
            let records = native_records.as_ref().context("native records")?;
            for (owned, layouts) in native_dense_records.iter().zip(&native_scratch) {
                for (layout, rows, a8) in [(&layouts[0], engine::DECODE_ROWS, false),
                    (&layouts[1], args.prefill_rows, args.exlr8_prefill_activations == Exlr8PrefillActivations::A8)] {
                    ensure!(layout.linear == LinearScratchLayout::from_manifest(manifest, &selection,
                        records, layers, &owned.plan, rows, a8)?, "admitted native scratch differs from exported route");
                }
            }
        }
        inventory.record("glm5", &inventory.gpus.iter().map(|gpu| gpu.free_bytes).collect::<Vec<_>>());
        let cards = devices.iter().map(|&device| crate::shared::peer_split::on_device(&self.library, device, || {
            let (_, physical) = self.library.cuda_allocatable_memory_info()?;
            Ok((physical as u64, cuteafd_ffi::coordinator_gpu_budget().map_or(physical as u64, |budget| budget.0)))
        })).collect::<Result<Vec<_>>>()?;
        let scratch = |decode| -> Result<_> {
            let lookup = |name: &str| programs.spec(name).ok().map(|p| p.scratch.get("scratch").copied().unwrap_or(0));
            let mut scratch = glm::step_scratch_rows(&self.cfg, devices.len() == 2, decode, decode_rows as u64, lookup)?;
            if owners.is_some() {
                scratch.programs = scratch.programs.max(
                    glm::step_scratch_rows(&self.cfg, false, decode, decode_rows as u64, lookup)?.programs);
            }
            Ok(scratch)
        };
        let push_policy = crate::shared::experts::rtx::push::PushPolicy::for_snapshot(&self.snapshot)?;
        let storage = match push_policy { crate::shared::experts::rtx::push::PushPolicy::Mount => LocalStorage::Mount,
            crate::shared::experts::rtx::push::PushPolicy::Required => LocalStorage::Push };
        let ml4_push = if storage == LocalStorage::Push && ml4_draft.is_some() {
            Some(checkpoint.as_ref().context("ML4 push needs target headers")?)
        } else { None };
        let draft_facts = match (&ml4_draft, args.draft.as_deref(), &provisional_drafter) {
            (Some(Ml4DraftLayout::Whole(layout)), _, _) => DraftFacts::ml4(layout, ml4_push)?,
            (Some(Ml4DraftLayout::Tp2(layouts)), _, _) => DraftFacts::ml4_tp2(layouts, ml4_push)?,
            (None, Some(snapshot), Some(draft)) => {
                let representation = cuteafd_loader_plan::draft_representation::GlmDraftRepresentation::from_fp8_option(args.draft_fp8);
                let capacity = cuteafd_loader_plan::draft_representation::GlmDraftCapacity::new(
                    args.draft_context_slots.unwrap_or(20.max(args.draft_sequences)), args.draft_sequences, draft.block)?;
                if args.tp2_dflash {
                    DraftFacts::gqa_tp2(snapshot, representation, capacity,
                        self.library.sm_count()? as usize, 0, args.dflash_kv()?, storage)?
                } else {
                    DraftFacts::gqa(snapshot, representation, capacity,
                        self.library.sm_count()? as usize, 0, args.dflash_kv()?, storage)?
                }
            }
            _ => DraftFacts::default(),
        };
        let spark_ranks = args.peers.as_deref().map_or(0, |p| p.split(',').count());
        // Every per-slot owner covers the waves in flight.
        let prefill_lanes = usize::from(args.prefill_waves);
        ensure!(owners.is_none() || prefill_lanes <= cuteafd_loader_placement::placement::LAYER_PIPELINE_MAX_LANES as usize,
            "layer-owned prefill lacks capacity for {prefill_lanes} waves");
        let core = checkpoint.as_ref().map(|checkpoint| -> Result<_> {
            let core = cuteafd_loader_glm5::families::glm5::core::CoreInventory::from_checkpoint(&self.cfg, checkpoint)?;
            if core.projections.is_empty() && core.native.is_empty() { return Ok(None); }
            // Draft rows the K6 target head scores per step: DFlash2's sequences x block, or
            // mtp_dspark's whole admitted block (the planner's drafter_admission rows).
            let draft_rows = match (args.draft.as_deref(), &ml4_draft) {
                (Some(snapshot), _) => Some({
                    let config = cuteafd_loader_placement::plan::checkpoint::read_json(&snapshot.join("config.json"))?;
                    let (_, block) = cuteafd_loader_plan::draft_representation::draft_geometry(&config)?;
                    args.draft_sequences.checked_mul(usize::try_from(block)?).context("GLM K6 draft head rows")?
                }),
                (None, Some(layout)) => Some(layout.lead().capacity().block_rows),
                (None, None) => None,
            };
            Ok(Some(cuteafd_loader_glm5::families::glm5::core::CoreCharges::from_package_rows(&self.cfg,
                &core, layers, devices.len(), owners.as_deref(), decode_rows, args.prefill_rows, prefill_lanes,
                draft_rows, manifest)?))
        }).transpose()?.flatten();
        // Context/program and graph bytes come from maintained recipe figures.
        let exchange_f32 = glm::local_exchange_f32()?;
        let onboard = args.rtx_expert_layers.resolve(self.catalog.routed_experts().routed_layers());
        let local = glm::select_local_inventory(&self.cfg, &self.catalog, manifest_path, layers, devices.len(),
            args.prefill_rows.max(decode_rows) as u64, prefill_lanes as u64, exchange_f32, onboard,
            args.skip_routed_experts, args.exlr8_manifest.as_deref()
                .map(|selected| (selected, args.exlr8_prefill_activations)))?;
        if let Some(local) = &local {
            let max_rows = args.prefill_rows.max(decode_rows);
            match local.format {
                glm::GlmLocalFormat::Exl3 => ensure!(crate::shared::experts::rtx::exl3::Exl3Tp2::workspace_bytes_for(
                    &local.package, self.cfg.hidden, max_rows, crate::shared::experts::exl3::execution::Exl3Prefill::A16)? as u64 == local.backend_workspace,
                    "GLM EXL3 planner/runtime backend workspace mismatch"),
                glm::GlmLocalFormat::Exlr8 => ensure!(
                    crate::shared::experts::rtx::exlr8::Exlr8RtxWeights::workspace_bytes_with_limit(
                        &programs, cuteafd_ffi::exlr8::KernelFamily::Glm, max_rows, local.unit_limit,
                        args.exlr8_prefill_activations)? as u64 == local.backend_workspace,
                    "GLM EXLR8 planner/runtime backend workspace mismatch"),
                glm::GlmLocalFormat::Nvfp4 { .. } => {
                    let tensors = self.catalog.fp8().context("NVFP4 tensors")?;
                    for rank in 0..2 {
                        let plan = crate::shared::experts::rtx::fp8moe::Fp8MoeTp2::plan(tensors, &local.package, &[tensors.shape().first_layer], rank, max_rows)?;
                        ensure!(plan.workspace_bytes as u64 == local.backend_workspace,
                            "GLM NVFP4 planner/runtime backend workspace mismatch");
                    }
                }
            }
        }
        let attention = requested.unwrap_or(if devices.len() == 2 {
            cuteafd_loader_placement::placement::AttentionPlacement::Context
        } else { cuteafd_loader_placement::placement::AttentionPlacement::Heads });
        let page_tokens = if attention == cuteafd_loader_placement::placement::AttentionPlacement::Context { 128 } else { 64 };
        let requested_pool = cuteafd_loader_placement::placement::PoolPolicy::normalize_request(Some(args.pool_tokens as u64));
        let card_bytes = cards.iter().map(|&(_, logical)| logical).collect::<Vec<_>>();
        let cache = if let Some(ml4) = self.cfg.variant.ml4() {
            cuteafd_loader_glm5::serving_capacity::mistral_large4_cache_geometry(ml4, self.cfg.kv_cache, 1)?
        } else { cuteafd_loader_glm5::serving_capacity::glm_cache_geometry(&self.cfg, layers, 1)? };
        let unit = cache.ranks[0].persistent_unit_bytes;
        let mut pool_facts = cuteafd_loader_placement::placement::PoolFacts::new(*serving_context,
            requested_pool, page_tokens);
        // Whole-layer attention splits the replicated record slope between the
        // cards; heads and context keep the whole latent pool on each.
        pool_facts.memory = if attention == cuteafd_loader_placement::placement::AttentionPlacement::Layers {
            vec![cuteafd_loader_placement::placement::PoolMemory { available_bytes: card_bytes.iter().sum(),
                bytes_per_unit: unit }]
        } else {
            card_bytes.iter().map(|&available_bytes|
                cuteafd_loader_placement::placement::PoolMemory { available_bytes, bytes_per_unit: unit }).collect()
        };
        let pool = cuteafd_loader_placement::placement::prepare_pool(pool_facts)?;
        let maximum_pages = pool.maximum_tokens().div_ceil(page_tokens);
        let prefill = PrefillShape { rows: args.prefill_rows as u64, waves: prefill_lanes as u64 };
        let operation = Operation::Serving;
        let target = if let Some(checkpoint) = &checkpoint {
            let embedding_homes = if host_embedding { vec![EmbeddingHome::HostPinned] }
                else if devices.len() == 2 { vec![EmbeddingHome::Device(0), EmbeddingHome::Device(1)] }
                else { vec![EmbeddingHome::Device(0)] };
            TargetFacts::checkpoint(checkpoint, layers, devices.len(), owners.as_deref(), true,
                &embedding_homes, core.as_ref(), storage)?
        } else {
            let config = serde_json::from_slice(&std::fs::read(self.snapshot.join("config.json"))?)?;
            let selection = cuteafd_loader_placement::plan::exlr8::dense::DenseSelection::from_hf(&config)?;
            let vocabulary = (0..devices.len()).map(|rank| crate::shared::token_io::native::VocabularyPlan::new(
                native_records.as_ref().context("native records")?, &selection, devices.len(), rank,
                self.cfg.hidden, self.cfg.vocab_size).map(|plan| plan.dense_plan().clone())).collect::<Result<Vec<_>>>()?;
            let shared = native_plans.iter().map(|plan| plan.residency().to_vec()).collect::<Vec<_>>();
            let workspace = cuteafd_loader_placement::plan::exlr8::shared_execution_workspace(manifest, cuteafd_ffi::exlr8::KernelFamily::Glm)?;
            TargetFacts::native(&selection, layers, native_records.as_deref().context("native records")?, &native_dense_records.iter().map(|owned| owned.plan.clone()).collect::<Vec<_>>(),
                &vocabulary, &shared, &native_scratch, &workspace, storage)?
        };
        let mut selected_target = target.clone();
        let native_load = target.native_load.clone();
        let physical = LocalPhysicalInput { layers: (self.cfg.first_moe_layer..layers).collect(),
            max_rows: args.prefill_rows.max(decode_rows), lanes: prefill_lanes, storage,
            route_checks: true, peer_diagnostics: cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics(),
            activations: args.exlr8_prefill_activations };
        let metadata = args.exlr8_manifest.as_deref().map(|selected|
            cuteafd_loader_placement::plan::exlr8::residency::MetadataInput::open(&self.snapshot, selected)).transpose()?;
        let source = local.as_ref().map(|local| LocalPhysicalSource::read(&self.cfg, &self.catalog, local,
            &physical, metadata.as_ref())).transpose()?;
        let host = cuteafd_loader_io::formats::mapped_preload::host_memory_before_process()?;
        let draft_mark_bytes = ml4_draft.as_ref().map(|layout| glm::draft_window_mark_bytes(layout.lead())).transpose()?.unwrap_or(0);
        // A mark carries the drafter's windows and, on BMS pages, the open page's staging (#419).
        let bms_marks = glm::bms_mark_segment(&self.cfg, layers);
        let mark_bytes = draft_mark_bytes + bms_marks.map_or(0, |segment| segment.bytes());
        let host_config = if devices.len() == 2 && attention == cuteafd_loader_placement::placement::AttentionPlacement::Heads { None }
            else { serving.map(|(prefix, concurrency)| prefix.resolve_host_config(cuteafd_engine::prefix::FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::of(self.cfg.kv_cache.is_bms(), true),
                page_rows: 64, pages: pool.maximum_tokens() as usize / 64,
                page_bytes: cache.ranks[0].persistent_unit_bytes as usize, mark_bytes, draft_bytes: 0,
                rule: cuteafd_engine::prefix::ReuseRule::EXACT, mark_store: cuteafd_engine::prefix::MarkStore::Arena,
                page_owners: if attention == cuteafd_loader_placement::placement::AttentionPlacement::Context {
                    cuteafd_engine::prefix::PageOwners::Parity } else { cuteafd_engine::prefix::PageOwners::Uniform }, draft_page_bytes: 0,
            }, args.max_context, concurrency)).transpose()?.flatten() };
        let mut additional = match metadata.as_ref() {
            Some(metadata) => retained_expert_metadata(&args.snapshot, &self.cfg, layers, devices.len(), metadata, maximum_pages)?,
            None => Vec::new(),
        };
        let mut blas = Vec::new();
        if let Some((device, weights, total)) = media_owners.0 {
            let rank = devices.iter().position(|&id| id == device).context("vision device absent from GLM placement")?;
            let location = Location::coordinator(rank as u8);
            blas.push(serving::BlasOwners { name: "GLM local vision".into(), process: "coordinator".into(),
                thread: "glm/blas/media".into(), location, gemm: true, lt: false,
                lifetime: Lifetime::RESIDENT, activation: Activation::always() });
            let owner = Allocation::buffer("glm.encoder.weights", location, weights,
                Lifetime::RESIDENT, cuteafd_core::memory_layout::Category::Weights, "bundled encoder weights");
            additional.push(Component::resident_weight(ResidentWeight::from_allocation(&owner,
                cuteafd_loader_placement::placement::ResidentWeights(weights)), ByteCurve::fixed(weights, maximum_pages)));
            additional.push(Component::allocation(owner, ByteCurve::fixed(weights, maximum_pages), false, maximum_pages));
            let scratch = total.checked_sub(weights).context("vision receipt smaller than weights")?;
            if scratch > 0 {
                let owner = Allocation::buffer("glm.encoder.scratch", location, scratch,
                    Lifetime::RESIDENT, cuteafd_core::memory_layout::Category::Workspace, "bundled encoder scratch");
                additional.push(Component::allocation(owner, ByteCurve::fixed(scratch, maximum_pages), false, maximum_pages));
            }
        }
        if media_owners.1 > 0 {
            let owner = Allocation::buffer("glm.media.cache", Location::HOST, media_owners.1,
                Lifetime::TARGET, cuteafd_core::memory_layout::Category::Embedding, "media embedding cache");
            additional.push(Component::allocation(owner, ByteCurve::fixed(media_owners.1, maximum_pages), false, maximum_pages));
        }
        if let Some(owner) = glm::bms_mark_owner(bms_marks, args.prefix_mark_slots, Lifetime::TARGET)? {
            let bytes = owner.bytes;
            additional.push(Component::allocation(owner, ByteCurve::fixed(bytes, maximum_pages), false, maximum_pages));
        }
        if serving.is_some() {
            use cuteafd_loader_placement::{placement::planner::serving::ServingOwners, placement::planner::serving::SelectorOwners, placement::planner::serving::HostPrefixOwners};
            additional.extend(ServingOwners { selector: SelectorOwners { location: Location::coordinator(0),
                capacity: decode_rows, vocab: self.cfg.vocab_size, device_sampling: true },
                prefix: HostPrefixOwners { quota_bytes: host_config.as_ref().map_or(0, |config| config.bytes),
                    chunk_bytes: host_config.as_ref().map_or(0, |config| config.chunk_bytes) },
            }.components(maximum_pages)?);
        }
        let spark_backend = SparkBackend::for_catalog(&self.catalog)?;
        let spark_decode_rows = usize::try_from(spark_backend.decode_handoff_rows(u32::try_from(decode_rows)?))?;
        let frame_bytes = if native { cuteafd_transport::expert::native_frame_budget(cuteafd_core::ExpertGeometry::GLM5,
            u32::try_from(args.prefill_rows.max(decode_rows))?)? } else { 64 << 20 };
        let (decode_link, prefill_link) = production_links_rows(&self.cfg, spark_ranks, prefill, spark_decode_rows as u64,
            if !native && spark_bf16 { cuteafd_core::SparkIngress::Bf16 } else { cuteafd_core::SparkIngress::Fp8K32 },
            cuteafd_core::SparkRings { max_frame_bytes: frame_bytes,
                ..cuteafd_loader_plan::plan::layout::spark_rings_for_ranks(spark_ranks)? },
            cuteafd_core::spark_reply::requested())?;
        let mut budgets = production_budgets(&cards, cuteafd_loader_placement::placement::reserve::gpu("glm5"), host,
            cuteafd_loader_placement::placement::reserve::host(host.0, serving.map_or(cuteafd_loader_placement::placement::reserve::DEFAULT_HOST_FLOOR, |(prefix, _)| prefix.host_cache_headroom_bytes)),
            &cuteafd_loader_placement::serving_capacity::spark_memory::runtime_bytes(&args.peers.as_deref().unwrap_or("").split(',').filter(|peer| !peer.is_empty()).map(str::to_owned).collect::<Vec<_>>())?)?;
        for (budget, sample) in budgets.iter_mut().zip(&inventory.gpus) {
            // PreWeight context_bytes already includes selected module residency;
            // ledger-tracked owners remain separately charged by the recipe.
            budget.baseline = Baseline::Sampled {
                free: budget.physical_bytes.checked_sub(sample.context_bytes)
                    .context("GLM sampled context exceeds physical capacity")?,
                phase: Phase::Load, source: "GLM pre-weight context and selected modules".into(),
            };
        }
        let request = production_request(*serving_context, requested_pool,
            if args.skip_routed_experts { cuteafd_loader_placement::placement::Onboard::Layers(0) } else { onboard },
            prefill, operation, crate::shared::memory::budget::resident_weight_limit(), cuteafd_core::spark_reply::requested());
        let admitted = ProductionInput { storage, decode_graphs: args.decode_graphs,
            decode_graph_buckets: args.decode_graph_buckets.into(),
            expert_usage, cfg: &self.cfg, layers, context: args.max_context as u64,
            pool, attention, gpus: devices.len(), prefill, decode_rows: decode_rows as u64,
            blas_head: crate::shared::target_head::TargetHead::configured().blas_head(!native
                && !core.as_ref().is_some_and(|core| core.ranks[0].target_head.is_some() || core.ranks[0].fp8_head_scratch.is_some())), blas, target,
            draft: draft_facts.clone().with_window_marks(draft_mark_bytes.checked_mul(args.prefix_mark_slots)
                .context("GLM draft marks overflow")? as u64),
            scratch: [scratch(true)?, scratch(false)?], context_scratch: context,
            exchange_element_bytes: if exchange_f32 { 4 } else { 2 }, peer_diagnostics: physical.peer_diagnostics,
            local: source.as_ref().map(|source| (source, physical)), spark_ranks,
            prefix_host: host_config.is_some(), decode_link, prefill_link,
            skip_routed_experts: args.skip_routed_experts, operation, sync_upload_bytes: 0,
            owners: additional, budgets }.prepare()?.admit(request)?;
        cuteafd_loader_placement::placement::reserve::log_plan(&admitted.solved, "glm5");
        {
            use sha2::{Digest, Sha256};
            let hash = |path: &std::path::Path| -> Result<String> {
                let mut file = std::fs::File::open(path)?;
                let mut digest = Sha256::new();
                std::io::copy(&mut file, &mut digest)?;
                Ok(format!("{:x}", digest.finalize()))
            };
            let programs_hash = hash(manifest_path)?;
            let native_hash = hash(&args.native_lib)?;
            let gpu_classes = inventory.gpus.iter().map(|gpu| format!("{}/{}/{}", gpu.arch,
                gpu.sms, gpu.total_bytes)).collect::<Vec<_>>().join(",");
            let drivers = inventory.gpus.iter().map(|gpu| gpu.driver.as_str()).collect::<Vec<_>>().join(",");
            let layout = format!("snapshot/{}; draft/{:?}; context/{}; C{:?}; host-prefix/{}; replies/{:?}{}",
                self.snapshot.display(), args.draft, args.max_context, serving.map(|(_, c)| c),
                host_config.as_ref().map_or(0, |config| config.bytes), cuteafd_core::spark_reply::requested(),
                glm::figure_records(self.cfg.kv_cache, ml4_draft.as_ref().map(|layout| layout.lead().cache_format())));
            cuteafd_ffi::memory_ledger::fault::set_inputs(serde_json::json!({
                "memory_reconciliation_provenance": {
                    "schema_version": 1, "family": "glm5", "source_commit": cuteafd_core::build_identity().commit(),
                    "source_dirty": cuteafd_core::build_identity().dirty(), "toolchain": crate::shared::BUILD_TOOLCHAIN,
                    "native_sha256": native_hash, "programs_sha256": programs_hash,
                    "layout": layout, "devices": inventory.gpus,
                    "spark_world": spark_ranks, "onboard_layers": admitted.solved.decisions.onboard_layers,
                    "prefill": admitted.solved.decisions.prefill,
                    "graph_basis": "remote HQA SM120 nodes; uncalibrated local/TP2 byte fallback"
                }
            }));
            if let Some(recommendation) = admitted.census_recommendation(cuteafd_loader_placement::placement::inventory::FigureIdentity {
                declared_graphs: "", programs_sha256: &programs_hash, native_sha256: &native_hash,
                toolchain: crate::shared::BUILD_TOOLCHAIN, gpu_class: &gpu_classes, driver: &drivers, layout: &layout,
            })? { tracing::warn!("{recommendation}"); }
        }
        if let Some(note) = admitted.load_overlap_note() { tracing::info!("{note}"); }
        let placement = admitted.placement.clone();
        let working = &admitted.spark;
        if native {
            use cuteafd_loader_plan::plan::family::Family;
            cuteafd_loader_glm5::plan::families::glm::GLM5.exlr8_execution()
                .check(devices.len(), placement.onboard_layers > 0)?;
        }
        let prefill_lanes = usize::try_from(working.prefill_lanes)?;
        let selected_peers = if !working.spark_layers.is_empty() { args.peers.as_deref() } else { None };
        cuteafd_loader_placement::placement::executor_modes::GLM5.check(&placement)?;
        tracing::info!(placement = %placement.summary(), "GLM admission");
        let tp2_range = placement.tp2.map(|p| p.first..p.first + p.layers);
        let shared_exchange = if args.tp2_dflash {
            let (peer_device, peer_stream) = peer_stream.context("TP2 DFlash requires the second GPU")?;
            let core_bytes = match &core {
                Some(core) if core.ranks.iter().any(|r| r.receive_suffix > 0) =>
                    core.ranks.iter().map(|r| r.attention_partial_bytes).max().unwrap_or(0),
                _ => 0,
            };
            let exchange_dtype = if tp2_range.is_some() && exchange_f32 {
                crate::shared::experts::rtx::ExchangeDtype::F32
            } else { crate::shared::experts::rtx::ExchangeDtype::Bf16 };
            Some(engine::GlmEngine::new_peer_exchange(&self.library, &self.cfg, args.device, stream,
                peer_device, peer_stream, prefill_lanes, args.prefill_rows, decode_rows, exchange_dtype, core_bytes)?)
        } else { None };
        let draft_home = if let Some(exchange) = &shared_exchange {
            ensure!(cuteafd_loader_plan::placement::draft::require_home(&placement, "glm5", &[0, 1])?.is_none(),
                "TP2 DFlash cannot also admit a movable single-home drafter");
            DraftHome::Tp2(exchange.clone())
        } else {
            match cuteafd_loader_plan::placement::draft::require_home(&placement, "glm5", &[0, 1])? {
                None | Some(0) => DraftHome::Local,
                Some(_) => {
                    let (device, stream) = peer_stream.context("admitted remote drafter needs the second GPU")?;
                    let rows = match (&ml4_draft, &provisional_drafter) {
                        (Some(layout), _) => layout.lead().capacity().block_rows,
                        (None, Some(draft)) => args.draft_sequences.checked_mul(draft.block).context("GLM draft rows")?,
                        (None, None) => anyhow::bail!("admitted remote drafter without a drafter"),
                    };
                    tracing::info!(device, rows, "GLM drafter admitted on GPU1 through the shared remote bridge");
                    DraftHome::Peer { device, stream, rows, bridge: draft_facts.bridge().to_vec() }
                }
            }
        };
        let embedding_home = admitted.solved.decisions.embedding.unwrap_or(
            if host_embedding { EmbeddingHome::HostPinned } else { EmbeddingHome::Device(0) });
        let embedding_rank = match embedding_home {
            EmbeddingHome::Device(rank) => usize::from(rank),
            EmbeddingHome::HostPinned => 0,
        };
        let embedding_device = crate::shared::memory::device::Device {
            library: &self.library,
            id: devices[embedding_rank],
        };
        if let Some(range) = &tp2_range {
            for (_, weights) in &mut selected_target.weights {
                weights.add_peer_routers(&range.clone().collect::<Vec<_>>())?;
            }
        }
        for (_, weights) in &mut selected_target.weights {
            weights.add_rotary(args.max_context as u64, self.cfg.qk_rope_head_dim)?;
        }
        let target_weights = selected_target.weights.iter()
            .find(|(home, _)| *home == embedding_home)
            .context("admitted GLM embedding home missing from target inventory")?;
        let arena_layouts = target_weights.1.coordinator_arenas()?;
        let reserved_weights = selected_target.device_weight_bytes(embedding_home)?;
        let whole_range = (devices.len() == 1).then(|| placement.expert_ranges.first().copied())
            .flatten().filter(|range| range.layers > 0);
        let max_rows = args.prefill_rows.max(decode_rows);
        let tp2_devices = || -> Result<[crate::shared::memory::device::Device<'_>; 2]> {
            Ok([crate::shared::memory::device::Device { library: &self.library, id: args.device },
                crate::shared::memory::device::Device { library: &self.library, id: split_device.context("TP2 peer")? }])
        };
        let tp2_budgets = || -> Result<[usize; 2]> {
            let budgets = placement.tp2.context("TP2 budget")?.peak_bytes;
            Ok([usize::try_from(budgets[0])?, usize::try_from(budgets[1])?])
        };
        let arenas = arena_layouts.into_iter().zip(&devices).map(|(layout, &id)| {
            let device = crate::shared::memory::device::Device { library: &self.library, id };
            Ok((id, crate::shared::memory::weight_arena::DeviceWeightArena::new(device, layout, cuteafd_core::memory_layout::ArenaTag::weights("glm/target"))?))
        }).collect::<Result<std::collections::BTreeMap<_, _>>>()?;
        let loader = weights::GlmLoader { library: &self.library, catalog: dense_catalog, stream, device: args.device,
            peers: peer_stream.iter().map(|&(device, stream)| crate::shared::peer_split::RankDevice { device, stream })
                .collect(), arenas: Some(std::rc::Rc::new(arenas)), allocation_prefix: String::new(), push: None };
        let mut coordinator_push = None;
        let mut native_push = None;
        let native_push_experts = || -> Result<_> {
            let selected = if let Some(range) = &tp2_range {
                Some((range.clone().collect::<Vec<_>>(), tp2_budgets()?.to_vec()))
            } else { whole_range.map(|range| ((range.first..range.first + range.layers).collect(),
                vec![range.peak_bytes as usize])) };
            selected.map(|(layers, budgets)| -> Result<_> {
                let workspace = usize::try_from(local.as_ref().context("native local inventory")?.backend_workspace)?;
                Ok(crate::shared::experts::rtx::push::CoordinatorExperts::Exlr8 {
                    manifest: args.exlr8_manifest.clone().context("EXLR8 manifest")?, layers,
                    budgets: budgets.into_iter().map(|bytes| bytes.saturating_sub(workspace)).collect() })
            }).transpose()
        };
        let dense_devices = devices.iter().map(|&id| crate::shared::memory::device::Device {
            library: &self.library, id }).collect::<Vec<_>>();
        let dense_push_experts = || -> Result<_> {
            if let Some(range) = whole_range {
                let local = local.as_ref().context("whole local inventory")?;
                ensure!(local.format == glm::GlmLocalFormat::Exl3, "whole dense push requires EXL3");
                return Ok(Some(crate::shared::experts::rtx::push::CoordinatorExperts::Whole {
                    owners: vec![crate::shared::experts::rtx::push::WholeOwner { rank: 0,
                        selections: (range.first..range.first + range.layers).map(|layer|
                            crate::shared::experts::layer::ExpertLayer::BackboneFull { layer }).collect(),
                        budget: usize::try_from(range.peak_bytes.checked_sub(local.backend_workspace)
                            .context("whole workspace exceeds admission")?)? }],
                }));
            }
            tp2_range.as_ref().map(|range| -> Result<_> {
                let local = local.as_ref().context("TP2 local inventory")?;
                let workspace = match local.format {
                    glm::GlmLocalFormat::Exl3 => crate::shared::experts::rtx::exl3::Exl3Tp2::workspace_bytes_for(
                        &local.package, self.cfg.hidden, max_rows, crate::shared::experts::exl3::execution::Exl3Prefill::A16)?,
                    glm::GlmLocalFormat::Nvfp4 { .. } => crate::shared::experts::rtx::fp8moe::Fp8MoeTp2::plan(
                        self.catalog.fp8().context("NVFP4 tensors")?, &local.package, &range.clone().collect::<Vec<_>>(), 0, max_rows)?.workspace_bytes,
                    glm::GlmLocalFormat::Exlr8 => anyhow::bail!("EXLR8 experts require native dense planning"),
                };
                Ok(crate::shared::experts::rtx::push::CoordinatorExperts::Tp2 {
                    layers: range.clone().collect(),
                    budgets: tp2_budgets()?.map(|b| b.saturating_sub(workspace)).to_vec() })
            }).transpose()
        };
        let mut plan_dense = |sparks: usize| -> Result<_> {
            let sink = std::rc::Rc::new(landing::PushSink::default());
            let planning = weights::GlmLoader { push: Some(sink.clone()), ..loader.clone() };
            let ((embedding, model, drafter), mut records) = crate::shared::experts::rtx::dense::recording(|| {
                let (embedding, model) = embedding_device.run(|| crate::shared::token_io::TokenEmbedding::load_with(&self.library,
                    self.embed_source()?, args.token_io.embed_placement, || {
                        dense_devices[0].run(|| {
                            let _memory_scope = cuteafd_ffi::memory_ledger::scope("weights");
                            let mut model = planning.model(&self.cfg, layers, owners.as_deref(), native, target_weights.1.dense_mount)?;
                            if let Some(range) = &tp2_range {
                                planning.peer_routers(&self.cfg, model.1.first_mut().context("peer layers")?, range.clone())?;
                            }
                            Ok(model)
                        })
                    }, |_, bytes| planning.allocate_owner("embedding", bytes)))?;
                let drafter = dense_devices[0].run(|| self.load_drafter(args, &programs, &embedding, stream, &ml4_draft, &mut draft_file, &draft_home, &model.0.head))?;
                Ok((embedding, model, drafter))
            })?;
            let (dense_records, deferred) = sink.take();
            records.extend(dense_records);
            records.extend(media.clone());
            let dense = push::plan_ranks(&self.snapshot, records.clone(), &dense_devices, sparks, &admitted.solved.facts)?;
            Ok((embedding, model, drafter, records, deferred, dense))
        };
        let admission = if let Some(peers) = selected_peers {
            let peers = peers.split(',').map(str::parse)
                .collect::<std::result::Result<Vec<std::net::SocketAddr>, _>>()?;
            let admission = crate::shared::placement::SparkAdmission::plan_view(&self.view,
                self.catalog.routed_experts().geometry()?, Some(&self.catalog), &working,
                peers.len(), spark_model_rows(self.cfg.family_id(), spark_backend, prefill_lanes, u32::try_from(decode_rows)?, u32::try_from(args.prefill_rows.max(decode_rows))?, spark_bf16)?,
                args.exlr8_manifest.as_deref())?;
            // Plan coordinator membership before offers; a Required failure
            // refuses startup rather than silently reading through the mount.
            let ranks = if !native && admission.coordinator_pushes() {
                push_policy.plan(|| {
                    let experts = dense_push_experts()?;
                    let planned = plan_dense(peers.len())?;
                    let prepared = crate::shared::experts::rtx::push::CoordinatorPush::prepare_view(
                        self.catalog.selected_view().context("GLM push selected view")?, Some(&self.catalog), devices.len(), experts)?;
                    Ok((prepared, planned))
                }).context("GLM coordinator dense push planning")?
            } else { None };
            let ranks = ranks.map(|((push, streams, ranks), planned)| {
                coordinator_push = Some((push, peers.len(), planned));
                (streams, ranks)
            });
            // Native dense operands and onboarded EXLR8 halves share each GPU's
            // coordinator rank. Onboarded experts have no post-push mount loader.
            let ranks = match (ranks, &native_records) {
                (None, Some(_)) if admission.coordinator_pushes() => {
                    let planned = push_policy.plan(|| {
                        let experts = native_push_experts()?;
                        crate::shared::experts::rtx::push::CoordinatorPush::prepare_view(
                            self.catalog.selected_view().context("GLM push selected view")?, Some(&self.catalog), devices.len(), experts)
                    }).context("GLM native coordinator push planning")?;
                    planned.map(|(push, streams, ranks)| {
                        native_push = Some((push, peers.len()));
                        (streams, ranks)
                    })
                }
                (ranks, _) => ranks,
            };
            Some(admission.start_with(&peers, ranks)?)
        } else { None };
        // Dense-only TP1/TP2 ranks push even without onboarded experts or active Sparks.
        if !native && coordinator_push.is_none() {
            coordinator_push = push_policy.plan(|| {
                let experts = dense_push_experts()?;
                let planned = plan_dense(0)?;
                let push = crate::shared::experts::rtx::push::CoordinatorPush::prepare_alone_view(
                    self.catalog.selected_view().context("GLM push selected view")?, Some(&self.catalog), devices.len(), experts)?;
                Ok((push, 0, planned))
            }).context("GLM coordinator dense push planning")?;
        }
        // All selected routed layers may be onboarded in a partial model.
        // Idle Spark peers acknowledge identity while these destinations push alone.
        if native_records.is_some() && native_push.is_none() {
            native_push = push_policy.plan(|| {
                let push = crate::shared::experts::rtx::push::CoordinatorPush::prepare_alone_view(
                    self.catalog.selected_view().context("GLM push selected view")?, Some(&self.catalog), devices.len(), native_push_experts()?)?;
                Ok((push, 0))
            }).context("GLM native coordinator push planning")?;
        }
        if coordinator_push.is_none() && native_push.is_none() {
            draft_file = args.draft.as_deref().map(dflash::prefetch);
        }
        let mut planned_drafter = None;
        let started = Instant::now();
        // The admitted TP2 expert halves are charged before the serving pool;
        // their bytes land inside the Spark admission window (pushed, or through
        // the mount). Execution (modules, workspaces, routes) binds after the engine exists.
        let tp2_weights = |range: std::ops::Range<usize>, pushed| -> Result<crate::shared::experts::rtx::Tp2Weights<'_>> {
            let pushed: Option<Vec<crate::shared::experts::rtx::push::PushedExperts<'_>>> = pushed;
            let local = local.as_ref().context("TP2 placement without local package inventory")?;
            let (devices, budgets) = (tp2_devices()?, tp2_budgets()?);
            use crate::shared::experts::rtx::{exl3::Exl3Tp2, RtxSelectionPolicy::CanonicalDecode};
            let geometry = cuteafd_core::expert_geometry();
            Ok(match local.format {
                glm::GlmLocalFormat::Exl3 => crate::shared::experts::rtx::Tp2Weights::Exl3(match pushed {
                    Some(pushed) => Exl3Tp2::pushed_pair_weights(devices, &self.catalog, geometry,
                        [&local.package; 2], range.collect(), max_rows, budgets, CanonicalDecode, crate::shared::experts::exl3::execution::Exl3Prefill::A16, pushed.into_iter().map(|r| r.exl3()).collect::<Result<Vec<_>>>()?
                            .try_into().map_err(|_| anyhow::anyhow!("two EXL3 coordinator GPUs"))?)?,
                    None => Exl3Tp2::load_pair_weights(devices, &self.catalog, geometry,
                        [&local.package; 2], range.collect(), max_rows, budgets, CanonicalDecode, crate::shared::experts::exl3::execution::Exl3Prefill::A16)?,
                }),
                glm::GlmLocalFormat::Exlr8 => crate::shared::experts::rtx::Tp2Weights::Exlr8(
                    crate::shared::experts::rtx::exlr8::Exlr8RtxWeights::pushed_pair(devices,
                        &programs, range.collect(), max_rows, budgets, args.exlr8_prefill_activations,
                        pushed.context("onboarded EXLR8 experts require a committed push group")?
                            .into_iter().map(|r| r.exlr8()).collect::<Result<Vec<_>>>()?
                            .try_into().map_err(|_| anyhow::anyhow!("two EXLR8 coordinator GPUs"))?)?),
                glm::GlmLocalFormat::Nvfp4 { .. } => crate::shared::experts::rtx::Tp2Weights::Fp8(match pushed {
                    Some(pushed) => crate::shared::experts::rtx::fp8moe::Fp8MoeTp2::pushed_pair(devices,
                        self.catalog.fp8().context("NVFP4 tensors")?, &local.package,
                        range.collect(), max_rows, budgets,
                        pushed.into_iter().map(|rank| rank.fp8()).collect::<Result<Vec<_>>>()?
                            .try_into().map_err(|_| anyhow::anyhow!("two NVFP4 coordinator GPUs"))?)?,
                    None => crate::shared::experts::rtx::fp8moe::Fp8MoeTp2::load_pair(devices,
                        self.catalog.fp8().context("NVFP4 tensors")?, &local.package,
                        range.collect(), max_rows, budgets)?,
                }),
            })
        };
        let mut whole_weights = None;
        let mut exl3_whole_weights = None;
        let mut native_owners = Vec::new();
        let (embedding, ((model, mut shares), tp2)) = crate::shared::placement::load_while_admitting(admission, || {
            if let Some(records) = &native_records {
                let loaded = self.load_native(args, native_load.as_ref().context("native loader admission absent")?, records, &native_dense_records, owners.as_deref(), layers, &programs, manifest, &loader, &devices, stream,
                    peer_stream, native_push.take(), &admitted.solved.facts, &media, &ml4_draft, &mut draft_file, &draft_home,
                    std::mem::take(&mut native_plans), tp2_range.clone())?;
                planned_drafter = loaded.3;
                native_owners = loaded.4;
                let tp2 = if let Some(range) = tp2_range.clone() {
                    Some(tp2_weights(range, loaded.2)?)
                } else {
                    if let Some(range) = whole_range {
                        let mut pushed = loaded.2.context("whole EXLR8 requires a committed push group")?;
                        ensure!(pushed.len() == 1, "one EXLR8 coordinator GPU required");
                        whole_weights = Some(crate::shared::experts::rtx::exlr8::Exlr8RtxWeights::pushed_rank(
                            dense_devices[0], &programs, (range.first..range.first + range.layers).collect(),
                            max_rows, usize::try_from(range.peak_bytes)?, args.exlr8_prefill_activations,
                            1, 0, pushed.pop().unwrap().exlr8()?)?);
                    }
                    None
                };
                return Ok((loaded.0, (loaded.1, tp2)));
            }
            let (embedding, model, pushed) = if let Some((push, sparks, (embedding, model, drafter, records, deferred, dense))) = coordinator_push.take() {
                // Dense operands and any expert halves commit before either is used.
                let (pushed, ()) = push.receive_with(dense_devices.clone(), Some(&self.catalog), sparks, Some(Ok(dense)), || ());
                let pushed = push_policy.committed(pushed).context("GLM coordinator dense push delivery")?;
                let rank_stream = |device: i32| if device == args.device { stream }
                    else { peer_stream.map_or(stream, |(_, s)| s) };
                for job in &deferred {
                    crate::shared::memory::device::Device { library: &self.library, id: job.device }
                        .run(|| job.run(&self.library, rank_stream(job.device)))?;
                }
                tracing::info!(pushed = pushed.is_some(), operands = records.operands.len(),
                    "GLM coordinator dense operands landed");
                planned_drafter = Some(drafter);
                (embedding, model, pushed)
            } else {
                let (embedding, model) = embedding_device.run(|| crate::shared::token_io::TokenEmbedding::load_with(&self.library,
                    self.embed_source()?, args.token_io.embed_placement, || {
                        dense_devices[0].run(|| {
                            let _memory_scope = cuteafd_ffi::memory_ledger::scope("weights");
                            let mut model = loader.model(&self.cfg, layers, owners.as_deref(), native, target_weights.1.dense_mount)?;
                            if let Some(range) = &tp2_range {
                                loader.peer_routers(&self.cfg, model.1.first_mut().context("peer layers")?, range.clone())?;
                            }
                            Ok(model)
                        })
                    }, |_, bytes| loader.allocate_owner("embedding", bytes)))?;
                (embedding, model, None)
            };
            let tp2 = if let Some(range) = tp2_range.clone() {
                Some(tp2_weights(range, pushed)?)
            } else {
                if let Some(range) = whole_range {
                    use crate::shared::experts::rtx::{exl3::Exl3Tp2, RtxSelectionPolicy::CanonicalDecode};
                    let local = local.as_ref().context("whole local inventory")?;
                    let layers = (range.first..range.first + range.layers).collect();
                    let budget = usize::try_from(range.peak_bytes)?;
                    exl3_whole_weights = Some(match pushed {
                        Some(mut pushed) => {
                            ensure!(pushed.len() == 1, "one whole EXL3 coordinator rank required");
                            Exl3Tp2::pushed_whole_weights(dense_devices[0], &self.catalog, &local.package,
                                layers, max_rows, budget, CanonicalDecode, pushed.pop().unwrap().exl3()?)?
                        }
                        None => Exl3Tp2::load_whole_weights(dense_devices[0], &self.catalog, &local.package,
                            layers, max_rows, budget, CanonicalDecode)?,
                    });
                }
                None
            };
            Ok((embedding, (model, tp2)))
        })?;
        self.library.cuda_set_device(args.device)?;
        let rotary_bytes = args.max_context.checked_mul(self.cfg.qk_rope_head_dim)
            .and_then(|bytes| bytes.checked_mul(4)).context("GLM rotary extent overflow")?;
        let mut rotary = devices.iter().map(|&id| {
            crate::shared::memory::device::Device { library: &self.library, id }
                .run(|| loader.allocate("rope", rotary_bytes))
        }).collect::<Result<Vec<_>>>()?;
        let bytes = model.layers.iter().map(|layer| layer.bytes()).sum::<usize>()
            + model.norm.buffer.bytes + model.head.bytes();
        let embedding_bytes = embedding.device_owner_bytes();
        let actual_weights = std::iter::once(bytes as u64)
            .chain(shares.iter().map(|rank| rank.iter().map(|layer| layer.bytes() as u64).sum()))
            .enumerate().map(|(rank, bytes)| bytes
                + if rank == embedding_rank { embedding_bytes as u64 } else { 0 }
                + rotary[rank].buffer.bytes as u64
                + native_owners.get(rank).map_or(0, |owner| owner.resident_bytes() as u64))
            .collect::<Vec<_>>();
        ensure!(actual_weights == reserved_weights,
            "GLM loaded coordinator owners {actual_weights:?} differ from admitted target owners {reserved_weights:?}");
        tracing::info!(layers, elapsed_ms = started.elapsed().as_millis() as u64,
            resident_bytes = ?actual_weights,
            "GLM coordinator weights validated against pre-weight reservation after Spark admission (elapsed includes wait)");
        self.startup_probe(&devices, "glm/weights-before-draft-pool", None, false)?;
        let context_kv = placement.attention_placement == cuteafd_loader_placement::placement::AttentionPlacement::Context;
        ensure!(!context_kv || peer_stream.is_some(), "context attention needs the head split's second GPU");
        cuteafd_bench::context::set_resolved("attention-placement", &placement.attention_summary());
        cuteafd_bench::context::set_rtx_expert_layers(placement.onboard_layers);
        cuteafd_bench::context::set_resolved("pool-tokens", &placement.pool_tokens.to_string());
        let pool_tokens = usize::try_from(placement.pool_tokens)?;
        let max_context = crate::shared::context::pool_context("glm5", *serving_context, pool_tokens)?;
        let pages = pool_tokens.div_ceil(engine::PAGE_ROWS);
        // Pack before allocating the serving pool and expert arenas: the load-phase
        // admission peak is above the same resident target-weight baseline.
        let drafter = match planned_drafter {
            Some(drafter) => drafter,
            None => self.load_drafter(args, &programs, &embedding, stream, &ml4_draft, &mut draft_file, &draft_home, &model.head)?,
        };
        if let Some(drafter) = &drafter { drafter.prepare_workspace()?; }
        self.startup_probe(&devices, "glm/draft-before-kv", None, false)?;
        let depth = crate::shared::prefill_depth::PrefillDepth::new(prefill_lanes, args.prefill_rows)?;
        let mut engine = engine::GlmEngine::new(&self.library, &programs, self.cfg.clone(), model, std::rc::Rc::clone(&stream_owner),
            max_context, args.prefill_rows, pages, embedding, depth, context.filter(|_| context_kv), rotary.remove(0))?;
        engine.decode_rows = decode_rows;
        engine.verify_rows = verify_rows;
        engine.spark_decode_rows = spark_decode_rows;
        engine.initialize_usage(admitted.expert_usage.clone(), args.expert_usage_reader.clone())?;
        engine.max_pool_tokens_no_onboard = placement.max_pool_tokens_no_onboard;
        engine.admitted_host_config = host_config;
        engine.exlr8_prefill_activations = args.exlr8_prefill_activations;
        engine.native_experts = native_owners;
        engine.native_scratch = native_scratch;
        engine.spark_bf16 = spark_bf16;
        engine.prefill_span_rows = args.prefill_span_rows;
        engine.attention_plan = attention_plan;
        if tp2_range.is_some() && exchange_f32 {
            engine.set_tp2_exchange(crate::shared::experts::rtx::ExchangeDtype::F32);
        }
        if let Some((device, ref peer_owner)) = peer_stream_owner {
            let peer_layers = shares.pop().context("head-split shares")?;
            engine.attach_peer_with_exchange(device, std::rc::Rc::clone(peer_owner), peer_layers, rotary.remove(0), shared_exchange)?;
        }
        // Both rotary tables now own the generated values; release the load-only source.
        engine.weights.rope_alpha = None;
        if owners.is_some() { engine.bind_layer_execution(&placement)?; }
        engine.bind_core(core)?;
        if native {
            // The same owned plans selected programs before load and drove landing.
            for (rank, selected) in native_selected.iter().enumerate() {
                let bound = engine.on(rank, || engine::native_dense::NativePrograms::bind(&programs, manifest, selected))?;
                engine.native_dense.push(Some(bound));
            }
        }
        if let Some(tp2) = tp2 {
            let local = local.as_ref().context("TP2 placement without local package inventory")?;
            let ranks = tp2.execution()?;
            for rank in &ranks { ensure!(rank.workspace_bytes() as u64 == local.backend_workspace,
                "GLM loaded TP2 workspace differs from admission"); }
            engine.install_tp2(ranks)?;
        }
        if let Some(weights) = exl3_whole_weights {
            let backend = weights.execution()?;
            ensure!(crate::shared::experts::rtx::RtxExpertLayer::workspace_bytes(&backend) as u64
                == local.as_ref().context("whole local inventory")?.backend_workspace,
                "GLM whole EXL3 backend workspace differs from admission");
            engine.install_whole(Box::new(backend))?;
        }
        if let Some(weights) = whole_weights {
            let backend = weights.execution()?;
            ensure!(crate::shared::experts::rtx::RtxExpertLayer::workspace_bytes(&backend) as u64
                == local.as_ref().context("whole local inventory")?.backend_workspace,
                "GLM whole backend workspace differs from admission");
            engine.install_whole(Box::new(backend))?;
        }
        if context_kv {
            // The solver charged staging over the compiled extent it was given.
            engine.attach_context(args.max_context, manifest)?;
        }
        engine.fp8_prefill = fp8_prefill.clone();
        if args.skip_routed_experts {
            engine.skip_routed_experts()?;
        }
        engine.drafter = drafter;
        engine.prefix_mark_slots = if engine.drafter.as_ref().is_some_and(|d| d.mla_windows_only()) || self.cfg.kv_cache.is_bms()
            { args.prefix_mark_slots } else { 0 };
        cuteafd_bench::context::set_resolved("prefix-mark-slots", &engine.prefix_mark_slots.to_string());
        engine.bind_draft_core_head()?;
        if let (Some(drafter), Some((device, stream))) = (&engine.drafter, peer_stream) {
            drafter.bind_target(crate::shared::peer_split::RankDevice { device, stream }, &engine.embedding,
                engine.draft_target_head()?)?;
        }
        engine.attention_plan = attention_plan.validate_loaded(engine.drafter.as_ref().map(|d| d.cfg.drafts()))?;
            cuteafd_bench::context::set_resolved("attention-plan-rows", &engine.attention_plan.rows().to_string());
        tracing::info!(plan_rows = engine.attention_plan.rows(),
            active_drafts = ?engine.attention_plan.active_drafts(), "immutable attention reduction plan");
        let ranks = |peers: &str| -> Result<(Vec<std::net::SocketAddr>, cuteafd_transport::expert::SparkWorld)> {
            let peers = peers.split(',').map(str::parse).collect::<std::result::Result<Vec<std::net::SocketAddr>, _>>()?;
            let world = cuteafd_transport::expert::SparkWorld::canonical(peers.len())?;
            Ok((peers, world))
        };
        let config = cuteafd_transport::TcpTransportConfig { timing: cuteafd_transport::protocol_v2_timing_from_env(),
            timeout: std::time::Duration::from_secs(120), max_frame_bytes: if native { cuteafd_transport::expert::native_frame_budget(cuteafd_core::ExpertGeometry::GLM5, u32::try_from(args.prefill_rows.max(decode_rows))?)? } else { 64 << 20 } };
        crate::shared::memory_report::release_load_staging(&self.library)?;
        self.startup_probe(&devices, "glm/pool-before-transport", None, false)?;
        // Connect every rank and register full-size buffers now: the first
        // request otherwise pays seconds of connection setup.
        let session_shape = |rows: usize| -> Result<cuteafd_transport::SparkSessionShape> {
            let dtype = if engine.spark_bf16 { cuteafd_transport::ExpertV2Dtype::Bf16 }
                else { cuteafd_transport::ExpertV2Dtype::Fp8E4m3Ue8m0K32 };
            let mut shape = cuteafd_transport::SparkSessionShape::new(rows as u32,
                self.cfg.hidden as u32, self.cfg.topk as u32, dtype)?;
            shape.flags |= cuteafd_transport::expert::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
            Ok(shape)
        };
        let mut transport = selected_peers.map(|peers| -> Result<SparkLink<'_>> {
            let (peers, world) = ranks(peers)?;
            let mut link = SparkLink::prepared(&self.library, world, &peers, config.clone(),
                admitted.decode_link.clone().context("admitted decode transport")?)?;
            link.enable_terminal_ownership(self.library.clone())?;
            // The bootstrap opens every rank before any wave does, so the
            // installed grouping is readable from here on, without executing experts.
            link.bootstrap(&session_shape(spark_decode_rows)?)?;
            Ok(link)
        }).transpose()?;
        // One prefill transport with `prefill_lanes` waves in flight (PLAN
        // "Prefill contract"): each in-flight unit lands in its own return slot.
        let mut prefill_link = match selected_peers {
            Some(peers) => {
                let (peers, world) = ranks(peers)?;
                let mut link = SparkLink::prepared(&self.library, world, &peers, config.clone(),
                    admitted.prefill_link.clone().context("admitted prefill transport")?)?;
                link.enable_terminal_ownership(self.library.clone())?;
                link.bootstrap(&session_shape(args.prefill_rows)?)?;
                Some(link)
            }
            None => None,
        };
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
        if let Some(&layer) = working.spark_layers.first() {
            let started = Instant::now();
            for (link, kind) in transport.iter_mut().map(|link| (link, cuteafd_transport::ExpertV2SourceKind::Decode))
                .chain(prefill_link.iter_mut().map(|link| (link, cuteafd_transport::ExpertV2SourceKind::Prefill))) {
                link.warm_experts(&session_shape(link.capacity() as usize)?, layer, self.cfg.experts, kind)?;
            }
            tracing::info!(elapsed_ms = started.elapsed().as_millis() as u64, "Spark expert transports warm");
        }
        *engine.prefill_link.borrow_mut() = prefill_link;
        engine.prefill_runtime = Some(tokio::runtime::Builder::new_current_thread().enable_all().build()?);
        engine.configure_packing(args.prefill_packing.unwrap_or_default())?;
        if let Some(budget) = args.l2.budget(&self.library, crate::shared::l2_prefetch::GLM_DEFAULT)? {
            engine.l2 = Some(crate::shared::l2_prefetch::L2Prefetch::new(&self.library, budget, &engine.decode_read_order())?);
            if engine.ranks() > 1 {
                engine.attach_peer_l2(budget)?;
            }
        }
        if let Some(dump) = crate::shared::selection_dump::shared("glm5")? {
            engine.attach_selection_dump(dump)?;
        }
        engine.prime_tp2()?;
        self.startup_probe(&devices, "glm/transport-before-graphs", None, false)?;
        let graph_reserves = admitted.graphs.reserves().map_err(|e| anyhow::anyhow!("{e}"))?;
        let graph_bootstraps = admitted.graphs.bootstraps().to_vec();
        let selection_dump_active = engine.selection_dump.is_some();
        let loaded_layers = engine.weights.layers.len();
        let has_graph_reserve = graph_reserves.iter().any(|&bytes| bytes > 0);
        let graphs_enabled = args.decode_graphs
            && !selection_dump_active
            && loaded_layers == self.cfg.layers
            && has_graph_reserve;
        engine.set_decode_graphs(graphs_enabled);
        check_decode_graph_buckets_graph_prereqs(
            self.cfg.family_id(),
            args.decode_graph_buckets,
            args.decode_graphs,
            selection_dump_active,
            loaded_layers,
            self.cfg.layers,
            has_graph_reserve,
        )?;
        let buckets_active = engine.set_decode_graph_buckets(args.decode_graph_buckets)?;
        // BMS latent pages (#419 stage 1): staging, launch rows, seal list and seal programs.
        engine.bind_bms()?;
        cuteafd_bench::context::set_resolved(
            "decode-graph-buckets",
            if buckets_active { "on" } else { "off" },
        );
        let attach_policies = if graphs_enabled {
            let ranks = admitted.graphs.ranks().len();
            let eligibility = admitted.graphs.eligibility();
            let planned = cuteafd_loader_glm5::serving_capacity::glm_graphs::glm_buckets(
                args.decode_graph_buckets.into(), eligibility,
            ).map_err(anyhow::Error::msg)?;
            ensure!(
                planned == admitted.graphs.buckets(),
                "{}: admitted bucket mode ({}) differs from startup eligibility ({planned})",
                self.cfg.family_id(),
                admitted.graphs.buckets(),
            );
            let policies = (0..ranks)
                .map(|rank| attach_reserve(
                    admitted.graphs.family(), ranks, rank, eligibility,
                    args.decode_graph_buckets, buckets_active,
                ))
                .collect::<Result<Vec<_>>>()?;
            engine.configure_graph_cache(&policies, &graph_bootstraps)?;
            policies
        } else {
            (0..admitted.graphs.ranks().len())
                .map(|rank| admitted.graphs.reserve_policy(rank).map_err(|e| anyhow::anyhow!("{e}")))
                .collect::<Result<Vec<_>>>()?
        };
        for (rank, reserve) in attach_policies.iter().enumerate() {
            tracing::info!(rank, reserve = reserve.bytes, source = reserve.source,
                base = reserve.base_bytes, base_source = reserve.base_source,
                extra = reserve.extra_bytes, extra_source = reserve.extra_source,
                growth_headroom = ?reserve.growth_headroom,
                charged = reserve.bytes, "GLM GPU_GRAPH_RESERVE startup policy");
        }
        engine.check_tp2_routes(transport.as_mut().map(|t| (t, &runtime)))?;
        self.startup_probe(&devices, "glm/graphs-before-serving", None, false)?;
        for (rank, reserve) in attach_policies.iter().enumerate() {
            tracing::info!(rank, reserve = reserve.bytes, source = reserve.source,
                base = reserve.base_bytes, base_source = reserve.base_source,
                extra = reserve.extra_bytes, extra_source = reserve.extra_source,
                growth_headroom = ?reserve.growth_headroom,
                charged = reserve.bytes, "GLM GPU_GRAPH_RESERVE Ready summary");
        }
        engine.usage_active.set(true);
        if serving.is_some() {
            use crate::shared::draft::report;
            if let Some(draft) = &engine.drafter {
                let remote = match draft {
                    drafter::GlmDrafter::Local(_) => None,
                    drafter::GlmDrafter::Remote(draft) => Some(
                        cuteafd_loader_placement::placement::planner::CoordinatorDevices::new(&devices)?.logical_rank(draft.draft.device.id)?),
                };
                report::publish(drafter_report(draft.token_only(), draft.is_tp2(), remote, &devices, &admitted.solved)?);
            }
        }
        let result = body(&engine, transport.as_mut(), &runtime);
        // Non-serving commands do not pass schedule's readiness boundary.
        drop(self.startup_audit.borrow_mut().take());
        drop(engine);
        if let Some(mut link) = transport.take() {
            crate::shared::decode_graph::fatal_drain((|| -> Result<()> {
                self.library.cuda_set_device(args.device)?;
                link.terminal_quiesce()?;
                stream_owner.drain()?;
                link.terminal_drain_copies()?;
                link.terminal_release()?;
                drop(link);
                Ok(())
            })(), "GLM decode transport retirement");
        }
        std::rc::Rc::into_inner(stream_owner).context("glm5 lead stream still referenced")?.destroy()?;
        if let Some((_, peer_owner)) = peer_stream_owner {
            std::rc::Rc::into_inner(peer_owner).context("glm5 peer stream still referenced")?.destroy()?;
        }
        result
    }
}


/// Admitted Mistral Large 4 bundled mtp_dspark layout: whole (64 heads on one GPU)
/// or TP2 (32 heads and half dense FFN per GPU over the shared peer exchange).
enum Ml4DraftLayout {
    Whole(cuteafd_loader_plan::formats::dflash::MlaDraftRuntimeLayout),
    Tp2(Box<[cuteafd_loader_plan::formats::dflash::MlaDraftRuntimeLayout; 2]>),
}

impl Ml4DraftLayout {
    fn lead(&self) -> &cuteafd_loader_plan::formats::dflash::MlaDraftRuntimeLayout {
        match self { Self::Whole(layout) => layout, Self::Tp2(layouts) => &layouts[0] }
    }
}

/// The drafter's admitted home: beside the target (GPU0), GPU1 through the
/// shared device-driven bridge, or tensor-parallel across both target GPUs over
/// the shared target peer exchange.
pub enum DraftHome<'a> {
    Local,
    Peer { device: i32, stream: *mut c_void, rows: usize, bridge: Vec<cuteafd_loader_placement::placement::Demand> },
    Tp2(std::rc::Rc<crate::shared::peer_split::PeerExchange<'a>>),
}

impl Opened {
    fn ml4_draft_source(&self, name: &str, shape: &[usize])
        -> Result<crate::shared::experts::rtx::dense::Rect> {
        let tensor = self.catalog.tensor(name)?;
        let bytes = shape.iter().try_fold(2usize, |n, &d| n.checked_mul(d)).context("mtp_dspark source extent overflow")?;
        ensure!(tensor.metadata.dtype == cuteafd_core::DType::Bf16 && tensor.metadata.shape == shape
            && tensor.metadata.byte_length == bytes as u64,
            "{name}: expected BF16 {shape:?}, found {:?} {:?}", tensor.metadata.dtype, tensor.metadata.shape);
        let rows = if shape.len() >= 2 { shape[0] } else { 1 };
        ensure!(rows > 0 && bytes > 0 && bytes % rows == 0, "{name}: invalid drafter rows");
        Ok(crate::shared::experts::rtx::dense::Rect { name: name.into(), path: self.catalog.snapshot().join(&tensor.shard),
            base: tensor.metadata.byte_offset, row_bytes: bytes / rows, rows: 0..rows, cols: 0..bytes / rows })
    }

    /// The admitted drafter: single-GPU (GPU0 or GPU1 via bridge), or TP2 split
    /// across both target GPUs on the shared `PeerExchange`.
    #[allow(clippy::too_many_arguments)]
    fn load_drafter<'s>(&'s self, args: &EngineArgs, programs: &'s cuteafd_ffi::programs::Programs<'s>,
        embedding: &crate::shared::token_io::TokenEmbedding<'s>, stream: *mut c_void,
        ml4_draft: &Option<Ml4DraftLayout>,
        draft_file: &mut Option<std::thread::JoinHandle<std::io::Result<Vec<u8>>>>,
        home: &DraftHome<'s>, head: &weights::GlmHead<'_>) -> Result<Option<drafter::GlmDrafter<'s>>> {
        let target_projection = dflash::TargetProjection::from_bf16(matches!(head, weights::GlmHead::Bf16(_)));
        if let DraftHome::Tp2(exchange) = home {
            if let Some(Ml4DraftLayout::Tp2(layouts)) = ml4_draft {
                let started = Instant::now();
                let ml4 = self.cfg.variant.ml4().context("mtp_dspark needs the Mistral Large 4 config")?;
                let params = cuteafd_loader_placement::plan::checkpoint::read_json(&args.snapshot.join("params.json"))?;
                let dspark = cuteafd_loader_glm5::families::mistral_large4::dspark::Ml4DsparkConfig::from_params(&params, ml4.layers)?;
                let native = cuteafd_loader_glm5::families::mistral_large4::dspark::ml4_dflash_tp2(&dspark, ml4)?;
                let devices = [args.device, exchange.device(1)];
                let arenas: std::collections::BTreeMap<_, _> = devices.iter().enumerate().map(|(rank, &id)| {
                    let device = crate::shared::memory::device::Device { library: &self.library, id };
                    let layout = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(
                        format!("glm/draft/{rank}"), layouts[rank].immutable_arena_requests())?;
                    Ok((id, crate::shared::memory::weight_arena::DeviceWeightArena::new(
                        device, layout, cuteafd_core::memory_layout::ArenaTag::drafter_weights("glm/draft"))?))
                }).collect::<Result<_>>()?;
                let source = |name: &str, shape: &[usize]| self.ml4_draft_source(name, shape);
                let drafter = dflash::DflashDrafter::load_ml4_tp2_with(&self.library, programs, target_projection,
                    native, ml4, ml4.logit_softcap as f32, (**layouts).clone(), &source, exchange.clone(),
                    |id, name, bytes| {
                        arenas.get(&id).context("ML4 TP2 draft arena absent for device")?.view(name, bytes)
                    })?;
                if !crate::shared::experts::rtx::dense::is_recording() { drafter.prepare_workspace()?; }
                tracing::info!(elapsed_ms = started.elapsed().as_millis() as u64,
                    tp2_dflash = true, "mtp_dspark TP2 drafter resident");
                return Ok(Some(drafter::GlmDrafter::Local(drafter)));
            }
            let snapshot = args.draft.as_deref().context("TP2 DFlash requires --draft or --dspark")?;
            let started = Instant::now();
            let cfg = dflash::DflashConfig::read(snapshot)?;
            ensure!(cfg.hidden == self.cfg.hidden && cfg.vocab == self.cfg.vocab_size
                && cfg.taps.iter().all(|&l| l < self.cfg.layers), "the DFlash2 drafter does not fit this target");
            let mask = draft_mask_row(embedding, cfg.mask_token)?;
            tracing::info!(mask_source = "target mask_token row", mask_token = cfg.mask_token, "drafter mask source");
            let file = if crate::shared::experts::rtx::dense::is_recording() {
                Vec::new()
            } else {
                draft_file.take().unwrap_or_else(|| dflash::prefetch(snapshot)).join()
                    .map_err(|_| anyhow::anyhow!("drafter prefetch panicked"))??
            };
            let representation = cuteafd_loader_plan::draft_representation::GlmDraftRepresentation
                ::from_fp8_option(args.draft_fp8);
            let devices = [args.device, exchange.device(1)];
            let arenas: std::collections::BTreeMap<_, _> = dflash::DflashDrafter::arena_requests(
                snapshot, representation, &devices, 0)?.into_iter().map(|(id, requests)| {
                let rank = usize::from(id != args.device);
                let device = crate::shared::memory::device::Device { library: &self.library, id };
                let layout = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(
                    format!("glm/draft/{rank}"), requests)?;
                Ok((id, crate::shared::memory::weight_arena::DeviceWeightArena::new(
                    device, layout, cuteafd_core::memory_layout::ArenaTag::drafter_weights("glm/draft"))?))
            }).collect::<Result<_>>()?;
            let drafter = dflash::DflashDrafter::load_tp2_with(&self.library, programs, target_projection,
                snapshot, file, args.draft_context_slots.unwrap_or(20.max(args.draft_sequences)),
                args.draft_sequences, mask, false, representation, args.fp8_scales,
                crate::shared::fp8_linear::Fp8Rows::W8a16, args.dflash_kv()?, exchange.clone(),
                |id, name, bytes| {
                    arenas.get(&id).context("GLM TP2 draft arena absent for device")?.view(name, bytes)
                })?;
            if !crate::shared::experts::rtx::dense::is_recording() { drafter.prepare_workspace()?; }
            tracing::info!(elapsed_ms = started.elapsed().as_millis() as u64,
                draft_head = "tensor", tp2_dflash = true, "DFlash2 TP2 drafter resident");
            return Ok(Some(drafter::GlmDrafter::Local(drafter)));
        }
        let prepared = match home {
            DraftHome::Local => None,
            DraftHome::Peer { device, stream: peer_stream, rows, .. } => Some(crate::shared::draft::remote::Prepared::new(
                &self.library, crate::shared::peer_split::RankDevice { device: args.device, stream },
                crate::shared::peer_split::RankDevice { device: *device, stream: *peer_stream }, 0, drafter::IDENTITY,
                crate::shared::draft::remote::decode_extent(*rows, self.cfg.hidden, self.cfg.vocab_size, 0)?)?),
            DraftHome::Tp2(_) => unreachable!(),
        };
        let draft_stream = prepared.as_ref().map_or(stream, |prepared| prepared.stream.raw);
        let draft_device = crate::shared::memory::device::Device { library: &self.library,
            id: prepared.as_ref().map_or(args.device, |prepared| prepared.stream.device.id) };
        let draft_projection = if prepared.is_some() { dflash::TargetProjection::Native } else { target_projection };
        let common = draft_device.own(|| self.load_common_drafter(args, programs, draft_projection,
            embedding, draft_stream, ml4_draft, draft_file))?;
        let Some(common) = common.into_inner() else { return Ok(None) };
        if let DraftHome::Peer { rows, bridge, .. } = home {
            let c = &common.cfg;
            let built = cuteafd_loader_plan::placement::draft::remote_dflash_bridge_demands(c.hidden as u64,
                c.vocab as u64, c.taps.len() as u64, (common.max_batch_sequences() * c.block) as u64, 0)?.demands;
            ensure!(*rows == common.max_batch_sequences() * c.block && built == *bridge,
                "GLM remote draft bridge differs from its admitted owners");
            // Pooled draft pages route through the target's prefix copies; no GLM
            // drafter has them (DFlash2 rings, mtp_dspark windows), so refuse one.
            ensure!(common.mla_draft_page_bytes() == 0, "a remote GLM drafter cannot pool MLA draft pages");
        }
        Ok(Some(match prepared {
            None => drafter::GlmDrafter::Local(common),
            Some(prepared) => drafter::GlmDrafter::Remote(crate::shared::draft::remote_dflash::RemoteDflash::new(
                draft_device.own(|| Ok(common))?, prepared, target_projection)?),
        }))
    }

    fn load_common_drafter<'s>(&'s self, args: &EngineArgs, programs: &'s cuteafd_ffi::programs::Programs<'s>,
        target_projection: dflash::TargetProjection,
        embedding: &crate::shared::token_io::TokenEmbedding<'s>, stream: *mut c_void,
        ml4_draft: &Option<Ml4DraftLayout>,
        draft_file: &mut Option<std::thread::JoinHandle<std::io::Result<Vec<u8>>>>)
        -> Result<Option<dflash::DflashDrafter<'s>>> {
        Ok(if let Some(snapshot) = &args.draft {
            let started = Instant::now();
            let cfg = dflash::DflashConfig::read(snapshot)?;
            ensure!(cfg.hidden == self.cfg.hidden && cfg.vocab == self.cfg.vocab_size
                && cfg.taps.iter().all(|&l| l < self.cfg.layers), "the DFlash2 drafter does not fit this target");
            let mask = draft_mask_row(embedding, cfg.mask_token)?;
            tracing::info!(mask_source = "target mask_token row", mask_token = cfg.mask_token, "drafter mask source");
            let file = if crate::shared::experts::rtx::dense::is_recording() {
                Vec::new()
            } else {
                draft_file.take().unwrap_or_else(|| dflash::prefetch(snapshot)).join()
                    .map_err(|_| anyhow::anyhow!("drafter prefetch panicked"))??
            };
            let representation = cuteafd_loader_plan::draft_representation::GlmDraftRepresentation
                ::from_fp8_option(args.draft_fp8);
            let device = crate::shared::memory::device::Device { library: &self.library,
                id: self.library.cuda_get_device()? };
            let arena = crate::shared::memory::weight_arena::DeviceWeightArena::new(device,
                cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(format!("glm/draft/{}", device.id),
                    cuteafd_loader_plan::draft_physical::gqa_checkpoint_arena_requests(
                        snapshot, representation, 0, 1)?)?,
                cuteafd_core::memory_layout::ArenaTag::drafter_weights("glm/draft"))?;
            let drafter = dflash::DflashDrafter::load_with(&self.library, programs, target_projection, snapshot, file, stream,
                args.draft_context_slots.unwrap_or(20.max(args.draft_sequences)), args.draft_sequences,
                mask, false, representation, args.fp8_scales, crate::shared::fp8_linear::Fp8Rows::W8a16, args.dflash_kv()?,
                |id, name, bytes| {
                    ensure!(id == device.id, "GLM draft arena device differs from load binder");
                    arena.view(name, bytes)
                })?;
            // Priming reads the weights; recorded owners prime only after commit.
            if !crate::shared::experts::rtx::dense::is_recording() { drafter.prepare_workspace()?; }
            tracing::info!(elapsed_ms = started.elapsed().as_millis() as u64,
                draft_head = "tensor", "DFlash2 drafter resident");
            Some(drafter)
        } else if let Some(Ml4DraftLayout::Whole(layout)) = ml4_draft {
            let layout = layout.clone();
            let started = Instant::now();
            let ml4 = self.cfg.variant.ml4().context("mtp_dspark needs the Mistral Large 4 config")?;
            let params = cuteafd_loader_placement::plan::checkpoint::read_json(&args.snapshot.join("params.json"))?;
            let dspark = cuteafd_loader_glm5::families::mistral_large4::dspark::Ml4DsparkConfig::from_params(&params, ml4.layers)?;
            let native = cuteafd_loader_glm5::families::mistral_large4::dspark::ml4_dflash(&dspark, ml4)?;
            let source = |name: &str, shape: &[usize]| self.ml4_draft_source(name, shape);
            let device = crate::shared::memory::device::Device { library: &self.library,
                id: self.library.cuda_get_device()? };
            let arena = crate::shared::memory::weight_arena::DeviceWeightArena::new(device,
                cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(format!("glm/draft/{}", device.id),
                    layout.immutable_arena_requests())?,
                cuteafd_core::memory_layout::ArenaTag::drafter_weights("glm/draft"))?;
            let drafter = dflash::DflashDrafter::load_ml4_with(&self.library, programs, target_projection, native, ml4,
                ml4.logit_softcap as f32, stream, layout, &source, |id, name, bytes| {
                    ensure!(id == device.id, "ML4 draft arena device differs from load binder");
                    arena.view(name, bytes)
                })?;
            if !crate::shared::experts::rtx::dense::is_recording() { drafter.prepare_workspace()?; }
            tracing::info!(elapsed_ms = started.elapsed().as_millis() as u64, "mtp_dspark drafter resident");
            Some(drafter)
        } else { None })
    }

    /// Native vocabulary, dense operands and drafter share the existing group.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn load_native<'s>(&'s self, args: &EngineArgs, admitted: &cuteafd_loader_glm5::placement::families::glm5::admission::NativeLoad, records: &[cuteafd_loader_placement::plan::exlr8::dense::DenseRecord],
        per_rank: &[cuteafd_loader_placement::plan::exlr8::dense::requests::NativeDenseRecords], owners: Option<&[u8]>, layers: usize, programs: &'s cuteafd_ffi::programs::Programs<'s>, _manifest: &serde_json::Value,
        loader: &weights::GlmLoader<'s>, devices: &[i32], stream: *mut c_void, _peer_stream: Option<(i32, *mut c_void)>,
        push: Option<(crate::shared::experts::rtx::push::CoordinatorPush, usize)>,
        facts: &cuteafd_loader_placement::placement::planner::Facts,
        media: &crate::shared::experts::rtx::dense::Records,
        ml4_draft: &Option<Ml4DraftLayout>,
        draft_file: &mut Option<std::thread::JoinHandle<std::io::Result<Vec<u8>>>>, draft_home: &DraftHome<'s>,
        shared_plans: Vec<crate::shared::experts::exlr8::NativePlan>, peer_routers: Option<std::ops::Range<usize>>)
        -> Result<(crate::shared::token_io::TokenEmbedding<'s>, (weights::GlmWeights<'s>, Vec<Vec<weights::GlmLayer<'s>>>),
            Option<Vec<crate::shared::experts::rtx::push::PushedExperts<'s>>>, Option<Option<drafter::GlmDrafter<'s>>>,
            Vec<crate::shared::experts::exlr8::NativeExperts<'s>>)> {
        use crate::shared::token_io::native::{NativeVocabulary, VocabularyPlan};
        let _memory_scope = cuteafd_ffi::memory_ledger::scope("weights");
        let world = devices.len();
        let started = Instant::now();
        self.library.cuda_set_device(devices[0])?;
        ensure!(per_rank.len() == world, "native loader requires one owned plan per coordinator");
        let config = self.view.config()?;
        let selection = cuteafd_loader_placement::plan::exlr8::dense::DenseSelection::from_hf(&config)?;
        let recorder = crate::shared::experts::rtx::dense::Recorder::start(push.is_some())?;
        ensure!(shared_plans.len() == world, "native shared plans require one owner per coordinator");
        // Retain the shared backings through delivery; their payloads join the
        // same recorder as the vocabulary, target body and drafter.
        let shared = shared_plans.into_iter().zip(devices).map(|(plan, &id)| {
            crate::shared::memory::device::Device { library: &self.library, id }
                .run(|| crate::shared::experts::exlr8::NativeExperts::load_admitted(&self.library, plan, admitted))
        }).collect::<Result<Vec<_>>>()?;
        let vocabulary_plan = VocabularyPlan::new(records, &selection, world, 0, self.cfg.hidden, self.cfg.vocab_size)?;
        let staging_bytes = vocabulary_plan.staging_bytes() as u64;
        admitted.validate_vocabulary(staging_bytes)?;
        let vocabulary = NativeVocabulary::load_prepared_with(&self.library, programs,
            vocabulary_plan, staging_bytes, devices[0], |name, bytes|
                loader.allocate_owner(&format!("vocabulary.{name}"), bytes))?
            .context("rank 0 owns the native vocabulary")?;
        let vocabulary = std::rc::Rc::new(vocabulary);
        let source = self.native_embed_source()?;
        let embedding = crate::shared::token_io::TokenEmbedding::row_fp8_with(&self.library, source,
            vocabulary.clone(), |_, bytes| loader.allocate_owner("embedding", bytes))?;
        let mut planned_drafter = None;
        let ((model, shares), pushed) = match push {
            Some((push, sparks)) => {
                let load = crate::shared::experts::rtx::dense::DenseLoad::push(&self.library);
                let mut model = loader.native_model(&self.cfg, layers, &per_rank, owners, &load, vocabulary.clone())?;
                if let Some(range) = &peer_routers {
                    loader.peer_routers(&self.cfg, model.1.first_mut().context("native peer layers")?, range.clone())?;
                }
                planned_drafter = Some(self.load_drafter(args, programs, &embedding, stream, ml4_draft, draft_file, draft_home, &model.0.head)?);
                let mut records = recorder.context("native push recorder")?.finish();
                records.extend(load.sink.as_ref().context("push sink")?.take_all());
                records.extend(media.clone());
                let dense_devices: Vec<_> = devices.iter().map(|&id| crate::shared::memory::device::Device {
                    library: &self.library, id }).collect();
                let planned = push::plan_ranks(&self.snapshot, records.clone(), &dense_devices, sparks, facts);
                let (pushed, ()) = push.receive_with(dense_devices, Some(&self.catalog), sparks, Some(planned), || ());
                let pushed = crate::shared::experts::rtx::push::PushPolicy::for_snapshot(&self.snapshot)?
                    .committed(pushed).context("GLM native coordinator push delivery")?;
                tracing::info!(pushed = pushed.is_some(), operands = records.operands.len(), steps = records.steps.len(),
                    "GLM native dense operands landed");
                (model, pushed)
            }
            None => {
                let load = crate::shared::experts::rtx::dense::DenseLoad::mount(&self.library);
                let mut model = loader.native_model(&self.cfg, layers, &per_rank, owners, &load, vocabulary.clone())?;
                if let Some(range) = &peer_routers {
                    loader.peer_routers(&self.cfg, model.1.first_mut().context("native peer layers")?, range.clone())?;
                }
                (model, None)
            }
        };
        self.library.cuda_set_device(args.device)?;
        tracing::info!(elapsed_ms = started.elapsed().as_millis() as u64, "GLM native dense weights resident");
        Ok((embedding, (model, shares), pushed, planned_drafter, shared))
    }

    /// The row-FP8 embedding's identity (vocabulary file, payload offset).
    fn native_embed_source(&self) -> Result<crate::shared::token_io::EmbedSource> {
        let records = cuteafd_loader_placement::plan::exlr8::dense::DenseRecord::inventory(&self.snapshot)?;
        let record = records.iter().find(|r| r.tensor == "model.embed_tokens.weight").context("native embedding")?;
        let payload = record.components.iter().find(|c| c.suffix == "fp8").context("native embedding payload")?;
        Ok(crate::shared::token_io::EmbedSource { path: payload.source.path.clone(), offset: payload.source.offset,
            vocab: record.shape[0], hidden: record.shape[1], snapshot: None, tensor_name: record.tensor.clone() })
    }

    /// The checkpoint's own embedding tensor (BF16 [vocab, hidden]).
    fn embed_source(&self) -> Result<crate::shared::token_io::EmbedSource> {
        let catalog = &self.catalog;
        let tensor = catalog.tensor(self.cfg.embedding())?;
        crate::shared::token_io::EmbedSource::new(catalog.snapshot(), &tensor.shard, &tensor.metadata,
            self.cfg.hidden)
    }
}

fn dump_golden_layer(dir: &std::path::Path, layer: usize, stream: &[u8]) -> Result<()> {
    ensure!(stream.len() % 2 == 0, "golden layer dump must contain complete BF16 elements");
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join(format!("layer{layer:02}.bin")), stream)?;
    Ok(())
}

fn bf16s(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(2).map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16)).collect()
}

fn similarity(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut dot, mut na, mut nb, mut diff) = (0f64, 0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (f64::from(*x), f64::from(*y));
        dot += x * y;
        na += x * x;
        nb += y * y;
        diff += (x - y) * (x - y);
    }
    (dot / (na.sqrt() * nb.sqrt()).max(f64::MIN_POSITIVE), diff.sqrt() / nb.sqrt().max(f64::MIN_POSITIVE))
}

pub async fn run_golden(mut args: GoldenArgs) -> Result<()> {
    tokio::task::spawn_blocking(move || golden(args)).await?
}

/// Mean KL(golden || engine) of logits rows, in float64.
fn mean_kl(logits: &[f32], golden: &[f32], vocab: usize) -> f64 {
    let log_softmax = |l: &[f32]| -> Vec<f64> {
        let top = l.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let lse = top + l.iter().map(|&x| (x as f64 - top).exp()).sum::<f64>().ln();
        l.iter().map(|&x| x as f64 - lse).collect()
    };
    let rows = logits.len() / vocab;
    (0..rows).map(|r| {
        let (p, q) = (log_softmax(&golden[r * vocab..][..vocab]), log_softmax(&logits[r * vocab..][..vocab]));
        p.iter().zip(&q).map(|(lp, lq)| lp.exp() * (lp - lq)).sum::<f64>()
    }).sum::<f64>() / rows.max(1) as f64
}

fn write_attention_identity(dir: &std::path::Path, view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView) -> Result<()> {
    std::fs::write(dir.join("attention.json"), serde_json::to_vec_pretty(&serde_json::json!({
        "mode": view.mode(), "bundle_fingerprint": view.fingerprint(),
        "config": view.config_name(), "index": view.index_name(),
        "fp8_recipe": (view.mode() == cuteafd_loader_placement::plan::checkpoint::CoreView::Fp8Compact)
            .then_some(cuteafd_loader_placement::plan::checkpoint::view::FP8_RECIPE),
    }))?)?;
    Ok(())
}

/// `--nll` consumes bounded head tiles before the ordinary workspace is reused.
fn nll_run(args: &GoldenArgs, opened: &Opened, engine: &engine::GlmEngine<'_>, mut transport: Option<&mut SparkLink<'_>>,
    runtime: &tokio::runtime::Runtime) -> Result<()> {
    use std::hash::{Hash, Hasher};
    use std::io::Write;
    let bytes = std::fs::read(args.golden.join("tokens.bin"))?;
    ensure!(bytes.len().is_multiple_of(4), "golden tokens are not complete U32 values");
    let tokens: Vec<u32> = bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let vocab = opened.cfg.vocab_size;
    ensure!(tokens.len() >= 2 && tokens.iter().all(|&t| (t as usize) < vocab), "invalid golden tokens");
    let reference = crate::shared::golden_scores::ReferenceRows::open(
        &args.golden.join("logits.bin"), tokens.len(), vocab, true)?;
    let mut output = args.save_logits.as_ref().map(|dir| -> Result<_> {
        std::fs::create_dir_all(dir)?;
        std::fs::write(dir.join("tokens.bin"), &bytes)?;
        write_attention_identity(dir, &opened.view)?;
        Ok(std::io::BufWriter::new(std::fs::File::create(dir.join("logits.bin"))?))
    }).transpose()?;
    let mut raw = std::env::var_os("CUTEAFD_DUMP_PREFILL_LOGITS").map(|path|
        std::fs::File::create(path).map(std::io::BufWriter::new)).transpose()?;
    let mut metrics = crate::shared::golden_scores::RowMetrics::default();
    let mut digest = std::collections::hash_map::DefaultHasher::new();
    let consumer = crate::shared::probe::CallbackRows::new(|position: usize, values: &[f32]| {
        let row = position.checked_sub(1).context("GLM golden zero score position")?;
        ensure!(row == metrics.rows && values.len() == vocab, "GLM golden logits row order/shape differs");
        let theirs = reference.as_ref().map(|r| r.row(row)).transpose()?;
        metrics.push(values, theirs.as_deref(), tokens.get(row + 1).copied())?;
        values.iter().for_each(|v| v.to_bits().hash(&mut digest));
        for writer in [&mut output, &mut raw].into_iter().flatten() {
            for value in values { writer.write_all(&value.to_le_bytes())?; }
        }
        Ok(())
    });
    let mut placement = engine::PageAllocator::new(engine).admit(tokens.len())?;
    let started = Instant::now();
    let rows = engine.prefill_rows;
    let media = cuteafd_engine::media::RequestMedia::new(Vec::new(), opened.cfg.hidden, tokens.len())?;
    for (index, chunk) in tokens.chunks(rows).enumerate() {
        engine.prefill_streamed_scoring(&mut placement, chunk, transport.as_deref_mut().map(|t| (t, runtime)),
            &media, crate::shared::probe::ScoringRows { consumer: &consumer, position: index * rows + 1 })?
            .context("the prefill needs every layer")?;
    }
    drop(consumer);
    let seconds = started.elapsed().as_secs_f64();
    ensure!(metrics.rows == tokens.len(), "GLM golden prefill row coverage differs");
    for writer in [&mut output, &mut raw].into_iter().flatten() { writer.flush()?; }
    let rows = metrics.rows;
    let scored = metrics.scored as f64;
    if reference.is_some() {
        println!("prefill: {rows} tokens in {seconds:.2} s");
        println!("{}", metrics.context_only_line("prefill"));
    } else {
        println!("prefill logits: {rows} tokens in {seconds:.2} s | mean NLL engine {:.4} | logits digest {:016x}",
            metrics.nll / scored, digest.finish());
    }
    Ok(())
}

/// --bench-verify: verify-step cost by rows (the DFlash2 policy's step
/// table) with the host's phase split, then the drafter step by sequences.
/// One verify step of `rows` teacher-forced rows from `start`: every layer's residual
/// rows (BF16, the real rows only) and the logits, then the sequence rewinds.
fn hooked_verify(engine: &engine::GlmEngine<'_>, placement: &mut engine::GlmPlacement, start: usize,
    tokens: &[u32], mut transport: Option<&mut SparkLink<'_>>, runtime: &tokio::runtime::Runtime)
    -> Result<(Vec<Vec<u8>>, Vec<f32>, Vec<engine::WidthTap>)> {
    let rows = tokens.len();
    let row_bytes = engine.cfg.hidden * 2;
    let mut layers = Vec::new();
    let mut hook = |_: usize, h: &[u8]| -> Result<()> {
        layers.push(h[..rows * row_bytes].to_vec());
        Ok(())
    };
    placement.len = start;
    *engine.width_taps.borrow_mut() = Some(Vec::new());
    let logits = engine.verify(&mut [(placement, rows)], tokens, transport.as_deref_mut().map(|t| (t, runtime)),
        Some(&mut hook));
    let taps = engine.width_taps.borrow_mut().take().unwrap_or_default();
    placement.len = start;
    let logits = logits?.context("width invariance needs every layer")?;
    let expected = engine.weights.layers.iter().enumerate().filter_map(|(i, layer)| (!layer.dense).then_some(i))
        .collect::<Vec<_>>();
    validate_width_taps(&taps, &expected, rows, engine.cfg.hidden, engine.cfg.topk)?;
    Ok((layers, logits, taps))
}

fn validate_width_taps(taps: &[engine::WidthTap], expected: &[usize], rows: usize, hidden: usize, topk: usize) -> Result<()> {
    ensure!(taps.len() == expected.len() && !expected.is_empty(), "width diagnostics missed MoE layer taps");
    for (tap, &layer) in taps.iter().zip(expected) {
        ensure!(tap.layer == layer && tap.x.len() == rows * hidden * 2 && tap.delta.len() == tap.x.len()
            && tap.routes.len() == rows * topk * 8, "incomplete width diagnostic tap for MoE layer {layer}");
    }
    Ok(())
}

/// Where a differing row first departs inside its first differing MoE layer:
/// the MoE input (attention and norm), the staged routes (router), or the
/// routed + shared output (Spark experts, exchange and reduce).
fn tap_split(taps: &[engine::WidthTap], reference: &[engine::WidthTap], row: usize, hidden: usize, topk: usize) -> String {
    let rows = |tap: &engine::WidthTap| tap.routes.len() / (topk * 8);
    for (tap, base) in taps.iter().zip(reference) {
        let x = tap.x[row * hidden * 2..(row + 1) * hidden * 2] != base.x[..hidden * 2];
        let (n, m) = (rows(tap), rows(base));
        let route = |t: &engine::WidthTap, n: usize, r: usize| (t.routes[r * topk * 4..(r + 1) * topk * 4].to_vec(),
            t.routes[n * topk * 4 + r * topk * 4..n * topk * 4 + (r + 1) * topk * 4].to_vec());
        let (ids, weights) = route(tap, n, row);
        let (base_ids, base_weights) = route(base, m, 0);
        let delta = tap.delta[row * hidden * 2..(row + 1) * hidden * 2] != base.delta[..hidden * 2];
        if x || ids != base_ids || weights != base_weights || delta {
            return format!(" [MoE layer {}: input {} ids {} weights {} output {}]", tap.layer,
                if x { "differs" } else { "same" }, if ids != base_ids { "differ" } else { "same" },
                if weights != base_weights { "differ" } else { "same" }, if delta { "differs" } else { "same" });
        }
    }
    String::new()
}

/// [`GoldenArgs::width_invariance`].
fn width_invariance(args: &GoldenArgs, engine: &engine::GlmEngine<'_>,
    mut transport: Option<&mut SparkLink<'_>>, runtime: &tokio::runtime::Runtime) -> Result<()> {
    let tokens: Vec<u32> = std::fs::read(args.golden.join("tokens.bin"))?
        .chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let max_rows = *args.width_invariance.iter().max().unwrap();
    ensure!(args.width_invariance.iter().all(|&w| (1..=engine.decode_rows).contains(&w)),
        "--width-invariance takes widths 1..={}", engine.decode_rows);
    ensure!(transport.is_some() || engine.skip_routed()
        || engine.weights.layers.iter().enumerate().all(|(i, layer)| layer.dense
            || engine.local_layers().is_some_and(|layers| layers.contains(&i))),
        "--width-invariance needs Spark peers, local experts, or --skip-routed-experts");
    let prefill = args.prefill.unwrap_or(512);
    let tokens: Vec<u32> = tokens.iter().copied().cycle().take(prefill + max_rows).collect();
    let mut placement = engine::PageAllocator::new(engine).admit(prefill + max_rows)?;
    for chunk in tokens[..prefill].chunks(engine.prefill_capacity()) {
        engine.prefill(&mut placement, chunk, transport.as_deref_mut().map(|t| (t, runtime)), None)?;
    }
    let start = placement.len;
    let row_bytes = engine.cfg.hidden * 2;
    let vocab = engine.cfg.vocab_size;
    // Width 1 at every row position is the reference: a decode step of that row alone
    // after the rows before it (teacher-forced, so each sees the same history).
    let mut reference: Vec<(Vec<Vec<u8>>, Vec<f32>, Vec<engine::WidthTap>)> = Vec::new();
    for r in 0..max_rows {
        // Rows before r enter the cache through width-1 steps too, so every width's row r
        // sees byte-identical history.
        for k in 0..r {
            placement.len = start + k;
            engine.verify(&mut [(&mut placement, 1)], &tokens[start + k..start + k + 1],
                transport.as_deref_mut().map(|t| (t, runtime)), None)?;
        }
        let (layers, logits, taps) = hooked_verify(engine, &mut placement, start + r, &tokens[start + r..start + r + 1],
            transport.as_deref_mut(), runtime)?;
        reference.push((layers, logits, taps));
    }
    println!("width invariance after {prefill} tokens: rows compared bitwise against width-1 decode at the same \
        position and history (first differing layer per row; L = logits)");
    let mut widths = vec![1];
    widths.extend(args.width_invariance.iter().copied().filter(|&w| w > 1));
    widths.push(1);
    let mut clean = true;
    for (pass, &width) in widths.iter().enumerate() {
        let (layers, logits, taps) = hooked_verify(engine, &mut placement, start, &tokens[start..start + width],
            transport.as_deref_mut(), runtime)?;
        let mut differing = Vec::new();
        for r in 0..width {
            let (ref_layers, ref_logits, ref_taps) = &reference[r];
            let layer = (0..layers.len()).find(|&i| layers[i][r * row_bytes..(r + 1) * row_bytes]
                != ref_layers[i][..row_bytes]);
            let logits_differ = logits[r * vocab..(r + 1) * vocab].iter().map(|v| v.to_bits())
                .ne(ref_logits[..vocab].iter().map(|v| v.to_bits()));
            let split = tap_split(&taps, ref_taps, r, engine.cfg.hidden, engine.cfg.topk);
            if layer.is_some() || logits_differ || !split.is_empty() {
                let max = logits[r * vocab..(r + 1) * vocab].iter().zip(&ref_logits[..vocab])
                    .map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                differing.push(format!("row {r}: layer {} (max |dlogit| {max:.3e}){}",
                    layer.map_or("L".to_string(), |i| i.to_string()),
                    split));
            }
        }
        clean &= differing.is_empty();
        println!("  width {width:2}{}: {}", if pass + 1 == widths.len() { " (repeat)" } else { "" },
            if differing.is_empty() { "bitwise identical".to_string() } else { differing.join("; ") });
    }
    println!("width invariance: {}", if clean { "PASS" } else { "FAIL" });
    ensure!(clean, "width invariance failed");
    Ok(())
}

fn bench_verify_draft_context(start: usize, sequences: usize,
    mut reset: impl FnMut(usize, usize) -> Result<()>,
    mut update: impl FnMut(&[dflash::ContextRow]) -> Result<()>) -> Result<usize> {
    let rows = start.min(dflash::TAP_ROWS);
    let origin = start - rows;
    for slot in 0..sequences {
        reset(slot, origin)?;
        if rows > 0 {
            update(&(0..rows).map(|tap_row| dflash::ContextRow {
                tap_row, slot, position: origin + tap_row,
            }).collect::<Vec<_>>())?;
        }
    }
    Ok(origin)
}

fn bench_verify(args: &GoldenArgs, engine: &engine::GlmEngine<'_>,
    mut transport: Option<&mut SparkLink<'_>>, runtime: &tokio::runtime::Runtime, max_rows: usize) -> Result<()> {
    let tokens: Vec<u32> = std::fs::read(args.golden.join("tokens.bin"))?
        .chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    ensure!(max_rows >= 1 && max_rows <= engine.decode_rows, "--bench-verify takes 1..={} rows", engine.decode_rows);
    ensure!(transport.is_some() || engine.skip_routed(), "--bench-verify needs Spark peers or --skip-routed-experts");
    let prefill = args.bench_context.or(args.prefill).unwrap_or(512);
    let tokens: Vec<u32> = tokens.iter().copied().cycle().take(prefill + max_rows).collect();
    let mut placement = engine::PageAllocator::new(engine).admit(prefill + max_rows)?;
    for chunk in tokens[..prefill].chunks(engine.prefill_capacity()) {
        engine.prefill(&mut placement, chunk, transport.as_deref_mut().map(|t| (t, runtime)), None)?;
    }
    let start = placement.len;
    println!("verify cost after {prefill} tokens (teacher-forced, one sequence, median of 7; host phases per step: \
        GPU wait before each exchange, exchange, logits download){}",
        if engine.skip_routed() { " [routed experts skipped]" } else { "" });
    let mut counts: Vec<usize> = (0..).map(|i| 1usize << i).take_while(|&r| r < max_rows).chain([max_rows]).collect();
    if !args.bench_rows.is_empty() {
        ensure!(args.bench_rows.iter().all(|&r| r >= 1 && r <= max_rows), "--bench-rows past --bench-verify");
        counts = args.bench_rows.clone();
    }
    for rows in counts {
        let mut times = Vec::new();
        for round in 0..9 {
            placement.len = start;
            if round == 2 {
                *engine.profile.borrow_mut() = [0.0; 3];
            }
            let started = Instant::now();
            let logits = engine.verify(&mut [(&mut placement, rows)], &tokens[start..start + rows],
                transport.as_deref_mut().map(|t| (t, runtime)), None)?;
            if round >= 2 {
                times.push(started.elapsed().as_secs_f64() * 1e3);
            }
            if let (Some(dir), Some(logits), 8) = (&args.bench_dump, logits, round) {
                std::fs::create_dir_all(dir)?;
                std::fs::write(dir.join(format!("logits-{rows}.bin")),
                    logits.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
            }
        }
        let phases = std::mem::take(&mut *engine.profile.borrow_mut());
        let n = times.len() as f64;
        times.sort_by(f64::total_cmp);
        println!("  {rows} rows: {:.2} ms (min {:.2}) | gpu wait {:.2} exchange {:.2} logits {:.2} ms", times[times.len() / 2],
            times[0], 1e3 * phases[0] / n, 1e3 * phases[1] / n, 1e3 * phases[2] / n);
    }
    if let Some(drafter) = engine.drafter.as_ref() {
        println!("drafter step (anchors at position {start}, median of 7):");
        let max_batch = dflash::ReplayDrafter::sequences(drafter);
        let mut counts: Vec<usize> = (0..).map(|i| 1usize << i).take_while(|&s| s < max_batch)
            .chain([max_batch]).collect();
        if !args.bench_sequences.is_empty() {
            ensure!(args.bench_sequences.iter().all(|&s| s >= 1 && s <= max_batch), "--bench-sequences past the draft batch capacity");
            counts = args.bench_sequences.clone();
        }
        for sequences in counts {
            // Startup retires MLA bindings; each batch reads the same retained tap tail.
            let origin = bench_verify_draft_context(start, sequences,
                |slot, origin| drafter.reset_context(slot, origin), |rows| drafter.update(rows))?;
            let seqs: Vec<dflash::DraftSeq> = (0..sequences)
                .map(|slot| dflash::DraftSeq { slot, anchor: tokens[start], position: start, valid_from: origin }).collect();
            let mut times = Vec::new();
            for round in 0..9 {
                let started = Instant::now();
                let drafts = drafter.draft_device_diagnostic(&seqs, &engine.embedding,
                    engine.draft_target_head()?)?;
                if round >= 2 {
                    times.push(started.elapsed().as_secs_f64() * 1e3);
                }
                if let (Some(dir), 8) = (&args.bench_dump, round) {
                    std::fs::write(dir.join(format!("drafts-{sequences}.txt")),
                        drafts.iter().map(|d| format!("{:?}\n", d.tokens)).collect::<String>())?;
                }
            }
            times.sort_by(f64::total_cmp);
            println!("  {sequences} sequences: {:.2} ms (min {:.2})", times[times.len() / 2], times[0]);
        }
    }
    Ok(())
}

/// --bench-prefill: fresh sequences of --bench-prefill-tokens tokens.
fn bench_prefill(args: &GoldenArgs, engine: &engine::GlmEngine<'_>,
    mut transport: Option<&mut SparkLink<'_>>, runtime: &tokio::runtime::Runtime) -> Result<()> {
    let tokens: Vec<u32> = std::fs::read(args.golden.join("tokens.bin"))?
        .chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let n = args.bench_prefill_tokens;
    let long: Vec<u32> = tokens.iter().copied().cycle().take(n).collect();
    let mut allocator = engine::PageAllocator::new(engine);
    let mut times = Vec::new();
    for round in 0..=args.bench_prefill {
        if round == 1 {
            *engine.profile.borrow_mut() = [0.0; 3];
        }
        let mut placement = allocator.admit(n)?;
        let started = Instant::now();
        for chunk in long.chunks(engine.prefill_capacity()) {
            engine.prefill(&mut placement, chunk, transport.as_deref_mut().map(|t| (t, runtime)), None)?;
        }
        // Round 0 warms the workspaces.
        if round > 0 {
            times.push(started.elapsed().as_secs_f64());
        }
        allocator.release(placement);
    }
    times.sort_by(f64::total_cmp);
    let (median, runs) = (times[times.len() / 2], times.len() as f64);
    let phases = *engine.profile.borrow();
    let host = *engine.exchange_host.borrow();
    println!("prefill bench host per prefill: request build + post {:.1} ms, partial copies {:.1} ms (measured runs \
        and warm-up; build {:.1} ms, post {:.1} ms)", 1e3 * host[0] / (runs + 1.0), 1e3 * host[1] / (runs + 1.0),
        1e3 * host[2] / (runs + 1.0), 1e3 * host[3] / (runs + 1.0));
    println!("prefill bench: {n} tokens, median {:.1} ms ({:.0} tok/s), min {:.1} ms; per prefill GPU wait {:.1} ms, \
        Spark wait {:.1} ms; runs {:?} ms", 1e3 * median, n as f64 / median, 1e3 * times[0], 1e3 * phases[0] / runs,
        1e3 * phases[1] / runs, times.iter().map(|t| (t * 1e3).round() as u32).collect::<Vec<_>>());
    Ok(())
}

fn golden(mut args: GoldenArgs) -> Result<()> {
    args.engine.prefill_packing = Some(args.engine.prefill_packing.unwrap_or_default());
    // Reject invalid explicit geometry before checkpoint I/O.
    resolve_prefill(&mut args.engine)?;
    // Validate the scoring call before opening CUDA or loading any weights.
    let rows = args.engine.prefill_rows;
    crate::shared::prefill_pipeline::retained_logits_units(rows, rows,
        usize::from(args.engine.prefill_waves), 256,
        1, engine::DECODE_ROWS)?;
    // A placeholder reference (#2719) fails here, not after the model load.
    let reference = args.golden.join("logits.bin");
    if reference.is_file() {
        let config: serde_json::Value = serde_json::from_slice(&std::fs::read(args.engine.snapshot.join("config.json"))?)?;
        let vocab = GlmDsaConfig::from_hf(&config)?.vocab_size;
        let rows = std::fs::metadata(args.golden.join("tokens.bin"))?.len() as usize / 4;
        crate::shared::golden_scores::ReferenceRows::open(&reference, rows, vocab, false)?;
    }
    let opened = open(&args.engine)?;
    opened.with_engine(&args.engine, |engine, transport, runtime| golden_run(&args, &opened, engine, transport, runtime))
}

fn golden_run(args: &GoldenArgs, opened: &Opened, engine: &engine::GlmEngine<'_>, mut transport: Option<&mut SparkLink<'_>>,
    runtime: &tokio::runtime::Runtime) -> Result<()> {
    if engine.bms_pages() {
        // Stage 1 (#419) seals after every committed append; these tools rewind, fork, pack or
        // draft over the target pages and stay refused until their BMS seals are wired.
        let refused = [(args.packed_check.is_some(), "--packed-check"), (args.bench_verify.is_some(), "--bench-verify"),
            (!args.width_invariance.is_empty(), "--width-invariance"), (args.resume_at.is_some(), "--resume-at"),
            (engine.drafter.is_some(), "a drafter (--draft, --dspark)")];
        if let Some((_, tool)) = refused.iter().find(|(set, _)| *set) {
            anyhow::bail!("{} MLA_KV_CACHE={}: glm-golden {tool} is not wired for BMS latent pages yet",
                opened.cfg.family_id(), engine.cfg.kv_cache);
        }
    }
    if let Some(sequences) = args.packed_check {
        let tokens = std::fs::read(args.golden.join("tokens.bin"))?.chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
        return packed_check::check(engine, &tokens, &args.golden, sequences,
            args.engine.prefill_packing.unwrap_or_default(), transport, runtime);
    }
    if let Some(dir) = &args.draft_oracle {
        return draft_oracle(args, opened, engine, dir);
    }
    if let Some(start) = args.draft_replay {
        let drafter = engine.drafter.as_ref().context("--draft-replay needs --draft")?;
        let (tokens, greedy) = dflash::golden_sequence(&args.golden, opened.cfg.vocab_size)?;
        let hidden = opened.cfg.hidden;
        let layers: Vec<Vec<u8>> = drafter.cfg.taps.iter()
            .map(|l| std::fs::read(args.golden.join(format!("layer{l:02}.bin")))).collect::<std::io::Result<_>>()?;
        let row = hidden * 2;
        let taps = |first: usize, n: usize| -> Result<Vec<u8>> {
            let mut taps = vec![0u8; n * layers.len() * row];
            for r in 0..n {
                for (i, layer) in layers.iter().enumerate() {
                    taps[(r * layers.len() + i) * row..][..row].copy_from_slice(&layer[(first + r) * row..][..row]);
                }
            }
            Ok(taps)
        };
        return dflash::replay_with(drafter, &tokens, &greedy, &taps, &|t| engine.embedding.host_rows(t),
            &|seqs, _| Ok(drafter.draft_device_diagnostic(seqs, &engine.embedding, engine.draft_target_head()?)?
                .into_iter().map(|d| d.tokens).collect()), start);
    }
    if let Some(rows) = args.bench_verify {
        return bench_verify(args, engine, transport, runtime, rows);
    }
    if !args.width_invariance.is_empty() {
        return width_invariance(args, engine, transport, runtime);
    }
    if let Some(at) = args.resume_at {
        let tokens: Vec<u32> = std::fs::read(args.golden.join("tokens.bin"))?
            .chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        let n = args.prefill.unwrap_or(tokens.len()).min(tokens.len());
        return prefix::resume_check(engine, &tokens, at, n,
            args.prefill_chunk.unwrap_or(engine.prefill_rows), args.resume_decode, args.resume_cold,
            args.resume_repeat, transport.map(|t| (t, runtime)));
    }
    if let Some(steps) = args.token_check {
        return token_check(args, opened, engine, transport, runtime, steps);
    }
    if engine.drafter.is_some() {
        return draft_run(args, opened, engine, transport, runtime);
    }
    if args.nll || args.bench_prefill > 0 {
        ensure!(transport.is_some() || engine.skip_routed() || engine.has_local(),
            "--nll and --bench-prefill need Spark peers, local TP2 or --skip-routed-experts");
        if args.nll {
            nll_run(args, opened, engine, transport.as_deref_mut(), runtime)?;
        }
        if args.bench_prefill > 0 {
            bench_prefill(args, engine, transport, runtime)?;
        }
        return Ok(());
    }
    if let Some(copies) = args.sequences {
        return multi_run(args, opened, engine, copies, transport, runtime);
    }
    let cfg = &opened.cfg;
    let layers = engine.weights.layers.len();
    let tokens: Vec<u32> = std::fs::read(args.golden.join("tokens.bin"))?
        .chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let mut placement = engine::PageAllocator::new(engine).admit(tokens.len())?;
    let row = cfg.hidden * 2;
    let prefill = args.prefill.unwrap_or(tokens.len()).min(tokens.len());
    let started = Instant::now();
    // Rows [first, first + n) of layer `layer`'s golden output.
    let compare = |layer: usize, first: usize, stream: &[u8], worst: &mut Vec<f64>| -> Result<()> {
        let path = args.golden.join(format!("layer{layer:02}.bin"));
        if let Ok(golden) = std::fs::read(&path) {
            ensure!(golden.len() >= (first * row + stream.len()), "golden layer {layer} is short");
            let golden = &golden[first * row..][..stream.len()];
            let (cosine, rel) = similarity(&bf16s(stream), &bf16s(golden));
            if worst.len() <= layer {
                worst.resize(layer + 1, 1.0);
            }
            worst[layer] = worst[layer].min(cosine);
            if first == 0 {
                println!("layer {layer:2}: cosine {cosine:.6} rel_l2 {rel:.3e}");
            }
        }
        Ok(())
    };
    let mut worst = Vec::new();
    let logits = engine.prefill(&mut placement, &tokens[..prefill], transport.as_deref_mut().map(|t| (t, runtime)),
        Some(&mut |layer, stream| {
            if let Some(dir) = &args.layer_dump { dump_golden_layer(dir, layer, stream)?; }
            compare(layer, 0, stream, &mut worst)
        }))?;
    let prefill_seconds = started.elapsed().as_secs_f64();
    let started = Instant::now();
    let mut decode_worst = Vec::new();
    let mut decode_logits: Vec<f32> = Vec::new();
    let mut position = prefill;
    while position < tokens.len() {
        // Over BMS pages a step never crosses a page end (the verify clamp).
        let n = bms_step_rows(engine, position, args.step_rows.min(tokens.len() - position));
        let first = position;
        let mut layer_compare = |layer: usize, stream: &[u8]| compare(layer, first, stream, &mut decode_worst);
        let on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>> =
            if args.no_layer_compare { None } else { Some(&mut layer_compare) };
        if let Some(logits) = engine.verify(&mut [(&mut placement, n)], &tokens[position..position + n],
            transport.as_deref_mut().map(|t| (t, runtime)), on_layer)? {
            decode_logits.extend(logits);
        }
        // Teacher-forced rows are committed: seal the BMS pages they completed.
        engine.seal_committed(&[(&placement, position)])?;
        position += n;
    }
    if prefill < tokens.len() {
        println!("decode: {} rows in steps of {} in {:.2} s; worst row-block cosine per layer {:?}", tokens.len() - prefill,
            args.step_rows, started.elapsed().as_secs_f64(),
            decode_worst.iter().map(|c| format!("{c:.6}")).collect::<Vec<_>>());
    }
    if !decode_logits.is_empty() {
        let vocab = cfg.vocab_size;
        let golden = crate::shared::golden_scores::read_reference_logits(&args.golden.join("logits.bin"), vocab)?;
        let mut decode_metrics = crate::shared::golden_scores::RowMetrics::default();
        for (r, ours) in decode_logits.chunks_exact(vocab).enumerate() {
            decode_metrics.push(ours, Some(&golden[(prefill + r) * vocab..][..vocab]),
                tokens.get(prefill + r + 1).copied())?;
        }
        println!("{}", decode_metrics.context_only_line("decode"));
        use std::hash::{Hash, Hasher};
        let mut digest = std::collections::hash_map::DefaultHasher::new();
        decode_logits.iter().for_each(|v| v.to_bits().hash(&mut digest));
        println!("decode logits: logits digest {:016x}", digest.finish());
        // A/B between builds or attention placements: every decode row's logits (F32).
        if let Some(dir) = &args.save_logits {
            std::fs::create_dir_all(dir)?;
            std::fs::write(dir.join("decode-logits.bin"),
                decode_logits.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
            write_attention_identity(dir, &opened.view)?;
        }
    }
    println!("prefill: {prefill} tokens through {layers} layers in {prefill_seconds:.2} s");
    if let Some(logits) = logits {
        let golden = crate::shared::golden_scores::read_reference_logits(&args.golden.join("logits.bin"),
            cfg.vocab_size)?;
        let last = &golden[(prefill - 1) * cfg.vocab_size..][..cfg.vocab_size];
        let argmax = |l: &[f32]| l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).context("empty");
        let (cosine, _) = similarity(&logits, last);
        println!("last-row logits: argmax engine {} golden {} cosine {cosine:.6}", argmax(&logits)?, argmax(last)?);
    }
    Ok(())
}

/// Rows of a teacher-forced golden step at `position` of at most `rows`: over BMS pages it ends in
/// the page its first row opens ([`cuteafd_core::max_verify_drafts`]), so it commits and seals
/// that page before a later row stages; otherwise `rows`.
fn bms_step_rows(engine: &engine::GlmEngine<'_>, position: usize, rows: usize) -> usize {
    if engine.bms_pages() { rows.min(cuteafd_core::max_verify_drafts(position) + 1) } else { rows }
}

fn argmax(logits: &[f32]) -> u32 {
    logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i as u32)
}

/// Prefills the golden prompt, then decodes one row per step (teacher-forced
/// on tokens.bin, or greedy with --generate), drafting with DFlash2 before
/// every step; reports the accepted prefix per step against the sequence.
fn draft_run(args: &GoldenArgs, opened: &Opened, engine: &engine::GlmEngine<'_>, mut transport: Option<&mut SparkLink<'_>>,
    runtime: &tokio::runtime::Runtime) -> Result<()> {
    let drafter = engine.drafter.as_ref().context("--draft")?;
    let mut sequence: Vec<u32> = std::fs::read(args.golden.join("tokens.bin"))?
        .chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let prefill = args.prefill.unwrap_or(sequence.len() / 2).min(sequence.len() - 1);
    let end = match args.generate {
        Some(n) => {
            sequence.truncate(prefill);
            prefill + n
        }
        None => sequence.len(),
    };
    let mut placement = engine::PageAllocator::new(engine).admit(end + 1)?;
    let started = Instant::now();
    let logits = engine.prefill(&mut placement, &sequence[..prefill],
        transport.as_deref_mut().map(|t| (t, runtime)), None)?.context("drafting needs every target layer")?;
    let n = prefill.min(dflash::TAP_ROWS);
    drafter.update(&(0..n).map(|r| dflash::ContextRow { tap_row: r, slot: 0, position: prefill - n + r })
        .collect::<Vec<_>>())?;
    if args.generate.is_some() {
        sequence.push(argmax(&logits));
    }
    println!("prefill: {prefill} tokens in {:.2} s", started.elapsed().as_secs_f64());
    let (mut drafts, mut draft_seconds) = (Vec::new(), 0f64);
    let started = Instant::now();
    for position in prefill..end {
        let anchor = sequence[position];
        let timer = Instant::now();
        let draft = drafter.draft_device_diagnostic(&[dflash::DraftSeq { slot: 0, anchor, position, valid_from: 0 }],
            &engine.embedding, engine.draft_target_head()?)?;
        draft_seconds += timer.elapsed().as_secs_f64();
        drafts.push((position, draft.into_iter().next().context("draft")?));
        let logits = engine.verify(&mut [(&mut placement, 1)], &[anchor], transport.as_deref_mut().map(|t| (t, runtime)),
            None)?.context("decode needs every layer")?;
        drafter.update(&[dflash::ContextRow { tap_row: 0, slot: 0, position }])?;
        if args.generate.is_some() {
            sequence.push(argmax(&logits));
        }
    }
    let seconds = started.elapsed().as_secs_f64();
    let block = drafter.cfg.drafts();
    let mut histogram = vec![0usize; block + 1];
    let mut first_rank = [0usize; 16];
    for (position, draft) in &drafts {
        let truth = &sequence[position + 1..];
        if truth.len() < block {
            continue;
        }
        let accepted = draft.tokens.iter().zip(truth).take_while(|(d, t)| d == t).count();
        histogram[accepted] += 1;
        record_selector_rank(&mut first_rank, &draft.features);
    }
    let steps: usize = histogram.iter().sum();
    let accepted: usize = histogram.iter().enumerate().map(|(i, c)| i * c).sum();
    println!("drafts: {steps} steps, {accepted} drafted tokens accepted as a prefix ({:.2} per step, {:.1}% of {}), \
        histogram {histogram:?}, first-draft selector rank {first_rank:?}, {:.2} ms/draft, {:.1} ms/step",
        accepted as f64 / steps.max(1) as f64, 100.0 * accepted as f64 / (steps * block).max(1) as f64, steps * block,
        draft_seconds * 1e3 / drafts.len().max(1) as f64, seconds * 1e3 / drafts.len().max(1) as f64);
    if args.generate.is_some() {
        let text = cuteafd_loader_io::LoadedTokenizer::from_snapshot(&opened.snapshot)?
            .decode_ids(&sequence[prefill..], false).map(|d| d.text).unwrap_or_default();
        println!("generated: {text:?}");
    }
    Ok(())
}

fn record_selector_rank(histogram: &mut [usize; 16], features: &[[f32; 4]]) {
    if let Some(rank) = features.first().and_then(|f| histogram.get_mut(f[3] as usize)) { *rank += 1; }
}

/// Runs the drafter alone on the golden taps at reference.py's anchor
/// positions and compares tokens, selector features and final-norm rows.
fn draft_oracle(args: &GoldenArgs, opened: &Opened, engine: &engine::GlmEngine<'_>, dir: &std::path::Path) -> Result<()> {
    let drafter = engine.drafter.as_ref().context("--draft-oracle needs --draft")?;
    anyhow::ensure!(!drafter.token_only(), "--draft-oracle requires a selector-feature drafter; bundled dSpark has no selector oracle");
    let (hidden, block, drafts_per) = (opened.cfg.hidden, drafter.cfg.block, drafter.cfg.drafts());
    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("meta.json"))?)?;
    let positions: Vec<usize> = meta["positions"].as_array().context("positions")?.iter()
        .map(|p| p.as_u64().map(|p| p as usize).context("position")).collect::<Result<_>>()?;
    let words = |name: &str| -> Result<Vec<u32>> {
        Ok(std::fs::read(dir.join(name))?.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect())
    };
    let (ref_tokens, ref_features) = (words("drafts.bin")?, words("features.bin")?);
    let ref_hidden = bf16s(&std::fs::read(dir.join("hidden.bin"))?);
    let tokens: Vec<u32> = std::fs::read(args.golden.join("tokens.bin"))?
        .chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let layers: Vec<Vec<u8>> = drafter.cfg.taps.iter()
        .map(|l| std::fs::read(args.golden.join(format!("layer{l:02}.bin")))).collect::<std::io::Result<_>>()?;
    let row = hidden * 2;
    let width = layers.len() * row;
    let (mut done, mut exact, mut first, mut matched, mut worst, mut feature_error) = (0usize, 0, 0, 0, 1f64, 0f64);
    let mut draft_seconds = 0f64;
    for (index, &position) in positions.iter().enumerate() {
        // Context rows done..position through the tap buffer.
        while done < position {
            let n = (position - done).min(dflash::TAP_ROWS);
            let mut taps = vec![0u8; n * width];
            for r in 0..n {
                for (i, layer) in layers.iter().enumerate() {
                    taps[r * width + i * row..][..row].copy_from_slice(&layer[(done + r) * row..][..row]);
                }
            }
            drafter.put_taps(&taps)?;
            drafter.update(&(0..n).map(|r| dflash::ContextRow { tap_row: r, slot: 0, position: done + r })
                .collect::<Vec<_>>())?;
            // SAFETY: the oracle owns the stream; a following chunk reuses
            // the taps and context metadata read by this update.
            unsafe { engine.library.cuda_stream_synchronize(engine.stream)? };
            done += n;
        }
        let anchor = tokens[position];
        let timer = Instant::now();
        let draft = drafter.draft_device_diagnostic(&[dflash::DraftSeq { slot: 0, anchor, position, valid_from: 0 }],
            &engine.embedding, engine.draft_target_head()?)?.remove(0);
        draft_seconds += timer.elapsed().as_secs_f64();
        let reference = &ref_tokens[index * drafts_per..][..drafts_per];
        exact += usize::from(draft.tokens == reference);
        first += usize::from(draft.tokens[0] == reference[0]);
        matched += draft.tokens.iter().zip(reference).take_while(|(a, b)| a == b).count();
        let (cosine, _) = similarity(&bf16s(&drafter.last_hidden(1)?), &ref_hidden[index * block * hidden..][..block * hidden]);
        worst = worst.min(cosine);
        if draft.tokens[0] == reference[0] {
            let theirs = f32::from_bits(ref_features[index * drafts_per * 4]);
            feature_error = feature_error.max(f64::from((draft.features[0][0] - theirs).abs()));
        }
        if draft.tokens != reference {
            println!("position {position}: engine {:?} reference {reference:?}", draft.tokens);
        }
    }
    let n = positions.len();
    println!("draft oracle: {n} anchors, identical drafts {exact}/{n}, first draft {first}/{n}, matching prefix \
        {:.2} of {drafts_per}, worst final-norm cosine {worst:.6}, first-margin max error {feature_error:.4}, \
        {:.2} ms/draft", matched as f64 / n as f64, draft_seconds * 1e3 / n as f64);
    Ok(())
}

/// Several copies of the golden sequence verified in the same decode steps.
fn multi_run(args: &GoldenArgs, opened: &Opened, engine: &engine::GlmEngine<'_>, copies: usize,
    mut transport: Option<&mut SparkLink<'_>>, runtime: &tokio::runtime::Runtime) -> Result<()> {
    let vocab = opened.cfg.vocab_size;
    let tokens: Vec<u32> = std::fs::read(args.golden.join("tokens.bin"))?
        .chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let golden = crate::shared::golden_scores::read_reference_logits(&args.golden.join("logits.bin"), vocab)?;
    let prefill = args.prefill.unwrap_or(512);
    let mut pages = engine::PageAllocator::new(engine);
    let mut placements = Vec::new();
    for copy in 0..copies {
        let mut placement = pages.admit(tokens.len())?;
        let n = prefill - 37 * copy;
        engine.prefill(&mut placement, &tokens[..n],
            transport.as_deref_mut().map(|t| (t, runtime)), None)?;
        placements.push(placement);
    }
    let (mut agree, mut total) = (vec![0usize; copies], vec![0usize; copies]);
    loop {
        let counts: Vec<usize> = placements.iter().map(|p| bms_step_rows(engine, p.len, args.step_rows.min(tokens.len() - p.len)))
            .collect();
        if counts.contains(&0) {
            break;
        }
        let mut rows = Vec::new();
        for (p, &n) in placements.iter().zip(&counts) {
            rows.extend_from_slice(&tokens[p.len..p.len + n]);
        }
        let starts: Vec<usize> = placements.iter().map(|p| p.len).collect();
        let mut step: Vec<(&mut engine::GlmPlacement, usize)> = placements.iter_mut().zip(&counts).map(|(p, &n)| (p, n)).collect();
        let logits = engine.verify(&mut step, &rows,
            transport.as_deref_mut().map(|t| (t, runtime)), None)?.context("decode needs every layer")?;
        drop(step);
        engine.seal_committed(&placements.iter().zip(&starts).map(|(p, &start)| (p, start)).collect::<Vec<_>>())?;
        let mut offset = 0;
        for (copy, (&start, &n)) in starts.iter().zip(&counts).enumerate() {
            for r in 0..n {
                let ours = &logits[(offset + r) * vocab..][..vocab];
                let theirs = &golden[(start + r) * vocab..][..vocab];
                agree[copy] += usize::from(argmax(ours) == argmax(theirs));
                total[copy] += 1;
            }
            offset += n;
        }
    }
    println!("multi: {copies} copies, {} rows each per step: top-1 agreement per copy {:?}", args.step_rows,
        agree.iter().zip(&total).map(|(a, t)| format!("{:.1}% of {t}", 100.0 * *a as f64 / *t as f64)).collect::<Vec<_>>());
    Ok(())
}

/// `--token-check N`: prefill the golden prompt (--prefill tokens of it), then
/// [`crate::shared::token_io::gate`] over N greedy decode steps.
fn token_check(args: &GoldenArgs, opened: &Opened, engine: &engine::GlmEngine<'_>,
    mut transport: Option<&mut SparkLink<'_>>, runtime: &tokio::runtime::Runtime, steps: usize) -> Result<()> {
    ensure!(transport.is_some() || engine.skip_routed(), "--token-check needs Spark peers or --skip-routed-experts");
    let mut tokens: Vec<u32> = std::fs::read(args.golden.join("tokens.bin"))?
        .chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    if let Some(p) = args.prefill {
        tokens.truncate(p);
    }
    let mut allocator = engine::PageAllocator::new(engine);
    let mut placement = allocator.admit(tokens.len() + steps + 1)?;
    let mut last = None;
    for chunk in tokens.chunks(engine.prefill_capacity()) {
        last = engine.prefill_device(&mut placement, chunk, transport.as_deref_mut().map(|t| (t, runtime)), 1)?;
    }
    let last = last.context("--token-check needs every layer")?.row_host(&opened.library, 0)?;
    let first = cuteafd_core::TargetSamplingParams::greedy().select_token(&last, None, 0)? as u32;
    let result = crate::shared::token_io::gate(&opened.library, &engine.embedding, first, steps, |token| {
        let start = placement.len;
        let logits = engine.verify_device(&mut [(&mut placement, 1)], &[token], transport.as_deref_mut().map(|t| (t, runtime)))?
            .context("decode needs every layer")?;
        engine.seal_committed(&[(&placement, start)])?;
        Ok(logits)
    });
    allocator.release(placement);
    result
}

fn drafter_report(token_only: bool, tp2: bool, remote: Option<u8>, devices: &[i32],
    plan: &cuteafd_loader_placement::placement::planner::ResolvedPlan)
    -> Result<crate::shared::draft::report::DrafterLayout> {
    use crate::shared::draft::report::{self, Kind, Placement};
    let kind = if token_only { Kind::Dspark } else { Kind::Dflash2 };
    let placement = if tp2 { Placement::Split } else if remote.is_some() { Placement::Remote } else { Placement::Whole };
    report::admitted(kind, placement, remote.unwrap_or(0), devices, plan)
}

#[cfg(test)]
#[test]
fn glm_dflash_and_ml4_markov_report_their_resolved_homes() -> Result<()> {
    use crate::shared::draft::report::{Kind, Placement, Rank, tests::{owner, plan}};
    let local = drafter_report(false, false, None, &[4, 2], &plan(vec![owner(0, 1024)]))?;
    let split = drafter_report(false, true, None, &[4, 2], &plan(vec![owner(0, 600), owner(1, 500)]))?;
    let remote = drafter_report(true, false, Some(1), &[4, 2], &plan(vec![owner(1, 2048)]))?;
    assert_eq!((local.kind, local.placement, local.lead), (Kind::Dflash2, Some(Placement::Whole), Some(Rank::CudaRank(4))));
    assert_eq!((split.kind, split.placement, split.lead), (Kind::Dflash2, Some(Placement::Split), Some(Rank::CudaRank(4))));
    assert_eq!(split.ranks, vec![Rank::CudaRank(4), Rank::CudaRank(2)]);
    assert_eq!(split.arena_bytes, [600, 500]);
    assert_eq!((remote.kind, remote.placement, remote.lead), (Kind::Dspark, Some(Placement::Remote), Some(Rank::CudaRank(2))));
    assert_eq!(remote.arena_bytes, [2048]);
    Ok(())
}
