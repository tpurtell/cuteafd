//! Private #341 graphless physical qualification. This entire module and its
//! startup mode are test-only; no public command can request the mode.
use super::{GoldenArgs, EngineArgs, MoeStartupMode, MoeStartupPlan, Qwen4Architecture,
    Qwen4Config, mtp_golden, validate_moe_startup_args_for};
use anyhow::{ensure, Context, Result};
use clap::{CommandFactory, FromArgMatches, Parser};
use cuteafd_loader::placement::{
    families::qwen4::moe_plan::{CorePrograms, EmbeddingMapMeasurement, ExpertPrograms, Model, MoeExecution, MountMode, ProgramKit, QwenMoe},
    inventory::{ArchContext, PRO_TOTAL_BYTES, loaded_code_allowance},
    planner::{Baseline, Budget, Device, Domain, DriverPageTableModel, EmbeddingHome, Location, ResolvedPlan, serving::BlasHead},
};
use std::path::{Path, PathBuf};

#[derive(Parser)]
struct Invocation {
    #[command(flatten)]
    golden: GoldenArgs,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Ticket {
    argv: Vec<String>,
    mount: String,
    manifest_sha256: String,
    native_sha256: String,
    coordinator_receipt_sha256: String,
    spark_receipt_sha256: Option<String>,
    core_receipt_sha256: String,
    sparkinfer_revision: String,
    sparkinfer_source_tree_sha256: String,
    // The dry run can use an earlier sealed kit to demonstrate the recipe.
    // Physical qualification must bind the exact approved clean test binary.
    source_commit: String,
    dry_budgets: Vec<Budget>,
    /// CPU forecast assumption only. Physical admission observes live identity.
    #[serde(default)]
    assume_measured_embedding_map: bool,
}

pub(super) fn require_graphless(args: &EngineArgs) -> Result<()> {
    use crate::shared::{decode_graph::DecodeGraphBuckets, prefill_packing::PackingMode};
    ensure!(!args.decode_graphs && args.decode_graph_buckets == DecodeGraphBuckets::Off,
        "qualification requires --decode-graphs false --decode-graph-buckets off");
    ensure!(args.mtp == 0 && args.serving_encoder.is_none()
        && args.planner_media_weights.is_none() && args.planner_media_cache_bytes == 0
        && args.kv_format == cuteafd_core::GqaRowServingLayout::Fp8
        && args.core_view == cuteafd_loader::plan::checkpoint::CoreView::Original
        && args.prefill_packing == PackingMode::Exact,
        "qualification is graphless original BF16 core/FP8 KV, exact packing, text-only, MTP off");
    ensure!(args.experts_snapshot.is_none() && args.max_context > 0 && args.pool_tokens > 0
        && args.prefill_units.is_some() && args.prefill_waves > 0 && args.onboard.is_some(),
        "qualification requires the same checkpoint and explicit context, pool, unit/waves and onboarding");
    Ok(())
}

fn parse(ticket: &Ticket) -> Result<GoldenArgs> {
    use clap::parser::ValueSource;
    let matches = Invocation::command().try_get_matches_from(
        std::iter::once("private-host-qualification").chain(ticket.argv.iter().map(String::as_str)))?;
    // Defaults or environment values do not count as explicit selection.
    for id in ["decode_graphs", "decode_graph_buckets", "embed_placement", "window",
        "core_view", "max_context", "pool_tokens", "prefill_units", "prefill_waves", "onboard",
        "prefill_packing", "mtp", "kv_format", "device", "snapshot", "native_lib", "manifest"] {
        ensure!(matches.value_source(id) == Some(ValueSource::CommandLine),
            "qualification requires explicit command-line {id}");
    }
    let args = Invocation::from_arg_matches(&matches)?.golden;
    require_graphless(&args.engine)?;
    ensure!(args.nll && args.save_logits.is_some() && args.window.is_some()
        && args.graph_census_trial_cap.is_none() && args.graph_census_jsonl.is_none()
        && args.graph_census_verify_rows.is_empty()
        && !args.replay_check && args.packed_check.is_none() && !args.wide_batch
        && args.prefill.is_none() && !args.teacher_force && args.spec_keep.is_none()
        && args.mtp_oracle.is_none() && args.token_check.is_none() && args.spec_decode.is_none()
        && args.resume_at.is_empty() && args.bench_prefill == 0 && args.bench_decode == 0,
        "qualification only runs the sealed generated-target scoring path");
    let output = args.save_logits.as_deref().unwrap();
    ensure!(output.is_absolute() && !output.try_exists()?
        && output.parent().is_some_and(Path::is_dir),
        "qualification output needs a new absolute directory beneath an existing parent");
    Ok(args)
}

fn ticket() -> Result<Ticket> {
    let path = PathBuf::from(std::env::var_os("CUTEAFD_QWEN_HOST_QUAL_TICKET")
        .context("set CUTEAFD_QWEN_HOST_QUAL_TICKET to the private JSON ticket")?);
    Ok(serde_json::from_slice(&std::fs::read(path)?)?)
}

fn mount(args: &EngineArgs, expected: &str) -> Result<MountMode> {
    use crate::shared::experts::rtx::push::PushPolicy;
    let actual = match PushPolicy::for_snapshot(&args.snapshot)? {
        PushPolicy::Mount => MountMode::DirectMount,
        PushPolicy::Required => MountMode::PushGroup,
    };
    let label = match actual { MountMode::DirectMount => "direct", MountMode::PushGroup => "required-push" };
    ensure!(label == expected, "qualification mount policy {label} differs from ticket {expected}");
    Ok(actual)
}

fn verify_identity(args: &GoldenArgs, ticket: &Ticket) -> Result<cuteafd_bench::reference::Reference> {
    use cuteafd_bench::fidelity_rows::sha256;
    let reference = mtp_golden::moe_target(&args.golden, &args.engine.snapshot)?;
    let window = reference.windows.first().context("no sealed generated window")?;
    ensure!(args.window.as_deref() == Some(window.id.as_str()), "qualification window differs from sealed pilot");
    let rows = mtp_golden::moe_rows(&args.golden, std::slice::from_ref(window))?;
    // Verify the full row payload, not only the manifest, before loading CUDA.
    for row in &rows.windows {
        ensure!(row.path.components().all(|c| matches!(c, std::path::Component::Normal(_))),
            "unsafe reference row path");
        ensure!(sha256(&args.golden.join("rows").join(&row.path))? == row.sha256,
            "sealed generated row payload differs");
    }
    ensure!(sha256(&args.engine.manifest)? == ticket.manifest_sha256
        && sha256(&args.engine.native_lib)? == ticket.native_sha256,
        "qualification native role/manifest digest differs");
    Ok(reference)
}

fn verify_kit(args: &EngineArgs, ticket: &Ticket, plan: &MoeStartupPlan, physical: bool)
    -> Result<(ExpertPrograms, CorePrograms)> {
    let kit = ProgramKit::beside(&args.manifest).context("qualification ProgramKit")?;
    let (expert, core) = kit.open_with_native_lib(plan.shape.sparks > 0, Some(&args.native_lib))?;
    let coord = expert.coordinator_identity();
    let spark = expert.spark_identity();
    for role in std::iter::once(coord).chain(spark) {
        ensure!(role.sparkinfer_revision.as_deref() == Some(ticket.sparkinfer_revision.as_str())
            && role.sparkinfer_source_tree_sha256.as_deref() == Some(ticket.sparkinfer_source_tree_sha256.as_str()),
            "qualification role pin differs from ticket");
    }
    ensure!(coord.receipt_sha256 == ticket.coordinator_receipt_sha256
        && spark.map(|r| r.receipt_sha256.as_str()) == ticket.spark_receipt_sha256.as_deref()
        && core.receipt_sha256() == ticket.core_receipt_sha256,
        "qualification role/core receipt differs from ticket");
    if physical {
        let lock: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"), "/../../../third_party/sparkinfer.lock.json")))?;
        ensure!(lock["revision"].as_str() == Some(ticket.sparkinfer_revision.as_str())
            && lock["source_tree_sha256"].as_str() == Some(ticket.sparkinfer_source_tree_sha256.as_str()),
            "physical qualification requires the test binary's exact pinned SparkInfer source");
    }
    println!("qualification roles {}", serde_json::json!({
        "coordinator": coord, "spark": spark, "core_receipt_sha256": core.receipt_sha256(),
    }));
    Ok((expert, core))
}

const MEASURED_MAP_UUID: &str = "GPU-95f8f212-9131-df99-fd53-7535965197d7";

fn measured_map_forecast_identity() -> EmbeddingMapMeasurement<'static> {
    EmbeddingMapMeasurement {
        uuid: MEASURED_MAP_UUID, driver: "595.91.07", cuda_driver: "13.2",
        cuda_runtime: "13.2", arch: "sm_120", module_loading: "LAZY",
    }
}

/// Private physical path only: match the actual CUDA ordinal to the measured
/// NVML identity, never the NVML index or a ticket's assumed CPU identity.
/// Missing identity keeps the existing unqualified forecast.
pub(super) fn apply_measured_embedding_map<'a>(recipe: QwenMoe<'a>,
    library: &cuteafd_ffi::NativeLibrary, plan: &MoeStartupPlan) -> QwenMoe<'a> {
    if plan.shape.embedding_home != EmbeddingHome::HostPinned || plan.devices.len() != 1 {
        return recipe;
    }
    let id = plan.devices[0];
    let Ok(info) = library.cuda_device_info(id) else { return recipe };
    let Some(pci) = library.cuda_device_pci_bus_id(id) else { return recipe };
    if !pci.eq_ignore_ascii_case("0000:E1:00.0") { return recipe; }
    let Ok(nvml) = cuteafd_ffi::nvml::Nvml::open() else { return recipe };
    let Ok(devices) = nvml.devices() else { return recipe };
    let Some(gpu) = devices.iter().find(|d| d.identity.uuid == MEASURED_MAP_UUID
        && d.identity.pci_bus_id.eq_ignore_ascii_case("00000000:E1:00.0")) else { return recipe };
    let Ok(version) = std::fs::read_to_string("/proc/driver/nvidia/version") else { return recipe };
    let Some(driver) = version.lines().next().and_then(|line| line.split_whitespace()
        .skip_while(|part| *part != "x86_64").nth(1)) else { return recipe };
    if info.cuda_available != 1 || info.integrated != 0 || info.can_map_host_memory != 1
        || info.unified_addressing != 1 { return recipe; }
    let text = |chars: &[std::ffi::c_char]| String::from_utf8_lossy(&chars.iter()
        .take_while(|&&c| c != 0).map(|&c| c as u8).collect::<Vec<_>>()).into_owned();
    let cuda_driver = text(&info.driver_version);
    let cuda_runtime = text(&info.runtime_version);
    let arch = format!("sm_{}{}", info.compute_capability_major, info.compute_capability_minor);
    let module_loading = std::env::var("CUDA_MODULE_LOADING").unwrap_or_default();
    recipe.with_embedding_map_measurement(EmbeddingMapMeasurement {
        uuid: &gpu.identity.uuid, driver, cuda_driver: &cuda_driver,
        cuda_runtime: &cuda_runtime, arch: &arch, module_loading: &module_loading,
    })
}

pub(super) fn verify_admitted(plan: &MoeStartupPlan, solved: &ResolvedPlan, exec: &MoeExecution) -> Result<()> {
    ensure!(!plan.shape.graphs && !plan.shape.live_core
        && exec.graph_reserves.len() == plan.devices.len() && exec.graph_reserves.iter().all(|r| r.bytes == 0),
        "qualification must not charge or use a GPU-only graph reserve");
    ensure!(exec.embedding_home == plan.shape.embedding_home && exec.embedding_bytes > 0,
        "qualification solved a different embedding home");
    let pinned: Vec<_> = solved.facts.allocations.iter().filter(|a| a.id == "qwen.host.embedding").collect();
    let maps: Vec<_> = solved.facts.driver_page_tables.iter().filter(|m| m.backing == "qwen.host.embedding").collect();
    if exec.embedding_home == EmbeddingHome::HostPinned {
        ensure!(pinned.len() == 1 && pinned[0].location == Location::PINNED
            && pinned[0].view.is_none() && pinned[0].bytes == exec.embedding_bytes
            && exec.host.host_embedding == exec.embedding_bytes && maps.len() == plan.devices.len(),
            "qualification requires exactly one pinned backing and a map on every rank");
        for rank in 0..plan.devices.len() {
            ensure!(maps.iter().filter(|m| m.location == Location::coordinator(rank as u8)
                && matches!(m.model, DriverPageTableModel::Sm120Portable | DriverPageTableModel::Sm120PortableQwenEmbedding970Mib)
                && m.mapped_bytes == exec.embedding_bytes).count() == 1,
                "qualification missing unique portable mapping at rank {rank}");
        }
    } else {
        ensure!(exec.embedding_home == EmbeddingHome::Device(0) && pinned.is_empty()
            && maps.is_empty() && exec.host.host_embedding == 0, "GPU control charged host embedding");
    }
    println!("qualification admitted {}", serde_json::json!({
        "home": format!("{:?}", exec.embedding_home), "embedding_bytes": exec.embedding_bytes,
        "devices": plan.devices, "pinned": pinned, "portable_maps": maps,
        "map_bytes": maps.iter().map(|m| m.bytes()).collect::<Vec<_>>(),
        "core_arenas": exec.core_arenas, "graph_reserves": exec.graph_reserves,
        "pool_tokens": solved.pool_tokens, "onboard_layers": exec.onboard_layers,
        "phases": solved.phases,
    }));
    Ok(())
}

fn prepare(args: &GoldenArgs, ticket: &Ticket) -> Result<(Model, MoeStartupPlan, cuteafd_bench::reference::Reference)> {
    let reference = verify_identity(args, ticket)?;
    let cfg = Qwen4Config::read(&args.engine.snapshot)?;
    ensure!(cfg.architecture == Qwen4Architecture::Moe, "qualification requires Qwen4 MoE");
    let mode = mount(&args.engine, &ticket.mount)?;
    let plan = validate_moe_startup_args_for(&args.engine, &cfg, mode,
        MoeStartupMode::GraphlessEmbeddingQualification)?;
    let model = Model::open(&args.engine.snapshot)?;
    ensure!(model.geometry() == &cfg, "qualification model geometry mismatch");
    let window = &reference.windows[0];
    println!("qualification identity {}", serde_json::json!({
        "checkpoint":args.engine.snapshot, "reference_sha256":mtp_golden::MOE_REFERENCE_SHA256,
        "window":window.id,"score_from":window.score_from,"generated_rows":window.positions.len(),
        "set_sha256":reference.set_sha256,"mount":ticket.mount,"manifest_sha256":ticket.manifest_sha256,
        "native_sha256":ticket.native_sha256,"test_build":env!("CUTEAFD_BUILD_COMMIT"),
        "requested_build":ticket.source_commit,
    }));
    Ok((model, plan, reference))
}

fn require_dry_budgets(budgets: &[Budget], rtx: usize, sparks: usize) -> Result<()> {
    use std::collections::BTreeSet;
    // One physical host budget owns both host/pinned domains; each coordinator
    // and Spark has its own singleton domain budget. No duplicate/mixed groups.
    let mut expected = BTreeSet::from([BTreeSet::from([Location::HOST, Location::PINNED])]);
    for rank in 0..rtx {
        expected.insert(BTreeSet::from([Location::coordinator(u8::try_from(rank)?)]));
    }
    for rank in 0..sparks {
        expected.insert(BTreeSet::from([Location { device: Device::Spark(u8::try_from(rank)?), domain: Domain::Managed }]));
    }
    ensure!(!budgets.is_empty() && budgets.len() == expected.len(),
        "dry-run requires exactly one budget per physical host/coordinator/Spark device");
    let mut ids = BTreeSet::new();
    for budget in budgets {
        ensure!(matches!(&budget.baseline, Baseline::Forecast { assumed: true, source, .. } if !source.trim().is_empty()),
            "dry-run budgets must be explicitly labelled assumed forecasts, never physical samples");
        ensure!(!budget.id.trim().is_empty() && ids.insert(budget.id.as_str()),
            "dry-run budgets require distinct nonempty IDs");
        let locations: BTreeSet<_> = budget.locations.iter().copied().collect();
        ensure!(locations.len() == budget.locations.len() && expected.remove(&locations),
            "dry-run requires unique exact host/coordinator/Spark location groups");
    }
    ensure!(expected.is_empty(), "dry-run is missing an admitted device budget");
    Ok(())
}

fn verify_public_mode(args: &EngineArgs, cfg: &Qwen4Config, plan: &MoeStartupPlan) -> Result<()> {
    let public = super::validate_moe_startup_args(args, cfg, plan.shape.mount_mode);
    match plan.shape.embedding_home {
        EmbeddingHome::HostPinned => {
            let error = public.err().context("public startup unexpectedly accepts HostPinned")?;
            ensure!(error.to_string().contains("--embedding-placement host is unsupported until physical qualification"),
                "public HostPinned refused for an unrelated reason: {error:#}");
        }
        EmbeddingHome::Device(0) => {
            let public = public.context("private GPU control must remain an ordinary legal public startup")?;
            ensure!(public.shape == plan.shape && public.devices == plan.devices,
                "private GPU control changed ordinary public startup shape");
        }
        _ => anyhow::bail!("unexpected private embedding home"),
    }
    Ok(())
}

#[test]
#[ignore = "CPU-only real sealed checkpoint/reference/role forecast; needs private ticket"]
fn host_embedding_qualification_dry_run() -> Result<()> {
    let ticket = ticket()?;
    let args = parse(&ticket)?;
    let (model, mut plan, _) = prepare(&args, &ticket)?;
    let (expert, core) = verify_kit(&args.engine, &ticket, &plan, false)?;
    model.resolve_live_core(&mut plan.shape, args.engine.decode_graph_buckets.into(), true, true, &expert, &core)?;
    require_dry_budgets(&ticket.dry_budgets, plan.shape.rtx, plan.shape.sparks)?;
    let arch = ArchContext::for_device("sm_120", PRO_TOTAL_BYTES);
    let code = (0..plan.shape.rtx).map(|rank| {
        let selected = model.selected_programs(&plan.shape, &expert, &core, rank)?;
        Ok(loaded_code_allowance("qwen4moe", "fp8", plan.shape.rtx == 2, rank as u8, arch, Some(&selected)).bytes)
    }).collect::<Result<Vec<_>>>()?;
    let recipe = QwenMoe::new(&model, &plan.shape, ticket.dry_budgets, &expert, &core, code, BlasHead::TensorLt)?;
    let recipe = if ticket.assume_measured_embedding_map {
        println!("qualification assumes #8656 measured single RTX identity for CPU forecast only");
        recipe.with_embedding_map_measurement(measured_map_forecast_identity())
    } else { recipe };
    let solved = recipe.forecast()?;
    ensure!(solved.facts.driver_page_tables.iter().any(|m|
        m.model == DriverPageTableModel::Sm120PortableQwenEmbedding970Mib)
        == ticket.assume_measured_embedding_map,
        "qualification forecast measured embedding profile does not match the assumed identity/request");
    let exec = recipe.execution(&solved)?;
    verify_admitted(&plan, &solved, &exec)?;
    // HostPinned is private-only; GPU0 is intentionally a legal public control.
    // Assert the same request in both arms, including the exact refusal reason.
    verify_public_mode(&args.engine, model.geometry(), &plan)?;
    println!("qualification forecast only: no CUDA, no physical claim");
    Ok(())
}

#[test]
#[ignore = "physical GPU; requires master grant, exclusive hardware lease, exact clean source+role and private ticket"]
fn host_embedding_qualification_physical() -> Result<()> {
    ensure!(std::env::var("CUTEAFD_QWEN_HOST_QUAL_PHYSICAL").as_deref() == Ok("granted"),
        "explicit physical grant required");
    let ticket = ticket()?;
    ensure!(ticket.source_commit == env!("CUTEAFD_BUILD_COMMIT")
        && ticket.source_commit.len() == 40 && env!("CUTEAFD_BUILD_DIRTY") == "0",
        "qualification requires the ticket's exact clean built source");
    let args = parse(&ticket)?;
    let (_, plan, reference) = prepare(&args, &ticket)?;
    verify_kit(&args.engine, &ticket, &plan, true)?;
    let _ = tracing_subscriber::fmt().with_env_filter(
        tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into())).try_init();
    let opened = super::open(&args.engine)?;
    let result = opened.with_moe_engine_media_for(&args.engine, || Ok(Default::default()), None,
        MoeStartupMode::GraphlessEmbeddingQualification, |engine| {
            ensure!(!engine.use_graphs && !engine.bucketed, "qualification engine enabled graphs");
            engine.drain_state()?;
            println!("qualification physical {}", crate::shared::memory_report::report("qualification-loaded"));
            crate::shared::golden_kv::emit(&engine.golden_kv_records(), opened.cfg.vocab_size)?;
            super::score_fidelity(&args, &opened, engine, &reference.windows, Some(&reference))?;
            engine.prepare_serving_workspaces()?;
            ensure!(engine.configure_graph_cache()?.iter().all(|&bytes| bytes == 0),
                "graphless qualification configured a nonzero cache");
            engine.drain_state()?;
            println!("qualification physical {}", crate::shared::memory_report::report("qualification-drained"));
            Ok(())
        });
    println!("qualification physical {}", crate::shared::memory_report::report("qualification-unwound"));
    crate::shared::memory_report::finish(result)
}

fn valid_graphless_args() -> Result<EngineArgs> {
    let args = Invocation::try_parse_from(["qual", "--snapshot", "/unused", "--native-lib", "/unused",
        "--golden", "/unused", "--local-experts", "--embedding-placement", "host",
        "--device", "0", "--decode-graphs", "false", "--decode-graph-buckets", "off",
        "--prefill-packing", "exact", "--core-view", "original", "--gqa-kv-cache", "fp8",
        "--mtp", "0", "--max-context-tokens", "32768", "--pool-tokens", "32768",
        "--prefill-units", "128", "--prefill-waves", "1", "--rtx-expert-layers", "all"])?;
    Ok(args.golden.engine)
}

#[test]
fn host_embedding_qualification_guard_requires_explicit_controls() -> Result<()> {
    use crate::shared::{decode_graph::DecodeGraphBuckets, prefill_packing::PackingMode};
    use cuteafd_loader::plan::{checkpoint::CoreView, encoder::{EncoderKind, EncoderPlacement}};
    let valid = valid_graphless_args()?;
    require_graphless(&valid)?;
    let reject = |label: &str, change: fn(&mut EngineArgs), expected: &str| {
        let mut args = valid.clone();
        change(&mut args);
        let error = require_graphless(&args).expect_err(label).to_string();
        assert_eq!(error, expected, "{label}");
    };
    let graph = "qualification requires --decode-graphs false --decode-graph-buckets off";
    let mode = "qualification is graphless original BF16 core/FP8 KV, exact packing, text-only, MTP off";
    let geometry = "qualification requires the same checkpoint and explicit context, pool, unit/waves and onboarding";
    reject("graphs on", |a| a.decode_graphs = true, graph);
    reject("Auto is not graph-off", |a| a.decode_graph_buckets = DecodeGraphBuckets::Auto, graph);
    reject("bucket on", |a| a.decode_graph_buckets = DecodeGraphBuckets::On, graph);
    reject("native MTP", |a| a.mtp = 1, mode);
    reject("vision", |a| a.serving_encoder = Some(EncoderPlacement {
        kind: EncoderKind::Rtx { gpu: 0 }, weights: 1, scratch: 0, replicas: vec![],
        reason: "test control".into(), shortfall: 0,
    }), mode);
    reject("media weights", |a| a.planner_media_weights = Some((0, cuteafd_loader::placement::ResidentWeights(1))), mode);
    reject("media cache", |a| a.planner_media_cache_bytes = 1, mode);
    reject("different KV", |a| a.kv_format = cuteafd_core::GqaRowServingLayout::Bf16, mode);
    reject("compact core", |a| a.core_view = CoreView::K8Compact, mode);
    reject("unrestricted packing", |a| a.prefill_packing = PackingMode::Unrestricted, mode);
    reject("other experts checkpoint", |a| a.experts_snapshot = Some("/other".into()), geometry);
    reject("auto context", |a| a.max_context = 0, geometry);
    reject("auto pool", |a| a.pool_tokens = 0, geometry);
    reject("auto unit", |a| a.prefill_units = None, geometry);
    reject("auto waves", |a| a.prefill_waves = 0, geometry);
    reject("missing onboarding", |a| a.onboard = None, geometry);
    Ok(())
}

#[test]
fn host_embedding_qualification_public_and_private_modes_are_distinct() -> Result<()> {
    use crate::shared::token_io::EmbedPlacement;
    let hf = serde_json::from_str(include_str!("../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"))?;
    let cfg = Qwen4Config::from_moe_hf(&hf)?;
    let mut args = valid_graphless_args()?;
    let host = validate_moe_startup_args_for(&args, &cfg, MountMode::DirectMount,
        MoeStartupMode::GraphlessEmbeddingQualification)?;
    assert_eq!(host.shape.embedding_home, EmbeddingHome::HostPinned);
    verify_public_mode(&args, &cfg, &host)?;
    args.token_io.embed_placement = EmbedPlacement::Gpu;
    let gpu = validate_moe_startup_args_for(&args, &cfg, MountMode::DirectMount,
        MoeStartupMode::GraphlessEmbeddingQualification)?;
    assert_eq!(gpu.shape.embedding_home, EmbeddingHome::Device(0));
    verify_public_mode(&args, &cfg, &gpu)?;
    // Only the private qualification excludes graphful GPU0. The ordinary
    // public path must keep its existing graph-on GPU semantics.
    args.decode_graphs = true;
    let error = validate_moe_startup_args_for(&args, &cfg, MountMode::DirectMount,
        MoeStartupMode::GraphlessEmbeddingQualification).err().context("private graphful GPU0 accepted")?;
    assert_eq!(error.to_string(), "qualification requires --decode-graphs false --decode-graph-buckets off");
    let ordinary = super::validate_moe_startup_args(&args, &cfg, MountMode::DirectMount)?;
    assert!(ordinary.shape.graphs && ordinary.shape.embedding_home == EmbeddingHome::Device(0));
    Ok(())
}

#[test]
fn host_embedding_qualification_dry_budget_groups_are_exact() -> Result<()> {
    let budget = |id: &str, locations: Vec<Location>| Budget {
        id: id.into(), locations, physical_bytes: 1 << 30, logical_bytes: 1 << 30, headroom: 0,
        baseline: Baseline::Forecast { occupied: 0, source: "assumed test budget".into(), assumed: true },
    };
    let valid = vec![
        budget("host", vec![Location::HOST, Location::PINNED]),
        budget("rtx0", vec![Location::coordinator(0)]),
        budget("rtx1", vec![Location::coordinator(1)]),
        budget("spark0", vec![Location { device: Device::Spark(0), domain: Domain::Managed }]),
        budget("spark1", vec![Location { device: Device::Spark(1), domain: Domain::Managed }]),
    ];
    require_dry_budgets(&valid, 2, 2)?;
    require_dry_budgets(&valid[..2], 1, 0)?;
    let count = "exactly one budget per physical";
    let group = "unique exact host/coordinator/Spark location groups";
    let label = "explicitly labelled assumed forecasts";
    let reject = |budgets: &[Budget], expected: &str| {
        let error = require_dry_budgets(budgets, 2, 2).unwrap_err().to_string();
        assert!(error.contains(expected), "{error}");
    };
    reject(&[], count);
    reject(&valid[1..], count);
    let mut invalid = valid.clone();
    invalid.push(budget("extra", vec![Location::coordinator(2)]));
    reject(&invalid, count);
    invalid = valid.clone();
    invalid[2].locations = invalid[1].locations.clone();
    reject(&invalid, group);
    invalid = valid.clone();
    invalid[0].locations.push(Location::HOST);
    reject(&invalid, group);
    invalid = valid.clone();
    invalid[0].locations = vec![Location::HOST];
    reject(&invalid, group);
    invalid = valid.clone();
    invalid[4].locations = vec![Location { device: Device::Spark(2), domain: Domain::Managed }];
    reject(&invalid, group);
    invalid = valid.clone();
    invalid[2].id = invalid[1].id.clone();
    reject(&invalid, "distinct nonempty IDs");
    invalid = valid.clone();
    invalid[0].baseline = Baseline::Forecast { occupied: 0, source: " ".into(), assumed: true };
    reject(&invalid, label);
    invalid = valid.clone();
    invalid[2].baseline = Baseline::Forecast { occupied: 0, source: "unassumed".into(), assumed: false };
    reject(&invalid, label);
    invalid = valid.clone();
    invalid[4].baseline = Baseline::Sampled { free: 1, phase: cuteafd_loader::placement::planner::Phase::Load, source: "sample".into() };
    reject(&invalid, label);
    Ok(())
}
