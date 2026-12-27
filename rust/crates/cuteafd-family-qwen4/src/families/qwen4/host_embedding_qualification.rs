//! Private #754 physical embedding qualification. This entire module and its
//! startup mode are test-only; no public command can request the mode.
use super::{GoldenArgs, EngineArgs, MoeStartupMode, MoeStartupPlan, Qwen4Architecture,
    Qwen4Config, mtp_golden, validate_moe_startup_args_for};
use anyhow::{ensure, Context, Result};
use clap::{CommandFactory, FromArgMatches, Parser};
use cuteafd_loader_placement::{placement::inventory::ArchContext, placement::inventory::PRO_TOTAL_BYTES, placement::inventory::loaded_code_allowance, placement::planner::Baseline, placement::planner::Budget, placement::planner::Device, placement::planner::Domain, placement::planner::DriverPageTableModel, placement::planner::EmbeddingHome, placement::planner::Location, placement::planner::ResolvedPlan, placement::planner::serving::BlasHead};
use cuteafd_loader_qwen4::{placement::families::qwen4::moe_plan::CorePrograms, placement::families::qwen4::moe_plan::ExpertPrograms, placement::families::qwen4::moe_plan::Model, placement::families::qwen4::moe_plan::MoeExecution, placement::families::qwen4::moe_plan::MountMode, placement::families::qwen4::moe_plan::ProgramKit, placement::families::qwen4::moe_plan::QwenMoe};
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
}

// Identical diagnostic ceiling per coordinator in both arms. This is never
// a measured serving reserve, and cannot be used for an offline forecast.
pub(super) const TRIAL_BYTES: u64 = 1 << 30;

pub(super) fn require_controls(args: &EngineArgs) -> Result<()> {
    use crate::shared::{decode_graph::DecodeGraphBuckets, prefill_packing::PackingMode};
    ensure!(args.decode_graph_buckets == DecodeGraphBuckets::Off,
        "qualification requires --decode-graph-buckets off");
    ensure!(args.mtp == 0 && args.draft.is_none() && args.serving_encoder.is_none()
        && args.planner_media_weights.is_none() && args.planner_media_cache_bytes == 0
        && args.kv_format == cuteafd_core::GqaRowServingLayout::Fp8
        && args.core_view == cuteafd_loader_placement::plan::checkpoint::CoreView::Original
        && args.prefill_packing == PackingMode::Exact,
        "qualification is original BF16 core/FP8 KV, exact packing, text-only, MTP off");
    ensure!(!args.decode_graphs || (args.local_experts && args.peers.is_none()),
        "embedding graph trial requires local experts only");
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
    require_controls(&args.engine)?;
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
        let lock: serde_json::Value = serde_json::from_str(include_str!("../../../../../../third_party/sparkinfer.lock.json"))?;
        ensure!(lock["revision"].as_str() == Some(ticket.sparkinfer_revision.as_str())
            && lock["source_tree_sha256"].as_str() == Some(ticket.sparkinfer_source_tree_sha256.as_str()),
            "physical qualification requires the test binary's exact pinned SparkInfer source");
    }
    println!("qualification roles {}", serde_json::json!({
        "coordinator": coord, "spark": spark, "core_receipt_sha256": core.receipt_sha256(),
    }));
    Ok((expert, core))
}

pub(super) fn verify_admitted(plan: &MoeStartupPlan, solved: &ResolvedPlan, exec: &MoeExecution) -> Result<()> {
    ensure!(!plan.shape.live_core && exec.graph_reserves.len() == plan.devices.len()
        && exec.graph_reserves.iter().all(|r| if plan.shape.graphs {
            r.source == "golden graph-census trial cap" && r.bytes == TRIAL_BYTES
        } else { r.bytes == 0 }), "qualification requires an exact per-rank trial cap or graphs off");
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
                && m.model == DriverPageTableModel::Sm120Portable && m.mapped_bytes == exec.embedding_bytes).count() == 1,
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
        MoeStartupMode::EmbeddingQualification)?;
    let model = Model::open(&args.engine.snapshot)?;
    ensure!(model.geometry() == &cfg, "qualification model geometry mismatch");
    let window = &reference.windows[0];
    println!("qualification identity {}", serde_json::json!({
        "checkpoint":args.engine.snapshot, "reference_sha256":mtp_golden::MOE_REFERENCE_SHA256,
        "window":window.id,"score_from":window.score_from,"generated_rows":window.positions.len(),
        "set_sha256":reference.set_sha256,"mount":ticket.mount,"manifest_sha256":ticket.manifest_sha256,
        "native_sha256":ticket.native_sha256,"test_build":cuteafd_core::build_identity().commit(),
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
    ensure!(!args.engine.decode_graphs, "embedding graph trials require physical admission");
    let (model, mut plan, _) = prepare(&args, &ticket)?;
    let (expert, core) = verify_kit(&args.engine, &ticket, &plan, false)?;
    model.resolve_live_core(&mut plan.shape, args.engine.decode_graph_buckets.into(), true, true,
        args.engine.draft.is_some(), &expert, &core)?;
    require_dry_budgets(&ticket.dry_budgets, plan.shape.rtx, plan.shape.sparks)?;
    let arch = ArchContext::for_device("sm_120", PRO_TOTAL_BYTES);
    let code = (0..plan.shape.rtx).map(|rank| {
        let selected = model.selected_programs(&plan.shape, &expert, &core, rank)?;
        Ok(loaded_code_allowance("qwen4moe", "fp8", plan.shape.rtx == 2, rank as u8, arch, Some(&selected)).bytes)
    }).collect::<Result<Vec<_>>>()?;
    let recipe = QwenMoe::new(&model, &plan.shape, ticket.dry_budgets, &expert, &core, code, BlasHead::TensorLt)?;
    let solved = recipe.forecast()?;
    let exec = recipe.execution(&solved)?;
    verify_admitted(&plan, &solved, &exec)?;
    // HostPinned is private-only; GPU0 is intentionally a legal public control.
    // Assert the same request in both arms, including the exact refusal reason.
    verify_public_mode(&args.engine, model.geometry(), &plan)?;
    println!("qualification forecast only: no CUDA, no physical claim");
    Ok(())
}

// The fidelity dump above uses prefill. Independently feed the sealed generated
// suffix through single-row decode, staging each input token from the sealed window.
// Restart from the same prompt state for eager, capture and cached replay.
fn check_replay(engine: &super::engine::Qwen4Engine<'_>, window: &cuteafd_bench::reference::Window,
    devices: &[i32]) -> Result<()> {
    use crate::shared::decode_graph::device::{Cycle, snapshots};
    use sha2::{Digest, Sha256};
    let start = window.score_from;
    ensure!(start > 1 && window.positions.iter().map(|p| p.pos).eq(start..window.tokens.len()),
        "embedding replay needs the sealed contiguous generated suffix");
    let mut allocator = super::engine::Allocator::new(engine.pages, engine.slots, &engine.cfg);
    let mut prompt = allocator.admit(window.tokens.len() - 1)?;
    ensure!(prompt.slot == 0, "embedding replay snapshots slot 0, admitted slot {}", prompt.slot);
    for chunk in window.tokens[..start - 1].chunks(engine.prefill_rows) {
        engine.prefill_device(&mut prompt, chunk, None, None, 1)?;
    }
    let buffers = engine.graph_check_buffers(1);
    let before = engine.snapshot_device_buffers(&buffers)?;
    let run = |graphs: bool| -> Result<Vec<f32>> {
        let mut placement = prompt.clone();
        let mut rows = Vec::with_capacity(window.positions.len() * engine.cfg.vocab_size);
        for pos in start..window.tokens.len() {
            let mut group = [(&mut placement, &window.tokens[pos - 1..pos])];
            let logits = if graphs { engine.verify_device(&mut group, false)? }
                else { engine.verify_device_ungraphed(&mut group, false)? }
                .context("embedding replay missing logits")?;
            let row = logits.to_host(engine.library)?;
            ensure!(row.len() == engine.cfg.vocab_size && row.iter().all(|v| v.is_finite()),
                "embedding replay invalid logits at position {pos}");
            if graphs { engine.verify_graphed_greedy(&logits, &row, 1)?; }
            rows.extend(row);
        }
        Ok(rows)
    };
    let eager = run(false)?;
    let eager_state = engine.snapshot_device_buffers(&buffers)?;
    for replay in [false, true] {
        let pass = if replay { "replay" } else { "capture" };
        engine.restore_device_buffers(&buffers, &before)?;
        let prior = snapshots();
        let rows = run(true)?;
        ensure!(rows.iter().zip(&eager).all(|(a, b)| a.to_bits() == b.to_bits()),
            "embedding {pass} changed generated logits");
        ensure!(engine.snapshot_device_buffers(&buffers)? == eager_state,
            "embedding {pass} changed persistent cache/state bytes");
        let current = snapshots();
        ensure!(current.len() == devices.len(), "embedding {pass} graph owner count differs");
        for &device in devices {
            let old = prior.iter().find(|s| s.device == device).context("missing initial graph owner")?
                .cycles.get(&Cycle::Decode).copied().unwrap_or_default();
            let owner = current.iter().find(|s| s.device == device).context("missing graph owner")?;
            let now = owner.cycles.get(&Cycle::Decode).context("no decode graph activity")?;
            ensure!(!owner.hard_stopped && owner.reserve == TRIAL_BYTES && owner.charged <= TRIAL_BYTES,
                "embedding {pass} exceeded graph reserve on GPU {device}");
            if !replay {
                ensure!(now.captures > old.captures, "no decode capture on GPU {device}");
            } else {
                ensure!(now.hits >= old.hits + window.positions.len() as u64 && now.captures == old.captures
                    && now.misses == old.misses && now.eager_runs == old.eager_runs,
                    "incomplete cached decode replay on GPU {device}");
            }
        }
        if replay {
            let mut hash = Sha256::new();
            for v in rows { hash.update(v.to_le_bytes()); }
            println!("qualification graphs {}", serde_json::to_string(&current)?);
            println!("qualification replay {}", serde_json::json!({
                "window": window.id, "generated_rows": window.positions.len(),
                "logits_f32le_sha256": format!("{:x}", hash.finalize()),
            }));
        }
    }
    Ok(())
}

#[test]
#[ignore = "physical GPU; requires master grant, exclusive hardware lease, exact clean source+role and private ticket"]
fn host_embedding_qualification_physical() -> Result<()> {
    ensure!(std::env::var("CUTEAFD_QWEN_HOST_QUAL_PHYSICAL").as_deref() == Ok("granted"),
        "explicit physical grant required");
    let ticket = ticket()?;
    ensure!(ticket.source_commit == cuteafd_core::build_identity().commit()
        && ticket.source_commit.len() == 40 && cuteafd_core::build_identity().dirty() == "0",
        "qualification requires the ticket's exact clean built source");
    let args = parse(&ticket)?;
    let (model, plan, reference) = prepare(&args, &ticket)?;
    verify_public_mode(&args.engine, model.geometry(), &plan)?;
    let embedding_bytes = model.embedding_bytes(plan.shape.embedding_home)?;
    drop(model);
    verify_kit(&args.engine, &ticket, &plan, true)?;
    let _ = tracing_subscriber::fmt().with_env_filter(
        tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into())).try_init();
    let opened = super::open(&args.engine)?;
    let result = opened.with_moe_engine_media_for(&args.engine, |_| Ok(Default::default()), None,
        MoeStartupMode::EmbeddingQualification, |engine| {
            ensure!(engine.use_graphs == plan.shape.graphs && !engine.bucketed, "qualification graph route changed");
            engine.drain_state()?;
            println!("qualification physical {}", crate::shared::memory_report::report("qualification-loaded"));
            crate::shared::golden_kv::emit(&engine.golden_kv_records(), opened.cfg.vocab_size)?;
            super::score_fidelity(&args, &opened, engine, &reference.windows, Some(&reference))?;
            engine.prepare_serving_workspaces()?;
            let expected = if engine.use_graphs { TRIAL_BYTES } else { 0 };
            ensure!(engine.configure_graph_cache()? == vec![expected; plan.devices.len()],
                "qualification cache disagrees with per-rank admission");
            if engine.use_graphs {
                engine.warm_decode_graphs(args.engine.slots, false)?;
                check_replay(engine, &reference.windows[0], &plan.devices)?;
                if plan.shape.embedding_home == EmbeddingHome::HostPinned {
                    let ranks = plan.devices.iter().map(|&id|
                        crate::shared::memory::device::Device { library: engine.library, id }).collect::<Vec<_>>();
                    engine.embedding.verify_pinned_table(&ranks, embedding_bytes, "qwen.host", "embedding")?;
                } else {
                    engine.embedding.validate_residency(plan.devices[0], embedding_bytes)?;
                }
            }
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
    use cuteafd_loader_placement::plan::checkpoint::CoreView;
    use cuteafd_loader_plan::{plan::encoder::EncoderKind, plan::encoder::EncoderPlacement};
    let valid = valid_graphless_args()?;
    require_controls(&valid)?;
    let reject = |label: &str, change: fn(&mut EngineArgs), expected: &str| {
        let mut args = valid.clone();
        change(&mut args);
        let error = require_controls(&args).expect_err(label).to_string();
        assert_eq!(error, expected, "{label}");
    };
    let graph = "qualification requires --decode-graph-buckets off";
    let mode = "qualification is original BF16 core/FP8 KV, exact packing, text-only, MTP off";
    let geometry = "qualification requires the same checkpoint and explicit context, pool, unit/waves and onboarding";
    reject("remote graphs", |a| { a.decode_graphs = true; a.local_experts = false; },
        "embedding graph trial requires local experts only");
    reject("Auto is not graph-off", |a| a.decode_graph_buckets = DecodeGraphBuckets::Auto, graph);
    reject("bucket on", |a| a.decode_graph_buckets = DecodeGraphBuckets::On, graph);
    reject("native MTP", |a| a.mtp = 1, mode);
    reject("vision", |a| a.serving_encoder = Some(EncoderPlacement {
        kind: EncoderKind::Rtx { gpu: 0 }, weights: 1, scratch: 0, replicas: vec![],
        reason: "test control".into(), shortfall: 0,
    }), mode);
    reject("media weights", |a| a.planner_media_weights = Some((0, cuteafd_loader_placement::placement::ResidentWeights(1))), mode);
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
        MoeStartupMode::EmbeddingQualification)?;
    assert_eq!(host.shape.embedding_home, EmbeddingHome::HostPinned);
    verify_public_mode(&args, &cfg, &host)?;
    args.token_io.embed_placement = EmbedPlacement::Gpu;
    let gpu = validate_moe_startup_args_for(&args, &cfg, MountMode::DirectMount,
        MoeStartupMode::EmbeddingQualification)?;
    assert_eq!(gpu.shape.embedding_home, EmbeddingHome::Device(0));
    verify_public_mode(&args, &cfg, &gpu)?;
    args.decode_graphs = true;
    for placement in [EmbedPlacement::Gpu, EmbedPlacement::Host] {
        args.token_io.embed_placement = placement;
        let trial = validate_moe_startup_args_for(&args, &cfg, MountMode::PushGroup,
            MoeStartupMode::EmbeddingQualification)?;
        assert!(trial.shape.graphs && !trial.shape.live_core);
        verify_public_mode(&args, &cfg, &trial)?;
    }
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
    invalid[4].baseline = Baseline::Sampled { free: 1, phase: cuteafd_loader_placement::placement::planner::Phase::Load, source: "sample".into() };
    reject(&invalid, label);
    Ok(())
}
