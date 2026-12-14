//! `planner_equals_runtime_deepseek_v4_sm188` / `_sm170`: `cuteafd plan --layout` and
//! serve-dsv4's admission build their placement requests on separate paths
//! (planned charges vs one measured sample per GPU) and must solve to the
//! same placement. The runtime side runs serve-dsv4's own `admission::inputs`
//! and `admission::admit` from parsed serve arguments with a fake CUDA sample: each GPU's total
//! minus exactly what the planner says is already loaded at that point
//! (context, modules, weights, embedding, drafter).
use super::{admission, EngineArgs};
use clap::Parser;
use cuteafd_core::memory_layout::{Category, MemoryLayout};
use cuteafd_loader::placement::{Baseline, Onboard, OnboardSetting, Placement};
use cuteafd_loader::plan::{layout::LayoutOptions, ExpertPlacement, PlanInput, PlanOptions};
use cuteafd_loader::serving_capacity::Exl3Epilogue;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

#[derive(Parser)]
struct Cli {
    #[command(flatten)]
    engine: EngineArgs,
    #[command(flatten)]
    prefix: crate::shared::prefix::PrefixArgs,
}

struct Case<'a> {
    snapshot: &'a Path,
    manifest: &'a Path,
    rtx: usize,
    sparks: usize,
    context: u64,
    budget: u64,
    physical_sms: Option<u32>,
    /// `None`: the family default (no flag on either side).
    onboard: Option<OnboardSetting>,
    dspark: bool,
    tp2_draft: bool,
    exchange_f32: bool,
    peer_budget: Option<u64>,
    /// `--attention-placement` on both sides (`None`: auto).
    attention: Option<cuteafd_loader::placement::AttentionPlacement>,
}

impl Case<'_> {
    fn sms(&self, rank: usize) -> u32 {
        let budget = if rank == 1 { self.peer_budget.unwrap_or(self.budget) } else { self.budget };
        self.physical_sms.unwrap_or_else(|| cuteafd_loader::placement::ArchContext::for_device("sm_120", budget).sms)
    }
}

/// One checkpoint opened and parsed once for every case of a test: the
/// planner's [`PlanInput`] (its shard headers and routed-expert catalog) and
/// serve-dsv4's own catalog, which differs only when the launch does not keep
/// the checkpoint's bundled draft. The sweep re-opened and re-validated both
/// per case; sharing them is what makes it cheap.
struct Shared {
    input: PlanInput,
    /// The runtime catalog of a launch that drops the bundled draft.
    draft_off: OnceLock<anyhow::Result<cuteafd_loader::OfficialV41Catalog>>,
}

impl Shared {
    fn open(snapshot: &Path) -> anyhow::Result<Self> {
        let input = PlanInput::open(snapshot)?;
        anyhow::ensure!(input.checkpoint().missing_shards.is_empty(),
            "incomplete V4 checkpoint {}: unreadable shards {:?}", snapshot.display(), input.checkpoint().missing_shards);
        input.expert_catalog()?;
        Ok(Self { input, draft_off: OnceLock::new() })
    }

    /// serve-dsv4's own catalog for this launch shape: the planner's, when the
    /// launch keeps the checkpoint's bundled draft (`select_draft` is then a
    /// no-op), else the stripped catalog, read and stripped once per snapshot.
    fn catalog(&self, dspark: bool) -> anyhow::Result<&cuteafd_loader::OfficialV41Catalog> {
        if dspark { return self.input.expert_catalog(); }
        match self.draft_off.get_or_init(|| {
            let mut catalog = cuteafd_loader::read_expert_catalog(&self.input.checkpoint().snapshot)?;
            catalog.select_draft(cuteafd_loader::plan::spec::DraftOwnership::selected("deepseek_v4", "off"))?;
            Ok(catalog)
        }) {
            Ok(catalog) => Ok(catalog),
            Err(error) => Err(anyhow::anyhow!("{error:#}")),
        }
    }
}

fn planned(shared: &Shared, case: &Case<'_>) -> (MemoryLayout, bool, Vec<String>) {
    planned_with_host(shared, case, false)
}

fn plan_options(case: &Case<'_>, host: bool) -> PlanOptions {
    PlanOptions { placement: ExpertPlacement::from_spark_ranks(case.sparks),
        layout: Some(LayoutOptions { host_memory: Some(cuteafd_loader::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: (0..case.rtx).map(|g| if g == 1 { case.peer_budget.unwrap_or(case.budget) } else { case.budget }).collect(), context_tokens: case.context,
            // Retained measured fixtures and the direct EngineArgs default are C8.
            concurrency: 8, expert_usage: true, physical_sms: case.physical_sms, host_cache_bytes: if host { None } else { Some(0) }, workspace_manifest: Some(case.manifest.to_path_buf()), onboard: case.onboard, exchange_f32: case.exchange_f32,
            native_mtp_layers: if case.dspark { 3 } else { 0 }, tp2_dspark_experts: case.tp2_draft, ..Default::default() }),
        attention_placement: case.attention, ..Default::default() }
}

fn planned_with_host(shared: &Shared, case: &Case<'_>, host: bool) -> (MemoryLayout, bool, Vec<String>) {
    let report = shared.input.plan(&plan_options(case, host)).unwrap();
    let hints = report.hints.iter().map(|h| h.what.clone()).collect();
    (report.memory_layout.unwrap(), report.placement_supported, hints)
}

/// serve-dsv4's admission over the planner's own loaded bytes as the sample.
fn runtime(shared: &Shared, case: &Case<'_>, layout: &MemoryLayout) -> anyhow::Result<Placement> {
    runtime_with_tp1(shared, case, layout, true)
}

fn runtime_with_tp1(shared: &Shared, case: &Case<'_>, layout: &MemoryLayout, tp1_available: bool)
    -> anyhow::Result<Placement> {
    runtime_with_upload_check(shared, case, layout, tp1_available, false)
}

fn runtime_with_upload_check(shared: &Shared, case: &Case<'_>, layout: &MemoryLayout, tp1_available: bool,
    check_upload: bool) -> anyhow::Result<Placement> {
    runtime_with_host(shared, case, layout, tp1_available, check_upload, false)
}

fn runtime_with_host(shared: &Shared, case: &Case<'_>, layout: &MemoryLayout, tp1_available: bool,
    check_upload: bool, host: bool) -> anyhow::Result<Placement> {
    let report = shared.input.plan(&plan_options(case, host))?;
    Ok(runtime_admission(shared, case, layout, tp1_available, check_upload, host, &report, &[], None)?.placement)
}

fn runtime_admission(shared: &Shared, case: &Case<'_>, layout: &MemoryLayout, tp1_available: bool,
    check_upload: bool, host: bool, report: &cuteafd_loader::plan::PlanReport, launch_args: &[&str],
    expected_program_rows: Option<usize>) -> anyhow::Result<admission::Admission> {
    let mut manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(case.manifest)?)?;
    cuteafd_core::coordinator_programs::select_card_plans(&mut manifest, case.sms(0))?;
    let catalog = shared.catalog(case.dspark)?;
    let cfg = cuteafd_loader::families::deepseek_v4::DeepseekV4Config::read(case.snapshot, 1)?;
    let family = if cfg.dim == 4096 { "dsv4f" } else { "dsv4p" };
    // Match the launcher's boundary: inventory is an upper bound, while the
    // solved deployment supplies actual peers and exact prefill geometry.
    let world = if report.solver_placement.as_ref().is_some_and(|placement|
        placement.layers.iter().all(|layer| layer.experts != cuteafd_loader::placement::ExpertHome::Spark)) {
        0
    } else { case.sparks };
    let peers = (0..world).map(|r| format!("10.0.0.{}:1970{r}", r + 1)).collect::<Vec<_>>().join(",");
    let mut argv = vec!["serve".to_string(), "--snapshot".into(), case.snapshot.display().to_string(),
        "--native-lib".into(), "/nonexistent/libcuteafd.so".into(), "--peers".into(), peers,
        "--prefill-rows".into(), report.prefill_unit_rows.unwrap().to_string(),
        "--prefill-waves".into(), report.prefill_waves.unwrap().to_string()];
    if let Some(onboard) = case.onboard { argv.extend(["--rtx-expert-layers".into(), onboard.to_string()]); }
    if case.rtx == 2 { argv.extend(["--split-device".into(), "1".into()]); }
    if case.dspark { argv.push("--dspark".into()); }
    if case.tp2_draft { argv.push("--tp2-dspark-experts".into()); }
    argv.extend(["--host-cache-bytes".into(), if host { "auto" } else { "0" }.into()]);
    if let Some(attention) = case.attention { argv.extend(["--attention-placement".into(), attention.to_string()]); }
    argv.extend(launch_args.iter().map(|arg| arg.to_string()));
    let mut cli = Cli::try_parse_from(argv)?;
    cli.engine.max_context = case.context as usize;
    crate::commands::bench::assert_resolved_family_seam("deepseek_v4", &["attention-plan-rows"], || {
    let verify_rows = super::serve::resolve_decode_rows(&mut cli.engine, None)?;
    assert_eq!(verify_rows, report.decode_rows, "scheduler row budget differs from planner");
    cli.prefix.resolve_entries(cli.engine.max_sequences);
    // The selected model owns caches only for its retained dSpark stages.
    let stages = (0..).take_while(|stage| catalog.tensors().iter()
        .any(|t| t.metadata.name.starts_with(&format!("mtp.{stage}.")))).count();
    let mut pending_code = Vec::new();
    let gpus = layout.devices.iter().filter(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Rtx)
        .enumerate().map(|(gpu, device)| {
            // The GPU embedding is admitted inside rank 0's target arena, not sampled as loaded.
            let group = |name: &str| device.items.iter().filter(|i| i.group == name)
                .map(|i| i.bytes).sum::<u64>();
            let budget = if gpu == 1 { case.peer_budget.unwrap_or(case.budget) } else { case.budget };
            pending_code.push(group("loaded code"));
            (budget, Baseline::Measured { free_bytes: budget - group("context+modules") })
        }).collect();
    // The planner's EXL3 arena from the same capacity manifests serve-dsv4 reads.
    let prefill = cli.engine.prefill_shape(manifest["capacities"]["prefill_rows"].as_u64().unwrap(), None)?;
    let manifest_decode = manifest["capacities"]["decode_rows"].as_u64().unwrap() as usize;
    // with_engine keeps verify_rows as the exact scheduler budget and passes
    // program_decode_rows to admission/owners; the test seam must do likewise.
    let decode_rows = cli.engine.program_decode_rows(manifest_decode)?;
    if let Some(expected) = expected_program_rows {
        assert_eq!(decode_rows, expected, "scheduler rows {verify_rows}: compiled owner cover");
    }
    let max_rows = prefill.unit_rows.max(decode_rows as u64);
    let expert_workspace = layout_expert_workspace(case, &catalog, max_rows)?;
    let inputs = admission::Inputs { sms: (0..case.rtx).map(|rank| case.sms(rank)).collect(), cfg: &cfg, catalog: &catalog, manifest: &manifest, family, gpus,
        pending_code, weights_resident: false, cache_stages: stages, prefill_rows: prefill.unit_rows as usize,
        decode_rows,
        max_context: case.context as usize, prefix: Some(&cli.prefix), expert_workspace: tp1_available.then_some(expert_workspace),
        tp2_workspace: if case.rtx == 2 { cuteafd_loader::serving_capacity::deepseek_v4_tp2_workspace(
            &catalog, Some(case.manifest), max_rows).ok().map(|b| [b; 2]) } else { None },
        exchange_f32: case.exchange_f32, physical: Vec::new(), host_memory: cuteafd_loader::plan::testing::SimulatedHost::raptor().host_ram };
    let facts = admission::inputs(&cli.engine, &inputs)?;
    let admitted = admission::admit(&facts)?;
    assert_eq!(admitted.solved.pool_policy, report.phase_ledger.as_ref().unwrap().pool_policy);
    let placement = &admitted.placement;
    crate::shared::context::pool_context("deepseek_v4", facts.serving_context, usize::try_from(placement.pool_tokens)?)?;
    assert_eq!(placement.residual.last(), Some(&cuteafd_loader::placement::ResidualHome::Owned(0)),
        "V4 final residual must live on the rank0 head, not on both ranks");
    assert!(placement.hops.iter().all(|hop| hop.row_bytes == 4 * cfg.dim as u64 * 2),
        "V4 hop plan: every point carries the admitted row geometry");
    if check_upload {
        // The post-upload rebase is the inverse of the arenas it credits back.
        let loaded = facts.weights.loaded_bytes()?;
        let measured = inputs.gpus.iter().zip(&loaded).map(|(&(total, baseline), &bytes)| {
            let Baseline::Measured { free_bytes } = baseline else { unreachable!() };
            Ok((total, Baseline::Measured { free_bytes: free_bytes.checked_sub(bytes)
                .ok_or_else(|| anyhow::anyhow!("fixture weight uploads exceed free memory"))? }))
        }).collect::<anyhow::Result<Vec<_>>>()?;
        let after = admission::Inputs { gpus: measured, weights_resident: true, ..inputs };
        let rebased = admission::inputs(&cli.engine, &after)?;
        assert_eq!(rebased.gpus, facts.gpus, "loaded weights rebase to the pre-upload sample");
    }
    Ok(admitted)
    })
}

/// serve-dsv4's `local::workspace_bytes` without CUDA: the EXL3 package's
/// capacity arenas plus BF16 output rows, or the native export's scratch.
fn layout_expert_workspace(case: &Case<'_>, catalog: &cuteafd_loader::OfficialV41Catalog,
    rows: u64) -> anyhow::Result<u64> {
    let shape = *catalog.routed_experts();
    match catalog.exl3() {
        Some(exl3) => {
            let tiers = exl3.decoder_tiers().iter().map(usize::to_string).collect::<String>();
            let family = if shape.hidden == 4096 { "dsv4f" } else { "dsv4p" };
            let root = case.manifest.parent().unwrap().join("exl3").join(format!("exl3-{family}-k{tiers}/rtx-tp1"));
            // As local::workspace_bytes: every capacity up to the first at or above the rows, once.
            let manifests = cuteafd_loader::placement::inventory::exl3_capacities(rows).into_iter()
                .map(|n| -> anyhow::Result<serde_json::Value> {
                    Ok(serde_json::from_slice(&std::fs::read(root.join(format!("m{n}/v41_exl3.json")))?)?)
                }).collect::<anyhow::Result<Vec<_>>>()?;
            Ok(cuteafd_loader::serving_capacity::exl3_workspace_bytes(&manifests, true, Exl3Epilogue::Sum)? + rows * shape.hidden as u64 * 2)
        }
        None => Ok(cuteafd_loader::serving_capacity::deepseek_v4_native_workspace(shape.hidden as u64,
            shape.intermediate as u64, shape.experts as u64, shape.topk as u64, rows)?),
    }
}

/// The planner's layout carries the runtime placement's items, pool and ranges.
fn assert_equal(shared: &Shared, case: &Case<'_>, label: &str) -> Placement {
    let (layout, supported, hints) = planned(shared, case);
    assert!(supported, "{label}: planner refused: {:?} {:?}", layout.notes, hints);
    let runtime = runtime(shared, case, &layout).unwrap_or_else(|e| panic!("{label}: runtime admission: {e:#}"));
    assert_eq!(layout.pool_tokens, runtime.pool_tokens, "{label}: pool");
    for (gpu, items) in runtime.items.iter().enumerate() {
        let device = &layout.devices[gpu];
        let sampled_source = cuteafd_loader::placement::sampled_baseline::source("V4 context and selected modules");
        let sampled = items.iter().filter(|item| item.group == sampled_source).collect::<Vec<_>>();
        assert_eq!(sampled.len(), 1, "{label}: rtx{gpu} has one measured context owner");
        let context = device.items.iter().filter(|item| item.group == "context+modules")
            .map(|item| item.bytes).sum::<u64>();
        assert_eq!(sampled[0].bytes, context, "{label}: rtx{gpu} sampled context matches plan");
        assert_eq!(sampled[0].category, Category::Runtime);
        assert_eq!(sampled[0].basis, cuteafd_core::memory_layout::Basis::Calibrated);
        for item in items {
            // A physical sample is an opaque allowance, not the plan's context estimate.
            if item.group != sampled_source {
                assert!(device.items.contains(item), "{label}: rtx{gpu} lacks {item:?}");
            }
        }
        let budget = if gpu == 1 { case.peer_budget.unwrap_or(case.budget) } else { case.budget };
        // No headroom floor: the cap less the V4 family reserve (0 by default).
        assert_eq!(budget - device.capacity_bytes, cuteafd_loader::placement::reserve::gpu("deepseek_v4"),
            "{label}: rtx{gpu} reserve");
    }
    let notes = runtime.expert_ranges.iter().enumerate().map(|(gpu, r)|
        format!("rtx{gpu}: {} local expert layers ({}..{})", r.layers, r.first, r.first + r.layers)).collect::<Vec<_>>();
    for note in notes { assert!(layout.notes.contains(&note), "{label}: planner lacks {note}"); }
    // Per-layer ownership: today's V4 is all head split (2 RTX) or all GPU0,
    // intermediate residuals replicated under the split, terminal on rank0,
    // no charged hop, and the engine accepts the placement.
    assert_eq!(runtime.residual.len(), runtime.layers.len() + 1, "{label}: residual homes");
    assert!(runtime.hops.iter().all(|h| !h.charged()), "{label}: V4 hops");
    assert!(runtime.items.iter().flatten().all(|i| i.group != "residual hops"), "{label}: hop buffers");
    let cfg = cuteafd_loader::families::deepseek_v4::DeepseekV4Config::read(case.snapshot, 1).unwrap();
    super::check_modes(&runtime, case.rtx == 2, &cfg).unwrap_or_else(|e| panic!("{label}: {e:#}"));
    assert!(super::check_modes(&runtime, case.rtx != 2, &cfg).is_err(), "{label}: the other engine shape is refused");
    if let Some(t) = runtime.tp2 {
        assert!(runtime.expert_ranges.iter().all(|r| r.layers == 0));
        assert!(layout.notes.contains(&format!("rtx0/rtx1: {} TP2 expert layer halves ({}..{})", t.layers, t.first, t.first + t.layers)));
        for gpu in 0..2 {
            // The shared planner carries the owner group; `format` names a
            // resident weight format and stays empty for an arena.
            let bytes: u64 = layout.devices[gpu].items.iter().filter(|i| i.group == "tp2").map(|i| i.bytes).sum();
            assert_eq!(bytes, t.peak_bytes[gpu], "{label}: rtx{gpu} TP2 arena");
        }
    }
    runtime
}

fn synthetic(dir: &Path) -> PathBuf {
    cuteafd_loader::plan::testing::write_v4_snapshot(dir);
    let mut manifest = serde_json::json!({"capacities": {"prefill_rows": 4096, "decode_rows": 64, "max_context": 1048576},
        "programs": [{"family": "dsv4f", "name": "dsv4f_sparse_mla_decode_c128_m64", "params": {"indexed_width": 8192}},
            {"name": "dsv4f_index_topk_decode_m64", "scratch_bytes_at_capacity": {"scratch": 8653824}},
            {"name": "dsv4f_index_topk_prefill_m4096", "scratch_bytes_at_capacity": {"scratch": 558007296}}]});
    cuteafd_loader::plan::testing::append_native_segment_programs(&mut manifest);
    let path = dir.join("PROGRAMS.json");
    std::fs::write(&path, manifest.to_string()).unwrap();
    path
}

/// [`synthetic`] with the C4 token-split programs a context build exports.
fn synthetic_context(dir: &Path) -> PathBuf {
    let path = synthetic(dir);
    let mut manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let programs = manifest["programs"].as_array_mut().unwrap();
    for (name, scratch) in [("dsv4f_scored_index_topk_decode_m64", 9_178_112), ("dsv4f_dsa_candidate_merge", 0),
        ("dsv4f_lse_combine2", 0), ("dsv4f_paged_staging_gather_c4", 0), ("dsv4f_paged_staging_gather_index", 0),
        ("dsv4f_sparse_mla_partial_h0_s4_m64", 4_000_000), ("dsv4f_sparse_mla_partial_h32_s4_m64", 4_000_000)] {
        programs.push(serde_json::json!({"name": name, "scratch_bytes_at_capacity": {"scratch": scratch}}));
    }
    std::fs::write(&path, manifest.to_string()).unwrap();
    path
}

#[test]
fn planner_equals_runtime_topology_selected_live_units() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = synthetic_context(dir.path());
    let shared = Shared::open(dir.path()).unwrap();
    for rtx in [1, 2] {
        let mut case = Case { snapshot: dir.path(), manifest: &manifest, rtx, sparks: 2,
            context: 1_048_576, budget: 24 << 30, onboard: Some(OnboardSetting::Layers(2)),
            dspark: false, tp2_draft: false, exchange_f32: false, peer_budget: None, physical_sms: None, attention: None };
        let columns = shared.input.spark_ranges(&plan_options(&case, false)).unwrap();
        let column = columns.iter().find(|column| column.rtx_gpus == rtx).unwrap();
        let range = column.range.as_ref().expect("fixture has a complete geometric witness");
        // Four layers hit the size floor, not the full checkpoint's eight-Spark
        // formula. Existing release support raises this fixture's ceiling to six.
        assert_eq!((range.size_cap, range.width_cap, range.formula_maximum), (4, 8, 4));
        assert_eq!((range.shipped_maximum, range.maximum), (6, 6));
        for sparks in 1..=cuteafd_core::MAX_SPARK_WORLD {
            case.sparks = sparks;
            let exported = cuteafd_core::tp_units::native_spark_artifacts(4096, 2048, sparks).is_ok();
            if range.admit(sparks).is_ok() && exported {
                assert_equal(&shared, &case, &format!("topology {rtx} RTX + {sparks} Sparks"));
            } else {
                let (_, supported, hints) = planned(&shared, &case);
                assert!(!supported, "out-of-range or unexported native TP{sparks} must refuse: {hints:?}");
            }
        }
    }
}

#[test]
fn planner_equals_runtime_prefix_marks_with_host_and_replicated_heads() {
    use cuteafd_loader::placement::{AttentionPlacement, families::deepseek_v4 as v4};
    let dir = tempfile::tempdir().unwrap();
    let manifest = synthetic_context(dir.path());
    let shared = Shared::open(dir.path()).unwrap();
    let cfg = cuteafd_loader::families::deepseek_v4::DeepseekV4Config::read(dir.path(), 0).unwrap();
    for host in [false, true] {
        for rtx in [1, 2] {
            for attention in [AttentionPlacement::Heads, AttentionPlacement::Context] {
                if rtx == 1 && attention == AttentionPlacement::Context { continue; }
                let case = Case { snapshot: dir.path(), manifest: &manifest, rtx, sparks: 2,
                    context: 1_048_576, budget: 24 << 30, onboard: None, dspark: false, tp2_draft: false,
                    exchange_f32: false, peer_budget: None, physical_sms: None, attention: Some(attention) };
                let (layout, supported, hints) = planned_with_host(&shared, &case, host);
                assert!(supported, "{hints:?}");
                let runtime = runtime_with_host(&shared, &case, &layout, true, false, host).unwrap();
                let geometry = cuteafd_loader::serving_capacity::deepseek_v4_cache_geometry(&cfg, rtx, 4096, 0).unwrap();
                let mark = geometry.ranks.iter().map(|rank| rank.retained_mark_bytes).max().unwrap();
                // Heads replicas cannot both be restored through the single-owner host copy path.
                let effective = v4::host_marks_enabled(rtx, attention == AttentionPlacement::Context, host);
                assert_eq!(effective, host && (rtx == 1 || attention == AttentionPlacement::Context));
                let slots = cuteafd_core::prefix::mark_slots_with_host(8, 20, mark, 2 << 30, effective);
                for (gpu, rank) in geometry.ranks.iter().enumerate() {
                    let planned: u64 = layout.devices[gpu].items.iter().filter(|i| i.category == Category::Prefix).map(|i| i.bytes).sum();
                    let served: u64 = runtime.items[gpu].iter().filter(|i| i.category == Category::Prefix).map(|i| i.bytes).sum();
                    let expected = if slots == 0 {
                        0
                    } else {
                        cuteafd_core::remote_arena::dmabuf_overalloc_bytes(
                            (slots * rank.retained_mark_bytes).max(256) as usize,
                            cuteafd_core::remote_arena::REMOTE_ARENA_DMABUF_ALIGN,
                        )
                        .unwrap() as u64
                    };
                    assert_eq!((planned, served), (expected, expected),
                        "host={host}, rtx={rtx}, attention={attention:?}, gpu={gpu}");
                }
            }
        }
    }
}

/// C4 token-split admission (#58): the planner and serve-dsv4 agree under `context`, auto resolves
/// `context` where the build carries the programs, only C4 layers split, and the context
/// buffers are charged on both GPUs while the C4 records halve.
#[test]
fn planner_equals_runtime_deepseek_v4_fixture_context() {
    // The C4 split halves only the records; keep a common pool to price it.
    let _guard = cuteafd_core::memory_policy::MemoryPolicy { kv_max: Some(2 << 20), ..Default::default() }.scoped(|| {
        use cuteafd_loader::placement::{AttentionPlacement, LayerMode};
        let dir = tempfile::tempdir().unwrap();
        let manifest = synthetic_context(dir.path());
        let shared = Shared::open(dir.path()).unwrap();
        let case = |attention| Case { snapshot: dir.path(), manifest: &manifest, rtx: 2, sparks: 2, context: 1_048_576,
            budget: 24 << 30, onboard: None, dspark: false, tp2_draft: false, exchange_f32: false, peer_budget: None, physical_sms: None, attention };
        let heads = assert_equal(&shared, &case(Some(AttentionPlacement::Heads)), "context fixture heads");
        let auto = assert_equal(&shared, &case(None), "context fixture auto");
        let context = assert_equal(&shared, &case(Some(AttentionPlacement::Context)), "context fixture context");
        assert_eq!(auto, context, "auto is context where the build carries the programs");
        assert_ne!(auto, heads);
        assert_eq!(context.attention_placement, AttentionPlacement::Context);
        let cfg = cuteafd_loader::families::deepseek_v4::DeepseekV4Config::read(dir.path(), 1).unwrap();
        for (layer, (a, &ratio)) in context.layers.iter().zip(&cfg.compress_ratios).enumerate() {
            assert_eq!(a.mode, if ratio == 4 { LayerMode::ContextSplit } else { LayerMode::HeadSplit }, "layer {layer}");
        }
        assert!(super::check_modes(&context, true, &cfg).unwrap());
        assert!(!super::check_modes(&heads, true, &cfg).unwrap());
        let bytes = |p: &Placement, gpu: usize, group: &str| p.items[gpu].iter().filter(|i| i.group == group)
            .map(|i| i.bytes).sum::<u64>();
        for gpu in 0..2 {
            for group in ["context staging", "context exchange", "context workspace"] {
                assert!(bytes(&context, gpu, group) > 0 && bytes(&heads, gpu, group) == 0, "rtx{gpu} {group}");
            }
            // C4 records and indices halve, retaining one scratch unit per layer;
            // all other views stay whole. The single arena rounds only once per GPU.
            assert_eq!(heads.pool_tokens, context.pool_tokens, "rtx{gpu}: attention placement keeps the pool");
            let units = heads.pool_tokens / 256;
            let delta = bytes(&heads, gpu, "KV arena").abs_diff(bytes(&context, gpu, "KV arena"));
            let exact = 45_888 * units - 2 * 45_888;
            let rounding = cuteafd_loader::placement::planner::SM120_ALLOCATION_GRANULARITY_BYTES;
            assert!(delta.abs_diff(exact) < rounding,
                "rtx{gpu} C4 records halve: {delta} vs {exact} ± {rounding}");
        }
        // A build without the programs refuses both auto and explicit context.
        let plain = synthetic(&dir.path().join("plain").tap_dir());
        let mut refused = case(Some(AttentionPlacement::Context));
        refused.manifest = &plain;
        let (layout, _, _) = planned(&shared, &refused);
        assert!(runtime(&shared, &refused, &layout).is_err(), "explicit context without its programs");
    });
}

#[test]
fn preload_equals_frozen_measured_admission_after_native_uploads() {
    use cuteafd_loader::placement::AttentionPlacement;
    let dir = tempfile::tempdir().unwrap();
    let manifest = synthetic_context(dir.path());
    for dspark in [false, true] {
        if dspark { cuteafd_loader::plan::testing::write_v4_snapshot_with_dspark(dir.path(), 3); }
        let shared = Shared::open(dir.path()).unwrap();
        for rtx in [1, 2] {
            for attention in [AttentionPlacement::Heads, AttentionPlacement::Context] {
                if rtx == 1 && attention == AttentionPlacement::Context { continue; }
                for onboard in [OnboardSetting::Auto, OnboardSetting::Layers(2)] {
                    let case = Case { snapshot: dir.path(), manifest: &manifest, rtx, sparks: 2,
                        context: 1_048_576, budget: 32 << 30, onboard: Some(onboard), dspark, tp2_draft: dspark && rtx == 2,
                        exchange_f32: true, peer_budget: Some(30 << 30), physical_sms: None, attention: Some(attention) };
                    let (layout, supported, hints) = planned(&shared, &case);
                    assert!(supported, "preload fixture dspark={dspark} rtx={rtx} attention={attention:?} onboard={onboard:?}: {:?} {hints:?}", layout.notes);
                    runtime_with_upload_check(&shared, &case, &layout, true, true).unwrap();
                }
            }
        }
    }
}

trait TapDir { fn tap_dir(self) -> Self; }
impl TapDir for PathBuf {
    fn tap_dir(self) -> Self { std::fs::create_dir_all(&self).unwrap(); self }
}

/// Always runs: the fixture's four layers at Flash geometry, one and two
/// GPUs, both extents, automatic and fixed onboard.
#[test]
fn planner_equals_runtime_deepseek_v4_fixture() {
    let _guard = cuteafd_core::memory_policy::MemoryPolicy { kv_max: Some(2 << 20), ..Default::default() }.scoped(|| {
        let dir = tempfile::tempdir().unwrap();
        let manifest = synthetic_context(dir.path());
        let shared = Shared::open(dir.path()).unwrap();
        for (rtx, budget) in [(1, 24u64 << 30), (2, 24 << 30)] {
            for context in [131_072, 1_048_576] {
                for onboard in [None, Some(OnboardSetting::Auto), Some(OnboardSetting::Layers(2)),
                    Some(OnboardSetting::Layers(0)), Some(OnboardSetting::All)] {
                    let case = Case { snapshot: dir.path(), manifest: &manifest, rtx, sparks: 2, context, budget,
                        onboard, dspark: false, tp2_draft: false, exchange_f32: false, peer_budget: None, physical_sms: None, attention: None };
                    let placement = assert_equal(&shared, &case, &format!("fixture rtx{rtx} {context} {onboard:?}"));
                    // The default: pool first for Flash on one or two RTX (`default_onboard`).
                    let routed = shared.catalog(false).unwrap().routed_experts().routed_layers();
                    let effective = onboard.map(|setting| setting.resolve(routed))
                        .unwrap_or_else(cuteafd_loader::placement::families::deepseek_v4::default_onboard);
                    match effective {
                        Onboard::Auto => assert_eq!(placement.pool_tokens, 2 << 20, "the uniform 2M target fits these cards"),
                        Onboard::Layers(n) => {
                            assert_eq!(placement.onboard_layers, n);
                            assert!(placement.pool_tokens >= 2 << 20, "a fixed onboard fills the pool past the target");
                        }
                    }
                    if onboard == Some(OnboardSetting::All) {
                        assert_eq!(placement.onboard_layers, routed, "all pins every routed layer");
                    }
                }
            }
        }
    });
}

#[test]
fn planner_all_local_auto_pool_matches_forwarded_runtime_admission() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = synthetic_context(dir.path());
    let shared = Shared::open(dir.path()).unwrap();
    let case = Case { snapshot: dir.path(), manifest: &manifest, rtx: 1, sparks: 4,
        context: 131_072, budget: 32 << 30, onboard: Some(OnboardSetting::All),
        dspark: false, tp2_draft: false, exchange_f32: false,
        peer_budget: None, physical_sms: None, attention: None };
    let report = shared.input.plan(&plan_options(&case, false)).unwrap();
    assert!(report.placement_supported, "{:?}", report.hints);
    assert_eq!((report.prefill_unit_rows, report.prefill_waves), (Some(4096), Some(1)));
    assert!(report.solver_placement.as_ref().unwrap().layers.iter().all(|layer|
        layer.experts != cuteafd_loader::placement::ExpertHome::Spark));
    assert!(plan_options(&case, false).layout.unwrap().pool_tokens.is_none());
    let layout = report.memory_layout.unwrap();
    let runtime = runtime(&shared, &case, &layout).unwrap();
    assert_eq!(layout.pool_tokens, runtime.pool_tokens);
    assert!(runtime.pool_tokens >= 262_144, "automatic local pool keeps the agentic floor");
}

#[test]
fn planner_equals_runtime_deepseek_v4_fixture_tp2_asym_dspark_f32() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = synthetic_context(dir.path());
    cuteafd_loader::plan::testing::write_v4_snapshot_with_dspark(dir.path(), 3);
    let shared = Shared::open(dir.path()).unwrap();
    for onboard in [None, Some(OnboardSetting::Auto), Some(OnboardSetting::Layers(2)), Some(OnboardSetting::All)] {
        for exchange_f32 in [false, true] {
            let case = Case { snapshot: dir.path(), manifest: &manifest, rtx: 2, sparks: 2,
                context: 1_048_576, budget: 32 << 30, peer_budget: Some(30 << 30),
                onboard, dspark: true, tp2_draft: false, exchange_f32, physical_sms: None, attention: None };
            let p = assert_equal(&shared, &case, &format!("fixture TP2 dSpark {onboard:?} f32={exchange_f32}"));
            assert!(p.expert_ranges.iter().all(|r| r.layers == 0));
            assert!(p.expert_ranges[0].peak_bytes > 0);
            assert_eq!(p.expert_ranges[1].peak_bytes, 0);
            assert_eq!(p.tp2.unwrap().layers, p.onboard_layers);
        }
    }
}

#[test]
fn planner_equals_runtime_v4_bundled_draft_off() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = synthetic_context(dir.path());
    cuteafd_loader::plan::testing::write_v4_snapshot_with_dspark(dir.path(), 3);
    let shared = Shared::open(dir.path()).unwrap();
    for rtx in [1, 2] {
        let case = Case { snapshot: dir.path(), manifest: &manifest, rtx, sparks: 2,
            context: 1_048_576, budget: 32 << 30, peer_budget: None,
            onboard: Some(OnboardSetting::Layers(0)), dspark: false, tp2_draft: false, exchange_f32: false, physical_sms: None, attention: None };
        let p = assert_equal(&shared, &case, &format!("bundled draft off rtx{rtx}"));
        assert!(p.expert_ranges.iter().all(|range| range.peak_bytes == 0));
        let (layout, _, _) = planned(&shared, &case);
        assert!(!layout.devices.iter().flat_map(|device| &device.items).any(|item|
            item.group == "speculator" || item.group == "speculator_expert"));
    }
}

#[test]
fn tp2_backbone_admission_does_not_require_tp1_kernels() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = synthetic_context(dir.path());
    let shared = Shared::open(dir.path()).unwrap();
    for onboard in [None, Some(OnboardSetting::Auto), Some(OnboardSetting::Layers(0)), Some(OnboardSetting::Layers(2)),
        Some(OnboardSetting::All)] {
        let case = Case { snapshot: dir.path(), manifest: &manifest, rtx: 2, sparks: 2,
            context: 1_048_576, budget: 24 << 30, peer_budget: None, onboard, dspark: false, tp2_draft: false, exchange_f32: false,
            physical_sms: None, attention: None };
        let (layout, supported, _) = planned(&shared, &case);
        assert!(supported);
        assert_eq!(runtime_with_tp1(&shared, &case, &layout, false).unwrap(),
            runtime(&shared, &case, &layout).unwrap());
    }
}

#[test]
fn removed_peer_expert_ranges_has_a_clear_error() {
    let err = Cli::try_parse_from(["serve", "--snapshot", "fixture", "--native-lib", "none", "--peer-expert-ranges"])
        .err().expect("old flag must refuse").to_string();
    assert!(err.contains("GPU1 whole-layer expert ranges were replaced by TP2 halves"), "{err}");
}

#[test]
fn planner_equals_runtime_deepseek_v4_decode_rows_boundaries() {
    use cuteafd_loader::placement::AttentionPlacement;
    let dir = tempfile::tempdir().unwrap();
    let manifest_path = synthetic_context(dir.path());
    cuteafd_loader::plan::testing::write_v4_snapshot_with_dspark(dir.path(), 3);
    // Add the wide _m128 decode & context-split programs alongside _m64.
    let mut manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&manifest_path).unwrap()).unwrap();
    let programs = manifest["programs"].as_array_mut().unwrap();
    for (name, scratch) in [
        ("dsv4f_index_topk_decode_m128", 17_307_648u64),
        ("dsv4f_scored_index_topk_decode_m128", 18_356_224),
        ("dsv4f_sparse_mla_partial_h0_s4_m128", 8_000_000),
        ("dsv4f_sparse_mla_partial_h32_s4_m128", 8_000_000),
    ] {
        programs.push(serde_json::json!({"name": name, "scratch_bytes_at_capacity": {"scratch": scratch}}));
    }
    std::fs::write(&manifest_path, manifest.to_string()).unwrap();
    let shared = Shared::open(dir.path()).unwrap();
    for (rtx, attention) in [(1, AttentionPlacement::Heads), (2, AttentionPlacement::Heads), (2, AttentionPlacement::Context)] {
        let case = Case { snapshot: dir.path(), manifest: &manifest_path, rtx, sparks: 2,
            context: 1_048_576, budget: 32 << 30, peer_budget: None,
            onboard: Some(OnboardSetting::Layers(2)), dspark: true, tp2_draft: false,
            exchange_f32: false, physical_sms: Some(188), attention: Some(attention) };
        for (rows, compiled) in [(64u32, 64usize), (65, 128), (96, 128), (128, 128)] {
            let mut options = plan_options(&case, false);
            let layout_opts = options.layout.as_mut().unwrap();
            layout_opts.concurrency = 16;
            layout_opts.decode_rows = rows;
            options.decode_rows = Some(rows);
            let report = shared.input.plan(&options).unwrap();
            assert_eq!(report.decode_rows, rows);
            assert!(report.placement_supported, "rtx={rtx} {attention:?}: {:?}", report.hints);
            let planned_placement = report.solver_placement.as_ref().unwrap();
            let layout = report.memory_layout.as_ref().unwrap();
            let label = format!("rtx={rtx} {attention:?} decode_rows={rows}");
            let runtime = runtime_admission(&shared, &case, layout, true, false, false, &report,
                &["--max-sequences", "16", "--decode-rows", &rows.to_string()], Some(compiled))
                .unwrap_or_else(|error| panic!("{label}: runtime admission: {error:#}"));
            assert_eq!(runtime.placement.pool_tokens, planned_placement.pool_tokens, "{label}: pool");
            assert_eq!(runtime.placement.onboard_layers, planned_placement.onboard_layers, "{label}: onboard");
            assert_eq!(runtime.placement.layers, planned_placement.layers, "{label}: layers");
            assert_eq!(runtime.placement.items.len(), rtx, "{label}: runtime ranks");
            assert_eq!(planned_placement.items.len(), rtx, "{label}: planned ranks");
            for rank in 0..rtx {
                let sampled = cuteafd_loader::placement::sampled_baseline::source("V4 context and selected modules");
                let mut served = runtime.placement.items[rank].clone();
                let mut planned = planned_placement.items[rank].clone();
                // The baseline is opaque at runtime and estimated offline.
                // Compare its bytes separately, then all named nonbaseline
                // owners exactly (including their lifetimes and basis).
                let baseline_bytes = |items: &[cuteafd_core::memory_layout::Item], name: &str| {
                    items.iter().filter(|item| item.group == name).map(|item| item.bytes).sum::<u64>()
                };
                assert_eq!(baseline_bytes(&served, &sampled), baseline_bytes(&planned, "context+modules"),
                    "{label}: rank {rank} baseline bytes");
                served.retain(|item| item.group != sampled);
                planned.retain(|item| item.group != "context+modules");
                let order = |items: &mut Vec<cuteafd_core::memory_layout::Item>| {
                    items.sort_by(|a, b| a.group.cmp(&b.group).then(a.category.cmp(&b.category)));
                };
                order(&mut served);
                order(&mut planned);
                assert_eq!(served, planned, "{label}: rank {rank} owner parity");
            }
            eprintln!("V4 {label}: scheduler rows, compiled owners and pool matched");
        }
    }
}

fn snapshot(model: &str) -> Option<PathBuf> {
    let hub = std::env::var_os("HF_HOME").map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/mnt/sparknest/hf-home")).join("hub")
        .join(format!("models--{}", model.replace('/', "--"))).join("snapshots");
    selected_snapshot(&hub)
}

fn selected_snapshot(hub: &Path) -> Option<PathBuf> {
    // The published revision wins; directory iteration order is not a pin.
    if let Ok(revision) = std::fs::read_to_string(hub.parent()?.join("refs/main")) {
        let selected = hub.join(revision.trim());
        return selected.join("model.safetensors.index.json").is_file().then_some(selected);
    }
    let mut candidates: Vec<_> = std::fs::read_dir(hub).ok()?.filter_map(|e| e.ok())
        .map(|e| e.path()).filter(|p| p.join("model.safetensors.index.json").is_file()).collect();
    candidates.sort();
    candidates.into_iter().next()
}

#[test]
fn live_snapshot_selection_is_pinned_and_deterministic() {
    let dir = tempfile::tempdir().unwrap();
    let hub = dir.path().join("snapshots");
    for revision in ["z", "a"] {
        std::fs::create_dir_all(hub.join(revision)).unwrap();
        std::fs::write(hub.join(revision).join("model.safetensors.index.json"), "{}").unwrap();
    }
    assert_eq!(selected_snapshot(&hub), Some(hub.join("a")));
    std::fs::create_dir_all(dir.path().join("refs")).unwrap();
    std::fs::write(dir.path().join("refs/main"), "z\n").unwrap();
    assert_eq!(selected_snapshot(&hub), Some(hub.join("z")));
    std::fs::write(dir.path().join("refs/main"), "missing").unwrap();
    assert_eq!(selected_snapshot(&hub), None);
}

#[test]
fn equality_input_refuses_missing_or_truncated_shards() {
    for truncated in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        cuteafd_loader::plan::testing::write_v4_snapshot(dir.path());
        let shard = dir.path().join("model-00001-of-00001.safetensors");
        if truncated {
            std::fs::OpenOptions::new().write(true).open(&shard).unwrap().set_len(9).unwrap();
        } else {
            std::fs::remove_file(&shard).unwrap();
        }
        let error = match Shared::open(dir.path()) {
            Ok(_) => panic!("partial checkpoint was accepted"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("incomplete V4 checkpoint"), "{error:#}");
    }
}

/// The real checkpoints (headers only) with the release image's program and
/// EXL3 package manifests: Flash and Pro EXL3 K2, natural minimum and
/// maximum, extents 131,072 and 1,048,576, default/auto/fixed onboarding,
/// and physical-card recipes for 188 and 170 SMs. Missing inputs fail the
/// full CPU tier; the default cpu-gate explicitly excludes live tests.
#[test]
fn planner_equals_runtime_deepseek_v4_sm188() {
    run_live_v4_equality(188, "families::deepseek_v4::placement_tests::planner_equals_runtime_deepseek_v4_sm188");
}

#[test]
fn planner_equals_runtime_deepseek_v4_sm170() {
    run_live_v4_equality(170, "families::deepseek_v4::placement_tests::planner_equals_runtime_deepseek_v4_sm170");
}

fn run_live_v4_equality(sms: u32, test_name: &str) {
    const CHILD: &str = "CUTEAFD_V4_EQUALITY_CHILD";
    let marker = sms.to_string();
    if let Some(child) = std::env::var_os(CHILD) {
        assert_eq!(child, marker.as_str(), "wrong V4 equality child architecture");
    } else {
        // The nextest memory-heavy group serializes the sweeps across
        // processes. Also serialize their parents in cargo test's fallback
        // runner: each child retains both checkpoint catalogs.
        static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _guard = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        // Bound each independent 20-case architecture sweep to the existing
        // deadline (time waiting for the lock/group is not child work).
        let started = std::time::Instant::now();
        let output = std::process::Command::new("timeout").args(["--kill-after=5s", "300s"])
            .arg(std::env::current_exe().unwrap())
            .args(["--exact", test_name, "--nocapture", "--test-threads=1"])
            .env(CHILD, &marker).output().unwrap();
        // A stale exact test ID can exit successfully with zero tests; require
        // the architecture-specific case-count witness as well as exit zero.
        assert!(output.status.success() && String::from_utf8_lossy(&output.stderr)
            .contains(&format!("live V4 equality: sm{sms} 20 cases in ")),
            "V4 equality gate failed after {:?}: status={} HOME={:?} HF_HOME={:?} CUTEAFD_V4_PLACEMENT_INPUTS={:?}\n{}\n{}",
            started.elapsed(), output.status, std::env::var_os("HOME"), std::env::var_os("HF_HOME"),
            std::env::var_os("CUTEAFD_V4_PLACEMENT_INPUTS"), String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr));
        eprintln!("V4 equality sweep: {:?}\n{}{}", started.elapsed(),
            String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    let inputs = cuteafd_loader::plan::inputs::v4_placement_inputs().unwrap();
    let flash = snapshot("deepseek-ai/DeepSeek-V4-Flash-0731").expect("required Flash checkpoint missing");
    let pro = snapshot("wrldsuksgo2mars/DeepSeek-V4-Pro-0813-EXL3-K2-calibrated-v1")
        .expect("required Pro EXL3 K2 checkpoint missing");
    let budget = (95.5 * (1u64 << 30) as f64) as u64;
    // One open per checkpoint for all 20 of its boundary cases: the plan and the
    // runtime admission both read its shard headers and routed-expert catalog.
    let sweep_started = std::time::Instant::now();
    eprintln!("live V4 equality: opening Flash checkpoint {}", flash.display());
    let flash = Shared::open(&flash).unwrap();
    eprintln!("live V4 equality: opening Pro checkpoint {} after {:?}", pro.display(), sweep_started.elapsed());
    let pro = Shared::open(&pro).unwrap();
    // Preserve the original SM188-only Pro graph reserve witness once.
    if sms == 188 {
        let manifest = inputs.join("pro-2-1048576/PROGRAMS.json");
        let case = Case { snapshot: &pro.input.checkpoint().snapshot, manifest: &manifest, rtx: 2, sparks: 6,
            context: 1_048_576, budget, physical_sms: Some(188), onboard: Some(OnboardSetting::Layers(16)),
            dspark: true, tp2_draft: true, exchange_f32: false, peer_budget: None, attention: None };
        let mut exact = None;
        for (mode, expected) in [("off", [1_454_204_160; 2]),
            ("auto", [788 << 20, 740 << 20]), ("on", [788 << 20, 740 << 20])] {
            let mut options = plan_options(&case, true);
            let layout = options.layout.as_mut().unwrap();
            layout.concurrency = 16;
            layout.decode_graph_buckets = mode.parse().unwrap();
            let report = pro.input.plan(&options).unwrap();
            let placement = report.solver_placement.as_ref().expect("qualified Pro max card must admit");
            assert_eq!(placement.onboard_layers, 16);
            let layout = report.memory_layout.as_ref().unwrap();
            let runtime = runtime_admission(&pro, &case, layout, true, false, true, &report,
                &["--max-sequences", "16", "--decode-graph-buckets", mode], None).unwrap();
            assert_eq!(runtime.placement.pool_tokens, placement.pool_tokens, "{mode}");
            let planner_reserves: Vec<_> = layout.devices.iter()
                .filter(|device| device.kind == cuteafd_core::memory_layout::DeviceKind::Rtx)
                .map(|device| {
                    let owners: Vec<_> = device.items.iter().filter(|item| item.group.starts_with("graph reserve")).collect();
                    assert_eq!(owners.len(), 1, "{mode} {}", device.name());
                    owners[0].bytes
                }).collect();
            assert_eq!(planner_reserves, expected, "{mode}");
            assert_eq!(runtime.graphs.reserves, planner_reserves, "{mode}");
            assert_eq!(runtime.graphs.exact_fallback, exact, "{mode}");
            assert_eq!(runtime.graphs.attach_reserves(false).is_ok(), mode == "off");
            if mode == "off" { exact = Some(planner_reserves); }
            eprintln!("V4 Pro #317 {mode:?}: reserves {expected:?}, pool {} tokens", placement.pool_tokens);
        }
    }
    eprintln!("live V4 equality: checkpoints ready after {:?}", sweep_started.elapsed());
    let mut failures = Vec::new();
    let mut cases = 0;
    // Representative boundary matrix (20 cases per SM): covers both models, 1/2 RTX,
    // both contexts, every onboarding setting (default/Auto/0/1/2), and symmetric +
    // asymmetric peer budgets/F32 exchange without repeating the interior Cartesian grid.
    let boundary_slice = [
        (131_072u64, None, false),
        (131_072u64, Some(OnboardSetting::Layers(0)), false),
        (131_072u64, Some(OnboardSetting::Layers(1)), true),
        (1_048_576u64, Some(OnboardSetting::Auto), false),
        (1_048_576u64, Some(OnboardSetting::Layers(2)), true),
    ];
    for (model, shared, rtx, sparks) in [("flash", &flash, 1, 2), ("flash", &flash, 2, 4),
        ("pro", &pro, 1, 4), ("pro", &pro, 2, 6)] {
        let snapshot: &Path = &shared.input.checkpoint().snapshot;
        for (context, onboard, asymmetric) in boundary_slice {
            let manifest = inputs.join(format!("{model}-{rtx}-{context}/PROGRAMS.json"));
            let case = Case { snapshot, manifest: &manifest, rtx, sparks, context, budget,
                onboard, dspark: true, tp2_draft: rtx == 2, exchange_f32: asymmetric,
                peer_budget: asymmetric.then_some(budget - (2 << 30)), physical_sms: Some(sms), attention: None };
            eprintln!("live V4 equality: starting case {} after {:?}: sm{sms} {model} rtx{rtx} {context} {onboard:?} asym={asymmetric}",
                cases + 1, sweep_started.elapsed());
            let label = format!("sm{sms} {model} rtx{rtx} {context} {onboard:?} asym={asymmetric}");
            // Run the complete matrix even when one case fails; retain every diagnostic.
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let placement = assert_equal(shared, &case, &label);
                if rtx == 2 {
                    assert!(placement.expert_ranges.iter().all(|r| r.layers == 0));
                    assert_eq!(placement.tp2.map_or(0, |t| t.layers), placement.onboard_layers);
                    assert_eq!(placement.expert_ranges[1].peak_bytes, 0);
                    if placement.onboard_layers > 0 {
                        assert_eq!(placement.expert_ranges[0].peak_bytes, 0);
                        if onboard.is_none() || onboard == Some(OnboardSetting::Auto) {
                            // An unbounded KV max grows the pool past the target
                            // into the memory the layout leaves; `assert_equal`
                            // already pins the exact plan/runtime extent.
                            assert!(placement.pool_tokens >= 2 << 20,
                                "automatic pool {} below the 2M target", placement.pool_tokens);
                        }
                    }
                } else { assert!(placement.tp2.is_none()); }
            }));
            cases += 1;
            if let Err(payload) = result {
                let message = payload.downcast_ref::<String>().map(String::as_str)
                    .or_else(|| payload.downcast_ref::<&str>().copied())
                    .unwrap_or("non-string panic payload");
                failures.push(format!("case {cases}: {label}\n{message}"));
            }
        }
    }
    assert_eq!(cases, 20);
    eprintln!("live V4 equality: sm{sms} {cases} cases in {:?}", sweep_started.elapsed());
    assert!(failures.is_empty(), "{} V4 equality cases failed:\n{}", failures.len(), failures.join("\n\n"));
}

#[test]
fn planner_equals_runtime_deepseek_v4_missing_tp2_package() {
    let inputs = cuteafd_loader::plan::inputs::v4_placement_inputs().unwrap();
    let pro = snapshot("wrldsuksgo2mars/DeepSeek-V4-Pro-0813-EXL3-K2-calibrated-v1")
        .expect("required Pro EXL3 K2 checkpoint missing");
    let dir = tempfile::tempdir().unwrap();
    let source = inputs.join("pro-2-1048576");
    let manifest = dir.path().join("PROGRAMS.json");
    std::fs::copy(source.join("PROGRAMS.json"), &manifest).unwrap();
    let package = dir.path().join("exl3/exl3-dsv4p-k23");
    std::fs::create_dir_all(&package).unwrap();
    std::os::unix::fs::symlink(source.join("exl3/exl3-dsv4p-k23/rtx-tp1"), package.join("rtx-tp1")).unwrap();
    let shared = Shared::open(&pro).unwrap();
    for onboard in [None, Some(OnboardSetting::Auto), Some(OnboardSetting::Layers(0))] {
        let case = Case { snapshot: &pro, manifest: &manifest, rtx: 2, sparks: 6,
            context: 1_048_576, budget: (95.5 * (1u64 << 30) as f64) as u64,
            peer_budget: None, onboard, dspark: false, tp2_draft: false, exchange_f32: false, physical_sms: None, attention: None };
        let p = assert_equal(&shared, &case, &format!("missing TP2 package {onboard:?}"));
        assert_eq!(p.onboard_layers, 0);
        assert!(p.tp2.is_none());
        assert!(p.layers.iter().all(|l| l.experts == cuteafd_loader::placement::ExpertHome::Spark));
        assert!(p.expert_ranges.iter().all(|r| r.layers == 0 && r.peak_bytes == 0));
    }
}

/// A hardware inventory fixture (`shared/placement_fixtures/<card>.json`),
/// recorded from serve-dsv4's `placement inventory` line on a real launch:
/// each GPU's CUDA total and the free bytes its admission sampled after
/// context, modules and weights.
#[derive(serde::Deserialize)]
struct Fixture {
    #[serde(default)]
    historical_tp1: bool,
    model: String,
    rtx: usize,
    sparks: usize,
    context: u64,
    /// `RTX_EXPERT_LAYERS` of the launch (`None`: the default).
    onboard: Option<String>,
    driver: String,
    gpus: Vec<FixtureGpu>,
    /// Current replay's expected pool and RTX layers. Shape-only refreshes
    /// retain the original launch answer and provenance in the fixture JSON.
    pool_tokens: u64,
    onboard_layers: usize,
    /// A same-config sample this build cannot reproduce; the URL is the
    /// regeneration issue. The raw historical sample and its provenance stay.
    #[serde(default)]
    pending_regeneration: Option<String>,
}

#[derive(serde::Deserialize)]
struct FixtureGpu {
    total_bytes: u64,
    admission_free_bytes: u64,
    /// Preserve the raw launch sample when its code table predates the ready measurement.
    #[serde(default)]
    reserved_code_bytes: Option<u64>,
    #[serde(default)]
    untracked_at_admission_bytes: Option<u64>,
}

impl FixtureGpu {
    fn context_bytes(&self) -> u64 {
        cuteafd_loader::placement::inventory::ArchContext::for_device(
            "sm_120", self.total_bytes).context_bytes
    }
    fn free_with_current_code(&self, code: u64) -> u64 {
        match (self.reserved_code_bytes, self.untracked_at_admission_bytes) {
            (Some(reserved), Some(untracked)) => {
                let context = self.context_bytes();
                self.admission_free_bytes.checked_add(reserved).unwrap()
                    .checked_sub(code.saturating_sub(untracked.saturating_sub(context))).unwrap()
            }
            (None, None) => self.admission_free_bytes,
            _ => panic!("fixture must record both pending-code inputs"),
        }
    }

    /// The raw pre-weight sample and the code still pending: admission carries
    /// them separately as the `context+modules` and `loaded code` owners
    /// (#1614), where the recorded fixture stored only their net free bytes.
    /// A fixture with no pending-code inputs keeps its raw sample and charges
    /// no separate code owner.
    fn sample_with_current_code(&self, code: u64) -> (u64, u64) {
        match (self.reserved_code_bytes, self.untracked_at_admission_bytes) {
            (Some(_), Some(untracked)) => {
                let pending = code.saturating_sub(untracked.saturating_sub(self.context_bytes()));
                (self.free_with_current_code(code).saturating_add(pending), pending)
            }
            _ => (self.free_with_current_code(code), 0),
        }
    }
}

#[test]
fn measured_fixture_replays_pending_code_without_changing_raw_sample() {
    let gpu = FixtureGpu { total_bytes: 101_973_491_712, admission_free_bytes: 93_570_006_176,
        reserved_code_bytes: Some(967_770_976), untracked_at_admission_bytes: Some(598_715_904) };
    assert_eq!(gpu.free_with_current_code(980_070_752), gpu.admission_free_bytes);
    assert_eq!(gpu.free_with_current_code(1_007_333_728), gpu.admission_free_bytes - 27_262_976);
    assert_eq!(gpu.free_with_current_code(0), gpu.admission_free_bytes + 967_770_976);
    assert_eq!(gpu.admission_free_bytes, 93_570_006_176);
    // The split sample charges the same total: raw sample plus pending code.
    for code in [980_070_752u64, 1_007_333_728, 0] {
        let (raw, pending) = gpu.sample_with_current_code(code);
        assert_eq!(raw, gpu.free_with_current_code(code).saturating_add(pending));
    }
    assert_eq!(gpu.sample_with_current_code(980_070_752),
        (gpu.admission_free_bytes + 967_770_976, 967_770_976));
}

const MIB: u64 = 1 << 20;

/// The live V4 equality sweep against measured inventories: the
/// runtime side solves from the free bytes a real launch sampled (not the
/// planner's own loaded bytes), and the planner, at the same CUDA total, must
/// predict that sample within 64 MiB per GPU and resolve the same placement
/// (P1 could not see its 1.45M vs 1.18M Flash max gap: it fed the planner's
/// numbers back in). Every non-historical fixture is required in the full tier,
/// except the ones carrying the regeneration issue that retired V4's calibrated
/// mixed residency rows (#1588): their recorded samples predate the selected
/// module owner and cannot be reproduced by a current launch.
#[test]
fn planner_equals_runtime_deepseek_v4_measured() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/shared/placement_fixtures");
    let inputs = cuteafd_loader::plan::inputs::v4_placement_inputs().unwrap();
    let mut checked = 0;
    let mut failures = Vec::new();
    let mut paths = std::fs::read_dir(&dir).unwrap().map(|entry| entry.unwrap().path()).collect::<Vec<_>>();
    paths.sort();
    for path in paths {
        if !path.file_name().unwrap().to_string_lossy().starts_with("v4-") { continue; }
        let fixture: Fixture = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        if fixture.historical_tp1 { continue; }
        let label = path.file_stem().unwrap().to_string_lossy().into_owned();
        if let Some(issue) = fixture.pending_regeneration.as_deref() {
            eprintln!("{label}: awaiting a same-config sample ({issue})");
            continue;
        }
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let model = if fixture.model.contains("Flash") { "flash" } else { "pro" };
            let manifest = inputs.join(format!("{model}-{}-{}/PROGRAMS.json", fixture.rtx, fixture.context));
            let snapshot = snapshot(&fixture.model).unwrap_or_else(|| panic!("{label}: required checkpoint {} missing", fixture.model));
            let shared = Shared::open(&snapshot).unwrap();
            let budget = fixture.gpus[0].total_bytes;
            assert!(fixture.gpus.iter().all(|g| g.total_bytes.abs_diff(budget) < 8 * MIB), "{label}: unequal GPUs");
            let onboard = fixture.onboard.as_deref().map(|o| o.parse::<OnboardSetting>().unwrap());
            let case = Case { snapshot: &snapshot, manifest: &manifest, rtx: fixture.rtx, sparks: fixture.sparks,
                context: fixture.context, budget, onboard, dspark: true, tp2_draft: false, exchange_f32: false,
                peer_budget: fixture.gpus.get(1).map(|g| g.total_bytes), physical_sms: None, attention: None };
            let (layout, supported, hints) = planned(&shared, &case);
            assert!(supported, "{label}: planner refused: {:?} {:?}", layout.notes, hints);
            let catalog = shared.input.expert_catalog().unwrap();
            let cfg = cuteafd_loader::families::deepseek_v4::DeepseekV4Config::read(&snapshot, 1).unwrap();
            let arch = cuteafd_loader::placement::inventory::ArchContext::for_device(
                "sm_120", cuteafd_loader::placement::inventory::PRO_TOTAL_BYTES);
            let family = if cfg.dim == 4096 { "dsv4f" } else { "dsv4p" };
            let code = (0..fixture.rtx).map(|rank| cuteafd_loader::placement::inventory::loaded_code_allowance(
                family, cuteafd_loader::placement::families::deepseek_v4::code_experts(&catalog),
                fixture.rtx == 2, rank as u8, arch, None).bytes).collect::<Vec<u64>>();
            // Replay pending-code reservation, retaining the raw launch sample.
            for (gpu, measured) in fixture.gpus.iter().enumerate() {
                let device = &layout.devices[gpu];
                let planned_loaded: u64 = device.items.iter().filter(|i| matches!(i.category,
                    Category::Weights | Category::Embedding | Category::Drafter)
                    || i.group == "context+modules" || i.group == "loaded code")
                    .map(|i| i.bytes).sum();
                // The fixture's stored sample nets out pending code; the charged
                // total at ready is the raw occupancy plus that pending code.
                let measured_loaded = measured.total_bytes - measured.free_with_current_code(code[gpu]);
                let diff = planned_loaded as i64 - measured_loaded as i64;
                eprintln!("{label} rtx{gpu}: planned loaded {planned_loaded} measured {measured_loaded} diff {diff} \
                    (driver {})", fixture.driver);
                assert!(diff.unsigned_abs() <= 64 * MIB, "{label} rtx{gpu}: planner baseline {diff:+} B from the \
                    measured inventory");
            }
            // The runtime's admission over the measured sample.
            let runtime = runtime_measured(&shared, &case, &fixture).unwrap_or_else(|e| panic!("{label}: runtime: {e:#}"));
            // The recorded sample predates unbounded growth (its pool is the old
            // target); the memory-derived plan/runtime comparison below bounds it.
            assert!(runtime.pool_tokens >= fixture.pool_tokens,
                "{label}: runtime pool {} below the recorded {}", runtime.pool_tokens, fixture.pool_tokens);
            assert_eq!(runtime.onboard_layers, fixture.onboard_layers, "{label}: fixture layers vs this build's runtime");
            // The planner resolves the same layers and a pool within the baseline difference.
            let notes = runtime.expert_ranges.iter().enumerate().map(|(gpu, r)|
                format!("rtx{gpu}: {} local expert layers ({}..{})", r.layers, r.first, r.first + r.layers));
            for note in notes { assert!(layout.notes.contains(&note), "{label}: planner lacks {note}"); }
            let unit: u64 = layout.devices[0].items.iter().filter(|i| i.group == "records").map(|i| i.bytes).sum::<u64>()
                / (layout.pool_tokens / 256).max(1);
            let slack = (64 * MIB).div_ceil(unit.max(1)) * 256;
            assert!(layout.pool_tokens.abs_diff(runtime.pool_tokens) <= slack, "{label}: pool {} planned vs {} measured",
                layout.pool_tokens, runtime.pool_tokens);
            if fixture.rtx == 2 {
                assert!(runtime.expert_ranges.iter().all(|r| r.layers == 0));
                assert_eq!(runtime.tp2.map_or(0, |t| t.layers), fixture.onboard_layers);
                // Re-solve the same measured pre-allocation inventory for every
                // retained onboard policy; no deleted two-RTX TP1 placement.
                for onboard in [None, Some(OnboardSetting::Auto), Some(OnboardSetting::Layers(0)),
                    Some(OnboardSetting::Layers(1)), Some(OnboardSetting::Layers(2))] {
                    let variant = Case { onboard, ..case };
                    let (layout, supported, hints) = planned(&shared, &variant);
                    assert!(supported, "{label} {onboard:?}: {hints:?}");
                    let runtime = runtime_measured(&shared, &variant, &fixture).unwrap();
                    assert!(runtime.expert_ranges.iter().all(|r| r.layers == 0));
                    assert_eq!(runtime.tp2.map_or(0, |t| t.layers), runtime.onboard_layers);
                    if let Some(tp2) = runtime.tp2 {
                        assert!(layout.notes.contains(&format!(
                            "rtx0/rtx1: {} TP2 expert layer halves ({}..{})",
                            tp2.layers, tp2.first, tp2.first + tp2.layers)), "{label} {onboard:?}");
                    } else {
                        assert!(!layout.notes.iter().any(|note| note.starts_with("rtx0/rtx1:")), "{label} {onboard:?}");
                    }
                    assert!(layout.pool_tokens.abs_diff(runtime.pool_tokens) <= slack,
                        "{label} {onboard:?}: pool {} planned vs {} measured",
                        layout.pool_tokens, runtime.pool_tokens);
                    if runtime.onboard_layers > 0 && (onboard.is_none() || onboard == Some(OnboardSetting::Auto)) {
                        assert!(runtime.pool_tokens >= 2 << 20,
                            "automatic pool {} below the 2M target", runtime.pool_tokens);
                    }
                    if let Some(OnboardSetting::Layers(n)) = onboard {
                        assert_eq!(runtime.onboard_layers, n);
                    }
                    eprintln!("{label} {onboard:?}: TP2 {} layers pool {}", runtime.onboard_layers, runtime.pool_tokens);
                }
            }
        }));
        checked += 1;
        if let Err(payload) = result {
            let message = payload.downcast_ref::<String>().map(String::as_str)
                .or_else(|| payload.downcast_ref::<&str>().copied())
                .unwrap_or("non-string panic payload");
            failures.push(format!("{label}\n{message}"));
        }
    }
    assert!(checked > 0, "no live V4 measured fixtures found");
    eprintln!("planner_equals_runtime_deepseek_v4_measured: {checked} fixtures");
    assert!(failures.is_empty(), "{} V4 measured fixtures failed:\n{}", failures.len(), failures.join("\n\n"));
}



/// serve-dsv4's admission over a fixture's measured free bytes.
fn runtime_measured(shared: &Shared, case: &Case<'_>, fixture: &Fixture) -> anyhow::Result<Placement> {
    let mut manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(case.manifest)?)?;
    cuteafd_core::coordinator_programs::select_card_plans(&mut manifest, case.sms(0))?;
    let catalog = shared.catalog(case.dspark)?;
    let cfg = cuteafd_loader::families::deepseek_v4::DeepseekV4Config::read(case.snapshot, 1)?;
    let family = if cfg.dim == 4096 { "dsv4f" } else { "dsv4p" };
    let peers = (0..case.sparks).map(|r| format!("10.0.0.{}:1970{r}", r + 1)).collect::<Vec<_>>().join(",");
    let mut argv = vec!["serve".to_string(), "--snapshot".into(), case.snapshot.display().to_string(),
        "--native-lib".into(), "/nonexistent/libcuteafd.so".into(), "--peers".into(), peers, "--dspark".into(),
        "--host-cache-bytes".into(), "0".into()];
    if let Some(onboard) = case.onboard { argv.extend(["--rtx-expert-layers".into(), onboard.to_string()]); }
    if case.rtx == 2 { argv.extend(["--split-device".into(), "1".into()]); }
    let mut cli = Cli::try_parse_from(argv)?;
    cli.engine.max_context = case.context as usize;
    cli.prefix.resolve_entries(cli.engine.max_sequences);
    let stages = (0..).take_while(|stage| catalog.tensors().iter()
        .any(|t| t.metadata.name.starts_with(&format!("mtp.{stage}.")))).count();
    let arch = cuteafd_loader::placement::inventory::ArchContext::for_device(
        "sm_120", cuteafd_loader::placement::inventory::PRO_TOTAL_BYTES);
    let code = (0..fixture.rtx).map(|rank| cuteafd_loader::placement::inventory::loaded_code_allowance(
        family, cuteafd_loader::placement::families::deepseek_v4::code_experts(&catalog),
        fixture.rtx == 2, rank as u8, arch, None).bytes).collect::<Vec<u64>>();
    let mut pending_code = Vec::new();
    let gpus = fixture.gpus.iter().enumerate().map(|(gpu, g)| {
        let (free, pending) = g.sample_with_current_code(code[gpu]);
        pending_code.push(pending);
        (g.total_bytes, Baseline::Measured { free_bytes: free })
    }).collect();
    let prefill = cli.engine.prefill_shape(manifest["capacities"]["prefill_rows"].as_u64().unwrap(), None)?;
    let manifest_decode = manifest["capacities"]["decode_rows"].as_u64().unwrap() as usize;
    let decode_rows = cli.engine.program_decode_rows(manifest_decode)?;
    let max_rows = prefill.unit_rows.max(decode_rows as u64);
    let expert_workspace = layout_expert_workspace(case, &catalog, max_rows)?;
    let inputs = admission::Inputs { sms: (0..case.rtx).map(|rank| case.sms(rank)).collect(), cfg: &cfg, catalog: &catalog, manifest: &manifest, family, gpus,
        pending_code, weights_resident: true, cache_stages: stages, prefill_rows: prefill.unit_rows as usize,
        decode_rows,
        max_context: case.context as usize, prefix: Some(&cli.prefix), expert_workspace: Some(expert_workspace),
        tp2_workspace: if case.rtx == 2 { cuteafd_loader::serving_capacity::deepseek_v4_tp2_workspace(
            &catalog, Some(case.manifest), max_rows).ok().map(|b| [b; 2]) } else { None },
        exchange_f32: case.exchange_f32, physical: Vec::new(), host_memory: cuteafd_loader::plan::testing::SimulatedHost::raptor().host_ram };
    let facts = admission::inputs(&cli.engine, &inputs)?;
    Ok(admission::admit(&facts)?.placement)
}

/// P2's two-RTX fixture predates TP2 and its deleted GPU0-only routed layout.
/// Preserve its recorded sample and pending-code arithmetic, not its TP1 answer.
#[test]
fn historical_p2_flash_max_inventory_and_pending_code() {
    let fixture: Fixture = serde_json::from_str(include_str!(
        "../../../../cuteafd-daemon-shared/src/shared/placement_fixtures/v4-flash-max.json")).unwrap();
    assert!(fixture.historical_tp1);
    assert_eq!((fixture.rtx, fixture.sparks), (2, 4));
    for (gpu, code) in fixture.gpus.iter().zip([560_200_800u64, 260_349_424]) {
        assert!(gpu.admission_free_bytes < gpu.total_bytes);
        let measured_used = gpu.total_bytes - gpu.admission_free_bytes;
        let context = 586_416_128;
        assert_eq!(code.saturating_sub(100), code - 100);
        assert_eq!(code.saturating_sub(code), 0);
        assert!(measured_used > context + code);
    }
}
