//! Qwen4 MoE `cuteafd plan --layout` over the shared `QwenMoe` recipe. The plan
//! renders the solve of the proved owners and refuses with every owner the
//! shape still lacks, so a forecast is never mistaken for serving admission.
use crate::families::qwen4::Qwen4Config;
use crate::placement::families::qwen4::moe_plan::{Model, MountMode, ProgramKit, Shape, DECODE_ROWS};
use crate::placement::planner::{Baseline, Budget, Device, Domain, Location};
use crate::placement::{AttentionPlacement, Onboard};
use crate::plan::{ExpertPlacement, MediaMode, PlanReport};
use cuteafd_core::memory_layout::{DeviceKind, DeviceLayout, MemoryLayout};
use std::path::{Path, PathBuf};

const INSTALLED_MANIFEST: &str = "/opt/cuteafd/share/PROGRAMS.json";

fn refused(report: &mut PlanReport, what: String, how: &str) -> MemoryLayout {
    report.refuse_placement(what.clone(), how);
    MemoryLayout { devices: Vec::new(), pool_tokens: 0, waste: Vec::new(), notes: vec![what] }
}

/// The sealed program kit beside the selected (or installed) PROGRAMS.json.
pub(super) fn program_kit(manifest: Option<&Path>) -> Result<ProgramKit, PathBuf> {
    let manifest = manifest.map_or_else(|| PathBuf::from(INSTALLED_MANIFEST), Path::to_path_buf);
    ProgramKit::beside(&manifest).ok_or_else(|| manifest.with_file_name(ProgramKit::DIRECTORY))
}

fn spark(rank: usize) -> Location {
    Location { device: Device::Spark(rank as u8), domain: Domain::Managed }
}

/// Plan budgets are forecasts: the recipe reports each one as an unqualified physical budget.
fn budget(id: String, locations: Vec<Location>, physical: u64, occupied: u64, source: &str) -> Budget {
    Budget {
        id,
        locations,
        physical_bytes: physical,
        logical_bytes: physical,
        headroom: 0,
        baseline: Baseline::Forecast { occupied, source: source.into(), assumed: true },
    }
}

/// Offline `--layout` planner budgets are forecasts: the recipe reports each one as an
/// unqualified physical budget and never mistakes a forecast for live sampled admission.
pub(super) fn forecast_budgets(
    opts: &crate::plan::layout::LayoutOptions,
    ranks: usize,
    total_host: u64,
    available_host: u64,
) -> Vec<Budget> {
    let mut budgets = vec![budget(
        "host".into(),
        vec![Location::HOST, Location::PINNED],
        total_host,
        total_host.saturating_sub(available_host),
        "plan host sample",
    )];
    for (gpu, &bytes) in opts.rtx_bytes.iter().enumerate() {
        budgets.push(budget(
            format!("rtx{gpu}"),
            vec![Location::coordinator(gpu as u8)],
            bytes,
            0,
            "plan coordinator budget",
        ));
    }
    for rank in 0..ranks {
        budgets.push(budget(
            format!("spark{rank}"),
            vec![spark(rank)],
            opts.spark_capacity(rank),
            0,
            "plan Spark budget",
        ));
    }
    budgets
}

/// Construct the exact `moe_plan::Shape` (including selected `kv_format` and `decode_rows`)
/// for an offline `--layout` request.
pub(super) fn build_shape(
    cfg: &Qwen4Config,
    opts: &crate::plan::layout::LayoutOptions,
    ranks: usize,
    prefill_rows: usize,
    vision: MediaMode,
) -> Shape {
    Shape {
        rtx: opts.rtx_bytes.len(),
        sparks: ranks,
        onboard: match opts.resolve_onboard(cfg.layers) {
            None | Some(Onboard::Auto) => None,
            Some(Onboard::Layers(count)) => Some(count),
        },
        mtp: opts.native_mtp_layers > 0,
        mtp_on_sparks: false,
        vision: vision != MediaMode::Off,
        graphs: opts.decode_graphs,
        prefill_rows,
        decode_rows: DECODE_ROWS,
        separate_prefill_slot: false,
        context_pin: (opts.context_tokens > 0).then_some(opts.context_tokens),
        sequences: u32::try_from(opts.resolved_concurrency("qwen4_moe")).unwrap_or(u32::MAX),
        retained_marks: u32::try_from(opts.prefix_entries("qwen4_moe")).unwrap_or(u32::MAX),
        pool_pin: opts.pool_tokens.filter(|&tokens| tokens > 0),
        resident_weight_limit: (opts.weight_budget_bytes > 0).then_some(opts.weight_budget_bytes),
        host_cache_bytes: opts.host_cache_bytes,
        mount_mode: MountMode::DirectMount,
        media_cache_bytes: opts.media_cache_bytes,
        kv_format: opts.qwen_kv,
    }
}

pub(super) fn layout(cfg: &Qwen4Config, input: &crate::plan::PlanInput, report: &mut PlanReport,
    opts: &mut crate::plan::layout::LayoutOptions, requested: ExpertPlacement) -> MemoryLayout {
    let ranks = requested.spark_ranks();
    let gpus = opts.rtx_bytes.len();
    report.bytes_by_owner.clear();
    if opts.host_embedding {
        return refused(report, "Qwen4 MoE keeps embed_tokens on the coordinator GPU; --embedding-placement host \
            is unsupported".into(), "Use --embedding-placement gpu.");
    }
    match report.requested_attention {
        None | Some(AttentionPlacement::Layers) => report.attention_placement = AttentionPlacement::Layers,
        Some(other) => return refused(report, format!("Qwen4 MoE attention placement {other} is not planned: the \
            recipe owns whole contiguous layers"), "Use ATTENTION_PLACEMENT=auto or layers."),
    }
    let limits = crate::plan::Family::prefill_limits(&super::QWEN4_MOE);
    let prefill = match crate::plan::layout::resolve_prefill(input, report, opts, ranks, limits) {
        Ok(prefill) => prefill,
        Err(error) => return crate::plan::layout::unsupported_prefill(report, error),
    };
    report.prefill_reserve_rows = Some(prefill.span_rows);
    if prefill.waves != 1 || !super::CAPACITIES.contains(&(prefill.unit_rows as u32)) {
        return refused(report, format!("Qwen4 MoE prefill {} x {} rows has no admitted slot", prefill.waves,
            prefill.unit_rows), "Use one prefill wave of 64, 128 or 4096 rows.");
    }
    let kit = match program_kit(opts.workspace_manifest.as_deref()) {
        Ok(kit) => kit,
        Err(path) => return refused(report, format!("Qwen4 MoE admission needs the sealed qwen4moe program kit \
            at {}", path.display()), "Install the qwen4moe kit beside PROGRAMS.json or pass --workspace-manifest."),
    };
    let (expert, core) = match kit.open(ranks > 0) {
        Ok(programs) => programs,
        Err(error) => return refused(report, format!("Qwen4 MoE program kit refused: {error:#}"),
            "Install the role tables and receipts sealed together for this build."),
    };
    let model = match Model::open(&input.checkpoint().snapshot) {
        Ok(model) => model,
        Err(error) => return refused(report, format!("Qwen4 MoE checkpoint inventory refused: {error:#}"),
            "Serve the complete official Qwen4-35B-A3B-FP8 publication."),
    };
    let (total, available) = match crate::plan::layout::planner_host_memory(opts.host_memory,
        crate::plan::layout::HostMemorySample::Raw) {
        Ok(memory) => memory,
        Err(error) => return refused(report, format!("Qwen4 MoE host inventory refused: {error:#}"),
            "Provide a host memory sample."),
    };
    let budgets = forecast_budgets(opts, ranks, total, available);
    let shape = build_shape(cfg, opts, ranks, prefill.unit_rows as usize, report.vision);
    let study = match model.study(&shape, budgets, &expert, &core) {
        Ok(study) => study,
        Err(error) => return refused(report, format!("Qwen4 MoE placement refused: {error:#}"),
            "Supported shapes are 1-2 RTX with 0-8 Sparks."),
    };
    let known = study.known();
    let mut devices = Vec::new();
    for (kind, count, location) in [(DeviceKind::Rtx, gpus, Location::coordinator as fn(u8) -> Location),
        (DeviceKind::Spark, ranks, |rank| spark(rank as usize))] {
        for index in 0..count {
            let items = match known.items(location(index as u8)) {
                Ok(items) => items,
                Err(error) => return refused(report, format!("Qwen4 MoE ledger refused: {error}"),
                    "Supply complete Qwen4 MoE owner facts."),
            };
            let capacity = if kind == DeviceKind::Rtx { opts.rtx_bytes[index] } else { opts.spark_capacity(index) };
            devices.push(DeviceLayout { kind, index: index as u32, capacity_bytes: capacity,
                worker_budget_bytes: if kind == DeviceKind::Spark { capacity } else { 0 }, items,
                kv_tokens: if kind == DeviceKind::Rtx { known.pool_tokens } else { 0 } });
        }
    }
    let onboarded = known.decisions.onboard_layers.first().map_or(0, Vec::len);
    report.onboard_layers = Some(onboarded);
    let notes = vec![format!("Qwen4 MoE QwenMoe recipe over {}: pool {} tokens; {onboarded} of {} routed layers \
        on RTX; prefill {} rows; kv {}", kit.root().display(), known.pool_tokens, cfg.layers, prefill.unit_rows, opts.qwen_kv)];
    report.refuse_placement(format!("Qwen4 MoE whole-engine admission is unqualified: {:?}", study.unqualified()),
        "Each listed owner needs its device measurement or schedule (#267); the layout is an upper bound.");
    MemoryLayout { devices, pool_tokens: known.pool_tokens, waste: Vec::new(), notes }
}
