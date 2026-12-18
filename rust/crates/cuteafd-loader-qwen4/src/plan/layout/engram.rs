//! Shared `ENGRAM_PLACEMENT` & `ENGRAM_WARM` offline planning helpers for Qwen PLE families
//! (`qwen4` Flash Next & `qwen4_moe` 35B MoE; Item #954 PR 2).
use anyhow::{Result, ensure};
use cuteafd_core::memory_layout::{
    Basis, Category, DRIVER_PAGE_TABLES_GROUP, DeviceKind, DeviceLayout, Item,
    SPARK_WORKER_PROCESS_RESIDENT_BYTES, SPARK_WORKER_PROCESS_RESIDENT_GROUP,
    spark_arena_driver_overhead_bytes,
};
use cuteafd_core::remote_arena::{
    EngramPlacementDecision, EngramPlacementMode, OWNER_REMOTE_ARENA_ENGRAM,
    OWNER_REMOTE_ARENA_REGISTRATION, RemoteArenaDecision, ResolvedEngramPlacement, SparkEngramPlan,
    SparkRemoteArenaPlan,
};
use cuteafd_core::unqualified_work::UnqualifiedWorkWarning;
use cuteafd_loader_placement::plan::checkpoint::Checkpoint;
use cuteafd_loader_placement::placement::{
    plan_and_resolve_engram_placement, resolve_engram_placement,
};
use cuteafd_loader_plan::plan::layout::LayoutOptions;
use cuteafd_loader_plan::plan::{PlanReport, PlannedEngramPlacement};

use crate::families::qwen4::Qwen4Config;
use crate::families::qwen4::ple_engram::{
    engram_unqualified_warning, qwen4_ple_column_map_for_plan,
};

/// Resolved Qwen PLE Remote Engram decision and Spark accounting for one offline plan pass.
#[derive(Debug, Clone)]
pub(crate) struct PlannedQwenEngram {
    pub decision: EngramPlacementDecision,
    pub spark_plan: Option<SparkRemoteArenaPlan>,
    pub spark_leftovers: Vec<u64>,
    pub row_bytes: usize,
    pub warning: Option<UnqualifiedWorkWarning>,
}

impl PlannedQwenEngram {
    pub fn is_spark(&self) -> bool {
        self.decision.resolved == ResolvedEngramPlacement::Spark
    }

    /// Demotes an `ENGRAM_PLACEMENT=auto` promotion cleanly back to `local` when coordinator host
    /// admission cannot fit the THP `RowCache` and registered scratch pool. Explicit `spark`
    /// callers must fail closed instead of calling this.
    pub fn demote_auto_to_local(&mut self, reason: String) {
        debug_assert_eq!(self.decision.requested, EngramPlacementMode::Auto);
        self.decision.resolved = ResolvedEngramPlacement::Local;
        self.decision.reason = reason;
        self.warning = None;
    }
}

/// Early fail-closed checks that depend solely on requested options and configured Spark count,
/// runnable before solving device layouts.
pub(crate) fn validate_engram_request(
    options: &LayoutOptions,
    available_spark_ranks: usize,
) -> Result<()> {
    if options.engram_placement == EngramPlacementMode::Spark {
        ensure!(
            !options.engram_warm,
            "ENGRAM_PLACEMENT=spark cannot be combined with ENGRAM_WARM=on"
        );
        ensure!(
            available_spark_ranks > 0,
            "ENGRAM_PLACEMENT=spark requires at least one Spark rank"
        );
    }
    Ok(())
}

/// Effective Spark capacity `(available_bytes, carveout_bytes)` for `rank` after applying any
/// active `SPARK_MEMORY_CAP`.
fn effective_spark_capacity(options: &LayoutOptions, rank: usize) -> (u64, u64) {
    let (avail, carveout) = options.spark_capacity_part(rank);
    match cuteafd_core::memory_policy::MemoryPolicy::current().spark_cap {
        Some(cap) => (cap.min(avail), 0),
        None => (avail, carveout),
    }
}

/// Computes per-rank Spark leftover RAM available for `remote-arena/engram` across
/// `0..engram_ranks` after deducting routed experts (credited against carveout), driver page
/// tables, worker process baseline, expert/vision workspaces, and the Spark reserve.
pub(crate) fn qwen_spark_leftover_bytes(
    options: &LayoutOptions,
    sparks: &[DeviceLayout],
    engram_ranks: usize,
) -> Vec<u64> {
    if engram_ranks == 0 {
        return Vec::new();
    }
    let policy = cuteafd_core::memory_policy::MemoryPolicy::current();
    let spark_reserve = cuteafd_loader_placement::placement::reserve::spark();
    let process_baseline = if policy.spark_reserve.is_some() {
        0
    } else {
        SPARK_WORKER_PROCESS_RESIDENT_BYTES
    };
    let mut leftovers = Vec::with_capacity(engram_ranks);
    for rank in 0..engram_ranks {
        let (avail, carveout) = effective_spark_capacity(options, rank);
        let used = if let Some(dev) = sparks
            .iter()
            .find(|d| d.kind == DeviceKind::Spark && d.index as usize == rank)
        {
            let resident_experts: u64 = dev
                .items
                .iter()
                .filter(|item| item.category == Category::Experts)
                .map(|item| item.bytes)
                .sum();
            let typed_driver: u64 = dev
                .items
                .iter()
                .filter(|item| item.group == DRIVER_PAGE_TABLES_GROUP && !item.format.is_empty())
                .map(|item| item.bytes)
                .sum();
            let other_items: u64 = dev
                .items
                .iter()
                .filter(|item| {
                    item.category != Category::Experts
                        && item.group != DRIVER_PAGE_TABLES_GROUP
                        && item.group != SPARK_WORKER_PROCESS_RESIDENT_GROUP
                        && item.group != "SPARK_RESERVE"
                        && item.group != "Spark runtime residual"
                        && item.group != OWNER_REMOTE_ARENA_ENGRAM
                        && item.group != OWNER_REMOTE_ARENA_REGISTRATION
                })
                .map(|item| item.bytes)
                .sum();
            let carveout_credit = resident_experts.min(carveout);
            let resident_from_avail = resident_experts - carveout_credit;
            let driver_bytes = if typed_driver > 0 {
                typed_driver
            } else if resident_experts > 0 {
                spark_arena_driver_overhead_bytes(resident_experts)
            } else {
                0
            };
            resident_from_avail
                .saturating_add(driver_bytes)
                .saturating_add(process_baseline)
                .saturating_add(other_items)
                .saturating_add(spark_reserve)
        } else {
            process_baseline.saturating_add(spark_reserve)
        };
        leftovers.push(avail.saturating_sub(used));
    }
    leftovers
}

/// Evaluates `ENGRAM_PLACEMENT` & `ENGRAM_WARM` for Qwen4 / Qwen4 MoE through the shared
/// `cuteafd_loader_placement::placement::{resolve_engram_placement, plan_and_resolve_engram_placement}`
/// contract (`tables_preloaded = false`, `kv_quota_bytes = 0`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_qwen_engram_plan(
    family: &'static str,
    checkpoint: &Checkpoint,
    cfg: &Qwen4Config,
    options: &LayoutOptions,
    rtx_gpus: usize,
    engram_ranks: usize,
    expert_ranks_active: bool,
    spark_leftovers: Vec<u64>,
) -> Result<PlannedQwenEngram> {
    validate_engram_request(options, engram_ranks)?;
    if cfg.ple_layers.is_empty() {
        let decision = resolve_engram_placement(
            options.engram_placement,
            options.engram_warm,
            false,
            engram_ranks,
            None,
            Some("checkpoint declares no PLE table"),
        )?;
        return Ok(PlannedQwenEngram {
            decision,
            spark_plan: None,
            spark_leftovers,
            row_bytes: 0,
            warning: None,
        });
    }
    if options.engram_placement == EngramPlacementMode::Local
        || engram_ranks == 0
        || (options.engram_placement == EngramPlacementMode::Auto && options.engram_warm)
    {
        let decision = resolve_engram_placement(
            options.engram_placement,
            options.engram_warm,
            false,
            engram_ranks,
            None,
            None,
        )?;
        return Ok(PlannedQwenEngram {
            decision,
            spark_plan: None,
            spark_leftovers,
            row_bytes: 0,
            warning: None,
        });
    }

    let ple_layout = match qwen4_ple_column_map_for_plan(checkpoint, cfg, engram_ranks) {
        Ok(layout) => layout,
        Err(error) => {
            let reason = format!("{error:#}");
            let decision = resolve_engram_placement(
                options.engram_placement,
                options.engram_warm,
                false,
                engram_ranks,
                None,
                Some(&reason),
            )?;
            return Ok(PlannedQwenEngram {
                decision,
                spark_plan: None,
                spark_leftovers,
                row_bytes: 0,
                warning: None,
            });
        }
    };

    let commit = RemoteArenaDecision::Commit;
    let (spark_plan, decision) = plan_and_resolve_engram_placement(
        options.engram_placement,
        options.engram_warm,
        false,
        &spark_leftovers,
        0,
        &ple_layout.column_map,
        4096,
        Some(&commit),
        None,
    )?;
    let warning = if options.engram_placement == EngramPlacementMode::Auto
        && decision.resolved == ResolvedEngramPlacement::Spark
    {
        Some(engram_unqualified_warning(
            family,
            rtx_gpus,
            engram_ranks,
            ple_layout.row_bytes,
            !expert_ranks_active,
        ))
    } else {
        None
    };
    Ok(PlannedQwenEngram {
        decision,
        spark_plan,
        spark_leftovers,
        row_bytes: ple_layout.row_bytes,
        warning,
    })
}

/// Attaches `remote-arena/engram` and `remote-arena/registration` items onto Spark `DeviceLayout`s
/// `0..ranks` when `plan.is_spark()`, creating table-only Spark `DeviceLayout`s (with positive
/// `worker_budget_bytes`) when RTX holds 100% of routed experts (`expert_world == 0`).
pub(crate) fn attach_spark_engram_items(
    devices: &mut Vec<DeviceLayout>,
    options: &LayoutOptions,
    plan: &PlannedQwenEngram,
) {
    if !plan.is_spark() {
        return;
    }
    let Some(spark_plan) = plan.spark_plan.as_ref() else {
        return;
    };
    let SparkEngramPlan::Granted {
        per_rank_accounting,
        ..
    } = &spark_plan.engram
    else {
        return;
    };
    let ranks = spark_plan.per_rank_remaining_bytes.len();
    for rank in 0..ranks {
        let dev = if let Some(existing) = devices
            .iter_mut()
            .find(|d| d.kind == DeviceKind::Spark && d.index as usize == rank)
        {
            existing
        } else {
            let (cap, _) = effective_spark_capacity(options, rank);
            devices.push(DeviceLayout {
                kind: DeviceKind::Spark,
                index: rank as u32,
                capacity_bytes: cap,
                worker_budget_bytes: cap,
                items: Vec::new(),
                kv_tokens: 0,
            });
            devices.last_mut().expect("just pushed table-only Spark layout")
        };
        dev.items.retain(|item| {
            item.group != OWNER_REMOTE_ARENA_ENGRAM && item.group != OWNER_REMOTE_ARENA_REGISTRATION
        });
        dev.items.push(Item::new(
            Category::Tables,
            OWNER_REMOTE_ARENA_ENGRAM,
            format!("{}B PLE", plan.row_bytes),
            per_rank_accounting.engram_bytes,
            Basis::Exact,
        ));
        if per_rank_accounting.registration_bytes > 0 {
            dev.items.push(Item::new(
                Category::Transport,
                OWNER_REMOTE_ARENA_REGISTRATION,
                "",
                per_rank_accounting.registration_bytes,
                Basis::Formula,
            ));
        }
    }
}

/// Publishes `PlanReport.{engram_placement, spark_remote_arena_plan, spark_leftover_bytes}` and
/// emits any `[UNQUALIFIED_WORK]` note/warning, matching DeepSeek V4.1's `cuteafd plan` output.
pub(crate) fn publish_qwen_engram_report(
    report: &mut PlanReport,
    notes: &mut Vec<String>,
    plan: &PlannedQwenEngram,
) {
    let planned = PlannedEngramPlacement::from_decision(&plan.decision);
    notes.push(format!(
        "engram placement: {} (requested {}; {})",
        planned.status, planned.requested, planned.reason
    ));
    if let Some(warning) = &plan.warning {
        notes.push(warning.format());
        report.unqualified_work_warnings.push(warning.clone());
    }
    report.engram_placement = Some(planned);
    report.spark_remote_arena_plan = plan.spark_plan.clone();
    report.spark_leftover_bytes = (!plan.spark_leftovers.is_empty()).then_some(plan.spark_leftovers.clone());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::qwen4::NgramHasher;
    use crate::plan::testing;
    use cuteafd_core::remote_arena::{
        ENGRAM_QWEN4_BF16_ROW_BYTES, ENGRAM_QWEN4_FP8_ROW_BYTES, ENGRAM_QWEN4_MOE_FP8_ROW_BYTES,
    };
    use cuteafd_loader_placement::placement::OnboardSetting;
    use cuteafd_loader_plan::plan::deployment::{DeploymentOptions, DeploymentSpec};
    use cuteafd_loader_plan::plan::{ExpertPlacement, MediaMode, PlanInput, PlanOptions, render};

    fn moe_options(
        rtx: usize,
        sparks: usize,
        onboard: Option<usize>,
        manifest: &std::path::Path,
        engram_placement: EngramPlacementMode,
        engram_warm: bool,
        spark_bytes: u64,
    ) -> PlanOptions {
        let mut layout = LayoutOptions::default();
        layout.rtx_bytes = vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; rtx];
        layout.head_split = rtx == 2;
        layout.host_memory = Some(testing::SimulatedHost::raptor().host_ram);
        layout.native_mtp_layers = 0;
        layout.concurrency = 16;
        layout.decode_graphs = false;
        layout.spark_bytes = spark_bytes;
        layout.onboard = onboard.map(OnboardSetting::Layers);
        layout.workspace_manifest = Some(manifest.to_path_buf());
        layout.engram_placement = engram_placement;
        layout.engram_warm = engram_warm;
        PlanOptions {
            placement: ExpertPlacement::from_spark_ranks(sparks),
            vision: MediaMode::Off,
            audio: MediaMode::Off,
            draft_ownership: Some(cuteafd_loader_plan::plan::spec::DraftOwnership::None),
            layout: Some(layout),
            ..Default::default()
        }
    }

    fn qwen4_flash_snapshot(
        dir: &std::path::Path,
        ple_dtype: &'static str,
        ple_vocab_base: u64,
    ) -> anyhow::Result<serde_json::Value> {
        let mut config = testing::qwen4_config(48);
        config["text_config"]["ple_layer_ids"] = serde_json::json!([2]);
        config["text_config"]["ple_embed_dim"] = serde_json::json!(2560);
        config["text_config"]["ngram_size"] = serde_json::json!(3);
        config["text_config"]["heads_per_ngram"] = serde_json::json!(8);
        config["text_config"]["ngram_vocab_size_base"] = serde_json::json!(ple_vocab_base);
        config["text_config"]["seed"] = serde_json::json!(1234);
        let cfg = Qwen4Config::from_hf(&config)?;
        let mut tensors = testing::qwen4_coordinator(&config, false);
        let (experts, storage) = testing::qwen4_exl3(48, 4);
        tensors.extend(experts);
        let prefix = "model.language_model.layers.1.ple.ple_embedding.";
        tensors.push(testing::t(format!("{prefix}layer_multipliers"), "I64", &[cfg.ngram_size]));
        tensors.push(testing::t(format!("{prefix}ngram_heads_vocab_sizes"), "I64", &[cfg.ple_rows()]));
        tensors.push(testing::t(format!("{prefix}ngram_heads_offsets"), "I64", &[cfg.ple_rows()]));
        let hasher = NgramHasher::from_config(
            cfg.vocab_size,
            ple_vocab_base,
            cfg.ngram_size,
            cfg.heads_per_ngram,
            0,
            1234,
            cfg.eos,
        );
        let stored_rows = (hasher.rows() as usize).next_multiple_of(512);
        let per_shard = stored_rows / 128;
        let rem = stored_rows % 128;
        for shard in 0..128 {
            let take = per_shard + usize::from(shard < rem);
            tensors.push(testing::t(
                format!("{prefix}ngram_embedding.shard_{shard}.weight"),
                ple_dtype,
                &[take, 160],
            ));
        }
        if ple_dtype == "F8_E4M3" {
            tensors.push(testing::t(format!("{prefix}ngram_embedding.weight_scale"), "BF16", &[1]));
        }
        testing::write_snapshot(dir, &config, &tensors, None);
        testing::write_quantize_config(dir, &storage);
        Ok(config)
    }

    fn qwen4_flash_options(
        rtx: usize,
        sparks: usize,
        onboard: Option<usize>,
        engram_placement: EngramPlacementMode,
        engram_warm: bool,
        spark_bytes: u64,
    ) -> PlanOptions {
        let mut layout = LayoutOptions::default();
        layout.rtx_bytes = vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; rtx];
        layout.head_split = rtx == 2;
        layout.host_memory = Some(testing::SimulatedHost::raptor().host_ram);
        layout.native_mtp_layers = 0;
        layout.context_tokens = 32_768;
        layout.prefix_slots = Some(0);
        layout.host_cache_bytes = Some(0);
        layout.spark_bytes = spark_bytes;
        layout.onboard = onboard.map(OnboardSetting::Layers);
        layout.engram_placement = engram_placement;
        layout.engram_warm = engram_warm;
        PlanOptions {
            placement: ExpertPlacement::from_spark_ranks(sparks),
            vision: MediaMode::Off,
            audio: MediaMode::Off,
            draft_ownership: Some(cuteafd_loader_plan::plan::spec::DraftOwnership::None),
            layout: Some(layout),
            ..Default::default()
        }
    }

    #[test]
    fn qwen4_moe_planner_engram_placement_and_warm_matrix() -> anyhow::Result<()> {
        use crate::placement::families::qwen4::moe_plan::tests::build_union_program_kit;
        let dir = tempfile::tempdir()?;
        testing::write_qwen4_moe_mc_snapshot(dir.path(), "mcg", 4);
        let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        let kit = tempfile::tempdir()?;
        let (manifest, _) = build_union_program_kit(kit.path(), false)?;
        testing::install_qwen4_moe_exl3_rtx_package(&manifest, "mcg", [4, 5]);
        let cfg = Qwen4Config::from_config(&input.checkpoint().config)?;

        // 1. Auto + 0 Sparks -> Local.
        let r0 = input.plan(&moe_options(1, 0, None, &manifest, EngramPlacementMode::Auto, false, 128 << 30))?;
        assert!(r0.fits, "{:?}", r0.hints);
        let ep0 = r0.engram_placement.as_ref().expect("engram_placement");
        assert_eq!(ep0.resolved, ResolvedEngramPlacement::Local);
        assert!(ep0.reason.contains("no Spark"), "{}", ep0.reason);
        assert!(r0.unqualified_work_warnings.iter().all(|w| w.area != "engram_placement"));
        let host0 = r0.host_ledger.as_ref().expect("host ledger");
        assert!(host0.items.iter().all(|i| i.group != "remote-arena/engram-scratch"));

        // 2. Auto + 2 Sparks (table-only: RTX holds all 40 layers via auto-onboard OR explicit onboard=40) -> Spark!
        for onboard in [None, Some(40)] {
            let rt = input.plan(&moe_options(1, 2, onboard, &manifest, EngramPlacementMode::Auto, false, 128 << 30))?;
            assert!(rt.fits && rt.native_serving_admitted, "onboard={onboard:?}: {:?}", rt.hints);
            assert_eq!(rt.onboard_layers, Some(40), "onboard={onboard:?}");
            let ept = rt.engram_placement.as_ref().expect("engram_placement");
            assert_eq!(ept.resolved, ResolvedEngramPlacement::Spark);
            assert!(rt.spark_remote_arena_plan.as_ref().is_some_and(|p| p.engram_granted()));
            assert_eq!(rt.spark_leftover_bytes.as_ref().map(Vec::len), Some(2));
            assert!(
                rt.unqualified_work_warnings
                    .iter()
                    .any(|w| w.area == "engram_placement" && w.family == "qwen4_moe"),
                "expected [UNQUALIFIED_WORK] warning for qwen4_moe auto->spark"
            );
            let mem = rt.memory_layout.as_ref().expect("memory layout");
            let sparks: Vec<_> = mem.devices.iter().filter(|d| d.kind == DeviceKind::Spark).collect();
            assert_eq!(sparks.len(), 2);
            for dev in &sparks {
                assert!(dev.worker_budget_bytes > 0);
                assert!(dev.items.iter().all(|i| !i.group.eq_ignore_ascii_case("other")));
                assert!(dev.items.iter().any(|i| i.group == OWNER_REMOTE_ARENA_ENGRAM && i.bytes > 0));
                assert!(dev.items.iter().any(|i| i.group == OWNER_REMOTE_ARENA_REGISTRATION && i.bytes > 0));
            }
            // DeploymentSpec sees table-only SparkRankRoles { experts: false, engram: true }.
            let dep_opts = DeploymentOptions {
                rtx_gpus: 1,
                peers: vec!["10.0.0.1:9100".into(), "10.0.0.2:9100".into()],
                ..Default::default()
            };
            let dep = DeploymentSpec::from_report(&rt, &dep_opts)?;
            assert_eq!(dep.spark_roles.len(), 2);
            assert!(dep.spark_roles.iter().all(|r| !r.experts && r.engram && r.layers.is_empty()));
            // Exact coordinator host THP + scratch charges (`other_bytes == 0`).
            let host = rt.host_ledger.as_ref().expect("host ledger");
            assert!(host.items.iter().all(|i| !i.group.eq_ignore_ascii_case("other")));
            let expected_ple = crate::placement::families::qwen4::host::PleHost::new_for_placement(
                &cfg,
                rt.prefill_unit_rows.unwrap_or(2048),
                rt.prefill_waves.unwrap_or(1),
                ENGRAM_QWEN4_MOE_FP8_ROW_BYTES as u64,
                64,
                1,
                true,
            )?;
            let cache_bytes: u64 = host.items.iter().filter(|i| i.group == "mapped-table/row-cache").map(|i| i.bytes).sum();
            let scratch_bytes: u64 = host.items.iter().filter(|i| i.group == "remote-arena/engram-scratch").map(|i| i.bytes).sum();
            assert_eq!(cache_bytes, expected_ple.row_cache);
            assert_eq!(scratch_bytes, expected_ple.engram_scratch);
            assert!(scratch_bytes > 0);
            let rendered = render(&rt);
            assert!(
                rendered.contains("engram     spark (pending live commit) (requested auto;"),
                "{rendered}"
            );
            assert!(rendered.contains("remote-arena/engram-scratch"), "{rendered}");
        }

        // 3. Auto + 2 Sparks (hybrid, onboard=0) -> Spark with both experts AND engram roles!
        let rh = input.plan(&moe_options(1, 2, Some(0), &manifest, EngramPlacementMode::Auto, false, 128 << 30))?;
        assert!(rh.fits && rh.native_serving_admitted, "{:?}", rh.hints);
        assert_eq!(rh.engram_placement.as_ref().unwrap().resolved, ResolvedEngramPlacement::Spark);
        let dep_h_opts = DeploymentOptions {
            rtx_gpus: 1,
            peers: vec!["10.0.0.1:9100".into(), "10.0.0.2:9100".into()],
            ..Default::default()
        };
        let dep_h = DeploymentSpec::from_report(&rh, &dep_h_opts)?;
        assert_eq!(dep_h.spark_roles.len(), 2);
        assert!(dep_h.spark_roles.iter().all(|r| r.experts && r.engram));

        // 4. Auto + warm -> Local with explicit reason, zero scratch.
        let rw = input.plan(&moe_options(1, 2, Some(0), &manifest, EngramPlacementMode::Auto, true, 128 << 30))?;
        assert!(rw.fits && rw.native_serving_admitted, "{:?}", rw.hints);
        let epw = rw.engram_placement.as_ref().expect("engram_placement");
        assert_eq!(epw.resolved, ResolvedEngramPlacement::Local);
        assert!(epw.reason.contains("ENGRAM_WARM=on"), "{}", epw.reason);
        assert!(rw.host_ledger.as_ref().unwrap().items.iter().all(|i| i.group != "remote-arena/engram-scratch"));

        // 5. Explicit Local keeps exact ostrich serve_peak without Engram items.
        let mut local_opts = moe_options(1, 2, Some(0), &manifest, EngramPlacementMode::Local, false, 128 << 30);
        local_opts.layout.as_mut().unwrap().fitq_prefill = cuteafd_loader_placement::plan::fitq_prefill::Request::Exact;
        let rl = input.plan(&local_opts)?;
        assert!(rl.fits && rl.native_serving_admitted, "{:?}", rl.hints);
        assert_eq!(rl.engram_placement.as_ref().unwrap().resolved, ResolvedEngramPlacement::Local);
        let spark0 = rl.memory_layout.as_ref().unwrap().devices.iter()
            .find(|d| d.kind == DeviceKind::Spark && d.index == 0).unwrap();
        assert!(spark0.items.iter().all(|i| i.group != OWNER_REMOTE_ARENA_ENGRAM));
        assert_eq!(
            spark0.used_bytes() - SPARK_WORKER_PROCESS_RESIDENT_BYTES,
            8_871_838_064
        );

        // 6. Explicit Spark refusals: 0 Sparks, spark + warm, insufficient Spark headroom.
        let r_no_spark = input.plan(&moe_options(1, 0, None, &manifest, EngramPlacementMode::Spark, false, 128 << 30))?;
        assert!(!r_no_spark.fits && r_no_spark.hints.iter().any(|h| h.what.contains("at least one Spark rank")));

        let r_warm = input.plan(&moe_options(1, 2, Some(0), &manifest, EngramPlacementMode::Spark, true, 128 << 30))?;
        assert!(!r_warm.fits && r_warm.hints.iter().any(|h| h.what.contains("ENGRAM_WARM=on")));

        let r_tight = input.plan(&moe_options(1, 1, Some(40), &manifest, EngramPlacementMode::Spark, false, 10 << 30))?;
        assert!(!r_tight.fits && r_tight.hints.iter().any(|h| h.what.contains("ENGRAM_PLACEMENT=spark refused")), "{:?}", r_tight.hints);
        Ok(())
    }

    #[test]
    fn qwen4_flash_next_planner_engram_placement_and_warm_matrix() -> anyhow::Result<()> {
        for (ple_dtype, expected_row_bytes, rtx_gpus) in [
            ("F8_E4M3", ENGRAM_QWEN4_FP8_ROW_BYTES, 1usize),
            ("BF16", ENGRAM_QWEN4_BF16_ROW_BYTES, 1usize),
            ("F8_E4M3", ENGRAM_QWEN4_FP8_ROW_BYTES, 2usize),
        ] {
            let dir = tempfile::tempdir()?;
            let _cfg_json = qwen4_flash_snapshot(dir.path(), ple_dtype, 20_000_000)?;
            let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
            let cfg = Qwen4Config::from_hf(&input.checkpoint().config)?;

            // 1. Auto + 0 Sparks -> Local.
            let r0 = input.plan(&qwen4_flash_options(rtx_gpus, 0, None, EngramPlacementMode::Auto, false, 128 << 30))?;
            assert!(r0.fits, "{ple_dtype} {rtx_gpus}xRTX: {:?}", r0.hints);
            assert_eq!(r0.engram_placement.as_ref().unwrap().resolved, ResolvedEngramPlacement::Local);

            // 2. Auto + 4 Sparks table-only (onboard=48 or auto local experts on 2xRTX) -> Spark!
            let rt = input.plan(&qwen4_flash_options(rtx_gpus, 4, Some(48), EngramPlacementMode::Auto, false, 128 << 30))?;
            assert!(rt.fits, "{ple_dtype} {rtx_gpus}xRTX table-only: {:?}", rt.hints);
            assert_eq!(rt.engram_placement.as_ref().unwrap().resolved, ResolvedEngramPlacement::Spark);
            assert!(rt.spark_remote_arena_plan.as_ref().is_some_and(|p| p.engram_granted()));
            assert!(
                rt.unqualified_work_warnings
                    .iter()
                    .any(|w| w.area == "engram_placement" && w.family == "qwen4"),
                "expected [UNQUALIFIED_WORK] warning for qwen4"
            );
            let sparks: Vec<_> = rt.memory_layout.as_ref().unwrap().devices.iter()
                .filter(|d| d.kind == DeviceKind::Spark).collect();
            assert_eq!(sparks.len(), 4);
            for dev in &sparks {
                assert!(dev.worker_budget_bytes > 0);
                assert!(dev.items.iter().any(|i| i.group == OWNER_REMOTE_ARENA_ENGRAM && i.bytes > 0));
                assert!(dev.items.iter().any(|i| i.group == OWNER_REMOTE_ARENA_REGISTRATION && i.bytes > 0));
            }
            let host = rt.host_ledger.as_ref().expect("host ledger");
            let expected_ple = crate::placement::families::qwen4::host::PleHost::new_for_placement(
                &cfg,
                rt.prefill_unit_rows.unwrap_or(4096),
                rt.prefill_waves.unwrap_or(1),
                expected_row_bytes as u64,
                rt.decode_rows as usize,
                1,
                true,
            )?;
            let cache_bytes: u64 = host.items.iter().filter(|i| i.group == "mapped-table/row-cache").map(|i| i.bytes).sum();
            let scratch_bytes: u64 = host.items.iter().filter(|i| i.group == "remote-arena/engram-scratch").map(|i| i.bytes).sum();
            assert_eq!(cache_bytes, expected_ple.row_cache, "{ple_dtype} {rtx_gpus}xRTX");
            assert_eq!(scratch_bytes, expected_ple.engram_scratch, "{ple_dtype} {rtx_gpus}xRTX");

            // 3. Auto + 4 Sparks hybrid (onboard=0 on 1xRTX) -> Spark with experts + engram.
            if rtx_gpus == 1 {
                let rh = input.plan(&qwen4_flash_options(1, 4, Some(0), EngramPlacementMode::Auto, false, 128 << 30))?;
                assert!(rh.fits, "{ple_dtype} hybrid: {:?}", rh.hints);
                assert_eq!(rh.engram_placement.as_ref().unwrap().resolved, ResolvedEngramPlacement::Spark);
                let dep_opts = DeploymentOptions {
                    rtx_gpus: 1,
                    peers: (1..=4).map(|i| format!("10.0.0.{i}:9100")).collect(),
                    ..Default::default()
                };
                let dep = DeploymentSpec::from_report(&rh, &dep_opts)?;
                assert_eq!(dep.spark_roles.len(), 4);
                assert!(dep.spark_roles.iter().all(|r| r.experts && r.engram));
            }

            // 4. Auto + warm -> Local.
            let rw = input.plan(&qwen4_flash_options(rtx_gpus, 4, Some(48), EngramPlacementMode::Auto, true, 128 << 30))?;
            assert!(rw.fits, "{ple_dtype} warm: {:?}", rw.hints);
            assert_eq!(rw.engram_placement.as_ref().unwrap().resolved, ResolvedEngramPlacement::Local);
            assert!(rw.host_ledger.as_ref().unwrap().items.iter().all(|i| i.group != "remote-arena/engram-scratch"));

            // 5. Explicit Spark refusals.
            let r_no_spark = input.plan(&qwen4_flash_options(rtx_gpus, 0, None, EngramPlacementMode::Spark, false, 128 << 30))?;
            assert!(!r_no_spark.fits && r_no_spark.hints.iter().any(|h| h.what.contains("at least one Spark rank")));

            let r_warm = input.plan(&qwen4_flash_options(rtx_gpus, 4, Some(48), EngramPlacementMode::Spark, true, 128 << 30))?;
            assert!(!r_warm.fits && r_warm.hints.iter().any(|h| h.what.contains("ENGRAM_WARM=on")));

            let r_tight = input.plan(&qwen4_flash_options(rtx_gpus, 1, Some(48), EngramPlacementMode::Spark, false, 10 << 30))?;
            assert!(!r_tight.fits && r_tight.hints.iter().any(|h| h.what.contains("ENGRAM_PLACEMENT=spark refused")));
        }
        Ok(())
    }
}
