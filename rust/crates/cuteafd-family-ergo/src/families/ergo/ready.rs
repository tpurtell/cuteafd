//! Publish the allocating placement, never a second solve. The shared
//! scheduler takes the joined first-request sample after request retirement.
use crate::shared::{console, inventory::RuntimeInventory};
use anyhow::{Result, ensure};
use cuteafd_loader_ergo::placement::families::ergo::AdmittedErgo;
use cuteafd_loader_placement::placement::graph_reserve::Resolved;
use cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillPlan;
use std::path::{Path, PathBuf};

pub fn publish_inputs(
    snapshot: &Path,
    native: &Path,
    manifest: &Path,
    inventory: &RuntimeInventory,
    admitted: &AdmittedErgo,
    shape: super::scheduler::Shape,
    sparks: usize,
    prefill: PrefillPlan,
    policies: &[Resolved],
    graphs: bool,
) -> Result<()> {
    use crate::shared::memory_report::ready::hash_file as hash;
    ensure!(
        !inventory.gpus.is_empty() && inventory.gpus.len() == policies.len(),
        "Ergo readiness provenance lacks preweight inventory"
    );
    let placement = &admitted.placement;
    // Shared planner emits alias-free growth owners, device breakdowns and
    // KV geometry from the allocating plan. Without these rows the existing
    // Ready/First reconciler has provenance but nothing to join it to.
    cuteafd_loader_placement::placement::reserve::log_plan(&admitted.solved, "ergo");
    cuteafd_ffi::memory_ledger::fault::set_inputs(serde_json::json!({
        "memory_reconciliation_provenance": {
            "schema_version":1,"family":"ergo","source_commit":cuteafd_core::build_identity().commit(),"source_dirty":cuteafd_core::build_identity().dirty(),
            "toolchain":crate::shared::BUILD_TOOLCHAIN,"native_sha256":hash(native)?,"programs_sha256":hash(manifest)?,
            "layout":format!("snapshot/{}; ranks/{}; sparks/{}; C{}; pool/{}",snapshot.display(),inventory.gpus.len(),sparks,shape.slots,placement.pool_tokens),
            "devices":inventory.gpus,"device_sample_phase":"after native preload before weight allocation",
            "spark_world":sparks,"onboard_layers":placement.onboard_layers,"spark_layers":admitted.spark.spark_layers,
            "prefill":{"unit_rows":prefill.unit_rows,"waves":prefill.waves,"span_rows":prefill.span_rows},
            "decode_rows":shape.decode_rows,"context_tokens":shape.context,"pool_tokens":placement.pool_tokens,
            "host_cache_bytes":admitted.host.prefix_bytes,
            "graph_basis":{"basis":"bytes","enabled":graphs,"reserve_policy":policies}
        }
    }));
    cuteafd_bench::context::ResolvedSettings::placement(placement).publish();
    Ok(())
}

/// Live console layout reports actual admitted topology and scheduler stages,
/// not invented per-layer timing. `onboarded` is the allocating solver's count.
pub fn console_layout(
    model: String,
    snapshot: PathBuf,
    eos: Vec<u32>,
    ranks: usize,
    sparks: usize,
    concurrency: usize,
    onboarded: usize,
) -> Result<console::Layout> {
    ensure!(
        (1..=2).contains(&ranks) && onboarded <= 63 && concurrency > 0,
        "invalid Ergo console owners"
    );
    let mut layout = console::Layout::new("ergo", model, snapshot);
    layout.hardware = console::hardware(ranks, sparks, onboarded > 0);
    layout.split = (ranks == 2).then(|| "TP2 head split (32Q/4KV per rank)".into());
    layout.lanes = 1;
    layout.concurrency = concurrency;
    layout.eos = eos;
    layout.steps = vec![
        console::StepGroup::new(
            "Decode step",
            "host clock",
            &[
                ("round.cycle", "step", console::Color::Target),
                ("verify", "verify", console::Color::Target),
                ("emit", "emit", console::Color::Accepted),
                ("commit", "commit", console::Color::Target),
            ],
        ),
        console::StepGroup::admission(false),
    ];
    layout.extra = serde_json::json!({"routed_layers":63,"rtx_resident_layers":onboarded,"spark_routed_layers":63-onboarded,
        "global_gqa_layers":16,"swa512_layers":48,"kv_heads_per_rank":8/ranks});
    Ok(layout)
}

pub use crate::shared::memory_report::ready::{check_usage, selector_ready};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::memory_report::ready::check_sample_bounds;
    #[test]
    fn publication_uses_allocating_plan_before_weights_and_retains_shared_sampling() {
        let serve = include_str!("serve.rs");
        let publish = serve.find("super::ready::publish_inputs(").unwrap();
        let cache = serve.find("RankCache::allocate(").unwrap();
        assert!(publish < cache);
        assert!(serve[publish..cache].contains("library.loaded_path()"));
        assert!(serve[publish..cache].contains("&admitted,"));
        let check = serve.find("super::ready::check_usage(").unwrap();
        let ready = serve.find("initialized((").unwrap();
        assert!(
            check < ready,
            "Ergo fail-closed Ready bound check must run before signaling readiness"
        );
        // The assertion must not match its own string literal in this module.
        let ready_src = include_str!("ready.rs");
        let production = ready_src.split_once("#[cfg(test)]").expect("ready.rs test boundary").0;
        assert!(production.contains("reserve::log_plan(&admitted.solved,"));
        assert_eq!(serve.matches(r#"memory_report::log("ready")"#).count(), 1);
        // The Ergo adapter enters the same post-retire First hook used by
        // Qwen-family runtimes, rather than instating another sample point.
        assert!(include_str!("scheduler.rs").contains("common::schedule("));
    }

    #[test]
    fn ready_bound_enforcement_fails_closed_when_observed_or_tracked_exceeds_fit() -> Result<()> {
        use cuteafd_core::spark_reply::SparkReplyFormats;
        use cuteafd_loader::plan::testing;
        use cuteafd_loader_ergo::{families::ergo::ErgoConfig, families::ergo::cache::ErgoCacheLayout, families::ergo::core::CoreInventory, families::ergo::weight_layout, placement::families::ergo as fit};
        use cuteafd_loader_placement::{placement, placement::Onboard, placement::PoolFacts, placement::PoolMemory, placement::ResidentWeights, placement::planner::Context, placement::planner::EmbeddingHome, placement::planner::Operation, placement::planner::Phase, placement::planner::PrefillShape, serving_capacity::prefill_waves::PrefillPlan};
        const GIB: u64 = 1 << 30;
        let dir = tempfile::tempdir()?;
        testing::write_ergo_mxfp4_snapshot(dir.path());
        let input = cuteafd_loader_plan::plan::PlanInput::open_with_families(dir.path(), cuteafd_loader_ergo::FAMILIES)?;
        let cp = input.checkpoint();
        let cfg = ErgoConfig::from_hf(&cp.config)?;
        let core = CoreInventory::from_checkpoint(&cfg, cp)?;
        let catalog = input.expert_catalog()?;
        let cache = ErgoCacheLayout::new(&cfg, 2)?;
        let context = 262_144u64;
        let mut pool_facts = PoolFacts::new(Context::resolve(context, Some(context)), None, 64);
        pool_facts.memory = cache
            .geometry
            .ranks
            .iter()
            .map(|r| PoolMemory {
                available_bytes: 512 * GIB,
                bytes_per_unit: r.persistent_unit_bytes,
            })
            .collect();
        let pool = placement::prepare_pool(pool_facts)?;
        let prefill = PrefillPlan {
            unit_rows: 1024,
            waves: 1,
            span_rows: 1024,
        };
        let projections = weight_layout::projections_with_manifest(
            &cfg,
            &core,
            2,
            prefill.unit_rows as usize,
            None,
        )?;
        let prepared = fit::ProductionInput {
            full_format: cache.full_format,
            sliding_format: cache.sliding_format,
            cfg: &cfg,
            core: &core,
            projections,
            catalog,
            budgets: (0..2)
                .map(|gpu| {
                    fit::planned_budget(
                        gpu,
                        512 * GIB,
                        512 * GIB,
                        placement::reserve::gpu("ergo"),
                        placement::ArchContext::for_device(
                            "sm_120",
                            placement::inventory::PRO_TOTAL_BYTES,
                        )
                        .context_bytes,
                    )
                })
                .collect(),
            host: fit::HostInput {
                total: 512 * GIB,
                available: 512 * GIB,
                reserve: cuteafd_loader_placement::placement::reserve::DEFAULT_HOST_FLOOR,
                prefix_bytes: Some(0),
                prefix_entries: 0,
                device_sampling: true,
            },
            prefill,
            embedding_homes: vec![EmbeddingHome::Device(0), EmbeddingHome::HostPinned],
            slots: 16,
            decode_rows: 64,
            mark_slots: 0,
            context,
            pool,
            // The omitted selection on MXFP4 experts: i8 prefill, BF16 decode.
            partial_replies: cuteafd_loader_ergo::families::ergo::replies::ErgoPhases::plain(
                cuteafd_loader_ergo::families::ergo::replies::PartialFormat::I8,
                cuteafd_loader_ergo::families::ergo::replies::PartialFormat::Bf16),
            local: fit::LocalPackage::Installed(134_283_968),
            fixed: Vec::new(),
            decode_graphs: true,
            target_mount: weight_layout::target_mount_load(cp, 2)?,
            draft: None,
        }
        .prepare()?;
        let admitted = prepared.admit(fit::production_request(
            Context::resolve(context, Some(context)),
            None,
            Onboard::Layers(63),
            PrefillShape {
                rows: prefill.unit_rows,
                waves: prefill.waves,
            },
            Operation::Serving,
            Some(ResidentWeights(512 * GIB)),
            SparkReplyFormats::default(),
        ))?;
        let charge = admitted
            .solved
            .phases
            .iter()
            .find(|p| p.budget == "rtx0" && p.phase == Phase::Ready)
            .unwrap();
        let bound = charge.owned + charge.opaque;
        check_sample_bounds(&admitted.solved, 0, 0, bound, charge.owned)?;
        let rtx1 = admitted
            .solved
            .phases
            .iter()
            .find(|p| p.budget == "rtx1" && p.phase == Phase::Ready)
            .unwrap();
        check_sample_bounds(&admitted.solved, 1, 1, rtx1.owned + rtx1.opaque, rtx1.owned)?;
        assert!(check_sample_bounds(&admitted.solved, 0, 0, bound + 1, charge.owned).is_err());
        assert!(check_sample_bounds(&admitted.solved, 0, 0, bound, bound + 1).is_err());
        assert!(check_sample_bounds(&admitted.solved, 2, 2, bound, charge.owned).is_err());
        Ok(())
    }

    #[test]
    fn console_layout_retains_admitted_topology_and_eos() -> Result<()> {
        let layout = console_layout("Ergo".into(), PathBuf::from("official"), vec![2, 3], 2, 4, 16, 15)?;
        let json = layout.json(false);
        assert_eq!(layout.eos, vec![2, 3]);
        assert_eq!(json["family"], "ergo");
        assert_eq!(json["text"], false);
        assert_eq!(json["concurrency"], 16);
        assert_eq!(json["lanes"], 1);
        assert_eq!(json["extra"]["rtx_resident_layers"], 15);
        assert_eq!(json["extra"]["spark_routed_layers"], 48);
        assert_eq!(json["extra"]["kv_heads_per_rank"], 4);
        assert!(json["speculator"].is_null());
        assert_eq!(layout.steps[0].rows[0].0, "round.cycle");
        Ok(())
    }
}
