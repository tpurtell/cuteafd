//! Publish the allocating placement, never a second solve. The shared
//! scheduler takes the joined first-request sample after request retirement.
use crate::shared::{console, inventory::RuntimeInventory};
use anyhow::{Result, ensure};
use cuteafd_loader::placement::{families::ergo::AdmittedErgo, graph_reserve::Resolved};
use cuteafd_loader::serving_capacity::prefill_waves::PrefillPlan;
use std::path::{Path, PathBuf};

pub(crate) fn publish_inputs(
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
    use sha2::{Digest, Sha256};
    let hash = |path: &Path| -> Result<String> {
        let mut file = std::fs::File::open(path)?;
        let mut hash = Sha256::new();
        std::io::copy(&mut file, &mut hash)?;
        Ok(format!("{:x}", hash.finalize()))
    };
    ensure!(
        !inventory.gpus.is_empty() && inventory.gpus.len() == policies.len(),
        "Ergo readiness provenance lacks preweight inventory"
    );
    let placement = &admitted.placement;
    // Shared planner emits alias-free growth owners, device breakdowns and
    // KV geometry from the allocating plan. Without these rows the existing
    // Ready/First reconciler has provenance but nothing to join it to.
    cuteafd_loader::placement::reserve::log_plan(&admitted.solved, "ergo");
    cuteafd_ffi::memory_ledger::fault::set_inputs(serde_json::json!({
        "memory_reconciliation_provenance": {
            "schema_version":1,"family":"ergo","source_commit":env!("CUTEAFD_BUILD_COMMIT"),"source_dirty":env!("CUTEAFD_BUILD_DIRTY"),
            "toolchain":env!("CUTEAFD_BUILD_TOOLCHAIN"),"native_sha256":hash(native)?,"programs_sha256":hash(manifest)?,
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
pub(crate) fn console_layout(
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

fn selector_receipt_key(id: &str) -> Result<String> {
    use anyhow::Context;
    if let Some(key) = id.strip_prefix("selector.sampler.") {
        return Ok(format!(
            "selector.next.sampler.{}",
            cuteafd_core::target_sampler_receipt_key(key)
                .with_context(|| format!("unknown Ergo target sampler owner {key}"))?
        ));
    }
    let leaf = id
        .strip_prefix("selector.")
        .context("Ergo planned selector owner prefix")?;
    ensure!(
        matches!(leaf, "output" | "landing"),
        "Ergo unclassified selector owner {id}"
    );
    Ok(format!("selector.next.{leaf}"))
}

/// Reconcile the shared selector after every lazy owner is reserved, before
/// publishing readiness. It must be allocated on the true vocabulary rank.
pub(crate) fn selector_ready(
    selector: &mut crate::shared::token_io::TokenSelector<'_>,
    physical: &[i32],
    planned: &[cuteafd_loader::placement::planner::Allocation],
) -> Result<()> {
    use crate::shared::memory::receipts::Inventory;
    use anyhow::Context;
    use cuteafd_loader::placement::planner::{
        CoordinatorDevices, Location, serving::ServingOwners,
    };
    ensure!(
        !planned.is_empty(),
        "Ergo selector missing from allocating plan"
    );
    selector.reserve_sampler()?;
    let mut inventory = Inventory::new(
        CoordinatorDevices::new(physical)?,
        "selector",
        ServingOwners::LIFETIME,
        cuteafd_core::memory_layout::Category::Workspace,
        "Ergo selector",
    );
    selector.allocation_receipts(&mut inventory, "next")?;
    let mut actual = std::collections::BTreeMap::new();
    for receipt in inventory
        .receipts
        .iter()
        .filter(|r| r.allocation.location != Location::HOST)
    {
        ensure!(
            actual
                .insert(receipt.allocation.id.as_str(), receipt)
                .is_none(),
            "duplicate Ergo selector receipt {}",
            receipt.allocation.id
        );
    }
    for owner in planned
        .iter()
        .filter(|owner| owner.location != Location::HOST)
    {
        let id = selector_receipt_key(&owner.id)?;
        let r = actual
            .remove(id.as_str())
            .with_context(|| format!("missing Ergo selector owner {id}"))?;
        ensure!(
            r.address != 0
                && r.allocation.location == owner.location
                && r.allocation.bytes == owner.bytes
                && r.allocation.lifetime == owner.lifetime,
            "Ergo selector physical owner differs for {id}"
        );
    }
    ensure!(actual.is_empty(), "unexpected Ergo selector owners");
    Ok(())
}

fn check_sample_bounds(
    plan: &cuteafd_loader::placement::planner::ResolvedPlan,
    rank: usize,
    device: i32,
    observed: u64,
    tracked: u64,
) -> Result<()> {
    use cuteafd_loader::placement::planner::{Phase, reconcile_usage};
    let budget = format!("rtx{rank}");
    reconcile_usage(plan, &budget, Phase::Ready, observed)?;
    let charge = plan
        .phases
        .iter()
        .find(|p| p.budget == budget && p.phase == Phase::Ready)
        .ok_or_else(|| anyhow::anyhow!("Ergo allocating Ready phase missing"))?;
    let bound = charge
        .owned
        .checked_add(charge.opaque)
        .ok_or_else(|| anyhow::anyhow!("Ergo Ready bound overflow"))?;
    ensure!(
        tracked <= bound,
        "Ergo Ready device ledger tracked {tracked} B exceeds allocating bound {bound} B on {budget} (gpu {device})"
    );
    tracing::info!(
        rank,
        device,
        observed,
        owned = charge.owned,
        opaque = charge.opaque,
        tracked,
        "Ergo measured Ready usage bounded by allocating fit"
    );
    Ok(())
}

/// A real post-load CUDA sample bounds actual occupied bytes and tracked device
/// allocations against the same sampled-baseline allocating fit before
/// signaling readiness, failing closed on any capacity overrun. The allocation
/// ledger also retains every named owner (and shared Ready/First reports emit
/// diagnostic reconciliation provenance). Not a GPU numerical or latency check.
pub(crate) fn check_usage(
    library: &cuteafd_ffi::NativeLibrary,
    physical: &[i32],
    plan: &cuteafd_loader::placement::planner::ResolvedPlan,
) -> Result<()> {
    use crate::shared::inventory::InventoryPhase;
    use cuteafd_ffi::memory_ledger::{self, Space};
    let measured =
        RuntimeInventory::measure(library, physical, InventoryPhase::PostLoad, |_| Ok(()))?;
    let ledger = memory_ledger::snapshot();
    for (rank, gpu) in measured.gpus.iter().enumerate() {
        let observed = gpu
            .total_bytes
            .checked_sub(gpu.free_bytes)
            .ok_or_else(|| anyhow::anyhow!("invalid Ergo Ready physical sample"))?;
        let tracked = u64::try_from(ledger.total(Space::Device, gpu.device))?;
        check_sample_bounds(plan, rank, gpu.device, observed, tracked)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader::placement::planner::{
        Location,
        serving::{SelectorOwners, ServingOwners},
    };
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
        use cuteafd_loader::{
            families::ergo::{ErgoConfig, cache::ErgoCacheLayout, core::CoreInventory, weight_layout},
            placement::{
                self, Onboard, PoolFacts, PoolMemory, ResidentWeights, families::ergo as fit,
                planner::{Context, EmbeddingHome, Operation, Phase, PrefillShape},
            },
            plan::{PlanInput, testing},
            serving_capacity::prefill_waves::PrefillPlan,
        };
        const GIB: u64 = 1 << 30;
        let dir = tempfile::tempdir()?;
        testing::write_ergo_mxfp4_snapshot(dir.path());
        let input = PlanInput::open(dir.path())?;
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
                reserve: cuteafd_loader::placement::reserve::DEFAULT_HOST_FLOOR,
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
            partial_reply_formats: SparkReplyFormats::default(),
            local: fit::LocalPackage::Installed(134_283_968),
            fixed: Vec::new(),
            decode_graphs: true,
            graph_checkpoint: None,
            graph_programs: None,
            graph_physical_sms: None,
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

    #[test]
    fn selector_keys_follow_generic_allocating_recipe_not_family_private_prefix() -> Result<()> {
        for (rank, rows) in [(0, 16), (1, 64)] {
            let owners = SelectorOwners {
                location: Location::coordinator(rank),
                capacity: rows,
                vocab: 262144,
                device_sampling: true,
            }
            .allocations("selector", ServingOwners::LIFETIME)?;
            let keys = owners
                .iter()
                .map(|owner| selector_receipt_key(&owner.id))
                .collect::<Result<std::collections::BTreeSet<_>>>()?;
            assert_eq!(keys.len(), owners.len());
            assert!(
                keys.contains("selector.next.output") && keys.contains("selector.next.landing")
            );
            assert!(
                keys.iter()
                    .filter(|s| s.starts_with("selector.next.sampler."))
                    .count()
                    > 1
            );
            assert!(owners.iter().all(|o| o.lifetime == ServingOwners::LIFETIME));
            assert!(selector_receipt_key("selector.next.output").is_err());
        }
        Ok(())
    }
}
