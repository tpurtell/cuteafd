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

/// A real post-load CUDA sample bounds actual occupied bytes against the same
/// sampled-baseline allocating fit. The allocation ledger also retains every
/// named owner (the common Ready/First report emits complete provenance).
/// Not a GPU numerical or latency qualification.
pub(crate) fn check_usage(
    library: &cuteafd_ffi::NativeLibrary,
    physical: &[i32],
    plan: &cuteafd_loader::placement::planner::ResolvedPlan,
) -> Result<()> {
    use crate::shared::inventory::InventoryPhase;
    use cuteafd_ffi::memory_ledger::{self, Space};
    use cuteafd_loader::placement::planner::{Phase, reconcile_usage};
    let measured =
        RuntimeInventory::measure(library, physical, InventoryPhase::PostLoad, |_| Ok(()))?;
    let ledger = memory_ledger::snapshot();
    for (rank, gpu) in measured.gpus.iter().enumerate() {
        let observed = gpu
            .total_bytes
            .checked_sub(gpu.free_bytes)
            .ok_or_else(|| anyhow::anyhow!("invalid Ergo Ready physical sample"))?;
        reconcile_usage(plan, &format!("rtx{rank}"), Phase::Ready, observed)?;
        let charge = plan
            .phases
            .iter()
            .find(|p| p.budget == format!("rtx{rank}") && p.phase == Phase::Ready)
            .ok_or_else(|| anyhow::anyhow!("Ergo allocating Ready phase missing"))?;
        tracing::info!(
            rank,
            device = gpu.device,
            observed,
            owned = charge.owned,
            opaque = charge.opaque,
            tracked = ledger.total(Space::Device, gpu.device),
            "Ergo measured Ready usage bounded by allocating fit"
        );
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
        // The assertion must not match its own string literal in this module.
        let ready = include_str!("ready.rs");
        let production = ready.split_once("#[cfg(test)]").expect("ready.rs test boundary").0;
        assert!(production.contains("reserve::log_plan(&admitted.solved,"));
        assert_eq!(serve.matches(r#"memory_report::log("ready")"#).count(), 1);
        // The Ergo adapter enters the same post-retire First hook used by
        // Qwen-family runtimes, rather than instating another sample point.
        assert!(include_str!("scheduler.rs").contains("common::schedule("));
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
