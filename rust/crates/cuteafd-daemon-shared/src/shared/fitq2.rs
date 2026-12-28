//! FITQ 2.0 coordinator startup, before any weight allocation.
use super::inventory::{InventoryPhase, RuntimeInventory, pending_code};
use crate::shared::{memory::device::Device, peer_split::probed_device};
use anyhow::{Context, Result, ensure};
use cuteafd_core::memory_policy::MemoryPolicy;
use cuteafd_ffi::{NativeLibrary, programs::Programs};
use cuteafd_loader_io::formats::mapped_preload;
use cuteafd_loader_placement::placement::{ProgramSet, fitq2_admission::{Cards, MeasuredCard}};
use cuteafd_loader_placement::plan::{fitq_decode::Decode, fitq_prefill::Policy};
use std::{path::Path, sync::Arc};

pub struct Probe {
    pub host: (u64, u64),
    pub library: Arc<NativeLibrary>,
    pub sms: Vec<u32>,
}

pub fn probe(path: &Path, ids: &[i32], family: &str) -> Result<Probe> {
    let host = mapped_preload::host_memory_before_process()?;
    // SAFETY: the build's own library. All device and program handles borrow it.
    let library = Arc::new(unsafe { NativeLibrary::load(path)? });
    let sms = ids.iter().map(|&id| Device { library: &library, id }.run(|| Ok(u32::try_from(library.sm_count()?)?)))
        .collect::<Result<Vec<_>>>()?;
    if let [first, second] = ids[..] {
        ensure!(probed_device(&library, first, Some(second))? == Some(second),
            "{family} on two cards needs peer access between cards {first} and {second}");
    }
    Ok(Probe { host, library, sms })
}

/// Use the same rank's selection for both module loading and the pending-code charge.
/// The launch order can differ from the physical CUDA ordinals. `experts` names their format in the log.
pub fn measure<'a>(library: &NativeLibrary, ids: &[i32], programs: &Programs<'_>, family: &str, experts: &str,
    selected: impl Fn(usize) -> &'a ProgramSet) -> Result<(RuntimeInventory, Cards)> {
    let split = ids.len() == 2;
    let inventory = RuntimeInventory::measure(library, ids, InventoryPhase::PreWeight, |id| {
        let rank = ids.iter().position(|&card| card == id).context("programs for a card that is not the launch's")?;
        let names = &selected(rank).names;
        let (loaded, skipped) = programs.load_matching(|name| names.iter().any(|wanted| wanted == name))?;
        tracing::info!(device = id, loaded, skipped, family, experts, "programs loaded");
        if split { library.peer_exchange_initialize()?; }
        Ok(())
    })?;
    let policy = MemoryPolicy::current();
    let cards = inventory.gpus.iter().enumerate().map(|(rank, gpu)| Ok(MeasuredCard {
        physical: gpu.total_bytes, limit: policy.gpu_cap_bytes(gpu.total_bytes), free: gpu.free_bytes,
        pending_code: pending_code(library, gpu.device, rank, split, family, experts, selected(rank))?,
    })).collect::<Result<_>>()?;
    Ok((inventory, Cards::Measured(cards)))
}

/// Report the same pre-weight samples that were used for admission.
pub fn record(inventory: &RuntimeInventory, family: &str, native: &Path, manifest: &Path,
    plan: &cuteafd_loader_placement::placement::planner::ResolvedPlan, (gpus, sequences, sparks): (usize, usize, usize),
    details: impl FnOnce(&mut serde_json::Value)) -> Result<()> {
    use crate::shared::memory_report::ready::hash_file;
    inventory.record(family, &inventory.gpus.iter().map(|gpu| gpu.free_bytes).collect::<Vec<_>>());
    let mut common = serde_json::json!({
        "schema_version": 1, "family": family,
        "source_commit": cuteafd_core::build_identity().commit(),
        "source_dirty": cuteafd_core::build_identity().dirty(),
        "toolchain": crate::shared::BUILD_TOOLCHAIN,
        "native_sha256": hash_file(native)?, "programs_sha256": hash_file(manifest)?,
        "layout": format!("{} RTX/{} Sparks; context/{}; C{}; pool/{}", gpus, sparks, plan.served_context(), sequences, plan.pool_tokens),
        "devices": inventory.gpus, "spark_world": sparks, "prefill": plan.decisions.prefill,
    });
    details(&mut common);
    cuteafd_ffi::memory_ledger::fault::set_inputs(serde_json::json!({ "memory_reconciliation_provenance": common }));
    Ok(())
}

/// Placement uses routing order. Expert owners need physical layer order.
pub fn layers(routed: &[usize], onboard: usize, on_cards: bool) -> Vec<usize> {
    let (cards, sparks) = routed.split_at(onboard);
    let mut layers = if on_cards { cards } else { sparks }.to_vec();
    layers.sort_unstable();
    layers
}

pub fn publish_activations(family: &str, phases: [(&str, Decode); 2]) {
    let bits = |policy: Policy| if policy.is_int8() { "INT8" } else { "16 bits, as asked for" };
    for (name, (phase, runs)) in ["exl3-prefill", "exl3-decode"].into_iter().zip(phases) {
        let Decode { core, routed } = runs;
        tracing::info!(phase, core = %core, experts = %routed, "{family} activations in {phase}: dense core {}, routed experts {}; LM head 16 bits",
            bits(core), bits(routed));
        cuteafd_bench::context::set_resolved_with_default(name, &runs.to_string(), &Policy::Int8.to_string());
    }
}
