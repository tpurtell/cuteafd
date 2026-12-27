//! Per-family `FAMILY_RESERVE` constants and the shared reserve helpers
//! (`cuteafd_core::memory_policy`). Every constant defaults to 0: the named,
//! measured components (CUDA context, loaded code, graphs, runtime growth)
//! carry each family's reserve. Each comment records the headroom the
//! constant replaced and what it probably covered; the values are
//! placeholders until the family's memory budget is measured.
use cuteafd_core::memory_policy::{DeviceKind, MemoryPolicy};

/// Default host RAM kept outside prefix and pinned backing budgets.
pub const DEFAULT_HOST_FLOOR: u64 = 8 << 30;

pub fn host(total_bytes: u64, floor_bytes: u64) -> u64 {
    floor_bytes.max(total_bytes / 10)
}

/// GLM 5.3 and Mistral Large 4 (GLM DSA executor). Inherited: 2 GiB hardcoded
/// headroom (`families/glm5/mod.rs:1274` serve, `LayoutOptions::headroom_bytes`
/// plan, dev `3ce3fbd19`). Probably covered allocator rounding and post-ready
/// growth beyond the #1242 census figures. Placeholder for measurement.
pub const GLM5: u64 = 0;
/// GLM 5.3 Flash. Inherited: 2 GiB `--headroom-gib` / `GLM5_FLASH_HEADROOM_GIB`
/// (`families/glm5_flash/mod.rs:155-159`, dev `3ce3fbd19`). Empty: the growth
/// the K4 1-Spark probe measured is charged to named owners — driver stream
/// slabs per coordinator GPU (#1511), native module code inside the measured
/// pre-weight baseline (#1554) and the pinned host page tables — while its
/// startup decode graphs are driver-owned instantiations no allocation ledger
/// sees; a capture that fails names its shape and owner (`glmf.graphs.<gpu>`)
/// and the levers that free memory (#1577). #1442 follows the residual from a
/// pool-filled Ready; #1627 replaces the lazy graph allowance with a bounded
/// per-device graph cache.
pub const GLM5_FLASH: u64 = 0;
/// Kimi K3. Inherited: 2 GiB hardcoded headroom (`families/kimi_k3/startup.rs:194`,
/// dev `3ce3fbd19`). Probably covered allocator slack and unmeasured workspaces
/// (no warmed census yet). Placeholder for measurement.
pub const KIMI_K3: u64 = 0;
/// Muse Spark. Inherited: 2 GiB hardcoded headroom (`families/muse_spark/serve.rs:211`,
/// dev `3ce3fbd19`). Covered first-use CUDA/module/allocator growth beyond a
/// 160 MiB opaque per-GPU estimate. Deleted in the 2026-11-08 memory campaign:
/// module loads now happen before the measured pre-weight sample (#1554), the
/// driver stream slabs are charged per GPU (`muse/driver-stream-slabs/gpuN`),
/// and the measured unexplained residual at Ready is inside `MEMORY_PADDING`.
pub const MUSE_SPARK: u64 = 0;
/// Step-5. Inherited: 2 GiB headroom (`families/step5/serve.rs:317`, dev
/// `3ce3fbd19`), covering allocator slack and runtime growth; Step-5 captures
/// no graphs. Measured 0 on 2026-11-09; HQA EXL3 K4/K6 core, MTP3, ostrich,
/// dodo and emu, full-device cap, 50 MiB padding, `FAMILY_RESERVE=0`, KV
/// target = max = 100M. One RTX PRO 6000 charged named owners 101,905,094,192 B
/// against 101,907,562,496 B CUDA used (+2,468,304 B, 2.35 MiB); two RTX PRO
/// 6000 charged 101,836,169,716 B against 101,840,388,096 B on the first card
/// and 91,740,479,988 B against 91,744,698,368 B on the second (+4,218,380 B,
/// 4.02 MiB each). Samples through prefill, decode and the post-sweep window
/// stay at the Ready value and the daemon reports 0 B allocated after Ready, so
/// the residual is the same after a served request. The 1x measurement reads
/// 2,402,768 B at the shipping-default pool too, so it is independent of pool
/// size. Every owner is charged from `placement/families/step5.rs`: weight
/// arenas, SM120 allocation tails, BLAS handles per device and thread, measured
/// peak-live-stream slabs, and driver page tables for pinned host.
pub const STEP5: u64 = 0;
/// Qwen MoE (qwen4). Inherited: max(2 GiB, 3 GiB) = 3 GiB headroom
/// (`families/qwen4/admission.rs:80`, `dual.rs:93`, dev `3ce3fbd19`). Probably
/// covered lazy cuBLAS/graph growth beyond the startup-graph margin.
/// Placeholder for measurement.
pub const QWEN4: u64 = 0;
/// Dense Qwen (qwen3_5). Inherited: 1 GiB headroom
/// (`placement/families/qwen3_5/admission.rs:63`, dev `3ce3fbd19`) beside a
/// 512 MiB "dense head/runtime growth" estimate. Both are gone: the runtime
/// now charges named owners (drafter workspace/rings/staging, stream slabs,
/// allocation-granularity tails, driver page tables, shared cuBLAS
/// allowances). Measured 2026-11-09 on Qwen3.8-27B BF16 min (1x RTX PRO
/// 6000, `MEMORY_PADDING=50MiB`, 100M KV): charged 101,899,320,813 B vs
/// 101,892,816,896 B used at Ready and after the first served request ->
/// residual -6.2 MiB, and serving adds no device bytes.
pub const QWEN3_5: u64 = 0;
/// DeepSeek V4. Inherited: 3 GiB headroom floor (2.9 GiB on cards <=32 GiB)
/// from `deepseek_v4_headroom_bytes` and `--reserve-gib` 10 (dev `3ce3fbd19`).
/// Probably covered allocator slack and unmeasured workspace beside the lazy
/// graph budget. Placeholder for measurement.
pub const DEEPSEEK_V4: u64 = 0;
/// DeepSeek V4.1. Inherited: none (its measured graph and runtime-growth
/// reserves stay as named components; `--memory-reservation` was an optional
/// ceiling, now `GPU_MEMORY_CAP`). Placeholder for measurement.
pub const DEEPSEEK_V41: u64 = 0;
/// MiMo V2.6. Inherited: max(3% of the card + 64 MiB Spark intake probe,
/// 2.9 GiB small-card floor) (`families/mimo_v2/admission.rs:354`, dev
/// `3ce3fbd19`), about 2.9 GiB on a PRO. Probably covered allocator slack and
/// post-ready growth beyond the 570 MiB measured runtime figure; the 64 MiB
/// probe stays a named component. Placeholder for measurement.
pub const MIMO_V2: u64 = 0;
/// Ergo. Zero placeholder constant until full runtime serving memory is measured.
pub const ERGO: u64 = 0;
/// LFM3 (RTX-only). Inherited: none; the family was ported after the
/// 2026-11 reserve campaign and never had a hardcoded headroom. Its admission
/// (`placement/families/lfm3.rs`) charges every startup owner by name: the
/// per-rank weight arena and its tail, workspace, paged KV, convolution/SWA
/// state, prefix marks, the TP2 peer exchange, the logit buffers, the device
/// selector and the provisional decode-graph allowance. Startup reconciles the
/// engine's retained owners against that plan before readiness. No Ready
/// residual has been measured yet; 0 until one is.
pub const LFM3: u64 = 0;
/// Mini: named stream, mapping and other calibrated physical owners; no family padding.
pub const INKLING2_MINI: u64 = 0;
/// NemoChonk: named arenas, GDP/DSA state owners, workspaces, and provisional graph envelopes; no family padding.
pub const NEMOCHONK: u64 = 0;

/// The family's `FAMILY_RESERVE` constant by family id.
pub fn family_constant(family: &str) -> u64 {
    match family {
        "glm5" | "mistral_large4" => GLM5,
        "glm5_flash" => GLM5_FLASH,
        "kimi_k3" => KIMI_K3,
        "muse_spark" => MUSE_SPARK,
        "step5" => STEP5,
        "qwen4" | "qwen4_moe" => QWEN4,
        "qwen3_5" => QWEN3_5,
        "deepseek_v4" => DEEPSEEK_V4,
        "deepseek_v41" => DEEPSEEK_V41,
        "mimo_v2" => MIMO_V2,
        "ergo" => ERGO,
        "lfm3" => LFM3,
        "inkling2_mini" => INKLING2_MINI,
        "nemochonk" => NEMOCHONK,
        _ => 0,
    }
}

/// The plan's name for [`untabled_baseline`].
pub const UNTABLED_BASELINE: &str = "typical card baseline beyond the tables";

/// What a card holds at the server's sample before weights, beyond the CUDA context and program code in
/// the family's planning tables. Only a plan without a card sample counts it; elsewhere it is 0.
///
/// Measured on raptor from 2026-12-17 to 27 as sampled occupancy + pending code - tables, first / second card:
/// Ling-3.3 42 / 53 MiB, GLM-5.4 48 / 57, GLM Flash 24 / 35, Hy4 and Hy4-flash 52 / 63, Qwen4 MoE 44 / 67, Kimi K3.1 24 / 35,
/// V4.1 0 / 11. The modules hold 82 to 118 MiB, more than their formula says; the second card has 8 MiB more
/// in use and 3 MiB less in total. NemoChonk (96 / 109) and Ling have no program code in their tables.
pub fn untabled_baseline(family: &str) -> u64 {
    if !MemoryPolicy::current().unsampled_cards { return 0; }
    match family {
        "nemochonk" | "ling3" => 110 << 20,
        _ => 68 << 20,
    }
}

/// The per-GPU named reserve a family's budgets keep free: `GPU_RESERVE`
/// when set, else `FAMILY_RESERVE` (the key or the family constant) plus release padding.
/// A plan without a card sample adds [`untabled_baseline`].
pub fn gpu(family: &str) -> u64 {
    MemoryPolicy::current().named_reserve(DeviceKind::Gpu, family_constant(family)).saturating_add(untabled_baseline(family))
}

/// The per-Spark named reserve (`SPARK_RESERVE`, else 0).
pub fn spark() -> u64 {
    MemoryPolicy::current().named_reserve(DeviceKind::Spark, 0)
}

/// Nonzero layout items for the named reserve: `GPU_RESERVE` when overridden,
/// else separate `family reserve` and `release padding` components, and a plan's [`untabled_baseline`].
pub fn gpu_item(family: &str) -> Vec<cuteafd_core::memory_layout::Item> {
    use cuteafd_core::memory_layout::{Basis, Category, Item, ItemLifetime};
    let untabled = untabled_baseline(family);
    let bytes = gpu(family) - untabled;
    let name = if MemoryPolicy::current().gpu_reserve.is_some() { "GPU_RESERVE" } else { "family reserve" };
    let padding = MemoryPolicy::current().release_padding();
    [(name, bytes.saturating_sub(padding)), ("release padding", padding), (UNTABLED_BASELINE, untabled)].into_iter()
        .filter(|(_, bytes)| *bytes > 0)
        .map(|(name, bytes)| Item::new(Category::Reserved, name, "", bytes, Basis::Formula)
            .with_lifetime(ItemLifetime::PostReadyReserve)).collect()
}

/// A built-in GPU reserve component's charged bytes (0 under `GPU_RESERVE`).
pub fn gpu_component(bytes: u64) -> u64 {
    MemoryPolicy::current().component(DeviceKind::Gpu, bytes)
}

/// A built-in Spark reserve component's charged bytes (0 under `SPARK_RESERVE`).
pub fn spark_component(bytes: u64) -> u64 {
    MemoryPolicy::current().component(DeviceKind::Spark, bytes)
}

/// Categorize already-admitted items once. A shared-planner budget carries
/// named policy reserve outside its items; an allocating family layout carries
/// those rows inline. Do not resolve the memory policy again in the latter case.
fn categorize(device: String, cap_bytes: u64, items: &[cuteafd_core::memory_layout::Item],
    include_policy_reserve: bool) -> cuteafd_core::memory_policy::DeviceBreakdown {
    use cuteafd_core::memory_layout::Category;
    use cuteafd_core::memory_policy::{DeviceBreakdown, ReserveComponent};
    let mut breakdown = DeviceBreakdown { device, cap_bytes, weights_bytes: 0, workspace_bytes: 0,
        reserve: Vec::new(), reserve_overridden: false, kv_bytes: 0, other_bytes: 0 };
    let mut components = std::collections::BTreeMap::<String, u64>::new();
    for item in items {
        let sum = match item.category {
            Category::Weights | Category::Embedding | Category::Experts | Category::Drafter => &mut breakdown.weights_bytes,
            Category::Workspace | Category::Transport | Category::Staging => &mut breakdown.workspace_bytes,
            Category::Kv | Category::Prefix => &mut breakdown.kv_bytes,
            Category::Tables if item.group == cuteafd_core::RHT128_SIGN_TABLES_OWNER => {
                let entry = components.entry(item.group.clone()).or_default();
                *entry = entry.saturating_add(item.bytes);
                continue;
            }
            Category::Tables => &mut breakdown.other_bytes,
            Category::Runtime | Category::Reserved => {
                // Named by the item group's leading label (sources carry long evidence).
                let name = item.group.split([':', ';', '(']).next().unwrap_or(&item.group).trim();
                if include_policy_reserve || !matches!(name, "family reserve" | "release padding" | "GPU_RESERVE" | "SPARK_RESERVE" | UNTABLED_BASELINE) {
                    let entry = components.entry(name.to_owned()).or_default();
                    *entry = entry.saturating_add(item.bytes);
                }
                continue;
            }
        };
        *sum = sum.saturating_add(item.bytes);
    }
    breakdown.reserve = components.into_iter().map(|(name, bytes)| ReserveComponent { name, bytes }).collect();
    breakdown
}

/// Breakdown of an allocating layout whose items already include every
/// reservation. In particular, the fit's lazy graph growth owner is the shared
/// reconciliation graph reserve, not a second charge or a ready allocation.
pub fn breakdown_allocating_layout(device: &cuteafd_core::memory_layout::DeviceLayout, reserve_overridden: bool)
    -> cuteafd_core::memory_policy::DeviceBreakdown {
    use cuteafd_core::memory_layout::{Category, ItemLifetime};
    let mut items = device.items.clone();
    for item in &mut items {
        if item.category == Category::Runtime && item.lifetime == ItemLifetime::PostReadyReserve
            && item.group == super::inventory::GRAPH_GROWTH {
            item.group = "graph reserve".into();
        }
    }
    let mut breakdown = categorize(device.name(), device.capacity_bytes, &items, true);
    // A zero-byte override has no item; its policy flag is still meaningful.
    breakdown.reserve_overridden = reserve_overridden;
    breakdown
}

/// The startup breakdown of one device from its layout items: cap, weights,
/// workspaces, the named reserve components (runtime, graph and reserved
/// items, plus the policy's named reserve) and KV.
pub fn breakdown(device: impl Into<String>, kind: DeviceKind, cap_bytes: u64, named_reserve: u64,
    items: &[cuteafd_core::memory_layout::Item]) -> cuteafd_core::memory_policy::DeviceBreakdown {
    use cuteafd_core::memory_policy::ReserveComponent;
    let policy = MemoryPolicy::current();
    let overridden = policy.reserve_override(kind).is_some();
    let mut breakdown = categorize(device.into(), cap_bytes, items, false);
    breakdown.reserve_overridden = overridden;
    let named = match (overridden, kind) {
        (true, DeviceKind::Gpu) => "GPU_RESERVE",
        (true, DeviceKind::Spark) => "SPARK_RESERVE",
        (false, _) => "family reserve",
    };
    // Sparks carry no family reserve; only an explicit SPARK_RESERVE is named there.
    if kind == DeviceKind::Gpu || overridden {
        let padding = if kind == DeviceKind::Gpu { policy.release_padding() } else { 0 };
        breakdown.reserve.push(ReserveComponent { name: named.into(), bytes: named_reserve.saturating_sub(padding) });
        if kind == DeviceKind::Gpu && !overridden {
            breakdown.reserve.push(ReserveComponent { name: "release padding".into(), bytes: padding });
        }
    }
    breakdown
}

/// Log one line per device (each coordinator GPU and each Spark): the cap,
/// weights, workspaces, the named reserve components, KV target/min/max and
/// the final pool. `cuteafd plan` prints the same lines.
pub fn log_layout(layout: &cuteafd_core::memory_layout::MemoryLayout, family: &str,
    gpu_caps: &[u64], resolved: &super::PoolPolicy) {
    for line in layout_lines(layout, family, gpu_caps, resolved) {
        tracing::info!(target: "cuteafd::memory_policy", "{line}");
    }
}

/// Refused inventory-only reports show requested bounds without preparing a
/// curve domain; successful plans always render their retained policy.
pub fn report_layout_lines(layout: &cuteafd_core::memory_layout::MemoryLayout, family: &str,
    gpu_caps: &[u64], retained: Option<super::PoolPolicy>, context: super::planner::Context,
    requested: Option<u64>, target: Option<u64>) -> Result<Vec<String>, cuteafd_core::memory_policy::PolicyError> {
    if let Some(pool) = retained {
        return Ok(layout_lines(layout, family, gpu_caps, &pool));
    }
    let mut bounds = super::pool::resolve_bounds(context.maximum, target)?;
    bounds.target = bounds.target.max(context.required());
    bounds.min = super::PoolPolicy::normalize_request(requested).unwrap_or(bounds.min).max(context.required());
    bounds.max = super::PoolPolicy::normalize_request(requested).or(bounds.max);
    Ok(layout_bound_lines(layout, family, gpu_caps, bounds))
}

/// Render the admitted policy witness, without resolving target/min/max again.
pub fn layout_lines(layout: &cuteafd_core::memory_layout::MemoryLayout, family: &str,
    gpu_caps: &[u64], resolved: &super::PoolPolicy) -> Vec<String> {
    layout_bound_lines(layout, family, gpu_caps, resolved.bounds())
}

fn layout_bound_lines(layout: &cuteafd_core::memory_layout::MemoryLayout, family: &str,
    gpu_caps: &[u64], kv: cuteafd_core::memory_policy::KvBounds) -> Vec<String> {
    use cuteafd_core::memory_layout::DeviceKind as Layout;
    let pool = cuteafd_core::memory_policy::PoolBreakdown { kv, pool_tokens: layout.pool_tokens };
    layout.devices.iter().map(|device| {
        let (kind, untabled, named) = match device.kind {
            Layout::Rtx => (DeviceKind::Gpu, untabled_baseline(family), gpu(family) - untabled_baseline(family)),
            Layout::Spark => (DeviceKind::Spark, 0, spark()),
        };
        let cap = match device.kind {
            Layout::Rtx => gpu_caps.get(device.index as usize).copied().unwrap_or(device.capacity_bytes),
            // A Spark's cap is its worker ceiling.
            Layout::Spark if device.worker_budget_bytes > 0 => device.worker_budget_bytes,
            Layout::Spark => device.capacity_bytes,
        };
        let mut breakdown = breakdown(device.name(), kind, cap, named, &device.items);
        if untabled > 0 {
            breakdown.reserve.push(cuteafd_core::memory_policy::ReserveComponent { name: UNTABLED_BASELINE.into(), bytes: untabled });
        }
        let mut line = cuteafd_core::memory_policy::render_line(&breakdown, &pool);
        for graph in device.items.iter().filter(|item| item.group.starts_with("startup graphs: ")
            && item.group.contains("GRAPH_NODE_PADDING=")) {
            line.push_str(&format!("; {} (padding included, not a reserve)", graph.group));
        }
        line
    }).collect()
}

/// Log the admitted per-device breakdown of a shared-planner plan (each
/// coordinator GPU and each Spark budget), at runtime admission.
pub fn log_plan(plan: &super::planner::ResolvedPlan, family: &str) {
    use super::planner::{Device, Domain, Location};
    let policy = MemoryPolicy::current();
    let Some(resolved) = plan.pool_policy else { return };
    let kv = resolved.bounds();
    let pool = cuteafd_core::memory_policy::PoolBreakdown { kv, pool_tokens: plan.pool_tokens };
    // Preserve the alias-free accepted owners across every physical domain,
    // including host/pinned/managed locations sharing a GB10 budget.
    let domains: Vec<_> = plan.budgets.iter().map(|budget| {
        let items: Result<Vec<_>, _> = budget.locations.iter().map(|location|
            plan.reservation_items_at(*location, super::planner::Phase::Growth)).collect();
        serde_json::json!({"id": budget.id, "budget": budget,
            "items": items.ok().map(|rows| rows.into_iter().flatten().collect::<Vec<_>>()),
            "phase": "Growth"})
    }).collect();
    cuteafd_ffi::memory_ledger::fault::set_inputs(serde_json::json!({
        "memory_dashboard_plan": {"domains": domains},
        "kv_geometry": {"pages": plan.pool_tokens.checked_div(plan.pool_page_rows),
            "tokens_per_page": plan.pool_page_rows, "capacity_tokens": plan.pool_tokens,
            "status": "admitted planner geometry; live pool occupancy not captured"},
        "graph_node_padding": {"value": policy.graph_node_padding, "source": "GRAPH_NODE_PADDING percentage/bytes per node; independent of GPU_RESERVE"},
        "memory_padding": {"bytes_per_gpu": policy.release_padding(),
            "source": if policy.gpu_reserve.is_some() { "GPU_RESERVE override" }
                else if policy.memory_padding.is_some() { "MEMORY_PADDING / --memory-padding" }
                else { "cuteafd-core::memory_policy::DEFAULT_MEMORY_PADDING" }},
        "family": family, "context_tokens": plan.served_context(), "pool_tokens": plan.pool_tokens,
        "kv_target_tokens": kv.target, "kv_min_tokens": kv.min, "kv_max_tokens": kv.max,
        "prefill_rows": plan.decisions.prefill.rows, "prefill_waves": plan.decisions.prefill.waves,
        "prefill_span_rows": plan.decisions.prefill.rows.saturating_mul(plan.decisions.prefill.waves),
        "lanes": plan.decisions.lanes, "onboard_layers": plan.decisions.onboard_layers,
        "spark_reply_formats": plan.decisions.spark_reply_formats,
    }));
    for budget in &plan.budgets {
        let (kind, location) = match budget.locations.first().map(|location| location.device) {
            Some(Device::Coordinator(gpu)) => (DeviceKind::Gpu, Location::coordinator(gpu)),
            Some(Device::Spark(rank)) => (DeviceKind::Spark, Location { device: Device::Spark(rank), domain: Domain::Managed }),
            _ => continue,
        };
        for graph in plan.facts.allowances.iter().filter(|owner| owner.location == location
            && owner.source.starts_with("startup graphs: ") && owner.source.contains("GRAPH_NODE_PADDING=")) {
            tracing::info!(target: "cuteafd::memory_policy", device = %budget.id,
                graph_bytes = graph.bytes, "{} (padding included, not a reserve)", graph.source);
        }
        // Admission protects the serving peak, not just the backings allocated
        // at Ready. Lazy prefill workspaces and their derived owners start at Growth.
        let Ok(items) = plan.items_at(location, super::planner::Phase::Growth) else { continue };
        let cap = budget.physical_bytes.min(budget.logical_bytes);
        let breakdown = breakdown(budget.id.clone(), kind, cap, budget.headroom, &items);
        cuteafd_ffi::memory_ledger::fault::set_inputs(serde_json::json!({format!("device.{}", budget.id): breakdown}));
        let line = cuteafd_core::memory_policy::render_line(&breakdown, &pool);
        tracing::info!(target: "cuteafd::memory_policy", "{line}; GRAPH_NODE_PADDING {} (included in graph owner)", policy.graph_node_padding);
    }
}

/// Log the admitted per-GPU breakdown of a legacy-solver placement.
pub fn log_placement(placement: &super::Placement, request: &super::PlacementRequest) {
    let policy = MemoryPolicy::current();
    let kv = request.pool.bounds();
    let pool = cuteafd_core::memory_policy::PoolBreakdown { kv, pool_tokens: placement.pool_tokens };
    for (gpu, (budget, items)) in request.inventory.gpus.iter().zip(&placement.items).enumerate() {
        let line = cuteafd_core::memory_policy::render_line(&breakdown(format!("rtx{gpu}"), DeviceKind::Gpu,
            budget.capacity_bytes, budget.reserve_bytes, items), &pool);
        tracing::info!(target: "cuteafd::memory_policy", "{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_reserve_keeps_the_configured_floor_or_one_tenth() {
        let crossover = 80 << 30;
        assert_eq!(host(crossover - 1, DEFAULT_HOST_FLOOR), 8 << 30);
        assert_eq!(host(crossover, DEFAULT_HOST_FLOOR), 8 << 30);
        assert_eq!(host(crossover + 10, DEFAULT_HOST_FLOOR), (8 << 30) + 1);
        assert_eq!(host(100, 0), 10);
        assert_eq!(host(100, 19), 19);
    }

    #[test]
    fn allocating_breakdown_keeps_zero_override_without_reconstructing_policy_padding() {
        use cuteafd_core::memory_layout::{Basis, Category, DeviceKind as Layout, DeviceLayout, Item};
        let device = DeviceLayout { kind: Layout::Rtx, index: 0, capacity_bytes: 1000,
            worker_budget_bytes: 0, kv_tokens: 256,
            items: vec![Item::new(Category::Kv, "pool", "", 900, Basis::Exact)] };
        let row = breakdown_allocating_layout(&device, true);
        assert_eq!(row.kv_bytes, 900);
        assert!(row.reserve.is_empty() && row.reserve_overridden);
        assert_eq!(row.other_bytes, 0);
    }

    #[test]
    fn family_constants_default_to_zero_and_policy_overrides() {
        for family in ["glm5", "mistral_large4", "glm5_flash", "kimi_k3", "muse_spark", "step5", "qwen4",
            "qwen3_5", "deepseek_v4", "deepseek_v41", "mimo_v2", "ergo", "lfm3"] {
            assert_eq!(gpu(family), family_constant(family) + cuteafd_core::memory_policy::DEFAULT_MEMORY_PADDING, "{family}");
        }
        MemoryPolicy { family_reserve: Some(5), ..Default::default() }.scoped(|| {
            assert_eq!(gpu("glm5"), 5 + cuteafd_core::memory_policy::DEFAULT_MEMORY_PADDING);
            assert_eq!(gpu_component(7), 7);
        });
        MemoryPolicy { gpu_reserve: Some(9), family_reserve: Some(5), ..Default::default() }.scoped(|| {
            assert_eq!((gpu("glm5"), gpu_component(7), spark_component(7), spark()), (9, 0, 7, 0));
        });
        MemoryPolicy { spark_reserve: Some(3), ..Default::default() }.scoped(|| {
            assert_eq!((spark(), spark_component(7), gpu_component(7)), (3, 0, 7));
        });
    }

    #[test]
    fn a_plan_without_a_card_sample_keeps_and_names_the_typical_baseline() {
        use cuteafd_core::memory_layout::{Category, DeviceKind as Kind, DeviceLayout, MemoryLayout};
        use crate::placement::planner::{search::apply_reserve_override, Baseline, Budget, Contract, Facts, Location, PhaseOrder, Refusal};
        let padding = cuteafd_core::memory_policy::DEFAULT_MEMORY_PADDING;
        assert_eq!((untabled_baseline("glm54"), gpu("glm54")), (0, padding), "a server and the planner tests count nothing");
        let plan = MemoryPolicy { unsampled_cards: true, ..Default::default() };
        plan.scoped(|| {
            assert_eq!((gpu("glm54"), gpu("nemochonk"), spark()), (padding + (68 << 20), padding + (110 << 20), 0));
            let items = gpu_item("glm54");
            assert_eq!(items.iter().map(|item| item.bytes).sum::<u64>(), gpu("glm54"));
            assert!(items.iter().any(|item| item.group == UNTABLED_BASELINE && item.category == Category::Reserved));
            let device = |kind| DeviceLayout { kind, index: 0, capacity_bytes: 96 << 30, worker_budget_bytes: 0, kv_tokens: 0,
                items: if kind == Kind::Rtx { items.clone() } else { vec![] } };
            let layout = MemoryLayout { devices: vec![device(Kind::Rtx), device(Kind::Spark)], pool_tokens: 0, waste: vec![], notes: vec![] };
            let lines = report_layout_lines(&layout, "glm54", &[96 << 30], None,
                crate::placement::planner::Context::automatic(262_144), None, None).unwrap();
            assert!(lines[0].contains("reserve 168MiB [family reserve 0MiB, release padding 100MiB, \
                typical card baseline beyond the tables 68MiB]"), "{}", lines[0]);
            assert!(!lines[1].contains(UNTABLED_BASELINE), "{}", lines[1]);
        });
        // GPU_RESERVE replaces the reserve, not what the card already holds.
        MemoryPolicy { gpu_reserve: Some(9), ..plan }.scoped(|| {
            assert_eq!((gpu("glm54"), gpu_item("glm54").len()), (9 + (68 << 20), 2));
            let location = Location::coordinator(0);
            let mut budgets = [Budget { id: "rtx0".into(), locations: vec![location], physical_bytes: 96 << 30, logical_bytes: 96 << 30,
                headroom: gpu("glm54"), baseline: Baseline::Forecast { occupied: 0, source: "test".into(), assumed: false } }];
            let facts = Facts { allocation_granularity: vec![], driver_page_tables: vec![], resident_weights: vec![],
                phase_order: PhaseOrder::TARGET_THEN_DRAFT, allocations: vec![], deferred: vec![], sequential: vec![], reservations: vec![],
                allowances: vec![] };
            apply_reserve_override(&mut Contract::fixed(64, 1, 1, facts), &mut budgets);
            assert_eq!(budgets[0].headroom, 9 + (68 << 20));
            MemoryPolicy { gpu_reserve: Some(u64::MAX), ..plan }.scoped(|| {
                budgets[0].headroom = gpu("glm54");
                assert!(matches!(budgets[0].available(), Err(Refusal::Capacity { .. })), "too large, not wrapped");
            });
        });
    }

    #[test]
    fn breakdown_names_every_reserve_component_and_the_family_reserve() {
        use cuteafd_core::memory_layout::{Basis, Category, Item};
        let items = [Item::new(Category::Weights, "attention", "bf16", 40 << 30, Basis::Exact),
            Item::new(Category::Workspace, "decode", "", 2 << 30, Basis::Formula),
            Item::new(Category::Runtime, "CUDA context and cuBLAS", "", 627 << 20, Basis::Calibrated),
            Item::new(Category::Runtime, "GLM startup graph instantiate: Measured; #1242", "", 2 << 30, Basis::Calibrated),
            Item::new(Category::Kv, "records", "", 30 << 30, Basis::Formula)];
        let device = MemoryPolicy { family_reserve: Some(1 << 30), ..Default::default() }
            .scoped(|| breakdown("rtx0", DeviceKind::Gpu, 96 << 30, gpu("glm5"), &items));
        assert_eq!((device.weights_bytes, device.workspace_bytes, device.kv_bytes), (40 << 30, 2 << 30, 30 << 30));
        let names = device.reserve.iter().map(|c| (c.name.as_str(), c.bytes)).collect::<Vec<_>>();
        assert_eq!(names, [("CUDA context and cuBLAS", 627 << 20), ("GLM startup graph instantiate", 2 << 30),
            ("family reserve", 1 << 30), ("release padding", cuteafd_core::memory_policy::DEFAULT_MEMORY_PADDING)]);
        assert!(!device.reserve_overridden);
        let overridden = MemoryPolicy { gpu_reserve: Some(5 << 30), ..Default::default() }
            .scoped(|| breakdown("rtx0", DeviceKind::Gpu, 96 << 30, gpu("glm5"), &items[..2]));
        assert!(overridden.reserve_overridden);
        assert_eq!(overridden.reserve_bytes(), 5 << 30);
        assert_eq!(overridden.reserve.last().unwrap().name, "GPU_RESERVE");
    }

    #[test]
    fn unadmitted_layout_renders_requested_bounds_without_pool_geometry() {
        use cuteafd_core::memory_layout::{DeviceKind, DeviceLayout, MemoryLayout};
        let layout = MemoryLayout { devices: vec![DeviceLayout { kind: DeviceKind::Rtx,
            index: 0, capacity_bytes: 32 << 30, worker_budget_bytes: 0, kv_tokens: 0,
            items: vec![] }], pool_tokens: 0, waste: vec![], notes: vec!["original refusal".into()] };
        let lines = MemoryPolicy::default().scoped(|| report_layout_lines(&layout, "fixture", &[32 << 30],
            None, super::super::planner::Context::automatic(262_144), None, None)).unwrap();
        assert!(lines[0].contains("KV target 2097152 min 262144 max unbounded, pool 0 tokens"));
        let pinned = MemoryPolicy::default().scoped(|| report_layout_lines(&layout, "fixture", &[32 << 30],
            None, super::super::planner::Context::automatic(262_144), Some(65_537), Some(3 << 20))).unwrap();
        assert!(pinned[0].contains("KV target 3145728 min 65537 max 65537, pool 0 tokens"));
        assert_eq!(layout.notes, ["original refusal"]);
    }

    #[test]
    fn layout_lines_show_computed_graph_padding_inside_each_owner() {
        use cuteafd_core::memory_layout::{Basis, Category, DeviceKind as Kind, DeviceLayout, Item, MemoryLayout};
        let layout = MemoryLayout { devices: vec![DeviceLayout { kind: Kind::Rtx, index: 0,
            capacity_bytes: 96 << 30, worker_budget_bytes: 0, kv_tokens: 1 << 20,
            items: vec![Item::new(Category::Runtime,
                "startup graphs: fixture rank 0; nodes=10; measured-rate bytes=66800; GRAPH_NODE_PADDING=1670 bytes (2.50%); packed=2097152 bytes",
                "", 2 << 20, Basis::Formula)] }], pool_tokens: 1 << 20, waste: vec![], notes: vec![] };
        let lines = MemoryPolicy { gpu_reserve: Some(0), ..Default::default() }
            .scoped(|| layout_lines(&layout, "glm5", &[96 << 30], &super::super::prepare_pool(
                crate::plan::testing::pool_facts(&[96 << 30], super::super::planner::Context::automatic(1 << 20), None, 1, &[20 * 1024])).unwrap()));
        assert_eq!(lines.len(), 1);
        assert!(lines[0].contains("GRAPH_NODE_PADDING=1670 bytes (2.50%)"), "{}", lines[0]);
        assert!(lines[0].contains("padding included, not a reserve"), "{}", lines[0]);
    }

    #[test]
    fn layout_lines_render_one_line_per_device_with_cap_and_components() {
        use cuteafd_core::memory_layout::{Basis, Category, DeviceKind as Kind, DeviceLayout, Item, MemoryLayout};
        let gpu = DeviceLayout { kind: Kind::Rtx, index: 0, capacity_bytes: 90 << 30, worker_budget_bytes: 0, kv_tokens: 1 << 20,
            items: vec![Item::new(Category::Weights, "attention", "", 40 << 30, Basis::Exact),
                Item::new(Category::Runtime, "context+modules", "", 600 << 20, Basis::Calibrated),
                Item::new(Category::Kv, "records", "", 20 << 30, Basis::Formula)] };
        let spark = DeviceLayout { kind: Kind::Spark, index: 0, capacity_bytes: 121 << 30, worker_budget_bytes: 108 << 30,
            kv_tokens: 0, items: vec![Item::new(Category::Experts, "routed", "", 90 << 30, Basis::Exact),
                cuteafd_core::memory_layout::spark_worker_process_resident_item()] };
        let layout = MemoryLayout { devices: vec![gpu, spark], pool_tokens: 1 << 20, waste: vec![], notes: vec![] };
        let lines = MemoryPolicy { family_reserve: Some(1 << 30), ..Default::default() }
            .scoped(|| layout_lines(&layout, "glm5", &[96 << 30], &super::super::prepare_pool(
                crate::plan::testing::pool_facts(&[96 << 30], super::super::planner::Context::automatic(1 << 20), None, 1, &[20 * 1024])).unwrap()));
        assert_eq!(lines.len(), 2, "{lines:?}");
        // The GPU cap is the plan's cap, not the layout capacity already less the reserve.
        assert!(lines[0].starts_with("rtx0: cap 98304MiB; weights 40960MiB"), "{}", lines[0]);
        assert!(lines[0].contains("reserve 1724MiB [context+modules 600MiB, family reserve 1024MiB, release padding 100MiB]"), "{}", lines[0]);
        // The same shared default minimum applies with Sparks.
        assert!(lines[0].contains("KV target 2097152 min 262144 max unbounded, pool 1048576 tokens / 20480MiB"), "{}", lines[0]);
        // A Spark's cap is its worker ceiling; its residual is a named component.
        assert!(lines[1].starts_with("spark0: cap 110592MiB; weights 92160MiB"), "{}", lines[1]);
        // Sparks carry no family reserve; the residual is their named component.
        assert!(lines[1].contains("reserve 1523MiB [Spark worker process resident 1523MiB]"), "{}", lines[1]);
        let overridden = MemoryPolicy { spark_reserve: Some(3 << 30), ..Default::default() }
            .scoped(|| layout_lines(&layout, "glm5", &[96 << 30], &super::super::prepare_pool(
                crate::plan::testing::pool_facts(&[96 << 30], super::super::planner::Context::automatic(1 << 20), None, 1, &[20 * 1024])).unwrap()));
        assert!(overridden[1].contains("(overridden)") && overridden[1].contains("SPARK_RESERVE 3072MiB"), "{}", overridden[1]);
    }

    #[test]
    fn rht128_sign_tables_categorize_as_named_component_with_zero_other_bytes() {
        use cuteafd_core::memory_layout::{Basis, Category, Item};
        let items = [
            Item::new(Category::Weights, "attention", "", 4 << 30, Basis::Exact),
            Item::new(Category::Tables, cuteafd_core::RHT128_SIGN_TABLES_OWNER, "", 6_144, Basis::Exact),
            Item::new(Category::Kv, "records", "", 1 << 30, Basis::Formula),
        ];
        let device = MemoryPolicy { gpu_reserve: Some(0), ..Default::default() }
            .scoped(|| breakdown("rtx0", DeviceKind::Gpu, 96 << 30, gpu("qwen4"), &items));
        assert_eq!(device.other_bytes, 0, "RHT-128 sign tables must never charge other_bytes");
        assert!(device.reserve.iter().any(|c| c.name == cuteafd_core::RHT128_SIGN_TABLES_OWNER && c.bytes == 6_144),
            "expected named rht128-sign-tables component, got {:?}", device.reserve);
    }
}
