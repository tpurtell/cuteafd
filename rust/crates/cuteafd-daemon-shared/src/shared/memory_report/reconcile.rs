//! Signed observer-excluded use versus admission-owner reconciliation. Samples are
//! diagnostic: never turn a missing sample or a positive delta into refusal.
use super::*;
use crate::shared::placement::preweight::PreweightRankWitness;
use anyhow::{ensure, Result};
use cuteafd_loader_placement::placement::sampled_baseline::{self, SIDECAR_GRAPH_GROWTH};
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CommittedSparkRemoteArena {
    arena_bytes: u64,
    registration_bytes: u64,
    token: u64,
}

static REMOTE_ARENA_TELEMETRY_TOKEN: AtomicU64 = AtomicU64::new(1);
static SIDECAR_TELEMETRY_TOKEN: AtomicU64 = AtomicU64::new(1);

/// Named device owner accounting for an in-process sidecar (e.g. `sidecar/lfm3`).
/// Every byte is accounted under an explicit owner (`other_bytes` is always 0).
///
/// - In Track 1 static-carveout mode (`elastic_vmm == false`), `weights_bytes`,
///   `kv_bytes`, `workspace_bytes`, and `graphs_bytes` add onto the device's
///   primary breakdown, while `graphs_resident_bytes` / `graph_namespace`
///   distinguish admitted graph reserve from live resident graph occupancy.
/// - In Track 5 elastic VMM mode (`elastic_vmm == true`), sidecar weights, KV,
///   workspace, slab rounding slack, and quarantined slabs are physically
///   borrowed from the primary KV slab pool (`checked_sub` conservation in
///   [`fold_sidecar_owners_for_balance`]), while `static_graph_and_const_bytes`
///   holds static non-elastic device bytes and `host_weights_mirror_bytes`
///   records pinned host weight mirrors (`sidecar/<id>/host-weights`).
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct SidecarOwnerAccounting {
    pub sidecar: String,
    pub device: i32,
    pub weights_bytes: u64,
    pub kv_bytes: u64,
    pub workspace_bytes: u64,
    pub graphs_bytes: u64,
    pub graphs_resident_bytes: Option<(u64, u64)>,
    pub graph_namespace: Option<String>,
    pub other_bytes: u64,
    pub pool_tokens: u64,
    pub served_context: usize,
    pub elastic_vmm: bool,
    pub borrowed_weights_bytes: u64,
    pub borrowed_kv_bytes: u64,
    pub borrowed_workspace_bytes: u64,
    pub slab_rounding_slack_bytes: u64,
    pub quarantined_slab_bytes: u64,
    pub static_graph_and_const_bytes: u64,
    pub dummy_zero_slab_bytes: u64,
    pub host_weights_mirror_bytes: u64,
    /// Static-mode (`elastic_vmm == false`) device bytes that this sidecar already allocated
    /// on `device` BEFORE the primary engine took its `"sampled baseline"` CUDA memory sample
    /// (`weights + kv + workspace + prewarmed graphs`). `fold_sidecar_owners_for_balance`
    /// transfers these bytes out of `"sampled baseline"` into explicit named sidecar owners
    /// so `reconcile` never double-counts pre-primary static sidecars. Always `0` for elastic VMM.
    #[serde(default)]
    pub pre_primary_baseline_bytes: u64,
    /// Whether this pre-primary static sidecar already initialized cuBLAS/cuBLASLt on `device`
    /// before the primary engine sampled `"sampled baseline"` (e.g. Qwen3-ASR / Qwen3-TTS).
    /// When `true`, SM120 `CUDA_MODULE_LOADING=EAGER` cuBLAS modules are already in that
    /// sample. Pure-CuTe sidecars (e.g. LFM3 without DFlash2) leave this `false` so the
    /// primary engine budgets and reconciles the EAGER cuBLAS delta once.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub pre_primary_cublas_initialized: bool,
}

impl SidecarOwnerAccounting {
    /// Freeze the credit at the same prewarm level transferred out of the
    /// primary sample. Later captures and transient high-water marks cannot
    /// change the amount that admission had to keep free.
    fn static_graph_growth(&self) -> u64 {
        if self.elastic_vmm || self.pre_primary_baseline_bytes == 0 {
            return 0;
        }
        let resident = self.pre_primary_baseline_bytes
            .saturating_sub(self.weights_bytes)
            .saturating_sub(self.kv_bytes)
            .saturating_sub(self.workspace_bytes);
        self.graphs_bytes.saturating_sub(resident)
    }

    /// Checked sum of active borrowed slab bytes (excluding permanently quarantined slabs).
    pub fn borrowed_active_bytes(&self) -> Option<u64> {
        self.borrowed_weights_bytes
            .checked_add(self.borrowed_kv_bytes)?
            .checked_add(self.borrowed_workspace_bytes)?
            .checked_add(self.slab_rounding_slack_bytes)
    }

    /// Checked sum of all physical KV-pool slab bytes attributed to this sidecar
    /// (borrowed + rounding slack + quarantined).
    pub fn borrowed_plus_quarantined_bytes(&self) -> Option<u64> {
        self.borrowed_active_bytes()?
            .checked_add(self.quarantined_slab_bytes)
    }

    pub fn total_bytes(&self) -> u64 {
        if self.elastic_vmm {
            self.borrowed_plus_quarantined_bytes()
                .and_then(|b| b.checked_add(self.static_graph_and_const_bytes))
                .and_then(|b| b.checked_add(self.other_bytes))
                .unwrap_or(u64::MAX)
        } else {
            self.weights_bytes
                .saturating_add(self.kv_bytes)
                .saturating_add(self.workspace_bytes)
                .saturating_add(self.graphs_bytes)
                .saturating_add(self.other_bytes)
        }
    }

    pub fn owner_rows(&self) -> Vec<Value> {
        let prefix = format!("sidecar/{}", self.sidecar);
        let mut rows = Vec::new();
        if self.elastic_vmm {
            for (suffix, bytes) in [
                ("borrowed-weights", self.borrowed_weights_bytes),
                ("borrowed-kv", self.borrowed_kv_bytes),
                ("borrowed-workspace", self.borrowed_workspace_bytes),
                ("slab-rounding-slack", self.slab_rounding_slack_bytes),
                ("quarantined-slabs", self.quarantined_slab_bytes),
                ("static-graph-and-const", self.static_graph_and_const_bytes),
            ] {
                if bytes > 0 {
                    rows.push(json!({"owner": format!("{prefix}/{suffix}"), "bytes": bytes}));
                }
            }
        } else {
            for (suffix, bytes) in [
                ("weights", self.weights_bytes),
                ("kv", self.kv_bytes),
                ("workspace", self.workspace_bytes),
                ("graphs", self.graphs_bytes),
            ] {
                if bytes > 0 {
                    rows.push(json!({"owner": format!("{prefix}/{suffix}"), "bytes": bytes}));
                }
            }
        }
        rows
    }

    pub fn host_mirror_row(&self) -> Option<Value> {
        (self.host_weights_mirror_bytes > 0).then(|| {
            json!({
                "owner": format!("sidecar/{}/host-weights", self.sidecar),
                "space": "pinned",
                "bytes": self.host_weights_mirror_bytes,
            })
        })
    }
}

#[derive(Clone, Debug)]
struct RegisteredSidecarOwners {
    accounting: SidecarOwnerAccounting,
    token: u64,
}

fn sidecar_owners() -> &'static Mutex<BTreeMap<(i32, String), RegisteredSidecarOwners>> {
    static SIDECARS: OnceLock<Mutex<BTreeMap<(i32, String), RegisteredSidecarOwners>>> = OnceLock::new();
    SIDECARS.get_or_init(Default::default)
}

/// Snapshot after static sidecar warmup, before the primary sizes its KV pool.
pub fn install_static_sidecar_graph_growth(devices: &[i32]) -> Result<()> {
    let map = sidecar_owners().lock().unwrap_or_else(|e| e.into_inner());
    sampled_baseline::install_sidecar_graph_growth(devices, map.values().map(|entry| {
        let owner = &entry.accounting;
        (owner.device, owner.static_graph_growth())
    }))?;
    Ok(())
}

/// RAII handle keeping an in-process sidecar's admitted owners visible in
/// `memory_reconciliation` and `/v1/stats` until the sidecar stops/drops.
#[derive(Debug)]
pub struct SidecarMemoryTelemetryGuard {
    device: i32,
    sidecar: String,
    token: u64,
}

impl Drop for SidecarMemoryTelemetryGuard {
    fn drop(&mut self) {
        let mut map = sidecar_owners().lock().unwrap_or_else(|e| e.into_inner());
        let key = (self.device, self.sidecar.clone());
        if map.get(&key).is_some_and(|entry| entry.token == self.token) {
            map.remove(&key);
        }
    }
}

/// Register named device owners for an in-process sidecar (`other_bytes` MUST be 0).
pub fn record_sidecar_owners(accounting: SidecarOwnerAccounting) -> Result<SidecarMemoryTelemetryGuard> {
    ensure!(
        accounting.other_bytes == 0,
        "sidecar {} carries forbidden nonzero other_bytes ({})",
        accounting.sidecar,
        accounting.other_bytes
    );
    if accounting.elastic_vmm {
        ensure!(
            accounting.weights_bytes == 0
                && accounting.kv_bytes == 0
                && accounting.workspace_bytes == 0,
            "elastic VMM sidecar {} must report borrowed_* buckets rather than static weights/kv/workspace",
            accounting.sidecar
        );
        ensure!(
            accounting.borrowed_plus_quarantined_bytes().is_some(),
            "elastic VMM sidecar {} borrowed + quarantined byte sum overflowed u64",
            accounting.sidecar
        );
        ensure!(
            accounting.static_graph_and_const_bytes >= accounting.graphs_bytes,
            "elastic VMM sidecar {} static_graph_and_const_bytes ({}) < graphs_bytes ({})",
            accounting.sidecar,
            accounting.static_graph_and_const_bytes,
            accounting.graphs_bytes
        );
    }
    let token = SIDECAR_TELEMETRY_TOKEN.fetch_add(1, Ordering::Relaxed);
    let device = accounting.device;
    let sidecar = accounting.sidecar.clone();
    sidecar_owners()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert((device, sidecar.clone()), RegisteredSidecarOwners { accounting, token });
    Ok(SidecarMemoryTelemetryGuard { device, sidecar, token })
}

/// Update live named device owners in place under an existing [`SidecarMemoryTelemetryGuard`]
/// (e.g. across elastic VMM `Cold <-> Waking <-> Resident <-> Faulted` transitions) with zero
/// drop/re-register gap. Enforces the exact same `other_bytes == 0` and checked-sum contracts.
pub fn update_sidecar_owners(
    guard: &SidecarMemoryTelemetryGuard,
    accounting: SidecarOwnerAccounting,
) -> Result<()> {
    ensure!(
        accounting.device == guard.device && accounting.sidecar == guard.sidecar,
        "sidecar accounting update identity ({}, {}) differs from guard ({}, {})",
        accounting.device,
        accounting.sidecar,
        guard.device,
        guard.sidecar
    );
    ensure!(
        accounting.other_bytes == 0,
        "sidecar {} carries forbidden nonzero other_bytes ({})",
        accounting.sidecar,
        accounting.other_bytes
    );
    if accounting.elastic_vmm {
        ensure!(
            accounting.weights_bytes == 0
                && accounting.kv_bytes == 0
                && accounting.workspace_bytes == 0,
            "elastic VMM sidecar {} must report borrowed_* buckets rather than static weights/kv/workspace",
            accounting.sidecar
        );
        ensure!(
            accounting.borrowed_plus_quarantined_bytes().is_some(),
            "elastic VMM sidecar {} borrowed + quarantined byte sum overflowed u64",
            accounting.sidecar
        );
        ensure!(
            accounting.static_graph_and_const_bytes >= accounting.graphs_bytes,
            "elastic VMM sidecar {} static_graph_and_const_bytes ({}) < graphs_bytes ({})",
            accounting.sidecar,
            accounting.static_graph_and_const_bytes,
            accounting.graphs_bytes
        );
    }
    let mut map = sidecar_owners().lock().unwrap_or_else(|e| e.into_inner());
    let key = (guard.device, guard.sidecar.clone());
    if let Some(entry) = map.get_mut(&key) {
        if entry.token == guard.token {
            entry.accounting = accounting;
        }
    }
    Ok(())
}

/// Adjust the published `device.rtx{device_index}.kv_bytes` breakdown in `memory_ledger::fault`
/// inputs by `delta_bytes` when elastic VMM trims primary KV planes down to a slab multiple,
/// preserving exact 0-byte reconciliation against measured `cudaMemGetInfo` VRAM.
pub fn adjust_elastic_primary_kv_bytes(device_index: usize, delta_bytes: i64) {
    if delta_bytes == 0 {
        return;
    }
    let mut inputs = memory_ledger::fault::inputs();
    let Some(obj) = inputs.as_object_mut() else {
        return;
    };
    let key = format!("device.rtx{device_index}");
    let Some(dev) = obj.get_mut(&key).and_then(Value::as_object_mut) else {
        return;
    };
    let Some(current) = dev.get("kv_bytes").and_then(Value::as_u64) else {
        return;
    };
    let adjusted = if delta_bytes >= 0 {
        current.saturating_add(delta_bytes as u64)
    } else {
        current.saturating_sub(delta_bytes.unsigned_abs())
    };
    dev.insert("kv_bytes".into(), json!(adjusted));
    memory_ledger::fault::set_inputs(inputs);
}

/// Named SM120 `CUDA_MODULE_LOADING=EAGER` cuBLAS/cuBLASLt device initialization reserve label.
pub const EAGER_BLAS_INIT_RESERVE_NAME: &str = "BLAS device initialization (CUDA_MODULE_LOADING=EAGER)";

/// Returns `true` when `device.rtx{device_index}` priced SM120 `LAZY` `"BLAS device initialization"`,
/// has not yet recorded [`EAGER_BLAS_INIT_RESERVE_NAME`], and no pre-primary static sidecar on
/// `cuda_device_id` already initialized cuBLAS/cuBLASLt before the primary engine sampled
/// `"sampled baseline"`.
pub fn device_needs_eager_blas_reserve(device_index: usize, cuda_device_id: i32) -> bool {
    let inputs = memory_ledger::fault::inputs();
    inputs_need_eager_blas_reserve(&inputs, device_index, cuda_device_id)
}

fn inputs_need_eager_blas_reserve(inputs: &Value, device_index: usize, cuda_device_id: i32) -> bool {
    let key = format!("device.rtx{device_index}");
    let Some(reserve) = inputs
        .get(&key)
        .and_then(|dev| dev.get("reserve"))
        .and_then(Value::as_array)
    else {
        return false;
    };
    let mut has_lazy_blas_init = false;
    for entry in reserve {
        let Some(name) = entry.get("name").and_then(Value::as_str) else {
            continue;
        };
        if name == EAGER_BLAS_INIT_RESERVE_NAME || name.contains("CUDA_MODULE_LOADING=EAGER") {
            return false;
        }
        if name.starts_with("BLAS device initialization")
            && entry.get("bytes").and_then(Value::as_u64).unwrap_or(0) > 0
        {
            has_lazy_blas_init = true;
        }
    }
    if !has_lazy_blas_init {
        return false;
    }
    let map = sidecar_owners().lock().unwrap_or_else(|e| e.into_inner());
    let cublas_already_in_baseline = map.values().any(|entry| {
        let a = &entry.accounting;
        a.device == cuda_device_id
            && !a.elastic_vmm
            && a.pre_primary_baseline_bytes > 0
            && a.pre_primary_cublas_initialized
    }) || crate::shared::elastic_vmm::device_has_pre_primary_cublas(cuda_device_id);
    !cublas_already_in_baseline
}

/// Record a named SM120 `CUDA_MODULE_LOADING=EAGER` BLAS device initialization reserve
/// delta on `device.rtx{device_index}.reserve` when the process runs with EAGER module
/// loading (leaving `LAZY` launches and `other_bytes == 0` untouched).
pub fn add_elastic_named_reserve(device_index: usize, name: &str, bytes: u64) {
    if bytes == 0 {
        return;
    }
    let mut inputs = memory_ledger::fault::inputs();
    let Some(obj) = inputs.as_object_mut() else {
        return;
    };
    let key = format!("device.rtx{device_index}");
    let Some(dev) = obj.get_mut(&key).and_then(Value::as_object_mut) else {
        return;
    };
    let Some(reserve) = dev.get_mut("reserve").and_then(Value::as_array_mut) else {
        return;
    };
    reserve.push(json!({"name": name, "bytes": bytes}));
    memory_ledger::fault::set_inputs(inputs);
}

/// Snapshot of registered pinned host weight mirrors (`sidecar/<id>/host-weights`) for
/// `/v1/stats` host accounting.
pub fn sidecar_host_mirrors_snapshot() -> Value {
    let map = sidecar_owners().lock().unwrap_or_else(|e| e.into_inner());
    let mut rows = Vec::new();
    let mut total_bytes = 0u64;
    for entry in map.values() {
        if let Some(row) = entry.accounting.host_mirror_row() {
            total_bytes = total_bytes.saturating_add(entry.accounting.host_weights_mirror_bytes);
            rows.push(row);
        }
    }
    json!({
        "space": "pinned",
        "total_bytes": total_bytes,
        "owners": rows,
    })
}

/// Snapshot of registered in-process sidecar owners for `/v1/stats`.
pub fn sidecar_owners_snapshot(sidecar: &str) -> Value {
    let map = sidecar_owners().lock().unwrap_or_else(|e| e.into_inner());
    let entries: Vec<Value> = map
        .values()
        .filter(|entry| entry.accounting.sidecar == sidecar)
        .map(|entry| {
            let a = &entry.accounting;
            json!({
                "device": a.device,
                "elastic_vmm": a.elastic_vmm,
                "weights_bytes": a.weights_bytes,
                "kv_bytes": a.kv_bytes,
                "workspace_bytes": a.workspace_bytes,
                "graphs_bytes": a.graphs_bytes,
                "borrowed_weights_bytes": a.borrowed_weights_bytes,
                "borrowed_kv_bytes": a.borrowed_kv_bytes,
                "borrowed_workspace_bytes": a.borrowed_workspace_bytes,
                "slab_rounding_slack_bytes": a.slab_rounding_slack_bytes,
                "quarantined_slab_bytes": a.quarantined_slab_bytes,
                "static_graph_and_const_bytes": a.static_graph_and_const_bytes,
                "dummy_zero_slab_bytes": a.dummy_zero_slab_bytes,
                "host_weights_mirror_bytes": a.host_weights_mirror_bytes,
                "other_bytes": a.other_bytes,
                "total_bytes": a.total_bytes(),
                "pool_tokens": a.pool_tokens,
                "served_context": a.served_context,
                "owners": a.owner_rows(),
                "host_owner": a.host_mirror_row(),
            })
        })
        .collect();
    if entries.len() == 1 {
        entries.into_iter().next().unwrap()
    } else {
        Value::Array(entries)
    }
}

/// Resolve actual resident graph arena bytes `(level, high_water)` for a
/// registered sidecar. When a live `graph_namespace` is configured, ONLY a live
/// `DeviceCache` snapshot is accepted (never falling back to stale prewarm bytes
/// if the sidecar cache has exited/dropped); `graphs_resident_bytes` is used
/// only when `graph_namespace` is `None`.
fn sidecar_resident_graph_arena(a: &SidecarOwnerAccounting) -> Option<(u64, u64)> {
    if a.graphs_bytes == 0 {
        return Some((0, 0));
    }
    if let Some(ns) = a.graph_namespace.as_deref() {
        let live = crate::shared::decode_graph::device::snapshots_for_namespace(ns);
        return live
            .into_iter()
            .find(|s| s.device == a.device)
            .map(|sample| (sample.level.unwrap_or(sample.charged), sample.charged));
    }
    a.graphs_resident_bytes
}

/// Fold registered in-process sidecar owners on `device` into the device's
/// `DeviceBreakdown` and graph-arena measurement BEFORE `observed_row` computes
/// `charged_bytes`, `delta_vs_admitted`, and `delta_vs_measured`, distinguishing
/// admitted graph reserve (`graphs_bytes`) from resident graph bytes.
///
/// For Track 5 elastic VMM sidecars (`elastic_vmm == true`), enforces **checked
/// per-device conservation (`checked_sub` / `checked_add`, never `saturating_sub`)**:
/// - `sum_borrowed_all = sum_sidecars(borrowed_weights + borrowed_kv + borrowed_workspace + slab_rounding_slack + quarantined_slab_bytes)`
/// - `primary_active_kv = primary_physical_kv_slabs.checked_sub(sum_borrowed_all)`
/// - Total device charge equals `primary_physical_kv_slabs + dummy_zero_slab + sum_sidecars(static_graph_and_const_bytes)`
///   across `Cold`, `Waking`, `Resident`, and `Quarantined` states with `other_bytes == 0`.
/// Any conservation underflow, overflow, or mismatch is recorded loudly in the
/// returned `elastic_vmm_conservation` report so [`qualify_snapshot`] fails closed.
fn fold_sidecar_owners_for_balance(
    device: i32,
    primary_owners: &cuteafd_core::memory_policy::DeviceBreakdown,
    primary_graph_arena: Option<(u64, u64)>,
) -> (
    cuteafd_core::memory_policy::DeviceBreakdown,
    Option<(u64, u64)>,
    Vec<Value>,
    Option<Value>,
) {
    let registered: Vec<SidecarOwnerAccounting> = {
        let map = sidecar_owners().lock().unwrap_or_else(|e| e.into_inner());
        map.values()
            .filter(|entry| entry.accounting.device == device)
            .map(|entry| entry.accounting.clone())
            .collect()
    };
    if registered.is_empty() {
        return (primary_owners.clone(), primary_graph_arena, Vec::new(), None);
    }

    let mut effective = primary_owners.clone();
    let primary_graph_reserve: u64 = primary_owners
        .reserve
        .iter()
        .filter(|owner| owner.name == "graph reserve")
        .map(|owner| owner.bytes)
        .sum();
    let mut combined_graph_arena = if primary_graph_reserve == 0 {
        Some(primary_graph_arena.unwrap_or((0, 0)))
    } else {
        primary_graph_arena
    };
    let mut sidecar_rows = Vec::with_capacity(registered.len());

    let any_elastic = registered.iter().any(|a| a.elastic_vmm);
    let mut elastic_violation: Option<String> = None;
    let mut sum_borrowed_weights = 0u64;
    let mut sum_borrowed_kv = 0u64;
    let mut sum_borrowed_workspace = 0u64;
    let mut sum_slab_rounding_slack = 0u64;
    let mut sum_quarantined_slabs = 0u64;
    let mut sum_static_graph_and_const = 0u64;
    let mut sum_host_weights_mirror = 0u64;
    let mut device_dummy_zero_slab: Option<u64> = None;

    for a in &registered {
        let sidecar_graph = sidecar_resident_graph_arena(a);
        if a.elastic_vmm {
            if a.other_bytes != 0 {
                elastic_violation.get_or_insert_with(|| {
                    format!(
                        "elastic sidecar {} has forbidden nonzero other_bytes ({})",
                        a.sidecar, a.other_bytes
                    )
                });
            }
            if a.weights_bytes != 0 || a.kv_bytes != 0 || a.workspace_bytes != 0 {
                elastic_violation.get_or_insert_with(|| {
                    format!(
                        "elastic sidecar {} carries non-zero static Track-1 buckets alongside elastic_vmm=true",
                        a.sidecar
                    )
                });
            }
            if a.dummy_zero_slab_bytes > 0 {
                match device_dummy_zero_slab {
                    None => device_dummy_zero_slab = Some(a.dummy_zero_slab_bytes),
                    Some(prev) if prev == a.dummy_zero_slab_bytes => {}
                    Some(prev) => {
                        elastic_violation.get_or_insert_with(|| {
                            format!(
                                "conflicting dummy_zero_slab_bytes on device {device}: {prev} vs {}",
                                a.dummy_zero_slab_bytes
                            )
                        });
                    }
                }
            }
            let add_checked = |acc: &mut u64, val: u64, label: &str, err: &mut Option<String>| {
                match acc.checked_add(val) {
                    Some(next) => *acc = next,
                    None => {
                        err.get_or_insert_with(|| {
                            format!("elastic VMM conservation overflow summing {label} on device {device}")
                        });
                    }
                }
            };
            add_checked(&mut sum_borrowed_weights, a.borrowed_weights_bytes, "borrowed_weights_bytes", &mut elastic_violation);
            add_checked(&mut sum_borrowed_kv, a.borrowed_kv_bytes, "borrowed_kv_bytes", &mut elastic_violation);
            add_checked(&mut sum_borrowed_workspace, a.borrowed_workspace_bytes, "borrowed_workspace_bytes", &mut elastic_violation);
            add_checked(&mut sum_slab_rounding_slack, a.slab_rounding_slack_bytes, "slab_rounding_slack_bytes", &mut elastic_violation);
            add_checked(&mut sum_quarantined_slabs, a.quarantined_slab_bytes, "quarantined_slab_bytes", &mut elastic_violation);
            add_checked(&mut sum_static_graph_and_const, a.static_graph_and_const_bytes, "static_graph_and_const_bytes", &mut elastic_violation);
            add_checked(&mut sum_host_weights_mirror, a.host_weights_mirror_bytes, "host_weights_mirror_bytes", &mut elastic_violation);

            match a.static_graph_and_const_bytes.checked_sub(a.graphs_bytes) {
                Some(static_const_only) => {
                    match effective.workspace_bytes.checked_add(static_const_only) {
                        Some(next) => effective.workspace_bytes = next,
                        None => {
                            elastic_violation.get_or_insert_with(|| {
                                format!("elastic VMM workspace_bytes overflow on device {device}")
                            });
                        }
                    }
                }
                None => {
                    elastic_violation.get_or_insert_with(|| {
                        format!(
                            "elastic sidecar {} static_graph_and_const_bytes ({}) < graphs_bytes ({})",
                            a.sidecar, a.static_graph_and_const_bytes, a.graphs_bytes
                        )
                    });
                }
            }
            if a.graphs_bytes > 0 {
                effective.reserve.push(cuteafd_core::memory_policy::ReserveComponent {
                    name: "graph reserve".into(),
                    bytes: a.graphs_bytes,
                });
                combined_graph_arena = combined_graph_arena
                    .zip(sidecar_graph)
                    .map(|((pl, ph), (sl, sh))| (pl.saturating_add(sl), ph.saturating_add(sh)));
            }
            effective.other_bytes = effective.other_bytes.saturating_add(a.other_bytes);
        } else {
            effective.weights_bytes = effective.weights_bytes.saturating_add(a.weights_bytes);
            match effective.kv_bytes.checked_add(a.kv_bytes) {
                Some(next) => effective.kv_bytes = next,
                None => {
                    effective.kv_bytes = u64::MAX;
                    elastic_violation.get_or_insert_with(|| {
                        format!(
                            "static sidecar {} kv_bytes overflow on device {device}",
                            a.sidecar
                        )
                    });
                }
            }
            effective.workspace_bytes = effective.workspace_bytes.saturating_add(a.workspace_bytes);
            effective.other_bytes = effective.other_bytes.saturating_add(a.other_bytes);
            if a.pre_primary_baseline_bytes > 0 {
                // The full graph reserve below replaces both the prewarmed
                // part of the sample and the separately admitted remainder.
                for (name, mut remaining) in [
                    ("sampled baseline", a.pre_primary_baseline_bytes),
                    (SIDECAR_GRAPH_GROWTH, a.static_graph_growth()),
                ] {
                    for owner in effective.reserve.iter_mut().filter(|owner| owner.name == name) {
                        let taken = owner.bytes.min(remaining);
                        owner.bytes -= taken;
                        remaining -= taken;
                    }
                }
                effective.reserve.retain(|owner| owner.name != SIDECAR_GRAPH_GROWTH || owner.bytes > 0);
            }
            if a.graphs_bytes > 0 {
                effective.reserve.push(cuteafd_core::memory_policy::ReserveComponent {
                    name: "graph reserve".into(),
                    bytes: a.graphs_bytes,
                });
                combined_graph_arena = combined_graph_arena
                    .zip(sidecar_graph)
                    .map(|((pl, ph), (sl, sh))| (pl.saturating_add(sl), ph.saturating_add(sh)));
            }
        }
        sidecar_rows.push(json!({
            "sidecar": a.sidecar,
            "elastic_vmm": a.elastic_vmm,
            "weights_bytes": a.weights_bytes,
            "kv_bytes": a.kv_bytes,
            "workspace_bytes": a.workspace_bytes,
            "graphs_bytes": a.graphs_bytes,
            "graphs_resident_bytes": sidecar_graph.map(|(level, _)| level),
            "graphs_high_water_bytes": sidecar_graph.map(|(_, hw)| hw),
            "borrowed_weights_bytes": a.borrowed_weights_bytes,
            "borrowed_kv_bytes": a.borrowed_kv_bytes,
            "borrowed_workspace_bytes": a.borrowed_workspace_bytes,
            "slab_rounding_slack_bytes": a.slab_rounding_slack_bytes,
            "quarantined_slab_bytes": a.quarantined_slab_bytes,
            "static_graph_and_const_bytes": a.static_graph_and_const_bytes,
            "dummy_zero_slab_bytes": a.dummy_zero_slab_bytes,
            "host_weights_mirror_bytes": a.host_weights_mirror_bytes,
            "other_bytes": a.other_bytes,
            "total_bytes": a.total_bytes(),
            "owners": a.owner_rows(),
            "host_owner": a.host_mirror_row(),
        }));
    }

    let elastic_conservation = if any_elastic {
        let primary_physical_kv_slabs = primary_owners.kv_bytes;
        let dummy_zero = device_dummy_zero_slab.unwrap_or(0);
        let sum_borrowed_active = sum_borrowed_weights
            .checked_add(sum_borrowed_kv)
            .and_then(|v| v.checked_add(sum_borrowed_workspace))
            .and_then(|v| v.checked_add(sum_slab_rounding_slack));
        let sum_borrowed_all = sum_borrowed_active.and_then(|v| v.checked_add(sum_quarantined_slabs));
        let primary_active_kv = match sum_borrowed_all {
            Some(total_borrowed) => match primary_physical_kv_slabs.checked_sub(total_borrowed) {
                Some(active) => Some(active),
                None => {
                    elastic_violation.get_or_insert_with(|| {
                        format!(
                            "elastic VMM conservation underflow on device {device}: borrowed+quarantined ({total_borrowed}) > primary_physical_kv_slabs ({primary_physical_kv_slabs})"
                        )
                    });
                    None
                }
            },
            None => {
                elastic_violation.get_or_insert_with(|| {
                    format!("elastic VMM conservation overflow summing borrowed+quarantined on device {device}")
                });
                None
            }
        };

        if elastic_violation.is_none() {
            let active_kv = primary_active_kv.expect("checked_sub succeeded");
            let total_borrowed = sum_borrowed_all.expect("checked_add succeeded");
            // Exact conservation check: active + borrowed + quarantined == primary_physical_kv_slabs.
            if active_kv.checked_add(total_borrowed) != Some(primary_physical_kv_slabs) {
                elastic_violation = Some(format!(
                    "elastic VMM conservation identity mismatch on device {device}"
                ));
            } else {
                // Re-attribute borrowed physical KV slabs into their exact named device categories
                // using checked arithmetic (total device charge is strictly conserved!).
                // `effective.kv_bytes` still holds primary + static-sidecar KV here; preserve any
                // static sidecar KV contribution (e.g. Track 1 LFM3 sharing the device).
                let static_sidecar_kv = effective.kv_bytes - primary_owners.kv_bytes;
                match (
                    effective.weights_bytes.checked_add(sum_borrowed_weights),
                    effective.workspace_bytes.checked_add(sum_borrowed_workspace),
                    active_kv
                        .checked_add(sum_borrowed_kv)
                        .and_then(|v| v.checked_add(sum_slab_rounding_slack))
                        .and_then(|v| v.checked_add(sum_quarantined_slabs))
                        .and_then(|v| v.checked_add(dummy_zero))
                        .and_then(|v| v.checked_add(static_sidecar_kv)),
                ) {
                    (Some(w), Some(ws), Some(kv)) => {
                        effective.weights_bytes = w;
                        effective.workspace_bytes = ws;
                        effective.kv_bytes = kv;
                    }
                    _ => {
                        elastic_violation = Some(format!(
                            "elastic VMM effective breakdown overflow on device {device}"
                        ));
                    }
                }
            }
        }

        if let Some(ref violation) = elastic_violation {
            tracing::error!(
                target: "cuteafd::memory_reconciliation",
                device,
                violation = %violation,
                "elastic VMM per-device conservation invariant failed"
            );
        }

        Some(json!({
            "primary_physical_kv_slabs_bytes": primary_physical_kv_slabs,
            "primary_active_kv_bytes": primary_active_kv,
            "borrowed_weights_bytes": sum_borrowed_weights,
            "borrowed_kv_bytes": sum_borrowed_kv,
            "borrowed_workspace_bytes": sum_borrowed_workspace,
            "slab_rounding_slack_bytes": sum_slab_rounding_slack,
            "quarantined_slab_bytes": sum_quarantined_slabs,
            "total_borrowed_and_quarantined_bytes": sum_borrowed_all,
            "dummy_zero_slab_bytes": dummy_zero,
            "static_graph_and_const_bytes": sum_static_graph_and_const,
            "host_weights_mirror_bytes": sum_host_weights_mirror,
            "conserved": elastic_violation.is_none(),
            "violation": elastic_violation,
        }))
    } else {
        None
    };

    let total_graph_reserve: u64 = effective
        .reserve
        .iter()
        .filter(|owner| owner.name == "graph reserve")
        .map(|owner| owner.bytes)
        .sum();
    let final_graph_arena = if total_graph_reserve == 0 {
        primary_graph_arena
    } else {
        combined_graph_arena
    };
    (effective, final_graph_arena, sidecar_rows, elastic_conservation)
}

fn sidecar_owners_for_device(device: i32) -> Vec<Value> {
    let map = sidecar_owners().lock().unwrap_or_else(|e| e.into_inner());
    map.values()
        .filter(|entry| entry.accounting.device == device)
        .map(|entry| {
            let a = &entry.accounting;
            let sidecar_graph = sidecar_resident_graph_arena(a);
            json!({
                "sidecar": a.sidecar,
                "weights_bytes": a.weights_bytes,
                "kv_bytes": a.kv_bytes,
                "workspace_bytes": a.workspace_bytes,
                "graphs_bytes": a.graphs_bytes,
                "graphs_resident_bytes": sidecar_graph.map(|(level, _)| level),
                "graphs_high_water_bytes": sidecar_graph.map(|(_, hw)| hw),
                "other_bytes": a.other_bytes,
                "total_bytes": a.total_bytes(),
                "owners": a.owner_rows(),
            })
        })
        .collect()
}

fn records() -> &'static Mutex<Value> {
    static RECORDS: OnceLock<Mutex<Value>> = OnceLock::new();
    RECORDS.get_or_init(|| Mutex::new(json!({
        "schema_version": 1,
        "ready": null,
        "first_request": null,
        "qualification": null
    })))
}
fn workers() -> &'static Mutex<BTreeMap<u32, Value>> {
    static WORKERS: OnceLock<Mutex<BTreeMap<u32, Value>>> = OnceLock::new();
    WORKERS.get_or_init(Default::default)
}

/// Committed post-`RACT` Spark RemoteArena allocations indexed by `(rank, owner)`.
///
/// Kept separate from `workers()` (which captures pre-`RACT` `ModelAdmissionResponse` snapshots
/// before `HostTier::build` or Remote Engram runs `b"RACT"`) so post-`RACT` commits and
/// releases merge cleanly into `provenance.owner_ledger.runtime.detail.allocations` with zero
/// double-counting and without disturbing the pre-`RACT` `delta_vs_measured` interval.
fn remote_arenas(
) -> &'static Mutex<BTreeMap<(u32, cuteafd_core::remote_arena::RemoteArenaOwner), CommittedSparkRemoteArena>> {
    static REMOTE_ARENAS: OnceLock<
        Mutex<BTreeMap<(u32, cuteafd_core::remote_arena::RemoteArenaOwner), CommittedSparkRemoteArena>>,
    > = OnceLock::new();
    REMOTE_ARENAS.get_or_init(Default::default)
}

/// RAII handle keeping committed post-`RACT` Spark RemoteArena allocations visible in
/// `memory_reconciliation` until the owning coordinator session/engine releases or drops.
pub struct RemoteArenaTelemetryGuard {
    owner: cuteafd_core::remote_arena::RemoteArenaOwner,
    ranks: Vec<u32>,
    token: u64,
}

impl Drop for RemoteArenaTelemetryGuard {
    fn drop(&mut self) {
        let mut removed = false;
        {
            let mut map = remote_arenas().lock().unwrap_or_else(|e| e.into_inner());
            for &rank in &self.ranks {
                if map
                    .get(&(rank, self.owner))
                    .is_some_and(|entry| entry.token == self.token)
                {
                    map.remove(&(rank, self.owner));
                    removed = true;
                }
            }
        }
        if removed {
            sync_records_remote_arenas();
        }
    }
}

/// Records committed post-`RACT` per-Spark arena and registration metadata bytes for `owner`
/// and `remote-arena/registration` into
/// `memory_reconciliation` and returns an RAII guard that removes them cleanly on drop/release.
pub fn record_spark_remote_arena(
    owner: cuteafd_core::remote_arena::RemoteArenaOwner,
    ranks: &[(u32, u64, u64)],
) -> RemoteArenaTelemetryGuard {
    let token = REMOTE_ARENA_TELEMETRY_TOKEN.fetch_add(1, Ordering::Relaxed);
    let mut tracked_ranks = Vec::with_capacity(ranks.len());
    {
        let mut map = remote_arenas().lock().unwrap_or_else(|e| e.into_inner());
        for &(rank, arena_bytes, registration_bytes) in ranks {
            if arena_bytes == 0 && registration_bytes == 0 {
                continue;
            }
            map.insert(
                (rank, owner),
                CommittedSparkRemoteArena {
                    arena_bytes,
                    registration_bytes,
                    token,
                },
            );
            tracked_ranks.push(rank);
        }
    }
    sync_records_remote_arenas();
    RemoteArenaTelemetryGuard {
        owner,
        ranks: tracked_ranks,
        token,
    }
}

fn aggregate_remote_arenas_by_rank(
    map: &BTreeMap<(u32, cuteafd_core::remote_arena::RemoteArenaOwner), CommittedSparkRemoteArena>,
) -> BTreeMap<u32, (cuteafd_core::remote_arena::RemoteArenaAccounting, u64)> {
    use cuteafd_core::remote_arena::RemoteArenaAccounting;
    let mut out: BTreeMap<u32, (RemoteArenaAccounting, u64)> = BTreeMap::new();
    for (&(rank, owner), &entry) in map {
        let (acct, reg_allocs) = out.entry(rank).or_default();
        let piece = RemoteArenaAccounting::for_arena(owner, entry.arena_bytes, entry.registration_bytes);
        acct.add_assign(piece);
        if entry.registration_bytes > 0 {
            *reg_allocs = reg_allocs.saturating_add(1);
        }
    }
    out
}

fn snapshot_remote_arenas_by_rank(
) -> BTreeMap<u32, (cuteafd_core::remote_arena::RemoteArenaAccounting, u64)> {
    let map = remote_arenas().lock().unwrap_or_else(|e| e.into_inner());
    aggregate_remote_arenas_by_rank(&map)
}

/// Tests run in parallel threads of one process. Every test that publishes the process-wide memory
/// report state (admission inputs, `records()`, `remote_arenas()`, the API inventory) and reads it
/// back holds this one lock from its first publish to its last read.
#[cfg(any(test, feature = "test-support"))]
pub fn test_remote_arena_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(())).lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(any(test, feature = "test-support"))]
pub fn snapshot_remote_arenas_for_test(
) -> BTreeMap<u32, (cuteafd_core::remote_arena::RemoteArenaAccounting, u64)> {
    snapshot_remote_arenas_by_rank()
}

#[cfg(any(test, feature = "test-support"))]
pub fn capture_with_current_remote_arenas_for_test(
    stage: &str,
    inputs: &Value,
    worker_samples: &BTreeMap<u32, Value>,
    sample_device: &impl Fn(i32) -> anyhow::Result<Option<(usize, usize, usize)>>,
    graph_charge: &impl Fn(i32, Option<(usize, usize, usize)>) -> Option<(u64, u64)>,
) -> Option<Value> {
    let remote_arena_samples = snapshot_remote_arenas_by_rank();
    capture_with_remote_arenas(
        stage,
        inputs,
        worker_samples,
        &remote_arena_samples,
        sample_device,
        graph_charge,
    )
}

fn is_remote_arena_owner_scope(scope: &str) -> bool {
    use cuteafd_core::remote_arena::{
        OWNER_REMOTE_ARENA_ENGRAM, OWNER_REMOTE_ARENA_KV, OWNER_REMOTE_ARENA_REGISTRATION,
        OWNER_REMOTE_ARENA_REPLY_REF, OWNER_REMOTE_ARENA_EXPERT_WRITEBACK,
    };
    matches!(
        scope,
        OWNER_REMOTE_ARENA_KV
            | OWNER_REMOTE_ARENA_ENGRAM
            | OWNER_REMOTE_ARENA_REPLY_REF
            | OWNER_REMOTE_ARENA_EXPERT_WRITEBACK
            | OWNER_REMOTE_ARENA_REGISTRATION
    )
}

/// Merges committed post-`RACT` per-Spark `RemoteArenaAccounting` into
/// `owner_ledger.runtime.detail.allocations` with zero double-counting and clean removal on
/// teardown.
fn merge_remote_arena_allocations_in_value(
    owner_ledger: &mut Value,
    rank: u32,
    remote_arena: Option<(cuteafd_core::remote_arena::RemoteArenaAccounting, u64)>,
) {
    use cuteafd_core::expert_geometry::SparkAllocationTerm;
    use cuteafd_core::remote_arena::{
        OWNER_REMOTE_ARENA_ENGRAM, OWNER_REMOTE_ARENA_KV, OWNER_REMOTE_ARENA_REGISTRATION,
        OWNER_REMOTE_ARENA_REPLY_REF, OWNER_REMOTE_ARENA_EXPERT_WRITEBACK,
    };

    let active = remote_arena.filter(|(acct, _)| acct.total_bytes() > 0);
    if active.is_none() {
        // On release/teardown, strip any previously merged `remote-arena/*` terms without
        // fabricating synthetic fields on minimal non-RemoteArena worker ledgers.
        if let Some(allocs) = owner_ledger
            .get_mut("runtime")
            .and_then(|v| v.get_mut("detail"))
            .and_then(|v| v.get_mut("allocations"))
            .and_then(Value::as_array_mut)
        {
            allocs.retain(|item| {
                !item
                    .get("scope")
                    .and_then(Value::as_str)
                    .is_some_and(is_remote_arena_owner_scope)
            });
        }
        return;
    }

    let (acct, reg_allocs) = active.expect("checked Some above");
    debug_assert_eq!(acct.other_bytes(), 0);
    if !owner_ledger.is_object() {
        *owner_ledger = json!({
            "rank": rank,
            "runtime": { "detail": { "allocations": [] } }
        });
    }
    let ledger = owner_ledger.as_object_mut().expect("initialized object");
    let runtime = ledger
        .entry("runtime")
        .or_insert_with(|| json!({}));
    if !runtime.is_object() {
        *runtime = json!({});
    }
    let detail = runtime
        .as_object_mut()
        .expect("runtime object")
        .entry("detail")
        .or_insert_with(|| json!({}));
    if !detail.is_object() {
        *detail = json!({});
    }
    let allocs_val = detail
        .as_object_mut()
        .expect("detail object")
        .entry("allocations")
        .or_insert_with(|| json!([]));
    if !allocs_val.is_array() {
        *allocs_val = json!([]);
    }
    let allocs = allocs_val.as_array_mut().expect("allocations array");
    allocs.retain(|item| {
        !item
            .get("scope")
            .and_then(Value::as_str)
            .is_some_and(is_remote_arena_owner_scope)
    });

    if acct.kv_bytes > 0 {
        allocs.push(json!(SparkAllocationTerm {
            space: "pinned".into(),
            scope: OWNER_REMOTE_ARENA_KV.into(),
            tensor: None,
            format: None,
            bytes: acct.kv_bytes,
            allocations: 1,
            method: "committed post-RACT Spark RemoteArena arena bytes".into(),
        }));
    }
    if acct.engram_bytes > 0 {
        allocs.push(json!(SparkAllocationTerm {
            space: "pinned".into(),
            scope: OWNER_REMOTE_ARENA_ENGRAM.into(),
            tensor: None,
            format: None,
            bytes: acct.engram_bytes,
            allocations: 1,
            method: "committed post-RACT Spark RemoteArena arena bytes".into(),
        }));
    }
    if acct.reply_ref_bytes > 0 {
        allocs.push(json!(SparkAllocationTerm {
            space: "pinned".into(),
            scope: OWNER_REMOTE_ARENA_REPLY_REF.into(),
            tensor: None,
            format: None,
            bytes: acct.reply_ref_bytes,
            allocations: 1,
            method: "committed post-RACT Spark RemoteArena arena bytes".into(),
        }));
    }
    if acct.expert_writeback_bytes > 0 {
        allocs.push(json!(SparkAllocationTerm {
            space: "pinned".into(),
            scope: OWNER_REMOTE_ARENA_EXPERT_WRITEBACK.into(),
            tensor: None,
            format: None,
            bytes: acct.expert_writeback_bytes,
            allocations: 1,
            method: "committed post-RACT Spark RemoteArena arena bytes".into(),
        }));
    }
    if acct.registration_bytes > 0 {
        allocs.push(json!(SparkAllocationTerm {
            space: "pinned".into(),
            scope: OWNER_REMOTE_ARENA_REGISTRATION.into(),
            tensor: None,
            format: None,
            bytes: acct.registration_bytes,
            allocations: reg_allocs.max(1),
            method: "committed post-RACT Spark RemoteArena RDMA registration metadata (RemoteArenaAccounting)".into(),
        }));
    }
}

fn sync_snapshot_remote_arenas(
    snapshot: &mut Value,
    by_rank: &BTreeMap<u32, (cuteafd_core::remote_arena::RemoteArenaAccounting, u64)>,
) {
    for stage in ["ready", "first_request"] {
        let Some(rows) = snapshot
            .get_mut(stage)
            .and_then(|s| s.get_mut("devices"))
            .and_then(Value::as_array_mut)
        else {
            continue;
        };
        for row in rows {
            let rank = row
                .get("rank")
                .and_then(Value::as_u64)
                .and_then(|r| u32::try_from(r).ok())
                .or_else(|| {
                    row.get("device")
                        .and_then(Value::as_str)
                        .and_then(|d| d.strip_prefix("spark"))
                        .and_then(|n| n.trim_start_matches('.').parse::<u32>().ok())
                });
            let Some(rank) = rank else { continue };
            let Some(prov) = row.get_mut("provenance").and_then(Value::as_object_mut) else {
                continue;
            };
            let ledger = prov.entry("owner_ledger").or_insert(Value::Null);
            merge_remote_arena_allocations_in_value(ledger, rank, by_rank.get(&rank).copied());
        }
    }
}

fn sync_records_remote_arenas() {
    // Lock order: `records()` then `remote_arenas()`. Snapshotting `remote_arenas()`
    // while holding `records()` prevents a paused earlier update from overwriting a
    // newer snapshot in `records()`.
    let mut guard = records().lock().unwrap_or_else(|e| e.into_inner());
    let by_rank = snapshot_remote_arenas_by_rank();
    sync_snapshot_remote_arenas(&mut guard, &by_rank);
}

fn spark_owners(report: &cuteafd_core::ModelAdmissionResponse)
    -> cuteafd_core::memory_policy::DeviceBreakdown {
    // These values passed SparkAssignment::validate. Device/pinned detail rows
    // describe these same owners: only extra host backings are additive on UMA.
    // A carveout-backed arena whose logical extent was not whole 2 MiB slices
    // carries its <= 2 MiB rounding pad on weights, never on workspace or other.
    let carveout_pad = report.runtime.detail.memory_reconciliation.as_ref()
        .and_then(|value| value.get("carveout_pad_bytes"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    // The receipt is taken while the startup reply-ref arena is still pinned; the arena is
    // released once read, so it is no steady owner (its own row reports it while it lives).
    let startup_arena = report.runtime.detail.allocations.iter()
        .filter(|owner| owner.space == "pinned"
            && owner.scope == cuteafd_core::remote_arena::OWNER_REMOTE_ARENA_REPLY_REF)
        .map(|owner| owner.bytes).sum::<u64>();
    let workspace = report.runtime.workspace_bytes
        .saturating_add(report.runtime.pinned_workspace_bytes.saturating_sub(startup_arena))
        .saturating_add(report.mapped_ring_bytes)
        .saturating_add(report.host_exchange_bytes)
        .saturating_add(report.row_indices_bytes)
        .saturating_add(report.runtime.detail.allocations.iter()
            .filter(|owner| owner.space == "host").map(|owner| owner.bytes).sum::<u64>());
    let weights_bytes = report.resident_bytes.saturating_add(carveout_pad);
    // SM121 expert arenas incur 48 B / 4096 B of kernel/driver page tables
    // (`DriverPageTableModel::Sm121Arena`, #1454) out of `MemAvailable`,
    // matching the planner's `DriverPageTables` charge and `charge_spark_runtime`.
    let page_tables = if weights_bytes > 0 {
        cuteafd_core::memory_layout::spark_arena_driver_overhead_bytes(weights_bytes)
    } else {
        0
    };
    let reserve = if page_tables > 0 {
        vec![cuteafd_core::memory_policy::ReserveComponent {
            name: cuteafd_core::memory_layout::DRIVER_PAGE_TABLES_GROUP.into(),
            bytes: page_tables,
        }]
    } else {
        vec![]
    };
    cuteafd_core::memory_policy::DeviceBreakdown { device: format!("spark{}", report.rank),
        cap_bytes: report.runtime.sample.total_bytes,
        weights_bytes,
        workspace_bytes: workspace, reserve, reserve_overridden: false,
        kv_bytes: 0, other_bytes: 0 }
}

pub fn spark_ready(report: &cuteafd_core::ModelAdmissionResponse) {
    workers().lock().unwrap_or_else(|e| e.into_inner()).insert(report.rank,
        json!({"admission_sample": report.runtime.sample, "owners": spark_owners(report),
            "owner_ledger": report,
            "physical_sample": report.runtime.detail.memory_reconciliation}));
}

pub fn snapshot() -> Value {
    records().lock().unwrap_or_else(|e| e.into_inner()).clone()
}

fn row(device: &str, measured: Option<i128>, owners: &cuteafd_core::memory_policy::DeviceBreakdown,
    graph_arena: Option<u64>, provenance: Value, reason: Option<&str>) -> Value {
    row_with_arena(device, measured, owners, graph_arena.map(|arena| (arena, arena)),
        None, provenance, reason)
}

/// `graph_arena` is `(current level, high water)`. Reconciliation uses the
/// current level: `charged`'s high-water keeps covering transient capture peaks
/// for admission, but charging one forever would misreport a peak that already
/// reversed. The level is refreshed from the stage's settled sample and bounded
/// by the high-water, so it can only release peak credit. Both are published.
fn row_with_arena(device: &str, measured: Option<i128>,
    owners: &cuteafd_core::memory_policy::DeviceBreakdown,
    graph_arena: Option<(u64, u64)>, unchanged_pins: Option<usize>,
    provenance: Value, reason: Option<&str>) -> Value {
    let padding: u64 = owners.reserve.iter().filter(|owner| owner.name == "release padding")
        .map(|owner| owner.bytes).sum();
    let charged = owners.weights_bytes.saturating_add(owners.workspace_bytes)
        .saturating_add(owners.kv_bytes).saturating_add(owners.other_bytes)
        .saturating_add(owners.reserve_bytes()).saturating_sub(padding);
    let graph_reserve: u64 = owners.reserve.iter().filter(|owner| owner.name == "graph reserve")
        .map(|owner| owner.bytes).sum();
    let delta_vs_admitted = measured.map(|used| used - i128::from(charged));
    // No graph owner needs no replacement. A missing live controller sample is
    // unknown, not zero; over-reserve arena growth produces negative slack.
    let graph_arena = graph_arena.or((graph_reserve == 0).then_some((0, 0)));
    let graph_level = graph_arena.map(|(level, _)| level);
    let graph_high_water = graph_arena.map(|(_, high_water)| high_water);
    let slack = graph_level.map(|arena| i128::from(graph_reserve) - i128::from(arena));
    // Portable mappings can fit in existing driver blocks. Keep the full
    // forecast in admission and release it only against a complete witness.
    let page_table_slack = unchanged_pins.map(|_| owners.reserve.iter()
        .filter(|owner| owner.name == cuteafd_core::memory_layout::DRIVER_PAGE_TABLES_GROUP)
        .map(|owner| owner.bytes).sum::<u64>());
    let delta_vs_measured = delta_vs_admitted.zip(slack)
        .map(|(delta, slack)| delta + slack + i128::from(page_table_slack.unwrap_or(0)));
    json!({"device": device, "measured_bytes": measured, "charged_bytes": charged,
        "padding_bytes": padding, "delta_vs_admitted": delta_vs_admitted,
        "delta_vs_measured": delta_vs_measured, "graph_reserve_slack": slack,
        "driver_page_table_slack": page_table_slack, "unchanged_pinned_registrations": unchanged_pins,
        "graph_reserve_bytes": graph_reserve, "graph_arena_bytes": graph_level,
        "graph_arena_high_water_bytes": graph_high_water,
        "beyond_half_padding": delta_vs_measured.map(|delta| delta.abs() * 2 > i128::from(padding)),
        "drift_flag_eligible": true, "drift_flag_unavailable_reason": null,
        "graph_measurement_unavailable_reason": graph_arena.is_none().then_some("no measured graph arena high-water for admitted graph reserve"),
        "measurement_method": "raw CUDA physical total minus free; device-wide, not process attribution",
        "charge_basis": "admitted named owners excluding release padding", "owners": owners,
        "unavailable_reason": reason, "provenance": provenance})
}

fn observed_row(device: &str, sample: Option<(usize, usize, usize)>,
    owners: &cuteafd_core::memory_policy::DeviceBreakdown, graph_arena: Option<(u64, u64)>,
    provenance: Value, reason: Option<&str>) -> Value {
    let raw = sample.map(|(free, total, _)| total.saturating_sub(free) as u64);
    let observer = sample.map(|(_, _, observer)| observer as u64);
    let measured = raw.zip(observer).and_then(|(raw, observer)| raw.checked_sub(observer));
    let unchanged_pins = provenance["device_sample"]["device"].as_i64()
        .and_then(|id| i32::try_from(id).ok())
        .and_then(memory_ledger::unchanged_pinned_registrations);
    let mut record = row_with_arena(device, measured.map(i128::from), owners, graph_arena,
        unchanged_pins, provenance, reason);
    record["raw_used_bytes"] = json!(raw);
    record["observer_bytes"] = json!(observer);
    record["observer_provenance"] = json!({
        "source": "CUTEAFD_OBSERVER_CONTEXT_FILE; measured sampler context per logical CUDA device",
        "method": "same observer_context::exclude helper as cuda_allocatable_memory_info; excluded exactly once",
        "present": observer.map(|bytes| bytes > 0)});
    record["measurement_method"] = "active-context CUDA physical total minus free, excluding independently measured observer context".into();
    record
}

fn spark_row(
    id: &str,
    rank: u32,
    stage: &str,
    worker: Option<&Value>,
    fallback: &cuteafd_core::memory_policy::DeviceBreakdown,
    provenance: &Value,
    remote_arena: Option<(cuteafd_core::remote_arena::RemoteArenaAccounting, u64)>,
) -> Value {
    let admission = worker.and_then(|value| value.get("admission_sample"));
    let baseline = worker.and_then(|value|
        value["physical_sample"]["baseline_allocatable_free_bytes"].as_u64());
    let after_modules = worker.and_then(|value|
        value["physical_sample"]["after_expert_modules_allocatable_free_bytes"].as_u64());
    let carveout = worker.and_then(|value|
        value["physical_sample"]["carveout_bytes"].as_u64());
    let ready_free = admission.and_then(|sample| sample["free_bytes"].as_u64());
    // Reconcile on the same physical owner set as `spark_owners`:
    // - Require `after_expert_modules_allocatable_free_bytes` for a comparable
    //   `measured_bytes` / `delta_vs_measured` residual so expert program code
    //   (`WarmModules::load*`) is excluded from both sides. Never fall back to
    //   `baseline_allocatable_free_bytes` (which includes expert modules), or
    //   missing post-module telemetry would emit a bogus comparable residual.
    // - Keep `baseline_allocatable_free_bytes` for Interval 2 pre-weight
    //   witness verification and expose `pre_module_allocatable_drop_bytes`
    //   separately as a non-comparable diagnostic.
    // - Add lent `carveout_bytes` (which sits outside `MemAvailable` yet is
    //   included inside `owners.weights_bytes`) so reading and charge cover
    //   the exact same resident weights, workspace, and Sm121Arena page tables.
    let allocatable_drop = (stage == "ready").then(|| after_modules.zip(ready_free)
        .map(|(base, ready)| i128::from(base) - i128::from(ready))).flatten();
    let measured = allocatable_drop.map(|drop| drop + i128::from(carveout.unwrap_or(0)));
    let pre_module_allocatable_drop = (stage == "ready").then(|| baseline.zip(ready_free)
        .map(|(base, ready)| i128::from(base) - i128::from(ready))).flatten();
    let expert_modules_drop = (stage == "ready").then(|| baseline.zip(after_modules)
        .map(|(before, after)| i128::from(before) - i128::from(after))).flatten();
    let absolute = (stage == "ready").then(|| admission.and_then(|sample|
        sample["total_bytes"].as_u64().zip(sample["free_bytes"].as_u64())
            .and_then(|(total, free)| total.checked_sub(free)))).flatten();
    let raw = (stage == "ready").then(|| worker.and_then(|value|
        value["physical_sample"]["cuda_used_bytes"].as_u64())).flatten();
    let worker_session_id = (stage == "ready").then(|| worker.and_then(|value|
        value["physical_sample"]["worker_session_id"].as_u64())).flatten();
    let preweight_device_delta = (stage == "ready").then(|| worker.and_then(|value|
        value["physical_sample"]["preweight_to_baseline_device_delta_bytes"].as_i64())).flatten();
    let preweight_pinned_delta = (stage == "ready").then(|| worker.and_then(|value|
        value["physical_sample"]["preweight_to_baseline_pinned_delta_bytes"].as_i64())).flatten();
    let preweight_rss_delta = (stage == "ready").then(|| worker.and_then(|value|
        value["physical_sample"]["preweight_to_baseline_rss_delta_bytes"].as_i64())).flatten();
    let reason = if stage != "ready" {
        Some("post-request Spark control-plane telemetry unavailable; see #1631; worker logs its own samples")
    } else if after_modules.is_none() {
        if baseline.is_some() {
            Some("worker omitted post-module pre-weight allocatable baseline (after_expert_modules_allocatable_free_bytes); pre_module_allocatable_drop_bytes includes expert modules and is not comparable to post-module owners")
        } else {
            Some("worker omitted pre-weight allocatable baseline; no absolute-occupancy fallback")
        }
    } else if ready_free.is_none() {
        Some("worker omitted allocatable admission sample")
    } else {
        None
    };
    let mut owners: Option<cuteafd_core::memory_policy::DeviceBreakdown> = worker
        .and_then(|value| value.get("owners"))
        .and_then(|value| serde_json::from_value(value.clone()).ok());
    let future_rings = worker.filter(|value|
        value["physical_sample"]["endpoint_rings_allocated"] == false)
        .and_then(|value| value["owner_ledger"]["mapped_ring_bytes"].as_u64()).unwrap_or(0);
    if let Some(owners) = owners.as_mut() {
        owners.workspace_bytes = owners.workspace_bytes.saturating_sub(future_rings);
    }
    let mut owner_ledger = worker
        .and_then(|value| value.get("owner_ledger"))
        .cloned()
        .unwrap_or(Value::Null);
    merge_remote_arena_allocations_in_value(&mut owner_ledger, rank, remote_arena);
    let mut record = row(id, measured, owners.as_ref().unwrap_or(fallback), None,
        json!({"coordinator": provenance,
            "worker": worker.and_then(|value| value.get("physical_sample")),
            "owner_ledger": owner_ledger}), reason);
    record["measurement_method"] =
        "post-module pre-weight allocatable free minus retained-owner allocatable free plus lent display carveout; GB10 MemAvailable/cgroup-bounded + carveout".into();
    record["allocatable_drop_bytes"] = json!(allocatable_drop);
    record["pre_module_allocatable_drop_bytes"] = json!(pre_module_allocatable_drop);
    record["carveout_bytes"] = json!((stage == "ready").then_some(carveout).flatten());
    record["after_expert_modules_allocatable_free_bytes"] = json!((stage == "ready").then_some(after_modules).flatten());
    record["expert_modules_allocatable_drop_bytes"] = json!(expert_modules_drop);
    record["absolute_allocatable_used_bytes"] = json!(absolute);
    record["baseline_allocatable_free_bytes"] = json!(baseline);
    record["admitted_future_ring_bytes"] = json!(future_rings);
    record["raw_used_bytes"] = json!(raw);
    record["worker_session_id"] = json!(worker_session_id);
    record["preweight_to_baseline_device_delta_bytes"] = json!(preweight_device_delta);
    record["preweight_to_baseline_pinned_delta_bytes"] = json!(preweight_pinned_delta);
    record["preweight_to_baseline_rss_delta_bytes"] = json!(preweight_rss_delta);
    record["raw_measurement_method"] = "global GB10 CUDA occupancy including page cache; diagnostic only, never a drift-flag input; see #1568".into();
    record["drift_measurement_basis"] = "launch-relative allocatable consumption is diagnostic, not drift-flagged until #1568 resolves ownership and system-witness residuals".into();
    record["drift_flag_eligible"] = false.into();
    record["drift_flag_unavailable_reason"] = "Spark launch-relative ownership/system-witness residuals unresolved; see #1568".into();
    record["beyond_half_padding"] = Value::Null;
    record["charge_basis"] = "post-module resident weights (including carveout and pad), Sm121Arena driver page tables, and steady workspace/UMA host owners; no media baseline, no expert program code, no detail aliases, no not-yet-allocated endpoint rings".into();
    if owners.is_none() {
        for field in ["charged_bytes", "delta_vs_admitted", "delta_vs_measured", "beyond_half_padding"] {
            record[field] = Value::Null;
        }
        record["owner_unavailable_reason"] = "no reconciled worker owner ledger".into();
    }
    // Retained for provenance only, never labelled as a post-request sample.
    record["admission_sample"] = admission.cloned().unwrap_or(Value::Null);
    record
}

/// The per-rank device inventory admission registered, or `None` when the
/// family publishes no `memory_reconciliation_provenance`. A family without
/// it keeps both `/v1/stats` rows null instead of
/// reporting an empty or partial reconciliation.
fn admitted_devices(inputs: &Value) -> Option<&Vec<Value>> {
    inputs.get("memory_reconciliation_provenance")?.get("devices")?.as_array()
}

fn has_spark_preweight_opt_in(inputs: &Value) -> bool {
    inputs
        .get("memory_reconciliation_provenance")
        .and_then(|prov| prov.get("spark_preweight"))
        .and_then(Value::as_array)
        .is_some()
}

/// Ready runs on a helper thread; first-request runs only once, after completed
/// request retirement. Neither path creates a primary context or synchronizes a
/// partial multi-rank submission.
///
/// Both stages are per-process samples, so each has exactly one call site: the
/// `Once` lives there, not here, and a second site would re-sample a settled
/// device. `ready` belongs to the admission module; `first_request` is the
/// shared Qwen scheduler's post-retire hook (GLM 5, which drives its own
/// scheduler loop, guards its own call).
pub fn capture(stage: &str) {
    let inputs = memory_ledger::fault::inputs();
    if admitted_devices(&inputs).is_none() && !has_spark_preweight_opt_in(&inputs) {
        return;
    }
    let worker_samples = workers().lock().unwrap_or_else(|e| e.into_inner()).clone();
    let remote_arena_samples = snapshot_remote_arenas_by_rank();
    let graph_samples = crate::shared::decode_graph::device::snapshots();
    let Some(mut value) = capture_with_remote_arenas(stage, &inputs, &worker_samples, &remote_arena_samples,
        &memory_ledger::fault::device_memory_observer,
        &|device, sample| sample.and_then(|(free, total, _)| {
            crate::shared::decode_graph::device::refreshed_arena(device, free as u64, total as u64)
        }).or_else(|| graph_samples.iter().find(|sample| sample.device == device)
            .map(|sample| (sample.level.unwrap_or(sample.charged), sample.charged))))
        else { return };
    let allocations = memory_ledger::allocations();
    attach_owner_ledgers(&mut value, |device| ledger_owner_rows(&allocations, device));
    tracing::info!(target: "cuteafd::memory", record = %value, "memory admission reconciliation");
    let qualification = {
        let mut guard = records().lock().unwrap_or_else(|e| e.into_inner());
        let qualification = record_stage(&mut guard, stage, value, &inputs);
        // Refresh under the same `records()` lock (`records()` -> `remote_arenas()`)
        // so concurrent post-`RACT` commits/releases can never be overwritten by an
        // older `remote_arena_samples` taken before `capture_with_remote_arenas`.
        let by_rank = snapshot_remote_arenas_by_rank();
        sync_snapshot_remote_arenas(&mut guard, &by_rank);
        qualification
    };
    if let Some(report) = qualification {
        if !report.passed {
            tracing::warn!(
                target: "cuteafd::memory",
                stage,
                violations = ?report.violations,
                "memory admission reconciliation qualification failed"
            );
        }
    }
}

/// Measured device bytes per accounting owner (a [`memory_ledger::owner`] guard, such as the
/// BMS `kv bms open pages` and `kv bms seal list` owners) on one physical device, from the live
/// ledger: `[{"owner", "bytes", "allocations"}]`, sorted by owner. Diagnostic only, like every
/// reconciliation sample.
pub fn ledger_owner_rows(records: &[memory_ledger::AllocationRecord], device: i32) -> Vec<Value> {
    let mut owners = BTreeMap::<&str, (u64, u64)>::new();
    for record in records.iter().filter(|record| record.key.space == Space::Device && record.key.device == device) {
        if let Some(owner) = record.key.owner {
            let entry = owners.entry(owner).or_default();
            entry.0 += record.bytes as u64;
            entry.1 += 1;
        }
    }
    owners.into_iter().map(|(owner, (bytes, allocations))| json!({"owner": owner, "bytes": bytes,
        "allocations": allocations})).collect()
}

/// Publish each RTX row's measured owner rows (`allocations`) for its physical device.
fn attach_owner_ledgers(value: &mut Value, owners_on: impl Fn(i32) -> Vec<Value>) {
    for row in value["devices"].as_array_mut().into_iter().flatten() {
        if !row["device"].as_str().is_some_and(|id| id.starts_with("rtx")) { continue; }
        let Some(device) = row["provenance"]["device_sample"]["device"].as_i64()
            .and_then(|device| i32::try_from(device).ok()) else { continue };
        row["allocations"] = Value::Array(owners_on(device));
    }
}

/// Derive a [`QualificationExpectation`] from published `memory_reconciliation_provenance`
/// metadata (`devices`, `spark_world`, `bound_spark_sessions`, `spark_preweight`,
/// `serving_encoder`) without comparing any provenance field against itself.
///
/// Live cross-source checks enforced by `capture()` -> `record_stage` -> `qualify_snapshot`:
/// - `bound_spark_sessions` (published independently from `SparkPreweight::sessions()`, the
///   exact vector bound onto `WorkerSelection`) is cross-checked against BOTH every
///   `spark_preweight[r].session_id` witness AND every live Spark worker's ready-stage
///   `row["worker_session_id"]` (from `ModelAdmissionResponse.runtime.detail.memory_reconciliation`),
///   catching stale witness sets or a worker restart between pre-weight probe and `ready`.
/// - `media_spark_ranks` is derived from `spark_preweight` entries whose
///   `phase == "post_media_preweight"`, so `validate_serving_encoder` independently cross-checks
///   `serving_encoder.spark_ranks` (from `EncoderPlacement`) against the ranks that actually
///   produced `post_media_preweight` witnesses.
/// - Live `spark_row` worker baselines, owner ledgers, and retained occupancy are cross-checked
///   against the `spark_preweight` witness Interval 1 / Interval 2 contracts.
///
/// External ground-truth expectations (`rtx_ranks`, `spark_ranks`, `media_spark_ranks`,
/// `expected_spark_sessions`, explicit `spark_interval_bound_bytes`, and
/// `enforce_spark_delta_vs_measured`) can additionally be supplied directly to
/// [`qualify_snapshot`] via a hand-constructed [`QualificationExpectation`] in tests or gates.
///
/// Families that do not opt in by publishing a `spark_preweight` witness array (whether
/// RTX-only families such as `qwen3_5`, `hy4`, `hy4_flash`, `lfm3`, `ergo`, `mimo_v2` or
/// legacy Spark families) return `None` (`qualification: null`, zero false warnings);
/// any family that explicitly publishes `spark_preweight` as a JSON array (including `[]`
/// on 0-Spark `qwen4`/`qwen4_moe` runs) is evaluated fail-closed.
pub fn expectation_from_provenance(
    provenance: &Value,
    require_first_request: bool,
) -> Option<QualificationExpectation> {
    // Only families that explicitly opt in by publishing the `spark_preweight` witness array
    // (including `[]` on 0-Spark Qwen4 runs) are auto-qualified.
    let spark_preweight = provenance.get("spark_preweight").and_then(Value::as_array)?;
    let mut malformed_provenance = Vec::new();
    let rtx_ranks = match provenance.get("devices") {
        Some(Value::Array(devices)) => devices.len(),
        Some(other) => {
            malformed_provenance.push(format!(
                "malformed devices: expected array, got {other}"
            ));
            0
        }
        None => {
            malformed_provenance.push("missing devices array in provenance".into());
            0
        }
    };
    let spark_ranks = provenance
        .get("spark_world")
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(0);
    if rtx_ranks == 0 && spark_ranks == 0 && malformed_provenance.is_empty() {
        return None;
    }
    // Derive media and sidecar ranks from `spark_preweight` post-media witnesses.
    // A sidecar-only witness (`planned_sidecar_bytes` present, `planned_vision_bytes` absent)
    // is NOT a vision `serving_encoder` rank (e.g. `Qwen4 FITQ 2` hosting a Spark sidecar).
    let sidecar_spark_ranks = spark_preweight
        .iter()
        .filter(|w| {
            w.get("phase").and_then(Value::as_str) == Some("post_media_preweight")
                && w.get("planned_sidecar_bytes").is_some_and(|v| !v.is_null())
        })
        .filter_map(|w| w.get("rank").and_then(Value::as_u64).and_then(|v| usize::try_from(v).ok()))
        .collect::<BTreeSet<usize>>();
    let media_spark_ranks = spark_preweight
        .iter()
        .filter(|w| {
            w.get("phase").and_then(Value::as_str) == Some("post_media_preweight")
                && (w.get("planned_vision_bytes").is_some_and(|v| !v.is_null())
                    || w.get("planned_sidecar_bytes").is_none_or(Value::is_null))
        })
        .filter_map(|w| w.get("rank").and_then(Value::as_u64).and_then(|v| usize::try_from(v).ok()))
        .collect::<BTreeSet<usize>>();
    // Read expected Spark worker sessions strictly from the independent `bound_spark_sessions`
    // field (never from `spark_preweight`) so stale witnesses, missing bound sessions, or
    // malformed entries fail closed with explicit diagnostics.
    let expected_spark_sessions = match provenance.get("bound_spark_sessions") {
        Some(Value::Array(sessions)) if spark_ranks > 0 || !sessions.is_empty() => {
            let mut parsed = Vec::with_capacity(sessions.len());
            let mut valid = true;
            for (idx, entry) in sessions.iter().enumerate() {
                match entry.as_u64() {
                    Some(session_id) => parsed.push(session_id),
                    None => {
                        malformed_provenance.push(format!(
                            "malformed bound_spark_sessions[{idx}]: expected u64 session id, got {entry}"
                        ));
                        valid = false;
                    }
                }
            }
            valid.then_some(parsed)
        }
        Some(Value::Array(_)) | Some(Value::Null) | None => (spark_ranks > 0).then(Vec::new),
        Some(other) => {
            malformed_provenance.push(format!(
                "malformed bound_spark_sessions: expected array of u64 session ids, got {other}"
            ));
            None
        }
    };
    Some(QualificationExpectation {
        rtx_ranks,
        spark_ranks,
        media_spark_ranks,
        sidecar_spark_ranks,
        expected_spark_sessions,
        malformed_provenance,
        require_first_request,
        spark_interval_bound_bytes: None,
        enforce_spark_delta_vs_measured: false,
    })
}

/// Update `snapshot[stage]` and diagnostically run [`qualify_snapshot`] against the
/// provenance-derived expectation, attaching the serialized [`QualificationReport`] at
/// `snapshot["qualification"]` without ever refusing or aborting serving.
fn record_stage(
    snapshot: &mut Value,
    stage: &str,
    value: Value,
    inputs: &Value,
) -> Option<QualificationReport> {
    if stage == "ready" {
        snapshot["first_request"] = Value::Null;
    }
    snapshot[stage] = value;
    let require_first_request = !snapshot["first_request"].is_null();
    let Some(expectation) = inputs
        .get("memory_reconciliation_provenance")
        .and_then(|prov| expectation_from_provenance(prov, require_first_request))
    else {
        snapshot["qualification"] = Value::Null;
        return None;
    };
    let report = match qualify_snapshot(snapshot, &expectation) {
        Ok(report) => report,
        Err(error) => match error.downcast::<QualificationFailure>() {
            Ok(failure) => failure.0,
            Err(other) => QualificationReport {
                passed: false,
                violations: vec![format!("{other:#}")],
                spark_bound_bytes: expectation
                    .spark_interval_bound_bytes
                    .unwrap_or(DEFAULT_SPARK_QUALIFICATION_BOUND_BYTES),
                require_first_request: expectation.require_first_request,
                rtx_ready_deltas: Vec::new(),
                rtx_first_request_deltas: Vec::new(),
                spark_ranks: Vec::new(),
            },
        },
    };
    snapshot["qualification"] = json!(&report);
    Some(report)
}

#[cfg(any(test, feature = "test-support"))]
pub fn capture_and_qualify_with(
    snapshot: &mut Value,
    stage: &str,
    inputs: &Value,
    worker_samples: &BTreeMap<u32, Value>,
    sample_device: &impl Fn(i32) -> anyhow::Result<Option<(usize, usize, usize)>>,
    graph_charge: &impl Fn(i32, Option<(usize, usize, usize)>) -> Option<(u64, u64)>,
) -> Option<QualificationReport> {
    let value = capture_with(stage, inputs, worker_samples, sample_device, graph_charge)?;
    record_stage(snapshot, stage, value, inputs)
}

#[cfg(any(test, feature = "test-support"))]
fn capture_with(stage: &str, inputs: &Value, worker_samples: &BTreeMap<u32, Value>,
    sample_device: &impl Fn(i32) -> anyhow::Result<Option<(usize, usize, usize)>>,
    graph_charge: &impl Fn(i32, Option<(usize, usize, usize)>) -> Option<(u64, u64)>) -> Option<Value> {
    capture_with_remote_arenas(stage, inputs, worker_samples, &BTreeMap::new(), sample_device, graph_charge)
}

// Keep the admitted Growth reservations alongside the Ready worker session.
// They describe a different phase and must never be added to retained owners.
// Dashboard domain order need not match Spark rank order.
fn growth_domain<'a>(inputs: &'a Value, id: &str) -> Result<&'a Value, &'static str> {
    let domains = inputs["memory_dashboard_plan"]["domains"].as_array().ok_or("missing_domain")?;
    let mut matches = domains.iter().filter(|domain| domain["id"] == id);
    let domain = matches.next().ok_or("missing_domain")?;
    if matches.next().is_some() {
        return Err("ambiguous_domain");
    }
    if domain["phase"] != "Growth" {
        return Err("non_growth_phase");
    }
    if !domain["items"].is_array() {
        return Err("missing_itemization");
    }
    Ok(domain)
}

fn capture_with_remote_arenas(
    stage: &str,
    inputs: &Value,
    worker_samples: &BTreeMap<u32, Value>,
    remote_arena_samples: &BTreeMap<u32, (cuteafd_core::remote_arena::RemoteArenaAccounting, u64)>,
    sample_device: &impl Fn(i32) -> anyhow::Result<Option<(usize, usize, usize)>>,
    graph_charge: &impl Fn(i32, Option<(usize, usize, usize)>) -> Option<(u64, u64)>,
) -> Option<Value> {
    let devices: &[Value] = match admitted_devices(inputs) {
        Some(devices) => devices.as_slice(),
        None if has_spark_preweight_opt_in(inputs) => &[],
        None => return None,
    };
    let provenance = &inputs["memory_reconciliation_provenance"];
    let mut rows = Vec::new();
    for (key, value) in inputs.as_object().into_iter().flatten().filter(|(key, _)| key.starts_with("device.")) {
        let Ok(owners) = serde_json::from_value::<cuteafd_core::memory_policy::DeviceBreakdown>(value.clone()) else { continue };
        let id = key.trim_start_matches("device.");
        if let Some(index) = id.strip_prefix("rtx").and_then(|n| n.parse::<usize>().ok()) {
            let physical = devices.get(index).and_then(|value| value["device"].as_i64());
            let sample = physical.and_then(|device| i32::try_from(device).ok())
                .map(sample_device).transpose();
            let sample_error = sample.as_ref().err().map(|error| format!("observer-aware CUDA sample unavailable: {error:#}"));
            let sample = sample.ok().flatten().flatten();
            let mut identity = provenance.clone();
            identity["device_sample"] = devices.get(index).cloned().unwrap_or(Value::Null);
            let graph_arena = physical.and_then(|device| i32::try_from(device).ok())
                .and_then(|device| graph_charge(device, sample));
            let (effective_owners, effective_graph_arena, sidecars, elastic_conservation) =
                if let Some(dev) = physical.and_then(|d| i32::try_from(d).ok()) {
                    fold_sidecar_owners_for_balance(dev, &owners, graph_arena)
                } else {
                    (owners.clone(), graph_arena, Vec::new(), None)
                };
            let mut record = observed_row(id, sample, &effective_owners, effective_graph_arena, identity,
                sample_error.as_deref().or_else(|| sample.is_none().then_some("no active CUDA primary context sample")));
            if !sidecars.is_empty() {
                record["sidecar_owners"] = Value::Array(sidecars);
            }
            if let Some(conservation) = elastic_conservation {
                record["elastic_vmm_conservation"] = conservation;
            }
            rows.push(record);
        } else if let Some(rank) = id.strip_prefix("spark").and_then(|n| n.trim_start_matches('.').parse::<u32>().ok()) {
            let mut record = spark_row(
                id,
                rank,
                stage,
                worker_samples.get(&rank),
                &owners,
                provenance,
                remote_arena_samples.get(&rank).copied(),
            );
            record["rank"] = rank.into();
            if stage == "ready" {
                let domain = growth_domain(inputs, id);
                record["provenance"]["planner"] = json!({
                    "admitted": value,
                    "growth_domain": domain.ok(),
                    "growth_domain_unavailable_reason": domain.err(),
                });
            }
            rows.push(record);
        }
    }
    Some(json!({"stage": stage, "devices": rows}))
}

/// Default Spark cross-process `MemAvailable` / `cuda_allocatable_memory_info()`
/// qualification sampling tolerance (50 MiB, matching RTX `beyond_half_padding` =
/// `DEFAULT_MEMORY_PADDING / 2`).
///
/// Strictly a qualification-checker tolerance — never an admission or planner margin.
/// Never fall back to `witness.reserve_bytes` (`reserve::spark()` defaults to 0),
/// because a 0-byte tolerance turns cross-process OS/allocator samples into brittle
/// exact-equality checks while an explicit large `SPARK_RESERVE` would silently
/// relax drift detection.
pub const DEFAULT_SPARK_QUALIFICATION_BOUND_BYTES: u64 =
    cuteafd_core::memory_policy::DEFAULT_MEMORY_PADDING / 2;

/// Qualification expectations for [`qualify_snapshot`], covering both RTX (`ready` and
/// optional `first_request`) and Spark (`ready`) rows using the shared two-interval
/// contract for selected `post_media_preweight` Spark ranks (RFC I1 / #335 §11.1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QualificationExpectation {
    pub rtx_ranks: usize,
    pub spark_ranks: usize,
    pub media_spark_ranks: BTreeSet<usize>,
    pub sidecar_spark_ranks: BTreeSet<usize>,
    /// Optional expected Spark worker session IDs (`0..spark_ranks`) from the independent
    /// `bound_spark_sessions` provenance field (`SparkPreweight::sessions()`, bound onto
    /// `WorkerSelection`) on the live path or externally injected in tests. When `Some`,
    /// `qualify_snapshot` cross-checks both `spark_preweight[r].session_id` and the live
    /// worker's ready-stage `row["worker_session_id"]` against it.
    pub expected_spark_sessions: Option<Vec<u64>>,
    /// Malformed provenance diagnostics discovered while deriving this expectation (e.g.,
    /// non-`u64` entries in `bound_spark_sessions`), merged directly into `violations`.
    pub malformed_provenance: Vec<String>,
    /// Require `first_request` stage RTX rows to be present and reconciled alongside `ready`.
    pub require_first_request: bool,
    /// Optional explicit documented Spark cross-process sampling bound (strictly a
    /// qualification tolerance, never an admission/planner margin). `None` uses
    /// [`DEFAULT_SPARK_QUALIFICATION_BOUND_BYTES`] (`DEFAULT_MEMORY_PADDING / 2` = 50 MiB)
    /// rather than `witness.reserve_bytes` (`reserve::spark()` defaults to 0); `Some(0)`
    /// fails closed so cross-process `MemAvailable`/CUDA readings are never compared with
    /// a 0-byte tolerance.
    pub spark_interval_bound_bytes: Option<u64>,
    /// Enforce the Spark `bound` hard-fail on `delta_vs_measured` even when the Spark row
    /// sets `drift_flag_eligible: false` (known unresolved `#1568` launch-relative residuals).
    /// When `false`, `delta_vs_measured` is always recorded in [`SparkRankQualification`] and
    /// hard-failed only when `row["drift_flag_eligible"] == true`.
    pub enforce_spark_delta_vs_measured: bool,
}

/// Verified two-interval summary for one physical Spark rank.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SparkRankQualification {
    pub rank: usize,
    pub session_id: u64,
    pub post_media: bool,
    /// Interval 1 (selected media ranks only): observed `pre_media_free - post_media_free`.
    pub interval1_media_consumed_bytes: Option<i128>,
    /// Interval 1 (selected media ranks only): exact `QwenEncoders` planned media bytes.
    pub interval1_planned_vision_bytes: Option<u64>,
    /// Interval 1 (selected sidecar ranks only): exact planned SM121 sidecar bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interval1_planned_sidecar_bytes: Option<u64>,
    /// Interval 1 (selected media/sidecar ranks): effective expert free after planned owners.
    pub interval1_effective_expert_free_bytes: Option<u64>,
    /// Interval 2 (all Spark ranks): signed `worker_baseline - witness_reference_free`
    /// (`witness.sampled_free_bytes` on post-media ranks; `witness.admitted_free_bytes`
    /// on pre-media ranks). Host-wide `MemAvailable` drift beyond `±bound` fails closed
    /// unless GB10 UMA `#1568` shared-host `MemAvailable` is diagnostic-only AND
    /// same-process attribution proves 0-byte worker device/carveout and pinned ledger
    /// deltas plus bounded bidirectional same-PID RSS shift (`|rss_delta| <= bound`).
    /// On `post_media_preweight` ranks, phase confusion (`worker_baseline >= admitted_free_bytes - bound`)
    /// and physical/media-retention violations always fail closed even when same-PID is quiet.
    pub interval2_baseline_drift_bytes: i128,
    /// Whether host-wide `|interval2_baseline_drift_bytes| > bound` was enforced against
    /// the Spark `MemAvailable` bound (`true` when `drift_flag_eligible == true`,
    /// `enforce_spark_delta_vs_measured == true`, or `!same_pid_quiet`; `false` when
    /// `#1568` is diagnostic-only and same-PID attribution is quiet).
    pub interval2_baseline_drift_enforced: bool,
    /// Same-process worker device+carveout ledger delta across `[preweight, baseline]`.
    pub preweight_to_baseline_device_delta_bytes: Option<i64>,
    /// Same-process worker pinned ledger delta across `[preweight, baseline]`.
    pub preweight_to_baseline_pinned_delta_bytes: Option<i64>,
    /// Same-PID `/proc/self/status` `VmRSS` delta across `[preweight, baseline]`.
    pub preweight_to_baseline_rss_delta_bytes: Option<i64>,
    /// Interval 2 (all Spark ranks): launch-relative post-baseline `delta_vs_measured`.
    pub interval2_expert_delta_bytes: i128,
    /// Whether `interval2_expert_delta_bytes` was enforced against the Spark bound (`true`
    /// when `row["drift_flag_eligible"] == true` or `enforce_spark_delta_vs_measured == true`;
    /// `false` while `#1568` launch-relative residuals remain diagnostic-only).
    pub interval2_expert_delta_enforced: bool,
}

/// Qualification report returned by [`qualify_snapshot`] and attached at
/// `memory_reconciliation["qualification"]` during runtime `capture()`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct QualificationReport {
    pub passed: bool,
    pub violations: Vec<String>,
    pub spark_bound_bytes: u64,
    pub require_first_request: bool,
    pub rtx_ready_deltas: Vec<(String, i128)>,
    pub rtx_first_request_deltas: Vec<(String, i128)>,
    pub spark_ranks: Vec<SparkRankQualification>,
}

/// Structured failure returned inside `anyhow::Error` by [`qualify_snapshot`] so
/// fail-closed callers receive `Err(...)` while diagnostic `capture()` retains the
/// full collected [`QualificationReport`] (violations + parsed interval metrics).
#[derive(Debug)]
struct QualificationFailure(QualificationReport);

impl std::fmt::Display for QualificationFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0.violations.join("; "))
    }
}

impl std::error::Error for QualificationFailure {}

fn qualify_rtx_stage(
    snapshot: &Value,
    stage: &str,
    rtx_ranks: usize,
    violations: &mut Vec<String>,
) -> Vec<(String, i128)> {
    let mut deltas = Vec::with_capacity(rtx_ranks);
    let Some(stage_obj) = snapshot.get(stage).filter(|value| !value.is_null()) else {
        violations.push(format!("memory reconciliation snapshot missing stage {stage:?}"));
        return deltas;
    };
    let Some(rows) = stage_obj.get("devices").and_then(Value::as_array) else {
        violations.push(format!("memory reconciliation stage {stage:?} missing devices array"));
        return deltas;
    };
    let mut seen = BTreeSet::new();
    let mut by_rank: BTreeMap<usize, &Value> = BTreeMap::new();
    for row in rows {
        let Some(name) = row["device"].as_str() else { continue };
        let Some(rank) = name.strip_prefix("rtx").and_then(|n| n.parse::<usize>().ok()) else { continue };
        if rank >= rtx_ranks {
            violations.push(format!("unexpected RTX row {name} outside expected 0..{rtx_ranks} in stage {stage}"));
            continue;
        }
        if !seen.insert(rank) {
            violations.push(format!("duplicate RTX row {name} in stage {stage}"));
            continue;
        }
        by_rank.insert(rank, row);
    }
    for rank in 0..rtx_ranks {
        let name = format!("rtx{rank}");
        let Some(row) = by_rank.get(&rank).copied() else {
            violations.push(format!("missing RTX row {name} in stage {stage}"));
            continue;
        };
        if !row["unavailable_reason"].is_null() {
            violations.push(format!("{name} stage {stage} unavailable: {}", row["unavailable_reason"]));
        }
        if !row["graph_measurement_unavailable_reason"].is_null() {
            violations.push(format!(
                "{name} stage {stage} missing graph measurement: {}",
                row["graph_measurement_unavailable_reason"]
            ));
        }
        match row["owners"]["other_bytes"].as_u64() {
            Some(0) => {}
            Some(other) => violations.push(format!(
                "{name} stage {stage} carries forbidden nonzero other_bytes ({other})"
            )),
            None => violations.push(format!("{name} stage {stage} missing owners.other_bytes")),
        }
        if let Some(elastic) = row.get("elastic_vmm_conservation").filter(|v| !v.is_null()) {
            if elastic["conserved"].as_bool() != Some(true) {
                let reason = elastic["violation"]
                    .as_str()
                    .unwrap_or("elastic VMM per-device conservation check failed");
                violations.push(format!(
                    "{name} stage {stage} failed elastic VMM conservation: {reason}"
                ));
            }
        }
        match row["delta_vs_measured"].as_i64().map(i128::from) {
            Some(delta) => {
                deltas.push((name.clone(), delta));
                if row["beyond_half_padding"].as_bool() != Some(false) {
                    violations.push(format!(
                        "{name} stage {stage} failed drift check (beyond_half_padding={:?}, delta={delta})",
                        row["beyond_half_padding"]
                    ));
                }
            }
            None => violations.push(format!("{name} stage {stage} missing delta_vs_measured")),
        }
    }
    deltas
}

fn validate_serving_encoder(
    coord_prov: &Value,
    expected: &QualificationExpectation,
    violations: &mut Vec<String>,
) {
    let Some(enc) = coord_prov.get("serving_encoder").filter(|v| !v.is_null()) else {
        if !expected.media_spark_ranks.is_empty() {
            violations.push(format!(
                "provenance missing serving_encoder for expected media_spark_ranks {:?}",
                expected.media_spark_ranks
            ));
        }
        return;
    };
    match enc.get("kind") {
        Some(kind) if kind.is_object() => {}
        Some(kind) => violations.push(format!(
            "provenance serving_encoder.kind must be a structured serde JSON object, got {kind}"
        )),
        None => violations.push("provenance serving_encoder missing kind object".into()),
    }
    match enc.get("spark_ranks").and_then(Value::as_array) {
        Some(ranks) => {
            let mut declared = BTreeSet::new();
            let mut valid = true;
            for r in ranks {
                match r.as_u64().and_then(|v| usize::try_from(v).ok()) {
                    Some(rank) => {
                        declared.insert(rank);
                    }
                    None => {
                        violations.push(format!("invalid serving_encoder spark rank: {r}"));
                        valid = false;
                    }
                }
            }
            if valid && declared != expected.media_spark_ranks {
                violations.push(format!(
                    "provenance serving_encoder spark_ranks {declared:?} differs from expected media_spark_ranks {:?}",
                    expected.media_spark_ranks
                ));
            }
        }
        None => {
            violations.push("provenance serving_encoder missing spark_ranks array".into());
        }
    }
}

/// Fail-closed qualification checker over the shared diagnostic `memory_reconciliation`
/// snapshot (`reconcile::snapshot()`).
///
/// - Runtime `capture()` invokes this checker diagnostically, publishing its serialized
///   [`QualificationReport`] onto `memory_reconciliation["qualification"]` and warning on
///   violations without refusing serving.
/// - RTX rows (`ready` and optional `first_request`) enforce zero `other_bytes`, finite
///   `delta_vs_measured`, measured graph level, and `beyond_half_padding == false`.
/// - Ordinary `pre_media_preweight` Spark rows enforce the `#335` §11.1 single-interval
///   check against `witness.admitted_free_bytes == witness.sampled_free_bytes`.
/// - Selected `post_media_preweight` Spark rows enforce the two-interval check (RFC I1):
///   - **Interval 1 (pre-media -> post-media)**: exact `F_admit = min(F_pre, F_post + M_plan)`,
///     effective expert free `F_admit - M_plan <= min(F_pre - M_plan, F_post)`, native
///     `media_reserved_bytes` within `[planned_native, M_plan]`, and observed drop
///     `F_pre - F_post` reconciled against named media owners within the documented bound.
///   - **Interval 2 (post-media worker baseline -> ready)**: compares like phase to like
///     phase (`worker_baseline` vs `post_media_free`, never vs pre-media `F_admit`), enforces
///     zero `other_bytes` and retained media occupancy at `ready`, records launch-relative
///     expert `delta_vs_measured`, and hard-fails it against the documented bound whenever
///     `row["drift_flag_eligible"] == true` (or `expected.enforce_spark_delta_vs_measured`).
pub fn qualify_snapshot(
    snapshot: &Value,
    expected: &QualificationExpectation,
) -> Result<QualificationReport> {
    if let Some(explicit_bound) = expected.spark_interval_bound_bytes {
        ensure!(
            explicit_bound > 0,
            "spark_interval_bound_bytes must be positive (> 0); \
             never pass a 0-byte tolerance for cross-process Spark MemAvailable/CUDA comparisons"
        );
    }
    let spark_bound_bytes = expected
        .spark_interval_bound_bytes
        .unwrap_or(DEFAULT_SPARK_QUALIFICATION_BOUND_BYTES);
    ensure!(
        spark_bound_bytes > 0,
        "effective Spark qualification bound must be positive"
    );
    let bound = i128::from(spark_bound_bytes);

    let mut violations = expected.malformed_provenance.clone();
    for &rank in &expected.media_spark_ranks {
        if rank >= expected.spark_ranks {
            violations.push(format!(
                "media Spark rank {rank} outside expected spark_ranks {}",
                expected.spark_ranks
            ));
        }
    }
    for &rank in &expected.sidecar_spark_ranks {
        if rank >= expected.spark_ranks {
            violations.push(format!(
                "sidecar Spark rank {rank} outside expected spark_ranks {}",
                expected.spark_ranks
            ));
        }
    }
    if let Some(sessions) = &expected.expected_spark_sessions {
        if sessions.len() != expected.spark_ranks {
            violations.push(format!(
                "expected_spark_sessions length {} differs from spark_ranks {}",
                sessions.len(),
                expected.spark_ranks
            ));
        }
        let unique: BTreeSet<u64> = sessions.iter().copied().collect();
        if unique.len() != sessions.len() || sessions.iter().any(|&id| id == 0) {
            violations.push("expected_spark_sessions must be nonzero and distinct".into());
        }
    }

    let rtx_ready_deltas = qualify_rtx_stage(snapshot, "ready", expected.rtx_ranks, &mut violations);
    let rtx_first_request_deltas = if expected.require_first_request {
        qualify_rtx_stage(snapshot, "first_request", expected.rtx_ranks, &mut violations)
    } else {
        Vec::new()
    };

    let ready_rows = snapshot["ready"]["devices"].as_array();
    let mut spark_by_rank: BTreeMap<usize, &Value> = BTreeMap::new();
    let mut first_rtx_row: Option<&Value> = None;
    if let Some(rows) = ready_rows {
        for row in rows {
            let Some(name) = row["device"].as_str() else { continue };
            if name == "rtx0" && first_rtx_row.is_none() {
                first_rtx_row = Some(row);
            }
            let Some(rank) = name
                .strip_prefix("spark")
                .and_then(|n| n.trim_start_matches('.').parse::<usize>().ok())
            else {
                continue;
            };
            if rank >= expected.spark_ranks {
                violations.push(format!(
                    "unexpected Spark row {name} outside expected 0..{}",
                    expected.spark_ranks
                ));
                continue;
            }
            if spark_by_rank.insert(rank, row).is_some() {
                violations.push(format!("duplicate Spark row {name} in stage ready"));
            }
        }
    }

    let mut qualified_sparks = Vec::with_capacity(expected.spark_ranks);
    if expected.spark_ranks == 0 {
        if let Some(rtx0) = first_rtx_row {
            validate_serving_encoder(&rtx0["provenance"], expected, &mut violations);
        }
    } else if let Some(first_spark) = spark_by_rank.get(&0).copied() {
        let coord_prov = &first_spark["provenance"]["coordinator"];
        validate_serving_encoder(coord_prov, expected, &mut violations);

        let mut witness_by_rank: BTreeMap<usize, PreweightRankWitness> = BTreeMap::new();
        match coord_prov.get("spark_preweight").and_then(Value::as_array) {
            None => {
                violations.push("missing coordinator spark_preweight witnesses in reconciliation provenance".into());
            }
            Some(witness_array) => {
                let mut witnesses = Vec::with_capacity(witness_array.len());
                for item in witness_array {
                    match serde_json::from_value::<PreweightRankWitness>(item.clone()) {
                        Ok(witness) => witnesses.push(witness),
                        Err(error) => violations.push(format!("invalid PreweightRankWitness entry: {error}")),
                    }
                }
                if witnesses.len() != expected.spark_ranks {
                    violations.push(format!(
                        "spark_preweight witness count {} differs from expected spark_ranks {}",
                        witnesses.len(),
                        expected.spark_ranks
                    ));
                }
                let mut seen_sessions = BTreeSet::new();
                for witness in witnesses {
                    if witness.rank >= expected.spark_ranks {
                        violations.push(format!(
                            "spark_preweight witness rank {} outside 0..{}",
                            witness.rank,
                            expected.spark_ranks
                        ));
                        continue;
                    }
                    if witness.session_id == 0 || !seen_sessions.insert(witness.session_id) {
                        violations.push(format!(
                            "spark{} pre-weight witness carries zero or duplicate session_id {:#018x}",
                            witness.rank,
                            witness.session_id
                        ));
                    }
                    if witness_by_rank.insert(witness.rank, witness).is_some() {
                        violations.push("duplicate spark_preweight witness rank".into());
                    }
                }
            }
        }

        for rank in 0..expected.spark_ranks {
            let name = format!("spark{rank}");
            let Some(row) = spark_by_rank.get(&rank).copied() else {
                violations.push(format!("missing Spark row {name} in stage ready"));
                continue;
            };
            let Some(witness) = witness_by_rank.get(&rank) else {
                violations.push(format!("missing spark_preweight witness for {name}"));
                continue;
            };
            if let Some(expected_sessions) = &expected.expected_spark_sessions {
                if let Some(&expected_session) = expected_sessions.get(rank) {
                    if witness.session_id != expected_session {
                        violations.push(format!(
                            "{name} witness session {:#018x} differs from expected {:#018x}",
                            witness.session_id,
                            expected_session
                        ));
                    }
                }
            }
            match row["worker_session_id"].as_u64() {
                Some(0) => {
                    violations.push(format!("{name} stage ready worker_session_id must be nonzero"));
                }
                Some(live_session) => {
                    if live_session != witness.session_id {
                        violations.push(format!(
                            "{name} stage ready worker_session_id {live_session:#018x} differs from pre-weight witness session {:#018x}",
                            witness.session_id
                        ));
                    }
                    if let Some(expected_session) = expected
                        .expected_spark_sessions
                        .as_ref()
                        .and_then(|sessions| sessions.get(rank).copied())
                    {
                        if live_session != expected_session {
                            violations.push(format!(
                                "{name} stage ready worker_session_id {live_session:#018x} differs from expected bound session {expected_session:#018x}"
                            ));
                        }
                    }
                }
                None => {
                    if expected.expected_spark_sessions.is_some() {
                        violations.push(format!(
                            "{name} stage ready missing worker_session_id for session-bound Spark reconciliation"
                        ));
                    }
                }
            }
            if !row["unavailable_reason"].is_null() {
                violations.push(format!("{name} stage ready unavailable: {}", row["unavailable_reason"]));
            }
            match row["owners"]["other_bytes"].as_u64() {
                Some(0) => {}
                Some(other) => violations.push(format!(
                    "{name} stage ready carries forbidden nonzero other_bytes ({other})"
                )),
                None => violations.push(format!("{name} stage ready missing owners.other_bytes")),
            }
            let worker_baseline = match row["baseline_allocatable_free_bytes"].as_u64() {
                Some(v) => Some(v),
                None => {
                    violations.push(format!("{name} stage ready missing baseline_allocatable_free_bytes"));
                    None
                }
            };
            let delta_vs_measured = match row["delta_vs_measured"].as_i64().map(i128::from) {
                Some(v) => Some(v),
                None => {
                    violations.push(format!("{name} stage ready missing delta_vs_measured"));
                    None
                }
            };
            let drift_flag_eligible = match row["drift_flag_eligible"].as_bool() {
                Some(v) => Some(v),
                None => {
                    violations.push(format!("{name} stage ready missing boolean drift_flag_eligible"));
                    None
                }
            };
            let (Some(worker_baseline), Some(delta_vs_measured), Some(drift_flag_eligible)) =
                (worker_baseline, delta_vs_measured, drift_flag_eligible)
            else {
                continue;
            };
            let enforce_expert_delta = drift_flag_eligible || expected.enforce_spark_delta_vs_measured;
            let pw_device_delta = row["preweight_to_baseline_device_delta_bytes"].as_i64();
            let pw_pinned_delta = row["preweight_to_baseline_pinned_delta_bytes"].as_i64();
            let pw_rss_delta = row["preweight_to_baseline_rss_delta_bytes"].as_i64();
            // Same-process worker invariance between PreweightProbeOnly and before_expert_modules:
            // any nonzero worker CUDA/carveout/pinned ledger delta or bidirectional RSS shift
            // exceeding `bound` ALWAYS fails closed.
            if let Some(delta) = pw_device_delta.filter(|&v| v != 0) {
                violations.push(format!(
                    "{name} worker device/carveout ledger changed by {delta} bytes between preweight sample and expert baseline"
                ));
            }
            if let Some(delta) = pw_pinned_delta.filter(|&v| v != 0) {
                violations.push(format!(
                    "{name} worker pinned ledger changed by {delta} bytes between preweight sample and expert baseline"
                ));
            }
            if let Some(delta) = pw_rss_delta.filter(|&v| i128::from(v).abs() > bound) {
                if delta > 0 {
                    violations.push(format!(
                        "{name} worker process RSS grew by {delta} bytes (>{bound}) between preweight sample and expert baseline"
                    ));
                } else {
                    violations.push(format!(
                        "{name} worker process RSS dropped by {delta} bytes (<-{bound}) between preweight sample and expert baseline"
                    ));
                }
            }
            let same_pid_quiet = pw_device_delta == Some(0)
                && pw_pinned_delta == Some(0)
                && pw_rss_delta.is_some_and(|v| i128::from(v).abs() <= bound);
            let is_media = expected.media_spark_ranks.contains(&rank);
            let is_sidecar = expected.sidecar_spark_ranks.contains(&rank);

            if !is_media && !is_sidecar {
                // Ordinary PreMediaPreweight rank (#335 §11.1 contract).
                if witness.phase != "pre_media_preweight" {
                    violations.push(format!(
                        "{name} is not a selected media rank, but witness reported phase {:?}",
                        witness.phase
                    ));
                }
                if witness.pre_media_free_bytes.is_some()
                    || witness.media_reserved_bytes != 0
                    || witness.planned_vision_bytes.is_some()
                    || witness.planned_native_ledger_bytes.is_some()
                    || witness.planned_blas_bytes.is_some()
                    || witness.planned_vision_driver_page_tables_bytes.is_some()
                    || witness.planned_sidecar_bytes.is_some()
                    || witness.planned_sidecar_native_ledger_bytes.is_some()
                    || witness.planned_sidecar_blas_bytes.is_some()
                {
                    violations.push(format!("{name} non-media rank carries unexpected media witness fields"));
                }
                if witness.admitted_free_bytes != witness.sampled_free_bytes {
                    violations.push(format!(
                        "{name} pre-media admitted_free_bytes ({}) differs from sampled_free_bytes ({})",
                        witness.admitted_free_bytes,
                        witness.sampled_free_bytes
                    ));
                }
                if witness.physical_bytes > 0
                    && (worker_baseline == 0 || worker_baseline >= witness.physical_bytes)
                {
                    violations.push(format!(
                        "{name} pre-media worker baseline ({worker_baseline}) out of physical bounds (0, {})",
                        witness.physical_bytes
                    ));
                }
                // External GB10 UMA host `MemAvailable` fluctuates in BOTH directions between
                // `PreweightProbeOnly` and `before_expert_modules` (e.g., negative `sparknestd`
                // host pressure or positive host/daemon/kernel reclaim). Gate host-wide drift
                // symmetrically on `enforce_expert_delta || !same_pid_quiet` (#1092, #1568)
                // while keeping session binding, exact witness equality, physical bounds, and
                // same-PID device/pinned/RSS invariance strictly fail-closed.
                let baseline_drift_enforced = enforce_expert_delta || !same_pid_quiet;
                let baseline_drift = i128::from(worker_baseline) - i128::from(witness.admitted_free_bytes);
                if baseline_drift_enforced {
                    if baseline_drift > bound {
                        violations.push(format!(
                            "{name} pre-media worker baseline ({worker_baseline}) exceeds admitted_free_bytes ({}) beyond bound {bound} (drift={baseline_drift}, same_pid_quiet={same_pid_quiet})",
                            witness.admitted_free_bytes
                        ));
                    } else if baseline_drift < -bound {
                        violations.push(format!(
                            "{name} pre-media worker baseline ({worker_baseline}) dropped below admitted_free_bytes ({}) beyond bound {bound} (drift={baseline_drift}, same_pid_quiet={same_pid_quiet})",
                            witness.admitted_free_bytes
                        ));
                    }
                }
                if enforce_expert_delta && delta_vs_measured.abs() > bound {
                    violations.push(format!(
                        "{name} launch-relative expert delta ({delta_vs_measured}) exceeds bound {bound}"
                    ));
                }
                qualified_sparks.push(SparkRankQualification {
                    rank,
                    session_id: witness.session_id,
                    post_media: false,
                    interval1_media_consumed_bytes: None,
                    interval1_planned_vision_bytes: None,
                    interval1_planned_sidecar_bytes: None,
                    interval1_effective_expert_free_bytes: None,
                    interval2_baseline_drift_bytes: baseline_drift,
                    interval2_baseline_drift_enforced: baseline_drift_enforced,
                    preweight_to_baseline_device_delta_bytes: pw_device_delta,
                    preweight_to_baseline_pinned_delta_bytes: pw_pinned_delta,
                    preweight_to_baseline_rss_delta_bytes: pw_rss_delta,
                    interval2_expert_delta_bytes: delta_vs_measured,
                    interval2_expert_delta_enforced: enforce_expert_delta,
                });
            } else {
                // Selected PostMediaPreweight rank (media, sidecar, or both: RFC I1 two-interval contract).
                if witness.phase != "post_media_preweight" {
                    violations.push(format!(
                        "{name} is a selected media/sidecar rank, but witness reported phase {:?} (expected post_media_preweight)",
                        witness.phase
                    ));
                }
                let pre_media = match witness.pre_media_free_bytes {
                    Some(v) => Some(v),
                    None => {
                        violations.push(format!("{name} post-media witness missing pre_media_free_bytes"));
                        None
                    }
                };
                let (planned_vision, planned_native, planned_blas, planned_driver_page_tables) = if is_media {
                    let pv = match witness.planned_vision_bytes {
                        Some(v) => Some(v),
                        None => {
                            violations.push(format!("{name} post-media witness missing planned_vision_bytes"));
                            None
                        }
                    };
                    let pn = match witness.planned_native_ledger_bytes {
                        Some(v) => Some(v),
                        None => {
                            violations.push(format!("{name} post-media witness missing planned_native_ledger_bytes"));
                            None
                        }
                    };
                    let pb = match witness.planned_blas_bytes {
                        Some(v) => Some(v),
                        None => {
                            violations.push(format!("{name} post-media witness missing planned_blas_bytes"));
                            None
                        }
                    };
                    let pd = match witness.planned_vision_driver_page_tables_bytes {
                        Some(v) => Some(v),
                        None => {
                            violations.push(format!("{name} post-media witness missing planned_vision_driver_page_tables_bytes"));
                            None
                        }
                    };
                    (pv, pn, pb, pd)
                } else {
                    if witness.planned_vision_bytes.is_some()
                        || witness.planned_native_ledger_bytes.is_some()
                        || witness.planned_blas_bytes.is_some()
                        || witness.planned_vision_driver_page_tables_bytes.is_some()
                    {
                        violations.push(format!("{name} sidecar-only rank carries unexpected vision witness fields"));
                    }
                    (Some(0), Some(0), Some(0), Some(0))
                };
                let (planned_sidecar, planned_sidecar_native, planned_sidecar_blas) = if is_sidecar {
                    let ps = match witness.planned_sidecar_bytes {
                        Some(v) => Some(v),
                        None => {
                            violations.push(format!("{name} post-sidecar witness missing planned_sidecar_bytes"));
                            None
                        }
                    };
                    let psn = match witness.planned_sidecar_native_ledger_bytes {
                        Some(v) => Some(v),
                        None => {
                            violations.push(format!("{name} post-sidecar witness missing planned_sidecar_native_ledger_bytes"));
                            None
                        }
                    };
                    let psb = match witness.planned_sidecar_blas_bytes {
                        Some(v) => Some(v),
                        None => {
                            violations.push(format!("{name} post-sidecar witness missing planned_sidecar_blas_bytes"));
                            None
                        }
                    };
                    (ps, psn, psb)
                } else {
                    if witness.planned_sidecar_bytes.is_some()
                        || witness.planned_sidecar_native_ledger_bytes.is_some()
                        || witness.planned_sidecar_blas_bytes.is_some()
                    {
                        violations.push(format!("{name} media-only rank carries unexpected sidecar witness fields"));
                    }
                    (Some(0), Some(0), Some(0))
                };
                let post_media = witness.sampled_free_bytes;
                let baseline_drift = i128::from(worker_baseline) - i128::from(post_media);
                let (
                    Some(pre_media),
                    Some(planned_vision),
                    Some(planned_native),
                    Some(planned_blas),
                    Some(planned_driver_page_tables),
                    Some(planned_sidecar),
                    Some(planned_sidecar_native),
                    Some(planned_sidecar_blas),
                ) = (
                    pre_media,
                    planned_vision,
                    planned_native,
                    planned_blas,
                    planned_driver_page_tables,
                    planned_sidecar,
                    planned_sidecar_native,
                    planned_sidecar_blas,
                )
                else {
                    qualified_sparks.push(SparkRankQualification {
                        rank,
                        session_id: witness.session_id,
                        post_media: true,
                        interval1_media_consumed_bytes: None,
                        interval1_planned_vision_bytes: is_media.then_some(planned_vision).flatten(),
                        interval1_planned_sidecar_bytes: is_sidecar.then_some(planned_sidecar).flatten(),
                        interval1_effective_expert_free_bytes: None,
                        interval2_baseline_drift_bytes: baseline_drift,
                        interval2_baseline_drift_enforced: false,
                        preweight_to_baseline_device_delta_bytes: pw_device_delta,
                        preweight_to_baseline_pinned_delta_bytes: pw_pinned_delta,
                        preweight_to_baseline_rss_delta_bytes: pw_rss_delta,
                        interval2_expert_delta_bytes: delta_vs_measured,
                        interval2_expert_delta_enforced: enforce_expert_delta,
                    });
                    continue;
                };

                if !(witness.physical_bytes > 0
                    && pre_media > 0
                    && pre_media < witness.physical_bytes
                    && post_media > 0
                    && post_media < witness.physical_bytes)
                {
                    violations.push(format!(
                        "{name} post-media witness bounds invalid (pre={pre_media}, post={post_media}, physical={})",
                        witness.physical_bytes
                    ));
                }
                if is_media
                    && !(planned_vision > 0
                        && planned_native > 0
                        && planned_blas > 0
                        && planned_driver_page_tables > 0
                        && planned_native
                            .checked_add(planned_blas)
                            .and_then(|s| s.checked_add(planned_driver_page_tables))
                            == Some(planned_vision))
                {
                    violations.push(format!(
                        "{name} post-media planned owners invalid (native={planned_native}, blas={planned_blas}, driver_page_tables={planned_driver_page_tables}, total={planned_vision})"
                    ));
                }
                if is_sidecar
                    && !(planned_sidecar > 0
                        && planned_sidecar_native > 0
                        && planned_sidecar_native
                            .checked_add(planned_sidecar_blas)
                            .is_some_and(|min_tot| planned_sidecar >= min_tot))
                {
                    violations.push(format!(
                        "{name} post-sidecar planned owners invalid (native={planned_sidecar_native}, blas={planned_sidecar_blas}, total={planned_sidecar})"
                    ));
                }
                let total_planned_native = planned_native.saturating_add(planned_sidecar_native);
                let total_planned = planned_vision.saturating_add(planned_sidecar);
                if witness.media_reserved_bytes < total_planned_native || witness.media_reserved_bytes > total_planned {
                    violations.push(format!(
                        "{name} media_reserved_bytes ({}) outside planned media/sidecar owner envelope [{total_planned_native}, {total_planned}]",
                        witness.media_reserved_bytes
                    ));
                }

                // Interval 1: pre-media -> post-media/sidecar owners + exact admission reconciliation.
                // Sidecars are NOT charged by primary family solvers, so `admitted_free_bytes`
                // deducts `planned_sidecar` from `pre_media` and adds back only `planned_vision`.
                match pre_media.checked_sub(planned_sidecar) {
                    Some(pre_after_sidecar) => {
                        let expected_admitted =
                            pre_after_sidecar.min(post_media.saturating_add(planned_vision));
                        if witness.admitted_free_bytes != expected_admitted {
                            violations.push(format!(
                                "{name} Interval 1 admitted_free_bytes ({}) differs from min(pre_media-M_sidecar={pre_after_sidecar}, post_media+M_vision={})",
                                witness.admitted_free_bytes,
                                post_media.saturating_add(planned_vision)
                            ));
                        }
                    }
                    None => {
                        violations.push(format!(
                            "{name} Interval 1 pre_media ({pre_media}) smaller than planned_sidecar ({planned_sidecar})"
                        ));
                    }
                }
                let effective_expert_free = match witness.admitted_free_bytes.checked_sub(planned_vision) {
                    Some(eff) => {
                        if eff > pre_media.saturating_sub(total_planned) || eff > post_media {
                            violations.push(format!(
                                "{name} Interval 1 effective expert free ({eff}) violates pre/post bounds"
                            ));
                        }
                        Some(eff)
                    }
                    None => {
                        violations.push(format!(
                            "{name} Interval 1 admitted_free_bytes ({}) smaller than planned_vision ({planned_vision})",
                            witness.admitted_free_bytes
                        ));
                        None
                    }
                };
                let media_consumed = i128::from(pre_media) - i128::from(post_media);
                if media_consumed > i128::from(total_planned) + bound {
                    violations.push(format!(
                        "{name} Interval 1 observed media/sidecar consumption ({media_consumed}) exceeds planned ({total_planned}) + bound ({bound})"
                    ));
                }
                if media_consumed < i128::from(witness.media_reserved_bytes) - bound {
                    violations.push(format!(
                        "{name} Interval 1 observed media/sidecar consumption ({media_consumed}) falls short of reported media_reserved_bytes ({}) beyond bound ({bound})",
                        witness.media_reserved_bytes
                    ));
                }

                // Interval 2: post-media worker baseline -> ready (like phase to like phase; NEVER compare against pre-media ceiling).
                if worker_baseline == 0 || worker_baseline >= witness.physical_bytes {
                    violations.push(format!(
                        "{name} Interval 2 worker post-media baseline ({worker_baseline}) out of physical bounds (0, {})",
                        witness.physical_bytes
                    ));
                }
                if witness.physical_bytes.saturating_sub(worker_baseline) < witness.media_reserved_bytes {
                    violations.push(format!(
                        "{name} Interval 2 worker post-media baseline ({worker_baseline}) leaves less occupied physical memory ({}) than retained media_reserved_bytes ({})",
                        witness.physical_bytes.saturating_sub(worker_baseline),
                        witness.media_reserved_bytes
                    ));
                }
                // Even when `same_pid_quiet` attributes GB10 host-wide `MemAvailable` shift to
                // external processes while `#1568` is unresolved, a post-media worker baseline
                // that collides with the pre-media / `F_admit` envelope ALWAYS fails closed as
                // phase confusion. On sidecar-only ranks (`!is_media`), `admitted_free_bytes <= post_media`,
                // so the pre-media ceiling is `pre_media` directly.
                let baseline_drift_enforced = enforce_expert_delta || !same_pid_quiet;
                let phase_confusion_ceiling = if is_media { witness.admitted_free_bytes } else { pre_media };
                let post_media_phase_confused = baseline_drift > bound
                    && i128::from(worker_baseline) >= i128::from(phase_confusion_ceiling) - bound;
                if post_media_phase_confused {
                    violations.push(format!(
                        "{name} Interval 2 worker post-media baseline ({worker_baseline}) collides with pre-media ceiling ({phase_confusion_ceiling}) instead of witness post_media_free ({post_media}) (drift={baseline_drift}, bound={bound}, same_pid_quiet={same_pid_quiet})"
                    ));
                } else if baseline_drift_enforced {
                    if baseline_drift > bound {
                        violations.push(format!(
                            "{name} Interval 2 worker post-media baseline ({worker_baseline}) exceeds witness post_media_free ({post_media}) beyond bound {bound} (drift={baseline_drift}, same_pid_quiet={same_pid_quiet})"
                        ));
                    } else if baseline_drift < -bound {
                        violations.push(format!(
                            "{name} Interval 2 worker post-media baseline ({worker_baseline}) dropped below witness post_media_free ({post_media}) beyond bound {bound} (drift={baseline_drift}, same_pid_quiet={same_pid_quiet})"
                        ));
                    }
                }
                if enforce_expert_delta && delta_vs_measured.abs() > bound {
                    violations.push(format!(
                        "{name} Interval 2 launch-relative expert delta ({delta_vs_measured}) exceeds bound {bound}"
                    ));
                }
                if let Some(abs_used) = row["absolute_allocatable_used_bytes"].as_u64() {
                    if abs_used < witness.media_reserved_bytes {
                        violations.push(format!(
                            "{name} ready absolute_allocatable_used_bytes ({abs_used}) dropped below retained media_reserved_bytes ({})",
                            witness.media_reserved_bytes
                        ));
                    }
                }

                qualified_sparks.push(SparkRankQualification {
                    rank,
                    session_id: witness.session_id,
                    post_media: true,
                    interval1_media_consumed_bytes: Some(media_consumed),
                    interval1_planned_vision_bytes: is_media.then_some(planned_vision),
                    interval1_planned_sidecar_bytes: is_sidecar.then_some(planned_sidecar),
                    interval1_effective_expert_free_bytes: effective_expert_free,
                    interval2_baseline_drift_bytes: baseline_drift,
                    interval2_baseline_drift_enforced: baseline_drift_enforced,
                    preweight_to_baseline_device_delta_bytes: pw_device_delta,
                    preweight_to_baseline_pinned_delta_bytes: pw_pinned_delta,
                    preweight_to_baseline_rss_delta_bytes: pw_rss_delta,
                    interval2_expert_delta_bytes: delta_vs_measured,
                    interval2_expert_delta_enforced: enforce_expert_delta,
                });
            }
        }
    } else {
        violations.push("missing spark0 row in stage ready".into());
    }

    let report = QualificationReport {
        passed: violations.is_empty(),
        violations,
        spark_bound_bytes,
        require_first_request: expected.require_first_request,
        rtx_ready_deltas,
        rtx_first_request_deltas,
        spark_ranks: qualified_sparks,
    };
    if report.passed {
        Ok(report)
    } else {
        Err(anyhow::Error::new(QualificationFailure(report)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rtx_rows_publish_measured_owner_rows_for_their_physical_device() {
        use memory_ledger::{AllocationRecord, Key, MemoryKind};
        let record = |device: i32, space: Space, owner: Option<&'static str>, bytes: usize, address: usize| AllocationRecord {
            address, bytes, endpoint: None,
            key: Key { space, device, tag: memory_ledger::tag(MemoryKind::Kv, "hy4_flash/bms-staging"),
                scope: "kv", owner, tensor: None, format: None },
        };
        let open = cuteafd_core::KV_BMS_STAGING_OWNER;
        let seals = cuteafd_core::KV_BMS_SEAL_LIST_OWNER;
        let records = [record(1, Space::Device, Some(open), 4096, 1), record(1, Space::Device, Some(open), 1024, 2),
            record(1, Space::Device, Some(seals), 80, 3), record(1, Space::Device, None, 1 << 20, 4),
            record(1, Space::Pinned, Some(seals), 80, 5), record(0, Space::Device, Some(open), 9, 6)];
        assert_eq!(ledger_owner_rows(&records, 1), vec![
            json!({"owner": open, "bytes": 5120, "allocations": 2}),
            json!({"owner": seals, "bytes": 80, "allocations": 1})]);
        assert!(ledger_owner_rows(&records, 7).is_empty());
        let mut value = json!({"stage": "ready", "devices": [
            {"device": "rtx0", "provenance": {"device_sample": {"device": 1}}},
            {"device": "spark0", "provenance": {}}]});
        attach_owner_ledgers(&mut value, |device| ledger_owner_rows(&records, device));
        assert_eq!(value["devices"][0]["allocations"][0]["owner"], open);
        assert_eq!(value["devices"][0]["allocations"][1]["bytes"], 80);
        assert!(value["devices"][1].get("allocations").is_none());
    }
    #[test]
    fn qwen4_moe_ready_reconciles_named_preweight_occupancy_once() {
        use cuteafd_core::memory_layout::{Basis, Category, Item};
        use cuteafd_core::memory_policy::{DeviceKind, DeviceBreakdown, MemoryPolicy};
        // Fixed accounting arithmetic, not a model/GPU reference:
        // 100 already resident at the sample, plus 400 weights, 100 KV, 20 workspace.
        let items = vec![
            Item::new(Category::Runtime,
                cuteafd_loader_placement::placement::sampled_baseline::source("Qwen4 MoE context and selected modules"), "", 100,
                Basis::Calibrated),
            Item::new(Category::Weights, "arena", "", 400, Basis::Exact),
            Item::new(Category::Kv, "pool", "", 100, Basis::Exact),
            Item::new(Category::Workspace, "step", "", 20, Basis::Exact),
        ];
        let owners = MemoryPolicy::default().scoped(|| cuteafd_loader_placement::placement::reserve::breakdown(
            "rtx0", DeviceKind::Gpu, 1000, cuteafd_core::memory_policy::DEFAULT_MEMORY_PADDING, &items));
        assert_eq!(owners.reserve.iter().filter(|r| r.name == "sampled baseline").map(|r| r.bytes).sum::<u64>(), 100);
        let inputs = json!({"memory_reconciliation_provenance":{"family":"qwen4_moe",
            "devices":[{"device":3}]}, "device.rtx0": owners});
        let run = |free: Option<usize>| capture_with("ready", &inputs, &BTreeMap::new(), &|device| {
            assert_eq!(device, 3);
            Ok(free.map(|free| (free, 1000, 50)))
        }, &|_, _| None).unwrap()["devices"][0].clone();
        let exact = run(Some(330));
        assert_eq!(exact["charged_bytes"], 620);
        assert_eq!(exact["measured_bytes"], 620);
        assert_eq!(exact["delta_vs_measured"], 0);
        assert_eq!(run(Some(329))["delta_vs_measured"], 1);
        assert!(run(None)["delta_vs_measured"].is_null());
        let _: DeviceBreakdown = serde_json::from_value(inputs["device.rtx0"].clone()).unwrap();
    }

    #[test]
    fn ernie_allocating_layout_uses_physical_ranks_and_distinguishes_unknown_spark_samples() {
        use cuteafd_core::{memory_layout::{Basis, Category, DeviceKind, DeviceLayout, Item, ItemLifetime},
            memory_policy::{DeviceBreakdown, MemoryPolicy}};
        // Fixed accounting inputs, not a checkpoint or hardware reference.
        let gpu = |index| DeviceLayout { kind: DeviceKind::Rtx, index,
            capacity_bytes: 1000, worker_budget_bytes: 0, kv_tokens: 256, items: vec![
                Item::new(Category::Weights, "target", "", 500, Basis::Exact),
                Item::new(Category::Kv, "pool", "", 100, Basis::Exact),
                Item::new(Category::Runtime, "retained host mapping page tables", "", 20, Basis::Calibrated),
                Item::new(Category::Runtime, "allocation granularity", "", 30, Basis::Calibrated),
                Item::new(Category::Runtime, "graph growth", "", 200, Basis::Calibrated)
                    .with_lifetime(ItemLifetime::PostReadyReserve),
                Item::new(Category::Reserved, "release padding", "", 50, Basis::Formula)
                    .with_lifetime(ItemLifetime::PostReadyReserve),
            ] };
        let spark = DeviceLayout { kind: DeviceKind::Spark, index: 0,
            capacity_bytes: 1000, worker_budget_bytes: 1000, kv_tokens: 0,
            items: vec![Item::new(Category::Experts, "resident", "", 500, Basis::Exact)] };
        let devices = [gpu(0), gpu(1), spark];
        let policy = MemoryPolicy::default();
        let provenance = json!({"schema_version": 1, "family": "ernie55_flash",
            "devices": [{"device": 3, "total_bytes": 1100}, {"device": 1, "total_bytes": 1100}],
            "spark_world": 1});
        let inputs = super::super::allocating_layout_inputs(&devices, provenance, &policy);
        for device in &devices {
            let owners: DeviceBreakdown = serde_json::from_value(inputs[format!("device.{}", device.name())].clone()).unwrap();
            assert_eq!(owners.weights_bytes + owners.workspace_bytes + owners.kv_bytes + owners.other_bytes
                + owners.reserve_bytes(), device.used_bytes());
        }
        let aggregate: DeviceBreakdown = serde_json::from_value(inputs["device.rtx0"].clone()).unwrap();
        assert_eq!(aggregate.reserve.iter().filter(|r| r.name == "graph reserve").count(), 1);
        assert!(!aggregate.reserve.iter().any(|r| r.name == "graph growth"));
        assert!(aggregate.reserve.iter().any(|r| r.name == "retained host mapping page tables" && r.bytes == 20));
        assert!(aggregate.reserve.iter().any(|r| r.name == "allocation granularity" && r.bytes == 30));
        let domains = inputs["memory_dashboard_plan"]["domains"].as_array().unwrap();
        assert_eq!(domains.len(), 3);
        assert_eq!(domains[0]["budget"]["headroom"], 0);
        assert_eq!(domains[0]["items"].as_array().unwrap().len(), devices[0].items.len());
        for stage in ["ready", "first_request"] {
            let sampled = std::cell::RefCell::new(Vec::new());
            let result = capture_with(stage, &inputs, &BTreeMap::new(), &|physical| {
                sampled.borrow_mut().push(physical);
                Ok((physical == 3).then_some((350, 1100, 50)))
            }, &|physical, sample| {
                assert_eq!(sample.is_some(), physical == 3);
                (physical == 3).then_some((50, 80))
            }).unwrap();
            assert_eq!(sampled.into_inner(), [3, 1]);
            assert_eq!(result["stage"], stage);
            let rows = result["devices"].as_array().unwrap();
            assert_eq!(rows.len(), 3);
            let rank0 = rows.iter().find(|row| row["device"] == "rtx0").unwrap();
            assert_eq!(rank0["measured_bytes"], 700);
            assert_eq!(rank0["padding_bytes"], 50);
            assert_eq!(rank0["charged_bytes"], 850);
            assert_eq!(rank0["graph_reserve_bytes"], 200);
            assert_eq!(rank0["graph_arena_bytes"], 50);
            assert_eq!(rank0["delta_vs_measured"], 0);
            let rank1 = rows.iter().find(|row| row["device"] == "rtx1").unwrap();
            assert!(rank1["measured_bytes"].is_null() && rank1["graph_arena_bytes"].is_null());
            let spark = rows.iter().find(|row| row["device"] == "spark0").unwrap();
            assert!(spark["measured_bytes"].is_null() && spark["charged_bytes"].is_null());
            assert!(spark["unavailable_reason"].is_string());
            let planner = &spark["provenance"]["planner"];
            if stage == "ready" {
                assert_eq!(planner["admitted"], inputs["device.spark0"]);
                assert_eq!(planner["growth_domain"], domains[2]);
                assert_eq!(planner.get("growth_domain_unavailable_reason"), Some(&Value::Null));
            } else {
                assert!(planner.is_null());
            }
        }
        let mut other_phase = domains[2].clone();
        other_phase["phase"] = "Load".into();
        let mut no_items = domains[2].clone();
        no_items.as_object_mut().unwrap().remove("items");
        for (candidates, reason) in [
            (json!([]), "missing_domain"),
            (json!([other_phase, domains[2]]), "ambiguous_domain"),
            (json!([other_phase]), "non_growth_phase"),
            (json!([no_items]), "missing_itemization"),
        ] {
            let mut changed = inputs.clone();
            changed["memory_dashboard_plan"]["domains"] = candidates;
            let result = capture_with("ready", &changed, &BTreeMap::new(), &|_| Ok(None), &|_, _| None).unwrap();
            let spark = result["devices"].as_array().unwrap().iter().find(|row| row["device"] == "spark0").unwrap();
            let planner = &spark["provenance"]["planner"];
            assert_eq!(planner["admitted"], inputs["device.spark0"]);
            assert_eq!(planner.get("growth_domain"), Some(&Value::Null));
            assert_eq!(planner["growth_domain_unavailable_reason"], reason);
        }
    }

    /// No registered device identity means there is no physical sample to take.
    #[test]
    fn a_family_that_publishes_no_provenance_has_no_sample() {
        assert!(admitted_devices(&json!({"device.rtx0": {"device": "rtx0"}})).is_none());
        assert!(admitted_devices(&json!({"memory_reconciliation_provenance": {"family": "step5"}})).is_none());
        assert_eq!(admitted_devices(&json!({"memory_reconciliation_provenance": {"devices": [{"device": 0}]}}))
            .map(|devices| devices.len()), Some(1));
    }

    #[test]
    fn muse_ready_and_first_request_resolve_physical_device_samples() {
        let device = cuteafd_core::RuntimeSample { device: 3, total_bytes: 1000,
            free_bytes: 250, context_bytes: 100, module_bytes: 0, sms: 96,
            arch: "sm_120".into(), driver: "test".into() };
        let owners = cuteafd_core::memory_policy::DeviceBreakdown { device: "rtx0".into(),
            cap_bytes: 1000, weights_bytes: 600, workspace_bytes: 100, kv_bytes: 0,
            other_bytes: 0, reserve_overridden: false,
            reserve: vec![cuteafd_core::memory_policy::ReserveComponent {
                name: "graph reserve".into(), bytes: 100 }] };
        let mut inputs = json!({"memory_reconciliation_provenance": {
            "family": "muse_spark", "devices": [device]}, "device.rtx0": owners});
        for stage in ["ready", "first_request"] {
            let result = capture_with(stage, &inputs, &BTreeMap::new(), &|physical| {
                assert_eq!(physical, 3);
                Ok(Some((150, 1000, 100)))
            }, &|physical, sample| { assert_eq!(physical, 3); assert!(sample.is_some()); Some((50, 50)) }).unwrap();
            assert_eq!(result["stage"], stage);
            let row = &result["devices"][0];
            assert_eq!(row["measured_bytes"], 750);
            assert_eq!(row["graph_arena_high_water_bytes"], 50);
            assert_eq!(row["graph_reserve_slack"], 50);
            assert_eq!(row["delta_vs_measured"], 0);
            assert_eq!(row["beyond_half_padding"], false);
            assert!(row["unavailable_reason"].is_null());
        }
        // The old bare integer inventory must not fabricate a physical sample.
        inputs["memory_reconciliation_provenance"]["devices"] = json!([3]);
        let missing = capture_with("ready", &inputs, &BTreeMap::new(),
            &|_| panic!("malformed identity cannot sample CUDA"), &|_, _| None).unwrap();
        assert!(missing["devices"][0]["measured_bytes"].is_null());
        assert!(missing["devices"][0]["delta_vs_measured"].is_null());
    }

    #[test]
    fn spark_launch_relative_measurement_cancels_preexisting_occupancy_and_preserves_nulls() {
        let owners = cuteafd_core::memory_policy::DeviceBreakdown { device: "spark0".into(),
            cap_bytes: 100_000, weights_bytes: 600, workspace_bytes: 150, kv_bytes: 0,
            other_bytes: 0, reserve_overridden: false, reserve: vec![] };
        // 80,000 bytes of unrelated occupancy predate this launch. Only 700
        // newly consumed bytes match retained owners; 50 ring bytes come later.
        let mut worker = json!({"owners": owners, "owner_ledger": {"mapped_ring_bytes": 50},
            "admission_sample": {"total_bytes": 100_000, "free_bytes": 19_300},
            "physical_sample": {"cuda_used_bytes": 95_000,
                "baseline_allocatable_free_bytes": 20_000,
                "after_expert_modules_allocatable_free_bytes": 20_000,
                "endpoint_rings_allocated": false}});
        let sample = spark_row("spark0", 0, "ready", Some(&worker), &owners, &json!({}), None);
        assert_eq!(sample["raw_used_bytes"], 95_000);
        assert_eq!(sample["absolute_allocatable_used_bytes"], 80_700);
        assert_eq!(sample["measured_bytes"], 700);
        assert_eq!(sample["pre_module_allocatable_drop_bytes"], 700);
        assert_eq!(sample["charged_bytes"], 700);
        assert_eq!(sample["admitted_future_ring_bytes"], 50);
        assert_eq!(sample["delta_vs_measured"], 0);
        assert!(sample["beyond_half_padding"].is_null());
        assert_eq!(sample["drift_flag_eligible"], false);
        assert!(sample["drift_flag_unavailable_reason"].as_str().unwrap().contains("#1568"));
        worker["admission_sample"]["free_bytes"] = json!(18_000);
        let unresolved = spark_row("spark0", 0, "ready", Some(&worker), &owners, &json!({}), None);
        assert_eq!(unresolved["delta_vs_measured"], 1_300);
        assert!(unresolved["beyond_half_padding"].is_null());
        assert_eq!(unresolved["drift_flag_eligible"], false);
        worker["admission_sample"]["free_bytes"] = json!(20_100);
        let reclaimed = spark_row("spark0", 0, "ready", Some(&worker), &owners, &json!({}), None);
        assert_eq!(reclaimed["measured_bytes"], -100);
        worker["physical_sample"]["after_expert_modules_allocatable_free_bytes"] = Value::Null;
        let missing_post_module = spark_row("spark0", 0, "ready", Some(&worker), &owners, &json!({}), None);
        assert!(missing_post_module["measured_bytes"].is_null());
        assert!(missing_post_module["delta_vs_measured"].is_null());
        assert!(missing_post_module["beyond_half_padding"].is_null());
        assert_eq!(missing_post_module["pre_module_allocatable_drop_bytes"], -100);
        assert!(missing_post_module["unavailable_reason"].as_str().unwrap().contains("post-module"));
        worker["physical_sample"]["baseline_allocatable_free_bytes"] = Value::Null;
        let missing = spark_row("spark0", 0, "ready", Some(&worker), &owners, &json!({}), None);
        assert!(missing["measured_bytes"].is_null());
        assert!(missing["delta_vs_measured"].is_null());
        assert!(missing["beyond_half_padding"].is_null());
        assert!(missing["pre_module_allocatable_drop_bytes"].is_null());
        assert!(missing["unavailable_reason"].as_str().unwrap().contains("pre-weight"));
        let post = spark_row("spark0", 0, "first_request", Some(&worker), &owners, &json!({}), None);
        assert!(post["raw_used_bytes"].is_null());
        assert!(post["absolute_allocatable_used_bytes"].is_null());
        assert!(post["delta_vs_measured"].is_null());
        assert!(post["unavailable_reason"].as_str().unwrap().contains("#1631"));
        let no_ledger = spark_row("spark0", 0, "ready", None, &owners, &json!({}), None);
        assert!(no_ledger["charged_bytes"].is_null());
    }

    #[test]
    fn observer_context_is_excluded_once_from_both_deltas_and_raw_sample_is_retained() {
        let owners = cuteafd_core::memory_policy::DeviceBreakdown { device: "rtx0".into(), cap_bytes: 900,
            weights_bytes: 600, workspace_bytes: 100, kv_bytes: 0, other_bytes: 0,
            reserve_overridden: false, reserve: vec![cuteafd_core::memory_policy::ReserveComponent {
                name: "graph reserve".into(), bytes: 100 }] };
        let sample = observed_row("rtx0", Some((150, 1000, 100)), &owners, Some((50, 50)), json!({}), None);
        assert_eq!(sample["raw_used_bytes"], 850);
        assert_eq!(sample["observer_bytes"], 100);
        assert_eq!(sample["measured_bytes"], 750);
        assert_eq!(sample["delta_vs_admitted"], -50);
        assert_eq!(sample["delta_vs_measured"], 0);
        assert_eq!(sample["observer_provenance"]["present"], true);
        let production = observed_row("rtx0", Some((250, 1000, 0)), &owners, Some((50, 50)), json!({}), None);
        assert_eq!(production["measured_bytes"], sample["measured_bytes"]);
        assert_eq!(production["delta_vs_measured"], 0);
        let missing = observed_row("rtx0", None, &owners, Some((50, 50)), json!({}), Some("no sample"));
        assert!(missing["measured_bytes"].is_null());
        assert!(missing["observer_bytes"].is_null());
        assert!(missing["delta_vs_measured"].is_null());
    }

    #[test]
    fn portable_table_slack_keeps_admission_and_unrelated_drift() {
        use cuteafd_core::memory_policy::{DeviceBreakdown, ReserveComponent};
        let owners = DeviceBreakdown { device: "rtx0".into(), cap_bytes: 900,
            weights_bytes: 600, workspace_bytes: 100, kv_bytes: 0, other_bytes: 0,
            reserve_overridden: false, reserve: vec![
                ReserveComponent { name: "graph reserve".into(), bytes: 100 },
                ReserveComponent { name: cuteafd_core::memory_layout::DRIVER_PAGE_TABLES_GROUP.into(), bytes: 20 },
            ] };
        let sample = |pins| row_with_arena("rtx0", Some(753), &owners, Some((50, 80)), pins, json!({}), None);
        let observed = sample(Some(2));
        assert_eq!(observed["charged_bytes"], 820);
        assert_eq!(observed["delta_vs_admitted"], -67);
        assert_eq!(observed["graph_reserve_slack"], 50);
        assert_eq!(observed["driver_page_table_slack"], 20);
        assert_eq!(observed["delta_vs_measured"], 3);
        assert_eq!(sample(None)["delta_vs_measured"], -17);
    }

    #[test]
    fn graph_slack_uses_the_current_level_and_still_publishes_the_high_water() {
        let owners = cuteafd_core::memory_policy::DeviceBreakdown { device: "rtx0".into(), cap_bytes: 900,
            weights_bytes: 600, workspace_bytes: 100, kv_bytes: 0, other_bytes: 0,
            reserve_overridden: false, reserve: vec![cuteafd_core::memory_policy::ReserveComponent {
                name: "graph reserve".into(), bytes: 100 }] };
        let sample = row_with_arena("rtx0", Some(100), &owners, Some((50, 80)), None, json!({}), None);
        assert_eq!(sample["graph_arena_bytes"], 50);
        assert_eq!(sample["graph_arena_high_water_bytes"], 80);
        assert_eq!(sample["graph_reserve_slack"], 50);
        assert_eq!(sample["delta_vs_admitted"], -700);
        assert_eq!(sample["delta_vs_measured"], -650);
        // A controller that never sampled reports the high-water as both.
        let fallback = row("rtx0", Some(100), &owners, Some(80), json!({}), None);
        assert_eq!(fallback["graph_arena_bytes"], 80);
        assert_eq!(fallback["graph_reserve_slack"], 20);
    }

    #[test]
    fn spark_reconciled_owners_include_uma_backings_without_detail_aliases() {
        use cuteafd_core::{ModelAdmissionResponse, RuntimeSample, SparkRuntimeInventory};
        use cuteafd_core::expert_geometry::{SparkAllocationTerm, SparkRuntimeDetail};
        let term = |space: &str, bytes| SparkAllocationTerm { space: space.into(), scope: "test".into(),
            tensor: None, format: None, bytes, allocations: 1, method: "fixture".into() };
        let report = ModelAdmissionResponse { rank: 2, resident_bytes: 100, slices: vec![],
            runtime: SparkRuntimeInventory { sample: RuntimeSample { device: 0,
                total_bytes: 1000, free_bytes: 500, context_bytes: 123, module_bytes: 0,
                sms: 48, arch: "sm_121".into(), driver: "test".into() },
                workspace_bytes: 20, pinned_workspace_bytes: 3,
                detail: SparkRuntimeDetail { allocations: vec![term("device", 120), term("pinned", 3),
                    term("host", 7)], ..Default::default() } },
            mapped_ring_bytes: 11, host_exchange_bytes: 13, row_indices_bytes: 17,
            remote_engram: cuteafd_core::RemoteEngramAdmissionOutcome::NotRequested };
        let owners = spark_owners(&report);
        let expected_page_tables = cuteafd_core::memory_layout::spark_arena_driver_overhead_bytes(100);
        assert_eq!(owners.device, "spark2");
        assert_eq!(owners.weights_bytes, 100);
        assert_eq!(owners.workspace_bytes, 71);
        assert_eq!(owners.other_bytes, 0);
        assert_eq!(owners.reserve, vec![cuteafd_core::memory_policy::ReserveComponent {
            name: cuteafd_core::memory_layout::DRIVER_PAGE_TABLES_GROUP.into(),
            bytes: expected_page_tables,
        }]);
        let sample = row("spark2", Some(i128::from(170 + expected_page_tables)), &owners, None, json!({}), None);
        assert_eq!(sample["charged_bytes"], 171 + expected_page_tables);
        assert_eq!(sample["delta_vs_measured"], -1);
        // A receipt taken while the startup reply-ref arena is pinned: the arena is released
        // once read, so the steady owners are unchanged; a resident pinned owner still counts.
        let mut referenced = report.clone();
        let mut arena = term("pinned", 400);
        arena.scope = cuteafd_core::remote_arena::OWNER_REMOTE_ARENA_REPLY_REF.into();
        referenced.runtime.pinned_workspace_bytes += 400;
        referenced.runtime.detail.allocations.push(arena);
        assert_eq!(spark_owners(&referenced).workspace_bytes, 71);
        referenced.runtime.pinned_workspace_bytes += 5;
        assert_eq!(spark_owners(&referenced).workspace_bytes, 76);
    }

    #[test]
    fn mimo_admission_publishes_one_canonical_graph_owner_per_device() {
        use cuteafd_core::memory_layout::{Basis, Item};
        use cuteafd_core::memory_policy::{DeviceBreakdown, DeviceKind};
        use cuteafd_loader_mimo_v2::{families::mimo_v2::decode_graph::graph_layout, families::mimo_v2::MimoV2Config};
        use cuteafd_loader_mimo_v2::placement::families::mimo_v2;
        use cuteafd_loader_placement::placement::reserve;
        let admission = crate::shared::source_paths::read_family_source("mimo_v2", "admission.rs");
        assert_eq!(admission.matches("additional.extend(graph_layout.reservations(rank)?)").count(), 1);
        for config in [cuteafd_loader_placement::plan::testing::mimo_flash_config(),
            cuteafd_loader_placement::plan::testing::mimo_pro_config()] {
            let cfg = MimoV2Config::from_hf(&config).unwrap();
            for ranks in [1, 2] {
                let layout = graph_layout(&cfg, ranks, true, true).unwrap();
                for rank in 0..ranks {
                    let reservations = layout.reservations(rank).unwrap();
                    assert_eq!(reservations.len(), 1);
                    assert_eq!(reservations[0].name, "graph reserve");
                    let items: Vec<_> = reservations.iter().map(|owner| Item::new(
                        mimo_v2::reservation_category(&owner.name), mimo_v2::reservation_group(&owner.name),
                        "", owner.bytes, Basis::Formula)).collect();
                    let device = format!("rtx{rank}");
                    let owners = reserve::breakdown(&device, DeviceKind::Gpu, 96 << 30, 0, &items);
                    // log_plan publishes this serialized breakdown; capture reads the same schema.
                    let published = json!({format!("device.{device}"): owners});
                    let owners: DeviceBreakdown = serde_json::from_value(published[format!("device.{device}")].clone()).unwrap();
                    assert_eq!(owners.reserve.iter().filter(|owner| owner.name == "graph reserve").count(), 1);
                    assert!(!owners.reserve.iter().any(|owner| owner.name != "graph reserve"
                        && owner.name.to_ascii_lowercase().contains("graph")));
                    let sample = row(&device, None, &owners, Some(0), json!({}), None);
                    assert_eq!(sample["graph_reserve_bytes"], layout.reserves[rank]);
                    assert!(sample["graph_reserve_bytes"].as_u64().unwrap() > 0);
                }
            }
        }
    }


    #[test]
    fn v41_admission_owner_reaches_canonical_reconciliation_once_per_rank() {
        use cuteafd_core::memory_layout::{Basis, Category, Item, ItemLifetime};
        use cuteafd_core::memory_policy::DeviceKind;
        for ranks in [1, 2] {
            for rank in 0..ranks {
                for lanes in [1u8, 2] {
                    let owner = cuteafd_loader_deepseek::placement::families::deepseek_v41::admission::graph_allowance(ranks, rank, lanes, 64, true,
                        cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode::Auto).unwrap();
                    let items = [Item { category: Category::Runtime, group: owner.source.clone(),
                        format: String::new(), bytes: owner.bytes, basis: Basis::Calibrated,
                        lifetime: ItemLifetime::PostReadyReserve }];
                    let id = format!("rtx{rank}");
                    let owners = cuteafd_loader_placement::placement::reserve::breakdown(&id,
                        DeviceKind::Gpu, 96 << 30, 0, &items);
                    let graphs: Vec<_> = owners.reserve.iter().filter(|owner| owner.name == "graph reserve").collect();
                    assert_eq!(graphs.len(), 1);
                    assert!(graphs[0].bytes > 0);
                    assert_eq!(graphs[0].bytes, owner.bytes);
                    let measured = cuteafd_loader_placement::placement::graph_reserve::v41_working_set(ranks, rank, lanes, 64, true).unwrap();
                    let soft = cuteafd_loader_placement::placement::graph_reserve::resolve_working_set(None, None, None, rank, measured).unwrap().base_bytes;
                    let sample = row(&id, Some(i128::from(soft)), &owners, Some(soft), json!({}), None);
                    assert_eq!(sample["graph_reserve_bytes"], owner.bytes);
                    assert_eq!(sample["graph_reserve_slack"], owner.bytes - soft);
                    assert_eq!(sample["delta_vs_measured"], 0);
                }
            }
        }
    }

    #[test]
    fn graph_slack_includes_bounded_extra_charged_before_kv() {
        let policy = cuteafd_loader_placement::placement::graph_reserve::resolve(None, 0, false, 100, 20).unwrap();
        let owners = cuteafd_core::memory_policy::DeviceBreakdown { device: "rtx0".into(), cap_bytes: 1000,
            weights_bytes: 0, workspace_bytes: 0, kv_bytes: 0, other_bytes: 0, reserve_overridden: false,
            reserve: vec![cuteafd_core::memory_policy::ReserveComponent { name: "graph reserve".into(), bytes: policy.bytes }] };
        let sample = row("rtx0", Some(100), &owners, Some(100), json!({}), None);
        assert_eq!(sample["graph_reserve_bytes"], 240);
        assert_eq!(sample["graph_reserve_slack"], 140);
        assert_eq!(sample["delta_vs_measured"], 0);
    }
    #[test]
    fn signed_delta_keeps_release_padding_separate_and_preserves_missing_samples() {
        let owners = cuteafd_core::memory_policy::DeviceBreakdown { device: "rtx0".into(), cap_bytes: 1000,
            weights_bytes: 60, workspace_bytes: 10, kv_bytes: 20, other_bytes: 0, reserve_overridden: false,
            reserve: vec![cuteafd_core::memory_policy::ReserveComponent { name: "release padding".into(), bytes: 10 }] };
        let measured = row("rtx0", Some(85), &owners, None, json!({}), None);
        assert_eq!(measured["charged_bytes"], 90);
        assert_eq!(measured["padding_bytes"], 10);
        assert_eq!(measured["delta_vs_admitted"], -5);
        assert_eq!(measured["delta_vs_measured"], -5);
        assert_eq!(measured["graph_reserve_slack"], 0);
        assert_eq!(measured["beyond_half_padding"], false);
        let missing = row("spark0", None, &owners, None, json!({}), Some("no telemetry"));
        assert!(missing["delta_vs_admitted"].is_null());
        assert!(missing["delta_vs_measured"].is_null());
        assert!(missing["beyond_half_padding"].is_null());
        let mut owners = owners;
        owners.reserve.push(cuteafd_core::memory_policy::ReserveComponent {
            name: "graph reserve".into(), bytes: 100 });
        let unused = row("rtx0", Some(110), &owners, Some(20), json!({}), None);
        assert_eq!(unused["delta_vs_admitted"], -80);
        assert_eq!(unused["graph_reserve_slack"], 80);
        assert_eq!(unused["delta_vs_measured"], 0);
        assert_eq!(unused["beyond_half_padding"], false);
        let drift = row("rtx0", Some(116), &owners, Some(20), json!({}), None);
        assert_eq!(drift["delta_vs_measured"], 6);
        assert_eq!(drift["beyond_half_padding"], true);
        let unknown = row("rtx0", Some(110), &owners, None, json!({}), None);
        assert_eq!(unknown["delta_vs_admitted"], -80);
        assert!(unknown["delta_vs_measured"].is_null());
        assert!(unknown["graph_reserve_slack"].is_null());
        assert!(unknown["beyond_half_padding"].is_null());
        let exceeded = row("rtx0", Some(210), &owners, Some(120), json!({}), None);
        assert_eq!(exceeded["graph_reserve_slack"], -20);
        assert_eq!(exceeded["delta_vs_measured"], 0);
    }

    #[test]
    fn spark_owners_charges_carveout_rounding_pad_once_to_weights_never_workspace_or_other() {
        let make_report = |resident_bytes: u64, workspace_bytes: u64, carveout_pad_bytes: u64| {
            cuteafd_core::ModelAdmissionResponse {
                rank: 0,
                resident_bytes,
                slices: vec![],
                runtime: cuteafd_core::SparkRuntimeInventory {
                    detail: cuteafd_core::expert_geometry::SparkRuntimeDetail {
                        memory_reconciliation: Some(json!({
                            "carveout_bytes": 2_143_289_344u64,
                            "carveout_pad_bytes": carveout_pad_bytes,
                        })),
                        ..Default::default()
                    },
                    sample: cuteafd_core::RuntimeSample {
                        device: 0, total_bytes: 120 << 30, free_bytes: 80 << 30,
                        context_bytes: 1 << 30, module_bytes: 0, sms: 48,
                        arch: "sm_121".into(), driver: "test".into(),
                    },
                    workspace_bytes,
                    pinned_workspace_bytes: 100,
                },
                mapped_ring_bytes: 200,
                host_exchange_bytes: 300,
                row_indices_bytes: 400,
                remote_engram: cuteafd_core::RemoteEngramAdmissionOutcome::NotRequested,
            }
        };
        // Non-2 MiB arena: pad (1 MiB) is charged once to weights_bytes, never workspace or other.
        let non_aligned = spark_owners(&make_report(37_443_600_384, 5_000, 1_048_576));
        assert_eq!(non_aligned.weights_bytes, 37_444_648_960);
        assert_eq!(non_aligned.workspace_bytes, 6_000);
        assert_eq!(non_aligned.other_bytes, 0);
        assert_eq!(
            non_aligned.reserve,
            vec![cuteafd_core::memory_policy::ReserveComponent {
                name: cuteafd_core::memory_layout::DRIVER_PAGE_TABLES_GROUP.into(),
                bytes: cuteafd_core::memory_layout::spark_arena_driver_overhead_bytes(37_444_648_960),
            }]
        );

        // Pre-rounded 2 MiB-aligned arena: carveout_pad_bytes is 0 -> zero double charge.
        let aligned = spark_owners(&make_report(79_974_891_520, 5_000, 0));
        assert_eq!(aligned.weights_bytes, 79_974_891_520);
        assert_eq!(aligned.workspace_bytes, 6_000);
        assert_eq!(aligned.other_bytes, 0);
        assert_eq!(
            aligned.reserve,
            vec![cuteafd_core::memory_policy::ReserveComponent {
                name: cuteafd_core::memory_layout::DRIVER_PAGE_TABLES_GROUP.into(),
                bytes: cuteafd_core::memory_layout::spark_arena_driver_overhead_bytes(79_974_891_520),
            }]
        );

        // Empty expert rank (resident_bytes == 0) has zero driver page tables.
        let empty = spark_owners(&make_report(0, 0, 0));
        assert_eq!(empty.weights_bytes, 0);
        assert!(empty.reserve.is_empty());
        assert_eq!(empty.other_bytes, 0);
    }

    #[test]
    fn spark_row_reconciles_carveout_page_tables_and_expert_modules_to_zero_delta() -> Result<()> {
        use cuteafd_core::{ModelAdmissionResponse, RuntimeSample, SparkRuntimeInventory};
        use cuteafd_core::expert_geometry::SparkRuntimeDetail;
        use cuteafd_core::memory_layout::{spark_arena_driver_overhead_bytes, DRIVER_PAGE_TABLES_GROUP};

        let total = 130_594_156_544u64;
        let baseline_t0 = 120u64 << 30;
        let module_drop = 32u64 << 20; // WarmModules::load* (~32 MiB)
        let after_modules_t1 = baseline_t0 - module_drop;
        let future_rings = 64u64 << 20;
        let steady_ws = 154u64 << 20;

        // Case 1 & 2: with 2,044 MiB display carveout (both aligned pad=0 and unaligned pad=1 MiB).
        // Case 3: without display carveout (small 867 MiB arena, carveout=0, pad=0, like #41611).
        for (label, resident, carveout, carveout_pad) in [
            ("with-carveout-aligned", 35_278_159_872u64, 2_143_289_344u64, 0u64),
            ("with-carveout-unaligned", 37_443_600_384u64, 2_143_289_344u64, 1_048_576u64),
            ("without-carveout-small-arena", 908_906_496u64, 0u64, 0u64),
        ] {
            let weights = resident + carveout_pad;
            let page_tables = spark_arena_driver_overhead_bytes(weights);
            // MemAvailable falls by non-carveout weights + steady workspace + Sm121Arena page tables
            // (after WarmModules already ran in [T0 -> T1]).
            let non_carveout_weights = weights - carveout;
            let expected_avail_drop = non_carveout_weights + steady_ws + page_tables;
            let ready_free = after_modules_t1 - expected_avail_drop;

            let report = ModelAdmissionResponse {
                rank: 0,
                resident_bytes: resident,
                slices: vec![],
                runtime: SparkRuntimeInventory {
                    detail: SparkRuntimeDetail {
                        memory_reconciliation: Some(json!({
                            "cuda_used_bytes": total - ready_free,
                            "carveout_bytes": carveout,
                            "carveout_pad_bytes": carveout_pad,
                            "baseline_allocatable_free_bytes": baseline_t0,
                            "after_expert_modules_allocatable_free_bytes": after_modules_t1,
                            "endpoint_rings_allocated": false,
                            "worker_session_id": 0x51a0u64,
                        })),
                        ..Default::default()
                    },
                    sample: RuntimeSample {
                        device: 0, total_bytes: total, free_bytes: ready_free,
                        context_bytes: 1 << 30, module_bytes: 0, sms: 48,
                        arch: "sm_121".into(), driver: "test".into(),
                    },
                    workspace_bytes: steady_ws,
                    pinned_workspace_bytes: 0,
                },
                mapped_ring_bytes: future_rings,
                host_exchange_bytes: 0,
                row_indices_bytes: 0,
                remote_engram: cuteafd_core::RemoteEngramAdmissionOutcome::NotRequested,
            };
            let owners = spark_owners(&report);
            assert_eq!(owners.other_bytes, 0, "{label}");
            assert_eq!(owners.weights_bytes, weights, "{label}");
            assert_eq!(owners.reserve.len(), 1, "{label}");
            assert_eq!(owners.reserve[0].name, DRIVER_PAGE_TABLES_GROUP, "{label}");
            assert_eq!(owners.reserve[0].bytes, page_tables, "{label}");

            let worker = json!({
                "admission_sample": report.runtime.sample,
                "owners": owners,
                "owner_ledger": report,
                "physical_sample": report.runtime.detail.memory_reconciliation,
            });
            let row = spark_row("spark0", 0, "ready", Some(&worker), &owners, &json!({}), None);
            let expected_total = weights + steady_ws + page_tables;
            assert_eq!(row["measured_bytes"], expected_total, "{label}");
            assert_eq!(row["charged_bytes"], expected_total, "{label}");
            assert_eq!(row["delta_vs_admitted"], 0, "{label}");
            assert_eq!(row["delta_vs_measured"], 0, "{label}");
            assert_eq!(row["allocatable_drop_bytes"], expected_avail_drop, "{label}");
            assert_eq!(row["pre_module_allocatable_drop_bytes"], expected_avail_drop + module_drop, "{label}");
            assert_eq!(row["carveout_bytes"], carveout, "{label}");
            assert_eq!(row["baseline_allocatable_free_bytes"], baseline_t0, "{label}");
            assert_eq!(row["after_expert_modules_allocatable_free_bytes"], after_modules_t1, "{label}");
            assert_eq!(row["expert_modules_allocatable_drop_bytes"], module_drop, "{label}");
            assert_eq!(row["admitted_future_ring_bytes"], future_rings, "{label}");
            assert_eq!(row["owners"]["other_bytes"], 0, "{label}");

            // Post-request stage keeps ready-only Spark measurement fields null.
            let post = spark_row("spark0", 0, "first_request", Some(&worker), &owners, &json!({}), None);
            assert!(post["measured_bytes"].is_null(), "{label}");
            assert!(post["allocatable_drop_bytes"].is_null(), "{label}");
            assert!(post["pre_module_allocatable_drop_bytes"].is_null(), "{label}");
            assert!(post["carveout_bytes"].is_null(), "{label}");
            assert!(post["after_expert_modules_allocatable_free_bytes"].is_null(), "{label}");
            assert!(post["expert_modules_allocatable_drop_bytes"].is_null(), "{label}");
            assert!(post["delta_vs_measured"].is_null(), "{label}");
        }
        Ok(())
    }

    #[test]
    fn spark_row_missing_post_module_sample_preserves_pre_module_diagnostic_without_bogus_residual() -> Result<()> {
        use cuteafd_core::{ModelAdmissionResponse, RuntimeSample, SparkRuntimeInventory};
        use cuteafd_core::expert_geometry::SparkRuntimeDetail;
        use cuteafd_core::memory_layout::spark_arena_driver_overhead_bytes;
        use cuteafd_core::memory_policy::{DeviceBreakdown, ReserveComponent};

        let gb10 = 130_594_156_544u64;
        let baseline_t0 = 120u64 << 30;
        // Expert module load larger than DEFAULT_SPARK_QUALIFICATION_BOUND_BYTES (50 MiB):
        // falling back to `baseline_t0` would fabricate a bogus +80 MiB Interval 2 regression!
        let module_drop = 80u64 << 20;
        let resident = 35_278_159_872u64;
        let carveout = 2_143_289_344u64;
        let steady_ws = 154u64 << 20;
        let future_rings = 64u64 << 20;
        let page_tables = spark_arena_driver_overhead_bytes(resident);
        let post_module_drop = (resident - carveout) + steady_ws + page_tables;
        let pre_module_drop = module_drop + post_module_drop;
        let ready_free = baseline_t0 - pre_module_drop;

        for (label, phys_sample) in [
            (
                "omitted-key-older-worker",
                json!({
                    "cuda_used_bytes": gb10 - ready_free,
                    "carveout_bytes": carveout,
                    "carveout_pad_bytes": 0u64,
                    "baseline_allocatable_free_bytes": baseline_t0,
                    "endpoint_rings_allocated": false,
                    "worker_session_id": 0x6201u64,
                    "preweight_to_baseline_device_delta_bytes": 0i64,
                    "preweight_to_baseline_pinned_delta_bytes": 0i64,
                    "preweight_to_baseline_rss_delta_bytes": 0i64,
                }),
            ),
            (
                "null-failed-post-module-probe",
                json!({
                    "cuda_used_bytes": gb10 - ready_free,
                    "carveout_bytes": carveout,
                    "carveout_pad_bytes": 0u64,
                    "baseline_allocatable_free_bytes": baseline_t0,
                    "after_expert_modules_allocatable_free_bytes": Value::Null,
                    "endpoint_rings_allocated": false,
                    "worker_session_id": 0x6201u64,
                    "preweight_to_baseline_device_delta_bytes": 0i64,
                    "preweight_to_baseline_pinned_delta_bytes": 0i64,
                    "preweight_to_baseline_rss_delta_bytes": 0i64,
                }),
            ),
        ] {
            let report = ModelAdmissionResponse {
                rank: 0,
                resident_bytes: resident,
                slices: vec![],
                runtime: SparkRuntimeInventory {
                    detail: SparkRuntimeDetail {
                        memory_reconciliation: Some(phys_sample),
                        ..Default::default()
                    },
                    sample: RuntimeSample {
                        device: 0, total_bytes: gb10, free_bytes: ready_free,
                        context_bytes: 1 << 30, module_bytes: 0, sms: 48,
                        arch: "sm_121".into(), driver: "test".into(),
                    },
                    workspace_bytes: steady_ws,
                    pinned_workspace_bytes: 0,
                },
                mapped_ring_bytes: future_rings,
                host_exchange_bytes: 0,
                row_indices_bytes: 0,
                remote_engram: cuteafd_core::RemoteEngramAdmissionOutcome::NotRequested,
            };
            let owners = spark_owners(&report);
            let worker = json!({
                "admission_sample": report.runtime.sample,
                "owners": owners,
                "owner_ledger": report,
                "physical_sample": report.runtime.detail.memory_reconciliation,
            });

            // 1. `spark_row` MUST NOT emit a bogus comparable residual, while preserving
            //    `pre_module_allocatable_drop_bytes` as a separately labeled diagnostic.
            let row = spark_row("spark0", 0, "ready", Some(&worker), &owners, &json!({}), None);
            assert!(row["measured_bytes"].is_null(), "{label}: must not fabricate measured_bytes");
            assert!(row["allocatable_drop_bytes"].is_null(), "{label}: must not fabricate allocatable_drop_bytes");
            assert!(row["delta_vs_admitted"].is_null(), "{label}: must not fabricate delta_vs_admitted");
            assert!(row["delta_vs_measured"].is_null(), "{label}: must not fabricate delta_vs_measured");
            assert!(row["beyond_half_padding"].is_null(), "{label}");
            assert!(row["after_expert_modules_allocatable_free_bytes"].is_null(), "{label}");
            assert!(row["expert_modules_allocatable_drop_bytes"].is_null(), "{label}");
            assert_eq!(row["pre_module_allocatable_drop_bytes"], pre_module_drop, "{label}");
            assert_eq!(row["baseline_allocatable_free_bytes"], baseline_t0, "{label}");
            assert_eq!(row["carveout_bytes"], carveout, "{label}");
            assert_eq!(row["charged_bytes"], resident + steady_ws + page_tables, "{label}");
            let reason = row["unavailable_reason"].as_str().expect("unavailable_reason string");
            assert!(
                reason.contains("after_expert_modules_allocatable_free_bytes")
                    && reason.contains("pre_module_allocatable_drop_bytes"),
                "{label}: unexpected unavailable_reason: {reason}"
            );

            // Post-request stage keeps `pre_module_allocatable_drop_bytes` null too.
            let post = spark_row("spark0", 0, "first_request", Some(&worker), &owners, &json!({}), None);
            assert!(post["pre_module_allocatable_drop_bytes"].is_null(), "{label}");

            // 2. Under strict Interval 2 qualification (`enforce_spark_delta_vs_measured: true`),
            //    missing post-module telemetry fails closed as missing telemetry (never as a
            //    bogus expert-delta regression from expert module bytes!).
            let witnesses = vec![PreweightRankWitness {
                rank: 0, session_id: 0x6201, arch: "sm_121".into(),
                physical_bytes: gb10, logical_bytes: gb10, reserve_bytes: 0,
                phase: "pre_media_preweight".into(),
                admitted_free_bytes: baseline_t0, sampled_free_bytes: baseline_t0,
                pre_media_free_bytes: None, media_reserved_bytes: 0,
                planned_vision_bytes: None, planned_native_ledger_bytes: None, planned_blas_bytes: None,
                planned_vision_driver_page_tables_bytes: None,
                planned_sidecar_bytes: None, planned_sidecar_native_ledger_bytes: None, planned_sidecar_blas_bytes: None,
                source: "spark0".into(),
            }];
            let rtx_owners = DeviceBreakdown {
                device: "rtx0".into(), cap_bytes: 96 << 30, weights_bytes: 12 << 30,
                workspace_bytes: 2 << 30, kv_bytes: 8 << 30, other_bytes: 0,
                reserve_overridden: false,
                reserve: vec![ReserveComponent { name: "release padding".into(), bytes: 512 << 20 }],
            };
            let inputs = json!({
                "memory_reconciliation_provenance": {
                    "schema_version": 1,
                    "family": "qwen4_moe",
                    "devices": [{"device": 0, "total_bytes": 96u64 << 30}],
                    "spark_world": 1,
                    "bound_spark_sessions": [0x6201u64],
                    "spark_preweight": witnesses,
                    "serving_encoder": Value::Null,
                },
                "device.rtx0": rtx_owners,
                "device.spark0": owners,
            });
            let mut worker_samples = BTreeMap::new();
            worker_samples.insert(0u32, worker);
            let rtx_free = ((96u64 << 30) - (22u64 << 30)) as usize;
            let ready = capture_with(
                "ready",
                &inputs,
                &worker_samples,
                &|_| Ok(Some((rtx_free, (96u64 << 30) as usize, 0))),
                &|_, _| Some((0, 0)),
            )
            .unwrap();
            let snap = json!({"schema_version": 1, "ready": ready, "first_request": null});
            let mut expect = expectation_from_provenance(
                &snap["ready"]["devices"][1]["provenance"]["coordinator"],
                false,
            )
            .unwrap();
            expect.enforce_spark_delta_vs_measured = true;
            let err = qualify_snapshot(&snap, &expect)
                .expect_err("missing post-module telemetry must fail closed in strict qualification");
            let failure = err.downcast::<QualificationFailure>().expect("QualificationFailure");
            assert!(
                failure.0.violations.iter().any(|v| v.contains("after_expert_modules_allocatable_free_bytes")),
                "{label}: expected missing post-module telemetry violation, got {:?}",
                failure.0.violations
            );
            assert!(
                failure.0.violations.iter().any(|v| v.contains("missing delta_vs_measured")),
                "{label}: expected missing delta_vs_measured violation, got {:?}",
                failure.0.violations
            );
            assert!(
                !failure.0.violations.iter().any(|v| v.contains("launch-relative expert delta")),
                "{label}: must NOT report a bogus expert-delta regression from missing telemetry: {:?}",
                failure.0.violations
            );
        }
        Ok(())
    }

    #[test]
    fn spark_row_with_carveout_and_vision_passes_two_interval_qualification_strict() -> Result<()> {
        use cuteafd_core::{ModelAdmissionResponse, RuntimeSample, SparkRuntimeInventory};
        use cuteafd_core::expert_geometry::SparkRuntimeDetail;
        use cuteafd_core::memory_layout::spark_arena_driver_overhead_bytes;
        use cuteafd_core::memory_policy::{DeviceBreakdown, ReserveComponent};
        use cuteafd_loader_plan::plan::encoder::{EncoderKind, EncoderPlacement};
        use cuteafd_loader_qwen4::placement::families::qwen4::encoder;

        let gb10 = 130_594_156_544u64;
        let weights = encoder::qwen_vision_weight_bytes(encoder::QWEN4_MOE_VISION_OUTPUT_WIDTH);
        let scratch = encoder::qwen_vision_scratch_bytes(
            cuteafd_loader_io::media::QWEN_MAX_IMAGE_TOKENS as u64,
            encoder::QWEN4_MOE_VISION_OUTPUT_WIDTH,
        );
        let placement = EncoderPlacement {
            kind: EncoderKind::Spark { rank: 1 },
            weights,
            scratch,
            replicas: vec![],
            reason: "spark-first".into(),
            shortfall: 0,
        };
        let planned = encoder::spark_planned_vision(&placement, 1)?;
        let native = planned.native_ledger_bytes();
        let blas = planned.blas_bytes;
        let dpt = planned.driver_page_tables_bytes;
        let m_plan = planned.total_resident_bytes();

        let pre0 = 120u64 << 30;
        let pre1 = 121u64 << 30;
        let post1 = pre1 - m_plan;
        let admitted1 = pre1.min(post1 + m_plan);
        let module_drop = 30u64 << 20;
        let carveout = 2_143_289_344u64;
        let expert_res = 34u64 << 30;
        let expert_pad = 1_048_576u64;
        let expert_ws = 160u64 << 20;
        let expert_rings = 64u64 << 20;
        let expert_dpt = spark_arena_driver_overhead_bytes(expert_res + expert_pad);

        let witnesses = vec![
            PreweightRankWitness {
                rank: 0, session_id: 0x9101, arch: "sm_121".into(),
                physical_bytes: gb10, logical_bytes: gb10, reserve_bytes: 0,
                phase: "pre_media_preweight".into(),
                admitted_free_bytes: pre0, sampled_free_bytes: pre0,
                pre_media_free_bytes: None, media_reserved_bytes: 0,
                planned_vision_bytes: None, planned_native_ledger_bytes: None, planned_blas_bytes: None,
                planned_vision_driver_page_tables_bytes: None,
                planned_sidecar_bytes: None, planned_sidecar_native_ledger_bytes: None, planned_sidecar_blas_bytes: None,
                source: "spark0".into(),
            },
            PreweightRankWitness {
                rank: 1, session_id: 0x9102, arch: "sm_121".into(),
                physical_bytes: gb10, logical_bytes: gb10, reserve_bytes: 0,
                phase: "post_media_preweight".into(),
                admitted_free_bytes: admitted1, sampled_free_bytes: post1,
                pre_media_free_bytes: Some(pre1), media_reserved_bytes: native,
                planned_vision_bytes: Some(m_plan), planned_native_ledger_bytes: Some(native),
                planned_blas_bytes: Some(blas),
                planned_vision_driver_page_tables_bytes: Some(dpt),
                planned_sidecar_bytes: None, planned_sidecar_native_ledger_bytes: None, planned_sidecar_blas_bytes: None,
                source: "spark1".into(),
            },
        ];
        let provenance = json!({
            "schema_version": 1,
            "family": "qwen4_moe",
            "devices": [{"device": 0, "total_bytes": 96u64 << 30}],
            "spark_world": 2,
            "bound_spark_sessions": [0x9101u64, 0x9102u64],
            "spark_preweight": witnesses,
            "serving_encoder": {
                "kind": &placement.kind,
                "spark_ranks": [1],
                "weights": weights,
                "scratch": scratch,
            }
        });
        let rtx_owners = DeviceBreakdown {
            device: "rtx0".into(), cap_bytes: 96 << 30, weights_bytes: 12 << 30,
            workspace_bytes: 2 << 30, kv_bytes: 8 << 30, other_bytes: 0,
            reserve_overridden: false,
            reserve: vec![ReserveComponent { name: "release padding".into(), bytes: 512 << 20 }],
        };
        let mut inputs = json!({
            "memory_reconciliation_provenance": provenance,
            "device.rtx0": rtx_owners,
        });
        let mut worker_samples = BTreeMap::new();
        for (rank, base_t0, rank_carveout, rank_pad, rank_res) in [
            (0u32, pre0, carveout, expert_pad, expert_res),
            (1u32, post1, 0u64, 0u64, 900u64 << 20), // Vision rank without carveout
        ] {
            let t1 = base_t0 - module_drop;
            let weights_total = rank_res + rank_pad;
            let dpt = spark_arena_driver_overhead_bytes(weights_total);
            let avail_drop = (weights_total - rank_carveout) + expert_ws + dpt;
            let ready_free = t1 - avail_drop;
            let report = ModelAdmissionResponse {
                rank,
                resident_bytes: rank_res,
                slices: vec![],
                runtime: SparkRuntimeInventory {
                    detail: SparkRuntimeDetail {
                        memory_reconciliation: Some(json!({
                            "cuda_used_bytes": gb10 - ready_free,
                            "carveout_bytes": rank_carveout,
                            "carveout_pad_bytes": rank_pad,
                            "baseline_allocatable_free_bytes": base_t0,
                            "after_expert_modules_allocatable_free_bytes": t1,
                            "endpoint_rings_allocated": false,
                            "worker_session_id": 0x9101u64 + u64::from(rank),
                            "preweight_to_baseline_device_delta_bytes": 0i64,
                            "preweight_to_baseline_pinned_delta_bytes": 0i64,
                            "preweight_to_baseline_rss_delta_bytes": 0i64,
                        })),
                        ..Default::default()
                    },
                    sample: RuntimeSample {
                        device: 0, total_bytes: gb10, free_bytes: ready_free,
                        context_bytes: 1 << 30, module_bytes: 0, sms: 48,
                        arch: "sm_121".into(), driver: "test".into(),
                    },
                    workspace_bytes: expert_ws,
                    pinned_workspace_bytes: 0,
                },
                mapped_ring_bytes: expert_rings,
                host_exchange_bytes: 0,
                row_indices_bytes: 0,
                remote_engram: cuteafd_core::RemoteEngramAdmissionOutcome::NotRequested,
            };
            let owners = spark_owners(&report);
            inputs[format!("device.spark{rank}")] = json!(owners);
            worker_samples.insert(rank, json!({
                "admission_sample": report.runtime.sample,
                "owners": owners,
                "owner_ledger": report,
                "physical_sample": report.runtime.detail.memory_reconciliation,
            }));
        }
        assert!(expert_dpt > 0);
        let rtx_free = ((96u64 << 30) - (22u64 << 30)) as usize;
        let ready = capture_with("ready", &inputs, &worker_samples,
            &|_| Ok(Some((rtx_free, (96u64 << 30) as usize, 0))),
            &|_, _| Some((0, 0))).unwrap();
        let snap = json!({"schema_version": 1, "ready": ready, "first_request": null});
        let mut expect = expectation_from_provenance(
            &snap["ready"]["devices"][1]["provenance"]["coordinator"],
            true,
        ).unwrap();
        expect.require_first_request = false;
        let report = qualify_snapshot(&snap, &expect)?;
        assert!(report.passed);
        assert_eq!(report.spark_ranks[0].interval2_expert_delta_bytes, 0);
        assert_eq!(report.spark_ranks[1].interval2_expert_delta_bytes, 0);
        assert_eq!(report.spark_ranks[0].interval2_baseline_drift_bytes, 0);
        assert_eq!(report.spark_ranks[1].interval2_baseline_drift_bytes, 0);
        Ok(())
    }

    #[test]
    fn two_interval_qualification_joins_pre_and_post_media_spark_ranks_and_fails_closed() -> Result<()> {
        use cuteafd_core::memory_policy::{DeviceBreakdown, ReserveComponent};
        use cuteafd_loader_plan::{plan::encoder::EncoderKind, plan::encoder::EncoderPlacement};
        use cuteafd_loader_qwen4::placement::families::qwen4::encoder;

        let gb10 = 130_594_156_544u64;
        let weights = encoder::qwen_vision_weight_bytes(encoder::QWEN4_MOE_VISION_OUTPUT_WIDTH);
        let scratch = encoder::qwen_vision_scratch_bytes(
            cuteafd_loader_io::media::QWEN_MAX_IMAGE_TOKENS as u64,
            encoder::QWEN4_MOE_VISION_OUTPUT_WIDTH,
        );
        let placement = EncoderPlacement {
            kind: EncoderKind::Spark { rank: 2 },
            weights,
            scratch,
            replicas: vec![],
            reason: "spark-first".into(),
            shortfall: 0,
        };
        let planned = encoder::spark_planned_vision(&placement, 2)?;
        let native = planned.native_ledger_bytes();
        let blas = planned.blas_bytes;
        let dpt = planned.driver_page_tables_bytes;
        let m_plan = planned.total_resident_bytes();
        assert!(dpt > 0);
        assert_eq!(native + blas + dpt, m_plan);

        let build_snapshot = |post_media_drop: u64, worker_baseline_override: Option<u64>,
                              spark2_expert_drift: i64, media_reserved: u64,
                              spark2_phase: &str, spark0_phase: &str,
                              rtx_other: u64, spark_other: u64| -> Value {
            let pre_free = [120u64 << 30, 119 << 30, 121 << 30];
            let post2 = pre_free[2] - post_media_drop;
            let admitted2 = pre_free[2].min(post2.saturating_add(m_plan));
            let witnesses = vec![
                PreweightRankWitness {
                    rank: 0, session_id: 0x1001, arch: "sm_121".into(),
                    physical_bytes: gb10, logical_bytes: gb10, reserve_bytes: 0,
                    phase: spark0_phase.into(),
                    admitted_free_bytes: pre_free[0], sampled_free_bytes: pre_free[0],
                    pre_media_free_bytes: (spark0_phase == "post_media_preweight").then_some(pre_free[0]),
                    media_reserved_bytes: if spark0_phase == "post_media_preweight" { native } else { 0 },
                    planned_vision_bytes: None, planned_native_ledger_bytes: None, planned_blas_bytes: None,
                    planned_vision_driver_page_tables_bytes: None,
                    planned_sidecar_bytes: None, planned_sidecar_native_ledger_bytes: None, planned_sidecar_blas_bytes: None,
                    source: "spark0".into(),
                },
                PreweightRankWitness {
                    rank: 1, session_id: 0x1002, arch: "sm_121".into(),
                    physical_bytes: gb10, logical_bytes: gb10, reserve_bytes: 0,
                    phase: "pre_media_preweight".into(),
                    admitted_free_bytes: pre_free[1], sampled_free_bytes: pre_free[1],
                    pre_media_free_bytes: None, media_reserved_bytes: 0,
                    planned_vision_bytes: None, planned_native_ledger_bytes: None, planned_blas_bytes: None,
                    planned_vision_driver_page_tables_bytes: None,
                    planned_sidecar_bytes: None, planned_sidecar_native_ledger_bytes: None, planned_sidecar_blas_bytes: None,
                    source: "spark1".into(),
                },
                PreweightRankWitness {
                    rank: 2, session_id: 0x1003, arch: "sm_121".into(),
                    physical_bytes: gb10, logical_bytes: gb10, reserve_bytes: 0,
                    phase: spark2_phase.into(),
                    admitted_free_bytes: admitted2, sampled_free_bytes: post2,
                    pre_media_free_bytes: (spark2_phase == "post_media_preweight").then_some(pre_free[2]),
                    media_reserved_bytes: if spark2_phase == "post_media_preweight" { media_reserved } else { 0 },
                    planned_vision_bytes: (spark2_phase == "post_media_preweight").then_some(m_plan),
                    planned_native_ledger_bytes: (spark2_phase == "post_media_preweight").then_some(native),
                    planned_blas_bytes: (spark2_phase == "post_media_preweight").then_some(blas),
                    planned_vision_driver_page_tables_bytes: (spark2_phase == "post_media_preweight").then_some(dpt),
                    planned_sidecar_bytes: None, planned_sidecar_native_ledger_bytes: None, planned_sidecar_blas_bytes: None,
                    source: "spark2".into(),
                },
            ];
            let provenance = json!({
                "schema_version": 1,
                "family": "qwen4_moe",
                "devices": [{"device": 0, "total_bytes": 96u64 << 30}],
                "spark_world": 3,
                "bound_spark_sessions": [0x1001u64, 0x1002u64, 0x1003u64],
                "spark_preweight": witnesses,
                "serving_encoder": {
                    "kind": &placement.kind,
                    "spark_ranks": [2],
                    "weights": weights,
                    "scratch": scratch,
                }
            });
            let rtx_owners = DeviceBreakdown {
                device: "rtx0".into(), cap_bytes: 96 << 30, weights_bytes: 12 << 30,
                workspace_bytes: 2 << 30, kv_bytes: 8 << 30, other_bytes: rtx_other,
                reserve_overridden: false,
                reserve: vec![
                    ReserveComponent { name: "graph reserve".into(), bytes: 140 << 20 },
                    ReserveComponent { name: "release padding".into(), bytes: 512 << 20 },
                ],
            };
            let spark_owner = |rank: usize| DeviceBreakdown {
                device: format!("spark{rank}"), cap_bytes: gb10, weights_bytes: 10 << 30,
                workspace_bytes: 1 << 30, kv_bytes: 0, other_bytes: if rank == 2 { spark_other } else { 0 },
                reserve_overridden: false, reserve: vec![],
            };
            let mut inputs = json!({
                "memory_reconciliation_provenance": provenance,
                "device.rtx0": rtx_owners,
            });
            let mut worker_samples = BTreeMap::new();
            for rank in 0..3usize {
                let owners = spark_owner(rank);
                inputs[format!("device.spark{rank}")] = json!(owners);
                let base = if rank == 2 {
                    worker_baseline_override.unwrap_or(post2)
                } else {
                    pre_free[rank]
                };
                let expert_used = (11i128 << 30) + if rank == 2 { i128::from(spark2_expert_drift) } else { 0 };
                let ready_free = (i128::from(base) - expert_used) as u64;
                worker_samples.insert(rank as u32, json!({
                    "owners": owners,
                    "owner_ledger": {"mapped_ring_bytes": 0},
                    "admission_sample": {"total_bytes": gb10, "free_bytes": ready_free},
                    "physical_sample": {
                        "cuda_used_bytes": gb10 - ready_free,
                        "baseline_allocatable_free_bytes": base,
                        "after_expert_modules_allocatable_free_bytes": base,
                        "endpoint_rings_allocated": true,
                        "worker_session_id": 0x1001u64 + (rank as u64),
                    }
                }));
            }
            let rtx_used = (22u64 << 30) + (100 << 20) + rtx_other;
            let rtx_free = ((96u64 << 30) - rtx_used) as usize;
            let ready = capture_with("ready", &inputs, &worker_samples,
                &|_| Ok(Some((rtx_free, (96u64 << 30) as usize, 0))),
                &|_, _| Some((100 << 20, 100 << 20))).unwrap();
            let first = capture_with("first_request", &inputs, &worker_samples,
                &|_| Ok(Some((rtx_free, (96u64 << 30) as usize, 0))),
                &|_, _| Some((100 << 20, 100 << 20))).unwrap();
            json!({"schema_version": 1, "ready": ready, "first_request": first})
        };

        let set_spark_drift_eligible = |snap: &mut Value, rank: usize, eligible: bool| {
            let target = format!("spark{rank}");
            for row in snap["ready"]["devices"].as_array_mut().unwrap() {
                if row["device"] == target {
                    row["drift_flag_eligible"] = json!(eligible);
                }
            }
        };

        let expect = QualificationExpectation {
            rtx_ranks: 1,
            spark_ranks: 3,
            media_spark_ranks: BTreeSet::from([2]),
            sidecar_spark_ranks: BTreeSet::new(),
            expected_spark_sessions: Some(vec![0x1001, 0x1002, 0x1003]),
            malformed_provenance: Vec::new(),
            require_first_request: true,
            spark_interval_bound_bytes: None,
            enforce_spark_delta_vs_measured: false,
        };

        let default_bound = DEFAULT_SPARK_QUALIFICATION_BOUND_BYTES;
        assert!(default_bound > 0);

        // Case 1: Lazy unmaterialized SM121 cuBLAS at pre-weight (drop == native < M_plan): PASSES cleanly!
        let lazy_snap = build_snapshot(native, None, 0, native, "post_media_preweight", "pre_media_preweight", 0, 0);
        let lazy_report = qualify_snapshot(&lazy_snap, &expect)?;
        assert!(lazy_report.passed && lazy_report.violations.is_empty());
        assert_eq!(lazy_report.spark_bound_bytes, default_bound);
        assert!(lazy_report.require_first_request);
        assert_eq!(lazy_report.rtx_ready_deltas, vec![("rtx0".into(), 0)]);
        assert_eq!(lazy_report.rtx_first_request_deltas, vec![("rtx0".into(), 0)]);
        assert_eq!(lazy_report.spark_ranks.len(), 3);
        assert!(!lazy_report.spark_ranks[0].post_media);
        assert!(!lazy_report.spark_ranks[1].post_media);
        assert!(lazy_report.spark_ranks[2].post_media);
        assert_eq!(lazy_report.spark_ranks[2].interval1_media_consumed_bytes, Some(i128::from(native)));
        assert_eq!(lazy_report.spark_ranks[2].interval1_planned_vision_bytes, Some(m_plan));
        assert_eq!(lazy_report.spark_ranks[2].interval1_effective_expert_free_bytes, Some((121u64 << 30) - m_plan));
        assert_eq!(lazy_report.spark_ranks[2].interval2_expert_delta_bytes, 0);
        assert!(!lazy_report.spark_ranks[2].interval2_expert_delta_enforced);

        // Case 2: Materialized SM121 cuBLAS at pre-weight (drop == M_plan): PASSES cleanly!
        let eager_snap = build_snapshot(m_plan, None, 0, native, "post_media_preweight", "pre_media_preweight", 0, 0);
        let eager_report = qualify_snapshot(&eager_snap, &expect)?;
        assert_eq!(eager_report.spark_ranks[2].interval1_media_consumed_bytes, Some(i128::from(m_plan)));

        // Case 3: Realistic nonzero cross-process MemAvailable/allocator jitter with default
        // `reserve_bytes: 0` (within `DEFAULT_SPARK_QUALIFICATION_BOUND_BYTES`): PASSES cleanly!
        let jitter_drop = m_plan + (12 << 20);
        let jitter_post2 = (121u64 << 30) - jitter_drop;
        let jitter_snap = build_snapshot(
            jitter_drop,
            Some(jitter_post2 - (6 << 20)),
            10 << 20,
            native,
            "post_media_preweight",
            "pre_media_preweight",
            0,
            0,
        );
        let jitter_report = qualify_snapshot(&jitter_snap, &expect)?;
        assert_eq!(jitter_report.spark_ranks[2].interval1_media_consumed_bytes, Some(i128::from(jitter_drop)));
        assert_eq!(jitter_report.spark_ranks[2].interval2_expert_delta_bytes, 10i128 << 20);

        // Reclaimed page cache during Interval 1 + opposite-sign baseline/delta jitter within bound: PASSES!
        let reclaim_drop = native - (8 << 20);
        let reclaim_post2 = (121u64 << 30) - reclaim_drop;
        let reclaim_snap = build_snapshot(
            reclaim_drop,
            Some(reclaim_post2 + (6 << 20)),
            -(10 << 20),
            native,
            "post_media_preweight",
            "pre_media_preweight",
            0,
            0,
        );
        qualify_snapshot(&reclaim_snap, &expect)?;

        // Exact boundary at `DEFAULT_SPARK_QUALIFICATION_BOUND_BYTES` passes cleanly (including with drift_flag_eligible: true).
        let edge_drop = m_plan + default_bound;
        let edge_post2 = (121u64 << 30) - edge_drop;
        let mut edge_snap = build_snapshot(
            edge_drop,
            Some(edge_post2 + default_bound),
            default_bound as i64,
            native,
            "post_media_preweight",
            "pre_media_preweight",
            0,
            0,
        );
        set_spark_drift_eligible(&mut edge_snap, 2, true);
        let edge_report = qualify_snapshot(&edge_snap, &expect)?;
        assert!(edge_report.spark_ranks[2].interval2_expert_delta_enforced);

        // Negative 1: Comparing post-media worker baseline against pre-media F_admit (wrong phase!) FAILS CLOSED.
        let wrong_phase_baseline = build_snapshot(native, Some(121u64 << 30), 0, native, "post_media_preweight", "pre_media_preweight", 0, 0);
        assert!(qualify_snapshot(&wrong_phase_baseline, &expect).is_err());

        // Negative 2: Interval 1 unexplained drop past M_plan + bound (+1 byte) or shortfall below
        // media_reserved_bytes - bound (-1 byte) FAILS CLOSED even while drift_flag_eligible is false.
        let leak_i1 = build_snapshot(m_plan + default_bound + 1, None, 0, native, "post_media_preweight", "pre_media_preweight", 0, 0);
        assert!(qualify_snapshot(&leak_i1, &expect).is_err());
        let short_i1 = build_snapshot(native - default_bound - 1, None, 0, native, "post_media_preweight", "pre_media_preweight", 0, 0);
        assert!(qualify_snapshot(&short_i1, &expect).is_err());

        // Negative 3: Interval 2 worker post-media baseline drift past bound (+1 byte) FAILS CLOSED
        // without same-PID quiet attribution.
        let base_drift_i2 = build_snapshot(
            native,
            Some(((121u64 << 30) - native) + default_bound + 1),
            0,
            native,
            "post_media_preweight",
            "pre_media_preweight",
            0,
            0,
        );
        assert!(qualify_snapshot(&base_drift_i2, &expect).is_err());

        // Interval 2 bidirectional host-wide MemAvailable drift past bound on GB10 UMA
        // (negative: external sparknestd host AnonPages pressure; positive: external host/daemon
        // reclamation raising MemAvailable while the worker sits idle, #1092):
        // - Without same-process quiet attribution -> ALWAYS FAILS CLOSED in both directions.
        // - With exact 0-byte device/pinned ledger deltas and bounded bidirectional same-PID RSS
        //   (|rss| <= bound) while `drift_flag_eligible: false` (#1568) -> PASSES and records
        //   exact telemetry for both negative drop and non-phase-confused positive rise.
        // - With `drift_flag_eligible: true` or `enforce_spark_delta_vs_measured: true` -> FAILS CLOSED.
        // - Any nonzero same-process device/pinned ledger delta (±1 byte!) or bidirectional RSS
        //   shift (|rss| > bound) -> ALWAYS FAILS CLOSED, even when `baseline_drift == 0`.
        // - Post-media phase confusion (`worker_baseline >= admitted_free_bytes - bound`, e.g.
        //   comparing post-media baseline against pre-media `F_admit`) -> ALWAYS FAILS CLOSED
        //   even with same-PID quiet attribution.
        let set_spark_pw_deltas = |snap: &mut Value, rank: usize, dev: Option<i64>, pin: Option<i64>, rss: Option<i64>| {
            let target = format!("spark{rank}");
            for row in snap["ready"]["devices"].as_array_mut().unwrap() {
                if row["device"] == target {
                    row["preweight_to_baseline_device_delta_bytes"] = json!(dev);
                    row["preweight_to_baseline_pinned_delta_bytes"] = json!(pin);
                    row["preweight_to_baseline_rss_delta_bytes"] = json!(rss);
                }
            }
        };
        let neg_drop = default_bound + (54 << 20);
        let mut neg_base_i2 = build_snapshot(
            native,
            Some(((121u64 << 30) - native) - neg_drop),
            0,
            native,
            "post_media_preweight",
            "pre_media_preweight",
            0,
            0,
        );
        assert!(qualify_snapshot(&neg_base_i2, &expect).is_err(),
            "negative MemAvailable drop without same-PID quiet attribution must fail closed");
        set_spark_pw_deltas(&mut neg_base_i2, 2, Some(0), Some(0), Some(1 << 20));
        let ext_report = qualify_snapshot(&neg_base_i2, &expect)?;
        assert_eq!(ext_report.spark_ranks[2].interval2_baseline_drift_bytes, -i128::from(neg_drop));
        assert!(!ext_report.spark_ranks[2].interval2_baseline_drift_enforced);
        assert_eq!(ext_report.spark_ranks[2].preweight_to_baseline_device_delta_bytes, Some(0));
        assert_eq!(ext_report.spark_ranks[2].preweight_to_baseline_pinned_delta_bytes, Some(0));
        assert_eq!(ext_report.spark_ranks[2].preweight_to_baseline_rss_delta_bytes, Some(1 << 20));
        let expect_strict = QualificationExpectation {
            enforce_spark_delta_vs_measured: true,
            ..expect.clone()
        };
        assert!(qualify_snapshot(&neg_base_i2, &expect_strict).is_err());
        let mut neg_base_eligible = neg_base_i2.clone();
        set_spark_drift_eligible(&mut neg_base_eligible, 2, true);
        assert!(qualify_snapshot(&neg_base_eligible, &expect).is_err());

        // Positive host MemAvailable rise (+165 MiB, still far below pre-media F_admit) on a
        // post-media rank: fails closed without same-PID quiet attribution, passes cleanly with
        // same-PID quiet attribution while `#1568` is unresolved, and fails closed once enforced.
        let pos_rise = default_bound + (115 << 20);
        let mut pos_base_i2 = build_snapshot(
            native,
            Some(((121u64 << 30) - native) + pos_rise),
            0,
            native,
            "post_media_preweight",
            "pre_media_preweight",
            0,
            0,
        );
        assert!(qualify_snapshot(&pos_base_i2, &expect).is_err(),
            "positive MemAvailable rise without same-PID quiet attribution must fail closed");
        set_spark_pw_deltas(&mut pos_base_i2, 2, Some(0), Some(0), Some(536_576));
        let pos_ext_report = qualify_snapshot(&pos_base_i2, &expect)?;
        assert_eq!(pos_ext_report.spark_ranks[2].interval2_baseline_drift_bytes, i128::from(pos_rise));
        assert!(!pos_ext_report.spark_ranks[2].interval2_baseline_drift_enforced);
        assert_eq!(pos_ext_report.spark_ranks[2].preweight_to_baseline_device_delta_bytes, Some(0));
        assert_eq!(pos_ext_report.spark_ranks[2].preweight_to_baseline_pinned_delta_bytes, Some(0));
        assert_eq!(pos_ext_report.spark_ranks[2].preweight_to_baseline_rss_delta_bytes, Some(536_576));
        assert!(qualify_snapshot(&pos_base_i2, &expect_strict).is_err());
        let mut pos_base_eligible = pos_base_i2.clone();
        set_spark_drift_eligible(&mut pos_base_eligible, 2, true);
        assert!(qualify_snapshot(&pos_base_eligible, &expect).is_err());

        // Phase confusion on a post-media rank (`worker_baseline` colliding with pre-media
        // `admitted_free_bytes`) MUST still fail closed even when same-PID is quiet.
        let mut wrong_phase_quiet = wrong_phase_baseline.clone();
        set_spark_pw_deltas(&mut wrong_phase_quiet, 2, Some(0), Some(0), Some(0));
        assert!(qualify_snapshot(&wrong_phase_quiet, &expect).is_err(),
            "post-media phase confusion colliding with pre-media/F_admit must always fail closed");
        let mut near_admit_quiet = build_snapshot(
            native,
            Some((121u64 << 30) - default_bound),
            0,
            native,
            "post_media_preweight",
            "pre_media_preweight",
            0,
            0,
        );
        set_spark_pw_deltas(&mut near_admit_quiet, 2, Some(0), Some(0), Some(0));
        assert!(qualify_snapshot(&near_admit_quiet, &expect).is_err(),
            "post-media baseline within bound of pre-media/F_admit must always fail closed");

        // Any nonzero same-PID device/pinned delta (±1 B) or bidirectional RSS shift (> bound)
        // ALWAYS fails closed, even when baseline_drift == 0.
        for (dev, pin, rss) in [
            (Some(1), Some(0), Some(0)),
            (Some(-1), Some(0), Some(0)),
            (Some(0), Some(1), Some(0)),
            (Some(0), Some(-1), Some(0)),
            (Some(0), Some(0), Some((default_bound + 1) as i64)),
            (Some(0), Some(0), Some(-((default_bound + 1) as i64))),
        ] {
            let mut leaked = lazy_snap.clone();
            set_spark_pw_deltas(&mut leaked, 2, dev, pin, rss);
            assert!(qualify_snapshot(&leaked, &expect).is_err(),
                "worker delta (dev={dev:?}, pin={pin:?}, rss={rss:?}) must fail closed");
        }
        // Negative worker RSS drop (> bound) ALSO invalidates quiet attribution on positive drift.
        let mut freed_rss_pos = pos_base_i2.clone();
        set_spark_pw_deltas(&mut freed_rss_pos, 2, Some(0), Some(0), Some(-((default_bound + 1) as i64)));
        assert!(qualify_snapshot(&freed_rss_pos, &expect).is_err());

        // #1568 drift_flag_eligible gating for Spark delta_vs_measured:
        // - With default `drift_flag_eligible: false` (spark_row), residual past bound is recorded
        //   without falsely failing on unresolved #1568 launch-relative residuals.
        // - With `drift_flag_eligible: true` (or explicit `enforce_spark_delta_vs_measured: true`),
        //   ±(bound + 1) HARD-FAILS CLOSED.
        let mut drift_i2_pos = build_snapshot(native, None, (default_bound + 1) as i64, native, "post_media_preweight", "pre_media_preweight", 0, 0);
        let mut drift_i2_neg = build_snapshot(native, None, -((default_bound + 1) as i64), native, "post_media_preweight", "pre_media_preweight", 0, 0);
        let pos_ineligible = qualify_snapshot(&drift_i2_pos, &expect)?;
        assert_eq!(pos_ineligible.spark_ranks[2].interval2_expert_delta_bytes, i128::from(default_bound + 1));
        assert!(!pos_ineligible.spark_ranks[2].interval2_expert_delta_enforced);
        let neg_ineligible = qualify_snapshot(&drift_i2_neg, &expect)?;
        assert_eq!(neg_ineligible.spark_ranks[2].interval2_expert_delta_bytes, -i128::from(default_bound + 1));
        assert!(!neg_ineligible.spark_ranks[2].interval2_expert_delta_enforced);

        let expect_enforced = QualificationExpectation {
            enforce_spark_delta_vs_measured: true,
            ..expect.clone()
        };
        assert!(qualify_snapshot(&drift_i2_pos, &expect_enforced).is_err());
        assert!(qualify_snapshot(&drift_i2_neg, &expect_enforced).is_err());

        set_spark_drift_eligible(&mut drift_i2_pos, 2, true);
        set_spark_drift_eligible(&mut drift_i2_neg, 2, true);
        assert!(qualify_snapshot(&drift_i2_pos, &expect).is_err());
        assert!(qualify_snapshot(&drift_i2_neg, &expect).is_err());

        // Negative 4: Under-reported media_reserved_bytes (< native ledger) FAILS CLOSED.
        let under_reserved = build_snapshot(native, None, 0, native - 1, "post_media_preweight", "pre_media_preweight", 0, 0);
        assert!(qualify_snapshot(&under_reserved, &expect).is_err());

        // Negative 5: Missing PostMediaPreweight on selected media rank FAILS CLOSED.
        let missing_post = build_snapshot(native, None, 0, native, "pre_media_preweight", "pre_media_preweight", 0, 0);
        assert!(qualify_snapshot(&missing_post, &expect).is_err());

        // Negative 6: Unexpected PostMediaPreweight on non-media rank 0 FAILS CLOSED.
        let unexpected_post = build_snapshot(native, None, 0, native, "post_media_preweight", "post_media_preweight", 0, 0);
        assert!(qualify_snapshot(&unexpected_post, &expect).is_err());

        // Negative 7: Session ID mismatch FAILS CLOSED.
        let mut bad_session = expect.clone();
        bad_session.expected_spark_sessions = Some(vec![0x1001, 0x1002, 0x9999]);
        assert!(qualify_snapshot(&lazy_snap, &bad_session).is_err());

        // Negative 8: Nonzero other_bytes on RTX or Spark FAILS CLOSED (even when drift_flag_eligible is false).
        let rtx_other = build_snapshot(native, None, 0, native, "post_media_preweight", "pre_media_preweight", 1, 0);
        assert!(qualify_snapshot(&rtx_other, &expect).is_err());
        let spark_other = build_snapshot(native, None, 0, native, "post_media_preweight", "pre_media_preweight", 0, 1);
        assert!(qualify_snapshot(&spark_other, &expect).is_err());

        // Negative 9: Explicit 0-byte Spark qualification bound FAILS CLOSED.
        let mut zero_bound = expect.clone();
        zero_bound.spark_interval_bound_bytes = Some(0);
        assert!(qualify_snapshot(&lazy_snap, &zero_bound).is_err());

        // Negative 10: Debug-formatted `serving_encoder.kind` string FAILS CLOSED.
        let mut debug_kind_snap = lazy_snap.clone();
        for row in debug_kind_snap["ready"]["devices"].as_array_mut().unwrap() {
            if row["device"] == "spark0" {
                row["provenance"]["coordinator"]["serving_encoder"]["kind"] = json!("Spark { rank: 2 }");
            }
        }
        assert!(qualify_snapshot(&debug_kind_snap, &expect).is_err());

        // Negative 11: Exact checked planned-owner sum rejects zero/omitted page tables,
        // old native+BLAS totals, short/inflated totals, overflow, and unexpected non-media field.
        let mutate_spark_witness = |snap: &mut Value, rank: usize, f: &dyn Fn(&mut serde_json::Map<String, Value>)| {
            for row in snap["ready"]["devices"].as_array_mut().unwrap() {
                if row["device"] == "spark0" {
                    let entry = row["provenance"]["coordinator"]["spark_preweight"][rank]
                        .as_object_mut()
                        .unwrap();
                    f(entry);
                }
            }
        };
        let assert_violation = |snap: &Value, expected_substr: &str, label: &str| {
            let err = match qualify_snapshot(snap, &expect) {
                Ok(_) => panic!("{label}: expected qualification failure"),
                Err(err) => err,
            };
            let failure = err.downcast::<QualificationFailure>().expect("QualificationFailure");
            assert!(
                failure.0.violations.iter().any(|v| v.contains(expected_substr)),
                "{label}: expected violation containing {expected_substr:?}, got {:?}",
                failure.0.violations
            );
        };
        let old_total = native + blas;
        let pre2 = 121u64 << 30;
        let eager_post2 = pre2 - m_plan;

        // 11a: Old native+BLAS total with `planned_vision_driver_page_tables_bytes: Some(0)`.
        let mut zero_dpt = eager_snap.clone();
        mutate_spark_witness(&mut zero_dpt, 2, &|w| {
            w.insert("planned_vision_driver_page_tables_bytes".into(), json!(0u64));
            w.insert("planned_vision_bytes".into(), json!(old_total));
            w.insert("admitted_free_bytes".into(), json!(pre2.min(eager_post2.saturating_add(old_total))));
        });
        assert_violation(&zero_dpt, "post-media planned owners invalid", "zero driver_page_tables + old total");

        // 11b: Omitted `planned_vision_driver_page_tables_bytes` with old native+BLAS total.
        let mut omitted_dpt = eager_snap.clone();
        mutate_spark_witness(&mut omitted_dpt, 2, &|w| {
            w.remove("planned_vision_driver_page_tables_bytes");
            w.insert("planned_vision_bytes".into(), json!(old_total));
            w.insert("admitted_free_bytes".into(), json!(pre2.min(eager_post2.saturating_add(old_total))));
        });
        assert_violation(&omitted_dpt, "missing planned_vision_driver_page_tables_bytes", "omitted driver_page_tables");

        // 11c: Inflated `planned_vision_bytes` (`m_plan + 1`) with valid `driver_page_tables`.
        let mut inflated_total = lazy_snap.clone();
        mutate_spark_witness(&mut inflated_total, 2, &|w| {
            w.insert("planned_vision_bytes".into(), json!(m_plan + 1));
            w.insert("admitted_free_bytes".into(), json!(pre2.min((pre2 - native).saturating_add(m_plan + 1))));
        });
        assert_violation(&inflated_total, "post-media planned owners invalid", "inflated total");

        // 11d: Short `planned_vision_bytes` (`native + blas`) with valid `driver_page_tables`.
        let mut short_total = eager_snap.clone();
        mutate_spark_witness(&mut short_total, 2, &|w| {
            w.insert("planned_vision_bytes".into(), json!(old_total));
            w.insert("admitted_free_bytes".into(), json!(pre2.min(eager_post2.saturating_add(old_total))));
        });
        assert_violation(&short_total, "post-media planned owners invalid", "short total");

        // 11e: Overflowing `planned_vision_driver_page_tables_bytes` fails closed via checked_add.
        let mut overflow_dpt = lazy_snap.clone();
        mutate_spark_witness(&mut overflow_dpt, 2, &|w| {
            w.insert("planned_vision_driver_page_tables_bytes".into(), json!(u64::MAX));
        });
        assert_violation(&overflow_dpt, "post-media planned owners invalid", "overflow driver_page_tables");

        // 11f: Unexpected `planned_vision_driver_page_tables_bytes` on non-media rank fails closed.
        let mut non_media_dpt = lazy_snap.clone();
        mutate_spark_witness(&mut non_media_dpt, 0, &|w| {
            w.insert("planned_vision_driver_page_tables_bytes".into(), json!(1u64));
        });
        assert_violation(&non_media_dpt, "unexpected media witness fields", "non-media driver_page_tables");

        Ok(())
    }

    #[test]
    fn spark_qualification_bound_isolates_reserve_handles_non_media_jitter_and_keeps_exact_invariants() -> Result<()> {
        use cuteafd_core::memory_policy::{DeviceBreakdown, ReserveComponent};
        use cuteafd_loader_plan::{plan::encoder::EncoderKind, plan::encoder::EncoderPlacement};
        use cuteafd_loader_qwen4::placement::families::qwen4::encoder;

        let gb10 = 130_594_156_544u64;
        let weights = encoder::qwen_vision_weight_bytes(encoder::QWEN4_MOE_VISION_OUTPUT_WIDTH);
        let scratch = encoder::qwen_vision_scratch_bytes(
            cuteafd_loader_io::media::QWEN_MAX_IMAGE_TOKENS as u64,
            encoder::QWEN4_MOE_VISION_OUTPUT_WIDTH,
        );
        let placement = EncoderPlacement {
            kind: EncoderKind::Spark { rank: 1 },
            weights,
            scratch,
            replicas: vec![],
            reason: "spark-first".into(),
            shortfall: 0,
        };
        let planned = encoder::spark_planned_vision(&placement, 1)?;
        let native = planned.native_ledger_bytes();
        let blas = planned.blas_bytes;
        let dpt = planned.driver_page_tables_bytes;
        let m_plan = planned.total_resident_bytes();
        let pre = [120u64 << 30, 121 << 30];
        let post1 = pre[1] - native;
        let admitted1 = pre[1].min(post1.saturating_add(m_plan));

        let build = |reserve_bytes: u64,
                     spark0_admitted: u64,
                     spark0_base_jitter: i64,
                     spark0_delta_jitter: i64,
                     spark1_admitted: u64| -> Value {
            let witnesses = vec![
                PreweightRankWitness {
                    rank: 0, session_id: 0x2001, arch: "sm_121".into(),
                    physical_bytes: gb10, logical_bytes: gb10, reserve_bytes,
                    phase: "pre_media_preweight".into(),
                    admitted_free_bytes: spark0_admitted, sampled_free_bytes: pre[0],
                    pre_media_free_bytes: None, media_reserved_bytes: 0,
                    planned_vision_bytes: None, planned_native_ledger_bytes: None, planned_blas_bytes: None,
                    planned_vision_driver_page_tables_bytes: None,
                    planned_sidecar_bytes: None, planned_sidecar_native_ledger_bytes: None, planned_sidecar_blas_bytes: None,
                    source: "spark0".into(),
                },
                PreweightRankWitness {
                    rank: 1, session_id: 0x2002, arch: "sm_121".into(),
                    physical_bytes: gb10, logical_bytes: gb10, reserve_bytes,
                    phase: "post_media_preweight".into(),
                    admitted_free_bytes: spark1_admitted, sampled_free_bytes: post1,
                    pre_media_free_bytes: Some(pre[1]), media_reserved_bytes: native,
                    planned_vision_bytes: Some(m_plan), planned_native_ledger_bytes: Some(native),
                    planned_blas_bytes: Some(blas),
                    planned_vision_driver_page_tables_bytes: Some(dpt),
                    planned_sidecar_bytes: None, planned_sidecar_native_ledger_bytes: None, planned_sidecar_blas_bytes: None,
                    source: "spark1".into(),
                },
            ];
            let provenance = json!({
                "schema_version": 1,
                "family": "qwen4_moe",
                "devices": [{"device": 0, "total_bytes": 96u64 << 30}],
                "spark_world": 2,
                "bound_spark_sessions": [0x2001u64, 0x2002u64],
                "spark_preweight": witnesses,
                "serving_encoder": {
                    "kind": &placement.kind,
                    "spark_ranks": [1],
                    "weights": weights,
                    "scratch": scratch,
                }
            });
            let rtx_owners = DeviceBreakdown {
                device: "rtx0".into(), cap_bytes: 96 << 30, weights_bytes: 12 << 30,
                workspace_bytes: 2 << 30, kv_bytes: 8 << 30, other_bytes: 0,
                reserve_overridden: false,
                reserve: vec![ReserveComponent { name: "release padding".into(), bytes: 512 << 20 }],
            };
            let spark_owner = |rank: usize| DeviceBreakdown {
                device: format!("spark{rank}"), cap_bytes: gb10, weights_bytes: 10 << 30,
                workspace_bytes: 1 << 30, kv_bytes: 0, other_bytes: 0,
                reserve_overridden: false, reserve: vec![],
            };
            let mut inputs = json!({
                "memory_reconciliation_provenance": provenance,
                "device.rtx0": rtx_owners,
            });
            let mut worker_samples = BTreeMap::new();
            for rank in 0..2usize {
                let owners = spark_owner(rank);
                inputs[format!("device.spark{rank}")] = json!(owners);
                let base = if rank == 0 {
                    (i128::from(pre[0]) + i128::from(spark0_base_jitter)) as u64
                } else {
                    post1
                };
                let expert_used = (11i128 << 30) + if rank == 0 { i128::from(spark0_delta_jitter) } else { 0 };
                let ready_free = (i128::from(base) - expert_used) as u64;
                worker_samples.insert(rank as u32, json!({
                    "owners": owners,
                    "owner_ledger": {"mapped_ring_bytes": 0},
                    "admission_sample": {"total_bytes": gb10, "free_bytes": ready_free},
                    "physical_sample": {
                        "cuda_used_bytes": gb10 - ready_free,
                        "baseline_allocatable_free_bytes": base,
                        "after_expert_modules_allocatable_free_bytes": base,
                        "endpoint_rings_allocated": true,
                        "worker_session_id": 0x2001u64 + (rank as u64),
                    }
                }));
            }
            let rtx_free = ((96u64 << 30) - (22u64 << 30)) as usize;
            let ready = capture_with("ready", &inputs, &worker_samples,
                &|_| Ok(Some((rtx_free, (96u64 << 30) as usize, 0))),
                &|_, _| Some((0, 0))).unwrap();
            json!({"schema_version": 1, "ready": ready, "first_request": null})
        };

        let set_spark0_eligible = |snap: &mut Value, eligible: bool| {
            for row in snap["ready"]["devices"].as_array_mut().unwrap() {
                if row["device"] == "spark0" {
                    row["drift_flag_eligible"] = json!(eligible);
                }
            }
        };

        let expect_default = QualificationExpectation {
            rtx_ranks: 1,
            spark_ranks: 2,
            media_spark_ranks: BTreeSet::from([1]),
            sidecar_spark_ranks: BTreeSet::new(),
            expected_spark_sessions: Some(vec![0x2001, 0x2002]),
            malformed_provenance: Vec::new(),
            require_first_request: false,
            spark_interval_bound_bytes: None,
            enforce_spark_delta_vs_measured: false,
        };

        // Non-media rank realistic MiB jitter with `reserve_bytes: 0` PASSES.
        let non_media_jitter = build(0, pre[0], 8 << 20, -(12 << 20), admitted1);
        qualify_snapshot(&non_media_jitter, &expect_default)?;

        // Worker baseline exceeding `DEFAULT_SPARK_QUALIFICATION_BOUND_BYTES` by +1 byte FAILS CLOSED,
        // even when `witness.reserve_bytes` is a large explicit `SPARK_RESERVE` (2 GiB)!
        let over = (DEFAULT_SPARK_QUALIFICATION_BOUND_BYTES + 1) as i64;
        assert!(qualify_snapshot(&build(2 << 30, pre[0], over, 0, admitted1), &expect_default).is_err());

        // Non-media negative and positive host MemAvailable drift past bound (#1092, #1568):
        // - Without same-PID quiet attribution -> ALWAYS fails closed in both directions.
        // - With exact 0-byte device/pinned delta + bounded bidirectional RSS while `#1568`
        //   `drift_flag_eligible` is false -> passes cleanly and records exact telemetry.
        // - With `drift_flag_eligible: true` or `enforce_spark_delta_vs_measured: true` -> fails closed.
        // - With out-of-physical-bounds `worker_baseline` (>= physical_bytes) -> ALWAYS fails closed.
        let set_spark0_pw = |snap: &mut Value, dev: Option<i64>, pin: Option<i64>, rss: Option<i64>| {
            for row in snap["ready"]["devices"].as_array_mut().unwrap() {
                if row["device"] == "spark0" {
                    row["preweight_to_baseline_device_delta_bytes"] = json!(dev);
                    row["preweight_to_baseline_pinned_delta_bytes"] = json!(pin);
                    row["preweight_to_baseline_rss_delta_bytes"] = json!(rss);
                }
            }
        };
        let expect_strict = QualificationExpectation {
            enforce_spark_delta_vs_measured: true,
            ..expect_default.clone()
        };
        let mut neg_non_media = build(0, pre[0], -over, 0, admitted1);
        assert!(qualify_snapshot(&neg_non_media, &expect_default).is_err());
        set_spark0_pw(&mut neg_non_media, Some(0), Some(0), Some(256 << 10));
        let neg_non_media_report = qualify_snapshot(&neg_non_media, &expect_default)?;
        assert_eq!(neg_non_media_report.spark_ranks[0].interval2_baseline_drift_bytes, -i128::from(over));
        assert!(!neg_non_media_report.spark_ranks[0].interval2_baseline_drift_enforced);
        assert!(qualify_snapshot(&neg_non_media, &expect_strict).is_err());
        set_spark0_eligible(&mut neg_non_media, true);
        assert!(qualify_snapshot(&neg_non_media, &expect_default).is_err());

        // Live `#1092` regression case: external host MemAvailable rise (+165 MiB) on clean
        // pre-media Spark rank (`pw_dev=0`, `pw_pin=0`, `pw_rss=536_576`).
        let pos_rise = 165i64 << 20;
        let mut pos_non_media = build(0, pre[0], pos_rise, 0, admitted1);
        assert!(qualify_snapshot(&pos_non_media, &expect_default).is_err(),
            "positive non-media drift without same-PID quiet attribution must fail closed");
        set_spark0_pw(&mut pos_non_media, Some(0), Some(0), Some(536_576));
        let pos_non_media_report = qualify_snapshot(&pos_non_media, &expect_default)?;
        assert_eq!(pos_non_media_report.spark_ranks[0].interval2_baseline_drift_bytes, i128::from(pos_rise));
        assert!(!pos_non_media_report.spark_ranks[0].interval2_baseline_drift_enforced);
        assert_eq!(pos_non_media_report.spark_ranks[0].preweight_to_baseline_device_delta_bytes, Some(0));
        assert_eq!(pos_non_media_report.spark_ranks[0].preweight_to_baseline_pinned_delta_bytes, Some(0));
        assert_eq!(pos_non_media_report.spark_ranks[0].preweight_to_baseline_rss_delta_bytes, Some(536_576));
        assert!(qualify_snapshot(&pos_non_media, &expect_strict).is_err());
        let mut pos_non_media_eligible = pos_non_media.clone();
        set_spark0_eligible(&mut pos_non_media_eligible, true);
        assert!(qualify_snapshot(&pos_non_media_eligible, &expect_default).is_err());
        let mut pos_non_media_rss_drop = pos_non_media.clone();
        set_spark0_pw(&mut pos_non_media_rss_drop, Some(0), Some(0), Some(-over));
        assert!(qualify_snapshot(&pos_non_media_rss_drop, &expect_default).is_err(),
            "negative worker RSS drop past bound must fail closed even on positive MemAvailable rise");
        let mut oob_non_media = build(0, pre[0], (gb10 - pre[0]) as i64, 0, admitted1);
        set_spark0_pw(&mut oob_non_media, Some(0), Some(0), Some(0));
        assert!(qualify_snapshot(&oob_non_media, &expect_default).is_err(),
            "worker_baseline >= physical_bytes must always fail closed even when same-PID is quiet");

        // Launch-relative `delta_vs_measured` past bound on non-media rank:
        // - `drift_flag_eligible: false` (#1568) records the residual without falsely failing.
        // - `drift_flag_eligible: true` hard-fails at `bound + 1` even with a 2 GiB reserve.
        let mut delta_over = build(2 << 30, pre[0], 0, over, admitted1);
        let diag = qualify_snapshot(&delta_over, &expect_default)?;
        assert_eq!(diag.spark_ranks[0].interval2_expert_delta_bytes, i128::from(over));
        assert!(!diag.spark_ranks[0].interval2_expert_delta_enforced);
        set_spark0_eligible(&mut delta_over, true);
        assert!(qualify_snapshot(&delta_over, &expect_default).is_err());

        // Explicit positive bound override (8 MiB) is enforced strictly (+1 byte fails closed).
        let expect_8m = QualificationExpectation {
            spark_interval_bound_bytes: Some(8 << 20),
            ..expect_default.clone()
        };
        let mut at_8m = build(0, pre[0], 8 << 20, -(8 << 20), admitted1);
        set_spark0_eligible(&mut at_8m, true);
        qualify_snapshot(&at_8m, &expect_8m)?;
        assert!(qualify_snapshot(&build(0, pre[0], (8 << 20) + 1, 0, admitted1), &expect_8m).is_err());
        let mut over_8m_delta = build(0, pre[0], 0, -((8 << 20) + 1), admitted1);
        set_spark0_eligible(&mut over_8m_delta, true);
        assert!(qualify_snapshot(&over_8m_delta, &expect_8m).is_err());

        // Exact algebraic pre-media invariants (#335 §11.1 & Interval 1 F_admit) stay exact
        // even when the cross-process sampling bound is nonzero (1-byte mismatch FAILS CLOSED).
        assert!(qualify_snapshot(&build(0, pre[0] - 1, 0, 0, admitted1), &expect_default).is_err());
        assert!(qualify_snapshot(&build(0, pre[0], 0, 0, admitted1 - 1), &expect_default).is_err());

        Ok(())
    }

    #[test]
    fn record_stage_wires_qualification_into_snapshot_and_handles_legacy_and_0spark_layouts() -> Result<()> {
        use cuteafd_core::memory_policy::{DeviceBreakdown, ReserveComponent};

        // Legacy Spark family without `spark_preweight` skips auto-qualification (`qualification: null`).
        let legacy_prov = json!({
            "schema_version": 1,
            "family": "ernie55_flash",
            "devices": [{"device": 0, "total_bytes": 96u64 << 30}],
            "spark_world": 4,
        });
        assert!(expectation_from_provenance(&legacy_prov, false).is_none());

        // Witness-backed Spark family with accidentally empty `spark_preweight: []` fails closed!
        let empty_witness_prov = json!({
            "schema_version": 1,
            "family": "qwen4_moe",
            "devices": [{"device": 0, "total_bytes": 96u64 << 30}],
            "spark_world": 2,
            "spark_preweight": [],
        });
        let exp = expectation_from_provenance(&empty_witness_prov, false)
            .expect("empty witness array must still be checked fail-closed");
        assert_eq!(exp.spark_ranks, 2);
        assert_eq!(exp.expected_spark_sessions, Some(vec![]));

        // 0-Spark RTX vision layout: `capture_and_qualify_with` attaches deserializable `qualification`
        // at `ready`, upgrades to `require_first_request: true` at `first_request`, and resets
        // `first_request` on a fresh `ready`.
        let rtx_owners = DeviceBreakdown {
            device: "rtx0".into(), cap_bytes: 96 << 30, weights_bytes: 12 << 30,
            workspace_bytes: 2 << 30, kv_bytes: 8 << 30, other_bytes: 0,
            reserve_overridden: false,
            reserve: vec![
                ReserveComponent { name: "graph reserve".into(), bytes: 140 << 20 },
                ReserveComponent { name: "release padding".into(), bytes: 512 << 20 },
            ],
        };
        let inputs = json!({
            "memory_reconciliation_provenance": {
                "schema_version": 1,
                "family": "qwen4_moe",
                "devices": [{"device": 0, "total_bytes": 96u64 << 30}],
                "spark_world": 0,
                "spark_preweight": [],
                "serving_encoder": {
                    "kind": {"kind": "rtx", "gpu": 0},
                    "spark_ranks": [],
                    "weights": 893_960_264u64,
                    "scratch": 438_340_864u64,
                },
            },
            "device.rtx0": rtx_owners,
        });
        let rtx_used = (22u64 << 30) + (100 << 20);
        let rtx_free = ((96u64 << 30) - rtx_used) as usize;
        let mut snap = json!({"schema_version": 1, "ready": null, "first_request": null, "qualification": null});

        let ready_report = capture_and_qualify_with(
            &mut snap,
            "ready",
            &inputs,
            &BTreeMap::new(),
            &|_| Ok(Some((rtx_free, (96u64 << 30) as usize, 0))),
            &|_, _| Some((100 << 20, 100 << 20)),
        ).expect("ready qualification report");
        assert!(ready_report.passed && !ready_report.require_first_request);
        let decoded_ready: QualificationReport = serde_json::from_value(snap["qualification"].clone())?;
        assert_eq!(decoded_ready, ready_report);

        let first_report = capture_and_qualify_with(
            &mut snap,
            "first_request",
            &inputs,
            &BTreeMap::new(),
            &|_| Ok(Some((rtx_free, (96u64 << 30) as usize, 0))),
            &|_, _| Some((100 << 20, 100 << 20)),
        ).expect("first_request qualification report");
        assert!(first_report.passed && first_report.require_first_request);
        assert_eq!(first_report.rtx_first_request_deltas, vec![("rtx0".into(), 0)]);
        let decoded_first: QualificationReport = serde_json::from_value(snap["qualification"].clone())?;
        assert_eq!(decoded_first, first_report);

        // Corrupting `serving_encoder.kind` to a Debug string on 0-Spark RTX vision fails closed.
        let mut bad_inputs = inputs.clone();
        bad_inputs["memory_reconciliation_provenance"]["serving_encoder"]["kind"] = json!("Rtx { gpu: 0 }");
        let failed = capture_and_qualify_with(
            &mut snap,
            "ready",
            &bad_inputs,
            &BTreeMap::new(),
            &|_| Ok(Some((rtx_free, (96u64 << 30) as usize, 0))),
            &|_, _| Some((100 << 20, 100 << 20)),
        ).expect("failed qualification report");
        assert!(!failed.passed);
        assert!(failed.violations.iter().any(|v| v.contains("serving_encoder.kind")));
        assert!(snap["first_request"].is_null(), "fresh ready capture resets prior first_request");
        let decoded_failed: QualificationReport = serde_json::from_value(snap["qualification"].clone())?;
        assert_eq!(decoded_failed, failed);

        Ok(())
    }

    #[test]
    fn live_expectation_cross_checks_bound_sessions_live_worker_session_and_media_ranks() -> Result<()> {
        use cuteafd_core::memory_policy::{DeviceBreakdown, ReserveComponent};
        use cuteafd_loader_plan::{plan::encoder::EncoderKind, plan::encoder::EncoderPlacement};
        use cuteafd_loader_qwen4::placement::families::qwen4::encoder;

        let gb10 = 130_594_156_544u64;
        let weights = encoder::qwen_vision_weight_bytes(encoder::QWEN4_MOE_VISION_OUTPUT_WIDTH);
        let scratch = encoder::qwen_vision_scratch_bytes(
            cuteafd_loader_io::media::QWEN_MAX_IMAGE_TOKENS as u64,
            encoder::QWEN4_MOE_VISION_OUTPUT_WIDTH,
        );
        let placement = EncoderPlacement {
            kind: EncoderKind::Spark { rank: 1 },
            weights,
            scratch,
            replicas: vec![],
            reason: "spark-first".into(),
            shortfall: 0,
        };
        let planned = encoder::spark_planned_vision(&placement, 1)?;
        let native = planned.native_ledger_bytes();
        let blas = planned.blas_bytes;
        let dpt = planned.driver_page_tables_bytes;
        let m_plan = planned.total_resident_bytes();
        let pre = [120u64 << 30, 121 << 30];
        let post1 = pre[1] - native;
        let admitted1 = pre[1].min(post1.saturating_add(m_plan));

        let witnesses = vec![
            PreweightRankWitness {
                rank: 0, session_id: 0x5001, arch: "sm_121".into(),
                physical_bytes: gb10, logical_bytes: gb10, reserve_bytes: 0,
                phase: "pre_media_preweight".into(),
                admitted_free_bytes: pre[0], sampled_free_bytes: pre[0],
                pre_media_free_bytes: None, media_reserved_bytes: 0,
                planned_vision_bytes: None, planned_native_ledger_bytes: None, planned_blas_bytes: None,
                planned_vision_driver_page_tables_bytes: None,
                planned_sidecar_bytes: None, planned_sidecar_native_ledger_bytes: None, planned_sidecar_blas_bytes: None,
                source: "spark0".into(),
            },
            PreweightRankWitness {
                rank: 1, session_id: 0x5002, arch: "sm_121".into(),
                physical_bytes: gb10, logical_bytes: gb10, reserve_bytes: 0,
                phase: "post_media_preweight".into(),
                admitted_free_bytes: admitted1, sampled_free_bytes: post1,
                pre_media_free_bytes: Some(pre[1]), media_reserved_bytes: native,
                planned_vision_bytes: Some(m_plan), planned_native_ledger_bytes: Some(native),
                planned_blas_bytes: Some(blas),
                planned_vision_driver_page_tables_bytes: Some(dpt),
                planned_sidecar_bytes: None, planned_sidecar_native_ledger_bytes: None, planned_sidecar_blas_bytes: None,
                source: "spark1".into(),
            },
        ];
        let rtx_owners = DeviceBreakdown {
            device: "rtx0".into(), cap_bytes: 96 << 30, weights_bytes: 12 << 30,
            workspace_bytes: 2 << 30, kv_bytes: 8 << 30, other_bytes: 0,
            reserve_overridden: false,
            reserve: vec![ReserveComponent { name: "release padding".into(), bytes: 512 << 20 }],
        };
        let spark_owner = |rank: usize| DeviceBreakdown {
            device: format!("spark{rank}"), cap_bytes: gb10, weights_bytes: 10 << 30,
            workspace_bytes: 1 << 30, kv_bytes: 0, other_bytes: 0,
            reserve_overridden: false, reserve: vec![],
        };
        let base_inputs = json!({
            "memory_reconciliation_provenance": {
                "schema_version": 1,
                "family": "qwen4_moe",
                "devices": [{"device": 0, "total_bytes": 96u64 << 30}],
                "spark_world": 2,
                "bound_spark_sessions": [0x5001u64, 0x5002u64],
                "spark_preweight": witnesses,
                "serving_encoder": {
                    "kind": &placement.kind,
                    "spark_ranks": [1],
                    "weights": weights,
                    "scratch": scratch,
                },
            },
            "device.rtx0": rtx_owners,
            "device.spark0": spark_owner(0),
            "device.spark1": spark_owner(1),
        });
        let make_workers = |sessions: [Option<u64>; 2]| {
            let mut map = BTreeMap::new();
            for (rank, base) in [(0u32, pre[0]), (1u32, post1)] {
                let ready_free = base - (11u64 << 30);
                let mut phys = json!({
                    "cuda_used_bytes": gb10 - ready_free,
                    "baseline_allocatable_free_bytes": base,
                    "after_expert_modules_allocatable_free_bytes": base,
                    "endpoint_rings_allocated": true,
                });
                if let Some(sid) = sessions[rank as usize] {
                    phys["worker_session_id"] = json!(sid);
                }
                map.insert(rank, json!({
                    "owners": spark_owner(rank as usize),
                    "owner_ledger": {"mapped_ring_bytes": 0},
                    "admission_sample": {"total_bytes": gb10, "free_bytes": ready_free},
                    "physical_sample": phys,
                }));
            }
            map
        };
        let good_workers = make_workers([Some(0x5001), Some(0x5002)]);
        let rtx_free = ((96u64 << 30) - (22u64 << 30)) as usize;
        let run = |inputs: &Value, workers: &BTreeMap<u32, Value>| -> QualificationReport {
            let mut snap = json!({"schema_version": 1, "ready": null, "first_request": null, "qualification": null});
            capture_and_qualify_with(
                &mut snap,
                "ready",
                inputs,
                workers,
                &|_| Ok(Some((rtx_free, (96u64 << 30) as usize, 0))),
                &|_, _| Some((0, 0)),
            ).expect("qualification report")
        };

        // Baseline: all independent sources agree -> PASSES.
        let ok = run(&base_inputs, &good_workers);
        assert!(ok.passed, "expected baseline pass, got {:?}", ok.violations);

        // 1. Stale `spark_preweight` witness session_id differing from `bound_spark_sessions` FAILS CLOSED.
        let mut stale_witness = base_inputs.clone();
        stale_witness["memory_reconciliation_provenance"]["spark_preweight"][1]["session_id"] = json!(0x9999u64);
        let r = run(&stale_witness, &good_workers);
        assert!(!r.passed);
        assert!(r.violations.iter().any(|v| v.contains("witness session") && v.contains("differs from expected")), "{:?}", r.violations);

        // 2. Missing `bound_spark_sessions` while `spark_world > 0` FAILS CLOSED (never falls back to self-comparing `spark_preweight`).
        let mut no_bound = base_inputs.clone();
        no_bound["memory_reconciliation_provenance"].as_object_mut().unwrap().remove("bound_spark_sessions");
        let r = run(&no_bound, &good_workers);
        assert!(!r.passed);
        assert!(r.violations.iter().any(|v| v.contains("expected_spark_sessions length 0 differs from spark_ranks 2")), "{:?}", r.violations);

        // 3. Restarted Spark worker at `ready` (live `worker_session_id` differs from pre-weight/bound session) FAILS CLOSED.
        let restarted = make_workers([Some(0x5001), Some(0x7777)]);
        let r = run(&base_inputs, &restarted);
        assert!(!r.passed);
        assert!(r.violations.iter().any(|v| v.contains("worker_session_id") && v.contains("differs")), "{:?}", r.violations);

        // 4. Worker omitting `worker_session_id` at `ready` when sessions are bound FAILS CLOSED.
        let omitted_session = make_workers([Some(0x5001), None]);
        let r = run(&base_inputs, &omitted_session);
        assert!(!r.passed);
        assert!(r.violations.iter().any(|v| v.contains("missing worker_session_id")), "{:?}", r.violations);

        // 5. `serving_encoder.spark_ranks` disagreeing with `spark_preweight` `post_media_preweight` ranks FAILS CLOSED.
        let mut mismatched_rank = base_inputs.clone();
        mismatched_rank["memory_reconciliation_provenance"]["serving_encoder"]["spark_ranks"] = json!([0]);
        let r = run(&mismatched_rank, &good_workers);
        assert!(!r.passed);
        assert!(r.violations.iter().any(|v| v.contains("serving_encoder spark_ranks {0} differs from expected media_spark_ranks {1}")), "{:?}", r.violations);

        // 6. `serving_encoder` null while `spark_preweight` reports a `post_media_preweight` rank FAILS CLOSED.
        let mut null_encoder = base_inputs.clone();
        null_encoder["memory_reconciliation_provenance"]["serving_encoder"] = Value::Null;
        let r = run(&null_encoder, &good_workers);
        assert!(!r.passed);
        assert!(r.violations.iter().any(|v| v.contains("missing serving_encoder for expected media_spark_ranks {1}")), "{:?}", r.violations);

        // 7. `serving_encoder.spark_ranks` claims `[1]` while all `spark_preweight` witnesses are `pre_media_preweight` FAILS CLOSED.
        let mut all_pre = base_inputs.clone();
        all_pre["memory_reconciliation_provenance"]["spark_preweight"][1]["phase"] = json!("pre_media_preweight");
        let r = run(&all_pre, &good_workers);
        assert!(!r.passed);
        assert!(r.violations.iter().any(|v| v.contains("serving_encoder spark_ranks {1} differs from expected media_spark_ranks {}")), "{:?}", r.violations);

        // 8. Malformed non-u64 entries in `bound_spark_sessions` (string, negative, null, or non-array)
        // produce explicit malformed-provenance violations instead of silently coercing to session 0.
        for (bad_sessions, expected_fragment) in [
            (json!([0x5001u64, "not-a-u64"]), "malformed bound_spark_sessions[1]"),
            (json!([-1, 0x5002u64]), "malformed bound_spark_sessions[0]"),
            (json!([null, 0x5002u64]), "malformed bound_spark_sessions[0]"),
            (json!("not-an-array"), "malformed bound_spark_sessions: expected array"),
        ] {
            let mut malformed = base_inputs.clone();
            malformed["memory_reconciliation_provenance"]["bound_spark_sessions"] = bad_sessions;
            let r = run(&malformed, &good_workers);
            assert!(!r.passed, "expected malformed bound_spark_sessions to fail closed");
            assert!(
                r.violations.iter().any(|v| v.contains(expected_fragment)),
                "expected {expected_fragment:?} in {:?}",
                r.violations
            );
            assert!(
                !r.violations.iter().any(|v| v.contains("expected_spark_sessions must be nonzero and distinct")),
                "malformed entry should not be disguised as session 0: {:?}",
                r.violations
            );
        }

        // Literal u64 `0` still trips the nonzero-and-distinct session check.
        let mut zero_session = base_inputs.clone();
        zero_session["memory_reconciliation_provenance"]["bound_spark_sessions"] = json!([0u64, 0x5002u64]);
        let r = run(&zero_session, &good_workers);
        assert!(!r.passed);
        assert!(r.violations.iter().any(|v| v.contains("expected_spark_sessions must be nonzero and distinct")), "{:?}", r.violations);

        Ok(())
    }

    #[test]
    fn rtx_only_families_without_spark_preweight_skip_auto_qualification_while_qwen4_0spark_opts_in() -> Result<()> {
        use cuteafd_core::memory_policy::{DeviceBreakdown, ReserveComponent};

        let violating_rtx_owners = DeviceBreakdown {
            device: "rtx0".into(),
            cap_bytes: 96 << 30,
            weights_bytes: 12 << 30,
            workspace_bytes: 2 << 30,
            kv_bytes: 8 << 30,
            other_bytes: 64 << 20, // nonzero other_bytes
            reserve_overridden: false,
            reserve: vec![
                ReserveComponent { name: "graph reserve".into(), bytes: 140 << 20 },
                ReserveComponent { name: "release padding".into(), bytes: 512 << 20 },
            ],
        };
        // Drive measured usage well past half-padding (+400 MiB > 256 MiB) so `beyond_half_padding == true`.
        let rtx_used = (22u64 << 30) + (64 << 20) + (100 << 20) + (400 << 20);
        let rtx_free = ((96u64 << 30) - rtx_used) as usize;

        // (a) Unrelated RTX-only family without `spark_preweight` yields `None` / `qualification: null`
        // even when RTX rows carry `other_bytes > 0` and `beyond_half_padding: true`.
        for family in ["qwen3_5", "hy4", "hy4_flash", "lfm3", "ergo", "mimo_v2"] {
            let prov = json!({
                "schema_version": 1,
                "family": family,
                "devices": [{"device": 0, "total_bytes": 96u64 << 30}],
            });
            assert!(
                expectation_from_provenance(&prov, false).is_none(),
                "{family} without spark_preweight must not auto-qualify"
            );
            let inputs = json!({
                "memory_reconciliation_provenance": prov,
                "device.rtx0": violating_rtx_owners,
            });
            let mut snap = json!({"schema_version": 1, "ready": null, "first_request": null, "qualification": null});
            let report = capture_and_qualify_with(
                &mut snap,
                "ready",
                &inputs,
                &BTreeMap::new(),
                &|_| Ok(Some((rtx_free, (96u64 << 30) as usize, 0))),
                &|_, _| Some((100 << 20, 100 << 20)),
            );
            assert!(report.is_none(), "{family} must return no qualification report");
            assert!(snap["qualification"].is_null(), "{family} snapshot qualification must remain null");
            assert_eq!(snap["ready"]["devices"][0]["beyond_half_padding"], true);
        }

        // (b) Qwen4 0-Spark provenance with explicit `"spark_preweight": []` opts into auto-qualification
        // and catches RTX violations (`other_bytes > 0` and `beyond_half_padding: true`).
        let qwen4_prov = json!({
            "schema_version": 1,
            "family": "qwen4_moe",
            "devices": [{"device": 0, "total_bytes": 96u64 << 30}],
            "spark_world": 0,
            "spark_preweight": [],
        });
        let exp = expectation_from_provenance(&qwen4_prov, false)
            .expect("qwen4 0-Spark with spark_preweight: [] must auto-qualify");
        assert_eq!((exp.rtx_ranks, exp.spark_ranks), (1, 0));
        let qwen4_inputs = json!({
            "memory_reconciliation_provenance": qwen4_prov,
            "device.rtx0": violating_rtx_owners,
        });
        let mut snap = json!({"schema_version": 1, "ready": null, "first_request": null, "qualification": null});
        let report = capture_and_qualify_with(
            &mut snap,
            "ready",
            &qwen4_inputs,
            &BTreeMap::new(),
            &|_| Ok(Some((rtx_free, (96u64 << 30) as usize, 0))),
            &|_, _| Some((100 << 20, 100 << 20)),
        ).expect("qwen4 0-Spark must emit qualification report");
        assert!(!report.passed);
        assert!(report.violations.iter().any(|v| v.contains("forbidden nonzero other_bytes")), "{:?}", report.violations);
        assert!(report.violations.iter().any(|v| v.contains("failed drift check")), "{:?}", report.violations);
        assert_eq!(snap["qualification"]["passed"], false);

        // (c) Review #1199 I1: once `spark_preweight` opts in, missing or malformed `devices` must
        // fail closed instead of returning `None` (`qualification: null`).
        for (label, bad_prov) in [
            ("missing devices", json!({"schema_version": 1, "family": "qwen4_moe", "spark_world": 0, "spark_preweight": []})),
            ("malformed devices", json!({"schema_version": 1, "family": "qwen4_moe", "devices": "bad", "spark_world": 0, "spark_preweight": []})),
        ] {
            let exp = expectation_from_provenance(&bad_prov, false)
                .unwrap_or_else(|| panic!("{label} must still produce fail-closed expectation"));
            assert!(!exp.malformed_provenance.is_empty(), "{label} must record malformed provenance");
            let bad_inputs = json!({"memory_reconciliation_provenance": bad_prov});
            let mut bad_snap = json!({"schema_version": 1, "ready": null, "first_request": null, "qualification": null});
            let bad_report = capture_and_qualify_with(
                &mut bad_snap,
                "ready",
                &bad_inputs,
                &BTreeMap::new(),
                &|_| Ok(Some((rtx_free, (96u64 << 30) as usize, 0))),
                &|_, _| Some((100 << 20, 100 << 20)),
            ).unwrap_or_else(|| panic!("{label} must emit failed qualification report"));
            assert!(!bad_report.passed, "{label} must fail closed");
            assert!(bad_report.violations.iter().any(|v| v.contains("devices")), "{label}: {:?}", bad_report.violations);
            assert_eq!(bad_snap["qualification"]["passed"], false);
        }

        Ok(())
    }

    #[test]
    fn post_ract_spark_remote_arena_owners_merge_single_counted_and_clean_up_on_release() -> Result<()> {
        use cuteafd_core::expert_geometry::{SparkAllocationTerm, SparkRuntimeDetail};
        use cuteafd_core::memory_policy::DeviceBreakdown;
        use cuteafd_core::remote_arena::{
            RemoteArenaAccounting, RemoteArenaOwner, OWNER_REMOTE_ARENA_ENGRAM,
            OWNER_REMOTE_ARENA_KV, OWNER_REMOTE_ARENA_REGISTRATION,
        };
        use cuteafd_core::{ModelAdmissionResponse, RuntimeSample, SparkRuntimeInventory};

        let make_worker = |rank: u32| -> Value {
            let report = ModelAdmissionResponse {
                rank,
                resident_bytes: 60u64 << 30,
                slices: vec![],
                runtime: SparkRuntimeInventory {
                    sample: RuntimeSample {
                        device: 0,
                        total_bytes: 128u64 << 30,
                        free_bytes: 66u64 << 30,
                        context_bytes: 0,
                        module_bytes: 0,
                        sms: 48,
                        arch: "sm_121".into(),
                        driver: "test".into(),
                    },
                    workspace_bytes: 512u64 << 20,
                    pinned_workspace_bytes: 0,
                    detail: SparkRuntimeDetail {
                        allocations: vec![SparkAllocationTerm {
                            space: "device".into(),
                            scope: "experts/weights".into(),
                            tensor: None,
                            format: None,
                            bytes: 60u64 << 30,
                            allocations: 1,
                            method: "fixture".into(),
                        }],
                        ..Default::default()
                    },
                },
                mapped_ring_bytes: 0,
                host_exchange_bytes: 0,
                row_indices_bytes: 0,
                remote_engram: cuteafd_core::RemoteEngramAdmissionOutcome::NotRequested,
            };
            json!({
                "admission_sample": report.runtime.sample,
                "owners": spark_owners(&report),
                "owner_ledger": report,
                "physical_sample": {
                    "baseline_allocatable_free_bytes": 126u64 << 30,
                    "after_expert_modules_allocatable_free_bytes": 126u64 << 30,
                    "cuda_used_bytes": 62u64 << 30,
                    "endpoint_rings_allocated": false,
                }
            })
        };

        let rtx_owners = DeviceBreakdown {
            device: "rtx0".into(),
            cap_bytes: 96u64 << 30,
            weights_bytes: 32u64 << 30,
            workspace_bytes: 2u64 << 30,
            kv_bytes: 48u64 << 30,
            other_bytes: 0,
            reserve_overridden: false,
            reserve: vec![],
        };
        let spark_fallback = |rank: u32| DeviceBreakdown {
            device: format!("spark{rank}"),
            cap_bytes: 128u64 << 30,
            weights_bytes: 60u64 << 30,
            workspace_bytes: 512u64 << 20,
            kv_bytes: 0,
            other_bytes: 0,
            reserve_overridden: false,
            reserve: vec![],
        };
        let inputs = json!({
            "memory_reconciliation_provenance": {
                "schema_version": 1,
                "family": "deepseek_v41",
                "devices": [{"device": 0}],
            },
            "device.rtx0": rtx_owners,
            "device.spark0": spark_fallback(0),
            "device.spark1": spark_fallback(1),
        });
        let mut worker_map = BTreeMap::new();
        worker_map.insert(0, make_worker(0));
        worker_map.insert(1, make_worker(1));

        let kv_bytes: u64 = 715_128_832; // 341 * 2 MiB
        let kv_reg: u64 = 49_152;
        let engram_bytes: u64 = 3_963_617_280; // 1890 * 2 MiB
        let engram_reg: u64 = 262_144;

        // 1. Pure capture_with_remote_arenas: both KV and Engram active simultaneously must
        //    emit single-counted remote-arena/kv, remote-arena/engram, and aggregated
        //    remote-arena/registration with zero other_bytes and preserved pre-RACT delta.
        let mut combined_map = BTreeMap::new();
        for rank in 0u32..2 {
            let mut acct = RemoteArenaAccounting::for_arena(RemoteArenaOwner::Kv, kv_bytes, kv_reg);
            acct.add_assign(RemoteArenaAccounting::for_arena(
                RemoteArenaOwner::Engram,
                engram_bytes,
                engram_reg,
            ));
            assert_eq!(acct.other_bytes(), 0);
            combined_map.insert(rank, (acct, 2u64));
        }

        let extract_remote_scopes = |stage_val: &Value, device: &str| -> BTreeMap<String, Vec<u64>> {
            let row = stage_val["devices"]
                .as_array()
                .unwrap()
                .iter()
                .find(|r| r["device"] == device)
                .unwrap();
            assert_eq!(row["owners"]["other_bytes"], 0);
            let allocs = row["provenance"]["owner_ledger"]["runtime"]["detail"]["allocations"]
                .as_array()
                .unwrap();
            let mut by_scope: BTreeMap<String, Vec<u64>> = BTreeMap::new();
            for item in allocs {
                let scope = item["scope"].as_str().unwrap();
                if scope.starts_with("remote-arena/") {
                    assert_eq!(item["space"], "pinned");
                    by_scope
                        .entry(scope.to_owned())
                        .or_default()
                        .push(item["bytes"].as_u64().unwrap());
                }
            }
            by_scope
        };

        for stage in ["ready", "first_request"] {
            let captured = capture_with_remote_arenas(
                stage,
                &inputs,
                &worker_map,
                &combined_map,
                &|_| Ok(Some((14u64 as usize, (96u64 << 30) as usize, 0))),
                &|_, _| Some((0, 0)),
            )
            .expect("captured stage");
            for rank in 0..2 {
                let dev = format!("spark{rank}");
                let scopes = extract_remote_scopes(&captured, &dev);
                assert_eq!(scopes.get(OWNER_REMOTE_ARENA_KV), Some(&vec![kv_bytes]));
                assert_eq!(scopes.get(OWNER_REMOTE_ARENA_ENGRAM), Some(&vec![engram_bytes]));
                assert_eq!(
                    scopes.get(OWNER_REMOTE_ARENA_REGISTRATION),
                    Some(&vec![kv_reg + engram_reg])
                );
            }
        }

        // 2. End-to-end RAII guard lifecycle using dedicated test ranks (60, 61) serialized by
        //    `test_remote_arena_lock()` so parallel tests on global state can never interfere.
        let _telemetry_lock = test_remote_arena_lock();
        let mut rank60_workers = BTreeMap::new();
        rank60_workers.insert(60, make_worker(60));
        rank60_workers.insert(61, make_worker(61));
        let rank60_inputs = json!({
            "memory_reconciliation_provenance": {
                "schema_version": 1,
                "family": "deepseek_v41",
                "devices": [{"device": 0}],
            },
            "device.rtx0": rtx_owners,
            "device.spark60": spark_fallback(60),
            "device.spark61": spark_fallback(61),
        });
        let mut local_snap = json!({
            "schema_version": 1,
            "ready": capture_with_remote_arenas(
                "ready",
                &rank60_inputs,
                &rank60_workers,
                &BTreeMap::new(),
                &|_| Ok(Some((14u64 as usize, (96u64 << 30) as usize, 0))),
                &|_, _| Some((0, 0)),
            ).unwrap(),
            "first_request": null,
            "qualification": null,
        });
        assert!(extract_remote_scopes(&local_snap["ready"], "spark60").is_empty());

        let kv_guard = record_spark_remote_arena(
            RemoteArenaOwner::Kv,
            &[(60, kv_bytes, kv_reg), (61, kv_bytes, kv_reg)],
        );
        sync_snapshot_remote_arenas(&mut local_snap, &snapshot_remote_arenas_by_rank());
        for rank in 60u32..62 {
            let scopes = extract_remote_scopes(&local_snap["ready"], &format!("spark{rank}"));
            assert_eq!(scopes.get(OWNER_REMOTE_ARENA_KV), Some(&vec![kv_bytes]));
            assert_eq!(scopes.get(OWNER_REMOTE_ARENA_ENGRAM), None);
            assert_eq!(scopes.get(OWNER_REMOTE_ARENA_REGISTRATION), Some(&vec![kv_reg]));
        }

        let engram_guard = record_spark_remote_arena(
            RemoteArenaOwner::Engram,
            &[(60, engram_bytes, engram_reg), (61, engram_bytes, engram_reg)],
        );
        sync_snapshot_remote_arenas(&mut local_snap, &snapshot_remote_arenas_by_rank());
        for rank in 60u32..62 {
            let scopes = extract_remote_scopes(&local_snap["ready"], &format!("spark{rank}"));
            assert_eq!(scopes.get(OWNER_REMOTE_ARENA_KV), Some(&vec![kv_bytes]));
            assert_eq!(scopes.get(OWNER_REMOTE_ARENA_ENGRAM), Some(&vec![engram_bytes]));
            assert_eq!(
                scopes.get(OWNER_REMOTE_ARENA_REGISTRATION),
                Some(&vec![kv_reg + engram_reg])
            );
        }

        // Also prove capture_with_current_remote_arenas_for_test picks up both live guards
        // identically on both ready and first_request without double-counting.
        let live_ready = capture_with_current_remote_arenas_for_test(
            "ready",
            &rank60_inputs,
            &rank60_workers,
            &|_| Ok(Some((14u64 as usize, (96u64 << 30) as usize, 0))),
            &|_, _| Some((0, 0)),
        )
        .unwrap();
        for rank in 60u32..62 {
            let scopes = extract_remote_scopes(&live_ready, &format!("spark{rank}"));
            assert_eq!(scopes.get(OWNER_REMOTE_ARENA_KV), Some(&vec![kv_bytes]));
            assert_eq!(scopes.get(OWNER_REMOTE_ARENA_ENGRAM), Some(&vec![engram_bytes]));
            assert_eq!(
                scopes.get(OWNER_REMOTE_ARENA_REGISTRATION),
                Some(&vec![kv_reg + engram_reg])
            );
        }

        // Releasing KV drops remote-arena/kv and reduces registration cleanly to engram_reg alone.
        drop(kv_guard);
        sync_snapshot_remote_arenas(&mut local_snap, &snapshot_remote_arenas_by_rank());
        for rank in 60u32..62 {
            let scopes = extract_remote_scopes(&local_snap["ready"], &format!("spark{rank}"));
            assert_eq!(scopes.get(OWNER_REMOTE_ARENA_KV), None);
            assert_eq!(scopes.get(OWNER_REMOTE_ARENA_ENGRAM), Some(&vec![engram_bytes]));
            assert_eq!(scopes.get(OWNER_REMOTE_ARENA_REGISTRATION), Some(&vec![engram_reg]));
        }

        // The startup reply-ref arena is its own named scope and leaves nothing on release.
        let (reply_bytes, reply_reg) = (8u64 << 20, 4096u64);
        let reply_guard =
            record_spark_remote_arena(RemoteArenaOwner::ReplyRef, &[(60, reply_bytes, reply_reg)]);
        sync_snapshot_remote_arenas(&mut local_snap, &snapshot_remote_arenas_by_rank());
        let scopes = extract_remote_scopes(&local_snap["ready"], "spark60");
        assert_eq!(
            scopes.get(cuteafd_core::remote_arena::OWNER_REMOTE_ARENA_REPLY_REF),
            Some(&vec![reply_bytes])
        );
        assert_eq!(
            scopes.get(OWNER_REMOTE_ARENA_REGISTRATION),
            Some(&vec![engram_reg + reply_reg])
        );
        drop(reply_guard);
        sync_snapshot_remote_arenas(&mut local_snap, &snapshot_remote_arenas_by_rank());
        let scopes = extract_remote_scopes(&local_snap["ready"], "spark60");
        assert_eq!(scopes.get(cuteafd_core::remote_arena::OWNER_REMOTE_ARENA_REPLY_REF), None);
        assert_eq!(scopes.get(OWNER_REMOTE_ARENA_REGISTRATION), Some(&vec![engram_reg]));

        let writeback_scope = cuteafd_core::remote_arena::OWNER_REMOTE_ARENA_EXPERT_WRITEBACK;
        let writeback = record_spark_remote_arena(
            RemoteArenaOwner::ExpertWriteback, &[(60, 2 << 20, 4096)],
        );
        for _ in 0..2 {
            sync_snapshot_remote_arenas(&mut local_snap, &snapshot_remote_arenas_by_rank());
            let scopes = extract_remote_scopes(&local_snap["ready"], "spark60");
            assert_eq!(scopes.get(writeback_scope), Some(&vec![2 << 20]));
            assert_eq!(scopes.get(OWNER_REMOTE_ARENA_REGISTRATION), Some(&vec![engram_reg + 4096]));
        }
        drop(writeback);
        sync_snapshot_remote_arenas(&mut local_snap, &snapshot_remote_arenas_by_rank());
        let scopes = extract_remote_scopes(&local_snap["ready"], "spark60");
        assert_eq!(scopes.get(writeback_scope), None);
        assert_eq!(scopes.get(OWNER_REMOTE_ARENA_REGISTRATION), Some(&vec![engram_reg]));

        // Releasing Engram clears all remote-arena/* entries cleanly while retaining non-RA scopes.
        drop(engram_guard);
        sync_snapshot_remote_arenas(&mut local_snap, &snapshot_remote_arenas_by_rank());
        for rank in 60u32..62 {
            let dev = format!("spark{rank}");
            assert!(extract_remote_scopes(&local_snap["ready"], &dev).is_empty());
            let row = local_snap["ready"]["devices"]
                .as_array()
                .unwrap()
                .iter()
                .find(|r| r["device"] == dev)
                .unwrap();
            let allocs = row["provenance"]["owner_ledger"]["runtime"]["detail"]["allocations"]
                .as_array()
                .unwrap();
            assert!(
                allocs.iter().any(|a| a["scope"] == "experts/weights"),
                "pre-existing worker allocations must be preserved on RemoteArena release"
            );
        }

        Ok(())
    }

    #[test]
    fn remote_arena_sync_records_concurrent_updates_never_apply_stale_snapshot() {
        use cuteafd_core::remote_arena::{
            RemoteArenaOwner, OWNER_REMOTE_ARENA_ENGRAM, OWNER_REMOTE_ARENA_KV,
            OWNER_REMOTE_ARENA_REGISTRATION,
        };
        let _test_guard = test_remote_arena_lock();
        let prev_records = {
            let mut rec = records().lock().unwrap_or_else(|e| e.into_inner());
            std::mem::replace(
                &mut *rec,
                json!({
                    "schema_version": 1,
                    "ready": {
                        "devices": [{
                            "device": "spark70",
                            "rank": 70,
                            "owners": { "other_bytes": 0 },
                            "provenance": {
                                "owner_ledger": {
                                    "rank": 70,
                                    "runtime": { "detail": { "allocations": [] } }
                                }
                            }
                        }]
                    },
                    "first_request": null,
                    "qualification": null
                }),
            )
        };
        let extract_remote_scopes = |stage_val: &Value, device: &str| -> BTreeMap<String, Vec<u64>> {
            let row = stage_val["devices"]
                .as_array()
                .unwrap()
                .iter()
                .find(|r| r["device"] == device)
                .unwrap();
            assert_eq!(row["owners"]["other_bytes"], 0);
            let allocs = row["provenance"]["owner_ledger"]["runtime"]["detail"]["allocations"]
                .as_array()
                .unwrap();
            let mut by_scope: BTreeMap<String, Vec<u64>> = BTreeMap::new();
            for item in allocs {
                let scope = item["scope"].as_str().unwrap();
                if scope.starts_with("remote-arena/") {
                    assert_eq!(item["space"], "pinned");
                    by_scope
                        .entry(scope.to_owned())
                        .or_default()
                        .push(item["bytes"].as_u64().unwrap());
                }
            }
            by_scope
        };
        struct RestoreRecords(Option<Value>);
        impl Drop for RestoreRecords {
            fn drop(&mut self) {
                if let Some(prev) = self.0.take() {
                    *records().lock().unwrap_or_else(|e| e.into_inner()) = prev;
                }
            }
        }
        let _restore = RestoreRecords(Some(prev_records));

        // Drive concurrent KV/Engram registrations, drops, and explicit syncs across
        // threads, then leave a deterministic final pair and verify `records()` matches
        // it exactly without any stale-snapshot overwrite or deadlock.
        std::thread::scope(|scope| {
            for t in 0..4u64 {
                scope.spawn(move || {
                    for i in 0..64u64 {
                        let owner = if (t + i) % 2 == 0 {
                            RemoteArenaOwner::Kv
                        } else {
                            RemoteArenaOwner::Engram
                        };
                        let bytes = ((i + 1) << 21) + (t << 21);
                        let reg = (i + 1) * 4096;
                        let g = record_spark_remote_arena(owner, &[(70, bytes, reg)]);
                        sync_records_remote_arenas();
                        drop(g);
                    }
                });
            }
        });

        let after_churn = snapshot();
        assert!(
            extract_remote_scopes(&after_churn["ready"], "spark70").is_empty(),
            "all dropped RemoteArena guards must be absent from records() after concurrent churn"
        );

        let final_kv = record_spark_remote_arena(RemoteArenaOwner::Kv, &[(70, 8u64 << 20, 4096)]);
        let final_engram =
            record_spark_remote_arena(RemoteArenaOwner::Engram, &[(70, 16u64 << 20, 8192)]);
        let final_snap = snapshot();
        let scopes = extract_remote_scopes(&final_snap["ready"], "spark70");
        assert_eq!(scopes.get(OWNER_REMOTE_ARENA_KV), Some(&vec![8u64 << 20]));
        assert_eq!(
            scopes.get(OWNER_REMOTE_ARENA_ENGRAM),
            Some(&vec![16u64 << 20])
        );
        assert_eq!(
            scopes.get(OWNER_REMOTE_ARENA_REGISTRATION),
            Some(&vec![4096 + 8192])
        );

        drop(final_kv);
        drop(final_engram);
        let cleared = snapshot();
        assert!(extract_remote_scopes(&cleared["ready"], "spark70").is_empty());
    }

    #[test]
    fn sidecar_owner_accounting_enforces_zero_other_bytes_and_cleans_up_on_drop() {
        let bad = SidecarOwnerAccounting {
            sidecar: "lfm3-bad".into(),
            device: 0,
            weights_bytes: 1745 << 20,
            kv_bytes: 792 << 20,
            workspace_bytes: 180 << 20,
            graphs_bytes: 122 << 20,
            graphs_resident_bytes: Some((122 << 20, 122 << 20)),
            graph_namespace: None,
            other_bytes: 1,
            pool_tokens: 131_072,
            served_context: 131_072,
            ..Default::default()
        };
        assert!(record_sidecar_owners(bad).is_err(), "nonzero other_bytes must fail closed");

        let guard = record_sidecar_owners(SidecarOwnerAccounting {
            sidecar: "lfm3-test".into(),
            device: 7,
            weights_bytes: 1745 << 20,
            kv_bytes: 792 << 20,
            workspace_bytes: 180 << 20,
            graphs_bytes: 122 << 20,
            graphs_resident_bytes: Some((122 << 20, 122 << 20)),
            graph_namespace: None,
            other_bytes: 0,
            pool_tokens: 131_072,
            served_context: 131_072,
            ..Default::default()
        })
        .unwrap();
        let snap = sidecar_owners_snapshot("lfm3-test");
        assert_eq!(snap["other_bytes"], 0);
        assert_eq!(snap["pool_tokens"], 131_072);
        assert_eq!(snap["owners"].as_array().unwrap().len(), 4);
        assert_eq!(sidecar_owners_for_device(7).len(), 1);
        drop(guard);
        assert!(sidecar_owners_for_device(7).is_empty());
    }

    #[test]
    fn sidecar_owner_accounting_reconciles_device_balance_and_distinguishes_graph_reserve_from_resident() {
        let mib = 1u64 << 20;
        let total = 96_000 * mib;
        let primary_weights = 40_000 * mib;
        let primary_kv = 20_000 * mib;
        let primary_ws = 1_000 * mib;
        let primary_graph_reserve = 2_000 * mib;
        let primary_graph_resident = 1_000 * mib;
        let padding = 100 * mib;

        let sidecar_weights = 1_745 * mib;
        let sidecar_kv = 792 * mib;
        let sidecar_ws = 180 * mib;
        let sidecar_graph_reserve = 512 * mib;
        let sidecar_graph_resident = 122 * mib;

        // Device-wide CUDA occupancy includes primary + sidecar resident bytes
        // (using resident graph bytes, NOT the unconsumed graph reserve).
        let used = primary_weights + primary_kv + primary_ws + primary_graph_resident
            + sidecar_weights + sidecar_kv + sidecar_ws + sidecar_graph_resident;
        let free = total - used;

        let primary_breakdown = cuteafd_core::memory_policy::DeviceBreakdown {
            device: "rtx0".into(),
            cap_bytes: total,
            weights_bytes: primary_weights,
            workspace_bytes: primary_ws,
            reserve: vec![
                cuteafd_core::memory_policy::ReserveComponent {
                    name: "graph reserve".into(),
                    bytes: primary_graph_reserve,
                },
                cuteafd_core::memory_policy::ReserveComponent {
                    name: "release padding".into(),
                    bytes: padding,
                },
            ],
            reserve_overridden: false,
            kv_bytes: primary_kv,
            other_bytes: 0,
        };
        let inputs = json!({
            "device.rtx0": primary_breakdown,
            "memory_reconciliation_provenance": {
                "devices": [{"device": 42}]
            }
        });

        // Without sidecar registered, the ~2.84 GiB sidecar shows up as unexplained positive drift.
        let before = capture_with(
            "ready",
            &inputs,
            &BTreeMap::new(),
            &|dev| Ok((dev == 42).then_some((free as usize, total as usize, 0))),
            &|dev, _| (dev == 42).then_some((primary_graph_resident, primary_graph_resident)),
        )
        .unwrap();
        let before_row = &before["devices"][0];
        let expected_sidecar_resident =
            (sidecar_weights + sidecar_kv + sidecar_ws + sidecar_graph_resident) as i64;
        assert_eq!(before_row["delta_vs_measured"].as_i64(), Some(expected_sidecar_resident));
        assert_eq!(before_row["beyond_half_padding"], json!(true));

        // Registering the sidecar folds weights/KV/workspace AND distinguishes
        // admitted graph reserve (512 MiB) from resident graph bytes (122 MiB)
        // BEFORE computing the balance => exact zero residual!
        let guard = record_sidecar_owners(SidecarOwnerAccounting {
            sidecar: "lfm3".into(),
            device: 42,
            weights_bytes: sidecar_weights,
            kv_bytes: sidecar_kv,
            workspace_bytes: sidecar_ws,
            graphs_bytes: sidecar_graph_reserve,
            graphs_resident_bytes: Some((sidecar_graph_resident, sidecar_graph_resident)),
            graph_namespace: None,
            other_bytes: 0,
            pool_tokens: 131_072,
            served_context: 131_072,
            ..Default::default()
        })
        .unwrap();

        let after = capture_with(
            "ready",
            &inputs,
            &BTreeMap::new(),
            &|dev| Ok((dev == 42).then_some((free as usize, total as usize, 0))),
            &|dev, _| (dev == 42).then_some((primary_graph_resident, primary_graph_resident)),
        )
        .unwrap();
        let after_row = &after["devices"][0];
        assert_eq!(after_row["delta_vs_measured"].as_i64(), Some(0));
        assert_eq!(
            after_row["graph_reserve_bytes"].as_u64(),
            Some(primary_graph_reserve + sidecar_graph_reserve)
        );
        assert_eq!(
            after_row["graph_arena_bytes"].as_u64(),
            Some(primary_graph_resident + sidecar_graph_resident)
        );
        assert_eq!(
            after_row["graph_reserve_slack"].as_i64(),
            Some(((primary_graph_reserve - primary_graph_resident)
                + (sidecar_graph_reserve - sidecar_graph_resident)) as i64)
        );
        assert_eq!(after_row["beyond_half_padding"], json!(false));
        assert_eq!(after_row["owners"]["other_bytes"], json!(0));
        assert_eq!(after_row["sidecar_owners"][0]["graphs_bytes"], json!(sidecar_graph_reserve));
        assert_eq!(
            after_row["sidecar_owners"][0]["graphs_resident_bytes"],
            json!(sidecar_graph_resident)
        );
        drop(guard);
    }

    #[test]
    fn static_pre_primary_sidecar_deducts_already_sampled_bytes_from_sampled_baseline() {
        let mib = 1u64 << 20;
        let device = 1643;
        let total = 96_000 * mib;
        let cuda_ctx = 680 * mib;
        let primary_weights = 40_000 * mib;
        let primary_kv = 20_000 * mib;
        let primary_ws = 1_000 * mib;
        let primary_graph_reserve = 256 * mib;
        let primary_graph_resident = 64 * mib;
        let sidecar_weights = 1_745 * mib;
        let sidecar_kv = 1_039 * mib;
        let sidecar_ws = 297 * mib;
        let sidecar_graph_reserve = 122 * mib;
        let sidecar_graph_resident = 20 * mib;
        let pre_primary_sidecar = sidecar_weights + sidecar_kv + sidecar_ws + sidecar_graph_resident;
        let growth = sidecar_graph_reserve - sidecar_graph_resident;
        let cap = cuda_ctx + pre_primary_sidecar + growth + primary_weights + primary_kv
            + primary_ws + primary_graph_reserve + 100 * mib;

        // Static sidecar spawned BEFORE primary sampled `cuda_allocatable_memory_info`, so
        // primary's `"sampled baseline"` contains both CUDA context and the static sidecar.
        let primary_breakdown = cuteafd_core::memory_policy::DeviceBreakdown {
            device: "rtx0".into(),
            cap_bytes: cap,
            weights_bytes: primary_weights,
            workspace_bytes: primary_ws,
            reserve: vec![
                cuteafd_core::memory_policy::ReserveComponent {
                    name: "sampled baseline".into(),
                    bytes: cuda_ctx + pre_primary_sidecar,
                },
                cuteafd_core::memory_policy::ReserveComponent {
                    name: SIDECAR_GRAPH_GROWTH.into(),
                    bytes: growth,
                },
                cuteafd_core::memory_policy::ReserveComponent {
                    name: "graph reserve".into(),
                    bytes: primary_graph_reserve,
                },
                cuteafd_core::memory_policy::ReserveComponent {
                    name: "release padding".into(),
                    bytes: 100 * mib,
                },
            ],
            reserve_overridden: false,
            kv_bytes: primary_kv,
            other_bytes: 0,
        };
        let inputs = json!({
            "device.rtx0": primary_breakdown,
            "memory_reconciliation_provenance": { "devices": [{"device": device}] }
        });
        let used = cuda_ctx
            + primary_weights
            + primary_kv
            + primary_ws
            + primary_graph_resident
            + pre_primary_sidecar;
        let free = total - used;

        let mut sidecar = SidecarOwnerAccounting {
            sidecar: "lfm3".into(),
            device,
            weights_bytes: sidecar_weights,
            kv_bytes: sidecar_kv,
            workspace_bytes: sidecar_ws,
            graphs_bytes: sidecar_graph_reserve,
            graphs_resident_bytes: Some((sidecar_graph_resident, sidecar_graph_resident)),
            graph_namespace: None,
            other_bytes: 0,
            pool_tokens: 131_072,
            served_context: 131_072,
            pre_primary_baseline_bytes: pre_primary_sidecar,
            ..Default::default()
        };
        let guard = record_sidecar_owners(sidecar.clone()).unwrap();
        for (stage, captured) in [("ready", 0), ("first_request", growth)] {
            let live = sidecar_graph_resident + captured;
            sidecar.graphs_resident_bytes = Some((live, live));
            update_sidecar_owners(&guard, sidecar.clone()).unwrap();
            let snap = capture_with(
                stage,
                &inputs,
                &BTreeMap::new(),
                &|dev| Ok((dev == device).then_some(((free - captured) as usize, total as usize, 0))),
                &|dev, _| (dev == device).then_some((primary_graph_resident, primary_graph_resident)),
            )
            .unwrap();
            let row = &snap["devices"][0];
            let slack = primary_graph_reserve - primary_graph_resident + growth - captured;
            assert_eq!(row["delta_vs_admitted"].as_i64(), Some(-(slack as i64)));
            assert_eq!(row["delta_vs_measured"].as_i64(), Some(0));
            assert_eq!(row["graph_reserve_bytes"], primary_graph_reserve + sidecar_graph_reserve);
            assert_eq!(row["charged_bytes"].as_u64().unwrap() + row["padding_bytes"].as_u64().unwrap(), cap);
            assert_eq!(row["beyond_half_padding"], json!(false));
            assert_eq!(row["owners"]["other_bytes"], json!(0));
        }
    }

    #[test]
    fn static_pre_primary_all_three_sidecars_deduct_sampled_baseline_without_double_count() {
        let mib = 1u64 << 20;
        let total = 96_000 * mib;
        let cuda_ctx = 680 * mib;
        let primary_weights = 40_000 * mib;
        let primary_kv = 20_000 * mib;
        let primary_ws = 1_000 * mib;
        let primary_graph_reserve = 256 * mib;
        let primary_graph_resident = 64 * mib;

        // LFM3 static sidecar (weights + kv + ws + prewarmed graphs)
        let lfm3_w = 1_745 * mib;
        let lfm3_kv = 1_039 * mib;
        let lfm3_ws = 297 * mib;
        let lfm3_gr_res = 122 * mib;
        let lfm3_gr_live = 20 * mib;
        let lfm3_pre = lfm3_w + lfm3_kv + lfm3_ws + lfm3_gr_live;

        // Qwen3-ASR static sidecar (eager PR 1: weights + kv + ws, 0 graphs)
        let asr_w = 1_516 * mib;
        let asr_kv = 896 * mib;
        let asr_ws = 115 * mib;
        let asr_pre = asr_w + asr_kv + asr_ws;

        // Qwen3-TTS static sidecar (eager PR 1: weights + kv + ws, 0 graphs)
        let tts_w = 2_164 * mib;
        let tts_kv = 452 * mib;
        let tts_ws = 98 * mib;
        let tts_pre = tts_w + tts_kv + tts_ws;

        let all_pre = lfm3_pre + asr_pre + tts_pre;
        let primary_breakdown = cuteafd_core::memory_policy::DeviceBreakdown {
            device: "rtx0".into(),
            cap_bytes: total,
            weights_bytes: primary_weights,
            workspace_bytes: primary_ws,
            reserve: vec![
                cuteafd_core::memory_policy::ReserveComponent {
                    name: "sampled baseline".into(),
                    bytes: cuda_ctx + all_pre,
                },
                cuteafd_core::memory_policy::ReserveComponent {
                    name: "graph reserve".into(),
                    bytes: primary_graph_reserve,
                },
                cuteafd_core::memory_policy::ReserveComponent {
                    name: "release padding".into(),
                    bytes: 100 * mib,
                },
            ],
            reserve_overridden: false,
            kv_bytes: primary_kv,
            other_bytes: 0,
        };
        let inputs = json!({
            "device.rtx0": primary_breakdown,
            "memory_reconciliation_provenance": { "devices": [{"device": 47}] }
        });
        let used = cuda_ctx
            + primary_weights
            + primary_kv
            + primary_ws
            + primary_graph_resident
            + all_pre;
        let free = total - used;

        let g_lfm3 = record_sidecar_owners(SidecarOwnerAccounting {
            sidecar: "lfm3".into(),
            device: 47,
            weights_bytes: lfm3_w,
            kv_bytes: lfm3_kv,
            workspace_bytes: lfm3_ws,
            graphs_bytes: lfm3_gr_res,
            graphs_resident_bytes: Some((lfm3_gr_live, lfm3_gr_live)),
            graph_namespace: None,
            other_bytes: 0,
            pool_tokens: 131_072,
            served_context: 131_072,
            pre_primary_baseline_bytes: lfm3_pre,
            ..Default::default()
        })
        .unwrap();
        let g_asr = record_sidecar_owners(SidecarOwnerAccounting {
            sidecar: "qwen3-asr".into(),
            device: 47,
            weights_bytes: asr_w,
            kv_bytes: asr_kv,
            workspace_bytes: asr_ws,
            graphs_bytes: 0,
            graphs_resident_bytes: Some((0, 0)),
            graph_namespace: None,
            other_bytes: 0,
            pool_tokens: 8_192,
            served_context: 8_192,
            pre_primary_baseline_bytes: asr_pre,
            ..Default::default()
        })
        .unwrap();
        let g_tts = record_sidecar_owners(SidecarOwnerAccounting {
            sidecar: "qwen3-tts".into(),
            device: 47,
            weights_bytes: tts_w,
            kv_bytes: tts_kv,
            workspace_bytes: tts_ws,
            graphs_bytes: 0,
            graphs_resident_bytes: Some((0, 0)),
            graph_namespace: None,
            other_bytes: 0,
            pool_tokens: 4_096,
            served_context: 4_096,
            pre_primary_baseline_bytes: tts_pre,
            ..Default::default()
        })
        .unwrap();

        let snap = capture_with(
            "ready",
            &inputs,
            &BTreeMap::new(),
            &|dev| Ok((dev == 47).then_some((free as usize, total as usize, 0))),
            &|dev, _| (dev == 47).then_some((primary_graph_resident, primary_graph_resident)),
        )
        .unwrap();
        let row = &snap["devices"][0];
        assert_eq!(row["delta_vs_measured"].as_i64(), Some(0));
        assert_eq!(row["beyond_half_padding"], json!(false));
        assert_eq!(row["owners"]["other_bytes"], json!(0));
        assert_eq!(row["sidecar_owners"].as_array().map(Vec::len), Some(3));
        drop(g_tts);
        drop(g_asr);
        drop(g_lfm3);
    }

    #[test]
    fn sidecar_reconcile_preserves_live_primary_graph_arena_when_primary_graph_reserve_is_zero() {
        let mib = 1u64 << 20;
        let total = 96_000 * mib;
        let primary_weights = 30_000 * mib;
        let primary_kv = 10_000 * mib;
        let primary_graph_resident = 256 * mib;
        let sidecar_weights = 1_745 * mib;
        let sidecar_kv = 792 * mib;
        let sidecar_graph_reserve = 512 * mib;
        let sidecar_graph_resident = 122 * mib;

        // Primary has NO admitted "graph reserve" component, yet has live
        // resident primary graph bytes (256 MiB) in its graph_charge sample.
        let used = primary_weights + primary_kv + primary_graph_resident
            + sidecar_weights + sidecar_kv + sidecar_graph_resident;
        let free = total - used;
        let primary_breakdown = cuteafd_core::memory_policy::DeviceBreakdown {
            device: "rtx0".into(),
            cap_bytes: total,
            weights_bytes: primary_weights,
            workspace_bytes: 0,
            reserve: vec![cuteafd_core::memory_policy::ReserveComponent {
                name: "release padding".into(),
                bytes: 100 * mib,
            }],
            reserve_overridden: false,
            kv_bytes: primary_kv,
            other_bytes: 0,
        };
        let inputs = json!({
            "device.rtx0": primary_breakdown,
            "memory_reconciliation_provenance": { "devices": [{"device": 43}] }
        });

        let guard = record_sidecar_owners(SidecarOwnerAccounting {
            sidecar: "lfm3".into(),
            device: 43,
            weights_bytes: sidecar_weights,
            kv_bytes: sidecar_kv,
            workspace_bytes: 0,
            graphs_bytes: sidecar_graph_reserve,
            graphs_resident_bytes: Some((sidecar_graph_resident, sidecar_graph_resident)),
            graph_namespace: None,
            other_bytes: 0,
            pool_tokens: 131_072,
            served_context: 131_072,
            ..Default::default()
        })
        .unwrap();

        let report = capture_with(
            "ready",
            &inputs,
            &BTreeMap::new(),
            &|dev| Ok((dev == 43).then_some((free as usize, total as usize, 0))),
            &|dev, _| (dev == 43).then_some((primary_graph_resident, primary_graph_resident)),
        )
        .unwrap();
        let row = &report["devices"][0];
        // Live primary graph residency (256 MiB) must be preserved as the base
        // when aggregating with sidecar residency (122 MiB) => 378 MiB total,
        // reconciling the device-wide sample to exact 0 drift.
        assert_eq!(
            row["graph_arena_bytes"].as_u64(),
            Some(primary_graph_resident + sidecar_graph_resident)
        );
        assert_eq!(row["graph_reserve_bytes"].as_u64(), Some(sidecar_graph_reserve));
        assert_eq!(row["delta_vs_measured"].as_i64(), Some(0));
        drop(guard);
    }

    #[test]
    fn sidecar_reconcile_fails_closed_when_namespaced_graph_cache_disappears() {
        let mib = 1u64 << 20;
        let total = 96_000 * mib;
        let primary_weights = 30_000 * mib;
        let primary_kv = 10_000 * mib;
        let sidecar_weights = 1_745 * mib;
        let sidecar_kv = 792 * mib;
        let sidecar_graph_reserve = 512 * mib;
        let stale_prewarm_resident = 122 * mib;

        let used = primary_weights + primary_kv + sidecar_weights + sidecar_kv + stale_prewarm_resident;
        let free = total - used;
        let primary_breakdown = cuteafd_core::memory_policy::DeviceBreakdown {
            device: "rtx0".into(),
            cap_bytes: total,
            weights_bytes: primary_weights,
            workspace_bytes: 0,
            reserve: vec![cuteafd_core::memory_policy::ReserveComponent {
                name: "release padding".into(),
                bytes: 100 * mib,
            }],
            reserve_overridden: false,
            kv_bytes: primary_kv,
            other_bytes: 0,
        };
        let inputs = json!({
            "device.rtx0": primary_breakdown,
            "memory_reconciliation_provenance": { "devices": [{"device": 44}] }
        });

        // A live graph_namespace is configured, but no DeviceCache exists in that
        // namespace (e.g. sidecar exited/dropped). Must NOT fall back to the stale
        // one-time prewarm `graphs_resident_bytes` value!
        let guard = record_sidecar_owners(SidecarOwnerAccounting {
            sidecar: "lfm3".into(),
            device: 44,
            weights_bytes: sidecar_weights,
            kv_bytes: sidecar_kv,
            workspace_bytes: 0,
            graphs_bytes: sidecar_graph_reserve,
            graphs_resident_bytes: Some((stale_prewarm_resident, stale_prewarm_resident)),
            graph_namespace: Some("sidecar/lfm3-exited-test".into()),
            other_bytes: 0,
            pool_tokens: 131_072,
            served_context: 131_072,
            ..Default::default()
        })
        .unwrap();

        let report = capture_with(
            "ready",
            &inputs,
            &BTreeMap::new(),
            &|dev| Ok((dev == 44).then_some((free as usize, total as usize, 0))),
            &|_, _| None,
        )
        .unwrap();
        let row = &report["devices"][0];
        assert!(
            row["graph_arena_bytes"].is_null(),
            "missing live namespaced cache must not reuse stale prewarm bytes: {row}"
        );
        assert!(row["delta_vs_measured"].is_null());
        assert!(row["graph_measurement_unavailable_reason"].is_string());
        assert!(row["sidecar_owners"][0]["graphs_resident_bytes"].is_null());
        drop(guard);
    }

    #[test]
    fn sidecar_only_and_combined_media_sidecar_ranks_qualify_and_fail_closed() -> Result<()> {
        use cuteafd_core::memory_policy::{DeviceBreakdown, ReserveComponent};
        let gb10 = 130_594_156_544u64;
        let bound = DEFAULT_SPARK_QUALIFICATION_BOUND_BYTES;
        let sc_native = 2_625_000_000u64;
        let sc_blas = 226_183_168u64;
        let sc_total = 2_941_000_000u64;
        let pre = [120u64 << 30, 121 << 30];

        let build_sidecar_only = |drop: u64, base_override: Option<u64>, reserved: u64, spark_other: u64| -> Value {
            let post1 = pre[1] - drop;
            let admitted1 = (pre[1] - sc_total).min(post1);
            let witnesses = vec![
                PreweightRankWitness {
                    rank: 0, session_id: 0x7001, arch: "sm_121".into(),
                    physical_bytes: gb10, logical_bytes: gb10, reserve_bytes: 0,
                    phase: "pre_media_preweight".into(),
                    admitted_free_bytes: pre[0], sampled_free_bytes: pre[0],
                    pre_media_free_bytes: None, media_reserved_bytes: 0,
                    planned_vision_bytes: None, planned_native_ledger_bytes: None, planned_blas_bytes: None,
                    planned_vision_driver_page_tables_bytes: None,
                    planned_sidecar_bytes: None, planned_sidecar_native_ledger_bytes: None, planned_sidecar_blas_bytes: None,
                    source: "spark0".into(),
                },
                PreweightRankWitness {
                    rank: 1, session_id: 0x7002, arch: "sm_121".into(),
                    physical_bytes: gb10, logical_bytes: gb10, reserve_bytes: 0,
                    phase: "post_media_preweight".into(),
                    admitted_free_bytes: admitted1, sampled_free_bytes: post1,
                    pre_media_free_bytes: Some(pre[1]), media_reserved_bytes: reserved,
                    planned_vision_bytes: None, planned_native_ledger_bytes: None, planned_blas_bytes: None,
                    planned_vision_driver_page_tables_bytes: None,
                    planned_sidecar_bytes: Some(sc_total),
                    planned_sidecar_native_ledger_bytes: Some(sc_native),
                    planned_sidecar_blas_bytes: Some(sc_blas),
                    source: "spark1".into(),
                },
            ];
            let provenance = json!({
                "schema_version": 1,
                "family": "qwen4_moe",
                "devices": [{"device": 0, "total_bytes": 96u64 << 30}],
                "spark_world": 2,
                "bound_spark_sessions": [0x7001u64, 0x7002u64],
                "spark_preweight": witnesses,
                "serving_encoder": Value::Null,
            });
            let rtx_owners = DeviceBreakdown {
                device: "rtx0".into(), cap_bytes: 96 << 30, weights_bytes: 12 << 30,
                workspace_bytes: 2 << 30, kv_bytes: 8 << 30, other_bytes: 0,
                reserve_overridden: false,
                reserve: vec![ReserveComponent { name: "release padding".into(), bytes: 512 << 20 }],
            };
            let mut inputs = json!({
                "memory_reconciliation_provenance": provenance,
                "device.rtx0": rtx_owners,
            });
            let mut worker_samples = BTreeMap::new();
            for rank in 0..2usize {
                let owners = DeviceBreakdown {
                    device: format!("spark{rank}"), cap_bytes: gb10, weights_bytes: 10 << 30,
                    workspace_bytes: 1 << 30, kv_bytes: 0, other_bytes: if rank == 1 { spark_other } else { 0 },
                    reserve_overridden: false, reserve: vec![],
                };
                inputs[format!("device.spark{rank}")] = json!(owners);
                let base = if rank == 1 { base_override.unwrap_or(post1) } else { pre[0] };
                let ready_free = base - (11u64 << 30);
                worker_samples.insert(rank as u32, json!({
                    "owners": owners,
                    "owner_ledger": {"mapped_ring_bytes": 0},
                    "admission_sample": {"total_bytes": gb10, "free_bytes": ready_free},
                    "physical_sample": {
                        "cuda_used_bytes": gb10 - ready_free,
                        "baseline_allocatable_free_bytes": base,
                        "after_expert_modules_allocatable_free_bytes": base,
                        "endpoint_rings_allocated": true,
                        "worker_session_id": 0x7001u64 + (rank as u64),
                    }
                }));
            }
            let rtx_free = ((96u64 << 30) - (22u64 << 30)) as usize;
            let ready = capture_with("ready", &inputs, &worker_samples,
                &|_| Ok(Some((rtx_free, (96u64 << 30) as usize, 0))),
                &|_, _| Some((0, 0))).unwrap();
            json!({"schema_version": 1, "ready": ready, "first_request": null})
        };

        // 1. Sidecar-only rank (Qwen4 FITQ 2 / no vision encoder): `expectation_from_provenance`
        //    classifies rank 1 as sidecar-only (not vision media), so `serving_encoder: null` PASSES.
        let lazy_snap = build_sidecar_only(sc_native, None, sc_native, 0);
        let expect = expectation_from_provenance(
            &lazy_snap["ready"]["devices"][1]["provenance"]["coordinator"],
            false,
        ).unwrap();
        assert!(expect.media_spark_ranks.is_empty());
        assert_eq!(expect.sidecar_spark_ranks, BTreeSet::from([1]));
        let report = qualify_snapshot(&lazy_snap, &expect)?;
        assert!(report.passed);
        assert_eq!(report.spark_ranks[1].interval1_planned_vision_bytes, None);
        assert_eq!(report.spark_ranks[1].interval1_planned_sidecar_bytes, Some(sc_total));
        assert_eq!(report.spark_ranks[1].interval1_effective_expert_free_bytes, Some(pre[1] - sc_total));

        // Eager drop PASSES too.
        let eager_snap = build_sidecar_only(sc_total, None, sc_native, 0);
        qualify_snapshot(&eager_snap, &expect)?;

        // Excess Interval 1 drop, under-reservation, phase confusion (baseline jumping back up to
        // pre_media even when same-PID quiet), and nonzero `other_bytes` all FAIL CLOSED.
        assert!(qualify_snapshot(&build_sidecar_only(sc_total + bound + 1, None, sc_native, 0), &expect).is_err());
        assert!(qualify_snapshot(&build_sidecar_only(sc_native, None, sc_native - 1, 0), &expect).is_err());
        assert!(qualify_snapshot(&build_sidecar_only(sc_native, None, sc_native, 1), &expect).is_err());
        let mut phase_confused = build_sidecar_only(sc_native, Some(pre[1]), sc_native, 0);
        for row in phase_confused["ready"]["devices"].as_array_mut().unwrap() {
            if row["device"] == "spark1" {
                row["preweight_to_baseline_device_delta_bytes"] = json!(0);
                row["preweight_to_baseline_pinned_delta_bytes"] = json!(0);
                row["preweight_to_baseline_rss_delta_bytes"] = json!(0);
            }
        }
        assert!(qualify_snapshot(&phase_confused, &expect).is_err());

        // Unexpected `planned_vision_driver_page_tables_bytes` on sidecar-only rank fails closed.
        let mut sidecar_dpt = lazy_snap.clone();
        for row in sidecar_dpt["ready"]["devices"].as_array_mut().unwrap() {
            if row["device"] == "spark0" {
                row["provenance"]["coordinator"]["spark_preweight"][1]["planned_vision_driver_page_tables_bytes"] = json!(1u64);
            }
        }
        let sidecar_dpt_err = qualify_snapshot(&sidecar_dpt, &expect)
            .expect_err("sidecar-only rank with planned_vision_driver_page_tables_bytes must fail closed");
        let sidecar_dpt_failure = sidecar_dpt_err.downcast::<QualificationFailure>().expect("QualificationFailure");
        assert!(
            sidecar_dpt_failure.0.violations.iter().any(|v| v.contains("unexpected vision witness fields")),
            "unexpected violations: {:?}",
            sidecar_dpt_failure.0.violations
        );

        // 2. Combined vision + sidecar on rank 1: `expectation_from_provenance` includes rank 1 in
        //    BOTH `media_spark_ranks` and `sidecar_spark_ranks`, validating `serving_encoder` and
        //    reconciling `admitted_free = min(pre - M_sidecar, post + M_vision)`.
        let vis_native = 2_500_000_000u64;
        let vis_blas = 230_000_000u64;
        let vis_dpt = cuteafd_core::memory_layout::spark_arena_driver_overhead_bytes(vis_native);
        let vis_total = vis_native + vis_blas + vis_dpt;
        let combined_post1 = pre[1] - vis_native - sc_native;
        let combined_admitted1 = (pre[1] - sc_total).min(combined_post1.saturating_add(vis_total));
        assert_eq!(combined_admitted1, pre[1] - sc_total);
        let combined_witnesses = vec![
            PreweightRankWitness {
                rank: 0, session_id: 0x7101, arch: "sm_121".into(),
                physical_bytes: gb10, logical_bytes: gb10, reserve_bytes: 0,
                phase: "pre_media_preweight".into(),
                admitted_free_bytes: pre[0], sampled_free_bytes: pre[0],
                pre_media_free_bytes: None, media_reserved_bytes: 0,
                planned_vision_bytes: None, planned_native_ledger_bytes: None, planned_blas_bytes: None,
                planned_vision_driver_page_tables_bytes: None,
                planned_sidecar_bytes: None, planned_sidecar_native_ledger_bytes: None, planned_sidecar_blas_bytes: None,
                source: "spark0".into(),
            },
            PreweightRankWitness {
                rank: 1, session_id: 0x7102, arch: "sm_121".into(),
                physical_bytes: gb10, logical_bytes: gb10, reserve_bytes: 0,
                phase: "post_media_preweight".into(),
                admitted_free_bytes: combined_admitted1, sampled_free_bytes: combined_post1,
                pre_media_free_bytes: Some(pre[1]), media_reserved_bytes: vis_native + sc_native,
                planned_vision_bytes: Some(vis_total), planned_native_ledger_bytes: Some(vis_native),
                planned_blas_bytes: Some(vis_blas),
                planned_vision_driver_page_tables_bytes: Some(vis_dpt),
                planned_sidecar_bytes: Some(sc_total),
                planned_sidecar_native_ledger_bytes: Some(sc_native),
                planned_sidecar_blas_bytes: Some(sc_blas),
                source: "spark1".into(),
            },
        ];
        let combined_prov = json!({
            "schema_version": 1,
            "family": "qwen4_moe",
            "devices": [{"device": 0, "total_bytes": 96u64 << 30}],
            "spark_world": 2,
            "bound_spark_sessions": [0x7101u64, 0x7102u64],
            "spark_preweight": combined_witnesses,
            "serving_encoder": {
                "kind": {"spark": 1},
                "spark_ranks": [1],
            },
        });
        let rtx_owners = DeviceBreakdown {
            device: "rtx0".into(), cap_bytes: 96 << 30, weights_bytes: 12 << 30,
            workspace_bytes: 2 << 30, kv_bytes: 8 << 30, other_bytes: 0,
            reserve_overridden: false,
            reserve: vec![ReserveComponent { name: "release padding".into(), bytes: 512 << 20 }],
        };
        let mut combined_inputs = json!({
            "memory_reconciliation_provenance": combined_prov,
            "device.rtx0": rtx_owners,
        });
        let mut combined_workers = BTreeMap::new();
        for rank in 0..2usize {
            let owners = DeviceBreakdown {
                device: format!("spark{rank}"), cap_bytes: gb10, weights_bytes: 10 << 30,
                workspace_bytes: 1 << 30, kv_bytes: 0, other_bytes: 0,
                reserve_overridden: false, reserve: vec![],
            };
            combined_inputs[format!("device.spark{rank}")] = json!(owners);
            let base = if rank == 1 { combined_post1 } else { pre[0] };
            let ready_free = base - (11u64 << 30);
            combined_workers.insert(rank as u32, json!({
                "owners": owners,
                "owner_ledger": {"mapped_ring_bytes": 0},
                "admission_sample": {"total_bytes": gb10, "free_bytes": ready_free},
                "physical_sample": {
                    "cuda_used_bytes": gb10 - ready_free,
                    "baseline_allocatable_free_bytes": base,
                    "after_expert_modules_allocatable_free_bytes": base,
                    "endpoint_rings_allocated": true,
                    "worker_session_id": 0x7101u64 + (rank as u64),
                }
            }));
        }
        let rtx_free = ((96u64 << 30) - (22u64 << 30)) as usize;
        let combined_ready = capture_with("ready", &combined_inputs, &combined_workers,
            &|_| Ok(Some((rtx_free, (96u64 << 30) as usize, 0))),
            &|_, _| Some((0, 0))).unwrap();
        let combined_snap = json!({"schema_version": 1, "ready": combined_ready, "first_request": null});
        let combined_expect = expectation_from_provenance(
            &combined_snap["ready"]["devices"][1]["provenance"]["coordinator"],
            false,
        ).unwrap();
        assert_eq!(combined_expect.media_spark_ranks, BTreeSet::from([1]));
        assert_eq!(combined_expect.sidecar_spark_ranks, BTreeSet::from([1]));
        let combined_report = qualify_snapshot(&combined_snap, &combined_expect)?;
        assert!(combined_report.passed);
        assert_eq!(combined_report.spark_ranks[1].interval1_planned_vision_bytes, Some(vis_total));
        assert_eq!(combined_report.spark_ranks[1].interval1_planned_sidecar_bytes, Some(sc_total));
        assert_eq!(
            combined_report.spark_ranks[1].interval1_effective_expert_free_bytes,
            Some(pre[1] - sc_total - vis_total)
        );

        Ok(())
    }

    #[test]
    fn device_needs_eager_blas_reserve_handles_static_lfm3_vs_asr_tts_and_mc() -> Result<()> {
        let dev = 94i32;
        let fp8_inputs = json!({
            "device.rtx0": {
                "reserve": [
                    {"name": "BLAS device initialization", "bytes": 2u64 << 20},
                    {"name": "sampled baseline", "bytes": 680u64 << 20}
                ]
            }
        });
        let mc_inputs = json!({
            "device.rtx0": {
                "reserve": [
                    {"name": "sampled baseline", "bytes": 680u64 << 20}
                ]
            }
        });
        let already_recorded_inputs = json!({
            "device.rtx0": {
                "reserve": [
                    {"name": "BLAS device initialization", "bytes": 2u64 << 20},
                    {"name": EAGER_BLAS_INIT_RESERVE_NAME, "bytes": 244u64 << 20}
                ]
            }
        });

        // MC checkpoint with 0 B BLAS reserve never receives EAGER BLAS reserve.
        assert!(!inputs_need_eager_blas_reserve(&mc_inputs, 0, dev));
        // Already-recorded reserve is idempotent.
        assert!(!inputs_need_eager_blas_reserve(&already_recorded_inputs, 0, dev));
        // DFlash2's vocabulary handle preloads the modules only on the sidecar's GPU.
        let lfm3 = |device, pre_primary_cublas_initialized| record_sidecar_owners(SidecarOwnerAccounting {
            sidecar: "lfm3".into(),
            device,
            weights_bytes: 1800 << 20,
            kv_bytes: 512 << 20,
            workspace_bytes: 256 << 20,
            pre_primary_baseline_bytes: (1800 + 512 + 256) << 20,
            pre_primary_cublas_initialized,
            ..Default::default()
        });
        let _g_lfm3 = lfm3(dev, false)?;
        let _g_dflash2 = lfm3(dev + 1, true)?;
        assert!(inputs_need_eager_blas_reserve(&fp8_inputs, 0, dev));
        assert!(!inputs_need_eager_blas_reserve(&fp8_inputs, 0, dev + 1));

        // Co-resident pre-primary Qwen3-ASR (`pre_primary_cublas_initialized=true`) already paid
        // EAGER cuBLAS init inside `"sampled baseline"`, so primary must not double-charge.
        let _g_asr = record_sidecar_owners(SidecarOwnerAccounting {
            sidecar: "qwen3-asr".into(),
            device: dev,
            weights_bytes: 1200 << 20,
            kv_bytes: 128 << 20,
            workspace_bytes: 128 << 20,
            pre_primary_baseline_bytes: (1200 + 128 + 128) << 20,
            pre_primary_cublas_initialized: true,
            ..Default::default()
        })?;
        assert!(!inputs_need_eager_blas_reserve(&fp8_inputs, 0, dev));
        Ok(())
    }
}
