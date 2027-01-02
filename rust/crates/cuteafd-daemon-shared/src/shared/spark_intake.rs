//! Where the Spark ranks' routed-expert partials arrive on the coordinator.
//!
//! Each prefill/decode transport owns a [`SparkIntake`]: one device plane per
//! rank that the compact reducer sums (with the shared expert) after a wave.
//! How the rows reach those planes is chosen once per process
//! ([`IntakeMode`], `CUTEAFD_SPARK_INTAKE`):
//!
//! - `gpu`: the NIC writes payloads straight into the planes (GPUDirect RDMA
//!   over dma-buf; see `cuteafd_transport::DeviceLanding`). No host copy, no
//!   upload.
//! - `pinned`: payloads stay in the transport's pinned receive slots and are
//!   uploaded from there on a copy stream as they arrive; the compute stream
//!   only waits for those copies before the reduce. Decode-sized waves (up to
//!   1 MiB) take the host path instead: their copies are cheaper than slot
//!   retention and a cross-stream wait.
//! - `host`: the original path: payloads are copied into a pinned staging
//!   buffer and uploaded on the compute stream after the wave.
//!
//! `auto` (the default) probes dma-buf landing once at startup (a loopback
//! QP pair timing sends into device vs pinned host memory, and pinned host to
//! device copies) and picks `gpu` when the NIC lands in device memory at
//! least [`GPU_SHARE_OF_PINNED`] of the pinned path's store-and-forward rate
//! (NIC into host memory, then the H2D copy), `pinned` otherwise. On raptor
//! the NIC writes GPU memory at ~19.6 GB/s (cross-root-complex peer writes)
//! against ~52 GB/s into host memory, yet landing wins end to end at every
//! wave size measured: device landing takes no host memory bandwidth, CPU,
//! copy engine or receive-slot retention, and prefill lanes overlap each
//! wave's wire time with the other lanes' GPU work, so a wave's standalone
//! landing time (18 ms for V4 Pro TP6's 352 MB) is not on the critical path.
//! An unusable capability probe selects `pinned` and says why. Once `gpu`
//! is selected, range alignment or registration failure refuses startup;
//! the selected path never silently changes to pinned receives.
use crate::shared::memory::{DeviceAllocation, HostAllocation};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, CuteafdHostBuffer, NativeLibrary};
use cuteafd_transport::expert::{SparkExperts, SparkExpertWave, WaveReceipt};
use cuteafd_transport::{DeviceLanding, GpuLandingProbe, VerbsHostProtocolV2ResponsePayload};
use crate::shared::wave_geometry::SlotGeometry;
use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};
use crate::shared::memory::Tag;

/// Most ranks a compact reduction sums.
pub const MAX_INTAKE_RANKS: usize = 8;

/// Waves up to this many partial bytes (all ranks) are small: pinned mode
/// stages them, and uploads that remain go on the compute stream.
const SMALL_WAVE_BYTES: usize = 1 << 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum IntakeMode {
    Host,
    Pinned,
    Gpu,
}

impl IntakeMode {
    fn planner_mode(self) -> cuteafd_loader_placement::placement::SparkIntakeMode {
        use cuteafd_loader_placement::placement::SparkIntakeMode;
        match self { Self::Host => SparkIntakeMode::Host, Self::Pinned => SparkIntakeMode::Pinned,
            Self::Gpu => SparkIntakeMode::Gpu }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Host => "host",
            Self::Pinned => "pinned",
            Self::Gpu => "gpu",
        }
    }
}

/// The resolved intake setting for a `(NIC, GPU)` landing route, its probe, and why.
#[derive(Debug, Clone, serde::Serialize)]
pub struct IntakeChoice {
    /// `CUTEAFD_SPARK_INTAKE` (auto, gpu, pinned or host).
    pub setting: String,
    /// The mode before a transport's wave size is known: `auto` resolves
    /// `gpu` per transport ([`Self::mode_for`]).
    pub mode: IntakeMode,
    pub reason: String,
    pub probe: Option<GpuLandingProbe>,
    /// Pinned host to device copy rate, GB/s (the pinned path's second leg).
    pub h2d_gbps: Option<f64>,
}

/// `auto` lands in device memory when the probed landing rate is at least
/// this share of the pinned path's store-and-forward rate
/// ([`pinned_path_gbps`]). Measured end to end, landing won at shares 0.53
/// (loopback on GPU1, GLM 5.3 Flash TP4 8K prefill 566 -> 541 ms, per-wave
/// 6.4 vs 12.0 ms) and 0.71 (raptor GPU0 + Sparks, landing 19.6 GB/s, host
/// 52.4, H2D 57.6: GLM 5.3 Flash TP4 5329 -> 5477 tok/s, V4 Pro TP6 1502 ->
/// 1650 tok/s, C1 decode +2-3%), the win growing with the wave (134 -> 352
/// MB); below half nothing was measured.
pub const GPU_SHARE_OF_PINNED: f64 = 0.5;

/// The pinned path's rate for a wave: every byte lands in host memory and
/// then crosses to the GPU, and a rank's upload starts only once its rows
/// have landed, so the legs add up per byte.
pub fn pinned_path_gbps(host_gbps: f64, h2d_gbps: f64) -> f64 {
    1.0 / (1.0 / host_gbps + 1.0 / h2d_gbps)
}

/// Whether `auto` lands in device memory at the probed rates (landing
/// verified), and the rates it compared.
fn gpu_wins(probe: &GpuLandingProbe, h2d_gbps: Option<f64>) -> (bool, String) {
    match h2d_gbps {
        Some(h2d) if probe.gpu_gbps > 0.0 && probe.host_gbps > 0.0 && h2d > 0.0 => {
            let pinned = pinned_path_gbps(probe.host_gbps, h2d);
            let share = probe.gpu_gbps / pinned;
            (share >= GPU_SHARE_OF_PINNED, format!("landing {:.1} GB/s = {share:.2} of the pinned path's {pinned:.1} \
                (host {:.1}, H2D {h2d:.1}; gpu from {GPU_SHARE_OF_PINNED})", probe.gpu_gbps, probe.host_gbps))
        }
        _ => (probe.gpu_gbps > 0.0, format!("landing {:.1} GB/s (pinned path not probed)", probe.gpu_gbps)),
    }
}

impl IntakeChoice {
    /// The mode for a transport whose full wave carries `wave_bytes` (the
    /// same for every wave size; logged with the probed landing time).
    pub fn mode_for(&self, wave_bytes: usize) -> (IntakeMode, String) {
        match (&self.probe, self.mode) {
            (Some(probe), IntakeMode::Gpu) if probe.gpu_gbps > 0.0 => {
                let ms = wave_bytes as f64 / (probe.gpu_gbps * 1e6);
                (IntakeMode::Gpu, format!("{} ({:.0} MB waves land in {ms:.1} ms)", self.reason, wave_bytes as f64 / 1e6))
            }
            _ => (self.mode, self.reason.clone()),
        }
    }
}

/// The RDMA device, port and source GID a landing probe binds: chosen by the
/// address that reaches the Spark peers, never by device or GID table order.
///
/// Carrying the optional peer identity lets [`choose_mode`] freeze route-lookup
/// failures per `(setting, cuda_device, peer)` so one unreachable peer on GPU N
/// never poisons another peer routed through a healthy NIC on GPU N.
#[derive(Clone, Copy)]
pub struct LandingRoute<'r> {
    peer: Option<std::net::SocketAddr>,
    resolve: &'r dyn Fn() -> Result<cuteafd_transport::fabric::RdmaSelection>,
}

impl<'r> LandingRoute<'r> {
    pub fn new(
        peer: Option<std::net::SocketAddr>,
        resolve: &'r dyn Fn() -> Result<cuteafd_transport::fabric::RdmaSelection>,
    ) -> Self {
        Self { peer, resolve }
    }

    fn resolve(&self) -> Result<cuteafd_transport::fabric::RdmaSelection> {
        (self.resolve)()
    }
}

fn landing_probe_forced_unavailable() -> bool {
    std::env::var("CUTEAFD_GPU_LANDING_PROBE").is_ok_and(|v| v == "unavailable")
}

fn log_gpu_landing_probe(rdma: &cuteafd_transport::fabric::RdmaSelection, probe: &GpuLandingProbe,
    link: Option<&LandingPcieLink>) {
    let rdma_root_bus = if probe.rdma_root_bus.is_empty() { "unknown" } else { probe.rdma_root_bus.as_str() };
    let gpu_root_bus = if probe.gpu_root_bus.is_empty() { "unknown" } else { probe.gpu_root_bus.as_str() };
    tracing::info!(
        cuda_device = probe.cuda_device,
        rdma_device = %rdma.device,
        port = rdma.port,
        gid_index = rdma.gid_index,
        writes_ordering = probe.writes_ordering,
        can_flush_remote_writes = probe.can_flush_remote_writes,
        flush_writes_options = probe.flush_writes_options,
        same_root_complex = probe.same_root_complex,
        rdma_root_bus = %rdma_root_bus,
        gpu_root_bus = %gpu_root_bus,
        gpu_gbps = probe.gpu_gbps,
        host_gbps = probe.host_gbps,
        pcie_generation = ?link.and_then(|link| link.generation),
        pcie_width = ?link.and_then(|link| link.width),
        usable = probe.usable(),
        "GPU landing probe"
    );
}

fn probe_gpu_landing_for_route(library: &NativeLibrary,
    rdma: &cuteafd_transport::fabric::RdmaSelection) -> Result<GpuLandingProbe> {
    ensure!(!landing_probe_forced_unavailable(), "GPU landing probe forced unavailable");
    let probe = cuteafd_transport::gpu_landing_probe(library, rdma, 64 << 20, 8)?;
    let link = landing_pcie_link(library);
    log_gpu_landing_probe(rdma, &probe, link.as_ref());
    Ok(probe)
}

/// Probes dma-buf GPU landing (64 MiB loopback sends) on the current device,
/// over `route`'s device, port and source GID.
pub fn probe_gpu_landing(library: &NativeLibrary, route: LandingRoute<'_>) -> Result<GpuLandingProbe> {
    ensure!(!landing_probe_forced_unavailable(), "GPU landing probe forced unavailable");
    let rdma = route.resolve()?;
    probe_gpu_landing_for_route(library, &rdma)
}

fn device_choice_available(choice: &IntakeChoice) -> bool {
    choice.mode == IntakeMode::Gpu
}

/// Intake choice for executors whose receive uploads do not overlap compute.
/// Explicit settings still win; only the automatic default is constrained.
#[derive(Debug, Clone, Copy)]
pub enum IntakePreference { Probed, Pinned }

fn preferred_choice(mut choice: IntakeChoice, preference: IntakePreference) -> IntakeChoice {
    if choice.setting == "auto" && matches!(preference, IntakePreference::Pinned) {
        choice.mode = IntakeMode::Pinned;
        choice.reason = format!("executor retains pinned uploads; {}", choice.reason);
    }
    choice
}

pub fn choose_preferred_mode(library: &NativeLibrary, route: LandingRoute<'_>, preference: IntakePreference)
    -> Result<IntakeChoice> {
    choose_mode(library, route).map(|choice| preferred_choice(choice, preference))
}

pub fn preferred_device_exchange_available(library: &NativeLibrary, route: LandingRoute<'_>,
    preference: IntakePreference) -> Result<bool> {
    Ok(device_choice_available(&choose_preferred_mode(library, route, preference)?))
}

/// Optional device-driven exchange must not turn a failed landing probe into
/// a startup error. The existing pinned transport remains the fallback.
pub fn device_exchange_available(library: &NativeLibrary, route: LandingRoute<'_>) -> Result<bool> {
    let choice = choose_mode(library, route)?;
    let available = device_choice_available(&choice);
    if !available {
        tracing::warn!(reason = %choice.reason, "GPU exchange unavailable; retaining pinned-host Spark intake");
    }
    Ok(available)
}

/// Pinned host to device copy rate on the current device, GB/s: eight
/// 64 MiB copies after one warm-up, on a stream of their own.
pub fn probe_h2d(library: &NativeLibrary) -> Result<f64> {
    let _memory_scope = cuteafd_ffi::memory_ledger::scope("probe");
    const BYTES: usize = 64 << 20;
    let host = HostAllocation::new(library, BYTES, Tag::staging("shared/intake-probe"))?;
    let device = DeviceAllocation::new(library, BYTES, Tag::workspace("shared/intake-probe"))?;
    let stream = library.cuda_stream_create()?;
    let timed = (|| -> Result<f64> {
        let mut started = std::time::Instant::now();
        for copy in 0..9 {
            // SAFETY: both buffers hold BYTES and outlive the stream sync below.
            unsafe { library.copy_host_buffer_h2d_async(device.buffer, host.buffer, BYTES, stream)? };
            if copy == 0 {
                // SAFETY: the stream was created above.
                unsafe { library.cuda_stream_synchronize(stream)? };
                started = std::time::Instant::now();
            }
        }
        // SAFETY: as above.
        unsafe { library.cuda_stream_synchronize(stream)? };
        Ok(8.0 * BYTES as f64 / started.elapsed().as_secs_f64() / 1e9)
    })();
    // SAFETY: the stream is idle (synchronized, or its copies failed to queue).
    unsafe {
        let _ = library.cuda_stream_synchronize(stream);
        library.cuda_stream_destroy(stream)?;
    }
    timed
}

/// Exercise the copy engine and PCIe link before timing peer writes.
fn warm_landing_link(library: &NativeLibrary) -> Result<()> {
    probe_h2d(library).map(|_| ())
}

fn resolve_landing_probe(setting: &str, probe: &Result<GpuLandingProbe>, h2d: Option<f64>) -> (IntakeMode, String) {
    match probe {
        Err(error) => (IntakeMode::Pinned, format!("GPU landing probe failed: {error:#}")),
        Ok(p) if !p.usable() => (IntakeMode::Pinned, format!("GPU landing unusable: {}{}",
            p.error.as_deref().unwrap_or(&p.status),
            if p.registered && p.writes_ordering < 100 { " (GPUDirect writes not ordered for kernels)" } else { "" })),
        Ok(p) if setting == "auto" => match gpu_wins(p, h2d) {
            (true, rates) => (IntakeMode::Gpu, format!("dma-buf landing verified, {rates}")),
            (false, rates) => (IntakeMode::Pinned, format!("dma-buf landing verified but slow, {rates}")),
        },
        Ok(p) => (IntakeMode::Gpu, format!("dma-buf landing verified, {:.1} GB/s into GPU vs {:.1} GB/s into host",
            p.gpu_gbps, p.host_gbps)),
    }
}

fn failed_landing_choice(setting: &str, error: anyhow::Error) -> IntakeChoice {
    let (mode, reason) = resolve_landing_probe(setting, &Err(error), None);
    IntakeChoice {
        setting: setting.to_string(),
        mode,
        reason,
        probe: None,
        h2d_gbps: None,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct LandingRouteKey {
    setting: String,
    cuda_device: i32,
    rdma_device: String,
    port: u32,
    gid_index: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum LandingPreKey {
    Device { setting: String },
    Route { setting: String, cuda_device: i32, peer: std::net::SocketAddr },
}

#[derive(Default)]
struct LandingChoiceCache {
    explicit: Mutex<Option<IntakeChoice>>,
    pre_key_failures: Mutex<std::collections::HashMap<LandingPreKey, Arc<Mutex<Option<IntakeChoice>>>>>,
    routes: Mutex<std::collections::HashMap<LandingRouteKey, Arc<OnceLock<IntakeChoice>>>>,
}

impl LandingChoiceCache {
    fn pre_key_slot(&self, key: LandingPreKey) -> Arc<Mutex<Option<IntakeChoice>>> {
        let mut pre_key = self.pre_key_failures.lock().unwrap_or_else(|e| e.into_inner());
        Arc::clone(pre_key.entry(key).or_insert_with(|| Arc::new(Mutex::new(None))))
    }

    /// Resolves a pre-key step (`forced_unavailable` / `cuda_get_device()` or
    /// peer-scoped `route()`) for `key`. Once a failure is cached for `key`,
    /// later calls return that frozen `IntakeChoice` without re-invoking
    /// `resolve` or logging again.
    fn resolve_pre_key_or<T>(
        &self,
        key: LandingPreKey,
        setting: &str,
        resolve: impl FnOnce() -> Result<T>,
    ) -> std::result::Result<T, (IntakeChoice, bool)> {
        let slot = self.pre_key_slot(key);
        let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(choice) = guard.as_ref() {
            return Err((choice.clone(), false));
        }
        match resolve() {
            Ok(value) => Ok(value),
            Err(error) => {
                let choice = failed_landing_choice(setting, error);
                *guard = Some(choice.clone());
                Err((choice, true))
            }
        }
    }

    fn get_or_init_route(&self, key: LandingRouteKey,
        probe: impl FnOnce() -> IntakeChoice) -> IntakeChoice {
        let slot = {
            let mut routes = self.routes.lock().unwrap_or_else(|e| e.into_inner());
            Arc::clone(routes.entry(key).or_insert_with(|| Arc::new(OnceLock::new())))
        };
        slot.get_or_init(probe).clone()
    }
}

fn choose_mode_in(cache: &LandingChoiceCache, setting: &str, library: &NativeLibrary,
    route: LandingRoute<'_>) -> Result<IntakeChoice> {
    choose_mode_with(
        cache,
        setting,
        landing_probe_forced_unavailable(),
        || library.cuda_get_device(),
        route,
        library,
    )
}

fn choose_mode_with(
    cache: &LandingChoiceCache,
    setting: &str,
    forced_unavailable: bool,
    get_device: impl FnOnce() -> Result<i32>,
    route: LandingRoute<'_>,
    library: &NativeLibrary,
) -> Result<IntakeChoice> {
    match setting {
        "host" | "pinned" => {
            let (choice, log) = {
                let mut explicit = cache.explicit.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(choice) = explicit.as_ref().filter(|choice| choice.setting == setting) {
                    (choice.clone(), false)
                } else {
                    let (mode, reason) = if setting == "host" {
                        (IntakeMode::Host, "CUTEAFD_SPARK_INTAKE=host".to_string())
                    } else {
                        (IntakeMode::Pinned, "CUTEAFD_SPARK_INTAKE=pinned".to_string())
                    };
                    let choice = IntakeChoice {
                        setting: setting.to_string(), mode, reason, probe: None, h2d_gbps: None,
                    };
                    *explicit = Some(choice.clone());
                    (choice, true)
                }
            };
            if log {
                tracing::info!(setting = %choice.setting, mode = choice.mode.name(), reason = %choice.reason,
                    "Spark partial intake");
            }
            Ok(choice)
        }
        "gpu" | "auto" => {
            let cuda_device = match cache.resolve_pre_key_or(
                LandingPreKey::Device { setting: setting.to_string() },
                setting,
                || {
                    ensure!(!forced_unavailable, "GPU landing probe forced unavailable");
                    get_device()
                },
            ) {
                Ok(device) => device,
                Err((choice, inserted)) => {
                    if inserted {
                        tracing::info!(setting = %choice.setting, mode = choice.mode.name(),
                            reason = %choice.reason, "Spark partial intake");
                    }
                    return Ok(choice);
                }
            };
            let rdma = match route.peer {
                Some(peer) => match cache.resolve_pre_key_or(
                    LandingPreKey::Route { setting: setting.to_string(), cuda_device, peer },
                    setting,
                    || route.resolve(),
                ) {
                    Ok(rdma) => rdma,
                    Err((choice, inserted)) => {
                        if inserted {
                            tracing::info!(cuda_device, %peer, setting = %choice.setting, mode = choice.mode.name(),
                                reason = %choice.reason, "Spark partial intake");
                        }
                        return Ok(choice);
                    }
                },
                None => match route.resolve() {
                    Ok(rdma) => rdma,
                    Err(error) => {
                        let choice = failed_landing_choice(setting, error);
                        tracing::info!(cuda_device, setting = %choice.setting, mode = choice.mode.name(),
                            reason = %choice.reason, "Spark partial intake");
                        return Ok(choice);
                    }
                },
            };
            let key = LandingRouteKey {
                setting: setting.to_string(),
                cuda_device,
                rdma_device: rdma.device.clone(),
                port: rdma.port,
                gid_index: rdma.gid_index,
            };
            let choice = cache.get_or_init_route(key, || {
                // Startup may leave the device/link idle during remote weight admission.
                // Time landing only after exercising the same H2D path as `fabric --warmup`.
                if let Err(error) = warm_landing_link(library) {
                    tracing::warn!("GPU landing warmup failed: {error:#}");
                }
                let probe = probe_gpu_landing_for_route(library, &rdma);
                let h2d = match (&probe, setting) {
                    (Ok(p), "auto") if p.usable() => probe_h2d(library)
                        .map_err(|error| tracing::warn!("H2D copy probe failed: {error:#}")).ok(),
                    _ => None,
                };
                let (mode, reason) = resolve_landing_probe(setting, &probe, h2d);
                let choice = IntakeChoice {
                    setting: setting.to_string(), mode, reason, probe: probe.ok(), h2d_gbps: h2d,
                };
                tracing::info!(
                    cuda_device,
                    rdma_device = %rdma.device,
                    port = rdma.port,
                    gid_index = rdma.gid_index,
                    setting = %choice.setting,
                    mode = choice.mode.name(),
                    reason = %choice.reason,
                    "Spark partial intake"
                );
                choice
            });
            Ok(choice)
        }
        other => anyhow::bail!("CUTEAFD_SPARK_INTAKE={other:?} is not one of auto, gpu, pinned, host"),
    }
}

/// Resolves `CUTEAFD_SPARK_INTAKE` (and probes dma-buf landing over `route`
/// for `auto` and `gpu`), cached per `(setting, cuda_device, rdma_device, port, gid_index)`,
/// with device-level failures (`forced_unavailable`, `cuda_get_device`) frozen per `setting`
/// and peer-scoped `route()` failures frozen per `(setting, cuda_device, peer)`.
pub fn choose_mode(library: &NativeLibrary, route: LandingRoute<'_>) -> Result<IntakeChoice> {
    static CHOICES: OnceLock<LandingChoiceCache> = OnceLock::new();
    let setting = std::env::var("CUTEAFD_SPARK_INTAKE").unwrap_or_else(|_| "auto".into());
    choose_mode_in(CHOICES.get_or_init(LandingChoiceCache::default), &setting, library, route)
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct LandingPcieLink {
    generation: Option<u32>,
    width: Option<u32>,
}

fn landing_pcie_link(library: &NativeLibrary) -> Option<LandingPcieLink> {
    let bus = library.cuda_device_pci_bus_id(library.cuda_get_device().ok()?)?;
    let nvml = cuteafd_ffi::nvml::Nvml::open().ok()?;
    let devices = nvml.devices().ok()?;
    let device = devices.iter().find(|device| device.identity.pci_bus_id.trim_start_matches('0')
        .eq_ignore_ascii_case(bus.trim_start_matches('0')))?;
    let (generation, width) = device.pcie_link();
    Some(LandingPcieLink { generation, width })
}

/// `cuteafd fabric`'s view of GPU landing on one CUDA device.
#[derive(Debug, Clone, serde::Serialize)]
pub struct FabricLanding {
    pub cuda_device: i32,
    pub pcie_before: Option<LandingPcieLink>,
    pub pcie_link: Option<LandingPcieLink>,
    pub probe: Option<GpuLandingProbe>,
    pub h2d_gbps: Option<f64>,
    pub error: Option<String>,
}

impl FabricLanding {
    pub fn summary(&self) -> String {
        match (&self.probe, &self.error) {
            (Some(p), _) if p.usable() => {
                let (gpu, rates) = gpu_wins(p, self.h2d_gbps);
                let link = self.pcie_link.as_ref().map(|link| format!("PCIe gen {} x{}",
                    link.generation.map_or("?".into(), |value| value.to_string()),
                    link.width.map_or("?".into(), |value| value.to_string())))
                    .unwrap_or_else(|| "PCIe unknown".into());
                format!("GPU landing (cuda {}, {}, {link}): dma-buf ok, loopback {rates}; intake auto: {}",
                    self.cuda_device, p.rdma_device, if gpu { "gpu" } else { "pinned" })
            }
            (Some(p), _) => format!("GPU landing (cuda {}): unusable ({}); intake auto: pinned", self.cuda_device,
                p.error.as_deref().unwrap_or(&p.status)),
            (None, Some(error)) => format!("GPU landing (cuda {}): not probed ({error}); intake auto: pinned",
                self.cuda_device),
            (None, None) => "GPU landing: not probed".into(),
        }
    }
}

/// The intake mode for a transport of `ranks` x `capacity` rows of
/// `row_bytes`, logged.
pub fn transport_mode(library: &NativeLibrary, route: LandingRoute<'_>, ranks: usize, capacity: usize,
    row_bytes: usize) -> Result<IntakeMode> {
    let (mode, reason) = choose_mode(library, route)?.mode_for(ranks * capacity * row_bytes);
    tracing::info!(mode = mode.name(), ranks, capacity, %reason, "Spark transport intake");
    Ok(mode)
}

/// The device, port and source GID `cuteafd fabric` probes landing on: the
/// address that reaches `peer`, or, without one, the only RoCE v2 address on
/// the host. Several candidates and no peer is refused rather than guessed.
fn fabric_landing_route(peer: Option<std::net::SocketAddr>) -> Result<cuteafd_transport::fabric::RdmaSelection> {
    let ports = cuteafd_transport::fabric::discover()?.ports;
    if let Some(peer) = peer {
        return cuteafd_transport::fabric::select_rdma_route(&ports, peer);
    }
    sole_rdma_address(&ports)
}

fn sole_rdma_address(ports: &[cuteafd_transport::fabric::RdmaPort]) -> Result<cuteafd_transport::fabric::RdmaSelection> {
    let candidates: Vec<_> = ports.iter().filter(|port| port.active && port.link_layer == "Ethernet")
        .flat_map(|port| port.roce_v2.iter().map(move |&(gid_index, address)| (port, gid_index, address))).collect();
    match candidates.as_slice() {
        [(port, gid_index, _)] => Ok(cuteafd_transport::fabric::RdmaSelection {
            device: port.device.clone(), port: port.port, gid_index: *gid_index }),
        [] => anyhow::bail!("no active RoCE v2 IPv4 address"),
        many => anyhow::bail!("{} RoCE v2 IPv4 addresses ({}); pass --landing-peer to pick the one that reaches the Sparks",
            many.len(), many.iter().map(|(port, _, address)| format!("{}:{address}", port.device)).collect::<Vec<_>>().join(", ")),
    }
}

/// Runs the GPU landing probe for `cuteafd fabric` when a native library is
/// given (or `CUTEAFD_NATIVE_LIB` names one).
pub fn fabric_probe(native_lib: Option<&std::path::Path>, device: i32, warmup: bool, repeats: u32,
    peer: Option<std::net::SocketAddr>) -> Vec<FabricLanding> {
    let library = (|| -> Result<NativeLibrary> {
        let path = native_lib.map(std::path::PathBuf::from)
            .or_else(|| std::env::var_os("CUTEAFD_NATIVE_LIB").map(std::path::PathBuf::from))
            .context("no native library (pass --native-lib or set CUTEAFD_NATIVE_LIB)")?;
        // SAFETY: a trusted image library, kept loaded across all repeats.
        let library = unsafe { NativeLibrary::load(&path) }?;
        library.cuda_set_device(device)?;
        Ok(library)
    })();
    (0..repeats.clamp(1, 5)).map(|_| {
        let pcie_before = library.as_ref().ok().and_then(landing_pcie_link);
        let result = (|| -> Result<(GpuLandingProbe, Option<f64>, Option<LandingPcieLink>)> {
            let library = library.as_ref().map_err(|error| anyhow::anyhow!("{error:#}"))?;
            if warmup { warm_landing_link(library)?; }
            let resolve_route = || fabric_landing_route(peer);
            let probe = probe_gpu_landing(library, LandingRoute::new(peer, &resolve_route))?;
            let pcie_link = landing_pcie_link(library);
            let h2d = probe_h2d(library).ok();
            Ok((probe, h2d, pcie_link))
        })();
        match result {
            Ok((probe, h2d_gbps, pcie_link)) => FabricLanding { cuda_device: device, pcie_before, pcie_link, probe: Some(probe), h2d_gbps, error: None },
            Err(error) => FabricLanding { cuda_device: device, pcie_before, pcie_link: None, probe: None, h2d_gbps: None, error: Some(format!("{error:#}")) },
        }
    }).collect()
}

/// One transport's rank planes and the machinery that fills them.
///
/// Each rank owns one range of `waves` return slots of `rows` rows
/// ([`SlotGeometry`], fixed for the intake's lifetime). Waves take
/// slots in dispatch order (`sequence % waves`), the same order the transport
/// receives them; a slot is reused only after the reduce that read its
/// previous wave (its own consumed event).
pub struct SparkIntake<'a> {
    library: &'a NativeLibrary,
    mode: IntakeMode,
    ranks: usize,
    /// Admitted rows of one return slot (the widest wave).
    rows: usize,
    row_bytes: usize,
    /// One allocation per rank holding its whole reserve range.
    planes: Vec<IntakePlane<'a>>,
    exchange_storage: RefCell<Option<std::rc::Rc<crate::shared::spark_waves::ExchangeStorage<'a>>>>,
    /// Admitted return slots (events, consumed fences).
    waves: usize,
    geometry: RefCell<SlotGeometry>,
    state: IntakeState,
    /// Host mode: every rank's plane back to back.
    staging: Option<RefCell<HostAllocation<'a>>>,
    /// Pinned/GPU modes: uploads from receive slots, off the compute stream.
    copy_stream: *mut c_void,
    copied: *mut c_void,
    /// Per slot: recorded after the reduce that read the slot's planes; a new
    /// wave may be dispatched into that slot only after it.
    consumed: Vec<*mut c_void>,
    /// Per slot: recorded on the copy stream once a prefill transport worker
    /// queued (or the NIC landed) every rank's rows of the slot's wave; the
    /// engine's stream waits on it before the reduce ([`crate::shared::spark_waves`]).
    landed: Vec<*mut c_void>,
    /// Receive slots whose uploads are queued; released before the next wave.
    held: Arc<Mutex<Vec<(usize, u32, VerbsHostProtocolV2ResponsePayload)>>>,
}

/// Owns the raw cudaMalloc while every consumer uses the aligned interior view.
struct IntakePlane<'a> {
    _allocation: DeviceAllocation<'a>,
    buffer: CuteafdDeviceBuffer,
}

struct IntakeState {
    dispatch_slot: Cell<usize>,
    receive_slot: Cell<usize>,
    consumed_pending: Vec<Cell<bool>>,
    copies_pending: Cell<bool>,
}
impl IntakeState {
    fn new(waves: usize) -> Self {
        Self { dispatch_slot: Cell::new(0), receive_slot: Cell::new(0),
            consumed_pending: (0..waves).map(|_| Cell::new(false)).collect(),
            copies_pending: Cell::new(false) }
    }

    fn before_dispatch(&self, wait_consumed: impl FnOnce(usize) -> Result<()>,
        release_uploads: impl FnOnce() -> Result<()>) -> Result<()> {
        self.before_dispatch_in(self.consumed_pending.len(), wait_consumed, release_uploads)
    }

    /// [`Self::before_dispatch`] when the current cut has `waves` slots.
    fn before_dispatch_in(&self, waves: usize, wait_consumed: impl FnOnce(usize) -> Result<()>,
        release_uploads: impl FnOnce() -> Result<()>) -> Result<()> {
        let slot = self.dispatch_slot.get();
        if self.consumed_pending[slot].get() {
            wait_consumed(slot)?;
            self.consumed_pending[slot].set(false);
        }
        release_uploads()?;
        self.dispatch_slot.set((slot + 1) % waves);
        Ok(())
    }

    fn release_uploads(&self, wait_copied: impl FnOnce() -> Result<()>,
        release: impl FnOnce() -> Result<()>) -> Result<()> {
        if self.copies_pending.get() {
            wait_copied()?;
            self.copies_pending.set(false);
        }
        release()
    }

    fn reset(&self, drain: impl FnOnce() -> Result<()>, reset_transport: impl FnOnce() -> Result<()>,
        release: impl FnOnce() -> Result<()>) -> Result<()> {
        drain()?;
        reset_transport()?;
        release()?;
        self.dispatch_slot.set(0);
        self.receive_slot.set(0);
        self.copies_pending.set(false);
        for pending in &self.consumed_pending { pending.set(false); }
        Ok(())
    }
}

impl<'a> SparkIntake<'a> {
    pub fn allocation_receipts(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
        name: &str) -> Result<()> {
        for (rank, plane) in self.planes.iter().enumerate() {
            inventory.backed_device(&format!("{name}.plane.{rank}"), plane.buffer, plane._allocation.buffer)?;
        }
        if let Some(storage) = self.exchange_storage.try_borrow()?.as_ref() {
            storage.allocation_receipts(inventory, &format!("{name}.exchange"))?;
        }
        if let Some(staging) = &self.staging {
            inventory.pinned(&format!("{name}.staging"), staging.try_borrow()?.buffer)?;
        }
        inventory.host(&format!("{name}.consumed"), &self.consumed)?;
        inventory.host(&format!("{name}.landed"), &self.landed)?;
        inventory.host(&format!("{name}.consumed_pending"), &self.state.consumed_pending)
    }

    pub fn new(library: &'a NativeLibrary, mode: IntakeMode, ranks: usize, rows: usize, row_bytes: usize)
        -> Result<Self> {
        Self::with_waves(library, mode, ranks, rows, row_bytes, 1)
    }

    /// `waves` return slots of `rows` rows, registered as one contiguous
    /// range of `waves * rows` rows per rank.
    pub fn with_waves(library: &'a NativeLibrary, mode: IntakeMode, ranks: usize, rows: usize,
        row_bytes: usize, waves: usize) -> Result<Self> {
        let _memory_scope = cuteafd_ffi::memory_ledger::scope("spark-intake");
        ensure!((1..=8).contains(&ranks), "{ranks} Spark ranks are outside the one-through-eight transport worlds");
        ensure!((1..=4).contains(&waves), "Spark intake admits 1..=4 return slots");
        let geometry = SlotGeometry::new(waves, rows)?;
        let reserve_rows = geometry.reserve_rows();
        let plane_bytes = rows.checked_mul(row_bytes).context("Spark intake plane size overflow")?;
        let logical_bytes = reserve_rows.checked_mul(row_bytes).context("Spark intake reserve size overflow")?;
        let reserve_bytes = usize::try_from(cuteafd_core::serving_capacity::spark_intake_allocation_bytes(
            u64::try_from(logical_bytes.max(256))?)?)?;
        let planes = (0..ranks).map(|rank| {
            let allocation = DeviceAllocation::new(library, reserve_bytes, Tag::transport("shared/spark-intake"))?;
            let (offset, bytes) = cuteafd_core::serving_capacity::spark_intake_export_range(
                allocation.buffer.ptr as u64, u64::try_from(logical_bytes.max(256))?)?;
            let (offset, bytes) = (usize::try_from(offset)?, usize::try_from(bytes)?);
            ensure!(offset.checked_add(bytes).is_some_and(|end| end <= allocation.buffer.bytes),
                "Spark intake aligned range exceeds raw allocation");
            let buffer = CuteafdDeviceBuffer {
                // SAFETY: the checked aligned interior range belongs to the retained raw allocation.
                ptr: unsafe { allocation.buffer.ptr.cast::<u8>().add(offset) }.cast(),
                bytes, ..allocation.buffer
            };
            tracing::info!(rank, waves, rows, row_bytes, logical_bytes, allocation_bytes = reserve_bytes,
                allocation_ptr = ?allocation.buffer.ptr, aligned_offset = offset,
                ptr = ?buffer.ptr, registered_bytes = bytes, "allocated Spark intake reserve");
            Ok(IntakePlane { _allocation: allocation, buffer })
        }).collect::<Result<Vec<_>>>()?;
        // Host mode stages every wave; pinned mode only small ones (see `stages`).
        let staging = match mode {
            IntakeMode::Host => Some(RefCell::new(HostAllocation::new(library, ranks * plane_bytes, Tag::staging("shared/spark-intake"))?)),
            IntakeMode::Pinned => Some(RefCell::new(HostAllocation::new(library,
                (ranks * plane_bytes).min(SMALL_WAVE_BYTES).max(256), Tag::staging("shared/spark-intake"))?)),
            IntakeMode::Gpu => None,
        };
        // Every mode has a copy stream: prefill transport workers upload there.
        let copy_stream = library.cuda_stream_create()?;
        Ok(Self {
            library, mode, ranks, rows, row_bytes, planes, waves, geometry: RefCell::new(geometry),
            state: IntakeState::new(waves), staging, copy_stream, exchange_storage: RefCell::new(None),
            copied: library.cuda_event_create_ordering()?,
            consumed: (0..waves).map(|_| library.cuda_event_create_ordering()).collect::<Result<_>>()?,
            landed: (0..waves).map(|_| library.cuda_event_create_ordering()).collect::<Result<_>>()?,
            held: Arc::new(Mutex::new(Vec::new())),
        })
    }

    /// The device ranges a GPU-mode transport lands in: a single-slot link's
    /// one range, or a multi-slot link's placed reserve range, whose waves
    /// name their slices ([`Self::placed`]).
    pub fn landing(&self) -> Option<Vec<DeviceLanding>> {
        (self.mode == IntakeMode::Gpu).then(|| self.planes.iter().map(|p| match self.placed() {
            true => DeviceLanding::placed(p.buffer).expect("validated intake reserve"),
            false => DeviceLanding::new(p.buffer),
        }).collect())
    }

    /// Multi-slot links place each wave's GPU landing slice per request; a
    /// single-slot link keeps one rotating range.
    pub fn placed(&self) -> bool { self.waves > 1 }

    /// Each rank's whole reserve range.
    pub fn ranges(&self) -> Vec<CuteafdDeviceBuffer> { self.planes.iter().map(|plane| plane.buffer).collect() }
    /// The return slots and their rows.
    pub fn geometry(&self) -> SlotGeometry { self.geometry.borrow().clone() }

    /// Return slots of the current cut.
    pub fn waves(&self) -> usize { self.geometry.borrow().cut().waves }
    /// Admitted return slots.
    pub fn slots(&self) -> usize { self.waves }
    pub fn library(&self) -> &'a NativeLibrary { self.library }
    /// Rows of one return slot under the current cut.
    pub fn rows(&self) -> usize { self.geometry.borrow().cut().rows }
    /// Admitted rows of one return slot (the widest wave).
    pub fn max_rows(&self) -> usize { self.rows }
    pub fn row_bytes(&self) -> usize { self.row_bytes }
    pub fn ranks(&self) -> usize { self.ranks }
    pub fn copy_stream(&self) -> *mut c_void { self.copy_stream }
    pub fn landed_event(&self, slot: usize) -> *mut c_void { self.landed[slot] }
    /// The CUDA device the planes live on.
    pub fn device(&self) -> i32 { self.planes[0].buffer.device_id }

    /// A prefill transport worker retired with `held` receive slots whose
    /// uploads it queued on the copy stream and fenced with the copied event:
    /// they are released before the next dispatch, as after [`Self::receive`].
    pub fn adopt_uploads(&self, held: Vec<(usize, u32, VerbsHostProtocolV2ResponsePayload)>) -> Result<()> {
        if held.is_empty() { return Ok(()); }
        self.held.lock().map_err(|_| anyhow::anyhow!("intake slots poisoned"))?.extend(held);
        self.state.copies_pending.set(true);
        Ok(())
    }
    /// Reply frames a stopped or closed exchange still held (its pulls may
    /// have read them): kept until the link's reset or terminal release, which
    /// follow the drain of its consuming streams, or the next exchange start
    /// (only after a clean stop, whose consumers already drained).
    pub fn keep_frames(&self, frames: Vec<VerbsHostProtocolV2ResponsePayload>) -> Result<()> {
        if frames.is_empty() { return Ok(()); }
        self.held.lock().map_err(|_| anyhow::anyhow!("intake slots poisoned"))?
            .extend(frames.into_iter().map(|frame| (0, 0, frame)));
        Ok(())
    }
    /// Device planes of return slot `slot`, in rank order.
    pub fn slot_buffers(&self, slot: usize) -> Vec<CuteafdDeviceBuffer> {
        self.slot_planes(slot).collect()
    }

    /// A wave is about to go out into return slot `slot` on a prefill
    /// transport worker: the event that orders reuse of the slot's planes
    /// after their last reduce, if that reduce was queued.
    pub fn take_consumed(&self, slot: usize) -> Option<*mut c_void> {
        self.state.consumed_pending[slot].replace(false).then(|| self.consumed[slot])
    }

    /// Return slot `slot`'s wave has landed (its upload or landing event is
    /// on the copy stream): [`Self::pointers`] and [`Self::consumed`] now name it.
    pub fn landed_into(&self, slot: usize) {
        self.state.receive_slot.set((slot + 1) % self.waves());
    }

    /// After a prefill transport worker retired: `next` is the slot the next
    /// wave on this intake takes, for dispatch and receive alike, and no
    /// upload is pending (the worker drained its copy stream).
    pub fn resume_at(&self, next: usize) {
        self.state.dispatch_slot.set(next % self.waves());
        self.state.receive_slot.set(next % self.waves());
    }

    /// The return slot the next received wave lands in.
    pub fn receive_slot(&self) -> usize { self.state.receive_slot.get() }
    /// The return slot the next dispatched wave takes.
    pub fn dispatch_slot(&self) -> usize { self.state.dispatch_slot.get() }

    /// Releases receive slots whose uploads completed (waits for their
    /// copies), so a prefill transport worker starts with the whole ring.
    pub fn release_uploads(&self) -> Result<()> { self.release_held() }

    fn slot_planes(&self, slot: usize) -> impl Iterator<Item = CuteafdDeviceBuffer> + '_ {
        let (offset, bytes) = self.geometry.borrow().slice(slot, self.row_bytes);
        self.planes.iter().map(move |plane| CuteafdDeviceBuffer {
            // SAFETY: every slot of the cut lies within this rank's reserve allocation.
            ptr: unsafe { plane.buffer.ptr.cast::<u8>().add(offset) }.cast(),
            bytes,
            ..plane.buffer
        })
    }

    /// Points `transport`'s receives at this intake's planes (GPU mode).
    ///
    /// # Safety
    /// The intake must outlive `transport` (or its landing must be cleared
    /// first), and every dispatch on it must follow [`Self::before_dispatch`].
    pub unsafe fn attach(&self, transport: &mut SparkExperts) -> Result<()> {
        ensure!(transport.world_size() == self.ranks, "intake ranks differ from the transport's");
        // SAFETY: forwarded from this function's contract: the planes stay
        // allocated while the transport lives and are read only between a
        // wave's receive and the next dispatch.
        unsafe { transport.set_gpu_landing(self.landing()) }
    }

    /// Before dispatch: the reused planes' reduce is done and completed
    /// uploads have released their receive slots, even with waves in flight.
    pub fn before_dispatch(&self) -> Result<()> {
        self.state.before_dispatch_in(self.waves(), |slot| {
            // SAFETY: the event was recorded on the engine's stream by `consumed`.
            unsafe { self.library.cuda_event_synchronize(self.consumed[slot]) }
        }, || self.release_held())
    }

    /// Whether a wave of `plane_bytes` per rank goes through the pinned
    /// staging: always in host mode, and for small (decode-sized) waves in
    /// pinned mode, whose few-KB copies cost less than retaining receive
    /// slots and ordering a separate upload.
    fn stages(&self, plane_bytes: usize) -> bool {
        match self.mode {
            IntakeMode::Host => true,
            IntakeMode::Pinned => self.ranks * plane_bytes <= SMALL_WAVE_BYTES,
            IntakeMode::Gpu => false,
        }
    }

    fn check(&self, t: usize, ranks: usize) -> Result<usize> {
        let rows = self.rows();
        ensure!(ranks == self.ranks && t <= rows,
            "a wave of {t} rows from {ranks} ranks exceeds the intake ({} ranks x {rows} rows)", self.ranks);
        Ok(t * self.row_bytes)
    }

    /// Receives `wave` into the planes and orders the compute `stream` after
    /// it; the reduce may follow on `stream` (then call [`Self::consumed`]).
    pub async fn receive(&self, transport: &mut SparkExperts, wave: SparkExpertWave, t: usize,
        stream: *mut c_void) -> Result<WaveReceipt> {
        let plane_bytes = self.check(t, transport.world_size())?;
        let slot = self.state.receive_slot.get();
        if self.waves > 1 { self.release_held()?; }
        // A receive can fail or be cancelled after an upload queues but before
        // its completion event is recorded. Drain while every source is held.
        let drain = ReceiveDrain(Some(|| {
            // SAFETY: the caller's stream and the intake's copy stream
            // outlive this receive, as do all retained source owners.
            crate::shared::decode_graph::fatal_drain(unsafe {
                self.terminal_drain_copies().and_then(|()|
                    self.library.cuda_stream_synchronize(stream))
            }, "cancelled Spark intake receive");
        }));
        let receipt = match self.stages(plane_bytes) {
            true => {
                let mut staging = self.staging.as_ref().context("host intake staging")?.borrow_mut();
                let bytes = staging.bytes_mut();
                let row_bytes = self.row_bytes;
                let receipt = transport.receive_wave(wave, |rank, first, payload| {
                    let offset = first as usize * row_bytes;
                    ensure!(offset + payload.len() <= plane_bytes, "rank {rank} partial rows run past its plane");
                    let at = rank * plane_bytes + offset;
                    copy_parallel(&mut bytes[at..at + payload.len()], payload);
                    Ok(())
                }).await?;
                drop(staging);
                self.upload_staging_slot(slot, receipt.landed, plane_bytes, stream)?;
                if self.waves > 1 {
                    // The next receive rewrites the staging; it waits on this
                    // (`release_held`), not on a slot's consumed event.
                    // SAFETY: live event and stream on this device.
                    unsafe { self.library.cuda_event_record(self.copied, stream)? };
                    self.state.copies_pending.set(true);
                }
                receipt
            }
            false => {
                let target = self.upload_stream(plane_bytes, stream);
                let receipt = transport.receive_wave_owned(wave, |rank, first, payload| {
                    retain_before_enqueue(&self.held, (rank, first, payload), |(rank, first, payload)| {
                        self.queue_upload_slot(slot, *rank, *first, payload, plane_bytes, target)
                    })
                }).await?;
                self.join_uploads(target, stream, receipt.landed)?;
                receipt
            }
        };
        drain.complete();
        self.state.receive_slot.set((slot + 1) % self.waves());
        Ok(receipt)
    }

    /// Benchmarks without Spark ranks: zero partials of `t` rows uploaded
    /// through the pinned staging, as a host-mode wave would (host mode).
    pub fn upload_zeros(&self, t: usize, stream: *mut c_void) -> Result<()> {
        ensure!(self.mode == IntakeMode::Host, "zero partials go through a host-mode intake");
        let plane_bytes = self.check(t, self.ranks)?;
        self.staging.as_ref().context("host intake staging")?.borrow_mut().bytes_mut()[..self.ranks * plane_bytes]
            .fill(0);
        self.upload_staging(0, plane_bytes, stream)
    }

    /// Plane pointers of the last received wave, for the compact reducer.
    pub fn pointers(&self) -> [*const u16; MAX_INTAKE_RANKS] {
        self.slot_pointers(self.last_received())
    }

    /// Plane pointers of return slot `slot`.
    pub fn slot_pointers(&self, slot: usize) -> [*const u16; MAX_INTAKE_RANKS] {
        let mut pointers = [std::ptr::null::<u16>(); MAX_INTAKE_RANKS];
        for (pointer, plane) in pointers.iter_mut().zip(self.slot_planes(slot)) {
            *pointer = plane.ptr.cast();
        }
        pointers
    }

    fn last_received(&self) -> usize { (self.state.receive_slot.get() + self.waves() - 1) % self.waves() }

    /// The last received wave's planes, in rank order.
    pub fn planes(&self) -> impl Iterator<Item = CuteafdDeviceBuffer> + '_ {
        self.slot_planes(self.last_received())
    }

    /// Marks the last received wave's planes read once `stream` reaches this
    /// point (after the reduce).
    pub fn consumed(&self, stream: *mut c_void) -> Result<()> {
        self.mark_consumed(self.last_received(), stream)
    }

    /// Marks return slot `slot`'s planes read once `stream` reaches this point.
    pub fn mark_consumed(&self, slot: usize, stream: *mut c_void) -> Result<()> {
        ensure!(slot < self.waves(), "return slot {slot} outside the intake's {}", self.waves());
        // SAFETY: both handles are live; the event only orders later dispatches.
        unsafe { self.library.cuda_event_record(self.consumed[slot], stream)? };
        self.state.consumed_pending[slot].set(true);
        Ok(())
    }

    /// Release uploaded sources before dispatch as well as receive: polling
    /// can retain a later wave's final frame before its receive starts, filling
    /// a depth-N ring unless the completed wave returns its slots first.
    fn release_held(&self) -> Result<()> {
        self.state.release_uploads(|| {
            // SAFETY: recorded after the held slots' uploads (`join_uploads`).
            unsafe { self.library.cuda_event_synchronize(self.copied) }
        }, || {
            self.held.lock().map_err(|_| anyhow::anyhow!("intake slots poisoned"))?.clear();
            Ok(())
        })
    }

    fn reset(&self, transport: &mut SparkExperts) -> Result<()> {
        transport.require_drained_reset()?;
        self.state.reset(|| {
            self.terminal_drain_copies()?;
            if self.state.copies_pending.get() {
                // SAFETY: also covers host-mode uploads recorded on the compute stream.
                unsafe { self.library.cuda_event_synchronize(self.copied)?; }
            }
            for (event, pending) in self.consumed.iter().zip(&self.state.consumed_pending) {
                if pending.get() {
                    // SAFETY: recorded after the completed receive's plane consumers.
                    unsafe { self.library.cuda_event_synchronize(*event)?; }
                }
            }
            Ok(())
        }, || transport.reset_drained(), || {
            self.held.lock().map_err(|_| anyhow::anyhow!("intake slots poisoned"))?.clear();
            Ok(())
        })
    }

    /// Terminal ownership only: the transport must first quiesce its QPs and
    /// the engine must drain its compute stream. Drain the independent copy
    /// stream directly, including uploads whose event publication failed.
    /// This method deliberately keeps every held payload until all intakes
    /// and compute streams have drained successfully.
    pub fn terminal_drain_copies(&self) -> Result<()> {
        if self.copy_stream.is_null() { return Ok(()); }
        // SAFETY: the intake owns the stream; its planes and source owners
        // remain live throughout terminal quiescence and this synchronization.
        unsafe { self.library.cuda_stream_synchronize(self.copy_stream) }
    }

    pub fn terminal_release_payloads(&self) -> Result<()> {
        self.held.lock().map_err(|_| anyhow::anyhow!("intake slots poisoned"))?.clear();
        self.exchange_storage.borrow_mut().take();
        self.state.copies_pending.set(false);
        for pending in &self.state.consumed_pending { pending.set(false); }
        Ok(())
    }

    /// Called initially or after the link's reset proved consumer drainage.
    pub fn exchange_storage(&self, geometry: &crate::shared::spark_waves::Intake)
        -> Result<std::rc::Rc<crate::shared::spark_waves::ExchangeStorage<'a>>> {
        let mut retained = self.exchange_storage.borrow_mut();
        if let Some(storage) = retained.as_ref() {
            ensure!(storage.matches(geometry), "exchange storage geometry changed across reset");
            ensure!(std::rc::Rc::strong_count(storage) == 1, "previous exchange still owns its storage");
            storage.reset_drained();
        } else {
            *retained = Some(std::rc::Rc::new(crate::shared::spark_waves::ExchangeStorage::new(self.library, geometry)?));
        }
        Ok(retained.as_ref().unwrap().clone())
    }

    /// Small waves upload on the compute stream itself (a cross-stream wait
    /// costs more than their copies); large ones on the copy stream, so they
    /// overlap the compute stream until the reduce needs them.
    fn upload_stream(&self, plane_bytes: usize, stream: *mut c_void) -> *mut c_void {
        if self.ranks * plane_bytes <= SMALL_WAVE_BYTES { stream } else { self.copy_stream }
    }

    /// Queues `payload`'s upload into `rank`'s plane on `target`; the payload
    /// must be held until that stream passes the copy.
    fn queue_upload(&self, rank: usize, first: u32, payload: &VerbsHostProtocolV2ResponsePayload, plane_bytes: usize,
        target: *mut c_void) -> Result<()> {
        self.queue_upload_slot(0, rank, first, payload, plane_bytes, target)
    }

    fn queue_upload_slot(&self, slot: usize, rank: usize, first: u32, payload: &VerbsHostProtocolV2ResponsePayload,
        plane_bytes: usize, target: *mut c_void) -> Result<()> {
        let bytes = payload.as_ref().len();
        let offset = upload_offset(self.ranks, rank, first, self.row_bytes, bytes, plane_bytes)?;
        let plane = self.slot_planes(slot).nth(rank).expect("validated intake rank");
        let destination = CuteafdDeviceBuffer {
            // SAFETY: the range was checked against the plane above.
            ptr: unsafe { plane.ptr.cast::<u8>().add(offset) }.cast(),
            bytes,
            ..plane
        };
        match payload.pinned_host_buffer() {
            // SAFETY: the pinned receive slot stays alive (held) until the
            // copied event completes; the target range is inside the plane.
            Some(source) => unsafe {
                self.library.copy_host_buffer_h2d_async(destination, source, bytes, target)?
            },
            // SAFETY: a pageable source is staged by the driver before return.
            None => unsafe { self.library.copy_h2d_async(destination, payload.as_ref(), target)? },
        }
        Ok(())
    }

    /// Orders `stream` after uploads queued on the copy stream (none when
    /// every rank landed in device memory or the wave used `stream` itself).
    fn join_uploads(&self, target: *mut c_void, stream: *mut c_void, landed: u8) -> Result<()> {
        if landed.count_ones() as usize == self.ranks {
            return Ok(());
        }
        // SAFETY: both streams and the event are live handles on this device.
        unsafe {
            self.library.cuda_event_record(self.copied, target)?;
            if target != stream {
                self.library.cuda_stream_wait_event(stream, self.copied)?;
            }
        }
        self.state.copies_pending.set(true);
        Ok(())
    }

    fn upload_staging(&self, landed: u8, plane_bytes: usize, stream: *mut c_void) -> Result<()> {
        self.upload_staging_slot(0, landed, plane_bytes, stream)
    }

    fn upload_staging_slot(&self, slot: usize, landed: u8, plane_bytes: usize, stream: *mut c_void) -> Result<()> {
        let staging = self.staging.as_ref().context("host intake staging")?.borrow();
        for rank in (0..self.ranks).filter(|rank| landed & (1 << rank) == 0) {
            let source = CuteafdHostBuffer {
                // SAFETY: rank planes are disjoint slices of the staging buffer.
                ptr: unsafe { staging.buffer.ptr.cast::<u8>().add(rank * plane_bytes) }.cast(),
                bytes: plane_bytes,
                ..staging.buffer
            };
            // SAFETY: pinned source and device plane both hold `plane_bytes`;
            // the next wave rewrites the staging only after `before_dispatch`.
            unsafe { self.library.copy_host_buffer_h2d_async(self.slot_planes(slot).nth(rank).expect("validated intake rank"), source, plane_bytes, stream)? };
        }
        Ok(())
    }
}

pub fn upload_offset(ranks: usize, rank: usize, first: u32, row_bytes: usize,
    bytes: usize, plane_bytes: usize) -> Result<usize> {
    ensure!(rank < ranks, "rank {rank} exceeds intake plane count");
    let offset = (first as usize).checked_mul(row_bytes).context("intake row offset overflow")?;
    ensure!(offset.checked_add(bytes).is_some_and(|end| end <= plane_bytes),
        "rank {rank} partial rows run past its plane");
    Ok(offset)
}

/// Error/cancellation must drain queued uploads even before event publication.
struct ReceiveDrain<F: FnOnce()>(Option<F>);
impl<F: FnOnce()> ReceiveDrain<F> {
    fn complete(mut self) { self.0.take(); }
}
impl<F: FnOnce()> Drop for ReceiveDrain<F> {
    fn drop(&mut self) {
        if let Some(drain) = self.0.take() { drain(); }
    }
}

/// Acquiring the ownership store precedes every enqueue. If an enqueue
/// returns an error after accepting some asynchronous work, its source still
/// belongs to the intake and can only be released after terminal drainage.
fn retain_before_enqueue<T>(held: &std::sync::Mutex<Vec<T>>, item: T,
    enqueue: impl FnOnce(&T) -> Result<()>) -> Result<()> {
    let mut held = held.lock().map_err(|_| anyhow::anyhow!("intake slots poisoned"))?;
    held.push(item);
    enqueue(held.last().expect("item was retained before enqueue"))
}

/// The stream calls a [`WarmStream`] makes (the native library's; a fake in tests).
pub trait StreamLibrary {
    fn create_stream(&self) -> Result<*mut c_void>;
    /// # Safety
    /// `stream` is a live stream this library created.
    unsafe fn synchronize_stream(&self, stream: *mut c_void) -> Result<()>;
    /// # Safety
    /// `stream` is a live stream this library created; it is not used again.
    unsafe fn destroy_stream(&self, stream: *mut c_void) -> Result<()>;
}

impl StreamLibrary for NativeLibrary {
    fn create_stream(&self) -> Result<*mut c_void> {
        self.cuda_stream_create()
    }
    unsafe fn synchronize_stream(&self, stream: *mut c_void) -> Result<()> {
        // SAFETY: the caller vouches for the stream.
        unsafe { self.cuda_stream_synchronize(stream) }
    }
    unsafe fn destroy_stream(&self, stream: *mut c_void) -> Result<()> {
        // SAFETY: the caller vouches for the stream.
        unsafe { self.cuda_stream_destroy(stream) }
    }
}

fn warm_request(shape: &cuteafd_transport::SparkSessionShape, layer: usize, experts: usize,
    kind: cuteafd_transport::ExpertV2SourceKind) -> Result<cuteafd_transport::ExpertProtocolV2Request> {
    ensure!(experts > 0 && shape.row_count > 0 && shape.route_count % shape.row_count == 0,
        "Spark warm-up expert geometry");
    let topk = shape.route_count / shape.row_count;
    let mut request = cuteafd_transport::ExpertProtocolV2Request::new(1, 17, u32::try_from(layer)?,
        shape.hidden_dim, shape.hidden_dtype,
        (0..shape.row_count).map(|row| cuteafd_transport::ExpertProtocolV2RowDescriptor {
            row_id: u64::from(row), source_kind: kind, source_request_id: 1,
            token_position: u64::from(row), route_offset: row * topk, route_count: topk,
        }).collect(),
        (0..shape.route_count).map(|route| cuteafd_transport::ExpertProtocolV2RouteEntry {
            row_index: route / topk, expert_id: (route as usize % experts) as u32, gate_weight: 0.0,
        }).collect(), vec![0; usize::try_from(shape.hidden_payload_bytes)?])?;
    request.header.flags = shape.flags;
    Ok(request)
}

/// The temporary stream a start-up Spark transport warm-up receives its waves on. [`Self::finish`]
/// drains and destroys it and returns either failure; any other way out (an early return or `?`)
/// drops it, which drains and destroys it too and logs failures. Declare it after the transports
/// it serves, so that it drops first and their queued uploads drain while the intakes are alive.
pub struct WarmStream<'a, L: StreamLibrary = NativeLibrary> {
    library: &'a L,
    raw: *mut c_void,
}

impl<'a, L: StreamLibrary> WarmStream<'a, L> {
    pub fn new(library: &'a L) -> Result<Self> {
        Ok(Self { library, raw: library.create_stream()? })
    }

    pub fn raw(&self) -> *mut c_void {
        self.raw
    }

    /// Drains the stream, then destroys it, even when draining fails (that error comes first).
    pub fn finish(self) -> Result<()> {
        let this = std::mem::ManuallyDrop::new(self);
        // SAFETY: the stream was created in `new`; `ManuallyDrop` keeps `drop` from destroying it again.
        let drained = unsafe { this.library.synchronize_stream(this.raw) };
        let destroyed = unsafe { this.library.destroy_stream(this.raw) };
        drained.and(destroyed)
    }
}

impl<L: StreamLibrary> Drop for WarmStream<'_, L> {
    fn drop(&mut self) {
        // SAFETY: the stream was created in `new`; `finish`, which destroys it, never drops the guard.
        if let Err(error) = unsafe { self.library.synchronize_stream(self.raw) } {
            tracing::error!(%error, "draining a Spark transport warm-up stream");
        }
        if let Err(error) = unsafe { self.library.destroy_stream(self.raw) } {
            tracing::error!(%error, "destroying a Spark transport warm-up stream");
        }
    }
}

#[cfg(test)]
mod intake_reset_tests {
    use super::*;

    #[test]
    fn inflight_depth_two_and_three_release_upload_sources_before_replacement_dispatch() -> Result<()> {
        use std::{collections::VecDeque, rc::Rc};
        struct Frame { slot: usize, occupied: Rc<Vec<Cell<bool>>> }
        impl Frame {
            fn new(slot: usize, occupied: &Rc<Vec<Cell<bool>>>) -> Self {
                assert!(!occupied[slot].replace(true), "response slot reused while owned");
                Self { slot, occupied: occupied.clone() }
            }
        }
        impl Drop for Frame {
            fn drop(&mut self) { assert!(self.occupied[self.slot].replace(false)); }
        }

        for depth in [2, 3] {
            let state = IntakeState::new(depth);
            let occupied = Rc::new((0..depth).map(|_| Cell::new(false)).collect());
            for _ in 0..depth { state.before_dispatch(|_| unreachable!(), || Ok(()))?; }
            // One poll can retain both final frames. Only A has reached its upload;
            // B remains in its response channel when A's replacement is dispatched.
            let held = Mutex::new(vec![Frame::new(0, &occupied)]);
            let mut queued: VecDeque<_> = (1..depth).map(|slot| Frame::new(slot, &occupied)).collect();
            state.receive_slot.set(1);
            state.consumed_pending[0].set(true);
            state.copies_pending.set(true);
            let fences = Cell::new(0);
            for sequence in 0..4096 {
                let slot = sequence % depth;
                assert!(occupied.iter().all(Cell::get));
                assert_eq!(state.dispatch_slot.get(), slot);
                let copied = Cell::new(false);
                state.before_dispatch(|reused| {
                    assert_eq!(reused, slot);
                    assert_eq!(held.lock().unwrap()[0].slot, slot);
                    Ok(())
                }, || state.release_uploads(|| {
                    assert!(occupied.iter().all(Cell::get));
                    copied.set(true);
                    fences.set(fences.get() + 1);
                    Ok(())
                }, || {
                    assert!(copied.get(), "receive source released before upload fence");
                    held.lock().unwrap().clear();
                    Ok(())
                }))?;
                assert!(!occupied[slot].get(), "no receive slot for the replacement request");
                assert!(occupied.iter().enumerate().all(|(other, owned)| other == slot || owned.get()),
                    "queued wave lost its response owner");
                assert!(!state.copies_pending.get());
                assert!(!state.consumed_pending[slot].get());
                queued.push_back(Frame::new(slot, &occupied));
                let received = queued.pop_front().unwrap();
                let received_slot = state.receive_slot.get();
                assert_eq!(received.slot, received_slot);
                retain_before_enqueue(&held, received, |_| Ok(()))?;
                state.receive_slot.set((received_slot + 1) % depth);
                state.copies_pending.set(true);
                state.consumed_pending[received_slot].set(true);
            }
            assert_eq!(fences.get(), 4096);
            state.release_uploads(|| Ok(()), || { held.lock().unwrap().clear(); Ok(()) })?;
            drop(queued);
            assert!(occupied.iter().all(|slot| !slot.get()));
        }
        Ok(())
    }

    /// GPU landing with N wave slots: the NIC writes response `k` into the
    /// landing slot of the `k`-th posted receive WQE, and native posts rotate
    /// slots in post order (`RdmaLandingSlots`), including the ring-depth
    /// receives posted at connect. The intake (and the exchange, which starts
    /// at its `dispatch_slot`) reads wave `k` from `receive_slot`. Every
    /// response must land in its own wave's slot, and never in a slot whose
    /// previous wave is not consumed yet. This holds only from slot 0, which
    /// is why a GPU-landing session reopens only in phase
    /// (`landing_phase_admits_open` in the transport).
    #[test]
    fn gpu_landing_slots_follow_waves_and_never_overwrite_unconsumed_planes() -> Result<()> {
        for waves in 2..=4usize {
            for ring_depth in [1usize, 2, 3, 8] {
                let state = IntakeState::new(waves);
                // Initial receive WQEs: WQE `i` carries landing slot `i % waves`.
                let mut wqe_slots: std::collections::VecDeque<usize> = (0..ring_depth).map(|i| i % waves).collect();
                let mut posted = ring_depth;
                // Wave k's planes hold unconsumed data until its reduce.
                let mut unconsumed = vec![None::<usize>; waves];
                let mut in_flight = std::collections::VecDeque::new();
                for sequence in 0..4096usize {
                    // Dispatch (at most `waves` outstanding), FIFO like the prefill schedule.
                    let slot = state.dispatch_slot.get();
                    state.before_dispatch(|reused| {
                        assert_eq!(reused, slot);
                        // The consumed fence: the slot's previous wave was reduced.
                        unconsumed[reused] = None;
                        Ok(())
                    }, || Ok(()))?;
                    assert!(unconsumed[slot].is_none(), "dispatch into slot {slot} before its reduce");
                    in_flight.push_back((sequence, slot));
                    if in_flight.len() < waves && sequence + 1 < 4096 { continue; }
                    // The oldest wave's response consumes the oldest WQE.
                    let (wave, dispatched_into) = in_flight.pop_front().unwrap();
                    let landed_in = wqe_slots.pop_front().unwrap();
                    assert_eq!(landed_in, wave % waves, "{waves} slots, depth {ring_depth}: wave {wave}");
                    assert_eq!(landed_in, dispatched_into);
                    assert!(unconsumed[landed_in].is_none(), "wave {wave} overwrote unconsumed planes");
                    unconsumed[landed_in] = Some(wave);
                    // Repost: the next WQE takes the next landing slot.
                    wqe_slots.push_back(posted % waves);
                    posted += 1;
                    // The intake reads the same slot, then the reduce consumes it.
                    assert_eq!(state.receive_slot.get(), landed_in);
                    state.receive_slot.set((landed_in + 1) % waves);
                    state.consumed_pending[landed_in].set(true);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn failed_dispatch_fence_keeps_sources_and_dispatch_phase() -> Result<()> {
        for depth in [2, 3] {
            for fail_consumed in [false, true] {
                let state = IntakeState::new(depth);
                state.consumed_pending[0].set(true);
                state.copies_pending.set(true);
                let held = RefCell::new(vec!["pinned source"]);
                let result = state.before_dispatch(|_| {
                    ensure!(!fail_consumed, "injected consumed fence failure");
                    Ok(())
                }, || state.release_uploads(|| anyhow::bail!("injected upload fence failure"), || {
                    held.borrow_mut().clear();
                    Ok(())
                }));
                assert!(result.is_err());
                assert_eq!(state.dispatch_slot.get(), 0);
                assert_eq!(held.borrow().as_slice(), ["pinned source"]);
                assert!(state.copies_pending.get());
                assert_eq!(state.consumed_pending[0].get(), fail_consumed);
                // Terminal cancellation must drain while the failed upload's
                // source is still retained, then reset the wire before release.
                let drained = Cell::new(false);
                state.reset(|| {
                    assert_eq!(held.borrow().len(), 1);
                    drained.set(true);
                    Ok(())
                }, || { assert!(drained.get()); Ok(()) }, || {
                    assert!(drained.get());
                    held.borrow_mut().clear();
                    Ok(())
                })?;
                assert!(held.borrow().is_empty());
                assert!(!state.copies_pending.get());
                state.before_dispatch(|_| unreachable!(), || Ok(()))?;
                assert_eq!(state.dispatch_slot.get(), 1);
            }
        }
        Ok(())
    }

    #[test]
    fn cancelled_unread_slots_reset_in_phase_after_consumers_drain() -> Result<()> {
        for waves in 2..=4 {
            for unread in 1..=waves {
                let state = IntakeState::new(waves);
                // A completed wave leaves retained pinned sources and a consumed event.
                state.dispatch_slot.set(1);
                state.receive_slot.set(1);
                state.consumed_pending[0].set(true);
                state.copies_pending.set(true);
                for _ in 0..unread {
                    state.dispatch_slot.set((state.dispatch_slot.get() + 1) % waves);
                }
                let calls = RefCell::new(Vec::new());
                let held = RefCell::new(vec!["pinned source"]);
                state.reset(|| {
                    assert_eq!(held.borrow().len(), 1);
                    assert!(state.copies_pending.get());
                    assert!(state.consumed_pending[0].get());
                    calls.borrow_mut().push("drain");
                    Ok(())
                }, || {
                    assert_eq!(calls.borrow().as_slice(), ["drain"]);
                    assert_eq!(held.borrow().len(), 1);
                    calls.borrow_mut().push("reset transport");
                    Ok(())
                }, || {
                    assert_eq!(calls.borrow().as_slice(), ["drain", "reset transport"]);
                    held.borrow_mut().clear();
                    calls.borrow_mut().push("release sources");
                    Ok(())
                })?;
                assert_eq!(state.dispatch_slot.get(), 0);
                assert_eq!(state.receive_slot.get(), 0);
                assert!(!state.copies_pending.get());
                assert!(state.consumed_pending.iter().all(|p| !p.get()));
                assert!(held.borrow().is_empty());
                // Reuse several full rotations: sends and receives select the same slots.
                for index in 0..3 * waves {
                    assert_eq!(state.dispatch_slot.get(), index % waves);
                    assert_eq!(state.dispatch_slot.get(), state.receive_slot.get());
                    state.dispatch_slot.set((state.dispatch_slot.get() + 1) % waves);
                    state.receive_slot.set((state.receive_slot.get() + 1) % waves);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn failed_reset_preserves_phase_and_copy_ownership() {
        for fail_at in 0..=2 {
            let state = IntakeState::new(2);
            state.dispatch_slot.set(1);
            state.consumed_pending[0].set(true);
            state.copies_pending.set(true);
            let calls = RefCell::new(Vec::new());
            let call = |at| {
                calls.borrow_mut().push(at);
                ensure!(at != fail_at, "injected reset failure");
                Ok(())
            };
            assert!(state.reset(|| call(0), || call(1), || call(2)).is_err());
            assert_eq!(*calls.borrow(), (0..=fail_at).collect::<Vec<_>>());
            assert_eq!(state.dispatch_slot.get(), 1);
            assert_eq!(state.receive_slot.get(), 0);
            assert!(state.copies_pending.get());
            assert!(state.consumed_pending[0].get());
        }
    }
}

#[cfg(test)]
mod warm_stream_tests {
    use super::*;

    /// Records every stream call; the calls named in `fail` return an error.
    #[derive(Default)]
    struct Fake { calls: RefCell<Vec<String>>, fail: Vec<&'static str> }
    impl Fake {
        fn call(&self, name: &'static str, stream: *mut c_void) -> Result<()> {
            self.calls.borrow_mut().push(format!("{name} {:#x}", stream as usize));
            ensure!(!self.fail.contains(&name), "injected {name} failure");
            Ok(())
        }
        fn calls(&self) -> Vec<String> {
            self.calls.borrow().clone()
        }
    }
    impl StreamLibrary for Fake {
        fn create_stream(&self) -> Result<*mut c_void> {
            let stream = 0x5000 as *mut c_void;
            self.call("create", stream)?;
            Ok(stream)
        }
        unsafe fn synchronize_stream(&self, stream: *mut c_void) -> Result<()> {
            self.call("synchronize", stream)
        }
        unsafe fn destroy_stream(&self, stream: *mut c_void) -> Result<()> {
            self.call("destroy", stream)
        }
    }

    /// The warm-ups' shape: create, receive `waves` on the stream (the one at `fail_at` fails), finish.
    fn warm(library: &Fake, waves: usize, fail_at: Option<usize>) -> Result<()> {
        let stream = WarmStream::new(library)?;
        for wave in 0..waves {
            library.call("receive", stream.raw())?;
            ensure!(Some(wave) != fail_at, "wave {wave} failed");
        }
        stream.finish()
    }

    const ALL: [&str; 4] = ["create 0x5000", "receive 0x5000", "synchronize 0x5000", "destroy 0x5000"];

    #[test]
    fn an_early_return_drains_and_destroys_the_warm_up_stream() {
        let library = Fake::default();
        assert_eq!(warm(&library, 3, Some(1)).unwrap_err().to_string(), "wave 1 failed");
        assert_eq!(library.calls(), [ALL[0], ALL[1], ALL[1], ALL[2], ALL[3]]);
        // A failing call inside the loop (`?`) unwinds the same way.
        let library = Fake { fail: vec!["receive"], ..Fake::default() };
        assert_eq!(warm(&library, 3, None).unwrap_err().to_string(), "injected receive failure");
        assert_eq!(library.calls(), ALL);
    }

    #[test]
    fn finishing_drains_then_destroys_the_stream_once() {
        let library = Fake::default();
        warm(&library, 2, None).unwrap();
        assert_eq!(library.calls(), [ALL[0], ALL[1], ALL[1], ALL[2], ALL[3]]);
    }

    #[test]
    fn a_failed_drain_or_destroy_is_reported_and_the_stream_still_goes() {
        for fail in ["synchronize", "destroy"] {
            let library = Fake { fail: vec![fail], ..Fake::default() };
            assert_eq!(warm(&library, 1, None).unwrap_err().to_string(), format!("injected {fail} failure"));
            assert_eq!(library.calls(), ALL, "{fail}");
        }
        // Dropped on an early return, the guard logs a failed drain and still destroys the stream.
        let library = Fake { fail: vec!["synchronize"], ..Fake::default() };
        assert_eq!(warm(&library, 1, Some(0)).unwrap_err().to_string(), "wave 0 failed");
        assert_eq!(library.calls(), ALL);
    }

    #[test]
    fn a_stream_that_was_not_created_is_not_destroyed() {
        let library = Fake { fail: vec!["create"], ..Fake::default() };
        assert_eq!(warm(&library, 1, None).unwrap_err().to_string(), "injected create failure");
        assert_eq!(library.calls(), [ALL[0]]);
    }


}

#[cfg(test)]
mod terminal_ownership_tests {
    use super::*;
    use std::sync::{Arc, Mutex, atomic::{AtomicUsize, Ordering}};

    struct Owner(Arc<AtomicUsize>);
    impl Drop for Owner { fn drop(&mut self) { self.0.fetch_add(1, Ordering::SeqCst); } }

    #[test]
    fn receive_error_and_cancellation_drain_before_source_release() {
        use std::{future::Future, task::Poll};
        for cancel in [false, true] {
            let drops = Arc::new(AtomicUsize::new(0));
            let drains = AtomicUsize::new(0);
            let held = Mutex::new(Vec::new());
            let runtime = tokio::runtime::Builder::new_current_thread().build().unwrap();
            runtime.block_on(async {
                let work = async {
                    let _drain = ReceiveDrain(Some(|| {
                        assert_eq!(drops.load(Ordering::SeqCst), 0);
                        assert_eq!(held.lock().unwrap().len(), 1);
                        drains.fetch_add(1, Ordering::SeqCst);
                    }));
                    retain_before_enqueue(&held, Owner(drops.clone()), |_| Ok(())).unwrap();
                    if cancel { std::future::pending::<()>().await; }
                    anyhow::bail!("injected receive failure before event publication");
                    #[allow(unreachable_code)]
                    Ok::<_, anyhow::Error>(())
                };
                if cancel {
                    let mut work = std::pin::pin!(work);
                    std::future::poll_fn(|cx| {
                        assert!(work.as_mut().poll(cx).is_pending());
                        Poll::Ready(())
                    }).await;
                } else {
                    assert!(work.await.is_err());
                }
            });
            assert_eq!(drains.load(Ordering::SeqCst), 1);
            assert_eq!(drops.load(Ordering::SeqCst), 0);
            held.lock().unwrap().clear();
            assert_eq!(drops.load(Ordering::SeqCst), 1);
        }
    }

    #[test]
    fn successful_receive_defers_drain_to_normal_completion() {
        let drains = Cell::new(0);
        ReceiveDrain(Some(|| drains.set(drains.get() + 1))).complete();
        assert_eq!(drains.get(), 0);
    }

    #[test]
    fn failed_enqueue_keeps_its_source_owner() {
        let drops = Arc::new(AtomicUsize::new(0));
        let held = Mutex::new(Vec::new());
        assert!(retain_before_enqueue(&held, Owner(drops.clone()), |_| anyhow::bail!("injected enqueue failure")).is_err());
        assert_eq!(held.lock().unwrap().len(), 1);
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        held.lock().unwrap().clear();
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn failed_ownership_insertion_never_enqueues() {
        let held = Arc::new(Mutex::new(Vec::<Owner>::new()));
        let poison = held.clone();
        let _ = std::thread::spawn(move || {
            let _guard = poison.lock().unwrap();
            panic!("injected ownership lock failure");
        }).join();
        let calls = AtomicUsize::new(0);
        let drops = Arc::new(AtomicUsize::new(0));
        assert!(retain_before_enqueue(&held, Owner(drops.clone()), |_| {
            calls.fetch_add(1, Ordering::SeqCst); Ok(())
        }).is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }
}

impl Drop for SparkIntake<'_> {
    fn drop(&mut self) {
        // SAFETY: the handles were created by this intake; queued copies drain first.
        unsafe {
            if !self.copy_stream.is_null() {
                let _ = self.library.cuda_stream_synchronize(self.copy_stream);
                let _ = self.library.cuda_stream_destroy(self.copy_stream);
            }
            let _ = self.library.cuda_event_destroy(self.copied);
            for &landed in &self.landed { let _ = self.library.cuda_event_destroy(landed); }
            for &consumed in &self.consumed {
                let _ = self.library.cuda_event_synchronize(consumed);
                let _ = self.library.cuda_event_destroy(consumed);
            }
        }
    }
}

/// `dst.copy_from_slice(src)`, split over threads for large payloads (one
/// core copies pinned memory at about 20 GB/s).
pub fn copy_parallel(dst: &mut [u8], src: &[u8]) {
    if src.len() < 2 << 20 {
        dst.copy_from_slice(src);
        return;
    }
    // Persistent pool threads: no spawn per copy.
    cuteafd_transport::copy_pool_parallel(dst, src, 8);
}

/// Waves whose expert input is at least this large go out through the
/// transport's zero-copy egress buffer ([`SparkLink::egress`]); smaller
/// (decode) requests keep their own copy.
const EGRESS_MIN_BYTES: usize = 1 << 20;

/// Sizes per-slot wave staging arenas for [`SparkLink::bootstrap`].
/// Default `masked_routes == false` stays bit-identical to unmasked v10 links;
/// `masked_routes == true` reserves the 16-byte-aligned cold-route mask region (#1520 §5.4).
pub(crate) fn bootstrap_staging_bytes(
    request: &cuteafd_transport::SparkSessionShape,
    masked_routes: bool,
) -> Result<usize> {
    let rows = request.row_count as usize;
    let topk = usize::try_from(request.route_count / request.row_count.max(1))?.max(1);
    let row_bytes = request.hidden_payload_bytes as usize / (request.row_count as usize).max(1);
    let layout = if masked_routes {
        crate::shared::experts::staging::RouteStaging::with_masks(rows, topk, row_bytes)?
    } else {
        crate::shared::experts::staging::RouteStaging::new(rows, topk, row_bytes)?
    };
    Ok(layout.bytes)
}

fn registered_egress_bytes(request: &cuteafd_transport::SparkSessionShape) -> Result<usize> {
    let mut geometry = cuteafd_core::expert_geometry();
    geometry.hidden = request.hidden_dim;
    ensure!(request.row_count > 0 && request.route_count % request.row_count == 0,
        "egress bootstrap needs a uniform route geometry");
    geometry.topk = request.route_count / request.row_count;
    let row_bytes = request.hidden_dtype.row_bytes(request.hidden_dim as usize)?;
    geometry.compact_wire_bytes_for(request.row_count, row_bytes)
        .map(|wire| wire.0).context("registered egress geometry overflow")
}

/// Logs once how this coordinator moves expert traffic, from the fabric it
/// detected: large requests leave zero-copy from one registered buffer as
/// chunked WRITEs, partials arrive by the probed intake
/// (`CUTEAFD_SPARK_INTAKE`), and every rank's traffic uses the coordinator's
/// first rail. Measured on raptor (one 400 Gb port, both GPUs a host bridge
/// away from the NIC) with six Sparks: the coordinator's intake (~19 GB/s
/// landed in GPU memory) bounds a wave long before the ranks' links do (six
/// rails of 100-200 Gb), so striping ranks over rails gains nothing there; a
/// split GPU/pinned intake was slower than GPU landing alone.
fn log_transfer_plan(mode: IntakeMode, ranks: usize) {
    static LOGGED: OnceLock<()> = OnceLock::new();
    LOGGED.get_or_init(|| match cuteafd_transport::fabric::discover() {
        Ok(report) => {
            let ports = report.rails.rails.iter().map(|rail| format!("{}@{} {:.0}G", rail.device, rail.address,
                rail.effective_gbps)).collect::<Vec<_>>().join(", ");
            tracing::info!(ranks, rdma_tc = report.rdma_traffic_class, dscp = report.rdma_traffic_class >> 2, intake = mode.name(),
                coordinator_rails = %ports, "Spark transfer plan: every rank on the first coordinator rail");
        }
        Err(error) => tracing::warn!("Spark transfer plan: fabric discovery failed: {error:#}"),
    });
}

/// A Spark transport and the intake its waves land in (dropped in that order).
pub struct SparkLink<'a> {
    prefill: bool,
    intake: std::rc::Rc<SparkIntake<'a>>,
    /// Bytes of the transport's egress buffer (0: none).
    egress_bytes: usize,
    egress_enabled: bool,
    terminal_library: Option<Arc<NativeLibrary>>,
    terminal_released: bool,
    /// The link's persistent exchange worker ([`Self::waves`]), started by
    /// [`Self::bootstrap`]; it owns the transport while it runs.
    exchange: Option<crate::shared::spark_waves::Waves<'a>>,
    /// The transport while no exchange runs (before bootstrap, and while it
    /// is handed back for a reset or terminal teardown).
    transport: Option<SparkExperts>,
    /// Widest wave staging each slot needs (bytes), sized at bootstrap.
    staging_bytes: usize,
    /// Whether bootstrap reserves per-row `u32` cold-route mask bytes in each staging slot
    /// (`RouteStaging::with_masks`, #1520 §5.4). Default `false` keeps v10 links bit-identical.
    masked_routes: bool,
    /// Optional `#1520` Step 3 lock-free route observer attached before bootstrap (`None` in `off`/`static`).
    route_observer: Option<std::sync::Arc<crate::shared::experts::cache::WaveRouteObserver>>,
    /// The bootstrap request without its (all-zero) hidden payload, and that
    /// payload's length: a reset re-opens the sessions with it before the
    /// exchange restarts, as bootstrap does.
    bootstrap: Option<cuteafd_transport::SparkSessionShape>,
    timing: bool,
    world: cuteafd_transport::expert::SparkWorld,
    world_size: usize,
    capacity: u32,
    admitted: Option<cuteafd_loader_placement::placement::PreparedSparkLink>,
    /// Takes the waves of [`Self::over_mock`].
    #[cfg(any(test, feature = "test-support"))]
    pub mock: Option<crate::shared::spark_waves::test_support::MockExchange<'a>>,
}

impl<'a> SparkLink<'a> {
    /// A link without Sparks, whose waves `mock` records.
    #[cfg(any(test, feature = "test-support"))]
    pub fn over_mock(library: &'a NativeLibrary, mock: crate::shared::spark_waves::test_support::MockExchange<'a>, rows: usize, row_bytes: usize)
        -> Result<Self> {
        Ok(Self { prefill: true, intake: std::rc::Rc::new(SparkIntake::with_waves(library, IntakeMode::Host, 1, rows, row_bytes, 1)?),
            egress_bytes: 0, egress_enabled: false, terminal_library: None, terminal_released: false, exchange: None, transport: None,
            staging_bytes: 0, masked_routes: true, route_observer: None, bootstrap: None, timing: false,
            world: cuteafd_transport::expert::SparkWorld::canonical(1)?, world_size: 1, capacity: u32::try_from(rows)?, admitted: None,
            mock: Some(mock) })
    }

    /// Startup/test-only: observe current transport ownership without progressing it.
    pub fn allocation_census(&self, devices: cuteafd_loader_placement::placement::planner::CoordinatorDevices<'_>,
        prefix: &str) -> Result<crate::shared::memory::receipts::Census> {
        use cuteafd_core::memory_layout::Category;
        use cuteafd_loader_placement::placement::planner::Lifetime;
        let mut census = crate::shared::memory::receipts::Census::default();
        let mut inventory = crate::shared::memory::receipts::Inventory::new(devices, prefix,
            Lifetime::TARGET, Category::Transport, "Spark link");
        self.allocation_receipts(&mut inventory, "storage")?;
        census.owners(inventory.receipts);
        if let Some(storage) = self.intake.exchange_storage.try_borrow()?.as_ref() {
            storage.allocation_aliases(&mut census, devices, &format!("{prefix}.storage.intake.exchange"))?;
        }
        if let Some(exchange) = &self.exchange {
            exchange.allocation_aliases(&mut census, devices, &format!("{prefix}.storage.waves"))?;
        }
        let mut transport = match (&self.exchange, &self.transport) {
            (Some(exchange), None) => exchange.worker_allocation_census(),
            (None, Some(transport)) => transport.allocation_census(),
            _ => cuteafd_transport::TransportAllocationCensus::unavailable("transport",
                "link has no unique transport owner"),
        };
        match self.intake.held.try_lock() {
            Ok(held) => {
                for (index, (_, _, frame)) in held.iter().enumerate() {
                    transport.extend(frame.allocation_census(&format!("intake.held.{index}")));
                }
            }
            Err(error) => transport.extend(cuteafd_transport::TransportAllocationCensus::unavailable(
                "intake.held", format!("held-frame census unavailable: {error}"))),
        }
        transport.resolve_recycled_frames();
        census.transport(&format!("{prefix}.transport"), transport, devices, Lifetime::TARGET)?;
        Ok(census)
    }

    pub fn allocation_receipts(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
        name: &str) -> Result<()> {
        self.intake.allocation_receipts(inventory, &format!("{name}.intake"))?;
        if let Some(exchange) = &self.exchange {
            exchange.allocation_receipts(inventory, &format!("{name}.waves"))?;
        }
        Ok(())
    }

    /// Connects a [`SparkExperts::new_world`] transport whose `capacity`-row
    /// waves land in an intake chosen by [`choose_mode`] for its `(NIC, GPU)` route.
    pub fn new(library: &'a NativeLibrary, world: cuteafd_transport::expert::SparkWorld, peers: &[std::net::SocketAddr], capacity: u32,
        config: cuteafd_transport::TcpTransportConfig, row_bytes: usize) -> Result<Self> {
        let timing = config.timing;
        let transport = SparkExperts::new_world(world, peers, capacity, config, 0)?;
        Self::with_egress_waves(library, transport, row_bytes, IntakePreference::Probed, true, false, 1, capacity, timing)
    }

    /// A link admitting `waves` outstanding waves of up to `capacity` rows,
    /// each with its own return slot ([`SparkIntake::with_waves`]). Waves are
    /// received in dispatch order, with one GPU landing range per slot.
    /// `capacity` bounds every request on the transport; each return slot
    /// holds `wave_rows` (at most `capacity`), the widest wave in flight.
    pub fn new_waves(library: &'a NativeLibrary, world: cuteafd_transport::expert::SparkWorld,
        peers: &[std::net::SocketAddr], capacity: u32, config: cuteafd_transport::TcpTransportConfig,
        row_bytes: usize, waves: usize, wave_rows: u32) -> Result<Self> {
        ensure!((1..=capacity).contains(&wave_rows), "Spark return slot rows exceed the transport capacity");
        let timing = config.timing;
        let mut transport = SparkExperts::new_world(world, peers, capacity, config, 0)?;
        transport.set_max_waves(waves)?;
        Self::with_egress_waves(library, transport, row_bytes, IntakePreference::Probed, true, true, waves, wave_rows, timing)
    }

    /// Construct exactly the endpoint geometry already admitted. The existing
    /// receive probe still runs inside with_egress_waves, never in preparation.
    pub fn prepared(library: &'a NativeLibrary, world: cuteafd_transport::expert::SparkWorld,
        peers: &[std::net::SocketAddr], config: cuteafd_transport::TcpTransportConfig,
        admitted: cuteafd_loader_placement::placement::PreparedSparkLink) -> Result<Self> {
        use cuteafd_loader_placement::placement::SparkWaveStaging;
        let spec = admitted.geometry();
        ensure!(spec.intake.ranks == peers.len() && spec.endpoints.endpoint.capacity as u64 == spec.intake.rows
            && config.max_frame_bytes == spec.endpoints.rings.max_frame_bytes,
            "Spark construction differs from admitted endpoint geometry");
        let timing = config.timing;
        let capacity = spec.endpoints.endpoint.capacity;
        let mut transport = SparkExperts::new_world(world, peers, capacity, config, 0)?;
        transport.set_max_waves(spec.intake.waves)?;
        let enable_egress = matches!(spec.waves.staging, SparkWaveStaging::Registered { .. })
            || spec.unused_egress_bytes.is_some();
        let mut link = Self::with_egress_waves(library, transport, usize::try_from(spec.intake.row_bytes)?,
            IntakePreference::Probed, enable_egress, spec.prefill, spec.intake.waves, capacity, timing)?;
        ensure!(admitted.candidates().iter().any(|candidate| candidate.mode == link.intake.mode.planner_mode()),
            "probed Spark intake mode was not admitted");
        link.admitted = Some(admitted);
        Ok(link)
    }

    /// Selected retained owner candidate; this is passive metadata from the
    /// already constructed exchange, not a new transport probe.
    pub fn selected_admission(&self) -> Option<(cuteafd_loader_placement::placement::SparkIntakeMode, bool)> {
        self.exchange.as_ref().map(|waves|
            (self.intake.mode.planner_mode(), waves.has_pinned_landing()))
    }

    /// Return slots.
    pub fn waves(&self) -> usize { self.intake.waves() }
    pub fn slots(&self) -> usize { self.intake.slots() }
    pub fn world_size(&self) -> usize { self.world_size }
    pub fn world(&self) -> cuteafd_transport::expert::SparkWorld { self.world }
    /// The most rows any request on this link may carry.
    pub fn capacity(&self) -> u32 { self.capacity }
    /// Execute a full-capacity wave only after the caller has solved remote ownership.
    pub fn warm_experts(&mut self, shape: &cuteafd_transport::SparkSessionShape,
        layer: usize, experts: usize, kind: cuteafd_transport::ExpertV2SourceKind) -> Result<()> {
        let request = warm_request(shape, layer, experts, kind)?;
        let stream = WarmStream::new(self.intake.library())?;
        let exchange = self.exchange()?;
        let payload = exchange.compact_payload(shape.row_count as usize);
        let ticket = exchange.send_request(request, payload)?;
        exchange.land_drained(ticket, stream.raw())?;
        stream.finish()
    }

    /// The intake planes' device (the reduce's GPU).
    pub fn device(&self) -> i32 { self.intake.device() }

    /// Adopts an existing topology-bound or canonical transport without changing
    /// its route contract, rank identities or connection configuration.
    pub fn from_transport(library: &'a NativeLibrary, transport: SparkExperts,
        row_bytes: usize, preference: IntakePreference, timing: bool) -> Result<Self> {
        let capacity = transport.capacity();
        Self::with_egress_waves(library, transport, row_bytes, preference, false, false, 1, capacity, timing)
    }

    /// [`Self::from_transport`] with `waves` outstanding waves of `wave_rows`
    /// rows (one prefill transport with N waves, PLAN "Prefill contract").
    pub fn from_transport_waves(library: &'a NativeLibrary, mut transport: SparkExperts,
        row_bytes: usize, preference: IntakePreference, waves: usize, wave_rows: u32, timing: bool) -> Result<Self> {
        ensure!((1..=transport.capacity()).contains(&wave_rows), "Spark return slot rows exceed the transport capacity");
        transport.set_max_waves(waves)?;
        Self::with_egress_waves(library, transport, row_bytes, preference, false, true, waves, wave_rows, timing)
    }

    #[allow(clippy::too_many_arguments)]
    fn with_egress_waves(library: &'a NativeLibrary, mut transport: SparkExperts,
        row_bytes: usize, preference: IntakePreference, enable_egress: bool, prefill: bool, waves: usize, wave_rows: u32,
        timing: bool) -> Result<Self> {
        check_reply_width(library.expert_hidden()?, cuteafd_core::expert_geometry(), row_bytes)?;
        let _memory_scope = cuteafd_ffi::memory_ledger::scope("spark-intake");
        let ranks = transport.world_size();
        let capacity = transport.capacity();
        library.v41_compact_reducer()?.require_plane_reduction(ranks as u32)?;
        let resolve_route = || transport.rdma_route();
        let route = LandingRoute::new(transport.rdma_route_peer(), &resolve_route);
        let (mode, reason) = choose_preferred_mode(library, route, preference)?.mode_for(ranks * capacity as usize * row_bytes);
        tracing::info!(mode = mode.name(), ranks, capacity, %reason, "Spark transport intake");
        let intake = SparkIntake::with_waves(library, mode, ranks, wave_rows as usize, row_bytes, waves)?;
        // SAFETY: the link drops its transport (and its exchange's) before its
        // intake, and every wave's planes are read only between its landing
        // and its consume, both ordered by the exchange.
        unsafe { intake.attach(&mut transport)? };
        log_transfer_plan(mode, ranks);
        let world = transport.world();
        Ok(Self { prefill, intake: std::rc::Rc::new(intake), egress_bytes: 0, egress_enabled: enable_egress,
            terminal_library: None, terminal_released: false, exchange: None, transport: Some(transport),
            staging_bytes: 0, masked_routes: false, route_observer: None, bootstrap: None, timing, world, world_size: ranks, capacity, admitted: None,
            #[cfg(any(test, feature = "test-support"))] mock: None })
    }

    /// Attach a lock-free `#1520` Step 3 [`WaveRouteObserver`] before [`Self::bootstrap`].
    pub fn set_route_observer(
        &mut self,
        observer: std::sync::Arc<crate::shared::experts::cache::WaveRouteObserver>,
    ) -> Result<()> {
        ensure!(
            self.exchange.is_none() && self.bootstrap.is_none(),
            "route observer must be set before Spark bootstrap"
        );
        self.route_observer = Some(observer);
        Ok(())
    }

    /// Opt in to masked decode route staging (`RouteStaging::with_masks`, #1520 §5.4)
    /// before [`Self::bootstrap`]. Default links stay unmasked and bit-identical to v10.
    pub fn enable_masked_routes(&mut self) -> Result<()> {
        ensure!(
            self.exchange.is_none() && self.bootstrap.is_none(),
            "masked routes must be enabled before Spark bootstrap"
        );
        self.masked_routes = true;
        Ok(())
    }

    /// Whether this link reserves cold-route mask staging bytes at bootstrap.
    pub fn masked_routes(&self) -> bool {
        self.masked_routes
    }

    /// The transport while no exchange runs (setup and teardown only).
    fn idle_transport(&mut self) -> Result<&mut SparkExperts> {
        ensure!(self.exchange.is_none(), "the Spark transport belongs to its running exchange");
        self.transport.as_mut().context("Spark link has no transport")
    }

    /// Bind the admitted endpoint before bootstrap starts its exchange worker.
    pub fn bind_model_endpoint(&mut self, endpoint: u32) -> Result<()> {
        self.idle_transport()?.bind_model_endpoint(endpoint)
    }

    fn validate_admitted_bootstrap(admitted: &cuteafd_loader_placement::placement::PreparedSparkLink,
        request: &cuteafd_transport::SparkSessionShape, staging: usize,
        egress_enabled: bool) -> Result<()> {
        let spec = admitted.geometry();
        let endpoint = spec.endpoints.endpoint;
        let widest = request.hidden_dtype.row_bytes(request.hidden_dim as usize)?;
        ensure!(request.row_count == endpoint.capacity
            && request.hidden_dim == spec.endpoints.geometry.hidden
            && request.route_count.checked_div(request.row_count)
                == Some(spec.endpoints.geometry.topk)
            && widest == endpoint.ingress.request_row_bytes(request.hidden_dim as usize),
            "Spark bootstrap differs from admitted request geometry");
        let expected = match spec.waves.staging {
            cuteafd_loader_placement::placement::SparkWaveStaging::Registered { slot_bytes }
            | cuteafd_loader_placement::placement::SparkWaveStaging::Standalone { slot_bytes } => slot_bytes,
        };
        ensure!(staging.max(256) as u64 <= expected, "Spark request staging exceeds admission");
        if egress_enabled {
            let expected = match spec.waves.staging {
                cuteafd_loader_placement::placement::SparkWaveStaging::Registered { slot_bytes } => slot_bytes,
                _ => spec.unused_egress_bytes.context("registered egress missing from admission")?
                    / spec.intake.waves as u64,
            };
            ensure!(registered_egress_bytes(request)? as u64 == expected,
                "Spark registered egress differs from admission");
        }
        Ok(())
    }

    /// Completes every rank's persistent bootstrap without dispatching a wave,
    /// so the workers' immutable installed grouping is readable before the
    /// first request and the rings its widest wave needs are already
    /// registered, then starts the link's exchange worker. Every Spark family
    /// calls this once, right after [`Self::enable_terminal_ownership`] and
    /// before anything plans against the transport.
    ///
    /// `request` must be the widest wave the family dispatches (the one its
    /// start-up warm-up sends): it sizes every rank's registered rings and
    /// each slot's wave staging.
    pub fn bootstrap(&mut self, request: &cuteafd_transport::SparkSessionShape) -> Result<()> {
        let staging = bootstrap_staging_bytes(request, self.masked_routes)?;
        if let Some(admitted) = &self.admitted {
            Self::validate_admitted_bootstrap(admitted, request, staging, self.egress_enabled)?;
        }
        let (egress_enabled, egress_bytes, waves) = (self.egress_enabled, self.egress_bytes, self.slots());
        let transport = self.idle_transport()?;
        let mut registered = egress_bytes;
        if egress_enabled && egress_bytes == 0 {
            let bytes = registered_egress_bytes(request)?;
            let _memory_scope = cuteafd_ffi::memory_ledger::scope("spark-intake");
            transport.enable_egress(bytes)?;
            registered = bytes;
            tracing::info!(slot_bytes = bytes, slots = waves, min_bytes = EGRESS_MIN_BYTES,
                registered_bytes = bytes * waves, "Spark registered request egress");
        }
        transport.bootstrap(request)?;
        self.egress_bytes = registered;
        self.staging_bytes = staging;
        self.bootstrap = Some(request.clone());
        self.start()
    }

    /// Starts the exchange worker on the idle transport.
    fn start(&mut self) -> Result<()> {
        let intake = &self.intake;
        intake.release_uploads()?;
        let transport = self.transport.take().context("Spark link has no transport")?;
        // A link whose registered request ring has a slot per wave, each large
        // enough, stages in those slots: every rank then sends each request
        // straight from its slot (RDMA WRITE chunks or a gathered SEND), with
        // no per-rank copy. Otherwise each slot gets its own pinned arena.
        let egress = match transport.egress_arenas() {
            Ok(egress) => egress,
            Err(error) => { self.transport = Some(transport); return Err(error); }
        };
        let bytes = self.staging_bytes.max(256);
        let slots = intake.slots();
        let registered = egress.len() == slots && egress.iter().all(|arena| arena.bytes() >= bytes);
        let arenas = if registered { Ok(egress) } else {
            let _scope = cuteafd_ffi::memory_ledger::scope("spark-intake");
            (0..slots).map(|_| cuteafd_transport::StagingArena::new(bytes)).collect::<Result<Vec<_>>>()
        };
        let arenas = match arenas {
            Ok(arenas) => arenas,
            Err(error) => { self.transport = Some(transport); return Err(error); }
        };
        tracing::info!(slots, bytes, registered, "Spark exchange staging");
        let landing = transport.gpu_landing_ranks().iter().enumerate()
            .fold(0u8, |bits, (rank, &landed)| if landed { bits | 1 << rank } else { bits });
        let geometry = crate::shared::spark_waves::Intake { prefill: self.prefill, ranks: intake.ranks(), row_bytes: intake.row_bytes(),
            ranges: intake.ranges(), geometry: intake.geometry(),
            landing: if intake.mode == IntakeMode::Gpu { landing } else { 0 }, placed: intake.placed(),
            next_slot: intake.dispatch_slot(), masked_routes: self.masked_routes };
        // Read-only worker metadata, kept so callers need not reach the transport.
        let grouping = transport.installed_grouping().unwrap_or_default();
        let storage = match intake.exchange_storage(&geometry) {
            Ok(storage) => storage,
            Err(error) => { self.transport = Some(transport); return Err(error); }
        };
        if let Some(admitted) = &self.admitted {
            let check = (|| -> Result<()> {
                use cuteafd_loader_placement::{placement::planner::CoordinatorDevices, placement::planner::Lifetime, placement::planner::Location, placement::planner::PhaseOrder};
                use cuteafd_core::memory_layout::Category;
                let physical = [intake.device()];
                let devices = CoordinatorDevices::new(&physical)?;
                let mut inventory = crate::shared::memory::receipts::Inventory::new(devices,
                    "spark-construction", Lifetime::TARGET, Category::Transport, "Spark construction");
                intake.allocation_receipts(&mut inventory, "intake")?;
                for (slot, arena) in arenas.iter().enumerate() {
                    inventory.backed_pinned(&format!("staging.{slot}"), arena.host(), arena.allocation_buffer())?;
                }
                // Reuse the passive retained-owner receipt path before the worker
                // takes the transport. No extra probe, synchronization or device work.
                let mut census = crate::shared::memory::receipts::Census::default();
                census.owners(inventory.receipts);
                let mut transport_owners = transport.allocation_census();
                transport_owners.resolve_recycled_frames();
                census.transport("transport", transport_owners, devices, Lifetime::TARGET)?;
                census.normalize(PhaseOrder::DRAFT_THEN_TARGET)?;
                let rank = admitted.geometry().intake.gpu;
                let owners = census.receipts.into_iter().map(|receipt| {
                    let mut owner = receipt.allocation;
                    if owner.location == Location::coordinator(0) { owner.location = Location::coordinator(rank); }
                    owner
                }).collect::<Vec<_>>();
                let all = if intake.ranks() == 8 { u8::MAX } else { (1u8 << intake.ranks()) - 1 };
                admitted.check_owners(intake.mode.planner_mode(), geometry.landing & all != all, &owners)?;
                Ok(())
            })();
            if let Err(error) = check { self.transport = Some(transport); return Err(error); }
        }
        self.exchange = Some(crate::shared::spark_waves::Waves::start_with_observer(
            intake.library,
            geometry,
            transport,
            grouping,
            arenas,
            self.timing,
            storage,
            self.route_observer.clone(),
        )?);
        Ok(())
    }

    /// A cancelled prefill unit chain releases this
    /// link's device waits before its drain ([`crate::shared::spark_waves::Waves::release_waits`]).
    /// A link whose exchange is not started has none.
    pub fn release_waits(&mut self) {
        if let Some(exchange) = self.exchange.as_mut() { exchange.release_waits(); }
    }

    /// Whether the active exchange has any dispatched wave not yet landed.
    pub fn has_outstanding_waves(&self) -> bool {
        self.exchange.as_ref().is_some_and(crate::shared::spark_waves::Waves::has_outstanding)
    }

    /// The link's exchange: every Spark wave goes through it.
    pub fn exchange(&mut self) -> Result<&mut crate::shared::spark_waves::Waves<'a>> {
        #[cfg(any(test, feature = "test-support"))]
        if let Some(mock) = &mut self.mock { return Ok(&mut mock.waves); }
        self.exchange.as_mut().context("Spark link exchange not started (bootstrap first)")
    }

    /// Stops the exchange and returns its transport to the link (resets and
    /// terminal teardown). Every wave must have landed and been consumed, and
    /// the consuming streams drained.
    fn stop(&mut self) -> Result<()> {
        if let Some(exchange) = self.exchange.take() {
            let (transport, frames, next) = exchange.stop::<SparkExperts>()?;
            self.intake.keep_frames(frames)?;
            self.intake.resume_at(next);
            self.transport = Some(transport);
        }
        Ok(())
    }

    /// Reuse after cancellation: stops the exchange (its consumers drained),
    /// resets the connections and starts it again.
    pub fn reset_connections(&mut self) -> Result<()> {
        if let Some(exchange) = self.exchange.take() {
            // A failed exchange already abandoned its waves; a cancelled one
            // gives up the engine's unlanded waves without a failure (the
            // process stays healthy) and releases their waits. Either way the
            // worker hands its transport back (#784).
            let (transport, frames, result) = exchange.cancel::<SparkExperts>()?;
            self.intake.keep_frames(frames)?;
            self.transport = Some(transport);
            if let Err(error) = result {
                tracing::warn!(error = %format!("{error:#}"), "Spark exchange closed with a failure; resetting its transport");
            }
        }
        let intake = std::rc::Rc::clone(&self.intake);
        let transport = self.transport.as_mut().context("Spark link has no transport")?;
        intake.reset(transport)?;
        // Re-open every rank's session as bootstrap did: the exchange reads
        // which ranks land in device memory from the live sessions.
        if let Some(shape) = &self.bootstrap {
            transport.bootstrap(shape)?;
        }
        self.start()
    }

    /// Immutable worker metadata from the bootstrap (installed grouping).
    pub fn installed_grouping(&self) -> Result<Vec<cuteafd_transport::worker_selection::InstalledExpertGrouping>> {
        // The grouping is fixed at bootstrap; the exchange keeps a copy.
        match (&self.exchange, &self.transport) {
            (Some(exchange), _) => Ok(exchange.installed_grouping().to_vec()),
            (None, Some(transport)) => transport.installed_grouping(),
            (None, None) => anyhow::bail!("Spark link has no transport"),
        }
    }

    /// Must precede connection/bootstrap so a temporary failed endpoint can
    /// retain the same external landing and pinned-upload owners as submit.
    pub fn enable_terminal_ownership(&mut self, library: Arc<NativeLibrary>) -> Result<()> {
        ensure!(std::ptr::eq(library.as_ref(),self.intake.library),"terminal intake must retain its actual native library owner");
        self.intake.library.rdma_rc_endpoint_quiesce_available()?;
        self.idle_transport()?.enable_terminal_ownership()?;
        self.terminal_library = Some(library);
        Ok(())
    }

    /// Override whether the admitted Spark backend publishes an installed expert
    /// grouping during bootstrap (must be called before [`Self::bootstrap`]).
    pub fn set_expect_installed_grouping(&mut self, expected: bool) -> Result<()> {
        self.idle_transport()?.set_expect_installed_grouping(expected)
    }

    /// Closes the exchange worker (releasing any queued waits if waves are still
    /// outstanding), returning the transport to this link while retaining intake
    /// planes and reply frames so the caller can drain compute streams before
    /// dropping the link (which destroys QPs and device request-plane MRs).
    pub fn close_exchange(&mut self) {
        #[cfg(any(test, feature = "test-support"))]
        if let Some(mock) = &mut self.mock { mock.close_worker(); }
        if let Some(exchange) = self.exchange.take() {
            match exchange.close::<SparkExperts>() {
                Ok((transport, frames, result)) => {
                    if let Err(error) = self.intake.keep_frames(frames) {
                        tracing::error!(error = %format!("{error:#}"), "retaining Spark reply frames during close");
                    }
                    self.transport = Some(transport);
                    if let Err(error) = result {
                        tracing::warn!(error = %format!("{error:#}"), "Spark exchange closed with a failure");
                    }
                }
                Err(error) => {
                    tracing::error!(error = %format!("{error:#}"), "Spark exchange worker failed to close");
                }
            }
        }
    }

    /// Terminal teardown, step 1: closes the exchange (releasing every queued
    /// wait), takes its transport back and quiesces the QPs (#784: the
    /// exchange owns the transport once started).
    pub fn terminal_quiesce(&mut self) -> Result<()> {
        #[cfg(any(test, feature = "test-support"))]
        if let Some(mock) = &mut self.mock { mock.close_worker(); return Ok(()); }
        if let Some(exchange) = self.exchange.take() {
            // Teardown may abandon waves; the worker then fails, releases its
            // waits and still hands the transport back.
            let (transport, frames, result) = exchange.close::<SparkExperts>()?;
            self.intake.keep_frames(frames)?;
            self.transport = Some(transport);
            if let Err(error) = result {
                tracing::warn!(error = %format!("{error:#}"), "Spark exchange closed with a failure; quiescing its transport");
            }
        }
        self.transport.as_mut().context("Spark link has no transport")?.terminal_quiesce()
    }
    pub fn terminal_drain_copies(&self) -> Result<()> { self.intake.terminal_drain_copies() }
    pub fn terminal_release(&mut self) -> Result<()> {
        #[cfg(any(test, feature = "test-support"))]
        if self.mock.is_some() { return Ok(()); }
        // Validate successful QP quiescence before releasing any held source.
        self.transport.as_mut().context("Spark link has no transport")?.terminal_release()?;
        self.intake.terminal_release_payloads()?;
        self.terminal_released = true;
        Ok(())
    }
}

impl Drop for SparkLink<'_> {
    fn drop(&mut self) {
        // The exchange joins first; with waves outstanding it fails and
        // releases every queued wait.
        drop(self.exchange.take());
        if self.transport.as_ref().is_some_and(SparkExperts::terminal_owned) && !self.terminal_released {
            // Drop may run inside fallible connection or submission scopes,
            // before the engine regains control. QP quiescence alone cannot
            // prove the compute stream passed these planes/pinned sources.
            // Retain the whole intake until process teardown. The transport
            // separately retains endpoint/library owners if quiescence fails.
            std::mem::forget(self.intake.clone());
            if let Some(library)=self.terminal_library.take() { std::mem::forget(library); }
            tracing::error!("retaining terminal intake whose complete consumer drainage was not proven");
        }
    }
}

/// Refuses a link whose native reducer would work in another width than the model's replies. The native width is one
/// setting for the whole process, taken from the geometry when the library is loaded: without it the reducer would leave
/// out or misplace values and report no error. `row_bytes` is what the family derives from its own model.
fn check_reply_width(native: u32, geometry: cuteafd_core::ExpertGeometry, row_bytes: usize) -> Result<()> {
    let fix = "set the model's expert geometry before the native library is loaded (NativeLibrary::load_for_experts)";
    ensure!(native == geometry.hidden,
        "the native reply reducer is set to hidden size {native}, but this process runs experts of {}: {fix}", geometry.hidden);
    // Partial replies carry a mix of experts per row, and the coordinator adds them with its own program.
    ensure!(geometry.partial_replies() || geometry.reply_row_bytes() == Some(row_bytes),
        "the model's Spark replies have {row_bytes} bytes per row, but the native reply reducer is set to hidden size {native} \
         ({} bytes per row): {fix}", geometry.reply_row_bytes().unwrap_or(0));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replies_of_another_width_than_the_native_reducer_are_refused() {
        use cuteafd_core::ExpertGeometry as G;
        let all = [G::DEEPSEEK_V41, G::DEEPSEEK_V4_FLASH, G::DEEPSEEK_V4_PRO, G::GLM5, G::MIMO_V2_FLASH, G::MIMO_V26_PRO,
            G::GLM5_FLASH, G::QWEN4, G::QWEN4_MOE, G::KIMI_K3, G::MISTRAL_LARGE4, G::MINIMAX_M3, G::INKLING2, G::INKLING2_MINI,
            G::STEP5, G::MUSE_SPARK, G::HY4_FLASH, G::HY4, G::ERNIE55_FLASH, G::ERGO, G::NEMOCHONK_NANO, G::NEMOCHONK_FLASH];
        let unset = G::DEEPSEEK_V41;
        for model in all {
            let bytes = model.reply_row_bytes().unwrap();
            check_reply_width(model.hidden, model, bytes).unwrap();
            if model.hidden == unset.hidden { continue; }
            // Nobody set the geometry: native library and process agree with each other, but not with the model.
            let error = check_reply_width(unset.hidden, unset, bytes).unwrap_err().to_string();
            assert!(error.contains(&format!("{bytes} bytes per row")) && error.contains("hidden size 5120"), "{error}");
            // The library was loaded before the geometry was set.
            let error = check_reply_width(unset.hidden, model, bytes).unwrap_err().to_string();
            assert!(error.contains("hidden size 5120") && error.contains(&format!("experts of {}", model.hidden)), "{error}");
        }
        // A partial reply has one record per expert of a row, so its rows are wider than a sum's; nobody else's may be.
        for model in all {
            let (sum, partial) = (model.reply_row_bytes().unwrap(), model.topk as usize * model.hidden as usize * 2);
            assert!(partial > sum);
            let own = [G::ERGO, G::MUSE_SPARK].contains(&model);
            assert_eq!(check_reply_width(model.hidden, model, partial).is_ok(), own, "{model:?}");
        }
    }

    /// Through the constructor that every family's link uses, on the CPU stand-in for the native library.
    #[test]
    fn a_link_of_another_width_is_not_built() -> Result<()> {
        // Select V4.1 explicitly when this test runs alone; under a shared test binary,
        // use whichever geometry the process already locked in.
        let geometry = match cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::DEEPSEEK_V41) {
            Ok(()) => cuteafd_core::ExpertGeometry::DEEPSEEK_V41,
            Err(existing) => existing,
        };
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let own = geometry.reply_row_bytes().unwrap();
        assert_eq!(library.expert_hidden()?, geometry.hidden);
        let build = |row_bytes: usize, waves: Option<usize>| -> String {
            let world = cuteafd_transport::expert::SparkWorld::canonical(2).unwrap();
            let peers = ["127.0.0.1:9".parse().unwrap(), "127.0.0.2:9".parse().unwrap()];
            let config = cuteafd_transport::TcpTransportConfig::default();
            let link = match waves {
                None => SparkLink::new(&library, world, &peers, 64, config, row_bytes),
                Some(waves) => SparkLink::new_waves(&library, world, &peers, 64, config, row_bytes, waves, 64),
            };
            link.err().map_or_else(String::new, |error| format!("{error:#}"))
        };
        for waves in [None, Some(2)] {
            let refused = build(own + 2048, waves);
            assert!(refused.contains(&format!("{} bytes per row", own + 2048)), "{refused}");
            let other = build(own, waves);
            assert!(!other.contains("bytes per row"), "the right width was refused: {other}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
    fn mimo_endpoint_reservation_matches_allocated_backing() -> Result<()> {
        use cuteafd_loader_mimo_v2::{families::mimo_v2::admission, families::mimo_v2::MimoExpertInput, families::mimo_v2::MimoV2Config};
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build()?;
        for hidden in [17, 6144] {
            let cfg = MimoV2Config::from_hf(&serde_json::json!({
                "model_type": "mimo_v2", "num_hidden_layers": 1, "hidden_size": hidden,
                "num_attention_heads": 1, "num_key_value_heads": 1, "head_dim": 128,
                "v_head_dim": 128, "rope_theta": 10000.0, "swa_rope_theta": 10000.0,
                "sliding_window": 128, "vocab_size": 256, "intermediate_size": 256,
                "n_routed_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 128,
            }))?;
            use cuteafd_loader_mimo_v2::families::mimo_v2::decode_graph::MimoDecodeCapacity;
            // Both boot capacities (#438): the decode endpoint allocates the capacity's rows.
            for capacity in [MimoDecodeCapacity::M64, MimoDecodeCapacity::M128] {
            for ranks in [1, 2, 6] { for rows in [1, 64, 256] { for waves in [1, 3, 4] {
                // Reload resets the fake DSO's bounded, lifetime-wide event registry.
                let library = fixture.load()?;
                let endpoints = admission::spark_endpoints(rows, MimoExpertInput::Fp8, capacity)?;
                assert_eq!(endpoints[0].capacity as usize, capacity.rows());
                let reservation = admission::transport_reservations(&cfg, 1, 0, rows, waves, ranks,
                    cuteafd_core::SparkReplyFormat::Bf16, capacity)?;
                let planned = reservation.iter().find(|item| item.name == "transport.spark_intake_planes").unwrap().bytes;
                let owner = "test/mimo-endpoint-reservation";
                let _owner = cuteafd_ffi::memory_ledger::owner(owner);
                let decode = SparkIntake::with_waves(&library, IntakeMode::Gpu, ranks,
                    endpoints[0].capacity as usize, hidden * 2, 1)?;
                let prefill = SparkIntake::with_waves(&library, IntakeMode::Gpu, ranks,
                    endpoints[1].capacity as usize, hidden * 2, waves)?;
                for (intake, slots) in [(&decode, 1), (&prefill, waves)] {
                    let backing: u64 = intake.planes.iter().map(|plane| plane._allocation.buffer.bytes as u64).sum();
                    assert_eq!(backing, cuteafd_loader_placement::serving_capacity::prefill_return_bytes(
                        slots as u64, intake.rows as u64, ranks as u64, hidden as u64));
                }
                let actual = cuteafd_ffi::memory_ledger::snapshot()
                    .by_owner(cuteafd_ffi::memory_ledger::Space::Device, library.cuda_get_device()?)
                    .get(owner).copied().unwrap_or(0);
                assert_eq!(decode.rows, capacity.rows(), "decode intake rows");
                assert_eq!(planned, actual as u64,
                    "hidden={hidden} ranks={ranks} rows={rows} waves={waves} decode={}", capacity.rows());
                drop((decode, prefill));
                assert_eq!(cuteafd_ffi::memory_ledger::snapshot()
                    .by_owner(cuteafd_ffi::memory_ledger::Space::Device, library.cuda_get_device()?)
                    .get(owner).copied().unwrap_or(0), 0);
            } } }
            }
        }
        Ok(())
    }

    #[test]
    fn padded_partial_reserve_keeps_logical_wave_offsets_and_plan_charge() -> Result<()> {
        let (waves, rows, row_bytes, ranks) = (3, 2752, 34_864, 6);
        let geometry = SlotGeometry::new(waves, rows)?;
        let logical = geometry.reserve_rows() * row_bytes;
        let backing = cuteafd_core::serving_capacity::spark_intake_allocation_bytes(logical as u64)?;
        assert!(backing > logical as u64);
        for base in [4096, 4608] {
            let (aligned_offset, registered_bytes) = cuteafd_core::serving_capacity::spark_intake_export_range(base, logical as u64)?;
            assert_eq!((base + aligned_offset) % 4096, 0);
            assert!(aligned_offset + registered_bytes <= backing);
            cuteafd_core::serving_capacity::validate_spark_intake_export(base + aligned_offset, registered_bytes)?;
        }
        for slot in 0..waves {
            let (offset, bytes) = geometry.slice(slot, row_bytes);
            assert_eq!((offset, bytes), (slot * rows * row_bytes, rows * row_bytes));
            assert!((offset + bytes) as u64 <= backing);
        }
        assert_eq!(cuteafd_loader_placement::serving_capacity::prefill_return_bytes(
            waves as u64, rows as u64, ranks, row_bytes as u64 / 2), ranks * backing);
        Ok(())
    }

    fn probe(gpu_gbps: f64) -> GpuLandingProbe {
        GpuLandingProbe {
            rdma_device: "mlx5_0".into(), cuda_device: 0, dma_buf: true, gpudirect_rdma: true,
            writes_ordering: 100, can_flush_remote_writes: false, flush_writes_options: 0,
            same_root_complex: false, rdma_root_bus: "pci0000:00".into(), gpu_root_bus: "pci0000:10".into(),
            registered: true, gpu_gbps, host_gbps: 52.4, status: String::new(), error: None,
        }
    }

    #[test]
    fn fabric_landing_without_a_peer_needs_a_sole_rdma_address() {
        use cuteafd_transport::fabric::{RdmaPort, RdmaSelection};
        let port = |roce_v2: Vec<(u32, std::net::Ipv4Addr)>| RdmaPort { device: "mlx5_0".into(), port: 1, active: true,
            link_layer: "Ethernet".into(), link_gbps: 400.0, netdev: Some("eno1".into()), mtu: Some(9000), roce_v2,
            subnets: vec![], pci: None };
        let rail = std::net::Ipv4Addr::new(10, 55, 0, 22);
        assert_eq!(sole_rdma_address(&[port(vec![(7, rail)])]).unwrap(),
            RdmaSelection { device: "mlx5_0".into(), port: 1, gid_index: 7 });
        // A management address beside the rail (lower index): no guess.
        let error = sole_rdma_address(&[port(vec![(3, std::net::Ipv4Addr::new(192, 168, 1, 50)), (7, rail)])])
            .unwrap_err().to_string();
        assert!(error.contains("--landing-peer") && error.contains("192.168.1.50"), "{error}");
        assert!(sole_rdma_address(&[port(vec![])]).is_err());
    }

    #[test]
    fn shared_intake_warms_the_link_before_timing_gpu_landing() {
        let source = include_str!("spark_intake.rs");
        let choose = source.split("fn choose_mode_in(").nth(1).unwrap()
            .split("pub fn choose_mode(").next().unwrap();
        let warmup = choose.find("warm_landing_link(library)").unwrap();
        let timed = choose.find("probe_gpu_landing_for_route(library, &rdma)").unwrap();
        assert!(choose.find("cache.get_or_init_route(").unwrap() < warmup, "cached choices must not warm again");
        assert!(choose.find("\"gpu\" | \"auto\" =>").unwrap() < warmup,
            "explicit host/pinned must not probe or warm");
        assert!(warmup < timed, "cold PCIe/device rates must not choose the serving path");
    }

    #[test]
    fn landing_choice_cache_does_not_hold_map_lock_during_probe() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::mpsc;
        use std::time::Duration;

        struct ReleaseOnDrop(Option<mpsc::Sender<()>>);
        impl ReleaseOnDrop {
            fn release(&mut self) {
                if let Some(tx) = self.0.take() {
                    let _ = tx.send(());
                }
            }
        }
        impl Drop for ReleaseOnDrop {
            fn drop(&mut self) { self.release(); }
        }

        let make_choice = |setting: &str, mode: IntakeMode, reason: &str| IntakeChoice {
            setting: setting.into(), mode, reason: reason.into(), probe: None, h2d_gbps: None,
        };
        let cache = Arc::new(LandingChoiceCache::default());
        let cached_key = LandingRouteKey {
            setting: "auto".into(), cuda_device: 0, rdma_device: "mlx5_0".into(), port: 1, gid_index: 3,
        };
        let slow_key = LandingRouteKey {
            setting: "auto".into(), cuda_device: 1, rdma_device: "mlx5_0".into(), port: 1, gid_index: 3,
        };
        let other_key = LandingRouteKey {
            setting: "gpu".into(), cuda_device: 2, rdma_device: "mlx5_1".into(), port: 1, gid_index: 3,
        };

        let seeded = cache.get_or_init_route(cached_key.clone(), || {
            make_choice("auto", IntakeMode::Gpu, "pre-cached route")
        });
        assert_eq!(seeded.reason, "pre-cached route");

        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let mut release_guard = ReleaseOnDrop(Some(release_tx));

        let slow_cache = Arc::clone(&cache);
        let slow_key_t1 = slow_key.clone();
        let slow_thread = std::thread::spawn(move || {
            slow_cache.get_or_init_route(slow_key_t1, || {
                entered_tx.send(()).expect("signal probe entry");
                // Held until the test releases it (its guard also does when unwinding).
                release_rx.recv().expect("release slow probe");
                make_choice("auto", IntakeMode::Gpu, "slow route probed once")
            })
        });

        entered_rx.recv_timeout(Duration::from_secs(30))
            .expect("slow probe thread must enter its probe closure");

        // While slow_key is actively inside its probe closure, a cached-key lookup must complete
        // immediately without blocking on slow_key or invoking its fallback closure.
        let (hit_tx, hit_rx) = mpsc::channel();
        let hit_cache = Arc::clone(&cache);
        let hit_key = cached_key.clone();
        let hit_thread = std::thread::spawn(move || {
            let choice = hit_cache.get_or_init_route(hit_key, || {
                panic!("cached key must not re-run probe closure")
            });
            let _ = hit_tx.send(choice);
        });
        let hit = hit_rx.recv_timeout(Duration::from_secs(30))
            .expect("cached key lookup blocked while another key was probing");
        assert_eq!(hit.mode, IntakeMode::Gpu);
        assert_eq!(hit.reason, "pre-cached route");
        hit_thread.join().expect("hit thread join");

        // A different uncached key must also insert and complete its own probe concurrently.
        let (other_tx, other_rx) = mpsc::channel();
        let other_cache = Arc::clone(&cache);
        let other_key_t3 = other_key.clone();
        let other_thread = std::thread::spawn(move || {
            let choice = other_cache.get_or_init_route(other_key_t3, || {
                make_choice("gpu", IntakeMode::Gpu, "concurrent other key")
            });
            let _ = other_tx.send(choice);
        });
        let other = other_rx.recv_timeout(Duration::from_secs(30))
            .expect("distinct uncached key blocked while another key was probing");
        assert_eq!(other.setting, "gpu");
        assert_eq!(other.reason, "concurrent other key");
        other_thread.join().expect("other thread join");

        // A concurrent lookup on the SAME slow_key waits for the first probe and does not re-probe.
        let duplicate_probes = Arc::new(AtomicUsize::new(0));
        let dup_probes = Arc::clone(&duplicate_probes);
        let (dup_tx, dup_rx) = mpsc::channel();
        let dup_cache = Arc::clone(&cache);
        let slow_key_t4 = slow_key.clone();
        let dup_thread = std::thread::spawn(move || {
            let choice = dup_cache.get_or_init_route(slow_key_t4, || {
                dup_probes.fetch_add(1, Ordering::SeqCst);
                make_choice("auto", IntakeMode::Pinned, "duplicate probe must not run")
            });
            let _ = dup_tx.send(choice);
        });
        assert!(matches!(dup_rx.recv_timeout(Duration::from_millis(50)), Err(mpsc::RecvTimeoutError::Timeout)),
            "same-key concurrent lookup must wait for the in-flight probe");

        release_guard.release();
        let slow = slow_thread.join().expect("slow thread join");
        let dup = dup_rx.recv_timeout(Duration::from_secs(30))
            .expect("same-key waiter must complete once in-flight probe finishes");
        dup_thread.join().expect("dup thread join");
        assert_eq!(slow.reason, "slow route probed once");
        assert_eq!(dup.reason, "slow route probed once");
        assert_eq!(duplicate_probes.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn landing_choice_cache_pre_key_failure_does_not_block_other_keys_or_flip_flop() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::mpsc;
        use std::time::Duration;

        struct ReleaseOnDrop(Option<mpsc::Sender<()>>);
        impl ReleaseOnDrop {
            fn release(&mut self) {
                if let Some(tx) = self.0.take() {
                    let _ = tx.send(());
                }
            }
        }
        impl Drop for ReleaseOnDrop {
            fn drop(&mut self) { self.release(); }
        }

        let cache = Arc::new(LandingChoiceCache::default());
        let peer_a: std::net::SocketAddr = "10.55.0.10:19000".parse().unwrap();
        let peer_b: std::net::SocketAddr = "10.56.0.10:19000".parse().unwrap();
        let gpu0_peer_a = LandingPreKey::Route { setting: "auto".into(), cuda_device: 0, peer: peer_a };
        let gpu0_peer_b = LandingPreKey::Route { setting: "auto".into(), cuda_device: 0, peer: peer_b };
        let gpu1_peer_a = LandingPreKey::Route { setting: "auto".into(), cuda_device: 1, peer: peer_a };

        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let mut release_guard = ReleaseOnDrop(Some(release_tx));

        let slow_cache = Arc::clone(&cache);
        let slow_key = gpu0_peer_a.clone();
        let slow_thread = std::thread::spawn(move || {
            slow_cache.resolve_pre_key_or(slow_key, "auto", || -> Result<i32> {
                entered_tx.send(()).expect("signal route entry");
                // Held until the test releases it (its guard also does when unwinding).
                release_rx.recv().expect("release route");
                anyhow::bail!("transient concurrent route failure")
            })
        });

        entered_rx.recv_timeout(Duration::from_secs(30))
            .expect("slow pre-key thread must enter resolve closure");

        // While GPU 0 / peer_a is resolving `route()`, a different peer on the SAME GPU 0
        // and a different GPU (GPU 1) must not block.
        let (other_peer_tx, other_peer_rx) = mpsc::channel();
        let other_peer_cache = Arc::clone(&cache);
        let other_peer_thread = std::thread::spawn(move || {
            let res = other_peer_cache.resolve_pre_key_or(gpu0_peer_b, "auto", || Ok(2i32));
            let _ = other_peer_tx.send(res);
        });
        assert_eq!(
            other_peer_rx.recv_timeout(Duration::from_secs(30))
                .expect("distinct peer pre-key lookup on same GPU blocked while peer_a resolved route")
                .expect("GPU 0 peer_b route resolution must succeed"),
            2
        );
        other_peer_thread.join().expect("other peer thread join");

        let (other_tx, other_rx) = mpsc::channel();
        let other_cache = Arc::clone(&cache);
        let other_thread = std::thread::spawn(move || {
            let res = other_cache.resolve_pre_key_or(gpu1_peer_a, "auto", || Ok(1i32));
            let _ = other_tx.send(res);
        });
        assert_eq!(
            other_rx.recv_timeout(Duration::from_secs(30))
                .expect("distinct device pre-key lookup blocked while another device resolved route")
                .expect("GPU 1 route resolution must succeed"),
            1
        );
        other_thread.join().expect("other thread join");

        // A concurrent waiter on the SAME `(setting, cuda_device, peer)` waits for the in-flight
        // resolution and inherits its frozen failure instead of racing ahead and flip-flopping.
        let waiter_calls = Arc::new(AtomicUsize::new(0));
        let waiter_calls_clone = Arc::clone(&waiter_calls);
        let (waiter_tx, waiter_rx) = mpsc::channel();
        let waiter_cache = Arc::clone(&cache);
        let waiter_key = gpu0_peer_a.clone();
        let waiter_thread = std::thread::spawn(move || {
            let res = waiter_cache.resolve_pre_key_or(waiter_key, "auto", || {
                waiter_calls_clone.fetch_add(1, Ordering::SeqCst);
                Ok(0i32)
            });
            let _ = waiter_tx.send(res);
        });
        assert!(matches!(waiter_rx.recv_timeout(Duration::from_millis(50)), Err(mpsc::RecvTimeoutError::Timeout)),
            "same-key concurrent pre-key lookup must serialize to prevent flip-flop");

        release_guard.release();
        let (first_choice, first_inserted) = slow_thread.join().expect("slow thread join")
            .expect_err("first call must fail");
        let (second_choice, second_inserted) = waiter_rx.recv_timeout(Duration::from_secs(30))
            .expect("waiter must complete once first call finishes")
            .expect_err("waiter must receive frozen failure choice");
        waiter_thread.join().expect("waiter thread join");

        assert!(first_inserted, "first failure must record and log once");
        assert!(!second_inserted, "cached failure must not re-log");
        assert_eq!(first_choice.mode, IntakeMode::Pinned);
        assert_eq!(second_choice.mode, IntakeMode::Pinned);
        assert_eq!(second_choice.reason, first_choice.reason);
        assert!(second_choice.reason.contains("transient concurrent route failure"), "{}", second_choice.reason);
        assert_eq!(waiter_calls.load(Ordering::SeqCst), 0, "waiter must not re-run resolve closure");
    }

    #[test]
    fn choose_mode_caches_route_failure_per_setting_and_device() -> Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct Writer(Arc<Mutex<Vec<u8>>>);
        impl std::io::Write for Writer {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
        }
        fn copy_fixed<const N: usize>(value: &str) -> [std::ffi::c_char; N] {
            let mut out = [0 as std::ffi::c_char; N];
            for (dst, &src) in out.iter_mut().zip(value.as_bytes()).take(N - 1) {
                *dst = src as std::ffi::c_char;
            }
            out
        }
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.extent_only(&library)?;

        let make_probe = |cuda_device: i32| cuteafd_ffi::CuteafdRdmaGpuLandingProbe {
            cuda_device,
            dma_buf_supported: 1,
            gpudirect_rdma_supported: 1,
            writes_ordering: 100,
            registered: 1,
            gpu_gbps: 19.6,
            host_gbps: 35.0,
            device_name: copy_fixed(""),
            status: copy_fixed("dma-buf landing verified"),
            can_flush_remote_writes: 0,
            flush_writes_options: 0,
            same_root_complex: 0,
            rdma_root_bus: copy_fixed("pci0000:00"),
            gpu_root_bus: copy_fixed("pci0000:10"),
        };
        fixture.configure_gpu_landing_probe(&library, 0, Some(&make_probe(0)), cuteafd_ffi::CUTEAFD_STATUS_OK)?;
        fixture.configure_gpu_landing_probe(&library, 1, Some(&make_probe(1)), cuteafd_ffi::CUTEAFD_STATUS_OK)?;

        let cache = LandingChoiceCache::default();
        let peer_a: std::net::SocketAddr = "10.55.0.10:19000".parse()?;
        let peer_b: std::net::SocketAddr = "10.56.0.20:19000".parse()?;
        let peer_c: std::net::SocketAddr = "10.57.0.30:19000".parse()?;
        let peer_a_calls = AtomicUsize::new(0);
        let flaky_peer_a_resolve = || {
            let n = peer_a_calls.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                anyhow::bail!("transient route lookup failure")
            }
            Ok(cuteafd_transport::fabric::RdmaSelection {
                device: "mlx5_0".into(), port: 1, gid_index: 3,
            })
        };
        let peer_a_route = LandingRoute::new(Some(peer_a), &flaky_peer_a_resolve);

        let peer_b_calls = AtomicUsize::new(0);
        let peer_b_resolve = || {
            peer_b_calls.fetch_add(1, Ordering::SeqCst);
            Ok(cuteafd_transport::fabric::RdmaSelection {
                device: "mlx5_1".into(), port: 1, gid_index: 5,
            })
        };
        let peer_b_route = LandingRoute::new(Some(peer_b), &peer_b_resolve);

        let unscoped_calls = AtomicUsize::new(0);
        let flaky_unscoped_resolve = || {
            let n = unscoped_calls.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                anyhow::bail!("unscoped transient route failure")
            }
            Ok(cuteafd_transport::fabric::RdmaSelection {
                device: "mlx5_2".into(), port: 1, gid_index: 7,
            })
        };
        let unscoped_route = LandingRoute::new(None, &flaky_unscoped_resolve);

        let peer_c_calls = AtomicUsize::new(0);
        let peer_c_resolve = || {
            peer_c_calls.fetch_add(1, Ordering::SeqCst);
            Ok(cuteafd_transport::fabric::RdmaSelection {
                device: "mlx5_3".into(), port: 1, gid_index: 9,
            })
        };
        let peer_c_route = LandingRoute::new(Some(peer_c), &peer_c_resolve);

        let captured = Arc::new(Mutex::new(Vec::new()));
        let writer = captured.clone();
        let subscriber = tracing_subscriber::fmt().with_ansi(false).without_time()
            .with_max_level(tracing::Level::INFO)
            .with_writer(move || Writer(writer.clone())).finish();

        cuteafd_core::test_tracing::with_default(subscriber, || -> Result<()> {
            // Call 1 on GPU 0 ("auto", peer_a): route() fails -> cached as Pinned and logged once.
            library.cuda_set_device(0)?;
            let first = choose_mode_in(&cache, "auto", &library, peer_a_route)?;
            assert_eq!(first.setting, "auto");
            assert_eq!(first.mode, IntakeMode::Pinned);
            assert!(first.reason.contains("transient route lookup failure"), "{}", first.reason);
            assert_eq!(peer_a_calls.load(Ordering::SeqCst), 1);
            assert_eq!(fixture.gpu_landing_probe_calls(&library)?, 0);

            // Call 2 on GPU 0 ("auto", peer_a): even though peer_a's resolver would now succeed,
            // returns the cached failure without re-invoking route(), flipping to Gpu, or re-logging.
            let second = choose_mode_in(&cache, "auto", &library, peer_a_route)?;
            assert_eq!(second.setting, "auto");
            assert_eq!(second.mode, IntakeMode::Pinned);
            assert_eq!(second.reason, first.reason);
            assert_eq!(peer_a_calls.load(Ordering::SeqCst), 1);
            assert_eq!(fixture.gpu_landing_probe_calls(&library)?, 0);

            let log_after_two = String::from_utf8(captured.lock().unwrap().clone())?;
            assert_eq!(log_after_two.matches("Spark partial intake").count(), 1,
                "cached route failure must log only once: {log_after_two}");

            // A DIFFERENT peer (peer_b) on the SAME GPU 0 and SAME setting ("auto") must NOT
            // be poisoned by peer_a's cached failure: it resolves its own working NIC and probes Gpu.
            let peer_b_choice = choose_mode_in(&cache, "auto", &library, peer_b_route)?;
            assert_eq!(peer_b_choice.setting, "auto");
            assert_eq!(peer_b_choice.mode, IntakeMode::Gpu);
            assert_eq!(peer_b_choice.probe.as_ref().unwrap().rdma_device, "mlx5_1");
            assert_eq!(peer_b_calls.load(Ordering::SeqCst), 1);
            assert_eq!(fixture.gpu_landing_probe_calls(&library)?, 1);

            // Different setting ("gpu") on GPU 0 and different GPU (GPU 1, "auto") remain isolated for peer_a.
            let gpu_setting = choose_mode_in(&cache, "gpu", &library, peer_a_route)?;
            assert_eq!(gpu_setting.setting, "gpu");
            assert_eq!(gpu_setting.mode, IntakeMode::Gpu);
            assert_eq!(peer_a_calls.load(Ordering::SeqCst), 2);
            assert_eq!(fixture.gpu_landing_probe_calls(&library)?, 2);

            library.cuda_set_device(1)?;
            let gpu1_auto = choose_mode_in(&cache, "auto", &library, peer_a_route)?;
            assert_eq!(gpu1_auto.setting, "auto");
            assert_eq!(gpu1_auto.mode, IntakeMode::Gpu);
            assert_eq!(peer_a_calls.load(Ordering::SeqCst), 3);
            assert_eq!(fixture.gpu_landing_probe_calls(&library)?, 3);

            // Back on GPU 0 ("auto"): unscoped (peer = None) route failure must NOT poison
            // a subsequent unscoped call or a scoped peer call.
            library.cuda_set_device(0)?;
            let unscoped_fail = choose_mode_in(&cache, "auto", &library, unscoped_route)?;
            assert_eq!(unscoped_fail.mode, IntakeMode::Pinned);
            assert!(unscoped_fail.reason.contains("unscoped transient route failure"), "{}", unscoped_fail.reason);
            assert_eq!(unscoped_calls.load(Ordering::SeqCst), 1);
            assert_eq!(fixture.gpu_landing_probe_calls(&library)?, 3);

            let unscoped_retry = choose_mode_in(&cache, "auto", &library, unscoped_route)?;
            assert_eq!(unscoped_retry.mode, IntakeMode::Gpu);
            assert_eq!(unscoped_retry.probe.as_ref().unwrap().rdma_device, "mlx5_2");
            assert_eq!(unscoped_calls.load(Ordering::SeqCst), 2);
            assert_eq!(fixture.gpu_landing_probe_calls(&library)?, 4);

            let peer_c_choice = choose_mode_in(&cache, "auto", &library, peer_c_route)?;
            assert_eq!(peer_c_choice.mode, IntakeMode::Gpu);
            assert_eq!(peer_c_choice.probe.as_ref().unwrap().rdma_device, "mlx5_3");
            assert_eq!(peer_c_calls.load(Ordering::SeqCst), 1);
            assert_eq!(fixture.gpu_landing_probe_calls(&library)?, 5);

            // GPU 0 ("auto", peer_a) remains frozen at Pinned.
            let third = choose_mode_in(&cache, "auto", &library, peer_a_route)?;
            assert_eq!(third.mode, IntakeMode::Pinned);
            assert_eq!(third.reason, first.reason);
            assert_eq!(peer_a_calls.load(Ordering::SeqCst), 3);
            Ok(())
        })?;
        Ok(())
    }

    #[test]
    fn choose_mode_caches_cuda_get_device_and_forced_unavailable_failures() -> Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct Writer(Arc<Mutex<Vec<u8>>>);
        impl std::io::Write for Writer {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
        }
        fn copy_fixed<const N: usize>(value: &str) -> [std::ffi::c_char; N] {
            let mut out = [0 as std::ffi::c_char; N];
            for (dst, &src) in out.iter_mut().zip(value.as_bytes()).take(N - 1) {
                *dst = src as std::ffi::c_char;
            }
            out
        }
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.extent_only(&library)?;
        library.cuda_set_device(0)?;

        let usable = cuteafd_ffi::CuteafdRdmaGpuLandingProbe {
            cuda_device: 0,
            dma_buf_supported: 1,
            gpudirect_rdma_supported: 1,
            writes_ordering: 100,
            registered: 1,
            gpu_gbps: 19.6,
            host_gbps: 35.0,
            device_name: copy_fixed(""),
            status: copy_fixed("dma-buf landing verified"),
            can_flush_remote_writes: 0,
            flush_writes_options: 0,
            same_root_complex: 0,
            rdma_root_bus: copy_fixed("pci0000:00"),
            gpu_root_bus: copy_fixed("pci0000:10"),
        };
        fixture.configure_gpu_landing_probe(&library, 0, Some(&usable), cuteafd_ffi::CUTEAFD_STATUS_OK)?;

        // Part 1: cuda_get_device() fails on call 1 and would succeed on call 2.
        let device_cache = LandingChoiceCache::default();
        let device_calls = AtomicUsize::new(0);
        let route_calls = AtomicUsize::new(0);
        let peer: std::net::SocketAddr = "10.55.0.10:19000".parse()?;
        let route_resolve = || {
            route_calls.fetch_add(1, Ordering::SeqCst);
            Ok(cuteafd_transport::fabric::RdmaSelection {
                device: "mlx5_0".into(), port: 1, gid_index: 3,
            })
        };
        let route = LandingRoute::new(Some(peer), &route_resolve);

        let captured = Arc::new(Mutex::new(Vec::new()));
        let writer = captured.clone();
        let subscriber = tracing_subscriber::fmt().with_ansi(false).without_time()
            .with_max_level(tracing::Level::INFO)
            .with_writer(move || Writer(writer.clone())).finish();

        cuteafd_core::test_tracing::with_default(subscriber, || -> Result<()> {
            let first = choose_mode_with(
                &device_cache,
                "auto",
                false,
                || {
                    let n = device_calls.fetch_add(1, Ordering::SeqCst);
                    if n == 0 { anyhow::bail!("CUDA device query failed") } else { Ok(0) }
                },
                route,
                &library,
            )?;
            assert_eq!(first.mode, IntakeMode::Pinned);
            assert!(first.reason.contains("CUDA device query failed"), "{}", first.reason);
            assert_eq!(device_calls.load(Ordering::SeqCst), 1);
            assert_eq!(route_calls.load(Ordering::SeqCst), 0);

            let second = choose_mode_with(
                &device_cache,
                "auto",
                false,
                || {
                    device_calls.fetch_add(1, Ordering::SeqCst);
                    Ok(0)
                },
                route,
                &library,
            )?;
            assert_eq!(second.mode, IntakeMode::Pinned);
            assert_eq!(second.reason, first.reason);
            assert_eq!(device_calls.load(Ordering::SeqCst), 1, "cached device error must not re-query device");
            assert_eq!(route_calls.load(Ordering::SeqCst), 0, "cached device error must not invoke route");
            assert_eq!(fixture.gpu_landing_probe_calls(&library)?, 0);

            let log = String::from_utf8(captured.lock().unwrap().clone())?;
            assert_eq!(log.matches("Spark partial intake").count(), 1,
                "cached cuda_get_device failure must log only once: {log}");

            // Different setting ("gpu") remains isolated.
            let gpu_setting = choose_mode_with(
                &device_cache,
                "gpu",
                false,
                || {
                    device_calls.fetch_add(1, Ordering::SeqCst);
                    Ok(0)
                },
                route,
                &library,
            )?;
            assert_eq!(gpu_setting.mode, IntakeMode::Gpu);
            assert_eq!(device_calls.load(Ordering::SeqCst), 2);
            assert_eq!(route_calls.load(Ordering::SeqCst), 1);
            assert_eq!(fixture.gpu_landing_probe_calls(&library)?, 1);

            // Part 2: forced-unavailable branch is cached and logged once per setting.
            let forced_cache = LandingChoiceCache::default();
            let forced_dev_calls = AtomicUsize::new(0);
            let forced_route_calls = AtomicUsize::new(0);
            let forced_route_resolve = || {
                forced_route_calls.fetch_add(1, Ordering::SeqCst);
                Ok(cuteafd_transport::fabric::RdmaSelection {
                    device: "mlx5_0".into(), port: 1, gid_index: 3,
                })
            };
            let forced_route = LandingRoute::new(Some(peer), &forced_route_resolve);
            let before_logs = String::from_utf8(captured.lock().unwrap().clone())?
                .matches("Spark partial intake").count();
            let f1 = choose_mode_with(
                &forced_cache,
                "auto",
                true,
                || { forced_dev_calls.fetch_add(1, Ordering::SeqCst); Ok(0) },
                forced_route,
                &library,
            )?;
            let f2 = choose_mode_with(
                &forced_cache,
                "auto",
                true,
                || { forced_dev_calls.fetch_add(1, Ordering::SeqCst); Ok(0) },
                forced_route,
                &library,
            )?;
            assert_eq!(f1.mode, IntakeMode::Pinned);
            assert!(f1.reason.contains("forced unavailable"), "{}", f1.reason);
            assert_eq!(f2.mode, IntakeMode::Pinned);
            assert_eq!(f2.reason, f1.reason);
            assert_eq!(forced_dev_calls.load(Ordering::SeqCst), 0);
            assert_eq!(forced_route_calls.load(Ordering::SeqCst), 0);
            let after_logs = String::from_utf8(captured.lock().unwrap().clone())?
                .matches("Spark partial intake").count();
            assert_eq!(after_logs - before_logs, 1, "forced-unavailable branch must log only once");
            Ok(())
        })?;
        Ok(())
    }

    #[test]
    fn choose_mode_isolates_gpu_and_auto_settings_on_same_route() -> Result<()> {
        fn copy_fixed<const N: usize>(value: &str) -> [std::ffi::c_char; N] {
            let mut out = [0 as std::ffi::c_char; N];
            for (dst, &src) in out.iter_mut().zip(value.as_bytes()).take(N - 1) {
                *dst = src as std::ffi::c_char;
            }
            out
        }
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.extent_only(&library)?;

        let make_probe = |cuda_device: i32, gpu_gbps: f64, host_gbps: f64| {
            cuteafd_ffi::CuteafdRdmaGpuLandingProbe {
                cuda_device,
                dma_buf_supported: 1,
                gpudirect_rdma_supported: 1,
                writes_ordering: 100,
                registered: 1,
                gpu_gbps,
                host_gbps,
                device_name: copy_fixed(""),
                status: copy_fixed("dma-buf landing verified"),
                can_flush_remote_writes: 0,
                flush_writes_options: 0,
                same_root_complex: 0,
                rdma_root_bus: copy_fixed("pci0000:00"),
                gpu_root_bus: copy_fixed("pci0000:10"),
            }
        };
        // GPU 0: usable landing, but slow enough (1.0 vs 52.4 host) that `auto` chooses Pinned while `gpu` chooses Gpu.
        let slow_usable = make_probe(0, 1.0, 52.4);
        // GPU 1: fast landing (19.6 vs 35.0 host) where both `auto` and `gpu` choose Gpu, but differ in H2D/setting/reason.
        let fast_usable = make_probe(1, 19.6, 35.0);
        fixture.configure_gpu_landing_probe(&library, 0, Some(&slow_usable), cuteafd_ffi::CUTEAFD_STATUS_OK)?;
        fixture.configure_gpu_landing_probe(&library, 1, Some(&fast_usable), cuteafd_ffi::CUTEAFD_STATUS_OK)?;

        let cache = LandingChoiceCache::default();
        let peer: std::net::SocketAddr = "10.55.0.10:19000".parse()?;
        let route_resolve = || Ok(cuteafd_transport::fabric::RdmaSelection {
            device: "mlx5_0".into(), port: 1, gid_index: 3,
        });
        let route = LandingRoute::new(Some(peer), &route_resolve);

        // Direction 1: "gpu" -> "auto" on GPU 0 must NOT reuse "gpu"'s cached IntakeMode::Gpu.
        library.cuda_set_device(0)?;
        let gpu_first = choose_mode_in(&cache, "gpu", &library, route)?;
        assert_eq!(gpu_first.setting, "gpu");
        assert_eq!(gpu_first.mode, IntakeMode::Gpu);
        assert!(gpu_first.h2d_gbps.is_none(), "explicit gpu setting must skip H2D probe");
        assert!(gpu_first.reason.contains("into GPU vs"), "{}", gpu_first.reason);
        assert_eq!(preferred_choice(gpu_first.clone(), IntakePreference::Pinned).mode, IntakeMode::Gpu);
        assert_eq!(fixture.gpu_landing_probe_calls(&library)?, 1);

        let auto_after_gpu = choose_mode_in(&cache, "auto", &library, route)?;
        assert_eq!(auto_after_gpu.setting, "auto");
        assert_eq!(auto_after_gpu.mode, IntakeMode::Pinned,
            "switching gpu -> auto must run H2D comparison and downgrade slow landing to pinned");
        assert!(auto_after_gpu.h2d_gbps.is_some(), "auto setting must run H2D probe");
        assert!(auto_after_gpu.reason.contains("dma-buf landing verified but slow"), "{}", auto_after_gpu.reason);
        assert_eq!(fixture.gpu_landing_probe_calls(&library)?, 2);

        // Repeats of both settings hit their respective isolated cache slots.
        let auto_repeat = choose_mode_in(&cache, "auto", &library, route)?;
        assert_eq!(auto_repeat.setting, "auto");
        assert_eq!(auto_repeat.mode, IntakeMode::Pinned);
        let gpu_repeat = choose_mode_in(&cache, "gpu", &library, route)?;
        assert_eq!(gpu_repeat.setting, "gpu");
        assert_eq!(gpu_repeat.mode, IntakeMode::Gpu);
        assert!(gpu_repeat.h2d_gbps.is_none());
        assert_eq!(fixture.gpu_landing_probe_calls(&library)?, 2);

        // Direction 2: "auto" -> "gpu" on GPU 1 preserves distinct setting, reason, H2D, and preferred_choice behavior.
        library.cuda_set_device(1)?;
        let auto_fast = choose_mode_in(&cache, "auto", &library, route)?;
        assert_eq!(auto_fast.setting, "auto");
        assert_eq!(auto_fast.mode, IntakeMode::Gpu);
        assert!(auto_fast.h2d_gbps.is_some());
        assert!(auto_fast.reason.contains("of the pinned path's"), "{}", auto_fast.reason);
        assert_eq!(preferred_choice(auto_fast.clone(), IntakePreference::Pinned).mode, IntakeMode::Pinned);
        assert_eq!(fixture.gpu_landing_probe_calls(&library)?, 3);

        let gpu_after_auto = choose_mode_in(&cache, "gpu", &library, route)?;
        assert_eq!(gpu_after_auto.setting, "gpu");
        assert_eq!(gpu_after_auto.mode, IntakeMode::Gpu);
        assert!(gpu_after_auto.h2d_gbps.is_none());
        assert!(gpu_after_auto.reason.contains("into GPU vs"), "{}", gpu_after_auto.reason);
        assert_eq!(preferred_choice(gpu_after_auto.clone(), IntakePreference::Pinned).mode, IntakeMode::Gpu);
        assert_eq!(fixture.gpu_landing_probe_calls(&library)?, 4);

        // Repeats on GPU 1 also hit cache cleanly.
        assert_eq!(choose_mode_in(&cache, "auto", &library, route)?.setting, "auto");
        assert_eq!(choose_mode_in(&cache, "gpu", &library, route)?.setting, "gpu");
        assert_eq!(fixture.gpu_landing_probe_calls(&library)?, 4);
        Ok(())
    }

    #[test]
    fn choose_mode_caches_per_nic_and_gpu_route_independently() -> Result<()> {
        fn copy_fixed<const N: usize>(value: &str) -> [std::ffi::c_char; N] {
            let mut out = [0 as std::ffi::c_char; N];
            for (dst, &src) in out.iter_mut().zip(value.as_bytes()).take(N - 1) {
                *dst = src as std::ffi::c_char;
            }
            out
        }
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.extent_only(&library)?;

        // Use host_gbps=35.0 so even with an instant CPU extent_only H2D probe,
        // pinned_path_gbps <= 35.0 and 18.9..19.6 GB/s stays above GPU_SHARE_OF_PINNED (0.5).
        let make_probe = |cuda_device: i32, writes_ordering: i32, gpu_gbps: f64, gpu_bus: &str| {
            cuteafd_ffi::CuteafdRdmaGpuLandingProbe {
                cuda_device,
                dma_buf_supported: 1,
                gpudirect_rdma_supported: 1,
                writes_ordering,
                registered: 1,
                gpu_gbps,
                host_gbps: 35.0,
                device_name: copy_fixed(""),
                status: copy_fixed("dma-buf landing verified"),
                can_flush_remote_writes: 0,
                flush_writes_options: 0,
                same_root_complex: 0,
                rdma_root_bus: copy_fixed("pci0000:00"),
                gpu_root_bus: copy_fixed(gpu_bus),
            }
        };
        let p0 = make_probe(0, 100, 19.6, "pci0000:10");
        let p1 = make_probe(1, 100, 18.9, "pci0000:e0");
        let p2 = make_probe(2, 0, 18.0, "pci0000:c0");
        fixture.configure_gpu_landing_probe(&library, 0, Some(&p0), cuteafd_ffi::CUTEAFD_STATUS_OK)?;
        fixture.configure_gpu_landing_probe(&library, 1, Some(&p1), cuteafd_ffi::CUTEAFD_STATUS_OK)?;
        fixture.configure_gpu_landing_probe(&library, 2, Some(&p2), cuteafd_ffi::CUTEAFD_STATUS_OK)?;

        let cache = LandingChoiceCache::default();
        let peer_a: std::net::SocketAddr = "10.55.0.10:19000".parse()?;
        let route_a_resolve = || Ok(cuteafd_transport::fabric::RdmaSelection {
            device: "mlx5_0".into(), port: 1, gid_index: 3,
        });
        let route_a = LandingRoute::new(Some(peer_a), &route_a_resolve);

        // Explicit host/pinned must never probe or touch route.
        let never_resolve = || -> Result<cuteafd_transport::fabric::RdmaSelection> {
            anyhow::bail!("explicit setting must not resolve route")
        };
        let never_route = LandingRoute::new(Some(peer_a), &never_resolve);
        assert_eq!(choose_mode_in(&cache, "host", &library, never_route)?.mode, IntakeMode::Host);
        assert_eq!(choose_mode_in(&cache, "pinned", &library, never_route)?.mode, IntakeMode::Pinned);
        assert_eq!(fixture.gpu_landing_probe_calls(&library)?, 0);

        // GPU 0 probes once, then hits cache on repeat.
        library.cuda_set_device(0)?;
        let gpu0_first = choose_mode_in(&cache, "auto", &library, route_a)?;
        assert_eq!(gpu0_first.mode, IntakeMode::Gpu);
        assert_eq!(gpu0_first.probe.as_ref().unwrap().cuda_device, 0);
        assert_eq!(gpu0_first.probe.as_ref().unwrap().gpu_root_bus, "pci0000:10");
        assert_eq!(fixture.gpu_landing_probe_calls(&library)?, 1);

        let gpu0_repeat = choose_mode_in(&cache, "auto", &library, route_a)?;
        assert_eq!(gpu0_repeat.mode, IntakeMode::Gpu);
        assert_eq!(gpu0_repeat.probe.as_ref().unwrap().gpu_root_bus, "pci0000:10");
        assert_eq!(fixture.gpu_landing_probe_calls(&library)?, 1, "same (NIC, GPU) route must hit cache");

        // GPU 1 on the same NIC probes independently, then hits cache on repeat.
        library.cuda_set_device(1)?;
        let gpu1_first = choose_mode_in(&cache, "auto", &library, route_a)?;
        assert_eq!(gpu1_first.mode, IntakeMode::Gpu);
        assert_eq!(gpu1_first.probe.as_ref().unwrap().cuda_device, 1);
        assert_eq!(gpu1_first.probe.as_ref().unwrap().gpu_root_bus, "pci0000:e0");
        assert!((gpu1_first.probe.as_ref().unwrap().gpu_gbps - 18.9).abs() < 1e-6);
        assert_eq!(fixture.gpu_landing_probe_calls(&library)?, 2, "distinct GPU must attest independently");

        let gpu1_repeat = choose_mode_in(&cache, "auto", &library, route_a)?;
        assert_eq!(gpu1_repeat.probe.as_ref().unwrap().cuda_device, 1);
        assert_eq!(fixture.gpu_landing_probe_calls(&library)?, 2, "repeat GPU 1 route must hit cache");

        // GPU 2 with unordered writes (<100) falls back to pinned without affecting GPU 0/1.
        library.cuda_set_device(2)?;
        let gpu2 = choose_mode_in(&cache, "auto", &library, route_a)?;
        assert_eq!(gpu2.mode, IntakeMode::Pinned);
        assert!(gpu2.reason.contains("not ordered"), "{}", gpu2.reason);
        assert_eq!(fixture.gpu_landing_probe_calls(&library)?, 3);

        // Distinct RDMA device, port, or GID index on GPU 0 each attest independently.
        library.cuda_set_device(0)?;
        for (expected_calls, selection) in [
            (4usize, cuteafd_transport::fabric::RdmaSelection { device: "mlx5_1".into(), port: 1, gid_index: 3 }),
            (5usize, cuteafd_transport::fabric::RdmaSelection { device: "mlx5_0".into(), port: 2, gid_index: 3 }),
            (6usize, cuteafd_transport::fabric::RdmaSelection { device: "mlx5_0".into(), port: 1, gid_index: 7 }),
        ] {
            let resolve = || Ok(selection.clone());
            let route = LandingRoute::new(Some(peer_a), &resolve);
            let choice = choose_mode_in(&cache, "auto", &library, route)?;
            assert_eq!(choice.mode, IntakeMode::Gpu);
            assert_eq!(choice.probe.as_ref().unwrap().rdma_device, selection.device);
            assert_eq!(fixture.gpu_landing_probe_calls(&library)?, expected_calls);
            let cached = choose_mode_in(&cache, "auto", &library, route)?;
            assert_eq!(cached.probe.as_ref().unwrap().rdma_device, selection.device);
            assert_eq!(fixture.gpu_landing_probe_calls(&library)?, expected_calls);
        }
        Ok(())
    }

    #[test]
    fn gpu_landing_probe_log_emits_ordering_and_root_complex_telemetry() -> Result<()> {
        struct Writer(Arc<Mutex<Vec<u8>>>);
        impl std::io::Write for Writer {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
        }
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        library.cuda_set_device(0)?;
        let route_resolve = || Ok(cuteafd_transport::fabric::RdmaSelection {
            device: "mlx5_0".into(), port: 1, gid_index: 3,
        });
        let route = LandingRoute::new(None, &route_resolve);
        let captured = Arc::new(Mutex::new(Vec::new()));
        let writer = captured.clone();
        let subscriber = tracing_subscriber::fmt().with_ansi(false).without_time()
            .with_max_level(tracing::Level::INFO)
            .with_writer(move || Writer(writer.clone())).finish();
        let probe = cuteafd_core::test_tracing::with_default(subscriber, || probe_gpu_landing(&library, route))?;
        assert!(probe.usable());
        let output = String::from_utf8(captured.lock().unwrap().clone())?;
        for field in [
            "GPU landing probe",
            "cuda_device=0",
            "rdma_device=mlx5_0",
            "writes_ordering=100",
            "can_flush_remote_writes=false",
            "flush_writes_options=0",
            "same_root_complex=false",
            "rdma_root_bus=pci0000:00",
            "gpu_root_bus=pci0000:10",
            "usable=true",
        ] {
            assert!(output.contains(field), "missing {field} in log: {output}");
        }
        Ok(())
    }

    #[test]
    fn fabric_probe_reports_missing_library_for_each_bounded_repeat() {
        let reports = fabric_probe(Some(std::path::Path::new("/nonexistent-landing-probe-library.so")), 0, true, 3, None);
        assert_eq!(reports.len(), 3);
        for report in reports {
            assert!(report.probe.is_none());
            assert!(report.error.is_some());
            assert!(report.summary().contains("intake auto: pinned"));
        }
    }

    #[test]
    fn registered_egress_matches_widest_bootstrap_request_geometry() -> Result<()> {
        use cuteafd_transport::{ExpertProtocolV2Request, ExpertProtocolV2RowDescriptor,
            ExpertProtocolV2RouteEntry, ExpertV2SourceKind, ExpertV2Dtype};
        for rows in [64u32, 1024, 2048, 2752, 4096] {
            for dtype in [ExpertV2Dtype::Bf16, ExpertV2Dtype::Fp8E4m3Ue8m0K32] {
                let cfg = cuteafd_loader_glm5::families::glm5::GlmDsaConfig::from_hf(
                    &cuteafd_loader_placement::plan::testing::glm5_config())?;
                let geometry = cuteafd_core::ExpertGeometry { hidden: cfg.hidden as u32,
                    experts: cfg.experts as u32, topk: cfg.topk as u32,
                    intermediate: cfg.moe_intermediate as u32, layers: cfg.layers as u32,
                    activation: cuteafd_core::ExpertActivation::SiluUnclamped };
                let hidden_bytes = if dtype == ExpertV2Dtype::Bf16 { geometry.hidden * 2 }
                    else { geometry.hidden + geometry.hidden / 32 };
                let request = ExpertProtocolV2Request::new(1, 17, 0, geometry.hidden, dtype,
                    (0..rows).map(|row| ExpertProtocolV2RowDescriptor {
                        row_id: u64::from(row), source_kind: ExpertV2SourceKind::Prefill,
                        source_request_id: 1, token_position: u64::from(row),
                        route_offset: row * geometry.topk, route_count: geometry.topk,
                    }).collect(),
                    (0..rows).flat_map(|row| (0..geometry.topk).map(move |expert| ExpertProtocolV2RouteEntry {
                        row_index: row, expert_id: expert, gate_weight: 0.0,
                    })).collect(), vec![0; (rows * hidden_bytes) as usize])?;
                let expected = geometry.compact_wire_bytes(rows, dtype == ExpertV2Dtype::Bf16).unwrap().0;
                assert_eq!(registered_egress_bytes(&cuteafd_transport::SparkSessionShape::from_request(&request)?)?, expected);
                assert_eq!(request.encode()?.len(), expected);
                for ranks in [1, 4, 6, 8] {
                    let ingress = if dtype == ExpertV2Dtype::Bf16 { cuteafd_core::SparkIngress::Bf16 }
                        else { cuteafd_core::SparkIngress::Fp8K32 };
                    let (decode, prefill) = cuteafd_loader_glm5::placement::families::glm5::admission::production_links(
                        &cfg, ranks, cuteafd_loader_placement::placement::planner::PrefillShape { rows: rows as u64, waves: 3 },
                        ingress, cuteafd_core::SparkRings { max_frame_bytes: 128 << 20, depth: 8,
                            slot_bytes: 8 << 20, alignment: 4096 }, Default::default())?;
                    let mut links = vec![prefill.unwrap()];
                    if rows == 64 { links.push(decode.unwrap()); }
                    let staging = crate::shared::experts::staging::RouteStaging::new(rows as usize,
                        geometry.topk as usize, hidden_bytes as usize)?.bytes;
                    for link in links {
                        SparkLink::validate_admitted_bootstrap(&link, &cuteafd_transport::SparkSessionShape::from_request(&request)?, staging, true)?;
                        assert_eq!(link.geometry().intake.ranks, ranks);
                        let mut narrow = request.clone();
                        narrow.header.row_count -= 1;
                        assert!(SparkLink::validate_admitted_bootstrap(&link, &cuteafd_transport::SparkSessionShape::from_request(&narrow)?, staging, true).is_err());
                        let mut wrong_wire = request.clone();
                        wrong_wire.header.hidden_dtype = if dtype == ExpertV2Dtype::Bf16 {
                            ExpertV2Dtype::Fp8E4m3Ue8m0K32 } else { ExpertV2Dtype::Bf16 };
                        assert!(SparkLink::validate_admitted_bootstrap(&link, &cuteafd_transport::SparkSessionShape::from_request(&wrong_wire)?, staging, true).is_err());
                    }
                }
            }
        }
        Ok(())
    }

    /// A prefill wave stages its route ids, gate weights and input rows in a
    /// slot of the registered egress ring (spark_waves), so every family's
    /// widest wave must fit the slot its widest bootstrap request sized.
    #[test]
    fn registered_egress_slots_hold_a_whole_prefill_wave_staging() -> Result<()> {
        use cuteafd_core::ExpertGeometry as G;
        for geometry in [G::DEEPSEEK_V41, G::DEEPSEEK_V4_FLASH, G::DEEPSEEK_V4_PRO, G::GLM5, G::GLM5_FLASH,
            G::MIMO_V2_FLASH, G::MIMO_V26_PRO, G::QWEN4, G::KIMI_K3, G::STEP5] {
            for rows in [1u32, 64, 1024, 4096] {
                for bf16 in [false, true] {
                    let (hidden, topk) = (geometry.hidden as usize, geometry.topk as usize);
                    let wire = if bf16 { hidden * 2 } else { hidden + hidden / 32 };
                    let staging = crate::shared::experts::staging::RouteStaging::new(rows as usize, topk, wire)?.bytes;
                    let slot = geometry.compact_wire_bytes(rows, bf16).unwrap().0;
                    assert!(staging <= slot, "{geometry:?} {rows} rows bf16={bf16}: {staging} > {slot}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn masked_bootstrap_staging_matches_admission_and_rejects_unmasked_standalone() -> Result<()> {
        use cuteafd_core::{ExpertGeometry as G, SparkEndpoint, SparkIngress, SparkRings};
        use cuteafd_loader_placement::placement::{
            planner::Lifetime, PreparedSparkLink, SparkEndpointOwners, SparkIntakeCandidates,
            SparkWaveStaging,
        };
        use cuteafd_transport::{
            ExpertProtocolV2Request, ExpertProtocolV2RouteEntry, ExpertProtocolV2RowDescriptor,
            ExpertV2Dtype, ExpertV2SourceKind, SparkSessionShape,
        };

        let base_geometry = G::GLM5;
        let hidden = base_geometry.hidden as usize;
        let dtype = ExpertV2Dtype::Fp8E4m3Ue8m0K32;
        let row_bytes = dtype.row_bytes(hidden)?;
        let rings = SparkRings {
            max_frame_bytes: 128 << 20,
            depth: 8,
            slot_bytes: 8 << 20,
            alignment: 4096,
        };

        for topk in [7usize, 8] {
            let mut geometry = base_geometry;
            geometry.topk = topk as u32;
            for rows in [1u32, 2, 3, 4, 8, 63, 64] {
                let request = ExpertProtocolV2Request::new(
                    1,
                    1,
                    0,
                    geometry.hidden,
                    dtype,
                    (0..rows)
                        .map(|row| ExpertProtocolV2RowDescriptor {
                            row_id: u64::from(row),
                            source_kind: ExpertV2SourceKind::Decode,
                            source_request_id: 1,
                            token_position: u64::from(row),
                            route_offset: row * geometry.topk,
                            route_count: geometry.topk,
                        })
                        .collect(),
                    (0..rows)
                        .flat_map(|row| {
                            (0..geometry.topk).map(move |expert| ExpertProtocolV2RouteEntry {
                                row_index: row,
                                expert_id: expert,
                                gate_weight: 0.0,
                            })
                        })
                        .collect(),
                    vec![0; rows as usize * row_bytes],
                )?;
                let shape = SparkSessionShape::from_request(&request)?;
                let unmasked_staging = bootstrap_staging_bytes(&shape, false)?;
                let masked_staging = bootstrap_staging_bytes(&shape, true)?;
                let expected_masked =
                    crate::shared::experts::staging::RouteStaging::with_masks(rows as usize, topk, row_bytes)?;
                assert_eq!(
                    unmasked_staging,
                    crate::shared::experts::staging::RouteStaging::new(rows as usize, topk, row_bytes)?.bytes
                );
                assert_eq!(masked_staging, expected_masked.bytes);
                assert_eq!(expected_masked.route_meta_bytes() % 16, 0);
                assert!(masked_staging > unmasked_staging);

                let endpoint = SparkEndpoint {
                    ring_depth: None,
                    capacity: rows,
                    ingress: SparkIngress::Fp8K32,
                    partial_reply_bytes: None,
                };
                let owners = SparkEndpointOwners {
                    ranks: 4,
                    geometry,
                    endpoint,
                    rings,
                };
                // Standalone (unregistered) staging: unmasked admission stays bit-identical and
                // rejects masked bootstrap sizing, while `endpoint_with_masks` admits it exactly.
                let unmasked_link = PreparedSparkLink::endpoint(
                    "test.decode",
                    0,
                    owners.clone(),
                    1,
                    false,
                    false,
                    SparkIntakeCandidates::Probed,
                    Default::default(),
                    Lifetime::TARGET,
                )?;
                let masked_link = PreparedSparkLink::endpoint_with_masks(
                    "test.decode",
                    0,
                    owners.clone(),
                    1,
                    false,
                    false,
                    SparkIntakeCandidates::Probed,
                    Default::default(),
                    Lifetime::TARGET,
                )?;
                SparkLink::validate_admitted_bootstrap(&unmasked_link, &shape, unmasked_staging, false)?;
                assert!(
                    SparkLink::validate_admitted_bootstrap(&unmasked_link, &shape, masked_staging, false).is_err(),
                    "unmasked standalone slot_bytes must reject masked staging for rows={rows}, topk={topk}"
                );
                SparkLink::validate_admitted_bootstrap(&masked_link, &shape, masked_staging, false)?;
                assert_eq!(
                    unmasked_link.geometry().waves.staging,
                    SparkWaveStaging::Standalone { slot_bytes: unmasked_staging.max(256) as u64 }
                );
                assert_eq!(
                    masked_link.geometry().waves.staging,
                    SparkWaveStaging::Standalone { slot_bytes: masked_staging.max(256) as u64 }
                );

                // Registered egress: `endpoint_with_masks` selects `SparkWaveStaging::Registered`
                // with zero-copy slot bytes strictly exceeding masked staging (`compact_wire_bytes_for
                // >= align16(96 + 40*R + 12*R*K) + R*W > align16(4*R + 8*R*K) + R*W`), and
                // `validate_admitted_bootstrap` accepts it cleanly.
                let reg_masked_link = PreparedSparkLink::endpoint_with_masks(
                    "test.decode.reg",
                    0,
                    owners,
                    1,
                    false,
                    true,
                    SparkIntakeCandidates::Probed,
                    Default::default(),
                    Lifetime::TARGET,
                )?;
                let reg_bytes = registered_egress_bytes(&shape)?;
                assert!(
                    reg_bytes > masked_staging.max(256),
                    "registered egress ({reg_bytes}) must exceed masked staging ({masked_staging})"
                );
                assert_eq!(
                    reg_masked_link.geometry().waves.staging,
                    SparkWaveStaging::Registered { slot_bytes: reg_bytes as u64 }
                );
                assert_eq!(reg_masked_link.geometry().unused_egress_bytes, None);
                SparkLink::validate_admitted_bootstrap(&reg_masked_link, &shape, masked_staging, true)?;
            }
        }
        // Non-16B-aligned FP8-K32 wire rows (`hidden = 768` -> `792 % 16 == 8`) must be rejected
        // fail-closed by BOTH `endpoint_with_masks` AND `bootstrap_staging_bytes(..., true)`.
        let mut unaligned_geom = cuteafd_core::ExpertGeometry::GLM5_FLASH;
        unaligned_geom.hidden = 768;
        let unaligned_row_bytes = SparkIngress::Fp8K32.request_row_bytes(768);
        assert_eq!(unaligned_row_bytes % 16, 8);
        let unaligned_owners = SparkEndpointOwners {
            ranks: 2,
            geometry: unaligned_geom,
            endpoint: SparkEndpoint {
                ring_depth: None,
                capacity: 64,
                ingress: SparkIngress::Fp8K32,
                partial_reply_bytes: None,
            },
            rings,
        };
        assert!(PreparedSparkLink::endpoint_with_masks(
            "test.unaligned",
            0,
            unaligned_owners,
            1,
            false,
            true,
            SparkIntakeCandidates::Probed,
            Default::default(),
            Lifetime::TARGET,
        ).is_err());
        let unaligned_req = ExpertProtocolV2Request::new(
            1, 1, 0, 768, ExpertV2Dtype::Fp8E4m3Ue8m0K32,
            vec![ExpertProtocolV2RowDescriptor {
                row_id: 0,
                source_kind: ExpertV2SourceKind::Decode,
                source_request_id: 1,
                token_position: 0,
                route_offset: 0,
                route_count: unaligned_geom.topk,
            }],
            (0..unaligned_geom.topk).map(|e| ExpertProtocolV2RouteEntry {
                row_index: 0,
                expert_id: e,
                gate_weight: 0.0,
            }).collect(),
            vec![0; unaligned_row_bytes],
        )?;
        let unaligned_shape = SparkSessionShape::from_request(&unaligned_req)?;
        assert!(bootstrap_staging_bytes(&unaligned_shape, false).is_ok());
        assert!(bootstrap_staging_bytes(&unaligned_shape, true).is_err());
        Ok(())
    }

    #[test]
    fn upload_bounds_reject_missing_planes_and_overflow_before_pointer_arithmetic() {
        for rank in [0, 1, 2, 4, usize::MAX] {
            assert!(upload_offset(0, rank, 0, 10240, 10240, 10240).is_err());
        }
        assert!(upload_offset(2, 2, 0, 10240, 10240, 10240).is_err());
        assert!(upload_offset(2, 0, 1, 10240, 10240, 10240).is_err());
        assert!(upload_offset(2, 0, 1, usize::MAX, 1, usize::MAX).is_err());
        assert!(upload_offset(2, 0, 2, usize::MAX, 0, usize::MAX).is_err());
        assert_eq!(upload_offset(2, 1, 3, 10240, 20480, 51200).unwrap(), 30720);
    }

    #[test]
    fn pageable_uploads_match_rank_ordered_reduction_and_reuse_after_drain() -> Result<()> {
        let Some(path) = std::env::var_os("CUTEAFD_PLANE_UPLOAD_LIBRARY") else {
            eprintln!("skip GPU intake upload test: CUTEAFD_PLANE_UPLOAD_LIBRARY unset");
            return Ok(());
        };
        // SAFETY: the opt-in path names the built native library for this GPU.
        let library = unsafe {
            NativeLibrary::load_for_experts(path, cuteafd_core::ExpertGeometry::DEEPSEEK_V41)?
        };
        for ranks in [2, 3, 4, 6] {
            let intake = SparkIntake::new(&library, IntakeMode::Pinned, ranks, 4096, 10240)?;
            let stream = WarmStream::new(&library)?;
            let shared = DeviceAllocation::new(&library, 4096 * 10240, crate::shared::memory::TEST)?;
            let output = DeviceAllocation::new(&library, 4096 * 10240, crate::shared::memory::TEST)?;
            let reducer = library.v41_compact_reducer()?;
            for rows in [1, 6, 80, 81, 256, 1024, 4096, 6] {
                intake.before_dispatch()?;
                let bytes = rows * 10240;
                library.copy_h2d(shared.buffer, &0x3f00u16.to_ne_bytes().repeat(bytes / 2))?;
                let payloads: Vec<Vec<u8>> = (0..ranks).map(|rank| (0..bytes / 2).flat_map(|i| {
                    let value = rank as f32 + 1.0 + (i % 31) as f32 / 32.0;
                    ((value.to_bits() >> 16) as u16).to_ne_bytes()
                }).collect()).collect();
                for (plane, payload) in intake.planes.iter().zip(&payloads) {
                    library.copy_h2d(plane.buffer, payload)?;
                }
                // SAFETY: all initialized planes and output hold the live rows.
                unsafe {
                    match ranks {
                        2 => reducer.reduce_tp2(std::array::from_fn(|r| intake.planes[r].buffer.ptr.cast::<u16>().cast_const()),
                            shared.buffer.ptr.cast(), output.buffer.ptr.cast(), rows as u32, stream.raw())?,
                        4 => reducer.reduce(std::array::from_fn(|r| intake.planes[r].buffer.ptr.cast::<u16>().cast_const()),
                            shared.buffer.ptr.cast(), output.buffer.ptr.cast(), rows as u32, stream.raw())?,
                        _ => reducer.reduce_planes(intake.pointers(), ranks as u32,
                            shared.buffer.ptr.cast(), output.buffer.ptr.cast(), rows as u32, stream.raw())?,
                    }
                    library.cuda_stream_synchronize(stream.raw())?;
                }
                let mut expected = vec![0; bytes];
                library.copy_d2h_quiescent(&mut expected, CuteafdDeviceBuffer { bytes, ..output.buffer })?;
                for plane in &intake.planes { library.copy_h2d(plane.buffer, &vec![0; bytes])?; }
                let drain = ReceiveDrain(Some(|| {
                    crate::shared::decode_graph::fatal_drain(intake.terminal_drain_copies()
                        .and_then(|()| unsafe { library.cuda_stream_synchronize(stream.raw()) }),
                        "intake upload test drain");
                }));
                let target = intake.upload_stream(bytes, stream.raw());
                for first in (0..rows).step_by(3) {
                    let end = (first + 3).min(rows);
                    for rank in (0..ranks).rev() {
                        let payload = VerbsHostProtocolV2ResponsePayload::from_owned(
                            payloads[rank][first * 10240..end * 10240].to_vec());
                        retain_before_enqueue(&intake.held, (rank, first as u32, payload), |(rank, first, payload)| {
                            intake.queue_upload(*rank, *first, payload, bytes, target)
                        })?;
                    }
                }
                intake.join_uploads(target, stream.raw(), 0)?;
                // SAFETY: upload completion precedes the reduction on this stream.
                unsafe {
                    reducer.reduce_planes(intake.pointers(), ranks as u32, shared.buffer.ptr.cast(),
                        output.buffer.ptr.cast(), rows as u32, stream.raw())?;
                }
                intake.consumed(stream.raw())?;
                drop(drain);
                let mut actual = vec![0; bytes];
                library.copy_d2h_quiescent(&mut actual, CuteafdDeviceBuffer { bytes, ..output.buffer })?;
                assert_eq!(actual, expected, "ranks={ranks} rows={rows}");
                intake.before_dispatch()?;
                assert!(intake.held.lock().unwrap().is_empty());
            }
            stream.finish()?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires four idle live Spark workers and CUDA native library"]
    fn retained_roce_uploads_drain_before_recycling_live() -> Result<()> {
        use cuteafd_transport::{ExpertProtocolV2Request, ExpertProtocolV2RowDescriptor,
            ExpertProtocolV2RouteEntry, ExpertV2SourceKind, ExpertV2Dtype, TcpTransportConfig};
        // SAFETY: the opt-in path names the matching trusted native library.
        let library = unsafe {
            NativeLibrary::load_for_experts(
                std::env::var("CUTEAFD_PLANE_UPLOAD_LIBRARY")?,
                cuteafd_core::ExpertGeometry::DEEPSEEK_V41,
            )?
        };
        let peers = std::env::var("CUTEAFD_LIVE_ROCE_PEERS")?.split(',')
            .map(str::parse).collect::<std::result::Result<Vec<std::net::SocketAddr>, _>>()?;
        ensure!(peers.len() == 4, "four peers required");
        let mut transport = SparkExperts::new_world(cuteafd_transport::expert::SparkWorld::canonical(peers.len())?, &peers, 4096, TcpTransportConfig { timing: false, timeout: std::time::Duration::from_secs(30),
                max_frame_bytes: 64 << 20 }, 0)?;
        let intake = SparkIntake::new(&library, IntakeMode::Pinned, 4, 4096, 10240)?;
        // SAFETY: transport drops first and dispatch follows before_dispatch.
        unsafe { intake.attach(&mut transport)? };
        let stream = WarmStream::new(&library)?;
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
        runtime.block_on(async {
            let mut request_id = 900_000;
            for rows in [1u32, 6, 80, 81, 256, 1024, 4096, 6] {
                let mut hidden = Vec::with_capacity(rows as usize * 5280);
                for row in 0..rows {
                    hidden.extend((0..5120).map(|i| 0x30 + ((i + row) % 8) as u8));
                    hidden.extend([120; 160]);
                }
                let mut request = ExpertProtocolV2Request::new(request_id, 17, 39, 5120,
                    ExpertV2Dtype::Fp8E4m3Ue8m0K32,
                    (0..rows).map(|r| ExpertProtocolV2RowDescriptor {
                        row_id: r as u64, source_kind: ExpertV2SourceKind::Prefill,
                        source_request_id: request_id, token_position: r as u64,
                        route_offset: r * 6, route_count: 6,
                    }).collect(),
                    (0..rows).flat_map(|r| (0..6).map(move |j| ExpertProtocolV2RouteEntry {
                        row_index: r, expert_id: (r * 7 + j) % 384, gate_weight: 1.0 / 6.0,
                    })).collect(), hidden)?;
                request.header.flags = cuteafd_transport::expert::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
                for fail in [false, true, false] {
                    request_id += 1;
                    request.header.request_id = request_id;
                    intake.before_dispatch()?;
                    let plane_bytes = rows as usize * 10240;
                    let target = intake.upload_stream(plane_bytes, stream.raw());
                    let mut expected = Vec::new();
                    {
                        let _drain = ReceiveDrain(Some(|| {
                            crate::shared::decode_graph::fatal_drain(intake.terminal_drain_copies()
                                .and_then(|()| unsafe { library.cuda_stream_synchronize(stream.raw()) }),
                                "live retained intake test drain");
                        }));
                        let wave = transport.dispatch_wave(&request)?;
                        let result = transport.receive_wave_owned(wave, |rank, first, payload| {
                            ensure!(payload.pinned_host_buffer().is_some() && payload.retains_receive_slot(),
                                "live response is not a retained pinned receive slot");
                            expected.push((rank, first, payload.as_ref().to_vec()));
                            retain_before_enqueue(&intake.held, (rank, first, payload), |(rank, first, payload)| {
                                intake.queue_upload(*rank, *first, payload, plane_bytes, target)
                            })?;
                            if fail { anyhow::bail!("injected failure after pinned upload enqueue"); }
                            Ok(())
                        }).await;
                        assert_eq!(result.is_err(), fail);
                        if fail { transport.reset_connections(); }
                    }
                    assert!(!expected.is_empty());
                    if !fail { assert_eq!(expected.iter().map(|(_, _, b)| b.len()).sum::<usize>(),
                        plane_bytes * 4); }
                    for (rank, first, bytes) in expected {
                        let offset = upload_offset(4, rank, first, 10240, bytes.len(), plane_bytes)?;
                        let plane = intake.planes[rank].buffer;
                        // SAFETY: the checked range belongs to this live plane, whose upload drained.
                        let source = CuteafdDeviceBuffer { ptr: unsafe { plane.ptr.cast::<u8>().add(offset).cast() },
                            bytes: bytes.len(), ..plane };
                        let mut actual = vec![0; bytes.len()];
                        library.copy_d2h_quiescent(&mut actual, source)?;
                        assert_eq!(actual, bytes, "rows={rows} fail={fail} rank={rank}");
                    }
                    intake.before_dispatch()?;
                    assert!(intake.held.lock().unwrap().is_empty());
                }
            }
            Ok::<_, anyhow::Error>(())
        })?;
        stream.finish()
    }

    #[test]
    fn auto_lands_on_the_gpu_from_half_the_pinned_path_rate() {
        // raptor GPU0: 19.6 GB/s landing vs 52.4 into host and 57.6 H2D ->
        // 27.4 pinned path, share 0.71: measured faster at 134 and 352 MB waves.
        let pinned = pinned_path_gbps(52.4, 57.6);
        assert!((pinned - 27.4).abs() < 0.1);
        assert!(gpu_wins(&probe(19.6), Some(57.6)).0);
        // Loopback GPU1 per-wave share 0.53 also won end to end.
        assert!(gpu_wins(&probe(0.53 * pinned), Some(57.6)).0);
        // A landing path at a third of the pinned path's rate stays pinned.
        assert!(!gpu_wins(&probe(pinned / 3.0), Some(57.6)).0);
        // Without the H2D probe, a verified landing path is used.
        assert!(gpu_wins(&probe(19.6), None).0);
    }

    #[test]
    fn pinned_preference_does_not_change_probed_auto() {
        let mut measured = probe(19.2);
        measured.host_gbps = 55.0;
        let h2d = Some(55.0);
        assert_eq!(pinned_path_gbps(measured.host_gbps, h2d.unwrap()), 27.5);
        let (mode, reason) = resolve_landing_probe("auto", &Ok(measured.clone()), h2d);
        assert_eq!(mode, IntakeMode::Gpu);
        let generic = IntakeChoice { setting: "auto".into(), mode, reason,
            probe: Some(measured), h2d_gbps: h2d };
        assert!(device_choice_available(&generic));
        let pinned = preferred_choice(generic, IntakePreference::Pinned);
        assert_eq!(pinned.mode, IntakeMode::Pinned);
        assert!(!device_choice_available(&pinned));
        assert_eq!(pinned.mode_for(4096 * 10240).0, IntakeMode::Pinned);
    }

    #[test]
    fn pinned_preference_preserves_explicit_gpu_and_capability_fallback() {
        let measured = probe(19.2);
        for supported in [true, false] {
            let result = if supported { Ok(measured.clone()) }
                else { Err(anyhow::anyhow!("forced unavailable")) };
            let (mode, reason) = resolve_landing_probe("gpu", &result, None);
            let choice = preferred_choice(IntakeChoice { setting: "gpu".into(), mode, reason,
                probe: result.ok(), h2d_gbps: None }, IntakePreference::Pinned);
            assert_eq!(device_choice_available(&choice), supported);
            assert_eq!(choice.mode, if supported { IntakeMode::Gpu } else { IntakeMode::Pinned });
        }
    }

    #[test]
    fn resolved_pinned_intake_cannot_be_upgraded_by_a_usable_probe() {
        let measured = probe(1.0);
        let (mode, reason) = resolve_landing_probe("auto", &Ok(measured.clone()), Some(57.6));
        assert_eq!(mode, IntakeMode::Pinned);
        let choice = IntakeChoice { setting: "auto".into(), mode, reason,
            probe: Some(measured), h2d_gbps: Some(57.6) };
        assert!(choice.probe.as_ref().unwrap().usable());
        assert!(!device_choice_available(&choice));
    }

    #[test]
    fn unavailable_landing_keeps_pinned_intake_and_disables_device_exchange() {
        for setting in ["auto", "gpu"] {
            let (mode, reason) = resolve_landing_probe(setting, &Err(anyhow::anyhow!("forced unavailable")), None);
            assert!(reason.contains("forced unavailable"));
            let choice = IntakeChoice { setting: setting.into(), mode,
                reason, probe: None, h2d_gbps: None };
            assert!(!device_choice_available(&choice));
            assert_eq!(choice.mode_for(4096 * 10240).0, IntakeMode::Pinned);
        }
    }

    #[test]
    fn mode_for_keeps_the_resolved_mode_for_every_wave_size() {
        let choice = |mode| IntakeChoice { setting: "auto".into(), mode, reason: "probe".into(),
            probe: Some(probe(19.6)), h2d_gbps: Some(57.6) };
        // GLM 5.3 Flash TP4 (134 MB) and V4 Pro TP6 (352 MB) both land on the GPU.
        assert_eq!(choice(IntakeMode::Gpu).mode_for(4 * 4096 * 4096 * 2).0, IntakeMode::Gpu);
        assert_eq!(choice(IntakeMode::Gpu).mode_for(6 * 4096 * 7168 * 2).0, IntakeMode::Gpu);
        assert_eq!(choice(IntakeMode::Pinned).mode_for(1).0, IntakeMode::Pinned);
    }
}

#[cfg(test)]
mod session_capacity_tests {
    use super::*;
    use cuteafd_core::ExpertGeometry as G;
    use cuteafd_transport::{ExpertV2Dtype, ExpertV2SourceKind, SparkSessionShape};

    #[test]
    fn every_family_session_covers_decode_and_widest_prefill_requests() -> Result<()> {
        for geometry in [G::DEEPSEEK_V4_FLASH, G::DEEPSEEK_V4_PRO, G::DEEPSEEK_V41,
            G::GLM5, G::GLM5_FLASH, G::MIMO_V2_FLASH, G::QWEN4, G::KIMI_K3, G::STEP5] {
            for rows in [64, 640, 2048, 2752, 4096] {
                for dtype in [ExpertV2Dtype::Bf16, ExpertV2Dtype::Fp8E4m3Ue8m0K32] {
                    let mut session = SparkSessionShape::new(rows, geometry.hidden, geometry.topk, dtype)?;
                    session.flags |= cuteafd_transport::expert::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
                    for kind in [ExpertV2SourceKind::Decode, ExpertV2SourceKind::Prefill] {
                        let request = warm_request(&session, 24, geometry.experts as usize, kind)?;
                        let actual = SparkSessionShape::from_request(&request)?;
                        assert_eq!(actual.request_wire_bytes, session.request_wire_bytes);
                        assert!(actual.response_wire_bytes <= session.response_wire_bytes);
                        assert_eq!(request.header.layer_id, 24);
                        assert_eq!(request.routes.len(), rows as usize * geometry.topk as usize);
                    }
                }
            }
        }
        Ok(())
    }
}
