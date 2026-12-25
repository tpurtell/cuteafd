//! Fail-closed startup capability & compatibility guards for `ELASTIC_VMM=on`
//! (`#1290` Track 5, RFC §4, `claude #4676 I10`, `#4679 I4`).

use super::config::{ElasticVmmConfig, ElasticVmmConfigError};
use crate::shared::prefix::budget::{
    total_sidecar_host_mirror_bytes, HostMemory, SidecarHostMirror,
};
use cuteafd_core::remote_arena::HostCachePlacementMode;
use cuteafd_engine::elastic::SlabMap;
use cuteafd_engine::prefix::PageOwners;
use cuteafd_ffi::elastic_vmm::ElasticVmmProbe;
use cuteafd_ffi::{c_char_array_to_string, CuteafdCudaDeviceInfo};
use thiserror::Error;

/// Explicit startup family allowlist (PR 5a/5b: `Qwen4` ONLY — both `qwen4` FlashNext and
/// `qwen4_moe` Qwen4-35B-A3B served through `serve-qwen4`; other uniform-page-size families
/// such as MiMo or GLM Flash are refused at startup until explicitly qualified in PR 5c).
pub const ELASTIC_VMM_ALLOWED_FAMILIES: &[&str] = &["qwen4", "qwen4_moe"];

#[derive(Debug, Error, Clone, PartialEq)]
pub enum StartupGuardError {
    #[error(transparent)]
    Config(#[from] ElasticVmmConfigError),
    #[error("ELASTIC_VMM=on refused: /proc/version is empty or unreadable (cannot verify native non-WSL Linux host)")]
    UnverifiableHostKernel,
    #[error("ELASTIC_VMM=on refused on WSL ({proc_version}): only native Linux SM120 hosts are qualified")]
    WslUnsupported { proc_version: String },
    #[error("ELASTIC_VMM=on refused on integrated/UMA GPU ({name}): GB10 Spark uses static spark-attic carveout")]
    IntegratedGpuUnsupported { name: String },
    #[error("ELASTIC_VMM=on refused on RTX 5090 ({name}): only qualified SM120 RTX PRO 6000 is admitted until Track 2 passes on RTX 5090")]
    Rtx5090Refused { name: String },
    #[error("ELASTIC_VMM=on refused on unqualified GPU ({name}, sm_{major}{minor}): only qualified discrete SM120 RTX PRO 6000 is admitted initially")]
    UnqualifiedGpu {
        name: String,
        major: i32,
        minor: i32,
    },
    #[error("ELASTIC_VMM=on refused for family '{family}': explicit startup allowlist is {allowed:?}")]
    FamilyNotAllowlisted {
        family: String,
        allowed: &'static [&'static str],
    },
    #[error("ELASTIC_VMM=on refused on TP2 PageOwners::Parity: peer copies reject VMM_ELASTIC buffers")]
    Tp2ParityUnsupported,
    #[error("ELASTIC_VMM=on refused with HOST_CACHE_PLACEMENT=spark / Spark RemoteArena RDMA: cuMemUnmap invalidates exported dmabuf ibv_mr")]
    SparkRdmaUnsupported,
    #[error("ELASTIC_VMM=on refused on mixed per-layer page_bytes or invalid elastic plane geometry: {detail}")]
    InvalidPlaneGeometry { detail: String },
    #[error("ELASTIC_VMM=on refused by CUDA Driver VMM probe on device {device}: {reason}")]
    DriverProbeFailed { device: i32, reason: String },
    #[error("ELASTIC_VMM=on refused: lendable KV bytes ({lendable_bytes} B after slab 0 pin and {:.0}% prefix floor) < largest enabled sidecar slot ({largest_sidecar_bytes} B)", prefix_floor * 100.0)]
    InsufficientLendableKv {
        lendable_bytes: u64,
        largest_sidecar_bytes: u64,
        prefix_floor: f64,
    },
    #[error("ELASTIC_VMM=on refused: insufficient host RAM for pinned sidecar weight mirrors ({mirror_bytes} B) + host reserve ({reserve_bytes} B); available={available_bytes} B, total={total_bytes} B")]
    InsufficientHostRamForMirrors {
        mirror_bytes: u64,
        reserve_bytes: u64,
        available_bytes: u64,
        total_bytes: u64,
    },
}

/// Complete startup environment & geometry snapshot checked fail-closed when `ELASTIC_VMM=on`.
#[derive(Debug, Clone)]
pub struct StartupGuardInputs {
    pub config: ElasticVmmConfig,
    /// Contents of `/proc/version` (production reads `/proc/version`; tests inject synthetic strings).
    pub proc_version: String,
    pub device_info: CuteafdCudaDeviceInfo,
    pub family: String,
    pub page_owners: PageOwners,
    pub host_cache_placement: HostCachePlacementMode,
    pub spark_rdma_active: bool,
    pub plane_page_bytes: Vec<usize>,
    pub plane_bytes: Vec<usize>,
    pub total_pages: usize,
    pub reserved_pages: usize,
    pub probe: ElasticVmmProbe,
    pub largest_sidecar_slot_bytes: u64,
    pub host_memory: HostMemory,
    pub host_headroom_bytes: u64,
    pub sidecar_host_mirrors: Vec<SidecarHostMirror>,
}

/// Read `/proc/version` on Linux; fails closed if unreadable or empty so WSL detection can
/// never silently admit an unrecognized host.
pub fn read_proc_version() -> std::io::Result<String> {
    let text = std::fs::read_to_string("/proc/version")?;
    if text.trim().is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "/proc/version is empty",
        ));
    }
    Ok(text)
}

/// True when `/proc/version` indicates Windows Subsystem for Linux (WSL / WSL2).
pub fn is_wsl_proc_version(proc_version: &str) -> bool {
    let lower = proc_version.to_ascii_lowercase();
    lower.contains("microsoft") || lower.contains("wsl")
}

/// True when the CUDA device name identifies an RTX 5090 (explicitly refused initially).
pub fn is_rtx_5090_name(name: &str) -> bool {
    name.to_ascii_lowercase().contains("5090")
}

/// True ONLY for a discrete SM120 (`compute_capability == 12.0`) NVIDIA RTX PRO 6000.
pub fn is_qualified_rtx_pro_6000(info: &CuteafdCudaDeviceInfo) -> bool {
    let name = c_char_array_to_string(&info.name);
    let lower = name.to_ascii_lowercase();
    info.cuda_available != 0
        && info.integrated == 0
        && info.compute_capability_major == 12
        && info.compute_capability_minor == 0
        && lower.contains("rtx pro 6000")
        && !is_rtx_5090_name(&name)
}

/// Pure-CPU startup guard enforced immediately after CLI parsing (before any GPU or worker init):
/// validates config ranges, refuses WSL, enforces the explicit family allowlist (`qwen4`/`qwen4_moe`),
/// and refuses `HOST_CACHE_PLACEMENT=spark`.
pub fn validate_elastic_vmm_cli_cpu(
    config: &ElasticVmmConfig,
    family: &str,
    host_cache_placement: HostCachePlacementMode,
    proc_version: &str,
) -> Result<(), StartupGuardError> {
    if !config.enabled {
        return Ok(());
    }
    config.validate()?;
    if proc_version.trim().is_empty() {
        return Err(StartupGuardError::UnverifiableHostKernel);
    }
    if is_wsl_proc_version(proc_version) {
        return Err(StartupGuardError::WslUnsupported {
            proc_version: proc_version.trim().to_string(),
        });
    }
    if !ELASTIC_VMM_ALLOWED_FAMILIES
        .iter()
        .any(|&allowed| allowed == family)
    {
        return Err(StartupGuardError::FamilyNotAllowlisted {
            family: family.to_string(),
            allowed: ELASTIC_VMM_ALLOWED_FAMILIES,
        });
    }
    if host_cache_placement == HostCachePlacementMode::Spark {
        return Err(StartupGuardError::SparkRdmaUnsupported);
    }
    Ok(())
}

/// Fail-closed startup guard enforcing every RFC §4 platform, GPU, family allowlist, topology,
/// plane uniformity, driver capability, lendable KV capacity, and host RAM mirror requirement.
pub fn validate_elastic_vmm_startup(inputs: &StartupGuardInputs) -> Result<(), StartupGuardError> {
    if !inputs.config.enabled {
        return Ok(());
    }
    inputs.config.validate()?;

    // 1. Refuse unreadable/empty /proc/version (fail closed) and WSL kernels.
    if inputs.proc_version.trim().is_empty() {
        return Err(StartupGuardError::UnverifiableHostKernel);
    }
    if is_wsl_proc_version(&inputs.proc_version) {
        return Err(StartupGuardError::WslUnsupported {
            proc_version: inputs.proc_version.trim().to_string(),
        });
    }

    // 2. GPU hardware qualification: refuse GB10/integrated, explicitly refuse RTX 5090,
    // admit ONLY qualified discrete SM120 RTX PRO 6000 initially.
    let gpu_name = c_char_array_to_string(&inputs.device_info.name);
    if inputs.device_info.integrated != 0 {
        return Err(StartupGuardError::IntegratedGpuUnsupported { name: gpu_name });
    }
    if is_rtx_5090_name(&gpu_name) {
        return Err(StartupGuardError::Rtx5090Refused { name: gpu_name });
    }
    if !is_qualified_rtx_pro_6000(&inputs.device_info) {
        return Err(StartupGuardError::UnqualifiedGpu {
            name: gpu_name,
            major: inputs.device_info.compute_capability_major,
            minor: inputs.device_info.compute_capability_minor,
        });
    }

    // 3. Explicit startup family allowlist (`["qwen4"]` ONLY in PR 5a/5b).
    if !ELASTIC_VMM_ALLOWED_FAMILIES
        .iter()
        .any(|&allowed| allowed == inputs.family)
    {
        return Err(StartupGuardError::FamilyNotAllowlisted {
            family: inputs.family.clone(),
            allowed: ELASTIC_VMM_ALLOWED_FAMILIES,
        });
    }

    // 4. Topology & transport guards: refuse TP2 Parity and Spark RemoteArena RDMA.
    if inputs.page_owners == PageOwners::Parity {
        return Err(StartupGuardError::Tp2ParityUnsupported);
    }
    if inputs.host_cache_placement == HostCachePlacementMode::Spark || inputs.spark_rdma_active {
        return Err(StartupGuardError::SparkRdmaUnsupported);
    }

    // 5. Uniform page_bytes & valid >=16 MiB slab plane geometry (refuses GLM5 656 vs 528 B etc.).
    let slab_bytes = inputs.config.slab_bytes();
    let slab_map = SlabMap::new(
        &inputs.plane_page_bytes,
        &inputs.plane_bytes,
        slab_bytes,
        inputs.total_pages,
        inputs.reserved_pages,
    )
    .map_err(|e| StartupGuardError::InvalidPlaneGeometry {
        detail: e.to_string(),
    })?;

    // 6. Driver capability probe checks.
    if !inputs.probe.vmm_supported {
        return Err(StartupGuardError::DriverProbeFailed {
            device: inputs.probe.device_id,
            reason: "CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED != 1".into(),
        });
    }
    if inputs.probe.granularity_min == 0
        || slab_bytes % inputs.probe.granularity_min != 0
        || !inputs.probe.slab_aligned
    {
        return Err(StartupGuardError::DriverProbeFailed {
            device: inputs.probe.device_id,
            reason: format!(
                "slab_bytes ({slab_bytes}) is not aligned to minimum VMM granularity ({})",
                inputs.probe.granularity_min
            ),
        });
    }
    if !inputs.probe.prot_read_supported {
        return Err(StartupGuardError::DriverProbeFailed {
            device: inputs.probe.device_id,
            reason: format!(
                "CU_MEM_ACCESS_FLAGS_PROT_READ failed ({}, code={})",
                inputs.probe.prot_read_cu_name, inputs.probe.prot_read_cu_result
            ),
        });
    }
    if !inputs.probe.single_range_unmap_supported {
        return Err(StartupGuardError::DriverProbeFailed {
            device: inputs.probe.device_id,
            reason: "single-range cuMemUnmap(sidecar_va) probe failed".into(),
        });
    }

    // 7. Lendable KV capacity check (above permanently pinned slab 0 AND SIDECAR_PREFIX_FLOOR).
    let total_kv = slab_map.total_physical_kv_bytes();
    let max_above_slab0 = slab_map.max_lendable_bytes();
    let floor_bytes = ((total_kv as f64) * inputs.config.prefix_floor).ceil() as u64;
    let lendable_bytes = total_kv.saturating_sub(floor_bytes).min(max_above_slab0);
    if lendable_bytes < inputs.largest_sidecar_slot_bytes {
        return Err(StartupGuardError::InsufficientLendableKv {
            lendable_bytes,
            largest_sidecar_bytes: inputs.largest_sidecar_slot_bytes,
            prefix_floor: inputs.config.prefix_floor,
        });
    }

    // 8. Host RAM check for pinned sidecar weight mirrors (`sidecar/<id>/host-weights`).
    let mirror_bytes = total_sidecar_host_mirror_bytes(&inputs.sidecar_host_mirrors).map_err(|_| {
        StartupGuardError::InsufficientHostRamForMirrors {
            mirror_bytes: u64::MAX,
            reserve_bytes: 0,
            available_bytes: inputs.host_memory.available,
            total_bytes: inputs.host_memory.total,
        }
    })?;
    let reserve_bytes = cuteafd_loader_placement::placement::reserve::host(
        inputs.host_memory.total,
        inputs.host_headroom_bytes,
    );
    let required = mirror_bytes.saturating_add(reserve_bytes);
    if inputs.host_memory.available < required || inputs.host_memory.total < required {
        return Err(StartupGuardError::InsufficientHostRamForMirrors {
            mirror_bytes,
            reserve_bytes,
            available_bytes: inputs.host_memory.available,
            total_bytes: inputs.host_memory.total,
        });
    }

    Ok(())
}
