//! Core elastic VMM coordinator, startup fail-closed guards, wake channel, and deterministic
//! bounded shutdown (`#1290` Track 5 PR 5a).

pub mod config;
pub mod coordinator;
pub mod guards;
pub mod runtime;
pub mod shutdown;
pub mod staging;
pub mod wake_channel;

#[cfg(test)]
mod tests;

/// Canonical elastic VMM sidecar slot IDs on a single-GPU coordinator (`#1290` Track 5).
pub const ELASTIC_SLOT_LFM3: u32 = 0;
pub const ELASTIC_SLOT_ASR: u32 = 1;
pub const ELASTIC_SLOT_TTS: u32 = 2;

pub use config::{ElasticVmmConfig, ElasticVmmConfigError};
pub use coordinator::{
    BoundedFenceResult, CoordinatorError, ElasticVmmCoordinator, EvictOutcome, ImmediateFence,
    SidecarPriority, SidecarSlotSpec, SidecarSlotState, SidecarStreamFence,
    WakeCompletionDisposition,
};
pub use cuteafd_engine::elastic::{
    GatePhase, LaunchGate, LaunchGateError, LaunchGateRejected, LaunchGuard, LaunchKind,
};
pub use crate::shared::prefix::budget::SidecarHostMirror;
pub use guards::{
    is_qualified_rtx_pro_6000, is_rtx_5090_name, is_wsl_proc_version, read_proc_version,
    validate_elastic_vmm_cli_cpu, validate_elastic_vmm_startup, StartupGuardError,
    StartupGuardInputs, ELASTIC_VMM_ALLOWED_FAMILIES,
};
pub use runtime::{
    device_has_pre_primary_cublas, elastic_vmm_stats_snapshot, install_elastic_sidecar_plans,
    publish_elastic_vmm_stats, registered_largest_sidecar_slot_bytes,
    registered_sidecar_host_mirrors, registered_static_sidecar_reserve_bytes,
    take_elastic_sidecar_plans, ElasticSidecarBinding, ElasticSidecarHandle, ElasticSidecarPlan,
    ElasticSidecarPlanGuard, RealSidecarStreamFence, SidecarStreamRegistry,
};
pub use shutdown::{deterministic_bounded_shutdown, BoundedSidecarThread, ShutdownReport};
pub use staging::{
    await_wake_grant_bounded, drain_streams_bounded, drain_streams_bounded_with,
    publish_stage_outcome, wait_stream_bounded, wait_stream_bounded_with, ActiveRequestGuard,
    ElasticStageError, ElasticVoiceWakeController, PinnedHostWeightMirror, StreamWaitOps,
    ELASTIC_H2D_CHUNK_BYTES, ELASTIC_RETIRE_DRAIN_TIMEOUT,
};
pub use wake_channel::{
    sidecar_wake_channel, SidecarWakeError, SidecarWakeEvent, SidecarWakeReceiver,
    SidecarWakeSender,
};
