//! One-sided RC RDMA RemoteArena core primitive (RFC #425 R2 M2a).
//!
//! Modules:
//! - [`error`]: typed `thiserror` error contracts for verbs, drain, and THP admission.
//! - [`window`]: multi-transfer credit table per QP set (`wr_id = (seq40 << 24) | op24`)
//!   and per-QP posted-sequence FIFO with RC in-order completion and `ib_drain_sq` flush.
//! - [`engine`]: `RemoteArenaBackend`, `NativeRemoteArenaBackend`, and `RemoteArenaEngine`
//!   with direct-CQ `completed`/`wait`/`release_barrier` and 5-step `#408` terminal drain.
//! - [`lifecycle`]: strict 2 MiB THP two-phase `allocate` -> `commit`/`abort` lifecycle,
//!   MR registration, Engram read-only serving re-registration, and named ledger accounting.
//! - [`control`]: the `b"RACT"` startup handshake for `kv`, `engram`, and the single-use
//!   `reply-ref` table read (#573).
//! - `mock` (`#[cfg(test)]`): deterministic in-memory mock backend & registrar for CPU fault-injection tests.

pub mod control;
pub mod counters;
pub mod engine;
pub mod engram;
pub mod error;
pub mod g0;
pub mod lifecycle;
#[cfg(any(test, feature = "test-support"))]
pub mod mock;
pub mod pacer;
pub mod port_budget;
pub mod window;

pub use cuteafd_core::remote_arena::{
    decide_two_phase, dmabuf_aligned_export_bytes, dmabuf_interior_range, dmabuf_overalloc_bytes,
    engram_row_cache_owner_tag, engram_uncached_scratch_owner_tag, registration_overhead_bytes,
    registration_overhead_bytes_for_backing, registration_owner_tag, split_striped_extent,
    stripe_location, DmabufAlignmentError,
    DmabufInterior, EngramColumnAssignment, EngramColumnMap, EngramPlacementDecision,
    EngramPlacementMode, HostCachePlacementDecision, HostCachePlacementMode,
    RemoteArenaAccounting, RemoteArenaContractError, RemoteArenaDecision, RemoteArenaGrant,
    RemoteArenaOwner, RemoteArenaPhase1Outcome, RemoteArenaPhase1Report, RemoteArenaRefusal,
    RemoteRowLocation, ResolvedEngramPlacement, ResolvedHostCachePlacement, StripeSlice,
    ENGRAM_FP8_ROW_BYTES, ENGRAM_FQ6_ROW_BYTES, ENGRAM_INT8ROW_ROW_BYTES, ENGRAM_NVFP4_ROW_BYTES,
    ENGRAM_SPOT_CHECK_ROWS_PER_COLUMN,
    OWNER_REMOTE_ARENA_ENGRAM, OWNER_REMOTE_ARENA_KV, OWNER_REMOTE_ARENA_REGISTRATION,
    OWNER_REMOTE_ARENA_REPLY_REF,
    OWNER_V41_ENGRAM_ROW_CACHE, OWNER_V41_ENGRAM_UNCACHED_SCRATCH, REMOTE_ARENA_DEFAULT_QPS,
    REMOTE_ARENA_DEFAULT_WINDOW, REMOTE_ARENA_DMABUF_ALIGN, REMOTE_ARENA_DRAIN_BOUND_MS,
    REMOTE_ARENA_MAX_CHAIN, REMOTE_ARENA_MAX_POLL, REMOTE_ARENA_STRIPE_BYTES,
    REMOTE_ARENA_THP_BYTES, REMOTE_ARENA_USE_RO1_WRITE_SOURCE,
};
pub use cuteafd_ffi::thp_arena::{
    check_thp_admission, parse_proc_status_pinned_bytes, parse_zoneinfo_watermark_pages,
    unregistered_thp_bytes, verify_smaps_spark_resident, verify_smaps_thp,
    verify_thp_enabled_mode, CollapseOutcome, LinuxThpSystem, SmapsVmaCheck, ThpAdmissionReport,
    ThpAllocationPolicy, ThpArenaError, ThpHostArena, ThpSystem, SPARK_COLLAPSE_CHUNK_BYTES,
};
pub use control::{
    configure_control_stream, peek_control_stream_kind_with_timeout, peek_is_remote_arena_control,
    peek_is_remote_arena_control_with_timeout, read_len_frame,
    release_remote_arena_peers_with_deadline, write_len_frame, AttachedEngramServingRank,
    AttachedKvRank, AttachedReplyRefRank, ControlStreamKind, NativeRemoteArenaInitiatorDriver,
    NativeRemoteArenaResponderDriver, NativeResponderQpSet, ReadyQpSets, RemoteArenaClusterClient,
    RemoteArenaControlError, RemoteArenaControlRequest, RemoteArenaControlResponse,
    RemoteArenaInitiatorDriver, RemoteArenaResponderDriver, ReplyRefLanding, RequestedQpSets,
    ResponderEndpoint, SparkControlPeer, SparkRemoteArenaHost,
    DEFAULT_REMOTE_ARENA_CONTROL_TIMEOUT, DEFAULT_REMOTE_ARENA_PEEK_TIMEOUT,
    MAX_REMOTE_ARENA_CONTROL_FRAME_BYTES, POST_COMMIT_RELEASE_DEADLINE,
    RELEASE_IN_PROGRESS_DEADLINE, REMOTE_ARENA_CONTROL_MAGIC, REMOTE_ARENA_CONTROL_VERSION,
    REPLY_REF_READ_TIMEOUT,
};
pub use engine::{
    production_failure_sink, EngineConfig, EngineState, FailureSink, NativeRemoteArenaBackend,
    RemoteArenaBackend, RemoteArenaEngine, TerminalState, TransferHold, TransferOp,
};
pub use engram::{
    spot_check_spark_engram, EngramRemoteError, EngramSpotCheckReport, RegisteredHostBuffer,
    RegisteredRowCacheMr, RegisteredScratchPool, RemoteEngramLayerReader, ScratchLease,
    SparkRankServingTarget,
};
pub use error::{BackendPostError, RemoteArenaError};
pub use lifecycle::{
    phase1_responder_access, resolve_cluster_two_phase, ArenaRegistrar, CommittedRemoteArena,
    NativeArenaContext, NativeArenaRegistrar, RegisteredMr, StagedRemoteArena,
};
#[cfg(any(test, feature = "test-support"))]
pub use mock::{MockArenaRegistrar, MockFault, MockLocalMemory, MockRemoteArenaBackend};
pub use pacer::{
    read_sysfs_port_counters, PortPressureSample, SharedPortMonitor, SharedPortObservation,
    SharedPortPacerConfig, SharedPortPressure, SharedPortPressureTracker, SharedPortState,
    SysfsPortCounters,
};
pub use window::{
    drain_marker_wr_id, pack_wr_id, parse_drain_marker_wr_id, unpack_wr_id, CreditWindow,
    ErrorCqeOutcome, PostedWr, RetiredWr, TransferId, OP24_MAX, SEQ40_MAX,
};
