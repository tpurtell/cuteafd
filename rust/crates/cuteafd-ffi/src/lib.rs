#[cfg(feature = "dev-gather1519")]
pub mod gather1519;
mod families;
pub use families::muse_glimmer;
pub use families::{ergo, ernie55_flash, inkling2, inkling2_mini, lfm3, ling3, ling33, minimax_m3, qwen4, qwen4_moe, qwen_dense};
pub use families::glm5::glm_mla::MlaPrefillKernel;
mod shared;
pub use shared::expert_slots;
pub use shared::{elastic_vmm, fir_strided, fir_replay, fir_history, recurrent_draft, audio, pcm_audio, qwen3_asr, tts, dense_trellis, mul1_dense, v41_core, draft_projection, nvfp4_w4a16_linear, fp8_moe, glm_stage, mla_draft, ling33_draft, native_attention, native_dense, native_dense_glue, peer_exchange, programs, program_index, projected_index, projected_kda, index_cache, remote_arena, vision, fitq2_fq6_rot64, fitq2_plain8, fitq2_vision};
pub use families::kimi_k3::{KimiMla, KimiMlaProjection, KimiMlaBatch, KimiMlaError, KimiMlaMode, KimiMlaWeights, KimiBmsDenseContract,
    KimiMlaPartial, KimiMlaPartialBatch, KimiIndexProducer, KimiIndexWeights, KimiIndexBatch,
    KimiSparseMla, KimiSparseBatch, KimiIndexTopK, KimiIndexSelection, KimiIndexMode,
    KimiCandidateMerge, KimiCandidateBatch,
    KimiFfn, KimiFfnBatch, KimiFfnMode, KimiLatent, KimiPrefixMode, KimiResidual, KimiResidualBatch, KimiResidualSite,
    KimiRmsNorm, KimiSitu, KimiW8Error, KimiKda, KimiKdaBatch, KimiKdaWeights, KimiKdaCommit, KimiKdaGeometry,
    KimiRouter, KimiRoutes, KimiExpertInput, MLA_PAGE_ROWS, MLA_RECORD_BYTES};
pub use families::kimi_k3_split::{KimiSplitError, KimiMlaSplit, KimiMlaRankBatch,
    KimiKdaCore, KimiKdaCoreWeights, KimiKdaCoreBatch};
pub use shared::expert_reduction::ExpertReductionPlan;
pub use shared::decode_step::{
    live_program_name, validate_live_twin, validate_live_twin_with_scratch, DecodeStepHeader,
    DecodeStepHeaderDeviceRef, DecodeStepStripeHeader, LiveDecodeAbiRequirements,
    LiveDecodeAbiSymbol, LiveTwinScratch, DECODE_STEP_EXTENDED_HEADER_BYTES,
    DECODE_STEP_FLAG_SPEC, DECODE_STEP_HEADER_STRIPE2_OFFSET, DECODE_STEP_HEADER_STRIPE3_OFFSET,
    DECODE_STEP_MAX_STRIPES, LIVE_ROWS_POINTER,
};
pub use shared::vocab_head::{VOCAB_HEAD_ROWS_MAX, VOCAB_HEAD_ROWS_PASS};
pub use shared::packed_head::PackedHeadPlanes;
pub use shared::device_ops::{Bf16Add, Bf16F32Add, DeviceRowCopy, F32Bf16Narrow, F32Add, V41PeerCopy};
pub use families::deepseek_v41::v41_candidate_blocks::V41CandidateBlocks;
pub use families::deepseek_v41::v41_index_topk::V41IndexTopK;
pub use families::deepseek_v41::v41_sparse_attention::{V41GroupedPrefill, V41SparseAttention, V41SparseBatch, V41SparseBatchRecipe, V41SparseSource, V41SparseWindow};
pub use families::deepseek_v41::v41_index_scores::V41IndexScores;
pub use families::deepseek_v41::v41_selection;
pub use families::deepseek_v41::v41_kv::{V41Kv, V41KvStoreLayer, V41KvStoreLayers};
pub use families::deepseek_v41::v41_live_rows::V41_LIVE_DECODE_SYMBOLS;
pub use families::deepseek_v41::v41_vision::V41VisionOps;
pub use families::deepseek_v41::v41_compressor::V41Compressor;
pub use families::deepseek_v41::v41_dspark_attention::{V41DsparkAttention,V41AttentionWindow};
pub use families::deepseek_v41::v41_grouped_output::{V41GroupedOutput, V41_GROUPED_OUTPUT_WORKSPACE};
pub use families::deepseek_v41::v41_attention_ops::V41AttentionOps;
pub use families::deepseek_v41::v41_dspark_cache::{DsparkRingView, V41DsparkCache, V41KvWrite};
pub use shared::v41_router::V41Router;
pub use families::deepseek_v41::v41_hc::V41Hc;
pub use families::deepseek_v41::v41_dspark::{V41DraftStep, V41DsparkConfidence, V41VocabularyProjection};
pub use families::deepseek_v41::v41_fp8::{V41Fp8Info, V41Fp8Kernel, V41SharedSwiGlu};
pub use families::deepseek_v41::v41_fp8_plan::{V41Fp8Plan, V41Fp8PlanInfo};
pub use shared::v41_exl3::{
    exl3_shard_widths, V41Exl3Info, V41Exl3Kernel, V41Exl3Routes, V41Exl3SlotInfo,
    SLOT_A8_PREFILL_CORE_POINTERS, SLOT_A8_PREFILL_CORE_SCALARS, SLOT_A8_PREFILL_SUM_SCALARS,
    SLOT_CORE_POINTERS, SLOT_CORE_SCALARS, SLOT_MENU_CODES, SLOT_NATIVE_INFO_VERSION,
    SLOT_RAGGED_EXTRA_POINTERS, SLOT_SUM_POINTERS, SLOT_SUM_SCALARS, slot_class_fits_menu,
};
pub use shared::ling_class_attestation::verify_ling_decode_info;
pub use shared::sealed_library::SealedLibrary;
pub use shared::v41_exl3_wire::V41Exl3Wire;
pub use shared::v41_experts::{
    V41ExpertReduction, V41ExpertInfo, V41ExpertInputQuantizer, V41ExpertKernel, V41ExpertLaunchArgs, V41ExpertPacker, V41ExpertPointer, V41ExpertOutputKind,
    V41CompactReducer, V41LocalExpertReducer, V41Tp2ExpertReducer, V41RouteReducer, V41_EXPERT_POINTER_COUNT,
    v41_pack_intermediate_supported, v41_rank_count_supported, V41Mxfp4Shard, V41ScaleCodeJob,
};
pub use shared::rtx_combine::{RtxPartialDtype, RtxTp2Combine};
pub use shared::expert_usage;
mod cuda_runtime;
mod first_context;
mod graph_source;
pub use graph_source::{GraphSource, GraphUpdateResult};
pub mod host_isa;
pub mod memory_ledger;
pub mod load_timing;
mod observer_context;
pub mod synchronized_load;
pub mod push_ring;
pub mod attic;
pub mod event_waiters;
pub mod thp_arena;
pub mod nemochonk;

static COORDINATOR_GPU_BUDGET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static GPU_BUDGET_ALLOCATION: Mutex<()> = Mutex::new(());

/// Set once before coordinator startup. Worker processes never install this
/// ceiling; zero/unset preserves device allocatable admission.
pub fn set_coordinator_gpu_budget(bytes: u64) -> Result<()> {
    anyhow::ensure!(bytes > 0, "coordinator GPU budget must be positive");
    COORDINATOR_GPU_BUDGET.compare_exchange(0, bytes, Ordering::Relaxed, Ordering::Relaxed)
        .map_err(|_| anyhow::anyhow!("coordinator GPU budget is already installed"))?;
    Ok(())
}

pub fn coordinator_gpu_budget() -> Option<cuteafd_core::serving_capacity::GpuMemoryBudget> {
    let bytes = COORDINATOR_GPU_BUDGET.load(Ordering::Relaxed);
    (bytes != 0).then_some(cuteafd_core::serving_capacity::GpuMemoryBudget(bytes))
}

/// A CUDA MPS client: the launcher exports CUDA_MPS_PIPE_DIRECTORY only for
/// `MPS=on` (`scripts/launch/run-family.sh`). Under MPS cudaMemGetInfo is
/// card-wide, so peer clients' bytes must not spend this client's budget.
fn mps_client() -> bool {
    static CLIENT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CLIENT.get_or_init(|| std::env::var_os("CUDA_MPS_PIPE_DIRECTORY").is_some_and(|pipe| !pipe.is_empty()))
}

/// An MPS client's untracked own bytes: its runtime base per device and each
/// live graph executable's measured bytes (handle -> device, bytes).
struct MpsSelf {
    base: std::collections::BTreeMap<i32, u64>,
    graphs: std::collections::BTreeMap<usize, (i32, u64)>,
}
static MPS_SELF: Mutex<MpsSelf> = Mutex::new(MpsSelf {
    base: std::collections::BTreeMap::new(), graphs: std::collections::BTreeMap::new(),
});

/// A transferred executable keeps its measured bytes under the new handle.
pub(crate) fn mps_graph_transfer(donor: usize, receiver: usize) {
    let mut state = MPS_SELF.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = state.graphs.remove(&donor) { state.graphs.insert(receiver, entry); }
}
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
enum MemAvailableError {
    #[error("meminfo has no MemAvailable field")]
    Missing,
    #[error("meminfo has duplicate MemAvailable fields")]
    Duplicate,
    #[error("MemAvailable must contain an unsigned integer followed by kB")]
    Malformed,
    #[error("MemAvailable exceeds the addressable byte count")]
    Overflow,
}

fn parse_mem_available(text: &str) -> std::result::Result<usize, MemAvailableError> {
    let mut values = text.lines().filter_map(|line| line.strip_prefix("MemAvailable:"));
    let value = values.next().ok_or(MemAvailableError::Missing)?;
    if values.next().is_some() { return Err(MemAvailableError::Duplicate); }
    let mut fields = value.split_whitespace();
    let value = fields.next().ok_or(MemAvailableError::Malformed)?;
    if !value.bytes().all(|byte| byte.is_ascii_digit())
        || fields.next() != Some("kB") || fields.next().is_some() {
        return Err(MemAvailableError::Malformed);
    }
    let kib: usize = value.parse().map_err(|_| MemAvailableError::Overflow)?;
    kib.checked_mul(1024).ok_or(MemAvailableError::Overflow)
}

/// Integrated devices can reclaim Linux file cache on allocation. Do not add
/// cache or existing allocations: MemAvailable already measures new headroom.
fn allocatable_bytes(integrated: bool, cuda_free: usize,
    meminfo: impl FnOnce() -> Result<String>) -> Result<usize> {
    if !integrated { return Ok(cuda_free); }
    let text = meminfo()?;
    parse_mem_available(&text).context("integrated-device admission requires valid MemAvailable")
}

fn device_allocatable_memory(info: &CuteafdCudaDeviceInfo,
    physical: impl FnOnce() -> Result<(usize, usize)>,
    integrated_headroom: impl FnOnce() -> Result<usize>) -> Result<(usize, usize)> {
    if info.integrated == 0 { return physical(); }
    let total = usize::try_from(info.total_memory_bytes).context("device memory exceeds addressable bytes")?;
    anyhow::ensure!(total > 0, "invalid integrated-device total memory");
    // A raw CUDA query may initialize a context and fail under reclaimable-cache
    // pressure. Integrated admission needs only properties and OS headroom.
    Ok((integrated_headroom()?.min(total), total))
}

// Admission and diagnostics must resolve membership/namespace paths identically.
fn memory_cgroup_paths(membership: &str) -> Vec<(std::path::PathBuf, bool)> {
    let mut paths = Vec::new();
    for line in membership.lines() {
        let mut fields = line.splitn(3, ':');
        let (_, Some(controllers), Some(relative)) = (fields.next(), fields.next(), fields.next()) else { continue };
        let (root, v2) = if controllers.is_empty() {
            (Path::new("/sys/fs/cgroup"), true)
        } else if controllers.split(',').any(|c| c == "memory") {
            (Path::new("/sys/fs/cgroup/memory"), false)
        } else { continue };
        let relative = Path::new(relative.trim_start_matches('/'));
        let member = if relative.components().any(|part| matches!(part, std::path::Component::ParentDir)) {
            root.to_path_buf()
        } else { root.join(relative).components().collect() };
        // Namespaces may expose only the mount root. Every visible ancestor's
        // hard limit constrains allocations too, not just the worker's limit.
        for path in member.ancestors().take_while(|p| p.starts_with(root)).chain(std::iter::once(root)) {
            let entry = (path.to_path_buf(), v2);
            if !paths.contains(&entry) { paths.push(entry); }
        }
    }
    paths
}

/// One place a memory limit applies: the host, or a cgroup with a hard limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryLevel {
    pub total: u64,
    pub available: u64,
}

fn cgroup_memory_levels(membership: &str, read: impl Fn(&Path) -> Result<Option<String>>) -> Result<Vec<MemoryLevel>> {
    let mut levels = Vec::new();
    for (path, v2) in memory_cgroup_paths(membership) {
        let (limit_file, current_file, inactive_key) = if v2 {
            ("memory.max", "memory.current", "inactive_file")
        } else { ("memory.limit_in_bytes", "memory.usage_in_bytes", "total_inactive_file") };
        let Some(limit) = read(&path.join(limit_file))? else { continue };
        if limit.trim() == "max" { continue }
        let limit: u64 = limit.trim().parse().context("invalid cgroup memory limit")?;
        let current = read(&path.join(current_file))?.context("missing cgroup memory usage")?;
        let current: u64 = current.trim().parse().context("invalid cgroup memory usage")?;
        let stat = read(&path.join("memory.stat"))?.unwrap_or_default();
        let inactive = stat.lines().find_map(|line| {
            let mut fields = line.split_whitespace();
            (fields.next() == Some(inactive_key)).then(|| fields.next())
        }).flatten().map(str::parse::<u64>).transpose()?.unwrap_or(0);
        // Only inactive file cache is reclaimable working-set headroom.
        let working_set = current.saturating_sub(inactive);
        levels.push(MemoryLevel { total: limit, available: limit.saturating_sub(working_set) });
    }
    Ok(levels)
}

fn cgroup_memory_limits(total: u64, available: u64, membership: &str,
    read: impl Fn(&Path) -> Result<Option<String>>) -> Result<(u64, u64)> {
    Ok(cgroup_memory_levels(membership, read)?.iter().fold((total, available),
        |(total, available), level| (total.min(level.total), available.min(level.available))))
}

fn cgroup_allocatable_bytes(available: usize, membership: &str,
    read: impl Fn(&Path) -> Result<Option<String>>) -> Result<usize> {
    let (_, available) = cgroup_memory_limits(u64::MAX, available as u64, membership, read)?;
    Ok(usize::try_from(available).unwrap_or(usize::MAX))
}

/// Live MemAvailable bounded by every visible cgroup's reclaimable working set.
/// The total remains bounded by hard limits for fractional host-cache sizing.
pub fn host_memory() -> Result<(u64, u64)> {
    let level = host_level(&std::fs::read_to_string("/proc/meminfo")?)?;
    let membership = std::fs::read_to_string("/proc/self/cgroup")?;
    cgroup_memory_limits(level.total, level.available, &membership, read_cgroup_file)
}

/// [`host_memory`] with the host first and every visible cgroup limit kept
/// apart, for owners that hold a margin at each of them.
pub fn memory_levels() -> Result<Vec<MemoryLevel>> {
    let mut levels = vec![host_level(&std::fs::read_to_string("/proc/meminfo")?)?];
    levels.extend(cgroup_memory_levels(&std::fs::read_to_string("/proc/self/cgroup")?, read_cgroup_file)?);
    Ok(levels)
}

fn host_level(meminfo: &str) -> Result<MemoryLevel> {
    let total = meminfo.lines().find_map(|line| line.strip_prefix("MemTotal:"))
        .context("missing MemTotal")?.split_whitespace().next().context("missing MemTotal value")?
        .parse::<u64>()?.checked_mul(1024).context("MemTotal overflow")?;
    let available = parse_mem_available(meminfo)? as u64;
    anyhow::ensure!(total > 0 && available <= total, "invalid MemTotal/MemAvailable");
    Ok(MemoryLevel { total, available })
}

fn read_cgroup_file(path: &Path) -> Result<Option<String>> {
    match std::fs::read_to_string(path) {
        Ok(text) => Ok(Some(text)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error).with_context(|| format!("reading {}", path.display())),
    }
}

fn cgroup_memory_samples(membership: &str, read: impl Fn(&Path) -> Result<Option<String>>)
    -> Result<Vec<cuteafd_core::expert_geometry::CgroupMemorySample>> {
    use cuteafd_core::expert_geometry::{CgroupMemoryLimit, CgroupMemorySample};
    let mut samples = Vec::new();
    for (path, v2) in memory_cgroup_paths(membership) {
        let files = if v2 { ["memory.current", "memory.peak", "memory.max"] }
            else { ["memory.usage_in_bytes", "memory.max_usage_in_bytes", "memory.limit_in_bytes"] };
        let counter = |file: &str| -> Result<Option<u64>> {
            read(&path.join(file))?.map(|text| text.trim().parse()
                .with_context(|| format!("invalid cgroup {file}"))).transpose()
        };
        let current_bytes = counter(files[0])?;
        let peak_bytes = counter(files[1])?;
        let max = read(&path.join(files[2]))?.map(|text| {
            if v2 && text.trim() == "max" { Ok(CgroupMemoryLimit::Unlimited) }
            else { text.trim().parse().map(CgroupMemoryLimit::Bytes).context("invalid cgroup memory max") }
        }).transpose()?;
        if current_bytes.is_some() || peak_bytes.is_some() || max.is_some() {
            samples.push(CgroupMemorySample { path: path.to_string_lossy().into_owned(),
                version: if v2 { 2 } else { 1 }, current_bytes, peak_bytes, max });
        }
    }
    Ok(samples)
}

/// Raw cgroup counters for diagnostics, not CUDA attribution or new admission.
/// Older kernels without memory.peak retain an explicit missing peak.
pub fn cgroup_memory_census() -> Result<Vec<cuteafd_core::expert_geometry::CgroupMemorySample>> {
    let membership = std::fs::read_to_string("/proc/self/cgroup").context("reading device cgroup membership")?;
    cgroup_memory_samples(&membership, read_cgroup_file)
}

/// Return freed startup metadata arenas once, before retained model allocations.
/// glibc otherwise retains large JSON/header parsing arenas for the process lifetime.
pub fn trim_startup_metadata() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        unsafe extern "C" { fn malloc_trim(pad: usize) -> i32; }
        // SAFETY: glibc malloc_trim is thread-safe and touches only allocator-owned free pages.
        unsafe { malloc_trim(0); }
    }
}

/// Host-charged allocation headroom, bounded by every visible cgroup ancestor.
/// This is not device headroom: GB10 CUDA allocations are not charged to memcg.
pub fn cgroup_memory_headroom(available: usize) -> Result<usize> {
    let membership = std::fs::read_to_string("/proc/self/cgroup").context("reading device cgroup membership")?;
    cgroup_allocatable_bytes(available, &membership, read_cgroup_file)
}

#[cfg(test)]
mod allocatable_memory_tests {
    use super::{allocatable_bytes, cgroup_allocatable_bytes, device_allocatable_memory,
        parse_mem_available, CuteafdCudaDeviceInfo, MemAvailableError};

    #[test]
    fn integrated_admission_never_calls_failing_physical_query() {
        let info = CuteafdCudaDeviceInfo { integrated: 1, total_memory_bytes: 128 << 30,
            ..Default::default() };
        let queried = std::cell::Cell::new(false);
        let result = device_allocatable_memory(&info, || {
            queried.set(true);
            anyhow::bail!("cudaMemGetInfo failed: out of memory")
        }, || allocatable_bytes(true, 0, || Ok("MemAvailable: 112197632 kB\n".into()))).unwrap();
        assert_eq!(result, (112_197_632usize * 1024, 128usize << 30));
        assert!(!queried.get());
        assert_eq!(device_allocatable_memory(&info, || panic!("raw query"),
            || Ok(200usize << 30)).unwrap(), (128usize << 30, 128usize << 30));
        assert!(device_allocatable_memory(&info, || panic!("raw query"),
            || anyhow::bail!("invalid headroom")).is_err());
        let invalid = CuteafdCudaDeviceInfo { total_memory_bytes: 0, ..info };
        assert!(device_allocatable_memory(&invalid, || panic!("raw query"),
            || panic!("invalid total must fail first")).is_err());
    }

    #[test]
    fn integrated_device_pages_do_not_spend_host_cgroup_headroom() {
        // Recorded retained-arena phase: device +310.7 MB, memcg +2.6 MB.
        let device_before = 5_117_050_880u64;
        let device_after = 5_427_741_028u64;
        let host_before = 33_460_191_232u64;
        let host_after = 33_462_812_672u64;
        assert_eq!(device_after - device_before, 310_690_148);
        assert_eq!(host_after - host_before, 2_621_440);
        let info = CuteafdCudaDeviceInfo { integrated: 1, total_memory_bytes: 130_594_160_640,
            ..Default::default() };
        let available = 110_105_620_480usize;
        let host_cap = 116_500_987_904u64;
        let host_headroom = cgroup_allocatable_bytes(available, "0::/", |path| Ok(
            match path.to_str().unwrap() {
                "/sys/fs/cgroup/memory.max" => Some(host_cap.to_string()),
                "/sys/fs/cgroup/memory.current" => Some(host_after.to_string()),
                _ => None,
            })).unwrap();
        assert!(host_headroom < available);
        assert_eq!(device_allocatable_memory(&info, || panic!("raw CUDA query"),
            || Ok(available)).unwrap().0, available);
    }

    #[test]
    fn discrete_admission_requires_physical_query_and_propagates_errors() {
        let info = CuteafdCudaDeviceInfo::default();
        assert_eq!(device_allocatable_memory(&info, || Ok((123, 456)),
            || panic!("discrete device must not read OS headroom")).unwrap(), (123, 456));
        let error = device_allocatable_memory(&info,
            || anyhow::bail!("cudaMemGetInfo failed: out of memory"),
            || panic!("discrete device must not read OS headroom")).unwrap_err();
        assert!(error.to_string().contains("cudaMemGetInfo failed"));
    }

    #[test]
    fn host_allocations_respect_nested_cgroup_headroom_and_namespace_root() {
        let files = std::collections::HashMap::from([
            ("/sys/fs/cgroup/team/worker/memory.max", "100"),
            ("/sys/fs/cgroup/team/worker/memory.current", "20"),
            ("/sys/fs/cgroup/team/memory.max", "60"),
            ("/sys/fs/cgroup/team/memory.current", "50"),
            ("/sys/fs/cgroup/memory.max", "max"),
        ]);
        let read = |p: &std::path::Path| Ok(files.get(p.to_str().unwrap()).map(|s| s.to_string()));
        assert_eq!(cgroup_allocatable_bytes(90, "0::/team/worker", read).unwrap(), 10);
        assert_eq!(cgroup_allocatable_bytes(5, "0::/team/worker", read).unwrap(), 5);
        let root = |p: &std::path::Path| Ok(match p.to_str().unwrap() {
            "/sys/fs/cgroup/memory.max" => Some("30".into()),
            "/sys/fs/cgroup/memory.current" => Some("40".into()),
            _ => None,
        });
        assert_eq!(cgroup_allocatable_bytes(90, "0::/hidden/host/path", root).unwrap(), 0);
        assert_eq!(cgroup_allocatable_bytes(90, "0::/../../host", root).unwrap(), 0);
        assert_eq!(cgroup_allocatable_bytes(90, "0::/", read).unwrap(), 90);
        let legacy = |p: &std::path::Path| Ok(match p.to_str().unwrap() {
            "/sys/fs/cgroup/memory/memory.limit_in_bytes" => Some("50".into()),
            "/sys/fs/cgroup/memory/memory.usage_in_bytes" => Some("15".into()),
            _ => None,
        });
        assert_eq!(cgroup_allocatable_bytes(90, "7:memory:/", legacy).unwrap(), 35);
        assert!(cgroup_allocatable_bytes(90, "0::/", |_| Ok(Some("invalid".into()))).is_err());
        assert!(cgroup_allocatable_bytes(90, "0::/", |p| Ok(
            p.ends_with("memory.max").then(|| "30".into()))).is_err());
        assert!(cgroup_allocatable_bytes(90, "0::/", |_| anyhow::bail!("denied")).is_err());
    }

    #[test]
    fn memory_levels_keep_the_host_and_each_container_limit_apart() {
        let host = super::host_level("MemTotal: 128 kB\nMemAvailable: 96 kB\n").unwrap();
        assert_eq!(host, super::MemoryLevel { total: 128 << 10, available: 96 << 10 });
        assert!(super::host_level("MemTotal: 1 kB\nMemAvailable: 2 kB\n").is_err());
        let files = std::collections::HashMap::from([
            ("/sys/fs/cgroup/team/worker/memory.max", "48"),
            ("/sys/fs/cgroup/team/worker/memory.current", "44"),
            ("/sys/fs/cgroup/team/worker/memory.stat", "inactive_file 8\nunevictable 30\n"),
            ("/sys/fs/cgroup/team/memory.max", "64"),
            ("/sys/fs/cgroup/team/memory.current", "60"),
            ("/sys/fs/cgroup/memory.max", "max"),
        ]);
        let levels = super::cgroup_memory_levels("0::/team/worker", |p| Ok(files.get(p.to_str().unwrap()).map(|s| s.to_string()))).unwrap();
        assert_eq!(levels, [super::MemoryLevel { total: 48, available: 12 },
            super::MemoryLevel { total: 64, available: 4 }]);
    }

    #[test]
    fn cgroup_working_set_reclaims_only_inactive_file_cache() {
        let files = std::collections::HashMap::from([
            ("/sys/fs/cgroup/team/worker/memory.max", "48"),
            ("/sys/fs/cgroup/team/worker/memory.current", "44"),
            ("/sys/fs/cgroup/team/worker/memory.stat", "inactive_file 8\nactive_file 30\n"),
            ("/sys/fs/cgroup/team/memory.max", "64"),
            ("/sys/fs/cgroup/team/memory.current", "60"),
            ("/sys/fs/cgroup/team/memory.stat", "inactive_file 40\n"),
            ("/sys/fs/cgroup/memory.max", "max"),
        ]);
        let read = |p: &std::path::Path| Ok(files.get(p.to_str().unwrap()).map(|s| s.to_string()));
        assert_eq!(super::cgroup_memory_limits(128, 96, "0::/team/worker", read).unwrap(), (48, 12));
        assert_eq!(cgroup_allocatable_bytes(5, "0::/team/worker", read).unwrap(), 5);
        let root = |p: &std::path::Path| Ok(match p.to_str().unwrap() {
            "/sys/fs/cgroup/memory.max" => Some("30".into()),
            "/sys/fs/cgroup/memory.current" => Some("40".into()),
            "/sys/fs/cgroup/memory.stat" => Some("inactive_file 25\n".into()),
            _ => None,
        });
        assert_eq!(cgroup_allocatable_bytes(90, "0::/hidden/host/path", root).unwrap(), 15);
        let legacy = |p: &std::path::Path| Ok(match p.to_str().unwrap() {
            "/sys/fs/cgroup/memory/memory.limit_in_bytes" => Some("32".into()),
            "/sys/fs/cgroup/memory/memory.usage_in_bytes" => Some("28".into()),
            "/sys/fs/cgroup/memory/memory.stat" => Some("inactive_file 1\ntotal_inactive_file 16\n".into()),
            _ => None,
        });
        assert_eq!(cgroup_allocatable_bytes(90, "7:memory:/", legacy).unwrap(), 20);
        for (current, stat, expected) in [("40", "inactive_file 0", 0),
            ("4", "inactive_file 8", 32), ("28", "active_file 16", 4)] {
            let fixture = |p: &std::path::Path| Ok(match p.file_name().and_then(|n| n.to_str()) {
                Some("memory.max") => Some("32".into()),
                Some("memory.current") => Some(current.into()),
                Some("memory.stat") => Some(stat.into()),
                _ => None,
            });
            assert_eq!(cgroup_allocatable_bytes(90, "0::/", fixture).unwrap(), expected);
        }
        assert!(cgroup_allocatable_bytes(90, "0::/", |p| Ok(Some(match p.file_name().unwrap().to_str().unwrap() {
            "memory.stat" => "inactive_file invalid", _ => "32"
        }.into()))).is_err());
    }

    #[test]
    fn raw_cgroup_census_retains_nested_limits_missing_peaks_and_unlimited() {
        use cuteafd_core::expert_geometry::CgroupMemoryLimit::{Bytes, Unlimited};
        let files = std::collections::HashMap::from([
            ("/sys/fs/cgroup/team/worker/memory.current", "20"),
            ("/sys/fs/cgroup/team/worker/memory.peak", "35"),
            ("/sys/fs/cgroup/team/worker/memory.max", "100"),
            ("/sys/fs/cgroup/team/memory.current", "50"),
            ("/sys/fs/cgroup/team/memory.max", "60"),
            ("/sys/fs/cgroup/memory.current", "70"),
            ("/sys/fs/cgroup/memory.peak", "90"),
            ("/sys/fs/cgroup/memory.max", "max"),
        ]);
        let read = |p: &std::path::Path| Ok(files.get(p.to_str().unwrap()).map(|s| s.to_string()));
        let rows = super::cgroup_memory_samples("0::/team/worker", read).unwrap();
        assert_eq!(rows.len(), 3);
        assert_eq!((rows[0].version, rows[0].current_bytes, rows[0].peak_bytes, rows[0].max),
            (2, Some(20), Some(35), Some(Bytes(100))));
        assert_eq!((rows[1].current_bytes, rows[1].peak_bytes, rows[1].max), (Some(50), None, Some(Bytes(60))));
        assert_eq!(rows[2].max, Some(Unlimited));
        for membership in ["0::/hidden/path", "0::/../../outside", "0::/", "0::/\n0::/"] {
            let visible = super::cgroup_memory_samples(membership, read).unwrap();
            assert_eq!(visible.len(), 1, "{membership}");
            assert_eq!(visible[0].path, "/sys/fs/cgroup");
            assert_eq!(visible[0].max, Some(Unlimited));
        }
        let json = serde_json::to_string(&rows).unwrap();
        assert_eq!(serde_json::from_str::<Vec<cuteafd_core::expert_geometry::CgroupMemorySample>>(&json).unwrap(), rows);
    }

    #[test]
    fn raw_cgroup_census_supports_v1_and_rejects_unreadable_or_invalid_counters() {
        use cuteafd_core::expert_geometry::CgroupMemoryLimit::Bytes;
        let read = |p: &std::path::Path| Ok(match p.to_str().unwrap() {
            "/sys/fs/cgroup/memory/memory.usage_in_bytes" => Some("15".into()),
            "/sys/fs/cgroup/memory/memory.max_usage_in_bytes" => Some("45".into()),
            "/sys/fs/cgroup/memory/memory.limit_in_bytes" => Some("50".into()),
            _ => None,
        });
        let rows = super::cgroup_memory_samples("7:cpu,memory:/", read).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!((rows[0].version, rows[0].current_bytes, rows[0].peak_bytes, rows[0].max),
            (1, Some(15), Some(45), Some(Bytes(50))));
        assert!(super::cgroup_memory_samples("7:cpu:/", |_| panic!("not memory")).unwrap().is_empty());
        assert!(super::cgroup_memory_samples("0::/", |_| Ok(None)).unwrap().is_empty());
        for file in ["memory.current", "memory.peak", "memory.max"] {
            for invalid in ["nope", "-1", "18446744073709551616"] {
                assert!(super::cgroup_memory_samples("0::/", |p| Ok(p.ends_with(file).then(|| invalid.into()))).is_err());
            }
        }
        assert!(super::cgroup_memory_samples("0::/", |_| anyhow::bail!("denied")).is_err());
    }

    #[test]
    fn gb10_uses_memavailable_including_reclaimable_cache() {
        assert_eq!(allocatable_bytes(true, 1 << 30,
            || Ok("MemFree: 1024 kB\nMemAvailable: 47185920 kB\nCached: 41943040 kB\n".into())).unwrap(), 45usize << 30);
        assert_eq!(allocatable_bytes(true, 123, || Ok("MemAvailable: 0 kB\n".into())).unwrap(), 0);
    }

    #[test]
    fn logical_ceiling_charges_non_reclaimable_gb10_usage() {
        let total = 64u64 << 30;
        let available = allocatable_bytes(true, 1 << 30,
            || Ok("MemAvailable: 47185920 kB\n".into())).unwrap();
        let sample = cuteafd_core::serving_capacity::DeviceMemory {
            device: 0, total_bytes: total, baseline_free_bytes: available as u64,
        };
        let budget = cuteafd_core::serving_capacity::GpuMemoryBudget(48 << 30);
        let effective = budget.apply(sample).unwrap();
        assert_eq!(effective.total_bytes, 48 << 30);
        assert_eq!(effective.baseline_free_bytes, 29 << 30);
        assert!(budget.admit(sample, 29 << 30).is_ok());
        assert!(budget.admit(sample, (29 << 30) + 1).is_err());
    }

    #[test]
    fn discrete_rtx_keeps_cuda_free_without_reading_meminfo() {
        assert_eq!(allocatable_bytes(false, 123, || panic!("RTX must not read meminfo")).unwrap(), 123);
    }

    #[test]
    fn gb10_fails_closed_on_unreadable_or_invalid_meminfo() {
        assert!(allocatable_bytes(true, 123, || anyhow::bail!("read failed")).is_err());
        for text in ["MemFree: 1 kB", "MemAvailable: nope kB", "MemAvailable: 42 MB",
            "MemAvailable: 42", "MemAvailable: 42 kB extra", "MemAvailable: -1 kB",
            "MemAvailable: +1 kB", "MemAvailable: 1 kB\nMemAvailable: 2 kB",
            &format!("MemAvailable: {} kB", usize::MAX)] {
            let error = allocatable_bytes(true, 123, || Ok(text.into())).unwrap_err();
            assert!(error.downcast_ref::<MemAvailableError>().is_some(), "{error:#}");
            assert!(error.to_string().contains("admission requires valid MemAvailable"));
        }
        assert_eq!(parse_mem_available("MemFree: 1 kB"), Err(MemAvailableError::Missing));
        assert_eq!(parse_mem_available("MemAvailable: 1 MB"), Err(MemAvailableError::Malformed));
    }

    #[test]
    fn large_page_cache_does_not_refuse_valid_worker_residency() {
        let cuda_free = 8usize << 30;
        let resident = 69_520_000_000usize;
        let peak = resident + (4usize << 30);
        let available = allocatable_bytes(true, cuda_free, || Ok(
            "MemTotal: 126877696 kB\nMemFree: 8388608 kB\nMemAvailable: 83886080 kB\nCached: 75497472 kB\n".into()
        )).unwrap();
        assert!(peak > cuda_free);
        assert!(peak <= available);
        assert_eq!(available, 80usize << 30, "do not add Cached a second time");
    }
}

pub use cuda_runtime::{select_copy_mechanism, submit_copy_list, CopyKind, CopyMechanism, CudaRuntime,
    HOST_TO_DEVICE_BATCH_MAX_COPIES};
pub mod nvml;
#[cfg(feature = "test-support")]
pub mod test_support;
#[cfg(all(target_os = "linux", any(test, feature = "test-support")))]
#[doc(hidden)]
pub mod native_library_lifetime_fixture;
#[cfg(all(test, target_os = "linux"))]
#[path = "native_library_lifetime_tests.rs"]
mod native_library_lifetime;

use anyhow::{Context, Result};
use libloading::Library;
#[cfg(all(target_os = "linux", any(test, feature = "test-support")))]
use libloading::Symbol;
use std::ffi::{CStr, CString};
use std::mem::ManuallyDrop;
use std::os::raw::{c_char, c_int, c_void};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, Ordering};

/// CUDA graph captures begun through this crate since the process started
/// (serving should reach zero new captures once warm; see AGENTS.md).
static GRAPH_CAPTURES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// CUDA graph captures begun so far (all libraries, all streams).
pub fn graph_captures() -> u64 {
    GRAPH_CAPTURES.load(std::sync::atomic::Ordering::Relaxed)
}

/// Captures begun per call site (`file:line` of the begin-capture call).
static GRAPH_CAPTURE_SITES: Mutex<Vec<(&'static std::panic::Location<'static>, u64)>> = Mutex::new(Vec::new());

/// Captures begun so far by call site, most first.
pub fn graph_capture_sites() -> Vec<(String, u64)> {
    let sites = GRAPH_CAPTURE_SITES.lock().unwrap_or_else(|p| p.into_inner());
    let mut sites: Vec<_> = sites.iter().map(|(l, n)| (format!("{}:{}", l.file(), l.line()), *n)).collect();
    sites.sort_by(|a, b| b.1.cmp(&a.1));
    sites
}

/// Live `cudaStreamCreate` handles this crate made minus successful destroys,
/// and its peak since start. Every context's driver slabs follow the live count
/// (2 MiB per four live streams), so admission can charge the measured peak.
static LIVE_STREAMS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PEAK_STREAMS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Process-wide stream census (`live`, `peak`).
pub fn stream_census() -> (u64, u64) {
    (LIVE_STREAMS.load(std::sync::atomic::Ordering::SeqCst), PEAK_STREAMS.load(std::sync::atomic::Ordering::SeqCst))
}

pub type CuteafdStatus = c_int;

/// A native-library call returned a non-OK status. This is a device/driver
/// failure (CUDA, RDMA or NCCL), not a host-side invariant failure: callers
/// that keep device state alive across calls must treat it as terminal.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{context} returned status {status}: {detail}")]
pub struct NativeStatusError {
    pub context: String,
    pub status: CuteafdStatus,
    pub detail: String,
}

pub const CUTEAFD_STATUS_OK: CuteafdStatus = 0;
pub const CUTEAFD_STATUS_INVALID_ARGUMENT: CuteafdStatus = 1;
pub const CUTEAFD_STATUS_BUFFER_TOO_SMALL: CuteafdStatus = 2;
pub const CUTEAFD_STATUS_ALLOCATION_FAILED: CuteafdStatus = 4;
pub const CUTEAFD_STATUS_CUDA_UNAVAILABLE: CuteafdStatus = 3;
pub const CUTEAFD_STATUS_INTERNAL_ERROR: CuteafdStatus = 6;
pub const CUTEAFD_STATUS_RDMA_UNAVAILABLE: CuteafdStatus = 7;
pub const CUTEAFD_STATUS_NCCL_UNAVAILABLE: CuteafdStatus = 8;
pub const CUTEAFD_STATUS_CAPTURE_REQUIRES_PREPARE: CuteafdStatus = 9;
/// Distinct native status returned by expert helpers (`native/shared/include/cuteafd_experts.h`)
/// when called before the native library's expert width has been set.
pub const CUTEAFD_EXPERT_HIDDEN_NOT_SET: c_int = -1001;

/// A native expert helper refused to run because the native library's expert
/// hidden width has not been set yet (`CUTEAFD_EXPERT_HIDDEN_NOT_SET`).
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{context} refused: native expert width is not set; call cuteafd_core::set_expert_geometry before NativeLibrary::load, or load with NativeLibrary::load_for_experts")]
pub struct ExpertHiddenNotSetError {
    pub context: String,
}

/// The result of a native launch that returns a raw `cudaError_t` (or
/// [`CUTEAFD_EXPERT_HIDDEN_NOT_SET`]). Raw CUDA numbers are not [`CuteafdStatus`]
/// values (CUDA's 2 is out of memory; 4 and 9 mean other things here), and such
/// launches leave no text for `cuteafd_last_error`, so the CUDA code is kept in `detail`.
pub fn cuda_status_to_result(context: &str, cuda_status: c_int) -> Result<()> {
    const CUDA_ERROR_MEMORY_ALLOCATION: c_int = 2;
    if cuda_status == CUTEAFD_EXPERT_HIDDEN_NOT_SET {
        return Err(anyhow::Error::new(ExpertHiddenNotSetError {
            context: context.to_string(),
        }));
    }
    let status = match cuda_status {
        0 => return Ok(()),
        CUDA_ERROR_MEMORY_ALLOCATION => CUTEAFD_STATUS_ALLOCATION_FAILED,
        _ => CUTEAFD_STATUS_INTERNAL_ERROR,
    };
    Err(memory_ledger::capture_failure(anyhow::Error::new(NativeStatusError {
        context: context.to_string(),
        status,
        detail: format!("{context} failed with CUDA status {cuda_status}"),
    })))
}

/// Capture succeeded, but recording <=2 nodes is not worth an executable.
/// No captured work ran; the caller must execute the segment eagerly.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("graph capture has only {nodes} nodes; run eagerly")]
pub struct SmallGraphCapture { pub nodes: usize }

pub fn is_small_graph(error: &anyhow::Error) -> bool {
    error.downcast_ref::<SmallGraphCapture>().is_some() || error.downcast_ref::<GraphCacheEager>().is_some()
}

#[derive(Debug, thiserror::Error)]
#[error("graph cache selected eager after source capture")]
pub struct GraphCacheEager;

/// Whether the GPU refused memory: CUDA ran out, or an allocation would exceed the coordinator's
/// GPU budget. Only a [`CuteafdStatus`] is compared, so every launch that returns a raw CUDA code
/// must report it through [`cuda_status_to_result`].
pub fn is_gpu_memory_refusal(error: &anyhow::Error) -> bool {
    use cuteafd_core::serving_capacity::CapacityError;
    error.chain().any(|cause| {
        cause.downcast_ref::<NativeStatusError>().is_some_and(|native| native.status == CUTEAFD_STATUS_ALLOCATION_FAILED)
            || matches!(cause.downcast_ref::<CapacityError>(), Some(CapacityError::GpuBudgetExceeded { .. }))
    })
}

pub const CUTEAFD_STATUS_GRAPH_TOO_SMALL: CuteafdStatus = 10;
/// Distinct fail-stop status returned by elastic VMM when any primary KV VA slab lacks
/// confirmed zero-scrubbed `KvRw` or confirmed `DummyRo` backing after rollback/quarantine.
pub const CUTEAFD_STATUS_VMM_VA_HOLE_FAIL_STOP: CuteafdStatus = 11;
pub const CUTEAFD_DEVICE_BUFFER_FLAG_HOST_FALLBACK: u64 = 1;
pub const CUTEAFD_DEVICE_BUFFER_FLAG_MANAGED: u64 = 2;
pub const CUTEAFD_DEVICE_BUFFER_FLAG_MAPPED_HOST: u64 = 4;
pub const CUTEAFD_HOST_BUFFER_FLAG_NONE: u64 = 0;
pub const CUTEAFD_HOST_BUFFER_FLAG_PINNED: u64 = 1;
pub const CUTEAFD_HOST_BUFFER_FLAG_HOST_FALLBACK: u64 = 2;
pub const CUTEAFD_HOST_BUFFER_FLAG_MAPPED: u64 = 4;
pub const CUTEAFD_ROUTE_SHARD_WIRE_BF16: u32 = 1;
pub const CUTEAFD_ROUTE_SHARD_WIRE_FP8_E4M3_ROW_SCALED: u32 = 2;
pub const CUTEAFD_ROUTE_SHARD_WIRE_NVFP4_E2M1_FP8_E4M3: u32 = 3;
pub const CUTEAFD_ROUTE_SHARD_LOCAL_F32: u32 = 1;
pub const CUTEAFD_ROUTE_SHARD_LOCAL_BF16: u32 = 2;
pub const CUTEAFD_CUDA_ROUTER_TOPK_MAX_K: usize = 64;
pub const CUTEAFD_CUDA_SAMPLE_TOPK_MAX_K: usize = 64;

/// Per-row status codes of the v4.1 GPU target-sampler
/// (`native/shared/cuda/sampling_gpu.h` §5.4). The integer values are the
/// device ABI, not an enum: they are what `out_status` carries.
pub const CUTEAFD_V41_SAMPLER_STATUS_OK: u32 = 0;
pub const CUTEAFD_V41_SAMPLER_STATUS_EMPTY_CANDIDATES: u32 = 1;
pub const CUTEAFD_V41_SAMPLER_STATUS_NONFINITE_LOGIT: u32 = 2;
pub const CUTEAFD_V41_SAMPLER_STATUS_INVALID_TEMPERATURE: u32 = 3;
pub const CUTEAFD_V41_SAMPLER_STATUS_MASK_WIDTH: u32 = 4;
pub const CUTEAFD_V41_SAMPLER_STATUS_INTERNAL: u32 = 5;

/// `out_status_detail` sentinel for "no detail". Token 0 is a real token, so
/// the device cannot use 0 as the absent marker; the host normalizes this to 0
/// before it is observable (approved design deviation, see the header).
pub const CUTEAFD_V41_SAMPLER_NO_DETAIL: u32 = u32::MAX;

/// Per-row flags of `cuteafd_sampler_row_t`.
pub const CUTEAFD_V41_SAMPLER_FLAG_GREEDY: u32 = 0x1;
pub const CUTEAFD_V41_SAMPLER_FLAG_DIAGNOSE: u32 = 0x2;
/// An unconstrained row: the kernel treats every token `< vocab` as allowed and
/// does not read the mask arena (approved redefinition of design §5.1 bit2).
pub const CUTEAFD_V41_SAMPLER_FLAG_NO_MASK: u32 = 0x4;
pub const CUTEAFD_V41_SAMPLER_FLAG_ORACLE_CROSSCHECK: u32 = 0x8;
/// Strict whole-row finiteness for a row that would otherwise take the
/// permissive stochastic branch. Greedy rows are strict unconditionally; the
/// host sets this bit on greedy and constrained rows only, and the validator
/// rejects it on a row that is neither.
pub const CUTEAFD_V41_SAMPLER_FLAG_STRICT_FINITE: u32 = 0x10;

/// Every flag bit this chunk's ABI defines.
pub const CUTEAFD_V41_SAMPLER_FLAG_KNOWN_MASK: u32 = CUTEAFD_V41_SAMPLER_FLAG_GREEDY
    | CUTEAFD_V41_SAMPLER_FLAG_DIAGNOSE
    | CUTEAFD_V41_SAMPLER_FLAG_NO_MASK
    | CUTEAFD_V41_SAMPLER_FLAG_ORACLE_CROSSCHECK
    | CUTEAFD_V41_SAMPLER_FLAG_STRICT_FINITE;

/// Per-row K1 scratch stride in bytes (design §11.1).
pub const CUTEAFD_V41_SAMPLER_SCRATCH_BYTES: usize = 64;

/// Size of the per-row parameter block in bytes (design §5.1).
pub const CUTEAFD_V41_SAMPLER_PARAM_BYTES: usize = 64;

/// 64-byte per-row parameter block, exactly as declared in
/// `native/shared/cuda/sampling_gpu.h`. Field order, sizes and natural
/// alignment are pinned by tests; `#[repr(C)]` is the ABI.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CuteafdV41SamplerRow {
    pub seed: u64,
    pub position: u64,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: u32,
    pub mask_row: u32,
    pub flags: u32,
    pub output_row: u32,
    /// Host-precomputed `min_p.ln()`; the device never calls `logf`.
    pub ln_min_p: f32,
    pub reserved0: u32,
    pub reserved1: u32,
    pub reserved2: u64,
}

impl Default for CuteafdV41SamplerRow {
    fn default() -> Self {
        Self {
            seed: 0,
            position: 0,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            mask_row: CUTEAFD_V41_SAMPLER_NO_MASK_ROW,
            flags: 0,
            output_row: 0,
            ln_min_p: f32::NEG_INFINITY,
            reserved0: 0,
            reserved1: 0,
            reserved2: 0,
        }
    }
}

/// `mask_row` sentinel for an unconstrained row.
pub const CUTEAFD_V41_SAMPLER_NO_MASK_ROW: u32 = u32::MAX;

/// Packed mask words for a vocabulary: `ceil(vocab / 32)` (design §5.2).
pub const fn cuteafd_sampler_mask_words(vocab: usize) -> usize {
    vocab.div_ceil(32)
}

/// Clear every mask bit `>= vocab` in the final word before upload
/// (design §5.3 rule 2). A no-op when the vocabulary is a multiple of 32.
pub fn cuteafd_sampler_clear_remainder(words: &mut [u32], vocab: usize) {
    let remainder = vocab % 32;
    if remainder == 0 || vocab == 0 {
        return;
    }
    if let Some(last) = words.get_mut((vocab - 1) / 32) {
        *last &= (1u32 << remainder) - 1;
    }
}

pub const CUTEAFD_CUDA_MLA_FP8_DS_NOPE_VALUES: usize = 512;
pub const CUTEAFD_CUDA_MLA_FP8_DS_ROPE_VALUES: usize = 64;
pub const CUTEAFD_CUDA_MLA_FP8_DS_PROJECTED_VALUES: usize =
    CUTEAFD_CUDA_MLA_FP8_DS_NOPE_VALUES + CUTEAFD_CUDA_MLA_FP8_DS_ROPE_VALUES;
pub const CUTEAFD_CUDA_MLA_FP8_DS_SCALE_BYTES: usize = 16;
pub const CUTEAFD_CUDA_MLA_FP8_DS_PACKED_BYTES: usize = CUTEAFD_CUDA_MLA_FP8_DS_NOPE_VALUES
    + CUTEAFD_CUDA_MLA_FP8_DS_SCALE_BYTES
    + CUTEAFD_CUDA_MLA_FP8_DS_ROPE_VALUES * std::mem::size_of::<u16>();
/// Generic transactional-KV page width; DeepSeek target attention separately
/// owns a 256-token physical-page ABI.
pub const CUTEAFD_CUDA_GENERIC_KV_PAGE_SIZE: usize = 64;
pub const CUTEAFD_CUDA_MLA_MXFP4_DS_NOPE_VALUES: usize = 512;
pub const CUTEAFD_CUDA_MLA_MXFP4_DS_ROPE_VALUES: usize = 64;
pub const CUTEAFD_CUDA_MLA_MXFP4_DS_PROJECTED_VALUES: usize =
    CUTEAFD_CUDA_MLA_MXFP4_DS_NOPE_VALUES + CUTEAFD_CUDA_MLA_MXFP4_DS_ROPE_VALUES;
pub const CUTEAFD_CUDA_MLA_MXFP4_DS_BLOCK_SIZE: usize = 16;
pub const CUTEAFD_CUDA_MLA_MXFP4_DS_CODE_BYTES: usize = CUTEAFD_CUDA_MLA_MXFP4_DS_NOPE_VALUES / 2;
pub const CUTEAFD_CUDA_MLA_MXFP4_DS_SCALE_BYTES: usize =
    CUTEAFD_CUDA_MLA_MXFP4_DS_NOPE_VALUES / CUTEAFD_CUDA_MLA_MXFP4_DS_BLOCK_SIZE;
pub const CUTEAFD_CUDA_MLA_MXFP4_DS_PADDING_BYTES: usize = 16;
pub const CUTEAFD_CUDA_MLA_MXFP4_DS_PACKED_BYTES: usize = CUTEAFD_CUDA_MLA_MXFP4_DS_CODE_BYTES
    + CUTEAFD_CUDA_MLA_MXFP4_DS_SCALE_BYTES
    + CUTEAFD_CUDA_MLA_MXFP4_DS_PADDING_BYTES
    + CUTEAFD_CUDA_MLA_MXFP4_DS_ROPE_VALUES * std::mem::size_of::<u16>();

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CuteafdCudaDeviceInfo {
    pub device_id: c_int,
    pub cuda_available: c_int,
    pub compute_capability_major: c_int,
    pub compute_capability_minor: c_int,
    pub integrated: c_int,
    pub can_map_host_memory: c_int,
    pub unified_addressing: c_int,
    pub total_memory_bytes: u64,
    pub name: [c_char; 128],
    pub driver_version: [c_char; 64],
    pub runtime_version: [c_char; 64],
}

impl Default for CuteafdCudaDeviceInfo {
    fn default() -> Self {
        Self {
            device_id: 0,
            cuda_available: 0,
            compute_capability_major: 0,
            compute_capability_minor: 0,
            integrated: 0,
            can_map_host_memory: 0,
            unified_addressing: 0,
            total_memory_bytes: 0,
            name: [0; 128],
            driver_version: [0; 64],
            runtime_version: [0; 64],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CuteafdDeviceBuffer {
    pub ptr: *mut c_void,
    pub bytes: usize,
    pub device_id: c_int,
    pub flags: u64,
}

impl Default for CuteafdDeviceBuffer {
    fn default() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            bytes: 0,
            device_id: -1,
            flags: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CuteafdRouteShardReductionBuffers {
    pub local: CuteafdDeviceBuffer,
    pub peers: [CuteafdDeviceBuffer; 3],
    pub output_f32: CuteafdDeviceBuffer,
}

/// A long host-to-device list as single copies: one `copy(destination, source, bytes)` per
/// entry, in list order, each with its own view and length. Entries are never joined, even
/// where one ends at the address at which the next begins with equal flags: views carry no
/// allocation identity, and one push slot can feed several device allocations.
fn host_to_device_singles(dsts: &[CuteafdDeviceBuffer], srcs: &[CuteafdHostBuffer], bytes: &[usize],
    mut copy: impl FnMut(CuteafdDeviceBuffer, *const c_void, usize) -> Result<()>) -> Result<()> {
    dsts.iter().zip(srcs).zip(bytes).try_for_each(|((dst, src), &bytes)| copy(*dst, src.ptr.cast_const(), bytes))
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CuteafdHostBuffer {
    pub ptr: *mut c_void,
    pub bytes: usize,
    pub flags: u64,
}

impl Default for CuteafdHostBuffer {
    fn default() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            bytes: 0,
            flags: CUTEAFD_HOST_BUFFER_FLAG_NONE,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CuteafdNvfp4RouteBatchedMetadata {
    pub gate_weight: usize,
    pub gate_scale: usize,
    pub up_weight: usize,
    pub up_scale: usize,
    pub down_weight: usize,
    pub down_scale: usize,
    pub intermediate: usize,
    pub down_weight_row_stride_bytes: usize,
    pub down_scale_row_stride_bytes: usize,
    pub gate_scale_2: f32,
    pub up_scale_2: f32,
    pub down_scale_2: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CuteafdDs4FlashSparkExl3K2MoeBuffers {
    pub input: CuteafdDeviceBuffer,
    pub w13_trellis: CuteafdDeviceBuffer,
    pub w2_trellis: CuteafdDeviceBuffer,
    pub gate_suh: CuteafdDeviceBuffer,
    pub up_suh: CuteafdDeviceBuffer,
    pub intermediate_rotations: CuteafdDeviceBuffer,
    pub down_svh: CuteafdDeviceBuffer,
    pub expert_map: CuteafdDeviceBuffer,
    pub dummy_scale: CuteafdDeviceBuffer,
    pub trellis_lut: CuteafdDeviceBuffer,
    pub global_scale: CuteafdDeviceBuffer,
    pub topk_ids: CuteafdDeviceBuffer,
    pub topk_weights: CuteafdDeviceBuffer,
    pub rotation_gate: CuteafdDeviceBuffer,
    pub rotation_up: CuteafdDeviceBuffer,
    pub fc1_output: CuteafdDeviceBuffer,
    pub activated: CuteafdDeviceBuffer,
    pub routed_output: CuteafdDeviceBuffer,
    pub output_f32: CuteafdDeviceBuffer,
    pub output_bf16: CuteafdDeviceBuffer,
    pub packed_route_indices: CuteafdDeviceBuffer,
    pub block_expert_ids: CuteafdDeviceBuffer,
    pub packed_route_count: CuteafdDeviceBuffer,
    pub expert_counts: CuteafdDeviceBuffer,
    pub expert_offsets: CuteafdDeviceBuffer,
    pub fc1_scratch: CuteafdDeviceBuffer,
    pub fc2_scratch: CuteafdDeviceBuffer,
    pub workspace: CuteafdDeviceBuffer,
}

// Flash and Pro use distinct native symbols and validation contracts but the
// caller-owned EXL3 buffer table has the same C layout for both profiles.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CuteafdDs4FlashSharedExpertFp8Buffers {
    pub input: CuteafdDeviceBuffer,
    pub w1_weight: CuteafdDeviceBuffer,
    pub w1_scale_mma: CuteafdDeviceBuffer,
    pub w3_weight: CuteafdDeviceBuffer,
    pub w3_scale_mma: CuteafdDeviceBuffer,
    pub w2_weight: CuteafdDeviceBuffer,
    pub w2_scale_mma: CuteafdDeviceBuffer,
    pub gate: CuteafdDeviceBuffer,
    pub up: CuteafdDeviceBuffer,
    pub activated: CuteafdDeviceBuffer,
    pub output: CuteafdDeviceBuffer,
    pub alpha: CuteafdDeviceBuffer,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CuteafdCudaGraphCaptureInfo {
    pub graph: *mut c_void,
    pub graph_exec: *mut c_void,
    pub node_count: usize,
    pub kernel_node_count: usize,
    pub memcpy_node_count: usize,
    pub memset_node_count: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CuteafdBf16Summary {
    pub checksum: f64,
    pub values: u64,
    pub finite_values: u64,
    pub nonzero_values: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CuteafdRdmaDeviceInfo {
    pub rdma_enabled: c_int,
    pub device_count: c_int,
    pub first_device_openable: c_int,
    pub first_device_guid: u64,
    pub first_device_name: [c_char; 128],
    pub first_device_transport: [c_char; 64],
    pub status: [c_char; 128],
}

impl Default for CuteafdRdmaDeviceInfo {
    fn default() -> Self {
        Self {
            rdma_enabled: 0,
            device_count: 0,
            first_device_openable: 0,
            first_device_guid: 0,
            first_device_name: [0; 128],
            first_device_transport: [0; 64],
            status: [0; 128],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CuteafdRdmaHostBufferPlan {
    pub original_addr: usize,
    pub original_bytes: usize,
    pub alignment: usize,
    pub registered_addr: usize,
    pub prefix_bytes: usize,
    pub registered_span_bytes: usize,
    pub span_aligned: c_int,
    pub rdma_enabled: c_int,
}

impl Default for CuteafdRdmaHostBufferPlan {
    fn default() -> Self {
        Self {
            original_addr: 0,
            original_bytes: 0,
            alignment: 0,
            registered_addr: 0,
            prefix_bytes: 0,
            registered_span_bytes: 0,
            span_aligned: 0,
            rdma_enabled: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CuteafdRdmaRegisterProbe {
    pub bytes: usize,
    pub registered: c_int,
    pub lkey: u32,
    pub rkey: u32,
    pub device_name: [c_char; 128],
}

impl Default for CuteafdRdmaRegisterProbe {
    fn default() -> Self {
        Self {
            bytes: 0,
            registered: 0,
            lkey: 0,
            rkey: 0,
            device_name: [0; 128],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CuteafdRdmaRcQpProbe {
    pub rdma_enabled: c_int,
    pub created: c_int,
    pub port_num: u32,
    pub qp_num: u32,
    pub lid: u32,
    pub active_mtu: u32,
    pub requested_send_wr: u32,
    pub requested_recv_wr: u32,
    pub requested_max_sge: u32,
    pub actual_max_send_wr: u32,
    pub actual_max_recv_wr: u32,
    pub actual_max_send_sge: u32,
    pub actual_max_recv_sge: u32,
    pub actual_max_inline_data: u32,
    pub device_name: [c_char; 128],
    pub status: [c_char; 128],
}

impl Default for CuteafdRdmaRcQpProbe {
    fn default() -> Self {
        Self {
            rdma_enabled: 0,
            created: 0,
            port_num: 0,
            qp_num: 0,
            lid: 0,
            active_mtu: 0,
            requested_send_wr: 0,
            requested_recv_wr: 0,
            requested_max_sge: 0,
            actual_max_send_wr: 0,
            actual_max_recv_wr: 0,
            actual_max_send_sge: 0,
            actual_max_recv_sge: 0,
            actual_max_inline_data: 0,
            device_name: [0; 128],
            status: [0; 128],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CuteafdRdmaRcSendRecvProbe {
    pub rdma_enabled: c_int,
    pub completed: c_int,
    pub payload_matches: c_int,
    pub port_num: u32,
    pub bytes: usize,
    pub sender_qp_num: u32,
    pub receiver_qp_num: u32,
    pub send_completions: u32,
    pub recv_completions: u32,
    pub poll_iterations: u32,
    pub device_name: [c_char; 128],
    pub status: [c_char; 128],
}

impl Default for CuteafdRdmaRcSendRecvProbe {
    fn default() -> Self {
        Self {
            rdma_enabled: 0,
            completed: 0,
            payload_matches: 0,
            port_num: 0,
            bytes: 0,
            sender_qp_num: 0,
            receiver_qp_num: 0,
            send_completions: 0,
            recv_completions: 0,
            poll_iterations: 0,
            device_name: [0; 128],
            status: [0; 128],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CuteafdRdmaRcProtocolV2LoopbackProbe {
    pub rdma_enabled: c_int,
    pub completed: c_int,
    pub request_payload_matches: c_int,
    pub response_payload_matches: c_int,
    pub port_num: u32,
    pub request_bytes: usize,
    pub response_bytes: usize,
    pub client_qp_num: u32,
    pub server_qp_num: u32,
    pub send_completions: u32,
    pub recv_completions: u32,
    pub poll_iterations: u32,
    pub device_name: [c_char; 128],
    pub status: [c_char; 128],
}

impl Default for CuteafdRdmaRcProtocolV2LoopbackProbe {
    fn default() -> Self {
        Self {
            rdma_enabled: 0,
            completed: 0,
            request_payload_matches: 0,
            response_payload_matches: 0,
            port_num: 0,
            request_bytes: 0,
            response_bytes: 0,
            client_qp_num: 0,
            server_qp_num: 0,
            send_completions: 0,
            recv_completions: 0,
            poll_iterations: 0,
            device_name: [0; 128],
            status: [0; 128],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CuteafdRdmaRcEndpointInfo {
    pub rdma_enabled: c_int,
    pub handle: *mut c_void,
    pub port_num: u32,
    pub qp_num: u32,
    pub psn: u32,
    pub lid: u32,
    pub active_mtu: u32,
    pub send_frame_bytes: usize,
    pub recv_frame_bytes: usize,
    pub send_registered_span_bytes: usize,
    pub recv_registered_span_bytes: usize,
    pub max_send_wr: u32,
    pub max_recv_wr: u32,
    pub max_sge: u32,
    pub gid_hex: [c_char; 33],
    pub device_name: [c_char; 128],
    pub status: [c_char; 128],
}

impl Default for CuteafdRdmaRcEndpointInfo {
    fn default() -> Self {
        Self {
            rdma_enabled: 0,
            handle: std::ptr::null_mut(),
            port_num: 0,
            qp_num: 0,
            psn: 0,
            lid: 0,
            active_mtu: 0,
            send_frame_bytes: 0,
            recv_frame_bytes: 0,
            send_registered_span_bytes: 0,
            recv_registered_span_bytes: 0,
            max_send_wr: 0,
            max_recv_wr: 0,
            max_sge: 0,
            gid_hex: [0; 33],
            device_name: [0; 128],
            status: [0; 128],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CuteafdRdmaRcEndpointBufferView {
    pub host_ptr: *mut c_void,
    pub device_ptr: *mut c_void,
    pub bytes: usize,
    pub device_id: c_int,
    pub host_flags: u64,
}

impl Default for CuteafdRdmaRcEndpointBufferView {
    fn default() -> Self {
        Self {
            host_ptr: std::ptr::null_mut(),
            device_ptr: std::ptr::null_mut(),
            bytes: 0,
            device_id: -1,
            host_flags: CUTEAFD_HOST_BUFFER_FLAG_NONE,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CuteafdRdmaRcCompletionStats {
    pub expected_send_completions: u32,
    pub expected_recv_completions: u32,
    pub send_completions: u32,
    pub recv_completions: u32,
    pub poll_iterations: u32,
    pub status: [c_char; 128],
}

/// `cuteafd_rdma_gpu_landing_probe_t`: dma-buf GPU landing support and a
/// loopback measurement of landing in device vs pinned host memory.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CuteafdRdmaGpuLandingProbe {
    pub cuda_device: i32,
    pub dma_buf_supported: i32,
    pub gpudirect_rdma_supported: i32,
    pub writes_ordering: i32,
    pub registered: i32,
    pub gpu_gbps: f64,
    pub host_gbps: f64,
    pub device_name: [c_char; 64],
    pub status: [c_char; 256],
    pub can_flush_remote_writes: i32,
    pub flush_writes_options: i32,
    pub same_root_complex: i32,
    pub rdma_root_bus: [c_char; 32],
    pub gpu_root_bus: [c_char; 32],
}

impl Default for CuteafdRdmaGpuLandingProbe {
    fn default() -> Self {
        Self {
            cuda_device: -1,
            dma_buf_supported: 0,
            gpudirect_rdma_supported: 0,
            writes_ordering: -1,
            registered: 0,
            gpu_gbps: 0.0,
            host_gbps: 0.0,
            device_name: [0; 64],
            status: [0; 256],
            can_flush_remote_writes: 0,
            flush_writes_options: 0,
            same_root_complex: 0,
            rdma_root_bus: [0; 32],
            gpu_root_bus: [0; 32],
        }
    }
}

impl Default for CuteafdRdmaRcCompletionStats {
    fn default() -> Self {
        Self {
            expected_send_completions: 0,
            expected_recv_completions: 0,
            send_completions: 0,
            recv_completions: 0,
            poll_iterations: 0,
            status: [0; 128],
        }
    }
}

type VersionFn = unsafe extern "C" fn(out: *mut c_char, out_len: usize) -> CuteafdStatus;
type AllocHostBufferFn = unsafe extern "C" fn(bytes: usize, out: *mut CuteafdHostBuffer,
    kind: u32, owner: *const c_char) -> CuteafdStatus;
type CudaHostBufferDeviceAliasFn =
    unsafe extern "C" fn(host: CuteafdHostBuffer, out: *mut CuteafdDeviceBuffer) -> CuteafdStatus;
type FreeHostBufferFn = unsafe extern "C" fn(buf: *mut CuteafdHostBuffer) -> CuteafdStatus;
type AllocDeviceBufferFn = unsafe extern "C" fn(bytes: usize, out: *mut CuteafdDeviceBuffer,
    kind: u32, owner: *const c_char) -> CuteafdStatus;
type AllocManagedDeviceBufferFn = unsafe extern "C" fn(bytes: usize, out: *mut CuteafdDeviceBuffer,
    kind: u32, owner: *const c_char) -> CuteafdStatus;

/// The tag as the native allocators take it: kind integer plus a NUL-terminated owner.
fn native_tag(tag: memory_ledger::Tag) -> Result<(u32, CString)> {
    Ok((tag.kind.as_raw(), CString::new(tag.owner).context("allocation owner contains NUL")?))
}
type FreeDeviceBufferFn = unsafe extern "C" fn(buf: *mut CuteafdDeviceBuffer) -> CuteafdStatus;
type AllocCarveoutDeviceBufferFn = unsafe extern "C" fn(bytes: usize, fds: *const c_int, fd_bytes: *const usize,
    fd_count: usize, out: *mut CuteafdDeviceBuffer, out_tail_bytes: *mut usize, kind: u32, owner: *const c_char) -> CuteafdStatus;
/// `cuteafd_device_buffer_flags_t::CUTEAFD_DEVICE_BUFFER_FLAG_CARVEOUT`.
pub const DEVICE_BUFFER_FLAG_CARVEOUT: u64 = 8;
/// `cuteafd_device_buffer_flags_t::CUTEAFD_DEVICE_BUFFER_FLAG_VMM_ELASTIC`.
pub const DEVICE_BUFFER_FLAG_VMM_ELASTIC: u64 = 16;
type CudaStreamCreateFn = unsafe extern "C" fn(out: *mut *mut c_void) -> CuteafdStatus;
type CudaStreamDestroyFn = unsafe extern "C" fn(cuda_stream: *mut c_void) -> CuteafdStatus;
type CudaStreamSynchronizeFn = unsafe extern "C" fn(cuda_stream: *mut c_void) -> CuteafdStatus;
type CudaStreamQueryFn = unsafe extern "C" fn(cuda_stream: *mut c_void, ready: *mut i32) -> CuteafdStatus;
type CudaStreamWaitEventFn =
    unsafe extern "C" fn(cuda_stream: *mut c_void, cuda_event: *mut c_void) -> CuteafdStatus;
type CudaEventCreateFn = unsafe extern "C" fn(out: *mut *mut c_void) -> CuteafdStatus;
type CudaEventDestroyFn = unsafe extern "C" fn(cuda_event: *mut c_void) -> CuteafdStatus;
type CudaEventRecordFn =
    unsafe extern "C" fn(cuda_event: *mut c_void, cuda_stream: *mut c_void) -> CuteafdStatus;
type CudaEventSynchronizeFn = unsafe extern "C" fn(cuda_event: *mut c_void) -> CuteafdStatus;
type CudaEventQueryFn = unsafe extern "C" fn(cuda_event: *mut c_void, ready: *mut i32) -> CuteafdStatus;
type CudaStreamWaitValue32Fn = unsafe extern "C" fn(cuda_stream: *mut c_void, word: *const u32, value: u32) -> CuteafdStatus;
type CudaStreamWriteValue32Fn = unsafe extern "C" fn(cuda_stream: *mut c_void, word: *mut u32, value: u32) -> CuteafdStatus;
type CudaEventElapsedMsFn = unsafe extern "C" fn(
    start_event: *mut c_void,
    end_event: *mut c_void,
    out_ms: *mut f32,
) -> CuteafdStatus;
type CudaGraphBeginCaptureFn = unsafe extern "C" fn(cuda_stream: *mut c_void) -> CuteafdStatus;
type CudaGraphEndCaptureFn = unsafe extern "C" fn(
    cuda_stream: *mut c_void,
    out_cuda_graph_exec: *mut *mut c_void,
) -> CuteafdStatus;
type CudaGraphLaunchFn =
    unsafe extern "C" fn(cuda_graph_exec: *mut c_void, cuda_stream: *mut c_void) -> CuteafdStatus;
type CudaGraphExecDestroyFn = unsafe extern "C" fn(cuda_graph_exec: *mut c_void) -> CuteafdStatus;
type CopyH2DFn =
    unsafe extern "C" fn(dst: CuteafdDeviceBuffer, src: *const c_void, bytes: usize) -> CuteafdStatus;
type CopyD2HFn = unsafe extern "C" fn(
    dst: *mut c_void,
    src: CuteafdDeviceBuffer,
    bytes: usize,
    cuda_stream: *mut c_void,
) -> CuteafdStatus;
type CopyD2HQuiescentFn =
    unsafe extern "C" fn(dst: *mut c_void, src: CuteafdDeviceBuffer, bytes: usize) -> CuteafdStatus;
type CopyD2DFn = unsafe extern "C" fn(
    dst: CuteafdDeviceBuffer,
    src: CuteafdDeviceBuffer,
    bytes: usize,
) -> CuteafdStatus;
type CopyH2DAsyncFn = unsafe extern "C" fn(
    dst: CuteafdDeviceBuffer,
    src: *const c_void,
    bytes: usize,
    cuda_stream: *mut c_void,
) -> CuteafdStatus;
type CopyH2DBatchAsyncFn = unsafe extern "C" fn(
    dsts: *const CuteafdDeviceBuffer,
    srcs: *const *const c_void,
    bytes: *const usize,
    count: usize,
    cuda_stream: *mut c_void,
) -> CuteafdStatus;
type CopyH2D2DAsyncFn = unsafe extern "C" fn(
    dst: CuteafdDeviceBuffer,
    dst_pitch_bytes: usize,
    src: *const c_void,
    src_pitch_bytes: usize,
    width_bytes: usize,
    rows: usize,
    cuda_stream: *mut c_void,
) -> CuteafdStatus;
type CopyD2HAsyncFn = unsafe extern "C" fn(
    dst: *mut c_void,
    src: CuteafdDeviceBuffer,
    bytes: usize,
    cuda_stream: *mut c_void,
) -> CuteafdStatus;
type CopyD2DAsyncFn = unsafe extern "C" fn(
    dst: CuteafdDeviceBuffer,
    src: CuteafdDeviceBuffer,
    bytes: usize,
    cuda_stream: *mut c_void,
) -> CuteafdStatus;
type LastErrorFn = unsafe extern "C" fn(out: *mut c_char, out_len: usize) -> CuteafdStatus;
type NcclCommDestroyFn = unsafe extern "C" fn(handle: *mut c_void) -> CuteafdStatus;
type CudaRmsNormBf16AsyncFn = unsafe extern "C" fn(
    x: *const u16,
    weight: *const u16,
    out: *mut u16,
    rows: c_int,
    hidden: c_int,
    eps: f32,
    cuda_stream: *mut c_void,
) -> CuteafdStatus;
type CudaDs4RmsNormBf16RneAsyncFn = CudaRmsNormBf16AsyncFn;

type CudaNvfp4SwizzleScaleAsyncFn = unsafe extern "C" fn(
    CuteafdDeviceBuffer,
    CuteafdDeviceBuffer,
    usize,
    usize,
    *mut c_void,
) -> CuteafdStatus;
type CudaNvfp4PadExpertAsyncFn = unsafe extern "C" fn(
    *const CuteafdDeviceBuffer,
    *const CuteafdDeviceBuffer,
    usize,
    usize,
    *mut c_void,
) -> CuteafdStatus;
type CudaZeroBytesFn = unsafe extern "C" fn(dst: *mut c_void, bytes: usize) -> CuteafdStatus;
type CudaZeroBytesAsyncFn =
    unsafe extern "C" fn(dst: *mut c_void, bytes: usize, cuda_stream: *mut c_void) -> CuteafdStatus;
type CudaF32ToBf16Fn =
    unsafe extern "C" fn(src: *const f32, dst: *mut u16, count: usize) -> CuteafdStatus;
type CudaF32ToBf16AsyncFn = unsafe extern "C" fn(
    src: *const f32,
    dst: *mut u16,
    count: usize,
    cuda_stream: *mut c_void,
) -> CuteafdStatus;
type CudaAccumulateBf16ToF32AsyncFn =
    unsafe extern "C" fn(*const u16, *mut f32, usize, *mut c_void) -> CuteafdStatus;
type CudaGatherRowsF32ToFp8E4m3RowScaledAsyncFn = unsafe extern "C" fn(
    src: *const f32,
    row_indices: *const u32,
    dst: *mut u8,
    rows: usize,
    row_width: usize,
    dst_row_stride_bytes: usize,
    cuda_stream: *mut c_void,
) -> CuteafdStatus;
type CudaGatherRowsF32ToNvfp4E2m1Fp8E4m3AsyncFn = unsafe extern "C" fn(
    src: *const f32,
    row_indices: *const u32,
    dst: *mut u8,
    rows: usize,
    row_width: usize,
    dst_row_stride_bytes: usize,
    cuda_stream: *mut c_void,
) -> CuteafdStatus;
type CudaReduceRouteShardsToF32AsyncFn = unsafe extern "C" fn(
    buffers: *const CuteafdRouteShardReductionBuffers,
    rows: usize,
    row_width: usize,
    peer_row_stride_bytes: usize,
    local_dtype: u32,
    peer_dtype: u32,
    peer_count: u32,
    cuda_stream: *mut c_void,
) -> CuteafdStatus;
type CudaEmbeddingLookupBf16AsyncFn = unsafe extern "C" fn(
    embedding: *const u16,
    token_ids: *const u32,
    out: *mut u16,
    rows: usize,
    vocab: usize,
    hidden: usize,
    cuda_stream: *mut c_void,
) -> CuteafdStatus;
/// K1 entry points of the v4.1 GPU target-sampler
/// (`native/shared/cuda/sampling_gpu.h`).
type CudaV41TargetSampleFn = unsafe extern "C" fn(
    logits: *const f32,
    rows: usize,
    vocab: usize,
    logits_stride: usize,
    params: *const CuteafdV41SamplerRow,
    mask_words: *const u32,
    mask_words_per_row: usize,
    out_indices: *mut u32,
    out_status: *mut u32,
    out_status_detail: *mut u32,
    out_scores: *mut f32,
    out_total: *mut f32,
    out_nucleus_count: *mut u32,
    scratch: *mut c_void,
) -> CuteafdStatus;
type CudaV41TargetSampleAsyncFn = unsafe extern "C" fn(
    logits: *const f32,
    rows: usize,
    vocab: usize,
    logits_stride: usize,
    params: *const CuteafdV41SamplerRow,
    mask_words: *const u32,
    mask_words_per_row: usize,
    out_indices: *mut u32,
    out_status: *mut u32,
    out_status_detail: *mut u32,
    out_scores: *mut f32,
    out_total: *mut f32,
    out_nucleus_count: *mut u32,
    scratch: *mut c_void,
    cuda_stream: *mut c_void,
) -> CuteafdStatus;
/// Chunk-3a K3/K4 entry points of the v4.1 GPU target-sampler
/// (`native/shared/cuda/sampling_gpu.h`). They read K1's `scratch` and
/// materialize the retained set in CPU rank order into the rank-order arena.
type CudaV41TopkSelectFn = unsafe extern "C" fn(
    logits: *const f32,
    rows: usize,
    vocab: usize,
    logits_stride: usize,
    params: *const CuteafdV41SamplerRow,
    mask_words: *const u32,
    mask_words_per_row: usize,
    rank_order_ids: *mut u32,
    rank_order_scratch: *mut u64,
    rank_order_capacity: usize,
    out_retained_count: *mut u32,
    out_pivot_passes: *mut u32,
    scratch: *mut c_void,
) -> CuteafdStatus;
type CudaV41TopkSelectAsyncFn = unsafe extern "C" fn(
    logits: *const f32,
    rows: usize,
    vocab: usize,
    logits_stride: usize,
    params: *const CuteafdV41SamplerRow,
    mask_words: *const u32,
    mask_words_per_row: usize,
    rank_order_ids: *mut u32,
    rank_order_scratch: *mut u64,
    rank_order_capacity: usize,
    out_retained_count: *mut u32,
    out_pivot_passes: *mut u32,
    scratch: *mut c_void,
    cuda_stream: *mut c_void,
) -> CuteafdStatus;
/// Chunk-3b K5 nucleus/draw entry point (`cuteafd_cuda_v41_nucleus`).
type CudaV41NucleusFn = unsafe extern "C" fn(
    logits: *const f32,
    rows: usize,
    vocab: usize,
    logits_stride: usize,
    params: *const CuteafdV41SamplerRow,
    mask_words: *const u32,
    mask_words_per_row: usize,
    rank_order_ids: *const u32,
    rank_order_capacity: usize,
    rank_retained_count: *const u32,
    out_indices: *mut u32,
    out_status: *mut u32,
    out_total: *mut f32,
    out_nucleus_count: *mut u32,
    scratch: *mut c_void,
) -> CuteafdStatus;
type CudaV41NucleusAsyncFn = unsafe extern "C" fn(
    logits: *const f32,
    rows: usize,
    vocab: usize,
    logits_stride: usize,
    params: *const CuteafdV41SamplerRow,
    mask_words: *const u32,
    mask_words_per_row: usize,
    rank_order_ids: *const u32,
    rank_order_capacity: usize,
    rank_retained_count: *const u32,
    out_indices: *mut u32,
    out_status: *mut u32,
    out_total: *mut f32,
    out_nucleus_count: *mut u32,
    scratch: *mut c_void,
    cuda_stream: *mut c_void,
) -> CuteafdStatus;
type CudaLogitsArgmaxF32AsyncFn = unsafe extern "C" fn(
    logits: *const f32,
    out_indices: *mut u32,
    out_scores: *mut f32,
    rows: usize,
    vocab: usize,
    cuda_stream: *mut c_void,
) -> CuteafdStatus;
type RdmaDeviceInfoFn = unsafe extern "C" fn(out: *mut CuteafdRdmaDeviceInfo) -> CuteafdStatus;
type RdmaPlanHostBufferRegistrationFn = unsafe extern "C" fn(
    ptr: *const c_void,
    bytes: usize,
    alignment: usize,
    out: *mut CuteafdRdmaHostBufferPlan,
) -> CuteafdStatus;
type RdmaRegisterHostBufferProbeFn = unsafe extern "C" fn(
    ptr: *mut c_void,
    bytes: usize,
    out: *mut CuteafdRdmaRegisterProbe,
) -> CuteafdStatus;
type RdmaCreateRcQpProbeFn = unsafe extern "C" fn(
    port_num: u32,
    send_wr: u32,
    recv_wr: u32,
    max_sge: u32,
    out: *mut CuteafdRdmaRcQpProbe,
) -> CuteafdStatus;
type RdmaRcSendRecvLoopbackProbeFn = unsafe extern "C" fn(
    device_name: *const c_char,
    port_num: u32,
    gid_index: u32,
    bytes: usize,
    out: *mut CuteafdRdmaRcSendRecvProbe,
) -> CuteafdStatus;
type RdmaRcProtocolV2LoopbackProbeFn = unsafe extern "C" fn(
    device_name: *const c_char,
    port_num: u32,
    gid_index: u32,
    request_frame: *const c_void,
    request_bytes: usize,
    response_frame: *const c_void,
    response_bytes: usize,
    out: *mut CuteafdRdmaRcProtocolV2LoopbackProbe,
) -> CuteafdStatus;
type RdmaRcEndpointCreateOnGidWithBufferFlagsFn = unsafe extern "C" fn(
    device_name: *const c_char,
    port_num: u32,
    gid_index: u32,
    local_psn: u32,
    send_frame_bytes: usize,
    recv_frame_bytes: usize,
    send_registered_span_bytes: usize,
    recv_registered_span_bytes: usize,
    max_send_wr: u32,
    max_recv_wr: u32,
    max_sge: u32,
    host_buffer_flags: u64,
    out: *mut CuteafdRdmaRcEndpointInfo,
) -> CuteafdStatus;
type RdmaRcEndpointBufferViewFn = unsafe extern "C" fn(
    handle: *mut c_void,
    receive_buffer: c_int,
    out: *mut CuteafdRdmaRcEndpointBufferView,
) -> CuteafdStatus;
type RdmaRcEndpointConnectFn = unsafe extern "C" fn(
    handle: *mut c_void,
    remote_qp_num: u32,
    remote_psn: u32,
    remote_lid: u32,
    remote_gid_hex: *const c_char,
) -> CuteafdStatus;
type RdmaRcEndpointPostRecvFn =
    unsafe extern "C" fn(handle: *mut c_void, bytes: usize, wr_id: u64) -> CuteafdStatus;
type RdmaRcEndpointPostRecvAtFn = unsafe extern "C" fn(
    handle: *mut c_void,
    offset_bytes: usize,
    bytes: usize,
    wr_id: u64,
) -> CuteafdStatus;
type RdmaRcEndpointPostRecvLandingAtFn = unsafe extern "C" fn(
    handle: *mut c_void,
    offset_bytes: usize,
    bytes: usize,
    wr_id: u64,
    landing_offset: usize,
    landing_bytes: usize,
) -> CuteafdStatus;
type RdmaRcEndpointSetRecvLandingFn = unsafe extern "C" fn(
    handle: *mut c_void,
    device_ptr: *mut c_void,
    bytes: usize,
    header_bytes: usize,
    slot_bytes: usize,
) -> CuteafdStatus;
type RdmaGpuLandingProbeFn = unsafe extern "C" fn(
    device_name: *const c_char,
    port_num: u32,
    gid_index: u32,
    bytes: usize,
    iterations: u32,
    out: *mut CuteafdRdmaGpuLandingProbe,
) -> CuteafdStatus;
type RdmaRcEndpointPostSendAtFn = unsafe extern "C" fn(
    handle: *mut c_void,
    offset_bytes: usize,
    bytes: usize,
    wr_id: u64,
) -> CuteafdStatus;
type RdmaRcEndpointSendFn = unsafe extern "C" fn(
    handle: *mut c_void,
    frame: *const c_void,
    bytes: usize,
    wr_id: u64,
) -> CuteafdStatus;
type RdmaRcEndpointSendAtFn = unsafe extern "C" fn(
    handle: *mut c_void,
    frame: *const c_void,
    offset_bytes: usize,
    bytes: usize,
    wr_id: u64,
) -> CuteafdStatus;
type RdmaRcEndpointSendPartsAtFn = unsafe extern "C" fn(
    handle: *mut c_void,
    prefix: *const c_void,
    prefix_bytes: usize,
    payload: *const c_void,
    payload_bytes: usize,
    offset_bytes: usize,
    wr_id: u64,
) -> CuteafdStatus;
type RdmaRcEndpointPollFn = unsafe extern "C" fn(
    handle: *mut c_void,
    expected_send_completions: u32,
    expected_recv_completions: u32,
    max_poll_iterations: u32,
    out: *mut CuteafdRdmaRcCompletionStats,
) -> CuteafdStatus;
type RdmaRcEndpointPollWithTimeoutFn = unsafe extern "C" fn(
    handle: *mut c_void,
    expected_send_completions: u32,
    expected_recv_completions: u32,
    max_poll_iterations: u32,
    active_event_poll_timeout_ms: u32,
    out: *mut CuteafdRdmaRcCompletionStats,
) -> CuteafdStatus;
type RdmaRcEndpointTryPollFn = unsafe extern "C" fn(
    handle: *mut c_void,
    max_send_completions: u32,
    max_recv_completions: u32,
    out: *mut CuteafdRdmaRcCompletionStats,
) -> CuteafdStatus;
type RdmaRcEndpointCopyRecvFn = unsafe extern "C" fn(
    handle: *mut c_void,
    out: *mut c_void,
    out_bytes: usize,
    bytes: usize,
) -> CuteafdStatus;
type RdmaRcEndpointCopyRecvAtFn = unsafe extern "C" fn(
    handle: *mut c_void,
    out: *mut c_void,
    out_bytes: usize,
    offset_bytes: usize,
    bytes: usize,
) -> CuteafdStatus;
type RdmaRcEndpointDestroyFn = unsafe extern "C" fn(handle: *mut c_void) -> CuteafdStatus;

type XGrammarCompilerCreateFn = unsafe extern "C" fn(
    tokenizer_json_path: *const c_char,
    vocab_size: usize,
    stop_token_ids: *const i32,
    stop_token_count: usize,
    out_compiler: *mut *mut c_void,
    error: *mut c_char,
    error_bytes: usize,
) -> CuteafdStatus;
type XGrammarCompilerDestroyFn = unsafe extern "C" fn(compiler: *mut c_void) -> CuteafdStatus;
type XGrammarCompileFn = unsafe extern "C" fn(
    compiler: *mut c_void,
    kind: c_int,
    grammar_json: *const c_char,
    strict: c_int,
    out_grammar: *mut *mut c_void,
    error: *mut c_char,
    error_bytes: usize,
) -> CuteafdStatus;
type XGrammarGrammarDestroyFn = unsafe extern "C" fn(grammar: *mut c_void) -> CuteafdStatus;
type XGrammarMatcherCreateFn = unsafe extern "C" fn(
    grammar: *const c_void,
    out_matcher: *mut *mut c_void,
    error: *mut c_char,
    error_bytes: usize,
) -> CuteafdStatus;
type XGrammarMatcherForkFn = unsafe extern "C" fn(
    matcher: *const c_void,
    out_matcher: *mut *mut c_void,
    error: *mut c_char,
    error_bytes: usize,
) -> CuteafdStatus;
type XGrammarMatcherDestroyFn = unsafe extern "C" fn(matcher: *mut c_void) -> CuteafdStatus;
type XGrammarMatcherFillBitmaskFn = unsafe extern "C" fn(
    matcher: *mut c_void,
    bitmask: *mut u32,
    bitmask_words: usize,
    out_needs_mask: *mut c_int,
    error: *mut c_char,
    error_bytes: usize,
) -> CuteafdStatus;
type XGrammarMatcherAcceptTokenFn = unsafe extern "C" fn(
    matcher: *mut c_void,
    token_id: u32,
    out_accepted: *mut c_int,
    error: *mut c_char,
    error_bytes: usize,
) -> CuteafdStatus;
type XGrammarMatcherRollbackFn = unsafe extern "C" fn(
    matcher: *mut c_void,
    num_tokens: usize,
    error: *mut c_char,
    error_bytes: usize,
) -> CuteafdStatus;
type XGrammarMatcherIsCompletedFn = unsafe extern "C" fn(
    matcher: *const c_void,
    out_completed: *mut c_int,
    error: *mut c_char,
    error_bytes: usize,
) -> CuteafdStatus;

// Each private accessor binds one export to one ABI and caches failures as well as
// pointers. No accessor or raw pointer escapes the NativeLibrary owner; its module
// remains loaded through all calls and staging teardown (or is quarantined).
macro_rules! native_symbols {
    ($($name:ident: $ty:ty,)*) => {
        #[derive(Default)]
        struct NativeSymbols {
            $($name: OnceLock<std::result::Result<$ty, Arc<libloading::Error>>>,)*
        }

        impl NativeLibrary {
            $(fn $name(&self) -> Result<$ty> {
                self.symbols.$name.get_or_init(|| {
                    // SAFETY: each export below declares its native C ABI. The
                    // pointer is private and used only while self owns the DSO.
                    unsafe { self.lib.get::<$ty>(stringify!($name).as_bytes()) }
                        .map(|symbol| *symbol).map_err(Arc::new)
                }).as_ref().copied().map_err(|error| anyhow::Error::new(error.clone()))
            })*
        }
    };
}

/// Carveout range base -> its tail's ledger address (rows are keyed by pointer).
static CARVEOUT_TAILS: Mutex<std::collections::BTreeMap<usize, Option<usize>>> =
    Mutex::new(std::collections::BTreeMap::new());

native_symbols! {
    cuteafd_xgrammar_compile: XGrammarCompileFn,
    cuteafd_xgrammar_matcher_create: XGrammarMatcherCreateFn,
    cuteafd_xgrammar_matcher_fork: XGrammarMatcherForkFn,
    cuteafd_xgrammar_matcher_fill_bitmask: XGrammarMatcherFillBitmaskFn,
    cuteafd_xgrammar_matcher_accept_token: XGrammarMatcherAcceptTokenFn,
    cuteafd_xgrammar_matcher_rollback: XGrammarMatcherRollbackFn,
    cuteafd_xgrammar_matcher_is_completed: XGrammarMatcherIsCompletedFn,
    cuteafd_native_version: VersionFn,
    cuteafd_alloc_host_buffer: AllocHostBufferFn,
    cuteafd_cuda_host_buffer_device_alias: CudaHostBufferDeviceAliasFn,
    cuteafd_free_host_buffer: FreeHostBufferFn,
    cuteafd_cuda_memory_info: unsafe extern "C" fn(*mut usize, *mut usize) -> CuteafdStatus,
    cuteafd_cuda_get_device: unsafe extern "C" fn(*mut i32) -> CuteafdStatus,
    cuteafd_cuda_stream_device: unsafe extern "C" fn(*mut c_void, *mut i32) -> CuteafdStatus,
    cuteafd_cuda_set_device: unsafe extern "C" fn(i32) -> CuteafdStatus,
    cuteafd_cuda_enable_peer: unsafe extern "C" fn(i32) -> CuteafdStatus,
    cuteafd_copy_peer_async: unsafe extern "C" fn(CuteafdDeviceBuffer, CuteafdDeviceBuffer, usize, *mut c_void) -> CuteafdStatus,
    cuteafd_copy_device_rows_async: unsafe extern "C" fn(CuteafdDeviceBuffer, CuteafdDeviceBuffer, usize, usize, usize, usize, *mut c_void) -> CuteafdStatus,
    cuteafd_cuda_dmabuf_allocation_granularity: unsafe extern "C" fn(*mut usize) -> CuteafdStatus,
    cuteafd_alloc_device_buffer: AllocDeviceBufferFn,
    cuteafd_alloc_managed_device_buffer: AllocManagedDeviceBufferFn,
    cuteafd_free_device_buffer: FreeDeviceBufferFn,
    cuteafd_alloc_carveout_device_buffer: AllocCarveoutDeviceBufferFn,
    cuteafd_cuda_stream_create: CudaStreamCreateFn,
    cuteafd_cuda_stream_destroy: CudaStreamDestroyFn,
    cuteafd_cuda_stream_synchronize: CudaStreamSynchronizeFn,
    cuteafd_cuda_stream_query: CudaStreamQueryFn,
    cuteafd_cuda_event_query: CudaEventQueryFn,
    cuteafd_cuda_stream_wait_value32: CudaStreamWaitValue32Fn,
    cuteafd_cuda_stream_write_value32: CudaStreamWriteValue32Fn,
    cuteafd_cuda_stream_wait_event: CudaStreamWaitEventFn,
    cuteafd_cuda_event_create: CudaEventCreateFn,
    cuteafd_cuda_event_create_ordering: CudaEventCreateFn,
    cuteafd_cuda_event_create_blocking: CudaEventCreateFn,
    cuteafd_cuda_event_destroy: CudaEventDestroyFn,
    cuteafd_cuda_event_record: CudaEventRecordFn,
    cuteafd_cuda_event_record_external: CudaEventRecordFn,
    cuteafd_cuda_event_synchronize: CudaEventSynchronizeFn,
    cuteafd_cuda_event_elapsed_ms: CudaEventElapsedMsFn,
    cuteafd_cuda_graph_census_begin: unsafe extern "C" fn(*mut c_void, *const std::ffi::c_char, u64, i32, i32, *mut *mut c_void) -> CuteafdStatus,
    cuteafd_cuda_graph_census_end: unsafe extern "C" fn(*mut c_void) -> CuteafdStatus,
    cuteafd_nvtx_range_push: unsafe extern "C" fn(*const std::ffi::c_char) -> CuteafdStatus,
    cuteafd_nvtx_range_pop: unsafe extern "C" fn() -> CuteafdStatus,
    cuteafd_cuda_graph_begin_capture: CudaGraphBeginCaptureFn,
    cuteafd_cuda_graph_end_capture: CudaGraphEndCaptureFn,
    cuteafd_cuda_graph_end_capture_topology: unsafe extern "C" fn(*mut c_void, *mut *mut c_void, *mut usize, *mut usize, *mut i32) -> CuteafdStatus,
    cuteafd_cuda_graph_launch: CudaGraphLaunchFn,
    cuteafd_cuda_graph_exec_destroy: CudaGraphExecDestroyFn,
    cuteafd_copy_h2d: CopyH2DFn,
    cuteafd_copy_h2d_async: CopyH2DAsyncFn,
    cuteafd_copy_h2d_batch_async: CopyH2DBatchAsyncFn,
    cuteafd_copy_h2d_2d_async: CopyH2D2DAsyncFn,
    cuteafd_copy_d2h: CopyD2HFn,
    cuteafd_copy_d2h_quiescent: CopyD2HQuiescentFn,
    cuteafd_copy_d2d: CopyD2DFn,
    cuteafd_copy_d2h_async: CopyD2HAsyncFn,
    cuteafd_copy_d2d_2d_async: unsafe extern "C" fn(CuteafdDeviceBuffer, usize, CuteafdDeviceBuffer, usize, usize, usize, *mut c_void) -> CuteafdStatus,
    cuteafd_copy_d2d_async: CopyD2DAsyncFn,
    cuteafd_zero_pitched_async: unsafe extern "C" fn(*mut c_void, u64, u64, u64, u64, *mut c_void) -> i32,
    cuteafd_sm_copy_regions: unsafe extern "C" fn(*const *mut c_void, *const *const c_void, *const u64, u32, *mut c_void) -> i32,
    cuteafd_load_narrow_f32_bf16: shared::device_ops::NarrowFn,
    cuteafd_bf16_f32_add_async: shared::device_ops::Bf16F32AddFn,
    cuteafd_cuda_kv_cache_write_blocks_async: unsafe extern "C" fn(*const u8, *mut u8, *const u64, *const u64, *const u64, usize, *mut c_void) -> CuteafdStatus,
    cuteafd_cuda_engram_dequant_bf16_async: unsafe extern "C" fn(*const u8, *const u8, *mut u16, i32, *mut c_void) -> CuteafdStatus,
    cuteafd_cuda_engram_nvfp4_dequant_bf16_async: unsafe extern "C" fn(*const u8, *const u8, f32, *mut u16, i32, *mut c_void) -> CuteafdStatus,
    cuteafd_cuda_engram_int8row_dequant_bf16_async: unsafe extern "C" fn(*const u8, *const u16, *const u8, *mut u16, i32, *mut c_void) -> CuteafdStatus,
    cuteafd_cuda_engram_fq6_dequant_bf16_async: unsafe extern "C" fn(*const u32, *const u16, f32, *const u8, *mut u16, i32, *mut c_void) -> CuteafdStatus,
    cuteafd_cuda_engram_gate_bf16_async: unsafe extern "C" fn(*const u16, *const u16, *const u16, *const u16, *const u8, *mut u16, i32, *mut c_void) -> CuteafdStatus,
    cuteafd_cuda_ds4_rmsnorm_bf16_rne_async: CudaDs4RmsNormBf16RneAsyncFn,
    cuteafd_cuda_nvfp4_pad_expert_async: CudaNvfp4PadExpertAsyncFn,
    cuteafd_cuda_nvfp4_swizzle_scale_async: CudaNvfp4SwizzleScaleAsyncFn,
    cuteafd_cuda_zero_bytes: CudaZeroBytesFn,
    cuteafd_cuda_zero_bytes_async: CudaZeroBytesAsyncFn,
    cuteafd_cuda_accumulate_bf16_to_f32_async: CudaAccumulateBf16ToF32AsyncFn,
    cuteafd_cuda_f32_to_bf16: CudaF32ToBf16Fn,
    cuteafd_cuda_f32_to_bf16_async: CudaF32ToBf16AsyncFn,
    cuteafd_cuda_gather_rows_f32_to_fp8_e4m3_row_scaled_async: CudaGatherRowsF32ToFp8E4m3RowScaledAsyncFn,
    cuteafd_cuda_gather_rows_f32_to_nvfp4_e2m1_fp8_e4m3_async: CudaGatherRowsF32ToNvfp4E2m1Fp8E4m3AsyncFn,
    cuteafd_cuda_reduce_route_shards_to_f32_async: CudaReduceRouteShardsToF32AsyncFn,
    cuteafd_cuda_embedding_lookup_bf16_async: CudaEmbeddingLookupBf16AsyncFn,
    cuteafd_cuda_v41_target_sample_async: CudaV41TargetSampleAsyncFn,
    cuteafd_cuda_v41_target_sample: CudaV41TargetSampleFn,
    cuteafd_cuda_v41_topk_select_async: CudaV41TopkSelectAsyncFn,
    cuteafd_cuda_v41_topk_select: CudaV41TopkSelectFn,
    cuteafd_cuda_v41_nucleus_async: CudaV41NucleusAsyncFn,
    cuteafd_cuda_v41_nucleus: CudaV41NucleusFn,
    cuteafd_cuda_logits_argmax_checked_f32_async: CudaLogitsArgmaxF32AsyncFn,
    cuteafd_rdma_device_info: RdmaDeviceInfoFn,
    cuteafd_rdma_plan_host_buffer_registration: RdmaPlanHostBufferRegistrationFn,
    cuteafd_rdma_register_host_buffer_probe: RdmaRegisterHostBufferProbeFn,
    cuteafd_rdma_create_rc_qp_probe: RdmaCreateRcQpProbeFn,
    cuteafd_rdma_rc_send_recv_loopback_probe: RdmaRcSendRecvLoopbackProbeFn,
    cuteafd_rdma_rc_protocol_v2_loopback_probe: RdmaRcProtocolV2LoopbackProbeFn,
    cuteafd_rdma_rc_endpoint_create_on_gid_with_buffer_flags: RdmaRcEndpointCreateOnGidWithBufferFlagsFn,
    cuteafd_rdma_rc_endpoint_buffer_view: RdmaRcEndpointBufferViewFn,
    cuteafd_rdma_rc_endpoint_connect: RdmaRcEndpointConnectFn,
    cuteafd_rdma_rc_endpoint_connect_flow_label: unsafe extern "C" fn(*mut c_void, u32, u32, u32, *const c_char, u32) -> CuteafdStatus,
    cuteafd_rdma_rc_endpoint_expose_send_read: unsafe extern "C" fn(*mut c_void, usize, *mut u64, *mut u32) -> CuteafdStatus,
    cuteafd_rdma_rc_endpoint_read_wait: unsafe extern "C" fn(*mut c_void, usize, usize, u64, u32, u32) -> CuteafdStatus,
    cuteafd_rdma_rc_endpoint_post_recv: RdmaRcEndpointPostRecvFn,
    cuteafd_rdma_rc_endpoint_post_recv_at: RdmaRcEndpointPostRecvAtFn,
    cuteafd_rdma_rc_endpoint_set_recv_landing: RdmaRcEndpointSetRecvLandingFn,
    cuteafd_rdma_rc_endpoint_post_recv_landing_at: RdmaRcEndpointPostRecvLandingAtFn,
    cuteafd_rdma_gpu_landing_probe: RdmaGpuLandingProbeFn,
    cuteafd_rdma_rc_endpoint_post_send_at: RdmaRcEndpointPostSendAtFn,
    cuteafd_rdma_rc_endpoint_send: RdmaRcEndpointSendFn,
    cuteafd_rdma_rc_endpoint_send_at: RdmaRcEndpointSendAtFn,
    cuteafd_rdma_rc_endpoint_send_parts_at: RdmaRcEndpointSendPartsAtFn,
    cuteafd_rdma_rc_endpoint_poll: RdmaRcEndpointPollFn,
    cuteafd_rdma_rc_endpoint_copy_recv: RdmaRcEndpointCopyRecvFn,
    cuteafd_rdma_rc_endpoint_copy_recv_at: RdmaRcEndpointCopyRecvAtFn,
    cuteafd_rdma_rc_endpoint_register_device_region: unsafe extern "C" fn(*mut c_void, *mut c_void, usize, *mut u32) -> CuteafdStatus,
    cuteafd_rdma_rc_endpoint_register_region: unsafe extern "C" fn(*mut c_void, *mut c_void, usize, *mut u32) -> CuteafdStatus,
    cuteafd_rdma_rc_endpoint_post_send_slot_region: unsafe extern "C" fn(*mut c_void, usize, usize, u32, usize, usize, u64) -> CuteafdStatus,
    cuteafd_rdma_rc_endpoint_destroy: RdmaRcEndpointDestroyFn,
    cuteafd_rdma_rc_endpoint_quiesce: RdmaRcEndpointDestroyFn,
    cuteafd_remote_arena_open: unsafe extern "C" fn(*const c_char, u32, u32, *mut shared::remote_arena::CuteafdRemoteArenaCaps, *mut *mut c_void) -> CuteafdStatus,
    cuteafd_remote_arena_register_host: unsafe extern "C" fn(*mut c_void, *mut c_void, usize, u32, c_int, *mut u32, *mut u32, *mut u32) -> CuteafdStatus,
    cuteafd_remote_arena_register_device: unsafe extern "C" fn(*mut c_void, *mut c_void, usize, c_int, *mut u32, *mut u32) -> CuteafdStatus,
    cuteafd_remote_arena_deregister: unsafe extern "C" fn(*mut c_void, u32) -> CuteafdStatus,
    cuteafd_remote_arena_create_set: unsafe extern "C" fn(*mut c_void, u32, u32, u32, *mut *mut c_void, *mut shared::remote_arena::CuteafdRemoteArenaQp) -> CuteafdStatus,
    cuteafd_remote_arena_connect: unsafe extern "C" fn(*mut c_void, u32, *const shared::remote_arena::CuteafdRemoteArenaQp, u32) -> CuteafdStatus,
    cuteafd_remote_arena_post: unsafe extern "C" fn(*mut c_void, u32, u32, *const shared::remote_arena::CuteafdRemoteArenaOp, u32, *mut u32) -> CuteafdStatus,
    cuteafd_remote_arena_poll: unsafe extern "C" fn(*mut c_void, *mut shared::remote_arena::CuteafdRemoteArenaWc, u32, *mut u32) -> CuteafdStatus,
    cuteafd_remote_arena_drain_qp: unsafe extern "C" fn(*mut c_void, u32, u64) -> CuteafdStatus,
    cuteafd_remote_arena_destroy_set: unsafe extern "C" fn(*mut c_void) -> CuteafdStatus,
    cuteafd_remote_arena_close: unsafe extern "C" fn(*mut c_void) -> CuteafdStatus,
    cuteafd_last_error: LastErrorFn,
    cuteafd_cuda_device_synchronize: unsafe extern "C" fn() -> i32,
    cuteafd_cuda_device_info: unsafe extern "C" fn(i32, *mut CuteafdCudaDeviceInfo) -> CuteafdStatus,
    cuteafd_xgrammar_compiler_destroy: XGrammarCompilerDestroyFn,
    cuteafd_xgrammar_grammar_destroy: XGrammarGrammarDestroyFn,
    cuteafd_xgrammar_matcher_destroy: XGrammarMatcherDestroyFn,
    cuteafd_nccl_comm_destroy: NcclCommDestroyFn,
    cuteafd_rdma_rc_endpoint_poll_with_timeout: RdmaRcEndpointPollWithTimeoutFn,
    cuteafd_xgrammar_compiler_create: XGrammarCompilerCreateFn,
    cuteafd_xgrammar_compiler_create_json: XGrammarCompilerCreateFn,
    cuteafd_peer_wait_timeout: unsafe extern "C" fn(*mut u32, *mut u32, *mut u64) -> i32,
}

/// Lifetime-pinned physical memory reader for cache policy owners without a library borrow.
pub struct PhysicalMemoryQuery {
    _module: Arc<Library>,
    get_device: unsafe extern "C" fn(*mut i32) -> CuteafdStatus,
    set_device: unsafe extern "C" fn(i32) -> CuteafdStatus,
    memory_info: unsafe extern "C" fn(*mut usize, *mut usize) -> CuteafdStatus,
}

impl PhysicalMemoryQuery {
    pub fn sample(&self, device: i32) -> Result<(usize, usize)> {
        fn checked(context: &str, status: CuteafdStatus) -> Result<()> {
            if status == CUTEAFD_STATUS_OK { return Ok(()) }
            Err(anyhow::Error::new(NativeStatusError { context: context.into(), status,
                detail: "physical memory query failed".into() }))
        }
        let mut previous = -1;
        // SAFETY: the module pins these function pointers and previous is writable.
        checked("memory query get device", unsafe { (self.get_device)(&mut previous) })?;
        // SAFETY: CUDA ordinals are validated by the runtime.
        checked("memory query set device", unsafe { (self.set_device)(device) })?;
        struct Restore<'a> { query: &'a PhysicalMemoryQuery, previous: i32, armed: bool }
        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                // SAFETY: query pins the setter and previous came from the runtime.
                if self.armed {
                    let status = unsafe { (self.query.set_device)(self.previous) };
                    if status != CUTEAFD_STATUS_OK { tracing::error!(status, "restoring memory query device"); }
                }
            }
        }
        let mut restore = Restore { query: self, previous, armed: previous != device };
        let (mut free, mut total) = (0, 0);
        // SAFETY: the module pins the query; both outputs are writable.
        let result = checked("physical memory query", unsafe { (self.memory_info)(&mut free, &mut total) });
        if restore.armed {
            // SAFETY: previous is the runtime's ordinal and the module remains pinned.
            checked("memory query restore device", unsafe { (self.set_device)(previous) })?;
            restore.armed = false;
        }
        result?;
        anyhow::ensure!(free <= total && total > 0, "invalid CUDA memory information");
        Ok((free, total))
    }
}

pub struct NativeLibrary {
    artifact_root: std::path::PathBuf,
    loaded_path: std::path::PathBuf,
    selector: OnceLock<std::result::Result<v41_selection::Module, String>>,
    lib: ManuallyDrop<Arc<Library>>,
    /// Standalone `libcuteafd_kernels.so` path resolved once at load time
    /// (capturing `CUTEAFD_KERNELS_LIB` or sibling/base layout; never re-read mid-process).
    kernels_resolution: std::result::Result<host_isa::KernelsLibraryPath, String>,
    /// Standalone kernel DSOs (`libcuteafd_kernels.so`) pinned for the full
    /// lifetime of this library (including CUDA graphs and stream drains).
    /// Retained indefinitely when `quarantine_after_failed_drain` is set.
    kernels_libs: ManuallyDrop<Mutex<Vec<Arc<shared::programs::ProgramLibrary>>>>,
    symbols: NativeSymbols,
    quarantine_after_failed_drain: AtomicBool,
    observe_pinned_device: OnceLock<i32>,
    sync_h2d_staging: Mutex<SyncH2DStagingBuffer>,
    ordered_h2d_staging: Mutex<std::collections::BTreeMap<(i32, usize, usize), OrderedH2DStaging>>,
    native_modules_loaded: Mutex<std::collections::BTreeSet<i32>>,
    rdma_rc_endpoint_try_poll_fn: RdmaRcEndpointTryPollFn,
}

/// Thread-movable, exclusive pinned bytes. A recorded H2D fence keeps the
/// allocation alive through cancellation; its module outlives every function pointer.
pub struct PinnedBytes {
    module: Arc<Library>,
    buffer: CuteafdHostBuffer,
    free: FreeHostBufferFn,
    event: *mut c_void,
    create: CudaEventCreateFn,
    get_device: unsafe extern "C" fn(*mut i32) -> CuteafdStatus,
    device: i32,
    record: CudaEventRecordFn,
    query: CudaEventQueryFn,
    synchronize: CudaEventSynchronizeFn,
    destroy: CudaEventDestroyFn,
    pending: bool,
}
// SAFETY: ownership is exclusive; worker fills bytes before handing them to the
// CUDA thread. Once recorded, no writer accesses the bytes until the fence completes.
unsafe impl Send for PinnedBytes {}
impl PinnedBytes {
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: this owner retains a nonempty allocation for the slice lifetime.
        unsafe { std::slice::from_raw_parts(self.buffer.ptr.cast(), self.buffer.bytes) }
    }
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        assert!(!self.pending, "pinned copy source is still in flight");
        // SAFETY: exclusive ownership and no pending asynchronous reader.
        unsafe { std::slice::from_raw_parts_mut(self.buffer.ptr.cast(), self.buffer.bytes) }
    }
    pub fn buffer(&self) -> CuteafdHostBuffer { self.buffer }
    /// # Safety
    /// All reads from these bytes were queued on `stream`; it is live on the
    /// allocation event's device. Do not mutate the bytes until `copy_ready`.
    pub unsafe fn copied_on(&mut self, stream: *mut c_void) -> Result<()> {
        anyhow::ensure!(!self.pending, "pinned source already has a queued reader");
        // Mark pending before any fallible fence operation: failure quarantines
        // the source rather than recycling bytes whose reads are unproved.
        self.pending = true;
        let mut device = -1;
        // SAFETY: valid local output; the DSO is retained by this owner.
        let status = unsafe { (self.get_device)(&mut device) };
        if status != 0 { self.event = std::ptr::null_mut(); }
        anyhow::ensure!(status == 0, "querying copy fence device: {status}");
        if !self.event.is_null() && self.device != device {
            // SAFETY: this old event was queried complete before slot reuse.
            unsafe { let _ = (self.destroy)(self.event); }
            self.event = std::ptr::null_mut();
        }
        if self.event.is_null() {
            // SAFETY: create on the copy stream's device, not host allocator's.
            let status = unsafe { (self.create)(&mut self.event) };
            if status != 0 { self.event = std::ptr::null_mut(); }
            anyhow::ensure!(status == 0, "creating pinned source copy fence: {status}");
            self.device = device;
        }
        // SAFETY: caller retains this source and stream until the event's completion.
        let status = unsafe { (self.record)(self.event, stream) };
        if status != 0 {
            // A failed record cannot establish a reclamation fence. Never free it.
            self.event = std::ptr::null_mut();
        }
        anyhow::ensure!(status == 0, "recording pinned source copy fence: {status}");
        Ok(())
    }
    pub fn copy_ready(&mut self) -> Result<bool> {
        if !self.pending { return Ok(true); }
        anyhow::ensure!(!self.event.is_null(), "pinned source has an unproved copy fence");
        let mut ready = 0;
        // SAFETY: this owner retains its event and module, even after cancellation.
        let status = unsafe { (self.query)(self.event, &mut ready) };
        anyhow::ensure!(status == 0, "querying pinned source copy fence: {status}");
        if ready != 0 { self.pending = false; }
        Ok(!self.pending)
    }
}
impl Drop for PinnedBytes {
    fn drop(&mut self) {
        // SAFETY: a pending copy must drain before its source/event are released.
        if self.pending && (self.event.is_null() || unsafe { (self.synchronize)(self.event) } != 0) {
            tracing::error!("retaining pinned source and module after failed copy drain");
            std::mem::forget(self.module.clone());
            return;
        }
        // SAFETY: the source has no readers and this owner retains the module.
        if !self.event.is_null() {
            let trace = memory_ledger::physical_observation::Span::begin_detached(
                &self.module, "event-destroy", None, None, Some(self.event as usize));
            // SAFETY: source fence is retired and module is pinned by this owner.
            let status = unsafe { (self.destroy)(self.event) };
            if status == 0 { if let Some(trace) = trace { trace.complete(None); } }
        }
        let address = self.buffer.ptr as usize;
        let pending = memory_ledger::begin_free(address);
        let trace = if memory_ledger::physical_observation::active() {
            memory_ledger::physical_observation::Span::begin_detached(&self.module, "pinned-free",
                pending.tag(), Some(self.buffer.bytes), Some(address))
        } else { None };
        // SAFETY: exclusive allocation, with all queued readers completed above.
        let status = unsafe { (self.free)(&mut self.buffer) };
        if status == CUTEAFD_STATUS_OK {
            pending.commit();
            if let Some(trace) = trace { trace.complete(None); }
        } else {
            drop(trace);
            pending.restore();
        }
    }
}
impl NativeLibrary {
    pub fn pinned_bytes(&self, bytes: usize, tag: memory_ledger::Tag) -> Result<PinnedBytes> {
        let free = self.cuteafd_free_host_buffer()?;
        let record = self.cuteafd_cuda_event_record()?;
        let query = self.cuteafd_cuda_event_query()?;
        let synchronize = self.cuteafd_cuda_event_synchronize()?;
        let destroy = self.cuteafd_cuda_event_destroy()?;
        let create = self.cuteafd_cuda_event_create_ordering()?;
        let get_device = self.cuteafd_cuda_get_device()?;
        let buffer = self.alloc_host_buffer(bytes, tag)?;
        // SAFETY: newly allocated, exclusive storage must be initialized before
        // safe byte slices expose it (including unused capacity padding).
        unsafe { std::ptr::write_bytes(buffer.ptr.cast::<u8>(), 0, bytes); }
        Ok(PinnedBytes { module: Arc::clone(&self.lib), buffer, free, event: std::ptr::null_mut(),
            create, get_device, device: -1, record, query, synchronize, destroy, pending: false })
    }
}

pub const CUTEAFD_XGRAMMAR_JSON_OBJECT: c_int = 1;
pub const CUTEAFD_XGRAMMAR_JSON_SCHEMA: c_int = 2;
pub const CUTEAFD_XGRAMMAR_STRUCTURAL_TAG: c_int = 3;

pub struct CuteafdXGrammarCompiler<'a> {
    handle: *mut c_void,
    library: &'a NativeLibrary,
}

pub struct CuteafdXGrammarGrammar<'a> {
    handle: *mut c_void,
    library: &'a NativeLibrary,
}

pub struct CuteafdXGrammarMatcher<'a> {
    handle: *mut c_void,
    library: &'a NativeLibrary,
}

unsafe impl Send for CuteafdXGrammarCompiler<'_> {}
unsafe impl Sync for CuteafdXGrammarCompiler<'_> {}
unsafe impl Send for CuteafdXGrammarGrammar<'_> {}
unsafe impl Sync for CuteafdXGrammarGrammar<'_> {}
unsafe impl Send for CuteafdXGrammarMatcher<'_> {}

const XGRAMMAR_ERROR_BYTES: usize = 2_048;

fn xgrammar_status(
    context: &str,
    status: CuteafdStatus,
    error: &[c_char; XGRAMMAR_ERROR_BYTES],
) -> Result<()> {
    if status == CUTEAFD_STATUS_OK {
        return Ok(());
    }
    let detail = unsafe { CStr::from_ptr(error.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    if detail.is_empty() {
        anyhow::bail!("{context} returned status {status}");
    }
    anyhow::bail!("{context} returned status {status}: {detail}")
}

impl NativeLibrary {
    pub fn xgrammar_compiler<'a>(
        &'a self,
        tokenizer_json_path: &Path,
        vocab_size: usize,
        stop_token_ids: &[i32],
    ) -> Result<CuteafdXGrammarCompiler<'a>> {
        let path = CString::new(tokenizer_json_path.to_string_lossy().as_bytes())
            .context("XGrammar tokenizer path contains a NUL byte")?;
        self.xgrammar_compiler_input(&path, self.cuteafd_xgrammar_compiler_create()?, vocab_size, stop_token_ids)
    }

    /// Compile from the already loaded checkpoint tokenizer, including native TikToken snapshots.
    pub fn xgrammar_compiler_json<'a>(&'a self, tokenizer_json: &str, vocab_size: usize,
        stop_token_ids: &[i32]) -> Result<CuteafdXGrammarCompiler<'a>> {
        let json = CString::new(tokenizer_json).context("XGrammar tokenizer JSON contains a NUL byte")?;
        self.xgrammar_compiler_input(&json, self.cuteafd_xgrammar_compiler_create_json()?, vocab_size, stop_token_ids)
    }

    fn xgrammar_compiler_input<'a>(&'a self, input: &std::ffi::CStr, create: XGrammarCompilerCreateFn, vocab_size: usize,
        stop_token_ids: &[i32]) -> Result<CuteafdXGrammarCompiler<'a>> {
        let mut handle = std::ptr::null_mut();
        let mut error = [0 as c_char; XGRAMMAR_ERROR_BYTES];
        // SAFETY: the input and stop-token slices remain live; native code initializes the owned handle.
        let status = unsafe {
            create(
                input.as_ptr(),
                vocab_size,
                if stop_token_ids.is_empty() {
                    std::ptr::null()
                } else {
                    stop_token_ids.as_ptr()
                },
                stop_token_ids.len(),
                &mut handle,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        xgrammar_status("cuteafd_xgrammar_compiler_create", status, &error)?;
        anyhow::ensure!(!handle.is_null(), "native XGrammar compiler handle is null");
        Ok(CuteafdXGrammarCompiler {
            handle,
            library: self,
        })
    }
}

impl<'a> CuteafdXGrammarCompiler<'a> {
    pub fn compile(
        &self,
        kind: c_int,
        grammar_json: Option<&str>,
        strict: bool,
    ) -> Result<CuteafdXGrammarGrammar<'a>> {
        let grammar_json = grammar_json
            .map(|value| {
                CString::new(value).context("XGrammar source contains an embedded NUL byte")
            })
            .transpose()?;
        let compile: XGrammarCompileFn = self.library.cuteafd_xgrammar_compile()?;
        let mut handle = std::ptr::null_mut();
        let mut error = [0 as c_char; XGRAMMAR_ERROR_BYTES];
        let status = unsafe {
            compile(
                self.handle,
                kind,
                grammar_json
                    .as_ref()
                    .map_or(std::ptr::null(), |value| value.as_ptr()),
                c_int::from(strict),
                &mut handle,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        xgrammar_status("cuteafd_xgrammar_compile", status, &error)?;
        anyhow::ensure!(!handle.is_null(), "native XGrammar grammar handle is null");
        Ok(CuteafdXGrammarGrammar {
            handle,
            library: self.library,
        })
    }
}

impl<'a> CuteafdXGrammarGrammar<'a> {
    pub fn matcher(&self) -> Result<CuteafdXGrammarMatcher<'a>> {
        let create: XGrammarMatcherCreateFn = self.library.cuteafd_xgrammar_matcher_create()?;
        let mut handle = std::ptr::null_mut();
        let mut error = [0 as c_char; XGRAMMAR_ERROR_BYTES];
        let status = unsafe { create(self.handle, &mut handle, error.as_mut_ptr(), error.len()) };
        xgrammar_status("cuteafd_xgrammar_matcher_create", status, &error)?;
        anyhow::ensure!(!handle.is_null(), "native XGrammar matcher handle is null");
        Ok(CuteafdXGrammarMatcher {
            handle,
            library: self.library,
        })
    }
}

impl<'a> CuteafdXGrammarMatcher<'a> {
    pub fn fork(&self) -> Result<Self> {
        let fork: XGrammarMatcherForkFn = self.library.cuteafd_xgrammar_matcher_fork()?;
        let mut handle = std::ptr::null_mut();
        let mut error = [0 as c_char; XGRAMMAR_ERROR_BYTES];
        let status = unsafe { fork(self.handle, &mut handle, error.as_mut_ptr(), error.len()) };
        xgrammar_status("cuteafd_xgrammar_matcher_fork", status, &error)?;
        anyhow::ensure!(!handle.is_null(), "forked native XGrammar matcher is null");
        Ok(Self {
            handle,
            library: self.library,
        })
    }

    pub fn fill_bitmask(&mut self, bitmask: &mut [u32]) -> Result<bool> {
        anyhow::ensure!(!bitmask.is_empty(), "XGrammar bitmask is empty");
        let fill: XGrammarMatcherFillBitmaskFn = self.library.cuteafd_xgrammar_matcher_fill_bitmask()?;
        let mut needs_mask = 0;
        let mut error = [0 as c_char; XGRAMMAR_ERROR_BYTES];
        let status = unsafe {
            fill(
                self.handle,
                bitmask.as_mut_ptr(),
                bitmask.len(),
                &mut needs_mask,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        xgrammar_status("cuteafd_xgrammar_matcher_fill_bitmask", status, &error)?;
        Ok(needs_mask != 0)
    }

    pub fn accept_token(&mut self, token_id: u32) -> Result<bool> {
        let accept: XGrammarMatcherAcceptTokenFn = self.library.cuteafd_xgrammar_matcher_accept_token()?;
        let mut accepted = 0;
        let mut error = [0 as c_char; XGRAMMAR_ERROR_BYTES];
        let status = unsafe {
            accept(
                self.handle,
                token_id,
                &mut accepted,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        xgrammar_status("cuteafd_xgrammar_matcher_accept_token", status, &error)?;
        Ok(accepted != 0)
    }

    pub fn rollback(&mut self, num_tokens: usize) -> Result<()> {
        if num_tokens == 0 {
            return Ok(());
        }
        let rollback: XGrammarMatcherRollbackFn = self.library.cuteafd_xgrammar_matcher_rollback()?;
        let mut error = [0 as c_char; XGRAMMAR_ERROR_BYTES];
        let status = unsafe { rollback(self.handle, num_tokens, error.as_mut_ptr(), error.len()) };
        xgrammar_status("cuteafd_xgrammar_matcher_rollback", status, &error)
    }

    pub fn is_completed(&self) -> Result<bool> {
        let completed: XGrammarMatcherIsCompletedFn = self.library.cuteafd_xgrammar_matcher_is_completed()?;
        let mut is_completed = 0;
        let mut error = [0 as c_char; XGRAMMAR_ERROR_BYTES];
        let status = unsafe {
            completed(
                self.handle,
                &mut is_completed,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        xgrammar_status("cuteafd_xgrammar_matcher_is_completed", status, &error)?;
        Ok(is_completed != 0)
    }
}

impl Drop for CuteafdXGrammarCompiler<'_> {
    fn drop(&mut self) {
        if let Ok(destroy) = self.library.cuteafd_xgrammar_compiler_destroy() {
            let _ = unsafe { destroy(self.handle) };
        }
        self.handle = std::ptr::null_mut();
    }
}

impl Drop for CuteafdXGrammarGrammar<'_> {
    fn drop(&mut self) {
        if let Ok(destroy) = self.library.cuteafd_xgrammar_grammar_destroy() {
            let _ = unsafe { destroy(self.handle) };
        }
        self.handle = std::ptr::null_mut();
    }
}

impl Drop for CuteafdXGrammarMatcher<'_> {
    fn drop(&mut self) {
        if let Ok(destroy) = self.library.cuteafd_xgrammar_matcher_destroy() {
            let _ = unsafe { destroy(self.handle) };
        }
        self.handle = std::ptr::null_mut();
    }
}

pub struct CuteafdNcclComm {
    handle: *mut c_void,
    library: Arc<NativeLibrary>,
    world_size: usize,
    rank: usize,
}

unsafe impl Send for CuteafdNcclComm {}


impl CuteafdNcclComm {
    pub fn world_size(&self) -> usize {
        self.world_size
    }

    pub fn rank(&self) -> usize {
        self.rank
    }




}

impl Drop for CuteafdNcclComm {
    fn drop(&mut self) {
        if self.handle.is_null() {
            return;
        }
        if let Ok(destroy_fn) = self.library.cuteafd_nccl_comm_destroy() {
            let _ = unsafe { destroy_fn(self.handle) };
        }
        self.handle = std::ptr::null_mut();
    }
}

/// Record native backing, not the endpoint handle or requested ring capacity.
fn record_rdma_rings(handle: *mut c_void, views: [CuteafdRdmaRcEndpointBufferView; 2]) -> Result<()> {
    anyhow::ensure!(!handle.is_null(), "null RDMA endpoint owner");
    for view in &views {
        anyhow::ensure!(!view.host_ptr.is_null() && view.bytes > 0,
            "empty RDMA endpoint backing");
        (view.host_ptr as usize).checked_add(view.bytes).context("RDMA backing overflow")?;
    }
    let mut extents = views.map(|view| (view.host_ptr as usize, view.bytes));
    extents.sort_unstable();
    anyhow::ensure!(extents[0].0 + extents[0].1 <= extents[1].0,
        "overlapping RDMA endpoint backing");
    for view in views {
        let space = if view.host_flags & CUTEAFD_HOST_BUFFER_FLAG_PINNED != 0 {
            memory_ledger::Space::Pinned
        } else { memory_ledger::Space::Host };
        memory_ledger::record_endpoint_alloc(space, view.host_ptr as usize, view.bytes, handle as usize,
            memory_ledger::Tag::new(memory_ledger::MemoryKind::Transport, "transport/rdma-rings"));
    }
    Ok(())
}

/// Per-destination pinned source and copy-completion fence. Raw owners are
/// released by NativeLibrary only after every pending upload has completed.
/// A reservation-only ordered upload found no startup staging for its
/// destination (#2544): creating the event and pinned staging now would run
/// driver work inside a serving step, possibly while a peer GPU spins.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("ordered H2D destination {ptr:#x} on device {device} stream {stream:#x} has no startup reservation")]
pub struct UnreservedOrderedH2D { pub device: i32, pub stream: usize, pub ptr: usize }

struct OrderedH2DStaging {
    staging: SyncH2DStagingBuffer,
    event: *mut c_void,
    pending: bool,
}
// SAFETY: the library mutex serializes access; each entry retains its device id.
unsafe impl Send for OrderedH2DStaging {}

/// One reusable pinned window for blocking uploads, shared with dense mount readers.
pub const SYNC_H2D_CHUNK_BYTES: usize = 32 << 20;

struct SyncH2DStagingBuffer {
    // Released explicitly by NativeLibrary while its module is loaded. Do not
    // add an automatic release here: failed-drain quarantine retains this raw
    // pinned allocation even after the Rust wrapper is dropped.
    buffer: CuteafdHostBuffer,
    sealed: bool,
}

impl Default for SyncH2DStagingBuffer {
    fn default() -> Self {
        Self { buffer: CuteafdHostBuffer::default(), sealed: false }
    }
}

unsafe impl Send for SyncH2DStagingBuffer {}

impl SyncH2DStagingBuffer {
    fn ensure(&mut self, library: &NativeLibrary, bytes: usize) -> Result<CuteafdHostBuffer> {
        anyhow::ensure!(!self.sealed, "synchronous H2D uploads are sealed after startup; use copy_h2d_ordered");
        if self.buffer.ptr.is_null() || self.buffer.bytes < bytes {
            if !self.buffer.ptr.is_null() {
                library
                    .free_host_buffer(&mut self.buffer)
                    .context("freeing undersized synchronous H2D pinned staging buffer")?;
                self.buffer = CuteafdHostBuffer::default();
            }
            self.buffer = library
                .alloc_host_buffer(bytes, memory_ledger::Tag::new(memory_ledger::MemoryKind::Staging, "staging/sync-h2d"))
                .context("allocating reusable synchronous H2D pinned staging buffer")?;
            if self.buffer.ptr.is_null() {
                anyhow::bail!("reusable synchronous H2D pinned staging buffer is null");
            }
            if self.buffer.bytes < bytes {
                let allocated_bytes = self.buffer.bytes;
                library
                    .free_host_buffer(&mut self.buffer)
                    .context("freeing undersized reusable synchronous H2D pinned staging buffer")?;
                self.buffer = CuteafdHostBuffer::default();
                anyhow::bail!(
                    "reusable synchronous H2D pinned staging buffer bytes {} is smaller than source bytes {bytes}",
                    allocated_bytes
                );
            }
        }
        Ok(self.buffer)
    }

    fn release_with_library(&mut self, library: &NativeLibrary) {
        if self.buffer.ptr.is_null() {
            return;
        }
        if let Ok(free_fn) = library.cuteafd_free_host_buffer() {
            let pending = memory_ledger::begin_free(self.buffer.ptr as usize);
            let status = unsafe { free_fn(&mut self.buffer) };
            if status == CUTEAFD_STATUS_OK {
                pending.commit();
            } else {
                pending.restore();
            }
        }
        self.buffer = CuteafdHostBuffer::default();
    }
}

impl Drop for NativeLibrary {
    fn drop(&mut self) {
        if self.quarantine_after_failed_drain.load(Ordering::Relaxed) {
            // A queued kernel may still execute code from this module. The
            // staging wrapper has no Drop: retaining its raw allocation also
            // avoids releasing pinned memory while completion is unknown.
            return;
        }
        if let Err(error) = self.release_ordered_h2d_staging() {
            self.quarantine_module_after_failed_drain();
            tracing::error!(%error, "retaining ordered uploads after failed completion drain");
            return;
        }
        if let Ok(mut staging) = self.sync_h2d_staging.lock() {
            staging.release_with_library(self);
        }
        // SAFETY: release kernel DSO pins before the native library pin, each
        // exactly once. Staging was released while its free function was still
        // loaded; quarantine deliberately bypasses both releases so no queued
        // kernel or CUDA graph can ever outlive a dlclose.
        unsafe {
            ManuallyDrop::drop(&mut self.kernels_libs);
            ManuallyDrop::drop(&mut self.lib);
        }
    }
}

/// Hands the process expert hidden size to the native pack and route-reduce
/// helpers, which instantiate their indexing per supported size.
fn sync_expert_hidden(lib: &Library, hidden: u32) -> Result<()> {
    type SetExpertHiddenFn = unsafe extern "C" fn(u32) -> i32;
    match unsafe { lib.get::<SetExpertHiddenFn>(b"cuteafd_set_expert_hidden") } {
        Ok(set) => {
            let status = unsafe { set(hidden) };
            anyhow::ensure!(
                status == 0,
                "native expert helpers have no instantiation for hidden size {hidden}; add it to native/shared/cuda/expert_hidden.cuh and cuteafd_core::NATIVE_EXPERT_HIDDEN_SIZES"
            );
        }
        Err(_) => anyhow::ensure!(
            hidden == 5120,
            "native library predates geometry-aware expert helpers; rebuild it to serve hidden size {hidden}"
        ),
    }
    Ok(())
}

impl NativeLibrary {
    pub unsafe fn load(path: impl AsRef<Path>) -> Result<Self> {
        // Only hand a width to the native expert helpers when the process
        // explicitly selected an expert geometry; callers that only inspect
        // programs or run dense/non-expert paths can still load without one.
        let hidden = cuteafd_core::selected_expert_geometry().map(|geometry| geometry.hidden);
        // SAFETY: the caller supplies a trusted native artifact.
        unsafe { Self::load_with_hidden(path, hidden) }
    }

    /// Load a family artifact with its explicitly selected expert geometry.
    /// # Safety
    /// The caller supplies a trusted native artifact for this geometry.
    pub unsafe fn load_for_experts(path: impl AsRef<Path>, geometry: cuteafd_core::ExpertGeometry) -> Result<Self> {
        cuteafd_core::set_expert_geometry(geometry).map_err(|configured|
            anyhow::anyhow!("native expert geometry already {configured:?}, requested {geometry:?}"))?;
        // SAFETY: the caller supplies a trusted native artifact for this geometry.
        unsafe { Self::load_with_hidden(path, Some(geometry.hidden)) }
    }

    /// Currently configured native expert hidden width (`0` when not yet set).
    pub fn expert_hidden(&self) -> Result<u32> {
        type ExpertHiddenFn = unsafe extern "C" fn() -> u32;
        // SAFETY: `cuteafd_expert_hidden` is a lock-free host query taking no arguments.
        let query = unsafe { self.lib.get::<ExpertHiddenFn>(b"cuteafd_expert_hidden")? };
        Ok(unsafe { query() })
    }

    unsafe fn load_with_hidden(path: impl AsRef<Path>, hidden: Option<u32>) -> Result<Self> {
        let requested_path = path.as_ref().to_path_buf();
        let artifact_root = requested_path.parent().context("native library has no parent")?.to_owned();
        // The host-ISA variant beside `path` when one is installed (host_isa.rs).
        let path = host_isa::native_library(&requested_path);
        let kernels_env = std::env::var_os(host_isa::KERNELS_LIB_ENV);
        let kernels_resolution = host_isa::resolve_kernels_library(
            &requested_path,
            &path,
            kernels_env.as_deref(),
        )
        .map_err(|err| err.to_string());
        let lib = Arc::new(unsafe { Library::new(&path) }
            .with_context(|| format!("loading native library {}", path.display()))?);
        let rdma_rc_endpoint_try_poll_fn =
            unsafe { *lib.get::<RdmaRcEndpointTryPollFn>(b"cuteafd_rdma_rc_endpoint_try_poll")? };
        if let Some(hidden) = hidden {
            sync_expert_hidden(&lib, hidden)?;
        }
        memory_ledger::fault::install(&lib);
        Ok(Self {
            artifact_root,
            loaded_path: path,
            selector: OnceLock::new(),
            lib: ManuallyDrop::new(lib),
            kernels_resolution,
            kernels_libs: ManuallyDrop::new(Mutex::new(Vec::new())),
            symbols: NativeSymbols::default(),
            quarantine_after_failed_drain: AtomicBool::new(false),
            observe_pinned_device: OnceLock::new(),
            sync_h2d_staging: Mutex::new(SyncH2DStagingBuffer::default()),
            ordered_h2d_staging: Mutex::new(Default::default()),
            native_modules_loaded: Mutex::new(Default::default()),
            rdma_rc_endpoint_try_poll_fn,
        })
    }

    /// The actual host-ISA-selected module, not the unselected base filename.
    /// Startup provenance hashes this file; it is never an admission input.
    pub fn loaded_path(&self) -> &Path { &self.loaded_path }

    /// The directory of the requested library, where its packages (`exl3/<package>`) are
    /// installed; the host-ISA variant in [`Self::loaded_path`] may sit below it.
    pub fn artifact_root(&self) -> &Path { &self.artifact_root }

    /// Path of the standalone `libcuteafd_kernels.so` handle pinned by this library, if loaded.
    #[cfg(test)]
    pub(crate) fn kernels_path(&self) -> Option<std::path::PathBuf> {
        self.kernels_libs
            .lock()
            .ok()
            .and_then(|libs| libs.first().map(|lib| lib.path().to_path_buf()))
    }

    pub(crate) fn open_and_pin_kernel_library(
        &self,
        path: &Path,
    ) -> Result<Arc<shared::programs::ProgramLibrary>> {
        let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let mut pinned = self.kernels_libs.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = pinned.iter().find(|lib| lib.canonical_path() == canonical) {
            return Ok(Arc::clone(existing));
        }
        // SAFETY: caller supplies a trusted kernel DSO resolved from CUTEAFD_KERNELS_LIB
        // or sibling/base layout beside libcuteafd_native.so.
        let loaded = Arc::new(unsafe { shared::programs::ProgramLibrary::open_local(path, canonical)? });
        pinned.push(Arc::clone(&loaded));
        Ok(loaded)
    }

    /// Irreversibly retain this module and its reusable pinned H2D staging
    /// until process teardown after a stream drain failed to prove completion.
    /// Idempotent; normal loads and launches do not take an extra owner.
    ///
    /// This protects module code and library-owned staging. The daemon's shared
    /// device/pinned allocation owners also honor the irreversible marker. The
    /// caller must separately retain other source, destination, scratch owners,
    /// and other native owner that queued work may still use, and abandon the
    /// failed operation. It does not repair arbitrary pre-engine load errors
    /// or make subsequent work safe. Other NativeLibrary instances are not
    /// quarantined.
    pub fn quarantine_module_after_failed_drain(&self) {
        self.quarantine_after_failed_drain.store(true, Ordering::Relaxed);
    }

    /// Whether native completion was irreversibly left unproved. Allocation
    /// owners must retain their storage on this path: even an unrelated
    /// cudaFree can synchronize with another stream's pending peer work.
    pub fn is_quarantined_after_failed_drain(&self) -> bool {
        self.quarantine_after_failed_drain.load(Ordering::Relaxed)
    }

    pub fn version(&self) -> Result<String> {
        let version_fn: VersionFn = self.cuteafd_native_version()?;
        let mut buf = vec![0 as c_char; 128];
        let status = unsafe { version_fn(buf.as_mut_ptr(), buf.len()) };
        self.status_to_result("cuteafd_native_version", status)?;
        let cstr = unsafe { CStr::from_ptr(buf.as_ptr()) };
        Ok(cstr.to_string_lossy().into_owned())
    }





    /// On a single-device coordinator, check whether each portable registration
    /// fits in existing driver storage. Never use a device-wide rise as a charge.
    pub fn observe_pinned_registrations(&self, device: i32) {
        let _ = self.observe_pinned_device.set(device);
    }

    /// Pinned, device-mapped host memory holding `tag`.
    #[track_caller]
    pub fn alloc_host_buffer(&self, bytes: usize, tag: memory_ledger::Tag) -> Result<CuteafdHostBuffer> {
        self.alloc_host_buffer_with(bytes, tag)
    }

    #[track_caller]
    fn alloc_host_buffer_with(&self, bytes: usize, tag: memory_ledger::Tag) -> Result<CuteafdHostBuffer> {
        let _failure_boundary = memory_ledger::fault::boundary();
        let _diagnostic_guard = memory_ledger::load_diagnostic::host_request(bytes, tag, memory_ledger::Space::Pinned)?;
        let alloc_fn: AllocHostBufferFn = self.cuteafd_alloc_host_buffer()?;
        let (kind, owner) = native_tag(tag)?;
        let mut buffer = CuteafdHostBuffer::default();
        let trace = memory_ledger::physical_observation::Span::begin(self, "pinned-allocate", Some(tag), Some(bytes), None);
        let before = self.observe_pinned_device.get().and_then(|&device| {
            (self.cuda_get_device().ok()? == device).then_some(device)
                .zip(self.cuda_physical_memory_info().ok())
        });
        // SAFETY: the output and owner string live through this synchronous call.
        let status = unsafe { alloc_fn(bytes, &mut buffer, kind, owner.as_ptr()) };
        self.status_to_result("cuteafd_alloc_host_buffer", status)?;
        memory_ledger::record_alloc(memory_ledger::Space::Pinned, -1, buffer.ptr as usize, buffer.bytes, tag);
        if let Some((device, sample)) = before {
            if self.cuda_physical_memory_info().ok() == Some(sample) {
                memory_ledger::mark_pinned_unchanged(buffer.ptr as usize, device);
            }
        }
        if let Some(trace) = trace { trace.complete(Some(buffer.ptr as usize)); }
        Ok(buffer)
    }

    pub fn cuda_host_buffer_device_alias(
        &self,
        host: CuteafdHostBuffer,
    ) -> Result<CuteafdDeviceBuffer> {
        if host.ptr.is_null() || host.bytes == 0 {
            anyhow::bail!("mapped host buffer is empty");
        }
        let alias_fn: CudaHostBufferDeviceAliasFn = self.cuteafd_cuda_host_buffer_device_alias()?;
        let mut alias = CuteafdDeviceBuffer::default();
        let status = unsafe { alias_fn(host, &mut alias) };
        self.status_to_result("cuteafd_cuda_host_buffer_device_alias", status)?;
        Ok(alias)
    }

    pub fn free_host_buffer(&self, buffer: &mut CuteafdHostBuffer) -> Result<()> {
        let free_fn: FreeHostBufferFn = self.cuteafd_free_host_buffer()?;
        let address = buffer.ptr as usize;
        let pending = memory_ledger::begin_free(address);
        let trace = if memory_ledger::physical_observation::active() {
            memory_ledger::physical_observation::Span::begin(self, "pinned-free", pending.tag(), Some(buffer.bytes), Some(address))
        } else { None };
        let status = unsafe { free_fn(buffer) };
        if status != CUTEAFD_STATUS_OK {
            drop(trace);
            pending.restore();
            return self.status_to_result("cuteafd_free_host_buffer", status);
        }
        pending.commit();
        if let Some(trace) = trace { trace.complete(None); }
        Ok(())
    }

    /// Pin the native module for a physical-memory observer without a library borrow.
    pub fn physical_memory_query(&self) -> Result<PhysicalMemoryQuery> {
        Ok(PhysicalMemoryQuery { _module: Arc::clone(&self.lib),
            get_device: self.cuteafd_cuda_get_device()?,
            set_device: self.cuteafd_cuda_set_device()?,
            memory_info: self.cuteafd_cuda_memory_info()? })
    }

    /// Physical free and total bytes, including other processes and CUDA's
    /// untracked graph/module allocations. On GB10 this under-reports free
    /// memory because allocations reclaim page cache; use allocatable memory
    /// for sizing and keep this raw sample only for diagnostics. Audits distinguish
    /// this from the logical admission sample returned by `cuda_memory_info`.
    pub fn cuda_physical_memory_info(&self) -> Result<(usize, usize)> {
        let info: unsafe extern "C" fn(*mut usize, *mut usize) -> CuteafdStatus = self.cuteafd_cuda_memory_info()?;
        let (mut free, mut total) = (0, 0);
        self.status_to_result("cuteafd_cuda_memory_info", unsafe { info(&mut free, &mut total) })?;
        anyhow::ensure!(free <= total && total > 0, "invalid CUDA memory information");
        Ok((free, total))
    }

    /// Allocatable free/total bytes before logical budgets, excluding declared
    /// external observer capacity. Raw physical diagnostics remain unchanged.
    /// Integrated-device allocations reclaim Linux page cache, so MemAvailable is the
    /// shared device/host headroom. GB10 device pages are not charged to memcg,
    /// so Docker memory limits bound host allocations only, not device admission.
    /// Callers reserve their planned safety margin before admitting payloads.
    /// Integrated devices do not query cudaMemGetInfo: even that query can fail
    /// before reclaiming page cache. Raw samples remain available for diagnostics.
    /// Discrete devices keep cudaMemGetInfo, regardless of compute capability.
    pub fn cuda_allocatable_memory_info(&self) -> Result<(usize, usize)> {
        let device = self.cuda_get_device()?;
        // The observer must be resident before taking the device-wide sample.
        let observer = observer_context::bytes(device)?;
        let info = self.cuda_device_info(device)?;
        let (free, total) = device_allocatable_memory(&info, || self.cuda_physical_memory_info(), || {
            let available = allocatable_bytes(true, 0,
                || std::fs::read_to_string("/proc/meminfo").context("reading device allocatable memory"))?;
            // A borrowed, not yet mapped display carveout is outside MemAvailable;
            // only the expert weight arena consumes it (attic::take_for).
            Ok(available.saturating_add(usize::try_from(attic::pending_bytes())?))
        })?;
        observer_context::exclude(free, total, observer)
    }

    /// Effective free/total bytes under the coordinator's logical ceiling.
    /// Subtract non-reclaimable usage, not the min of available bytes and the budget:
    /// otherwise every successive owner would spend the same budget again.
    /// A CUDA MPS client charges only its own bytes ([`Self::mps_self_bytes`]):
    /// the card-wide sample also holds peer clients, which have their own caps.
    pub fn cuda_memory_info(&self) -> Result<(usize, usize)> {
        let (free, total) = self.cuda_allocatable_memory_info()?;
        let Some(budget) = coordinator_gpu_budget() else { return Ok((free, total)) };
        let device = self.cuda_get_device()?;
        let own = if mps_client() { Some(self.mps_self_bytes(device, free, total)?) } else { None };
        let sample = cuteafd_core::serving_capacity::DeviceMemory {
            device: u32::try_from(device)?, total_bytes: total as u64,
            baseline_free_bytes: own.map_or(free as u64, |own| (total as u64).saturating_sub(own)),
        };
        // Managed pages may remain on the host and escape cudaMemGetInfo.
        // Reserve their full ownership conservatively, even when CUDA already
        // charges resident pages; current families use device allocations.
        let managed = memory_ledger::current_bytes(memory_ledger::Space::Managed, device) as u64;
        budget.admit(sample, managed)?;
        let mut effective = budget.apply(sample)?;
        effective.baseline_free_bytes -= managed;
        if own.is_some() {
            // Peers are not charged, so the shared card's physical free still bounds this client.
            effective.baseline_free_bytes = effective.baseline_free_bytes.min((free as u64).saturating_sub(managed));
        }
        static LOGGED: std::sync::OnceLock<Mutex<std::collections::HashSet<i32>>> = std::sync::OnceLock::new();
        if LOGGED.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner()).insert(device) {
            tracing::info!(device, physical_total_bytes = total, physical_free_bytes = free,
                requested_budget_bytes = budget.0, effective_total_bytes = effective.total_bytes,
                effective_free_bytes = effective.baseline_free_bytes, managed_reserve_bytes = managed,
                "coordinator GPU memory budget (logical ceiling; no guard allocation)");
            if let Some(own) = own {
                tracing::info!(device, mps_self_bytes = own,
                    "MPS client: the budget charges this process's own bytes, not peer clients'");
            }
        }
        Ok((usize::try_from(effective.baseline_free_bytes)?, usize::try_from(effective.total_bytes)?))
    }

    /// This MPS client's device bytes: ledger-tracked allocations and measured
    /// owners, its runtime base, and its live graph executables. The base is
    /// the card's untracked residual at this client's first sample, capped at
    /// the probe-measured CUDA context for the arch: a peer-free card yields
    /// the real context, a peer-held card the probe bound. Loaded code beyond
    /// the context is reserved by the planner's code allowance and cuBLAS by
    /// its owners, as without MPS. Untracked bytes no rust site measures
    /// (native-internal graphs) are not charged here; the MPS driver's
    /// CUDA_MPS_PINNED_DEVICE_MEM_LIMIT (the launcher sets it to this same
    /// cap) and the physical clamp still bound the client.
    fn mps_self_bytes(&self, device: i32, free: usize, total: usize) -> Result<u64> {
        use memory_ledger::Space;
        let tracked = (memory_ledger::current_bytes(Space::Device, device)
            + memory_ledger::unclaimed_bytes(Space::Device, device)) as u64;
        let mut state = MPS_SELF.lock().unwrap_or_else(|e| e.into_inner());
        let base = match state.base.get(&device) {
            Some(&base) => base,
            None => {
                let info = self.cuda_device_info(device)?;
                let bound = cuteafd_core::serving_capacity::cuda_context_bytes(
                    info.compute_capability_major, info.compute_capability_minor);
                let residual = (total.saturating_sub(free) as u64).saturating_sub(tracked);
                let base = residual.min(bound);
                tracing::info!(device, residual_bytes = residual, context_bound_bytes = bound, base_bytes = base,
                    "MPS client runtime base (peer clients excluded)");
                state.base.insert(device, base);
                base
            }
        };
        let graphs: u64 = state.graphs.values().filter(|(owner, _)| *owner == device).map(|(_, bytes)| bytes).sum();
        Ok(tracked + base + graphs)
    }

    /// Card-wide usage before an MPS client instantiates a graph executable
    /// (callers hold `GPU_BUDGET_ALLOCATION`); `None` outside budgeted MPS.
    fn mps_graph_before(&self) -> Result<Option<(i32, usize)>> {
        if coordinator_gpu_budget().is_none() || !mps_client() { return Ok(None) }
        let (free, total) = self.cuda_allocatable_memory_info()?;
        Ok(Some((self.cuda_get_device()?, total.saturating_sub(free))))
    }

    /// Books the executable's measured growth as this client's own until it is
    /// destroyed. A peer allocating in the same instant is charged here
    /// (conservative); the budget check that follows sees the booked bytes.
    fn mps_graph_book(&self, before: Option<(i32, usize)>, exec: *mut c_void) -> Result<()> {
        let Some((device, used)) = before else { return Ok(()) };
        let (free, total) = self.cuda_allocatable_memory_info()?;
        let bytes = total.saturating_sub(free).saturating_sub(used) as u64;
        MPS_SELF.lock().unwrap_or_else(|e| e.into_inner()).graphs.insert(exec as usize, (device, bytes));
        Ok(())
    }

    fn admit_gpu_allocation(&self, bytes: usize) -> Result<Option<std::sync::MutexGuard<'static, ()>>> {
        let Some(budget) = coordinator_gpu_budget() else { return Ok(None) };
        // Serialize sample + allocation across loading threads so concurrent
        // owners cannot each admit against the same remaining logical bytes.
        let guard = GPU_BUDGET_ALLOCATION.lock().unwrap_or_else(|e| e.into_inner());
        let (free, total) = self.cuda_memory_info()?;
        budget.admit(cuteafd_core::serving_capacity::DeviceMemory {
            device: u32::try_from(self.cuda_get_device()?)?, total_bytes: total as u64,
            baseline_free_bytes: free as u64,
        }, bytes as u64).map_err(|error| memory_ledger::capture_failure(error.into()))?;
        Ok(Some(guard))
    }

    pub fn cuda_device_info(&self, device: i32) -> Result<CuteafdCudaDeviceInfo> {
        // SAFETY: the symbol follows the bundled C ABI; initialized info is
        // exclusively writable and the library remains live across the call.
        unsafe {
            let call: unsafe extern "C" fn(i32, *mut CuteafdCudaDeviceInfo) -> CuteafdStatus = self.cuteafd_cuda_device_info()?;
            let mut info = CuteafdCudaDeviceInfo::default();
            self.status_to_result("cuteafd_cuda_device_info", call(device, &mut info))?;
            Ok(info)
        }
    }

    pub fn cuda_get_device(&self) -> Result<i32> {
        let call: unsafe extern "C" fn(*mut i32) -> CuteafdStatus = self.cuteafd_cuda_get_device()?;
        let mut device = -1;
        self.status_to_result("cuteafd_cuda_get_device", unsafe { call(&mut device) })?;
        Ok(device)
    }

    /// Queries the current CUDA device when `cuteafd_cuda_get_device` is exported,
    /// returning `Ok(None)` when the optional symbol is absent while propagating
    /// driver/runtime failures from a supported query.
    pub fn try_cuda_get_device(&self) -> Result<Option<i32>> {
        let Ok(call) = self.cuteafd_cuda_get_device() else {
            return Ok(None);
        };
        let mut device = -1;
        self.status_to_result("cuteafd_cuda_get_device", unsafe { call(&mut device) })?;
        Ok(Some(device))
    }

    /// Owning device of a live stream, independent of the host thread's device.
    /// # Safety
    /// `stream` must remain a live CUDA stream for this call.
    pub unsafe fn cuda_stream_device(&self, stream: *mut c_void) -> Result<i32> {
        let call = self.cuteafd_cuda_stream_device()?;
        let mut device = -1;
        // SAFETY: the caller retains the stream; device is a writable out-pointer.
        self.status_to_result("cuteafd_cuda_stream_device", unsafe { call(stream, &mut device) })?;
        anyhow::ensure!(device >= 0, "CUDA stream device query returned {device}");
        Ok(device)
    }

    /// PCI identity of this process's CUDA ordinal (not the NVML index).
    pub fn cuda_device_pci_bus_id(&self, device: i32) -> Option<String> {
        cuda_runtime::device_pci_bus_id(device)
    }

    /// Host-thread-local selection. Restore the previous device before yielding.
    pub fn cuda_set_device(&self, device: i32) -> Result<()> {
        let call: unsafe extern "C" fn(i32) -> CuteafdStatus = self.cuteafd_cuda_set_device()?;
        self.status_to_result("cuteafd_cuda_set_device", unsafe { call(device) })
    }

    /// [`Self::cuda_set_device`] for the call that creates a worker's first CUDA context, before it
    /// allocates anything: tries again for a short time when CUDA is out of memory.
    pub fn cuda_bind_first_context(&self, device: i32) -> Result<()> {
        let call: unsafe extern "C" fn(i32) -> CuteafdStatus = self.cuteafd_cuda_set_device()?;
        first_context::bind(
            || self.status_error("cuteafd_cuda_set_device", unsafe { call(device) }).map_or(Ok(()), Err),
            |line| tracing::warn!("{line}"),
            std::thread::sleep,
        ).map_err(|error| memory_ledger::capture_failure(error.into()))
    }

    pub fn cuda_enable_peer(&self, peer: i32) -> Result<()> {
        let call: unsafe extern "C" fn(i32) -> CuteafdStatus = self.cuteafd_cuda_enable_peer()?;
        self.status_to_result("cuteafd_cuda_enable_peer", unsafe { call(peer) })
    }

    /// Enqueue a cross-device transfer without joining other streams.
    ///
    /// # Safety
    /// `stream` must be live on the current, destination device. Source writes
    /// must precede the copy (use a stream event dependency). Both allocations
    /// must remain live, with no conflicting access, until the copy completes.
    pub unsafe fn copy_peer_async(
        &self,
        dst: CuteafdDeviceBuffer,
        src: CuteafdDeviceBuffer,
        bytes: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        let call: unsafe extern "C" fn(
            CuteafdDeviceBuffer, CuteafdDeviceBuffer, usize, *mut c_void,
        ) -> CuteafdStatus = self.cuteafd_copy_peer_async()?;
        self.status_to_result("cuteafd_copy_peer_async", unsafe { call(dst, src, bytes, stream) })
    }

    /// Copy pitched byte rows locally or between peer GPUs without synchronization.
    ///
    /// # Safety
    /// The stream belongs to the current destination device. Source writes are
    /// complete or ordered before this copy. Buffers remain live and disjoint,
    /// without conflicting access, until stream completion.
    pub unsafe fn copy_device_rows_async(
        &self, dst: CuteafdDeviceBuffer, src: CuteafdDeviceBuffer,
        width: usize, rows: usize, dst_pitch: usize, src_pitch: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        let call: unsafe extern "C" fn(
            CuteafdDeviceBuffer, CuteafdDeviceBuffer, usize, usize, usize, usize, *mut c_void,
        ) -> CuteafdStatus = self.cuteafd_copy_device_rows_async()?;
        self.status_to_result("cuteafd_copy_device_rows_async", unsafe {
            call(dst, src, width, rows, dst_pitch, src_pitch, stream)
        })
    }

    pub fn dmabuf_allocation_granularity(&self) -> Result<usize> {
        let call = self.cuteafd_cuda_dmabuf_allocation_granularity()?;
        let mut bytes = 0;
        // SAFETY: native writes one size_t while this DSO remains loaded.
        let status = unsafe { call(&mut bytes) };
        self.status_to_result("cuteafd_cuda_dmabuf_allocation_granularity", status)?;
        anyhow::ensure!(bytes > 0, "device dma-buf allocation granularity is zero");
        Ok(bytes)
    }

    /// Device memory on the current device holding `tag`. The tag is not
    /// optional: an allocation that does not say what it holds does not compile.
    ///
    /// ```compile_fail
    /// # fn untagged(library: &cuteafd_ffi::NativeLibrary) -> anyhow::Result<()> {
    /// library.alloc_device_buffer(4096)?; // missing the Tag argument
    /// # Ok(()) }
    /// ```
    ///
    /// ```compile_fail
    /// # fn stringly(library: &cuteafd_ffi::NativeLibrary) -> anyhow::Result<()> {
    /// library.alloc_device_buffer(4096, "kv/pages")?; // a string is not a Tag
    /// # Ok(()) }
    /// ```
    ///
    /// ```no_run
    /// # fn tagged(library: &cuteafd_ffi::NativeLibrary) -> anyhow::Result<()> {
    /// use cuteafd_ffi::memory_ledger::{MemoryKind, Tag};
    /// library.alloc_device_buffer(4096, Tag::new(MemoryKind::Kv, "doc/kv-pages"))?;
    /// # Ok(()) }
    /// ```
    #[track_caller]
    pub fn alloc_device_buffer(&self, bytes: usize, tag: memory_ledger::Tag) -> Result<CuteafdDeviceBuffer> {
        self.alloc_device_buffer_with(bytes, tag)
    }

    /// The tag this thread last asked a native allocator for, whether or not
    /// that allocation succeeded (failure reports name the attempted owner).
    pub fn last_allocation_tag(&self) -> Result<Option<memory_ledger::Tag>> {
        type LastTag = unsafe extern "C" fn(*mut u32, *mut c_char, usize, *mut usize) -> CuteafdStatus;
        // SAFETY: versioned native ABI writing into local, bounded outputs.
        let last: libloading::Symbol<LastTag> = unsafe { self.lib.get(b"cuteafd_last_allocation_tag")? };
        let (mut kind, mut required) = (0u32, 0usize);
        // First ask for the owner's size, then read it whole: never truncate.
        // SAFETY: a zero-length query writes only the two scalars.
        let status = unsafe { last(&mut kind, std::ptr::null_mut(), 0, &mut required) };
        if status != CUTEAFD_STATUS_BUFFER_TOO_SMALL && status != 0 {
            self.status_to_result("cuteafd_last_allocation_tag", status)?;
        }
        let mut owner = vec![0 as c_char; required.max(1)];
        // SAFETY: `owner` holds `required` bytes, the size native reported.
        let status = unsafe { last(&mut kind, owner.as_mut_ptr(), owner.len(), &mut required) };
        self.status_to_result("cuteafd_last_allocation_tag", status)?;
        let Some(kind) = memory_ledger::MemoryKind::from_raw(kind) else { return Ok(None) };
        // SAFETY: native wrote a NUL-terminated string inside `owner`.
        let owner = unsafe { CStr::from_ptr(owner.as_ptr()) }.to_str().context("allocation owner is not UTF8")?;
        Ok(Some(memory_ledger::tag(kind, owner)))
    }

    #[track_caller]
    fn alloc_device_buffer_with(&self, bytes: usize, tag: memory_ledger::Tag) -> Result<CuteafdDeviceBuffer> {
        let _failure_boundary = memory_ledger::fault::boundary();
        let _diagnostic_guard = if memory_ledger::load_diagnostic::active() {
            Some(memory_ledger::load_diagnostic::device_request(bytes, tag, || self.cuda_get_device(),
                || Ok(self.cuda_memory_info()?.0 as u64))?)
        } else { None };
        let _budget_guard = self.admit_gpu_allocation(bytes)?;
        let alloc_fn: AllocDeviceBufferFn = self.cuteafd_alloc_device_buffer()?;
        let (kind, owner) = native_tag(tag)?;
        let mut buffer = CuteafdDeviceBuffer::default();
        let trace = memory_ledger::physical_observation::Span::begin(self, "device-allocate", Some(tag), Some(bytes), None);
        // SAFETY: the output and owner string live through this synchronous call.
        let status = unsafe { alloc_fn(bytes, &mut buffer, kind, owner.as_ptr()) };
        self.status_to_result("cuteafd_alloc_device_buffer", status)?;
        memory_ledger::record_alloc(memory_ledger::Space::Device, buffer.device_id, buffer.ptr as usize, buffer.bytes, tag);
        if let Some(trace) = trace { trace.complete(Some(buffer.ptr as usize)); }
        Ok(buffer)
    }

    /// Managed memory holding `tag`.
    #[track_caller]
    pub fn alloc_managed_device_buffer(&self, bytes: usize, tag: memory_ledger::Tag) -> Result<CuteafdDeviceBuffer> {
        anyhow::ensure!(!memory_ledger::load_diagnostic::active(), "managed backing is outside the all-local load diagnostic");
        let _failure_boundary = memory_ledger::fault::boundary();
        let _budget_guard = self.admit_gpu_allocation(bytes)?;
        let alloc_fn: AllocManagedDeviceBufferFn = self.cuteafd_alloc_managed_device_buffer()?;
        let (kind, owner) = native_tag(tag)?;
        let mut buffer = CuteafdDeviceBuffer::default();
        // SAFETY: the output and owner string live through this synchronous call.
        let status = unsafe { alloc_fn(bytes, &mut buffer, kind, owner.as_ptr()) };
        self.status_to_result("cuteafd_alloc_managed_device_buffer", status)?;
        memory_ledger::record_alloc(memory_ledger::Space::Managed, buffer.device_id, buffer.ptr as usize, buffer.bytes, tag);
        Ok(buffer)
    }

    /// One `[carveout | cuMemCreate tail]` range of `bytes` holding `tag`: the
    /// lease's slices first, ordinary device memory after. The range is
    /// rounded up to whole 2 MiB slices ([`attic::range_bytes`]); the returned
    /// buffer spans `bytes` and the returned tail covers `range - carveout`
    /// (including the pad whenever `tail > 0`). Two ledger owners: `<owner>`
    /// for the tail (charged like any device allocation) and
    /// `experts/spark-carveout` for the lent bytes (outside `MemAvailable`).
    /// Freed by [`Self::free_device_buffer`]; the lease's connection is retained.
    #[track_caller]
    pub fn alloc_carveout_device_buffer(&self, bytes: usize, lease: &attic::Lease,
        tag: memory_ledger::Tag) -> Result<(CuteafdDeviceBuffer, usize)> {
        use std::os::fd::AsRawFd;
        anyhow::ensure!(!memory_ledger::load_diagnostic::active(), "carveout is outside the all-local load diagnostic");
        let _failure_boundary = memory_ledger::fault::boundary();
        anyhow::ensure!(bytes > 0, "carveout arena must be non-empty");
        anyhow::ensure!(!lease.parts.is_empty(), "carveout lease has no slices");
        let alloc_fn: AllocCarveoutDeviceBufferFn = self.cuteafd_alloc_carveout_device_buffer()?;
        let (kind, owner) = native_tag(tag)?;
        let fds = lease.parts.iter().map(|(fd, _)| fd.as_raw_fd()).collect::<Vec<_>>();
        let sizes = lease.parts.iter().map(|(_, part_bytes)| {
            anyhow::ensure!(*part_bytes > 0 && *part_bytes % attic::SLICE_BYTES == 0,
                "carveout lease part is not whole 2 MiB slices");
            usize::try_from(*part_bytes).context("carveout lease part size overflow")
        }).collect::<Result<Vec<_>>>()?;
        let carveout: usize = sizes.iter().try_fold(0usize, |sum, &part| sum.checked_add(part))
            .context("carveout lease size overflow")?;
        // The mapped range is whole slices; any pad past `bytes` sits at the
        // tail of that range (in ordinary device memory when `tail > 0`, or
        // in the carveout itself when `carveout == range`).
        let range = attic::range_bytes(bytes as u64).and_then(|range| usize::try_from(range).ok())
            .context("carveout range size overflow")?;
        anyhow::ensure!(carveout > 0 && carveout <= range, "carveout lease exceeds the arena");
        let mut buffer = CuteafdDeviceBuffer::default();
        let mut tail = 0usize;
        // SAFETY: the fds stay open in `lease` and the outputs are live locals
        // through this synchronous call; native imports, never closes, the fds.
        let status = unsafe { alloc_fn(range, fds.as_ptr(), sizes.as_ptr(), fds.len(), &mut buffer, &mut tail,
            kind, owner.as_ptr()) };
        self.status_to_result("cuteafd_alloc_carveout_device_buffer", status)?;
        let base = buffer.ptr as usize;
        let valid = tail.checked_add(carveout) == Some(range)
            && buffer.bytes == range
            && buffer.flags & DEVICE_BUFFER_FLAG_CARVEOUT != 0
            && base != 0
            && base.checked_add(range).is_some();
        if !valid {
            if !buffer.ptr.is_null() && buffer.flags & DEVICE_BUFFER_FLAG_CARVEOUT != 0 {
                if let Ok(free_fn) = self.cuteafd_free_device_buffer() {
                    // SAFETY: best-effort release of an unexpected native carveout mapping.
                    let _ = unsafe { free_fn(&mut buffer) };
                }
            }
            anyhow::bail!("carveout range differs from its lease");
        }
        let pad = range - bytes;
        // Callers see the arena's own extent; native frees the whole range by
        // its base, and the ledger tracks both physical slices and `pad`.
        buffer.bytes = bytes;
        memory_ledger::record_carveout_alloc(buffer.device_id, base, carveout, pad,
            memory_ledger::tag(memory_ledger::MemoryKind::Experts, "experts/spark-carveout"));
        if tail > 0 {
            memory_ledger::record_alloc(memory_ledger::Space::Device, buffer.device_id, base + carveout, tail, tag);
        }
        CARVEOUT_TAILS.lock().unwrap_or_else(|e| e.into_inner()).insert(base, (tail > 0).then_some(base + carveout));
        Ok((buffer, tail))
    }

    pub fn free_device_buffer(&self, buffer: &mut CuteafdDeviceBuffer) -> Result<()> {
        let free_fn: FreeDeviceBufferFn = self.cuteafd_free_device_buffer()?;
        let address = buffer.ptr as usize;
        let is_carveout = buffer.flags & DEVICE_BUFFER_FLAG_CARVEOUT != 0;
        self.retire_ordered_h2d_destinations(*buffer)?;
        let carveout_entry = if is_carveout {
            CARVEOUT_TAILS.lock().unwrap_or_else(|e| e.into_inner()).remove(&address)
        } else {
            None
        };
        let carveout_tail = carveout_entry.flatten();
        let pending = memory_ledger::begin_free(address);
        let pending_tail = carveout_tail.map(memory_ledger::begin_free);
        let trace = if memory_ledger::physical_observation::active() {
            memory_ledger::physical_observation::Span::begin(self, "device-free", pending.tag(), Some(buffer.bytes), Some(address))
        } else { None };
        // SAFETY: ordered uploads to this allocation (including interior views)
        // completed and released their sources before the native free.
        let status = unsafe { free_fn(buffer) };
        if status != CUTEAFD_STATUS_OK {
            drop(trace);
            if let Some(entry) = carveout_entry {
                CARVEOUT_TAILS.lock().unwrap_or_else(|e| e.into_inner()).entry(address).or_insert(entry);
            }
            if let Some(tail) = pending_tail { tail.restore(); }
            pending.restore();
            return self.status_to_result("cuteafd_free_device_buffer", status);
        }
        pending.commit();
        if let Some(tail) = pending_tail { tail.commit(); }
        if let Some(trace) = trace { trace.complete(None); }
        Ok(())
    }

    #[track_caller]
    pub fn cuda_stream_create(&self) -> Result<*mut c_void> {
        self.cuda_stream_create_at(None, std::panic::Location::caller())
    }

    /// Named control-plane origin for diagnostic evidence only. Not a memory
    /// ledger owner or an independently priced backing.
    #[track_caller]
    pub fn cuda_stream_create_named(&self, owner: &'static str) -> Result<*mut c_void> {
        self.cuda_stream_create_at(Some(owner), std::panic::Location::caller())
    }

    /// Preserve the source site of higher-level device-scoped constructors.
    pub fn cuda_stream_create_at(&self, owner: Option<&'static str>,
        site: &'static std::panic::Location<'static>) -> Result<*mut c_void> {
        let _failure_boundary = memory_ledger::fault::boundary();
        let create_fn: CudaStreamCreateFn = self.cuteafd_cuda_stream_create()?;
        let mut cuda_stream = std::ptr::null_mut();
        let trace = memory_ledger::physical_observation::Span::begin_at(self, "stream-create", None, None, None, owner, site);
        let status = unsafe { create_fn(&mut cuda_stream) };
        self.status_to_result("cuteafd_cuda_stream_create", status)?;
        let live = LIVE_STREAMS.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
        PEAK_STREAMS.fetch_max(live, std::sync::atomic::Ordering::SeqCst);
        if let Some(trace) = trace { trace.complete(Some(cuda_stream as usize)); }
        Ok(cuda_stream)
    }

    #[track_caller]
    pub unsafe fn cuda_stream_destroy(&self, cuda_stream: *mut c_void) -> Result<()> {
        let destroy_fn: CudaStreamDestroyFn = self.cuteafd_cuda_stream_destroy()?;
        let trace = memory_ledger::physical_observation::Span::begin(self, "stream-destroy", None, None, Some(cuda_stream as usize));
        let status = unsafe { destroy_fn(cuda_stream) };
        self.status_to_result("cuteafd_cuda_stream_destroy", status)?;
        LIVE_STREAMS.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        if let Some(trace) = trace { trace.complete(None); }
        Ok(())
    }

    /// Diagnostic drain of every stream on the calling thread's current CUDA device.
    pub fn cuda_device_synchronize(&self) -> Result<()> {
        let synchronize = self.cuteafd_cuda_device_synchronize()?;
        // SAFETY: the pinned native ABI takes no operands; this library owns the symbol.
        let status = unsafe { synchronize() };
        self.status_to_result("cuteafd_cuda_device_synchronize", status)
    }

    pub unsafe fn cuda_stream_synchronize(&self, cuda_stream: *mut c_void) -> Result<()> {
        let synchronize_fn: CudaStreamSynchronizeFn = self.cuteafd_cuda_stream_synchronize()?;
        let status = unsafe { synchronize_fn(cuda_stream) };
        self.status_to_result("cuteafd_cuda_stream_synchronize", status)
    }

    /// Poll completion without blocking the CUDA owner thread.
    /// The stream must remain live on the current CUDA device.
    pub unsafe fn cuda_stream_query(&self, cuda_stream: *mut c_void) -> Result<bool> {
        let query_fn: CudaStreamQueryFn = self.cuteafd_cuda_stream_query()?;
        let mut ready = 0;
        let status = unsafe { query_fn(cuda_stream, &mut ready) };
        self.status_to_result("cuteafd_cuda_stream_query", status)?;
        anyhow::ensure!(ready == 0 || ready == 1, "invalid CUDA stream query result");
        Ok(ready == 1)
    }

    pub unsafe fn cuda_stream_wait_event(
        &self,
        cuda_stream: *mut c_void,
        cuda_event: *mut c_void,
    ) -> Result<()> {
        let wait_fn: CudaStreamWaitEventFn = self.cuteafd_cuda_stream_wait_event()?;
        let status = unsafe { wait_fn(cuda_stream, cuda_event) };
        self.status_to_result("cuteafd_cuda_stream_wait_event", status)
    }

    pub fn cuda_event_create(&self) -> Result<*mut c_void> {
        let _failure_boundary = memory_ledger::fault::boundary();
        let create_fn: CudaEventCreateFn = self.cuteafd_cuda_event_create()?;
        let mut cuda_event = std::ptr::null_mut();
        let trace = memory_ledger::physical_observation::Span::begin(self, "event-create", None, None, None);
        let status = unsafe { create_fn(&mut cuda_event) };
        self.status_to_result("cuteafd_cuda_event_create", status)?;
        if let Some(trace) = trace { trace.complete(Some(cuda_event as usize)); }
        Ok(cuda_event)
    }

    /// Timing-disabled event for stream ordering only.
    pub fn cuda_event_create_ordering(&self) -> Result<*mut c_void> {
        let _failure_boundary = memory_ledger::fault::boundary();
        let create_fn: CudaEventCreateFn = self.cuteafd_cuda_event_create_ordering()?;
        let mut cuda_event = std::ptr::null_mut();
        let trace = memory_ledger::physical_observation::Span::begin(self, "event-create-ordering", None, None, None);
        let status = unsafe { create_fn(&mut cuda_event) };
        self.status_to_result("cuteafd_cuda_event_create_ordering", status)?;
        if let Some(trace) = trace { trace.complete(Some(cuda_event as usize)); }
        Ok(cuda_event)
    }

    /// An ordering event whose [`Self::cuda_event_synchronize`] sleeps until
    /// the device signals it instead of spinning: per-step host waits.
    pub fn cuda_event_create_blocking(&self) -> Result<*mut c_void> {
        let _failure_boundary = memory_ledger::fault::boundary();
        let create_fn: CudaEventCreateFn = self.cuteafd_cuda_event_create_blocking()?;
        let mut cuda_event = std::ptr::null_mut();
        // SAFETY: the output is a valid local; native writes it only on success.
        let trace = memory_ledger::physical_observation::Span::begin(self, "event-create-blocking", None, None, None);
        let status = unsafe { create_fn(&mut cuda_event) };
        self.status_to_result("cuteafd_cuda_event_create_blocking", status)?;
        if let Some(trace) = trace { trace.complete(Some(cuda_event as usize)); }
        Ok(cuda_event)
    }

    pub unsafe fn cuda_event_destroy(&self, cuda_event: *mut c_void) -> Result<()> {
        let destroy_fn: CudaEventDestroyFn = self.cuteafd_cuda_event_destroy()?;
        let trace = memory_ledger::physical_observation::Span::begin(self, "event-destroy", None, None, Some(cuda_event as usize));
        let status = unsafe { destroy_fn(cuda_event) };
        self.status_to_result("cuteafd_cuda_event_destroy", status)?;
        if let Some(trace) = trace { trace.complete(None); }
        Ok(())
    }

    pub unsafe fn cuda_event_record(
        &self,
        cuda_event: *mut c_void,
        cuda_stream: *mut c_void,
    ) -> Result<()> {
        let record_fn: CudaEventRecordFn = self.cuteafd_cuda_event_record()?;
        let status = unsafe { record_fn(cuda_event, cuda_stream) };
        self.status_to_result("cuteafd_cuda_event_record", status)
    }

    /// Records a retained event node when capturing, for graph-internal timing.
    /// # Safety
    /// The event and stream belong to the current device. Retain the event until
    /// every graph referencing it is drained and destroyed.
    pub unsafe fn cuda_event_record_external(
        &self,
        cuda_event: *mut c_void,
        cuda_stream: *mut c_void,
    ) -> Result<()> {
        let record_fn: CudaEventRecordFn = self.cuteafd_cuda_event_record_external()?;
        let status = unsafe { record_fn(cuda_event, cuda_stream) };
        self.status_to_result("cuteafd_cuda_event_record_external", status)
    }

    pub unsafe fn cuda_event_synchronize(&self, cuda_event: *mut c_void) -> Result<()> {
        let synchronize_fn: CudaEventSynchronizeFn = self.cuteafd_cuda_event_synchronize()?;
        let status = unsafe { synchronize_fn(cuda_event) };
        self.status_to_result("cuteafd_cuda_event_synchronize", status)
    }

    /// Whether `cuda_event`'s recorded work completed, without blocking; a
    /// never-recorded event is complete. Any host thread may call it once
    /// the event's device is current on that thread.
    ///
    /// # Safety
    /// `cuda_event` is a live event created by this library.
    pub unsafe fn cuda_event_query(&self, cuda_event: *mut c_void) -> Result<bool> {
        let query_fn = self.cuteafd_cuda_event_query()?;
        let mut ready = 0;
        let status = unsafe { query_fn(cuda_event, &mut ready) };
        self.status_to_result("cuteafd_cuda_event_query", status)?;
        anyhow::ensure!(ready == 0 || ready == 1, "invalid CUDA event query result");
        Ok(ready == 1)
    }

    /// Queues on `cuda_stream` a wait until the mapped pinned host word
    /// `word` reaches `value` (cyclic `>=`); later work on the stream starts
    /// after it. Captures into graphs.
    ///
    /// # Safety
    /// `cuda_stream` is live on the current device and `word` is an aligned
    /// u32 of a live mapped host allocation (`alloc_host_buffer`) that outlives
    /// every queued wait. Some host thread must eventually store a satisfying
    /// value, or the stream never drains.
    pub unsafe fn cuda_stream_wait_value32(&self, cuda_stream: *mut c_void, word: *const u32, value: u32)
        -> Result<()> {
        let wait_fn = self.cuteafd_cuda_stream_wait_value32()?;
        let status = unsafe { wait_fn(cuda_stream, word, value) };
        self.status_to_result("cuteafd_cuda_stream_wait_value32", status)
    }

    /// Queues on `cuda_stream` a store of `value` to the mapped pinned host
    /// word `word`, after (and fenced behind) the stream's earlier work.
    ///
    /// # Safety
    /// As [`Self::cuda_stream_wait_value32`]; the word outlives the queued store.
    pub unsafe fn cuda_stream_write_value32(&self, cuda_stream: *mut c_void, word: *mut u32, value: u32)
        -> Result<()> {
        let write_fn = self.cuteafd_cuda_stream_write_value32()?;
        let status = unsafe { write_fn(cuda_stream, word, value) };
        self.status_to_result("cuteafd_cuda_stream_write_value32", status)
    }

    pub unsafe fn cuda_event_elapsed_ms(
        &self,
        start_event: *mut c_void,
        end_event: *mut c_void,
    ) -> Result<f32> {
        let elapsed_fn: CudaEventElapsedMsFn = self.cuteafd_cuda_event_elapsed_ms()?;
        let mut out_ms = 0.0_f32;
        let status = unsafe { elapsed_fn(start_event, end_event, &mut out_ms) };
        self.status_to_result("cuteafd_cuda_event_elapsed_ms", status)?;
        Ok(out_ms)
    }

    /// # Safety
    /// The closure submits only to the given live stream on the current device.
    pub unsafe fn cuda_graph_census_call<T>(&self, stream: *mut c_void, bank: &std::ffi::CStr,
        rows: usize, replay: bool, arm: u8, call: impl FnOnce() -> Result<T>) -> Result<T> {
        // SAFETY: the caller retains the stream and device through both records.
        let token = unsafe { self.cuda_graph_census_begin(stream, bank, rows as u64, replay, arm)? };
        struct Span<'a> { library: &'a NativeLibrary, token: *mut c_void }
        impl Span<'_> {
            fn finish(&mut self) -> Result<()> {
                let token = std::mem::replace(&mut self.token, std::ptr::null_mut());
                if token.is_null() { return Ok(()); }
                // SAFETY: the closure contract preserves the token's stream/device.
                unsafe { self.library.cuda_graph_census_end(token) }
            }
        }
        impl Drop for Span<'_> {
            fn drop(&mut self) {
                if let Err(error) = self.finish() {
                    tracing::error!(%error, "closing graph census span during unwind");
                }
            }
        }
        let mut span = Span { library: self, token };
        let started = std::time::Instant::now();
        let result = call();
        let host_ns = started.elapsed().as_nanos() as u64;
        let ended = span.finish();
        if !token.is_null() {
            tracing::info!(target: "cuteafd::graph_capture", bank = %bank.to_string_lossy(), rows,
                replay, arm, host_ns, "graph census wrapper call");
        }
        result.and_then(|value| ended.map(|()| value))
    }

    /// # Safety
    /// Stream belongs to the current device and remains live through census_end.
    pub unsafe fn cuda_graph_census_begin(&self, stream: *mut c_void,
        bank: &std::ffi::CStr, rows: u64, replay: bool, arm: u8) -> Result<*mut c_void> {
        type Begin = unsafe extern "C" fn(*mut c_void, *const std::ffi::c_char, u64, i32, i32, *mut *mut c_void) -> CuteafdStatus;
        let begin: Begin = self.cuteafd_cuda_graph_census_begin()?;
        let mut token = std::ptr::null_mut();
        let status = unsafe { begin(stream, bank.as_ptr(), rows, i32::from(replay), i32::from(arm), &mut token) };
        self.status_to_result("cuteafd_cuda_graph_census_begin", status)?;
        Ok(token)
    }

    /// # Safety
    /// Token is the unconsumed result of census_begin on the current device.
    pub unsafe fn cuda_graph_census_end(&self, token: *mut c_void) -> Result<()> {
        type End = unsafe extern "C" fn(*mut c_void) -> CuteafdStatus;
        let end: End = self.cuteafd_cuda_graph_census_end()?;
        let status = unsafe { end(token) };
        self.status_to_result("cuteafd_cuda_graph_census_end", status)
    }

    /// Opens an NVTX range named `name` on this thread (closed by [`Self::nvtx_range_pop`]).
    pub fn nvtx_range_push(&self, name: &std::ffi::CStr) -> Result<()> {
        let push = self.cuteafd_nvtx_range_push()?;
        // SAFETY: the export copies the NUL-terminated name before returning.
        let status = unsafe { push(name.as_ptr()) };
        self.status_to_result("cuteafd_nvtx_range_push", status)
    }

    /// Closes this thread's innermost NVTX range.
    pub fn nvtx_range_pop(&self) -> Result<()> {
        let pop = self.cuteafd_nvtx_range_pop()?;
        // SAFETY: the export takes no arguments.
        let status = unsafe { pop() };
        self.status_to_result("cuteafd_nvtx_range_pop", status)
    }

    #[track_caller]
    pub unsafe fn cuda_graph_begin_capture(&self, cuda_stream: *mut c_void) -> Result<()> {
        let site = std::panic::Location::caller();
        {
            let mut sites = GRAPH_CAPTURE_SITES.lock().unwrap_or_else(|p| p.into_inner());
            match sites.iter_mut().find(|(l, _)| std::ptr::eq(*l, site)) {
                Some((_, n)) => *n += 1,
                None => sites.push((site, 1)),
            }
        }
        let begin_capture_fn: CudaGraphBeginCaptureFn = self.cuteafd_cuda_graph_begin_capture()?;
        let status = unsafe { begin_capture_fn(cuda_stream) };
        GRAPH_CAPTURES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.status_to_result("cuteafd_cuda_graph_begin_capture", status)
    }

    #[track_caller]
    pub unsafe fn cuda_graph_end_capture(&self, cuda_stream: *mut c_void) -> Result<*mut c_void> {
        let _failure_boundary = memory_ledger::fault::boundary();
        let _budget_guard = coordinator_gpu_budget().map(|_| GPU_BUDGET_ALLOCATION.lock()
            .unwrap_or_else(|e| e.into_inner()));
        let end_capture_fn: CudaGraphEndCaptureFn = self.cuteafd_cuda_graph_end_capture()?;
        let before = self.mps_graph_before()?;
        let mut cuda_graph_exec = std::ptr::null_mut();
        let status = unsafe { end_capture_fn(cuda_stream, &mut cuda_graph_exec) };
        self.status_to_result("cuteafd_cuda_graph_end_capture", status)?;
        if let Err(error) = self.mps_graph_book(before, cuda_graph_exec) {
            // SAFETY: the executable has never launched.
            unsafe { self.cuda_graph_exec_destroy(cuda_graph_exec)? };
            return Err(error);
        }
        if std::env::var_os("CUTEAFD_GRAPH_CENSUS").is_some_and(|value| value == "1") {
            tracing::info!(target: "cuteafd::graph_capture", exec = ?cuda_graph_exec,
                site = %std::panic::Location::caller(), "graph census executable site");
        }
        if coordinator_gpu_budget().is_some() {
            if let Err(error) = self.cuda_memory_info() {
                // SAFETY: capture ended and this executable has never launched;
                // destroying it cannot invalidate queued graph work.
                unsafe { self.cuda_graph_exec_destroy(cuda_graph_exec)? };
                return Err(error.context("graph executable exceeds coordinator GPU budget"));
            }
        }
        Ok(cuda_graph_exec)
    }


    /// Correctness-oracle bypass; serving uses the guarded topology capture.
    /// # Safety
    /// The test owns the stream capture and retains every captured pointer.
    #[cfg(any(test, feature = "test-support"))]
    pub unsafe fn cuda_graph_end_capture_for_test(&self, stream: *mut c_void) -> Result<*mut c_void> {
        // SAFETY: the test-only export has this fixed C ABI; self retains its DSO.
        let end = unsafe { self.lib.get::<unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> CuteafdStatus>(b"cuteafd_cuda_graph_end_capture_for_test")? };
        let mut exec = std::ptr::null_mut();
        // SAFETY: caller owns capture; output is a valid local pointer.
        let status = unsafe { end(stream, &mut exec) };
        self.status_to_result("cuteafd_cuda_graph_end_capture_for_test", status)?;
        Ok(exec)
    }

    /// # Safety
    /// The stream is in capture mode and all captured storage remains live.
    pub unsafe fn cuda_graph_end_capture_topology(&self, stream: *mut c_void)
        -> Result<(*mut c_void, usize, usize, bool, Option<String>)> {
        let _failure_boundary = memory_ledger::fault::boundary();
        let _budget_guard = coordinator_gpu_budget().map(|_| GPU_BUDGET_ALLOCATION.lock()
            .unwrap_or_else(|e| e.into_inner()));
        let end = self.cuteafd_cuda_graph_end_capture_topology()?;
        let before = self.mps_graph_before()?;
        let (mut exec, mut nodes, mut width, mut spans) = (std::ptr::null_mut(), 0, 0, 0);
        // SAFETY: outputs are valid and stream's capture is caller-owned.
        let status = unsafe { end(stream, &mut exec, &mut nodes, &mut width, &mut spans) };
        if status == CUTEAFD_STATUS_GRAPH_TOO_SMALL {
            return Err(SmallGraphCapture { nodes }.into());
        }
        self.status_to_result("cuteafd_cuda_graph_end_capture_topology", status)?;
        if let Err(error) = self.mps_graph_book(before, exec) {
            // SAFETY: the executable has never launched.
            unsafe { self.cuda_graph_exec_destroy(exec)? };
            return Err(error);
        }
        let inspection_error = (width == 0).then(|| self.last_error().unwrap_or_default());
        if coordinator_gpu_budget().is_some() {
            if let Err(error) = self.cuda_memory_info() {
                // SAFETY: the executable has not launched and owns no queued work.
                unsafe { self.cuda_graph_exec_destroy(exec)? };
                return Err(error.context("graph executable exceeds coordinator GPU budget"));
            }
        }
        Ok((exec, nodes, width, spans != 0, inspection_error))
    }

    pub unsafe fn cuda_graph_launch(
        &self,
        cuda_graph_exec: *mut c_void,
        cuda_stream: *mut c_void,
    ) -> Result<()> {
        let launch_fn: CudaGraphLaunchFn = self.cuteafd_cuda_graph_launch()?;
        let status = unsafe { launch_fn(cuda_graph_exec, cuda_stream) };
        self.status_to_result("cuteafd_cuda_graph_launch", status)
    }



    pub unsafe fn cuda_graph_exec_destroy(&self, cuda_graph_exec: *mut c_void) -> Result<()> {
        let destroy_fn: CudaGraphExecDestroyFn = self.cuteafd_cuda_graph_exec_destroy()?;
        let status = unsafe { destroy_fn(cuda_graph_exec) };
        self.status_to_result("cuteafd_cuda_graph_exec_destroy", status)?;
        MPS_SELF.lock().unwrap_or_else(|e| e.into_inner()).graphs.remove(&(cuda_graph_exec as usize));
        Ok(())
    }






















    /// Blocking default-stream upload for fresh storage or a destination whose
    /// prior consumers have completed. A reusable pinned window is bounded by
    /// [`SYNC_H2D_CHUNK_BYTES`], regardless of source size. This does not join
    /// nonblocking streams; use `copy_h2d_ordered` for queued workspace reuse.
    pub fn copy_h2d(&self, dst: CuteafdDeviceBuffer, src: &[u8]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        if src.len() > dst.bytes {
            anyhow::bail!(
                "cuteafd_copy_h2d staged source byte count {} exceeds destination device buffer bytes {}",
                src.len(),
                dst.bytes
            );
        }
        let mut staging = self
            .sync_h2d_staging
            .lock()
            .map_err(|_| anyhow::anyhow!("synchronous H2D pinned staging lock is poisoned"))?;
        let staging = staging.ensure(self, src.len().min(SYNC_H2D_CHUNK_BYTES))?;
        for (index, chunk) in src.chunks(SYNC_H2D_CHUNK_BYTES).enumerate() {
            let offset = index * SYNC_H2D_CHUNK_BYTES;
            let destination = CuteafdDeviceBuffer { ptr: dst.ptr.wrapping_byte_add(offset),
                bytes: dst.bytes - offset, ..dst };
            // SAFETY: the private pinned window holds this chunk; the blocking
            // native copy finishes before the next chunk reuses that window.
            unsafe {
                std::ptr::copy_nonoverlapping(chunk.as_ptr(), staging.ptr.cast::<u8>(), chunk.len());
                self.copy_h2d_raw_ptr(destination, staging.ptr.cast(), chunk.len())?;
            }
        }
        Ok(())
    }

    /// Create the pinned staging and fence for ordered uploads into `dst` on
    /// `stream`, sized to all of `dst`, without copying. Ports that reuse a
    /// destination mid-call (while peer waits are queued) reserve it before
    /// readiness, so no upload ever allocates host memory under queued work.
    /// Reserving an existing entry of at least this capacity is a no-op.
    ///
    /// # Safety
    /// Same contract as [`Self::copy_h2d_ordered`].
    pub unsafe fn reserve_h2d_ordered(&self, dst: CuteafdDeviceBuffer, stream: *mut c_void) -> Result<()> {
        anyhow::ensure!(!dst.ptr.is_null() && dst.bytes > 0, "ordered H2D reservation is empty or null");
        anyhow::ensure!(!self.is_quarantined_after_failed_drain(), "ordered H2D library is quarantined");
        let device = self.cuda_get_device()?;
        let mut entries = self.ordered_h2d_staging.lock()
            .map_err(|_| anyhow::anyhow!("ordered H2D staging lock is poisoned"))?;
        self.ordered_h2d_entry(&mut entries, (device, stream as usize, dst.ptr as usize), dst.bytes)?;
        Ok(())
    }

    /// The entry for `key`, created with staging for `capacity` bytes. An
    /// existing entry never grows: replacing pinned staging frees host memory
    /// (cudaFreeHost synchronizes the device), which deadlocks against a
    /// queued peer wait. A larger source is refused; pass the destination's
    /// whole admitted extent on first use, or reserve it at startup.
    fn ordered_h2d_entry<'e>(&self,
        entries: &'e mut std::collections::BTreeMap<(i32, usize, usize), OrderedH2DStaging>,
        key: (i32, usize, usize), capacity: usize) -> Result<&'e mut OrderedH2DStaging> {
        if let Some(entry) = entries.get(&key) {
            anyhow::ensure!(capacity <= entry.staging.buffer.bytes,
                "ordered H2D upload of {capacity} bytes exceeds the {}-byte staging reserved for its \
                 destination; size the first upload or reservation by the destination's whole extent",
                entry.staging.buffer.bytes);
        } else {
            let event = self.cuda_event_create_ordering()?;
            let mut staging = SyncH2DStagingBuffer::default();
            if let Err(error) = staging.ensure(self, capacity) {
                // SAFETY: the fresh event was never recorded.
                let _ = unsafe { self.cuda_event_destroy(event) };
                return Err(error);
            }
            entries.insert(key, OrderedH2DStaging { staging, event, pending: false });
        }
        Ok(entries.get_mut(&key).expect("ordered upload entry present"))
    }

    /// Upload after prior consumers on `stream`, retaining the pinned source
    /// until the copy's event completes. Unlike default-stream copy_h2d, this
    /// permits workspace reuse while previous compute is still queued.
    ///
    /// The first upload into a destination sizes its staging to `dst.bytes`
    /// (pass the whole admitted buffer, not a view narrowed to `src`); later
    /// uploads reuse it and never reallocate (see [`Self::reserve_h2d_ordered`]).
    ///
    /// # Safety
    /// `dst` and `stream` belong to the current device and remain live through
    /// queued work. Every reader/writer of dst is ordered on this stream (or
    /// joined onto it by an event); this call is outside graph capture.
    pub unsafe fn copy_h2d_ordered(&self, dst: CuteafdDeviceBuffer, src: &[u8], stream: *mut c_void) -> Result<()> {
        // SAFETY: forwarded unchanged; the caller upholds this function's contract.
        unsafe { self.copy_h2d_ordered_with(dst, src, stream, false) }
    }

    /// As [`Self::copy_h2d_ordered`], for a destination [`Self::reserve_h2d_ordered`]
    /// reserved at startup on this stream: an unreserved destination is refused
    /// with [`UnreservedOrderedH2D`] instead of creating an event and pinned
    /// staging inside a serving step (#2544).
    ///
    /// # Safety
    /// Same contract as [`Self::copy_h2d_ordered`].
    pub unsafe fn copy_h2d_reserved(&self, dst: CuteafdDeviceBuffer, src: &[u8], stream: *mut c_void) -> Result<()> {
        // SAFETY: forwarded unchanged; the caller upholds this function's contract.
        unsafe { self.copy_h2d_ordered_with(dst, src, stream, true) }
    }

    unsafe fn copy_h2d_ordered_with(&self, dst: CuteafdDeviceBuffer, src: &[u8], stream: *mut c_void,
        reserved: bool) -> Result<()> {
        if src.is_empty() { return Ok(()); }
        anyhow::ensure!(!dst.ptr.is_null() && src.len() <= dst.bytes, "ordered H2D destination is too small or null");
        anyhow::ensure!(!self.is_quarantined_after_failed_drain(), "ordered H2D library is quarantined");
        let device = self.cuda_get_device()?;
        let mut entries = self.ordered_h2d_staging.lock()
            .map_err(|_| anyhow::anyhow!("ordered H2D staging lock is poisoned"))?;
        let key = (device, stream as usize, dst.ptr as usize);
        if reserved && !entries.contains_key(&key) {
            return Err(UnreservedOrderedH2D { device, stream: key.1, ptr: key.2 }.into());
        }
        let capacity = if entries.contains_key(&key) { src.len() } else { dst.bytes };
        let entry = self.ordered_h2d_entry(&mut entries, key, capacity)?;
        if entry.pending {
            // SAFETY: this entry owns the event recorded after its last copy.
            if let Err(error) = unsafe { self.cuda_event_synchronize(entry.event) } {
                self.quarantine_module_after_failed_drain();
                return Err(error);
            }
            entry.pending = false;
        }
        let staging = entry.staging.buffer;
        // SAFETY: pinned staging is private, holds src (checked by ordered_h2d_entry),
        // and its last reader completed.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), staging.ptr.cast::<u8>(), src.len()); }
        entry.pending = true;
        // SAFETY: caller supplies live stream/destination; the entry retains the source.
        let queued = unsafe { self.copy_host_buffer_h2d_async(dst, staging, src.len(), stream)
            .and_then(|()| self.cuda_event_record(entry.event, stream)) };
        if let Err(error) = queued {
            // A failed enqueue/record can still leave work queued without a usable fence.
            // SAFETY: caller retains the stream, and staging stays owned during the drain.
            if unsafe { self.cuda_stream_synchronize(stream) }.is_err() {
                self.quarantine_module_after_failed_drain();
            } else {
                entry.pending = false;
            }
            return Err(error);
        }
        Ok(())
    }

    fn retire_ordered_h2d_destinations(&self, buffer: CuteafdDeviceBuffer) -> Result<()> {
        anyhow::ensure!(!self.is_quarantined_after_failed_drain(), "ordered H2D library is quarantined");
        let start = buffer.ptr as usize;
        if start == 0 || buffer.bytes == 0 { return Ok(()); }
        let end = start.checked_add(buffer.bytes).context("ordered H2D destination range overflow")?;
        let mut entries = self.ordered_h2d_staging.lock()
            .map_err(|_| anyhow::anyhow!("ordered H2D staging lock is poisoned"))?;
        let keys = entries.range((buffer.device_id, 0, 0)..=(buffer.device_id, usize::MAX, usize::MAX))
            .filter_map(|(&key, _)| (start <= key.2 && key.2 < end).then_some(key))
            .collect::<Vec<_>>();
        if keys.is_empty() { return Ok(()); }
        let previous = self.cuda_get_device()?;
        let retired = (|| -> Result<()> {
            self.cuda_set_device(buffer.device_id)?;
            // Prove every stream's completion before releasing any source.
            for key in &keys {
                let entry = entries.get_mut(key).expect("ordered upload destination present");
                if entry.pending {
                    // SAFETY: this entry retains its live event and pinned source.
                    unsafe { self.cuda_event_synchronize(entry.event)?; }
                    entry.pending = false;
                }
            }
            for key in &keys {
                let entry = entries.get_mut(key).expect("ordered upload destination present");
                // SAFETY: all copies into this allocation completed above.
                unsafe { self.cuda_event_destroy(entry.event)?; }
                entry.event = std::ptr::null_mut();
                entry.staging.release_with_library(self);
                entries.remove(key);
            }
            Ok(())
        })();
        let restored = self.cuda_set_device(previous);
        let result = retired.and(restored);
        if result.is_err() { self.quarantine_module_after_failed_drain(); }
        result
    }

    fn release_ordered_h2d_staging(&self) -> Result<()> {
        let mut entries = self.ordered_h2d_staging.lock()
            .map_err(|_| anyhow::anyhow!("ordered H2D staging lock is poisoned"))?;
        if entries.is_empty() { return Ok(()); }
        let previous = self.cuda_get_device()?;
        let drained = (|| -> Result<()> {
            // Prove all completions before releasing any source or module code.
            for ((device, _, _), entry) in entries.iter_mut() {
                self.cuda_set_device(*device)?;
                if entry.pending {
                    // SAFETY: the entry owns this live event on its recorded device.
                    unsafe { self.cuda_event_synchronize(entry.event)?; }
                    entry.pending = false;
                }
            }
            for ((device, _, _), entry) in entries.iter_mut() {
                self.cuda_set_device(*device)?;
                entry.staging.release_with_library(self);
                // SAFETY: all pending copies completed; this event is owned by the entry.
                unsafe { self.cuda_event_destroy(entry.event)?; }
                entry.event = std::ptr::null_mut();
            }
            entries.clear();
            Ok(())
        })();
        let restored = self.cuda_set_device(previous);
        drained.and(restored)
    }

    pub fn copy_host_buffer_h2d(
        &self,
        dst: CuteafdDeviceBuffer,
        src: CuteafdHostBuffer,
        bytes: usize,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        if src.ptr.is_null() {
            anyhow::bail!("cuteafd_copy_h2d pinned source host buffer is null");
        }
        if dst.ptr.is_null() {
            anyhow::bail!("cuteafd_copy_h2d destination device buffer is null");
        }
        if bytes > src.bytes {
            anyhow::bail!(
                "cuteafd_copy_h2d pinned source byte count {bytes} exceeds host buffer bytes {}",
                src.bytes
            );
        }
        if bytes > dst.bytes {
            anyhow::bail!(
                "cuteafd_copy_h2d pinned source byte count {bytes} exceeds destination device buffer bytes {}",
                dst.bytes
            );
        }
        unsafe { self.copy_h2d_raw_ptr(dst, src.ptr as *const c_void, bytes) }
    }

    unsafe fn copy_h2d_raw_ptr(
        &self,
        dst: CuteafdDeviceBuffer,
        src: *const c_void,
        bytes: usize,
    ) -> Result<()> {
        let copy_fn: CopyH2DFn = self.cuteafd_copy_h2d()?;
        let status = unsafe { copy_fn(dst, src, bytes) };
        self.status_to_result("cuteafd_copy_h2d", status)
    }

    pub unsafe fn copy_host_buffer_h2d_async(
        &self,
        dst: CuteafdDeviceBuffer,
        src: CuteafdHostBuffer,
        bytes: usize,
        cuda_stream: *mut c_void,
    ) -> Result<()> {
        if src.ptr.is_null() {
            anyhow::bail!("cuteafd_copy_h2d_async pinned source host buffer is null");
        }
        if bytes > src.bytes {
            anyhow::bail!(
                "cuteafd_copy_h2d_async pinned source byte count {bytes} exceeds host buffer bytes {}",
                src.bytes
            );
        }
        let copy_fn: CopyH2DAsyncFn = self.cuteafd_copy_h2d_async()?;
        let status = unsafe { copy_fn(dst, src.ptr as *const c_void, bytes, cuda_stream) };
        self.status_to_result("cuteafd_copy_h2d_async", status)
    }

    pub unsafe fn copy_host_buffers_h2d_batch_async(
        &self,
        dsts: &[CuteafdDeviceBuffer],
        srcs: &[CuteafdHostBuffer],
        bytes: &[usize],
        cuda_stream: *mut c_void,
    ) -> Result<()> {
        let context = "cuteafd_copy_h2d_batch_async";
        if dsts.is_empty() {
            return Ok(());
        }
        if dsts.len() != srcs.len() || dsts.len() != bytes.len() {
            anyhow::bail!(
                "{context} array lengths differ: dsts={} srcs={} bytes={}",
                dsts.len(),
                srcs.len(),
                bytes.len()
            );
        }
        if cuda_stream.is_null() {
            anyhow::bail!("{context} requires a non-default CUDA stream");
        }
        for (index, ((dst, src), &entry_bytes)) in dsts.iter().zip(srcs).zip(bytes).enumerate() {
            if entry_bytes == 0 {
                anyhow::bail!("{context} entry {index} is empty");
            }
            if src.ptr.is_null() {
                anyhow::bail!("{context} entry {index} source host buffer is null");
            }
            if entry_bytes > src.bytes {
                anyhow::bail!(
                    "{context} entry {index} byte count {entry_bytes} exceeds host buffer bytes {}",
                    src.bytes
                );
            }
            // Format the context only on failure: a fine-grained slot has
            // thousands of entries.
            if dst.ptr.is_null() || dst.bytes < entry_bytes {
                validate_device_buffer_bytes(
                    &format!("{context} entry {index} destination"),
                    *dst,
                    entry_bytes,
                )?;
            }
        }
        if dsts.len() > cuda_runtime::HOST_TO_DEVICE_BATCH_MAX_COPIES {
            // No batch call for a long host-to-device list (see the constant): one ordered single
            // copy per entry on the same stream. Entries are never joined, because views carry no
            // allocation identity: two that touch may belong to different allocations.
            let single: CopyH2DAsyncFn = self.cuteafd_copy_h2d_async()?;
            return host_to_device_singles(dsts, srcs, bytes, |dst, src, len| {
                // SAFETY: the caller's contract for this entry; a failure leaves earlier copies
                // queued on the caller's stream, which it drains as after any failed submission.
                let status = unsafe { single(dst, src, len, cuda_stream) };
                self.status_to_result("cuteafd_copy_h2d_async (entry of cuteafd_copy_h2d_batch_async)", status)
            });
        }
        const STACK_COPIES: usize = 12;
        let mut small = [std::ptr::null(); STACK_COPIES];
        let large;
        let source_ptrs = if srcs.len() <= small.len() {
            for (ptr, source) in small.iter_mut().zip(srcs) {
                *ptr = source.ptr.cast_const();
            }
            &small[..srcs.len()]
        } else {
            large = srcs.iter().map(|source| source.ptr.cast_const()).collect::<Vec<_>>();
            &large
        };
        let copy_fn: CopyH2DBatchAsyncFn = self.cuteafd_copy_h2d_batch_async()?;
        // SAFETY: caller retains the backing bytes; the native call borrows these arrays only here.
        let status = unsafe {
            copy_fn(
                dsts.as_ptr(),
                source_ptrs.as_ptr(),
                bytes.as_ptr(),
                dsts.len(),
                cuda_stream,
            )
        };
        self.status_to_result(context, status)
    }

    pub unsafe fn copy_host_buffer_h2d_2d_async(
        &self,
        dst: CuteafdDeviceBuffer,
        dst_pitch_bytes: usize,
        src: CuteafdHostBuffer,
        src_pitch_bytes: usize,
        width_bytes: usize,
        rows: usize,
        cuda_stream: *mut c_void,
    ) -> Result<()> {
        let context = "cuteafd_copy_h2d_2d_async";
        if width_bytes == 0 || rows == 0 {
            return Ok(());
        }
        if src.ptr.is_null() {
            anyhow::bail!("{context} pinned source host buffer is null");
        }
        if dst_pitch_bytes < width_bytes || src_pitch_bytes < width_bytes {
            anyhow::bail!("{context} pitch must be at least the row width");
        }
        let dst_required = (rows - 1)
            .checked_mul(dst_pitch_bytes)
            .and_then(|bytes| bytes.checked_add(width_bytes))
            .context("2D H2D destination byte span overflow")?;
        let src_required = (rows - 1)
            .checked_mul(src_pitch_bytes)
            .and_then(|bytes| bytes.checked_add(width_bytes))
            .context("2D H2D source byte span overflow")?;
        validate_device_buffer_bytes(&format!("{context} destination"), dst, dst_required)?;
        if src_required > src.bytes {
            anyhow::bail!(
                "{context} source byte span {src_required} exceeds host buffer bytes {}",
                src.bytes
            );
        }
        let copy_fn: CopyH2D2DAsyncFn = self.cuteafd_copy_h2d_2d_async()?;
        let status = unsafe {
            copy_fn(
                dst,
                dst_pitch_bytes,
                src.ptr as *const c_void,
                src_pitch_bytes,
                width_bytes,
                rows,
                cuda_stream,
            )
        };
        self.status_to_result(context, status)
    }

    /// Copy `dst.len()` bytes from `src` to host memory, ordered after all prior
    /// work on `cuda_stream` and synchronizing only `cuda_stream` (never device-wide).
    ///
    /// Engine streams are created with `cudaStreamNonBlocking`, which does not
    /// synchronize with CUDA's legacy default stream (`cudaMemcpy`). Taking the
    /// producing stream prevents unordered host reads by construction; passing a
    /// null stream is rejected.
    ///
    /// For buffers with no in-flight non-blocking stream writes (committed static
    /// weights at load time, synchronous `copy_h2d`/`copy_d2d` fixtures, CPU-only
    /// builds, or after an explicit device drain), use [`Self::copy_d2h_quiescent`].
    ///
    /// # Safety
    /// `cuda_stream` must be a live, non-null CUDA stream on the current device
    /// that produced `src` (or joined its producer via an event), `src` must remain
    /// live through this call, and `cuda_stream` must not be capturing a graph.
    pub unsafe fn copy_d2h(
        &self,
        dst: &mut [u8],
        src: CuteafdDeviceBuffer,
        cuda_stream: *mut c_void,
    ) -> Result<()> {
        if cuda_stream.is_null() {
            anyhow::bail!(
                "cuteafd_copy_d2h requires a non-null producing CUDA stream; \
                 use copy_d2h_quiescent only when no stream work is in flight"
            );
        }
        let copy_fn: CopyD2HFn = self.cuteafd_copy_d2h()?;
        let status = unsafe { copy_fn(dst.as_mut_ptr().cast(), src, dst.len(), cuda_stream) };
        self.status_to_result("cuteafd_copy_d2h", status)
    }

    /// Copy `dst.len()` bytes from a quiescent device buffer with no in-flight
    /// non-blocking stream writes (e.g. committed static weights at load time,
    /// synchronous `copy_h2d`/`copy_d2d` fixtures, CPU-only builds, or after an
    /// explicit device drain).
    ///
    /// Uses CUDA's legacy default stream (`cudaMemcpy`), which does **not** wait
    /// for `cudaStreamNonBlocking` engine streams. Never call this for a buffer
    /// written on an engine or copy stream; pass the producing stream to
    /// [`Self::copy_d2h`] instead.
    pub fn copy_d2h_quiescent(&self, dst: &mut [u8], src: CuteafdDeviceBuffer) -> Result<()> {
        let copy_fn: CopyD2HQuiescentFn = self.cuteafd_copy_d2h_quiescent()?;
        let status = unsafe { copy_fn(dst.as_mut_ptr().cast(), src, dst.len()) };
        self.status_to_result("cuteafd_copy_d2h_quiescent", status)
    }

    /// Frees the pinned staging buffer [`Self::copy_h2d`] grows up to
    /// [`SYNC_H2D_CHUNK_BYTES`]. Loaders call this once their weights are resident: the buffer
    /// otherwise stays pinned for the life of the process (on GB10 it is the
    /// same unified memory the experts live in). Later copies reallocate it.
    pub fn release_sync_h2d_staging(&self) -> Result<usize> {
        let mut staging = self
            .sync_h2d_staging
            .lock()
            .map_err(|_| anyhow::anyhow!("synchronous H2D pinned staging lock is poisoned"))?;
        if staging.buffer.ptr.is_null() {
            return Ok(0);
        }
        let bytes = staging.buffer.bytes;
        self.free_host_buffer(&mut staging.buffer)
            .context("freeing synchronous H2D pinned staging buffer")?;
        staging.buffer = CuteafdHostBuffer::default();
        Ok(bytes)
    }

    /// End startup's synchronous-upload lifetime. Nonempty [`Self::copy_h2d`]
    /// calls then fail instead of recreating unadmitted pinned storage. Ordered
    /// uploads and direct uploads from separately admitted pinned owners remain valid.
    pub fn seal_sync_h2d_staging(&self) -> Result<usize> {
        let mut staging = self.sync_h2d_staging.lock()
            .map_err(|_| anyhow::anyhow!("synchronous H2D pinned staging lock is poisoned"))?;
        staging.sealed = true;
        if staging.buffer.ptr.is_null() { return Ok(0); }
        let bytes = staging.buffer.bytes;
        self.free_host_buffer(&mut staging.buffer)
            .context("freeing startup synchronous H2D pinned staging buffer")?;
        staging.buffer = CuteafdHostBuffer::default();
        Ok(bytes)
    }

    /// Inspect the current synchronous upload backing without allocating or waiting.
    /// The descriptor borrows this library's storage and must not outlive it.
    pub fn sync_h2d_staging_buffer(&self) -> Result<Option<CuteafdHostBuffer>> {
        let staging = self.sync_h2d_staging.lock()
            .map_err(|_| anyhow::anyhow!("synchronous H2D pinned staging lock is poisoned"))?;
        Ok((!staging.buffer.ptr.is_null()).then_some(staging.buffer))
    }

    /// Inspect an existing ordered-upload backing. An unused destination is absent;
    /// observing it never creates staging, records an event or changes the device.
    pub fn ordered_h2d_staging_buffer(&self, dst: CuteafdDeviceBuffer,
        stream: *mut c_void) -> Result<Option<CuteafdHostBuffer>> {
        let entries = self.ordered_h2d_staging.lock()
            .map_err(|_| anyhow::anyhow!("ordered H2D staging lock is poisoned"))?;
        Ok(entries.get(&(dst.device_id, stream as usize, dst.ptr as usize))
            .map(|entry| entry.staging.buffer))
    }

    #[cfg(test)]
    fn sync_h2d_staging_snapshot(&self) -> Option<(usize, usize)> {
        let staging = self.sync_h2d_staging.lock().ok()?;
        (!staging.buffer.ptr.is_null())
            .then_some((staging.buffer.ptr as usize, staging.buffer.bytes))
    }

    /// Copy initialized device storage and wait for the copy to complete.
    /// Producers must have completed before this call; subsequent consumers
    /// may use any stream. Use `copy_d2d_async` for explicitly ordered work.
    pub fn copy_d2d(
        &self,
        dst: CuteafdDeviceBuffer,
        src: CuteafdDeviceBuffer,
        bytes: usize,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        if dst.ptr.is_null() {
            anyhow::bail!("cuteafd_copy_d2d destination device buffer is null");
        }
        if src.ptr.is_null() {
            anyhow::bail!("cuteafd_copy_d2d source device buffer is null");
        }
        if bytes > dst.bytes {
            anyhow::bail!(
                "cuteafd_copy_d2d byte count {bytes} exceeds destination device buffer bytes {}",
                dst.bytes
            );
        }
        if bytes > src.bytes {
            anyhow::bail!(
                "cuteafd_copy_d2d byte count {bytes} exceeds source device buffer bytes {}",
                src.bytes
            );
        }
        let copy_fn: CopyD2DFn = self.cuteafd_copy_d2d()?;
        let status = unsafe { copy_fn(dst, src, bytes) };
        self.status_to_result("cuteafd_copy_d2d", status)
    }

    pub unsafe fn copy_h2d_async(
        &self,
        dst: CuteafdDeviceBuffer,
        src: &[u8],
        cuda_stream: *mut c_void,
    ) -> Result<()> {
        let copy_fn: CopyH2DAsyncFn = self.cuteafd_copy_h2d_async()?;
        let status = unsafe { copy_fn(dst, src.as_ptr().cast(), src.len(), cuda_stream) };
        self.status_to_result("cuteafd_copy_h2d_async", status)
    }

    pub unsafe fn copy_d2h_async(
        &self,
        dst: &mut [u8],
        src: CuteafdDeviceBuffer,
        cuda_stream: *mut c_void,
    ) -> Result<()> {
        let copy_fn: CopyD2HAsyncFn = self.cuteafd_copy_d2h_async()?;
        let status = unsafe { copy_fn(dst.as_mut_ptr().cast(), src, dst.len(), cuda_stream) };
        self.status_to_result("cuteafd_copy_d2h_async", status)
    }

    pub unsafe fn copy_d2h_host_buffer_async(
        &self,
        dst: CuteafdHostBuffer,
        src: CuteafdDeviceBuffer,
        bytes: usize,
        cuda_stream: *mut c_void,
    ) -> Result<()> {
        if dst.ptr.is_null() {
            anyhow::bail!("cuteafd_copy_d2h_async pinned destination host buffer is null");
        }
        if bytes > dst.bytes {
            anyhow::bail!(
                "cuteafd_copy_d2h_async pinned destination byte count {bytes} exceeds host buffer bytes {}",
                dst.bytes
            );
        }
        let copy_fn: CopyD2HAsyncFn = self.cuteafd_copy_d2h_async()?;
        let status = unsafe { copy_fn(dst.ptr, src, bytes, cuda_stream) };
        self.status_to_result("cuteafd_copy_d2h_async", status)
    }

    /// Copies `rows` rows of `width_bytes` between pitched device buffers
    /// (`cudaMemcpy2DAsync`; with peer access the two may live on different GPUs).
    ///
    /// # Safety
    /// Both buffers are live, cover their pitched spans (checked natively),
    /// do not overlap, and stay untouched by other work until `cuda_stream`
    /// reaches the copy; the stream belongs to the current device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn copy_d2d_2d_async(&self, dst: CuteafdDeviceBuffer, dst_pitch_bytes: usize, src: CuteafdDeviceBuffer,
        src_pitch_bytes: usize, width_bytes: usize, rows: usize, cuda_stream: *mut c_void) -> Result<()> {
        type F = unsafe extern "C" fn(CuteafdDeviceBuffer, usize, CuteafdDeviceBuffer, usize, usize, usize, *mut c_void)
            -> CuteafdStatus;
        let copy_fn: F = self.cuteafd_copy_d2d_2d_async()?;
        let status = unsafe { copy_fn(dst, dst_pitch_bytes, src, src_pitch_bytes, width_bytes, rows, cuda_stream) };
        self.status_to_result("cuteafd_copy_d2d_2d_async", status)
    }

    pub unsafe fn copy_d2d_async(
        &self,
        dst: CuteafdDeviceBuffer,
        src: CuteafdDeviceBuffer,
        bytes: usize,
        cuda_stream: *mut c_void,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        if dst.ptr.is_null() {
            anyhow::bail!("cuteafd_copy_d2d_async destination device buffer is null");
        }
        if src.ptr.is_null() {
            anyhow::bail!("cuteafd_copy_d2d_async source device buffer is null");
        }
        if bytes > dst.bytes {
            anyhow::bail!(
                "cuteafd_copy_d2d_async byte count {bytes} exceeds destination device buffer bytes {}",
                dst.bytes
            );
        }
        if bytes > src.bytes {
            anyhow::bail!(
                "cuteafd_copy_d2d_async byte count {bytes} exceeds source device buffer bytes {}",
                src.bytes
            );
        }
        let copy_fn: CopyD2DAsyncFn = self.cuteafd_copy_d2d_async()?;
        let status = unsafe { copy_fn(dst, src, bytes, cuda_stream) };
        self.status_to_result("cuteafd_copy_d2d_async", status)
    }

    /// Copies `count` byte blocks from `src` to `cache` on `cuda_stream`: block `i` is
    /// `block_bytes[i]` bytes from `src + src_offsets[i]` to `cache + cache_offsets[i]`
    /// (three device arrays of `count` u64).
    ///
    /// # Safety
    /// Both bases and the three arrays are live device memory of the stream's device (or
    /// peer-accessible), every block lies inside its allocation, blocks do not overlap, and
    /// all stay valid until the stream reaches the copy.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn cuda_kv_cache_write_blocks_async(&self, src: *const c_void, cache: *mut c_void,
        src_offsets: *const c_void, cache_offsets: *const c_void, block_bytes: *const c_void, count: usize,
        cuda_stream: *mut c_void) -> Result<()> {
        type F = unsafe extern "C" fn(*const u8, *mut u8, *const u64, *const u64, *const u64, usize, *mut c_void)
            -> CuteafdStatus;
        let copy_fn: F = self.cuteafd_cuda_kv_cache_write_blocks_async()?;
        let status = unsafe { copy_fn(src.cast(), cache.cast(), src_offsets.cast(), cache_offsets.cast(),
            block_bytes.cast(), count, cuda_stream) };
        self.status_to_result("cuteafd_cuda_kv_cache_write_blocks_async", status)
    }





    /// Dequantize gathered engram FP8 rows and UE8M0 scales into a preallocated BF16 buffer.
    ///
    /// # Safety
    /// Buffers must be nonoverlapping, device-resident on the stream's device,
    /// and remain valid until the stream completes.
    pub unsafe fn cuda_engram_dequant_bf16_async(
        &self, weights: CuteafdDeviceBuffer, scales: CuteafdDeviceBuffer,
        out: CuteafdDeviceBuffer, hash_rows: i32, cuda_stream: *mut c_void,
    ) -> Result<()> {
        const NAME: &str = "cuteafd_cuda_engram_dequant_bf16_async";
        validate_f32_rows(NAME, hash_rows, 256)?;
        let values = checked_row_values(NAME, hash_rows as usize, 256)?;
        validate_device_buffer_bytes(NAME, weights, values)?;
        validate_device_buffer_bytes(NAME, scales, values / 32)?;
        validate_u16_buffer_values(NAME, out, values)?;
        type Kernel = unsafe extern "C" fn(*const u8, *const u8, *mut u16, i32, *mut c_void) -> CuteafdStatus;
        let kernel: Kernel = self.cuteafd_cuda_engram_dequant_bf16_async()?;
        let status = unsafe { kernel(weights.ptr.cast(), scales.ptr.cast(), out.ptr.cast(), hash_rows, cuda_stream) };
        self.status_to_result(NAME, status)
    }

    /// Decode packed NVFP4 PLE rows directly to BF16 without another quantization.
    /// # Safety
    /// Input/output regions must not overlap and must remain live on the stream's device.
    pub unsafe fn cuda_engram_nvfp4_dequant_bf16_async(
        &self, weights: CuteafdDeviceBuffer, scales: CuteafdDeviceBuffer, global_scale: f32,
        out: CuteafdDeviceBuffer, hash_rows: i32, cuda_stream: *mut c_void,
    ) -> Result<()> {
        const NAME: &str = "cuteafd_cuda_engram_nvfp4_dequant_bf16_async";
        anyhow::ensure!(global_scale.is_finite() && global_scale > 0.0, "invalid NVFP4 PLE global scale");
        validate_f32_rows(NAME, hash_rows, 256)?;
        let values = checked_row_values(NAME, hash_rows as usize, 256)?;
        validate_device_buffer_bytes(NAME, weights, values / 2)?;
        validate_device_buffer_bytes(NAME, scales, values / 16)?;
        validate_u16_buffer_values(NAME, out, values)?;
        type Kernel = unsafe extern "C" fn(*const u8, *const u8, f32, *mut u16, i32, *mut c_void) -> CuteafdStatus;
        let kernel: Kernel = self.cuteafd_cuda_engram_nvfp4_dequant_bf16_async()?;
        let status = unsafe { kernel(weights.ptr.cast(), scales.ptr.cast(), global_scale,
            out.ptr.cast(), hash_rows, cuda_stream) };
        self.status_to_result(NAME, status)
    }

    /// Decode gathered FITQ 2.0 `int8row` Engram rows (`U8 [hash_rows, 256]` + `F16 [hash_rows]`)
    /// directly to BF16 (`[hash_rows, 256]`), emitting literal BF16 `+0.0` (`0x0000`) on masked
    /// image rows (`text_mask[row / 24] == 0`).
    ///
    /// # Safety
    /// Input/output regions must not overlap, must be device-resident on the stream's device,
    /// and must remain live until the stream completes.
    pub unsafe fn cuda_engram_int8row_dequant_bf16_async(
        &self,
        weights: CuteafdDeviceBuffer,
        scales_f16: CuteafdDeviceBuffer,
        text_mask: Option<CuteafdDeviceBuffer>,
        out: CuteafdDeviceBuffer,
        hash_rows: i32,
        cuda_stream: *mut c_void,
    ) -> Result<()> {
        const NAME: &str = "cuteafd_cuda_engram_int8row_dequant_bf16_async";
        validate_f32_rows(NAME, hash_rows, 256)?;
        let rows_usize = hash_rows as usize;
        let values = checked_row_values(NAME, rows_usize, 256)?;
        validate_device_buffer_bytes(NAME, weights, values)?;
        validate_u16_buffer_values(NAME, scales_f16, rows_usize)?;
        validate_u16_buffer_values(NAME, out, values)?;
        anyhow::ensure!(
            (scales_f16.ptr as usize).is_multiple_of(std::mem::align_of::<u16>())
                && (out.ptr as usize).is_multiple_of(std::mem::align_of::<u16>()),
            "{NAME}: scales_f16 and out buffers must be 2-byte aligned"
        );
        if let Some(mask) = text_mask {
            anyhow::ensure!(
                rows_usize.is_multiple_of(24),
                "{NAME}: hash_rows ({hash_rows}) must be divisible by 24 when text_mask is provided"
            );
            validate_device_buffer_bytes(NAME, mask, rows_usize / 24)?;
        }
        type Kernel = unsafe extern "C" fn(
            *const u8,
            *const u16,
            *const u8,
            *mut u16,
            i32,
            *mut c_void,
        ) -> CuteafdStatus;
        let kernel: Kernel = self.cuteafd_cuda_engram_int8row_dequant_bf16_async()?;
        let status = unsafe {
            kernel(
                weights.ptr.cast(),
                scales_f16.ptr.cast(),
                text_mask.map_or(std::ptr::null(), |mask| mask.ptr.cast()),
                out.ptr.cast(),
                hash_rows,
                cuda_stream,
            )
        };
        self.status_to_result(NAME, status)
    }

    /// Decode gathered FITQ 2.0 `packedrow (fq6)` Engram rows (`U32 [hash_rows, 48]` +
    /// `F16 [hash_rows]` + manifest FP32 `unit`) directly to BF16 (`[hash_rows, 256]`),
    /// emitting literal BF16 `+0.0` (`0x0000`) on masked image rows (`text_mask[row / 24] == 0`).
    ///
    /// # Safety
    /// Input/output regions must not overlap, must be device-resident on the stream's device,
    /// and must remain live until the stream completes.
    pub unsafe fn cuda_engram_fq6_dequant_bf16_async(
        &self,
        streams: CuteafdDeviceBuffer,
        scales_f16: CuteafdDeviceBuffer,
        unit: f32,
        text_mask: Option<CuteafdDeviceBuffer>,
        out: CuteafdDeviceBuffer,
        hash_rows: i32,
        cuda_stream: *mut c_void,
    ) -> Result<()> {
        const NAME: &str = "cuteafd_cuda_engram_fq6_dequant_bf16_async";
        anyhow::ensure!(
            unit.is_finite() && unit > 0.0,
            "{NAME}: invalid FITQ 2.0 fq6 unit ({unit})"
        );
        validate_f32_rows(NAME, hash_rows, 256)?;
        let rows_usize = hash_rows as usize;
        let stream_words = checked_row_values(NAME, rows_usize, 48)?;
        let values = checked_row_values(NAME, rows_usize, 256)?;
        validate_u32_buffer_values(NAME, streams, stream_words)?;
        validate_u16_buffer_values(NAME, scales_f16, rows_usize)?;
        validate_u16_buffer_values(NAME, out, values)?;
        anyhow::ensure!(
            (streams.ptr as usize).is_multiple_of(std::mem::align_of::<u32>())
                && (scales_f16.ptr as usize).is_multiple_of(std::mem::align_of::<u16>())
                && (out.ptr as usize).is_multiple_of(std::mem::align_of::<u16>()),
            "{NAME}: streams must be 4-byte aligned and scales_f16/out must be 2-byte aligned"
        );
        if let Some(mask) = text_mask {
            anyhow::ensure!(
                rows_usize.is_multiple_of(24),
                "{NAME}: hash_rows ({hash_rows}) must be divisible by 24 when text_mask is provided"
            );
            validate_device_buffer_bytes(NAME, mask, rows_usize / 24)?;
        }
        type Kernel = unsafe extern "C" fn(
            *const u32,
            *const u16,
            f32,
            *const u8,
            *mut u16,
            i32,
            *mut c_void,
        ) -> CuteafdStatus;
        let kernel: Kernel = self.cuteafd_cuda_engram_fq6_dequant_bf16_async()?;
        let status = unsafe {
            kernel(
                streams.ptr.cast(),
                scales_f16.ptr.cast(),
                unit,
                text_mask.map_or(std::ptr::null(), |mask| mask.ptr.cast()),
                out.ptr.cast(),
                hash_rows,
                cuda_stream,
            )
        };
        self.status_to_result(NAME, status)
    }

    /// Fused official V4.1 engram gate; buffers must remain live on the stream.
    ///
    /// # Safety
    /// All buffers must be device-resident on the stream's device; output may
    /// equal x but must not overlap projected_kv, weights, or the text mask.
    pub unsafe fn cuda_engram_gate_bf16_async(
        &self,
        x: CuteafdDeviceBuffer,
        projected_kv: CuteafdDeviceBuffer,
        q_weight: CuteafdDeviceBuffer,
        k_weight: CuteafdDeviceBuffer,
        text_mask: Option<CuteafdDeviceBuffer>,
        out: CuteafdDeviceBuffer,
        rows: i32,
        cuda_stream: *mut c_void,
    ) -> Result<()> {
        const NAME: &str = "cuteafd_cuda_engram_gate_bf16_async";
        validate_f32_rows(NAME, rows, 5120)?;
        let residual_values = checked_row_values(NAME, rows as usize, 4 * 5120)?;
        let kv_values = checked_row_values(NAME, rows as usize, 5 * 5120)?;
        validate_u16_buffer_values(NAME, x, residual_values)?;
        validate_u16_buffer_values(NAME, out, residual_values)?;
        validate_u16_buffer_values(NAME, projected_kv, kv_values)?;
        validate_u16_buffer_values(NAME, q_weight, 4 * 5120)?;
        validate_u16_buffer_values(NAME, k_weight, 4 * 5120)?;
        if let Some(mask) = text_mask { validate_device_buffer_bytes(NAME, mask, rows as usize)?; }
        type Kernel = unsafe extern "C" fn(*const u16, *const u16, *const u16, *const u16,
            *const u8, *mut u16, i32, *mut c_void) -> CuteafdStatus;
        let kernel: Kernel = self.cuteafd_cuda_engram_gate_bf16_async()?;
        let status = unsafe { kernel(x.ptr.cast(), projected_kv.ptr.cast(), q_weight.ptr.cast(),
            k_weight.ptr.cast(), text_mask.map_or(std::ptr::null(), |mask| mask.ptr.cast()),
            out.ptr.cast(), rows, cuda_stream) };
        self.status_to_result(NAME, status)
    }



    pub unsafe fn cuda_ds4_rmsnorm_bf16_rne_async(
        &self,
        x: CuteafdDeviceBuffer,
        weight: CuteafdDeviceBuffer,
        out: CuteafdDeviceBuffer,
        rows: i32,
        hidden: i32,
        eps: f32,
        cuda_stream: *mut c_void,
    ) -> Result<()> {
        validate_f32_rows("cuteafd_cuda_ds4_rmsnorm_bf16_rne_async", rows, hidden)?;
        let row_values = checked_row_values(
            "cuteafd_cuda_ds4_rmsnorm_bf16_rne_async x",
            rows as usize,
            hidden as usize,
        )?;
        validate_u16_buffer_values("cuteafd_cuda_ds4_rmsnorm_bf16_rne_async x", x, row_values)?;
        validate_u16_buffer_values(
            "cuteafd_cuda_ds4_rmsnorm_bf16_rne_async weight",
            weight,
            hidden as usize,
        )?;
        validate_u16_buffer_values("cuteafd_cuda_ds4_rmsnorm_bf16_rne_async out", out, row_values)?;

        let kernel_fn: CudaDs4RmsNormBf16RneAsyncFn = self.cuteafd_cuda_ds4_rmsnorm_bf16_rne_async()?;
        let status = unsafe {
            kernel_fn(
                x.ptr.cast::<u16>() as *const u16,
                weight.ptr.cast::<u16>() as *const u16,
                out.ptr.cast::<u16>(),
                rows,
                hidden,
                eps,
                cuda_stream,
            )
        };
        self.status_to_result("cuteafd_cuda_ds4_rmsnorm_bf16_rne_async", status)
    }








































    /// Zero-pad one expert's four planes and swizzle scales at load time.
    pub unsafe fn cuda_nvfp4_pad_expert_async(
        &self,
        sources: [CuteafdDeviceBuffer; 4],
        destinations: [CuteafdDeviceBuffer; 4],
        source_intermediate: usize,
        kernel_intermediate: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        let kernel_fn: CudaNvfp4PadExpertAsyncFn = self.cuteafd_cuda_nvfp4_pad_expert_async()?;
        let status = unsafe {
            kernel_fn(sources.as_ptr(), destinations.as_ptr(), source_intermediate,
                      kernel_intermediate, stream)
        };
        self.status_to_result("cuteafd_cuda_nvfp4_pad_expert_async", status)
    }

    /// Re-swizzle a plain E4M3 plane into 128x4 scale-factor atoms.
    pub unsafe fn cuda_nvfp4_swizzle_scale_async(
        &self,
        source: CuteafdDeviceBuffer,
        destination: CuteafdDeviceBuffer,
        rows: usize,
        cols: usize,
        cuda_stream: *mut c_void,
    ) -> Result<()> {
        let kernel_fn: CudaNvfp4SwizzleScaleAsyncFn = self.cuteafd_cuda_nvfp4_swizzle_scale_async()?;
        let status = unsafe { kernel_fn(source, destination, rows, cols, cuda_stream) };
        self.status_to_result("cuteafd_cuda_nvfp4_swizzle_scale_async", status)
    }















































    pub fn cuda_zero_bytes(&self, dst: CuteafdDeviceBuffer, bytes: usize) -> Result<()> {
        validate_device_buffer_bytes("cuteafd_cuda_zero_bytes dst", dst, bytes)?;

        let kernel_fn: CudaZeroBytesFn = self.cuteafd_cuda_zero_bytes()?;
        let status = unsafe { kernel_fn(dst.ptr, bytes) };
        self.status_to_result("cuteafd_cuda_zero_bytes", status)
    }

    pub unsafe fn cuda_zero_bytes_async(
        &self,
        dst: CuteafdDeviceBuffer,
        bytes: usize,
        cuda_stream: *mut c_void,
    ) -> Result<()> {
        validate_device_buffer_bytes("cuteafd_cuda_zero_bytes_async dst", dst, bytes)?;

        let kernel_fn: CudaZeroBytesAsyncFn = self.cuteafd_cuda_zero_bytes_async()?;
        let status = unsafe { kernel_fn(dst.ptr, bytes, cuda_stream) };
        self.status_to_result("cuteafd_cuda_zero_bytes_async", status)
    }

    /// Add BF16 values into a disjoint F32 plane on the same device.
    ///
    /// # Safety
    /// The stream belongs to the buffers' device. Both allocations remain live,
    /// and source and destination are initialized before this stream reads them.
    pub unsafe fn cuda_accumulate_bf16_to_f32_async(
        &self,
        src: CuteafdDeviceBuffer,
        dst: CuteafdDeviceBuffer,
        count: usize,
        cuda_stream: *mut c_void,
    ) -> Result<()> {
        validate_bf16_to_f32_accumulation(src, dst, count)?;
        if count == 0 { return Ok(()); }
        // SAFETY: the native symbol has this ABI; the caller retains the stream and buffers.
        let kernel: CudaAccumulateBf16ToF32AsyncFn = self.cuteafd_cuda_accumulate_bf16_to_f32_async()?;
        // SAFETY: validated extents; initialization and ordering are the caller's contract.
        let status = unsafe { kernel(src.ptr.cast::<u16>(), dst.ptr.cast::<f32>(), count, cuda_stream) };
        self.status_to_result("cuteafd_cuda_accumulate_bf16_to_f32_async", status)
    }

    pub fn cuda_f32_to_bf16(
        &self,
        src: CuteafdDeviceBuffer,
        dst: CuteafdDeviceBuffer,
        count: usize,
    ) -> Result<()> {
        validate_f32_to_bf16_buffers("cuteafd_cuda_f32_to_bf16", src, dst, count)?;

        let kernel_fn: CudaF32ToBf16Fn = self.cuteafd_cuda_f32_to_bf16()?;
        let status = unsafe {
            kernel_fn(
                src.ptr.cast::<f32>() as *const f32,
                dst.ptr.cast::<u16>(),
                count,
            )
        };
        self.status_to_result("cuteafd_cuda_f32_to_bf16", status)
    }

    pub unsafe fn cuda_f32_to_bf16_async(
        &self,
        src: CuteafdDeviceBuffer,
        dst: CuteafdDeviceBuffer,
        count: usize,
        cuda_stream: *mut c_void,
    ) -> Result<()> {
        validate_f32_to_bf16_buffers("cuteafd_cuda_f32_to_bf16_async", src, dst, count)?;

        let kernel_fn: CudaF32ToBf16AsyncFn = self.cuteafd_cuda_f32_to_bf16_async()?;
        let status = unsafe {
            kernel_fn(
                src.ptr.cast::<f32>() as *const f32,
                dst.ptr.cast::<u16>(),
                count,
                cuda_stream,
            )
        };
        self.status_to_result("cuteafd_cuda_f32_to_bf16_async", status)
    }




    #[allow(clippy::too_many_arguments)]
    pub unsafe fn cuda_gather_rows_f32_to_fp8_e4m3_row_scaled_async(
        &self,
        src: CuteafdDeviceBuffer,
        src_rows: usize,
        row_indices: CuteafdDeviceBuffer,
        dst: CuteafdDeviceBuffer,
        rows: usize,
        row_width: usize,
        dst_row_stride_bytes: usize,
        cuda_stream: *mut c_void,
    ) -> Result<()> {
        validate_row_gather_f32_to_fp8_e4m3_row_scaled_buffers(
            "cuteafd_cuda_gather_rows_f32_to_fp8_e4m3_row_scaled_async",
            src,
            src_rows,
            row_indices,
            dst,
            rows,
            row_width,
            dst_row_stride_bytes,
        )?;
        let kernel_fn: CudaGatherRowsF32ToFp8E4m3RowScaledAsyncFn = self.cuteafd_cuda_gather_rows_f32_to_fp8_e4m3_row_scaled_async()?;
        let status = unsafe {
            kernel_fn(
                src.ptr.cast::<f32>() as *const f32,
                row_indices.ptr.cast::<u32>() as *const u32,
                dst.ptr.cast::<u8>(),
                rows,
                row_width,
                dst_row_stride_bytes,
                cuda_stream,
            )
        };
        self.status_to_result(
            "cuteafd_cuda_gather_rows_f32_to_fp8_e4m3_row_scaled_async",
            status,
        )
    }





    #[allow(clippy::too_many_arguments)]
    pub unsafe fn cuda_gather_rows_f32_to_nvfp4_e2m1_fp8_e4m3_async(
        &self,
        src: CuteafdDeviceBuffer,
        src_rows: usize,
        row_indices: CuteafdDeviceBuffer,
        dst: CuteafdDeviceBuffer,
        rows: usize,
        row_width: usize,
        dst_row_stride_bytes: usize,
        cuda_stream: *mut c_void,
    ) -> Result<()> {
        validate_row_gather_f32_to_nvfp4_e2m1_fp8_e4m3_buffers(
            "cuteafd_cuda_gather_rows_f32_to_nvfp4_e2m1_fp8_e4m3_async",
            src,
            src_rows,
            row_indices,
            dst,
            rows,
            row_width,
            dst_row_stride_bytes,
        )?;
        let kernel_fn: CudaGatherRowsF32ToNvfp4E2m1Fp8E4m3AsyncFn = self.cuteafd_cuda_gather_rows_f32_to_nvfp4_e2m1_fp8_e4m3_async()?;
        let status = unsafe {
            kernel_fn(
                src.ptr.cast::<f32>() as *const f32,
                row_indices.ptr.cast::<u32>() as *const u32,
                dst.ptr.cast::<u8>(),
                rows,
                row_width,
                dst_row_stride_bytes,
                cuda_stream,
            )
        };
        self.status_to_result(
            "cuteafd_cuda_gather_rows_f32_to_nvfp4_e2m1_fp8_e4m3_async",
            status,
        )
    }














    #[allow(clippy::too_many_arguments)]
    pub unsafe fn cuda_reduce_route_shards_to_f32_async(
        &self,
        buffers: &CuteafdRouteShardReductionBuffers,
        rows: usize,
        row_width: usize,
        peer_row_stride_bytes: usize,
        local_dtype: u32,
        peer_dtype: u32,
        peer_count: usize,
        cuda_stream: *mut c_void,
    ) -> Result<()> {
        validate_route_shard_reduction_buffers(
            "cuteafd_cuda_reduce_route_shards_to_f32_async",
            buffers,
            rows,
            row_width,
            peer_row_stride_bytes,
            local_dtype,
            peer_dtype,
            peer_count,
        )?;
        let peer_count = u32::try_from(peer_count).context("route shard peer count exceeds u32")?;
        let kernel_fn: CudaReduceRouteShardsToF32AsyncFn = self.cuteafd_cuda_reduce_route_shards_to_f32_async()?;
        let status = unsafe {
            kernel_fn(
                buffers,
                rows,
                row_width,
                peer_row_stride_bytes,
                local_dtype,
                peer_dtype,
                peer_count,
                cuda_stream,
            )
        };
        self.status_to_result("cuteafd_cuda_reduce_route_shards_to_f32_async", status)
    }




























































































    pub unsafe fn cuda_embedding_lookup_bf16_async(
        &self,
        embedding: CuteafdDeviceBuffer,
        token_ids: CuteafdDeviceBuffer,
        out: CuteafdDeviceBuffer,
        rows: usize,
        vocab: usize,
        hidden: usize,
        cuda_stream: *mut c_void,
    ) -> Result<()> {
        validate_embedding_lookup_bf16_buffers(
            "cuteafd_cuda_embedding_lookup_bf16_async",
            embedding,
            token_ids,
            out,
            rows,
            vocab,
            hidden,
        )?;

        let kernel_fn: CudaEmbeddingLookupBf16AsyncFn = self.cuteafd_cuda_embedding_lookup_bf16_async()?;
        let status = unsafe {
            kernel_fn(
                embedding.ptr.cast::<u16>() as *const u16,
                token_ids.ptr.cast::<u32>() as *const u32,
                out.ptr.cast::<u16>(),
                rows,
                vocab,
                hidden,
                cuda_stream,
            )
        };
        self.status_to_result("cuteafd_cuda_embedding_lookup_bf16_async", status)
    }










    /// Launch the v4.1 GPU target-sampler's K1 on `cuda_stream` and return
    /// immediately. Buffers must follow `sampling_gpu.h`; every buffer is
    /// validated first, mirroring `validate_logits_argmax_buffers`.
    ///
    /// `params` is the host-side parameter block used for validation;
    /// `params_device` is the device allocation K1 actually reads, one 64-byte
    /// block per row. Passing a host pointer as `params_device` is not
    /// supported: a pageable host address is not device-addressable, even where
    /// a given driver happens to expose it.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn cuda_v41_target_sample_async(
        &self,
        logits: CuteafdDeviceBuffer,
        rows: usize,
        vocab: usize,
        logits_stride: usize,
        params: &[CuteafdV41SamplerRow],
        params_device: CuteafdDeviceBuffer,
        mask_words: Option<CuteafdDeviceBuffer>,
        mask_words_per_row: usize,
        out_indices: CuteafdDeviceBuffer,
        out_status: CuteafdDeviceBuffer,
        out_status_detail: CuteafdDeviceBuffer,
        out_scores: CuteafdDeviceBuffer,
        out_total: Option<CuteafdDeviceBuffer>,
        out_nucleus_count: Option<CuteafdDeviceBuffer>,
        scratch: CuteafdDeviceBuffer,
        cuda_stream: *mut c_void,
    ) -> Result<()> {
        const NAME: &str = "cuteafd_cuda_v41_target_sample_async";
        validate_v41_sampling_buffers(
            NAME,
            logits,
            rows,
            vocab,
            logits_stride,
            params,
            mask_words,
            mask_words_per_row,
            out_indices,
            out_status,
            out_status_detail,
            out_scores,
            out_total,
            out_nucleus_count,
            scratch,
        )?;
        validate_v41_params_device(NAME, params_device, rows)?;
        let kernel_fn: CudaV41TargetSampleAsyncFn = self.cuteafd_cuda_v41_target_sample_async()?;
        let status = unsafe {
            kernel_fn(
                logits.ptr.cast::<f32>() as *const f32,
                rows,
                vocab,
                logits_stride,
                params_device.ptr.cast::<CuteafdV41SamplerRow>() as *const CuteafdV41SamplerRow,
                mask_words
                    .map(|buffer| buffer.ptr.cast::<u32>() as *const u32)
                    .unwrap_or(std::ptr::null()),
                mask_words_per_row,
                out_indices.ptr.cast::<u32>(),
                out_status.ptr.cast::<u32>(),
                out_status_detail.ptr.cast::<u32>(),
                out_scores.ptr.cast::<f32>(),
                out_total
                    .map(|buffer| buffer.ptr.cast::<f32>())
                    .unwrap_or(std::ptr::null_mut()),
                out_nucleus_count
                    .map(|buffer| buffer.ptr.cast::<u32>())
                    .unwrap_or(std::ptr::null_mut()),
                scratch.ptr,
                cuda_stream,
            )
        };
        self.status_to_result(NAME, status)
    }

    /// Blocking form of [`Self::cuda_v41_target_sample_async`], matching the
    /// synchronizing convention of `sampling.cu`'s `*_f32` entry points.
    #[allow(clippy::too_many_arguments)]
    pub fn cuda_v41_target_sample(
        &self,
        logits: CuteafdDeviceBuffer,
        rows: usize,
        vocab: usize,
        logits_stride: usize,
        params: &[CuteafdV41SamplerRow],
        params_device: CuteafdDeviceBuffer,
        mask_words: Option<CuteafdDeviceBuffer>,
        mask_words_per_row: usize,
        out_indices: CuteafdDeviceBuffer,
        out_status: CuteafdDeviceBuffer,
        out_status_detail: CuteafdDeviceBuffer,
        out_scores: CuteafdDeviceBuffer,
        out_total: Option<CuteafdDeviceBuffer>,
        out_nucleus_count: Option<CuteafdDeviceBuffer>,
        scratch: CuteafdDeviceBuffer,
    ) -> Result<()> {
        const NAME: &str = "cuteafd_cuda_v41_target_sample";
        validate_v41_sampling_buffers(
            NAME,
            logits,
            rows,
            vocab,
            logits_stride,
            params,
            mask_words,
            mask_words_per_row,
            out_indices,
            out_status,
            out_status_detail,
            out_scores,
            out_total,
            out_nucleus_count,
            scratch,
        )?;
        validate_v41_params_device(NAME, params_device, rows)?;
        let kernel_fn: CudaV41TargetSampleFn = self.cuteafd_cuda_v41_target_sample()?;
        let status = unsafe {
            kernel_fn(
                logits.ptr.cast::<f32>() as *const f32,
                rows,
                vocab,
                logits_stride,
                params_device.ptr.cast::<CuteafdV41SamplerRow>() as *const CuteafdV41SamplerRow,
                mask_words
                    .map(|buffer| buffer.ptr.cast::<u32>() as *const u32)
                    .unwrap_or(std::ptr::null()),
                mask_words_per_row,
                out_indices.ptr.cast::<u32>(),
                out_status.ptr.cast::<u32>(),
                out_status_detail.ptr.cast::<u32>(),
                out_scores.ptr.cast::<f32>(),
                out_total
                    .map(|buffer| buffer.ptr.cast::<f32>())
                    .unwrap_or(std::ptr::null_mut()),
                out_nucleus_count
                    .map(|buffer| buffer.ptr.cast::<u32>())
                    .unwrap_or(std::ptr::null_mut()),
                scratch.ptr,
            )
        };
        self.status_to_result(NAME, status)
    }

    /// Launch the chunk-3a K3/K4 stages on `cuda_stream` and return immediately.
    ///
    /// These read the `scratch` block a preceding K1 launch filled (the chunk-2
    /// convention) and materialize the retained set in the CPU's exact rank
    /// order. `rank_order_ids`/`rank_order_scratch` may both be `None` for a
    /// selection-only call (`rank_order_capacity == 0`); when present they must
    /// be one `rows * rank_order_capacity` arena each and
    /// `rank_order_capacity` must cover every row's `top_k`.
    ///
    /// `params` is the host slice the validator reads; `params_device` is the
    /// device allocation the kernel dereferences (`params[blockIdx.x]`), one
    /// 64-byte block per row, validated by `validate_v41_params_device` exactly
    /// as K1's. A pageable host address is not device-addressable under CUDA's
    /// documented model even where a driver happens to expose it.
    ///
    /// See the rank-order contract in `sampling_gpu.h`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn cuda_v41_topk_select_async(
        &self,
        logits: CuteafdDeviceBuffer,
        rows: usize,
        vocab: usize,
        logits_stride: usize,
        params: &[CuteafdV41SamplerRow],
        params_device: CuteafdDeviceBuffer,
        mask_words: Option<CuteafdDeviceBuffer>,
        mask_words_per_row: usize,
        rank_order_ids: Option<CuteafdDeviceBuffer>,
        rank_order_scratch: Option<CuteafdDeviceBuffer>,
        rank_order_capacity: usize,
        out_retained_count: CuteafdDeviceBuffer,
        out_pivot_passes: CuteafdDeviceBuffer,
        scratch: CuteafdDeviceBuffer,
        cuda_stream: *mut c_void,
    ) -> Result<()> {
        const NAME: &str = "cuteafd_cuda_v41_topk_select_async";
        validate_v41_topk_select_buffers(
            NAME,
            logits,
            rows,
            vocab,
            logits_stride,
            params,
            mask_words,
            mask_words_per_row,
            rank_order_ids,
            rank_order_scratch,
            rank_order_capacity,
            out_retained_count,
            out_pivot_passes,
            scratch,
        )?;
        validate_v41_params_device(NAME, params_device, rows)?;
        let kernel_fn: CudaV41TopkSelectAsyncFn = self.cuteafd_cuda_v41_topk_select_async()?;
        let status = unsafe {
            kernel_fn(
                logits.ptr.cast::<f32>() as *const f32,
                rows,
                vocab,
                logits_stride,
                params_device.ptr.cast::<CuteafdV41SamplerRow>() as *const CuteafdV41SamplerRow,
                mask_words
                    .map(|buffer| buffer.ptr.cast::<u32>() as *const u32)
                    .unwrap_or(std::ptr::null()),
                mask_words_per_row,
                rank_order_ids
                    .map(|buffer| buffer.ptr.cast::<u32>())
                    .unwrap_or(std::ptr::null_mut()),
                rank_order_scratch
                    .map(|buffer| buffer.ptr.cast::<u64>())
                    .unwrap_or(std::ptr::null_mut()),
                rank_order_capacity,
                out_retained_count.ptr.cast::<u32>(),
                out_pivot_passes.ptr.cast::<u32>(),
                scratch.ptr,
                cuda_stream,
            )
        };
        self.status_to_result(NAME, status)
    }

    /// Blocking form of [`Self::cuda_v41_topk_select_async`].
    #[allow(clippy::too_many_arguments)]
    pub fn cuda_v41_topk_select(
        &self,
        logits: CuteafdDeviceBuffer,
        rows: usize,
        vocab: usize,
        logits_stride: usize,
        params: &[CuteafdV41SamplerRow],
        params_device: CuteafdDeviceBuffer,
        mask_words: Option<CuteafdDeviceBuffer>,
        mask_words_per_row: usize,
        rank_order_ids: Option<CuteafdDeviceBuffer>,
        rank_order_scratch: Option<CuteafdDeviceBuffer>,
        rank_order_capacity: usize,
        out_retained_count: CuteafdDeviceBuffer,
        out_pivot_passes: CuteafdDeviceBuffer,
        scratch: CuteafdDeviceBuffer,
    ) -> Result<()> {
        const NAME: &str = "cuteafd_cuda_v41_topk_select";
        validate_v41_topk_select_buffers(
            NAME,
            logits,
            rows,
            vocab,
            logits_stride,
            params,
            mask_words,
            mask_words_per_row,
            rank_order_ids,
            rank_order_scratch,
            rank_order_capacity,
            out_retained_count,
            out_pivot_passes,
            scratch,
        )?;
        validate_v41_params_device(NAME, params_device, rows)?;
        let kernel_fn: CudaV41TopkSelectFn = self.cuteafd_cuda_v41_topk_select()?;
        let status = unsafe {
            kernel_fn(
                logits.ptr.cast::<f32>() as *const f32,
                rows,
                vocab,
                logits_stride,
                params_device.ptr.cast::<CuteafdV41SamplerRow>() as *const CuteafdV41SamplerRow,
                mask_words
                    .map(|buffer| buffer.ptr.cast::<u32>() as *const u32)
                    .unwrap_or(std::ptr::null()),
                mask_words_per_row,
                rank_order_ids
                    .map(|buffer| buffer.ptr.cast::<u32>())
                    .unwrap_or(std::ptr::null_mut()),
                rank_order_scratch
                    .map(|buffer| buffer.ptr.cast::<u64>())
                    .unwrap_or(std::ptr::null_mut()),
                rank_order_capacity,
                out_retained_count.ptr.cast::<u32>(),
                out_pivot_passes.ptr.cast::<u32>(),
                scratch.ptr,
            )
        };
        self.status_to_result(NAME, status)
    }

    /// Chunk-3b K5: the inclusive-prefix top-p nucleus and the rank-order draw
    /// on the same stream after K1 and K3/K4. Reads K1's `scratch` and the
    /// rank-order retained ids K3/K4 wrote (indexed by block row); writes
    /// `out_indices` (and, when supplied, the diagnostic `out_total` and
    /// `out_nucleus_count`) indexed by `output_row`. `out_total` and
    /// `out_nucleus_count` are only written for rows whose `DIAGNOSE` flag is
    /// set. See the K5 contract in `sampling_gpu.h`.
    ///
    /// `params` is the host slice the validator reads; `params_device` is the
    /// device allocation the kernel dereferences, validated by
    /// `validate_v41_params_device` (the same contract K1 uses).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn cuda_v41_nucleus_async(
        &self,
        logits: CuteafdDeviceBuffer,
        rows: usize,
        vocab: usize,
        logits_stride: usize,
        params: &[CuteafdV41SamplerRow],
        params_device: CuteafdDeviceBuffer,
        mask_words: Option<CuteafdDeviceBuffer>,
        mask_words_per_row: usize,
        rank_order_ids: Option<CuteafdDeviceBuffer>,
        rank_order_capacity: usize,
        rank_retained_count: CuteafdDeviceBuffer,
        out_indices: CuteafdDeviceBuffer,
        out_status: CuteafdDeviceBuffer,
        out_total: Option<CuteafdDeviceBuffer>,
        out_nucleus_count: Option<CuteafdDeviceBuffer>,
        scratch: CuteafdDeviceBuffer,
        cuda_stream: *mut c_void,
    ) -> Result<()> {
        const NAME: &str = "cuteafd_cuda_v41_nucleus_async";
        validate_v41_nucleus_buffers(
            NAME,
            logits,
            rows,
            vocab,
            logits_stride,
            params,
            mask_words,
            mask_words_per_row,
            rank_order_ids,
            rank_order_capacity,
            rank_retained_count,
            out_indices,
            out_status,
            out_total,
            out_nucleus_count,
            scratch,
        )?;
        validate_v41_params_device(NAME, params_device, rows)?;
        let kernel_fn: CudaV41NucleusAsyncFn = self.cuteafd_cuda_v41_nucleus_async()?;
        let status = unsafe {
            kernel_fn(
                logits.ptr.cast::<f32>() as *const f32,
                rows,
                vocab,
                logits_stride,
                params_device.ptr.cast::<CuteafdV41SamplerRow>() as *const CuteafdV41SamplerRow,
                mask_words
                    .map(|buffer| buffer.ptr.cast::<u32>() as *const u32)
                    .unwrap_or(std::ptr::null()),
                mask_words_per_row,
                rank_order_ids
                    .map(|buffer| buffer.ptr.cast::<u32>() as *const u32)
                    .unwrap_or(std::ptr::null()),
                rank_order_capacity,
                rank_retained_count.ptr.cast::<u32>() as *const u32,
                out_indices.ptr.cast::<u32>(),
                out_status.ptr.cast::<u32>(),
                out_total
                    .map(|buffer| buffer.ptr.cast::<f32>())
                    .unwrap_or(std::ptr::null_mut()),
                out_nucleus_count
                    .map(|buffer| buffer.ptr.cast::<u32>())
                    .unwrap_or(std::ptr::null_mut()),
                scratch.ptr,
                cuda_stream,
            )
        };
        self.status_to_result(NAME, status)
    }

    /// Blocking form of [`Self::cuda_v41_nucleus_async`].
    #[allow(clippy::too_many_arguments)]
    pub fn cuda_v41_nucleus(
        &self,
        logits: CuteafdDeviceBuffer,
        rows: usize,
        vocab: usize,
        logits_stride: usize,
        params: &[CuteafdV41SamplerRow],
        params_device: CuteafdDeviceBuffer,
        mask_words: Option<CuteafdDeviceBuffer>,
        mask_words_per_row: usize,
        rank_order_ids: Option<CuteafdDeviceBuffer>,
        rank_order_capacity: usize,
        rank_retained_count: CuteafdDeviceBuffer,
        out_indices: CuteafdDeviceBuffer,
        out_status: CuteafdDeviceBuffer,
        out_total: Option<CuteafdDeviceBuffer>,
        out_nucleus_count: Option<CuteafdDeviceBuffer>,
        scratch: CuteafdDeviceBuffer,
    ) -> Result<()> {
        const NAME: &str = "cuteafd_cuda_v41_nucleus";
        validate_v41_nucleus_buffers(
            NAME,
            logits,
            rows,
            vocab,
            logits_stride,
            params,
            mask_words,
            mask_words_per_row,
            rank_order_ids,
            rank_order_capacity,
            rank_retained_count,
            out_indices,
            out_status,
            out_total,
            out_nucleus_count,
            scratch,
        )?;
        validate_v41_params_device(NAME, params_device, rows)?;
        let kernel_fn: CudaV41NucleusFn = self.cuteafd_cuda_v41_nucleus()?;
        let status = unsafe {
            kernel_fn(
                logits.ptr.cast::<f32>() as *const f32,
                rows,
                vocab,
                logits_stride,
                params_device.ptr.cast::<CuteafdV41SamplerRow>() as *const CuteafdV41SamplerRow,
                mask_words
                    .map(|buffer| buffer.ptr.cast::<u32>() as *const u32)
                    .unwrap_or(std::ptr::null()),
                mask_words_per_row,
                rank_order_ids
                    .map(|buffer| buffer.ptr.cast::<u32>() as *const u32)
                    .unwrap_or(std::ptr::null()),
                rank_order_capacity,
                rank_retained_count.ptr.cast::<u32>() as *const u32,
                out_indices.ptr.cast::<u32>(),
                out_status.ptr.cast::<u32>(),
                out_total
                    .map(|buffer| buffer.ptr.cast::<f32>())
                    .unwrap_or(std::ptr::null_mut()),
                out_nucleus_count
                    .map(|buffer| buffer.ptr.cast::<u32>())
                    .unwrap_or(std::ptr::null_mut()),
                scratch.ptr,
            )
        };
        self.status_to_result(NAME, status)
    }



    #[allow(clippy::too_many_arguments)]
    pub unsafe fn cuda_logits_argmax_checked_f32_async(
        &self,
        logits: CuteafdDeviceBuffer,
        out_indices: CuteafdDeviceBuffer,
        out_scores: CuteafdDeviceBuffer,
        rows: usize,
        vocab: usize,
        cuda_stream: *mut c_void,
    ) -> Result<()> {
        validate_logits_argmax_buffers(
            "cuteafd_cuda_logits_argmax_checked_f32_async",
            logits,
            out_indices,
            out_scores,
            rows,
            vocab,
        )?;

        let kernel_fn: CudaLogitsArgmaxF32AsyncFn = self.cuteafd_cuda_logits_argmax_checked_f32_async()?;
        let status = unsafe {
            kernel_fn(
                logits.ptr.cast::<f32>() as *const f32,
                out_indices.ptr.cast::<u32>(),
                out_scores.ptr.cast::<f32>(),
                rows,
                vocab,
                cuda_stream,
            )
        };
        self.status_to_result("cuteafd_cuda_logits_argmax_checked_f32_async", status)
    }







    pub fn rdma_device_info(&self) -> Result<CuteafdRdmaDeviceInfo> {
        let info_fn: RdmaDeviceInfoFn = self.cuteafd_rdma_device_info()?;
        let mut info = CuteafdRdmaDeviceInfo::default();
        let status = unsafe { info_fn(&mut info) };
        self.status_to_result("cuteafd_rdma_device_info", status)?;
        Ok(info)
    }

    pub fn rdma_plan_host_buffer_registration(
        &self,
        ptr: *const c_void,
        bytes: usize,
        alignment: usize,
    ) -> Result<CuteafdRdmaHostBufferPlan> {
        let plan_fn: RdmaPlanHostBufferRegistrationFn = self.cuteafd_rdma_plan_host_buffer_registration()?;
        let mut plan = CuteafdRdmaHostBufferPlan::default();
        let status = unsafe { plan_fn(ptr, bytes, alignment, &mut plan) };
        self.status_to_result("cuteafd_rdma_plan_host_buffer_registration", status)?;
        Ok(plan)
    }

    pub fn rdma_register_host_buffer_probe(
        &self,
        buffer: &mut [u8],
    ) -> Result<CuteafdRdmaRegisterProbe> {
        let _failure_boundary = memory_ledger::fault::boundary();
        let register_fn: RdmaRegisterHostBufferProbeFn = self.cuteafd_rdma_register_host_buffer_probe()?;
        let mut probe = CuteafdRdmaRegisterProbe::default();
        let status = unsafe { register_fn(buffer.as_mut_ptr().cast(), buffer.len(), &mut probe) };
        self.status_to_result("cuteafd_rdma_register_host_buffer_probe", status)?;
        Ok(probe)
    }

    pub fn rdma_create_rc_qp_probe(
        &self,
        port_num: u32,
        send_wr: u32,
        recv_wr: u32,
        max_sge: u32,
    ) -> Result<CuteafdRdmaRcQpProbe> {
        let qp_fn: RdmaCreateRcQpProbeFn = self.cuteafd_rdma_create_rc_qp_probe()?;
        let mut probe = CuteafdRdmaRcQpProbe::default();
        let status = unsafe { qp_fn(port_num, send_wr, recv_wr, max_sge, &mut probe) };
        self.status_to_result("cuteafd_rdma_create_rc_qp_probe", status)?;
        Ok(probe)
    }

    /// Loopback SEND/RECV between two QPs on `device_name`/`port_num`, bound
    /// to the source GID at `gid_index` (chosen by address by the caller).
    pub fn rdma_rc_send_recv_loopback_probe(
        &self,
        device_name: &str,
        port_num: u32,
        gid_index: u32,
        bytes: usize,
    ) -> Result<CuteafdRdmaRcSendRecvProbe> {
        let _failure_boundary = memory_ledger::fault::boundary();
        let probe_fn: RdmaRcSendRecvLoopbackProbeFn = self.cuteafd_rdma_rc_send_recv_loopback_probe()?;
        let device_name = CString::new(device_name).context("RDMA device name contains NUL")?;
        let mut probe = CuteafdRdmaRcSendRecvProbe::default();
        // SAFETY: device_name and probe outlive the synchronous native call.
        let status = unsafe { probe_fn(device_name.as_ptr(), port_num, gid_index, bytes, &mut probe) };
        self.status_to_result("cuteafd_rdma_rc_send_recv_loopback_probe", status)?;
        Ok(probe)
    }

    /// ProtocolV2 request/response loopback on `device_name`/`port_num`,
    /// bound to the source GID at `gid_index` (chosen by address by the caller).
    pub fn rdma_rc_protocol_v2_loopback_probe(
        &self,
        device_name: &str,
        port_num: u32,
        gid_index: u32,
        request_frame: &[u8],
        response_frame: &[u8],
    ) -> Result<CuteafdRdmaRcProtocolV2LoopbackProbe> {
        let _failure_boundary = memory_ledger::fault::boundary();
        let probe_fn: RdmaRcProtocolV2LoopbackProbeFn = self.cuteafd_rdma_rc_protocol_v2_loopback_probe()?;
        let device_name = CString::new(device_name).context("RDMA device name contains NUL")?;
        let mut probe = CuteafdRdmaRcProtocolV2LoopbackProbe::default();
        // SAFETY: device_name, both frames and probe outlive the synchronous native call.
        let status = unsafe {
            probe_fn(
                device_name.as_ptr(),
                port_num,
                gid_index,
                request_frame.as_ptr().cast(),
                request_frame.len(),
                response_frame.as_ptr().cast(),
                response_frame.len(),
                &mut probe,
            )
        };
        self.status_to_result("cuteafd_rdma_rc_protocol_v2_loopback_probe", status)?;
        Ok(probe)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rdma_rc_endpoint_create_on_gid_with_buffer_flags(
        &self,
        device_name: &str,
        port_num: u32,
        gid_index: u32,
        local_psn: u32,
        send_frame_bytes: usize,
        recv_frame_bytes: usize,
        send_registered_span_bytes: usize,
        recv_registered_span_bytes: usize,
        max_send_wr: u32,
        max_recv_wr: u32,
        max_sge: u32,
        host_buffer_flags: u64,
    ) -> Result<CuteafdRdmaRcEndpointInfo> {
        let _failure_boundary = memory_ledger::fault::boundary();
        // SAFETY: the symbol has the declared C ABI; all argument buffers live through the call.
        let create_fn: RdmaRcEndpointCreateOnGidWithBufferFlagsFn = self.cuteafd_rdma_rc_endpoint_create_on_gid_with_buffer_flags()?;
        let _: RdmaRcEndpointBufferViewFn = self.cuteafd_rdma_rc_endpoint_buffer_view()?;
        let destroy_fn: RdmaRcEndpointDestroyFn = self.cuteafd_rdma_rc_endpoint_destroy()?;
        let device_name = CString::new(device_name).context("RDMA device name contains NUL")?;
        let mut info = CuteafdRdmaRcEndpointInfo::default();
        // SAFETY: device_name and info remain valid for the synchronous native call.
        let status = unsafe {
            create_fn(
                device_name.as_ptr(),
                port_num,
                gid_index,
                local_psn,
                send_frame_bytes,
                recv_frame_bytes,
                send_registered_span_bytes,
                recv_registered_span_bytes,
                max_send_wr,
                max_recv_wr,
                max_sge,
                host_buffer_flags,
                &mut info,
            )
        };
        self.status_to_result(
            "cuteafd_rdma_rc_endpoint_create_on_gid_with_buffer_flags",
            status,
        )?;
        let tracked = (|| {
            record_rdma_rings(info.handle, [self.rdma_rc_endpoint_buffer_view(info.handle, false)?,
                self.rdma_rc_endpoint_buffer_view(info.handle, true)?])
        })();
        if let Err(error) = tracked {
            // SAFETY: creation succeeded; no endpoint or borrowed view escaped.
            let status = unsafe { destroy_fn(info.handle) };
            self.status_to_result("cuteafd_rdma_rc_endpoint_destroy after census failure", status)
                .context(format!("RDMA backing tracking failed: {error:#}"))?;
            return Err(error);
        }
        Ok(info)
    }

    pub fn rdma_rc_endpoint_buffer_view(
        &self,
        handle: *mut c_void,
        receive_buffer: bool,
    ) -> Result<CuteafdRdmaRcEndpointBufferView> {
        let view_fn: RdmaRcEndpointBufferViewFn = self.cuteafd_rdma_rc_endpoint_buffer_view()?;
        let mut view = CuteafdRdmaRcEndpointBufferView::default();
        let status = unsafe { view_fn(handle, c_int::from(receive_buffer), &mut view) };
        self.status_to_result("cuteafd_rdma_rc_endpoint_buffer_view", status)?;
        Ok(view)
    }

    pub fn rdma_rc_endpoint_connect(
        &self,
        handle: *mut c_void,
        remote_qp_num: u32,
        remote_psn: u32,
        remote_lid: u32,
        remote_gid_hex: &str,
    ) -> Result<()> {
        let connect_fn: RdmaRcEndpointConnectFn = self.cuteafd_rdma_rc_endpoint_connect()?;
        let remote_gid_hex =
            CString::new(remote_gid_hex).context("RDMA remote GID contains nul byte")?;
        let status = unsafe {
            connect_fn(
                handle,
                remote_qp_num,
                remote_psn,
                remote_lid,
                remote_gid_hex.as_ptr(),
            )
        };
        self.status_to_result("cuteafd_rdma_rc_endpoint_connect", status)
    }

    /// [`Self::rdma_rc_endpoint_connect`] with an explicit RoCE v2 flow label
    /// (20 bits), from which the NIC derives the QP's UDP source port; 0 keeps
    /// the kernel's label derived from both QP numbers. Libraries without
    /// `cuteafd_rdma_rc_endpoint_connect_flow_label` return an error.
    pub fn rdma_rc_endpoint_connect_flow_label(
        &self,
        handle: *mut c_void,
        remote_qp_num: u32,
        remote_psn: u32,
        remote_lid: u32,
        remote_gid_hex: &str,
        flow_label: u32,
    ) -> Result<()> {
        type ConnectFlowLabelFn =
            unsafe extern "C" fn(*mut c_void, u32, u32, u32, *const c_char, u32) -> CuteafdStatus;
        // SAFETY: resolving the symbol does not call it.
        let connect: ConnectFlowLabelFn = self.cuteafd_rdma_rc_endpoint_connect_flow_label()?;
        let remote_gid_hex =
            CString::new(remote_gid_hex).context("RDMA remote GID contains nul byte")?;
        // SAFETY: `handle` is a live endpoint owned by the caller and the GID
        // string outlives the call.
        let status = unsafe {
            connect(handle, remote_qp_num, remote_psn, remote_lid, remote_gid_hex.as_ptr(), flow_label)
        };
        self.status_to_result("cuteafd_rdma_rc_endpoint_connect_flow_label", status)
    }

    /// Registers the first `bytes` of the endpoint's send buffer for remote
    /// reads and returns its (address, rkey).
    pub fn rdma_rc_endpoint_expose_send_read(&self, handle: *mut c_void, bytes: usize) -> Result<(u64, u32)> {
        let _failure_boundary = memory_ledger::fault::boundary();
        type ExposeReadFn = unsafe extern "C" fn(*mut c_void, usize, *mut u64, *mut u32) -> CuteafdStatus;
        // SAFETY: resolving the symbol does not call it.
        let expose: ExposeReadFn = self.cuteafd_rdma_rc_endpoint_expose_send_read()?;
        let (mut addr, mut rkey) = (0_u64, 0_u32);
        // SAFETY: `handle` is a live endpoint; the registration covers its own
        // send buffer and is released with it.
        let status = unsafe { expose(handle, bytes, &mut addr, &mut rkey) };
        self.status_to_result("cuteafd_rdma_rc_endpoint_expose_send_read", status)?;
        Ok((addr, rkey))
    }

    /// RDMA-reads `bytes` from the peer's `remote_addr`/`rkey` into the
    /// endpoint's receive buffer at `offset` and waits up to `timeout_ms`.
    pub fn rdma_rc_endpoint_read_wait(
        &self,
        handle: *mut c_void,
        offset: usize,
        bytes: usize,
        remote_addr: u64,
        rkey: u32,
        timeout_ms: u32,
    ) -> Result<()> {
        type ReadWaitFn = unsafe extern "C" fn(*mut c_void, usize, usize, u64, u32, u32) -> CuteafdStatus;
        // SAFETY: resolving the symbol does not call it.
        let read: ReadWaitFn = self.cuteafd_rdma_rc_endpoint_read_wait()?;
        // SAFETY: `handle` is a live connected endpoint; the read lands in its
        // own registered receive buffer, which the native side bounds-checks.
        let status = unsafe { read(handle, offset, bytes, remote_addr, rkey, timeout_ms) };
        self.status_to_result("cuteafd_rdma_rc_endpoint_read_wait", status)
    }

    pub fn rdma_rc_endpoint_post_recv(
        &self,
        handle: *mut c_void,
        bytes: usize,
        wr_id: u64,
    ) -> Result<()> {
        let recv_fn: RdmaRcEndpointPostRecvFn = self.cuteafd_rdma_rc_endpoint_post_recv()?;
        let status = unsafe { recv_fn(handle, bytes, wr_id) };
        self.status_to_result("cuteafd_rdma_rc_endpoint_post_recv", status)
    }

    pub fn rdma_rc_endpoint_post_recv_at(
        &self,
        handle: *mut c_void,
        offset_bytes: usize,
        bytes: usize,
        wr_id: u64,
    ) -> Result<()> {
        let recv_fn: RdmaRcEndpointPostRecvAtFn = self.cuteafd_rdma_rc_endpoint_post_recv_at()?;
        let status = unsafe { recv_fn(handle, offset_bytes, bytes, wr_id) };
        self.status_to_result("cuteafd_rdma_rc_endpoint_post_recv_at", status)
    }

    /// Posts one receive whose header lands in the host slot at
    /// `offset_bytes` and whose payload lands in the registered GPU landing
    /// range at `[landing_offset, landing_offset + landing_bytes)`, outside the
    /// landing rotation (bounds are checked natively).
    ///
    /// # Safety
    /// `handle` is a live endpoint with a GPU landing range; that slice must
    /// not be read or rewritten by anything else until this receive completes.
    pub unsafe fn rdma_rc_endpoint_post_recv_landing_at(
        &self,
        handle: *mut c_void,
        offset_bytes: usize,
        bytes: usize,
        wr_id: u64,
        landing_offset: usize,
        landing_bytes: usize,
    ) -> Result<()> {
        let post: RdmaRcEndpointPostRecvLandingAtFn = self.cuteafd_rdma_rc_endpoint_post_recv_landing_at()?;
        // SAFETY: the caller guarantees the handle and slice contract above.
        let status = unsafe { post(handle, offset_bytes, bytes, wr_id, landing_offset, landing_bytes) };
        self.status_to_result("cuteafd_rdma_rc_endpoint_post_recv_landing_at", status)
    }

    /// Scatter each later receive: its first `header_bytes` into the host
    /// slot, the rest into `device` (registered over dma-buf). `None` restores
    /// host-only receives.
    ///
    /// # Safety
    /// `handle` is a live endpoint, and `device` must stay allocated, and not
    /// be read while a receive may still write it, until the endpoint is
    /// destroyed or its landing is cleared.
    pub unsafe fn rdma_rc_endpoint_set_recv_landing(
        &self,
        handle: *mut c_void,
        device: Option<CuteafdDeviceBuffer>,
        header_bytes: usize,
        slot_bytes: usize,
    ) -> Result<()> {
        let set_fn: RdmaRcEndpointSetRecvLandingFn = self.cuteafd_rdma_rc_endpoint_set_recv_landing()?;
        let (ptr, bytes) = device.map_or((std::ptr::null_mut(), 0), |d| (d.ptr, d.bytes));
        // SAFETY: the caller guarantees the handle and range contract above.
        let status = unsafe { set_fn(handle, ptr, bytes, header_bytes, slot_bytes) };
        self.status_to_result("cuteafd_rdma_rc_endpoint_set_recv_landing", status)
    }

    /// Probe dma-buf GPU landing on the current CUDA device and time loopback
    /// SENDs of `bytes` landing in device vs pinned host memory. The probe
    /// struct is returned even when landing is unavailable (see `status`).
    pub fn rdma_gpu_landing_probe(&self, device_name: &str, port_num: u32, gid_index: u32, bytes: usize,
        iterations: u32) -> Result<(CuteafdRdmaGpuLandingProbe, Option<String>)> {
        let _failure_boundary = memory_ledger::fault::boundary();
        let probe_fn: RdmaGpuLandingProbeFn = self.cuteafd_rdma_gpu_landing_probe()?;
        let name = CString::new(device_name).context("RDMA device name contains NUL")?;
        let mut out = CuteafdRdmaGpuLandingProbe::default();
        // SAFETY: the name is NUL-terminated, and `out` is a live struct.
        let status = unsafe { probe_fn(name.as_ptr(), port_num, gid_index, bytes, iterations, &mut out) };
        let failure = self.status_to_result("cuteafd_rdma_gpu_landing_probe", status).err().map(|e| e.to_string());
        Ok((out, failure))
    }

    pub fn rdma_rc_endpoint_post_send_at(
        &self,
        handle: *mut c_void,
        offset_bytes: usize,
        bytes: usize,
        wr_id: u64,
    ) -> Result<()> {
        let send_fn: RdmaRcEndpointPostSendAtFn = self.cuteafd_rdma_rc_endpoint_post_send_at()?;
        let status = unsafe { send_fn(handle, offset_bytes, bytes, wr_id) };
        self.status_to_result("cuteafd_rdma_rc_endpoint_post_send_at", status)
    }

    pub fn rdma_rc_endpoint_send(
        &self,
        handle: *mut c_void,
        frame: &[u8],
        wr_id: u64,
    ) -> Result<()> {
        let send_fn: RdmaRcEndpointSendFn = self.cuteafd_rdma_rc_endpoint_send()?;
        let status = unsafe { send_fn(handle, frame.as_ptr().cast(), frame.len(), wr_id) };
        self.status_to_result("cuteafd_rdma_rc_endpoint_send", status)
    }

    pub fn rdma_rc_endpoint_send_at(
        &self,
        handle: *mut c_void,
        frame: &[u8],
        offset_bytes: usize,
        wr_id: u64,
    ) -> Result<()> {
        let send_fn: RdmaRcEndpointSendAtFn = self.cuteafd_rdma_rc_endpoint_send_at()?;
        let status = unsafe {
            send_fn(
                handle,
                frame.as_ptr().cast(),
                offset_bytes,
                frame.len(),
                wr_id,
            )
        };
        self.status_to_result("cuteafd_rdma_rc_endpoint_send_at", status)
    }

    pub fn rdma_rc_endpoint_send_parts_at(
        &self,
        handle: *mut c_void,
        prefix: &[u8],
        payload: &[u8],
        offset_bytes: usize,
        wr_id: u64,
    ) -> Result<()> {
        let send_fn: RdmaRcEndpointSendPartsAtFn = self.cuteafd_rdma_rc_endpoint_send_parts_at()?;
        let status = unsafe {
            send_fn(
                handle,
                prefix.as_ptr().cast(),
                prefix.len(),
                payload.as_ptr().cast(),
                payload.len(),
                offset_bytes,
                wr_id,
            )
        };
        self.status_to_result("cuteafd_rdma_rc_endpoint_send_parts_at", status)
    }

    pub fn rdma_rc_endpoint_poll(
        &self,
        handle: *mut c_void,
        expected_send_completions: u32,
        expected_recv_completions: u32,
        max_poll_iterations: u32,
        active_event_poll_timeout_ms: u32,
    ) -> Result<CuteafdRdmaRcCompletionStats> {
        let mut stats = CuteafdRdmaRcCompletionStats::default();
        if let Ok(poll_fn) = self.cuteafd_rdma_rc_endpoint_poll_with_timeout() {
            let status = unsafe {
                poll_fn(
                    handle,
                    expected_send_completions,
                    expected_recv_completions,
                    max_poll_iterations,
                    active_event_poll_timeout_ms,
                    &mut stats,
                )
            };
            self.status_to_result("cuteafd_rdma_rc_endpoint_poll_with_timeout", status)?;
        } else {
            let poll_fn: RdmaRcEndpointPollFn = self.cuteafd_rdma_rc_endpoint_poll()?;
            let status = unsafe {
                poll_fn(
                    handle,
                    expected_send_completions,
                    expected_recv_completions,
                    max_poll_iterations,
                    &mut stats,
                )
            };
            self.status_to_result("cuteafd_rdma_rc_endpoint_poll", status)?;
        }
        Ok(stats)
    }

    pub fn rdma_rc_endpoint_try_poll(
        &self,
        handle: *mut c_void,
        max_send_completions: u32,
        max_recv_completions: u32,
    ) -> Result<CuteafdRdmaRcCompletionStats> {
        let mut stats = CuteafdRdmaRcCompletionStats::default();
        let status = unsafe {
            (self.rdma_rc_endpoint_try_poll_fn)(
                handle,
                max_send_completions,
                max_recv_completions,
                &mut stats,
            )
        };
        self.status_to_result("cuteafd_rdma_rc_endpoint_try_poll", status)?;
        Ok(stats)
    }

    pub fn rdma_rc_endpoint_copy_recv(
        &self,
        handle: *mut c_void,
        out: &mut [u8],
        bytes: usize,
    ) -> Result<()> {
        let copy_fn: RdmaRcEndpointCopyRecvFn = self.cuteafd_rdma_rc_endpoint_copy_recv()?;
        let status = unsafe { copy_fn(handle, out.as_mut_ptr().cast(), out.len(), bytes) };
        self.status_to_result("cuteafd_rdma_rc_endpoint_copy_recv", status)
    }

    pub fn rdma_rc_endpoint_copy_recv_at(
        &self,
        handle: *mut c_void,
        out: &mut [u8],
        offset_bytes: usize,
        bytes: usize,
    ) -> Result<()> {
        let copy_fn: RdmaRcEndpointCopyRecvAtFn = self.cuteafd_rdma_rc_endpoint_copy_recv_at()?;
        let status = unsafe {
            copy_fn(
                handle,
                out.as_mut_ptr().cast(),
                out.len(),
                offset_bytes,
                bytes,
            )
        };
        self.status_to_result("cuteafd_rdma_rc_endpoint_copy_recv_at", status)
    }

    /// Registers `[ptr, ptr + bytes)` on the endpoint's protection domain for
    /// [`Self::rdma_rc_endpoint_post_send_slot_region`]; returns the region index.
    ///
    /// # Safety
    /// The range must be host memory that stays allocated until the endpoint is
    /// destroyed.
    pub unsafe fn rdma_rc_endpoint_register_region(
        &self,
        handle: *mut c_void,
        ptr: *mut c_void,
        bytes: usize,
    ) -> Result<u32> {
        let _failure_boundary = memory_ledger::fault::boundary();
        type RegisterFn = unsafe extern "C" fn(*mut c_void, *mut c_void, usize, *mut u32) -> CuteafdStatus;
        let register: RegisterFn = self.cuteafd_rdma_rc_endpoint_register_region()?;
        let mut region = 0;
        let status = unsafe { register(handle, ptr, bytes, &mut region) };
        self.status_to_result("cuteafd_rdma_rc_endpoint_register_region", status)?;
        Ok(region)
    }

    /// Registers CUDA device storage through dma-buf (the host pages that hold it).
    ///
    /// # Safety
    /// The allocation must remain live until endpoint destruction completes.
    pub unsafe fn rdma_rc_endpoint_register_device_region(
        &self, handle: *mut c_void, ptr: *mut c_void, bytes: usize,
    ) -> Result<u32> {
        let _failure_boundary = memory_ledger::fault::boundary();
        let register = self.cuteafd_rdma_rc_endpoint_register_device_region()?;
        let mut region = 0;
        // SAFETY: the caller retains the allocation for the endpoint's lifetime.
        let status = unsafe { register(handle, ptr, bytes, &mut region) };
        self.status_to_result("cuteafd_rdma_rc_endpoint_register_device_region", status)?;
        Ok(region)
    }

    /// Posts a signaled SEND gathering `slot_bytes` at `slot_offset` of the send
    /// ring and `region_bytes` at `region_offset` of a registered region.
    #[allow(clippy::too_many_arguments)]
    pub fn rdma_rc_endpoint_post_send_slot_region(
        &self,
        handle: *mut c_void,
        slot_offset: usize,
        slot_bytes: usize,
        region: u32,
        region_offset: usize,
        region_bytes: usize,
        wr_id: u64,
    ) -> Result<()> {
        type PostFn = unsafe extern "C" fn(*mut c_void, usize, usize, u32, usize, usize, u64) -> CuteafdStatus;
        let post: PostFn = self.cuteafd_rdma_rc_endpoint_post_send_slot_region()?;
        let status = unsafe { post(handle, slot_offset, slot_bytes, region, region_offset, region_bytes, wr_id) };
        self.status_to_result("cuteafd_rdma_rc_endpoint_post_send_slot_region", status)
    }

    pub fn rdma_rc_endpoint_destroy(&self, handle: *mut c_void) -> Result<()> {
        let destroy_fn: RdmaRcEndpointDestroyFn = self.cuteafd_rdma_rc_endpoint_destroy()?;
        let pending = memory_ledger::begin_endpoint_free(handle as usize);
        // SAFETY: endpoint ownership and quiescence are established by the caller.
        let status = unsafe { destroy_fn(handle) };
        if status != CUTEAFD_STATUS_OK {
            pending.restore();
            return self.status_to_result("cuteafd_rdma_rc_endpoint_destroy", status);
        }
        pending.commit();
        Ok(())
    }

    /// Metadata-only symbol check; terminal ownership is unavailable on older
    /// libraries and must be rejected before external landing allocation.
    pub fn rdma_rc_endpoint_quiesce_available(&self) -> Result<()> {
        // SAFETY: resolving a function does not invoke it or create CUDA state.
        let _: RdmaRcEndpointDestroyFn = self.cuteafd_rdma_rc_endpoint_quiesce()?;
        Ok(())
    }

    pub fn rdma_rc_endpoint_quiesce(&self, handle: *mut c_void) -> Result<()> {
        // SAFETY: the transport owns the live endpoint; this optional ABI only
        // destroys its QP and retains every registration and storage owner.
        let quiesce: RdmaRcEndpointDestroyFn = self.cuteafd_rdma_rc_endpoint_quiesce()?;
        let status = unsafe { quiesce(handle) };
        self.status_to_result("cuteafd_rdma_rc_endpoint_quiesce", status)
    }

    pub fn last_error(&self) -> Result<String> {
        let last_error_fn: LastErrorFn = self.cuteafd_last_error()?;
        read_native_last_error(last_error_fn)
    }

    fn status_to_result(&self, context: &str, status: CuteafdStatus) -> Result<()> {
        self.status_error(context, status)
            .map_or(Ok(()), |error| Err(memory_ledger::capture_failure(error.into())))
    }

    fn status_error(&self, context: &str, status: CuteafdStatus) -> Option<NativeStatusError> {
        (status != CUTEAFD_STATUS_OK).then(|| NativeStatusError {
            context: context.to_string(),
            status,
            detail: self.last_error().unwrap_or_else(|err| format!("last error unavailable: {err}")),
        })
    }
}

fn read_native_last_error(last_error_fn: LastErrorFn) -> Result<String> {
    let mut buf = vec![0 as c_char; 512];
    // SAFETY: native writes at most buf.len() bytes and retains the error across reads.
    let mut status = unsafe { last_error_fn(buf.as_mut_ptr(), buf.len()) };
    if status == CUTEAFD_STATUS_BUFFER_TOO_SMALL {
        buf.resize(4096, 0);
        // SAFETY: the resized output is live and bounded for this synchronous retry.
        status = unsafe { last_error_fn(buf.as_mut_ptr(), buf.len()) };
    }
    if status != CUTEAFD_STATUS_OK && status != CUTEAFD_STATUS_BUFFER_TOO_SMALL {
        anyhow::bail!("cuteafd_last_error returned status {status}");
    }
    let mut message = c_char_array_to_string(&buf);
    if status == CUTEAFD_STATUS_BUFFER_TOO_SMALL {
        message.push_str(" [truncated]");
    }
    Ok(message)
}

pub fn c_char_array_to_string(value: &[c_char]) -> String {
    let nul = value.iter().position(|ch| *ch == 0).unwrap_or(value.len());
    let bytes = value[..nul].iter().map(|ch| *ch as u8).collect::<Vec<_>>();
    String::from_utf8_lossy(&bytes).into_owned()
}

fn validate_positive_dim(context: &str, dim: i32) -> Result<()> {
    if dim <= 0 {
        anyhow::bail!("{context} must be positive, got {dim}");
    }
    Ok(())
}

fn validate_f32_rows(context: &str, rows: i32, hidden: i32) -> Result<()> {
    validate_positive_dim(&format!("{context} rows"), rows)?;
    validate_positive_dim(&format!("{context} hidden"), hidden)?;
    Ok(())
}

fn validate_f32_buffer_values(
    context: &str,
    buffer: CuteafdDeviceBuffer,
    value_count: usize,
) -> Result<()> {
    validate_device_buffer_bytes(context, buffer, checked_f32_bytes(context, value_count)?)
}

fn validate_u32_buffer_values(
    context: &str,
    buffer: CuteafdDeviceBuffer,
    value_count: usize,
) -> Result<()> {
    validate_device_buffer_bytes(
        context,
        buffer,
        value_count
            .checked_mul(std::mem::size_of::<u32>())
            .with_context(|| format!("{context} byte count overflows usize"))?,
    )
}


fn validate_u64_buffer_values(
    context: &str,
    buffer: CuteafdDeviceBuffer,
    value_count: usize,
) -> Result<()> {
    validate_device_buffer_bytes(
        context,
        buffer,
        value_count
            .checked_mul(std::mem::size_of::<u64>())
            .with_context(|| format!("{context} byte count overflows usize"))?,
    )
}

fn validate_u16_buffer_values(
    context: &str,
    buffer: CuteafdDeviceBuffer,
    value_count: usize,
) -> Result<()> {
    validate_device_buffer_bytes(
        context,
        buffer,
        value_count
            .checked_mul(std::mem::size_of::<u16>())
            .with_context(|| format!("{context} byte count overflows usize"))?,
    )
}

fn checked_row_values(context: &str, rows: usize, row_width: usize) -> Result<usize> {
    rows.checked_mul(row_width)
        .with_context(|| format!("{context} row value count overflows usize"))
}

fn checked_f32_bytes(context: &str, value_count: usize) -> Result<usize> {
    value_count
        .checked_mul(std::mem::size_of::<f32>())
        .with_context(|| format!("{context} byte count overflows usize"))
}



#[allow(clippy::too_many_arguments)]
fn validate_row_gather_f32_to_fp8_e4m3_row_scaled_buffers(
    context: &str,
    src: CuteafdDeviceBuffer,
    src_rows: usize,
    row_indices: CuteafdDeviceBuffer,
    dst: CuteafdDeviceBuffer,
    rows: usize,
    row_width: usize,
    dst_row_stride_bytes: usize,
) -> Result<()> {
    if rows == 0 || row_width == 0 || src_rows == 0 {
        anyhow::bail!("{context} rows, row_width, and src_rows must be positive");
    }
    let minimum_stride = row_width
        .checked_add(std::mem::size_of::<f32>())
        .with_context(|| format!("{context} minimum row stride overflows usize"))?;
    if dst_row_stride_bytes < minimum_stride
        || dst_row_stride_bytes % std::mem::align_of::<f32>() != 0
    {
        anyhow::bail!(
            "{context} destination row stride {dst_row_stride_bytes} must be FP32-aligned and at least {minimum_stride} bytes"
        );
    }
    validate_f32_buffer_values(
        &format!("{context} src"),
        src,
        checked_row_values(&format!("{context} src"), src_rows, row_width)?,
    )?;
    validate_u32_buffer_values(&format!("{context} row_indices"), row_indices, rows)?;
    validate_device_buffer_bytes(
        &format!("{context} dst"),
        dst,
        rows.checked_mul(dst_row_stride_bytes)
            .with_context(|| format!("{context} destination byte count overflows usize"))?,
    )
}




#[allow(clippy::too_many_arguments)]
fn validate_row_gather_f32_to_nvfp4_e2m1_fp8_e4m3_buffers(
    context: &str,
    src: CuteafdDeviceBuffer,
    src_rows: usize,
    row_indices: CuteafdDeviceBuffer,
    dst: CuteafdDeviceBuffer,
    rows: usize,
    row_width: usize,
    dst_row_stride_bytes: usize,
) -> Result<()> {
    if rows == 0 || src_rows == 0 {
        anyhow::bail!("{context} rows and src_rows must be positive");
    }
    let minimum_stride = checked_nvfp4_e2m1_fp8_e4m3_row_bytes(context, row_width)?;
    if dst_row_stride_bytes < minimum_stride {
        anyhow::bail!(
            "{context} destination row stride {dst_row_stride_bytes} must be at least {minimum_stride} bytes"
        );
    }
    validate_f32_buffer_values(
        &format!("{context} src"),
        src,
        checked_row_values(&format!("{context} src"), src_rows, row_width)?,
    )?;
    validate_u32_buffer_values(&format!("{context} row_indices"), row_indices, rows)?;
    validate_device_buffer_bytes(
        &format!("{context} dst"),
        dst,
        rows.checked_mul(dst_row_stride_bytes)
            .with_context(|| format!("{context} destination byte count overflows usize"))?,
    )
}


fn validate_bf16_to_f32_accumulation(
    src: CuteafdDeviceBuffer,
    dst: CuteafdDeviceBuffer,
    count: usize,
) -> Result<()> {
    if count == 0 { return Ok(()); }
    let context = "cuteafd_cuda_accumulate_bf16_to_f32_async";
    validate_u16_buffer_values(context, src, count)?;
    validate_f32_buffer_values(context, dst, count)?;
    anyhow::ensure!(src.device_id >= 0 && src.device_id == dst.device_id,
        "{context} source/destination devices differ");
    let source = src.ptr as usize;
    let destination = dst.ptr as usize;
    anyhow::ensure!(source % 2 == 0 && destination % 4 == 0,
        "{context} unaligned source/destination");
    let source_end = source.checked_add(count.checked_mul(2).context("BF16 extent overflow")?)
        .context("BF16 address overflow")?;
    let destination_end = destination.checked_add(checked_f32_bytes(context, count)?)
        .context("F32 address overflow")?;
    anyhow::ensure!(source_end <= destination || destination_end <= source,
        "{context} source/destination overlap");
    Ok(())
}

fn validate_f32_to_bf16_buffers(
    context: &str,
    src: CuteafdDeviceBuffer,
    dst: CuteafdDeviceBuffer,
    count: usize,
) -> Result<()> {
    if count == 0 {
        return Ok(());
    }
    validate_f32_buffer_values(&format!("{context} src"), src, count)?;
    validate_u16_buffer_values(&format!("{context} dst"), dst, count)
}






fn checked_nvfp4_e2m1_fp8_e4m3_row_bytes(context: &str, row_width: usize) -> Result<usize> {
    if row_width == 0 || row_width % 16 != 0 {
        anyhow::bail!("{context} row_width must be a positive multiple of 16, got {row_width}");
    }
    row_width
        .checked_div(2)
        .and_then(|packed| packed.checked_add(row_width / 16))
        .with_context(|| format!("{context} NVFP4 row byte count overflows usize"))
}

#[allow(clippy::too_many_arguments)]
fn validate_route_shard_reduction_buffers(
    context: &str,
    buffers: &CuteafdRouteShardReductionBuffers,
    rows: usize,
    row_width: usize,
    peer_row_stride_bytes: usize,
    local_dtype: u32,
    peer_dtype: u32,
    peer_count: usize,
) -> Result<()> {
    if rows == 0 || row_width == 0 {
        anyhow::bail!("{context} rows and row_width must be positive");
    }
    if !(1..=buffers.peers.len()).contains(&peer_count) {
        anyhow::bail!(
            "{context} peer count {peer_count} must be in 1..={}",
            buffers.peers.len()
        );
    }
    let values = checked_row_values(context, rows, row_width)?;
    match local_dtype {
        CUTEAFD_ROUTE_SHARD_LOCAL_F32 => {
            validate_f32_buffer_values(&format!("{context} local_f32"), buffers.local, values)?;
        }
        CUTEAFD_ROUTE_SHARD_LOCAL_BF16 => {
            validate_u16_buffer_values(&format!("{context} local_bf16"), buffers.local, values)?;
        }
        other => anyhow::bail!("{context} unsupported local dtype {other}"),
    }
    validate_f32_buffer_values(&format!("{context} output_f32"), buffers.output_f32, values)?;
    let minimum_peer_stride = match peer_dtype {
        CUTEAFD_ROUTE_SHARD_WIRE_BF16 => row_width
            .checked_mul(std::mem::size_of::<u16>())
            .with_context(|| format!("{context} BF16 row byte count overflows usize"))?,
        CUTEAFD_ROUTE_SHARD_WIRE_FP8_E4M3_ROW_SCALED => {
            if peer_row_stride_bytes % std::mem::align_of::<f32>() != 0 {
                anyhow::bail!("{context} FP8 peer row stride must be FP32-aligned");
            }
            row_width
                .checked_add(std::mem::size_of::<f32>())
                .with_context(|| format!("{context} FP8 row byte count overflows usize"))?
        }
        CUTEAFD_ROUTE_SHARD_WIRE_NVFP4_E2M1_FP8_E4M3 => {
            checked_nvfp4_e2m1_fp8_e4m3_row_bytes(context, row_width)?
        }
        other => anyhow::bail!("{context} unsupported peer dtype {other}"),
    };
    if peer_row_stride_bytes < minimum_peer_stride {
        anyhow::bail!(
            "{context} peer row stride {peer_row_stride_bytes} is below {minimum_peer_stride}"
        );
    }
    let peer_bytes = rows
        .checked_mul(peer_row_stride_bytes)
        .with_context(|| format!("{context} peer byte count overflows usize"))?;
    for (index, peer) in buffers.peers[..peer_count].iter().copied().enumerate() {
        validate_device_buffer_bytes(&format!("{context} peer {index}"), peer, peer_bytes)?;
    }
    Ok(())
}













































fn validate_embedding_lookup_bf16_buffers(
    context: &str,
    embedding: CuteafdDeviceBuffer,
    token_ids: CuteafdDeviceBuffer,
    out: CuteafdDeviceBuffer,
    rows: usize,
    vocab: usize,
    hidden: usize,
) -> Result<()> {
    if rows == 0 {
        anyhow::bail!("{context} rows must be positive");
    }
    if vocab == 0 {
        anyhow::bail!("{context} vocab must be positive");
    }
    if hidden == 0 {
        anyhow::bail!("{context} hidden must be positive");
    }
    let embedding_values = checked_row_values(&format!("{context} embedding"), vocab, hidden)?;
    let out_values = checked_row_values(&format!("{context} out"), rows, hidden)?;
    validate_u16_buffer_values(&format!("{context} embedding"), embedding, embedding_values)?;
    validate_u32_buffer_values(&format!("{context} token_ids"), token_ids, rows)?;
    validate_u16_buffer_values(&format!("{context} out"), out, out_values)
}






/// Validate the buffers and per-row parameter block for the v4.1 GPU
/// target-sampler (design §5.4) before a launch.
///
/// Mirrors `TargetSamplingParams::new` (`target_sampling.rs:108-134`) per row
/// and the buffer-extent checks of `validate_logits_argmax_buffers`. Device
/// pointers are passed as `CuteafdDeviceBuffer` values whose `ptr` field is the
/// raw address, so the same code validates real device allocations and the
/// synthetic addresses used by the FFI tests.
#[allow(clippy::too_many_arguments)]
/// The kernel dereferences the parameter block on device, so the launched
/// pointer must be a device allocation of one 64-byte block per row. The host
/// slice the wrapper also takes is the validator's input and is never launched.
fn validate_v41_params_device(context: &str, params_device: CuteafdDeviceBuffer,
    rows: usize,
) -> Result<()> {
    if params_device.ptr.is_null() {
        anyhow::bail!("{context} params must point at device memory");
    }
    let needed = rows
        .checked_mul(CUTEAFD_V41_SAMPLER_PARAM_BYTES)
        .context("v4.1 sampler parameter extent overflow")?;
    if params_device.bytes < needed {
        anyhow::bail!(
            "{context} params device buffer holds {} bytes, need {needed}",
            params_device.bytes
        );
    }
    Ok(())
}

/// Shared validation for the chunk-3b K5 entry points: the K1 buffer contract,
/// the optional rank-order arenas (read-only here), and the required
/// `rank_retained_count`/`out_indices`/`out_status` buffers. `out_total` and
/// `out_nucleus_count` are optional (design D3) and are only checked when
/// supplied.
///
/// K5 consumes K3/K4's `out_retained_count` and the rank-order arena **by block
/// row** while `out_*` are keyed by `output_row`; a non-identity `output_row`
/// mapping would pair a row with another row's retained count. The nucleus entry
/// point therefore requires `params[r].output_row == r` for every row. K1/K2/K3/
/// K4 keep supporting scattered `output_row`; only K5's consumption is affected.
#[allow(clippy::too_many_arguments)]
fn validate_v41_nucleus_buffers(
    context: &str,
    logits: CuteafdDeviceBuffer,
    rows: usize,
    vocab: usize,
    logits_stride: usize,
    params: &[CuteafdV41SamplerRow],
    mask_words: Option<CuteafdDeviceBuffer>,
    mask_words_per_row: usize,
    rank_order_ids: Option<CuteafdDeviceBuffer>,
    rank_order_capacity: usize,
    rank_retained_count: CuteafdDeviceBuffer,
    out_indices: CuteafdDeviceBuffer,
    out_status: CuteafdDeviceBuffer,
    out_total: Option<CuteafdDeviceBuffer>,
    out_nucleus_count: Option<CuteafdDeviceBuffer>,
    scratch: CuteafdDeviceBuffer,
) -> Result<()> {
    validate_v41_sampling_buffers(
        context,
        logits,
        rows,
        vocab,
        logits_stride,
        params,
        mask_words,
        mask_words_per_row,
        scratch,
        scratch,
        scratch,
        scratch,
        None,
        None,
        scratch,
    )?;
    for (row, params) in params.iter().enumerate() {
        if params.output_row as usize != row {
            anyhow::bail!(
                "{context} row {row} has output_row {}, but the nucleus entry point requires \
                 output_row == block row: K5 consumes K3/K4's rank_retained_count and rank-order \
                 arena by block row while out_* are written by output_row",
                params.output_row
            );
        }
    }
    validate_u32_buffer_values(&format!("{context} rank_retained_count"), rank_retained_count, rows)?;
    validate_u32_buffer_values(&format!("{context} out_indices"), out_indices, rows)?;
    validate_u32_buffer_values(&format!("{context} out_status"), out_status, rows)?;
    if let Some(total) = out_total {
        validate_f32_buffer_values(&format!("{context} out_total"), total, rows)?;
    }
    if let Some(nucleus) = out_nucleus_count {
        validate_u32_buffer_values(&format!("{context} out_nucleus_count"), nucleus, rows)?;
    }
    match rank_order_ids {
        None => {
            if rank_order_capacity != 0 {
                anyhow::bail!(
                    "{context} rank_order_capacity is {rank_order_capacity} but no rank-order \
                     arena was supplied"
                );
            }
        }
        Some(ids) => {
            if rank_order_capacity == 0 {
                anyhow::bail!(
                    "{context} a rank-order arena was supplied with a zero per-row capacity"
                );
            }
            let values =
                checked_row_values(&format!("{context} rank_order_ids"), rows, rank_order_capacity)?;
            validate_u32_buffer_values(&format!("{context} rank_order_ids"), ids, values)?;
            let max_top_k = params.iter().map(|params| params.top_k).max().unwrap_or(0) as usize;
            if rank_order_capacity < max_top_k {
                anyhow::bail!(
                    "{context} rank_order_capacity {rank_order_capacity} is below the batch's \
                     maximum top_k {max_top_k}"
                );
            }
        }
    }
    Ok(())
}

fn validate_v41_sampling_buffers(
    context: &str,
    logits: CuteafdDeviceBuffer,
    rows: usize,
    vocab: usize,
    logits_stride: usize,
    params: &[CuteafdV41SamplerRow],
    mask_words: Option<CuteafdDeviceBuffer>,
    mask_words_per_row: usize,
    out_indices: CuteafdDeviceBuffer,
    out_status: CuteafdDeviceBuffer,
    out_status_detail: CuteafdDeviceBuffer,
    out_scores: CuteafdDeviceBuffer,
    out_total: Option<CuteafdDeviceBuffer>,
    out_nucleus_count: Option<CuteafdDeviceBuffer>,
    scratch: CuteafdDeviceBuffer,
) -> Result<()> {
    if rows == 0 {
        anyhow::bail!("{context} rows must be positive");
    }
    if vocab == 0 {
        anyhow::bail!("{context} vocab must be positive");
    }
    if vocab > u32::MAX as usize {
        anyhow::bail!("{context} vocab must fit in u32 output indices");
    }
    if logits_stride < vocab {
        anyhow::bail!(
            "{context} logits_stride {logits_stride} is smaller than vocab {vocab}"
        );
    }
    if params.len() != rows {
        anyhow::bail!(
            "{context} params must hold one block per row: have {}, need {rows}",
            params.len()
        );
    }
    let expected_words = vocab.div_ceil(32);
    match (mask_words, mask_words_per_row) {
        (Some(_), 0) => anyhow::bail!("{context} mask_words require a positive mask_words_per_row"),
        (None, 0) => {}
        (None, provided) => anyhow::bail!(
            "{context} mask_words_per_row must be 0 when no mask buffer is supplied, got {provided}"
        ),
        (Some(_), provided) if provided != expected_words => anyhow::bail!(
            "{context} mask_words_per_row must equal ceil(vocab/32) = {expected_words}, got {provided}"
        ),
        (Some(_), _) => {}
    }
    for (row, params) in params.iter().enumerate() {
        if !params.temperature.is_finite() || !(0.0..=2.0).contains(&params.temperature) {
            anyhow::bail!(
                "{context} row {row} temperature must be finite and in [0, 2], got {}",
                params.temperature
            );
        }
        if !params.top_p.is_finite() || params.top_p <= 0.0 || params.top_p > 1.0 {
            anyhow::bail!(
                "{context} row {row} top_p must be finite and in (0, 1], got {}",
                params.top_p
            );
        }
        if !params.min_p.is_finite() || !(0.0..=1.0).contains(&params.min_p) {
            anyhow::bail!(
                "{context} row {row} min_p must be finite and in [0, 1], got {}",
                params.min_p
            );
        }
        // The device never calls `logf`; `ln_min_p` is the host-precomputed
        // threshold. `min_p == 0` must ship `-inf`, otherwise a row silently
        // gets a finite min_p threshold the caller did not ask for.
        if params.min_p == 0.0 {
            if !params.ln_min_p.is_infinite() || params.ln_min_p > 0.0 {
                anyhow::bail!(
                    "{context} row {row} min_p is 0, so ln_min_p must be -inf, got {}",
                    params.ln_min_p
                );
            }
        } else {
            let expected = params.min_p.ln();
            if !params.ln_min_p.is_finite() || params.ln_min_p != expected {
                anyhow::bail!(
                    "{context} row {row} ln_min_p must be f32::ln(min_p) = {expected}, got {}",
                    params.ln_min_p
                );
            }
        }
        if params.reserved0 != 0 || params.reserved1 != 0 || params.reserved2 != 0 {
            anyhow::bail!("{context} row {row} reserved fields must be zero");
        }
        if (params.flags & !CUTEAFD_V41_SAMPLER_FLAG_KNOWN_MASK) != 0 {
            anyhow::bail!(
                "{context} row {row} flags contain unknown bits: {:#x}",
                params.flags
            );
        }
        // `STRICT_FINITE` opts a row into the whole-row finiteness check the
        // greedy and constrained paths always perform. It is meaningless for a
        // plainly stochastic, unconstrained row, and the host does not set it
        // there: requiring greedy or a real mask keeps the header, the host, the
        // kernel and this validator telling the same story.
        if (params.flags & CUTEAFD_V41_SAMPLER_FLAG_STRICT_FINITE) != 0 {
            let greedy = params.temperature < 1e-5
                || params.top_k == 1
                || (params.flags & CUTEAFD_V41_SAMPLER_FLAG_GREEDY) != 0;
            let masked = (params.flags & CUTEAFD_V41_SAMPLER_FLAG_NO_MASK) == 0;
            if !greedy && !masked {
                anyhow::bail!(
                    "{context} row {row} sets STRICT_FINITE but is neither greedy nor masked"
                );
            }
        }
        if params.output_row as usize >= rows {
            anyhow::bail!(
                "{context} row {row} output_row {} is outside the {rows}-row output",
                params.output_row
            );
        }
        if (params.flags & CUTEAFD_V41_SAMPLER_FLAG_NO_MASK) != 0 {
            // A row marked unconstrained must say so in `mask_row`: a caller
            // that set a real index would believe the row is constrained while
            // the kernel ignores the mask.
            if params.mask_row != CUTEAFD_V41_SAMPLER_NO_MASK_ROW {
                anyhow::bail!(
                    "{context} row {row} is unconstrained, so mask_row must be {:#x}, got {:#x}",
                    CUTEAFD_V41_SAMPLER_NO_MASK_ROW,
                    params.mask_row
                );
            }
        } else {
            if mask_words.is_none() {
                anyhow::bail!(
                    "{context} row {row} is masked but no mask buffer was supplied"
                );
            }
            let arena_row = params.mask_row as usize;
            if arena_row >= rows {
                anyhow::bail!(
                    "{context} row {row} mask_row {arena_row} is outside the {rows}-row mask arena"
                );
            }
        }
    }
    let logits_values = checked_row_values(&format!("{context} logits"), rows, logits_stride)?;
    validate_f32_buffer_values(&format!("{context} logits"), logits, logits_values)?;
    if let Some(mask_words) = mask_words {
        let values = checked_row_values(
            &format!("{context} mask_words"),
            rows,
            mask_words_per_row,
        )?;
        validate_u32_buffer_values(&format!("{context} mask_words"), mask_words, values)?;
    }
    validate_u32_buffer_values(&format!("{context} out_indices"), out_indices, rows)?;
    validate_u32_buffer_values(&format!("{context} out_status"), out_status, rows)?;
    validate_u32_buffer_values(&format!("{context} out_status_detail"), out_status_detail, rows)?;
    validate_f32_buffer_values(&format!("{context} out_scores"), out_scores, rows)?;
    if let Some(out_total) = out_total {
        validate_f32_buffer_values(&format!("{context} out_total"), out_total, rows)?;
    }
    if let Some(out_nucleus_count) = out_nucleus_count {
        validate_u32_buffer_values(
            &format!("{context} out_nucleus_count"),
            out_nucleus_count,
            rows,
        )?;
    }
    let scratch_bytes = rows
        .checked_mul(CUTEAFD_V41_SAMPLER_SCRATCH_BYTES)
        .with_context(|| format!("{context} scratch byte count overflows usize"))?;
    validate_device_buffer_bytes(&format!("{context} scratch"), scratch, scratch_bytes)
}

/// Host-side validation for the chunk-3a K3/K4 entry points.
///
/// Every field the chunk-1 validator already pins (logits extent, parameter
/// blocks, mask width and mask semantics, status codes, `output_row` bounds,
/// `ln_min_p` consistency) is reused verbatim: the K1/K2 output buffers do not
/// exist on this entry point, so `scratch` stands in for them. The validator
/// only checks pointer/extent for those, and the scratch extent (`rows * 64`)
/// dominates each of them, so the reuse cannot weaken a check.
///
/// The rank-order arena is all-or-nothing: either both arenas are supplied with
/// a positive per-row capacity that covers every row's `top_k`, or both are
/// absent and `capacity == 0` (selection-only).
fn validate_v41_topk_select_buffers(
    context: &str,
    logits: CuteafdDeviceBuffer,
    rows: usize,
    vocab: usize,
    logits_stride: usize,
    params: &[CuteafdV41SamplerRow],
    mask_words: Option<CuteafdDeviceBuffer>,
    mask_words_per_row: usize,
    rank_order_ids: Option<CuteafdDeviceBuffer>,
    rank_order_scratch: Option<CuteafdDeviceBuffer>,
    rank_order_capacity: usize,
    out_retained_count: CuteafdDeviceBuffer,
    out_pivot_passes: CuteafdDeviceBuffer,
    scratch: CuteafdDeviceBuffer,
) -> Result<()> {
    validate_v41_sampling_buffers(
        context,
        logits,
        rows,
        vocab,
        logits_stride,
        params,
        mask_words,
        mask_words_per_row,
        scratch,
        scratch,
        scratch,
        scratch,
        None,
        None,
        scratch,
    )?;
    validate_u32_buffer_values(
        &format!("{context} out_retained_count"),
        out_retained_count,
        rows,
    )?;
    validate_u32_buffer_values(&format!("{context} out_pivot_passes"), out_pivot_passes, rows)?;
    match (rank_order_ids, rank_order_scratch) {
        (None, None) => {
            if rank_order_capacity != 0 {
                anyhow::bail!(
                    "{context} rank_order_capacity is {rank_order_capacity} but no rank-order \
                     arenas were supplied"
                );
            }
        }
        (Some(ids), Some(rank_scratch)) => {
            if rank_order_capacity == 0 {
                anyhow::bail!(
                    "{context} rank-order arenas were supplied with a zero per-row capacity"
                );
            }
            let values =
                checked_row_values(&format!("{context} rank_order_ids"), rows, rank_order_capacity)?;
            validate_u32_buffer_values(&format!("{context} rank_order_ids"), ids, values)?;
            validate_u64_buffer_values(
                &format!("{context} rank_order_scratch"),
                rank_scratch,
                values,
            )?;
            let max_top_k = params.iter().map(|params| params.top_k).max().unwrap_or(0) as usize;
            if rank_order_capacity < max_top_k {
                anyhow::bail!(
                    "{context} rank_order_capacity {rank_order_capacity} is below the batch's \
                     maximum top_k {max_top_k}"
                );
            }
        }
        _ => anyhow::bail!(
            "{context} the rank-order id and scratch arenas must be supplied together"
        ),
    }
    Ok(())
}

fn validate_logits_argmax_buffers(
    context: &str,
    logits: CuteafdDeviceBuffer,
    out_indices: CuteafdDeviceBuffer,
    out_scores: CuteafdDeviceBuffer,
    rows: usize,
    vocab: usize,
) -> Result<()> {
    if rows == 0 {
        anyhow::bail!("{context} rows must be positive");
    }
    if vocab == 0 {
        anyhow::bail!("{context} vocab must be positive");
    }
    if vocab > u32::MAX as usize {
        anyhow::bail!("{context} vocab must fit in u32 output indices");
    }
    let logits_values = checked_row_values(&format!("{context} logits"), rows, vocab)?;
    validate_f32_buffer_values(&format!("{context} logits"), logits, logits_values)?;
    validate_u32_buffer_values(&format!("{context} out_indices"), out_indices, rows)?;
    validate_f32_buffer_values(&format!("{context} out_scores"), out_scores, rows)
}



fn validate_device_buffer_bytes(
    context: &str,
    buffer: CuteafdDeviceBuffer,
    required_bytes: usize,
) -> Result<()> {
    if buffer.ptr.is_null() {
        anyhow::bail!("{context} buffer pointer is null");
    }
    if buffer.bytes < required_bytes {
        anyhow::bail!(
            "{context} buffer is too small: has {} bytes, needs {required_bytes}",
            buffer.bytes
        );
    }
    Ok(())
}



#[cfg(test)]
mod tests {
    use super::*;
    use std::env;
    use std::path::PathBuf;

    /// #1527: 20 views that touch on both sides with equal device and flags, though 0..10 and
    /// 10..20 belong to different device allocations and different host buffers. Each stays its
    /// own copy; a failing copy ends the list.
    #[test]
    fn touching_views_of_different_owners_stay_separate_copies() {
        let (len, base, host) = (4096usize, 0x10_0000usize, 0x90_0000usize);
        let dsts: Vec<_> = (0..20).map(|i| CuteafdDeviceBuffer {
            ptr: (base + i * len) as *mut c_void, bytes: if i < 10 { (10 - i) * len } else { (20 - i) * len },
            device_id: 0, flags: 3,
        }).collect();
        let srcs: Vec<_> = (0..20).map(|i| CuteafdHostBuffer { ptr: (host + i * len) as *mut c_void, bytes: len, flags: 1 }).collect();
        let bytes = vec![len; 20];
        assert!(dsts.len() > HOST_TO_DEVICE_BATCH_MAX_COPIES);
        let mut calls = Vec::new();
        host_to_device_singles(&dsts, &srcs, &bytes, |dst, src, bytes| {
            calls.push((dst.ptr as usize, dst.bytes, src as usize, bytes));
            Ok(())
        }).unwrap();
        let expected: Vec<_> = (0..20).map(|i| (base + i * len, dsts[i].bytes, host + i * len, len)).collect();
        assert_eq!(calls, expected);
        let mut issued = 0;
        let failed = host_to_device_singles(&dsts, &srcs, &bytes, |_, _, _| {
            if issued == 12 { anyhow::bail!("copy 12 failed"); }
            issued += 1;
            Ok(())
        });
        assert!(failed.is_err());
        assert_eq!(issued, 12, "nothing after the failing copy is issued");
    }

    #[test]
    fn native_last_error_retries_and_retains_truncated_diagnostics() -> Result<()> {
        thread_local! {
            static ERROR: std::cell::RefCell<(String, Vec<usize>)> =
                std::cell::RefCell::new((String::new(), Vec::new()));
        }
        unsafe extern "C" fn fake_last_error(out: *mut c_char, out_len: usize) -> CuteafdStatus {
            ERROR.with(|state| {
                let mut state = state.borrow_mut();
                state.1.push(out_len);
                let bytes = state.0.as_bytes();
                let count = bytes.len().min(out_len - 1);
                // SAFETY: the reader provides out_len writable bytes, including the terminator.
                unsafe {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.cast::<u8>(), count);
                    *out.add(count) = 0;
                }
                if count == bytes.len() { CUTEAFD_STATUS_OK } else { CUTEAFD_STATUS_BUFFER_TOO_SMALL }
            })
        }
        for (size, expected_calls) in [(0, vec![512]), (19, vec![512]), (511, vec![512]),
            (512, vec![512, 4096]), (4095, vec![512, 4096]), (8192, vec![512, 4096])] {
            let prefix = "cudaErrorMemoryAllocation owner=";
            let original = if size < prefix.len() { "x".repeat(size) } else {
                format!("{prefix}{}", "x".repeat(size - prefix.len()))
            };
            ERROR.with(|state| *state.borrow_mut() = (original.clone(), Vec::new()));
            let message = read_native_last_error(fake_last_error)?;
            let expected = if original.len() < 4096 { original } else {
                format!("{} [truncated]", &original[..4095])
            };
            assert_eq!(message, expected);
            ERROR.with(|state| assert_eq!(state.borrow().1, expected_calls));
        }
        let original = format!("{}\u{e9}", "x".repeat(4094));
        ERROR.with(|state| *state.borrow_mut() = (original, Vec::new()));
        assert_eq!(read_native_last_error(fake_last_error)?,
            format!("{}{} [truncated]", "x".repeat(4094), char::REPLACEMENT_CHARACTER));
        Ok(())
    }

    #[test]
    fn native_last_error_preserves_non_buffer_status_failures() {
        unsafe extern "C" fn failed_last_error(_: *mut c_char, _: usize) -> CuteafdStatus {
            1 // CUTEAFD_STATUS_INVALID_ARGUMENT
        }
        assert_eq!(read_native_last_error(failed_last_error).unwrap_err().to_string(),
            "cuteafd_last_error returned status 1");
        unsafe extern "C" fn failed_retry(_: *mut c_char, out_len: usize) -> CuteafdStatus {
            if out_len == 512 { CUTEAFD_STATUS_BUFFER_TOO_SMALL } else { 6 } // INTERNAL_ERROR
        }
        assert_eq!(read_native_last_error(failed_retry).unwrap_err().to_string(),
            "cuteafd_last_error returned status 6");
    }

    pub(super) fn draft_failure_library() -> Result<NativeLibrary> {
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        fixture.load()
    }

    pub(super) fn assert_draft_native_failure(result: Result<()>) {
        let error = result.unwrap_err();
        let tagged = error.downcast_ref::<NativeStatusError>().expect("draft launch must retain the native tag");
        assert_ne!(tagged.status, 0);
        assert_eq!(tagged.detail, "injected CPU fixture failure");
    }

    /// A launch that returns raw CUDA codes: tagged, and no code passes for a CuteAFD status.
    pub(super) fn assert_raw_cuda_failure(result: Result<()>) {
        let error = result.unwrap_err();
        let tagged = error.downcast_ref::<NativeStatusError>().expect("draft launch must retain the native tag");
        assert_eq!(tagged.status, CUTEAFD_STATUS_INTERNAL_ERROR);
        assert!(tagged.detail.contains("failed with CUDA status 98"), "{}", tagged.detail);
    }

    #[test]
    fn native_status_keeps_driver_diagnostics_and_success() -> Result<()> {
        let library = draft_failure_library()?;
        library.status_to_result("draft test", 0)?;
        assert_draft_native_failure(library.status_to_result("draft test", 98));
        Ok(())
    }

    #[test]
    fn raw_cuda_codes_never_pass_for_cuteafd_statuses() {
        cuda_status_to_result("wire decode", 0).unwrap();
        for (cuda, status) in [(2, CUTEAFD_STATUS_ALLOCATION_FAILED), (4, CUTEAFD_STATUS_INTERNAL_ERROR),
            (9, CUTEAFD_STATUS_INTERNAL_ERROR), (900, CUTEAFD_STATUS_INTERNAL_ERROR)] {
            let error = cuda_status_to_result("wire decode", cuda).unwrap_err();
            assert_eq!(error.downcast_ref::<NativeStatusError>().unwrap(), &NativeStatusError {
                context: "wire decode".into(), status, detail: format!("wire decode failed with CUDA status {cuda}") });
            assert!(format!("{error:#}").contains(&format!("CUDA status {cuda}")));
        }
    }

    #[test]
    fn only_refused_gpu_memory_is_a_memory_refusal() {
        use cuteafd_core::serving_capacity::CapacityError;
        let native = |status| anyhow::Error::new(NativeStatusError {
            context: "end capture".into(), status, detail: "out of memory".into() });
        let budget = || anyhow::Error::from(CapacityError::GpuBudgetExceeded {
            device: 0, required: 3, budget: 2, shortfall: 1 });
        for refused in [native(CUTEAFD_STATUS_ALLOCATION_FAILED), native(CUTEAFD_STATUS_ALLOCATION_FAILED).context("peer"),
            cuda_status_to_result("launch", 2).unwrap_err(), budget(), budget().context("graph executable")] {
            assert!(is_gpu_memory_refusal(&refused), "{refused:#}");
        }
        // CUDA's 4, CuteAFD's 2 and matching text are other failures.
        for other in [cuda_status_to_result("launch", 4).unwrap_err(), native(CUTEAFD_STATUS_BUFFER_TOO_SMALL),
            native(CUTEAFD_STATUS_INTERNAL_ERROR), anyhow::anyhow!("out of memory"), GraphCacheEager.into()] {
            assert!(!is_gpu_memory_refusal(&other), "{other:#}");
        }
    }

    fn native_library_path() -> Option<PathBuf> {
        if let Ok(path) = env::var("CUTEAFD_NATIVE_LIB") {
            return Some(PathBuf::from(path));
        }
        if env::var_os("CUTEAFD_DISABLE_NATIVE_AUTO_DISCOVERY").is_some() {
            return None;
        }
        let path = cuteafd_core::paths::try_repo_root()
            .ok()?
            .join("native/build/libcuteafd_native.so");
        path.exists().then_some(path)
    }

    fn load_test_library() -> Result<Option<NativeLibrary>> {
        let Some(path) = native_library_path() else {
            eprintln!("skipping native FFI test because native/build/libcuteafd_native.so is absent");
            return Ok(None);
        };
        let library = unsafe { NativeLibrary::load(path)? };
        Ok(Some(library))
    }

    /// Load the native library for a test that must actually run device code.
    ///
    /// Unlike [`load_test_library`] this never skips: a test whose entire point
    /// is a device/CPU comparison must fail when no library is present, not pass
    /// without running. `CUTEAFD_NATIVE_LIB` names a local build (how this work
    /// was verified); without it the default `native/build/` path must exist.
    fn load_device_test_library() -> Result<NativeLibrary> {
        let path = match std::env::var_os("CUTEAFD_NATIVE_LIB") {
            Some(explicit) => {
                let path = std::path::PathBuf::from(explicit);
                anyhow::ensure!(
                    path.is_file(),
                    "CUTEAFD_NATIVE_LIB points at {} which does not exist",
                    path.display()
                );
                path
            }
            None => {
                let path = native_library_path().context(
                    "the v4.1 sampler device test needs a native library; build native/ or set \
                     CUTEAFD_NATIVE_LIB to a libcuteafd_native.so",
                )?;
                anyhow::ensure!(
                    path.is_file(),
                    "the v4.1 sampler device test needs {} to exist",
                    path.display()
                );
                path
            }
        };
        let library = unsafe { NativeLibrary::load(path)? };
        Ok(library)
    }

    fn synthetic_device_buffer(address: usize, bytes: usize) -> CuteafdDeviceBuffer {
        CuteafdDeviceBuffer {
            ptr: address as *mut c_void,
            bytes,
            device_id: 0,
            flags: 0,
        }
    }

    #[test]
    fn bf16_accumulation_checks_live_extents_devices_and_disjointness() -> Result<()> {
        let src = synthetic_device_buffer(0x1000, 32);
        let dst = synthetic_device_buffer(0x2000, 64);
        validate_bf16_to_f32_accumulation(src, dst, 16)?;
        validate_bf16_to_f32_accumulation(CuteafdDeviceBuffer::default(), CuteafdDeviceBuffer::default(), 0)?;
        for (source, destination, count) in [
            (src, dst, 17),
            (CuteafdDeviceBuffer { bytes: 30, ..src }, dst, 16),
            (src, CuteafdDeviceBuffer { bytes: 60, ..dst }, 16),
            (src, CuteafdDeviceBuffer { device_id: 1, ..dst }, 16),
            (CuteafdDeviceBuffer { ptr: std::ptr::null_mut(), ..src }, dst, 16),
            (src, CuteafdDeviceBuffer { ptr: 0x1010 as *mut c_void, ..dst }, 16),
            (src, CuteafdDeviceBuffer { ptr: 0xff0 as *mut c_void, ..dst }, 16),
            (CuteafdDeviceBuffer { ptr: 0x1001 as *mut c_void, ..src }, dst, 16),
            (src, CuteafdDeviceBuffer { ptr: 0x2002 as *mut c_void, ..dst }, 16),
            (synthetic_device_buffer(usize::MAX - 1, 32), dst, 16),
            (src, dst, usize::MAX),
        ] {
            assert!(validate_bf16_to_f32_accumulation(source, destination, count).is_err());
        }
        validate_bf16_to_f32_accumulation(src, synthetic_device_buffer(0x1020, 64), 16)?;
        Ok(())
    }

    /* ---- v4.1 GPU target-sampler: ABI pin + validator ---- */

    /// The device ABI is a 64-byte struct with natural alignment. These offsets
    /// are the design's §5.1 table; a field reorder or a size change must fail
    /// here before it can silently corrupt a launch.
    #[test]
    fn v41_sampler_row_abi_layout_is_pinned() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<CuteafdV41SamplerRow>(), 64);
        assert_eq!(CUTEAFD_V41_SAMPLER_PARAM_BYTES, 64);
        assert_eq!(CUTEAFD_V41_SAMPLER_SCRATCH_BYTES, 64);
        assert_eq!(align_of::<CuteafdV41SamplerRow>(), 8);
        assert_eq!(offset_of!(CuteafdV41SamplerRow, seed), 0);
        assert_eq!(offset_of!(CuteafdV41SamplerRow, position), 8);
        assert_eq!(offset_of!(CuteafdV41SamplerRow, temperature), 16);
        assert_eq!(offset_of!(CuteafdV41SamplerRow, top_p), 20);
        assert_eq!(offset_of!(CuteafdV41SamplerRow, min_p), 24);
        assert_eq!(offset_of!(CuteafdV41SamplerRow, top_k), 28);
        assert_eq!(offset_of!(CuteafdV41SamplerRow, mask_row), 32);
        assert_eq!(offset_of!(CuteafdV41SamplerRow, flags), 36);
        assert_eq!(offset_of!(CuteafdV41SamplerRow, output_row), 40);
        assert_eq!(offset_of!(CuteafdV41SamplerRow, ln_min_p), 44);
        assert_eq!(offset_of!(CuteafdV41SamplerRow, reserved0), 48);
        assert_eq!(offset_of!(CuteafdV41SamplerRow, reserved1), 52);
        assert_eq!(offset_of!(CuteafdV41SamplerRow, reserved2), 56);
        // The documented flag bits and status codes are part of the ABI too.
        assert_eq!(CUTEAFD_V41_SAMPLER_FLAG_GREEDY, 0x1);
        assert_eq!(CUTEAFD_V41_SAMPLER_FLAG_DIAGNOSE, 0x2);
        assert_eq!(CUTEAFD_V41_SAMPLER_FLAG_NO_MASK, 0x4);
        assert_eq!(CUTEAFD_V41_SAMPLER_FLAG_ORACLE_CROSSCHECK, 0x8);
        assert_eq!(CUTEAFD_V41_SAMPLER_FLAG_STRICT_FINITE, 0x10);
        assert_eq!(CUTEAFD_V41_SAMPLER_STATUS_OK, 0);
        assert_eq!(CUTEAFD_V41_SAMPLER_STATUS_EMPTY_CANDIDATES, 1);
        assert_eq!(CUTEAFD_V41_SAMPLER_STATUS_NONFINITE_LOGIT, 2);
        assert_eq!(CUTEAFD_V41_SAMPLER_STATUS_INVALID_TEMPERATURE, 3);
        assert_eq!(CUTEAFD_V41_SAMPLER_STATUS_MASK_WIDTH, 4);
        assert_eq!(CUTEAFD_V41_SAMPLER_STATUS_INTERNAL, 5);
        assert_eq!(CUTEAFD_V41_SAMPLER_NO_DETAIL, u32::MAX);
        assert_eq!(CUTEAFD_V41_SAMPLER_NO_MASK_ROW, u32::MAX);
        assert_eq!(CUTEAFD_V41_SAMPLER_FLAG_KNOWN_MASK, 0x1F);
        // A default block is a valid unconstrained greedy row.
        let default = CuteafdV41SamplerRow::default();
        assert_eq!(default.flags, 0);
        assert_eq!(default.mask_row, CUTEAFD_V41_SAMPLER_NO_MASK_ROW);
        assert!(default.ln_min_p.is_infinite() && default.ln_min_p < 0.0);
    }

    /// `ceil(vocab/32)` and the §5.3 remainder rule, pinned on the vocabularies
    /// the design names plus the official checkpoint.
    #[test]
    fn v41_sampler_mask_width_and_remainder_rule() {
        assert_eq!(cuteafd_sampler_mask_words(1), 1);
        assert_eq!(cuteafd_sampler_mask_words(32), 1);
        assert_eq!(cuteafd_sampler_mask_words(33), 2);
        assert_eq!(cuteafd_sampler_mask_words(100), 4);
        assert_eq!(cuteafd_sampler_mask_words(127), 4);
        assert_eq!(cuteafd_sampler_mask_words(129_280), 4_040);
        assert_eq!(cuteafd_sampler_mask_words(129_281), 4_041);

        // A checkpoint-width vocabulary has no remainder: leaving the final word
        // alone is the whole rule.
        let mut aligned = vec![u32::MAX; 1];
        cuteafd_sampler_clear_remainder(&mut aligned, 32);
        assert_eq!(aligned, vec![u32::MAX]);

        // vocab 33: bit 0 of the final word is the first out-of-range bit.
        let mut words = vec![u32::MAX; 2];
        cuteafd_sampler_clear_remainder(&mut words, 33);
        assert_eq!(words, vec![u32::MAX, 1]);

        // vocab 127: 31 real bits in word 3, so only bit 31 is cleared.
        let mut words = vec![u32::MAX; 4];
        cuteafd_sampler_clear_remainder(&mut words, 127);
        assert_eq!(words, vec![u32::MAX, u32::MAX, u32::MAX, 0x7FFF_FFFF]);

        // vocab 129281: 1 real bit in the fifth word.
        let mut words = vec![u32::MAX; 4041];
        cuteafd_sampler_clear_remainder(&mut words, 129_281);
        assert_eq!(words[4040], 1);
        assert!(words[..4040].iter().all(|word| *word == u32::MAX));
    }

    fn v41_params(rows: usize, flags: u32, mask_row: u32) -> Vec<CuteafdV41SamplerRow> {
        (0..rows)
            .map(|row| CuteafdV41SamplerRow {
                temperature: 0.0,
                top_p: 1.0,
                min_p: 0.0,
                top_k: 0,
                mask_row,
                flags,
                output_row: row as u32,
                ..CuteafdV41SamplerRow::default()
            })
            .collect()
    }

    /// Shorthand for the validator under test.
    #[allow(clippy::too_many_arguments)]
    fn validate_v41(
        rows: usize,
        vocab: usize,
        logits_stride: usize,
        params: &[CuteafdV41SamplerRow],
        with_mask: bool,
        mask_words_per_row: usize,
    ) -> Result<()> {
        let words = if with_mask {
            vocab.div_ceil(32)
        } else {
            0
        };
        let row_bytes = rows.max(1) * 4096;
        validate_v41_sampling_buffers(
            "test v4.1 sampler",
            synthetic_device_buffer(0x10_0000, rows.max(1) * logits_stride.max(vocab) * 4),
            rows,
            vocab,
            logits_stride,
            params,
            with_mask.then(|| synthetic_device_buffer(0x20_0000, rows.max(1) * words * 4)),
            mask_words_per_row,
            synthetic_device_buffer(0x30_0000, rows.max(1) * 4),
            synthetic_device_buffer(0x31_0000, rows.max(1) * 4),
            synthetic_device_buffer(0x32_0000, rows.max(1) * 4),
            synthetic_device_buffer(0x33_0000, rows.max(1) * 4),
            Some(synthetic_device_buffer(0x34_0000, rows.max(1) * 4)),
            Some(synthetic_device_buffer(0x35_0000, rows.max(1) * 4)),
            synthetic_device_buffer(0x36_0000, rows.max(1) * 64 + row_bytes * 0),
        )
    }

    #[test]
    fn v41_sampler_validator_accepts_a_well_formed_unconstrained_batch() {
        let params = v41_params(
            3,
            CUTEAFD_V41_SAMPLER_FLAG_GREEDY
                | CUTEAFD_V41_SAMPLER_FLAG_NO_MASK
                | CUTEAFD_V41_SAMPLER_FLAG_STRICT_FINITE,
            CUTEAFD_V41_SAMPLER_NO_MASK_ROW,
        );
        validate_v41(3, 129_280, 129_280, &params, false, 0).expect("valid unconstrained batch");
    }

    #[test]
    fn v41_nucleus_validator_requires_identity_output_row() {
        // K5 consumes K3/K4's `rank_retained_count` and the rank-order arena by
        // BLOCK row while writing `out_*` by `output_row`. A swapped pair (one
        // row truncating under `top_k`) would pair a row with another row's
        // retained count, so the nucleus validator must reject it and the
        // identity mapping must pass.
        let rows = 2usize;
        let vocab = 100usize;
        let capacity = 4usize;
        let make_params = |output_rows: [u32; 2]| -> Vec<CuteafdV41SamplerRow> {
            output_rows
                .iter()
                .map(|output_row| CuteafdV41SamplerRow {
                    temperature: 1.0,
                    top_p: 0.9,
                    min_p: 0.0,
                    top_k: capacity as u32,
                    mask_row: CUTEAFD_V41_SAMPLER_NO_MASK_ROW,
                    flags: CUTEAFD_V41_SAMPLER_FLAG_NO_MASK,
                    output_row: *output_row,
                    ln_min_p: f32::NEG_INFINITY,
                    ..CuteafdV41SamplerRow::default()
                })
                .collect()
        };
        let run_validator = |params: &[CuteafdV41SamplerRow]| {
            validate_v41_nucleus_buffers(
                "test K5",
                synthetic_device_buffer(0x10_0000, rows * vocab * 4),
                rows,
                vocab,
                vocab,
                params,
                None,
                0,
                Some(synthetic_device_buffer(0x20_0000, rows * capacity * 4)),
                capacity,
                synthetic_device_buffer(0x30_0000, rows * 4),
                synthetic_device_buffer(0x40_0000, rows * 4),
                synthetic_device_buffer(0x50_0000, rows * 4),
                None,
                None,
                synthetic_device_buffer(0x60_0000, rows * 64),
            )
        };
        let permuted = make_params([1, 0]);
        let error = run_validator(&permuted).expect_err("a permuted output_row must be rejected");
        assert!(
            error.to_string().contains("output_row == block row"),
            "unexpected error: {error}"
        );
        let identity = make_params([0, 1]);
        run_validator(&identity).expect("the identity output_row mapping validates");
    }

    #[test]
    fn v41_sampler_validator_rejects_malformed_batches() {
        let vocab = 100_usize;
        let words = 4_usize;
        let unconstrained = v41_params(
            2,
            CUTEAFD_V41_SAMPLER_FLAG_NO_MASK,
            CUTEAFD_V41_SAMPLER_NO_MASK_ROW,
        );

        // rows / vocab / stride extents.
        assert!(validate_v41(0, vocab, vocab, &[], false, 0).is_err());
        assert!(validate_v41(2, 0, 0, &unconstrained, false, 0).is_err());
        assert!(validate_v41(2, vocab, vocab - 1, &unconstrained, false, 0).is_err());
        // One parameter block per row.
        assert!(validate_v41(2, vocab, vocab, &unconstrained[..1], false, 0).is_err());
        assert!(validate_v41(1, vocab, vocab, &unconstrained, false, 0).is_err());

        // Mask presence and width.
        assert!(validate_v41(2, vocab, vocab, &unconstrained, false, words).is_err());
        // The exact shape a sampled launch produced when it passed the wave's own
        // (always non-zero) mask width with no staged arena: the shipped
        // vocabulary's 4040 words and no mask buffer. This is the pair the
        // launch must keep at (None, 0) for an all-unconstrained round.
        let shipped_vocab = 129_280_usize;
        let shipped_words = shipped_vocab.div_ceil(32);
        assert_eq!(shipped_words, 4040);
        let shipped_unconstrained =
            v41_params(2, CUTEAFD_V41_SAMPLER_FLAG_NO_MASK, CUTEAFD_V41_SAMPLER_NO_MASK_ROW);
        assert!(
            validate_v41(2, shipped_vocab, shipped_vocab, &shipped_unconstrained, false,
                shipped_words).is_err(),
            "a non-zero mask width with no mask buffer must be rejected"
        );
        // And the consistent pair is accepted.
        assert!(validate_v41(2, shipped_vocab, shipped_vocab, &shipped_unconstrained, false, 0)
            .is_ok());
        let masked = v41_params(2, CUTEAFD_V41_SAMPLER_FLAG_STRICT_FINITE, 0);
        assert!(validate_v41(2, vocab, vocab, &masked, true, words).is_ok());
        assert!(validate_v41(2, vocab, vocab, &masked, true, words - 1).is_err());
        assert!(validate_v41(2, vocab, vocab, &masked, true, words + 1).is_err());
        assert!(validate_v41(2, vocab, vocab, &masked, true, 0).is_err());
        assert!(validate_v41(2, vocab, vocab, &masked, false, 0).is_err());
        // mask_row must index the arena when the row is masked.
        let out_of_arena = v41_params(2, CUTEAFD_V41_SAMPLER_FLAG_STRICT_FINITE, 2);
        assert!(validate_v41(2, vocab, vocab, &out_of_arena, true, words).is_err());
        // A NO_MASK row must not claim a real mask row (a caller that did could
        // believe it is constrained when the device ignores the mask).
        let conflicting = v41_params(
            2,
            CUTEAFD_V41_SAMPLER_FLAG_NO_MASK,
            CUTEAFD_V41_SAMPLER_NO_MASK_ROW,
        );
        let mut conflicting = conflicting;
        conflicting[1].mask_row = 0;
        assert!(validate_v41(2, vocab, vocab, &conflicting, false, 0).is_err());
        // STRICT_FINITE is only meaningful for a greedy or constrained row. A
        // stochastic, unconstrained row must not claim it, or the header, the
        // host, the kernel and this validator would disagree about the mode.
        let stochastic_unconstrained = v41_params(2, 0, 0);
        let mut strict_stochastic = stochastic_unconstrained;
        strict_stochastic[1].flags |= CUTEAFD_V41_SAMPLER_FLAG_STRICT_FINITE;
        strict_stochastic[1].temperature = 0.8;
        strict_stochastic[1].mask_row = CUTEAFD_V41_SAMPLER_NO_MASK_ROW;
        strict_stochastic[1].flags |= CUTEAFD_V41_SAMPLER_FLAG_NO_MASK;
        assert!(validate_v41(2, vocab, vocab, &strict_stochastic, true, words).is_err());
        // The same row is accepted once it is greedy, which is where the host
        // sets the bit.
        let mut greedy_strict = strict_stochastic.clone();
        greedy_strict[1].flags |= CUTEAFD_V41_SAMPLER_FLAG_GREEDY;
        assert!(validate_v41(2, vocab, vocab, &greedy_strict, true, words).is_ok());
        // Or once it is constrained (a real mask row, no NO_MASK).
        let mut masked_strict = strict_stochastic;
        masked_strict[1].flags &= !CUTEAFD_V41_SAMPLER_FLAG_NO_MASK;
        masked_strict[1].mask_row = 1;
        assert!(validate_v41(2, vocab, vocab, &masked_strict, true, words).is_ok());

        // Parameter range checks per row.
        let mut params = unconstrained.clone();
        params[1].temperature = 2.5;
        assert!(validate_v41(2, vocab, vocab, &params, false, 0).is_err());
        let mut params = unconstrained.clone();
        params[1].temperature = f32::NAN;
        assert!(validate_v41(2, vocab, vocab, &params, false, 0).is_err());
        let mut params = unconstrained.clone();
        params[1].top_p = 0.0;
        assert!(validate_v41(2, vocab, vocab, &params, false, 0).is_err());
        let mut params = unconstrained.clone();
        params[1].top_p = 1.5;
        assert!(validate_v41(2, vocab, vocab, &params, false, 0).is_err());
        let mut params = unconstrained.clone();
        params[1].min_p = 1.5;
        assert!(validate_v41(2, vocab, vocab, &params, false, 0).is_err());
        let mut params = unconstrained.clone();
        params[1].min_p = f32::NAN;
        assert!(validate_v41(2, vocab, vocab, &params, false, 0).is_err());

        // ln_min_p is the device's only min_p threshold: it must be the host
        // f32::ln for an enabled min_p and -inf when min_p is disabled.
        let mut params = unconstrained.clone();
        params[0].min_p = 0.05;
        params[0].ln_min_p = f32::NEG_INFINITY;
        assert!(validate_v41(2, vocab, vocab, &params, false, 0).is_err());
        let mut params = unconstrained.clone();
        params[0].min_p = 0.05;
        params[0].ln_min_p = 0.05_f32.ln();
        assert!(validate_v41(2, vocab, vocab, &params, false, 0).is_ok());
        let mut params = unconstrained.clone();
        params[0].min_p = 0.05;
        params[0].ln_min_p = f32::from_bits(0.05_f32.ln().to_bits() + 1);
        assert!(validate_v41(2, vocab, vocab, &params, false, 0).is_err());
        let mut params = unconstrained.clone();
        params[0].min_p = 0.0;
        params[0].ln_min_p = 0.0;
        assert!(validate_v41(2, vocab, vocab, &params, false, 0).is_err());

        // Reserved fields, unknown flags and output_row bounds.
        let mut params = unconstrained.clone();
        params[0].reserved0 = 1;
        assert!(validate_v41(2, vocab, vocab, &params, false, 0).is_err());
        let mut params = unconstrained.clone();
        params[0].reserved2 = 1;
        assert!(validate_v41(2, vocab, vocab, &params, false, 0).is_err());
        let mut params = unconstrained.clone();
        params[0].flags |= 0x8000_0000;
        assert!(validate_v41(2, vocab, vocab, &params, false, 0).is_err());
        let mut params = unconstrained.clone();
        params[1].output_row = 2;
        assert!(validate_v41(2, vocab, vocab, &params, false, 0).is_err());
    }

    #[test]
    fn v41_sampler_validator_rejects_short_buffers() {
        let vocab = 33_usize;
        let words = 2_usize;
        let params = v41_params(
            2,
            CUTEAFD_V41_SAMPLER_FLAG_NO_MASK,
            CUTEAFD_V41_SAMPLER_NO_MASK_ROW,
        );
        let logits = synthetic_device_buffer(0x10_0000, 2 * vocab * 4);
        let mask = synthetic_device_buffer(0x20_0000, 2 * words * 4);
        let out = synthetic_device_buffer(0x30_0000, 2 * 4);
        let scratch = synthetic_device_buffer(0x40_0000, 2 * CUTEAFD_V41_SAMPLER_SCRATCH_BYTES);
        let run = |logits, mask, out, scratch| {
            validate_v41_sampling_buffers(
                "test v4.1 sampler",
                logits,
                2,
                vocab,
                vocab,
                &params,
                Some(mask),
                words,
                out,
                out,
                out,
                out,
                Some(out),
                Some(out),
                scratch,
            )
        };
        run(logits, mask, out, scratch).expect("exact extents are valid");
        assert!(run(synthetic_device_buffer(0x10_0000, 2 * vocab * 4 - 4), mask, out, scratch).is_err());
        assert!(run(logits, synthetic_device_buffer(0x20_0000, 2 * words * 4 - 4), out, scratch).is_err());
        assert!(run(logits, mask, synthetic_device_buffer(0x30_0000, 2 * 4 - 4), out).is_err());
        assert!(
            run(logits, mask, out, synthetic_device_buffer(0x40_0000, 2 * 64 - 4)).is_err()
        );
        // A null scratch pointer is rejected like any other required buffer.
        assert!(run(logits, mask, out, CuteafdDeviceBuffer::default()).is_err());
    }

    /// End-to-end ABI check: build the parameter block in Rust, drive the
    /// shipped device kernel through the FFI wrapper, and require the device id
    /// to equal the production CPU oracle exactly (design §12.2).
    ///
    /// `#[ignore]` convention: this test needs a GPU and a built native library,
    /// so it does not run in the default `cargo test` sweep (the design §12.2
    /// pattern, matching the CUDA-ignored daemon tests). Run it explicitly with
    /// the library path, for example:
    ///
    /// ```text
    /// CUTEAFD_NATIVE_LIB=/path/to/libcuteafd_native.so \
    ///   cargo test -p cuteafd-ffi -- --ignored v41_sampler
    /// ```
    ///
    /// The loader is deliberately loud: an explicit `--ignored` run with a
    /// missing library FAILS (`load_device_test_library` errors); it never skips
    /// silently.
    #[test]
    #[ignore = "requires a GPU and a built libcuteafd_native.so; run with --ignored"]
    fn v41_sampler_device_greedy_matches_cpu_oracle() -> Result<()> {
        let _ledger = crate::memory_ledger::test_guard();
        let library = load_device_test_library()?;
        // Five tiny rows, exercising ties, a mask, and a strict-finites row.
        let vocab = 6_usize;
        let rows = 5_usize;
        let words = vocab.div_ceil(32);
        let logits: Vec<f32> = vec![
            -0.5, 0.1, 0.8, 0.0, 0.8, -0.2, // row 0: tie at 0.8 -> token 2
            -1.0, -0.7, -0.9, -0.8, -0.6, -0.4, // row 1: token 5
            1.25, 1.0, 0.5, 1.25, -2.0, 0.0, // row 2: tie at 1.25 -> token 0
            3.0, 1.0, 2.0, 0.5, 0.25, 0.0, // row 3: masked to tokens 1,3
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, // row 4: all equal -> token 0
        ];
        // Row 3 allows only tokens 1 and 3, so token 1 wins over token 3.
        let mask: Vec<u32> = vec![
            u32::MAX,
            u32::MAX,
            u32::MAX,
            (1 << 1) | (1 << 3),
            u32::MAX,
        ];
        let mut params = v41_params(
            rows,
            CUTEAFD_V41_SAMPLER_FLAG_GREEDY | CUTEAFD_V41_SAMPLER_FLAG_STRICT_FINITE,
            CUTEAFD_V41_SAMPLER_NO_MASK_ROW,
        );
        for (row, params) in params.iter_mut().enumerate() {
            params.mask_row = row as u32;
        }
        params[4].flags |= CUTEAFD_V41_SAMPLER_FLAG_NO_MASK;
        params[4].mask_row = CUTEAFD_V41_SAMPLER_NO_MASK_ROW;

        let logits_buffer = library.alloc_device_buffer(rows * vocab * 4, crate::memory_ledger::TEST)?;
        // K1 dereferences the parameter block on device, so upload it: this is
        // the residency requirement the ABI documents, and the launch below
        // must use this buffer rather than the host slice.
        let params_buffer = library.alloc_device_buffer(rows * CUTEAFD_V41_SAMPLER_PARAM_BYTES, crate::memory_ledger::TEST)?;
        let mask_buffer = library.alloc_device_buffer(rows * words * 4, crate::memory_ledger::TEST)?;
        let ids = library.alloc_device_buffer(rows * 4, crate::memory_ledger::TEST)?;
        let status = library.alloc_device_buffer(rows * 4, crate::memory_ledger::TEST)?;
        let detail = library.alloc_device_buffer(rows * 4, crate::memory_ledger::TEST)?;
        let scores = library.alloc_device_buffer(rows * 4, crate::memory_ledger::TEST)?;
        let scratch = library.alloc_device_buffer(rows * CUTEAFD_V41_SAMPLER_SCRATCH_BYTES, crate::memory_ledger::TEST)?;

        let result = (|| -> Result<Vec<u32>> {
            // A kernel that never ran would leave these sentinels in place, so
            // "the ids match the oracle" cannot be satisfied by stale memory.
            let sentinel: Vec<u8> = (0..rows).flat_map(|_| 0xDEAD_BEEFu32.to_ne_bytes()).collect();
            library.copy_h2d(ids, &sentinel)?;
            library.copy_h2d(status, &sentinel)?;
            let mut logits_bytes = Vec::with_capacity(logits.len() * 4);
            for value in &logits {
                logits_bytes.extend_from_slice(&value.to_ne_bytes());
            }
            library.copy_h2d(logits_buffer, &logits_bytes)?;
            let mut mask_bytes = Vec::with_capacity(mask.len() * 4);
            for value in &mask {
                mask_bytes.extend_from_slice(&value.to_ne_bytes());
            }
            library.copy_h2d(mask_buffer, &mask_bytes)?;
            // `#[repr(C)]` and pinned to 64 bytes, so its raw bytes are the ABI.
            assert_eq!(
                std::mem::size_of::<CuteafdV41SamplerRow>(),
                CUTEAFD_V41_SAMPLER_PARAM_BYTES
            );
            let param_bytes: Vec<u8> = unsafe {
                std::slice::from_raw_parts(
                    params.as_ptr().cast::<u8>(),
                    params.len() * CUTEAFD_V41_SAMPLER_PARAM_BYTES,
                )
                .to_vec()
            };
            library.copy_h2d(params_buffer, &param_bytes)?;
            library.cuda_v41_target_sample(
                logits_buffer,
                rows,
                vocab,
                vocab,
                &params,
                params_buffer,
                Some(mask_buffer),
                words,
                ids,
                status,
                detail,
                scores,
                None,
                None,
                scratch,
            )?;
            let mut status_bytes = vec![0_u8; rows * 4];
            library.copy_d2h_quiescent(&mut status_bytes, status)?;
            for row in 0..rows {
                let status = u32::from_ne_bytes(status_bytes[row * 4..row * 4 + 4].try_into().unwrap());
                assert_eq!(status, CUTEAFD_V41_SAMPLER_STATUS_OK, "row {row} status");
            }
            let mut id_bytes = vec![0_u8; rows * 4];
            library.copy_d2h_quiescent(&mut id_bytes, ids)?;
            Ok((0..rows)
                .map(|row| u32::from_ne_bytes(id_bytes[row * 4..row * 4 + 4].try_into().unwrap()))
                .collect())
        })();

        let mut logits_buffer = logits_buffer;
        let mut params_buffer = params_buffer;
        let mut mask_buffer = mask_buffer;
        let mut ids = ids;
        let mut status = status;
        let mut detail = detail;
        let mut scores = scores;
        let mut scratch = scratch;
        let cleanup = (|| -> Result<()> {
            library.free_device_buffer(&mut logits_buffer)?;
            library.free_device_buffer(&mut params_buffer)?;
            library.free_device_buffer(&mut mask_buffer)?;
            library.free_device_buffer(&mut ids)?;
            library.free_device_buffer(&mut status)?;
            library.free_device_buffer(&mut detail)?;
            library.free_device_buffer(&mut scores)?;
            library.free_device_buffer(&mut scratch)
        })();
        cleanup?;

        // The expected ids come from the production CPU oracle, not from a
        // re-derivation here: `TargetSamplingParams::greedy()` is exact argmax
        // with the lowest id winning a tie, and `select_token_with_uniform`
        // applies the mask first.
        let selected = result?;
        let greedy = cuteafd_core::TargetSamplingParams::greedy();
        let expected: Vec<u32> = (0..rows)
            .map(|row| {
                let row_logits = &logits[row * vocab..(row + 1) * vocab];
                let row_mask = &mask[row * words..(row + 1) * words];
                let mask = if params[row].flags & CUTEAFD_V41_SAMPLER_FLAG_NO_MASK != 0 {
                    None
                } else {
                    Some(row_mask)
                };
                greedy
                    .select_token(row_logits, mask, 0)
                    .expect("oracle selection") as u32
            })
            .collect();
        assert_eq!(selected, expected);
        // Non-vacuity: row 3 is a constrained greedy row whose mask changes the
        // winner (unmasked argmax would be token 0; the grammar allows only
        // tokens 1 and 3), so a kernel that ignored the mask cannot pass this.
        let unmasked_row3 = greedy
            .select_token(&logits[3 * vocab..4 * vocab], None, 0)
            .expect("oracle unmasked selection") as u32;
        assert_eq!(unmasked_row3, 0, "row 3 must differ unmasked");
        assert_eq!(expected[3], 1, "row 3 masked argmax");
        assert_ne!(expected[3], unmasked_row3, "the mask must change row 3's winner");
        // Printed so a captured run is self-evidencing: the ids were produced by
        // the kernel (the sentinels above were overwritten), the parameter block
        // was launched from device memory, and row 3 is a constrained greedy row
        // whose masked winner differs from the unmasked one.
        println!(
            "v4.1 sampler device oracle: rows={rows} vocab={vocab} device_ids={selected:?} \
             cpu_ids={expected:?} masked_row3={} unmasked_row3={unmasked_row3}",
            expected[3]
        );
        Ok(())
    }

    /// Drive one v4.1 sampler batch through the C ABI and return
    /// `(ids, status, total)`. Outputs are pre-filled with a sentinel so a
    /// kernel that never ran cannot satisfy an equality assertion with stale
    /// memory. `total` is the diagnostic `out_total` (so every row here is
    /// launched with `DIAGNOSE`).
    fn run_v41_fast_path_batch(
        library: &NativeLibrary,
        logits: &[f32],
        rows: usize,
        vocab: usize,
        params: &[CuteafdV41SamplerRow],
        mask: Option<&[u32]>,
        mask_words_per_row: usize,
    ) -> Result<(Vec<u32>, Vec<u32>, Vec<f32>)> {
        assert_eq!(params.len(), rows);
        assert_eq!(logits.len(), rows * vocab);
        let words = vocab.div_ceil(32);
        if let Some(mask) = mask {
            assert_eq!(mask.len(), rows * words);
            assert_eq!(mask_words_per_row, words);
        }
        let logits_buffer = library.alloc_device_buffer(rows * vocab * 4, crate::memory_ledger::TEST)?;
        let params_buffer = library.alloc_device_buffer(rows * CUTEAFD_V41_SAMPLER_PARAM_BYTES, crate::memory_ledger::TEST)?;
        let mask_buffer = match mask {
            Some(_) => Some(library.alloc_device_buffer(rows * words * 4, crate::memory_ledger::TEST)?),
            None => None,
        };
        let ids = library.alloc_device_buffer(rows * 4, crate::memory_ledger::TEST)?;
        let status = library.alloc_device_buffer(rows * 4, crate::memory_ledger::TEST)?;
        let detail = library.alloc_device_buffer(rows * 4, crate::memory_ledger::TEST)?;
        let scores = library.alloc_device_buffer(rows * 4, crate::memory_ledger::TEST)?;
        let total = library.alloc_device_buffer(rows * 4, crate::memory_ledger::TEST)?;
        let scratch = library.alloc_device_buffer(rows * CUTEAFD_V41_SAMPLER_SCRATCH_BYTES, crate::memory_ledger::TEST)?;

        let result = (|| -> Result<(Vec<u32>, Vec<u32>, Vec<f32>)> {
            let sentinel: Vec<u8> = (0..rows).flat_map(|_| 0xDEAD_BEEFu32.to_ne_bytes()).collect();
            library.copy_h2d(ids, &sentinel)?;
            library.copy_h2d(status, &sentinel)?;
            let mut logits_bytes = Vec::with_capacity(logits.len() * 4);
            for value in logits {
                logits_bytes.extend_from_slice(&value.to_ne_bytes());
            }
            library.copy_h2d(logits_buffer, &logits_bytes)?;
            if let (Some(mask), Some(mask_buffer)) = (mask, mask_buffer) {
                let mut mask_bytes = Vec::with_capacity(mask.len() * 4);
                for value in mask {
                    mask_bytes.extend_from_slice(&value.to_ne_bytes());
                }
                library.copy_h2d(mask_buffer, &mask_bytes)?;
            }
            let param_bytes: Vec<u8> = unsafe {
                std::slice::from_raw_parts(
                    params.as_ptr().cast::<u8>(),
                    params.len() * CUTEAFD_V41_SAMPLER_PARAM_BYTES,
                )
                .to_vec()
            };
            library.copy_h2d(params_buffer, &param_bytes)?;
            library.cuda_v41_target_sample(
                logits_buffer,
                rows,
                vocab,
                vocab,
                params,
                params_buffer,
                mask_buffer,
                if mask_buffer.is_some() { words } else { 0 },
                ids,
                status,
                detail,
                scores,
                Some(total),
                None,
                scratch,
            )?;
            let read_u32 = |buffer: CuteafdDeviceBuffer| -> Result<Vec<u32>> {
                let mut bytes = vec![0_u8; rows * 4];
                library.copy_d2h_quiescent(&mut bytes, buffer)?;
                Ok((0..rows)
                    .map(|row| {
                        u32::from_ne_bytes(bytes[row * 4..row * 4 + 4].try_into().unwrap())
                    })
                    .collect())
            };
            let read_f32 = |buffer: CuteafdDeviceBuffer| -> Result<Vec<f32>> {
                let mut bytes = vec![0_u8; rows * 4];
                library.copy_d2h_quiescent(&mut bytes, buffer)?;
                Ok((0..rows)
                    .map(|row| {
                        f32::from_ne_bytes(bytes[row * 4..row * 4 + 4].try_into().unwrap())
                    })
                    .collect())
            };
            Ok((read_u32(ids)?, read_u32(status)?, read_f32(total)?))
        })();

        let mut logits_buffer = logits_buffer;
        let mut params_buffer = params_buffer;
        let mut mask_buffer = mask_buffer;
        let mut ids = ids;
        let mut status = status;
        let mut detail = detail;
        let mut scores = scores;
        let mut total = total;
        let mut scratch = scratch;
        let cleanup = (|| -> Result<()> {
            library.free_device_buffer(&mut logits_buffer)?;
            library.free_device_buffer(&mut params_buffer)?;
            if let Some(buffer) = mask_buffer.as_mut() {
                library.free_device_buffer(buffer)?;
            }
            library.free_device_buffer(&mut ids)?;
            library.free_device_buffer(&mut status)?;
            library.free_device_buffer(&mut detail)?;
            library.free_device_buffer(&mut scores)?;
            library.free_device_buffer(&mut total)?;
            library.free_device_buffer(&mut scratch)
        })();
        cleanup?;
        result
    }

    /// Build a fast-path (`top_k` disabled, `top_p = 1.0`) per-row block with the
    /// host-precomputed `ln_min_p` the validator requires.
    fn v41_fast_row(
        output_row: u32,
        temperature: f32,
        min_p: f32,
        seed: u64,
        position: u64,
        mask_row: u32,
        flags: u32,
    ) -> CuteafdV41SamplerRow {
        CuteafdV41SamplerRow {
            seed,
            position,
            temperature,
            top_p: 1.0,
            min_p,
            top_k: 0,
            mask_row,
            flags: flags | CUTEAFD_V41_SAMPLER_FLAG_DIAGNOSE,
            output_row,
            ln_min_p: if min_p > 0.0 { min_p.ln() } else { f32::NEG_INFINITY },
            ..CuteafdV41SamplerRow::default()
        }
    }

    /// Chunk-2 FFI oracle: drive the shipped K2 fast path through the C ABI and
    /// compare against the **production** CPU sampler
    /// (`cuteafd_core::TargetSamplingParams`), not a reimplementation. Small
    /// deterministic rows pin the filter/RNG/mask chain exactly; two realistic
    /// 129,280-wide rows pin the full-vocabulary scan. A near-uniform row is
    /// included to record the documented accumulation residual rather than to
    /// assert zero (§6.3c): the device token must still be a real survivor.
    ///
    /// `#[ignore]` convention: this test needs a GPU and a built native library,
    /// so it does not run in the default `cargo test` sweep (the design §12.2
    /// pattern, matching the CUDA-ignored daemon tests). Run it explicitly with
    /// the library path, for example:
    ///
    /// ```text
    /// CUTEAFD_NATIVE_LIB=/path/to/libcuteafd_native.so \
    ///   cargo test -p cuteafd-ffi -- --ignored v41_sampler
    /// ```
    ///
    /// The loader is deliberately loud: an explicit `--ignored` run with a
    /// missing library FAILS (`load_device_test_library` errors); it never skips
    /// silently.
    #[test]
    #[ignore = "requires a GPU and a built libcuteafd_native.so; run with --ignored"]
    fn v41_sampler_device_fast_path_matches_cpu_oracle() -> Result<()> {
        let _ledger = crate::memory_ledger::test_guard();
        let library = load_device_test_library()?;

        // ---- small deterministic rows, vocab 6 ----
        let vocab = 6_usize;
        let rows = 4_usize;
        let words = vocab.div_ceil(32);
        let logits: Vec<f32> = vec![
            0.5, 1.25, -0.75, 0.25, 2.0, -1.5, // row 0
            -0.5, 0.0, 0.75, -1.25, 1.5, 0.25, // row 1
            1.0, 2.0, 3.0, 0.5, -2.0, 0.0,     // row 2: masked to tokens 0,3,4
            -1.0, -0.5, 0.0, 0.5, 1.0, 1.5,    // row 3
        ];
        // Row 2 allows tokens 0, 3 and 4; unmasked the argmax is token 2 (3.0),
        // so the mask must remove the *winner* to be non-vacuous, leaving token 0
        // (1.0) as the masked winner.
        let mask: Vec<u32> = vec![u32::MAX, u32::MAX, (1 << 0) | (1 << 3) | (1 << 4), u32::MAX];
        let small = vec![
            v41_fast_row(0, 0.7, 0.0, 1, 0, CUTEAFD_V41_SAMPLER_NO_MASK_ROW, CUTEAFD_V41_SAMPLER_FLAG_NO_MASK),
            v41_fast_row(1, 0.7, 0.5, 1, 1, CUTEAFD_V41_SAMPLER_NO_MASK_ROW, CUTEAFD_V41_SAMPLER_FLAG_NO_MASK),
            v41_fast_row(2, 0.2, 0.0, 0xDEAD_BEEF, 2, 2, 0),
            v41_fast_row(3, 2.0, 0.0, 7, 3, CUTEAFD_V41_SAMPLER_NO_MASK_ROW, CUTEAFD_V41_SAMPLER_FLAG_NO_MASK),
        ];
        let (small_ids, small_status, small_total) = run_v41_fast_path_batch(
            &library,
            &logits,
            rows,
            vocab,
            &small,
            Some(&mask),
            words,
        )?;
        for row in 0..rows {
            assert_eq!(
                small_status[row], CUTEAFD_V41_SAMPLER_STATUS_OK,
                "small row {row} status"
            );
            assert_ne!(small_ids[row], 0xDEAD_BEEF, "small row {row} was not written");
            assert!(small_ids[row] < vocab as u32, "small row {row} in-vocab");
            assert!(small_total[row] > 0.0, "small row {row} total");
            let row_mask = &mask[row * words..(row + 1) * words];
            let mask_arg = if small[row].flags & CUTEAFD_V41_SAMPLER_FLAG_NO_MASK != 0 {
                None
            } else {
                Some(row_mask)
            };
            let oracle = cuteafd_core::TargetSamplingParams::new(
                small[row].temperature,
                small[row].top_p,
                None,
                small[row].min_p,
                small[row].seed,
            )
            .expect("oracle params")
            .select_token(&logits[row * vocab..(row + 1) * vocab], mask_arg, small[row].position)
            .expect("oracle selection") as u32;
            assert_eq!(
                small_ids[row], oracle,
                "small row {row} device id must equal the production CPU sampler"
            );
        }
        // Non-vacuity for the mask chain: row 2 allows tokens 0, 3 and 4 (the
        // mask removes the unmasked winner, token 2). If the mask were ignored the
        // ids could still coincide, so pin the masked top set explicitly.
        let masked_oracle = cuteafd_core::TargetSamplingParams::new(0.2, 1.0, None, 0.0, 0xDEAD_BEEF)
            .expect("params")
            .select_token(&logits[2 * vocab..3 * vocab], Some(&mask[2 * words..3 * words]), 2)
            .expect("masked oracle") as u32;
        assert!(
            [0u32, 3, 4].contains(&masked_oracle),
            "masked oracle {masked_oracle} must be one of the allowed tokens"
        );

        // ---- realistic 129,280-wide rows ----
        const WIDE: usize = 129_280;
        // Phase-0 generator, in tree: `-8 + 10*splitmix_unit(i)`, with a +20
        // boost on the first four tokens. Token 0 dominates by many nats at any
        // sampled temperature, so the drawn id is deterministic and exact.
        let splitmix_unit = |index: u64| -> f32 {
            let mut hash = index.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            hash = (hash ^ (hash >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            hash = (hash ^ (hash >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            hash ^= hash >> 31;
            (hash >> 40) as f32 / 16_777_216.0
        };
        let mut peaked = Vec::with_capacity(4 * WIDE);
        let mut moderate = Vec::with_capacity(4 * WIDE);
        let mut near_uniform = Vec::with_capacity(4 * WIDE);
        for _ in 0..4 {
            for token in 0..WIDE {
                let mut value = -8.0 + 10.0 * splitmix_unit(token as u64);
                if token < 4 {
                    value += 20.0 - token as f32 * 2.0;
                }
                peaked.push(value);
                moderate.push(if token < 64 { -0.25 * token as f32 } else { -30.0 });
                near_uniform.push((splitmix_unit(token as u64) - 0.5) * 1.0e-3);
            }
        }
        let wide_rows = 4_usize;
        let wide_seeds = [1_u64, 20_260_922, 0xDEAD_BEEF, 987_654_321];
        let wide = vec![
            v41_fast_row(0, 0.7, 0.0, wide_seeds[0], 0, CUTEAFD_V41_SAMPLER_NO_MASK_ROW, CUTEAFD_V41_SAMPLER_FLAG_NO_MASK),
            v41_fast_row(1, 0.7, 0.05, wide_seeds[1], 1, CUTEAFD_V41_SAMPLER_NO_MASK_ROW, CUTEAFD_V41_SAMPLER_FLAG_NO_MASK),
            v41_fast_row(2, 1.0, 0.0, wide_seeds[2], 2, CUTEAFD_V41_SAMPLER_NO_MASK_ROW, CUTEAFD_V41_SAMPLER_FLAG_NO_MASK),
            v41_fast_row(3, 0.7, 0.0, wide_seeds[3], 5, CUTEAFD_V41_SAMPLER_NO_MASK_ROW, CUTEAFD_V41_SAMPLER_FLAG_NO_MASK),
        ];

        let (peaked_ids, peaked_status, peaked_total) =
            run_v41_fast_path_batch(&library, &peaked, wide_rows, WIDE, &wide, None, 0)?;
        for row in 0..wide_rows {
            assert_eq!(peaked_status[row], CUTEAFD_V41_SAMPLER_STATUS_OK);
            assert!(
                (peaked_ids[row] as usize) < 4,
                "peaked row {row}: the first four tokens carry the +20 boost, device id {}",
                peaked_ids[row]
            );
            assert!(peaked_total[row].is_finite() && peaked_total[row] > 0.0);
            let oracle = cuteafd_core::TargetSamplingParams::new(
                wide[row].temperature,
                wide[row].top_p,
                None,
                wide[row].min_p,
                wide[row].seed,
            )
            .expect("params")
            .select_token(&peaked[row * WIDE..(row + 1) * WIDE], None, wide[row].position)
            .expect("oracle selection") as u32;
            assert_eq!(
                peaked_ids[row], oracle,
                "peaked row {row} device id must equal the production CPU sampler"
            );
        }

        let moderate_rows = 2_usize;
        let moderate_params = vec![
            v41_fast_row(0, 0.7, 0.05, wide_seeds[0], 0, CUTEAFD_V41_SAMPLER_NO_MASK_ROW, CUTEAFD_V41_SAMPLER_FLAG_NO_MASK),
            v41_fast_row(1, 0.7, 0.05, wide_seeds[1], 1, CUTEAFD_V41_SAMPLER_NO_MASK_ROW, CUTEAFD_V41_SAMPLER_FLAG_NO_MASK),
        ];
        let moderate_prefix = &moderate[..moderate_rows * WIDE];
        let (moderate_ids, moderate_status, _) = run_v41_fast_path_batch(
            &library,
            moderate_prefix,
            moderate_rows,
            WIDE,
            &moderate_params,
            None,
            0,
        )?;
        for row in 0..moderate_rows {
            assert_eq!(moderate_status[row], CUTEAFD_V41_SAMPLER_STATUS_OK);
            let oracle = cuteafd_core::TargetSamplingParams::new(
                moderate_params[row].temperature,
                moderate_params[row].top_p,
                None,
                moderate_params[row].min_p,
                moderate_params[row].seed,
            )
            .expect("params")
            .select_token(
                &moderate[row * WIDE..(row + 1) * WIDE],
                None,
                moderate_params[row].position,
            )
            .expect("oracle selection") as u32;
            assert_eq!(
                moderate_ids[row], oracle,
                "moderate row {row}: device id must equal the production CPU sampler"
            );
        }

        // Near-uniform is the pathological wide-support row: the accumulation
        // residual can move the crossing by a token, so this records the
        // divergence (§6.3c) and only requires a valid survivor.
        let near_rows = 2_usize;
        let near_params = vec![
            v41_fast_row(0, 0.7, 0.0, wide_seeds[0], 5, CUTEAFD_V41_SAMPLER_NO_MASK_ROW, CUTEAFD_V41_SAMPLER_FLAG_NO_MASK),
            v41_fast_row(1, 0.7, 0.0, wide_seeds[1], 6, CUTEAFD_V41_SAMPLER_NO_MASK_ROW, CUTEAFD_V41_SAMPLER_FLAG_NO_MASK),
        ];
        let near_prefix = &near_uniform[..near_rows * WIDE];
        let (near_ids, near_status, _) = run_v41_fast_path_batch(
            &library,
            near_prefix,
            near_rows,
            WIDE,
            &near_params,
            None,
            0,
        )?;
        let mut near_differing = 0_usize;
        for row in 0..near_rows {
            assert_eq!(near_status[row], CUTEAFD_V41_SAMPLER_STATUS_OK);
            assert!((near_ids[row] as usize) < WIDE);
            let oracle = cuteafd_core::TargetSamplingParams::new(
                near_params[row].temperature,
                near_params[row].top_p,
                None,
                near_params[row].min_p,
                near_params[row].seed,
            )
            .expect("params")
            .select_token(
                &near_uniform[row * WIDE..(row + 1) * WIDE],
                None,
                near_params[row].position,
            )
            .expect("oracle selection") as u32;
            if near_ids[row] != oracle {
                near_differing += 1;
            }
        }
        println!(
            "v4.1 sampler fast-path FFI oracle: small_rows={rows} vocab={vocab} \
             peaked_rows={wide_rows} moderate_rows={moderate_rows} near_uniform_rows={near_rows} \
             near_uniform_diverged={near_differing}/{near_rows}"
        );
        Ok(())
    }

    /// One chunk-3a K3/K4 per-row parameter block (`top_p = 1.0`, so the row is
    /// the ordered profile).
    fn v41_topk_row(
        output_row: u32,
        temperature: f32,
        top_k: u32,
        min_p: f32,
        mask_row: u32,
        flags: u32,
    ) -> CuteafdV41SamplerRow {
        CuteafdV41SamplerRow {
            seed: 0x7f4a_7c15_9e37_79b9,
            position: output_row as u64,
            temperature,
            top_p: 1.0,
            min_p,
            top_k,
            mask_row,
            flags,
            output_row,
            ln_min_p: if min_p > 0.0 { min_p.ln() } else { f32::NEG_INFINITY },
            ..CuteafdV41SamplerRow::default()
        }
    }

    /// Host port of the shipped `cuteafd_order_key` (design §4.3).
    fn v41_order_key(scaled: f32) -> u32 {
        let value = if scaled == 0.0 { 0.0 } else { scaled };
        let bits = value.to_bits();
        if bits & 0x8000_0000 != 0 {
            !bits
        } else {
            bits ^ 0x8000_0000
        }
    }

    /// The CPU's ordered top-k branch (`target_sampling.rs:477-497`) as a host
    /// oracle: survivors under `min_p` and the optional mask, sorted by the
    /// served comparator (scaled descending, ascending id), truncated to
    /// `top_k`. Returns the exact `ranked[..k]` and `above_count = C_gt(kth)`.
    fn v41_expected_topk(
        logits: &[f32],
        temperature: f32,
        top_k: usize,
        min_p: f32,
        mask: Option<&[u32]>,
    ) -> (Vec<u32>, u32) {
        let inv = 1.0f32 / temperature;
        let mut max_scaled = f32::NEG_INFINITY;
        for (token, &value) in logits.iter().enumerate() {
            if mask.is_none_or(|words| words[token / 32] & (1 << (token % 32)) != 0) {
                max_scaled = max_scaled.max(value * inv);
            }
        }
        let min_scaled = if min_p > 0.0 {
            max_scaled + min_p.ln()
        } else {
            f32::NEG_INFINITY
        };
        let mut ranked: Vec<(f32, u32)> = logits
            .iter()
            .enumerate()
            .filter(|(token, &value)| {
                mask.is_none_or(|words| words[token / 32] & (1 << (token % 32)) != 0)
                    && value * inv >= min_scaled
            })
            .map(|(token, &value)| (value * inv, token as u32))
            .collect();
        ranked.sort_unstable_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1.cmp(&b.1))
        });
        let kth_key = v41_order_key(ranked[top_k - 1].0);
        let above = ranked
            .iter()
            .filter(|(scaled, _)| v41_order_key(*scaled) > kth_key)
            .count() as u32;
        (
            ranked.into_iter().take(top_k).map(|(_, id)| id).collect(),
            above,
        )
    }

    /// Outputs of one K1 + K3/K4 batch. `ranked` is `rows * capacity` (empty for
    /// a selection-only call); the scratch fields are parsed at the header's
    /// offsets (`kth_value_bits` +16, `above_count` +20).
    struct TopkRun {
        ranked: Vec<u32>,
        retained: Vec<u32>,
        passes: Vec<u32>,
        above: Vec<u32>,
        kth_bits: Vec<u32>,
    }

    /// Drive K1 then the chunk-3a K3/K4 stages through the FFI. Every output is
    /// pre-filled with `0xDEADBEEF`, so a kernel that never ran cannot satisfy an
    /// equality assertion with stale memory.
    fn run_v41_topk_batch(
        library: &NativeLibrary,
        logits: &[f32],
        rows: usize,
        vocab: usize,
        params: &[CuteafdV41SamplerRow],
        mask: Option<&[u32]>,
        capacity: usize,
    ) -> Result<TopkRun> {
        assert_eq!(params.len(), rows);
        assert_eq!(logits.len(), rows * vocab);
        let words = vocab.div_ceil(32);
        if let Some(mask) = mask {
            assert_eq!(mask.len(), rows * words);
        }
        let logits_buffer = library.alloc_device_buffer(rows * vocab * 4, crate::memory_ledger::TEST)?;
        let params_buffer = library.alloc_device_buffer(rows * CUTEAFD_V41_SAMPLER_PARAM_BYTES, crate::memory_ledger::TEST)?;
        let mask_buffer = match mask {
            Some(_) => Some(library.alloc_device_buffer(rows * words * 4, crate::memory_ledger::TEST)?),
            None => None,
        };
        let ids = library.alloc_device_buffer(rows * 4, crate::memory_ledger::TEST)?;
        let status = library.alloc_device_buffer(rows * 4, crate::memory_ledger::TEST)?;
        let detail = library.alloc_device_buffer(rows * 4, crate::memory_ledger::TEST)?;
        let scores = library.alloc_device_buffer(rows * 4, crate::memory_ledger::TEST)?;
        let scratch = library.alloc_device_buffer(rows * CUTEAFD_V41_SAMPLER_SCRATCH_BYTES, crate::memory_ledger::TEST)?;
        let retained = library.alloc_device_buffer(rows * 4, crate::memory_ledger::TEST)?;
        let passes = library.alloc_device_buffer(rows * 4, crate::memory_ledger::TEST)?;
        let rank_ids = match capacity {
            0 => None,
            _ => Some(library.alloc_device_buffer(rows * capacity * 4, crate::memory_ledger::TEST)?),
        };
        let rank_scratch = match capacity {
            0 => None,
            _ => Some(library.alloc_device_buffer(rows * capacity * 8, crate::memory_ledger::TEST)?),
        };

        let result = (|| -> Result<TopkRun> {
            let sentinel: Vec<u8> = (0..rows).flat_map(|_| 0xDEAD_BEEFu32.to_ne_bytes()).collect();
            library.copy_h2d(retained, &sentinel)?;
            library.copy_h2d(passes, &sentinel)?;
            if let Some(rank_ids) = rank_ids {
                let arena: Vec<u8> =
                    (0..rows * capacity).flat_map(|_| 0xDEAD_BEEFu32.to_ne_bytes()).collect();
                library.copy_h2d(rank_ids, &arena)?;
            }
            let mut logits_bytes = Vec::with_capacity(logits.len() * 4);
            for value in logits {
                logits_bytes.extend_from_slice(&value.to_ne_bytes());
            }
            library.copy_h2d(logits_buffer, &logits_bytes)?;
            if let (Some(mask), Some(mask_buffer)) = (mask, mask_buffer) {
                let mut mask_bytes = Vec::with_capacity(mask.len() * 4);
                for value in mask {
                    mask_bytes.extend_from_slice(&value.to_ne_bytes());
                }
                library.copy_h2d(mask_buffer, &mask_bytes)?;
            }
            let param_bytes: Vec<u8> = unsafe {
                std::slice::from_raw_parts(
                    params.as_ptr().cast::<u8>(),
                    params.len() * CUTEAFD_V41_SAMPLER_PARAM_BYTES,
                )
                .to_vec()
            };
            library.copy_h2d(params_buffer, &param_bytes)?;
            library.cuda_v41_target_sample(
                logits_buffer,
                rows,
                vocab,
                vocab,
                params,
                params_buffer,
                mask_buffer,
                if mask_buffer.is_some() { words } else { 0 },
                ids,
                status,
                detail,
                scores,
                None,
                None,
                scratch,
            )?;
            library.cuda_v41_topk_select(
                logits_buffer,
                rows,
                vocab,
                vocab,
                params,
                params_buffer,
                mask_buffer,
                if mask_buffer.is_some() { words } else { 0 },
                rank_ids,
                rank_scratch,
                capacity,
                retained,
                passes,
                scratch,
            )?;
            let read_u32 = |buffer: CuteafdDeviceBuffer, count: usize| -> Result<Vec<u32>> {
                let mut bytes = vec![0_u8; count * 4];
                library.copy_d2h_quiescent(&mut bytes, buffer)?;
                Ok((0..count)
                    .map(|index| {
                        u32::from_ne_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap())
                    })
                    .collect())
            };
            let mut scratch_bytes = vec![0_u8; rows * CUTEAFD_V41_SAMPLER_SCRATCH_BYTES];
            library.copy_d2h_quiescent(&mut scratch_bytes, scratch)?;
            let field = |row: usize, offset: usize| -> u32 {
                u32::from_ne_bytes(
                    scratch_bytes[row * CUTEAFD_V41_SAMPLER_SCRATCH_BYTES + offset
                        ..row * CUTEAFD_V41_SAMPLER_SCRATCH_BYTES + offset + 4]
                        .try_into()
                        .unwrap(),
                )
            };
            Ok(TopkRun {
                ranked: match rank_ids {
                    Some(rank_ids) => read_u32(rank_ids, rows * capacity)?,
                    None => Vec::new(),
                },
                retained: read_u32(retained, rows)?,
                passes: read_u32(passes, rows)?,
                above: (0..rows).map(|row| field(row, 20)).collect(),
                kth_bits: (0..rows).map(|row| field(row, 16)).collect(),
            })
        })();

        let mut logits_buffer = logits_buffer;
        let mut params_buffer = params_buffer;
        let mut mask_buffer = mask_buffer;
        let mut ids = ids;
        let mut status = status;
        let mut detail = detail;
        let mut scores = scores;
        let mut scratch = scratch;
        let mut retained = retained;
        let mut passes = passes;
        let mut rank_ids = rank_ids;
        let mut rank_scratch = rank_scratch;
        let cleanup = (|| -> Result<()> {
            library.free_device_buffer(&mut logits_buffer)?;
            library.free_device_buffer(&mut params_buffer)?;
            if let Some(buffer) = mask_buffer.as_mut() {
                library.free_device_buffer(buffer)?;
            }
            library.free_device_buffer(&mut ids)?;
            library.free_device_buffer(&mut status)?;
            library.free_device_buffer(&mut detail)?;
            library.free_device_buffer(&mut scores)?;
            library.free_device_buffer(&mut scratch)?;
            library.free_device_buffer(&mut retained)?;
            library.free_device_buffer(&mut passes)?;
            if let Some(buffer) = rank_ids.as_mut() {
                library.free_device_buffer(buffer)?;
            }
            if let Some(buffer) = rank_scratch.as_mut() {
                library.free_device_buffer(buffer)?;
            }
            Ok(())
        })();
        cleanup?;
        result
    }

    /// Chunk-3a FFI oracle: drive the shipped K3/K4 stages through the C ABI and
    /// require the **exact retained id set and rank order** of a faithful host
    /// port of the CPU comparator (`v41_expected_topk`) on deterministic in-tree
    /// rows, including no-op, greedy, tie-heavy, all-tied, masked and wide
    /// (129,280) rows. A token-level end-to-end comparison against
    /// `cuteafd_core::TargetSamplingParams` belongs to chunk 3b, which adds K5's
    /// nucleus and draw; K3/K4's contract is the ranked set itself.
    ///
    /// `#[ignore]` convention: this test needs a GPU and a built native library,
    /// so it does not run in the default `cargo test` sweep (the design §12.2
    /// pattern). Run it explicitly with the library path, for example:
    ///
    /// ```text
    /// CUTEAFD_NATIVE_LIB=/path/to/libcuteafd_native.so \
    ///   cargo test -p cuteafd-ffi -- --ignored v41_sampler
    /// ```
    ///
    /// The loader is deliberately loud: an explicit `--ignored` run with a
    /// missing library FAILS (`load_device_test_library` errors); it never skips
    /// silently.
    #[test]
    #[ignore = "requires a GPU and a built libcuteafd_native.so; run with --ignored"]
    fn v41_sampler_device_topk_set_and_order_matches_cpu_oracle() -> Result<()> {
        let _ledger = crate::memory_ledger::test_guard();
        let library = load_device_test_library()?;

        // ---- small deterministic rows, vocab 8 ----
        let vocab = 8_usize;
        let rows = 7_usize;
        let words = vocab.div_ceil(32);
        let logits: Vec<f32> = vec![
            0.5, 1.25, -0.75, 0.25, 2.0, 2.0, -1.5, 0.0, // row 0: tie at 2.0 -> k=3
            0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5,      // row 1: all tied, k=5
            1.0, 2.0, 3.0, 0.5, -2.0, 0.0, 0.25, -0.5,   // row 2: k=0 disabled
            0.5, 1.25, -0.75, 0.25, 2.0, 2.0, -1.5, 0.0, // row 3: k=1 greedy
            -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5,    // row 4: k=V no-op
            2.5, 2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0,    // row 5: k>V no-op
            0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0,      // row 6: masked, k=2
        ];
        let mask: Vec<u32> = vec![
            u32::MAX,
            u32::MAX,
            u32::MAX,
            u32::MAX,
            u32::MAX,
            u32::MAX,
            (1 << 1) | (1 << 4) | (1 << 7),
        ];
        let params = vec![
            v41_topk_row(0, 0.7, 3, 0.0, CUTEAFD_V41_SAMPLER_NO_MASK_ROW, CUTEAFD_V41_SAMPLER_FLAG_NO_MASK),
            v41_topk_row(1, 0.7, 5, 0.0, CUTEAFD_V41_SAMPLER_NO_MASK_ROW, CUTEAFD_V41_SAMPLER_FLAG_NO_MASK),
            v41_topk_row(2, 0.7, 0, 0.0, CUTEAFD_V41_SAMPLER_NO_MASK_ROW, CUTEAFD_V41_SAMPLER_FLAG_NO_MASK),
            v41_topk_row(3, 0.7, 1, 0.0, CUTEAFD_V41_SAMPLER_NO_MASK_ROW, CUTEAFD_V41_SAMPLER_FLAG_NO_MASK),
            v41_topk_row(4, 0.7, 8, 0.0, CUTEAFD_V41_SAMPLER_NO_MASK_ROW, CUTEAFD_V41_SAMPLER_FLAG_NO_MASK),
            v41_topk_row(5, 0.7, 9, 0.0, CUTEAFD_V41_SAMPLER_NO_MASK_ROW, CUTEAFD_V41_SAMPLER_FLAG_NO_MASK),
            v41_topk_row(6, 0.7, 2, 0.0, 6, 0),
        ];
        let capacity = 9_usize;
        let run = run_v41_topk_batch(&library, &logits, rows, vocab, &params, Some(&mask), capacity)?;
        for row in 0..rows {
            let row_logits = &logits[row * vocab..(row + 1) * vocab];
            let top_k = params[row].top_k as usize;
            let runs = top_k > 1 && top_k < vocab && params[row].temperature >= 1e-5;
            if !runs {
                assert_eq!(run.retained[row], 0, "row {row} is a no-op");
                assert_eq!(run.passes[row], 0, "row {row} is a no-op");
                for rank in 0..capacity {
                    assert_eq!(
                        run.ranked[row * capacity + rank],
                        0xDEAD_BEEF,
                        "row {row} must leave the rank-order arena untouched"
                    );
                }
                continue;
            }
            let (expected, above) = {
                let row_mask = if params[row].flags & CUTEAFD_V41_SAMPLER_FLAG_NO_MASK != 0 {
                    None
                } else {
                    Some(&mask[row * words..(row + 1) * words])
                };
                v41_expected_topk(row_logits, params[row].temperature, top_k, 0.0, row_mask)
            };
            let got = &run.ranked[row * capacity..row * capacity + top_k];
            assert_eq!(
                got, expected.as_slice(),
                "row {row} k={top_k} exact CPU rank order"
            );
            let mut got_sorted = got.to_vec();
            let mut want_sorted = expected.clone();
            got_sorted.sort_unstable();
            want_sorted.sort_unstable();
            assert_eq!(got_sorted, want_sorted, "row {row} exact retained id multiset");
            assert_eq!(run.retained[row] as usize, top_k, "row {row} retained count");
            assert!(run.passes[row] >= 1 && run.passes[row] <= 32, "row {row} passes");
            assert_eq!(run.above[row], above, "row {row} above_count");
            let kth_scaled = row_logits[*expected.last().unwrap() as usize]
                * (1.0f32 / params[row].temperature);
            // `order_key` canonicalizes -0.0 to +0.0 (the CPU's
            // `descending_radix_key` does the same), so the device publishes +0.0.
            let kth_scaled = if kth_scaled == 0.0 { 0.0 } else { kth_scaled };
            assert_eq!(
                run.kth_bits[row],
                kth_scaled.to_bits(),
                "row {row} kth_value_bits equals the oracle's k-th value"
            );
        }

        // ---- tie-heavy: 2048 survivors in one flat group, k=1500 ----
        let tie_vocab = 2048_usize;
        let mut tie_logits = vec![0.0f32; tie_vocab];
        tie_logits[0] = 5.0;
        tie_logits[1] = 4.0;
        let tie_params = vec![v41_topk_row(
            0,
            1.0,
            1500,
            0.0,
            CUTEAFD_V41_SAMPLER_NO_MASK_ROW,
            CUTEAFD_V41_SAMPLER_FLAG_NO_MASK,
        )];
        let tie_run = run_v41_topk_batch(&library, &tie_logits, 1, tie_vocab, &tie_params, None, 1500)?;
        let (tie_expected, tie_above) = v41_expected_topk(&tie_logits, 1.0, 1500, 0.0, None);
        assert_eq!(tie_run.above[0], tie_above, "tie-heavy above_count");
        assert_eq!(tie_above, 2, "exactly two leaders above the flat group");
        assert_eq!(
            &tie_run.ranked[..1500],
            tie_expected.as_slice(),
            "tie-heavy exact rank order"
        );
        assert_eq!(tie_run.retained[0], 1500);

        // ---- all-tied: ids 0..k-1 ----
        let flat_vocab = 512_usize;
        let flat_logits = vec![0.25f32; flat_vocab];
        let flat_k = 40_usize;
        let flat_params = vec![v41_topk_row(
            0,
            1.0,
            flat_k as u32,
            0.0,
            CUTEAFD_V41_SAMPLER_NO_MASK_ROW,
            CUTEAFD_V41_SAMPLER_FLAG_NO_MASK,
        )];
        let flat_run = run_v41_topk_batch(&library, &flat_logits, 1, flat_vocab, &flat_params, None, flat_k)?;
        let expected_flat: Vec<u32> = (0..flat_k as u32).collect();
        assert_eq!(&flat_run.ranked[..flat_k], expected_flat.as_slice(), "all-tied ids 0..k-1");
        assert_eq!(flat_run.above[0], 0, "all-tied above_count is zero");

        // ---- wide 129,280 in-tree rows (the phase-0 generator) ----
        const WIDE: usize = 129_280;
        let splitmix_unit = |index: u64| -> f32 {
            let mut hash = index.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            hash = (hash ^ (hash >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            hash = (hash ^ (hash >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            hash ^= hash >> 31;
            (hash >> 40) as f32 / 16_777_216.0
        };
        let wide_logits: Vec<f32> =
            (0..WIDE).map(|token| -8.0 + 10.0 * splitmix_unit(token as u64)).collect();
        for &k in &[40_u32, 1000_u32] {
            let wide_params = vec![v41_topk_row(
                0,
                0.7,
                k,
                0.0,
                CUTEAFD_V41_SAMPLER_NO_MASK_ROW,
                CUTEAFD_V41_SAMPLER_FLAG_NO_MASK,
            )];
            let wide_run = run_v41_topk_batch(
                &library,
                &wide_logits,
                1,
                WIDE,
                &wide_params,
                None,
                k as usize,
            )?;
            let (wide_expected, wide_above) = v41_expected_topk(&wide_logits, 0.7, k as usize, 0.0, None);
            assert_eq!(wide_run.retained[0], k, "wide k={k} retained count");
            assert_eq!(wide_run.above[0], wide_above, "wide k={k} above_count");
            assert_eq!(
                &wide_run.ranked[..k as usize],
                wide_expected.as_slice(),
                "wide k={k} exact rank order"
            );
        }

        // ---- wide selection-only: survivor_count - 1 (materialization is O(k^2)) ----
        let big_k = (WIDE - 1) as u32;
        let big_params = vec![v41_topk_row(
            0,
            0.7,
            big_k,
            0.0,
            CUTEAFD_V41_SAMPLER_NO_MASK_ROW,
            CUTEAFD_V41_SAMPLER_FLAG_NO_MASK,
        )];
        let big_run =
            run_v41_topk_batch(&library, &wide_logits, 1, WIDE, &big_params, None, 0)?;
        assert_eq!(big_run.retained[0], big_k, "selection-only retained count");
        assert!(big_run.ranked.is_empty(), "selection-only writes no arena");
        let (big_expected, big_above) = v41_expected_topk(&wide_logits, 0.7, WIDE - 1, 0.0, None);
        assert_eq!(big_run.above[0], big_above, "selection-only above_count");
        assert_eq!(big_expected.len(), WIDE - 1);

        println!(
            "v4.1 sampler top-k FFI oracle: small_rows={rows} vocab={vocab} \
             tie_rows=1 vocab={tie_vocab} all_tied_k={flat_k} wide_k=[40,1000] wide_selection_k={big_k}"
        );
        Ok(())
    }


    fn protocol_v2_frame(kind: u16, payload_bytes: usize) -> Vec<u8> {
        const HEADER_BYTES: usize = 96;
        let mut frame = vec![0_u8; HEADER_BYTES + payload_bytes];
        frame[..8].copy_from_slice(b"CUTEAFD3");
        frame[8..10].copy_from_slice(&3_u16.to_le_bytes());
        frame[10..12].copy_from_slice(&kind.to_le_bytes());
        frame[12..16].copy_from_slice(&(HEADER_BYTES as u32).to_le_bytes());
        let frame_len = frame.len() as u64;
        let wire_bytes_offset = if kind == 1 { 76 } else { 60 };
        frame[wire_bytes_offset..wire_bytes_offset + 8].copy_from_slice(&frame_len.to_le_bytes());
        for (idx, byte) in frame[HEADER_BYTES..].iter_mut().enumerate() {
            *byte = ((idx * 17 + kind as usize) & 0xff) as u8;
        }
        frame
    }












































    #[test]
    fn native_version_call() -> Result<()> {
        let Some(library) = load_test_library()? else {
            return Ok(());
        };
        let version = library.version()?;
        assert!(version.contains("cuteafd_native"));
        Ok(())
    }


    #[test]
    fn allocate_copy_free_roundtrip() -> Result<()> {
        let _ledger = crate::memory_ledger::test_guard();
        let Some(library) = load_test_library()? else {
            return Ok(());
        };
        let input = b"cuteafd native ffi roundtrip".to_vec();
        let mut output = vec![0_u8; input.len()];
        let mut buffer = library.alloc_device_buffer(input.len(), crate::memory_ledger::TEST)?;

        library.copy_h2d(buffer, &input)?;
        library.copy_d2h_quiescent(&mut output, buffer)?;
        assert_eq!(output, input);

        library.free_device_buffer(&mut buffer)?;
        assert!(buffer.ptr.is_null());
        assert_eq!(buffer.bytes, 0);
        Ok(())
    }

    #[test]
    fn managed_device_buffer_copy_free_roundtrip() -> Result<()> {
        let _ledger = crate::memory_ledger::test_guard();
        let Some(library) = load_test_library()? else {
            return Ok(());
        };
        let input = b"cuteafd managed native ffi roundtrip".to_vec();
        let mut output = vec![0_u8; input.len()];
        let mut buffer = library.alloc_managed_device_buffer(input.len(), crate::memory_ledger::TEST)?;

        assert!(!buffer.ptr.is_null());
        assert!(buffer.bytes >= input.len());
        assert_ne!(buffer.flags & CUTEAFD_DEVICE_BUFFER_FLAG_MANAGED, 0);
        library.copy_h2d(buffer, &input)?;
        library.copy_d2h_quiescent(&mut output, buffer)?;
        assert_eq!(output, input);

        library.free_device_buffer(&mut buffer)?;
        assert!(buffer.ptr.is_null());
        assert_eq!(buffer.bytes, 0);
        Ok(())
    }

    #[test]
    fn copy_h2d_reuses_synchronous_pinned_staging() -> Result<()> {
        let _ledger = crate::memory_ledger::test_guard();
        let Some(library) = load_test_library()? else {
            return Ok(());
        };
        let first = b"cuteafd native ffi reusable sync h2d staging".to_vec();
        let second = b"shorter sync h2d payload".to_vec();
        let mut output = vec![0_u8; first.len()];
        let mut buffer = library.alloc_device_buffer(first.len(), crate::memory_ledger::TEST)?;

        library.copy_h2d(buffer, &first)?;
        let first_staging = library
            .sync_h2d_staging_snapshot()
            .expect("copy_h2d allocates reusable staging");
        library.copy_d2h_quiescent(&mut output, buffer)?;
        assert_eq!(output, first);

        library.copy_h2d(buffer, &second)?;
        let second_staging = library
            .sync_h2d_staging_snapshot()
            .expect("copy_h2d keeps reusable staging");
        output[..second.len()].fill(0);
        library.copy_d2h_quiescent(&mut output[..second.len()], buffer)?;
        assert_eq!(&output[..second.len()], second.as_slice());
        assert_eq!(second_staging.0, first_staging.0);
        assert_eq!(second_staging.1, first_staging.1);
        assert!(second_staging.1 >= first.len());

        library.free_device_buffer(&mut buffer)?;
        Ok(())
    }

    #[test]
    fn device_to_device_copy_roundtrip() -> Result<()> {
        let _ledger = crate::memory_ledger::test_guard();
        let Some(library) = load_test_library()? else {
            return Ok(());
        };
        let input = b"cuteafd native ffi d2d roundtrip".to_vec();
        let mut output = vec![0_u8; input.len()];
        let mut src = library.alloc_device_buffer(input.len(), crate::memory_ledger::TEST)?;
        let mut dst = library.alloc_device_buffer(input.len(), crate::memory_ledger::TEST)?;

        library.copy_h2d(src, &input)?;
        library.copy_d2d(dst, src, input.len())?;
        library.copy_d2h_quiescent(&mut output, dst)?;
        assert_eq!(output, input);

        library.free_device_buffer(&mut src)?;
        library.free_device_buffer(&mut dst)?;
        Ok(())
    }

    #[test]
    fn pinned_host_buffer_copy_roundtrip() -> Result<()> {
        let _ledger = crate::memory_ledger::test_guard();
        let Some(library) = load_test_library()? else {
            return Ok(());
        };
        let input = b"cuteafd pinned staging ffi roundtrip".to_vec();
        let mut output = vec![0_u8; input.len()];
        let mut host = library.alloc_host_buffer(input.len(), crate::memory_ledger::TEST)?;
        assert!(!host.ptr.is_null());
        assert_eq!(host.bytes, input.len());
        assert_ne!(host.flags, CUTEAFD_HOST_BUFFER_FLAG_NONE);
        assert_ne!(host.flags & CUTEAFD_HOST_BUFFER_FLAG_PINNED, 0);
        assert_ne!(host.flags & CUTEAFD_HOST_BUFFER_FLAG_MAPPED, 0);
        unsafe {
            std::ptr::copy_nonoverlapping(input.as_ptr(), host.ptr.cast::<u8>(), input.len());
        }

        let mut device = library.alloc_device_buffer(input.len(), crate::memory_ledger::TEST)?;
        library.copy_host_buffer_h2d(device, host, input.len())?;
        library.copy_d2h_quiescent(&mut output, device)?;
        assert_eq!(output, input);

        let alias = library.cuda_host_buffer_device_alias(host)?;
        assert_eq!(alias.bytes, host.bytes);
        assert_ne!(alias.flags & CUTEAFD_DEVICE_BUFFER_FLAG_MAPPED_HOST, 0);
        unsafe {
            library.cuda_zero_bytes_async(alias, input.len(), std::ptr::null_mut())?;
            library.cuda_stream_synchronize(std::ptr::null_mut())?;
        }
        assert!(
            unsafe { std::slice::from_raw_parts(host.ptr.cast::<u8>(), input.len()) }
                .iter()
                .all(|byte| *byte == 0)
        );

        output.fill(0);
        unsafe {
            std::ptr::copy_nonoverlapping(input.as_ptr(), host.ptr.cast::<u8>(), input.len());
        }
        unsafe {
            library.copy_host_buffer_h2d_async(device, host, input.len(), std::ptr::null_mut())?;
        }
        library.copy_d2h_quiescent(&mut output, device)?;
        assert_eq!(output, input);

        let pitched_source = [1_u8, 2, 3, 90, 91, 4, 5, 6, 92, 93, 7, 8, 9, 94, 95];
        let pitched_expected = [1_u8, 2, 3, 0, 4, 5, 6, 0, 7, 8, 9, 0];
        let mut pitched_host = library.alloc_host_buffer(pitched_source.len(), crate::memory_ledger::TEST)?;
        let mut pitched_device = library.alloc_device_buffer(pitched_expected.len(), crate::memory_ledger::TEST)?;
        library.copy_h2d(pitched_device, &[0_u8; 12])?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                pitched_source.as_ptr(),
                pitched_host.ptr.cast::<u8>(),
                pitched_source.len(),
            );
            library.copy_host_buffer_h2d_2d_async(
                pitched_device,
                4,
                pitched_host,
                5,
                3,
                3,
                std::ptr::null_mut(),
            )?;
        }
        let mut pitched_output = [0_u8; 12];
        library.copy_d2h_quiescent(&mut pitched_output, pitched_device)?;
        assert_eq!(pitched_output, pitched_expected);
        library.free_device_buffer(&mut pitched_device)?;
        library.free_host_buffer(&mut pitched_host)?;

        library.free_device_buffer(&mut device)?;
        library.free_host_buffer(&mut host)?;
        assert!(host.ptr.is_null());
        assert_eq!(host.bytes, 0);
        assert_eq!(host.flags, CUTEAFD_HOST_BUFFER_FLAG_NONE);
        Ok(())
    }








































































    #[test]
    fn error_propagation() -> Result<()> {
        let Some(library) = load_test_library()? else {
            return Ok(());
        };
        let err = library.alloc_device_buffer(0, crate::memory_ledger::TEST).unwrap_err().to_string();
        assert!(err.contains("status 1"));
        assert!(err.contains("size is zero"));
        let err = library
            .alloc_managed_device_buffer(0, crate::memory_ledger::TEST)
            .unwrap_err()
            .to_string();
        assert!(err.contains("status 1"));
        assert!(err.contains("size is zero"));
        Ok(())
    }

    #[test]
    fn rdma_device_info_and_host_buffer_plan() -> Result<()> {
        let Some(library) = load_test_library()? else {
            return Ok(());
        };
        let info = library.rdma_device_info()?;
        assert!(!c_char_array_to_string(&info.first_device_name).is_empty());
        assert!(!c_char_array_to_string(&info.status).is_empty());

        let input = vec![0_u8; 12_288];
        let plan =
            library.rdma_plan_host_buffer_registration(input.as_ptr().cast(), input.len(), 4096)?;
        assert_eq!(plan.original_bytes, input.len());
        assert_eq!(plan.alignment, 4096);
        assert!(plan.registered_span_bytes >= input.len());
        assert_eq!(plan.registered_span_bytes % 4096, 0);
        assert_eq!(plan.span_aligned, 1);
        Ok(())
    }

    #[test]
    fn rdma_register_host_buffer_probe_reports_capability() -> Result<()> {
        let Some(library) = load_test_library()? else {
            return Ok(());
        };
        let mut input = vec![0_u8; 12_288];
        match library.rdma_register_host_buffer_probe(&mut input) {
            Ok(probe) => {
                assert_eq!(probe.bytes, input.len());
                assert_eq!(probe.registered, 1);
                assert!(!c_char_array_to_string(&probe.device_name).is_empty());
            }
            Err(err) => {
                let err = err.to_string();
                assert!(
                    err.contains(&format!("status {CUTEAFD_STATUS_RDMA_UNAVAILABLE}")),
                    "{err}"
                );
                assert!(err.contains("RDMA") || err.contains("rdma"), "{err}");
            }
        }
        Ok(())
    }

    #[test]
    fn rdma_create_rc_qp_probe_reports_capability() -> Result<()> {
        let Some(library) = load_test_library()? else {
            return Ok(());
        };
        match library.rdma_create_rc_qp_probe(1, 16, 16, 1) {
            Ok(probe) => {
                assert_eq!(probe.port_num, 1);
                assert_eq!(probe.requested_send_wr, 16);
                assert_eq!(probe.requested_recv_wr, 16);
                assert_eq!(probe.requested_max_sge, 1);
                assert_eq!(probe.created, 1);
                assert_ne!(probe.qp_num, 0);
                assert!(probe.actual_max_send_wr >= probe.requested_send_wr);
                assert!(probe.actual_max_recv_wr >= probe.requested_recv_wr);
                assert!(probe.actual_max_send_sge >= probe.requested_max_sge);
                assert!(probe.actual_max_recv_sge >= probe.requested_max_sge);
                assert!(!c_char_array_to_string(&probe.device_name).is_empty());
                assert!(!c_char_array_to_string(&probe.status).is_empty());
            }
            Err(err) => {
                let err = err.to_string();
                assert!(
                    err.contains(&format!("status {CUTEAFD_STATUS_RDMA_UNAVAILABLE}")),
                    "{err}"
                );
                assert!(err.contains("RDMA") || err.contains("rdma"), "{err}");
            }
        }
        Ok(())
    }

    #[test]
    fn rdma_loopback_probes_bind_only_a_named_device_and_gid() -> Result<()> {
        let Some(library) = load_test_library()? else {
            return Ok(());
        };
        // No device or GID is ever picked from table order: a device that is
        // not present is refused (or the build has no RDMA at all).
        let unavailable = format!("status {CUTEAFD_STATUS_RDMA_UNAVAILABLE}");
        let err = library.rdma_rc_send_recv_loopback_probe("cuteafd-missing-device", 1, 0, 12_288)
            .unwrap_err().to_string();
        assert!(err.contains(&unavailable), "{err}");
        let request = protocol_v2_frame(1, 12_288);
        let response = protocol_v2_frame(2, 12_288);
        let invalid = "status 1:"; // CUTEAFD_STATUS_INVALID_ARGUMENT
        let err = library.rdma_rc_send_recv_loopback_probe("", 1, 0, 12_288).unwrap_err().to_string();
        assert!(err.contains(invalid), "{err}");
        let err = library.rdma_rc_protocol_v2_loopback_probe("x", 1, 256, &request, &response)
            .unwrap_err().to_string();
        assert!(err.contains(invalid), "{err}");
        Ok(())
    }

    /// Chunk-3b FFI oracle: drive K1 -> K3/K4 -> K5 through the C ABI and
    /// compare the final token against the **production** CPU sampler
    /// (`cuteafd_core::TargetSamplingParams::select_token`) on identical logits,
    /// masks, params, seeds and positions. Every device output is pre-filled
    /// with `0xDEADBEEF`, so a kernel that never ran cannot pass. Rows whose two
    /// f32 accumulation orders pick different tokens (the declared §6.3c
    /// residual) are counted and reported, not asserted away; the test asserts
    /// the device token is one of the CPU's ordered survivors and, on the
    /// deterministic rows, that it matches exactly.
    ///
    /// `#[ignore]` convention: this test needs a GPU and a built native library,
    /// so it does not run in the default `cargo test` sweep (the design §12.2
    /// pattern). Run it explicitly with the library path:
    ///
    /// ```text
    /// CUTEAFD_NATIVE_LIB=/path/to/libcuteafd_native.so \
    ///   cargo test -p cuteafd-ffi -- --ignored v41_sampler
    /// ```
    ///
    /// The loader is deliberately loud: an explicit `--ignored` run with a
    /// missing library FAILS (`load_device_test_library` errors); it never skips
    /// silently.
    #[test]
    #[ignore = "requires a GPU and a built libcuteafd_native.so; run with --ignored"]
    fn v41_sampler_device_nucleus_ordered_matches_cpu_oracle() -> Result<()> {
        let _ledger = crate::memory_ledger::test_guard();
        let library = load_device_test_library()?;

        // ---- small deterministic rows, vocab 8 ----
        let vocab = 8_usize;
        let rows = 6_usize;
        let words = vocab.div_ceil(32);
        let logits: Vec<f32> = vec![
            2.0, 1.0, 0.5, 0.0, -1.0, -2.0, -3.0, -4.0, // row 0: strict prefix at top_p=1
            8.0, 0.0, -8.0, -16.0, -24.0, -32.0, -40.0, -48.0, // row 1: peaked, wide margins
            3.0, 3.0, 3.0, 0.0, 0.0, 0.0, -5.0, -9.0,   // row 2: tie group at the top
            6.0, 0.0, -6.0, -12.0, -18.0, -24.0, -30.0, -36.0, // row 3: peaked + top_k 4
            8.0, 5.0, 0.0, -5.0, -10.0, -15.0, -20.0, -25.0, // row 4: masked, top_p 0.5
            0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0,     // row 5: sparse mask + top_k 3
        ];
        let mask: Vec<u32> = vec![
            u32::MAX,
            u32::MAX,
            u32::MAX,
            u32::MAX,
            u32::MAX,
            (1 << 1) | (1 << 4) | (1 << 7),
        ];
        // A deterministic, non-vacuous mask for row 4: it removes two of the
        // three top tokens, so the masked winner differs from the unmasked one.
        let mut mask = mask;
        mask[4] = (1 << 0) | (1 << 2) | (1 << 3) | (1 << 5);
        let params = vec![
            /* `top_p < 1` keeps this row on the ordered path; `top_p = 1.0` with
             * `top_k` disabled would be the disjoint K2 fast path, which K5 must
             * not touch (and does not write a diagnostic for). */
            v41_nucleus_row(0, 1.0, 0.9, 0, 0.0, CUTEAFD_V41_SAMPLER_NO_MASK_ROW, CUTEAFD_V41_SAMPLER_FLAG_NO_MASK, 1, 0),
            v41_nucleus_row(1, 0.7, 0.9, 0, 0.0, CUTEAFD_V41_SAMPLER_NO_MASK_ROW, CUTEAFD_V41_SAMPLER_FLAG_NO_MASK, 20_260_922, 7),
            v41_nucleus_row(2, 0.7, 1.0, 5, 0.0, CUTEAFD_V41_SAMPLER_NO_MASK_ROW, CUTEAFD_V41_SAMPLER_FLAG_NO_MASK, 0xDEAD_BEEF, 11),
            v41_nucleus_row(3, 0.7, 0.9, 4, 0.0, CUTEAFD_V41_SAMPLER_NO_MASK_ROW, CUTEAFD_V41_SAMPLER_FLAG_NO_MASK, 987_654_321, 0),
            v41_nucleus_row(4, 1.0, 0.5, 0, 0.0, 4, 0, 5, 3),
            v41_nucleus_row(5, 1.0, 1.0, 3, 0.0, 5, 0, 29, 2),
        ];
        let capacity = 8_usize;
        let run = run_v41_nucleus_batch(&library, &logits, rows, vocab, &params, Some(&mask), capacity)?;
        assert!(
            run.status.iter().all(|status| *status == CUTEAFD_V41_SAMPLER_STATUS_OK),
            "every valid K5 row must leave the caller-visible status at OK, got {:?}",
            run.status
        );
        let mut exact = 0_usize;
        let mut divergences = Vec::new();
        for row in 0..rows {
            let row_logits = &logits[row * vocab..(row + 1) * vocab];
            let row_mask = if params[row].flags & CUTEAFD_V41_SAMPLER_FLAG_NO_MASK != 0 {
                None
            } else {
                Some(&mask[row * words..(row + 1) * words])
            };
            assert_ne!(
                run.ids[row], 0xDEAD_BEEF,
                "row {row} out_indices was written by K5"
            );
            let oracle = cuteafd_core::TargetSamplingParams::new(
                params[row].temperature,
                params[row].top_p,
                if params[row].top_k == 0 { None } else { Some(params[row].top_k as usize) },
                params[row].min_p,
                params[row].seed,
            )
            .expect("oracle params")
            .select_token(row_logits, row_mask, params[row].position)
            .expect("oracle selection") as u32;
            assert_ne!(run.total[row], -123.0, "row {row} out_total was written");
            assert_ne!(run.nucleus_count[row], 0xDEAD_BEEF, "row {row} nucleus written");
            if run.ids[row] == oracle {
                exact += 1;
            } else {
                // The declared accumulation-order residual, not a filter bug:
                // the device token must still be one of the CPU's ordered
                // survivors.
                let ordered = ordered_ids(row_logits, params[row].temperature, params[row].top_k, row_mask);
                assert!(
                    ordered.contains(&run.ids[row]),
                    "row {row} divergent token {} is not an ordered survivor",
                    run.ids[row]
                );
                divergences.push((row, run.ids[row], oracle));
            }
        }
        assert_eq!(exact, rows, "deterministic small rows must match exactly; divergences {divergences:?}");

        // ---- tie group with an exact-k cut: the nucleus must stay inside the
        // retained list ----
        let tie_vocab = 256_usize;
        let mut tie_logits = vec![0.0f32; tie_vocab];
        for token in 3..tie_vocab {
            tie_logits[token] = -1.0;
        }
        tie_logits[0] = 4.0;
        tie_logits[1] = 3.0;
        tie_logits[2] = 2.0;
        let tie_params = vec![v41_nucleus_row(
            0, 0.7, 0.9, 40, 0.0, CUTEAFD_V41_SAMPLER_NO_MASK_ROW, CUTEAFD_V41_SAMPLER_FLAG_NO_MASK, 7, 5,
        )];
        let tie = run_v41_nucleus_batch(
            &library,
            &tie_logits,
            1,
            tie_vocab,
            &tie_params,
            None,
            40,
        )?;
        let tie_oracle = cuteafd_core::TargetSamplingParams::new(0.7, 0.9, Some(40), 0.0, 7)
            .expect("tie params")
            .select_token(&tie_logits, None, 5)
            .expect("tie oracle") as u32;
        assert_ne!(tie.ids[0], 0xDEAD_BEEF, "tie row wrote a token");
        assert!(tie.nucleus_count[0] >= 1 && tie.nucleus_count[0] <= 40, "tie nucleus in range");
        assert!(
            tie.ranked[..40].contains(&tie.ids[0]),
            "tie token {} is inside the retained list",
            tie.ids[0]
        );
        assert_eq!(
            tie.ids[0], tie_oracle,
            "tie row matches the production sampler exactly"
        );
        Ok(())
    }

    /// One `CuteafdV41SamplerRow` with an explicit `top_p` (the chunk-3a helper
    /// fixes it at 1.0).
    #[allow(clippy::too_many_arguments)]
    /// The loud per-row failure path through the FFI: `top_k = 300` with
    /// `survivor_count = 400` is a retained list wider than `kBlock` (256), so
    /// K5 cannot sample it. Before the fix the entry point returned OK and left
    /// `out_indices` at the caller's sentinel, so a caller reading only the
    /// returned status believed success. Now K5 writes `INTERNAL` to the same
    /// caller-visible per-row status K1 uses.
    ///
    /// `#[ignore]` convention: needs a GPU and a built native library.
    #[test]
    #[ignore = "requires a GPU and a built libcuteafd_native.so; run with --ignored"]
    fn v41_sampler_device_nucleus_reports_internal_for_unsupported_rows() -> Result<()> {
        let _ledger = crate::memory_ledger::test_guard();
        let library = load_device_test_library()?;
        let vocab = 400_usize;
        let logits: Vec<f32> = (0..vocab).map(|token| -0.01 * token as f32).collect();
        let params = vec![v41_nucleus_row(
            0,
            0.7,
            0.9,
            300,
            0.0,
            CUTEAFD_V41_SAMPLER_NO_MASK_ROW,
            CUTEAFD_V41_SAMPLER_FLAG_NO_MASK,
            5,
            1,
        )];
        let run = run_v41_nucleus_batch(&library, &logits, 1, vocab, &params, None, 300)?;
        assert_eq!(
            run.status[0], CUTEAFD_V41_SAMPLER_STATUS_INTERNAL,
            "a retained list wider than kBlock must reach out_status"
        );
        assert_eq!(
            run.ids[0], 0xDEAD_BEEF,
            "the failed row must leave out_indices unwritten"
        );
        Ok(())
    }

    fn v41_nucleus_row(
        output_row: u32,
        temperature: f32,
        top_p: f32,
        top_k: u32,
        min_p: f32,
        mask_row: u32,
        flags: u32,
        seed: u64,
        position: u64,
    ) -> CuteafdV41SamplerRow {
        CuteafdV41SamplerRow {
            seed,
            position,
            temperature,
            top_p,
            min_p,
            top_k,
            mask_row,
            flags: flags | CUTEAFD_V41_SAMPLER_FLAG_DIAGNOSE,
            output_row,
            ln_min_p: if min_p > 0.0 { min_p.ln() } else { f32::NEG_INFINITY },
            ..CuteafdV41SamplerRow::default()
        }
    }

    /// The CPU's ordered survivor ids (scaled descending, id ascending), used
    /// only to bound a residual divergence.
    fn ordered_ids(logits: &[f32], temperature: f32, top_k: u32, mask: Option<&[u32]>) -> Vec<u32> {
        let inv = 1.0f32 / temperature;
        let mut ranked: Vec<(f32, u32)> = logits
            .iter()
            .enumerate()
            .filter(|(token, _)| {
                mask.is_none_or(|words| words[token / 32] & (1 << (token % 32)) != 0)
            })
            .map(|(token, &value)| (value * inv, token as u32))
            .collect();
        ranked.sort_unstable_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1.cmp(&b.1))
        });
        let take = if top_k == 0 || top_k as usize >= ranked.len() {
            ranked.len()
        } else {
            top_k as usize
        };
        ranked.into_iter().take(take).map(|(_, id)| id).collect()
    }

    /// Outputs of one K1 + K3/K4 + K5 batch through the C ABI. `ranked` is
    /// `rows * capacity`; the diagnostic outputs are parsed from the K5 stage.
    struct NucleusRun {
        ranked: Vec<u32>,
        ids: Vec<u32>,
        status: Vec<u32>,
        total: Vec<f32>,
        nucleus_count: Vec<u32>,
    }

    /// Drive K1 then K3/K4 then K5 through the FFI. Every K5 output is
    /// pre-filled with `0xDEADBEEF` / `-123.0f`, so a kernel that never ran
    /// cannot satisfy an equality assertion with stale memory.
    #[allow(clippy::too_many_arguments)]
    fn run_v41_nucleus_batch(
        library: &NativeLibrary,
        logits: &[f32],
        rows: usize,
        vocab: usize,
        params: &[CuteafdV41SamplerRow],
        mask: Option<&[u32]>,
        capacity: usize,
    ) -> Result<NucleusRun> {
        assert_eq!(params.len(), rows);
        assert_eq!(logits.len(), rows * vocab);
        let words = vocab.div_ceil(32);
        if let Some(mask) = mask {
            assert_eq!(mask.len(), rows * words);
        }
        let logits_buffer = library.alloc_device_buffer(rows * vocab * 4, crate::memory_ledger::TEST)?;
        let params_buffer = library.alloc_device_buffer(rows * CUTEAFD_V41_SAMPLER_PARAM_BYTES, crate::memory_ledger::TEST)?;
        let mask_buffer = match mask {
            Some(_) => Some(library.alloc_device_buffer(rows * words * 4, crate::memory_ledger::TEST)?),
            None => None,
        };
        let ids = library.alloc_device_buffer(rows * 4, crate::memory_ledger::TEST)?;
        let status = library.alloc_device_buffer(rows * 4, crate::memory_ledger::TEST)?;
        let detail = library.alloc_device_buffer(rows * 4, crate::memory_ledger::TEST)?;
        let scores = library.alloc_device_buffer(rows * 4, crate::memory_ledger::TEST)?;
        let scratch = library.alloc_device_buffer(rows * CUTEAFD_V41_SAMPLER_SCRATCH_BYTES, crate::memory_ledger::TEST)?;
        let retained = library.alloc_device_buffer(rows * 4, crate::memory_ledger::TEST)?;
        let passes = library.alloc_device_buffer(rows * 4, crate::memory_ledger::TEST)?;
        let rank_ids = match capacity {
            0 => None,
            _ => Some(library.alloc_device_buffer(rows * capacity * 4, crate::memory_ledger::TEST)?),
        };
        let rank_scratch = match capacity {
            0 => None,
            _ => Some(library.alloc_device_buffer(rows * capacity * 8, crate::memory_ledger::TEST)?),
        };
        let out_total = library.alloc_device_buffer(rows * 4, crate::memory_ledger::TEST)?;
        let out_nucleus = library.alloc_device_buffer(rows * 4, crate::memory_ledger::TEST)?;

        let result = (|| -> Result<NucleusRun> {
            let sentinel: Vec<u8> = (0..rows).flat_map(|_| 0xDEAD_BEEFu32.to_ne_bytes()).collect();
            library.copy_h2d(retained, &sentinel)?;
            library.copy_h2d(passes, &sentinel)?;
            library.copy_h2d(ids, &sentinel)?;
            library.copy_h2d(out_nucleus, &sentinel)?;
            let negative: Vec<u8> = (0..rows).flat_map(|_| (-123.0f32).to_ne_bytes()).collect();
            library.copy_h2d(out_total, &negative)?;
            if let Some(rank_ids) = rank_ids {
                let arena: Vec<u8> =
                    (0..rows * capacity).flat_map(|_| 0xDEAD_BEEFu32.to_ne_bytes()).collect();
                library.copy_h2d(rank_ids, &arena)?;
            }
            let mut logits_bytes = Vec::with_capacity(logits.len() * 4);
            for value in logits {
                logits_bytes.extend_from_slice(&value.to_ne_bytes());
            }
            library.copy_h2d(logits_buffer, &logits_bytes)?;
            if let (Some(mask), Some(mask_buffer)) = (mask, mask_buffer) {
                let mut mask_bytes = Vec::with_capacity(mask.len() * 4);
                for value in mask {
                    mask_bytes.extend_from_slice(&value.to_ne_bytes());
                }
                library.copy_h2d(mask_buffer, &mask_bytes)?;
            }
            let param_bytes: Vec<u8> = unsafe {
                std::slice::from_raw_parts(
                    params.as_ptr().cast::<u8>(),
                    params.len() * CUTEAFD_V41_SAMPLER_PARAM_BYTES,
                )
                .to_vec()
            };
            library.copy_h2d(params_buffer, &param_bytes)?;
            library.cuda_v41_target_sample(
                logits_buffer,
                rows,
                vocab,
                vocab,
                params,
                params_buffer,
                mask_buffer,
                if mask_buffer.is_some() { words } else { 0 },
                ids,
                status,
                detail,
                scores,
                None,
                None,
                scratch,
            )?;
            library.cuda_v41_topk_select(
                logits_buffer,
                rows,
                vocab,
                vocab,
                params,
                params_buffer,
                mask_buffer,
                if mask_buffer.is_some() { words } else { 0 },
                rank_ids,
                rank_scratch,
                capacity,
                retained,
                passes,
                scratch,
            )?;
            library.cuda_v41_nucleus(
                logits_buffer,
                rows,
                vocab,
                vocab,
                params,
                params_buffer,
                mask_buffer,
                if mask_buffer.is_some() { words } else { 0 },
                rank_ids,
                capacity,
                retained,
                ids,
                status,
                Some(out_total),
                Some(out_nucleus),
                scratch,
            )?;
            let read_u32 = |buffer: CuteafdDeviceBuffer, count: usize| -> Result<Vec<u32>> {
                let mut bytes = vec![0_u8; count * 4];
                library.copy_d2h_quiescent(&mut bytes, buffer)?;
                Ok((0..count)
                    .map(|index| {
                        u32::from_ne_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap())
                    })
                    .collect())
            };
            let read_f32 = |buffer: CuteafdDeviceBuffer, count: usize| -> Result<Vec<f32>> {
                let mut bytes = vec![0_u8; count * 4];
                library.copy_d2h_quiescent(&mut bytes, buffer)?;
                Ok((0..count)
                    .map(|index| {
                        f32::from_ne_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap())
                    })
                    .collect())
            };
            Ok(NucleusRun {
                ranked: match rank_ids {
                    Some(rank_ids) => read_u32(rank_ids, rows * capacity)?,
                    None => Vec::new(),
                },
                ids: read_u32(ids, rows)?,
                status: read_u32(status, rows)?,
                total: read_f32(out_total, rows)?,
                nucleus_count: read_u32(out_nucleus, rows)?,
            })
        })();

        let mut logits_buffer = logits_buffer;
        let mut params_buffer = params_buffer;
        let mut mask_buffer = mask_buffer;
        let mut ids = ids;
        let mut status = status;
        let mut detail = detail;
        let mut scores = scores;
        let mut scratch = scratch;
        let mut retained = retained;
        let mut passes = passes;
        let mut rank_ids = rank_ids;
        let mut rank_scratch = rank_scratch;
        let mut out_total = out_total;
        let mut out_nucleus = out_nucleus;
        library.free_device_buffer(&mut logits_buffer)?;
        library.free_device_buffer(&mut params_buffer)?;
        if let Some(mut buffer) = mask_buffer.take() {
            library.free_device_buffer(&mut buffer)?;
        }
        library.free_device_buffer(&mut ids)?;
        library.free_device_buffer(&mut status)?;
        library.free_device_buffer(&mut detail)?;
        library.free_device_buffer(&mut scores)?;
        library.free_device_buffer(&mut scratch)?;
        library.free_device_buffer(&mut retained)?;
        library.free_device_buffer(&mut passes)?;
        if let Some(mut buffer) = rank_ids.take() {
            library.free_device_buffer(&mut buffer)?;
        }
        if let Some(mut buffer) = rank_scratch.take() {
            library.free_device_buffer(&mut buffer)?;
        }
        library.free_device_buffer(&mut out_total)?;
        library.free_device_buffer(&mut out_nucleus)?;
        result
    }

    #[test]
    fn rdma_gpu_landing_probe_abi_layout_matches_c_header() -> Result<()> {
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let (c_size, c_offsets) = fixture.gpu_landing_probe_layout(&library)?;
        assert_eq!(std::mem::size_of::<CuteafdRdmaGpuLandingProbe>(), c_size);
        let rust_offsets = [
            std::mem::offset_of!(CuteafdRdmaGpuLandingProbe, cuda_device),
            std::mem::offset_of!(CuteafdRdmaGpuLandingProbe, dma_buf_supported),
            std::mem::offset_of!(CuteafdRdmaGpuLandingProbe, gpudirect_rdma_supported),
            std::mem::offset_of!(CuteafdRdmaGpuLandingProbe, writes_ordering),
            std::mem::offset_of!(CuteafdRdmaGpuLandingProbe, registered),
            std::mem::offset_of!(CuteafdRdmaGpuLandingProbe, gpu_gbps),
            std::mem::offset_of!(CuteafdRdmaGpuLandingProbe, host_gbps),
            std::mem::offset_of!(CuteafdRdmaGpuLandingProbe, device_name),
            std::mem::offset_of!(CuteafdRdmaGpuLandingProbe, status),
            std::mem::offset_of!(CuteafdRdmaGpuLandingProbe, can_flush_remote_writes),
            std::mem::offset_of!(CuteafdRdmaGpuLandingProbe, flush_writes_options),
            std::mem::offset_of!(CuteafdRdmaGpuLandingProbe, same_root_complex),
            std::mem::offset_of!(CuteafdRdmaGpuLandingProbe, rdma_root_bus),
            std::mem::offset_of!(CuteafdRdmaGpuLandingProbe, gpu_root_bus),
        ];
        assert_eq!(rust_offsets, c_offsets);
        Ok(())
    }

    #[test]
    fn rdma_gpu_landing_probe_fixture_propagates_ordering_and_topology_fields() -> Result<()> {
        fn copy_fixed<const N: usize>(value: &str) -> [c_char; N] {
            let mut out = [0 as c_char; N];
            for (dst, &src) in out.iter_mut().zip(value.as_bytes()).take(N - 1) {
                *dst = src as c_char;
            }
            out
        }
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;

        let mut cross_rc = CuteafdRdmaGpuLandingProbe {
            cuda_device: 0,
            dma_buf_supported: 1,
            gpudirect_rdma_supported: 1,
            writes_ordering: 100,
            registered: 1,
            gpu_gbps: 19.65,
            host_gbps: 52.4,
            device_name: copy_fixed("mlx5_0"),
            status: copy_fixed("dma-buf landing verified"),
            can_flush_remote_writes: 0,
            flush_writes_options: 0,
            same_root_complex: 0,
            rdma_root_bus: copy_fixed("pci0000:00"),
            gpu_root_bus: copy_fixed("pci0000:10"),
        };
        fixture.configure_gpu_landing_probe(&library, 0, Some(&cross_rc), CUTEAFD_STATUS_OK)?;
        cross_rc.cuda_device = 1;
        cross_rc.writes_ordering = 200;
        cross_rc.can_flush_remote_writes = 1;
        cross_rc.flush_writes_options = 3;
        cross_rc.same_root_complex = 1;
        cross_rc.gpu_root_bus = copy_fixed("pci0000:00");
        cross_rc.gpu_gbps = 25.2;
        fixture.configure_gpu_landing_probe(&library, 1, Some(&cross_rc), CUTEAFD_STATUS_OK)?;

        library.cuda_set_device(0)?;
        let (p0, err0) = library.rdma_gpu_landing_probe("mlx5_0", 1, 3, 64 << 20, 8)?;
        assert!(err0.is_none());
        assert_eq!(p0.cuda_device, 0);
        assert_eq!(p0.writes_ordering, 100);
        assert_eq!(p0.can_flush_remote_writes, 0);
        assert_eq!(p0.flush_writes_options, 0);
        assert_eq!(p0.same_root_complex, 0);
        assert_eq!(c_char_array_to_string(&p0.rdma_root_bus), "pci0000:00");
        assert_eq!(c_char_array_to_string(&p0.gpu_root_bus), "pci0000:10");

        library.cuda_set_device(1)?;
        let (p1, err1) = library.rdma_gpu_landing_probe("mlx5_0", 1, 3, 64 << 20, 8)?;
        assert!(err1.is_none());
        assert_eq!(p1.cuda_device, 1);
        assert_eq!(p1.writes_ordering, 200);
        assert_eq!(p1.can_flush_remote_writes, 1);
        assert_eq!(p1.flush_writes_options, 3);
        assert_eq!(p1.same_root_complex, 1);
        assert_eq!(c_char_array_to_string(&p1.rdma_root_bus), "pci0000:00");
        assert_eq!(c_char_array_to_string(&p1.gpu_root_bus), "pci0000:00");
        assert_eq!(fixture.gpu_landing_probe_calls(&library)?, 2);
        Ok(())
    }

    #[test]
    fn rdma_pci_topology_sysfs_parsing_and_same_root_complex() -> Result<()> {
        use std::os::unix::fs::symlink;
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;

        // Direct string parsing cases.
        for (path, expected) in [
            ("/sys/devices/pci0000:00/0000:00:01.1/0000:01:00.0", "pci0000:00"),
            ("/sys/devices/pci0000:10/0000:10:01.1/0000:11:00.0", "pci0000:10"),
            ("/sys/devices/pci0000:e0/0000:e0:01.1/0000:e1:00.0", "pci0000:e0"),
            ("/sys/devices/platform/soc/pci0009:00/0009:00:00.0/0009:01:00.0", "pci0009:00"),
            ("/sys/devices/pci00000000:E0/0000:e1:00.0", "pci0000:e0"),
            ("/sys/devices/pci0000:00", "pci0000:00"),
            ("/sys/devices/virtual/infiniband/rxe0", ""),
            ("/sys/devices/pci_bad/0000:00:01.0", ""),
            ("/sys/devices/pci0000:0/0000:00:01.0", ""),
            ("", ""),
        ] {
            assert_eq!(fixture.extract_pci_root_bus(&library, path)?, expected, "path={path}");
        }

        for (raw, expected) in [
            ("0000:E1:00.0", "0000:e1:00.0"),
            ("00000000:11:00.0", "0000:11:00.0"),
            (" 0009:01:00.7\n", "0009:01:00.7"),
            ("11:00.0", ""),
            ("../0000:11:00.0", ""),
            ("0000:11:00.8", ""),
            ("", ""),
        ] {
            assert_eq!(fixture.normalize_pci_bus_id(&library, raw)?, expected, "raw={raw}");
        }

        // End-to-end read-only sysfs symlink resolution (same RC, cross RC, indeterminate -> false).
        let sysfs = tempfile::tempdir()?;
        let root = sysfs.path();
        let nic_real = root.join("devices/pci0000:00/0000:00:01.1/0000:01:00.0");
        let gpu_same_real = root.join("devices/pci0000:00/0000:00:02.1/0000:02:00.0");
        let gpu_cross_real = root.join("devices/pci0000:10/0000:10:01.1/0000:11:00.0");
        let virt_real = root.join("devices/virtual/infiniband/rxe0");
        for dir in [&nic_real, &gpu_same_real, &gpu_cross_real, &virt_real] {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::create_dir_all(root.join("class/infiniband/mlx5_0"))?;
        std::fs::create_dir_all(root.join("class/infiniband/rxe0"))?;
        std::fs::create_dir_all(root.join("bus/pci/devices"))?;
        symlink(&nic_real, root.join("class/infiniband/mlx5_0/device"))?;
        symlink(&virt_real, root.join("class/infiniband/rxe0/device"))?;
        symlink(&gpu_same_real, root.join("bus/pci/devices/0000:02:00.0"))?;
        symlink(&gpu_cross_real, root.join("bus/pci/devices/0000:11:00.0"))?;

        // Same root complex (also exercises 8-digit uppercase BDF normalization).
        assert_eq!(
            fixture.resolve_rdma_gpu_root_topology(&library, root, "mlx5_0", "00000000:02:00.0")?,
            (true, "pci0000:00".to_string(), "pci0000:00".to_string())
        );
        // Cross root complex.
        assert_eq!(
            fixture.resolve_rdma_gpu_root_topology(&library, root, "mlx5_0", "0000:11:00.0")?,
            (false, "pci0000:00".to_string(), "pci0000:10".to_string())
        );
        // Missing GPU sysfs entry -> fail-closed false.
        assert_eq!(
            fixture.resolve_rdma_gpu_root_topology(&library, root, "mlx5_0", "0000:e1:00.0")?,
            (false, "pci0000:00".to_string(), String::new())
        );
        // Missing RDMA sysfs entry -> fail-closed false.
        assert_eq!(
            fixture.resolve_rdma_gpu_root_topology(&library, root, "mlx5_missing", "0000:02:00.0")?,
            (false, String::new(), "pci0000:00".to_string())
        );
        // Virtual/non-PCI RDMA + missing GPU (both empty) -> fail-closed false.
        assert_eq!(
            fixture.resolve_rdma_gpu_root_topology(&library, root, "rxe0", "0000:e1:00.0")?,
            (false, String::new(), String::new())
        );
        // Traversal attempt in RDMA device name -> fail-closed false.
        assert_eq!(
            fixture.resolve_rdma_gpu_root_topology(&library, root, "../mlx5_0", "0000:02:00.0")?,
            (false, String::new(), "pci0000:00".to_string())
        );
        Ok(())
    }
}

/// Lower the calling telemetry thread's CPU priority without changing the process.
/// Unsupported platforms retain their normal scheduler priority.
pub fn background_thread_priority() {
    #[cfg(target_os = "linux")]
    {
        extern "C" { fn setpriority(which: i32, who: u32, priority: i32) -> i32; }
        // SAFETY: Linux PRIO_PROCESS with who=0 addresses only the calling thread;
        // lowering its priority needs no privilege and owns no borrowed memory.
        let _ = unsafe { setpriority(0, 0, 10) };
    }
}

/// Sets the calling thread's timer slack (how late the kernel may wake it
/// from a sleep), so a polling thread that sleeps between short waits wakes
/// within microseconds of its deadline instead of the default 50 us.
pub fn set_thread_timer_slack_ns(nanoseconds: u64) -> Result<()> {
    // SAFETY: PR_SET_TIMERSLACK takes an integer argument and affects only
    // the calling thread; no memory is passed.
    let status = unsafe { libc::prctl(libc::PR_SET_TIMERSLACK, nanoseconds as libc::c_ulong, 0, 0, 0) };
    anyhow::ensure!(status == 0, "prctl(PR_SET_TIMERSLACK) failed: {}", std::io::Error::last_os_error());
    Ok(())
}

/// CPU seconds the calling thread has consumed (CLOCK_THREAD_CPUTIME_ID).
pub fn thread_cpu_seconds() -> Result<f64> {
    let mut now = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `now` is a valid, writable timespec for the duration of the call.
    let status = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut now) };
    anyhow::ensure!(status == 0, "clock_gettime(CLOCK_THREAD_CPUTIME_ID) failed: {}", std::io::Error::last_os_error());
    Ok(now.tv_sec as f64 + now.tv_nsec as f64 * 1e-9)
}
