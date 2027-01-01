pub mod prefill_target;
use prefill_target::PrefillTarget;
use speculative::DraftChain;
pub mod speculative;
pub mod scheduler;
pub mod console;
mod distributed;
mod coordinator_push;
mod fitq2_rtx;
pub mod scores;
use scores::RetainedScores;
pub mod prefix;
pub mod admission;
#[cfg(test)]
mod exl3_reference_tests;
#[cfg(test)]
mod exl3_start_tests;
#[cfg(test)]
mod expert_paging_tests;
#[cfg(test)]
mod expert_paging_flow_tests;
#[cfg(test)]
mod expert_paging_pass_tests;
#[cfg(test)]
mod expert_paging_swap_fixture;
#[cfg(test)]
mod expert_paging_tp2_admission_tests;
#[cfg(test)]
mod expert_paging_tp2_pass_tests;
#[cfg(test)]
mod expert_paging_tp2_tests;
use crate::families::deepseek_v41::v41_backbone_execution::BackboneExecution;
use crate::families::deepseek_v41::v41_backbone_execution::CacheProducerWeights;
use crate::families::deepseek_v41::v41_backbone_lane::BackboneLane;
use crate::families::deepseek_v41::v41_backbone_lane::BackboneLaneWeights;
use crate::families::deepseek_v41::v41_core_matrix::Step;
use crate::families::deepseek_v41::v41_engram::{
    layer::{EngramGate, EngramLayerWeights},
    EngramDeviceRows,
};
use crate::families::deepseek_v41::v41_experts::coordinator::NativeTp4Wave;
use crate::families::deepseek_v41::v41_index_lane::IndexLane;
use crate::families::deepseek_v41::v41_index_lane::IndexLaneWeights;
use crate::families::deepseek_v41::v41_requests::{RequestTokens, Requests};
use crate::families::deepseek_v41::v41_target_embedding::TargetEmbeddingWave;
use crate::families::deepseek_v41::v41_target_head::{TargetHeadWave, TargetHeadWeights};
use crate::families::deepseek_v41::v41_target_pass::TargetPass;
use crate::families::deepseek_v41::v41_tensors::{NativeRtxTensors, VocabularyHead};
use anyhow::Context;
use anyhow::{ensure, Result};
use cuteafd_api::openai::{InferenceChunk, InferenceFinishReason, NativeRequest, PromptUsage};
use cuteafd_ffi::NativeLibrary;
use cuteafd_transport::expert::SparkExperts;
use cuteafd_transport::{ExpertV2SourceKind, TcpTransportConfig};
use speculative::DraftRuntime;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot};


pub async fn run(args: crate::cli::NativeServeArgs, loading: crate::shared::api::LoadingListener) -> Result<()> {
    args.draft_length.report_inactive(args.dspark);
    // Identify the checkpoint before loading it: an unidentifiable directory fails in seconds.
    let mut profile = served_profile(args.model_id.clone(), &args.snapshot)?;
    let Started { send, readiness, worker_thread, stats, http } = start(args, true)?;
    let Http { api, listen, snapshot, reserve, http_queue_wait, console_hub, expert_usage } = http.expect("serving start loads the API");
    let (vision_health, served_context) = readiness
        .await
        .context("native target startup stopped")??;
    let limits = reserve.limits(served_context as usize)?;
    cuteafd_bench::context::phase("engine loaded");
    let listener = loading.ready().await;
    cuteafd_bench::ready(&listener);
    crate::shared::memory_report::log("ready");
    tracing::info!(%listen,"native V4.1 target API ready");
    profile.vision_health = vision_health;
    profile.expert_usage = expert_usage;
    let router = cuteafd_api::openai::router_for_model(send, limits, stats, http_queue_wait, console_hub.clone(),
        api.serve(profile, &snapshot)?);
    crate::shared::api::serve_http(listener, api.app(router, console_hub), "deepseek_v41").await?;
    let mut worker = Some(tokio::task::spawn_blocking(move || worker_thread.join()
        .map_err(|_| anyhow::anyhow!("native CUDA worker panicked during shutdown"))));
    crate::shared::api::finish_scheduler(&mut worker, "deepseek_v41").await?;
    Ok(())
}

fn drafter_report(lead: u8, devices: &[i32], plan: &cuteafd_loader_placement::placement::planner::ResolvedPlan)
    -> Result<crate::shared::draft::report::DrafterLayout> {
    use crate::shared::draft::report::{self, Kind, Placement};
    // A distributed terminal uses both vocabulary shards even if the routed
    // draft experts are all on its lead.
    let placement = if devices.len() == 1 { Placement::Whole } else { Placement::Split };
    report::from_plan(Kind::Dspark, placement, lead, devices, plan, |owner|
        owner.id.starts_with("v41.draft.") && owner.category == cuteafd_core::memory_layout::Category::Workspace)
}

/// The served profile: the public id is `--model-id`, else the checkpoint's
/// own id. The checkpoint is identified from its own files (hub path id,
/// model-card base_model ancestry, or its encoding/encoding.py against the
/// known V4.1 releases), never assumed; an unidentifiable plain directory
/// without --model-id fails closed. The history rule follows the lineage.
fn served_profile(model_id: Option<String>, snapshot: &std::path::Path) -> Result<cuteafd_api::openai::ModelProfile> {
    use cuteafd_api::openai::{chat::deepseek::v41_turns, snapshot_model_id, ModelEncoding, ModelProfile, V41Turns};
    let hub_id = snapshot_model_id(snapshot);
    // A plain directory's own card: its base_model ancestors (the walk lists the directory itself first).
    let card_ancestors = if hub_id.is_none() {
        cuteafd_bench::fidelity_match::lineage("local/snapshot", Some(snapshot)).split_off(1)
    } else { Vec::new() };
    let identity = v41_turns::identify(snapshot, hub_id, &card_ancestors, model_id.as_deref())?;
    let lineage: Vec<String> = identity.iter()
        .flat_map(|id| cuteafd_bench::fidelity_match::lineage(id, (identity.len() == 1).then_some(snapshot)))
        .collect();
    let turns = V41Turns::for_lineage(lineage.iter().map(String::as_str));
    let checkpoint = identity[0].clone();
    tracing::info!(checkpoint, ?lineage, ?turns, "V4.1 prompt history rule from the checkpoint lineage");
    Ok(ModelProfile::new(model_id.unwrap_or(checkpoint), ModelEncoding::DeepseekV41).with_v41_turns(turns))
}

impl crate::cli::NativeServeArgs {
    fn expert_usage_enabled(&self) -> Result<bool> {
        // This executor always runs routed experts: it has no skip-routed mode.
        self.expert_usage_reader.configure(self.expert_usage, false).map_err(anyhow::Error::msg)
    }
}

fn expert_usage<'a>(library: &'a NativeLibrary, args: &crate::cli::NativeServeArgs,
    geometry: Option<&cuteafd_core::expert_usage::Geometry>)
    -> Result<Option<std::rc::Rc<cuteafd_ffi::expert_usage::ExpertUsage<'a>>>> {
    geometry.map(|geometry| {
        let devices = (0..args.rtx_gpus).map(|rank| cuteafd_ffi::expert_usage::UsageDevice {
            logical: rank as u8, cuda: rank as i32,
        }).collect::<Vec<_>>();
        cuteafd_ffi::expert_usage::ExpertUsage::new(library, geometry.clone(), &devices,
            args.expert_usage_reader.clone()).map(std::rc::Rc::new)
    }).transpose()
}

type Readiness = std::result::Result<(Option<std::sync::Arc<std::sync::atomic::AtomicBool>>, u32), anyhow::Error>;
type Stats = std::sync::Arc<std::sync::Mutex<serde_json::Value>>;

/// What the HTTP API needs, loaded in the launch's original order.
struct Http {
    api: crate::shared::api::ApiPolicy,
    listen: String,
    /// Tokenizer snapshot for the gateway's exact `count_tokens`.
    snapshot: std::path::PathBuf,
    reserve: crate::shared::kv_reserve::ReserveArgs,
    http_queue_wait: Duration,
    console_hub: std::sync::Arc<cuteafd_api::openai::ConsoleHub>,
    expert_usage: cuteafd_core::expert_usage::Reader,
}

/// The CUDA worker thread, its request queue and its startup readiness.
struct Started {
    send: mpsc::Sender<NativeRequest>,
    readiness: oneshot::Receiver<Readiness>,
    worker_thread: std::thread::JoinHandle<()>,
    stats: Stats,
    http: Option<Http>,
}

/// A worker serving requests from a queue, without the HTTP API (the golden).
/// Dropping the sender drains the scheduler; `join` waits for it to stop.
pub struct WorkerHandle {
    worker_thread: std::thread::JoinHandle<()>,
}
impl WorkerHandle {
    pub fn join(self) -> Result<()> {
        self.worker_thread.join().map_err(|_| anyhow::anyhow!("native CUDA worker panicked"))
    }
}

/// Start the worker without the API and wait until it takes requests.
pub fn start_worker(args: crate::cli::NativeServeArgs)
    -> Result<(mpsc::Sender<NativeRequest>, WorkerHandle)> {
    let Started { send, readiness, worker_thread, .. } = start(args, false)?;
    readiness.blocking_recv().context("native target startup stopped")??;
    Ok((send, WorkerHandle { worker_thread }))
}

fn normalize_serving(args: &mut crate::cli::NativeServeArgs) -> Result<u8> {
    args.expert_usage_enabled()?;
    cuteafd_core::concurrency::validate("deepseek_v41", u64::from(args.concurrency))?;
    ensure!(args.prefix.prefix_partial == crate::shared::prefix::Toggle::Off,
        "V4.1 uses built-in bounded replay for partial matches; --prefix-partial is MiMo-only");
    args.prefix.resolve_entries(args.concurrency as usize);
    cuteafd_bench::context::set_resolved("max-context-tokens", &args.max_context_tokens.to_string());
    let lanes = cuteafd_loader_plan::plan::resolve_decode_lanes_for_boundary(
        "deepseek_v41",
        args.decode_lanes,
        u64::from(args.concurrency),
        args.rtx_gpus as usize,
        args.expert_swap_boundary,
    )?;
    // Every later owner, admission and scheduler reads the resolved count.
    args.decode_lanes = Some(lanes);
    cuteafd_bench::context::set_resolved("decode-lanes", &lanes.to_string());
    let decode_rows = cuteafd_loader_plan::plan::resolve_decode_rows(
        "deepseek_v41",
        cuteafd_loader_plan::plan::decode_rows::DecodeRowsRequest {
            requested: args.decode_rows.as_option(),
            concurrency: u64::from(args.concurrency),
            decode_lanes: lanes,
            rtx_gpus: args.rtx_gpus as usize,
            draft_length: if args.dspark { args.draft_length.draft_length.map(|n| n as u32) } else { Some(0) },
        },
    )?;
    let requested = args.decode_rows.as_option();
    let auto_target = cuteafd_loader_plan::plan::decode_rows::auto_target("deepseek_v41", lanes, args.rtx_gpus as usize);
    tracing::info!(lanes, decode_rows, auto_target, capped_by_boot_demand = requested.is_none() && decode_rows < auto_target,
        requested = ?requested, "V4.1 resolved decode geometry");
    args.decode_rows = cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting::explicit(decode_rows);
    cuteafd_bench::context::set_resolved("decode-rows", &decode_rows.to_string());
    Ok(lanes)
}

fn attention_plan(args: &crate::cli::NativeServeArgs) -> Result<cuteafd_core::coordinator_programs::AttentionReductionPlan> {
    let plan = cuteafd_core::coordinator_programs::AttentionReductionPlan::new(
        args.resolved_decode_rows() as usize, args.dspark.then_some(args.draft_length.effective(cuteafd_core::MAX_DSPARK_PROPOSALS)),
        args.attention_plan_rows)?;
    cuteafd_bench::context::set_resolved("attention-plan-rows", &plan.rows().to_string());
    Ok(plan)
}

/// Validate and normalize the launch, then spawn the CUDA worker thread.
/// With `http`, the API and live console load where `serve-native` always loaded them.
fn start(mut args: crate::cli::NativeServeArgs, http: bool) -> Result<Started> {
    normalize_serving(&mut args)?;
    match cuteafd_transport::fabric::discover() {
        Ok(report) => tracing::info!(target: "cuteafd::fabric", rails = report.rails.use_rails, "{}", report.summary()),
        Err(error) => tracing::warn!(target: "cuteafd::fabric", "fabric discovery failed: {error:#}"),
    }
    ensure!(args.peers.len() <= 8,
        "V4.1 Spark transport supports at most eight peers, got {}", args.peers.len());
    // The golden runs the worker without the API, so it loads no keyed policy.
    let api = if http { Some(args.api.load()?) } else { None };
    args.saved_use = args.api.saved_use().filter(|_| http);
    let listen = args.listen.clone();
    let snapshot = args.snapshot.clone();
    let reserve = args.prefix.reserve.clone();
    let (send, receive) = mpsc::channel(args.http_queue_depth.unwrap_or(args.concurrency) as usize);
    let http_queue_wait = Duration::from_millis(args.http_queue_wait_ms);
    let (ready, readiness) = oneshot::channel();
    let stats = std::sync::Arc::new(std::sync::Mutex::new(serde_json::Value::Null));
    let worker_stats = stats.clone();
    let http = match api {
        Some(api) => {
            let console_hub = cuteafd_api::openai::ConsoleHub::new(args.console_text);
            console::install(console_hub.clone(), console::layout(&args))?;
            Some(Http { api, listen, snapshot, reserve, http_queue_wait, console_hub, expert_usage: args.expert_usage_reader.clone() })
        }
        None => None,
    };
    let worker_thread = std::thread::Builder::new()
        .name("v41-target-cuda".into())
        .spawn(move || {
            // `--host-wait block` sleeps briefly in this thread's per-layer
            // waits: wake within microseconds, not the default 50 us slack.
            if let Err(error) = cuteafd_ffi::set_thread_timer_slack_ns(1_000) {
                tracing::warn!("V4.1 engine thread keeps the default timer slack: {error:#}");
            }
            let mut ready = Some(ready);
            let result = crate::shared::api::catch_scheduler_panic(|| worker(args, receive, &mut ready, worker_stats));
            let result = crate::shared::serve::forward_initialization(result, ready.is_some(), "V4.1 initialization failed", |error| {
                ready.take().expect("pending readiness").send(Err(error)).map_err(|result| match result { Err(error) => error, Ok(_) => unreachable!("sent an error") })
            });
            let reason = result.err().map(|error| format!("scheduler stopped: {error:#}"))
                .unwrap_or_else(|| "scheduler stopped".into());
            tracing::error!(%reason, "native target worker stopped");
            cuteafd_transport::health::record_failure(reason);
        })?;
    Ok(Started { send, readiness, worker_thread, stats, http })
}
// Reserve a supported AOT capacity once; live prefill chunks retain the user's
// requested size. All backbone/draft workspaces and transport share this bound.
fn prefill_capacity(batch_tokens: u32) -> Result<u32> {
    cuteafd_core::coordinator_programs::v41_aot_rows(batch_tokens)
        .context("prefill batch must be in 80..=4096")
}

#[cfg(test)]
mod served_profile_tests {
    use super::served_profile;
    use cuteafd_api::openai::V41Turns;

    #[test]
    fn plain_directory_is_identified_or_refused_never_assumed_original() {
        let dir = tempfile::tempdir().unwrap();
        let error = served_profile(None, dir.path()).unwrap_err().to_string();
        assert!(error.contains("--model-id"), "{error}");
        let aliased = served_profile(Some("org/served".into()), dir.path()).unwrap();
        assert_eq!((aliased.id.as_str(), aliased.v41_turns), ("org/served", V41Turns::KeepReasoning));
        // A hub path names its checkpoint; the rule follows it.
        let hub = dir.path().join("models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/abc");
        std::fs::create_dir_all(&hub).unwrap();
        let profile = served_profile(None, &hub).unwrap();
        assert_eq!((profile.id.as_str(), profile.v41_turns), ("deepseek-ai/DeepSeek-V4.1-Flash-1017", V41Turns::DropCompleted));
        // A plain directory whose own card names 1017 as base_model.
        let quant = dir.path().join("my-quant");
        std::fs::create_dir(&quant).unwrap();
        std::fs::write(quant.join("README.md"), "---\nbase_model: deepseek-ai/DeepSeek-V4.1-Flash-1017\nbase_model_relation: quantized\n---\n").unwrap();
        let profile = served_profile(Some("served".into()), &quant).unwrap();
        assert_eq!((profile.id.as_str(), profile.v41_turns), ("served", V41Turns::DropCompleted));
    }
}

#[cfg(test)]
mod prefill_capacity_tests {
    use super::prefill_capacity;

    #[test]
    fn intermediate_batches_use_covering_preallocated_capacity() {
        for (batch, expected) in [
            (80, 256),
            (81, 256),
            (256, 256),
            (257, 1024),
            (1024, 1024),
            (1025, 4096),
            (2048, 4096),
            (4096, 4096),
        ] {
            assert_eq!(prefill_capacity(batch).unwrap(), expected);
        }
        for invalid in [0, 79, 4097, u32::MAX] {
            assert!(prefill_capacity(invalid).is_err());
        }
    }
}

/// Protocol-v2 per-chunk transport diagnostics. Resolved once here so the RDMA
/// progress/poll path never reaches the process environment; the value is only
/// meaningful for a launch, so a start-time read is sufficient.
pub fn protocol_v2_timing() -> bool {
    cuteafd_transport::protocol_v2_timing_from_env()
}

/// The Spark link configuration every V4.1 transport uses (serve and its
/// GPU fixtures): the admitted endpoints' sealed frames fit it.
pub fn transport_config(timing: bool) -> TcpTransportConfig {
    TcpTransportConfig { timing, timeout: Duration::from_secs(120), max_frame_bytes: 64 * 1024 * 1024 }
}

fn spark_transport(
    peers: &[std::net::SocketAddr],
    capacity: u32,
    timing: bool,
    world: cuteafd_transport::expert::SparkWorld,
    lane: u32,
) -> Result<SparkExperts> {
    SparkExperts::new_world(world, peers, capacity, transport_config(timing), lane)
}

/// Background page-cache warm readers for `--engram-warm`.
const ENGRAM_WARM_READERS: usize = 8;

/// Finishes Spark worker admission and, when Remote Engram is active, attaches the live
/// coordinator RDMA `ENGRAM_SERVING` session (directly against each Spark's prepopulated THP
/// arena from either SparkNest bulk push or Spark-local parallel mount read), returning a typed
/// [`SparkEngramAttachOutcome`] so only confirmed zero-leak declines can ever trigger
/// `ENGRAM_PLACEMENT=auto` local fallback.
fn complete_spark_engram_admission(
    library: std::sync::Arc<NativeLibrary>,
    peers: &[std::net::SocketAddr],
    pending: crate::shared::placement::PendingSparkAdmission,
) -> crate::shared::remote_arena_session::SparkEngramAttachOutcome {
    let completed = match pending.wait_with_engram_admission() {
        Ok(completed) => completed,
        Err(err) => {
            return crate::shared::remote_arena_session::SparkEngramAttachOutcome::Fatal(err);
        }
    };
    crate::shared::remote_arena_session::SparkEngramServingSession::attach_native_outcome(
        library,
        peers,
        completed,
        cuteafd_transport::remote_arena::DEFAULT_REMOTE_ARENA_CONTROL_TIMEOUT,
    )
}

/// Applies a typed live Spark Remote Engram admission outcome against `pool` on BOTH 1x RTX
/// (`v41_native_serve.rs`) and 2x RTX (`v41_native_serve/distributed.rs`) startup paths:
///
/// - `Attached`: preserves Spark Engram session and publishes `engram-placement = spark`.
/// - `DeclinedAndReleased`:
///   - under `ENGRAM_PLACEMENT=auto`: transitions `pool` to mapped-only local (`preloaded_bytes=0`),
///     re-emits `pool.host_ledger` at fixed GPU/expert/KV grants, republishes `ResolvedSettings`
///     (`engram-placement = local`) before readiness, and returns `Ok(None)`;
///   - under explicit `ENGRAM_PLACEMENT=spark`: fails startup closed.
/// - `Fatal`: ALWAYS fails startup closed under both `auto` and `spark`.
fn resolve_live_spark_engram_outcome<
    B: cuteafd_transport::remote_arena::RemoteArenaBackend + 'static,
>(
    pool: &mut admission::Admitted,
    outcome: crate::shared::remote_arena_session::SparkEngramAttachOutcome<B>,
) -> Result<Option<crate::shared::remote_arena_session::SparkEngramServingSession<B>>> {
    use crate::shared::remote_arena_session::SparkEngramAttachOutcome;
    use cuteafd_core::remote_arena::EngramPlacementMode;

    match outcome {
        SparkEngramAttachOutcome::Inactive => {
            ensure!(
                !pool.host.spark_engram_active,
                "Spark worker admission returned Inactive Remote Engram while admission activated Spark Engram"
            );
            Ok(None)
        }
        SparkEngramAttachOutcome::Attached(session) => {
            ensure!(
                pool.host.spark_engram_active,
                "Spark worker admission attached Remote Engram session while admission kept Engram local"
            );
            if let Some(warning) = &pool.host.engram_unqualified_warning {
                warning.emit();
            }
            admission::publish_engram_placement(&pool.host.engram_decision);
            Ok(Some(session))
        }
        SparkEngramAttachOutcome::DeclinedAndReleased { reason } => {
            match pool.host.engram_placement {
                EngramPlacementMode::Auto => {
                    pool.apply_engram_auto_local_fallback(&reason)?;
                    tracing::warn!(
                        %reason,
                        preloaded_bytes = pool.host.mapped.preloaded_bytes,
                        mapped_reason = %pool.host.mapped.reason,
                        host_resident_bytes = pool.host_ledger.resident_bytes,
                        host_budget_bytes = pool.host_ledger.host_budget_bytes,
                        "ENGRAM_PLACEMENT=auto fell back to mapped-only local after confirmed all-rank Spark cleanup"
                    );
                    cuteafd_bench::context::ResolvedSettings::placement(&pool.placement).publish();
                    admission::publish_engram_placement(&pool.host.engram_decision);
                    Ok(None)
                }
                EngramPlacementMode::Spark => {
                    anyhow::bail!("ENGRAM_PLACEMENT=spark refused during live Spark startup: {reason}")
                }
                EngramPlacementMode::Local => {
                    anyhow::bail!(
                        "unexpected Spark Remote Engram decline under ENGRAM_PLACEMENT=local: {reason}"
                    )
                }
            }
        }
        SparkEngramAttachOutcome::Fatal(err) => Err(err),
    }
}

/// Enforces that a deferred Spark admission wait on a local-Engram launch (`!spark_engram_active`)
/// returned `CompletedEngramAdmission::Inactive`. If an invariant violation ever returns an active
/// Remote Engram admission (`SparkPrepopulated`), issues a best-effort `discard_prepopulated`
/// release across all resolvable Spark peers before failing closed so zero Spark Engram arenas can
/// leak (Review `#1734 Important #1`).
fn ensure_inactive_spark_engram_admission(
    peers: &[std::net::SocketAddr],
    completed: crate::shared::placement::CompletedEngramAdmission,
) -> Result<()> {
    ensure_inactive_spark_engram_admission_with(
        peers,
        completed,
        cuteafd_transport::worker_selection::peer_worker_session_id,
    )
}

fn ensure_inactive_spark_engram_admission_with(
    peers: &[std::net::SocketAddr],
    completed: crate::shared::placement::CompletedEngramAdmission,
    mut lookup_session_id: impl FnMut(std::net::SocketAddr) -> Result<Option<u64>>,
) -> Result<()> {
    use crate::shared::placement::CompletedEngramAdmission;
    match completed {
        CompletedEngramAdmission::Inactive => Ok(()),
        CompletedEngramAdmission::Declined { reason } => {
            anyhow::bail!(
                "Spark admission returned Declined Remote Engram while admission kept Engram local: {reason}"
            );
        }
        CompletedEngramAdmission::SparkPrepopulated { .. } => {
            let reason = "unexpected active Remote Engram while admission kept Engram local";
            let mut control_peers = Vec::with_capacity(peers.len());
            let mut cleanup_errors = Vec::new();
            for (rank, &addr) in peers.iter().enumerate() {
                match lookup_session_id(addr) {
                    Ok(Some(worker_session_id)) => {
                        control_peers.push(cuteafd_transport::remote_arena::SparkControlPeer {
                            rank,
                            addr,
                            worker_session_id,
                        });
                    }
                    Ok(None) => cleanup_errors.push(format!(
                        "Spark rank {rank} ({addr}) has no sealed worker_session_id"
                    )),
                    Err(err) => cleanup_errors.push(format!(
                        "Spark rank {rank} ({addr}) session lookup failed: {err:#}"
                    )),
                }
            }
            if !control_peers.is_empty() {
                if let Err(release_err) =
                    cuteafd_transport::remote_arena::release_remote_arena_peers_with_deadline(
                        &control_peers,
                        cuteafd_core::remote_arena::RemoteArenaOwner::Engram,
                        reason,
                        true,
                        cuteafd_transport::remote_arena::POST_COMMIT_RELEASE_DEADLINE,
                    )
                {
                    cleanup_errors.push(format!("release failed: {release_err}"));
                }
            }
            if cleanup_errors.is_empty() {
                anyhow::bail!(
                    "Spark admission returned active Remote Engram while admission kept Engram local"
                );
            } else {
                anyhow::bail!(
                    "Spark admission returned active Remote Engram while admission kept Engram local \
                     (best-effort Engram release incomplete: {})",
                    cleanup_errors.join("; ")
                );
            }
        }
    }
}

/// The checkpoint a launch serves, with the Engram source of an EXL3 one. The quant's own projections are not
/// loaded, so the source's must hold the same values.
fn open_catalog(args: &crate::cli::NativeServeArgs) -> Result<cuteafd_loader_placement::OfficialV41Catalog> {
    use cuteafd_loader_placement::families::deepseek_v41::v41_catalog::{drafter, exl3};
    let mut catalog = exl3::open_v41_catalog(&args.snapshot, args.engram_snapshot.as_deref())?;
    let named = drafter::Named { snapshot: args.drafter_snapshot.as_deref(), ..Default::default() };
    if let Some(snapshot) = drafter::choose(catalog.snapshot(), catalog.fitq2().is_some(), args.dspark, named)? {
        attach_drafter(&mut catalog, &snapshot)?;
    }
    args.fitq_decode.check_checkpoint(catalog.snapshot(), "deepseek_v41", catalog.trellis_codebook())?;
    anyhow::ensure!(catalog.exl3().is_none() || args.engram_placement.into_mode() != cuteafd_core::remote_arena::EngramPlacementMode::Spark,
        exl3::SPARK_ENGRAM_UNSUPPORTED);
    if let Some(source) = engram_source(&catalog) {
        exl3::check_engram_projections(catalog.selected_view().context("V4.1 EXL3 catalog has no view")?)?;
        tracing::info!(checkpoint = %args.snapshot.display(), engram_source = source.label(), "V4.1 Engram tables come from a second checkpoint");
        cuteafd_bench::context::set_resolved("engram-source", &source.label());
    }
    if let Some(warning) = cuteafd_loader_deepseek::placement::families::deepseek_v41::admission::exl3_graphs_measured_serially(
        &catalog, args.rtx_gpus as usize, args.decode_graphs) { warning.emit(); }
    Ok(catalog)
}

/// Gives a FITQ 2.0 target the drafter of `snapshot`.
fn attach_drafter(catalog: &mut cuteafd_loader_placement::OfficialV41Catalog, snapshot: &std::path::Path) -> Result<()> {
    use cuteafd_loader_placement::{families::deepseek_v41::v41_catalog::drafter, plan::checkpoint::companion::source_label};
    let drafter = drafter::open_for(catalog.config().text(), snapshot)?;
    let source = source_label(drafter.snapshot());
    // A retrained drafter is a valid choice: greedy verification keeps the target's text with any drafter.
    if let Some(name) = drafter::first_difference(catalog, &drafter)? {
        tracing::warn!(drafter = source, tensor = name,
            "this drafter differs from the one the checkpoint was quantized with; drafts may be accepted less often");
    }
    tracing::info!(checkpoint = %catalog.snapshot().display(), drafter = source, "V4.1 dSpark comes from a second checkpoint");
    cuteafd_bench::context::set_resolved("drafter-source", &source);
    catalog.attach_drafter(drafter)
}

/// The second checkpoint `catalog`'s Engram tables come from.
fn engram_source(catalog: &cuteafd_loader_placement::OfficialV41Catalog)
    -> Option<&cuteafd_loader_placement::plan::checkpoint::Companion> {
    catalog.selected_view().and_then(|view| view.companion())
}

/// The Engram pipeline both V4.1 layouts serve: host staging for
/// the prefill units and the decode lanes (admitted against host
/// memory), the admitted scale or whole-table preload (or wired Spark
/// RemoteArena `ENGRAM_SERVING` readers) and, with `--engram-warm`, a
/// background page-cache warm that starts once the API reports ready
/// (and skips preloaded tables).
fn engram_pipeline(
    lib: &NativeLibrary,
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    args: &crate::cli::NativeServeArgs,
    admitted: &admission::Admitted,
    spark_engram: Option<crate::shared::remote_arena_session::SparkEngramServingSession>,
) -> Result<cuteafd_loader_placement::EngramPipeline> {
    // Consume the single resolved ENGRAM_PLACEMENT decision from admission (`HostFacts`) so
    // admission accounting and pipeline placement can never disagree.
    let decision = admitted.host.engram_decision.clone();
    let map = cuteafd_loader_io::EngramTokenMap::from_file(&args.snapshot.join("tokenizer.json"))?;
    let reader_factory =
        spark_engram.map(|session| session.into_reader_factory(admitted.host.engram_shape));
    // SAFETY: the checkpoint remains immutable for all mapping lifetimes.
    let mut pipeline = unsafe { cuteafd_loader_placement::EngramPipeline::new_admitted_with_placement(
        lib,
        catalog,
        map,
        admitted.host.engram_shape,
        admitted.host.mapped.clone(),
        decision,
        reader_factory,
    )? };
    cuteafd_bench::context::set_mapped_placement(pipeline.placement().clone());
    if args.engram_warm {
        pipeline.start_warm(ENGRAM_WARM_READERS, || cuteafd_bench::context::readiness_s().is_some())?;
    }
    Ok(pipeline)
}

fn require_planned_peer(probe: Result<()>, restore: Result<()>) -> Result<()> {
    let probe = match (probe, restore) {
        (Err(probe), Err(restore)) => Err(probe.context(format!("restoring device 0 also failed: {restore:#}"))),
        (Err(probe), Ok(())) => Err(probe),
        (Ok(()), restore) => restore.context("restoring device 0 after P2P probe"),
    };
    probe.context("V4.1 planned two-RTX layout requires bidirectional P2P between devices 0 and 1; refusing single-GPU fallback")
}

#[cfg(test)]
mod planned_peer_tests {
    #[test]
    fn peer_failure_preserves_plan_and_probe_reason() {
        super::require_planned_peer(Ok(()), Ok(())).unwrap();
        for restore in [Ok(()), Err(anyhow::anyhow!("restore failed"))] {
            let both_failed = restore.is_err();
            let error = super::require_planned_peer(Err(anyhow::anyhow!("device 1 cannot access device 0")), restore).unwrap_err();
            let message = format!("{error:#}");
            assert!(message.contains("refusing single-GPU fallback"));
            assert_eq!(error.root_cause().to_string(), "device 1 cannot access device 0");
            assert_eq!(message.contains("restore failed"), both_failed);
        }
        let error = super::require_planned_peer(Ok(()), Err(anyhow::anyhow!("restore failed"))).unwrap_err();
        assert!(format!("{error:#}").contains("restoring device 0 after P2P probe"));
    }
}

enum Work<'r> {
    Serve { receive: mpsc::Receiver<NativeRequest>, ready: &'r mut Option<oneshot::Sender<Readiness>>, stats: Stats },
    CheckMap(super::v41_golden::MapCheck),
}

/// Use the serving worker's owners directly. A queue of probes cannot keep
/// its map pinned across two requests. Return the worker's own result on join.
pub(super) fn check_map(mut args: crate::cli::NativeServeArgs, check: super::v41_golden::MapCheck) -> Result<()> {
    normalize_serving(&mut args)?;
    std::thread::Builder::new().name("v41-map-golden".into())
        .spawn(move || run_worker(args, Work::CheckMap(check)))?
        .join().map_err(|_| anyhow::anyhow!("V4.1 map check worker panicked"))?
}

fn worker(args: crate::cli::NativeServeArgs, receive: mpsc::Receiver<NativeRequest>,
    ready: &mut Option<oneshot::Sender<Readiness>>, stats: Stats) -> Result<()> {
    run_worker(args, Work::Serve { receive, ready, stats })
}

fn run_worker(mut args: crate::cli::NativeServeArgs, work: Work<'_>) -> Result<()> {
    cuteafd_bench::context::set_resolved("prefill-scoring", "streamed");
    ensure!(!args.tp2_dspark_experts || (args.rtx_gpus==2 && args.dspark),
        "--tp2-dspark-experts requires --rtx-gpus 2 and --dspark");
    ensure!(!args.tp2_output_projection || args.rtx_gpus==2,"--tp2-output-projection requires --rtx-gpus 2");
    ensure!(!args.tp2_query_projection || args.rtx_gpus==2,"--tp2-query-projection requires --rtx-gpus 2");
    ensure!(!args.tp2_attention || args.rtx_gpus==2,"--tp2-attention requires --rtx-gpus 2");
    if args.rtx_gpus == 2 {
        let Work::Serve { receive, ready, stats } = work else { anyhow::bail!("--map-lossless requires one RTX"); };
        // Probe before the distributed loader reserves either device's weights.
        // SAFETY: the configured native library is trusted and remains live for the probe.
        let library = unsafe {
            NativeLibrary::load_for_experts(&args.native_lib, cuteafd_core::ExpertGeometry::DEEPSEEK_V41)
        }?;
        let probe = if std::env::var("CUTEAFD_P2P_PROBE").is_ok_and(|v| v == "unavailable") {
            Err(anyhow::anyhow!("P2P probe forced unavailable"))
        } else {
            crate::shared::memory::device::Device { library: &library, id: 0 }
                .run(|| library.cuda_enable_peer(1))
                .and_then(|()| crate::shared::memory::device::Device { library: &library, id: 1 }
                    .run(|| library.cuda_enable_peer(0)))
        };
        // Restore the home device even when a directional probe fails.
        let restore = library.cuda_set_device(0);
        require_planned_peer(probe, restore)?;
        return distributed::worker(args, receive, ready, stats);
    }
    // SAFETY: the configured library remains owned by this worker until all CUDA work drains.
    let lib = std::sync::Arc::new(unsafe {
        NativeLibrary::load_for_experts(&args.native_lib, cuteafd_core::ExpertGeometry::DEEPSEEK_V41)?
    });
    let (_, device_total) = lib.cuda_memory_info()?;
    admission::startup_phase(&lib, "v41/context", device_total)?;
    // Local expert waves need an exported AOT capacity; every other row
    // buffer follows the live prefill chunk (as the dual-RTX path does: the
    // FP8 plans keep their full scratch). 2048-row chunks: ~9 GiB less.
    let aot_capacity = prefill_capacity(args.prefill_batch_tokens)?;
    let capacity = cuteafd_core::coordinator_programs::v41_live_rows(args.prefill_batch_tokens)
        .context("invalid V4.1 prefill batch")?;
    let rows = capacity as usize;
    // Live requests capture decode shapes and the full prefill chunk only.
    let decode_rows = args.resolved_decode_rows();
    super::graph_policy::set_prefill_rows(args.prefill_batch_tokens)?;
    super::graph_policy::set_decode_rows(decode_rows)?;
    let mut catalog = open_catalog(&args)?;
    cuteafd_bench::context::set_family(catalog.config().family_id());
    let bundled = args.dspark && catalog.external_drafter().is_none();
    cuteafd_loader_plan::plan::expert_catalog::select_catalog_draft_with_family(&mut catalog, &cuteafd_loader_deepseek::plan::families::deepseek::DEEPSEEK_V41, cuteafd_loader_plan::plan::spec::DraftOwnership::selected("deepseek_v41",
        if bundled { "dspark" } else { "off" }))?;

    // The resolved decode lanes (one or two) at decode width, and `slots`
    // prefill slots on one shared storage set (PLAN "Prefill contract").
    let lanes = args.resolved_decode_lanes();
    let admitted = AdmittedPrefill::resolve(&args)?;
    ensure!(admitted.unit_cap == capacity as usize, "V4.1 prefill unit cap {} differs from the live rows {capacity}",
        admitted.unit_cap);
    let slots = admitted.waves;
    let programs = super::v41_trellis_core::open_programs_if_exl3(&lib, &catalog)?;
    let mut modules = fitq2_rtx::Modules::default();
    admission::startup_phase(&lib, "v41/before native preload", device_total)?;
    let preweight = admission::prepare_preweight(&lib, &catalog, &args)?;
    let inventory = crate::shared::inventory::RuntimeInventory::measure(&lib, &[lib.cuda_get_device()?], crate::shared::inventory::InventoryPhase::PreWeight, |gpu| {
        admission::preload(&lib, capacity, 1, &catalog)?;
        modules = fitq2_rtx::Modules::preload(crate::shared::memory::device::Device { library: &lib, id: gpu },
            programs.as_ref(), &catalog, &args, &preweight, capacity, slots)?;
        // This measured window loads every runtime-registered native module
        // (#1554, #1600), so first-use module growth in a decode lane, a
        // prefill slot or the drafter is never an untracked post-baseline
        // owner. Its free-memory delta is the measured module half of the
        // predicted runtime base.
        Ok(())
    })?;
    admission::startup_phase(&lib, "v41/after native preload", device_total)?;
    let preweight_context = inventory.gpus.iter().map(|gpu| gpu.context_bytes).collect::<Vec<_>>();
    let mut pool = admission::admit_startup(&lib, &catalog, &args, &preweight_context, preweight)?;
    // Release any preloaded FITQ 2.0 expert modules that admission did not adopt (for example,
    // decode modules preloaded for `EXPERT_SWAP_BOUNDARY=static|on` with `RTX_EXPERT_LAYERS=0`
    // after falling back to whole-layer `off` placement, or prefill modules when `onboard_layers == 0`).
    let keep_prefill = pool.placement.onboard_layers > 0;
    let keep_decode = keep_prefill || pool.partial_expert_cache.is_some();
    modules.retain_admitted(keep_prefill, keep_decode);
    args.max_context_tokens = pool.served_context;
    cuteafd_bench::context::set_resolved("max-context-tokens", &args.max_context_tokens.to_string());
    cuteafd_bench::context::ResolvedSettings::placement(&pool.placement).publish();
    admission::publish_host_cache_placement(&pool.host_cache_decision);
    admission::publish_engram_placement(&pool.host.engram_decision);
    cuteafd_bench::context::set_resolved("kv-pool-size", &pool.global_bytes.to_string());
    let usage = expert_usage(&lib, &args, pool.expert_usage.as_ref())?;
    let remote_layers = admission::spark_expert_layers(&catalog, pool.placement.onboard_layers);
    let remote_experts = !remote_layers.is_empty();
    let expert_world = if remote_experts { args.peers.len() } else { 0 };
    let spark_world = if remote_experts {
        let world = crate::shared::spark_topology::world(expert_world)?;
        crate::shared::spark_topology::require_world(world, &catalog, &remote_layers.collect::<Vec<_>>())?;
        lib.v41_compact_reducer()?.require_rank_count(world.topology().world_size() as u32)?;
        Some(world)
    } else { None };
    let start = Instant::now();
    admission::startup_phase(&lib, "v41/startup", device_total)?;
    use crate::shared::experts::rtx::{dense, push::PushPolicy};
    let push_policy = PushPolicy::for_snapshot(&args.snapshot)?;
    push_policy.plan(|| {
        use crate::families::deepseek_v41::v41_tensors::{head_mode, Fp8Head};
        ensure!(head_mode(&catalog) != Fp8Head::Draft,
            "V4.1 required push does not support Draft vocabulary mode");
        Ok(())
    })?;
    let embedding = admission::embedding_placement(args.embedding_placement, device_total);
    let head = super::v41_tensors::head_mode(&catalog);
    let target_arenas = super::weight_layout::TargetArenas::new(&lib,
        super::weight_layout::target_layout(&catalog, None,
            embedding == crate::shared::memory::EmbedPlacement::Gpu, head, false, false)?, head)?;
    let arena = Some(target_arenas.get(lib.cuda_get_device()?)?);
    let recorder = dense::Recorder::start(push_policy == PushPolicy::Required)?;
    let weights = BackboneLaneWeights::load_in_with_programs(
        &lib, &catalog, 16 << 20, None, false, false, Some(&target_arenas), programs.as_ref(),
    )?;
    weights.check_expert_rows(crate::families::deepseek_v41::v41_experts::routed_format(&catalog))?;
    let producers = CacheProducerWeights::load_in_with_programs(
        &lib, &catalog, 16 << 20, None, Some(&target_arenas), programs.as_ref(),
    )?;
    let index_weights = IndexLaneWeights::load_in_with_programs(
        &lib, &catalog, 16 << 20, None, Some(&target_arenas), programs.as_ref(),
    )?;
    let table = NativeRtxTensors::load_embedding_in(&lib, &catalog, embedding, arena)?;
    eprintln!(
        "native target backbone/index/embedding weights loaded in {:.3}s",
        start.elapsed().as_secs_f64()
    );
    admission::startup_phase(&lib, "v41/weights:backbone,cache-producers,index,embedding", device_total)?;
    let attention_plan = attention_plan(&args)?;
    let pipeline = if !pool.host.spark_engram_active {
        Some(engram_pipeline(&lib, &catalog, &args, &pool, None)?)
    } else {
        None
    };
    let engram_weights = [0, 1]
        .map(|i| EngramLayerWeights::load_in_with_programs(&lib, &catalog, i, 256 * 1024 * 1024, 16 * 1024 * 1024, arena, programs.as_ref()))
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
    let vocabulary = VocabularyHead::load_in_with_programs(
        &lib, &catalog, VocabularyHead::plan(&catalog)?, 16 << 20, arena, programs.as_ref(),
    )?;
    let head_weights = TargetHeadWeights::load_in(
        &lib, &catalog, TargetHeadWeights::device_bytes(&catalog)?, 16 << 20, arena,
    )?;
    let mut records = recorder.map(|recorder| recorder.finish());
    super::weight_layout::probe_weights(&lib, &[lib.cuda_get_device()?], "v41/weights-loaded", |inventory| {
        weights.inventory(inventory)?;
        producers.inventory(inventory)?;
        index_weights.inventory(inventory)?;
        table.inventory(inventory)?;
        for weights in &engram_weights { weights.inventory(inventory)?; }
        vocabulary.inventory(inventory)?;
        head_weights.inventory(inventory)
    })?;
    admission::startup_phase(&lib, "v41/weights:head", device_total)?;
    use crate::families::deepseek_v41::v41_target_pass::TargetTapWave;
    let decode_rows_usize = decode_rows as usize;
    let decode_head = || head_weights.wave(&vocabulary, decode_rows_usize,
        TargetHeadWave::device_bytes(decode_rows_usize)?);
    let prefill_head = |slot| head_weights.slot_wave(&vocabulary, cuteafd_core::V41_VERIFY_ROWS,
        TargetHeadWave::device_bytes(cuteafd_core::V41_VERIFY_ROWS)?, slot);
    // A decode lane: every owner private at decode width.
    // Each component under its own ledger scope (the plan == runtime check
    // names the one that differs).
    let make_decode_pass = || TargetPass::new(
        admission::scoped(DECODE_LANES_SCOPE, "embedding", || TargetEmbeddingWave::new(&lib, &table, decode_rows_usize,
            TargetEmbeddingWave::device_bytes(decode_rows_usize)?))?,
        admission::scoped(DECODE_LANES_SCOPE, "backbone", || BackboneLane::new(&weights, decode_rows,
            BackboneLane::workspace_bytes_for(&weights, decode_rows, 0)?.into_iter().sum()))?,
        admission::scoped(DECODE_LANES_SCOPE, "index", || IndexLane::new(&index_weights, decode_rows,
            IndexLane::workspace_bytes_for(&index_weights, decode_rows, None)?.into_iter().sum()))?,
        admission::scoped(DECODE_LANES_SCOPE, "cache producers", || BackboneExecution::new(&producers, decode_rows,
            BackboneExecution::workspace_bytes_for(&producers, decode_rows)?))?,
        admission::scoped(DECODE_LANES_SCOPE, "engram rows", || EngramDeviceRows::new(&lib, decode_rows_usize,
            EngramDeviceRows::device_bytes(decode_rows_usize)?))?,
        admission::scoped(DECODE_LANES_SCOPE, "engram gates", || Ok([
            EngramGate::new(&engram_weights[0], decode_rows_usize, 1024 * 1024 * 1024)?,
            EngramGate::new(&engram_weights[1], decode_rows_usize, 1024 * 1024 * 1024)?]))?,
        Some(admission::scoped(DECODE_LANES_SCOPE, "target head", decode_head)?),
        admission::scoped(DECODE_LANES_SCOPE, "target taps", || TargetTapWave::new(&lib, decode_rows_usize,
            TargetTapWave::device_bytes(decode_rows_usize)?))?,
        Duration::from_secs(120),
    );
    let mut pass = make_decode_pass()?;
    let mut second = (lanes > 1).then(make_decode_pass).transpose()?;
    pass.install_expert_usage(usage.clone());
    if let Some(second) = &mut second { second.install_expert_usage(usage.clone()); }
    admission::startup_phase(&lib, "v41/workspace:decode-lanes", device_total)?;
    // The prefill slots: one storage set (row planes at the reserve, scratch
    // at the unit), each slot's host objects on it (`shared::memory::row_window`).
    let reserve = admitted.reserve_rows();
    let prefill_reserve = reserve as u64;
    let readers = [lib.cuda_get_device()?];
    let p = PREFILL_SLOTS_SCOPE;
    let slot_storage = SlotStorage {
        lane: admission::scoped(p, "lane", || crate::families::deepseek_v41::v41_backbone_lane::LaneStorage::new(
            &weights, prefill_reserve as u32, capacity, &readers))?,
        index: admission::scoped(p, "index", || IndexLane::storage(&index_weights, prefill_reserve as u32, capacity, &readers))?,
        producers: admission::scoped(p, "cache producers", || crate::families::deepseek_v41::v41_backbone_execution::ProducerStorage::new_for(
            &producers, reserve, rows))?,
        embedding: admission::scoped(p, "embedding", || TargetEmbeddingWave::storage(&lib, reserve, rows))?,
        upload: admission::scoped(p, "engram rows", || EngramDeviceRows::storage(&lib, reserve, rows))?,
        gates: admission::scoped(p, "engram gates", || Ok([
            EngramGate::storage_for(&engram_weights[0], reserve, rows, super::v41_core_matrix::Step::Prefill)?,
            EngramGate::storage_for(&engram_weights[1], reserve, rows, super::v41_core_matrix::Step::Prefill)?,
        ]))?,
        taps: admission::scoped(p, "target taps", || TargetTapWave::storage(&lib, reserve, rows))?,
    };
    let mut slot_passes = (0..slots).map(|slot| TargetPass::new(
        TargetEmbeddingWave::on_storage(&lib, &table, slot_storage.embedding.clone())?,
        BackboneLane::on_storage(&weights, slot_storage.lane.clone())?,
        IndexLane::on_storage(&index_weights, slot_storage.index.clone())?,
        // Each slot's window batch table at the unit (charged with the producers).
        admission::scoped(p, "cache producers", || BackboneExecution::on_storage(&producers, slot_storage.producers.clone()))?,
        EngramDeviceRows::on_storage(slot_storage.upload.clone())?,
        [EngramGate::on_storage(&engram_weights[0], slot_storage.gates[0].clone())?,
         EngramGate::on_storage(&engram_weights[1], slot_storage.gates[1].clone())?],
        admission::scoped(p, "target heads", || prefill_head(slot))?,
        TargetTapWave::on_storage(slot_storage.taps.clone())?,
        Duration::from_secs(120),
    )).collect::<Result<Vec<_>>>()?;
    for pass in &mut slot_passes { pass.install_expert_usage(usage.clone()); }
    // The slots hold their components' storage; the set itself is no owner.
    drop(slot_storage);
    let packed_suffix = admission::scoped(p, "encoder suffix", ||
        slot_passes[0].new_packed_storage(&lib, capacity as usize, args.concurrency as usize))?;
    let prompt_suffixes = admission::scoped(p, "encoder suffix", || (0..args.concurrency)
        .map(|_| slot_passes[0].new_prompt_storage(&lib)).collect::<Result<Vec<_>>>())?;
    // Plan == runtime (WP6): the slot set and decode lanes are exactly the
    // planner's charges, nothing retained beyond them.
    admission::verify_target_charges(&lib, &catalog, &args, &[lib.cuda_get_device()?], decode_rows, lanes, reserve as u64,
        capacity, slots)?;
    admission::startup_phase(&lib, "v41/workspace:prefill-slots", device_total)?;
    let protocol_v2_timing = protocol_v2_timing();
    // Every Spark world reserves its exact physical rank plane count.
    // Each decode lane's link at its own width (P3); the prefill link below at the unit.
    let lane_set = crate::shared::serve::lanes::LaneSet::default();
    let decode_transport = |lane: crate::shared::serve::lanes::LaneLease<'_>| match spark_world {
        Some(world) => NativeTp4Wave::new(&lib, spark_transport(&args.peers, decode_rows,
            protocol_v2_timing, world, u32::try_from(lane.index())?)?,
            NativeTp4Wave::device_bytes_for(decode_rows, expert_world)?),
        None => NativeTp4Wave::unlinked(&lib, decode_rows),
    };
    let mut transport = decode_transport(lane_set.lease(0))?;
    let mut second_transport = (lanes > 1).then(|| decode_transport(lane_set.lease(1))).transpose()?;
    admission::startup_phase(&lib, "v41/transport", device_total)?;
    // The one prefill link (endpoint after the lanes'), one return slot per
    // prefill slot, held by slot 0's FFN owner; the other slots' units send
    // on it too.
    let mut prefill_link = spark_world.map(|world| crate::families::deepseek_v41::v41_experts::coordinator::V41Link::prefill(&lib,
        spark_transport(&args.peers, capacity, protocol_v2_timing, world, 2)?, slots, capacity)).transpose()?;
    let slot_transports = (0..slots).map(|slot| match slot {
        0 if remote_experts => NativeTp4Wave::with_link(&lib, prefill_link.take().context("prefill link")?),
        _ => NativeTp4Wave::unlinked(&lib, capacity),
    }).collect::<Result<Vec<_>>>()?;
    let mut prefill_slots = prefill_target::PrefillSlots { packed_suffix, prompt_suffixes,
        slots: slot_passes.drain(..).zip(slot_transports).collect() };
    admission::startup_phase(&lib, "v41/transport", device_total)?;
    pass.install_attention_plan(attention_plan)?;
    if let Some(second) = &mut second { second.install_attention_plan(attention_plan)?; }
    for (slot, _) in &mut prefill_slots.slots { slot.install_attention_plan(attention_plan)?; }
    // L2 prefetch serves decode/verify steps only: the decode lanes.
    if let Some(budget) = args.l2.budget(&lib, crate::shared::l2_prefetch::OTHER_DEFAULT)? {
        pass.enable_l2_prefetch(budget)?;
        if let Some(second) = &mut second { second.enable_l2_prefetch(budget)?; }
    }
    let load_draft = || crate::families::deepseek_v41::v41_experts::dspark::DsparkWeights::load_serving_with_programs(
        &lib,
        catalog.draft(),
        capacity,
        args.concurrency,
        lanes,
        32 * 1024 * 1024 * 1024,
        16 * 1024 * 1024,
        cuteafd_core::MAX_DSPARK_PROPOSALS,
        programs.as_ref(),
    );
    let draft_weights = if let Some(drafter) = catalog.external_drafter() {
        // A checkpoint of its own loads by its own snapshot's route: pushed as one group, or through the mount.
        let device = crate::shared::memory::device::Device { library: &lib, id: lib.cuda_get_device()? };
        Some(crate::shared::experts::rtx::push::load_alone(drafter.snapshot(), &[device], load_draft)?)
    } else {
        let recorder = dense::Recorder::start(records.is_some())?;
        let weights = args.dspark.then(load_draft).transpose()?;
        if let (Some(records), Some(recorder)) = (records.as_mut(), recorder) { records.extend(recorder.finish()); }
        weights
    };
    let mut draft = draft_weights
        .as_ref()
        .map(|weights| DraftRuntime::with_requests(&lib, weights, &table, &vocabulary, capacity, decode_rows, args.concurrency, lanes))
        .transpose()?;
    if let Some(draft) = &mut draft {
        draft.set_length(args.draft_length)?;
    }
    attention_plan.validate_loaded(draft.as_ref().map(|draft| draft.attention_drafts()))?;
    tracing::info!(plan_rows=attention_plan.rows(), capacity=attention_plan.capacity_rows(),
        "V4.1 fixed BF16 AOT compressed/native FP32 window attention plan");
    admission::startup_phase(&lib, "v41/drafter", device_total)?;
    // A local tower records on its owner thread and joins the coordinator group.
    let (mut vision, vision_push) = crate::families::deepseek_v41::v41_vision_encoder::Encoder::load_pushed(
        &args, &catalog, records.is_some())?;
    if let Some(records) = records.as_mut() { records.extend(vision_push.records()); }
    // Reserve both retention banks plus one in-flight snapshot per lane. These
    // allocations are counted before choosing KV capacity and local expert layers.
    ensure!(args.resolved_prefix_entries() <= 128, "invalid retained-turn limit");
    admission::startup_phase(&lib, "v41/vision", device_total)?;
    let snapshot_slots = pool.prefix_mark_slots;
    let prefix_arenas = prefix::Arenas::new(
        crate::shared::memory::device::Device { library: &lib, id: lib.cuda_get_device()? },
        draft.as_ref().map(|d| d.mark_device()), snapshot_slots)?.with_engram_source(engram_source(&catalog));
    let snapshot_bytes = prefix::Arenas::device_bytes(snapshot_slots, draft.is_some())?;
    tracing::info!(snapshot_slots, snapshot_bytes, "snapshot arenas reserved before serving");
    admission::startup_phase(&lib, "v41/prefix-snapshots", device_total)?;
    // Verify native expert geometry against the pre-weight admission.
    // Slot packages bind live rows and select their own covering exports.
    let aot_capacity = if catalog.fitq2().is_some() { capacity } else { aot_capacity };
    let local_workspace = admission::local_workspace(&lib, &catalog, &args, aot_capacity)?;
    if local_workspace > 0 {
        admission::verify_expert_charges(&catalog, &args.native_lib, u32::try_from(lib.sm_count()?)?, 1, capacity,
            slots, reserve as u64, decode_rows, lanes,
            crate::families::deepseek_v41::v41_experts::launch_prefill(&args, &catalog, args.fitq_prefill)?,
            crate::families::deepseek_v41::v41_core_matrix::fitq_decode(), local_workspace)?;
    }
    pass.bind_execution_plan(&pool.placement)?;
    if let Some(second) = &mut second { second.bind_execution_plan(&pool.placement)?; }
    for (slot, _) in &mut prefill_slots.slots { slot.bind_execution_plan(&pool.placement)?; }
    tracing::info!(source_pages=?pool.pages,global_bytes=pool.global_bytes,cache_bytes=?pool.cache_bytes,
        pool_tokens=pool.placement.pool_tokens,local_layers=pool.placement.onboard_layers,
        reservation_bytes=?pool.reservation_bytes,
        "shared V4.1 cache and expert admission");
    let local_layers = pool.placement.onboard_layers;
    let has_partial = pool.partial_expert_cache.is_some();
    cuteafd_bench::context::set_rtx_expert_layers(pool.placement.onboard_layers);
    use crate::families::deepseek_v41::v41_experts::{ExpertLayer, ExpertWeights, local::LocalExpertWave};
    let exl3 = crate::families::deepseek_v41::v41_experts::routed_package(lib.artifact_root(), &catalog, 1)?;
    let routed = crate::families::deepseek_v41::v41_experts::publish_programs(&args, &catalog)?;
    // FITQ uses the selected rank arena below, without a legacy per-layer load.
    let legacy_layers = if catalog.fitq2().is_some() { 0 } else { local_layers };
    let budgets = (0..legacy_layers).map(|layer| {
        let layer = ExpertLayer::BackboneFull { layer };
        if exl3.is_some() { crate::shared::experts::exl3::Exl3Weights::plan(&catalog, layer) }
            else { ExpertWeights::plan(&lib, &catalog, layer) }
    }).collect::<Result<Vec<_>>>()?;
    let selected = budgets.iter().enumerate().map(|(layer, budget)|
        (ExpertLayer::BackboneFull { layer }, budget.resident_bytes)).collect::<Vec<_>>();
    let resident_bytes = selected.iter().try_fold(0usize, |sum, (_, bytes)| sum.checked_add(*bytes))
        .context("V4.1 local expert resident bytes overflow")?;
    let decode_expert_capacity = if catalog.fitq2().is_some() { decode_rows } else { decode_expert_capacity(decode_rows, routed.decode)? };
    let lane_bytes = |rows: u32| match &exl3 {
        Some(package) => LocalExpertWave::exl3_device_bytes(package, rows, routed),
        None => LocalExpertWave::device_bytes_for(&lib, rows, catalog.nvfp4().is_some()),
    };
    let (per_slot, per_decode) = if has_partial {
        let slot_b = if local_layers > 0 { lane_bytes(aot_capacity)? } else { 0 };
        (slot_b, lane_bytes(decode_expert_capacity)?)
    } else if local_layers > 0 {
        (lane_bytes(aot_capacity)?, lane_bytes(decode_expert_capacity)?)
    } else {
        (0, 0)
    };
    let admitted_experts = pool.placement.expert_ranges[0];
    let lanes_bytes = per_slot * slots + per_decode * usize::from(lanes);
    let weights_budget = usize::try_from(admitted_experts.peak_bytes)?
        .checked_sub(lanes_bytes).context("V4.1 local lanes exceed their admission")?;
    let fitq = if let Some(cache) = pool.partial_expert_cache.as_ref() {
        Some(fitq2_rtx::Cards::check_partial(
            &catalog,
            exl3.as_deref().context("missing FITQ package")?,
            lib.cuda_get_device()?,
            cache,
            routed,
        )?)
    } else if catalog.fitq2().is_some() && local_layers > 0 {
        Some(fitq2_rtx::Cards::check(&catalog, exl3.as_deref().context("missing FITQ package")?,
            [lib.cuda_get_device()?], local_layers, aot_capacity, [weights_budget], routed)?)
    } else { None };
    let expected = fitq.as_ref().map_or(resident_bytes, |cards| cards.whole_bytes())
        + budgets.iter().map(|b| b.device_staging_bytes).max().unwrap_or(0);
    ensure!(expected <= weights_budget, "runtime local owners exceed shared admission");
    // Legacy EXL3 remains mounted. FITQ joins the dense group as a separate set.
    let (push_selected, push_resident) = if exl3.is_some() { (&[][..], 0) } else { (&selected[..], resident_bytes) };
    let online_export_per_rank_bytes = pool
        .partial_expert_cache
        .as_ref()
        .and_then(|c| c.online.as_ref())
        .map_or(0, |o| {
            o.sizing
                .spark_export_arena_bytes
                .saturating_add(o.sizing.spark_export_reg_bytes)
        });
    let spark_plan = admission::plan_sparks_with_export(
        &args,
        &catalog,
        local_layers,
        capacity,
        pool.host.spark_engram_active,
        pool.spark_host_cache_active(),
        online_export_per_rank_bytes,
    )?;
    let coordinator = push_policy.plan(|| {
        ensure!(
            spark_plan
                .as_ref()
                .is_none_or(|spark| !remote_experts || spark.coordinator_pushes()),
            "V4.1 Spark admission did not select required push"
        );
        coordinator_push::plan_whole(&args.snapshot, &catalog,
            crate::shared::memory::device::Device { library: &lib, id: lib.cuda_get_device()? },
            records.as_ref().context("V4.1 required dense push records")?, push_selected, expert_world,
            fitq.as_ref().map(|cards| cards.pushed()).transpose()?)
    })?;
    let (coordinator, ranks) = match coordinator {
        Some((planned, ranks)) => (Some(planned), ranks),
        None => (None, None),
    };
    let mut spark_admission = spark_plan.map(|plan| plan.start_with(&args.peers, ranks)).transpose()?;
    let received = coordinator.map(|planned| planned.receive(
        crate::shared::memory::device::Device { library: &lib, id: lib.cuda_get_device()? }, &catalog)).transpose()?;
    let (mut pushed, fitq_pushed) = if fitq.is_some() { (None, received.map(|owner| [owner])) }
        else { (received.map(|owner| owner.whole_native(push_selected, push_resident)).transpose()?, None) };
    vocabulary.finish_push()?;
    // Owners serve only after the whole group (vision weights included) committed.
    vision_push.commit()?;
    drop(records);
    if let Some(draft) = draft_weights.as_ref() { draft.release_raw_scales(); }
    // The solve priced the pool from the sample taken before any weight,
    // workspace or exchange owner existed. The device now holds them: charge
    // what it holds beyond the plan's owners and re-fit the pool to the
    // budgets (#1634) before the pool's own pages exist.
    // Include the persistent expert scratch and output allocations in the pre-pool ledger.
    if has_partial || args.rtx_expert_layers != admission::LocalLayers::Count(0) {
        let local_started = Instant::now();
        tracing::info!(layers=local_layers, partial=has_partial, peak_bytes=admitted_experts.peak_bytes, "shared RTX expert placement");
        if let Some(package) = exl3.as_ref().filter(|_| has_partial || local_layers > 0) {
            let device = crate::shared::memory::device::Device { library: &lib, id: lib.cuda_get_device()? };
            let weights = if let Some(cards) = fitq {
                let [weights] = cards.load([device], fitq_pushed)?;
                weights
            } else {
                LocalExpertWave::load_exl3_weights(device, &catalog, package, local_layers, aot_capacity,
                    weights_budget, routed)?
            };
            if local_layers > 0 {
                let whole_pinned: std::collections::BTreeSet<usize> = (0..local_layers).collect();
                for (_, slot_transport) in &mut prefill_slots.slots {
                    slot_transport.install_local(LocalExpertWave::new_exl3(&weights, package, aot_capacity, per_slot,
                        modules.prefill()?)?)?;
                    if has_partial {
                        slot_transport.set_whole_pinned_layers(whole_pinned.clone())?;
                    }
                }
            }
            for decode_transport in std::iter::once(&mut transport).chain(second_transport.as_mut()) {
                decode_transport.install_local(LocalExpertWave::new_exl3(&weights, package, decode_expert_capacity, per_decode,
                    modules.decode()?)?)?;
            }
        } else if local_layers > 0 {
            let loaded = match pushed.take() {
                Some(weights) => weights,
                None => {
                    let device = crate::shared::memory::device::Device { library: &lib, id: lib.cuda_get_device()? };
                    let selections = selected.iter().map(|(layer, _)| *layer).collect::<Vec<_>>();
                    let layout = ExpertWeights::arena_layout(device, &catalog, selections.iter().copied())?;
                    crate::shared::experts::weight_layout::admit(&layout,
                        budgets.iter().map(|b| b.device_staging_bytes).max().unwrap_or(0),
                        per_slot * slots + per_decode * usize::from(lanes), usize::try_from(admitted_experts.peak_bytes)?)?;
                    let arena = ExpertWeights::arena(device, &catalog, selections.iter().copied())?;
                    selections.into_iter().enumerate().map(|(index, layer)| ExpertWeights::load_into(
                        &lib, &catalog, layer, budgets[index].peak_device_bytes()?, &arena))
                        .collect::<Result<Vec<_>>>()?
                },
            };
            let weights = std::rc::Rc::new(loaded);
            for (_, transport) in &mut prefill_slots.slots {
                transport.install_local(LocalExpertWave::new(&lib, weights.clone(), aot_capacity, per_slot)?)?;
            }
            for transport in std::iter::once(&mut transport).chain(second_transport.as_mut()) {
                transport.install_local(LocalExpertWave::new(&lib, weights.clone(), decode_expert_capacity, per_decode)?)?;
            }
        }
        tracing::info!(layers=local_layers, elapsed_ms=local_started.elapsed().as_millis(),
            "local RTX experts ready");
    }
    drop(modules);
    admission::startup_phase(&lib, "v41/local-experts", device_total)?;
    let (context, staged_prefix) = admission::adopt_measured_pool(
        &lib, &args, &mut pool, draft.is_some(), admission::SparkBootstrap::Pending)?;
    args.max_context_tokens = context;
    cuteafd_bench::context::set_resolved("max-context-tokens", &args.max_context_tokens.to_string());
    cuteafd_bench::context::set_resolved("kv-pool-size", &pool.global_bytes.to_string());
    cuteafd_bench::context::ResolvedSettings::placement(&pool.placement).publish();
    admission::publish_host_cache_placement(&pool.host_cache_decision);
    admission::publish_engram_placement(&pool.host.engram_decision);
    let mut spark_engram_session = if pool.host.spark_engram_active {
        if let Some(pending) = spark_admission.take() {
            let outcome = complete_spark_engram_admission(
                std::sync::Arc::clone(&lib),
                &args.peers,
                pending,
            );
            resolve_live_spark_engram_outcome(&mut pool, outcome)?
        } else {
            None
        }
    } else {
        None
    };
    let shared_remote_ctx = spark_engram_session
        .as_ref()
        .and_then(|session| session.shared_context());
    let pipeline = match pipeline {
        Some(pipeline) => pipeline,
        None => engram_pipeline(&lib, &catalog, &args, &pool, spark_engram_session.take())?,
    };
    let dmabuf_kv = pool.spark_host_cache_active();
    let kv_budget = pool.kv_device_budgets()?[0];
    let mut requests = Requests::new_with_dmabuf(
        &lib,
        pipeline,
        args.concurrency as usize,
        pool.pages,
        kv_budget,
        dmabuf_kv,
    )?;
    admission::startup_phase(&lib, "v41/kv", device_total)?;
    requests.use_engine_pages()?;
    admission::startup_phase(&lib, "v41/kv-prefix-install", device_total)?;
    if let Some(pending) = spark_admission {
        // When `pool.host.spark_engram_active` is true, `spark_admission` was already consumed
        // before `engram_pipeline` above; any remaining handle here completes Spark routed-expert
        // and/or Spark HostCache admission only (no Remote Engram attach).
        ensure!(
            !pool.host.spark_engram_active,
            "Spark admission still pending while Spark Engram is active"
        );
        let completed = pending.wait_with_engram_admission()?;
        ensure_inactive_spark_engram_admission(&args.peers, completed)?;
    }
    if let Some(cache) = pool.partial_expert_cache.as_ref() {
        let device = crate::shared::memory::device::Device {
            library: &lib,
            id: lib.cuda_get_device()?,
        };
        let weights_owner = transport.local_immutable_exl3_weights()?;
        let partial = crate::shared::experts::cache::PartialExpertCache::new(
            "DeepSeek-V4.1-Flash",
            &lib,
            device,
            384,
            decode_rows as usize,
            cache,
            &args.peers,
            |layer_id| transport.local_fitq2_swap_target(layer_id),
            vec![Box::new(weights_owner)],
        )?;
        transport.enable_masked_routes()?;
        if let Some(observer) = partial.observer() {
            transport.set_route_observer(observer)?;
        }
        transport.install_partial_cache(partial, (0..local_layers).collect())?;
        if let Some(warning) =
            cuteafd_loader_deepseek::placement::families::deepseek_v41::expert_cache::v41_expert_swap_unqualified_warning(
                cache.plan.boundary,
                expert_world,
                draft.is_some(),
            )
        {
            warning.emit();
        }
    }
    if remote_experts {
        // The workers serve their layers now: open the sessions and start each
        // link's exchange worker using its admitted geometry.
        transport.bootstrap(catalog.nvfp4().is_some())?;
        if let Some(second) = &mut second_transport { second.bootstrap(catalog.nvfp4().is_some())?; }
        prefill_slots.slots[0].1.bootstrap(catalog.nvfp4().is_some())?;
    }
    let (free, total) = lib.cuda_memory_info()?;
    let occupied = total - free;
    crate::shared::memory_report::release_load_staging(&lib)?;
    tracing::info!(rtx_layers=local_layers, first_remote_dispatch_layer=local_layers,
        remote_dispatch_layers=40-local_layers, spark_world=expert_world,
        device_occupied_bytes=occupied, device_budget_bytes=?pool.reservation_bytes,
        "native serving residency ready");
    if let Some(draft) = &mut draft { draft.bind_policy((0..40).filter(|&layer| transport.has_local_layer(layer)).count()); }
    let mut visit = |f: &mut crate::shared::decode_graph::device::GraphVisitor<'_>| -> Result<()> {
        pass.visit_graph_banks(f)?;
        if let Some(second) = &mut second { second.visit_graph_banks(f)?; }
        for (slot, _) in &mut prefill_slots.slots { slot.visit_graph_banks(f)?; }
        if let Some(draft) = &mut draft { draft.visit_graph_banks(f)?; }
        Ok(())
    };
    // Resolve --decode-graph-buckets on this engine thread before any bank
    // attaches or captures (shared switch; V4.1 thresholds and ABI probe).
    let graph_layout = super::graph_policy::DecodeLayout { ranks: 1, lanes, dual: None };
    super::graph_policy::configure_buckets(&lib, args.decode_graph_buckets, args.decode_graphs, graph_layout)?;
    super::graph_policy::attach(&lib, graph_layout, args.decode_graphs, args.decode_graph_buckets, &mut visit)?;
    unsafe { // SAFETY: V4.1 graph owners borrow persistent engine storage only.
        crate::shared::decode_graph::device::observe_completed(&lib, &mut visit) }?;
    drop(visit);
    // One rank has no spanning site: `GRAPH_PREWARM=off` captures on first use.
    if let Some(_startup) = crate::shared::decode_graph::sites::startup(
        super::graph_policy::spanning_layout(1)) {
    let local = std::array::from_fn(|layer| {
        transport.has_local_layer(layer)
            || transport.partial_layer_entry(layer).is_some_and(|(_, skip_spark)| skip_spark)
    });
    for (site, result) in [("target pass 0", Some(pass.capture_startup(requests.cache(), &local))),
        ("target pass 1", second.as_mut().map(|second| second.capture_startup(requests.cache(), &local)))] {
        if let Some(Err(error)) = result { tracing::warn!(%error, site, "V4.1 best-effort startup graph prewarm failed"); }
    }
    for index in super::graph_policy::PREFILL_PREWARM_SLOTS {
        let (slot, transport) = &mut prefill_slots.slots[index];
        let local = std::array::from_fn(|layer| transport.has_local_layer(layer));
        if let Err(error) = slot.capture_startup_prefill(requests.cache(), &local) {
            tracing::warn!(%error, "V4.1 best-effort nonwindowed prefill prewarm failed");
        }
    }
    if let Some(draft) = &mut draft {
        if let Err(error) = draft.capture_startup() {
            tracing::warn!(%error, "V4.1 best-effort draft graph prewarm failed");
        }
    }
    }
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    // `prepare_prefix_cache` retains strong `Rc<Allocation<'a>>` owners for every source-cache
    // plane and mark arena inside `HostCopyEngine`, keeping them live through normal drop and any
    // failed-drain / failed-QP-teardown quarantine even if `requests` unwinds.
    let prefixes = scheduler::prepare_prefix_cache(
        &lib,
        &args,
        &requests,
        prefix_arenas,
        draft.is_some(),
        &mut pool,
        staged_prefix,
        shared_remote_ctx,
    )?;
    vision.connect()?;
    // Every other Ready owner is priced by now: weights, workspaces, KV,
    // transports, BLAS handles, page tables and arena tails. Report the two
    // predicted runtime-base owners against what the device actually holds.
    unsafe { // SAFETY: startup work is complete and all backing owners remain live.
        crate::shared::decode_graph::device::observe_completed(&lib, |f| {
            pass.visit_graph_banks(f)?;
            if let Some(second) = &mut second { second.visit_graph_banks(f)?; }
            for (slot, _) in &mut prefill_slots.slots { slot.visit_graph_banks(f)?; }
            if let Some(draft) = &mut draft { draft.visit_graph_banks(f)?; }
            Ok(())
        }) }?;
    if draft.is_some() {
        crate::shared::draft::report::publish(drafter_report(0, &[inventory.gpus[0].device], &pool.solved)?);
    }
    admission::publish_provenance(&args, &catalog, &inventory, &pool)?;
    admission::log_runtime_base(&lib, &pool)?;
    admission::startup_phase(&lib, "v41/ready", device_total)?;
    crate::shared::memory_report::reconcile::capture("ready");
    // Expert pull (#1518): only its hardware test attaches it so far.
    let _pull_test = crate::shared::experts::pull_diag::spawn(&lib, &args.peers,
        &inventory.gpus.iter().map(|gpu| gpu.device).collect::<Vec<_>>())?;
    let (mut receive, ready, stats) = match work {
        Work::Serve { receive, ready, stats } => (receive, ready, stats),
        Work::CheckMap(check) => {
            check.check_context(args.max_context_tokens as usize)?;
            return scheduler::map_lossless::run(check, PrefillShape::from_args(&args), &lib, &runtime,
                &mut pass, &mut requests, &mut transport, &mut prefill_slots,
                draft.as_mut().context("--map-lossless requires dSpark")?, prefixes);
        }
    };
    let health = vision.health_handle();
    scheduler::serve(&lib, &args, &runtime, &mut receive, &mut pass, second.as_mut(),
        &mut requests, &mut transport, second_transport.as_mut(), &mut prefill_slots, draft.as_mut(), &mut vision, stats, prefixes, || {
            ready.take().context("startup readiness missing")?
                .send(Ok((health, args.max_context_tokens)))
                .map_err(|_| anyhow::anyhow!("API startup cancelled"))
        })
}

/// The HC-9 prefill pacing hold at a chunk boundary: bounded by the host cache's store
/// pace, counted in its metrics, and never a reason to fail the request.
fn prefill_hold(hold: &mut dyn FnMut() -> Result<()>) {
    if let Err(error) = hold() {
        tracing::warn!(target: "cuteafd::host_cache", %error, "prefill hold failed; continuing");
    }
}

fn prefill<'a, P: PrefillTarget<'a>, C: DraftChain<'a>>(
    lib: &'a NativeLibrary,
    runtime: &tokio::runtime::Runtime,
    requests: &mut Requests<'a>,
    prefill_slots: &mut prefill_target::PrefillSlots<'a, P>,
    // A decode lane for a cold-replay probe's decode-shaped steps: only a
    // decode lane's transport reaches a Spark decode execution.
    mut decode_lane: Option<(&mut P, &mut P::Transport)>,
    lease: crate::families::deepseek_v41::v41_backbone_cache::CacheLease,
    tokens: &[u32],
    shape: PrefillShape,
    job: &NativeRequest,
    draft: Option<&mut DraftRuntime<'_, 'a, C>>,
    hold: &mut dyn FnMut() -> Result<()>,
    turn: Option<&crate::shared::gpu_turn::SchedulerMedia<'_>>,
) -> Result<RetainedScores> {
    use prefill_target::{V41Prefill, V41PrefillStep, V41PrefillTimes};
    let PrefillShape { rows: chunk_rows, waves, .. } = shape;
    if let Some(probe) = job.probe.as_ref().filter(|probe| !probe.spec.cold_steps.is_empty()) {
        probe.spec.validate_cold_steps(tokens.len(), tokens.len(), 1)?;
        ensure!(!probe.spec.cold_steps[0].decode, "V4.1 cold replay must begin with encoder prefill");
        let mut previous = 0;
        let mut scores = None;
        let mut draft = draft;
        for (index, cold_step) in probe.spec.cold_steps.iter().enumerate() {
            let chunk = &tokens[previous..cold_step.end];
            if index == 0 {
                let mut times = V41PrefillTimes::default();
                let mut step = V41PrefillStep { lib, runtime, requests, prefill: &mut *prefill_slots, lease,
                    tokens: chunk, chunk_rows, waves, job,
                    draft: draft.as_deref_mut(), hold, times: &mut times, interleaved: false,
                    last_inline_replay: None, turn };
                scores = Some(crate::shared::prefill_share::run_to_end(&mut step, &mut V41Prefill::new())?);
            } else if cold_step.decode {
                if let Some(turn) = turn { turn.offer(|| Ok(()))?; }
                let (pass, transport) = decode_lane.as_mut()
                    .context("V4.1 cold replay decode steps need a decode lane")?;
                let (pass, transport) = (&mut **pass, &mut **transport);
                P::decoding_online_requests(transport, 1);
                let mut batch = requests.prepare(&[RequestTokens { lease, tokens: chunk,
                    image_mask: None, kind: ExpertV2SourceKind::Decode }])?;
                let result = (|| -> Result<RetainedScores> {
                    // SAFETY: the probe's request and batch stay owned until execution and commit drain.
                    runtime.block_on(unsafe { pass.execute_shared(&std::cell::RefCell::new(&mut *requests),
                        &mut batch, transport, 0, &[chunk.len() - 1]) })?;
                    let bytes = runtime.block_on(pass.download_logits(&batch, &[0]))?;
                    runtime.block_on(pass.commit_step(requests, &mut batch, draft.as_deref_mut(), &[chunk.len() as u32], Step::Decode))?;
                    // As in the scheduler: a failed step boundary leaves no provable expert map.
                    P::tick_online_cache(transport)
                        .map_err(|error| error.context(crate::shared::serve::lanes::UnprovenDrain))?;
                    RetainedScores::new(scores::VOCAB, bytes)
                })();
                scores = Some(scheduler::finish_pass(lib, result, || pass.discard(&mut batch))?);
                probe.prefill_step(chunk.len());
            } else {
                if index + 1 == probe.spec.cold_steps.len() {
                    requests.record_state(lease, &job.probe, "checkpoint")?;
                }
                let (pass, transport) = prefill_slots.slot0();
                scores = Some(prefill_continuation(lib, runtime, pass, requests, transport, lease,
                    chunk, chunk_rows, job, draft.as_deref_mut(), hold, turn)?);
            }
            previous = cold_step.end;
        }
        return scores.context("V4.1 cold replay produced no logits");
    }
    let mut times = V41PrefillTimes::default();
    let mut step = V41PrefillStep { lib, runtime, requests, prefill: prefill_slots, lease, tokens, chunk_rows, waves,
        job, draft, hold, times: &mut times, interleaved: false, last_inline_replay: None, turn };
    crate::shared::prefill_share::run_to_end(&mut step, &mut V41Prefill::new())
}

/// Rows of a decode lane's private owners: the compiled cover of the widest
/// decode/verify step (`V41_VERIFY_ROWS`, which every verify selection and
/// draft trim already bounds).
pub const DECODE_LANE_ROWS: u32 = cuteafd_loader_deepseek::placement::families::deepseek_v41::owners::DECODE_LANE_ROWS as u32;

pub use cuteafd_loader_deepseek::placement::families::deepseek_v41::decode_expert_capacity;

/// Ledger scopes of the target owners the planner charges (WP6 plan == runtime).
pub const DECODE_LANES_SCOPE: &str = "v41/workspace:decode-lanes";
pub const PREFILL_SLOTS_SCOPE: &str = "v41/workspace:prefill-slots";

/// One RTX's prefill-slot storage set (`shared::memory::row_window`): row
/// planes at the reserve, scratch at the unit cap. Every slot's components
/// take their storage from it; it owns nothing once the slots are built.
struct SlotStorage<'a> {
    lane: std::rc::Rc<crate::families::deepseek_v41::v41_backbone_lane::LaneStorage<'a>>,
    index: std::rc::Rc<crate::families::deepseek_v41::v41_index_lane::IndexLaneStorage<'a>>,
    producers: crate::families::deepseek_v41::v41_backbone_execution::ProducerStorage<'a>,
    embedding: std::rc::Rc<crate::families::deepseek_v41::v41_target_embedding::TargetEmbeddingStorage<'a>>,
    upload: std::rc::Rc<crate::families::deepseek_v41::v41_engram::EngramRowsStorage<'a>>,
    gates: [std::rc::Rc<crate::families::deepseek_v41::v41_engram::layer::EngramGateStorage<'a>>; 2],
    taps: std::rc::Rc<crate::families::deepseek_v41::v41_target_pass::TargetTapStorage<'a>>,
}

/// The admitted prefill shape: `waves` slot passes on one storage set,
/// units of `unit_cap` rows (three units of the reserve by default; the
/// reserve is the standard one or the planner's fit cap).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdmittedPrefill { pub unit_cap: usize, pub waves: usize }

impl AdmittedPrefill {
    /// The serve's resolution of the deployment's shape through the shared
    /// prefill policy (the planner's own resolution). The unit is
    /// `--prefill-batch-tokens`.
    pub fn resolve(args: &crate::cli::NativeServeArgs) -> Result<Self> {
        use cuteafd_loader_placement::{serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillOverrides, serving_capacity::prefill_waves::RESERVE_ROWS};
        let limits = cuteafd_loader_plan::plan::Family::prefill_limits(&cuteafd_loader_deepseek::plan::families::deepseek::DEEPSEEK_V41);
        let reserve = u64::from(args.prefill_reserve_rows);
        let plan = prefill_shape(args.peers.len(), limits, PrefillOverrides {
            unit_rows: Some(u64::from(args.prefill_batch_tokens)), waves: Some(u64::from(args.prefill_waves)),
            span_rows: None, reserve_rows: (reserve != RESERVE_ROWS).then_some(reserve),
        })?;
        let shape = Self { unit_cap: usize::try_from(plan.unit_rows)?, waves: usize::try_from(plan.waves)? };
        ensure!(shape.reserve_rows() <= crate::shared::memory::row_window::MAX_RESERVE_ROWS,
            "V4.1 prefill reserve {} exceeds the row planes", shape.reserve_rows());
        cuteafd_bench::context::ResolvedSettings::default().value("prefill-batch-tokens", shape.unit_cap)
            .value("prefill-waves", shape.waves).value("prefill-reserve-rows", shape.reserve_rows()).publish();
        Ok(shape)
    }
    /// Rows every shared row plane spans: the slots' units.
    pub fn reserve_rows(&self) -> usize { self.waves * self.unit_cap }
}

/// The serving prefill shape: unit rows (`--prefill-batch-tokens`) and units
/// in flight on the shared executor (`--prefill-waves`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillShape {
    pub rows: usize,
    pub waves: usize,
}

impl PrefillShape {
    pub fn from_args(args: &crate::cli::NativeServeArgs) -> Self {
        Self { rows: args.prefill_batch_tokens as usize, waves: usize::from(args.prefill_waves) }
    }
}

/// A benchmark probe's teacher-forced scoring pass finished: the request
/// already sent its Finish and is released without a failure.
#[derive(Debug, thiserror::Error)]
#[error("teacher-forced scoring finished")]
pub struct ScoringDone;

/// The request's client left, observed at a drained boundary: no expert wave
/// of this request is in flight on any link (every call before it landed all
/// its waves and drained), so only the request's own owners are released and
/// no transport is reset. A disconnect inside a call is observed once that call
/// completes; it never aborts the call (see `prefill_target::V41PrefillStep`).
///
/// The Display text is byte-identical to the untyped string these sites raised
/// before, so the log line `native request admission failed error=client
/// disconnected` and the client-facing message do not move.
#[derive(Debug, thiserror::Error)]
#[error("client disconnected")]
pub struct ClientGone;

/// Rows per teacher-forced scoring chunk: the smallest target-head wave capacity.
const SCORING_ROWS: usize = 48;

#[derive(Debug)]
struct ScoringPlan {
    path: crate::shared::probe::ScorePath,
    rows: usize,
    max_decode_rows: usize,
}

impl ScoringPlan {
    fn new(spec: &cuteafd_api::openai::probe::ProbeSpec) -> Result<Self> {
        Self::with_decode_limit(spec, SCORING_ROWS)
    }

    fn with_decode_limit(spec: &cuteafd_api::openai::probe::ProbeSpec, max_decode_rows: usize) -> Result<Self> {
        use crate::shared::probe::ScorePath;
        let path = ScorePath::parse(spec.score_path.as_deref(), ScorePath::Prefill)?;
        let rows = match path {
            ScorePath::Prefill => {
                ensure!(spec.verify_rows.is_none(), "probe verify_rows requires score_path=decode for deepseek_v41");
                SCORING_ROWS
            }
            ScorePath::Decode => {
                let rows = spec.verify_rows.unwrap_or(8);
                ensure!((1..=max_decode_rows).contains(&rows),
                    "unsupported probe verify_rows={rows} for deepseek_v41; supports 1..={max_decode_rows}");
                rows
            }
        };
        Ok(Self { path, rows, max_decode_rows })
    }

    fn for_probe(spec: &cuteafd_api::openai::probe::ProbeSpec, chunk_rows: usize, max_decode_rows: usize) -> Result<Self> {
        let mut plan = Self::with_decode_limit(spec, max_decode_rows)?;
        if plan.path == crate::shared::probe::ScorePath::Prefill && spec.score_positions.is_some() {
            // Sparse scoring keeps the head bounded while exercising the actual prefill geometry.
            ensure!(chunk_rows > 0, "prefill scoring capacity is zero");
            plan.rows = chunk_rows;
        }
        Ok(plan)
    }

    fn head_rows(&self, probe: &cuteafd_api::openai::probe::Probe,
        step: &std::ops::Range<usize>) -> Result<Vec<usize>> {
        let sparse = self.path == crate::shared::probe::ScorePath::Prefill
            && probe.spec.score_positions.is_some();
        let mut rows: Vec<usize> = (0..step.len())
            .filter(|&row| !sparse || probe.wants(step.start + row + 1)).collect();
        let head_cap = match self.path {
            crate::shared::probe::ScorePath::Prefill => SCORING_ROWS,
            crate::shared::probe::ScorePath::Decode => self.max_decode_rows,
        };
        ensure!(rows.len() <= head_cap, "scored selection exceeds target head capacity ({head_cap})");
        if rows.is_empty() { rows.push(step.len() - 1); }
        Ok(rows)
    }

    fn steps(&self, from: usize, len: usize) -> impl Iterator<Item = std::ops::Range<usize>> {
        let rows = self.rows;
        (from..len - 1).step_by(rows).map(move |start| start..(start + rows).min(len - 1))
    }

    fn source_kind(&self, rows: usize) -> ExpertV2SourceKind {
        use crate::shared::probe::ScorePath;
        match self.path {
            ScorePath::Prefill => ExpertV2SourceKind::Prefill,
            ScorePath::Decode if rows == 1 => ExpertV2SourceKind::Decode,
            ScorePath::Decode => ExpertV2SourceKind::MtpVerify,
        }
    }
}

/// Scoring defaults to cold for calibration; the paired replay probe explicitly
/// opts in to reuse only on its warm arm. Scoring bypasses snapshot capture.
fn prefill_cold(probe: &crate::shared::probe::ProbeRef) -> bool {
    probe.as_ref().is_some_and(|p| p.spec.cold || (p.spec.score_from.is_some() && !p.spec.score_reuse_prefix))
}

/// The same prompt frontier is used by prefix admission and teacher-forced prefill.
fn scoring_frontier(probe: &crate::shared::probe::ProbeRef, len: usize) -> Option<usize> {
    crate::shared::probe::scoring(probe).map(|from| from.clamp(1, len.saturating_sub(1).max(1)).min(len))
}

/// Teacher-forced scoring: prefill the prefix, then record rows from the
/// explicitly selected decode-shaped verification or legacy prefill-shaped
/// continuation. The first row comes from prefix prefill in either path.
/// Decode-shaped steps (Decode/MtpVerify rows) run on `decode_lane`, whose
/// transport is a Spark decode execution; prefill-shaped steps stay on prefill
/// slot 0, whose link the Spark admits only for prefill rows.
/// Returns [`ScoringDone`] when done.
#[allow(clippy::too_many_arguments)]
fn score<'a, P: PrefillTarget<'a>, C: DraftChain<'a>>(lib: &'a NativeLibrary, runtime: &tokio::runtime::Runtime,
    requests: &mut Requests<'a>, decode_lane: (&mut P, &mut P::Transport),
    prefill_slots: &mut prefill_target::PrefillSlots<'a, P>,
    lease: crate::families::deepseek_v41::v41_backbone_cache::CacheLease,
    tokens: &[u32], from: usize, retained: Option<RetainedScores>, shape: PrefillShape, job: &NativeRequest,
    mut draft: Option<&mut DraftRuntime<'_, 'a, C>>, hold: &mut dyn FnMut() -> Result<()>,
    turn: Option<&crate::shared::gpu_turn::SchedulerMedia<'_>>) -> Result<()> {
    let probe = job.probe.as_ref().context("scoring without a probe")?;
    let plan = ScoringPlan::for_probe(&probe.spec, shape.rows, super::graph_policy::max_decode_rows() as usize)?;
    ensure!((1..tokens.len()).contains(&from), "scoring needs at least two tokens");
    probe.selected_score_path(plan.path.name());
    let (decode_pass, decode_transport) = decode_lane;
    let first = match retained {
        Some(scores) => scores,
        None => prefill(lib, runtime, requests, prefill_slots, Some((&mut *decode_pass, &mut *decode_transport)),
            lease, &tokens[..from], shape, job, draft.as_deref_mut(), hold, turn)?,
    };
    let (slot_pass, slot_transport) = prefill_slots.slot0();
    let (pass, transport) = match plan.path {
        crate::shared::probe::ScorePath::Decode => (decode_pass, decode_transport),
        crate::shared::probe::ScorePath::Prefill => (slot_pass, slot_transport),
    };
    probe.row(from, &first.logits()?);
    for step in plan.steps(from, tokens.len()) {
        scheduler::stall::tick();
        if let Some(turn) = turn { turn.offer(|| Ok(()))?; }
        // The previous step committed: a drained boundary.
        ensure!(!job.events.is_closed(), ClientGone);
        let chunk = &tokens[step.clone()];
        let selected = plan.head_rows(probe, &step)?;
        let mut batch = requests.prepare(&[RequestTokens { lease, tokens: chunk,
            image_mask: None, kind: plan.source_kind(chunk.len()) }])?;
        let result = (|| -> Result<Vec<u8>> {
            let bytes = match plan.path {
                crate::shared::probe::ScorePath::Prefill => {
                    // SAFETY: this request owns the batch; both passes and its
                    // cache/storage remain live through synchronous completion.
                    runtime.block_on(unsafe { pass.prefill_logits(lib, requests, &mut batch, transport,
                        &selected, None) })?
                }
                crate::shared::probe::ScorePath::Decode => runtime.block_on(async {
                    P::decoding_online_requests(transport, 1);
                    // SAFETY: the teacher-forced batch is a full-phase verify
                    // on this lease. No other lane accesses its state; the
                    // future and logits download complete before commit/release.
                    unsafe { pass.execute_shared(&std::cell::RefCell::new(&mut *requests), &mut batch,
                        transport, 0, &selected).await?; }
                    pass.download_logits(&batch, &selected).await
                })?,
            };
            ensure!(bytes.len() == selected.len() * scores::ROW_BYTES, "scoring logits extent differs");
            // Scoring never proposes drafts. Retain the legacy draft/cache
            // commit for calibration, but verify commits only teacher-forced rows.
            let (scoring_draft, commit) = match plan.path {
                crate::shared::probe::ScorePath::Prefill => (draft.as_deref_mut(), Step::Prefill),
                crate::shared::probe::ScorePath::Decode => (None, Step::Decode),
            };
            runtime.block_on(pass.commit_step::<C>(requests, &mut batch, scoring_draft, &[chunk.len() as u32], commit))?;
            if plan.path == crate::shared::probe::ScorePath::Decode {
                P::tick_online_cache(transport)
                    .map_err(|error| error.context(crate::shared::serve::lanes::UnprovenDrain))?;
            }
            Ok(bytes)
        })();
        let bytes = scheduler::finish_pass(lib, result, || pass.discard(&mut batch))?;
        for (&selected_row, row) in selected.iter().zip(bytes.chunks_exact(scores::ROW_BYTES)) {
            probe.row(step.start + selected_row + 1, &RetainedScores::new(scores::VOCAB, row.to_vec())?.logits()?);
        }
        if plan.path == crate::shared::probe::ScorePath::Prefill {
            probe.scored_prefill_chunk(step.start + 1, chunk.len());
        }
        scheduler::stall::tick();
    }
    let _ = job.events.send(Ok(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Length }));
    Err(ScoringDone.into())
}

#[cfg(test)]
mod expert_usage_policy_tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn expert_usage_defaults_on_and_explicit_off_uses_the_shared_reader_policy() {
        for requested in [None, Some(false), Some(true)] {
            let mut argv = vec!["cuteafd", "serve-native", "--snapshot", "/model", "--native-lib", "/native.so"];
            if let Some(enabled) = requested {
                argv.push(if enabled { "--expert-usage" } else { "--expert-usage=false" });
            }
            let requested = requested.unwrap_or(true);
            let crate::cli::Commands::ServeNative(args) = crate::cli::Cli::try_parse_from(argv).unwrap().command else {
                panic!("expected serve-native");
            };
            assert_eq!(args.expert_usage, requested);
            assert_eq!(args.expert_usage_reader.snapshot()["enabled"], false);
            assert_eq!(args.expert_usage_enabled().unwrap(), requested);
            assert_eq!(args.expert_usage_reader.require_enabled().is_ok(), requested);
            // Configuration alone never fabricates telemetry or allocates a native owner.
            assert_eq!(args.expert_usage_reader.snapshot()["enabled"], false);
        }
    }
}

#[cfg(test)]
mod admitted_prefill_tests {
    use super::*;
    fn resolve(extra: &[&str]) -> AdmittedPrefill {
        use clap::Parser;
        let mut argv = vec!["cuteafd", "serve-native", "--snapshot", "/model", "--native-lib", "/native.so"];
        argv.extend_from_slice(extra);
        let crate::cli::Commands::ServeNative(args) = crate::cli::Cli::try_parse_from(argv).unwrap().command else {
            panic!("expected serve-native");
        };
        crate::commands::bench::assert_resolved_seam("deepseek_v41",
            &["prefill-batch-tokens", "prefill-waves", "prefill-reserve-rows"], || AdmittedPrefill::resolve(&args)).unwrap()
    }
    /// The deployment's shape (TJ 2026-10-28: fixed 3) resolves exactly; a
    /// pinned depth keeps its own shape.
    #[test]
    fn the_deployment_shape_resolves_exactly_and_pins_keep_theirs() {
        let three = resolve(&["--prefill-waves", "3", "--prefill-batch-tokens", "2752"]);
        assert_eq!((three.unit_cap, three.waves, three.reserve_rows()), (2752, 3, 8256));
        let one = resolve(&["--prefill-waves", "1", "--prefill-batch-tokens", "4096"]);
        assert_eq!((one.unit_cap, one.waves, one.reserve_rows()), (4096, 1, 4096));
        let capped = resolve(&["--prefill-waves", "3", "--prefill-batch-tokens", "1792", "--prefill-reserve-rows", "5376"]);
        assert_eq!((capped.unit_cap, capped.waves, capped.reserve_rows()), (1792, 3, 5376));
        assert!(cuteafd_loader_deepseek::placement::families::deepseek_v41::owners::transports(80, 2, 4096, 4, 1, cuteafd_core::SparkReplyFormat::Bf16).is_ok());
    }
}

#[cfg(test)]
mod spark_lane_tests {
    use super::*;

    /// The Spark admits the two decode lanes' endpoints as decode executions
    /// and the prefill link (endpoint 2) only for prefill rows, at every k.
    /// So decode-shaped rows (Decode/MtpVerify: scoring verify steps, cold
    /// replay decode steps) must run on a decode lane, never on prefill slot 0
    /// (its transport is the prefill link): cards30 min failed on exactly that.
    #[test]
    fn decode_shaped_rows_never_ride_the_prefill_link() {
        use cuteafd_transport::{worker_selection::{execution_owner, ExecutionOwner}, ExpertV2SourceKind::*};
        for (slots, unit) in [(2u64, 4096u64), (3, 2752), (4, 2048)] {
            for lanes in [1u8, 2] {
                let executions = cuteafd_loader_plan::plan::spark_executions::admit_family_lanes("deepseek_v41",
                    &cuteafd_core::EXL3_CAPACITIES, None, unit, slots, lanes).unwrap();
                for lane in 0..u32::from(lanes) {
                    for (kind, rows) in [(Decode, 1), (MtpVerify, 8)] {
                        assert_eq!(execution_owner(&executions, kind, lane, rows).unwrap(), ExecutionOwner::Decode(lane as usize));
                    }
                }
                let prefill_link = u32::from(lanes);
                for kind in [Decode, MtpVerify] {
                    assert!(execution_owner(&executions, kind, prefill_link, 8).is_err(), "k={slots} lanes={lanes}: decode rows on the prefill link");
                }
                assert_eq!(execution_owner(&executions, Prefill, prefill_link, unit as u32).unwrap(), ExecutionOwner::Prefill);
            }
        }
        // Every decode-shaped call site takes its pass from a decode lane.
        let source = include_str!("v41_native_serve.rs");
        let body = |name: &str| { let start = source.find(name).unwrap(); &source[start..start + source[start..].find("\n}\n").unwrap()] };
        let cold = body("fn prefill<'a, P: PrefillTarget<'a>, C: DraftChain<'a>>(");
        let decode_step = &cold[cold.find("} else if cold_step.decode {").unwrap()..cold.find("} else {\n                if index + 1").unwrap()];
        assert!(decode_step.contains("decode_lane") && !decode_step.contains("slot0()"), "cold replay decode step must use a decode lane");
        let score = body("fn score<'a, P: PrefillTarget<'a>, C: DraftChain<'a>>(");
        assert!(score.contains("ScorePath::Decode => (decode_pass, decode_transport)"), "decode-path scoring must use the decode lane");
    }
}

#[cfg(test)]
mod scoring_tests {
    use super::*;
    use crate::shared::probe::ScorePath;
    use cuteafd_api::openai::probe::{Probe, ProbeSpec};

    #[test]
    fn scoring_reuse_is_explicit_and_cold_takes_precedence() {
        assert!(!prefill_cold(&None));
        for (cold, reuse, expected) in [(false, false, true), (false, true, false), (true, true, true)] {
            let probe = Some(Probe::new(ProbeSpec { cold, score_reuse_prefix: reuse, score_from: Some(4), ..Default::default() }));
            assert_eq!(prefill_cold(&probe), expected);
        }
    }

    #[test]
    fn scoring_frontier_is_the_first_teacher_forced_position() {
        for (from, len, expected) in [(0, 128, 1), (24, 128, 24), (128, 128, 127), (24, 1, 1), (24, 0, 0)] {
            let probe = Some(Probe::new(ProbeSpec { score_from: Some(from), ..Default::default() }));
            assert_eq!(scoring_frontier(&probe, len), Some(expected));
        }
        assert_eq!(scoring_frontier(&None, 128), None);
    }

    #[test]
    fn scoring_path_is_explicit_and_legacy_default_is_unchanged() {
        let legacy = ScoringPlan::new(&ProbeSpec::default()).unwrap();
        assert_eq!(legacy.path, ScorePath::Prefill);
        assert_eq!(legacy.rows, 48);
        assert_eq!(legacy.source_kind(1), ExpertV2SourceKind::Prefill);
        assert_eq!(legacy.steps(3, 101).collect::<Vec<_>>(), vec![3..51, 51..99, 99..100]);
        let decode = ScoringPlan::new(&ProbeSpec { score_path: Some("decode".into()), ..ProbeSpec::default() }).unwrap();
        assert_eq!(decode.rows, 8);
        assert_eq!(decode.source_kind(1), ExpertV2SourceKind::Decode);
        assert_eq!(decode.source_kind(8), ExpertV2SourceKind::MtpVerify);
        let prefill = ScoringPlan::new(&ProbeSpec { score_path: Some("prefill".into()), ..ProbeSpec::default() }).unwrap();
        assert_eq!(prefill.rows, legacy.rows);
    }

    #[test]
    fn sparse_prefill_uses_backbone_capacity_without_changing_decode_head_indices() {
        let spec = ProbeSpec { score_path: Some("prefill".into()),
            score_positions: Some(vec![101, 1100, 2048]), ..ProbeSpec::default() };
        let plan = ScoringPlan::for_probe(&spec, 2048, SCORING_ROWS).unwrap();
        assert_eq!(plan.rows, 2048);
        let probe = Probe::new(spec.clone());
        assert_eq!(plan.head_rows(&probe, &(100..2148)).unwrap(), vec![0, 999, 1947]);
        assert_eq!(plan.head_rows(&probe, &(2148..4196)).unwrap(), vec![2047]);
        assert!(ScoringPlan::for_probe(&spec, 0, SCORING_ROWS).is_err());
        let too_many = Probe::new(ProbeSpec { score_positions: Some((101..150).collect()),
            ..spec.clone() });
        assert!(plan.head_rows(&too_many, &(100..2148)).is_err());

        let decode_spec = ProbeSpec { score_path: Some("decode".into()),
            verify_rows: Some(8), ..spec };
        let decode = ScoringPlan::for_probe(&decode_spec, 2048, SCORING_ROWS).unwrap();
        assert_eq!(decode.rows, 8);
        assert_eq!(decode.head_rows(&Probe::new(decode_spec), &(100..108)).unwrap(),
            (0..8).collect::<Vec<_>>());
        assert_eq!(ScoringPlan::for_probe(&ProbeSpec::default(), 2048, SCORING_ROWS).unwrap().rows, 48);

        let wide_spec = ProbeSpec { score_path: Some("decode".into()),
            verify_rows: Some(128), ..ProbeSpec::default() };
        let wide = ScoringPlan::for_probe(&wide_spec, 2048, 128).unwrap();
        assert_eq!(wide.rows, 128);
        assert_eq!(wide.head_rows(&Probe::new(wide_spec), &(100..228)).unwrap().len(), 128);
        assert!(ScoringPlan::for_probe(&ProbeSpec { score_path: Some("decode".into()),
            verify_rows: Some(129), ..ProbeSpec::default() }, 2048, 128).is_err());
    }

    #[test]
    fn scoring_plan_rejects_unknown_paths_and_unsupported_widths() {
        for path in [None, Some("prefill"), Some("other"), Some("")] {
            assert!(ScoringPlan::new(&ProbeSpec { score_path: path.map(str::to_owned), verify_rows: Some(1),
                ..ProbeSpec::default() }).is_err());
        }
        for rows in [0, SCORING_ROWS + 1, usize::MAX] {
            assert!(ScoringPlan::new(&ProbeSpec { score_path: Some("decode".into()), verify_rows: Some(rows),
                ..ProbeSpec::default() }).is_err());
        }
    }

    #[test]
    fn teacher_forced_verify_windows_predict_each_position_once() {
        for width in [1, 3, 8, SCORING_ROWS] {
            for (from, len) in [(1, 2), (3, 14), (7, 111)] {
                let spec = ProbeSpec { score_path: Some("decode".into()), verify_rows: Some(width),
                    score_from: Some(from), ..ProbeSpec::default() };
                let plan = ScoringPlan::new(&spec).unwrap();
                let probe = Probe::new(spec);
                probe.selected_score_path(plan.path.name());
                probe.row(from, &[1.0, 0.0]); // Prefix prefill's final row.
                let steps: Vec<_> = plan.steps(from, len).collect();
                for step in steps {
                    assert!(!step.is_empty() && step.len() <= width);
                    assert_eq!(plan.source_kind(step.len()), if step.len() == 1 {
                        ExpertV2SourceKind::Decode
                    } else { ExpertV2SourceKind::MtpVerify });
                    for input_position in step {
                        probe.row(input_position + 1, &[1.0, 0.0]);
                    }
                }
                let record = probe.record();
                assert_eq!(record.score_path.as_deref(), Some("decode"));
                assert_eq!(record.scored, len - from);
                assert_eq!(record.rows.iter().map(|row| row.position).collect::<Vec<_>>(), (from..len).collect::<Vec<_>>());
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn prefill_continuation<'a, P: PrefillTarget<'a>, C: DraftChain<'a>>(lib: &'a NativeLibrary, runtime: &tokio::runtime::Runtime,
    pass: &mut P, requests: &mut Requests<'a>, transport: &mut P::Transport,
    lease: crate::families::deepseek_v41::v41_backbone_cache::CacheLease, tokens: &[u32], chunk_rows: usize,
    job: &NativeRequest, mut draft: Option<&mut DraftRuntime<'_, 'a, C>>, hold: &mut dyn FnMut() -> Result<()>,
    turn: Option<&crate::shared::gpu_turn::SchedulerMedia<'_>>) -> Result<RetainedScores> {
    ensure!(!tokens.is_empty(), "prefix continuation has no uncached rows");
    let mut anchor = None;
    let count = tokens.len().div_ceil(chunk_rows);
    prefill_target::run_steps(&job.probe, || job.events.is_closed(), 0..tokens.len(), chunk_rows, |range| {
        if let Some(turn) = turn { turn.offer(|| Ok(()))?; }
        ensure!(!job.events.is_closed(), ClientGone);
        let (index, chunk) = (range.start / chunk_rows, &tokens[range]);
        prefill_hold(hold);
        let started = Instant::now();
        let mut batch = requests.prepare(&[RequestTokens { lease, tokens: chunk,
            image_mask: None, kind: ExpertV2SourceKind::Prefill }])?;
        let result = (|| -> Result<RetainedScores> {
            let bytes = runtime.block_on(unsafe { pass.prefill_logits(lib, requests, &mut batch, transport,
                &[chunk.len() - 1], None) })?;
            let scores = RetainedScores::new(scores::VOCAB, bytes)?;
            runtime.block_on(pass.commit_step(requests, &mut batch, draft.as_deref_mut(), &[chunk.len() as u32], Step::Prefill))?;
            Ok(scores)
        })();
        anchor = Some(scheduler::finish_pass(lib, result, || pass.discard(&mut batch))?);
        console::totals::prefill(chunk.len());
        console::Prefill::done(console::PrefillKind::Continuation, 0, index, count, chunk.len(), started);
        Ok(())
    })?;
    // The last chunk committed: a client that left meanwhile is answered here,
    // at a drained boundary, instead of between its pass and its commit.
    ensure!(!job.events.is_closed(), ClientGone);
    anchor.context("prefix continuation produced no logits")
}

#[cfg(test)]
mod tests {
    /// First-use module load is post-baseline growth if it happens after the
    /// admission sample. The shared measured window loads every
    /// runtime-registered native module itself (#1600), so the family must not
    /// also load modules by hand inside it. Admission uses the full measured
    /// context including those modules, never the offline program-count estimate.
    #[test]
    fn native_modules_load_once_inside_the_measured_window() {
        // Anchors are assembled so this test's own text cannot satisfy them.
        let start = concat!("let inventory = crate::shared::inventory::", "RuntimeInventory::measure");
        let end = concat!("let mut pool = admission::", "admit_startup");
        for source in [include_str!("v41_native_serve.rs"), include_str!("v41_native_serve/distributed.rs")] {
            let (before, rest) = source.split_once(start).unwrap();
            assert!(before.contains("admission::prepare_preweight("));
            let (measured, _) = rest.split_once(end).unwrap();
            assert!(measured.contains("fitq2_rtx::Modules::preload("));
            assert!(measured.contains("&preweight, capacity, slots"));
            assert!(measured.contains("admission::preload("),
                "the selected V4.1 programs still warm before admission");
            assert!(measured.contains(concat!("gpu.", "context_bytes")),
                "admission charges the full pre-weight sample including selected modules");
            assert!(!source.contains(concat!("tp2_native", "_initialize")),
                "module loading belongs to the shared measured window, not the family");
            assert!(!source.contains(concat!("ProgramSet::", "module_bytes")),
                "the offline program-count estimate never prices the served runtime base");
        }
    }

    #[test]
    fn normalize_serving_admits_every_decode_graph_buckets_mode() {
        use clap::Parser;
        use crate::shared::decode_graph::DecodeGraphBuckets;

        #[derive(Parser)]
        struct Wrap {
            #[command(flatten)]
            args: crate::cli::NativeServeArgs,
        }
        let default = Wrap::parse_from(["cuteafd", "--snapshot", "/tmp/unused", "--native-lib", "/tmp/unused.so"]).args;
        assert_eq!(default.decode_graph_buckets, DecodeGraphBuckets::Auto);
        // Startup resolves the mode on the engine thread (graph_policy::configure_buckets);
        // argument normalization accepts every mode.
        for value in ["auto", "on", "off"] {
            let mut ok = Wrap::parse_from([
                "cuteafd", "--snapshot", "/tmp/unused", "--native-lib", "/tmp/unused.so",
                "--decode-graph-buckets", value,
            ]).args;
            super::normalize_serving(&mut ok).unwrap_or_else(|e| panic!("value={value} failed: {e:#}"));
        }
    }

    /// Review #1734 Important #1: unexpected active Remote Engram admission on a local-Engram launch
    /// must release prepopulated Spark Engram arenas (`0` retained THP bytes) before failing closed;
    /// `Inactive` succeeds and `Declined` fails cleanly without issuing a release.
    #[test]
    fn inactive_spark_engram_guard_releases_unexpected_active_arenas() -> anyhow::Result<()> {
        let _lock = crate::shared::memory_report::reconcile::test_remote_arena_lock();
        use crate::shared::placement::CompletedEngramAdmission;
        use cuteafd_core::remote_arena::{
            EngramColumnMap, RemoteArenaOwner, ENGRAM_FP8_ROW_BYTES,
        };
        use cuteafd_ffi::thp_arena::{unregistered_thp_bytes, ThpHostArena};
        use cuteafd_transport::remote_arena::control::test_fabric::{
            LoopbackSparkControlServer, MockControlFabric, SyntheticThpSystem,
        };
        use cuteafd_transport::remote_arena::SparkRemoteArenaHost;
        use std::sync::Arc;

        super::ensure_inactive_spark_engram_admission_with(
            &[],
            CompletedEngramAdmission::Inactive,
            |_| panic!("Inactive must not query worker_session_id"),
        )?;

        let declined_err = super::ensure_inactive_spark_engram_admission_with(
            &[],
            CompletedEngramAdmission::Declined {
                reason: "already declined".into(),
            },
            |_| panic!("Declined already released arenas and must not query worker_session_id"),
        )
        .expect_err("Declined must still fail on inactive-only path");
        assert!(
            format!("{declined_err:#}").contains("Declined Remote Engram"),
            "{declined_err:#}"
        );

        let cols: [&[u64]; 2] = [&[16, 16], &[16, 16]];
        let col_map = EngramColumnMap::from_layer_columns(&cols, ENGRAM_FP8_ROW_BYTES, 2)?;
        let rank_bytes = col_map.per_rank_arena_bytes();
        let thp_before = unregistered_thp_bytes();
        let fabric = MockControlFabric::new();
        let prepop0 = ThpHostArena::allocate_with_system(
            RemoteArenaOwner::Engram.tag(),
            rank_bytes,
            &SyntheticThpSystem,
        )?;
        assert_eq!(unregistered_thp_bytes(), thp_before + rank_bytes as u64);
        let s0 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            0,
            7400,
            fabric.responder_driver(0, false),
            Some(prepop0),
        )));
        assert!(s0.host.has_prepopulated_engram());

        let err = super::ensure_inactive_spark_engram_admission_with(
            &[s0.addr],
            CompletedEngramAdmission::SparkPrepopulated {
                column_map: col_map,
            },
            |addr| Ok((addr == s0.addr).then_some(7400)),
        )
        .expect_err("unexpected SparkPrepopulated must fail closed");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("unexpected active Remote Engram")
                || msg.contains("returned active Remote Engram"),
            "{msg}"
        );
        assert!(
            !s0.host.has_prepopulated_engram(),
            "unexpected SparkPrepopulated must discard prepopulated THP arena before returning Err"
        );
        assert_eq!(
            unregistered_thp_bytes(),
            thp_before,
            "all prepopulated THP bytes must be unmapped before returning Err"
        );
        drop(s0);
        Ok(())
    }
}
