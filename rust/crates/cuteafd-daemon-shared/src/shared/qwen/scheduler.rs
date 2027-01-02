//! Continuous Qwen request scheduling over family-owned execution and state.
pub mod slot_admission;
pub mod slot_decode;
pub mod slot_prefill;

use anyhow::Result;
use cuteafd_api::openai::NativeRequest;
use cuteafd_engine::media::{EncodeJob, EncoderClient, MediaKeys, RequestMedia};
use cuteafd_ffi::NativeLibrary;
use crate::shared::{experts::cache::{Boundary, Next}, prefix::{HostCopyEngine, PrefixArgs}, token_io::DeviceLogits};
use std::{cell::RefCell, path::Path};

#[derive(Debug, Clone, Copy)]
pub enum Drafts {
    None,
    Neural { depth: usize },
}

pub struct Geometry {
    pub family: &'static str,
    pub vocab_size: usize,
    pub max_context: usize,
    pub slots: usize,
    pub prefill_rows: usize,
    pub decode_rows: usize,
}

pub struct Prompt {
    pub job: NativeRequest,
    pub tokens: Vec<u32>,
    pub keys: MediaKeys,
}

impl Prompt {
    /// Keep radix IDs and native IDs paired through both filtered and unfiltered
    /// restore. Teacher-forced scoring can reserve the entire sequence while
    /// restoring only its prefill prefix.
    #[allow(clippy::too_many_arguments)]
    pub fn admit_prefix<M: Clone + Default, F: PrefixFamily<M>, E: cuteafd_hostcache::copy::CopyEngine>(
        &self, cache: &mut PrefixCache<E, M>, family: &F, end: usize, capacity: usize, cold: bool,
        compatible: Option<&dyn Fn(&M, usize) -> bool>, build: impl FnMut(Vec<u32>) -> F::Placement,
    ) -> Result<cuteafd_engine::prefix::Admitted<F::Placement>, cuteafd_engine::prefix::PrefixError> {
        use cuteafd_engine::media::MediaError;
        let native = self.tokens.get(..end).ok_or(MediaError::Spans)?;
        let keyed = self.keys.tokens().get(..end).ok_or(MediaError::Spans)?;
        // MediaKeys already validated span order. Teacher forcing may have
        // shortened the prefill prefix since then, including on a cold probe.
        if self.keys.spans().last().is_some_and(|span| span.checked_end().is_none_or(|at| at > end)) {
            return Err(MediaError::Spans.into());
        }
        if cold {
            return cache.admit_cold(family, end, capacity, build);
        }
        if crate::shared::probe::from_host(&self.job.probe) {
            cache.leave_to_host(family, keyed, self.keys.spans())?;
        }
        cache.admit_native_compatible(family, keyed, native, self.keys.spans(), capacity, true, compatible, build)
    }
}

/// A backend may consume the original image payload during expansion. Count
/// prepared image spans without treating an audio-only request as vision.
fn image_count(media: &RequestMedia) -> usize {
    media.spans().iter().filter(|span| !span.key.is_audio()).count()
}

fn require_vision(job: &NativeRequest, has_images: bool, encoder: &impl Encoder)
    -> Result<(), NativeFailure> {
    if has_images && !encoder.available() && !job.probe.as_ref().is_some_and(|p| p.spec.feature_scoring()) {
        return Err(NativeFailure::Unavailable("vision encoder unavailable".into()));
    }
    Ok(())
}

pub trait Encoder: EncoderClient {
    fn video_burst_encoder(&mut self) -> Option<&mut crate::shared::vision::local::LocalEncoder> { None }
    fn available(&self) -> bool;
    fn gpu_turn(&self) -> Option<std::sync::Arc<crate::shared::gpu_turn::GpuTurn>>;
}

/// Enter after the ordinary temporal poll. HashMap traversal may have seen
/// the queued ticket before collecting its predecessor. Dispatch in that
/// case even at the deadline, without collecting a second ready reply when
/// the next ticket is already running. Every loop requires a fresh reply.
pub(crate) fn progress_video<T, C: Encoder>(
    media: &mut MediaAdmission<T, C>, mut cancelled: impl FnMut(&T) -> bool, deadline: Instant,
) {
    loop {
        if media.encoder_mut().video_burst_encoder().is_some_and(|local| local.needs_dispatch()) {
            media.progress_temporal(&mut cancelled);
        }
        if Instant::now() >= deadline
            || !media.encoder_mut().video_burst_encoder().is_some_and(|local| local.wait_pair(deadline))
        {
            break;
        }
        media.progress_temporal(&mut cancelled);
    }
}

pub trait Placement: Clone {
    fn len(&self) -> usize;
    fn set_len(&mut self, len: usize);
    fn units(&self) -> &[u32];
    fn slot(&self) -> i32;
    fn spans(&self) -> &[cuteafd_core::MediaSpan];
}

pub trait DraftState: Default {
    fn pending_rows(&self) -> usize;
    fn close(&mut self, token: u32);
    fn restored(&mut self, _frontier: usize) {}
}

#[derive(Debug, Default, Clone, Copy)]
pub struct DraftTiming {
    pub steps: usize,
    pub seconds: f64,
}

pub struct DraftSeq<'p, P, D> {
    pub placement: &'p P,
    pub seq: &'p mut D,
    pub depth: usize,
}

/// One member of an already-queued packed prefill. The backend owns tap layout
/// and advances target, draft and taps before returning. Each scratch head must
/// be consumed by its callback before another head reuses that storage.
pub struct PrefillSeq<'p, P, D> {
    pub placement: &'p mut P,
    pub tokens: &'p [u32],
    pub start: usize,
    pub next: Option<u32>,
    pub draft: &'p mut D,
    pub neural: bool,
}

pub struct Verified<'p, P, D, H> {
    pub placement: &'p mut P,
    pub seq: &'p mut D,
    pub start: usize,
    pub history: H,
    pub rows: &'p [u32],
    pub first_row: usize,
    pub kept: Option<(usize, u32)>,
    pub finished: bool,
    pub neural: bool,
}

impl<P, D, H> Verified<'_, P, D, H> {
    pub fn neural_kept(&self) -> Option<(usize, u32)> {
        self.kept.filter(|_| self.neural)
    }
}

fn effective_neural(configured: bool, probe: &probe::ProbeRef) -> bool {
    configured && !probe::no_speculation(probe)
}

/// The scheduler owns admission, batching, token selection and publication.
/// Family adapters retain all model state, prefix byte layouts and draft math.
pub trait Backend<'a> {
    type Placement: Placement;
    type Draft: DraftState;
    type History;
    type Coordinates;
    type Encoder: Encoder;
    type Meta: Clone + Default;
    type Prefix: PrefixFamily<Self::Meta, Placement = Self::Placement>;

    fn geometry(&self) -> Geometry;
    /// Maximum single-request teacher-forced decode-scoring append chunk.
    /// Defaults to `self.geometry().decode_rows`; families whose per-sequence
    /// SWA rollback ring allows fewer rows than the batched `decode_rows`
    /// budget override this without reducing batched `decode_rows`.
    fn scoring_verify_capacity(&self) -> usize { self.geometry().decode_rows }
    /// Most verify rows one sequence may carry in a speculative round: its
    /// anchor plus drafted and history-copied tokens. `None` (the default)
    /// bounds a sequence only by the batched `decode_rows` budget; families
    /// whose verify waves hold fewer rows per sequence return their limit.
    fn max_verify_rows_per_sequence(&self) -> Option<usize> { None }
    fn message_starts(&self) -> &[&str] { &MESSAGE_STARTS }
    /// How the chat template opens a user message: its control token and the role's name.
    /// Naming it lets `--prefix-point-boundaries` keep a snapshot of everything before the first one
    /// (tools and system prompt) for other conversations. `None`: not checked for this family.
    fn user_header(&self) -> Option<(&str, &str)> { None }
    /// Whether that snapshot is on without the option. Off until it has run on the family's hardware.
    fn shared_start_by_default(&self) -> bool { false }
    /// How many of the last message boundaries get a snapshot where `--prefix-point-boundaries` gives no number.
    fn boundaries_by_default(&self) -> usize { 0 }
    /// Control-token suffix appended only when thinking is disabled that history turns do not
    /// repeat (for example Mistral `[THINK][/THINK]`). Empty by default.
    fn unstable_tail(&self) -> &[&str] { &[] }
    /// Optional checkpoint/view system fingerprint advertised on `InferenceChunk::Ready`.
    fn system_fingerprint(&self) -> Option<String> { None }
    /// Optional family-specific fields merged into `/v1/stats` when published.
    /// `idle` is true only when the scheduler is idle (no active, prefilling,
    /// stalled, or in-flight KV restore/tier work).
    fn extend_stats(&self, _stats: &mut serde_json::Value, _idle: bool) {}
    /// Whether this family implements the idle-server `verify_timing` benchmark probe.
    fn supports_verify_timing(&self) -> bool { false }
    /// Runs a `verify_timing` probe on scratch sequences of an idle server without evicting
    /// retained prefixes. Only called when [`Self::supports_verify_timing`] is true.
    fn run_verify_timing(
        &self,
        _family: &Self::Prefix,
        _cache: &mut PrefixCache<HostCopyEngine<'a>, Self::Meta>,
        _selector: &mut TokenSelector<'a>,
        _free_slots: &mut Vec<i32>,
        _tokens: &[u32],
        _timing: &cuteafd_api::openai::probe::verify_timing::VerifyTiming,
    ) -> Result<cuteafd_api::openai::probe::verify_timing::VerifyTimingRecord> {
        anyhow::bail!("verify timing is not implemented for {}", self.geometry().family)
    }
    fn library(&self) -> &'a NativeLibrary;
    fn profile(&self) -> &RefCell<[f64; 2]>;
    /// Observe the scheduler's sole selector before readiness. Families whose
    /// admission charges eager sampler storage reserve and reconcile it here.
    fn selector_ready(&self, _selector: &mut TokenSelector<'a>) -> Result<()> { Ok(()) }
    fn prefix_cache(&self, args: &PrefixArgs, lanes: usize)
        -> Result<(Self::Prefix, PrefixCache<HostCopyEngine<'a>, Self::Meta>)>;
    fn prepare(&self, job: NativeRequest, tokens: Vec<u32>) -> Result<(Prompt, RequestMedia, Vec<EncodeJob>)>;
    fn probe_features(&self, prompt: &Prompt, media: &mut RequestMedia,
        cache: &mut cuteafd_engine::media::EmbeddingCache, snapshot: &Path) -> Result<()>;
    fn coordinates(&self, tokens: &[u32], job: &NativeRequest, media: &RequestMedia) -> Result<Self::Coordinates>;
    /// Prepare per-slot backend state (such as allocating and resetting a drafter
    /// context ring for `PREFIX_DRAFT`) once before prefix admission invokes
    /// [`Self::placement`] and `PrefixFamily::restore_with`. Because `PrefixCache`
    /// may call [`Self::placement`] again on a restore-failure fallback to cold
    /// admission, ring allocation and reset live here rather than inside
    /// [`Self::placement`]. `neural` is false when neural drafting is disabled
    /// (including `no_speculation` probes). An error here is terminal. Both
    /// regular and vaulted admission return the reserved slot exactly once
    /// before exiting the scheduler. No KV units have been acquired yet.
    fn prepare_admit(&self, _slot: i32, _neural: bool) -> Result<()> { Ok(()) }
    /// Undo [`Self::prepare_admit`] when admission does not take ownership of a
    /// live placement (e.g., transient KV deferral, vaulted-restore miss, or
    /// elastic sidecar eviction without [`Self::cancel`]).
    fn abort_admit(&self, _slot: i32) {}
    fn placement(&self, units: Vec<u32>, slot: i32) -> Self::Placement;
    fn bind_request(&self, placement: &mut Self::Placement, coordinates: Self::Coordinates,
        media: RequestMedia, tokens: &[u32], resume: usize) -> Result<()>;
    fn history(&self, placement: &Self::Placement) -> Self::History;
    fn restore_draft(&self, _placement: &Self::Placement, frontier: usize, _tokens: &[u32],
        draft: &mut Self::Draft) -> Result<()> {
        draft.restored(frontier);
        Ok(())
    }
    /// Plan all frontiers before prefill so windowed drafters can skip dead chunks.
    fn plan_draft_context(&self, _placement: &Self::Placement, _end: usize, _points: &[usize]) -> Result<()> { Ok(()) }
    /// A shifted predictor must not consume the first token outside a snapshot.
    /// At a planned chunk-end mark, prefill as for prompt end and restore after capture.
    fn open_draft_at_points(&self) -> bool { false }
    fn needs_snapshot_filter(&self, _neural: bool) -> bool { false }
    fn snapshot_compatible(&self, _saved: &Self::Meta, _frontier: usize, _neural: bool) -> bool { true }
    /// Start reading a prompt's token-table rows ahead of its prefill:
    /// `tokens[resume..]` in chunks ending at `chunk_ends` (the scheduler's
    /// plan), from admission on. The handle's commits move its window.
    fn read_ahead(&self, _placement: &Self::Placement, _tokens: &[u32], _resume: usize, _chunk_ends: &[usize])
        -> Option<cuteafd_loader_io::LookaheadHandle> { None }
    /// Read one complete decode round's table rows, each member's tokens after its history.
    fn prefetch_decode(&self, _members: &[(&[u32], &[u32])]) {}
    fn require_live(&self) -> Result<()>;
    /// Query outstanding completion markers once before parking. Never wait or submit work.
    fn poll_idle(&self) -> Result<()> { Ok(()) }
    /// Only backends with a mapped token table have read-ahead statistics.
    fn log_table_stats(&self, _phase: &str) {}
    // Family write validation uses the actual cache pool after admission/COW.
    fn prefill_device(&self, placement: &mut Self::Placement, tokens: &[u32], logit_rows: usize,
        pool: &cuteafd_engine::prefix::RefPagePool)
        -> Result<Option<DeviceLogits>>;
    fn streamed_prefill_scoring(&self) -> bool { false }
    fn prefill_scoring(&self, placement: &mut Self::Placement, tokens: &[u32], logit_rows: usize,
        _position: usize, _probe: &probe::ProbeRef, pool: &cuteafd_engine::prefix::RefPagePool)
        -> Result<Option<probe::ScoreLogits>> {
        Ok(self.prefill_device(placement, tokens, logit_rows, pool)?.map(probe::ScoreLogits::Device))
    }
    fn packed_limits(&self) -> Option<crate::shared::prefill_packing::Limits> { None }
    fn packed_table_budget(&self) -> Option<crate::shared::prefill_packing::TableBudget> { None }
    /// Packed-prefill page-table entries charged when this chunk advances
    /// `placement` to `end` (`segment.start + segment.rows`).
    fn packed_table_entries(&self, _placement: &Self::Placement, _end: usize) -> [usize; 2] { [0; 2] }
    fn coordinator_packed_cap(&self) -> Result<Option<usize>> { Ok(None) }
    fn checked_packed_limits(&self) -> Result<Option<crate::shared::prefill_packing::Limits>> {
        let mut limits = self.packed_limits();
        if let (Some(limits), Some(cap)) = (&mut limits, self.coordinator_packed_cap()?) {
            limits.rows = limits.rows.min(cap);
        }
        Ok(limits)
    }
    /// Consume each member's scratch head before generating the next one.
    /// Outer errors invalidate shared work; inner errors belong to one member.
    fn prefill_packed(&self, _sequences: &mut [PrefillSeq<'_, Self::Placement, Self::Draft>],
        _pool: &cuteafd_engine::prefix::RefPagePool,
        _on_logits: &mut dyn FnMut(usize, DeviceLogits) -> crate::shared::prefill_packing::MemberOutcome)
        -> Result<Vec<Result<()>>> {
        anyhow::bail!("backend does not implement packed prefill")
    }
    fn verify_device(&self, sequences: &mut [(&mut Self::Placement, &[u32])], speculative: bool,
        pool: &cuteafd_engine::prefix::RefPagePool)
        -> Result<Option<DeviceLogits>>;
    /// Await the target pass on the scheduler's current-thread runtime. Backends
    /// with transport futures can yield without nesting an executor. Synchronous
    /// backends complete in the same poll, under the same expert and step guards.
    #[allow(async_fn_in_trait)]
    async fn verify_device_async(&self, sequences: &mut [(&mut Self::Placement, &[u32])], speculative: bool,
        pool: &cuteafd_engine::prefix::RefPagePool) -> Result<Option<DeviceLogits>> {
        self.verify_device(sequences, speculative, pool)
    }
    /// Teacher-forced probe scoring and decode-shaped cold prompt replay: a
    /// non-speculative append that commits every row before returning.
    /// Graph replay and first-use capture depend on the backend.
    /// Live decode always goes through [`Self::verify_device_async`].
    fn score_device(&self, sequences: &mut [(&mut Self::Placement, &[u32])],
        pool: &cuteafd_engine::prefix::RefPagePool) -> Result<Option<DeviceLogits>>;
    fn verify_bucket_rows(&self, rows: usize, speculative: bool) -> usize;
    /// `None` declares an exact-row path; `Some(rows)` on a padded path may have no slack.
    fn verify_explore_bucket(&self, _rows: usize) -> Option<usize> { None }
    /// The widest speculative step of at most `rows` rows this backend serves, never below its
    /// `anchors` (one per sequence). An exact-row path that captures one graph set per row
    /// count returns a bounded set of shapes; the scheduler drops the deepest draft rows to fit.
    fn verify_row_shape(&self, rows: usize, _anchors: usize) -> usize { rows }
    fn verify_attention_trace(&self, contexts: &[Vec<usize>], rows: usize) -> crate::shared::speculation_trace::Deferred;
    fn prefill_draft(&self, placement: &Self::Placement, start: usize, chunk: &[u32], next: Option<u32>,
        draft: &mut Self::Draft) -> Result<()>;
    fn draft(&self, sequences: &mut [DraftSeq<'_, Self::Placement, Self::Draft>], timing: &mut DraftTiming, selector: &mut crate::shared::token_io::TokenSelector<'_>)
        -> Result<Vec<Vec<u32>>>;
    /// Whether the drafter has a whole block for this sequence, whose continuation is ready: `false`
    /// at the end of its positions. [`Self::draft`] proposes nothing then, and the sequence takes no
    /// turn in the draft pass from one that can use it.
    fn has_draft_block(&self, _placement: &Self::Placement) -> bool { true }
    /// Maximum sequences one drafter pass holds (`#1589`). When `Some(n)`, the shared draft policy
    /// rotates turns across active requests instead of asking for more than `n` blocks per pass.
    fn draft_batch_limit(&self) -> Option<usize> { None }
    /// The drafter's per-token score format; `None` for a token-only drafter.
    fn draft_head_kind(&self) -> cuteafd_core::HeadScore { cuteafd_core::HeadScore::None }
    /// Enable readback for selector-backed drafters; trained heads already provide it.
    /// Turn on the drafter readbacks `score_readback` asks for: `scored` per-token
    /// scores for the policy and the trace, `traced` the selector feature vector.
    fn configure_draft_scores(&self, _traced: bool, _scored: bool) {}
    /// Scores of the request's current proposal.
    fn draft_head<'d>(&self, _draft: &'d Self::Draft) -> Option<&'d [f32]> { None }
    fn accept(&self, verified: &mut [Verified<'_, Self::Placement, Self::Draft, Self::History>],
        speculative: bool) -> Result<()>;
    /// Runs `at` on the online expert map, inside the guard that stops the engine after an error: `at.run(map)`, where `map`
    /// is `None` if the launch has no such map. The scheduler alone says when. Only [`Boundary::Idle`] and [`Boundary::Order`] have something to wait for.
    fn at_expert_boundary(&self, _at: Boundary) -> Result<Next> { Ok(Next::default()) }
    /// [`boundary::release`](crate::shared::experts::cache::boundary::release) on the same map, without the guard: a round that
    /// failed lets go too.
    fn release_expert_map(&self) {}
    /// Drop any unaccepted replay owned by this request before its storage is released.
    fn cancel(&self, _placement: &Self::Placement) -> Result<()> { Ok(()) }
    /// Guard host/device consumption of live device outputs queued by a preceding
    /// engine step (such as `selector.select`, logit readback, or probe row
    /// recording after `verify_device` / `prefill_device`). Backends whose
    /// submission guard ends when the step returns (like MiMo's
    /// `MimoEngine::submit`) override this so a post-step CUDA or selection
    /// failure terminally aborts, drains compute/link streams, and latches
    /// quarantine state before `release_failed` can recycle pages or slots.
    fn guard_step_consumer<T>(&self, body: impl FnOnce() -> Result<T>) -> Result<T>
    where
        Self: Sized,
    {
        body()
    }
    /// Map a media admission/encoding error to the client-facing failure.
    /// Backends that sanitize raw encoder internals override this while keeping
    /// detailed reasons in server logs.
    fn media_failure(&self, error: cuteafd_engine::media::MediaError) -> NativeFailure {
        media_failure(error)
    }
    /// Page boundaries constrain packing and verify windows even when the backend
    /// seals accepted pages itself, as Inkling does.
    fn bms_pages(&self) -> bool { self.bms_sealer().is_some() }
    /// Only backends delegating accepted-page seals to the scheduler supply this.
    fn bms_sealer(&self) -> Option<&dyn BmsPageSealer> { None }
    /// Opt-in primary elastic VMM wakeup notifier (`None` when `ELASTIC_VMM=off` or non-elastic).
    fn elastic_vmm_wakeup(&self) -> Option<std::sync::Arc<tokio::sync::Notify>> { None }
    /// Optional periodic idle-evict poll cadence while the primary scheduler is idle.
    fn elastic_vmm_idle_poll_interval(&self) -> Option<Duration> { None }
    /// Poll elastic VMM wake/completion/idle-evict events on the primary scheduler thread
    /// strictly between complete step submissions and inside the idle receive loop.
    fn poll_elastic_vmm(
        &self,
        _cache: &mut PrefixCache<HostCopyEngine<'a>, Self::Meta>,
        _family: &Self::Prefix,
    ) -> Result<()> {
        Ok(())
    }
    /// Execute deterministic bounded elastic VMM shutdown when the primary scheduler exits.
    fn shutdown_elastic_vmm(
        &self,
        _cache: &mut PrefixCache<HostCopyEngine<'a>, Self::Meta>,
        _family: &Self::Prefix,
    ) -> Result<()> {
        Ok(())
    }
    /// Elastic sidecar pre-admission hook: wakes a `Cold` sidecar slot (with bounded
    /// `SIDECAR_STAGE_TIMEOUT_MS` wait, 32 MiB chunked H2D weight upload, and
    /// `reinit_persistent_state`) before a request enters prefix admission. Returns `Err(reason)`
    /// to fail closed with HTTP 503 (`Retry-After: 1`) without faulting the worker loop.
    fn prepare_request_for_elastic_sidecar(
        &self,
        _cache: &mut PrefixCache<HostCopyEngine<'a>, Self::Meta>,
        _family: &Self::Prefix,
    ) -> std::result::Result<(), String> {
        Ok(())
    }
    /// Elastic sidecar generation-bound `LaunchGate` guard acquired around every GPU step
    /// (admission/restore, prefill+select+capture, decode+select+commit). `Ok(None)` for
    /// non-elastic engines (zero overhead). `Err(reason)` when evicted under primary KV pressure.
    fn enter_step_gate(&self) -> std::result::Result<Option<cuteafd_engine::elastic::LaunchGuard>, String> {
        Ok(None)
    }
    /// Notify an elastic sidecar backend of its current live request count (`active + stalled + prefills`).
    fn on_active_requests_changed(&self, _active_count: usize) {}
    /// Optional shutdown stop signal for an independent-thread elastic sidecar worker so
    /// `deterministic_bounded_shutdown` exits its idle/busy loop immediately without waiting on
    /// external `mpsc::Sender` clones held by HTTP middleware.
    fn elastic_sidecar_stop_signal(
        &self,
    ) -> Option<(std::sync::Arc<std::sync::atomic::AtomicBool>, std::sync::Arc<tokio::sync::Notify>)> {
        None
    }
    /// Opt-in `#1521` Landing 1 KV tiering runtime constructed strictly inside scheduler
    /// initialization when `args.kv_tier != Off`.
    ///
    /// - When `args.kv_tier == Off` (default), the scheduler never calls this hook (zero overhead,
    ///   100% unchanged v10 serving).
    /// - When `args.kv_tier != Off`, returning `Ok(None)` fails closed before readiness so an
    ///   explicit `--kv-tier spark|spark-ddr5|host-ddr5|ddr5` request can never silently degrade
    ///   to disabled mode.
    fn build_kv_tier_runtime(
        &self,
        args: &PrefixArgs,
        family: &Self::Prefix,
        cache: &mut PrefixCache<HostCopyEngine<'a>, Self::Meta>,
    ) -> Result<Option<crate::shared::kv_paging::KvTierRuntime<'a, HostCopyEngine<'a>, Self::Meta>>> {
        crate::shared::kv_paging::build_shared_kv_tier_runtime_for_library(
            args,
            self.library(),
            family,
            cache,
            None,
        )
    }
}


use cuteafd_engine::media::{MediaAdmission, MediaPoll, MediaReady, MediaWaiter};
use crate::shared::probe;
use crate::shared::token_io::{RowResult, SelectBatch, SelectPlacement, TokenSelector};
use cuteafd_engine::prefix::{AdmissionPoll, After, PointPlan, PrefixCache, PrefixFamily, SnapshotKind, UnmarkedTurn};
use crate::shared::draft::history::{self, Policy, Proposal};
use crate::shared::prefill_share::{add_phases, isolated_phases, Chunk, DecodeShareArgs, PrefillQueue};
use anyhow::Context;
use cuteafd_api::openai::{
    InferenceChunk, InferenceFinishReason, NativeFailure,
    PromptUsage,
};
use crate::shared::console;
use crate::shared::loop_abort::{LoopAbort, LoopAbortConfig};
use crate::shared::serve::lanes::{self, LaneCommit, LaneLease, LaneSet};
use crate::shared::kv_reserve::{reserved_drafts, Holding, Reserve, Reserving};
use crate::shared::bms_seal::{append_pieces, commit_seals, seal_commits, BmsPageSealer};
use crate::shared::draft::length::DraftLength;
use cuteafd_engine::reserve::Lease;
use std::sync::Mutex;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;


/// Qwen4 MoE uses a token-ID protocol (control IDs are distinct from ordinary
/// marker spellings). Other Qwen scheduler users retain text detokenization.
enum Output {
    TokenIds,
    Text { decoder: cuteafd_loader_io::StreamingTokenDecoder, buffered: usize },
}

impl Output {
    fn for_family(family: &str, snapshot: &Path) -> Result<Self> {
        if family == "qwen4_moe" {
            Ok(Self::TokenIds)
        } else {
            Ok(Self::Text {
                decoder: cuteafd_loader_io::streaming_token_decoder(snapshot, false)?,
                buffered: 0,
            })
        }
    }
}

struct PendingPromptCapture {
    rows: Vec<u32>,
    spans: Vec<cuteafd_engine::media::MediaSpan>,
    after: After,
    session: Option<String>,
}

struct Active<'a, P: Placement, D> {
    job: NativeRequest,
    /// Prompt and generated tokens, for copy-window drafts.
    history: Vec<u32>,
    keyed_history: Vec<u32>,
    constraint: Option<crate::shared::constraints::State<'a>>,
    placement: P,
    /// Family draft continuation.
    draft: D,
    /// Drafts proposed and accepted, verify cycles.
    proposed: usize,
    accepted: usize,
    cycles: usize,
    /// The logit row that produced the last token, once the request finished
    /// normally (EOS or max_tokens with the client still there): what follows
    /// its `Turn` snapshot.
    turn: Option<Vec<f32>>,
    /// Prompt snapshot deferred on a continuing decode request while a KV-tier eviction was in
    /// progress: retried while the placement can still reach its frontier (`capture_reach`), or
    /// explicitly counted and logged once the frontier moves past `capture_reach` or on retire.
    pending_prompt_capture: Option<PendingPromptCapture>,
    capacity: usize,
    lease: Lease,
    next: u32,
    output: Output,
    generated: usize,
    started: Instant,
    /// Admission order, for traces.
    id: u64,
    ticket: console::Ticket,
    /// Loop abort: the per-request guard, built at admission from the live knobs.
    loop_abort: LoopAbort,
    /// The last emitted token tripped the loop guard (suppresses turn retention).
    looped: bool,
}

/// Commits a selected token to the request's grammar.
fn take(constraint: Option<&mut crate::shared::constraints::State<'_>>, selected: &RowResult) -> Result<u32> {
    let token = selected.as_ref().map_err(|e| anyhow::anyhow!("sampling: {e:?}"))?.token;
    if let Some(state) = constraint {
        state.accept(token)?;
    }
    Ok(token)
}

/// Selects (and commits) a token from host logits: a whole-prompt prefix hit's retained row.
fn select_host(
    constraint: Option<&mut crate::shared::constraints::State<'_>>,
    sampling: cuteafd_core::TargetSamplingParams,
    logits: &[f32],
    position: u64,
    stop_token_ids: &[u32],
    policy: cuteafd_core::StopPolicy,
) -> Result<u32> {
    crate::shared::token_io::select_host_with_stop(
        constraint, sampling, logits, position, stop_token_ids, 0, policy,
    )
}

impl<P: Placement, D> Reserving for Active<'_, P, D> {
    type Placement = P;
    fn lease(&self) -> &Lease { &self.lease }
    fn committed(&self) -> usize { self.placement.len() }
    fn produced(&self) -> usize { self.generated }
    fn placement(&self) -> &P { &self.placement }
    fn placement_mut(&mut self) -> &mut P { &mut self.placement }
    fn closed(&self) -> bool { self.job.events.is_closed() }
}

impl<P: Placement, D> Active<'_, P, D> {
    fn send(&self, chunk: InferenceChunk) -> Result<()> {
        self.job.events.send(Ok(chunk)).map_err(|_| anyhow::anyhow!("client went away"))
    }

    /// A request ending here has no decode round. Retain its prompt before
    /// retirement, just as we do before admitting a continuing request.
    fn emit_first(&mut self, retain_prompt: impl FnOnce(&P), requests: &mut u64, generated_total: &mut u64) -> bool {
        let token = self.next;
        let emitted = self.emit(token);
        self.ticket.first(token);
        retain_prompt(&self.placement);
        crate::shared::serve::retire_first(emitted, &self.job.events, &mut self.ticket, self.generated, requests, generated_total)
    }

    /// Keep the model's own split of its reply for the next prompt.
    fn keep_reply(&self, tokenizer: &cuteafd_loader_io::LoadedTokenizer) -> Result<()> {
        let (prompt, reply) = self.history.split_at(self.history.len() - self.generated);
        if self.placement.spans().is_empty() { return tokenizer.keep_reply(prompt, reply); }
        // The history holds expanded media; the next prompt is encoded before its expansion.
        tokenizer.keep_reply(&self.job.encode_prompt(tokenizer)?, reply)
    }

    /// Streams each selected token once in the family's output representation;
    /// returns true when the request is finished.
    fn emit(&mut self, token: u32) -> Result<bool> {
        probe::token(&self.job.probe, token);
        self.history.push(token);
        self.keyed_history.push(token);
        let generated_before = self.generated;
        self.generated += 1;
        let policy = self.job.stop_policy();
        self.looped = self.loop_abort.push_with_policy(token, generated_before, policy);
        let is_stop_token = self.job.stop_token_ids.contains(&token);
        let suppressed = policy.eos_stop_suppressed(generated_before);
        // A grammar that accepted one of its stop tokens ends the request unless
        // stop is suppressed, in which case drop the finished grammar and continue
        // unconstrained rather than halting early.
        let grammar_terminated = self.constraint.as_ref().is_some_and(|state| state.terminated());
        if grammar_terminated && suppressed {
            self.constraint = None;
        }
        if suppressed && (is_stop_token || grammar_terminated) {
            self.job.finish_detail.note_suppressed_stop(generated_before);
        }
        let stop = !suppressed && (is_stop_token || grammar_terminated);
        let chunk = match &mut self.output {
            // Emit the original stop/control ID too: the API token parser owns
            // interpretation of that ID, and counts it exactly once.
            Output::TokenIds => Some(InferenceChunk::Token { token_id: token }),
            Output::Text { decoder, buffered } => {
                *buffered += 1;
                if is_stop_token || grammar_terminated || stop {
                    None
                } else if let Some(content) = decoder.step(token)? {
                    Some(InferenceChunk::Text { content, content_tokens: std::mem::take(buffered) })
                } else {
                    None
                }
            }
        };
        if let Some(chunk) = chunk {
            self.send(chunk)?;
        } else if self.job.events.is_closed() {
            anyhow::bail!("client went away");
        }
        let finish = if stop {
            Some(InferenceFinishReason::Stop)
        } else if self.looped || self.generated >= self.job.max_tokens || self.placement.len() + 1 >= self.capacity {
            Some(InferenceFinishReason::Length)
        } else {
            None
        };
        let Some(finish) = finish else {
            self.next = token;
            return Ok(false);
        };
        self.finish(finish)?;
        Ok(true)
    }

    /// Only text-mode requests have a decoder tail. Token mode already sent
    /// every sampled ID, so emitting any text or stop token here is incorrect.
    fn finish(&mut self, finish: InferenceFinishReason) -> Result<()> {
        let tail = match &mut self.output {
            Output::TokenIds => None,
            Output::Text { decoder, buffered } => {
                let content = decoder.finish()?.unwrap_or_default();
                (!content.is_empty() || *buffered > 0).then(|| InferenceChunk::Text {
                    content, content_tokens: *buffered,
                })
            }
        };
        if let Some(chunk) = tail { self.send(chunk)?; }
        self.ticket.finishing();
        self.send(InferenceChunk::Finish { finish_reason: finish })
    }
}

/// The bounded verify shapes of an exact-row graph path, for a step of `rows` rows over
/// `anchors` sequences: every count up to eight rows (one sequence's whole block), and above
/// that only multiples of four, never fewer than the anchors.
pub fn exact_row_shape(rows: usize, anchors: usize) -> usize {
    if rows <= 8 { rows } else { (rows / 4 * 4).max(anchors).max(8) }
}

/// Row trimming preserves every anchor and each proposal's prefix.
pub fn trim_copy_rows(sequences: &mut [Vec<u32>], limit: usize) {
    let mut rows: usize = sequences.iter().map(Vec::len).sum();
    while rows > limit {
        let Some((index, _)) = sequences.iter().enumerate().filter(|(_, rows)| rows.len() > 1)
            .max_by_key(|(_, rows)| rows.len()) else { break };
        sequences[index].pop();
        rows -= 1;
    }
}

/// Why a prefill member is being retired; selects its cleanup path.
#[derive(Debug, PartialEq, Eq)]
enum PrefillFailure {
    /// An error confined to this member; the shared pass completed.
    Local,
    /// A client departed after a committed chunk; committed rows may be parked.
    Cancelled,
    /// The shared pass failed: never park, drain before release, quarantine if draining fails.
    FailedPass,
    /// An elastic sidecar was evicted under urgent primary KV pressure: return HTTP 503 and
    /// release CPU page/slot accounting without touching unmapped device memory.
    Evicted,
}

/// An admitted prompt waiting for its remaining prefill chunks.
struct Prefill<'a, P, D> {
    job: NativeRequest,
    constraint: Option<crate::shared::constraints::State<'a>>,
    tokens: Vec<u32>,
    keys: cuteafd_engine::media::MediaKeys,
    /// Prompt tokens prefilled so far (from the prefix cache's restore point).
    done: usize,
    /// Rows restored from the prefix cache.
    resume: usize,
    /// Chunk ends and intermediate snapshot points (`cuteafd_engine::prefix::plan_points`).
    plan: PointPlan,
    /// Intermediate checkpoint frontiers whose capture was deferred because a KV-tier eviction
    /// was still in progress; retried before the next chunk while within `capture_reach`, or
    /// counted and logged when expired/retired.
    pending_points: Vec<usize>,
    /// Chunks prefilled so far.
    chunks: usize,
    failure: PrefillFailure,
    placement: P,
    capacity: usize,
    lease: Lease,
    seq: D,
    /// A whole-prompt prefix hit's retained logits (its first token is selected from them).
    logits: Option<Vec<f32>>,
    /// The first generated token, selected after the last chunk, and that
    /// row's logits when a prompt snapshot will keep them.
    first: Option<u32>,
    prompt_row: Option<Vec<f32>>,
    started: Instant,
    /// The prompt's table rows being read ahead; commits follow `done`.
    ahead: Option<cuteafd_loader_io::LookaheadHandle>,
    /// Seconds in this prompt's chunks, and their engine phases.
    busy: f64,
    phases: [f64; 2],
    id: u64,
    ticket: console::Ticket,
}

impl<P, D> Prefill<'_, P, D> {
    /// Prompt rows still to prefill (none for a whole-prompt hit). A prompt whose client
    /// left counts none, so its next turn, which releases it, comes first.
    fn remaining(&self) -> usize {
        if self.job.events.is_closed() { 0 } else { self.tokens.len() - self.done }
    }
}

/// The scheduler's prefill queue: fewest rows left first, so a burst of long prompts
/// finishes one by one instead of all at its end (#790); chunks are cut as before.
fn prefill_queue<'a, P, D>(share: DecodeShareArgs) -> Result<PrefillQueue<Prefill<'a, P, D>>> {
    Ok(share.queue()?.shortest_first(Prefill::remaining))
}

fn peek_prompt<'a, B: Backend<'a>>(engine: &B, cache: &PrefixCache<HostCopyEngine<'a>, B::Meta>,
    neural: bool, prompt: &Prompt) -> usize {
    if probe::cold(&prompt.job.probe) { return 0; }
    let neural = effective_neural(neural, &prompt.job.probe);
    if engine.needs_snapshot_filter(neural) {
        cache.peek_media_compatible(prompt.keys.tokens(), prompt.keys.spans(), true,
            &|saved, frontier| engine.snapshot_compatible(saved, frontier, neural))
    } else {
        cache.peek_media(prompt.keys.tokens(), prompt.keys.spans(), true)
    }
}

/// Wait only for an actual planned capture in a live text prefill. This is a
/// scheduling hint. Admission still selects and validates the deepest snapshot.
fn shared_producer<P, D>(queue: &PrefillQueue<Prefill<'_, P, D>>, tokens: &[u32], point: usize,
    resume: usize) -> Option<u64> {
    if tokens.len() <= point || resume >= point || point < cuteafd_engine::prefix::SHARED_START_MIN_TOKENS { return None; }
    let start = tokens.get(..point)?;
    queue.iter().find(|p| p.done < point && p.job.probe.is_none() && p.keys.spans().is_empty()
        && !p.job.events.is_closed() && p.plan.points.iter().any(|&(_, at)| at == point)
        && p.tokens.starts_with(start)).map(|p| p.id)
}

/// Followers own no slots or KV. A failed or cancelled producer disappears
/// from the queue. Crossing the point wakes followers even if capture failed.
struct Follower<T> {
    producer: u64,
    point: usize,
    ready: T,
}

/// Follow-up prompt parked non-head-of-line while a matching retiring snapshot finishes publishing
/// out of `deferred_captures`, so unrelated queued prompts keep admitting immediately without
/// blocking behind it (`#53410` `[NIT] #7`).
struct DeferredCaptureWaiter<T> {
    capture_id: u64,
    ready: T,
}

fn wake_deferred_capture_waiter<P, T>(
    waiters: &mut Vec<DeferredCaptureWaiter<T>>,
    deferred: &std::collections::VecDeque<DeferredKvTierCapture<P>>,
) -> Option<T> {
    let index = waiters
        .iter()
        .position(|w| !deferred.iter().any(|c| c.id == w.capture_id))?;
    Some(waiters.remove(index).ready)
}

fn wake_follower<P, D, T>(followers: &mut Vec<Follower<T>>, queue: &PrefillQueue<Prefill<'_, P, D>>)
    -> Option<T> {
    let index = followers.iter().position(|f| !queue.iter().any(|p| p.id == f.producer
        && p.done < f.point && !p.job.events.is_closed()))?;
    Some(followers.remove(index).ready)
}

/// Count followers and deferred-capture waiters against the concurrency limit before polling more
/// input. Only Empty can defer. Every wake (including a skipped capture or cancellation) goes
/// straight to normal admission, even if another matching producer exists.
fn poll_admission<P, D, T>(
    kv: AdmissionPoll<T>,
    followers: &mut Vec<Follower<T>>,
    queue: &PrefillQueue<Prefill<'_, P, D>>,
    deferred_waiters: usize,
    remaining: usize,
    wake_capture: impl FnOnce() -> Option<T>,
) -> AdmissionPoll<T> {
    slot_admission::dispatch(kv, followers.len().saturating_add(deferred_waiters) < remaining,
        wake_capture, || wake_follower(followers, queue))
}

/// Park a newly ready plain-text request behind a live producer whose shared-start
/// snapshot will cover it; otherwise return it for immediate admission.
#[allow(clippy::too_many_arguments)]
fn maybe_follow<'a, B: Backend<'a>>(
    engine: &B,
    cache: &mut PrefixCache<HostCopyEngine<'a>, B::Meta>,
    prefix: &PrefixArgs,
    starts: &crate::shared::prefix::MessageStarts,
    prefills: &PrefillQueue<Prefill<'_, B::Placement, B::Draft>>,
    followers: &mut Vec<Follower<MediaReady<Prompt>>>,
    neural: bool,
    ready: MediaReady<Prompt>,
) -> Option<MediaReady<Prompt>> {
    let prompt = ready.job();
    if cache.enabled()
        && !prefills.is_empty()
        && !ready.cold()
        && prompt.job.probe.is_none()
        && prompt.keys.spans().is_empty()
    {
        if let Some(point) = prefix.shared_start(&prompt.tokens, starts) {
            // The media waiter's earlier peek can be stale after queueing.
            cache.tick();
            let resume = peek_prompt(engine, cache, neural, prompt);
            if let Some(producer) = shared_producer(prefills, &prompt.tokens, point, resume) {
                followers.push(Follower { producer, point, ready });
                return None;
            }
        }
    }
    Some(ready)
}

impl<P: Placement, D> Prefill<'_, P, D> {
    fn commit_chunk(&mut self, end: usize, outcome: Result<()>) -> Result<()> {
        outcome?;
        self.done = end;
        if let Some(ahead) = &self.ahead { ahead.commit(end as u64); }
        // Check even if this member had no callback, or disconnected after its head.
        if self.job.events.is_closed() {
            self.failure = PrefillFailure::Cancelled;
            anyhow::bail!("client went away");
        }
        Ok(())
    }

    fn retire<M: Clone + Default, F: PrefixFamily<M, Placement = P>, E: cuteafd_hostcache::copy::CopyEngine>(
        &mut self, family: &F, cache: &mut PrefixCache<E, M>,
        mut kv_tier: Option<&mut crate::shared::kv_paging::KvTierRuntime<'_, E, M>>,
        eviction_stepped_this_tick: &mut bool,
        next_deferred_capture_id: &mut u64,
        slots: &mut Vec<i32>, name: &str,
        error: &anyhow::Error, cancel: impl FnOnce() -> Result<()>,
    ) -> Result<Option<DeferredKvTierCapture<P>>>
    where
        P: Clone,
    {
        for point in self.pending_points.drain(..) {
            cache.note_capture_skip();
            if let Some(tier) = kv_tier.as_deref_mut() {
                tier.record_prompt_capture_skipped_blocked();
            }
            tracing::warn!(
                point,
                failure = ?self.failure,
                "deferred prefill checkpoint snapshot dropped on prefill retirement while kv_tier eviction remained in progress"
            );
        }
        if self.failure == PrefillFailure::Evicted {
            tracing::warn!("elastic sidecar prefill evicted: {error:#}");
            let _ = self.job.events.send(Err(NativeFailure::ElasticUnavailable(format!("{error:#}"))));
            slots.push(self.placement.slot());
            cache.pool_mut_release_evicted(self.placement.units());
            return Ok(None);
        }
        if self.failure == PrefillFailure::Cancelled {
            self.ticket.cancel();
            if self.placement.len() == self.done && self.done > self.resume && !probe::cold(&self.job.probe) {
                let capture_blocked = kv_tier.as_deref_mut().is_some_and(|tier| {
                    !try_ensure_capture_room(
                        tier,
                        cache,
                        family,
                        SnapshotKind::Prompt,
                        eviction_stepped_this_tick,
                    )
                });
                if capture_blocked {
                    let id = *next_deferred_capture_id;
                    *next_deferred_capture_id = next_deferred_capture_id.saturating_add(1);
                    return Ok(Some(DeferredKvTierCapture {
                        id,
                        kind: SnapshotKind::Prompt,
                        park: true,
                        rows: self.keys.tokens()[..self.done].to_vec(),
                        spans: self.keys.spans().to_vec(),
                        after: After::default(),
                        session: self.ticket.session(),
                        placement: self.placement.clone(),
                        generated: 0,
                    }));
                }
                cache.capture_session(self.ticket.session());
                if let Err(error) = capture_with_kv_tier_drop_tracking(
                    cache,
                    family,
                    kv_tier,
                    SnapshotKind::Prompt,
                    true,
                    &self.keys.tokens()[..self.done],
                    self.keys.spans(),
                    &self.placement,
                    After::default(),
                ) {
                    tracing::warn!("parking a cancelled prefill: {error:#}");
                }
            }
        } else {
            tracing::warn!("prefill failed: {error:#}");
            let _ = self.job.events.send(Err(NativeFailure::Worker(format!("{error:#}"))));
        }
        if self.failure == PrefillFailure::FailedPass {
            release_failed(family, cache, slots, &self.placement, cancel)?;
        } else {
            release(family, cache, slots, &self.placement, name, cancel);
        }
        Ok(None)
    }
}

/// Per-cycle step costs for policy work (`CUTEAFD_SPECULATION_TRACE=path`, JSON lines).
struct Trace(crate::shared::speculation_trace::Trace);

impl Trace {
    fn open() -> Result<Option<Self>> {
        Ok(crate::shared::speculation_trace::Trace::open()?.map(Self))
    }

    fn cycle(&mut self, line: impl serde::Serialize + Send + 'static) {
        if let Err(error) = self.0.write(line) {
            tracing::warn!("trace: {error:#}");
        }
    }
}

/// Gives a finished or failed sequence's units and state slot back.
fn release<P: Placement, M: Clone + Default, F: PrefixFamily<M, Placement = P>,
    E: cuteafd_hostcache::copy::CopyEngine>(family: &F, cache: &mut PrefixCache<E, M>, slots: &mut Vec<i32>,
    placement: &P, family_name: &str, cancel: impl FnOnce() -> Result<()>) {
    if let Err(error) = cancel() {
        tracing::error!(%error, family = family_name, "cancel failed; sequence units and state slot quarantined");
        return;
    }
    if let Err(error) = cache.release(family, placement.units()) {
        tracing::error!(%error, family = family_name, "releasing sequence units");
        return;
    }
    slots.push(placement.slot());
}

/// Binding follows prefix restore but precedes Ready. Failed bindings never
/// publish success, and only the existing cancellation/release path recycles them.
fn bound_before_ready(bound: Result<()>, release: impl FnOnce(),
    events: &mpsc::UnboundedSender<std::result::Result<InferenceChunk, NativeFailure>>) -> bool {
    match bound {
        Ok(()) => true,
        Err(error) => {
            release();
            let _ = events.send(Err(NativeFailure::Worker(format!("request binding: {error:#}"))));
            false
        }
    }
}

/// Verify and selection can fail before synchronizing their streams. Cache
/// dirtiness tracks prefix copies, not backend writes, so drain unconditionally.
/// On either failure, retain both the page references and the state slot.
fn release_failed<P: Placement, M: Clone + Default, F: PrefixFamily<M, Placement = P>,
    E: cuteafd_hostcache::copy::CopyEngine>(family: &F, cache: &mut PrefixCache<E, M>,
    slots: &mut Vec<i32>, placement: &P, cancel: impl FnOnce() -> Result<()>)
    -> std::result::Result<(), cuteafd_engine::prefix::PrefixError> {
    cancel().map_err(|source| cuteafd_engine::prefix::PrefixError::Family {
        what: "failed step cancel", source: source.into(),
    })?;
    family.drain().map_err(|source| cuteafd_engine::prefix::PrefixError::Family {
        what: "failed step drain", source,
    })?;
    cache.release(family, placement.units())?;
    slots.push(placement.slot());
    Ok(())
}

/// Retires an active decode request isolated by `KvPagingError::FrameQuarantined` (Review #5389 #4):
/// cancels backend replay state, drains the family before touching pool pages, releases ONLY the
/// request's non-quarantined (healthy) pages back to `PrefixCache` (retaining every quarantined
/// page permanently pinned in `pool` even if this request was its sole remaining reference), and
/// records the state slot as permanently quarantined on `tier`.
pub(crate) fn retire_quarantined_request<
    P: Placement,
    M: Clone + Default,
    F: PrefixFamily<M, Placement = P>,
>(
    family: &F,
    cache: &mut PrefixCache<HostCopyEngine<'_>, M>,
    tier: &mut crate::shared::kv_paging::KvTierRuntime<'_, HostCopyEngine<'_>, M>,
    placement: &P,
    family_name: &str,
    cancel: impl FnOnce() -> Result<()>,
) {
    tier.record_quarantined_state_slot(placement.slot());
    if let Err(error) = cancel() {
        tracing::error!(
            %error,
            family = family_name,
            slot = placement.slot(),
            "cancel failed during FrameQuarantined isolation; retaining all sequence units and state slot"
        );
        return;
    }
    if let Err(error) = family.drain() {
        tracing::error!(
            %error,
            family = family_name,
            slot = placement.slot(),
            "drain failed during FrameQuarantined isolation; retaining all sequence units and state slot"
        );
        return;
    }
    let healthy_pages: Vec<u32> = placement
        .units()
        .iter()
        .copied()
        .filter(|&p| {
            !tier
                .coordinator()
                .fences()
                .is_quarantined(p, u64::from(cache.pool().generation(p)))
        })
        .collect();
    if !healthy_pages.is_empty() {
        if let Err(error) = cache.release(family, &healthy_pages) {
            tracing::error!(
                %error,
                family = family_name,
                slot = placement.slot(),
                "releasing healthy units of quarantined sequence failed"
            );
        }
    }
}

#[derive(Clone, Copy, Default, serde::Serialize)]
struct VerifyBucket {
    steps: u64,
    speculative_steps: u64,
    verify_ms_sum: f64,
    verify_ms_max: f64,
}

struct VerifyStats {
    real: Vec<VerifyBucket>,
    bucket: Vec<VerifyBucket>,
    output_tokens: u64,
    drafted_tokens: u64,
    accepted_drafts: u64,
}

impl VerifyStats {
    fn new(decode_rows: usize) -> Self {
        Self { real: vec![VerifyBucket::default(); decode_rows + 1],
            bucket: vec![VerifyBucket::default(); decode_rows + 1],
            output_tokens: 0, drafted_tokens: 0, accepted_drafts: 0 }
    }

    fn record(&mut self, rows: usize, bucket: usize, spec: bool, ms: f64) {
        // The decode budget bounds real rows, but the backend can pad to a wider bucket.
        if bucket >= self.bucket.len() {
            self.bucket.resize(bucket + 1, VerifyBucket::default());
        }
        for entry in [&mut self.real[rows], &mut self.bucket[bucket]] {
            entry.steps += 1;
            entry.speculative_steps += u64::from(spec);
            entry.verify_ms_sum += ms;
            entry.verify_ms_max = entry.verify_ms_max.max(ms);
        }
    }

    fn snapshot(&self) -> serde_json::Value {
        let timing = |entries: &[VerifyBucket]| entries.iter().enumerate().filter(|(_, v)| v.steps > 0)
            .map(|(rows, value)| (rows.to_string(), *value)).collect::<std::collections::BTreeMap<_, _>>();
        let rows = self.real.iter().enumerate().filter(|(_, v)| v.steps > 0)
            .map(|(rows, value)| (rows.to_string(), value.steps)).collect::<std::collections::BTreeMap<_, _>>();
        serde_json::json!({"rows": rows, "by_real_rows": timing(&self.real), "by_bucket": timing(&self.bucket),
            "verification_rounds": self.real.iter().map(|b| b.steps).sum::<u64>(),
            "output_tokens": self.output_tokens, "drafted_tokens": self.drafted_tokens,
            "accepted_drafts": self.accepted_drafts,
            "timing_scope": "serving verify plus token selection host wall; existing synchronization boundary; excludes draft and commit; cumulative attempts including errors"})
    }
}

#[cfg(test)]
mod verify_tests {
    #[test]
    fn exact_row_shapes_are_bounded_and_keep_every_anchor() {
        use super::exact_row_shape;
        for rows in 1..=8 { assert_eq!(exact_row_shape(rows, 1), rows); }
        for (rows, anchors, shape) in [(9, 1, 8), (11, 8, 8), (12, 8, 12), (37, 8, 36), (64, 8, 64), (63, 8, 60),
            (13, 13, 13), (14, 13, 13), (17, 13, 16)] {
            assert_eq!(exact_row_shape(rows, anchors), shape, "{rows} rows, {anchors} anchors");
        }
        // Eight sequences over a 64-row step reach at most fifteen shapes.
        let shapes: std::collections::BTreeSet<_> = (8..=64).map(|rows| exact_row_shape(rows, 8)).collect();
        assert_eq!(shapes.len(), 15);
        for rows in 1..=128 { for anchors in 1..=rows {
            let shape = exact_row_shape(rows, anchors);
            assert!(shape <= rows && shape >= anchors.min(rows));
        } }
    }

    #[test]
    fn copy_trim_retains_mandatory_tokens_and_proposal_prefixes() {
        for sequences in 1..=16 {
            for extra in 0..=64-sequences {
                let original: Vec<Vec<u32>> = (0..sequences).map(|i| {
                    (0..=extra / sequences + usize::from(i < extra % sequences))
                        .map(|j| (i * 100 + j) as u32).collect()
                }).collect();
                let real = original.iter().map(Vec::len).sum::<usize>();
                let limit = sequences + (real - sequences) / 2;
                let mut trimmed = original.clone();
                super::trim_copy_rows(&mut trimmed, limit);
                assert_eq!(trimmed.iter().map(Vec::len).sum::<usize>(), limit);
                for (before, after) in original.iter().zip(&trimmed) {
                    assert!(!after.is_empty());
                    assert_eq!(after, &before[..after.len()]);
                }
            }
        }
    }

    #[test]
    fn per_sequence_verify_cap_bounds_each_requests_draft_room() {
        // Default: only the batch's spare rows bound a request.
        assert_eq!(super::draft_room(56, None), 56);
        // An 8-row cap counts the anchor: 7 drafts, and never more than the batch can spare.
        assert_eq!(super::draft_room(56, Some(8)), 7);
        assert_eq!(super::draft_room(3, Some(8)), 3);
        assert_eq!(super::draft_room(56, Some(1)), 0);
    }

    #[test]
    fn histogram_uses_target_decode_capacity() {
        for capacity in [1, 16, 64, 128] {
            let mut stats = super::VerifyStats::new(capacity);
            stats.record(capacity, capacity, false, 1.0);
            assert_eq!(stats.snapshot()["rows"][capacity.to_string()], serde_json::json!(1));
        }
    }

    #[test]
    fn histogram_keeps_padded_buckets_beyond_decode_capacity() {
        let mut stats = super::VerifyStats::new(40);
        stats.record(16, 16, false, 3.0);
        stats.record(33, 48, true, 12.5);
        let json = stats.snapshot();
        assert_eq!(json["rows"], serde_json::json!({"16": 1, "33": 1}));
        assert_eq!(json["by_bucket"]["16"]["steps"], 1);
        assert_eq!(json["by_bucket"]["48"]["verify_ms_sum"], 12.5);
        assert_eq!(json["by_bucket"]["48"], json["by_real_rows"]["33"]);
    }

    #[test]
    fn histogram_counts_real_and_physical_rows_at_existing_timing_boundary() {
        let mut stats = super::VerifyStats::new(64);
        assert_eq!(stats.snapshot()["rows"], serde_json::json!({}));
        stats.record(17, 24, true, 12.5);
        stats.record(24, 24, true, 10.0);
        stats.record(16, 16, false, 3.0);
        let json = stats.snapshot();
        assert_eq!(json["rows"], serde_json::json!({"16": 1, "17": 1, "24": 1}));
        assert_eq!(json["by_bucket"]["24"]["steps"], 2);
        assert_eq!(json["by_bucket"]["24"]["speculative_steps"], 2);
        assert_eq!(json["by_bucket"]["24"]["verify_ms_sum"], 22.5);
        assert_eq!(json["by_bucket"]["24"]["verify_ms_max"], 12.5);
        assert_eq!(json["by_real_rows"]["16"]["speculative_steps"], 0);
        assert_eq!(json["verification_rounds"], 3);
        assert_eq!(json["output_tokens"], 0);
        stats.output_tokens = 9;
        stats.drafted_tokens = 12;
        stats.accepted_drafts = 6;
        let json = stats.snapshot();
        assert_eq!(json["output_tokens"], 9);
        assert_eq!(json["drafted_tokens"], 12);
        assert_eq!(json["accepted_drafts"], 6);
    }
}

/// What ended the wait of a scheduler that serves no request.
#[derive(Debug, PartialEq)]
enum IdleEvent<T> {
    /// `None` once every sender is gone.
    Job(Option<T>),
    Stopped,
    Elastic,
    Experts,
}

/// What a scheduler that serves no request waits for besides the next one. An arm that is absent never ends the wait.
#[derive(Default)]
struct IdleArms<'w> {
    /// The elastic KV pool's ring, and how often it wants to be polled without one.
    elastic: Option<(&'w tokio::sync::Notify, Duration)>,
    /// A sidecar's stop signal.
    stop: Option<(&'w std::sync::atomic::AtomicBool, &'w tokio::sync::Notify)>,
    /// The online expert map.
    experts: Next,
}

impl IdleArms<'_> {
    fn only_a_request(&self) -> bool { self.elastic.is_none() && self.stop.is_none() && self.experts.is_empty() }

    /// A request goes before everything that rings at the same time; only a stop that was signalled before the wait goes before
    /// it. A ring that loses is kept for the next wait.
    async fn wait<T>(&self, receive: &mut tokio::sync::mpsc::Receiver<T>) -> IdleEvent<T> {
        async fn after(time: Option<Duration>) {
            match time {
                Some(time) => tokio::time::sleep(time).await,
                None => std::future::pending().await,
            }
        }
        let never = tokio::sync::Notify::new();
        let stopped = self.stop.map_or(&never, |(_, notify)| notify).notified();
        tokio::pin!(stopped);
        if let Some((flag, _)) = self.stop {
            stopped.as_mut().enable();
            #[cfg(test)]
            TEST_STOP_WAIT_HOOKS.with(|cell| {
                if let Some(cb) = cell.borrow_mut().as_mut().and_then(|h| h.on_enabled.take()) {
                    cb();
                }
            });
            if flag.load(std::sync::atomic::Ordering::Acquire) { return IdleEvent::Stopped; }
        }
        let event = async {
            tokio::select! {
                biased;
                job = receive.recv() => IdleEvent::Job(job),
                _ = stopped => IdleEvent::Stopped,
                _ = self.elastic.map_or(&never, |(wakeup, _)| wakeup).notified() => IdleEvent::Elastic,
                _ = self.experts.wake.as_deref().unwrap_or(&never).notified() => IdleEvent::Experts,
                _ = after(self.elastic.map(|(_, every)| every)) => IdleEvent::Elastic,
                _ = after(self.experts.again) => IdleEvent::Experts,
            }
        };
        #[cfg(test)]
        let event = await_with_pending_handshake(event);
        event.await
    }
}

/// Serving statistics for `/v1/stats`.
/// While the scheduler is busy, `/v1/stats` is rebuilt when an admission, retirement or stall
/// changes its request counts and otherwise at most every [`PUBLISH_INTERVAL`]: building it
/// (one JSON value with the prefix, media, verify and host-cache stats) cost ~90 us of host
/// time per Qwen decode step, on the critical path between steps (#552). Idle always publishes.
const PUBLISH_INTERVAL: Duration = Duration::from_millis(200);

#[derive(Default)]
struct PublishGate {
    last: Option<(Instant, [u64; 5])>,
}

impl PublishGate {
    /// `counts`: requests, generated tokens, active, prefilling and stalled requests.
    fn due(&mut self, idle: bool, counts: [u64; 5], now: Instant) -> bool {
        let due = idle || self.last.is_none_or(|(at, seen)| seen != counts
            || now.duration_since(at) >= PUBLISH_INTERVAL);
        if due { self.last = Some((now, counts)); }
        due
    }
}

#[allow(clippy::too_many_arguments)]
fn publish<E: Encoder, M: Clone + Default>(stats: &Mutex<serde_json::Value>, requests: u64, generated: u64, active: usize, prefilling: usize,
    cache: &PrefixCache<HostCopyEngine<'_>, M>, media: &MediaAdmission<Prompt, E>,
    preparer: Option<&cuteafd_api::openai::media::MediaPreparer>, verify: &VerifyStats, reserve: &Reserve, stalled: usize,
    kv_tier: Option<&crate::shared::kv_paging::KvTierRuntime<'_, HostCopyEngine<'_>, M>>, idle: bool,
    extend: impl FnOnce(&mut serde_json::Value, bool)) {
    if active == 0 && prefilling == 0 { cache.refresh_serving_stats(); }
    let prefix_stats = cache.serving_stats();
    let mut snapshot = serde_json::json!({ "draft_policy": history::snapshot(),"requests": requests, "generated_tokens": generated, "active": active,
        "prefilling": prefilling, "prefix_cache": prefix_stats, "verify": verify.snapshot(), "kv_reserve": reserve.snapshot(stalled),
        "media": media.stats(prefix_stats.media_key_collisions, preparer.map_or(0, |p| p.memo_hits()))});
    crate::shared::host_cache_stats::add_host_cache(&mut snapshot, &prefix_stats, cache.host_config());
    if let Some(tier) = kv_tier {
        snapshot["kv_tier"] = tier.stats_json();
    }
    extend(&mut snapshot, idle);
    if let Ok(mut stats) = stats.lock() {
        *stats = snapshot;
    }
    // Sampled once, outside the stats lock, after the first request retires so a
    // settled device is measured rather than a partial decode step. Silent when
    // the family publishes no reconciliation provenance or inside a sidecar scope.
    if console::is_sidecar_scope() {
        return;
    }
    if requests > 0 {
        static FIRST: std::sync::Once = std::sync::Once::new();
        crate::shared::probe::first_request(&FIRST, requests, || crate::shared::memory_report::reconcile::capture("first_request"));
    }
}


/// Message starts of the Qwen chat template: a snapshot right before one is a message boundary.
pub const MESSAGE_STARTS: [&str; 1] = ["<|im_start|>"];

fn initialize<T>(init: impl FnOnce() -> Result<T>, ready: impl FnOnce() -> Result<()>) -> Result<T> {
    let state = init()?;
    ready()?;
    Ok(state)
}

#[cfg(test)]
mod readiness_tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn publish_gate_refreshes_on_count_changes_interval_and_idle() {
        let mut gate = PublishGate::default();
        let t0 = Instant::now();
        let counts = [3, 40, 1, 0, 0];
        assert!(gate.due(false, counts, t0), "the first busy publish always runs");
        assert!(!gate.due(false, counts, t0 + Duration::from_millis(5)), "an unchanged busy step skips it");
        assert!(gate.due(false, [3, 40, 2, 0, 0], t0 + Duration::from_millis(6)), "an admission publishes");
        assert!(!gate.due(false, [3, 40, 2, 0, 0], t0 + Duration::from_millis(7)));
        assert!(gate.due(false, [4, 52, 1, 0, 0], t0 + Duration::from_millis(8)), "a retirement publishes");
        assert!(!gate.due(false, [4, 52, 1, 0, 0], t0 + Duration::from_millis(8) + PUBLISH_INTERVAL / 2));
        assert!(gate.due(false, [4, 52, 1, 0, 0], t0 + Duration::from_millis(8) + PUBLISH_INTERVAL),
            "a long busy stretch still refreshes every interval");
        assert!(gate.due(true, [4, 52, 1, 0, 0], t0 + Duration::from_millis(9) + PUBLISH_INTERVAL),
            "an idle scheduler always publishes");
    }

    #[test]
    fn idle_poll_only_precedes_blocking_receive() {
        let schedule = include_str!("scheduler.rs").split_once("\npub fn schedule").unwrap().1
            .split_once("\n#[cfg(test)]").unwrap().0;
        assert_eq!(schedule.matches("engine.poll_idle()").count(), 1);
        let (before_wait, idle) = schedule.split_once("let job = if !busy && media.is_empty() {").unwrap();
        assert!(before_wait.contains("publish(stats, requests, generated_total,"));
        let idle = idle.split_once("receive.try_recv()").unwrap().0;
        assert!(idle.split_once("engine.poll_idle()?;").unwrap().1.contains("turn.receive("));
    }

    #[test]
    fn every_publish_site_goes_through_the_gate() {
        let source = include_str!("scheduler.rs").split_once("\npub fn schedule").unwrap().1
            .split_once("\n#[cfg(test)]").unwrap().0;
        assert_eq!(source.matches("publish(stats,").count(), 2);
        assert_eq!(source.matches("if gate.due(").count(), 2);
    }

    #[test]
    fn elastic_vmm_wake_channel_wakes_idle_receive_select_without_gpu_turn_and_covers_busy_and_shutdown() -> Result<()> {
        use crate::shared::elastic_vmm::{sidecar_wake_channel, SidecarWakeEvent};
        use crate::shared::gpu_turn::SchedulerMedia;
        use std::time::{Duration, Instant};

        // 1. Structural contract on `schedule(...)`:
        //    - polls elastic VMM BOTH while busy (between step submissions) AND inside the idle select loop;
        //    - runs deterministic shutdown via `ElasticShutdownGuard` on exit;
        //    - never acquires `GpuTurn` on 1 GPU (`SchedulerMedia::receive_select` delegates directly).
        let schedule = include_str!("scheduler.rs").split_once("\npub fn schedule").unwrap().1
            .split_once("\n#[cfg(test)]").unwrap().0;
        assert!(
            schedule.matches("engine.poll_elastic_vmm(cache, family)?").count() >= 3,
            "scheduler must poll elastic VMM both in busy step loop and inside idle select loop"
        );
        assert!(schedule.contains("elastic: elastic_wakeup.as_deref().map("));
        assert!(schedule.contains("let shutdown_result = engine.shutdown_elastic_vmm(cache, family);"));
        assert!(schedule.contains("run_result.and(shutdown_result)"));
        assert!(schedule.contains("PrefillFailure::Evicted"));

        // 2. Live Tokio `receive_select` + `SidecarWakeChannel` proof (zero `GpuTurn` used):
        //    an idle primary scheduler waiting for HTTP requests wakes immediately when a
        //    sidecar worker thread posts a cold wake request, services it, and returns to wait.
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let (wake_tx, mut wake_rx) = sidecar_wake_channel();
        let wakeup = wake_rx.wakeup_notify();
        let (_req_tx, mut req_rx) = tokio::sync::mpsc::channel::<u32>(1);
        let turn = SchedulerMedia::new(None)?;

        let worker = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(10));
            let rx = wake_tx.request_wake(7).expect("wake send");
            rx.blocking_recv().expect("wake reply")
        });

        let arms = IdleArms { elastic: Some((&*wakeup, Duration::from_secs(60))), ..Default::default() };
        let started = Instant::now();
        let ev = turn.receive_select(&runtime, async {
            tokio::time::timeout(Duration::from_secs(2), arms.wait(&mut req_rx)).await
        })?;
        let ev = ev.expect("idle receive_select timed out waiting for SidecarWakeChannel wakeup");
        assert_eq!(ev, IdleEvent::Elastic, "idle receive_select must wake on SidecarWakeChannel");
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "idle wake took too long: {:?}",
            started.elapsed()
        );
        let events = wake_rx.try_drain();
        assert_eq!(events.len(), 1);
        match events.into_iter().next().unwrap() {
            SidecarWakeEvent::WakeRequest { slot_id, reply } => {
                assert_eq!(slot_id, 7);
                let _ = reply.send(Ok(1));
            }
            other => panic!("unexpected wake event: {other:?}"),
        }
        let outcome = worker.join().expect("worker thread joined");
        assert_eq!(outcome, Ok(1));
        Ok(())
    }

    #[test]
    fn only_scoring_and_cold_replay_use_score_appended() {
        let source = include_str!("scheduler.rs").split_once("\npub fn schedule").unwrap().1
            .split_once("\n#[cfg(test)]").unwrap().0;
        let calls = source.split("score_appended(engine,").skip(1)
            .map(|call| call.split_once("cache.pool()").unwrap().0
                .chars().filter(|c| !c.is_whitespace()).collect::<String>())
            .collect::<Vec<_>>();
        // Teacher-forced rows, then decode-shaped cold prompt replay, both in page pieces.
        assert_eq!(calls, ["placement,chunk,", "&mutp.placement,chunk,"]);
        assert!(source.contains("streamed_scoring, engine.bms_pages(), &mut placement"));
        let scoring = source.split_once("\npub fn score_appended").unwrap().1.split_once("\n}").unwrap().0;
        assert_eq!(source.matches("engine.score_device(").count(), 1);
        assert!(scoring.contains("append_pieces(start..start + chunk.len(), engine.bms_pages())"));
        assert!(scoring.find("engine.score_device(").unwrap() < scoring.find("seal_appends(").unwrap());
        let round = source.split_once("\nasync fn decode_round").unwrap().1;
        assert!(!round.contains("score_device("), "live decode must use the verify path");
        assert_eq!(round.matches("engine.verify_device_async(").count(), 1);
        // No probe-dependent routing or geometry anywhere in the round.
        assert!(!round.contains("probe.is_some()"));
    }

    #[test]
    fn scheduler_cancels_every_request_release_and_failed_accept() {
        let source = include_str!("scheduler.rs").split_once("\npub fn schedule").unwrap().1;
        let source = source.split_once("\nfn media_failure").unwrap().0;
        let sched_body = source.split_once("\nasync fn decode_round").unwrap().0;
        let releases = sched_body.lines().filter(|line| line.contains("release(family,")
            || line.contains("release_failed(family,") || line.contains("p.retire(family,")).collect::<Vec<_>>();
        // Admission, scoring, binding and reconcile failures, early ends and finishes.
        assert_eq!(releases.len(), 9);
        let round = include_str!("scheduler.rs").split_once("\nasync fn decode_round").unwrap().1;
        let failed = round.lines().filter(|line| line.contains("release_failed(family,")).collect::<Vec<_>>();
        assert_eq!(failed.len(), 1);
        assert!(releases.iter().chain(&failed).all(|line| line.contains("|| engine.cancel(")));
        // A failed accept cancels every member's replay through the lane commit.
        assert!(round.contains("lanes::commit(&mut Accept { engine, verified, spec, page_rows: cache.pool().page_rows() }).await?;"));
    }

    #[test]
    fn restored_request_binding_failure_precedes_ready_and_reports_to_client() {
        let source = include_str!("scheduler.rs").split_once("\npub fn schedule").unwrap().1;
        let bound = source.find("let bound = engine.bind_request(").unwrap();
        let guarded = source[bound..].find("if !bound_before_ready(").unwrap() + bound;
        let ready = source[bound..].find("InferenceChunk::Ready").unwrap() + bound;
        assert!(bound < guarded && guarded < ready);
        assert!(source[guarded..ready].contains("}, &job.events) { continue; }"));
    }

    #[test]
    fn decode_runs_as_lane_zero_of_a_shared_lane_set() {
        let schedule = include_str!("scheduler.rs").split_once("\npub fn schedule").unwrap().1
            .split_once("\nfn media_failure").unwrap().0;
        // One lane (`LaneSupport::One`): every decode round, and only it, runs on the set.
        assert_eq!(schedule.matches("lanes.run_one(|lease| decode_round(lease,").count(), 1);
        assert!(!schedule.contains("lanes.run(") && !schedule.contains("lanes.join("));
        let round = include_str!("scheduler.rs").split_once("\nasync fn decode_round").unwrap().1
            .split_once("\nfn media_failure").unwrap().0;
        assert!(round.contains("console::Step::begin(lease.index())"));
        assert!(!round.contains("engine.accept(&mut verified"), "commit goes through the lane commit");
    }

    #[test]
    fn decode_round_pins_expert_map_across_draft_pump_verify_and_unpins_before_accept() {
        let round = include_str!("scheduler.rs").split_once("\nasync fn decode_round").unwrap().1
            .split_once("\nfn media_failure").unwrap().0;
        let begin = round.find("engine.at_expert_boundary(Boundary::Hold)?;").expect("hold");
        let draft = round.find("engine.draft(").expect("draft");
        let pump = round.find("engine.at_expert_boundary(Boundary::Pump)?;").expect("pump");
        let verify = round.find("engine.verify_device_async(").expect("verify_device");
        let disarm = round.find("expert_round.disarm();").expect("expert_round.disarm");
        let commit = round.find("lanes::commit(&mut Accept").expect("lanes::commit");
        assert!(
            begin < draft && draft < pump && pump < verify && verify < disarm && disarm < commit,
            "Option C3 round lifecycle order violated: begin={begin} draft={draft} pump={pump} verify={verify} disarm={disarm} commit={commit}"
        );
        assert!(
            round.contains("impl<'a, B: Backend<'a>> Drop for ExpertRoundGuard")
                && round.contains("self.engine.release_expert_map();"),
            "RAII ExpertRoundGuard must release map pin on every error/cancel exit"
        );
    }

    #[test]
    fn sole_selector_is_observed_once_before_readiness() {
        let source = include_str!("scheduler.rs");
        let schedule = source.split_once("\npub fn schedule").unwrap().1;
        let init = schedule.split_once("= initialize(|| {").unwrap().1
            .split_once("}, initialized)?;").unwrap().0;
        let create = init.find("TokenSelector::new(").unwrap();
        let observe = init.find("engine.selector_ready(gpu_owners.selector_mut())?;").unwrap();
        assert!(create < observe);
        assert_eq!(schedule.matches("engine.selector_ready(").count(), 1);
        let hook = source.split_once("    fn selector_ready(").unwrap().1.split_once('\n').unwrap().0;
        assert!(hook.ends_with("{ Ok(()) }"), "existing families retain lazy sampler behavior");
    }

    #[test]
    fn scheduler_prefix_cache_is_initialized_before_readiness() {
        let source = include_str!("scheduler.rs");
        let schedule = source.split_once("\npub fn schedule").unwrap().1;
        let (init, ready) = schedule.split_once("}, initialized)?;").unwrap();
        assert!(init.contains("engine.prefix_cache("));
        assert!(init.contains("prefix.reserve.config("));
        assert!(init.contains("tokio::runtime::Builder::"));
        assert!(!ready.split_once("loop {").unwrap().0.contains('?'));
    }

    #[test]
    fn qwen_rewritten_assistant_history_keeps_an_exact_prefill_boundary() -> Result<()> {
        use clap::Parser;
        use cuteafd_api::openai::chat::qwen4::{ChatTemplate, QwenPromptOptions, template_context};
        use serde_json::json;
        #[derive(Parser)]
        struct Args { #[command(flatten)] prefix: PrefixArgs }
        let args = Args::parse_from(["serve", "--prefix-point-boundaries", "1"]);
        // Dense Qwen's checkpoint always drops historical thinking; Flash Next's
        // otherwise shared fixture also offers a preserve_thinking override.
        let fixture = include_str!(
            "../../../../cuteafd-api/src/openai/chat/qwen4/fixtures/qwen38_flash_next.jinja");
        let historical_thinking = "preserve_thinking is undefined or preserve_thinking is true or loop.index0 > ns.last_query_index";
        assert!(fixture.contains(historical_thinking));
        let template = ChatTemplate::new(&fixture.replace(historical_thinking,
            "loop.index0 > ns.last_query_index"))?;
        let options = QwenPromptOptions { thinking: false, tool_names: vec![],
            response_format: None };
        let mut body = json!({"messages":[{"role":"system", "content":"notes ".repeat(30)},
            {"role":"user", "content":"first question"}]});
        let first = template.render(&template_context(&body, &options).map_err(anyhow::Error::msg)?)?;
        body["messages"].as_array_mut().unwrap().extend([
            json!({"role":"assistant", "content":"answer"}),
            json!({"role":"user", "content":"next question"})]);
        let next = template.render(&template_context(&body, &options).map_err(anyhow::Error::msg)?)?;
        assert!(!next.starts_with(&first), "old thinking suffix is rewritten");
        // Byte ids stand in for text tokens; the marker positions are the rendered
        // template's real message boundaries, independent of tokenizer merges.
        let tokens = first.bytes().map(u32::from).collect::<Vec<_>>();
        let markers = first.match_indices("<|im_start|>").map(|(i, _)| i).collect::<Vec<_>>();
        let boundary = *markers.last().unwrap();
        let plan = cuteafd_engine::prefix::plan_media_points(0, tokens.len(), 4096, &markers,
            0, args.prefix.prefix_cache_min_tokens, args.prefix.points(), &[]);
        assert_eq!(plan.points, vec![(0, boundary)]);
        assert_eq!(plan.chunks, vec![boundary, tokens.len()]);
        assert!(next.starts_with(&first[..boundary]));
        // The live scheduler must use these points and retain all three frontiers.
        let source = include_str!("scheduler.rs").split_once("\npub fn schedule").unwrap().1;
        assert!(open_draft_point(&plan, 0, boundary, true));
        assert!(!open_draft_point(&plan, 0, boundary, false));
        assert!(!open_draft_point(&plan, 1, tokens.len(), true));
        for fragment in ["prefix.plan(", "finish_point(", "retain_prompt(", "SnapshotKind::Turn"] {
            assert!(source.contains(fragment), "scheduler lost {fragment}");
        }
        Ok(())
    }

    #[test]
    fn streamed_scoring_capability_is_published_before_scheduler_readiness() {
        let source = include_str!("scheduler.rs").split_once("\npub fn schedule").unwrap().1;
        let init = source.split_once("= initialize(|| {").unwrap().1.split_once("}, initialized)?;").unwrap().0;
        let capability = init.split_once("if streamed_scoring {").unwrap().1
            .split_once('}').unwrap().0;
        assert!(capability.contains("set_resolved(\"prefill-scoring\", \"streamed\")"));
    }

    #[test]
    fn scheduler_init_failure_never_publishes_ready() {
        let published = Cell::new(false);
        let result = initialize(|| -> Result<()> { anyhow::bail!("scheduler init failed") }, || {
            published.set(true);
            Ok(())
        });
        assert!(result.unwrap_err().to_string().contains("scheduler init failed"));
        assert!(!published.get());
    }

    #[test]
    fn scheduler_ready_follows_successful_initialization() -> Result<()> {
        let initialized = Cell::new(false);
        let result = initialize(|| { initialized.set(true); Ok(17) }, || {
            assert!(initialized.get());
            Ok(())
        })?;
        assert_eq!(result, 17);
        Ok(())
    }

    #[test]
    fn scheduler_reports_last_prefill_units_from_pipeline_and_single_unit_paths() -> Result<()> {
        use crate::shared::prefill_pipeline::{FfnRoute, PrefillHooks, Unit, run_prefill_units, sequence_units};
        use cuteafd_api::openai::probe::{Probe, ProbeSpec};

        struct NoopHooks;
        impl PrefillHooks for NoopHooks {
            type Ticket = ();
            fn route(&self, _: usize) -> FfnRoute { FfnRoute::Spark }
            fn begin_unit(&mut self, _: &Unit) -> Result<()> { Ok(()) }
            fn attention(&mut self, _: usize, _: &Unit) -> Result<()> { Ok(()) }
            fn local_ffn(&mut self, _: usize, _: &Unit) -> Result<()> { Ok(()) }
            fn send_experts(&mut self, _: usize, _: &Unit) -> Result<()> { Ok(()) }
            fn land_experts(&mut self, _: usize, _: &Unit, _: ()) -> Result<()> { Ok(()) }
            fn end_unit(&mut self, _: &Unit) -> Result<()> { Ok(()) }
            fn commit_unit(&mut self, _: &Unit) -> Result<()> { Ok(()) }
        }

        let seed_probe = Some(Probe::new(ProbeSpec { record_rows: 1, ..ProbeSpec::default() }));
        let ((), seed_units) = observe_prefill(|| {
            let units = sequence_units(3 * 2752, 2752, 3, 2)?;
            run_prefill_units(&mut NoopHooks, &units, 3)
        })?;
        probe::prefill_units(&seed_probe, seed_units);
        assert_eq!(seed_probe.as_ref().unwrap().record().last_prefill_units, Some(3));

        let warm_probe = Some(Probe::new(ProbeSpec { record_rows: 1, ..ProbeSpec::default() }));
        let ((), warm_units) = observe_prefill(|| Ok(()))?;
        probe::prefill_units(&warm_probe, warm_units);
        assert_eq!(warm_probe.as_ref().unwrap().record().last_prefill_units, Some(1));

        let failed_probe = Some(Probe::new(ProbeSpec { record_rows: 1, ..ProbeSpec::default() }));
        let failed: Result<((), usize)> = observe_prefill(|| anyhow::bail!("injected prefill failure"));
        assert!(failed.is_err());
        assert_eq!(failed_probe.as_ref().unwrap().record().last_prefill_units, None);

        let source = include_str!("scheduler.rs");
        let group = source.split_once("\nfn prefill_group").unwrap().1.split_once("\n#[allow(clippy::too_many_arguments)]\npub fn schedule").unwrap().0;
        let schedule = source.split_once("\npub fn schedule").unwrap().1.split_once("\n/// Lane-owned decode state").unwrap().0;
        assert!(group.contains("observe_prefill(|| engine.prefill_packed("));
        assert!(group.contains("probe::prefill_units(&p.job.probe, units)"));
        assert!(schedule.contains("PrefillUnitObserver::begin()"));
        assert!(schedule.contains("probe::prefill_units(&p.job.probe, units)"));
        assert!(schedule.contains("probe::prefill_step(&p.job.probe, count)"), "a prompt that runs alone reports its own rows");
        Ok(())
    }

    #[test]
    fn non_primary_scheduler_with_encoder_off_does_not_attach_to_primary_gpu_turn() -> Result<()> {
        let _lock = crate::shared::gpu_turn::test_process_gpu_turn_lock();
        let primary_turn = std::sync::Arc::new(crate::shared::gpu_turn::GpuTurn::new());
        let _guard = crate::shared::gpu_turn::install_process_paired_turn(primary_turn.clone());

        // Non-primary scheduler (e.g. in-process LFM3 sidecar) uses Encoder::Off
        // and passes explicit `gpu_turn: None`: it must NOT attach to primary_turn.
        let sidecar_encoder = crate::shared::qwen::Encoder::Off;
        let sidecar_resolved = resolve_scheduler_gpu_turn(&sidecar_encoder, None);
        assert!(
            sidecar_resolved.is_none(),
            "non-primary Qwen scheduler with Encoder::Off must not attach to primary GpuTurn"
        );
        let sidecar_media = crate::shared::gpu_turn::SchedulerMedia::new(sidecar_resolved.as_deref())?;

        // Primary paired scheduler with Encoder::Off passes explicit
        // `primary_process_gpu_turn(true)` and becomes the sole SchedulerTurn holder.
        let primary_encoder = crate::shared::qwen::Encoder::Off;
        let primary_resolved = resolve_scheduler_gpu_turn(
            &primary_encoder,
            crate::shared::gpu_turn::primary_process_gpu_turn(true),
        );
        assert!(
            primary_resolved
                .as_ref()
                .is_some_and(|t| std::sync::Arc::ptr_eq(t, &primary_turn)),
            "primary paired Qwen scheduler must attach explicitly to primary GpuTurn"
        );
        let primary_media = crate::shared::gpu_turn::SchedulerMedia::new(primary_resolved.as_deref())?;

        // Dropping the non-primary scheduler must NEVER close primary_turn for TTS!
        drop(sidecar_media);

        let tts_turn = primary_turn.clone();
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let tts = std::thread::spawn(move || {
            let media = tts_turn.media();
            entered_tx.send(media.closed).unwrap();
        });
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            primary_media.offer(|| Ok(()))?;
            if let Ok(closed) = entered_rx.try_recv() {
                assert!(
                    !closed,
                    "dropping non-primary scheduler must not close primary GpuTurn for TTS"
                );
                break;
            }
            assert!(Instant::now() < deadline, "TTS did not observe primary turn offer");
            std::thread::yield_now();
        }
        tts.join().unwrap();
        drop(primary_media);
        Ok(())
    }
}

fn packed_chunk<P: Placement, D>(p: &Prefill<'_, P, D>) -> Option<(usize, usize)> {
    if p.job.events.is_closed() || p.done == p.tokens.len() || p.logits.is_some()
        || !p.placement.spans().is_empty() || p.job.probe.as_ref().is_some_and(|probe|
            probe.spec.cold_steps.get(p.chunks).is_some_and(|step| step.decode)) { return None; }
    Some((p.placement.len(), p.plan.chunks.get(p.chunks).copied().unwrap_or(p.tokens.len()) - p.done))
}

/// The production scheduler splits adjacent chunks against both the row plan
/// and the family's admitted metadata planes before calling the backend. Over BMS pages
/// (`bms`) a member joins a group only as a legal BMS unit
/// ([`crate::shared::bms_seal::packable`]); one that is not runs alone, split at its page end.
#[allow(clippy::too_many_arguments)]
fn round_packed<P>(queue: &mut PrefillQueue<P>, limits: Option<crate::shared::prefill_packing::Limits>,
    budget: Option<crate::shared::prefill_packing::TableBudget>, most: usize, bms: bool,
    excluded: &std::cell::Cell<Duration>, shape: impl Fn(&P) -> Option<(usize, usize)>,
    entries: impl Fn(&P, usize) -> [usize; 2], chunk: impl FnMut(&mut [P]) -> Vec<Result<Chunk>>)
    -> Vec<(P, Result<()>)> {
    queue.round_packed_excluding(limits.map_or(0, |l| l.rows), most, excluded,
        |p| shape(p).map(|(_, rows)| rows),
        |group, next| {
            // A client can close between the row-count check and this one.
            // Never validate a subset and then submit the original group.
            let Some(shapes) = group.iter().chain([next]).map(&shape).collect::<Option<Vec<_>>>() else {
                return false;
            };
            limits.is_some_and(|limits| crate::shared::prefill_packing::plan(&shapes, &limits).is_ok())
                && (!bms || crate::shared::bms_seal::packable(&shapes))
                && budget.is_none_or(|budget| {
                    budget.fits(
                        group
                            .iter()
                            .chain([next])
                            .zip(&shapes)
                            .map(|(p, &(start, rows))| entries(p, start + rows)),
                    )
                })
        },
        chunk)
}

#[cfg(test)]
#[test]
fn v4_member_budget_splits_seventeen_short_prompts_at_c64() {
    use crate::shared::prefill_packing::{Limits, TableBudget};
    let mut queue = PrefillQueue::new(0.2).unbounded_rounds().shortest_first(|id: &usize| *id + 1);
    for id in 0..17 { queue.push(id); }
    let limits = Limits { rows: 8192, chunk_rows: 8192, max_context: 8192, taps: None };
    let mut groups = Vec::new();
    let finished = round_packed(&mut queue, Some(limits), Some(TableBudget([16, usize::MAX])),
        64, false, &Default::default(), |&id| Some((0, id + 1)), |_, _| [1, 0], |members| {
            groups.push(members.len());
            members.iter().map(|_| Ok(Chunk::Done)).collect()
        });
    assert_eq!(groups, [16, 1]);
    assert_eq!(finished.len(), 17);
    assert!(finished.iter().all(|(_, result)| result.is_ok()));
}

#[cfg(test)]
#[test]
fn packing_rechecks_a_departure_between_capacity_and_shape_validation() {
    use crate::shared::prefill_packing::Limits;
    let limits = Limits { rows: 64, chunk_rows: 64, max_context: 64, taps: None };
    for leaving in [0, 1] {
        let mut queue = PrefillQueue::new(0.2).unbounded_rounds().shortest_first(|id: &usize| *id + 1);
        for id in 0..3 { queue.push(id); }
        let (events, receiver) = tokio::sync::mpsc::unbounded_channel::<()>();
        let receiver = std::cell::Cell::new(Some(receiver));
        let mut seen = Vec::new();
        let finished = round_packed(&mut queue, Some(limits), None, 3, false, &Default::default(),
            |&id| {
                let eligible = id != leaving || !events.is_closed();
                // While sizing the second member, close either side of the candidate pair.
                if id == 1 { drop(receiver.take()); }
                eligible.then_some((0, id + 1))
            }, |_, _| [1, 1], |group| {
                seen.push(group.to_vec());
                group.iter().map(|_| Ok(Chunk::Done)).collect()
            });
        assert_eq!(finished.len(), 3);
        assert!(finished.iter().all(|(_, result)| result.is_ok()));
        if leaving == 0 {
            assert_eq!(seen, [vec![0], vec![1, 2]]);
        } else {
            assert_eq!(seen, [vec![0], vec![1], vec![2]]);
        }
    }
}

#[cfg(test)]
#[test]
fn scheduler_splits_for_metadata_capacity_before_submission() {
    use crate::shared::prefill_packing::{Limits, TableBudget};
    // Qwen4 supports at most 64 members and admits 64 full-pool table rows,
    // so use a smaller backend budget to exercise the generic split path.
    let mut queue = PrefillQueue::new(0.2).one_wave_rounds();
    let entries = [[4, 1], [4, 1], [5, 2], [4, 1], [1, 1]];
    for id in 0..entries.len() { queue.push(id); }
    let limits = Limits { rows: 32, chunk_rows: 32, max_context: 4096, taps: None };
    let budget = TableBudget([10, 2]);
    for expected in [&[0, 1][..], &[2], &[3, 4]] {
        let finished = round_packed(&mut queue, Some(limits), Some(budget), 8, false, &Default::default(),
            |_| Some((128, 1)), |&id, _| entries[id], |group| {
                assert_eq!(group, expected);
                assert!(budget.offsets(group.iter().map(|&id| entries[id])).is_ok());
                group.iter().map(|_| Ok(Chunk::Done)).collect()
            });
        assert_eq!(finished.len(), expected.len());
        assert!(finished.iter().all(|(_, result)| result.is_ok()));
    }
    assert!(queue.is_empty());
}

#[cfg(test)]
#[test]
fn scheduler_passes_current_chunk_end_to_packed_table_entries() {
    use crate::shared::prefill_packing::{Limits, TableBudget};
    // Two 100K-token prompts: full prompts exceed the 2,048-column page table together
    // (1,563 + 1,563 = 3,126 > 2,048), but their early chunks (end = 2,048 -> 32 pages each)
    // fit together easily and only split once their active chunks reach the late positions.
    let limits = Limits { rows: 4096, chunk_rows: 2048, max_context: 131_072, taps: None };
    let budget = TableBudget([2048, 512]);
    let glmf_entries = |_id: &usize, end: usize| [end.div_ceil(64), end.div_ceil(256)];

    let mut early = PrefillQueue::new(0.2).one_wave_rounds();
    early.push(0usize);
    early.push(1usize);
    let mut early_groups = Vec::new();
    let finished = round_packed(&mut early, Some(limits), Some(budget), 8, false, &Default::default(),
        |_| Some((0, 2048)), glmf_entries, |group| {
            early_groups.push(group.to_vec());
            group.iter().map(|_| Ok(Chunk::Done)).collect()
        });
    assert_eq!(finished.len(), 2);
    assert_eq!(early_groups, vec![vec![0, 1]]);

    let mut late = PrefillQueue::new(0.2).one_wave_rounds();
    late.push(0usize);
    late.push(1usize);
    let mut late_groups = Vec::new();
    while !late.is_empty() {
        round_packed(&mut late, Some(limits), Some(budget), 8, false, &Default::default(),
            |_| Some((100_000, 64)), glmf_entries, |group| {
                late_groups.push(group.to_vec());
                group.iter().map(|_| Ok(Chunk::Done)).collect()
            });
    }
    assert_eq!(late_groups, vec![vec![0], vec![1]]);
}

/// Unrestricted packing isolates a BMS resume crossing its page end (60..70)
/// but still packs the legal members behind it. Without a proven route cap,
/// exact packing isolates every member regardless of page format.
#[cfg(test)]
#[test]
fn packing_respects_bms_page_boundaries_and_unattested_exact_routes() {
    use crate::shared::prefill_packing::{Limits, PackingMode};
    let shapes = [(60, 10), (0, 20), (128, 64)];
    for (mode, bms, groups) in [
        (PackingMode::Unrestricted, true, vec![vec![0], vec![1, 2]]),
        (PackingMode::Unrestricted, false, vec![vec![0, 1, 2]]),
        (PackingMode::Exact, true, vec![vec![0], vec![1], vec![2]]),
        (PackingMode::Exact, false, vec![vec![0], vec![1], vec![2]]),
    ] {
        let limits = Limits { rows: mode.unattested_route_cap().unwrap_or(256), chunk_rows: 256,
            max_context: 4096, taps: None };
        let mut queue = PrefillQueue::new(0.2).one_wave_rounds();
        for id in 0..shapes.len() { queue.push(id); }
        let mut seen = Vec::new();
        while !queue.is_empty() {
            round_packed(&mut queue, Some(limits), None, 8, bms, &Default::default(), |&id| Some(shapes[id]),
                |_, _| [1, 1], |group| {
                    seen.push(group.to_vec());
                    if group.len() > 1 {
                        assert!(!bms || crate::shared::bms_seal::packable(&group.iter().map(|&id| shapes[id]).collect::<Vec<_>>()));
                    }
                    group.iter().map(|_| Ok(Chunk::Done)).collect()
                });
        }
        assert_eq!(seen, groups, "{mode:?} bms {bms}");
    }
}

pub fn observe_prefill<T>(body: impl FnOnce() -> Result<T>) -> Result<(T, usize)> {
    let (result, units) = crate::shared::prefill_pipeline::observe_prefill_units(body);
    Ok((result?, units.unwrap_or(1)))
}

fn open_draft_point(plan: &PointPlan, chunk: usize, end: usize, enabled: bool) -> bool {
    enabled && plan.points.contains(&(chunk, end))
}

// Packed and single-sequence prefill share the ordering. Even when capture is skipped
// (cold probe, full cache), the live predictor must consume the held token exactly once.
fn finish_point<'a, B: Backend<'a>>(engine: &B, family: &B::Prefix,
    cache: &mut PrefixCache<HostCopyEngine<'a>, B::Meta>,
    mut kv_tier: Option<&mut crate::shared::kv_paging::KvTierRuntime<'a, HostCopyEngine<'a>, B::Meta>>,
    eviction_stepped_this_tick: &mut bool,
    p: &mut Prefill<'_, B::Placement, B::Draft>, neural: bool) -> Result<()> {
    for &(_, point) in p.plan.points.iter().filter(|&&(chunk, _)| chunk == p.chunks && !probe::cold(&p.job.probe)) {
        let capture_blocked = kv_tier.as_deref_mut().is_some_and(|tier| {
            !try_ensure_capture_room(
                tier,
                cache,
                family,
                SnapshotKind::Prompt,
                eviction_stepped_this_tick,
            )
        });
        if capture_blocked {
            tracing::debug!(point, "deferring snapshot point while kv_tier eviction is in progress");
            p.pending_points.push(point);
            continue;
        }
        cache.capture_session(p.ticket.session());
        if let Err(error) = capture_with_kv_tier_drop_tracking(
            cache,
            family,
            kv_tier.as_deref_mut(),
            SnapshotKind::Prompt,
            false,
            &p.keys.tokens()[..point],
            p.keys.spans(),
            &p.placement,
            After::default(),
        ) {
            tracing::warn!("snapshot point {point} not retained: {error:#}");
        }
    }
    if open_draft_point(&p.plan, p.chunks, p.done, effective_neural(neural, &p.job.probe) && engine.open_draft_at_points()) {
        p.seq = B::Draft::default();
        engine.restore_draft(&p.placement, p.done, &p.tokens, &mut p.seq)
            .inspect_err(|_| p.failure = PrefillFailure::FailedPass)?;
    }
    p.chunks += 1;
    Ok(())
}

#[cfg(test)]
fn prefill_group<'a, B: Backend<'a>>(engine: &B, family: &B::Prefix,
    cache: &mut PrefixCache<HostCopyEngine<'a>, B::Meta>, selector: &mut TokenSelector<'a>,
    group: &mut [Prefill<'_, B::Placement, B::Draft>], neural: bool) -> Vec<Result<Chunk>> {
    let mut stepped = false;
    prefill_group_with_kv_tier(engine, family, cache, None, &mut stepped, selector, group, neural)
}

#[allow(clippy::too_many_arguments)]
fn prefill_group_with_kv_tier<'a, B: Backend<'a>>(engine: &B, family: &B::Prefix,
    cache: &mut PrefixCache<HostCopyEngine<'a>, B::Meta>,
    mut kv_tier: Option<&mut crate::shared::kv_paging::KvTierRuntime<'a, HostCopyEngine<'a>, B::Meta>>,
    eviction_stepped_this_tick: &mut bool,
    selector: &mut TokenSelector<'a>,
    group: &mut [Prefill<'_, B::Placement, B::Draft>], neural: bool) -> Vec<Result<Chunk>> {
    use crate::shared::prefill_packing::{member_outcomes, row_shares};
    let _step_guard = match engine.enter_step_gate() {
        Ok(guard) => guard,
        Err(reason) => {
            cache.clear_for_evicted_sidecar();
            return group
                .iter_mut()
                .map(|p| {
                    p.failure = PrefillFailure::Evicted;
                    Err(anyhow::anyhow!("{reason}"))
                })
                .collect();
        }
    };
    let timer = Instant::now();
    if !console::is_sidecar_scope() {
        for p in group.iter() {
            crate::shared::phase_stats::GLOBAL.record_first_chunk_wait(p.chunks, p.started, timer);
        }
    }
    let ends = group.iter().map(|p| p.plan.chunks.get(p.chunks).copied().unwrap_or(p.tokens.len())).collect::<Vec<_>>();
    let counts = group.iter().zip(&ends).map(|(p, end)| end - p.done).collect::<Vec<_>>();
    let step_rows = counts.iter().sum();
    let caching = cache.enabled();
    let (result, phases) = isolated_phases(engine.profile(), || {
        let mut sequences = Vec::with_capacity(group.len());
        let mut outputs = Vec::with_capacity(group.len());
        for (p, &end) in group.iter_mut().zip(&ends) {
            let open = open_draft_point(&p.plan, p.chunks, end, effective_neural(neural, &p.job.probe) && engine.open_draft_at_points());
            let Prefill { job, constraint, tokens, done, placement, seq, first, prompt_row, resume, chunks, .. } = p;
            let start = placement.len();
            sequences.push(PrefillSeq { placement, tokens: &tokens[*done..end], start,
                next: if open { None } else { tokens.get(end).copied() }, draft: seq, neural: effective_neural(neural, &job.probe) });
            outputs.push((&*job, constraint, first, prompt_row, tokens.len(), end, *resume, *chunks));
        }
        cuteafd_api::openai::first_prefill(outputs.iter().map(|(job, .., chunks)| (job.prefill_timing.as_deref(), *chunks)));
        observe_prefill(|| engine.prefill_packed(&mut sequences, cache.pool(), &mut |i, logits| {
            let (job, constraint, first, retained, len, end, resume, _) = &mut outputs[i];
            // commit_chunk handles departures only after the entire pass succeeds.
            if job.events.is_closed() { return Ok(Ok(())); }
            if end != len { return Ok(Ok(())); }
            anyhow::ensure!(logits.rows == 1, "packed prefill must produce one member head row");
            if caching && !probe::cold(&job.probe) && resume < len {
                **retained = Some(logits.row_host(engine.library(), 0)?);
            }
            if probe::wants_first(&job.probe) {
                probe::device_rows(engine.library(), &job.probe, &logits, 0, 1, *len)?;
            }
            let mut batch = SelectBatch::default();
            if let Err(error) = batch.push_next_with_stop(
                job.sampling, constraint.as_mut(), *end as u64, logits.vocab, &job.stop_token_ids, job.stop_policy(),
            ) {
                return Ok(Err(error));
            }
            let selected = selector.select(&logits, &batch)?;
            match take(constraint.as_mut(), &selected[0]) {
                Ok(token) => { **first = Some(token); Ok(Ok(())) }
                Err(error) => Ok(Err(error)),
            }
        }))
    });
    let result = match result {
        Ok(ok) => match engine.at_expert_boundary(Boundary::Land) {
            Ok(_) => Ok(ok),
            Err(error) => Err(error),
        },
        err => err,
    };
    let elapsed = timer.elapsed().as_secs_f64();
    let (result, units) = match result {
        Ok((outcomes, units)) => (Ok(outcomes), Some(units)),
        Err(error) => (Err(error), None),
    };
    let committed = result.as_ref().is_ok_and(|outcomes| outcomes.len() == group.len());
    let outcomes = member_outcomes(group.len(), result);
    group.iter_mut().zip(&ends).zip(&counts).zip(row_shares(&counts)).zip(outcomes)
        .map(|((((p, &end), &count), share), outcome)| {
            add_phases(&mut p.phases, phases.map(|seconds| seconds * share));
            p.busy += elapsed * share;
            if !committed {
                p.failure = PrefillFailure::FailedPass;
            }
            p.commit_chunk(end, outcome)?;
            probe::prefill_step(&p.job.probe, step_rows);
            p.ticket.prefill(count, p.chunks, p.plan.chunks.len(), timer);
            if let Some(units) = units.filter(|_| end == p.tokens.len()) {
                probe::prefill_units(&p.job.probe, units);
            }
            finish_point(engine, family, cache, kv_tier.as_deref_mut(), eviction_stepped_this_tick, p, neural)?;
            Ok(if p.done == p.tokens.len() { Chunk::Done } else { Chunk::More })
        }).collect()
}

/// Retire the scheduler's copy queues only once compute has drained. Their
/// fences may still depend on compute. On failure the enclosing engine and
/// SchedulerGpuOwners must both retain storage while clients receive Worker.
pub fn retire_serving_queues<M: Clone + Default>(
    library: &NativeLibrary,
    cache: &mut PrefixCache<HostCopyEngine<'_>, M>,
    family: &impl PrefixFamily<M>,
    shutdown: impl FnOnce() -> Result<()>,
    retain: impl FnOnce(),
) -> Result<()> {
    shutdown().and_then(|()| retire_copy_queues(
        || family.drain().map_err(|error| anyhow::anyhow!("{error:#}")),
        |stream| cache.host_engine_mut().map_or(Ok(()), |copy| copy.synchronize(stream)),
    )).inspect_err(|error| {
        retain();
        library.quarantine_module_after_failed_drain();
        tracing::error!(family = family.kv_tier_spec().family, error = %format_args!("{error:#}"),
            "serving queues did not drain; quarantining engine and serving storage");
    })
}

/// Failure of one local queue cannot skip drainage of the remaining queues.
fn retire_copy_queues(prefix: impl FnOnce() -> Result<()>, mut copy: impl FnMut(cuteafd_hostcache::copy::Stream) -> Result<()>) -> Result<()> {
    use cuteafd_hostcache::copy::Stream;
    let mut failures = Vec::new();
    if let Err(error) = prefix() { failures.push(format!("prefix copy drainage: {error:#}")); }
    for stream in [Stream::Store, Stream::Restore] {
        if let Err(error) = copy(stream) { failures.push(format!("host {stream:?} drainage: {error:#}")); }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("; "));
    Ok(())
}

#[cfg(test)]
mod serving_queue_tests {
    use super::retire_copy_queues;
    use cuteafd_hostcache::copy::Stream;

    #[test]
    fn retire_copy_queues_reports_all_local_failures_without_short_circuiting() {
        let events = std::cell::RefCell::new(Vec::new());
        let err = retire_copy_queues(
            || {
                events.borrow_mut().push("prefix-failure");
                anyhow::bail!("injected prefix copy failure")
            },
            |stream| match stream {
                Stream::Store => {
                    events.borrow_mut().push("host-store-failure");
                    anyhow::bail!("injected host store failure")
                }
                Stream::Restore => {
                    events.borrow_mut().push("host-restore-attempt");
                    Ok(())
                }
            },
        )
        .expect_err("copy queue failures must be reported");
        assert_eq!(*events.borrow(), ["prefix-failure", "host-store-failure", "host-restore-attempt"]);
        let msg = err.to_string();
        assert!(msg.contains("prefix copy drainage") && msg.contains("host Store drainage"), "{msg}");
    }
}

/// Owns every scheduler-local GPU/CUDA resource (`TokenSelector`, `PrefixCache`,
/// and family `Prefix` / `PrefixCopies`) so in-process sidecars never drop GPU
/// or pinned allocations outside `GpuTurn::media()` on clean exit, and NEVER
/// invoke `cudaFree`/`cudaFreeHost`/`cudaStreamSynchronize`/`cudaEventDestroy`
/// on ANY error, panic unwind, or failed drain while the primary engine keeps
/// serving on the shared CUDA context.
struct SchedulerGpuOwners<'a, P, M> {
    library: &'a NativeLibrary,
    sidecar: bool,
    sidecar_turn: Option<std::sync::Arc<crate::shared::gpu_turn::GpuTurn>>,
    clean_exit: bool,
    quarantine_unproven_dma: bool,
    selector: Option<std::mem::ManuallyDrop<TokenSelector<'a>>>,
    cache: Option<std::mem::ManuallyDrop<PrefixCache<HostCopyEngine<'a>, M>>>,
    family: Option<std::mem::ManuallyDrop<P>>,
}

impl<'a, P, M> SchedulerGpuOwners<'a, P, M> {
    fn new(
        library: &'a NativeLibrary,
        sidecar: bool,
        sidecar_turn: Option<std::sync::Arc<crate::shared::gpu_turn::GpuTurn>>,
    ) -> Self {
        Self {
            library,
            sidecar,
            sidecar_turn,
            clean_exit: false,
            quarantine_unproven_dma: false,
            selector: None,
            cache: None,
            family: None,
        }
    }

    fn set_prefix(&mut self, family: P, cache: PrefixCache<HostCopyEngine<'a>, M>) {
        self.family = Some(std::mem::ManuallyDrop::new(family));
        self.cache = Some(std::mem::ManuallyDrop::new(cache));
    }

    fn set_selector(&mut self, selector: TokenSelector<'a>) {
        self.selector = Some(std::mem::ManuallyDrop::new(selector));
    }

    fn selector_mut(&mut self) -> &mut TokenSelector<'a> {
        self.selector
            .as_deref_mut()
            .expect("scheduler token selector initialized")
    }

    fn cache_ref(&self) -> &PrefixCache<HostCopyEngine<'a>, M> {
        self.cache
            .as_deref()
            .expect("scheduler prefix cache initialized")
    }

    fn prefix_mut(&mut self) -> (&P, &mut PrefixCache<HostCopyEngine<'a>, M>) {
        let family = self
            .family
            .as_deref()
            .expect("scheduler prefix family initialized");
        let cache = self
            .cache
            .as_deref_mut()
            .expect("scheduler prefix cache initialized");
        (family, cache)
    }

    fn parts_mut(
        &mut self,
    ) -> (
        &P,
        &mut PrefixCache<HostCopyEngine<'a>, M>,
        &mut TokenSelector<'a>,
    ) {
        let family = self
            .family
            .as_deref()
            .expect("scheduler prefix family initialized");
        let cache = self
            .cache
            .as_deref_mut()
            .expect("scheduler prefix cache initialized");
        let selector = self
            .selector
            .as_deref_mut()
            .expect("scheduler token selector initialized");
        (family, cache, selector)
    }

    fn mark_clean_exit(&mut self) {
        self.clean_exit = true;
    }

    /// Retain selector, cache, and family if a lane, prefix or tier drain
    /// failed on either the primary or sidecar scheduler.
    fn quarantine_for_unproven_dma(&mut self) {
        self.quarantine_unproven_dma = true;
        self.clean_exit = false;
    }
}

impl<P, M> Drop for SchedulerGpuOwners<'_, P, M> {
    fn drop(&mut self) {
        let should_quarantine = self.quarantine_unproven_dma
            || self.library.is_quarantined_after_failed_drain()
            || (self.sidecar
                && (!self.clean_exit
                    || std::thread::panicking()
                    || crate::shared::api::scoped_engine_health_failed()));
        if should_quarantine {
            self.library.quarantine_module_after_failed_drain();
            tracing::error!(
                sidecar = self.sidecar,
                quarantine_unproven_dma = self.quarantine_unproven_dma,
                clean_exit = self.clean_exit,
                panicking = std::thread::panicking(),
                "quarantining scheduler GPU owners (selector/cache/family) to protect CUDA/DMA memory"
            );
            return;
        }
        let _teardown_turn = self
            .sidecar_turn
            .as_deref()
            .map(crate::shared::gpu_turn::GpuTurn::media);
        // SAFETY: clean exit (or non-sidecar primary scheduler); drop each owner
        // at most once in reverse dependency order while holding any paired turn.
        if let Some(mut selector) = self.selector.take() {
            unsafe { std::mem::ManuallyDrop::drop(&mut selector) };
        }
        if let Some(mut cache) = self.cache.take() {
            unsafe { std::mem::ManuallyDrop::drop(&mut cache) };
        }
        if let Some(mut family) = self.family.take() {
            unsafe { std::mem::ManuallyDrop::drop(&mut family) };
        }
    }
}

type EventSender = mpsc::UnboundedSender<std::result::Result<InferenceChunk, NativeFailure>>;

/// Scheduler-level registry of live accepted request event senders.
/// Owned outside [`crate::shared::api::run_scheduler`]'s `catch_unwind` closure
/// so even when a panic unwinds and drops round-local collections (for example
/// `PrefillQueue`'s popped group/pool/ran/out or a popped `job`/`ready` during
/// `engine.prepare` or `bind_request`), the outer terminal fallback still holds
/// every live sender and delivers `NativeFailure::Worker` instead of a bare EOF.
#[derive(Default)]
struct AcceptedEvents {
    live: Vec<EventSender>,
}

impl AcceptedEvents {
    fn track(&mut self, events: &EventSender) {
        self.prune_closed();
        if !events.is_closed()
            && !self.live.iter().any(|existing| existing.same_channel(events))
        {
            self.live.push(events.clone());
        }
    }

    fn retire(&mut self, events: &EventSender) {
        if let Some(pos) = self.live.iter().position(|existing| existing.same_channel(events)) {
            self.live.swap_remove(pos);
        }
    }

    fn prune_closed(&mut self) {
        self.live.retain(|events| !events.is_closed());
    }

    fn is_empty(&self) -> bool {
        self.live.is_empty()
    }

    fn fail_all(&mut self, message: &str) {
        for events in self.live.drain(..) {
            let _ = events.send(Err(NativeFailure::Worker(message.to_owned())));
        }
    }
}

/// Close `receive`, drain all buffered requests, and drain all `media`-queued
/// prompts, delivering `NativeFailure::Worker` to each so no accepted request
/// observes a bare channel close on terminal scheduler exit.
fn fail_queued_inputs<E: cuteafd_engine::media::EncoderClient>(
    error: &anyhow::Error,
    media: &mut MediaAdmission<Prompt, E>,
    receive: &mut mpsc::Receiver<NativeRequest>,
) {
    let message = format!("{error:#}");
    let notify = |events: &EventSender| {
        let _ = events.send(Err(NativeFailure::Worker(message.clone())));
    };
    for prompt in media.drain_pending() {
        notify(&prompt.job.events);
    }
    receive.close();
    while let Ok(job) = receive.try_recv() {
        notify(&job.events);
    }
}

/// Publish a terminal scheduler failure and deliver `NativeFailure::Worker` once
/// to every live accepted request in `accepted_events`, plus any prompts queued
/// in `media` and any buffered jobs in `receive`, so no client ever observes a
/// bare channel close (including after a panic unwinds round-local collections).
fn fail_in_flight<E: cuteafd_engine::media::EncoderClient>(
    error: &anyhow::Error,
    accepted_events: &mut AcceptedEvents,
    media: &mut MediaAdmission<Prompt, E>,
    receive: &mut mpsc::Receiver<NativeRequest>,
) {
    crate::shared::api::publish_scheduler_failure(error);
    let message = format!("{error:#}");
    for prompt in media.drain_pending() {
        accepted_events.track(&prompt.job.events);
    }
    receive.close();
    while let Ok(job) = receive.try_recv() {
        accepted_events.track(&job.events);
    }
    accepted_events.fail_all(&message);
}

fn resolve_scheduler_gpu_turn(
    encoder: &impl Encoder,
    explicit_gpu_turn: Option<std::sync::Arc<crate::shared::gpu_turn::GpuTurn>>,
) -> Option<std::sync::Arc<crate::shared::gpu_turn::GpuTurn>> {
    match (encoder.gpu_turn(), explicit_gpu_turn) {
        (Some(enc_turn), Some(explicit_turn)) => {
            debug_assert!(
                std::sync::Arc::ptr_eq(&enc_turn, &explicit_turn),
                "local encoder and primary scheduler must share the same paired GpuTurn"
            );
            Some(enc_turn)
        }
        (Some(enc_turn), None) => Some(enc_turn),
        (None, explicit_turn) => explicit_turn,
    }
}

#[cfg(test)]
struct TestStopWaitHooks {
    on_enabled: Option<Box<dyn FnOnce()>>,
    on_pending: Option<Box<dyn FnOnce()>>,
}

#[cfg(test)]
std::thread_local! {
    static TEST_STOP_WAIT_HOOKS: RefCell<Option<TestStopWaitHooks>> = const { RefCell::new(None) };
}

#[cfg(test)]
async fn await_with_pending_handshake<F: std::future::Future>(fut: F) -> F::Output {
    tokio::pin!(fut);
    let mut signaled = false;
    std::future::poll_fn(|cx| {
        let poll = fut.as_mut().poll(cx);
        if poll.is_pending() && !signaled {
            signaled = true;
            TEST_STOP_WAIT_HOOKS.with(|cell| {
                if let Some(cb) = cell.borrow_mut().as_mut().and_then(|h| h.on_pending.take()) {
                    cb();
                }
            });
        }
        poll
    })
    .await
}

/// Retiring request capture (`Turn`, finished `Prompt`, or cancelled-prefill `park_media`)
/// parked while a bounded KV-tier eviction finishes vacating its target bank or GPU `MarkArena`
/// across scheduler ticks without blocking active decodes or dropping an unvaulted snapshot
/// (`#53219` `[IMPORTANT] #1 & #2`, `[NIT] #6`).
struct DeferredKvTierCapture<P> {
    id: u64,
    kind: SnapshotKind,
    park: bool,
    rows: Vec<u32>,
    spans: Vec<cuteafd_engine::media::MediaSpan>,
    after: After,
    session: Option<String>,
    placement: P,
    generated: usize,
}

impl<P> DeferredKvTierCapture<P> {
    fn matches_prefix(&self, keys: &MediaKeys) -> bool {
        // Media row IDs are radix hints. Only park a waiter if the complete span
        // identities agree through the capture boundary, as required for restore.
        keys.tokens().starts_with(&self.rows)
            && cuteafd_engine::media::verify_media(self.rows.len(), &self.spans, keys.spans())
    }
}

/// Checks whether `kind` has capture room without exceeding the scheduler's per-tick
/// single-eviction-step budget (`#53410` `[NIT] #6`). Returns `true` when capture may proceed now,
/// or `false` when it must defer to a subsequent tick.
fn try_ensure_capture_room<
    M: Clone + Default,
    F: PrefixFamily<M>,
    E: cuteafd_hostcache::copy::CopyEngine,
>(
    tier: &mut crate::shared::kv_paging::KvTierRuntime<'_, E, M>,
    cache: &mut PrefixCache<E, M>,
    family: &F,
    kind: SnapshotKind,
    eviction_stepped_this_tick: &mut bool,
) -> bool {
    if !tier.needs_capture_room(cache, kind) {
        return true;
    }
    if tier.bank_victim_is_unvaultable(cache, kind) {
        return true;
    }
    if *eviction_stepped_this_tick {
        return false;
    }
    match tier.ensure_capture_room(cache, family, kind) {
        Ok(crate::shared::kv_paging::EvictStepResult::InProgress) => {
            *eviction_stepped_this_tick = true;
            false
        }
        Ok(crate::shared::kv_paging::EvictStepResult::NoEvictableVictim) => true,
        Ok(_) => {
            *eviction_stepped_this_tick = true;
            true
        }
        Err(err) => {
            *eviction_stepped_this_tick = true;
            tracing::warn!(error = %err, ?kind, "kv_tier ensure_capture_room failed");
            true
        }
    }
}

/// Retries any deferred intermediate prefill checkpoints (`Prefill::pending_points`) before the
/// next prefill chunk runs while `commit_point` can still reach each frontier (`capture_reach`);
/// explicitly counts and logs any checkpoint whose frontier was passed (`#53410` `[IMPORTANT] #4`).
fn flush_pending_prefill_points<'a, 'g, M: Clone + Default, P: Placement, D, F: PrefixFamily<M, Placement = P>>(
    kv_tier: Option<&mut crate::shared::kv_paging::KvTierRuntime<'a, HostCopyEngine<'a>, M>>,
    family: &F,
    cache: &mut PrefixCache<HostCopyEngine<'a>, M>,
    prefills: &mut PrefillQueue<Prefill<'g, P, D>>,
    eviction_stepped_this_tick: &mut bool,
    sidecar_turn: Option<&crate::shared::gpu_turn::GpuTurn>,
) -> Result<()> {
    let Some(tier) = kv_tier else {
        return Ok(());
    };
    let reach = family.capture_reach();
    for p in prefills.iter_mut() {
        if p.pending_points.is_empty() {
            continue;
        }
        let committed = family.commit_point(&p.placement);
        let points = std::mem::take(&mut p.pending_points);
        let mut remaining = Vec::new();
        for point in points {
            if committed > point.saturating_add(reach) {
                cache.note_capture_skip();
                tier.record_prompt_capture_skipped_blocked();
                tracing::warn!(
                    point,
                    committed,
                    reach,
                    "deferred prefill checkpoint snapshot dropped after prefill moved past capture_reach"
                );
                continue;
            }
            if !try_ensure_capture_room(
                tier,
                cache,
                family,
                SnapshotKind::Prompt,
                eviction_stepped_this_tick,
            ) {
                remaining.push(point);
                continue;
            }
            let _sidecar = crate::shared::gpu_turn::acquire_sidecar_turn(sidecar_turn)?;
            cache.capture_session(p.ticket.session());
            if let Err(error) = capture_with_kv_tier_drop_tracking(
                cache,
                family,
                Some(tier),
                SnapshotKind::Prompt,
                false,
                &p.keys.tokens()[..point],
                p.keys.spans(),
                &p.placement,
                After::default(),
            ) {
                tracing::warn!("deferred snapshot point {point} not retained: {error:#}");
            }
        }
        p.pending_points = remaining;
    }
    Ok(())
}

/// Retries deferred prompt snapshots on continuing decode requests (`Active::pending_prompt_capture`)
/// while their placement can still reach the prompt frontier (`capture_reach`), and explicitly
/// counts and logs any capture that expires past `capture_reach` (`#53410` `[IMPORTANT] #4`).
fn flush_pending_prompt_captures<'a, 'g, M: Clone + Default, P: Placement, D, F: PrefixFamily<M, Placement = P>>(
    kv_tier: Option<&mut crate::shared::kv_paging::KvTierRuntime<'a, HostCopyEngine<'a>, M>>,
    family: &F,
    cache: &mut PrefixCache<HostCopyEngine<'a>, M>,
    active: &mut [Active<'g, P, D>],
    stalled: &mut [Active<'g, P, D>],
    eviction_stepped_this_tick: &mut bool,
    sidecar_turn: Option<&crate::shared::gpu_turn::GpuTurn>,
) -> Result<()> {
    let Some(tier) = kv_tier else {
        return Ok(());
    };
    let reach = family.capture_reach();
    for request in active.iter_mut().chain(stalled.iter_mut()) {
        let Some(cap) = request.pending_prompt_capture.take() else {
            continue;
        };
        let committed = family.commit_point(&request.placement);
        if committed > cap.rows.len().saturating_add(reach) {
            cache.note_capture_skip();
            tier.record_prompt_capture_skipped_blocked();
            tracing::warn!(
                frontier = cap.rows.len(),
                committed,
                reach,
                "deferred prompt snapshot on continuing request dropped after decode moved past capture_reach"
            );
            continue;
        }
        if !try_ensure_capture_room(
            tier,
            cache,
            family,
            SnapshotKind::Prompt,
            eviction_stepped_this_tick,
        ) {
            request.pending_prompt_capture = Some(cap);
            continue;
        }
        let _sidecar = crate::shared::gpu_turn::acquire_sidecar_turn(sidecar_turn)?;
        cache.capture_session(cap.session);
        if let Err(error) = capture_with_kv_tier_drop_tracking(
            cache,
            family,
            Some(tier),
            SnapshotKind::Prompt,
            false,
            &cap.rows,
            &cap.spans,
            &request.placement,
            cap.after,
        ) {
            tracing::warn!("deferred prompt snapshot not retained: {error:#}");
        }
    }
    Ok(())
}

/// Accounts for and logs any pending prompt capture still attached to a retiring/ended `Active`
/// request so no blocked prompt snapshot is ever silently lost (`#53410` `[IMPORTANT] #4`).
fn drop_pending_prompt_capture_on_retire<
    M: Clone + Default,
    P: Placement,
    D,
    E: cuteafd_hostcache::copy::CopyEngine,
>(
    cache: &mut PrefixCache<E, M>,
    kv_tier: Option<&mut crate::shared::kv_paging::KvTierRuntime<'_, E, M>>,
    request: &mut Active<'_, P, D>,
    reason: &'static str,
) {
    if let Some(cap) = request.pending_prompt_capture.take() {
        cache.note_capture_skip();
        if let Some(tier) = kv_tier {
            tier.record_prompt_capture_skipped_blocked();
        }
        tracing::warn!(
            frontier = cap.rows.len(),
            reason,
            "deferred prompt snapshot dropped on request retirement while kv_tier eviction remained in progress"
        );
    }
}

/// Drops the oldest parked capture in `deferred_captures` under genuine KV page pressure so
/// live stalled requests recover their pages immediately instead of deadlock-breaking
/// (`#53410` `[BLOCKER] #1`).
fn drop_oldest_deferred_capture_for_pressure<'a, B: Backend<'a>>(
    kv_tier: Option<&mut crate::shared::kv_paging::KvTierRuntime<'a, HostCopyEngine<'a>, B::Meta>>,
    engine: &B,
    geometry: &Geometry,
    family: &B::Prefix,
    cache: &mut PrefixCache<HostCopyEngine<'a>, B::Meta>,
    deferred_captures: &mut std::collections::VecDeque<DeferredKvTierCapture<B::Placement>>,
    free_slots: &mut Vec<i32>,
) -> bool {
    let Some(cap) = deferred_captures.pop_front() else {
        return false;
    };
    match cap.kind {
        SnapshotKind::Turn => {
            cache.note_unmarked_turn(UnmarkedTurn::KvPressure, cap.generated);
        }
        SnapshotKind::Prompt => {
            cache.note_capture_skip();
        }
    }
    if let Some(tier) = kv_tier {
        tier.record_deferred_capture_dropped_pressure();
    }
    tracing::warn!(
        capture_id = cap.id,
        kind = ?cap.kind,
        pages = cap.placement.units().len(),
        "dropping oldest deferred kv_tier capture under KV page pressure to unblock stalled live request"
    );
    release(family, cache, free_slots, &cap.placement, geometry.family, || {
        engine.cancel(&cap.placement)
    });
    true
}

/// Runs `PrefixCache::capture_media` or `park_media` and records any unvaulted card snapshot
/// evictions performed directly by `PrefixCache` (for example after `NoEvictableVictim` or a
/// genuine rollback) into `kv_tier`'s `card_clean_drops` counter.
///
/// Zero extra work when `kv_tier` is `None` (`KV_TIER=off`): reads the O(1) `eviction_count()`
/// counter ONLY when a KV tier is active (`#53410` `[IMPORTANT] #5`).
#[allow(clippy::too_many_arguments)]
fn capture_with_kv_tier_drop_tracking<
    M: Clone + Default,
    F: PrefixFamily<M>,
    E: cuteafd_hostcache::copy::CopyEngine,
>(
    cache: &mut PrefixCache<E, M>,
    family: &F,
    mut kv_tier: Option<&mut crate::shared::kv_paging::KvTierRuntime<'_, E, M>>,
    kind: SnapshotKind,
    park: bool,
    rows: &[u32],
    spans: &[cuteafd_engine::media::MediaSpan],
    placement: &F::Placement,
    after: After,
) -> std::result::Result<bool, cuteafd_engine::prefix::PrefixError> {
    let before = kv_tier
        .as_ref()
        .map(|_| (cache.eviction_count(), cache.has_exact_snapshot(kind, rows)));
    let res = if park {
        cache.park_media(family, rows, spans, placement)
    } else {
        cache.capture_media(family, kind, rows, spans, placement, after)
    };
    if let (Some(tier), Some((evictions_before, replaces_exact))) = (kv_tier.as_deref_mut(), before)
    {
        let extra = cache
            .eviction_count()
            .saturating_sub(evictions_before)
            .saturating_sub(u64::from(replaces_exact));
        tier.record_unvaulted_card_drops(cache, extra);
    }
    res
}

/// Returning conversation currently restoring its vaulted KV units non-blocking via
/// `KvTierRuntime` while active GPU requests keep stepping uninterrupted.
struct PendingVaultRestore<'a, 'g, B: Backend<'a>> {
    conversation_id: u64,
    slot: i32,
    ready: MediaReady<Prompt>,
    constraint: Option<crate::shared::constraints::State<'g>>,
    rope: B::Coordinates,
    placement: B::Placement,
    card_pages: Vec<u32>,
    capacity: usize,
    lease: Lease,
    admit_started: Instant,
    request_neural: bool,
}

/// Non-blocking per-tick progression of `#1521` KV tiering: handles client cancellation of
/// restoring requests, drives `KvTierRuntime::poll_and_step_with_eviction_budget`, completes any
/// parked retiring captures (`deferred_captures`) once bounded eviction vacates their bank/mark
/// slot, promotes `Ready` restores into `prefills`, and fails closed on restore errors.
///
/// Enforces the scheduler-wide 1-eviction-step-per-tick budget via `allow_evict` and
/// `eviction_stepped_this_tick` (`#53410` `[NIT] #6`).
#[allow(clippy::too_many_arguments)]
fn progress_kv_tier<'a, 'g, B: Backend<'a>>(
    kv_tier: Option<&mut crate::shared::kv_paging::KvTierRuntime<'a, HostCopyEngine<'a>, B::Meta>>,
    engine: &B,
    geometry: &Geometry,
    family: &B::Prefix,
    cache: &mut PrefixCache<HostCopyEngine<'a>, B::Meta>,
    prefix: &PrefixArgs,
    starts: &crate::shared::prefix::MessageStarts,
    media: &mut MediaAdmission<Prompt, B::Encoder>,
    prefills: &mut PrefillQueue<Prefill<'g, B::Placement, B::Draft>>,
    in_flight_restores: &mut std::collections::BTreeMap<u64, PendingVaultRestore<'a, 'g, B>>,
    deferred_captures: &mut std::collections::VecDeque<DeferredKvTierCapture<B::Placement>>,
    free_slots: &mut Vec<i32>,
    accepted_events: &mut AcceptedEvents,
    admissions: &mut u64,
    allow_evict: bool,
    eviction_stepped_this_tick: &mut bool,
    sidecar_turn: Option<&crate::shared::gpu_turn::GpuTurn>,
) -> Result<()> {
    let Some(tier) = kv_tier else {
        return Ok(());
    };

    // 1. Cancel any restoring conversation whose client disconnected before completion.
    let cancelled_ids: Vec<u64> = in_flight_restores
        .iter()
        .filter(|(_, r)| r.ready.job().job.events.is_closed())
        .map(|(&id, _)| id)
        .collect();
    for conv_id in cancelled_ids {
        if let Some(pending) = in_flight_restores.remove(&conv_id) {
            accepted_events.retire(&pending.ready.job().job.events);
            let _ = engine.cancel(&pending.placement);
            match tier.cancel_restore(conv_id, pending.slot, pending.card_pages, cache, family) {
                Ok(crate::shared::kv_paging::CancelOutcome::DrainedClean) => {
                    free_slots.push(pending.slot);
                }
                Ok(crate::shared::kv_paging::CancelOutcome::PendingCleanup { .. }) => {
                    // Slot and pages stay owned in `pending_cleanup` until drained cleanly.
                }
                Ok(crate::shared::kv_paging::CancelOutcome::Quarantined { .. }) => {
                    tracing::error!(
                        conversation_id = conv_id,
                        slot = pending.slot,
                        "kv_tier cancelled restore hit unproven DMA; frames and slot quarantined"
                    );
                }
                Err(err) => {
                    tracing::warn!(
                        conversation_id = conv_id,
                        error = %err,
                        "kv_tier cancel_restore error; retaining slot/pages fail-closed"
                    );
                }
            }
        }
    }

    // 2. Advance cleanup, incremental evictions, unreleased-slot retries, and active restores.
    let report = match tier.poll_and_step_with_eviction_budget(
        cache,
        family,
        allow_evict && !*eviction_stepped_this_tick,
    ) {
        Ok(report) => report,
        Err(err) => {
            tracing::warn!(error = %err, "kv_tier poll_and_step returned error");
            return Ok(());
        }
    };
    if report.eviction_stepped {
        *eviction_stepped_this_tick = true;
    }
    free_slots.extend(report.released_state_slots);
    let mut cleanup_needed = false;

    // 2b. Complete parked retiring captures (`Turn`, finished `Prompt`, or cancelled-prefill
    //     `park_media`) once their target bank and GPU `MarkArena` have room, strictly honoring
    //     the scheduler-wide 1-eviction-step-per-tick budget (`#53219` #1/#2, `#53410` #6).
    while let Some(front) = deferred_captures.front() {
        let kind = front.kind;
        let room_ready = if !tier.needs_capture_room(cache, kind) {
            true
        } else if !allow_evict
            || *eviction_stepped_this_tick
            || tier.coordinator().active_eviction().is_some()
        {
            false
        } else {
            try_ensure_capture_room(tier, cache, family, kind, eviction_stepped_this_tick)
        };
        if !room_ready {
            break;
        }
        let cap = deferred_captures.pop_front().expect("checked front");
        let _sidecar = crate::shared::gpu_turn::acquire_sidecar_turn(sidecar_turn)?;
        cache.capture_session(cap.session);
        match capture_with_kv_tier_drop_tracking(
            cache,
            family,
            Some(tier),
            cap.kind,
            cap.park,
            &cap.rows,
            &cap.spans,
            &cap.placement,
            cap.after,
        ) {
            Ok(true) => {
                tracing::debug!(kind = ?cap.kind, frontier = cap.rows.len(), park = cap.park, "deferred kv_tier snapshot retained");
            }
            Ok(false) => {
                if cap.kind == SnapshotKind::Turn {
                    cache.note_unmarked_turn(UnmarkedTurn::CaptureSkipped, cap.generated);
                }
            }
            Err(error) => {
                if cap.kind == SnapshotKind::Turn {
                    cache.note_unmarked_turn(UnmarkedTurn::CaptureError, cap.generated);
                }
                tracing::warn!(kind = ?cap.kind, "deferred snapshot not retained: {error:#}");
            }
        }
        cleanup_needed = true;
        release(family, cache, free_slots, &cap.placement, geometry.family, || {
            engine.cancel(&cap.placement)
        });
    }

    // 3. Finalize completed or failed restores.
    for completion in report.completions {
        match completion {
            crate::shared::kv_paging::RestoreCompletion::Ready {
                conversation_id,
                snapshot_id,
                tier: restored_tier,
                resume,
                meta,
            } => {
                let Some(pending) = in_flight_restores.remove(&conversation_id) else {
                    continue;
                };
                if pending.ready.job().job.events.is_closed() {
                    tier.discard_ready_restore_mark(conversation_id);
                    accepted_events.retire(&pending.ready.job().job.events);
                    cleanup_needed = true;
                    release(family, cache, free_slots, &pending.placement, geometry.family, || {
                        engine.cancel(&pending.placement)
                    });
                    continue;
                }
                let ready = match pending.ready.reconcile(resume) {
                    Ok(ready) => ready,
                    Err(waiter) => {
                        tier.discard_ready_restore_mark(conversation_id);
                        cleanup_needed = true;
                        release(family, cache, free_slots, &pending.placement, geometry.family, || {
                            engine.cancel(&pending.placement)
                        });
                        let events = waiter.job.job.events.clone();
                        if let Err((_, error)) = media.enqueue(waiter) {
                            let _ = events.send(Err(engine.media_failure(error)));
                            accepted_events.retire(&events);
                        }
                        continue;
                    }
                };
                if let Some(probe) = &ready.job().job.probe {
                    let (encoded, ms) = ready.encoding();
                    probe.encoding(encoded, ms);
                }
                let (Prompt { job, tokens, keys }, request_media) = ready.into_parts();
                let images = image_count(&request_media);
                let mut placement = pending.placement;
                let saved_media = meta.as_ref().map_or(&[][..], |m| m.media.as_slice());
                let approximate_from = meta.as_ref().and_then(|m| m.approximate_from);
                let candidate = cuteafd_engine::prefix::RestoreCandidate {
                    common: resume,
                    snapshot_end: resume,
                    target_end: tokens.len(),
                    resume,
                    media: keys.spans(),
                    saved_media,
                };
                let plan = cuteafd_engine::prefix::RestorePlan::under(
                    cache.layout().reuse(),
                    candidate,
                );
                let ctx = cuteafd_engine::prefix::RestoreContext {
                    native_tokens: &tokens,
                    media: keys.spans(),
                    approximate_from,
                };
                let mut seq = B::Draft::default();
                let _sidecar = crate::shared::gpu_turn::acquire_sidecar_turn(sidecar_turn)?;
                let restored = tier
                    .apply_ready_restore(
                        conversation_id,
                        cache,
                        family,
                        &mut placement,
                        meta.as_ref(),
                        &plan,
                        &ctx,
                    )
                    .map_err(|e| anyhow::anyhow!("vaulted family restore: {e}"))
                    .and_then(|()| {
                        if placement.len() != resume {
                            placement.set_len(resume);
                        }
                        engine.bind_request(&mut placement, pending.rope, request_media, &tokens, resume)
                    })
                    .and_then(|()| {
                        if pending.request_neural {
                            engine.restore_draft(&placement, resume, &tokens, &mut seq)
                        } else {
                            Ok(())
                        }
                    });
                drop(_sidecar);
                if !bound_before_ready(
                    restored,
                    || {
                        cleanup_needed = true;
                        release(family, cache, free_slots, &placement, geometry.family, || {
                            engine.cancel(&placement)
                        });
                        accepted_events.retire(&job.events);
                    },
                    &job.events,
                ) {
                    continue;
                }
                *admissions += 1;
                job.prefix_cache_source.set(resume, true);
                probe::admitted(&job.probe, geometry.family, &tokens, resume);
                let _ = job.events.send(Ok(InferenceChunk::Ready {
                    system_fingerprint: engine.system_fingerprint(),
                    prompt_usage: PromptUsage {
                        prompt_tokens: tokens.len(),
                        prompt_cache_hit_tokens: resume,
                    },
                }));
                let ticket = console::admit(
                    tokens.len(),
                    resume,
                    job.max_tokens,
                    pending.constraint.is_some(),
                    images,
                    pending.admit_started,
                    job.usage.clone(),
                );
                if let (Some(usage), Some(session)) = (
                    &job.usage,
                    meta.as_ref().and_then(|m| m.session.as_ref()),
                ) {
                    usage.session(session.clone(), "kv_tier");
                }
                tracing::info!(
                    snapshot_id,
                    tier = restored_tier.label(),
                    tokens = tokens.len(),
                    resume,
                    "kv_tier vaulted prefix restore complete"
                );
                let logits = (resume == tokens.len())
                    .then(|| meta.as_ref().and_then(|m| m.after.logits.as_ref()).map(|l| l.to_vec()))
                    .flatten();
                let chunk_plan = if let Some(probe) =
                    job.probe.as_ref().filter(|p| !p.spec.cold_steps.is_empty())
                {
                    PointPlan {
                        chunks: probe.spec.cold_steps.iter().map(|step| step.end).collect(),
                        points: Vec::new(),
                    }
                } else if logits.is_some() {
                    PointPlan::default()
                } else {
                    prefix.plan(
                        starts,
                        &tokens,
                        resume,
                        |_| geometry.prefill_rows,
                        cache.enabled().then(|| family.capture_reach()),
                        keys.spans(),
                    )
                };
                engine.plan_draft_context(
                    &placement,
                    tokens.len(),
                    &chunk_plan.points.iter().map(|&(_, point)| point).collect::<Vec<_>>(),
                )?;
                let ahead = if logits.is_none() {
                    engine.read_ahead(&placement, &tokens, resume, &chunk_plan.chunks)
                } else {
                    None
                };
                prefills.push(Prefill {
                    job,
                    constraint: pending.constraint,
                    tokens,
                    keys,
                    done: resume,
                    resume,
                    plan: chunk_plan,
                    pending_points: Vec::new(),
                    chunks: 0,
                    failure: PrefillFailure::Local,
                    placement,
                    capacity: pending.capacity,
                    lease: pending.lease,
                    seq,
                    logits,
                    first: None,
                    prompt_row: None,
                    started: Instant::now(),
                    ahead,
                    busy: 0.0,
                    phases: [0.0; 2],
                    id: *admissions,
                    ticket,
                });
            }
            crate::shared::kv_paging::RestoreCompletion::Failed {
                conversation_id,
                quiescent,
                reason,
                ..
            } => {
                let Some(pending) = in_flight_restores.remove(&conversation_id) else {
                    continue;
                };
                let _ = pending
                    .ready
                    .job()
                    .job
                    .events
                    .send(Err(NativeFailure::Worker(format!("KV tier restore failed: {reason}"))));
                accepted_events.retire(&pending.ready.job().job.events);
                let prefix = tier.take_restore_prefix(conversation_id);
                let first = prefix.map_or(0, |(count, _)| count);
                let frames: Vec<(u32, u64)> = pending.card_pages[first..]
                    .iter()
                    .map(|&p| (p, u64::from(cache.pool().generation(p))))
                    .collect();
                cleanup_needed = true;
                if quiescent && tier.coordinator().fences().all_recyclable(&frames) {
                    release(family, cache, free_slots, &pending.placement, geometry.family, || {
                        engine.cancel(&pending.placement)
                    });
                } else {
                    if let Some((count, backing)) = prefix {
                        if let Err(error) = tier.coordinator_mut().release_restore_prefix(
                            cache, family, &pending.card_pages[..count], backing,
                        ) {
                            tracing::warn!(%error, "shared prefix release parked for retry");
                        }
                    }
                    tier.record_quarantined_state_slot(pending.slot);
                    tracing::error!(
                        conversation_id,
                        slot = pending.slot,
                        quiescent,
                        "kv_tier failed restore frames/slot retained or quarantined fail-closed"
                    );
                }
            }
        }
    }
    // poll_and_step counted these destinations before the scheduler released them.
    // Reconcile once for the batch, including any prefix cleanup parked on failure.
    if cleanup_needed {
        tier.sync_restore_cleanup(cache);
    }
    Ok(())
}

/// Deterministic bounded teardown of `#1521` KV tiering on scheduler exit (clean or fault).
/// Returns `Err` whenever shutdown ends non-quiescent (driver timeout OR remaining `pending_cleanup`)
/// so the caller quarantines GPU owners and vault buffers rather than freeing memory under unproven
/// DMA (Review #5381 I15).
fn shutdown_kv_tier<'a, 'g, B: Backend<'a>>(
    kv_tier: Option<&mut crate::shared::kv_paging::KvTierRuntime<'a, HostCopyEngine<'a>, B::Meta>>,
    engine: &B,
    cache: &mut PrefixCache<HostCopyEngine<'a>, B::Meta>,
    family: &B::Prefix,
    in_flight_restores: &mut std::collections::BTreeMap<u64, PendingVaultRestore<'a, 'g, B>>,
    deferred_captures: &mut std::collections::VecDeque<DeferredKvTierCapture<B::Placement>>,
    accepted_events: &mut AcceptedEvents,
) -> Result<()> {
    let Some(tier) = kv_tier else {
        return Ok(());
    };
    lanes::check_drain(engine.library(), Ok(()))?;
    for cap in deferred_captures.drain(..) {
        lanes::check_drain(engine.library(), engine.cancel(&cap.placement))?;
        lanes::check_drain(engine.library(), cache.release(family, cap.placement.units()).map_err(Into::into))?;
    }
    let mut remaining = Vec::with_capacity(in_flight_restores.len());
    for (&conv_id, pending) in in_flight_restores.iter_mut() {
        lanes::check_drain(engine.library(), engine.cancel(&pending.placement))?;
        remaining.push((conv_id, std::mem::take(&mut pending.card_pages)));
    }
    let report = tier
        .shutdown(cache, family, remaining)
        .map_err(|e| anyhow::anyhow!("kv_tier shutdown failed: {e}"))?;
    if report.driver_timed_out_non_quiescent || report.pending_cleanup_remaining > 0 {
        tracing::error!(
            driver_timed_out = report.driver_timed_out_non_quiescent,
            pending_cleanup = report.pending_cleanup_remaining,
            unreleased_slots = report.unreleased_vault_slots_remaining,
            "kv_tier shutdown ended non-quiescent; quarantining GPU owners and vault buffers"
        );
        anyhow::bail!(
            "kv_tier shutdown non-quiescent (driver_timed_out={}, pending_cleanup_remaining={})",
            report.driver_timed_out_non_quiescent,
            report.pending_cleanup_remaining
        );
    }
    // On a shutdown failure the outer terminal path owns these notifications,
    // after the module and tier have been quarantined.
    lanes::check_drain(engine.library(), Ok(()))?;
    for pending in std::mem::take(in_flight_restores).into_values() {
        let _ = pending.ready.job().job.events.send(Err(NativeFailure::Worker(
            "scheduler shutting down during KV tier restore".into(),
        )));
        accepted_events.retire(&pending.ready.job().job.events);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn schedule<'a, B: Backend<'a>>(engine: &B, snapshot: &std::path::Path,
    receive: &mut mpsc::Receiver<NativeRequest>, stats: &Mutex<serde_json::Value>, max_sequences: usize,
    drafts: Drafts, length: crate::shared::draft::length::DraftLength, eos: Vec<u32>, decode_share: DecodeShareArgs, prefix: &PrefixArgs,
    loop_abort: LoopAbortConfig, select: SelectPlacement,
    media: &mut MediaAdmission<Prompt, B::Encoder>,
    preparer: Option<&cuteafd_api::openai::media::MediaPreparer>,
    gpu_turn: Option<std::sync::Arc<crate::shared::gpu_turn::GpuTurn>>,
    initialized: impl FnOnce() -> Result<()>)
    -> Result<()> {
    let result = schedule_inner(
        engine, snapshot, receive, stats, max_sequences, drafts, length, eos,
        decode_share, prefix, loop_abort, select, media, preparer, false, gpu_turn, None, None, initialized,
    );
    if let Err(error) = &result {
        fail_queued_inputs(error, media, receive);
    }
    result
}

/// Sidecar entry point sharing the primary 2-GPU paired [`crate::shared::gpu_turn::GpuTurn`]
/// (or `None` on 1-GPU launches with zero overhead). Acquires `GpuTurn::media()`
/// only around bounded CUDA steps so the sidecar never races a paired TP2
/// primary peer push and never holds the turn while idle.
#[allow(clippy::too_many_arguments)]
pub fn schedule_sidecar<'a, B: Backend<'a>>(engine: &B, snapshot: &std::path::Path,
    receive: &mut mpsc::Receiver<NativeRequest>, stats: &Mutex<serde_json::Value>, max_sequences: usize,
    drafts: Drafts, length: crate::shared::draft::length::DraftLength, eos: Vec<u32>, decode_share: DecodeShareArgs, prefix: &PrefixArgs,
    loop_abort: LoopAbortConfig, select: SelectPlacement,
    media: &mut MediaAdmission<Prompt, B::Encoder>,
    preparer: Option<&cuteafd_api::openai::media::MediaPreparer>,
    sidecar_turn: Option<std::sync::Arc<crate::shared::gpu_turn::GpuTurn>>,
    initialized: impl FnOnce() -> Result<()>)
    -> Result<()> {
    let result = schedule_inner(
        engine, snapshot, receive, stats, max_sequences, drafts, length, eos,
        decode_share, prefix, loop_abort, select, media, preparer, true, None, sidecar_turn, None, initialized,
    );
    if let Err(error) = &result {
        fail_queued_inputs(error, media, receive);
    }
    result
}

#[cfg(any(test, feature = "test-support"))]
#[allow(clippy::too_many_arguments)]
pub fn schedule_with_trace_for_test<'a, B: Backend<'a>>(engine: &B, snapshot: &std::path::Path,
    receive: &mut mpsc::Receiver<NativeRequest>, stats: &Mutex<serde_json::Value>, max_sequences: usize,
    drafts: Drafts, length: crate::shared::draft::length::DraftLength, eos: Vec<u32>, decode_share: DecodeShareArgs, prefix: &PrefixArgs,
    loop_abort: LoopAbortConfig, select: SelectPlacement,
    media: &mut MediaAdmission<Prompt, B::Encoder>,
    preparer: Option<&cuteafd_api::openai::media::MediaPreparer>,
    trace_path: Option<&std::path::Path>,
    initialized: impl FnOnce() -> Result<()>)
    -> Result<()> {
    let result = schedule_inner(
        engine, snapshot, receive, stats, max_sequences, drafts, length, eos,
        decode_share, prefix, loop_abort, select, media, preparer, false, None, None, trace_path, initialized,
    );
    if let Err(error) = &result {
        fail_queued_inputs(error, media, receive);
    }
    result
}

#[allow(clippy::too_many_arguments)]
fn schedule_inner<'a, B: Backend<'a>>(engine: &B, snapshot: &std::path::Path,
    receive: &mut mpsc::Receiver<NativeRequest>, stats: &Mutex<serde_json::Value>, max_sequences: usize,
    drafts: Drafts, length: crate::shared::draft::length::DraftLength, eos: Vec<u32>, decode_share: DecodeShareArgs, prefix: &PrefixArgs,
    loop_abort: LoopAbortConfig, select: SelectPlacement,
    media: &mut MediaAdmission<Prompt, B::Encoder>,
    preparer: Option<&cuteafd_api::openai::media::MediaPreparer>,
    is_sidecar: bool,
    primary_gpu_turn: Option<std::sync::Arc<crate::shared::gpu_turn::GpuTurn>>,
    sidecar_turn: Option<std::sync::Arc<crate::shared::gpu_turn::GpuTurn>>,
    trace_path: Option<&std::path::Path>,
    initialized: impl FnOnce() -> Result<()>)
    -> Result<()> {
    let geometry = engine.geometry();
    let streamed_scoring = engine.streamed_prefill_scoring();
    anyhow::ensure!(geometry.decode_rows > 0 && max_sequences <= geometry.decode_rows
        && max_sequences <= geometry.slots, "scheduler lanes exceed target decode/state capacity");
    let width = match drafts { Drafts::Neural { depth, .. } => depth, Drafts::None => 0 };
    let sidecar = is_sidecar || sidecar_turn.is_some() || console::is_sidecar_scope();
    // Publish readiness only after all fallible scheduler-owned startup work.
    // Sidecars never take the paired primary SchedulerTurn: they coordinate as
    // co-resident MediaTurn owners via `sidecar_turn`. Primary schedulers bind
    // the explicit paired GpuTurn (or process-wide paired GpuTurn) even when
    // local media is off.
    let gpu_turn = if sidecar {
        None
    } else {
        resolve_scheduler_gpu_turn(media.encoder(), primary_gpu_turn)
            .or_else(crate::shared::gpu_turn::process_paired_turn)
    };
    let turn = crate::shared::gpu_turn::SchedulerMedia::new(gpu_turn.as_deref())?;
    let mut gpu_owners = SchedulerGpuOwners::new(engine.library(), sidecar, sidecar_turn.clone());
    let (starts, mut grammars, tokenizer, mut shared, mut trace, mut prefills, mut reserve, runtime, mut kv_tier) = initialize(|| {
        let (family, cache) = engine.prefix_cache(prefix, max_sequences)?;
        gpu_owners.set_prefix(family, cache);
        let kv_tier = {
            let mode = prefix.kv_tier.into_mode();
            if mode.is_enabled() {
                let (family, cache) = gpu_owners.prefix_mut();
                let runtime = engine
                    .build_kv_tier_runtime(prefix, family, cache)?
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "KV_TIER={mode:?} requested, but backend '{}' did not attach a KV tiering runtime",
                            geometry.family
                        )
                    })?;
                anyhow::ensure!(
                    runtime.mode() == mode,
                    "backend '{}' KV tier runtime mode {:?} disagrees with requested {:?}",
                    geometry.family,
                    runtime.mode(),
                    mode
                );
                Some(runtime)
            } else {
                None
            }
        };
        if streamed_scoring {
            if !console::is_sidecar_scope() {
                cuteafd_bench::context::set_resolved("prefill-scoring", "streamed");
            }
        }
        let starts = crate::shared::prefix::MessageStarts::load(snapshot, engine.message_starts(), engine.user_header(),
            engine.shared_start_by_default())?
            .with_boundaries_by_default(engine.boundaries_by_default())
            .with_unstable_tail(snapshot, engine.unstable_tail())?;
        let grammars = crate::shared::constraints::Compiler::with_vocab(
            engine.library(), snapshot.join("tokenizer.json"), geometry.vocab_size, eos);
        let tokenizer = cuteafd_loader_io::LoadedTokenizer::from_snapshot(snapshot)?;
        let selector = TokenSelector::new(engine.library(), select, geometry.vocab_size, geometry.decode_rows)?;
        gpu_owners.set_selector(selector);
        engine.selector_ready(gpu_owners.selector_mut())?;
        let shared = if width > 0 {
            let (traced, scored) = crate::shared::draft::history::score_readback(length.control());
            engine.configure_draft_scores(traced, scored);
            let policy = Policy::new(length, width, engine.draft_head_kind());
            Some(match engine.draft_batch_limit() {
                Some(batch) => policy.with_batch(batch),
                None => policy,
            })
        } else { None };
        let trace = match trace_path {
            #[cfg(any(test, feature = "test-support"))]
            Some(path) => Some(Trace(crate::shared::speculation_trace::Trace::open_path_for_test(path)?)),
            #[cfg(not(any(test, feature = "test-support")))]
            Some(_) => unreachable!("trace_path override is test-only"),
            None => Trace::open()?,
        };
        let prefills = prefill_queue::<B::Placement, B::Draft>(decode_share)?;
        let reserve = Reserve::new(
            prefix.reserve.config(geometry.max_context)?,
            gpu_owners.cache_ref().pool().page_rows(),
        );
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
        Ok((starts, grammars, tokenizer, shared, trace, prefills, reserve, runtime, kv_tier))
    }, initialized)?;
    let mut free_slots: Vec<i32> = (0..geometry.slots as i32).rev().collect();
    let mut active: Vec<Active<'_, B::Placement, B::Draft>> = Vec::new();
    // Decoding requests waiting for KV pages: they keep their slot and units, skip rounds.
    let mut stalled: Vec<Active<'_, B::Placement, B::Draft>> = Vec::new();
    let mut in_flight_restores: std::collections::BTreeMap<u64, PendingVaultRestore<'_, '_, B>> = std::collections::BTreeMap::new();
    let mut deferred_captures: std::collections::VecDeque<DeferredKvTierCapture<B::Placement>> = std::collections::VecDeque::new();
    let mut deferred_capture_waiters = Vec::<DeferredCaptureWaiter<MediaReady<Prompt>>>::new();
    let mut next_deferred_capture_id = 1u64;
    let kv_tier_wakeup = kv_tier.as_ref().map(|t| t.scheduler_wakeup());
    let (mut requests, mut generated_total, mut admissions) = (0u64, 0u64, 0u64);
    let mut lane = DecodeLane { steps: 0, trace_round: 0, verify_s: 0.0, timing: DraftTiming::default(),
        stats: VerifyStats::new(geometry.decode_rows) };
    // This family's only decode lane (`LaneSupport::One`), polled on this thread.
    let lanes = LaneSet::default();
    let neural = matches!(drafts, Drafts::Neural { .. });
    let mut followers = Vec::<Follower<MediaReady<Prompt>>>::new();
    let mut kv_waiter = cuteafd_engine::prefix::DeferredAdmission::<MediaReady<Prompt>>::default();
    let mut gate = PublishGate::default();
    let offer = || turn.offer(|| engine.require_live());
    let elastic_wakeup = engine.elastic_vmm_wakeup();
    let elastic_idle_interval = engine.elastic_vmm_idle_poll_interval();
    let burst = !turn.is_active() && !sidecar
        && media.encoder_mut().video_burst_encoder().is_some();
    let elastic_stop_signal = engine.elastic_sidecar_stop_signal();
    let mut accepted_events = AcceptedEvents::default();
    let mut channel_closed = false;
    let (loop_result, unproven_dma) = {
        let (family, cache, selector) = gpu_owners.parts_mut();
        let run_result = crate::shared::api::run_scheduler(|| {
    loop {
        lanes::check_drain(engine.library(), Ok(()))?;
        if elastic_stop_signal
            .as_ref()
            .is_some_and(|(flag, _)| flag.load(std::sync::atomic::Ordering::Acquire))
        {
            return Ok(());
        }
        engine.require_live()?;
        // A timed-out peer wait skipped itself: every paired engine of this
        // process is terminal, whether or not its backend checks the record.
        engine.library().check_peer_wait_timeout()?;
        if active.is_empty() && prefills.is_empty() {
            offer()?;
        }
        // Poll elastic VMM wake/completion/idle-evict events between complete step submissions.
        engine.poll_elastic_vmm(cache, family)?;
        engine.on_active_requests_changed(active.len() + stalled.len() + prefills.len());
        if let Some(reason) = cuteafd_transport::health::failure_reason() {
            anyhow::bail!("expert wire unavailable until restart: {reason}");
        }
        let mut eviction_stepped_this_tick = false;
        if let Some(tier) = kv_tier.as_mut() {
            tier.begin_scheduler_tick();
            progress_kv_tier(
                Some(tier),
                engine,
                &geometry,
                family,
                cache,
                prefix,
                &starts,
                media,
                &mut prefills,
                &mut in_flight_restores,
                &mut deferred_captures,
                &mut free_slots,
                &mut accepted_events,
                &mut admissions,
                true,
                &mut eviction_stepped_this_tick,
                sidecar_turn.as_deref(),
            )?;
            flush_pending_prompt_captures(
                kv_tier.as_mut(),
                family,
                cache,
                &mut active,
                &mut stalled,
                &mut eviction_stepped_this_tick,
                sidecar_turn.as_deref(),
            )?;
        }
        followers.retain(|f| {
            let closed = f.ready.job().job.events.is_closed();
            if closed { accepted_events.retire(&f.ready.job().job.events); }
            !closed
        });
        deferred_capture_waiters.retain(|w| {
            let closed = w.ready.job().job.events.is_closed();
            if closed { accepted_events.retire(&w.ready.job().job.events); }
            !closed
        });
        let mut cancelled = |prompt: &Prompt| {
            let closed = prompt.job.events.is_closed();
            if closed { accepted_events.retire(&prompt.job.events); }
            closed
        };
        media.progress_temporal(&mut cancelled);
        // Never park on an owner that needs us to yield its paired GPU turn.
        if burst && !active.is_empty() && !media.is_empty() {
            progress_video(media, cancelled, Instant::now() + Duration::from_millis(10));
        }
        let unavailable_tier_slots = kv_tier.as_ref().map_or(0, |t| t.unavailable_state_slot_count());
        let usable_slots = geometry.slots.saturating_sub(unavailable_tier_slots);
        if usable_slots == 0
            && kv_tier
                .as_ref()
                .is_some_and(|t| t.pending_slot_release_count() == 0 && t.quarantined_state_slot_count() > 0)
        {
            anyhow::bail!("all scheduler state slots permanently quarantined by unproven KV tier DMA");
        }
        let admit_cap = max_sequences.min(usable_slots);
        while active.len() + stalled.len() + prefills.len() + in_flight_restores.len() + deferred_captures.len() < admit_cap {
            let busy = !active.is_empty() || !stalled.is_empty() || !prefills.is_empty()
                || !in_flight_restores.is_empty()
                || !deferred_captures.is_empty()
                || kv_tier.as_ref().is_some_and(|t| t.has_blocking_work());
            let kv = kv_waiter.poll(cache.pool().admission_free(), cache.pool().release_epoch(), busy,
                |ready| {
                    let closed = ready.job().job.events.is_closed();
                    if closed { accepted_events.retire(&ready.job().job.events); }
                    closed
                });
            let remaining = admit_cap - active.len() - stalled.len() - prefills.len()
                - in_flight_restores.len() - deferred_captures.len();
            let poll = poll_admission(kv, &mut followers, &prefills, deferred_capture_waiters.len(),
                remaining, || wake_deferred_capture_waiter(&mut deferred_capture_waiters, &deferred_captures));
            let ready = match poll {
                AdmissionPoll::Blocked => break,
                AdmissionPoll::Ready(ready) => ready,
                AdmissionPoll::Empty => match media.poll(|prompt| {
                    let closed = prompt.job.events.is_closed();
                    if closed { accepted_events.retire(&prompt.job.events); }
                    closed
                }) {
                    MediaPoll::Ready(ready) => match maybe_follow(
                        engine, cache, prefix, &starts, &prefills, &mut followers, neural, ready,
                    ) {
                        Some(ready) => ready,
                        None => continue,
                    },
                    MediaPoll::Failed(prompt, error) => {
                        let _ = prompt.job.events.send(Err(engine.media_failure(error)));
                        accepted_events.retire(&prompt.job.events);
                        continue;
                    }
                    MediaPoll::Pending | MediaPoll::Empty => {
                        cache.tick();
                        if gate.due(!busy, [requests, generated_total, active.len() as u64, prefills.len() as u64,
                            stalled.len() as u64], Instant::now()) {
                            publish(stats, requests, generated_total, active.len(), prefills.len(), cache, media, preparer, &lane.stats,
                                &reserve, stalled.len(), kv_tier.as_ref(), !busy, |s, idle| engine.extend_stats(s, idle));
                        }
                        let job = if !busy && media.is_empty() {
                            engine.poll_idle()?;
                            let received = loop {
                                if elastic_wakeup.is_some() { engine.poll_elastic_vmm(cache, family)?; }
                                let mut experts = Next::default();
                                for at in [Boundary::Idle, Boundary::Order] {
                                    // A request that is here already goes first, and a server that ends moves nothing more: an error there
                                    // would make a failure of it.
                                    let ends = receive.is_closed() || elastic_stop_signal.as_ref()
                                        .is_some_and(|(flag, _)| flag.load(std::sync::atomic::Ordering::Acquire));
                                    if ends || !receive.is_empty() { break; }
                                    // What the later boundary says holds for landings and orders together, and replaces what the earlier one said.
                                    experts = engine.at_expert_boundary(at)?;
                                }
                                let arms = IdleArms {
                                    elastic: elastic_wakeup.as_deref().map(|wakeup| (wakeup, elastic_idle_interval.unwrap_or(Duration::from_secs(1)))),
                                    stop: elastic_stop_signal.as_ref().map(|(flag, notify)| (&**flag, &**notify)),
                                    experts,
                                };
                                let mut wait = || match arms.only_a_request() {
                                    true => turn.receive(&runtime, receive).map(IdleEvent::Job),
                                    false => turn.receive_select(&runtime, arms.wait(receive)),
                                };
                                let event = match console::is_sidecar_scope() {
                                    true => wait()?,
                                    false => crate::shared::phase_stats::GLOBAL.time_idle_wait(wait)?,
                                };
                                match event {
                                    IdleEvent::Job(job) => break job,
                                    IdleEvent::Stopped => break None,
                                    IdleEvent::Elastic => {
                                        engine.poll_elastic_vmm(cache, family)?;
                                        cache.tick();
                                    }
                                    IdleEvent::Experts => {}
                                }
                            };
                            match received {
                                Some(job) => job,
                                None => return Ok(()),
                            }
                        } else {
                            match receive.try_recv() {
                                Ok(job) => job,
                                Err(tokio::sync::mpsc::error::TryRecvError::Empty) => break,
                                Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => {
                                    channel_closed = true;
                                    break;
                                }
                            }
                        };
                        accepted_events.track(&job.events);
                        if let Some(timing) = &job.prefill_timing {
                            timing.dequeued();
                        }
                        if let Err(reason) = engine.prepare_request_for_elastic_sidecar(cache, family) {
                            let _ = job.events.send(Err(NativeFailure::ElasticUnavailable(reason)));
                            accepted_events.retire(&job.events);
                            continue;
                        }
                        if let Err(error) = probe::validate_scoring(&job.probe,
                            streamed_scoring) {
                            let _ = job.events.send(Err(NativeFailure::BadRequest(format!("scoring: {error:#}"))));
                            accepted_events.retire(&job.events);
                            continue;
                        }
                        if let Err(failure) = require_vision(&job, !job.media.is_empty() || !job.images.is_empty(), media.encoder()) {
                            let _ = job.events.send(Err(failure));
                            accepted_events.retire(&job.events);
                            continue;
                        }
                        let Some(tokens) = crate::shared::api::admission_result(&job.events,
                            probe::prompt_ids(&job.probe, || Ok(job.encode_prompt(&tokenizer)?))) else {
                            accepted_events.retire(&job.events);
                            continue;
                        };
                        if engine.supports_verify_timing() {
                            if let Some(timing) = probe::verify_timing::admit(&job.probe, busy || !media.is_empty()) {
                                let probe = job.probe.clone().expect("verify timing is a probe");
                                let outcome = timing.and_then(|timing| {
                                    probe::admitted(&job.probe, geometry.family, &tokens, 0);
                                    engine.run_verify_timing(family, cache, selector, &mut free_slots, &tokens, &timing)
                                });
                                match outcome {
                                    Ok(record) => {
                                        probe.verify_timing(record);
                                        let _ = job.events.send(Ok(InferenceChunk::Ready {
                                            system_fingerprint: engine.system_fingerprint(),
                                            prompt_usage: PromptUsage { prompt_tokens: probe.record().prompt_ids.len(), prompt_cache_hit_tokens: 0 },
                                        }));
                                        let _ = job.events.send(Ok(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Length }));
                                    }
                                    Err(error) => {
                                        probe.fail(format!("verify timing: {error:#}"));
                                        // A terminal device failure also invalidates every queued request.
                                        // Keep this probe tracked so fail_in_flight delivers Worker to it too.
                                        if engine.require_live().is_err() { return Err(error); }
                                        let _ = job.events.send(Err(NativeFailure::BadRequest(format!("verify timing: {error:#}"))));
                                    }
                                }
                                accepted_events.retire(&job.events);
                                continue;
                            }
                        }
                        let events = job.events.clone();
                        let (prompt, mut request_media, jobs) = match engine.prepare(job, tokens) {
                            Ok(prepared) => prepared,
                            Err(error) => {
                                let _ = events.send(Err(NativeFailure::bad_request(error).within(Reserve::limit(cache, family, geometry.max_context))));
                                accepted_events.retire(&events);
                                continue;
                            }
                        };
                        if prompt.tokens.is_empty() || prompt.tokens.len() >= geometry.max_context {
                            let _ = events.send(Err(NativeFailure::prompt_outside(prompt.tokens.len(), geometry.max_context)
                                .within(Reserve::limit(cache, family, geometry.max_context))));
                            accepted_events.retire(&events);
                            continue;
                        }
                        if let Err(error) = engine.probe_features(&prompt, &mut request_media, &mut media.cache, snapshot) {
                            if let Some(probe) = &prompt.job.probe { probe.fail(format!("reference features: {error:#}")); }
                            let _ = events.send(Err(NativeFailure::BadRequest(format!("reference features: {error:#}"))));
                            accepted_events.retire(&events);
                            drop(request_media); media.cache.prune_reservations();
                            continue;
                        }
                        // Plain-text requests carry no media spans or encode jobs: bypass the
                        // bounded `media` queue so 16 queued vision/audio jobs never reject
                        // text-only traffic with 503 QueueFull (#1604).
                        let resume = if jobs.is_empty() {
                            0
                        } else {
                            peek_prompt(engine, &cache, neural, &prompt)
                        };
                        let waiter = MediaWaiter::new(prompt, request_media, jobs, resume)?;
                        match waiter.into_ready() {
                            Ok(ready) => {
                                if ready.job().job.events.is_closed() {
                                    accepted_events.retire(&ready.job().job.events);
                                    continue;
                                }
                                match maybe_follow(
                                    engine, cache, prefix, &starts, &prefills, &mut followers, neural, ready,
                                ) {
                                    Some(ready) => ready,
                                    None => continue,
                                }
                            }
                            Err(waiter) => {
                                if let Err((_, error)) = media.enqueue(waiter) {
                                    let _ = events.send(Err(engine.media_failure(error)));
                                    accepted_events.retire(&events);
                                }
                                continue;
                            }
                        }
                    }
                },
            };
            accepted_events.track(&ready.job().job.events);
            if let Err(failure) = require_vision(&ready.job().job, image_count(ready.media()) != 0, media.encoder()) {
                let _ = ready.job().job.events.send(Err(failure));
                accepted_events.retire(&ready.job().job.events);
                continue;
            }
            let reject = |accepted: &mut AcceptedEvents, ready: &MediaReady<Prompt>, message: String| {
                let _ = ready.job().job.events.send(Err(NativeFailure::BadRequest(message)));
                accepted.retire(&ready.job().job.events);
            };
            let Some(constraint) = crate::shared::api::admission_result(&ready.job().job.events,
                ready.job().job.constraint.as_ref().map(|spec| grammars.matcher(spec)).transpose()) else {
                accepted_events.retire(&ready.job().job.events);
                continue;
            };
            if let Some(probe) = &ready.job().job.probe {
                if let Err(error) = probe.spec.validate_cold_steps(ready.job().tokens.len(), geometry.prefill_rows, geometry.decode_rows) {
                    probe.fail(format!("cold replay: {error:#}"));
                    reject(&mut accepted_events, &ready, format!("cold replay: {error:#}"));
                    continue;
                }
            }
            let rope = match engine.coordinates(&ready.job().tokens, &ready.job().job, ready.media()) {
                Ok(rope) => rope,
                Err(error) => { reject(&mut accepted_events, &ready, format!("rotary positions: {error:#}")); continue; }
            };
            let cold = ready.cold() || probe::cold(&ready.job().job.probe);
            // Rows a verify may write past the last kept one come with every reservation.
            let lease = match reserve.lease(ready.job().tokens.len(), ready.job().job.max_tokens, geometry.decode_rows,
                Reserve::limit(cache, family, geometry.max_context)) {
                Ok(lease) => lease,
                Err(error) => {
                    let _ = ready.job().job.events.send(Err(NativeFailure::prompt_too_long(error.prompt, error.limit.saturating_sub(1), error.to_string())));
                    accepted_events.retire(&ready.job().job.events);
                    continue;
                }
            };
            let capacity = lease.end();
            cache.tick();
            let request_neural = effective_neural(neural, &ready.job().job.probe);
            let compatible = |saved: &B::Meta, frontier| engine.snapshot_compatible(saved, frontier, request_neural);
            let page_rows = cache.pool().page_rows();
            let holding: Vec<Holding<'_>> = prefills
                .iter()
                .map(|p| Holding { lease: p.lease, pages: p.placement.units(), draft: family.draft_demand(&p.placement) })
                .chain(in_flight_restores.values().map(|r| Holding {
                    lease: r.lease,
                    pages: &r.card_pages,
                    draft: family.draft_demand(&r.placement),
                }))
                .chain(deferred_captures.iter().filter(|c| !c.placement.units().is_empty()).map(|c| {
                    let pages = c.placement.units();
                    Holding {
                        lease: Lease::finished(pages.len().saturating_mul(page_rows)),
                        pages,
                        draft: family.draft_demand(&c.placement),
                    }
                }))
                .collect();

            let identity = family.record_format();
            let filter_fn: Option<&dyn Fn(&B::Meta, usize) -> bool> =
                engine.needs_snapshot_filter(request_neural).then_some(&compatible as &dyn Fn(&B::Meta, usize) -> bool);
            // If an immediate follow-up extends a retiring snapshot parked in `deferred_captures`,
            // park ONLY this follow-up in the non-head-of-line `deferred_capture_waiters` list
            // (NEVER in `kv_waiter`'s single head-of-line slot!) and `continue` so unrelated queued
            // prompts keep admitting immediately with zero head-of-line stall (`#53410` `[NIT] #7`).
            if !cold && !deferred_captures.is_empty() {
                if let Some(capture_id) = deferred_captures
                    .iter()
                    .find(|c| c.matches_prefix(&ready.job().keys))
                    .map(|c| c.id)
                {
                    drop(holding);
                    deferred_capture_waiters.push(DeferredCaptureWaiter { capture_id, ready });
                    continue;
                }
            }
            // Opt-in `#1521` KV tiering returning-conversation / vaulted-prefix restore path.
            // Completely skipped when `kv_tier` is `None` (`KV_TIER=off`, zero overhead).
            if let Some(tier) = kv_tier.as_mut() {
                let device_resume = if cold {
                    0
                } else {
                    peek_prompt(engine, cache, neural, ready.job())
                };
                let vault_hit = if cold {
                    None
                } else {
                    tier.match_available_vaulted_prefix(
                        Some(cache),
                        ready.job().keys.tokens(),
                        ready.job().keys.spans(),
                        true,
                        &identity,
                        filter_fn,
                    )
                };
                if let Some(vhit) = vault_hit.filter(|h| h.resume > device_resume) {
                    let Some(slot) = free_slots.pop() else {
                        drop(holding);
                        reject(&mut accepted_events, &ready, "state slots exhausted".into());
                        continue;
                    };
                    let admit_started = Instant::now();
                    let active_demands: Vec<cuteafd_engine::reserve::Demand<'_>> = active
                        .iter()
                        .chain(&stalled)
                        .map(|a| {
                            let pages = family.pages(&a.placement);
                            cuteafd_engine::reserve::Demand {
                                lease: a.lease,
                                held: pages.len(),
                                pages,
                                committed: a.placement.len(),
                                produced: a.generated,
                                decoding: true,
                                draft: family.draft_demand(&a.placement),
                            }
                        })
                        .chain(holding.iter().map(|h| cuteafd_engine::reserve::Demand {
                            lease: h.lease,
                            held: h.pages.len(),
                            pages: h.pages,
                            committed: h.lease.prompt(),
                            produced: 0,
                            decoding: false,
                            draft: h.draft,
                        }))
                        .collect();
                    if let Err(error) = engine.prepare_admit(slot, request_neural) {
                        drop(active_demands);
                        drop(holding);
                        free_slots.push(slot);
                        return Err(error);
                    }
                    let outcome = tier.begin_vaulted_restore_with_evict_budget(
                        cache,
                        family,
                        reserve.policy_mut(),
                        &active_demands,
                        &lease,
                        family.draft_admission(0),
                        !stalled.is_empty(),
                        vhit.snapshot_id,
                        &mut eviction_stepped_this_tick,
                        |units| engine.placement(units, slot),
                    );
                    drop(active_demands);
                    match outcome {
                        Ok(crate::shared::kv_paging::BeginRestoreOutcome::Admitted {
                            conversation_id,
                            placement,
                            card_pages,
                        }) => {
                            drop(holding);
                            in_flight_restores.insert(
                                conversation_id,
                                PendingVaultRestore {
                                    conversation_id,
                                    slot,
                                    ready,
                                    constraint,
                                    rope,
                                    placement,
                                    card_pages,
                                    capacity,
                                    lease,
                                    admit_started,
                                    request_neural,
                                },
                            );
                            progress_kv_tier(
                                kv_tier.as_mut(),
                                engine,
                                &geometry,
                                family,
                                cache,
                                prefix,
                                &starts,
                                media,
                                &mut prefills,
                                &mut in_flight_restores,
                                &mut deferred_captures,
                                &mut free_slots,
                                &mut accepted_events,
                                &mut admissions,
                                false,
                                &mut eviction_stepped_this_tick,
                                sidecar_turn.as_deref(),
                            )?;
                            continue;
                        }
                        Ok(crate::shared::kv_paging::BeginRestoreOutcome::Waiting) => {
                            drop(holding);
                            engine.abort_admit(slot);
                            free_slots.push(slot);
                            let more_evict_steps = !tier.has_blocking_work()
                                && eviction_stepped_this_tick
                                && cache.freeing_victim_snapshot(None).is_some();
                            let busy_now = busy
                                || !in_flight_restores.is_empty()
                                || tier.has_blocking_work()
                                || more_evict_steps;
                            let epoch = if more_evict_steps {
                                cache.pool().release_epoch().wrapping_sub(1)
                            } else {
                                cache.pool().release_epoch()
                            };
                            match kv_waiter.defer_until_release(ready, busy_now, epoch) {
                                Ok(()) => break,
                                Err(ready) => {
                                    let maximum = reserve.largest_prompt(cache, family, &lease, ready.job().job.max_tokens,
                                        Reserve::limit(cache, family, geometry.max_context));
                                    let _ = ready.job().job.events.send(Err(NativeFailure::prompt_too_long(lease.prompt(), maximum,
                                        "prompt leaves no room for output in the GPU KV pool")));
                                    accepted_events.retire(&ready.job().job.events);
                                    continue;
                                }
                            }
                        }
                        // Review #5381 I11/I13: snapshot disappeared (e.g. dropped by tier failure
                        // while making card room) — return slot and fall through cleanly to normal
                        // card/cold admission rather than failing a cold-servable request!
                        Ok(crate::shared::kv_paging::BeginRestoreOutcome::SnapshotUnavailable) => {
                            engine.abort_admit(slot);
                            free_slots.push(slot);
                            tracing::info!(
                                snapshot_id = vhit.snapshot_id,
                                "kv_tier vaulted snapshot became unavailable before restore; falling back to card/cold admission"
                            );
                        }
                        Err(crate::shared::kv_paging::KvPagingError::OversizedContext {
                            requested_tokens,
                            hot_card_tokens,
                        }) => {
                            drop(holding);
                            engine.abort_admit(slot);
                            free_slots.push(slot);
                            let _ = ready.job().job.events.send(Err(NativeFailure::prompt_too_long(
                                requested_tokens,
                                hot_card_tokens,
                                "Landing 1 context exceeds GPU hot KV pool",
                            )));
                            accepted_events.retire(&ready.job().job.events);
                            continue;
                        }
                        Err(err) => {
                            // Non-capacity restore admission failure before anything was emitted:
                            // fall through cleanly to normal card/cold prefill!
                            engine.abort_admit(slot);
                            free_slots.push(slot);
                            tracing::warn!(
                                snapshot_id = vhit.snapshot_id,
                                error = %err,
                                "kv_tier restore admission failed; falling back to card/cold admission"
                            );
                        }
                    }
                }
            }

            let Some(extent) = reserve.admit(cache, family, &active, &stalled, &holding, &lease) else {
                drop(holding);
                // Waits for the drain rule: a retirement or a release retries it.
                match kv_waiter.defer_until_release(ready, busy, cache.pool().release_epoch()) {
                    Ok(()) => break,
                    Err(ready) => {
                        let maximum = reserve.largest_prompt(cache, family, &lease, ready.job().job.max_tokens,
                            Reserve::limit(cache, family, geometry.max_context));
                        let _ = ready.job().job.events.send(Err(NativeFailure::prompt_too_long(lease.prompt(), maximum,
                            "prompt leaves no room for output in the GPU KV pool")));
                        accepted_events.retire(&ready.job().job.events);
                        continue;
                    }
                }
            };
            drop(holding);

            // Under GPU KV pressure when KV tiering is active, vault inactive snapshots exclusively
            // BEFORE `PrefixCache::admit_*` would otherwise drop them. Accounts for BOTH per-half
            // parity needs (I1) AND pages shared from a device prefix hit (I6), protecting the
            // exact compatible/identity-matched entry admission will select (I2)!
            if let Some(tier) = kv_tier.as_mut() {
                let total_pages = cache.pool().pages_for(extent.max(ready.job().tokens.len()));
                let device_hit = (!cold)
                    .then(|| {
                        cache.peek_device_hit_entry(
                            ready.job().keys.tokens(),
                            ready.job().keys.spans(),
                            true,
                            filter_fn,
                            Some(&identity),
                        )
                    })
                    .flatten();
                let need_halves = match device_hit {
                    Some((_, resume)) if resume > 0 => {
                        let writable = family.write_frontier(resume);
                        cache.pool().fork_need_writable(resume, total_pages, writable).0
                    }
                    _ => cache.pool().need_for(0..total_pages).0,
                };
                let free_h = cache.pool().free_halves();
                if free_h[0] < need_halves[0] || free_h[1] < need_halves[1] {
                    let evict_res = if eviction_stepped_this_tick {
                        Ok(crate::shared::kv_paging::EvictStepResult::InProgress)
                    } else {
                        let res = tier.ensure_free_halves_step(
                            cache,
                            family,
                            need_halves,
                            device_hit.map(|(id, _)| id),
                        );
                        if !matches!(res, Ok(crate::shared::kv_paging::EvictStepResult::NoEvictableVictim)) {
                            eviction_stepped_this_tick = true;
                        }
                        res
                    };
                    match evict_res {
                        Ok(crate::shared::kv_paging::EvictStepResult::InProgress) => {
                            let epoch = if !tier.has_blocking_work() {
                                cache.pool().release_epoch().wrapping_sub(1)
                            } else {
                                cache.pool().release_epoch()
                            };
                            match kv_waiter.defer_until_release(ready, true, epoch) {
                                Ok(()) => break,
                                Err(ready) => {
                                    reject(&mut accepted_events, &ready, "KV tier eviction in progress; admission deferred".into());
                                    continue;
                                }
                            }
                        }
                        Ok(_) => {}
                        Err(err) => {
                            tracing::warn!(error = %err, "kv_tier pressure eviction error; falling back to card admission");
                        }
                    }
                }
            }

            let Some(slot) = free_slots.pop() else {
                reject(&mut accepted_events, &ready, "state slots exhausted".into());
                continue;
            };
            let admit_started = Instant::now();
            let _admit_guard = match engine.enter_step_gate() {
                Ok(guard) => guard,
                Err(reason) => {
                    free_slots.push(slot);
                    cache.clear_for_evicted_sidecar();
                    let _ = ready.job().job.events.send(Err(NativeFailure::ElasticUnavailable(reason)));
                    accepted_events.retire(&ready.job().job.events);
                    continue;
                }
            };
            // Lookup, fork of the retained units and restore of the state mark (byte-exact).
            let admission = {
                let _sidecar = match crate::shared::gpu_turn::acquire_sidecar_turn(sidecar_turn.as_deref()) {
                    Ok(guard) => guard,
                    Err(error) => {
                        free_slots.push(slot);
                        return Err(error);
                    }
                };
                if ready.job().job.events.is_closed() {
                    free_slots.push(slot);
                    accepted_events.retire(&ready.job().job.events);
                    continue;
                }
                if let Err(error) = engine.prepare_admit(slot, request_neural) {
                    free_slots.push(slot);
                    return Err(error);
                }
                ready.job().admit_prefix(cache, family, ready.job().tokens.len(), extent, cold, filter_fn,
                    |units| engine.placement(units, slot))
            };
            let admitted = match admission {
                Ok(admitted) => admitted,
                // The prefix engine retained these pages. Keep the slot and
                // backend binding pinned too, even if this was a cold admission.
                Err(error) if error.requires_quarantine() => {
                    return Err(anyhow::Error::new(error).context(lanes::UnprovenDrain));
                }
                Err(error) => {
                    engine.abort_admit(slot);
                    free_slots.push(slot);
                    match kv_waiter.defer(ready, &error, busy, cache.pool().release_epoch()) {
                        Ok(()) => break,
                        Err(ready) => reject(&mut accepted_events, &ready, format!("{error:#}")),
                    }
                    continue;
                }
            };
            let resume = admitted.resume;
            let ready = match ready.reconcile(resume) {
                Ok(ready) => ready,
                Err(waiter) => {
                    release(family, cache, &mut free_slots, &admitted.placement, geometry.family, || engine.cancel(&admitted.placement));
                    let events = waiter.job.job.events.clone();
                    if let Err((_, error)) = media.enqueue(waiter) {
                        let _ = events.send(Err(engine.media_failure(error)));
                        accepted_events.retire(&events);
                    }
                    continue;
                }
            };
            if let Some(probe) = &ready.job().job.probe {
                let (encoded, ms) = ready.encoding();
                probe.encoding(encoded, ms);
            }
            let (Prompt { job, tokens, keys }, request_media) = ready.into_parts();
            let images = image_count(&request_media);
            admissions += 1;
            let mut placement = admitted.placement;
            // Native ids and this request's grids rebuild positions on EVERY restore.
            let mut seq = B::Draft::default();
            let _sidecar = crate::shared::gpu_turn::acquire_sidecar_turn(sidecar_turn.as_deref())?;
            let bound = engine.bind_request(&mut placement, rope, request_media, &tokens, resume)
                .and_then(|()| if request_neural { engine.restore_draft(&placement, resume, &tokens, &mut seq) }
                    else { Ok(()) });
            drop(_sidecar);
            if !bound_before_ready(bound, || {
                release(family, cache, &mut free_slots, &placement, geometry.family, || engine.cancel(&placement));
                accepted_events.retire(&job.events);
            }, &job.events) { continue; }
            if let Some(timing) = &job.prefill_timing {
                tracing::info!(request_id = %timing.request_id(), tokens = tokens.len(), cached = resume,
                    receipt_to_admit_us = timing.received().elapsed().as_micros() as u64, "request_admitted");
            }
            job.prefix_cache_source.set(resume, admitted.source.as_ref().is_some_and(|source| source.host));
            probe::admitted(&job.probe, geometry.family, &tokens, resume);
            let _ = job.events.send(Ok(InferenceChunk::Ready {
                system_fingerprint: engine.system_fingerprint(),
                prompt_usage: PromptUsage { prompt_tokens: tokens.len(), prompt_cache_hit_tokens: resume },
            }));
            if let Some(from) = probe::scoring(&job.probe) {
                // Teacher-forced scoring: every row's logits, no generation, nothing retained.
                let mut first_pass = true;
                let scored = probe::score(engine.library(), &job.probe, &tokens, from, geometry.prefill_rows,
                    engine.scoring_verify_capacity().min(geometry.decode_rows), probe::verify_rows(&job.probe),
                    streamed_scoring, engine.bms_pages(), &mut placement,
                    |placement, chunk, rows, position| {
                        offer()?;
                        let _sidecar = crate::shared::gpu_turn::acquire_sidecar_turn(sidecar_turn.as_deref())?;
                        if std::mem::take(&mut first_pass) {
                            cuteafd_api::openai::first_prefill(std::iter::once((job.prefill_timing.as_deref(), 0)));
                        }
                        let out = if streamed_scoring {
                            engine.prefill_scoring(placement, chunk, rows, position, &job.probe, cache.pool())?
                        } else {
                            engine.prefill_device(placement, chunk, rows, cache.pool())?.map(probe::ScoreLogits::Device)
                        };
                        engine.at_expert_boundary(Boundary::Land)?;
                        Ok(out)
                    },
                    // One piece: the scoring plan ends each decode step in its first row's page.
                    |placement, chunk| {
                        offer()?;
                        let _sidecar = crate::shared::gpu_turn::acquire_sidecar_turn(sidecar_turn.as_deref())?;
                        score_appended(engine, placement, chunk, cache.pool())?.context("scoring needs every layer")
                    });
                turn.check()?;
                if sidecar_turn.as_deref().is_some_and(crate::shared::gpu_turn::GpuTurn::is_closed) {
                    anyhow::bail!("paired primary GPU turn closed; sidecar cannot submit CUDA work");
                }
                match scored {
                    Ok(_) => { let _ = job.events.send(Ok(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Length })); }
                    Err(error) => { let _ = job.events.send(Err(NativeFailure::Worker(format!("scoring: {error:#}")))); }
                }
                accepted_events.retire(&job.events);
                release(family, cache, &mut free_slots, &placement, geometry.family, || engine.cancel(&placement));
                continue;
            }
            let ticket = console::admit(tokens.len(), resume, job.max_tokens, constraint.is_some(), images,
                admit_started, job.usage.clone());
            if let (Some(usage), Some(session)) = (&job.usage, admitted.source.as_ref().and_then(|s| s.session.as_ref())) {
                usage.session(session.clone(), "prefix");
            }
            if let Some(source) = admitted.source {
                tracing::info!(tokens = tokens.len(), resume, kind = ?source.kind, frontier = source.frontier,
                    host = source.host, "prefix cache hit");
            }
            // A cold probe keeps the same chunk plan (identical numerics); it only skips the captures.
            let plan = prefix.plan(&starts, &tokens, resume, |_| geometry.prefill_rows,
                cache.enabled().then(|| family.capture_reach()), keys.spans());
            // A whole-prompt hit brings its first token's logits: nothing to prefill.
            let logits = admitted.after.and_then(|after| after.logits).map(|logits| logits.to_vec());
            let plan = if let Some(probe) = job.probe.as_ref().filter(|p| !p.spec.cold_steps.is_empty()) {
                PointPlan { chunks: probe.spec.cold_steps.iter().map(|step| step.end).collect(), points: Vec::new() }
            } else if logits.is_some() { PointPlan::default() } else { plan };
            engine.plan_draft_context(&placement, tokens.len(),
                &plan.points.iter().map(|&(_, point)| point).collect::<Vec<_>>())?;
            // Family table rows for the whole prompt are read from admission
            // on, in the plan's chunks, overlapping earlier members' work.
            let ahead = if logits.is_none() { engine.read_ahead(&placement, &tokens, resume, &plan.chunks) } else { None };
            prefills.push(Prefill { job, constraint, tokens, keys, done: resume, resume, plan, pending_points: Vec::new(), chunks: 0, failure: PrefillFailure::Local,
                placement, capacity, lease, seq, logits, first: None, prompt_row: None,
                started: Instant::now(), ahead, busy: 0.0, phases: [0.0; 2], id: admissions, ticket });
        }
        // Proactive capture headroom AFTER admission and BEFORE prefill so newly admitted prompts
        // on a full bank start vacating a slot before prefill completes (`#53410` `[IMPORTANT] #4`,
        // `[NIT] #6`), strictly respecting the 1-eviction-step-per-tick budget.
        if kv_tier.is_some() {
            if !eviction_stepped_this_tick && deferred_captures.is_empty() {
                if let Some(tier) = kv_tier.as_mut() {
                    let min_tok = cache.min_tokens().max(1);
                    let active_prompt_capture = prefills.iter().any(|p| {
                        !probe::cold(&p.job.probe)
                            && (!p.plan.points.is_empty()
                                || !p.pending_points.is_empty()
                                || (p.resume < p.tokens.len() && p.tokens.len() >= min_tok))
                    }) || active.iter().chain(&stalled).any(|a| a.pending_prompt_capture.is_some());
                    let active_turn_capture = active.iter().any(|a| {
                        !probe::cold(&a.job.probe)
                            && a.placement.len().saturating_add(1) >= min_tok
                    });
                    match tier.step_capture_headroom(
                        cache,
                        family,
                        active_prompt_capture,
                        active_turn_capture,
                    ) {
                        Ok(true) => eviction_stepped_this_tick = true,
                        Ok(false) => {}
                        Err(err) => {
                            eviction_stepped_this_tick = true;
                            tracing::warn!(error = %err, "kv_tier proactive capture headroom eviction failed");
                        }
                    }
                }
            }
            flush_pending_prefill_points(
                kv_tier.as_mut(),
                family,
                cache,
                &mut prefills,
                &mut eviction_stepped_this_tick,
                sidecar_turn.as_deref(),
            )?;
        }
        let mut admitted_any = false;
        if prefills.due(!active.is_empty()) {
            let caching = cache.enabled();
            // One chunk of each waiting prompt (whole prompts with --decode-share 0).
            let limits = engine.checked_packed_limits()?;
            let finished = round_packed(&mut prefills, limits, engine.packed_table_budget(), max_sequences,
                engine.bms_pages(), turn.prefill_excluded(), packed_chunk,
                |p, end| engine.packed_table_entries(&p.placement, end),
                |group| {
                    if group.len() > 1 {
                        if let Err(error) = offer() {
                            let reason = error.to_string();
                            return group.iter_mut().map(|p| {
                                p.failure = PrefillFailure::FailedPass;
                                Err(anyhow::anyhow!(reason.clone()))
                            }).collect();
                        }
                        let _sidecar = match crate::shared::gpu_turn::acquire_sidecar_turn(sidecar_turn.as_deref()) {
                            Ok(guard) => guard,
                            Err(error) => {
                                let reason = error.to_string();
                                return group.iter_mut().map(|p| {
                                    p.failure = PrefillFailure::FailedPass;
                                    Err(anyhow::anyhow!(reason.clone()))
                                }).collect();
                            }
                        };
                        // Re-check client cancellation after waiting for the paired GPU turn.
                        if group.iter().all(|p| p.job.events.is_closed()) {
                            return group.iter_mut().map(|p| {
                                p.failure = PrefillFailure::Cancelled;
                                Err(anyhow::anyhow!("client went away"))
                            }).collect();
                        }
                        return prefill_group_with_kv_tier(
                            engine,
                            family,
                            cache,
                            kv_tier.as_mut(),
                            &mut eviction_stepped_this_tick,
                            selector,
                            group,
                            neural,
                        );
                    }
                    group.iter_mut().map(|p| {
                if p.job.events.is_closed() {
                    p.failure = PrefillFailure::Cancelled;
                    anyhow::bail!("client went away");
                }
                if p.done == p.tokens.len() { return Ok(Chunk::Done); }
                offer().inspect_err(|_| p.failure = PrefillFailure::FailedPass)?;
                let _sidecar = crate::shared::gpu_turn::acquire_sidecar_turn(sidecar_turn.as_deref())
                    .inspect_err(|_| p.failure = PrefillFailure::FailedPass)?;
                // Re-check cancellation after acquiring the paired GPU turn so a
                // request that disconnected while queued launches no CUDA work.
                if p.job.events.is_closed() {
                    p.failure = PrefillFailure::Cancelled;
                    anyhow::bail!("client went away");
                }
                let _step_guard = match engine.enter_step_gate() {
                    Ok(guard) => guard,
                    Err(reason) => {
                        cache.clear_for_evicted_sidecar();
                        p.failure = PrefillFailure::Evicted;
                        anyhow::bail!("{reason}");
                    }
                };
                let timer = Instant::now();
                if !console::is_sidecar_scope() {
                    crate::shared::phase_stats::GLOBAL.record_first_chunk_wait(p.chunks, p.started, timer);
                }
                let end = p.plan.chunks.get(p.chunks).copied().unwrap_or(p.tokens.len());
                let count = end - p.done;
                let chunk = &p.tokens[p.done..end];
                // Its demand gathers own the running chunk from here on.
                if let Some(ahead) = &p.ahead { ahead.running(); }
                let decode = p.job.probe.as_ref().and_then(|probe| probe.spec.cold_steps.get(p.chunks))
                    .is_some_and(|step| step.decode);
                let (result, phases) = isolated_phases(engine.profile(), || -> crate::shared::prefill_packing::MemberOutcome {
                    let start = p.placement.len();
                    let units = crate::shared::prefill_pipeline::PrefillUnitObserver::begin();
                    // Cold steps end in a prefill, so a decode-shaped step's logits go unused.
                    let logits = if decode { score_appended(engine, &mut p.placement, chunk, cache.pool())? }
                    else {
                        cuteafd_api::openai::first_prefill(std::iter::once((p.job.prefill_timing.as_deref(), p.chunks)));
                        engine.prefill_device(&mut p.placement, chunk, 1, cache.pool())?
                    };
                    let units = (!decode).then(|| units.finish().unwrap_or(1));
                    if end == p.tokens.len() {
                        // The first token, while this prompt's logits are the workspace's.
                        // Propagate every post-prefill consumer error (including constraint
                        // mask construction and `take`) out of `guard_step_consumer` so
                        // guarded backends drain or quarantine queued compute work before
                        // `FailedPass` cleanup calls `release_failed`.
                        engine.guard_step_consumer(|| {
                            let mut logits = logits.context("prefill produced no logits")?;
                            // A decode-shaped cold replay returns all rows; the next
                            // token and prompt snapshot use only its last logit row.
                            if logits.rows > 1 {
                                logits = logits.last_row(engine.library())?;
                            }
                            if caching && !probe::cold(&p.job.probe) && p.resume < p.tokens.len() {
                                p.prompt_row = Some(logits.row_host(engine.library(), 0)?);
                            }
                            if let Some(units) = units {
                                probe::prefill_units(&p.job.probe, units);
                            }
                            if probe::wants_first(&p.job.probe) {
                                probe::device_rows(engine.library(), &p.job.probe, &logits, 0, 1, p.tokens.len())?;
                            }
                            let mut batch = SelectBatch::default();
                            batch.push_next_with_stop(
                                p.job.sampling, p.constraint.as_mut(), p.placement.len() as u64,
                                geometry.vocab_size, &p.job.stop_token_ids, p.job.stop_policy(),
                            )?;
                            let selected = selector.select(&logits, &batch)?;
                            p.first = Some(take(p.constraint.as_mut(), &selected[0])?);
                            Ok(())
                        })?;
                    }
                    if effective_neural(neural, &p.job.probe) {
                        let open = open_draft_point(&p.plan, p.chunks, end, engine.open_draft_at_points());
                        let next = if open { None } else { p.tokens.get(end).copied() };
                        engine.prefill_draft(&p.placement, start, chunk, next, &mut p.seq)?;
                    }
                    Ok(Ok(()))
                });
                let result = if !decode && matches!(result, Ok(Ok(()))) {
                    match engine.at_expert_boundary(Boundary::Land) {
                        Ok(_) => result,
                        Err(error) => Err(error),
                    }
                } else {
                    result
                };
                add_phases(&mut p.phases, phases);
                p.busy += timer.elapsed().as_secs_f64();
                let outcome = result.inspect_err(|_| p.failure = PrefillFailure::FailedPass)?;
                p.commit_chunk(end, outcome)?;
                probe::prefill_step(&p.job.probe, count);
                p.ticket.prefill(count, p.chunks, p.plan.chunks.len(), timer);
                finish_point(engine, family, cache, kv_tier.as_mut(), &mut eviction_stepped_this_tick, p, neural)?;
                Ok(if p.done == p.tokens.len() { Chunk::Done } else { Chunk::More })
                    }).collect()
                });
            turn.check()?;
            if sidecar_turn.as_deref().is_some_and(crate::shared::gpu_turn::GpuTurn::is_closed) {
                anyhow::bail!("paired primary GPU turn closed; sidecar cannot submit CUDA work");
            }
            let mut terminal_error: Option<anyhow::Error> = None;
            let mut finished = finished.into_iter();
            while let Some((mut p, prefilled)) = finished.next() {
                let (placement, resume) = (p.placement.clone(), p.resume);
                let failed_step = prefilled.is_err();
                let prefilled = prefilled.and_then(|()| {
                    engine.require_live().inspect_err(|_| p.failure = PrefillFailure::FailedPass)
                });
                if let Err(error) = lanes::check_drain(engine.library(), prefilled) {
                    if error.is::<lanes::UnprovenDrain>() { return Err(error); }
                    let _sidecar = if p.failure == PrefillFailure::Cancelled {
                        crate::shared::gpu_turn::acquire_sidecar_turn(sidecar_turn.as_deref())?
                    } else {
                        None
                    };
                    if p.failure == PrefillFailure::Evicted {
                        engine.abort_admit(placement.slot());
                    }
                    let retired = p.retire(family, cache, kv_tier.as_mut(), &mut eviction_stepped_this_tick, &mut next_deferred_capture_id, &mut free_slots, geometry.family, &error, || engine.cancel(&placement));
                    accepted_events.retire(&p.job.events);
                    match retired {
                        Ok(Some(deferred)) => deferred_captures.push_back(deferred),
                        Ok(None) => {}
                        Err(cleanup) => return lanes::after_cleanup(Err(error), Err(cleanup)),
                    }
                    if failed_step && terminal_error.is_none() && engine.require_live().is_err() {
                        terminal_error = Some(error);
                    }
                    continue;
                }
                // A whole-prompt hit selects from its retained logits; a prefill selected already.
                let first = match (p.first, p.logits.as_deref()) {
                    (Some(first), _) => Ok(first),
                    (None, Some(logits)) => {
                        if probe::wants_first(&p.job.probe) {
                            probe::host_row(&p.job.probe, p.tokens.len(), logits);
                        }
                        select_host(p.constraint.as_mut(), p.job.sampling, logits, p.placement.len() as u64,
                            &p.job.stop_token_ids, p.job.stop_policy())
                    }
                    (None, None) => Err(anyhow::anyhow!("prefill produced no logits")),
                };
                let first = match first {
                    Ok(first) => first,
                    Err(error) => {
                        // The client hears why (a non-finite retained row), never a bare EOF.
                        tracing::warn!("{error:#}");
                        let _ = p.job.events.send(Err(NativeFailure::Worker(format!("{error:#}"))));
                        accepted_events.retire(&p.job.events);
                        release(family, cache, &mut free_slots, &placement, geometry.family, || engine.cancel(&placement));
                        continue;
                    }
                };
                let logits = p.prompt_row.take();
                if resume < p.tokens.len() {
                    let elapsed = p.started.elapsed().as_secs_f64();
                    tracing::info!(tokens = p.tokens.len(), cached = resume, elapsed_ms = (1e3 * elapsed) as u64,
                        busy_ms = (1e3 * p.busy) as u64, tok_s = (p.tokens.len() - resume) as f64 / p.busy,
                        gpu_wait_ms = (1e3 * p.phases[0]) as u64, experts_ms = (1e3 * p.phases[1]) as u64,
                        request_id = p.job.prefill_timing.as_deref().map(|t| tracing::field::display(t.request_id())), "prefill");
                    engine.log_table_stats("prefill");
                }
                for point in p.pending_points.drain(..) {
                    cache.note_capture_skip();
                    if let Some(tier) = kv_tier.as_mut() {
                        tier.record_prompt_capture_skipped_blocked();
                    }
                    tracing::warn!(
                        point,
                        "deferred prefill checkpoint snapshot dropped at end of prefill while kv_tier eviction remained in progress"
                    );
                }
                // The prompt snapshot, taken once the first token is out (it only enqueues copies).
                let prompt = (resume < p.tokens.len() && !probe::cold(&p.job.probe)).then(|| p.keys.tokens().to_vec());
                let spans = p.keys.spans().to_vec();
                let session = p.ticket.session();
                let mut turn_closed_error: Option<anyhow::Error> = None;
                let mut prompt_capture_blocked = false;
                let mut retain_prompt = |cache: &mut PrefixCache<HostCopyEngine<'a>, B::Meta>, placement: &B::Placement| {
                    if let (Some(prompt), Some(logits)) = (&prompt, &logits) {
                        match crate::shared::gpu_turn::acquire_sidecar_turn(sidecar_turn.as_deref()) {
                            Ok(_sidecar) => {
                                let capture_blocked = kv_tier.as_mut().is_some_and(|tier| {
                                    !try_ensure_capture_room(
                                        tier,
                                        cache,
                                        family,
                                        SnapshotKind::Prompt,
                                        &mut eviction_stepped_this_tick,
                                    )
                                });
                                if capture_blocked {
                                    prompt_capture_blocked = true;
                                } else {
                                    cache.capture_session(session.clone());
                                    if let Err(error) = capture_with_kv_tier_drop_tracking(
                                        cache,
                                        family,
                                        kv_tier.as_mut(),
                                        SnapshotKind::Prompt,
                                        false,
                                        prompt,
                                        &spans,
                                        placement,
                                        After::from_logits(logits, true),
                                    ) {
                                        tracing::warn!("prompt snapshot not retained: {error:#}");
                                    }
                                }
                            }
                            Err(error) => {
                                tracing::warn!("prompt snapshot skipped: {error:#}");
                                turn_closed_error = Some(error);
                            }
                        }
                    }
                };
                let job_events = p.job.events.clone();
                let admitted = (|| -> Result<Active<'_, B::Placement, B::Draft>> {
                    let loop_abort = loop_abort.guard(p.job.finish_detail.clone(), p.id);
                    let mut request = Active {
                        keyed_history: p.keys.tokens().to_vec(),
                        history: p.tokens,
                        output: Output::for_family(geometry.family, snapshot)?,
                        job: p.job, constraint: p.constraint, placement: p.placement, draft: p.seq,
                        proposed: 0, accepted: 0, cycles: 0, turn: None, pending_prompt_capture: None,
                        capacity: p.capacity, lease: p.lease, next: 0, generated: 0, started: Instant::now(), id: p.id,
                        ticket: p.ticket,
                        loop_abort,
                        looped: false,
                    };
                    request.next = first;
                    if effective_neural(neural, &request.job.probe) {
                        request.draft.close(request.next);
                    }
                    Ok(request)
                })();
                match admitted {
                    Ok(mut request) => {
                        if request.emit_first(|placement| retain_prompt(cache, placement), &mut requests, &mut generated_total) {
                            accepted_events.retire(&request.job.events);
                            if turn_closed_error.is_none() {
                                let deferred = prompt_capture_blocked
                                    .then(|| {
                                        let (rows, logits) = (prompt.clone()?, logits.as_deref()?);
                                        let id = next_deferred_capture_id;
                                        next_deferred_capture_id = next_deferred_capture_id.saturating_add(1);
                                        Some(DeferredKvTierCapture {
                                            id,
                                            kind: SnapshotKind::Prompt,
                                            park: false,
                                            rows,
                                            spans: spans.clone(),
                                            after: After::from_logits(logits, true),
                                            session: session.clone(),
                                            placement: request.placement.clone(),
                                            generated: 0,
                                        })
                                    })
                                    .flatten();
                                if let Some(deferred) = deferred {
                                    deferred_captures.push_back(deferred);
                                } else {
                                    release(family, cache, &mut free_slots, &request.placement, geometry.family, || engine.cancel(&request.placement));
                                }
                            }
                        } else {
                            if prompt_capture_blocked {
                                if let (Some(rows), Some(logits)) = (prompt.clone(), logits.as_deref()) {
                                    request.pending_prompt_capture = Some(PendingPromptCapture {
                                        rows,
                                        spans: spans.clone(),
                                        after: After::from_logits(logits, true),
                                        session: session.clone(),
                                    });
                                }
                            }
                            active.push(request);
                            admitted_any = true;
                        }
                    }
                    Err(error) => {
                        tracing::warn!("admission failed: {error:#}");
                        let _ = job_events.send(Err(NativeFailure::Worker(format!("{error:#}"))));
                        accepted_events.retire(&job_events);
                        retain_prompt(cache, &placement);
                        if prompt_capture_blocked {
                            cache.note_capture_skip();
                            if let Some(tier) = kv_tier.as_mut() {
                                tier.record_prompt_capture_skipped_blocked();
                            }
                            tracing::warn!("prompt snapshot skipped on admission error while kv_tier eviction was in progress");
                        }
                        if turn_closed_error.is_none() {
                            release(family, cache, &mut free_slots, &placement, geometry.family, || engine.cancel(&placement));
                        }
                    }
                }
                if let Some(turn_error) = turn_closed_error {
                    return Err(turn_error);
                }
            }
            if let Some(error) = terminal_error {
                return Err(error);
            }
            engine.require_live()?;
            prefills.settle(!active.is_empty());
            engine.poll_elastic_vmm(cache, family)?;
            engine.on_active_requests_changed(active.len() + stalled.len() + prefills.len());
        }
        // Ended requests (early termination, the deadlock break, closed stalls) release their
        // pages inside the round, before anything is granted. Reap closed stalls BEFORE the
        // KV tiering growth estimate so departed clients never add phantom growth or hide free
        // pages (Review #5381 N2). Include `deferred_captures` as holders so `KvReserve::round`
        // never deadlock-breaks a live request while a deferred capture holds pages; if all live
        // work stalls under genuine pressure, drop the oldest deferred capture and retry
        // immediately (`#53410` `[BLOCKER] #1`). While a KV-tier eviction is actively vaulting to
        // satisfy growth, defer unvaulted card eviction in `make_room_for` so a growing request
        // never drops the snapshot currently being vaulted (`#53410` `[IMPORTANT] #2`).
        let stalled_ids: Vec<_> = stalled.iter().map(|a| a.id).collect();
        let page_rows = cache.pool().page_rows();
        let deferred_growth_for_kv_tier = loop {
            let holding: Vec<Holding<'_>> = prefills
                .iter()
                .map(|p| Holding { lease: p.lease, pages: p.placement.units(), draft: family.draft_demand(&p.placement) })
                .chain(in_flight_restores.values().map(|r| Holding {
                    lease: r.lease,
                    pages: &r.card_pages,
                    draft: family.draft_demand(&r.placement),
                }))
                .chain(deferred_captures.iter().filter(|c| !c.placement.units().is_empty()).map(|c| {
                    let pages = c.placement.units();
                    Holding {
                        lease: Lease::finished(pages.len().saturating_mul(page_rows)),
                        pages,
                        draft: family.draft_demand(&c.placement),
                    }
                }))
                .collect();
            let mut dropped_pending_prompts = 0u64;
            let mut end_decoding = |cache: &mut PrefixCache<HostCopyEngine<'a>, B::Meta>, mut request: Active<'_, B::Placement, B::Draft>| {
                if let Some(shared) = shared.as_mut() { shared.release(request.ticket.id()); }
                let closed = request.job.events.is_closed();
                if request.pending_prompt_capture.is_some() {
                    dropped_pending_prompts = dropped_pending_prompts.saturating_add(1);
                }
                drop_pending_prompt_capture_on_retire(
                    cache,
                    None,
                    &mut request,
                    if closed { "stream_closed" } else { "kv_pressure" },
                );
                cache.note_unmarked_turn(if closed { UnmarkedTurn::StreamClosed } else { UnmarkedTurn::KvPressure }, request.generated);
                if !closed { let _ = request.finish(InferenceFinishReason::Length); }
                accepted_events.retire(&request.job.events);
                crate::shared::serve::retire(&mut request.ticket, request.generated, &mut requests, &mut generated_total);
                release(family, cache, &mut free_slots, &request.placement, geometry.family, || engine.cancel(&request.placement));
            };
            if kv_tier.is_some() {
                Reserve::reap_closed_stalled(cache, &mut stalled, &mut end_decoding);
            }
            let mut defer_card_eviction = false;
            if let Some(tier) = kv_tier.as_mut() {
                let growth_halves = reserve.pending_growth_halves(cache, family, &active, &stalled, &holding);
                let free_h = cache.pool().free_halves();
                if growth_halves[0] > free_h[0] || growth_halves[1] > free_h[1] {
                    let evict_res = if eviction_stepped_this_tick {
                        None
                    } else {
                        let res = tier.ensure_free_halves_step(cache, family, growth_halves, None);
                        if !matches!(res, Ok(crate::shared::kv_paging::EvictStepResult::NoEvictableVictim)) {
                            eviction_stepped_this_tick = true;
                        }
                        Some(res)
                    };
                    let free_after = cache.pool().free_halves();
                    let still_short = growth_halves[0] > free_after[0] || growth_halves[1] > free_after[1];
                    if still_short {
                        defer_card_eviction = match evict_res {
                            Some(Ok(crate::shared::kv_paging::EvictStepResult::InProgress)) => true,
                            Some(_) => tier.coordinator().active_eviction().is_some(),
                            None => {
                                tier.coordinator().active_eviction().is_some()
                                    || cache.freeing_victim_snapshot(None).is_some()
                            }
                        };
                    }
                }
            }
            // A cancelled restore keeps its card pages until its copies have landed. They come back
            // by themselves, so a round in which everybody waits for them is not a deadlock.
            defer_card_eviction |= kv_tier
                .as_ref()
                .is_some_and(|t| t.coordinator().pending_cleanup_holding_card_pages_count() > 0);
            cache.set_kv_tier_defer_card_eviction(defer_card_eviction);
            let round_res = reserve.round(cache, family, &mut active, &mut stalled, &holding, &mut end_decoding);
            cache.set_kv_tier_defer_card_eviction(false);
            drop(holding);
            if let Some(tier) = kv_tier.as_mut() {
                for _ in 0..dropped_pending_prompts {
                    tier.record_prompt_capture_skipped_blocked();
                }
            }
            round_res?;
            if !defer_card_eviction
                && active.is_empty()
                && !stalled.is_empty()
                && prefills.is_empty()
                && in_flight_restores.is_empty()
                && !deferred_captures.is_empty()
            {
                if drop_oldest_deferred_capture_for_pressure(
                    kv_tier.as_mut(),
                    engine,
                    &geometry,
                    family,
                    cache,
                    &mut deferred_captures,
                    &mut free_slots,
                ) {
                    continue;
                }
            }
            break defer_card_eviction && active.is_empty() && !stalled.is_empty();
        };
        if active.is_empty() {
            if channel_closed
                && stalled.is_empty()
                && prefills.is_empty()
                && in_flight_restores.is_empty()
                && deferred_captures.is_empty()
                && deferred_capture_waiters.is_empty()
                && media.is_empty()
                && kv_waiter.len() == 0
                && followers.is_empty()
                && !kv_tier.as_ref().is_some_and(|t| t.has_blocking_work())
            {
                return Ok(());
            }
            if deferred_growth_for_kv_tier {
                if kv_tier.as_ref().is_some_and(|t| t.has_parked_driver_work()) {
                    if let Some(wake) = kv_tier_wakeup.as_ref() {
                        runtime.block_on(async {
                            tokio::select! {
                                _ = wake.notified() => {}
                                _ = tokio::time::sleep(Duration::from_millis(2)) => {}
                            }
                        });
                    }
                }
                continue;
            }
            if kv_waiter.len() > 0
                && kv_waiter.retry_due(
                    cache.pool().admission_free(),
                    cache.pool().release_epoch(),
                    !stalled.is_empty()
                        || !prefills.is_empty()
                        || !in_flight_restores.is_empty()
                        || !deferred_captures.is_empty()
                        || kv_tier.as_ref().is_some_and(|t| t.has_blocking_work()),
                )
            {
                continue;
            }
            if let Some(wake) = kv_tier_wakeup.as_ref().filter(|_| {
                !in_flight_restores.is_empty()
                    || !deferred_captures.is_empty()
                    || kv_tier.as_ref().is_some_and(|t| t.has_blocking_work())
            }) {
                runtime.block_on(async {
                    tokio::select! {
                        _ = wake.notified() => {}
                        _ = tokio::time::sleep(Duration::from_millis(2)) => {}
                    }
                });
                continue;
            }
            if !media.is_empty() || !stalled.is_empty() { std::thread::sleep(Duration::from_millis(1)); }
            continue;
        }
        let resumed_from_stalled = active.iter().any(|a| stalled_ids.contains(&a.id));
        offer()?;
        let members = active.len() as u64;
        let prefill_waiting = !prefills.is_empty();
        // Review #5381 B2: isolate any quarantined frame per-request rather than taking down the
        // whole scheduler if an active request ever references a quarantined frame.
        let mut decode_step_fence = if let Some(tier) = kv_tier.as_mut() {
            loop {
                let frames: Vec<(u32, u64)> = active
                    .iter()
                    .flat_map(|a| a.placement.units().iter().copied())
                    .map(|p| (p, u64::from(cache.pool().generation(p))))
                    .collect();
                if frames.is_empty() {
                    break None;
                }
                match tier.pin_gpu_step(0, frames) {
                    Ok(ev) => break Some(ev),
                    Err(crate::shared::kv_paging::KvPagingError::FrameQuarantined { frame, frame_gen }) => {
                        let mut removed_any = false;
                        for idx in (0..active.len()).rev() {
                            let references_bad = active[idx]
                                .placement
                                .units()
                                .iter()
                                .any(|&p| tier.coordinator().fences().is_quarantined(p, u64::from(cache.pool().generation(p))));
                            if references_bad {
                                let mut bad = active.remove(idx);
                                drop_pending_prompt_capture_on_retire(
                                    cache,
                                    Some(tier),
                                    &mut bad,
                                    "frame_quarantined",
                                );
                                cache.note_unmarked_turn(UnmarkedTurn::DecodeError, bad.generated);
                                if let Some(shared) = shared.as_mut() { shared.release(bad.ticket.id()); }
                                let _ = bad.job.events.send(Err(NativeFailure::Worker(format!(
                                    "KV tier frame ({frame}, gen={frame_gen}) permanently quarantined"
                                ))));
                                accepted_events.retire(&bad.job.events);
                                crate::shared::serve::retire(&mut bad.ticket, bad.generated, &mut requests, &mut generated_total);
                                retire_quarantined_request(
                                    family,
                                    cache,
                                    tier,
                                    &bad.placement,
                                    geometry.family,
                                    || engine.cancel(&bad.placement),
                                );
                                removed_any = true;
                            }
                        }
                        if !removed_any {
                            anyhow::bail!("kv_tier decode step fence: frame ({frame}, gen={frame_gen}) quarantined");
                        }
                    }
                    Err(err) => anyhow::bail!("kv_tier decode step fence: {err}"),
                }
            }
        } else {
            None
        };
        lanes::check_drain(engine.library(), Ok(()))?;
        if active.is_empty() {
            if let (Some(tier), Some(event)) = (kv_tier.as_mut(), decode_step_fence.take()) {
                tier.retire_gpu_step(event);
            }
            continue;
        }
        let (cycle, finished) = {
            let _sidecar = crate::shared::gpu_turn::acquire_sidecar_turn(sidecar_turn.as_deref())?;
            let cycle = Instant::now();
            // Re-check cancellation after waiting for the paired GPU turn so
            // disconnected clients launch zero unnecessary decode work.
            if active.iter().all(|a| a.job.events.is_closed()) {
                for request in &active { cache.note_unmarked_turn(UnmarkedTurn::StreamClosed, request.generated); }
                (cycle, vec![true; active.len()])
            } else {
                let round_res = runtime.block_on(lanes.run_one(|lease| decode_round(lease, engine, &geometry, drafts,
                    &mut lane, &mut active, &mut shared, selector, cache, family, &mut free_slots, &mut trace,
                    &mut accepted_events, cycle, admitted_any || resumed_from_stalled)));
                let round_res = lanes::check_drain(engine.library(), round_res);
                if round_res.as_ref().is_err_and(|error| error.is::<lanes::UnprovenDrain>()) {
                    return round_res.map(drop);
                }
                if let (Some(tier), Some(event)) = (kv_tier.as_mut(), decode_step_fence.take()) {
                    tier.retire_gpu_step(event);
                }
                let Some(finished) = round_res? else {
                    if !console::is_sidecar_scope() {
                        crate::shared::phase_stats::GLOBAL.record_decode_call(cycle.elapsed().as_nanos() as u64, prefill_waiting, members);
                    }
                    continue;
                };
                (cycle, finished)
            }
        };
        lanes::check_drain(engine.library(), Ok(()))?;
        if let (Some(tier), Some(event)) = (kv_tier.as_mut(), decode_step_fence.take()) {
            tier.retire_gpu_step(event);
        }
        for index in (0..active.len()).rev() {
            if !finished[index] {
                continue;
            }
            let mut request = active.remove(index);
            drop_pending_prompt_capture_on_retire(
                cache,
                kv_tier.as_mut(),
                &mut request,
                "request_complete",
            );
            accepted_events.retire(&request.job.events);
            if let Some(shared) = shared.as_mut() { shared.release(request.ticket.id()); }
            crate::shared::serve::retire(&mut request.ticket, request.generated, &mut requests, &mut generated_total);
            let seconds = request.started.elapsed().as_secs_f64();
            let phases = std::mem::take(&mut *engine.profile().borrow_mut());
            tracing::info!(tokens = request.generated, seconds, tok_s = request.generated as f64 / seconds,
                active = active.len(), steps = lane.steps, cycles = request.cycles, proposed = request.proposed,
                accepted = request.accepted, tokens_per_cycle = request.generated as f64 / request.cycles.max(1) as f64,
                verify_s = lane.verify_s, draft_s = lane.timing.seconds, draft_steps = lane.timing.steps, gpu_wait_s = phases[0],
                experts_s = phases[1], "request complete");
            engine.log_table_stats("decode");
            (lane.steps, lane.verify_s, lane.timing) = (0, 0.0, DraftTiming::default());
            let mut deferred_turn_capture: Option<DeferredKvTierCapture<B::Placement>> = None;
            if let Some(row) = request.turn.take() {
                // The conversation so far: every committed row (the last token is not in it).
                let rows = &request.keyed_history[..request.placement.len()];
                let spans = request.placement.spans();
                let _sidecar = crate::shared::gpu_turn::acquire_sidecar_turn(sidecar_turn.as_deref())?;
                let capture_blocked = kv_tier.as_mut().is_some_and(|tier| {
                    !try_ensure_capture_room(
                        tier,
                        cache,
                        family,
                        SnapshotKind::Turn,
                        &mut eviction_stepped_this_tick,
                    )
                });
                if capture_blocked {
                    let rows_vec = rows.to_vec();
                    let spans_vec = spans.to_vec();
                    let session = request.ticket.session();
                    let generated = request.generated;
                    if let Err(error) = request.keep_reply(&tokenizer) {
                        tracing::warn!("reply tokens not kept: {error:#}");
                    }
                    let id = next_deferred_capture_id;
                    next_deferred_capture_id = next_deferred_capture_id.saturating_add(1);
                    deferred_turn_capture = Some(DeferredKvTierCapture {
                        id,
                        kind: SnapshotKind::Turn,
                        park: false,
                        rows: rows_vec,
                        spans: spans_vec,
                        after: After::from_logits(&row, true),
                        session,
                        placement: request.placement.clone(),
                        generated,
                    });
                } else {
                    cache.capture_session(request.ticket.session());
                    match capture_with_kv_tier_drop_tracking(
                        cache,
                        family,
                        kv_tier.as_mut(),
                        SnapshotKind::Turn,
                        false,
                        rows,
                        spans,
                        &request.placement,
                        After::from_logits(&row, true),
                    ) {
                        Ok(true) => tracing::debug!(frontier = rows.len(), generated = request.generated, "turn snapshot retained"),
                        Ok(false) => cache.note_unmarked_turn(UnmarkedTurn::CaptureSkipped, request.generated),
                        Err(error) => {
                            cache.note_unmarked_turn(UnmarkedTurn::CaptureError, request.generated);
                            tracing::warn!("turn snapshot not retained: {error:#}");
                        }
                    }
                    if let Err(error) = request.keep_reply(&tokenizer) {
                        tracing::warn!("reply tokens not kept: {error:#}");
                    }
                }
            }
            if let Some(deferred) = deferred_turn_capture {
                deferred_captures.push_back(deferred);
            } else {
                release(family, cache, &mut free_slots, &request.placement, geometry.family, || engine.cancel(&request.placement));
            }
        }
        cache.tick();
        if kv_tier.is_some() {
            progress_kv_tier(
                kv_tier.as_mut(),
                engine,
                &geometry,
                family,
                cache,
                prefix,
                &starts,
                media,
                &mut prefills,
                &mut in_flight_restores,
                &mut deferred_captures,
                &mut free_slots,
                &mut accepted_events,
                &mut admissions,
                false,
                &mut eviction_stepped_this_tick,
                sidecar_turn.as_deref(),
            )?;
        }
        let idle = active.is_empty() && prefills.is_empty() && stalled.is_empty()
            && in_flight_restores.is_empty() && deferred_captures.is_empty()
            && deferred_capture_waiters.is_empty()
            && !kv_tier.as_ref().is_some_and(|t| t.has_blocking_work());
        if gate.due(idle, [requests, generated_total, active.len() as u64, prefills.len() as u64, stalled.len() as u64],
            Instant::now()) {
            publish(stats, requests, generated_total, active.len(), prefills.len(), cache, media, preparer, &lane.stats,
                &reserve, stalled.len(), kv_tier.as_ref(), idle, |s, idle| engine.extend_stats(s, idle));
        }
        console::gauges(|| console::Gauges::prefix_cache(cache, active.len() + stalled.len(), prefills.len(),
            receive.len() + kv_waiter.len() + followers.len() + deferred_capture_waiters.len()));
        let elapsed = cycle.elapsed();
        if !console::is_sidecar_scope() {
            crate::shared::phase_stats::GLOBAL.record_decode_call(elapsed.as_nanos() as u64, prefill_waiting, members);
        }
        prefills.stepped(elapsed.as_secs_f64());
        engine.poll_elastic_vmm(cache, family)?;
        engine.on_active_requests_changed(active.len() + stalled.len() + prefills.len());
    }
        });
        // A failed lane drain can still target tier and elastic mappings.
        // Latch before cancellation, release, tier shutdown or any client wakeup.
        let run_result = lanes::check_drain(engine.library(), run_result);
        let run_result = if engine.library().is_quarantined_after_failed_drain() {
            run_result
        } else {
            // Quiesce tier DMA before destroying the elastic VMM pool.
            let kv_tier_shutdown = shutdown_kv_tier(
                kv_tier.as_mut(), engine, cache, family, &mut in_flight_restores,
                &mut deferred_captures, &mut accepted_events,
            );
            if let Err(error) = &kv_tier_shutdown {
                engine.library().quarantine_module_after_failed_drain();
                tracing::error!(error = %format!("{error:#}"), "kv_tier shutdown failed");
            }
            run_result.and(kv_tier_shutdown)
        };
        let combined = if engine.library().is_quarantined_after_failed_drain() {
            // Preserve the tier's shutdown diagnostic on a non-quiescent exit.
            run_result
        } else {
            let shutdown_result = engine.shutdown_elastic_vmm(cache, family);
            lanes::check_drain(engine.library(), run_result.and(shutdown_result))
        };
        (combined, engine.library().is_quarantined_after_failed_drain())
    };
    if unproven_dma {
        gpu_owners.quarantine_for_unproven_dma();
        std::mem::forget(kv_tier);
    }
    if let Err(error) = &loop_result {
        fail_in_flight(error, &mut accepted_events, media, receive);
    } else {
        accepted_events.prune_closed();
        debug_assert!(
            accepted_events.is_empty(),
            "clean scheduler exit left {} unretired accepted request(s)",
            accepted_events.live.len()
        );
        gpu_owners.mark_clean_exit();
    }
    loop_result
}

/// Lane-owned decode state: this scheduler's only lane (`LaneSupport::One`).
struct DecodeLane {
    /// Verify steps since the last completed request, host seconds in verifies and in family draft steps.
    steps: u64,
    /// Monotonic count of traced verify rounds across the server lifetime (`SPECULATION_TRACE`).
    trace_round: u64,
    verify_s: f64,
    timing: DraftTiming,
    stats: VerifyStats,
}

/// The lane's commit: the family accepts target and drafter state together;
/// on failure every member's unaccepted replay is cancelled before release.
struct Accept<'e, 'v, 'a, B: Backend<'a>> {
    engine: &'e B,
    verified: Vec<Verified<'v, B::Placement, B::Draft, B::History>>,
    spec: bool,
    page_rows: usize,
}

impl<'a, B: Backend<'a>> LaneCommit for Accept<'_, '_, 'a, B> {
    /// Accept, then seal in one launch every BMS page the host commit completed, before the
    /// next step, any prefix capture or fork and host offload (RFC #402 C4). Only kept rows
    /// count: a member with nothing kept (poisoned, cancelled, finished without a turn) seals
    /// nothing, and rejected verify rows never complete a page.
    fn begin(&mut self) -> Result<()> {
        self.engine.accept(&mut self.verified, self.spec)?;
        self.engine.at_expert_boundary(Boundary::Tick)?;
        seal_appends(self.engine, self.page_rows, self.verified.iter().filter_map(|v| {
            let (kept, _) = v.kept?;
            Some((&*v.placement, v.start..v.start + kept))
        }))
    }
    fn ready(&mut self) -> Result<bool> { Ok(true) }
    fn publish(&mut self) -> Result<()> { Ok(()) }
    fn abort_and_drain(&mut self) -> Result<()> {
        // Each member may own pending replay. Attempt every cancellation and keep the first error.
        let mut result = Ok(());
        for verified in &self.verified {
            result = result.and(self.engine.cancel(verified.placement));
        }
        result
    }
}

/// A scoring append (teacher-forced decode scoring, a decode-shaped cold replay, a golden dump) in its
/// [`append_pieces`]: each piece commits every row and seals the page it completed before the
/// next piece stages into the request's one open page. The logits are the last piece's.
pub fn score_appended<'a, B: Backend<'a>>(engine: &B, placement: &mut B::Placement, chunk: &[u32],
    pool: &cuteafd_engine::prefix::RefPagePool) -> Result<Option<DeviceLogits>> {
    let start = placement.len();
    let mut logits = None;
    for piece in append_pieces(start..start + chunk.len(), engine.bms_pages()) {
        logits = engine.score_device(&mut [(&mut *placement, &chunk[piece.start - start..piece.end - start])], pool)?;
        engine.at_expert_boundary(Boundary::Tick)?;
        seal_appends(engine, pool.page_rows(), [(&*placement, piece.start..placement.len())])?;
    }
    Ok(logits)
}

/// Seal all pages completed by one committed batch, including scoring and golden appends.
/// Pass only kept rows. Rejected verify rows must never complete a page.
pub fn seal_appends<'a, 'p, B: Backend<'a>>(engine: &B, page_rows: usize,
    commits: impl IntoIterator<Item = (&'p B::Placement, std::ops::Range<usize>)>) -> Result<()>
where B::Placement: 'p {
    let Some(sealer) = engine.bms_sealer() else { return Ok(()) };
    let mut seals = Vec::new();
    for (placement, rows) in commits {
        seals.extend(commit_seals(placement.slot(), placement.units(), page_rows, rows.start, rows.end)?);
    }
    seal_commits(sealer, &seals)
}

/// Drafts one request may plan in a round: the batch's spare verify rows,
/// capped by the family's per-sequence verify rows (anchor included).
fn draft_room(room: usize, per_sequence: Option<usize>) -> usize {
    room.min(history::drafts_per_sequence(per_sequence))
}

/// The emitted anchor already ends history; the hint must hash it exactly once.
pub fn decode_hint<'t>(history: &'t [u32], rows: &'t [u32]) -> Option<(&'t [u32], &'t [u32])> {
    let Some((&last, prefix)) = history.split_last() else {
        tracing::warn!("decode table hint has no history");
        return None;
    };
    let &anchor = rows.first()?;
    debug_assert_eq!(last, anchor);
    if last != anchor {
        tracing::warn!("decode table hint disagrees with the emitted anchor");
        return None;
    }
    Some((prefix, rows))
}

/// Bound an advisory batch by whole tokens, keeping every live anchor before
/// admitting any drafts. Never alter the sequences passed to verify_device.
pub fn bounded_hint_members<'t>(members: &[(&'t [u32], &'t [u32])], cap: usize)
    -> Vec<(&'t [u32], &'t [u32])> {
    let anchors = members.iter().filter(|(_, rows)| !rows.is_empty()).count().min(cap);
    let mut spare = cap - anchors;
    members.iter().copied().filter(|(_, rows)| !rows.is_empty()).take(anchors).map(|(history, rows)| {
        let extra = spare.min(rows.len() - 1);
        spare -= extra;
        (history, &rows[..1 + extra])
    }).collect()
}

pub fn prefetch_anchors<'a, 't>(engine: &impl VerifyBackend<'a>, members: impl Iterator<Item = (&'t [u32], &'t u32)>) {
    let batch: Vec<_> = members.filter_map(|(history, anchor)| decode_hint(history, std::slice::from_ref(anchor))).collect();
    if !batch.is_empty() { engine.on_draft_tokens(&batch); }
}

/// Selection happens before target scratch is reused. A sharded target may
/// return compact scores and keep its frontier on the owning device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoundSamplingPath {
    CompactGreedy,
    DeviceSampled,
    CpuFallback,
}

/// One lane's exclusive access to its target and transport for this step.
/// Shared request banks must remain borrowable by other lanes across awaits.
#[allow(async_fn_in_trait)]
pub trait VerifyExecution {
    type Sampling;
    type Scores;
    async fn greedy(self) -> Result<Self::Scores>;
    async fn sampled(self, sampling: &Self::Sampling) -> Result<Self::Scores>;
    async fn full_logits(self) -> Result<Self::Scores>;
}

/// Prepare the masks synchronously at the layout's reservation boundary.
/// Only a sampled step can retain a sampling plan through commit.
pub enum VerifyTerminal<T> {
    Greedy,
    Sampled(T),
    FullLogits,
}

impl RoundSamplingPath {
    pub fn prepare<T>(self, sampling: impl FnOnce() -> Result<T>) -> Result<VerifyTerminal<T>> {
        Ok(match self {
            Self::CompactGreedy => VerifyTerminal::Greedy,
            Self::DeviceSampled => VerifyTerminal::Sampled(sampling()?),
            Self::CpuFallback => VerifyTerminal::FullLogits,
        })
    }
}

impl<T> VerifyTerminal<T> {
    pub async fn execute<B: VerifyExecution<Sampling = T>>(&self, backend: B)
        -> Result<(B::Scores, Option<&T>)> {
        Ok(match self {
            Self::Greedy => (backend.greedy().await?, None),
            Self::Sampled(plan) => (backend.sampled(plan).await?, Some(plan)),
            Self::FullLogits => (backend.full_logits().await?, None),
        })
    }
}

/// Target draws for one anchored sequence. Sampled and greedy rows use
/// the same exact-match rule. A correction or bonus is the next anchor,
/// never a row to publish to the target or drafter cache.
pub struct SelectedMember<'r> {
    pub tokens: std::borrow::Cow<'r, [u32]>,
    pub generated: usize,
    pub max_tokens: usize,
    pub policy: cuteafd_core::StopPolicy,
}

impl SelectedMember<'_> {
    pub fn verify(&self, input: &[u32], eos: Option<u32>, vocab: usize) -> Result<cuteafd_core::GreedyVerification> {
        cuteafd_core::verify_dspark_greedy_policy(input, &self.tokens, eos,
            self.max_tokens.saturating_sub(self.generated), vocab, self.generated, self.policy)
            .map_err(anyhow::Error::msg)
    }
}

/// A terminal draft can add a committed input without another emission.
/// Keep both counts in lane order until the native commit drains.
pub struct CommitPlan {
    pub accepted_drafts: u32,
    pub emitted: usize,
    pub accepted: Vec<u32>,
    pub emissions: Vec<Vec<u32>>,
}

pub struct VerifiedMember<'r> {
    pub member: usize,
    pub offset: usize,
    pub frontier: usize,
    pub selected: &'r [u32],
    pub decision: &'r cuteafd_core::GreedyVerification,
}

/// Settle the flattened target rows in request order. Stage each frontier
/// immediately after selection to preserve first-error ordering. Probes,
/// device commits and emission must wait for the complete plan.
pub fn settle_verification<'r>(inputs: &[Vec<u32>], rows: usize, eos: Option<u32>, vocab: usize,
    mut select: impl FnMut(usize, usize) -> Result<SelectedMember<'r>>,
    mut stage: impl FnMut(VerifiedMember<'_>) -> Result<()>,
) -> Result<CommitPlan> {
    anyhow::ensure!(inputs.iter().map(Vec::len).sum::<usize>() == rows, "verification score extent differs");
    let mut plan = CommitPlan { accepted_drafts: 0, emitted: 0,
        accepted: Vec::with_capacity(inputs.len()), emissions: Vec::with_capacity(inputs.len()) };
    let mut offset = 0;
    for (member, input) in inputs.iter().enumerate() {
        let selected = select(member, offset)?;
        let decision = selected.verify(input, eos, vocab)?;
        let frontier = offset + decision.accepted_inputs as usize - 1;
        stage(VerifiedMember { member, offset, frontier, selected: &selected.tokens, decision: &decision })?;
        plan.accepted_drafts += decision.accepted_inputs - 1;
        plan.emitted += decision.emitted.len();
        plan.accepted.push(decision.accepted_inputs);
        plan.emissions.push(decision.emitted);
        offset += input.len();
    }
    Ok(plan)
}

/// Facts needed between the neural pass and target execution. The history
/// ends at the emitted anchor. The mutable proposals contain drafts only.
pub struct VerifyMember<'r, 'c> {
    pub id: u64,
    pub anchor: u32,
    pub history: &'r [u32],
    pub head: Option<&'r [f32]>,
    pub greedy: bool,
    pub constraint: Option<&'r crate::shared::constraints::State<'c>>,
    pub draft_cap: usize,
    /// Eligible for advisory token hints. Never filters verification rows.
    pub prefetch: bool,
}

/// A lane may have a native sharded target and still use the scheduler's
/// complete verification plan, including its post-truncation prefetch.
pub trait VerifyBackend<'a> {
    fn explore_bucket(&self, _rows: usize) -> Option<usize> { None }
    fn row_shape(&self, rows: usize, _anchors: usize) -> usize { rows }
    fn on_draft_tokens(&self, members: &[(&[u32], &[u32])]);
}

impl<'a, B: Backend<'a>> VerifyBackend<'a> for &B {
    fn explore_bucket(&self, rows: usize) -> Option<usize> { self.verify_explore_bucket(rows) }
    fn row_shape(&self, rows: usize, anchors: usize) -> usize { self.verify_row_shape(rows, anchors) }
    fn on_draft_tokens(&self, members: &[(&[u32], &[u32])]) { self.prefetch_decode(members); }
}

/// Settle grammar and copy extensions before clamping to the backend's
/// physical shape. Reuse each proposal buffer for the final anchored input.
pub fn plan_verification<'a, 'r, 'c: 'r>(
    backend: impl VerifyBackend<'a>, policy: Option<&mut Policy>, decode_rows: usize,
    per_sequence: Option<usize>, members: impl ExactSizeIterator<Item = VerifyMember<'r, 'c>> + Clone,
    sequences: &mut [Vec<u32>],
) -> Result<(history::ShapedRound, bool)> {
    anyhow::ensure!(members.len() == sequences.len(), "verify proposal count differs from cohort");
    let mut shaped_round = match policy {
        Some(policy) => {
            let mut shaped: Vec<_> = members.clone().zip(sequences.iter_mut()).map(|(m, tokens)| Proposal {
                id: m.id, tokens, head: m.head, history: m.history, greedy: m.greedy, constraint: m.constraint,
            }).collect();
            policy.shape_with_padding(&mut shaped, decode_rows, per_sequence, |rows| backend.explore_bucket(rows))
        }
        None => history::ShapedRound::truncate_without_policy(sequences, members.clone().map(|m| m.constraint)),
    };
    for (member, tokens) in members.clone().zip(sequences.iter_mut()) {
        tokens.truncate(member.draft_cap);
        tokens.insert(0, member.anchor);
    }
    let step_rows: usize = sequences.iter().map(Vec::len).sum();
    let shape_rows = backend.row_shape(step_rows, sequences.len());
    if shape_rows < step_rows {
        anyhow::ensure!(shape_rows >= sequences.len(), "verify row shape {shape_rows} below {} anchors", sequences.len());
        trim_copy_rows(sequences, shape_rows);
    }
    for (rows, neural) in sequences.iter().zip(&mut shaped_round.neural) {
        *neural = (*neural).min(rows.len() - 1);
    }
    // Boundary 2: a replacement hint must include all live anchors. If
    // every draft was rejected, leave the earlier anchor hint in place.
    let spec = sequences.iter().any(|rows| rows.len() > 1);
    if spec {
        let batch: Vec<_> = members.zip(sequences.iter()).filter(|(m, _)| m.prefetch)
            .filter_map(|(m, rows)| decode_hint(m.history, rows)).collect();
        // Drafts belonging only to excluded members cannot improve the anchor hint.
        if batch.iter().any(|(_, rows)| rows.len() > 1) { backend.on_draft_tokens(&batch); }
    }
    Ok((shaped_round, spec))
}

/// One round of lane 0: draft, verify, select, emit and commit. `None` when
/// the step failed and its requests were released.
#[allow(clippy::too_many_arguments)]
async fn decode_round<'a, B: Backend<'a>>(lease: LaneLease<'_>, engine: &B, geometry: &Geometry, drafts: Drafts,
    lane: &mut DecodeLane, active: &mut Vec<Active<'_, B::Placement, B::Draft>>,
    shared: &mut Option<Policy>, selector: &mut TokenSelector<'_>,
    cache: &mut PrefixCache<HostCopyEngine<'a>, B::Meta>, family: &B::Prefix, free_slots: &mut Vec<i32>,
    trace: &mut Option<Trace>, accepted_events: &mut AcceptedEvents, cycle: Instant, prefetch_new_anchors: bool) -> Result<Option<Vec<bool>>> {
    // Boundary 1: reserve.round already filtered the live cohort. Submit
    // every surviving anchor before drafting, when a member joined/resumed.
    if prefetch_new_anchors {
        prefetch_anchors(&engine, active.iter().filter(|a| !a.job.events.is_closed())
            .map(|a| (a.history.as_slice(), &a.next)));
    }
    // Option C3 (`#1520` Step 4, Decision #455): pin the active resident-expert map snapshot
    // across draft + verify + selection/rollback while `#1518` RDMA staging and async GPU repacks
    // keep running continuously in parallel. RAII guard guarantees zero leaked pins on any error
    // or cancellation path.
    struct ExpertRoundGuard<'e, 'a, B: Backend<'a>> {
        engine: &'e B,
        armed: bool,
        _marker: std::marker::PhantomData<&'a ()>,
    }
    impl<'a, B: Backend<'a>> ExpertRoundGuard<'_, 'a, B> {
        fn disarm(&mut self) {
            if self.armed {
                self.armed = false;
                self.engine.release_expert_map();
            }
        }
    }
    impl<'a, B: Backend<'a>> Drop for ExpertRoundGuard<'_, 'a, B> {
        fn drop(&mut self) {
            self.disarm();
        }
    }
    // Before the hold, so that a guard of the family that fails right behind it leaves no pin.
    let mut expert_round = ExpertRoundGuard { engine, armed: true, _marker: std::marker::PhantomData };
    engine.at_expert_boundary(Boundary::Hold)?;
    let neural = matches!(drafts, Drafts::Neural { .. });
    let mut tally = console::Step::begin(lease.index());
    let engine_before = tally.live().then(|| *engine.profile().borrow());
    let (steps_before, draft_s_before) = (lane.timing.steps, lane.timing.seconds);
    // Each sequence verifies its next token plus its drafts within the decode programs' rows.
    let room = geometry.decode_rows.saturating_sub(active.len());
    let per_sequence = engine.max_verify_rows_per_sequence();
    let bms = engine.bms_pages();
    let limits: Vec<usize> = active.iter().map(|a| if probe::no_speculation(&a.job.probe) { 0 } else {
        draft_room(room, per_sequence)
            .min(a.job.max_tokens - a.generated - 1).min(a.capacity - a.placement.len() - 1)
            .min(reserved_drafts(a.placement.len(), a.placement.units().len(), cache.pool().page_rows()))
            .min(DraftLength::page_clamp(bms, a.placement.len())) }).collect();
    let mut proposals: Vec<Vec<u32>> = match shared.as_mut().filter(|_| neural) {
        None => vec![Vec::new(); active.len()],
        Some(policy) => {
            // A whole-prompt hit supplies an anchor. The backend decides whether
            // that anchor can be used before any new context row is committed.
            let requests: Vec<(u64, usize)> = active.iter().zip(&limits).map(|(a, &limit)|
                (a.ticket.id(), if a.draft.pending_rows() == 0 { 0 } else { limit })).collect();
            let depths = policy.plan_where(&requests, geometry.decode_rows, |i| engine.has_draft_block(&active[i].placement));
            let pending: usize = active.iter().map(|a| a.draft.pending_rows()).sum();
            let rows: usize = depths.iter().map(|d| d + 1).sum();
            if depths.iter().any(|&d| d > 0) || pending + rows > geometry.decode_rows / 2 {
                let mut seqs: Vec<DraftSeq<'_, _, _>> = active.iter_mut().zip(&depths).map(|(a, &depth)| DraftSeq {
                    placement: &a.placement, seq: &mut a.draft, depth }).collect();
                engine.draft(&mut seqs, &mut lane.timing, selector)?
            } else {
                vec![Vec::new(); active.len()]
            }
        }
    };
    // A drafted id outside the vocabulary is a bad value, not a scheduler fault:
    // that sequence verifies only the proposal before it (#492).
    for (a, tokens) in active.iter().zip(proposals.iter_mut()) {
        let valid = crate::shared::draft::valid_proposal_len(tokens, geometry.vocab_size, None);
        if valid < tokens.len() {
            crate::shared::draft::note_invalid_proposal(geometry.family, a.placement.slot().max(0) as usize, valid, tokens.len());
            tokens.truncate(valid);
        }
    }
    let trace_neural = trace.as_ref().map(|_| proposals.clone());
    let trace_copy = trace.as_ref().map(|_| active.iter().zip(&proposals).map(|(a, p)|
        crate::shared::draft::copy::trace_window(&a.history, p.len() + crate::shared::draft::copy::COPY_EXTENSION))
        .collect::<Vec<_>>());
    let round_meta: Vec<_> = active.iter().map(|a| {
        let remaining = a.job.max_tokens.saturating_sub(a.generated)
            .min(a.capacity.saturating_sub(a.placement.len()));
        crate::shared::constraints::RoundMemberMeta::capture(a.constraint.as_ref(), remaining)
    }).collect();
    let mut sequences = proposals;
    let has_policy = shared.is_some();
    let members = active.iter().map(|a| VerifyMember {
        id: a.ticket.id(), anchor: a.next, history: &a.history,
        head: if has_policy { engine.draft_head(&a.draft) } else { None }, greedy: a.job.sampling.is_greedy(),
        constraint: a.constraint.as_ref(), draft_cap: DraftLength::page_clamp(bms, a.placement.len()),
        prefetch: !a.job.events.is_closed(),
    });
    let (shaped_round, spec) = plan_verification(engine, shared.as_mut(), geometry.decode_rows,
        per_sequence, members, &mut sequences)?;
    let neural_lengths = shaped_round.neural;
    let mut poisoned: Vec<Option<String>> = vec![None; sequences.len()];
    let draft_us = console::us(cycle);
    let starts: Vec<usize> = active.iter().map(|a| a.placement.len()).collect();
    let histories: Vec<_> = active.iter().map(|a| engine.history(&a.placement)).collect();
    let tokens: Vec<u32> = sequences.iter().flatten().copied().collect();
    let mut rows: Vec<(&mut B::Placement, &[u32])> = active.iter_mut().zip(&sequences)
        .map(|(a, s)| (&mut a.placement, s.as_slice())).collect();
    let _step_guard = match engine.enter_step_gate() {
        Ok(guard) => guard,
        Err(reason) => {
            tracing::warn!(%reason, "elastic sidecar evicted mid-decode; returning fail-closed 503");
            for request in active.drain(..) {
                cache.note_unmarked_turn(UnmarkedTurn::Evicted, request.generated);
                if let Some(shared) = shared.as_mut() { shared.release(request.ticket.id()); }
                let _ = request.job.events.send(Err(NativeFailure::ElasticUnavailable(reason.clone())));
                engine.abort_admit(request.placement.slot());
                free_slots.push(request.placement.slot());
                cache.pool_mut_release_evicted(&request.placement.units());
            }
            cache.clear_for_evicted_sidecar();
            return Ok(None);
        }
    };
    lane.steps += 1;
    // Pump any `#1518` RDMA pulls that landed during drafting straight into async GPU repack
    // while keeping the active resident-expert map strictly pinned for verify.
    engine.at_expert_boundary(Boundary::Pump)?;
    let timer = Instant::now();
    let want_forced_trace = trace.is_some();
    // Probed and unprobed rows share this one served (graphed) step: a probe
    // only reads its rows' logits back after the step, on the step's stream.
    let step = engine.verify_device_async(&mut rows, spec, cache.pool()).await;
    let step = lanes::check_drain(engine.library(), step)
        .and_then(|logits| engine.guard_step_consumer(|| {
            let logits = logits.context("decode needs every layer")?;
            // Each row draws at the position after it, masked along its sequence's drafts.
            let mut batch = crate::shared::token_io::TracedSelectBatch::new(want_forced_trace);
            for (i, ((a, rows), &start)) in active.iter().zip(&sequences).zip(&starts).enumerate() {
                // A grammar failure fails that sequence alone, after the step.
                poisoned[i] = batch.push_sequence_isolated_with_stop(
                    a.job.sampling, a.constraint.as_ref(), rows, start as u64 + 1,
                    geometry.vocab_size, &a.job.stop_token_ids, a.generated, a.job.stop_policy(),
                );
            }
            let (batch, raw_all_masks_none, raw_forced) = batch.into_parts();
            Ok((selector.select(&logits, &batch)?, logits, raw_all_masks_none, raw_forced))
        }));
    let elapsed = timer.elapsed().as_secs_f64();
    lane.stats.record(tokens.len(), engine.verify_bucket_rows(tokens.len(), spec), spec, 1e3 * elapsed);
    lane.verify_s += elapsed;
    let (selected, logits, raw_all_masks_none, raw_forced) = match lanes::check_drain(engine.library(), step) {
        Ok(step) => step,
        Err(error) if error.is::<lanes::UnprovenDrain>() => return Err(error),
        Err(error) => {
            tracing::warn!("decode step failed: {error:#}");
            let mut cleanup = Ok(());
            for request in active.drain(..) {
                cache.note_unmarked_turn(UnmarkedTurn::DecodeError, request.generated);
                if let Some(shared) = shared.as_mut() { shared.release(request.ticket.id()); }
                let _ = request.job.events.send(Err(NativeFailure::Worker(format!("{error:#}"))));
                accepted_events.retire(&request.job.events);
                if let Err(error) = release_failed(family, cache, free_slots, &request.placement, || engine.cancel(&request.placement)) {
                    tracing::error!(%error, family = geometry.family, slot = request.placement.slot(),
                        "failed step units and state slot quarantined");
                    cleanup = cleanup.and(Err(error.into()));
                }
            }
            if cleanup.is_err() || engine.require_live().is_err() {
                return lanes::after_cleanup(Err(error), cleanup).map(|()| None);
            }
            return Ok(None);
        }
    };
    let caching = cache.enabled();
    let mut offset = 0;
    let mut kept = Vec::with_capacity(active.len());
    let before: Vec<usize> = active.iter().map(|a| a.history.len()).collect();
    let emit_timer = Instant::now();
    let mut outcomes: Vec<_> = active.iter().map(|a| history::outcome(a.ticket.id(), 1, 1, true)).collect();
    let finished: Vec<bool> = active.iter_mut().zip(&sequences).zip(&starts).enumerate()
        .map(|(index, ((request, rows), &start))| {
        if let Some(error) = poisoned[index].take() {
            cache.note_unmarked_turn(UnmarkedTurn::SelectionError, request.generated);
            let _ = request.job.events.send(Err(NativeFailure::Worker(error)));
            accepted_events.retire(&request.job.events);
            outcomes[index] = history::outcome(request.ticket.id(), rows.len(), 1, true);
            kept.push(None);
            offset += rows.len();
            return true;
        }
        let mut finished = false;
        let mut last = None;
        let mut cancelled = false;
        for j in 0..rows.len() {
            // Rows 0..=j are committed; the token row j produces is next.
            request.placement.set_len(start + j + 1);
            probe::decode_row(engine.library(), &request.job.probe, &logits, offset + j, request.generated,
                request.history.len());
            match take(request.constraint.as_mut(), &selected[offset + j]).and_then(|t| {
                request.emit(t).map(|done| (t, done))
            }) {
                Ok((token, done)) => {
                    last = Some((j + 1, token));
                    finished = done;
                    if done {
                        accepted_events.retire(&request.job.events);
                    }
                    if done && caching && !request.looped && !probe::cold(&request.job.probe) {
                        // A normal finish (the client took the last chunk): the row that
                        // produced the last token follows the turn snapshot. A loop abort
                        // must not retain the looping turn.
                        match logits.row_host(engine.library(), offset + j) {
                            Ok(row) => request.turn = Some(row),
                            Err(error) => {
                                cache.note_unmarked_turn(UnmarkedTurn::LogitsError, request.generated);
                                tracing::warn!("turn logits unavailable: {error:#}");
                            }
                        }
                    } else if done && caching {
                        cache.note_unmarked_turn(if request.looped { UnmarkedTurn::LoopAbort } else { UnmarkedTurn::ColdProbe }, request.generated);
                    }
                    if done || rows.get(j + 1) != Some(&token) {
                        break;
                    }
                }
                Err(error) => {
                    let closed = request.job.events.is_closed();
                    let _ = request.job.events.send(Err(NativeFailure::Worker(format!("{error:#}"))));
                    cache.note_unmarked_turn(if closed { UnmarkedTurn::StreamClosed } else { UnmarkedTurn::EmitError }, request.generated);
                    accepted_events.retire(&request.job.events);
                    finished = true;
                    cancelled = true;
                    break;
                }
            }
        }
        offset += rows.len();
        let drafted = rows.len() - 1;
        let accepted = (request.placement.len() - start).saturating_sub(1);
        request.cycles += 1;
        request.proposed += drafted;
        request.accepted += accepted;
        // A stop the next draft agreed with, or a cancellation, is not a miss.
        let censored = cancelled || history::finish_censored(finished, accepted + 1, rows, last.map(|(_, token)| token));
        outcomes[index] = history::outcome(request.ticket.id(), rows.len(), accepted + 1, censored);
        // A turn snapshot captures the state at the kept length: commit it too.
        kept.push(if !finished || request.turn.is_some() { last } else { None });
        finished
    }).collect();
    lane.stats.output_tokens += active.iter().zip(&before)
        .map(|(a, &n)| a.history.len().saturating_sub(n) as u64).sum::<u64>();
    lane.stats.drafted_tokens += outcomes.iter().map(|o| o.proposed as u64).sum::<u64>();
    lane.stats.accepted_drafts += outcomes.iter().map(|o| o.accepted as u64).sum::<u64>();
    // Boundary 3: each surviving request ended emission at its next correction
    // or bonus token. Read the next cohort while committing and drafting.
    prefetch_anchors(&engine, active.iter().zip(&finished)
        .filter(|(a, done)| !**done && !a.job.events.is_closed())
        .map(|(a, _)| (a.history.as_slice(), &a.next)));
    let (emit_us, commit_timer) = (console::us(emit_timer), Instant::now());
    // Commit exact accepted state and update the family draft continuation.
    let mut first_row = 0;
    let mut verified: Vec<Verified<'_, _, _, _>> = Vec::with_capacity(active.len());
    for ((((request, rows), (&start, history)), kept), &finished) in active.iter_mut().zip(&sequences)
        .zip(starts.iter().zip(histories)).zip(&kept).zip(&finished) {
        verified.push(Verified { placement: &mut request.placement, seq: &mut request.draft, start, history,
            rows, first_row, kept: *kept, finished,
            neural: effective_neural(neural, &request.job.probe) });
        first_row += rows.len();
    }
    // Release the round-level map pin right before `accept()` commits verified state and
    // ticks the step-boundary swap coordinator; verify's non-blocking GPU completion fence
    // keeps every evicted slot of the pinned epoch protected until GPU work finishes.
    expert_round.disarm();
    lanes::commit(&mut Accept { engine, verified, spec, page_rows: cache.pool().page_rows() }).await?;
    let commit_us = console::us(commit_timer);
    if let Some(policy) = shared.as_mut() {
        // The same round time the trace's `cycle_ms` records.
        policy.observe_timed(&outcomes, Some(history::RoundTiming { lane: 0,
            round_us: cycle.elapsed().as_micros() as u64, draft_us: draft_us as u64,
            verify_us: (1e6 * elapsed) as u64, context: starts.clone() }));
    }
    for (i, request) in active.iter().enumerate() {
        let emitted = &request.history[before[i]..];
        let verified_len = sequences[i].len() - 1;
        let forced_unaccepted = if want_forced_trace {
            crate::shared::constraints::count_forced_unaccepted_tokens(
                raw_forced.get(i).map_or(&[], Vec::as_slice),
                &shaped_round.pre_truncation[i],
                emitted,
            )
        } else {
            0
        };
        crate::shared::constraints::record_round_stats(
            round_meta[i].grammar_kind != crate::shared::constraints::GrammarKind::None,
            shaped_round.truncations[i].reason,
            raw_all_masks_none[i],
            forced_unaccepted,
        );
        tally.member(&request.ticket, &shaped_round.pre_truncation[i], verified_len, emitted,
            request.constraint.is_some(), finished[i]);
    }
    tally.end(|| {
        let engine_now = *engine.profile().borrow();
        let gpu = |i: usize| engine_before.map_or(f64::NAN, |before| 1e6 * (engine_now[i] - before[i]));
        vec![("draft", draft_us), ("verify", 1e6 * elapsed), ("emit", emit_us), ("commit", commit_us),
            ("gpu", gpu(0)), ("experts", gpu(1))]
    });
    if let Some(trace) = trace.as_mut() {
        let constrained_requests: Vec<_> = active.iter().enumerate().map(|(i, request)| {
            let emitted = &request.history[before[i]..];
            let verified_draft_len = sequences[i].len() - 1;
            let accepted_drafts = emitted.len().saturating_sub(1).min(verified_draft_len);
            let forced_unaccepted_tokens = crate::shared::constraints::count_forced_unaccepted_tokens(
                raw_forced.get(i).map_or(&[], Vec::as_slice),
                &shaped_round.pre_truncation[i],
                emitted,
            );
            crate::shared::constraints::ConstrainedMemberTrace {
                id: request.ticket.id(),
                grammar_kind: round_meta[i].grammar_kind,
                stop_ids: request.job.stop_token_ids.clone(),
                min_tokens: request.job.min_tokens,
                ignore_eos: request.job.ignore_eos,
                remaining_capacity: round_meta[i].remaining_capacity,
                in_reasoning: round_meta[i].in_reasoning,
                phase: round_meta[i].phase,
                raw_draft_len: shaped_round.raw_draft_len[i],
                verified_draft_len,
                accepted_drafts,
                truncation_reason: shaped_round.truncations[i].reason,
                grammar_truncated_at: shaped_round.truncations[i].truncated_at,
                grammar_truncated_source: shaped_round.truncated_sources[i],
                all_masks_none: raw_all_masks_none[i],
                forced_unaccepted_tokens,
            }
        }).collect();
        crate::shared::constraints::emit_round_trace(&trace.0, geometry.family, lease.index(), constrained_requests);
        lane.trace_round += 1;
        let contexts: Vec<Vec<usize>> = starts.iter().zip(&sequences)
            .map(|(&start, rows)| (1..=rows.len()).map(|offset| start + offset).collect()).collect();
        trace.cycle(crate::shared::speculation_trace::record! {
            round: lane.trace_round,
            spec: spec,
            rows: tokens.len(),
            seqs: sequences.len(),
            attention: engine.verify_attention_trace(&contexts,
                engine.verify_bucket_rows(tokens.len(), spec)),
            contexts: contexts,
            ids: active.iter().map(|a| a.id).collect::<Vec<_>>(),
            request_ids: active.iter().map(|a| a.ticket.id()).collect::<Vec<_>>(),
            starts: starts.clone(),
            depths: sequences.iter().map(|s| s.len() - 1).collect::<Vec<_>>(),
            accepted: outcomes.iter().map(|o| o.accepted).collect::<Vec<_>>(),
            kept: kept.iter().map(|k| k.map_or(0, |(n, _)| n)).collect::<Vec<_>>(),
            verify_ms: 1e3 * elapsed,
            draft_steps: lane.timing.steps - steps_before,
            draft_ms: 1e3 * (lane.timing.seconds - draft_s_before),
            cycle_ms: 1e3 * cycle.elapsed().as_secs_f64(),
            neural_tokens: trace_neural,
            copy_windows: trace_copy.as_ref().map(|windows| windows.iter().map(|(start, suffix, tokens)|
                crate::shared::speculation_trace::record! {start: *start, matched_suffix: *suffix, tokens: tokens.clone()}).collect::<Vec<_>>()),
            verify_tokens: sequences.clone(),
            committed_tokens: active.iter().zip(&before).map(|(a, &n)| a.history[n..].to_vec()).collect::<Vec<_>>(),
            finished: finished.clone(),
            neural_lengths: neural_lengths,
            draft_policy: history::trace_snapshot(),
        });
    }
    Ok(Some(finished))
}


fn media_failure(error: cuteafd_engine::media::MediaError) -> cuteafd_api::openai::NativeFailure {
    match error {
        cuteafd_engine::media::MediaError::Encoder(reason) => cuteafd_api::openai::NativeFailure::Unavailable(format!("vision encoder unavailable: {reason}")),
        error @ (cuteafd_engine::media::MediaError::CacheFull { .. } | cuteafd_engine::media::MediaError::QueueFull) =>
            cuteafd_api::openai::NativeFailure::Unavailable(error.to_string()),
        error => cuteafd_api::openai::NativeFailure::BadRequest(error.to_string()),
    }
}


#[cfg(test)]
mod failed_release_tests {
    use super::*;
    use cuteafd_engine::prefix::{After, BoxError, FamilyLayout, MarkSlot, MarkStore,
        PageOwners, PrefixConfig, ReuseRule, TailCopy};
    use cuteafd_hostcache::copy::{DeviceRange, StubCopyEngine};
    use std::cell::Cell;

    #[derive(Clone)]
    struct Placed { pages: Vec<u32>, slot: i32 }
    impl Placement for Placed {
        fn len(&self) -> usize { 64 }
        fn set_len(&mut self, _: usize) {}
        fn units(&self) -> &[u32] { &self.pages }
        fn slot(&self) -> i32 { self.slot }
        fn spans(&self) -> &[cuteafd_core::MediaSpan] { &[] }
    }

    #[derive(Default)]
    struct Queued {
        writes: RefCell<Vec<u32>>,
        landed: RefCell<Vec<u32>>,
        drains: Cell<usize>,
        fail_on: Cell<usize>,
        mark_bytes: Cell<usize>,
        marks: RefCell<std::collections::BTreeMap<MarkSlot, u64>>,
        live: Cell<Option<(i32, u64)>>,
        restores: Cell<usize>,
        restored_context: RefCell<Option<(Vec<u32>, Vec<cuteafd_core::MediaSpan>)>>,
        discarded: Cell<Option<i32>>,
    }
    impl PrefixFamily for Queued {
        type Placement = Placed;
        fn layout(&self) -> FamilyLayout {
            FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages, page_rows: 64, pages: 2, page_bytes: 64, mark_bytes: self.mark_bytes.get(),
                draft_bytes: 0, rule: ReuseRule::EXACT, mark_store: MarkStore::Arena,
                page_owners: PageOwners::Uniform, draft_page_bytes: 0 }
        }
        fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
            cuteafd_engine::prefix::FamilyKvTierSpec::test_only("test_queued", 64, self.mark_bytes.get() > 0, false, false)
        }
        fn pages<'p>(&self, placement: &'p Placed) -> &'p [u32] { &placement.pages }
        fn commit_point(&self, _: &Placed) -> usize { 64 }
        fn capture(&self, mark: MarkSlot, placement: &Placed, _: usize) -> Result<(), BoxError> {
            if self.mark_bytes.get() == 0 { return Ok(()); }
            let (slot, value) = self.live.get().ok_or("missing request state")?;
            assert_eq!(slot, placement.slot);
            self.marks.borrow_mut().insert(mark, value);
            Ok(())
        }
        fn restore_with(&self, mark: Option<&cuteafd_engine::prefix::Mark>, _: Option<&()>,
            placement: &mut Placed, plan: &cuteafd_engine::prefix::RestorePlan,
            context: &cuteafd_engine::prefix::RestoreContext<'_>) -> Result<(), BoxError> {
            self.restored_context.replace(Some((context.native_tokens.to_vec(), context.media.to_vec())));
            let slot = match mark {
                Some(cuteafd_engine::prefix::Mark::Slot(slot)) => Some(*slot),
                Some(_) => return Err("test requires arena marks".into()),
                None => None,
            };
            self.restore(slot, placement, plan.resume())
        }
        fn discard(&self, placement: &mut Placed) -> Result<(), BoxError> {
            self.discarded.set(Some(placement.slot));
            self.live.set(None);
            self.restored_context.take();
            Ok(())
        }
        fn restore(&self, mark: Option<MarkSlot>, placement: &mut Placed, _: usize) -> Result<(), BoxError> {
            if let Some(mark) = mark {
                let value = *self.marks.borrow().get(&mark).ok_or("missing retained mark")?;
                self.live.set(Some((placement.slot, value)));
                self.restores.set(self.restores.get() + 1);
            }
            Ok(())
        }
        fn copy_rows(&self, _: TailCopy) -> Result<(), BoxError> { Ok(()) }
        fn drain(&self) -> Result<(), BoxError> {
            let call = self.drains.get() + 1;
            self.drains.set(call);
            if self.fail_on.get() == call { return Err("injected drain failure".into()); }
            self.landed.borrow_mut().extend(self.writes.borrow_mut().drain(..));
            Ok(())
        }
        fn page_segments(&self, _: u32) -> Vec<DeviceRange> { Vec::new() }
        fn mark_segments(&self, _: MarkSlot) -> Vec<DeviceRange> { Vec::new() }
    }

    fn admit(family: &Queued) -> (PrefixCache<StubCopyEngine>, Placed) {
        let mut cache = PrefixCache::new(family.layout(), PrefixConfig {
            entries: 1, mark_slots: 0, keep_logits: false, min_tokens: 0,
        }, None).unwrap();
        let placement = cache.admit_cold(family, 64, 64, |pages| Placed { pages, slot: 7 })
            .unwrap().placement;
        (cache, placement)
    }

    #[test]
    fn admission_returns_failed_eviction_drain_and_failed_restore_rollback() -> Result<()> {
        use cuteafd_engine::prefix::PrefixError;
        for cold in [false, true] {
            let family = Queued::default();
            family.mark_bytes.set(8);
            let mut cache = PrefixCache::<StubCopyEngine>::new(family.layout(), PrefixConfig {
                entries: 1, mark_slots: 1, keep_logits: false, min_tokens: 0,
            }, None)?;
            let (job, _rx) = testing::native_request("prefix", 1);
            let tokens: Vec<u32> = (0..80).collect();
            let keys = MediaKeys::new(&tokens, 128, &[])?;
            let prompt = Prompt { job, tokens, keys };
            let build = |pages| Placed { pages, slot: 0 };
            let original = prompt.admit_prefix(&mut cache, &family, 64, 64, true, None, build)?.placement;
            family.live.set(Some((0, 42)));
            assert!(cache.capture(&family, SnapshotKind::Prompt, &prompt.tokens[..64], &original, After::default())?);
            if !cold {
                cache.release(&family, &original.pages)?;
                family.marks.borrow_mut().clear(); // Force restore rollback before a cold retry.
            }
            // Cold allocation needs both pages, forcing eviction of a pending capture.
            family.fail_on.set(family.drains.get() + 1);
            let failure = prompt.admit_prefix(&mut cache, &family, 72, 80, cold, None, build)
                .err().expect("unproven restore must not retry");
            assert!(failure.requires_quarantine());
            assert!(matches!((cold, failure),
                (false, PrefixError::Rollback { .. }) | (true, PrefixError::Drain { .. })));
            assert_eq!(family.discarded.get(), None);
            assert_eq!(cache.pool().refs(original.pages[0]), 2);
        }
        Ok(())
    }

    #[test]
    fn deferred_capture_requires_full_media_identity_before_parking() -> Result<()> {
        use cuteafd_core::{ImageKey, MediaSpan};
        let image = MediaSpan { start: 1, len: 2, key: ImageKey([9; 32]).into() };
        let saved = MediaKeys::new(&[1, 2, 3], 128, &[image])?;
        let capture = DeferredKvTierCapture {
            id: 1, kind: SnapshotKind::Prompt, park: false,
            rows: saved.tokens().to_vec(), spans: saved.spans().to_vec(),
            after: After::default(), session: None, placement: (), generated: 0,
        };
        // The second word rotates left by 13 before XOR with the first.
        // These changes cancel in the radix hint for every row.
        let mut other = [9; 32];
        other[1] ^= 0x20;
        other[8] ^= 1;
        let different = MediaSpan { key: ImageKey(other).into(), ..image };
        let unrelated = MediaKeys::new(&[1, 2, 3, 4], 128, &[different])?;
        assert!(unrelated.tokens().starts_with(&capture.rows));
        assert!(!capture.matches_prefix(&unrelated));

        let later = MediaSpan { start: 3, len: 1, ..different };
        let follow_up = MediaKeys::new(&[1, 2, 3, 4], 128, &[image, later])?;
        assert!(capture.matches_prefix(&follow_up));
        Ok(())
    }

    #[test]
    fn admission_looks_up_media_keys_but_restores_native_prefill_ids() -> Result<()> {
        let family = Queued::default();
        family.mark_bytes.set(8);
        let mut cache = PrefixCache::<StubCopyEngine>::new(family.layout(), PrefixConfig {
            entries: 1, mark_slots: 1, keep_logits: false, min_tokens: 0,
        }, None)?;
        let (job, _rx) = testing::native_request("image", 1);
        let tokens: Vec<u32> = (0..80).collect();
        let span = cuteafd_core::MediaSpan { start: 60, len: 3, key: cuteafd_core::ImageKey([9; 32]).into() };
        let keys = MediaKeys::new(&tokens, 128, &[span])?;
        let prompt = Prompt { job, tokens, keys };
        assert_ne!(prompt.keys.tokens()[60], prompt.tokens[60]);
        let build = |pages| Placed { pages, slot: 0 };
        let original = prompt.admit_prefix(&mut cache, &family, 64, 64, true, None, build)?.placement;
        family.live.set(Some((0, 42)));
        assert!(cache.capture_media(&family, SnapshotKind::Prompt, &prompt.keys.tokens()[..64],
            prompt.keys.spans(), &original, After::default())?);
        cache.release(&family, &original.pages)?;
        let compatible = |_: &(), end: usize| end == 64;
        for filter in [None, Some(&compatible as &dyn Fn(&(), usize) -> bool)] {
            let hit = prompt.admit_prefix(&mut cache, &family, 72, 80, false, filter, build)?;
            assert_eq!(hit.resume, 64);
            let (native, spans) = family.restored_context.take().unwrap();
            assert_eq!(native, prompt.tokens[..72]);
            assert_eq!(spans, [span]);
            cache.release(&family, &hit.placement.pages)?;
        }
        for cold in [false, true] {
            for end in [59, 61] {
                assert!(matches!(prompt.admit_prefix(&mut cache, &family, end, 80, cold, None,
                    |_| panic!("invalid scoring frontier reached placement")),
                    Err(cuteafd_engine::prefix::PrefixError::Media(cuteafd_engine::media::MediaError::Spans))));
            }
        }
        // A failed mark restore must discard the partial binding and retry
        // cold on the same slot, preserving the image layout for encoding.
        family.marks.borrow_mut().clear();
        let mut binds = 0;
        let cold = prompt.admit_prefix(&mut cache, &family, 72, 80, false, None, |pages| {
            binds += 1;
            if binds == 2 {
                assert_eq!(family.discarded.get(), Some(0));
                assert!(family.live.get().is_none() && family.restored_context.borrow().is_none());
            }
            build(pages)
        })?;
        assert_eq!((binds, cold.resume, cold.placement.slot), (2, 0, 0));
        assert_eq!(prompt.keys.spans(), [span]);
        cache.release(&family, &cold.placement.pages)?;
        Ok(())
    }

    #[test]
    fn prepared_spans_require_vision_even_after_payload_consumption() -> Result<()> {
        let (job, _rx) = testing::native_request("prepared", 1);
        assert!(job.images.is_empty() && job.media.is_empty());
        let image = cuteafd_core::MediaSpan { start: 1, len: 1, key: cuteafd_core::ImageKey([1; 32]).into() };
        let audio = cuteafd_core::MediaSpan { start: 0, len: 1, key: cuteafd_core::AudioKey([2; 32]).into() };
        let off = crate::shared::qwen::Encoder::Off;
        for (spans, count) in [(vec![audio], 0), (vec![image], 1), (vec![audio, image], 1)] {
            let media = RequestMedia::new(spans, 2, 2)?;
            assert_eq!(image_count(&media), count);
            let available = require_vision(&job, image_count(&media) != 0, &off);
            if count == 0 { available?; }
            else { assert!(matches!(available, Err(NativeFailure::Unavailable(_)))); }
        }
        Ok(())
    }

    #[test]
    fn bind_failure_after_restore_cancels_request_but_preserves_snapshot_and_slot_reuse() {
        let family = Queued::default();
        family.mark_bytes.set(8);
        let mut cache = PrefixCache::<StubCopyEngine>::new(family.layout(), PrefixConfig {
            entries: 1, mark_slots: 1, keep_logits: false, min_tokens: 0,
        }, None).unwrap();
        let mut slots = vec![7];
        let tokens = vec![1; 64];
        let original = cache.admit_cold(&family, 64, 64,
            |pages| Placed { pages, slot: slots.pop().unwrap() }).unwrap().placement;
        family.live.set(Some((7, 0x1234)));
        assert!(cache.capture(&family, SnapshotKind::Prompt, &tokens, &original,
            After { greedy: Some(2), logits: None }).unwrap());
        release(&family, &mut cache, &mut slots, &original, "test", || {
            family.live.set(None);
            Ok(())
        });
        let retained = family.marks.borrow().clone();
        assert_eq!(cache.arena().in_use(), 1);
        let restored = cache.admit(&family, &tokens, 128, false,
            |pages| Placed { pages, slot: slots.pop().unwrap() }).unwrap();
        assert_eq!(restored.resume, 64);
        assert!(restored.source.is_some());
        assert_eq!(family.live.get(), Some((7, 0x1234)));
        let placement = restored.placement;
        let private = placement.pages[1];
        assert_eq!(cache.pool().refs(private), 1);
        let (events, mut client) = mpsc::unbounded_channel();
        let cancelled = Cell::new(false);
        let bound: Result<()> = (|| {
            family.live.set(Some((7, 0xbad)));
            anyhow::bail!("injected bind failure after restore");
        })();
        assert!(!bound_before_ready(bound, || {
            release(&family, &mut cache, &mut slots, &placement, "test", || {
                assert_eq!(family.live.take(), Some((7, 0xbad)));
                cancelled.set(true);
                Ok(())
            });
        }, &events));
        assert!(cancelled.get());
        assert_eq!(family.live.get(), None);
        assert_eq!(slots, [7]);
        assert_eq!(cache.pool().refs(private), 0);
        assert_eq!(cache.pool().refs(original.pages[0]), 1);
        assert_eq!(cache.arena().in_use(), 1, "retained mark is not request-owned");
        assert_eq!(*family.marks.borrow(), retained);
        assert!(matches!(client.try_recv().unwrap(), Err(NativeFailure::Worker(message))
            if message.contains("injected bind failure")));
        assert!(client.try_recv().is_err(), "failed binding must not publish Ready");
        let next = cache.admit(&family, &tokens, 128, false,
            |pages| Placed { pages, slot: slots.pop().unwrap() }).unwrap();
        assert_eq!(next.resume, 64);
        assert_eq!(next.placement.slot, 7);
        assert_eq!(family.restores.get(), 2);
        assert_eq!(family.live.get(), Some((7, 0x1234)));
        assert!(bound_before_ready(Ok(()), || panic!("successful bind released"), &events));
        assert!(client.try_recv().is_err());
        release(&family, &mut cache, &mut slots, &next.placement, "test", || {
            family.live.set(None);
            Ok(())
        });
        cache.clear(&family).unwrap();
        assert_eq!(cache.arena().in_use(), 0);
        assert_eq!(cache.pool().free(), 2);
    }

    #[test]
    fn failed_step_drains_backend_writes_with_a_clean_prefix_cache_before_reuse() {
        let family = Queued::default();
        let (mut cache, placement) = admit(&family);
        let mut slots = Vec::new();
        family.writes.borrow_mut().extend(&placement.pages);
        assert_eq!(family.drains.get(), 0);
        assert_eq!(cache.pool().refs(placement.pages[0]), 1);
        release_failed(&family, &mut cache, &mut slots, &placement, || Ok(())).unwrap();
        assert_eq!(family.drains.get(), 1);
        assert!(family.writes.borrow().is_empty());
        assert_eq!(*family.landed.borrow(), placement.pages);
        assert_eq!(slots, [7]);
        assert_eq!(cache.pool().free(), 2);
        let next = cache.admit_cold(&family, 64, 64, |pages| Placed { pages, slot: slots.pop().unwrap() })
            .unwrap().placement;
        assert_eq!(next.pages, placement.pages);
        assert_eq!(next.slot, 7);
    }

    #[test]
    fn verify_then_selection_failure_cancels_replay_before_release_and_slot_reuse() {
        let family = Queued::default();
        let (mut cache, placement) = admit(&family);
        let mut slots = Vec::new();
        let pending = Cell::new(false);
        let selected: Result<()> = (|| {
            assert!(!pending.replace(true));
            family.writes.borrow_mut().extend(&placement.pages);
            anyhow::bail!("injected token selection failure");
        })();
        assert!(selected.is_err());
        let cache_refs_before_release = cache.pool().refs(placement.pages[0]);
        release_failed(&family, &mut cache, &mut slots, &placement, || {
            assert!(pending.replace(false));
            assert_eq!(family.drains.get(), 0);
            assert_eq!(cache_refs_before_release, 1);
            Ok(())
        }).unwrap();
        assert!(!pending.get());
        assert_eq!(family.drains.get(), 1);
        let next = cache.admit_cold(&family, 64, 64, |pages| Placed { pages, slot: slots.pop().unwrap() })
            .unwrap().placement;
        assert_eq!(next.pages, placement.pages);
        assert_eq!(next.slot, placement.slot);
        assert!(!pending.replace(true), "next verify must not inherit failed replay");
    }

    #[test]
    fn cancellation_failure_quarantines_without_releasing_or_draining() {
        let family = Queued::default();
        let (mut cache, placement) = admit(&family);
        let mut slots = vec![9];
        assert!(release_failed(&family, &mut cache, &mut slots, &placement,
            || anyhow::bail!("injected replay identity failure")).is_err());
        assert_eq!(family.drains.get(), 0);
        assert_eq!(slots, [9]);
        assert_eq!(cache.pool().refs(placement.pages[0]), 1);
    }

    #[test]
    fn failed_step_quarantines_pages_and_slot_when_unconditional_drain_fails() {
        let family = Queued::default();
        let (mut cache, placement) = admit(&family);
        let mut slots = vec![9];
        family.writes.borrow_mut().extend(&placement.pages);
        family.fail_on.set(1);
        assert!(release_failed(&family, &mut cache, &mut slots, &placement, || Ok(())).is_err());
        assert_eq!(family.drains.get(), 1);
        assert_eq!(*family.writes.borrow(), placement.pages);
        assert!(family.landed.borrow().is_empty());
        assert_eq!(slots, [9]);
        assert_eq!(cache.pool().refs(placement.pages[0]), 1);
        assert_eq!(cache.pool().free(), 1);
        let next = cache.admit_cold(&family, 64, 64, |pages| Placed { pages, slot: 9 })
            .unwrap().placement;
        assert_ne!(next.pages, placement.pages);
    }

    #[test]
    fn failed_step_keeps_slot_and_page_references_when_cache_release_fails() {
        let family = Queued::default();
        let (mut cache, placement) = admit(&family);
        // Capture makes the cache dirty; its release performs a second drain.
        cache.capture(&family, SnapshotKind::Prompt, &[1; 64], &placement, After::default()).unwrap();
        assert_eq!(family.drains.get(), 0);
        assert_eq!(cache.pool().refs(placement.pages[0]), 2);
        family.fail_on.set(2);
        let mut slots = vec![9];
        assert!(release_failed(&family, &mut cache, &mut slots, &placement, || Ok(())).is_err());
        assert_eq!(family.drains.get(), 2);
        assert_eq!(slots, [9]);
        assert_eq!(cache.pool().refs(placement.pages[0]), 2);
        assert_eq!(cache.pool().free(), 1);
    }
}

#[cfg(test)]
mod media_failure_tests {
    #[test]
    fn permanent_image_admission_and_transient_pressure_have_distinct_errors() {
        use cuteafd_engine::media::MediaError;
        assert!(matches!(super::media_failure(MediaError::Features),
            cuteafd_api::openai::NativeFailure::BadRequest(message)
                if message == "media feature geometry or byte length is invalid"));
        let error = MediaError::ImageTooLarge { needed: 5242880, capacity: 2621440 };
        assert!(matches!(super::media_failure(error), cuteafd_api::openai::NativeFailure::BadRequest(message)
            if message == "image needs 5242880 bytes > media cache capacity 2621440"));
        let error = MediaError::CacheFull { needed: 2621440, free: 0, capacity: 5242880 };
        assert!(matches!(super::media_failure(error), cuteafd_api::openai::NativeFailure::Unavailable(message)
            if message.contains("2621440") && message.contains("5242880")));
        assert!(matches!(super::media_failure(MediaError::QueueFull), cuteafd_api::openai::NativeFailure::Unavailable(_)));
    }
    #[test]
    fn encoder_failure_retains_the_precise_reason() {
        assert!(matches!(super::media_failure(cuteafd_engine::media::MediaError::Encoder("socket died".into())),
            cuteafd_api::openai::NativeFailure::Unavailable(message) if message == "vision encoder unavailable: socket died"));
    }
}

#[cfg(test)]
mod media_bypass_tests {
    use super::*;
    use crate::shared::memory::device::{Allocation, Device, Stream};
    use cuteafd_core::memory_layout::Tag;
    use cuteafd_engine::media::{EncodeOutput, EncoderTicket, MediaError, MediaSpan};
    use cuteafd_engine::prefix::{
        BoxError, FamilyLayout, MarkSlot, MarkStore, PageOwners, PrefixConfig, ReuseRule, TailCopy,
    };
    use cuteafd_ffi::{native_library_lifetime_fixture::Fixture, CuteafdDeviceBuffer};
    use cuteafd_hostcache::copy::DeviceRange;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Arc;

    const VOCAB: usize = 257;
    const HIDDEN: usize = 2;

    #[derive(Clone, Default)]
    struct Placed {
        len: usize,
        slot: i32,
        pages: Vec<u32>,
        spans: Vec<MediaSpan>,
    }
    impl Placement for Placed {
        fn len(&self) -> usize { self.len }
        fn set_len(&mut self, len: usize) { self.len = len; }
        fn units(&self) -> &[u32] { &self.pages }
        fn slot(&self) -> i32 { self.slot }
        fn spans(&self) -> &[MediaSpan] { &self.spans }
    }

    #[derive(Default)]
    struct Draft;
    impl DraftState for Draft {
        fn pending_rows(&self) -> usize { 0 }
        fn close(&mut self, _: u32) {}
    }

    #[derive(Default)]
    struct Family;
    impl PrefixFamily for Family {
        type Placement = Placed;
        fn layout(&self) -> FamilyLayout {
            FamilyLayout {
                open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages,
                page_rows: 64,
                pages: 64,
                page_bytes: 64,
                mark_bytes: 0,
                draft_bytes: 0,
                rule: ReuseRule::EXACT,
                mark_store: MarkStore::Arena,
                page_owners: PageOwners::Uniform,
                draft_page_bytes: 0,
            }
        }
        fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
            cuteafd_engine::prefix::FamilyKvTierSpec::test_only("test_media_bypass", 64, false, false, false)
        }
        fn pages<'p>(&self, p: &'p Placed) -> &'p [u32] { &p.pages }
        fn commit_point(&self, placement: &Placed) -> usize { placement.len }
        fn capture(&self, _: MarkSlot, _: &Placed, _: usize) -> Result<(), BoxError> { Ok(()) }
        fn restore(&self, _: Option<MarkSlot>, _: &mut Placed, _: usize) -> Result<(), BoxError> { Ok(()) }
        fn copy_rows(&self, _: TailCopy) -> Result<(), BoxError> { Ok(()) }
        fn drain(&self) -> Result<(), BoxError> { Ok(()) }
        fn page_segments(&self, _: u32) -> Vec<DeviceRange> { Vec::new() }
        fn mark_segments(&self, _: MarkSlot) -> Vec<DeviceRange> { Vec::new() }
    }

    /// Deterministic pure-CPU encoder that holds submitted jobs pending until `release` flips true.
    struct GatedEncoder {
        next: u64,
        inflight: HashMap<u64, EncodeJob>,
        submitted: Arc<AtomicUsize>,
        cancelled: Arc<AtomicUsize>,
        release: Arc<AtomicBool>,
    }

    impl GatedEncoder {
        fn new(submitted: Arc<AtomicUsize>, cancelled: Arc<AtomicUsize>, release: Arc<AtomicBool>) -> Self {
            Self {
                next: 1,
                inflight: HashMap::new(),
                submitted,
                cancelled,
                release,
            }
        }
    }

    impl EncoderClient for GatedEncoder {
        fn submit(&mut self, job: EncodeJob) -> std::result::Result<EncoderTicket, MediaError> {
            let id = self.next;
            self.next += 1;
            self.inflight.insert(id, job);
            self.submitted.fetch_add(1, Ordering::SeqCst);
            Ok(EncoderTicket(id))
        }

        fn poll(&mut self, ticket: EncoderTicket) -> Option<std::result::Result<EncodeOutput, MediaError>> {
            if !self.release.load(Ordering::Acquire) {
                return None;
            }
            let job = self.inflight.remove(&ticket.0)?;
            let bytes = job.feature_bytes().expect("valid test job");
            Some(Ok(EncodeOutput {
                key: job.key,
                features: vec![0u8; bytes].into(),
                elapsed_ms: 1.0,
            }))
        }

        fn cancel(&mut self, ticket: EncoderTicket) {
            if self.inflight.remove(&ticket.0).is_some() {
                self.cancelled.fetch_add(1, Ordering::SeqCst);
            }
        }
    }

    impl super::Encoder for GatedEncoder {
        fn available(&self) -> bool { true }
        fn gpu_turn(&self) -> Option<Arc<crate::shared::gpu_turn::GpuTurn>> { None }
    }

    struct MediaBypassBackend<'a> {
        library: &'a NativeLibrary,
        head: CuteafdDeviceBuffer,
        stream: *mut std::ffi::c_void,
        profile: RefCell<[f64; 2]>,
        slots: usize,
        cache_entries: usize,
        user_header: Option<(&'static str, &'static str)>,
        on_prefill: Box<dyn Fn(&[u32], bool) -> Result<()>>,
        on_decode: Box<dyn Fn() -> Result<()>>,
        on_require_live: Box<dyn Fn() -> Result<()>>,
    }

    impl<'a> MediaBypassBackend<'a> {
        fn write_logits(&self, count: usize) -> Result<DeviceLogits> {
            let bytes: Vec<u8> = (0..count)
                .flat_map(|i| {
                    let top = (65 + i) % VOCAB;
                    (0..VOCAB).map(move |v| if v == top { 10.0f32 } else { 0.0f32 })
                })
                .flat_map(f32::to_le_bytes)
                .collect();
            self.library.copy_h2d(self.head, &bytes)?;
            Ok(DeviceLogits {
                ptr: self.head.ptr,
                rows: count,
                vocab: VOCAB,
                stride: VOCAB,
                stream: self.stream,
                greedy: None,
            })
        }
    }

    impl<'a> Backend<'a> for MediaBypassBackend<'a> {
        type Placement = Placed;
        type Draft = Draft;
        type History = ();
        type Coordinates = ();
        type Encoder = GatedEncoder;
        type Meta = ();
        type Prefix = Family;

        fn geometry(&self) -> Geometry {
            Geometry {
                family: "qwen4",
                vocab_size: VOCAB,
                max_context: 2048,
                slots: self.slots,
                prefill_rows: 512,
                decode_rows: self.slots,
            }
        }
        fn user_header(&self) -> Option<(&str, &str)> { self.user_header }
        fn library(&self) -> &'a NativeLibrary { self.library }
        fn profile(&self) -> &RefCell<[f64; 2]> { &self.profile }
        fn prefix_cache(&self, _: &PrefixArgs, _: usize)
            -> Result<(Family, PrefixCache<HostCopyEngine<'a>, ()>)> {
            let family = Family;
            let cache = PrefixCache::<HostCopyEngine<'a>>::new(
                family.layout(),
                PrefixConfig {
                    entries: self.cache_entries,
                    mark_slots: 0,
                    keep_logits: false,
                    min_tokens: 64,
                },
                None,
            )?;
            Ok((family, cache))
        }
        fn prepare(&self, job: NativeRequest, tokens: Vec<u32>) -> Result<(Prompt, RequestMedia, Vec<EncodeJob>)> {
            if let Some(image) = job.media.first() {
                let mut expanded = vec![10u32; image.tokens];
                expanded.extend_from_slice(&tokens);
                let span = MediaSpan { start: 0, len: image.tokens, key: image.key.into() };
                let keys = MediaKeys::new(&expanded, VOCAB as u32, &[span])?;
                let media = RequestMedia::new(vec![span], HIDDEN, expanded.len())?;
                let encode = EncodeJob::image(
                    image.key,
                    [image.grid.t, image.grid.h, image.grid.w],
                    image.rgb8.clone(),
                    image.tokens,
                    HIDDEN,
                );
                Ok((Prompt { job, tokens: expanded, keys }, media, vec![encode]))
            } else {
                let keys = MediaKeys::new(&tokens, VOCAB as u32, &[])?;
                let media = RequestMedia::new(Vec::new(), HIDDEN, tokens.len())?;
                Ok((Prompt { job, tokens, keys }, media, Vec::new()))
            }
        }
        fn probe_features(&self, _: &Prompt, _: &mut RequestMedia, _: &mut cuteafd_engine::media::EmbeddingCache, _: &Path) -> Result<()> { Ok(()) }
        fn coordinates(&self, _: &[u32], _: &NativeRequest, _: &RequestMedia) -> Result<()> { Ok(()) }
        fn placement(&self, pages: Vec<u32>, slot: i32) -> Placed {
            Placed { len: 0, slot, pages, spans: Vec::new() }
        }
        fn bind_request(&self, placement: &mut Placed, _: (), media: RequestMedia, _: &[u32], _: usize) -> Result<()> {
            placement.spans = media.spans().to_vec();
            Ok(())
        }
        fn history(&self, _: &Placed) {}
        fn require_live(&self) -> Result<()> { (self.on_require_live)() }
        fn log_table_stats(&self, _: &str) {}
        fn prefill_device(&self, p: &mut Placed, tokens: &[u32], _: usize, _: &cuteafd_engine::prefix::RefPagePool) -> Result<Option<DeviceLogits>> {
            (self.on_prefill)(tokens, !p.spans.is_empty())?;
            p.len += tokens.len();
            Ok(Some(self.write_logits(1)?))
        }
        fn verify_device(&self, sequences: &mut [(&mut Placed, &[u32])], _: bool, _: &cuteafd_engine::prefix::RefPagePool) -> Result<Option<DeviceLogits>> {
            (self.on_decode)()?;
            let count = sequences.len();
            for (p, tokens) in sequences.iter_mut() {
                p.len += tokens.len();
            }
            Ok(Some(self.write_logits(count)?))
        }
        fn score_device(&self, sequences: &mut [(&mut Placed, &[u32])], pool: &cuteafd_engine::prefix::RefPagePool) -> Result<Option<DeviceLogits>> {
            self.verify_device(sequences, false, pool)
        }
        fn prefill_draft(&self, _: &Placed, _: usize, _: &[u32], _: Option<u32>, _: &mut Draft) -> Result<()> { Ok(()) }
        fn verify_bucket_rows(&self, rows: usize, _: bool) -> usize { rows }
        fn verify_attention_trace(&self, _: &[Vec<usize>], _: usize) -> crate::shared::speculation_trace::Deferred {
            crate::shared::speculation_trace::Deferred::new(|| serde_json::Value::Null)
        }
        fn draft(&self, _: &mut [DraftSeq<'_, Placed, Draft>], _: &mut DraftTiming, _: &mut TokenSelector<'_>) -> Result<Vec<Vec<u32>>> {
            unreachable!()
        }
        fn accept(&self, _: &mut [Verified<'_, Placed, Draft, ()>], _: bool) -> Result<()> { Ok(()) }
    }

    fn make_media_request(prompt: &str, key_byte: u8, max_tokens: usize)
        -> (NativeRequest, mpsc::UnboundedReceiver<std::result::Result<InferenceChunk, NativeFailure>>) {
        let (mut req, ev) = super::testing::native_request(prompt, max_tokens);
        req.media.push(Arc::new(cuteafd_loader_io::media::PreparedImage {
            key: cuteafd_core::media::ImageKey([key_byte; 32]),
            encoder: cuteafd_loader_io::media::EncoderId([1; 32]),
            processor: cuteafd_loader_io::media::PreprocessId([2; 32]),
            grid: cuteafd_loader_io::media::ImageGrid { t: 1, h: 2, w: 2 },
            rgb8: Arc::from([key_byte; 12]),
            pixels: cuteafd_core::media::ImagePixels {
                source: [28, 28],
                content: [0, 0, 28, 28],
                canvas: [28, 28],
            },
            tokens: 2,
        }));
        (req, ev)
    }

    const TEST_EVENT_TIMEOUT: Duration = Duration::from_secs(5);

    fn recv_event_before(
        ev: &mut mpsc::UnboundedReceiver<std::result::Result<InferenceChunk, NativeFailure>>,
        deadline: Instant,
        label: &str,
    ) -> Option<std::result::Result<InferenceChunk, NativeFailure>> {
        loop {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for event ({label})"
            );
            match ev.try_recv() {
                Ok(item) => return Some(item),
                Err(mpsc::error::TryRecvError::Disconnected) => return None,
                Err(mpsc::error::TryRecvError::Empty) => {
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
        }
    }

    fn drain_success(
        ev: &mut mpsc::UnboundedReceiver<std::result::Result<InferenceChunk, NativeFailure>>,
        label: &str,
    ) -> (bool, usize, bool) {
        let deadline = Instant::now() + TEST_EVENT_TIMEOUT;
        let (mut saw_ready, mut emitted, mut saw_finish) = (false, 0usize, false);
        while let Some(item) = recv_event_before(ev, deadline, label) {
            match item.expect("expected request success, got failure") {
                InferenceChunk::Ready { .. } => saw_ready = true,
                InferenceChunk::Token { .. } => emitted += 1,
                InferenceChunk::Text { content_tokens, .. } => emitted += content_tokens,
                InferenceChunk::Finish { .. } => {
                    saw_finish = true;
                    break;
                }
            }
        }
        (saw_ready, emitted, saw_finish)
    }

    /// #1604: When 16 media requests fill the media encode queue to capacity:
    /// 1. A 17th media request still fails closed with 503 QueueFull (`Unavailable`).
    /// 2. Plain-text requests (zero encode jobs) bypass `media.enqueue` and are admitted
    ///    and served cleanly while all 16 media requests remain pending in `media`.
    /// 3. Once the encoder finishes, all 16 queued media requests complete cleanly.
    #[test]
    fn plain_text_bypasses_full_media_queue_while_media_17_gets_queue_full() -> Result<()> {
        // `schedule` without a turn of its own takes the process-wide one, which other tests install.
        let _turns = crate::shared::gpu_turn::test_process_gpu_turn_lock();
        const MEDIA_QUEUE_CAP: usize = 16;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        let head = Allocation::new(device, 4 * VOCAB * 4, Tag::workspace("test/media-bypass-head"))?;
        let dir = super::testing::byte_tokenizer();

        let submitted = Arc::new(AtomicUsize::new(0));
        let cancelled = Arc::new(AtomicUsize::new(0));
        let release = Arc::new(AtomicBool::new(false));
        let mut media = MediaAdmission::new(
            cuteafd_engine::media::EmbeddingCache::new(64 * 1024),
            GatedEncoder::new(Arc::clone(&submitted), Arc::clone(&cancelled), Arc::clone(&release)),
            MEDIA_QUEUE_CAP,
        );
        let backend = MediaBypassBackend {
            library: &library,
            head: head.buffer,
            stream: stream.raw,
            profile: RefCell::new([0.0; 2]),
            slots: 4,
            cache_entries: 0,
            user_header: None,
            on_prefill: Box::new(|_, _| Ok(())),
            on_decode: Box::new(|| Ok(())),
            on_require_live: Box::new(|| Ok(())),
        };
        let stats = Mutex::new(serde_json::Value::Null);
        let (tx, mut rx) = mpsc::channel(64);
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<()>(1);

        std::thread::scope(|scope| -> Result<()> {
            let submitted_d = Arc::clone(&submitted);
            let release_d = Arc::clone(&release);
            let stats_ref = &stats;
            let driver = scope.spawn(move || -> Result<()> {
                ready_rx
                    .recv_timeout(Duration::from_secs(5))
                    .expect("scheduler did not signal ready");

                // 1. Fill the 16-deep media queue with 16 distinct pending vision jobs.
                let mut media_evs = Vec::with_capacity(MEDIA_QUEUE_CAP);
                for i in 1..=MEDIA_QUEUE_CAP {
                    let (req, ev) = make_media_request("m", i as u8, 1);
                    tx.blocking_send(req)?;
                    media_evs.push(ev);
                }
                let deadline = Instant::now() + Duration::from_secs(5);
                while submitted_d.load(Ordering::SeqCst) < MEDIA_QUEUE_CAP {
                    assert!(Instant::now() < deadline, "timed out waiting for 16 media jobs to enqueue");
                    std::thread::yield_now();
                }

                // 2. A 17th media request MUST still fail closed with 503 QueueFull.
                let (req17, mut ev17) = make_media_request("m", 99, 1);
                tx.blocking_send(req17)?;
                match recv_event_before(&mut ev17, Instant::now() + TEST_EVENT_TIMEOUT, "media 17 QueueFull") {
                    Some(Err(NativeFailure::Unavailable(msg))) => {
                        assert!(
                            msg.contains("media pending queue is full"),
                            "expected QueueFull message, got: {msg}"
                        );
                    }
                    other => panic!("17th media request must receive 503 QueueFull, got: {other:?}"),
                }

                // 3. While all 16 media jobs STILL occupy `media`, plain-text requests must
                //    bypass `media.enqueue` and complete cleanly without 503 QueueFull.
                for ev in &mut media_evs {
                    assert!(
                        matches!(ev.try_recv(), Err(mpsc::error::TryRecvError::Empty)),
                        "media requests must still be queued waiting for encoder"
                    );
                }
                for idx in 0..4 {
                    let (req, mut ev) = super::testing::native_request("hello", 2);
                    tx.blocking_send(req)?;
                    let (saw_ready, emitted, saw_finish) =
                        drain_success(&mut ev, &format!("plain-text #{idx} while media queue full"));
                    assert!(saw_ready && saw_finish, "plain-text request must finish cleanly");
                    assert_eq!(emitted, 2, "plain-text request must emit requested tokens");
                }
                assert_eq!(submitted_d.load(Ordering::SeqCst), MEDIA_QUEUE_CAP);
                let deadline = Instant::now() + Duration::from_secs(5);
                loop {
                    let snap = stats_ref.lock().unwrap();
                    if snap["requests"].as_u64().unwrap_or(0) >= 4 {
                        assert_eq!(snap["media"]["pending"], serde_json::json!(MEDIA_QUEUE_CAP));
                        break;
                    }
                    drop(snap);
                    assert!(Instant::now() < deadline, "timed out waiting for stats publish after plain-text requests");
                    std::thread::yield_now();
                }

                // 4. Release the encoder: all 16 queued media requests now drain and finish cleanly.
                release_d.store(true, Ordering::Release);
                for (idx, mut ev) in media_evs.into_iter().enumerate() {
                    let (saw_ready, emitted, saw_finish) =
                        drain_success(&mut ev, &format!("queued media #{idx}"));
                    assert!(saw_ready && saw_finish && emitted == 1);
                }
                drop(tx);
                Ok(())
            });

            let res = schedule(
                &backend,
                dir.path(),
                &mut rx,
                &stats,
                4,
                Drafts::None,
                DraftLength::default(),
                vec![],
                DecodeShareArgs { decode_share: 0.2 },
                &PrefixArgs::sidecar_device_only(4),
                LoopAbortConfig::default(),
                SelectPlacement::Host,
                &mut media,
                None,
                None,
                || {
                    let _ = ready_tx.send(());
                    Ok(())
                },
            );
            driver.join().unwrap()?;
            res
        })?;

        assert!(media.is_empty(), "media queue must be empty after clean drain");
        assert_eq!(cancelled.load(Ordering::SeqCst), 0);
        Ok(())
    }

    /// #1604: Pre-admission plain-text cancellation, mid-decode cancellation, clean shutdown
    /// with cancelled media waiters, and terminal fault shutdown with full media queue + live/buffered
    /// plain-text requests all clean up with zero leaks and zero bare EOFs.
    #[test]
    fn plain_text_bypass_cancellation_drop_and_shutdown_cleanup() -> Result<()> {
        // `schedule` without a turn of its own takes the process-wide one, which other tests install.
        let _turns = crate::shared::gpu_turn::test_process_gpu_turn_lock();
        const MEDIA_QUEUE_CAP: usize = 16;
        let dir = super::testing::byte_tokenizer();

        // Part A: Pre-admission drop + mid-decode cancellation + clean shutdown with 16 media waiters.
        {
            let fixture = Fixture::build_for_tests()?;
            let library = fixture.load()?;
            fixture.configure_memory(&library, 0, 1 << 30)?;
            fixture.immediate_copies(&library)?;
            let device = Device { library: &library, id: 0 };
            let stream = Stream::new(device)?;
            let head = Allocation::new(device, 4 * VOCAB * 4, Tag::workspace("test/cancel-clean-head"))?;

            let submitted = Arc::new(AtomicUsize::new(0));
            let cancelled = Arc::new(AtomicUsize::new(0));
            let release = Arc::new(AtomicBool::new(false));
            let mut media = MediaAdmission::new(
                cuteafd_engine::media::EmbeddingCache::new(64 * 1024),
                GatedEncoder::new(Arc::clone(&submitted), Arc::clone(&cancelled), Arc::clone(&release)),
                MEDIA_QUEUE_CAP,
            );
            let prefilled_first_tokens = Arc::new(Mutex::new(Vec::<u32>::new()));
            let prefilled_hook = Arc::clone(&prefilled_first_tokens);
            let backend = MediaBypassBackend {
                library: &library,
                head: head.buffer,
                stream: stream.raw,
                profile: RefCell::new([0.0; 2]),
                slots: 2,
                cache_entries: 0,
                user_header: None,
                on_prefill: Box::new(move |tokens, _| {
                    prefilled_hook.lock().unwrap().push(tokens[0]);
                    Ok(())
                }),
                on_decode: Box::new(|| Ok(())),
                on_require_live: Box::new(|| Ok(())),
            };
            let stats = Mutex::new(serde_json::Value::Null);
            let (tx, mut rx) = mpsc::channel(64);
            let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<()>(1);

            std::thread::scope(|scope| -> Result<()> {
                let submitted_d = Arc::clone(&submitted);
                let driver = scope.spawn(move || -> Result<()> {
                    ready_rx.recv_timeout(Duration::from_secs(5)).expect("scheduler ready");
                    let mut media_evs = Vec::with_capacity(MEDIA_QUEUE_CAP);
                    for i in 1..=MEDIA_QUEUE_CAP {
                        let (req, ev) = make_media_request("m", i as u8, 1);
                        tx.blocking_send(req)?;
                        media_evs.push(ev);
                    }
                    let deadline = Instant::now() + Duration::from_secs(5);
                    while submitted_d.load(Ordering::SeqCst) < MEDIA_QUEUE_CAP {
                        assert!(Instant::now() < deadline);
                        std::thread::yield_now();
                    }

                    // 1. Pre-cancelled plain-text request: receiver dropped BEFORE send.
                    let (req_precancel, ev_precancel) = super::testing::native_request("X", 4);
                    drop(ev_precancel);
                    tx.blocking_send(req_precancel)?;

                    // 2. Mid-decode cancelled plain-text request: drop receiver after Ready.
                    let (req_midcancel, mut ev_midcancel) = super::testing::native_request("Y", 32);
                    tx.blocking_send(req_midcancel)?;
                    assert!(matches!(
                        recv_event_before(
                            &mut ev_midcancel,
                            Instant::now() + TEST_EVENT_TIMEOUT,
                            "mid-decode cancel Ready",
                        ),
                        Some(Ok(InferenceChunk::Ready { .. }))
                    ));
                    drop(ev_midcancel);

                    // 3. Subsequent plain-text requests still get slots cleanly (zero leaked slots!).
                    for prompt in ["A", "B", "C"] {
                        let (req, mut ev) = super::testing::native_request(prompt, 2);
                        tx.blocking_send(req)?;
                        let (saw_ready, emitted, saw_finish) =
                            drain_success(&mut ev, &format!("post-cancel plain-text {prompt}"));
                        assert!(saw_ready && saw_finish && emitted == 2);
                    }

                    // 4. Cancel all 16 pending media clients and close sender: clean shutdown!
                    drop(media_evs);
                    drop(tx);
                    Ok(())
                });

                let res = schedule(
                    &backend,
                    dir.path(),
                    &mut rx,
                    &stats,
                    2,
                    Drafts::None,
                    DraftLength::default(),
                    vec![],
                    DecodeShareArgs { decode_share: 0.2 },
                    &PrefixArgs::sidecar_device_only(2),
                    LoopAbortConfig::default(),
                    SelectPlacement::Host,
                    &mut media,
                    None,
                    None,
                    || {
                        let _ = ready_tx.send(());
                        Ok(())
                    },
                );
                driver.join().unwrap()?;
                res
            })?;

            let prefilled = prefilled_first_tokens.lock().unwrap();
            assert!(
                !prefilled.contains(&u32::from(b'X')),
                "pre-cancelled bypassed plain-text request must never reach prefill: {prefilled:?}"
            );
            assert!(media.is_empty(), "all cancelled media waiters must drain on shutdown");
            assert_eq!(cancelled.load(Ordering::SeqCst), MEDIA_QUEUE_CAP);
        }

        // Part B: Terminal scheduler failure while 16 media waiters occupy `media`, 1 bypassed
        // plain-text request is active, and 1 plain-text request is buffered in `receive`.
        {
            let fixture = Fixture::build_for_tests()?;
            let library = fixture.load()?;
            fixture.configure_memory(&library, 0, 1 << 30)?;
            fixture.immediate_copies(&library)?;
            let device = Device { library: &library, id: 0 };
            let stream = Stream::new(device)?;
            let head = Allocation::new(device, 4 * VOCAB * 4, Tag::workspace("test/cancel-fault-head"))?;

            let submitted = Arc::new(AtomicUsize::new(0));
            let cancelled = Arc::new(AtomicUsize::new(0));
            let release = Arc::new(AtomicBool::new(false));
            let mut media = MediaAdmission::new(
                cuteafd_engine::media::EmbeddingCache::new(64 * 1024),
                GatedEncoder::new(Arc::clone(&submitted), Arc::clone(&cancelled), Arc::clone(&release)),
                MEDIA_QUEUE_CAP,
            );
            let fail_live = Arc::new(AtomicBool::new(false));
            let fail_prefill = Arc::clone(&fail_live);
            let fail_check = Arc::clone(&fail_live);
            let (tx, mut rx) = mpsc::channel(64);
            let (req_buffered, mut ev_buffered) = super::testing::native_request("B", 4);
            let buffered_slot = Mutex::new(Some(req_buffered));
            let tx_hook = tx.clone();
            let backend = MediaBypassBackend {
                library: &library,
                head: head.buffer,
                stream: stream.raw,
                profile: RefCell::new([0.0; 2]),
                slots: 1,
                cache_entries: 0,
                user_header: None,
                on_prefill: Box::new(move |_, _| {
                    if let Some(buffered) = buffered_slot.lock().unwrap().take() {
                        tx_hook.try_send(buffered).unwrap();
                    }
                    fail_prefill.store(true, Ordering::Release);
                    Ok(())
                }),
                on_decode: Box::new(|| Ok(())),
                on_require_live: Box::new(move || {
                    if fail_check.load(Ordering::Acquire) {
                        anyhow::bail!("injected terminal fault");
                    }
                    Ok(())
                }),
            };
            let stats = Mutex::new(serde_json::Value::Null);
            let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<()>(1);
            let mut media_evs = Vec::with_capacity(MEDIA_QUEUE_CAP);
            let (req_active, mut ev_active) = super::testing::native_request("A", 4);

            let res = std::thread::scope(|scope| -> Result<()> {
                let submitted_d = Arc::clone(&submitted);
                let mut media_reqs = Vec::with_capacity(MEDIA_QUEUE_CAP);
                for i in 1..=MEDIA_QUEUE_CAP {
                    let (req, ev) = make_media_request("m", i as u8, 1);
                    media_reqs.push(req);
                    media_evs.push(ev);
                }
                let driver = scope.spawn(move || -> Result<()> {
                    ready_rx.recv_timeout(Duration::from_secs(5)).expect("scheduler ready");
                    for req in media_reqs {
                        tx.blocking_send(req)?;
                    }
                    let deadline = Instant::now() + Duration::from_secs(5);
                    while submitted_d.load(Ordering::SeqCst) < MEDIA_QUEUE_CAP {
                        assert!(Instant::now() < deadline);
                        std::thread::yield_now();
                    }
                    tx.blocking_send(req_active)?;
                    Ok(())
                });

                let health = crate::shared::api::EngineHealth::new();
                let _health_guard = crate::shared::api::scope_engine_health(health.clone());
                let res = schedule(
                    &backend,
                    dir.path(),
                    &mut rx,
                    &stats,
                    1,
                    Drafts::None,
                    DraftLength::default(),
                    vec![],
                    DecodeShareArgs { decode_share: 0.2 },
                    &PrefixArgs::sidecar_device_only(1),
                    LoopAbortConfig::default(),
                    SelectPlacement::Host,
                    &mut media,
                    None,
                    None,
                    || {
                        let _ = ready_tx.send(());
                        Ok(())
                    },
                );
                assert!(!health.is_healthy(), "scoped EngineHealth must record terminal failure");
                driver.join().unwrap()?;
                res
            });

            assert!(res.is_err(), "injected require_live fault must fail schedule");
            assert!(media.is_empty(), "terminal failure must drain all media waiters");
            assert_eq!(cancelled.load(Ordering::SeqCst), MEDIA_QUEUE_CAP);
            let assert_worker_err = |label: &str, ev: &mut mpsc::UnboundedReceiver<std::result::Result<InferenceChunk, NativeFailure>>| {
                let mut err_count = 0usize;
                while let Ok(item) = ev.try_recv() {
                    if let Err(NativeFailure::Worker(msg)) = item {
                        assert!(msg.contains("injected terminal fault"), "{label}: unexpected msg {msg}");
                        err_count += 1;
                    }
                }
                assert_eq!(err_count, 1, "{label} must receive exactly one Worker failure, never bare EOF");
            };
            assert_worker_err("active bypassed plain-text", &mut ev_active);
            assert_worker_err("receive-buffered plain-text", &mut ev_buffered);
            for (idx, ev) in media_evs.iter_mut().enumerate() {
                assert_worker_err(&format!("media waiter #{idx}"), ev);
            }
        }

        Ok(())
    }

    /// #1604 ordering/starvation check: when a media request finishes encoding while a plain-text
    /// request occupies the sole lane, the ready media request is admitted ahead of a newly
    /// arriving plain-text request in `receive`.
    #[test]
    fn ready_media_request_retains_priority_over_incoming_plain_text() -> Result<()> {
        // `schedule` without a turn of its own takes the process-wide one, which other tests install.
        let _turns = crate::shared::gpu_turn::test_process_gpu_turn_lock();
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        let head = Allocation::new(device, 4 * VOCAB * 4, Tag::workspace("test/media-priority-head"))?;
        let dir = super::testing::byte_tokenizer();

        let submitted = Arc::new(AtomicUsize::new(0));
        let cancelled = Arc::new(AtomicUsize::new(0));
        let release = Arc::new(AtomicBool::new(false));
        let mut media = MediaAdmission::new(
            cuteafd_engine::media::EmbeddingCache::new(64 * 1024),
            GatedEncoder::new(Arc::clone(&submitted), Arc::clone(&cancelled), Arc::clone(&release)),
            16,
        );
        let (tx, mut rx) = mpsc::channel(16);
        let (req_late_text, mut ev_late_text) = super::testing::native_request("Z", 1);
        let late_text_slot = Mutex::new(Some((tx.downgrade(), req_late_text)));
        let release_hook = Arc::clone(&release);
        let admission_order = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        let order_hook = Arc::clone(&admission_order);
        let backend = MediaBypassBackend {
            library: &library,
            head: head.buffer,
            stream: stream.raw,
            profile: RefCell::new([0.0; 2]),
            slots: 1,
            cache_entries: 0,
            user_header: None,
            on_prefill: Box::new(move |tokens, has_media| {
                let tag = if has_media {
                    "media"
                } else if tokens[0] == u32::from(b'A') {
                    "first_text"
                } else {
                    "late_text"
                };
                order_hook.lock().unwrap().push(tag);
                Ok(())
            }),
            on_decode: Box::new(move || {
                // While `first_text` executes its final decode step on the sole slot,
                // release the queued media encode AND enqueue `late_text` in `receive`,
                // dropping the cloned sender immediately so `driver` controls shutdown.
                release_hook.store(true, Ordering::Release);
                if let Some((tx_hook, late)) = late_text_slot.lock().unwrap().take() {
                    if let Some(tx_hook) = tx_hook.upgrade() {
                        tx_hook.try_send(late).unwrap();
                    }
                }
                Ok(())
            }),
            on_require_live: Box::new(|| Ok(())),
        };
        let stats = Mutex::new(serde_json::Value::Null);
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<()>(1);

        std::thread::scope(|scope| -> Result<()> {
            let submitted_d = Arc::clone(&submitted);
            let driver = scope.spawn(move || -> Result<()> {
                ready_rx.recv_timeout(Duration::from_secs(5)).expect("scheduler ready");

                // 1. Enqueue a pending media request.
                let (req_media, mut ev_media) = make_media_request("M", 7, 1);
                tx.blocking_send(req_media)?;
                let deadline = Instant::now() + Duration::from_secs(5);
                while submitted_d.load(Ordering::SeqCst) < 1 {
                    assert!(Instant::now() < deadline);
                    std::thread::yield_now();
                }

                // 2. Enqueue `first_text` (max_tokens=2: 1 prefill + 1 decode step).
                let (req_first_text, mut ev_first_text) = super::testing::native_request("A", 2);
                tx.blocking_send(req_first_text)?;
                assert_eq!(drain_success(&mut ev_first_text, "first_text"), (true, 2, true));
                assert_eq!(drain_success(&mut ev_media, "ready media"), (true, 1, true));
                assert_eq!(drain_success(&mut ev_late_text, "late_text"), (true, 1, true));
                drop(tx);
                Ok(())
            });

            let res = schedule(
                &backend,
                dir.path(),
                &mut rx,
                &stats,
                1,
                Drafts::None,
                DraftLength::default(),
                vec![],
                DecodeShareArgs { decode_share: 0.2 },
                &PrefixArgs::sidecar_device_only(1),
                LoopAbortConfig::default(),
                SelectPlacement::Host,
                &mut media,
                None,
                None,
                || {
                    let _ = ready_tx.send(());
                    Ok(())
                },
            );
            driver.join().unwrap()?;
            res
        })?;

        assert_eq!(
            *admission_order.lock().unwrap(),
            vec!["first_text", "media", "late_text"],
            "ready media request must be admitted ahead of newly arriving plain text"
        );
        Ok(())
    }

    /// #1604: Bypassed plain-text requests still run `maybe_follow`, coalescing behind a live
    /// shared-start producer even while 16 pending media requests fill `media`.
    #[test]
    fn plain_text_bypass_preserves_shared_start_follower_coalescing() -> Result<()> {
        // `schedule` without a turn of its own takes the process-wide one, which other tests install.
        let _turns = crate::shared::gpu_turn::test_process_gpu_turn_lock();
        const MEDIA_QUEUE_CAP: usize = 16;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        let head = Allocation::new(device, 4 * VOCAB * 4, Tag::workspace("test/media-follow-head"))?;
        let dir = super::testing::byte_tokenizer();
        let tok_path = dir.path().join("tokenizer.json");
        let mut tok_json: serde_json::Value = serde_json::from_slice(&std::fs::read(&tok_path)?)?;
        tok_json["pre_tokenizer"] = serde_json::json!({"type": "Whitespace"});
        tok_json["added_tokens"] = serde_json::json!([{
            "id": 256,
            "content": "<|user|>",
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        }]);
        std::fs::write(&tok_path, tok_json.to_string())?;

        let submitted = Arc::new(AtomicUsize::new(0));
        let cancelled = Arc::new(AtomicUsize::new(0));
        let release = Arc::new(AtomicBool::new(false));
        let mut media = MediaAdmission::new(
            cuteafd_engine::media::EmbeddingCache::new(64 * 1024),
            GatedEncoder::new(Arc::clone(&submitted), Arc::clone(&cancelled), Arc::clone(&release)),
            MEDIA_QUEUE_CAP,
        );
        let (sent_both_tx, sent_both_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let sent_both_rx = Mutex::new(Some(sent_both_rx));
        let backend = MediaBypassBackend {
            library: &library,
            head: head.buffer,
            stream: stream.raw,
            profile: RefCell::new([0.0; 2]),
            slots: 4,
            cache_entries: 8,
            user_header: Some(("<|user|>", "")),
            on_prefill: Box::new(move |_, _| {
                // Hold the producer's first chunk until both requests are queued in `receive`
                // so the sibling always arrives while `producer.done < point`.
                if let Some(rx) = sent_both_rx.lock().unwrap().take() {
                    rx.recv_timeout(Duration::from_secs(5))
                        .expect("driver did not enqueue sibling prompt");
                }
                Ok(())
            }),
            on_decode: Box::new(|| Ok(())),
            on_require_live: Box::new(|| Ok(())),
        };
        let stats = Mutex::new(serde_json::Value::Null);
        let (tx, mut rx) = mpsc::channel(64);
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let mut prefix = PrefixArgs::sidecar_device_only(4);
        prefix.prefix_point_boundaries = Some(crate::shared::prefix::PointBoundaries::Last(1));

        let point = cuteafd_engine::prefix::SHARED_START_MIN_TOKENS;
        let shared_system = "a ".repeat(point);
        let prompt1 = format!("{shared_system}<|user|> b");
        let prompt2 = format!("{shared_system}<|user|> c");

        let (hit1, hit2) = std::thread::scope(|scope| -> Result<(usize, usize)> {
            let submitted_d = Arc::clone(&submitted);
            let driver = scope.spawn(move || -> Result<(usize, usize)> {
                ready_rx.recv_timeout(Duration::from_secs(5)).expect("scheduler ready");
                let mut media_evs = Vec::with_capacity(MEDIA_QUEUE_CAP);
                for i in 1..=MEDIA_QUEUE_CAP {
                    let (req, ev) = make_media_request("m", i as u8, 1);
                    tx.blocking_send(req)?;
                    media_evs.push(ev);
                }
                let deadline = Instant::now() + Duration::from_secs(5);
                while submitted_d.load(Ordering::SeqCst) < MEDIA_QUEUE_CAP {
                    assert!(Instant::now() < deadline);
                    std::thread::yield_now();
                }

                // Send producer and sibling back-to-back while media queue is 16/16 full.
                let (req1, mut ev1) = super::testing::native_request(&prompt1, 1);
                let (req2, mut ev2) = super::testing::native_request(&prompt2, 1);
                tx.blocking_send(req1)?;
                tx.blocking_send(req2)?;
                let _ = sent_both_tx.send(());

                let read_hit = |ev: &mut mpsc::UnboundedReceiver<std::result::Result<InferenceChunk, NativeFailure>>, label: &str| -> usize {
                    let deadline = Instant::now() + TEST_EVENT_TIMEOUT;
                    let mut hit = None;
                    let mut finished = false;
                    while let Some(item) = recv_event_before(ev, deadline, label) {
                        match item.expect("plain-text follower test request must succeed") {
                            InferenceChunk::Ready { prompt_usage, .. } => {
                                hit = Some(prompt_usage.prompt_cache_hit_tokens);
                            }
                            InferenceChunk::Finish { .. } => {
                                finished = true;
                                break;
                            }
                            _ => {}
                        }
                    }
                    assert!(finished);
                    hit.expect("Ready chunk must carry prompt_cache_hit_tokens")
                };
                let hit1 = read_hit(&mut ev1, "shared-start producer");
                let hit2 = read_hit(&mut ev2, "shared-start follower");
                drop(media_evs);
                drop(tx);
                Ok((hit1, hit2))
            });

            let res = schedule(
                &backend,
                dir.path(),
                &mut rx,
                &stats,
                4,
                Drafts::None,
                DraftLength::default(),
                vec![],
                DecodeShareArgs { decode_share: 0.2 },
                &prefix,
                LoopAbortConfig::default(),
                SelectPlacement::Host,
                &mut media,
                None,
                None,
                || {
                    let _ = ready_tx.send(());
                    Ok(())
                },
            );
            let hits = driver.join().unwrap()?;
            res?;
            Ok(hits)
        })?;

        assert_eq!(hit1, 0, "producer starts cold");
        assert_eq!(
            hit2, point,
            "bypassed plain-text sibling must coalesce via maybe_follow and reuse the {point}-token shared-start snapshot"
        );
        assert!(media.is_empty());
        assert_eq!(cancelled.load(Ordering::SeqCst), MEDIA_QUEUE_CAP);
        Ok(())
    }
}

#[cfg(test)]
mod request_neural_tests {
    use super::*;
    use cuteafd_api::openai::probe::{Probe, ProbeSpec};

    #[test]
    fn mixed_wave_keeps_target_acceptance_but_never_advances_probe_predictors() {
        let probe = Some(Probe::new(ProbeSpec { no_speculation: true, ..ProbeSpec::default() }));
        for configured in [false, true] {
            let mut placements = [0usize; 3];
            let mut states = [0usize; 3];
            let rows = [11, 13];
            let probes = [None, probe.clone(), None];
            let mut wave: Vec<_> = placements.iter_mut().zip(&mut states).zip(&probes)
                .map(|((placement, seq), probe)| Verified { placement, seq, start: 255,
                    history: (), rows: &rows, first_row: 0, kept: Some((2, 17)), finished: false,
                    neural: effective_neural(configured, probe) }).collect();
            for v in &mut wave {
                *v.placement = v.start + v.kept.unwrap().0;
                if let Some((kept, _)) = v.neural_kept() { *v.seq += kept; }
            }
            drop(wave);
            assert_eq!(placements, [257; 3]);
            assert_eq!(states, if configured { [2, 0, 2] } else { [0; 3] });
        }
    }
}

/// What a test of [`schedule`] needs around its backend: here for this file's tests and for the families'.
#[cfg(any(test, feature = "test-support"))]
pub mod testing {
    use super::*;

    /// A reversible byte tokenizer (ids 0..=255), so `emit` can detokenise
    /// synthetic id streams without a model snapshot.
    pub fn byte_tokenizer() -> tempfile::TempDir {
        let mut extra = 256u32;
        let mut vocab = serde_json::Map::new();
        for byte in 0..=255u32 {
            let character = if (33..=126).contains(&byte) || (161..=172).contains(&byte) || byte >= 174 {
                char::from_u32(byte).unwrap()
            } else {
                let character = char::from_u32(extra).unwrap();
                extra += 1;
                character
            };
            vocab.insert(character.to_string(), serde_json::json!(byte));
        }
        let dir = tempfile::tempdir().unwrap();
        let value = serde_json::json!({"version":"1.0","truncation":null,"padding":null,
            "added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,
            "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
            "model":{"type":"WordLevel","vocab":vocab,"unk_token":"?"}});
        std::fs::write(dir.path().join("tokenizer.json"), value.to_string()).unwrap();
        dir
    }

    /// A request for `max_tokens` tokens behind `prompt`, and where its events arrive.
    pub fn native_request(prompt: &str, max_tokens: usize)
        -> (NativeRequest, mpsc::UnboundedReceiver<std::result::Result<InferenceChunk, NativeFailure>>) {
        let (events, rx) = mpsc::unbounded_channel();
        let req = NativeRequest {
            ignore_eos: false,
            min_tokens: 0,
            prefill_timing: None,
            image_groups: Vec::new(),
            prefix_cache_source: Default::default(),
            finish_detail: Default::default(),
            literal_spans: Vec::new(),
            prompt: prompt.to_owned(),
            constraint: None,
            images: Vec::new(),
            media: Vec::new(),
            audio: Vec::new(),
            max_tokens,
            sampling: Default::default(),
            stop_token_ids: Vec::new(),
            events,
            usage: None,
            probe: None,
        };
        (req, rx)
    }
}

#[cfg(test)]
mod loop_abort_tests {
    use super::*;

    pub(super) use super::testing::byte_tokenizer;

    #[derive(Clone, Default)]
    struct TestPlacement { len: usize, spans: Vec<cuteafd_core::MediaSpan> }
    impl Placement for TestPlacement {
        fn len(&self) -> usize { self.len }
        fn set_len(&mut self, len: usize) { self.len = len; }
        fn units(&self) -> &[u32] { &[] }
        fn slot(&self) -> i32 { 0 }
        fn spans(&self) -> &[cuteafd_core::MediaSpan] { &self.spans }
    }

    #[derive(Default)]
    struct TestDraft;
    impl DraftState for TestDraft {
        fn pending_rows(&self) -> usize { 0 }
        fn close(&mut self, _token: u32) {}
    }

    /// A lease wide enough for the synthetic streams; `emit` only reads
    /// `capacity` and `job.max_tokens`, so the exact bounds do not matter here.
    fn test_lease(max_tokens: usize) -> Lease {
        cuteafd_engine::reserve::KvReserve::new(
            cuteafd_engine::reserve::ReserveConfig::new(16_384, 0, -1, 1_000_000).unwrap(), 1)
            .lease(0, max_tokens.max(1), 1, usize::MAX).unwrap()
    }

    fn active(dir: &tempfile::TempDir, max_tokens: usize, config: crate::shared::loop_abort::LoopAbortConfig)
        -> (Active<'static, TestPlacement, TestDraft>, mpsc::UnboundedReceiver<Result<InferenceChunk, cuteafd_api::openai::NativeFailure>>) {
        let (events, receive) = mpsc::unbounded_channel();
        let job = NativeRequest { ignore_eos: false, min_tokens: 0, prefill_timing: None, image_groups: Vec::new(), prefix_cache_source: Default::default(), finish_detail: Default::default(),
            literal_spans: Vec::new(), prompt: String::new(), constraint: None, images: Vec::new(),
            media: Vec::new(), audio: Vec::new(), max_tokens, sampling: Default::default(),
            stop_token_ids: Vec::new(), events, usage: None, probe: None };
        let loop_abort = config.guard(job.finish_detail.clone(), 1);
        let request = Active {
            job,
            history: Vec::new(), keyed_history: Vec::new(), constraint: None,
            placement: TestPlacement::default(), draft: TestDraft,
            proposed: 0, accepted: 0, cycles: 0, turn: None, pending_prompt_capture: None, capacity: usize::MAX,
            lease: test_lease(max_tokens), next: 0,
            output: Output::for_family("qwen4", dir.path()).unwrap(),
            generated: 0, started: Instant::now(), id: 1,
            ticket: console::Ticket::new(1, 0, None), loop_abort, looped: false,
        };
        (request, receive)
    }

    fn block() -> Vec<u32> { (2..202).collect() }

    fn feed(request: &mut Active<'_, TestPlacement, TestDraft>,
        receive: &mut mpsc::UnboundedReceiver<Result<InferenceChunk, cuteafd_api::openai::NativeFailure>>,
        tokens: &[u32]) -> (Vec<InferenceChunk>, bool) {
        let mut finished = false;
        for &token in tokens {
            finished = request.emit(token).unwrap();
            if finished { break; }
        }
        let mut chunks = Vec::new();
        while let Ok(Ok(chunk)) = receive.try_recv() { chunks.push(chunk); }
        (chunks, finished)
    }

    fn shipped() -> crate::shared::loop_abort::LoopAbortConfig {
        crate::shared::loop_abort::LoopAbortConfig::default()
    }

    fn disabled() -> crate::shared::loop_abort::LoopAbortConfig {
        crate::shared::loop_abort::LoopAbortConfig { run: 0, copies: 8, fast_span: 0, fast_copies: 8 }
    }

    #[test]
    fn a_reply_after_an_image_is_found_by_the_next_prompt() {
        let dir = byte_tokenizer();
        let path = dir.path().join("tokenizer.json");
        let mut json: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        json["added_tokens"] = [(256, "<image>"), (257, "<turn>")].map(|(id, content)| serde_json::json!({"id": id,
            "content": content, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true})).into();
        std::fs::write(&path, json.to_string()).unwrap();
        let tokenizer = cuteafd_loader_io::LoadedTokenizer::from_snapshot(dir.path()).unwrap();
        // The prompt holds one image token, the history the three rows it became.
        let (mut request, _receive) = active(&dir, 16, disabled());
        request.job.prompt = "<image>?<turn>".into();
        request.history = [&[256, 256, 256, u32::from(b'?'), 257], &b"one".map(u32::from)[..]].concat();
        request.generated = 3;
        request.placement.spans = vec![cuteafd_core::MediaSpan { start: 0, len: 3, key: cuteafd_core::ImageKey([1; 32]).into() }];
        let next = || tokenizer.encode_prompt("<image>?<turn>one<turn>", &[]).unwrap();
        let written = [&[256, u32::from(b'?'), 257], &b"one".map(u32::from)[..], &[257]].concat();
        assert_ne!(next(), written, "the tokenizer splits this reply its own way");
        request.keep_reply(&tokenizer).unwrap();
        assert_eq!(next(), written);
    }

    #[test]
    fn qwen4_moe_output_carries_original_ids_once_and_keeps_text_families() {
        use cuteafd_api::openai::probe::{Probe, ProbeSpec};
        let dir = byte_tokenizer();
        // Control IDs are intentionally outside the text fixture's vocabulary.
        // Token mode must not detokenize them, including the stop token.
        let (mut request, mut receive) = active(&dir, 16, disabled());
        request.output = Output::for_family("qwen4_moe", dir.path()).unwrap();
        request.job.stop_token_ids = vec![248046];
        let probe = Probe::new(ProbeSpec::default());
        request.job.probe = Some(probe.clone());
        let tokens = [65, 248069, 66, 248046, 67];
        let (chunks, finished) = feed(&mut request, &mut receive, &tokens);
        assert!(finished);
        assert_eq!(request.generated, 4);
        assert_eq!(request.history, tokens[..4]);
        assert_eq!(request.keyed_history, tokens[..4]);
        assert_eq!(probe.record().generated, tokens[..4]);
        assert_eq!(chunks.len(), 5);
        for (chunk, &expected) in chunks[..4].iter().zip(&tokens) {
            assert!(matches!(chunk, InferenceChunk::Token { token_id } if *token_id == expected));
        }
        assert!(matches!(chunks.last(), Some(InferenceChunk::Finish {
            finish_reason: InferenceFinishReason::Stop,
        })));

        let (mut request, mut receive) = active(&dir, 2, disabled());
        request.output = Output::for_family("qwen4_moe", dir.path()).unwrap();
        let (chunks, finished) = feed(&mut request, &mut receive, &[248069, 65, 66]);
        assert!(finished);
        assert_eq!(request.generated, 2);
        assert_eq!(chunks.len(), 3);
        assert!(matches!(chunks[0], InferenceChunk::Token { token_id: 248069 }));
        assert!(matches!(chunks[1], InferenceChunk::Token { token_id: 65 }));
        assert!(matches!(chunks[2], InferenceChunk::Finish { finish_reason: InferenceFinishReason::Length }));

        for family in ["qwen4", "step5", "qwen_dense"] {
            let (mut request, mut receive) = active(&dir, 16, disabled());
            request.output = Output::for_family(family, dir.path()).unwrap();
            request.job.stop_token_ids = vec![66];
            let (chunks, finished) = feed(&mut request, &mut receive, &[65, 66]);
            assert!(finished);
            let (mut text, mut count) = (String::new(), 0);
            for chunk in &chunks[..chunks.len()-1] {
                match chunk {
                    InferenceChunk::Text { content, content_tokens } => {
                        text.push_str(content);
                        count += content_tokens;
                    }
                    other => panic!("unexpected token-mode chunk for {family}: {other:?}"),
                }
            }
            assert_eq!(text, "A");
            assert_eq!(count, 2); // stop remains counted, not printed
            assert!(matches!(chunks.last(), Some(InferenceChunk::Finish {
                finish_reason: InferenceFinishReason::Stop,
            })));
        }
    }

    #[tokio::test]
    #[ignore = "uses the official Qwen4 MoE snapshot tokenizer and actual public API parser"]
    async fn qwen4_moe_output_scheduler_to_parser_official_tokenizer() -> Result<()> {
        use cuteafd_api::openai::{ConsoleHub, ModelEncoding, ModelProfile, NativeLimits,
            chat::qwen4_moe::Qwen4MoeEncoding, router_for_model};
        use axum::{body::{Body, to_bytes}, http::Request};
        use serde_json::json;
        use std::sync::Arc;
        use tower::ServiceExt;

        let snapshot = std::path::PathBuf::from(std::env::var("CUTEAFD_QWEN4_MOE_FP8_SNAPSHOT")?);
        let tokenizer = cuteafd_loader_io::LoadedTokenizer::from_tiktoken_snapshot(&snapshot)?;
        let dir = byte_tokenizer();
        // Test transport/control semantics, not a numerical reference. The
        // checkpoint-native tokenizer supplies ordinary token IDs, including a
        // literal marker spelling; the control ID is a different token.
        let reasoning = "reason </think>";
        let answer = "answer";
        let mut closed = tokenizer.encode_ordinary(reasoning)?;
        closed.push(248069);
        closed.extend(tokenizer.encode_ordinary(answer)?);
        closed.push(248046);
        let partial = tokenizer.encode_ordinary(reasoning)?;
        for (tokens, expected_finish, expected_content) in [
            (closed, "stop", answer),
            (partial, "length", ""),
        ] {
            let encoding = Arc::new(Qwen4MoeEncoding::from_snapshot(&snapshot)?);
            let profile = ModelProfile::new("qwen4-moe-transport-test", ModelEncoding::Qwen4Moe(encoding));
            let (tx, mut rx) = mpsc::channel(1);
            let app = router_for_model(tx, NativeLimits::default(),
                Arc::new(Mutex::new(serde_json::Value::Null)), Duration::from_secs(5),
                ConsoleHub::disabled(), profile);
            let body = json!({"model":"qwen4-moe-transport-test",
                "messages":[{"role":"user","content":"transport contract"}],
                "reasoning_effort":"high","temperature":0,"max_tokens":tokens.len(),
                "stream":false});
            let reply = tokio::spawn(async move {
                app.oneshot(Request::post("/v1/chat/completions")
                    .header("content-type","application/json")
                    .body(Body::from(body.to_string())).unwrap()).await.unwrap()
            });
            let job = tokio::time::timeout(Duration::from_secs(5), rx.recv()).await?
                .context("Qwen4 MoE API did not submit the request")?;
            let (mut request, _unused) = active(&dir, tokens.len(), disabled());
            request.output = Output::for_family("qwen4_moe", &snapshot)?;
            request.loop_abort = disabled().guard(job.finish_detail.clone(), request.id);
            request.job = job;
            assert_eq!(request.job.max_tokens, tokens.len());
            for (index, &token) in tokens.iter().enumerate() {
                assert_eq!(request.emit(token)?, index+1 == tokens.len());
            }
            assert_eq!(request.generated, tokens.len());
            assert_eq!(request.history, tokens);
            // The real parser may stop on EOS before reading Finish; the
            // scheduler has already supplied that single finish event.
            drop(request);
            let response = tokio::time::timeout(Duration::from_secs(5), reply).await??;
            let status = response.status();
            let data = to_bytes(response.into_body(), 1 << 20).await?;
            assert_eq!(status, axum::http::StatusCode::OK, "{}", String::from_utf8_lossy(&data));
            let response: serde_json::Value = serde_json::from_slice(&data)?;
            let choice = &response["choices"][0];
            assert_eq!(choice["message"]["reasoning_content"].as_str(), Some(reasoning));
            assert_eq!(choice["message"]["content"].as_str().unwrap_or_default(), expected_content);
            assert_eq!(choice["finish_reason"], expected_finish);
            assert_eq!(response["usage"]["completion_tokens"].as_u64(), Some(tokens.len() as u64));
        }
        Ok(())
    }

    #[test]
    fn first_token_completion_publishes_a_retirement_without_decode() -> Result<()> {
        // The console counters are process-wide. Isolate their exact deltas
        // from tests exercising unrelated requests on other threads.
        if std::env::var_os("CUTEAFD_TEST_ISOLATED_PREFILL_STATS").is_none() {
            let result = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "shared::qwen::scheduler::loop_abort_tests::first_token_completion_publishes_a_retirement_without_decode"])
                .env("CUTEAFD_TEST_ISOLATED_PREFILL_STATS", "1").output()?;
            let stdout = String::from_utf8_lossy(&result.stdout);
            assert!(result.status.success() && stdout.contains("1 passed"), "{stdout}{}", String::from_utf8_lossy(&result.stderr));
            return Ok(());
        }
        let dir = byte_tokenizer();
        let (mut requests, mut generated) = (0, 0);
        let once = std::sync::Once::new();
        let mut captures = 0;
        let mut gate = PublishGate::default();
        let now = Instant::now();
        assert!(gate.due(false, [0; 5], now));
        let mut retained = 0;
        for n in 1..=9 {
            let (mut request, _receiver) = active(&dir, 1, shipped());
            request.ticket = console::admit(1, 0, 1, false, 0, now, None);
            request.next = 65;
            assert!(request.emit_first(|_| retained += 1, &mut requests, &mut generated));
            assert_eq!((requests, generated, retained), (n, n, n));
            assert!(gate.due(false, [requests, generated, 0, 0, 0], now));
            probe::first_request(&once, requests, || captures += 1);
            assert_eq!(captures, 1);
            crate::shared::serve::retire(&mut request.ticket, request.generated, &mut requests, &mut generated);
            assert_eq!((requests, generated), (n, n), "duplicate retirement");
        }
        let totals = console::totals::snapshot();
        assert_eq!(totals["requests_admitted"], 9);
        assert_eq!(totals["requests_retired"], requests);
        assert_eq!(totals["output_tokens"], generated);

        let (mut request, _receiver) = active(&dir, 2, shipped());
        request.ticket = console::admit(1, 0, 2, false, 0, now, None);
        request.next = 65;
        assert!(!request.emit_first(|_| retained += 1, &mut requests, &mut generated));
        assert_eq!((requests, generated, retained), (9, 9, 10));
        assert!(request.emit(66)?);
        crate::shared::serve::retire(&mut request.ticket, request.generated, &mut requests, &mut generated);
        assert_eq!((requests, generated), (10, 11));
        Ok(())
    }

    #[test]
    fn first_token_stop_and_disconnect_retire_without_decode() {
        let dir = byte_tokenizer();
        for closed in [false, true] {
            let (mut request, receiver) = active(&dir, 8, shipped());
            request.ticket = console::admit(1, 0, 8, false, 0, Instant::now(), None);
            request.next = 65;
            request.output = Output::TokenIds;
            if closed { drop(receiver); } else { request.job.stop_token_ids.push(65); }
            let (mut requests, mut generated) = (0, 0);
            assert!(request.emit_first(|_| {}, &mut requests, &mut generated));
            assert_eq!((requests, generated), (1, 1));
        }
    }

    #[test]
    fn loop_abort_finishes_with_length_and_sets_detail() {
        let dir = byte_tokenizer();
        let (mut request, mut receive) = active(&dir, 100_000, shipped());
        let block = block();
        let mut stream = Vec::new();
        for _ in 0..9 { stream.extend_from_slice(&block); }
        let (chunks, finished) = feed(&mut request, &mut receive, &stream);
        assert!(finished, "the guard must finish the reply");
        assert!(request.generated < block.len() * 9, "aborted before the ninth copy");
        assert_eq!(request.job.finish_detail.name(), Some("repetition"));
        assert!(request.looped, "the retention gate must see the loop");
        match chunks.last().expect("a finish chunk") {
            InferenceChunk::Finish { finish_reason } =>
                assert_eq!(*finish_reason, InferenceFinishReason::Length),
            other => panic!("last chunk is not Finish: {other:?}"),
        }
    }

    #[test]
    fn loop_abort_off_runs_to_max_tokens() {
        let dir = byte_tokenizer();
        let (mut request, mut receive) = active(&dir, 500, disabled());
        let block = block();
        let mut stream = Vec::new();
        for _ in 0..9 { stream.extend_from_slice(&block); }
        let (chunks, finished) = feed(&mut request, &mut receive, &stream);
        assert!(finished);
        assert_eq!(request.generated, 500, "a disabled guard runs to max_tokens");
        assert_eq!(request.job.finish_detail.name(), None);
        assert!(!request.looped);
        match chunks.last().expect("a finish chunk") {
            InferenceChunk::Finish { finish_reason } =>
                assert_eq!(*finish_reason, InferenceFinishReason::Length),
            other => panic!("last chunk is not Finish: {other:?}"),
        }
    }

    #[test]
    fn ignore_eos_and_min_tokens_govern_shared_scheduler_emission() {
        let dir = byte_tokenizer();
        // 1. ignore_eos=true continues past stop tokens to max_tokens, skips decoding stop
        //    tokens into text (preventing downstream marker stops), and preserves exact token count.
        let (mut request, mut receive) = active(&dir, 4, disabled());
        request.job.stop_token_ids = vec![66]; // 'B' is stop token
        request.job.ignore_eos = true;
        let (chunks, finished) = feed(&mut request, &mut receive, &[65, 66, 67, 66, 68]);
        assert!(finished);
        assert_eq!(request.generated, 4);
        assert!(matches!(chunks.last(), Some(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Length })));
        let total_tokens: usize = chunks.iter().map(|c| match c {
            InferenceChunk::Text { content_tokens, .. } => *content_tokens,
            _ => 0,
        }).sum();
        let text: String = chunks.iter().filter_map(|c| match c {
            InferenceChunk::Text { content, .. } => Some(content.as_str()),
            _ => None,
        }).collect();
        assert_eq!(total_tokens, 4, "suppressed stop tokens still count toward completion_tokens");
        assert_eq!(text, "AC", "suppressed stop token must not be decoded into parser-visible text");

        // 2. min_tokens=3 suppresses stop tokens at 0-based indices 0, 1, 2 and stops at index 3.
        let (mut request, mut receive) = active(&dir, 10, disabled());
        request.job.stop_token_ids = vec![66];
        request.job.min_tokens = 3;
        let (chunks, finished) = feed(&mut request, &mut receive, &[66, 65, 66, 66, 67]);
        assert!(finished);
        assert_eq!(request.generated, 4);
        assert!(matches!(chunks.last(), Some(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Stop })));

        // 3. min_tokens == max_tokens finishes with Length even if a stop token occurs at the final slot.
        let (mut request, mut receive) = active(&dir, 3, disabled());
        request.job.stop_token_ids = vec![66];
        request.job.min_tokens = 3;
        let (chunks, finished) = feed(&mut request, &mut receive, &[65, 67, 66]);
        assert!(finished);
        assert_eq!(request.generated, 3);
        assert!(matches!(chunks.last(), Some(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Length })));

        // 4. TokenIds mode (Qwen4MoE) emits all token IDs and runs to max_tokens under ignore_eos.
        let (mut request, mut receive) = active(&dir, 3, disabled());
        request.output = Output::TokenIds;
        request.job.stop_token_ids = vec![248046];
        request.job.ignore_eos = true;
        let (chunks, finished) = feed(&mut request, &mut receive, &[248046, 65, 248046]);
        assert!(finished);
        assert_eq!(request.generated, 3);
        assert!(matches!(chunks[0], InferenceChunk::Token { token_id: 248046 }));
        assert!(matches!(chunks[1], InferenceChunk::Token { token_id: 65 }));
        assert!(matches!(chunks[2], InferenceChunk::Token { token_id: 248046 }));
        assert!(matches!(chunks[3], InferenceChunk::Finish { finish_reason: InferenceFinishReason::Length }));
    }
}

/// #2898: a probed request decodes on the served (graphed) step, batched with
/// unprobed requests, and records exactly the rows that step produced.
#[cfg(test)]
mod probed_decode_tests {
    use super::*;
    use crate::shared::memory::device::{Allocation, Device, Stream};
    use cuteafd_api::openai::probe::{Probe, ProbeSpec};
    use cuteafd_core::memory_layout::Tag;
    use cuteafd_engine::prefix::{BoxError, FamilyLayout, MarkSlot, MarkStore, PageOwners, PrefixConfig,
        ReuseRule, TailCopy};
    use cuteafd_ffi::{native_library_lifetime_fixture::Fixture, CuteafdDeviceBuffer};
    use cuteafd_hostcache::copy::DeviceRange;
    use std::{cell::Cell, sync::Arc};

    const VOCAB: usize = 8;

    #[derive(Clone, Default)]
    struct Placed { len: usize, slot: i32, pages: Vec<u32> }
    impl Placement for Placed {
        fn len(&self) -> usize { self.len }
        fn set_len(&mut self, len: usize) { self.len = len; }
        fn units(&self) -> &[u32] { &self.pages }
        fn slot(&self) -> i32 { self.slot }
        fn spans(&self) -> &[cuteafd_core::MediaSpan] { &[] }
    }

    #[derive(Default)]
    struct Draft;
    impl DraftState for Draft {
        /// A continuation always exists: a speculating round drafts from its first step.
        fn pending_rows(&self) -> usize { 1 }
        fn close(&mut self, _: u32) {}
    }

    #[derive(Default)]
    struct Family { drains: Cell<usize> }
    impl PrefixFamily for Family {
        type Placement = Placed;
        fn layout(&self) -> FamilyLayout {
            FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages, page_rows: 64, pages: 4, page_bytes: 64, mark_bytes: 0, draft_bytes: 0,
                rule: ReuseRule::EXACT, mark_store: MarkStore::Arena, page_owners: PageOwners::Uniform, draft_page_bytes: 0 }
        }
        fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
            cuteafd_engine::prefix::FamilyKvTierSpec::test_only("test_family", 64, false, false, false)
        }
        fn pages<'p>(&self, p: &'p Placed) -> &'p [u32] { &p.pages }
        fn commit_point(&self, placement: &Placed) -> usize { placement.len }
        fn capture(&self, _: MarkSlot, _: &Placed, _: usize) -> Result<(), BoxError> { Ok(()) }
        fn restore(&self, _: Option<MarkSlot>, _: &mut Placed, _: usize) -> Result<(), BoxError> { Ok(()) }
        fn copy_rows(&self, _: TailCopy) -> Result<(), BoxError> { Ok(()) }
        fn drain(&self) -> Result<(), BoxError> { self.drains.set(self.drains.get() + 1); Ok(()) }
        fn page_segments(&self, _: u32) -> Vec<DeviceRange> { Vec::new() }
        fn mark_segments(&self, _: MarkSlot) -> Vec<DeviceRange> { Vec::new() }
    }

    #[derive(Debug, PartialEq, Eq)]
    enum HintEvent {
        Prefill(i32, Option<u32>),
        Restore(i32, usize, u32),
        Hint(Vec<(Vec<u32>, Vec<u32>)>),
        Draft,
        Shape(usize, usize, usize),
        Verify(Vec<Vec<u32>>),
        Commit(Vec<(Vec<u32>, Option<(usize, u32)>)>),
        Cancel(i32),
    }

    /// Writes each step's logits (a function of the row's slot and position)
    /// into one head buffer, as a captured decode graph's head does, and counts
    /// which step entry point the scheduler used.
    struct Engine<'a> {
        hint_events: RefCell<Vec<HintEvent>>,
        // Model the shared scheduler hook used by Qwen4 block drafting over exact-row graphs.
        exact_row_graphs: bool,
        library: &'a NativeLibrary,
        head: CuteafdDeviceBuffer,
        stream: *mut std::ffi::c_void,
        profile: RefCell<[f64; 2]>,
        served: Cell<usize>,
        scored: Cell<usize>,
        packed: RefCell<Option<Result<Vec<Result<()>>>>>,
        /// BMS pages: the recording seal launch.
        sealer: Option<crate::shared::bms_seal::RecordingSealer>,
        /// Every served step's sequences: first row, rows, and pages sealed when it ran.
        rounds: RefCell<Vec<(usize, usize, usize)>>,
        /// (slot, position): this slot's drafts carry ids outside the vocabulary from that position on.
        poison: Cell<Option<(i32, usize)>>,
    }

    /// Row logits: greedy argmax `(slot + position) % VOCAB`, every row distinct.
    fn row(slot: i32, position: usize) -> Vec<f32> {
        let top = (slot as usize + position) % VOCAB;
        (0..VOCAB).map(|i| if i == top { 10.0 } else { (slot as usize * 31 + position * 7 + i) as f32 * 1e-3 }).collect()
    }

    impl<'a> Engine<'a> {
        fn step(&self, sequences: &mut [(&mut Placed, &[u32])]) -> Result<Option<DeviceLogits>> {
            let bytes: Vec<u8> = sequences.iter().flat_map(|(p, tokens)| (0..tokens.len())
                .flat_map(|j| row(p.slot, p.len + j + 1))).flat_map(f32::to_le_bytes).collect();
            let rows = bytes.len() / (4 * VOCAB);
            self.library.copy_h2d(self.head, &bytes)?;
            Ok(Some(DeviceLogits { ptr: self.head.ptr, rows, vocab: VOCAB, stride: VOCAB, stream: self.stream,
                greedy: None }))
        }
    }

    impl<'a> Backend<'a> for Engine<'a> {
        type Placement = Placed;
        type Draft = Draft;
        type History = ();
        type Coordinates = ();
        type Encoder = crate::shared::qwen::Encoder;
        type Meta = ();
        type Prefix = Family;
        fn geometry(&self) -> Geometry {
            Geometry { family: "fixture", vocab_size: VOCAB, max_context: 256, slots: 4, prefill_rows: 64, decode_rows: if self.exact_row_graphs { 64 } else { 4 } }
        }
        fn library(&self) -> &'a NativeLibrary { self.library }
        fn profile(&self) -> &RefCell<[f64; 2]> { &self.profile }
        fn prefix_cache(&self, _: &PrefixArgs, _: usize) -> Result<(Family, PrefixCache<HostCopyEngine<'a>, ()>)> {
            unreachable!()
        }
        fn prepare(&self, _: NativeRequest, _: Vec<u32>) -> Result<(Prompt, RequestMedia, Vec<EncodeJob>)> { unreachable!() }
        fn probe_features(&self, _: &Prompt, _: &mut RequestMedia, _: &mut cuteafd_engine::media::EmbeddingCache,
            _: &Path) -> Result<()> { unreachable!() }
        fn coordinates(&self, _: &[u32], _: &NativeRequest, _: &RequestMedia) -> Result<()> { Ok(()) }
        fn placement(&self, pages: Vec<u32>, slot: i32) -> Placed { Placed { len: 0, slot, pages } }
        fn bind_request(&self, _: &mut Placed, _: (), _: RequestMedia, _: &[u32], _: usize) -> Result<()> { Ok(()) }
        fn history(&self, _: &Placed) {}
        fn prefetch_decode(&self, members: &[(&[u32], &[u32])]) {
            self.hint_events.borrow_mut().push(HintEvent::Hint(members.iter()
                .map(|(history, rows)| (history.to_vec(), rows.to_vec())).collect()));
        }
        fn require_live(&self) -> Result<()> { Ok(()) }
        fn log_table_stats(&self, _: &str) {}
        fn prefill_device(&self, _: &mut Placed, _: &[u32], _: usize, _: &cuteafd_engine::prefix::RefPagePool)
            -> Result<Option<DeviceLogits>> { unreachable!() }
        fn open_draft_at_points(&self) -> bool { true }
        fn restore_draft(&self, placement: &Placed, end: usize, tokens: &[u32], _: &mut Draft) -> Result<()> {
            self.hint_events.borrow_mut().push(HintEvent::Restore(placement.slot, end, tokens[end]));
            Ok(())
        }
        fn prefill_packed(&self, sequences: &mut [PrefillSeq<'_, Placed, Draft>],
            _: &cuteafd_engine::prefix::RefPagePool,
            _: &mut dyn FnMut(usize, DeviceLogits) -> crate::shared::prefill_packing::MemberOutcome)
            -> Result<Vec<Result<()>>> {
            for member in sequences {
                self.hint_events.borrow_mut().push(HintEvent::Prefill(member.placement.slot, member.next));
                member.placement.len += member.tokens.len();
            }
            self.packed.take().expect("missing packed fixture outcome")
        }
        fn verify_device(&self, sequences: &mut [(&mut Placed, &[u32])], _: bool,
            _: &cuteafd_engine::prefix::RefPagePool) -> Result<Option<DeviceLogits>> {
            self.hint_events.borrow_mut().push(HintEvent::Verify(sequences.iter().map(|(_, rows)| rows.to_vec()).collect()));
            self.served.set(self.served.get() + 1);
            let sealed = self.sealer.as_ref().map_or(0, |sealer| sealer.launches.borrow().iter().map(|(_, s)| s.len()).sum());
            self.rounds.borrow_mut().extend(sequences.iter().map(|(p, rows)| (p.len, rows.len(), sealed)));
            self.step(sequences)
        }
        /// Scoring appends commit every row.
        fn score_device(&self, sequences: &mut [(&mut Placed, &[u32])], _: &cuteafd_engine::prefix::RefPagePool)
            -> Result<Option<DeviceLogits>> {
            self.scored.set(self.scored.get() + 1);
            let sealed = self.sealer.as_ref().map_or(0, |sealer| sealer.launches.borrow().iter().map(|(_, s)| s.len()).sum());
            self.rounds.borrow_mut().extend(sequences.iter().map(|(p, rows)| (p.len, rows.len(), sealed)));
            let logits = self.step(sequences)?;
            for (placement, rows) in sequences.iter_mut() { placement.len += rows.len(); }
            Ok(logits)
        }
        fn verify_bucket_rows(&self, rows: usize, _: bool) -> usize { rows }
        fn verify_row_shape(&self, rows: usize, anchors: usize) -> usize {
            if !self.exact_row_graphs { return rows; }
            let shape = super::exact_row_shape(rows, anchors);
            self.hint_events.borrow_mut().push(HintEvent::Shape(rows, anchors, shape));
            shape
        }
        fn verify_attention_trace(&self, _: &[Vec<usize>], _: usize) -> crate::shared::speculation_trace::Deferred {
            crate::shared::speculation_trace::Deferred::new(|| serde_json::Value::Null)
        }
        fn prefill_draft(&self, _: &Placed, _: usize, _: &[u32], _: Option<u32>, _: &mut Draft) -> Result<()> { Ok(()) }
        /// Drafts the target's own greedy continuation, so every draft is accepted.
        fn draft(&self, sequences: &mut [DraftSeq<'_, Placed, Draft>], _: &mut DraftTiming, _: &mut TokenSelector<'_>)
            -> Result<Vec<Vec<u32>>> {
            self.hint_events.borrow_mut().push(HintEvent::Draft);
            Ok(sequences.iter().map(|seq| (0..seq.depth).map(|k| if self.poison.get().is_some_and(|(slot, from)| slot == seq.placement.slot && k >= from) {
                VOCAB as u32 + k as u32 } else { ((seq.placement.slot as usize + seq.placement.len + k + 1) % VOCAB) as u32 })
                .collect()).collect())
        }
        /// Sure of every token. Only a scored policy reads it.
        fn draft_head<'d>(&self, _: &'d Draft) -> Option<&'d [f32]> { Some(&[0.9; 3]) }
        /// Blocks of eight rows within the context.
        fn has_draft_block(&self, placement: &Placed) -> bool { placement.len + 8 <= self.geometry().max_context }
        fn accept(&self, verified: &mut [Verified<'_, Placed, Draft, ()>], _: bool) -> Result<()> {
            if self.exact_row_graphs {
                self.hint_events.borrow_mut().push(HintEvent::Commit(verified.iter()
                    .map(|v| (v.rows.to_vec(), v.kept)).collect()));
            }
            Ok(())
        }
        fn cancel(&self, placement: &Placed) -> Result<()> {
            self.hint_events.borrow_mut().push(HintEvent::Cancel(placement.slot));
            // Negative fixture slots inject independent cancellation failures.
            anyhow::ensure!(placement.slot >= 0, "cancel failed for slot {}", placement.slot);
            Ok(())
        }
        fn bms_sealer(&self) -> Option<&dyn BmsPageSealer> {
            self.sealer.as_ref().map(|sealer| sealer as &dyn BmsPageSealer)
        }
    }

    fn request(dir: &tempfile::TempDir, slot: i32, probe: Option<Arc<Probe>>)
        -> (Active<'static, Placed, Draft>, mpsc::UnboundedReceiver<Result<InferenceChunk, NativeFailure>>) {
        let (events, receive) = mpsc::unbounded_channel();
        let job = NativeRequest { ignore_eos: false, min_tokens: 0, prefill_timing: None, image_groups: Vec::new(), prefix_cache_source: Default::default(),
            finish_detail: Default::default(), literal_spans: Vec::new(), prompt: String::new(), constraint: None,
            images: Vec::new(), media: Vec::new(), audio: Vec::new(), max_tokens: 64, sampling: Default::default(),
            stop_token_ids: Vec::new(), events, usage: None, probe };
        let loop_abort = crate::shared::loop_abort::LoopAbortConfig { run: 0, copies: 8, fast_span: 0, fast_copies: 8 }
            .guard(job.finish_detail.clone(), 1);
        let lease = cuteafd_engine::reserve::KvReserve::new(
            cuteafd_engine::reserve::ReserveConfig::new(16_384, 0, -1, 1_000_000).unwrap(), 1)
            .lease(0, 64, 1, usize::MAX).unwrap();
        (Active { job, history: vec![1; 4], keyed_history: vec![1; 4], constraint: None,
            placement: Placed { len: 4, slot, pages: vec![0] }, draft: Draft, proposed: 0, accepted: 0, cycles: 0, turn: None, pending_prompt_capture: None,
            capacity: 256, lease, next: 1,
            output: Output::for_family("qwen4", dir.path()).unwrap(),
            generated: 0, started: Instant::now(), id: slot as u64,
            ticket: console::Ticket::new(slot as u64, 0, None), loop_abort, looped: false }, receive)
    }

    #[test]
    fn token_eos_retains_the_committed_turn_only_for_a_live_receiver() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        let head = Allocation::new(device, 4 * VOCAB * 4, Tag::workspace("test/head"))?;
        let engine = Engine { hint_events: RefCell::default(), exact_row_graphs: false, library: &library,
            head: head.buffer, stream: stream.raw, profile: RefCell::new([0.0; 2]), served: Cell::new(0),
            scored: Cell::new(0), packed: RefCell::default(), sealer: None, rounds: RefCell::default(),
            poison: Cell::new(None) };
        let geometry = engine.geometry();
        let family = Family::default();
        let mut cache = PrefixCache::<HostCopyEngine<'_>>::new(family.layout(), PrefixConfig {
            entries: 2, mark_slots: 0, keep_logits: true, min_tokens: 0 }, None)?;
        let mut selector = TokenSelector::new(&library, SelectPlacement::Host, VOCAB, 4)?;
        let dir = super::loop_abort_tests::byte_tokenizer();
        let (a, mut live) = request(&dir, 0, None);
        let (b, disconnected) = request(&dir, 1, None);
        let mut active = vec![a, b];
        for a in &mut active {
            let slot = a.placement.slot;
            a.placement = cache.admit_cold(&family, 4, 64, |pages| Placed { len: 4, slot, pages })?.placement;
            a.output = Output::TokenIds;
            a.job.stop_token_ids = vec![5 + slot as u32]; // fixture argmax at row five
            assert!(!a.emit(1)?);
        }
        drop(disconnected);
        let lanes = crate::shared::serve::lanes::LaneSet::default();
        let runtime = tokio::runtime::Builder::new_current_thread().build()?;
        let mut lane = DecodeLane { steps: 0, trace_round: 0, verify_s: 0.0, timing: DraftTiming::default(),
            stats: VerifyStats::new(geometry.decode_rows) };
        let (mut free, mut trace, mut accepted, mut policy) = (Vec::new(), None, AcceptedEvents::default(), None);
        let finished = runtime.block_on(lanes.run_one(|lease| decode_round(lease, &engine, &geometry,
            Drafts::None, &mut lane, &mut active, &mut policy, &mut selector,
            &mut cache, &family, &mut free, &mut trace, &mut accepted, Instant::now(), true)))?
            .context("fixture round failed")?;
        assert_eq!(finished, [true, true]);
        assert!(matches!(live.try_recv()?.unwrap(), InferenceChunk::Token { token_id: 1 }));
        assert!(matches!(live.try_recv()?.unwrap(), InferenceChunk::Token { token_id: 5 }));
        assert!(matches!(live.try_recv()?.unwrap(), InferenceChunk::Finish { finish_reason: InferenceFinishReason::Stop }));
        drop(live);
        assert!(active[1].turn.is_none());
        cache.note_unmarked_turn(UnmarkedTurn::StreamClosed, 0);
        assert_eq!(serde_json::to_value(cache.stats().turns_without_mark)?, serde_json::json!({"stream_closed": 1}));
        let a = &active[0];
        let logits = a.turn.as_ref().context("normal EOS lost its turn")?;
        assert_eq!(logits, &row(0, 5));
        let rows = &a.keyed_history[..a.placement.len()];
        assert_eq!(rows, &[1; 5]);
        assert!(cache.capture(&family, SnapshotKind::Turn, rows, &a.placement, After::from_logits(logits, true))?);
        for a in &active { cache.release(&family, &a.placement.pages)?; }
        let next = cache.admit(&family, &[1, 1, 1, 1, 1, 5, 3], 64, false, |pages| Placed { len: 0, slot: 0, pages })?;
        assert_eq!(next.resume, 5);
        cache.release(&family, &next.placement.pages)?;
        Ok(())
    }

    #[test]
    fn shared_start_waits_only_until_capture_or_cancellation() -> Result<()> {
        let dir = super::loop_abort_tests::byte_tokenizer();
        let mut queue = prefill_queue::<Placed, Draft>(DecodeShareArgs { decode_share: 0.2 })?;
        let (active, rx) = request(&dir, 0, None);
        let point = cuteafd_engine::prefix::SHARED_START_MIN_TOKENS;
        let tokens = active.history.repeat(point / 4 + 1);
        let mut sibling = tokens.clone();
        sibling[point] += 1;
        let keys = MediaKeys::new(&tokens, VOCAB as u32, &[])?;
        let plan = cuteafd_engine::prefix::plan_shared_points(0, tokens.len(), |_| 512, &[], Some(point),
            0, 64, Default::default(), &[]);
        queue.push(Prefill { job: active.job, constraint: None, tokens, keys, done: 0, resume: 0,
            plan, pending_points: Vec::new(), chunks: 0, failure: PrefillFailure::Local, placement: active.placement,
            capacity: active.capacity, lease: active.lease, seq: Draft,
            logits: None, first: None, prompt_row: None, started: Instant::now(), ahead: None,
            busy: 0.0, phases: [0.0; 2], id: 7, ticket: active.ticket });
        assert_eq!(shared_producer(&queue, &sibling, point, 0), Some(7));
        assert_eq!(shared_producer(&queue, &sibling, point, point), None);
        sibling[point - 1] += 1;
        assert_eq!(shared_producer(&queue, &sibling, point, 0), None);
        sibling[point - 1] -= 1;
        assert_eq!(shared_producer(&queue, &sibling[..point], point, 0), None);

        // One producer and a burst of five siblings at concurrency three.
        // Leave overflow in receive, and give a draining KV waiter priority.
        let mut receive = 1usize..6;
        let mut followers = Vec::new();
        loop {
            match poll_admission(AdmissionPoll::Empty, &mut followers, &queue, 0, 2, || None) {
                AdmissionPoll::Blocked => break,
                AdmissionPoll::Ready(_) => panic!("producer has not reached its capture"),
                AdmissionPoll::Empty => {
                    let producer = shared_producer(&queue, &sibling, point, 0).unwrap();
                    followers.push(Follower { producer, point, ready: receive.next().unwrap() });
                }
            }
        }
        assert_eq!(receive.len(), 3);
        assert!(matches!(poll_admission(AdmissionPoll::Ready(9), &mut followers, &queue, 1, 2, || panic!("KV first")),
            AdmissionPoll::Ready(9)));
        queue.iter_mut().next().unwrap().done = point;
        // A completed deferred capture precedes a ready follower even at capacity.
        assert!(matches!(poll_admission(AdmissionPoll::Empty, &mut followers, &queue, 1, 2, || Some(8)),
            AdmissionPoll::Ready(8)));
        assert!(matches!(poll_admission(AdmissionPoll::Empty, &mut followers, &queue, 0, 2, || None),
            AdmissionPoll::Ready(1)));
        // A matching producer is again live. Whether capture succeeded (warm
        // despite stale resume 0) or failed (cold), sibling 2 must not requeue.
        let p = queue.iter_mut().next().unwrap();
        p.id = 10;
        p.done = 0;
        assert_eq!(shared_producer(&queue, &sibling, point, 0), Some(10));
        assert!(matches!(poll_admission(AdmissionPoll::Empty, &mut followers, &queue, 0, 1, || None),
            AdmissionPoll::Ready(2)));
        assert!(followers.is_empty());
        assert_eq!(receive.next(), Some(3));
        // Deferred-capture waiters also count toward `remaining` (`#53988` `[NIT] 4`, OCR `#5593` #3):
        // when `followers.len() + deferred_waiters >= remaining`, polling stops cleanly (`Blocked`),
        // while `deferred_waiters < remaining` allows unrelated input to keep admitting non-HOL.
        assert!(matches!(
            poll_admission(AdmissionPoll::Empty, &mut followers, &queue, 1, 2, || None),
            AdmissionPoll::Empty
        ));
        assert!(matches!(
            poll_admission(AdmissionPoll::Empty, &mut followers, &queue, 2, 2, || None),
            AdmissionPoll::Blocked
        ));
        followers.push(Follower { producer: 10, point, ready: 99 });
        assert!(matches!(
            poll_admission(AdmissionPoll::Empty, &mut followers, &queue, 1, 2, || None),
            AdmissionPoll::Blocked
        ));
        followers.clear();
        queue.iter_mut().next().unwrap().id = 7;
        let mut waiting = vec![Follower { producer: 7, point, ready: 1 },
            Follower { producer: 8, point, ready: 2 }, Follower { producer: 7, point, ready: 3 }];
        assert_eq!(wake_follower(&mut waiting, &queue), Some(2));
        assert_eq!(wake_follower(&mut waiting, &queue), None);
        queue.iter_mut().next().unwrap().done = point;
        assert_eq!(wake_follower(&mut waiting, &queue), Some(1));
        assert_eq!(shared_producer(&queue, &sibling, point, 0), None);
        queue.iter_mut().next().unwrap().done = 0;
        drop(rx);
        assert_eq!(wake_follower(&mut waiting, &queue), Some(3));
        assert_eq!(shared_producer(&queue, &sibling, point, 0), None);
        Ok(())
    }

    #[test]
    fn packed_predictor_holds_only_the_marked_members_next_token() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let mut selector = TokenSelector::new(&library, SelectPlacement::Host, VOCAB, 4)?;
        let engine = Engine { hint_events: RefCell::default(), exact_row_graphs: false, library: &library, head: Default::default(), stream: std::ptr::null_mut(),
            profile: RefCell::new([0.0; 2]), served: Cell::new(0), scored: Cell::new(0), packed: RefCell::default(),
            sealer: None, rounds: RefCell::default(), poison: Cell::new(None) };
        let dir = super::loop_abort_tests::byte_tokenizer();
        engine.packed.replace(Some(Ok(vec![Ok(()), Ok(())])));
        let family = Family::default();
        let mut cache = PrefixCache::<HostCopyEngine<'_>>::new(family.layout(), PrefixConfig {
            entries: 2, mark_slots: 0, keep_logits: false, min_tokens: 0 }, None)?;
        let mut receivers = Vec::new();
        let mut group = Vec::new();
        let probes = [(); 2].map(|()| Probe::new(ProbeSpec::default()));
        for slot in 0..2 {
            let (active, rx) = request(&dir, slot, Some(probes[slot as usize].clone()));
            receivers.push(rx);
            let tokens = vec![1 + slot as u32; 72];
            let placement = cache.admit_cold(&family, 64, 64, |pages| Placed { pages, len: 0, slot })?.placement;
            let keys = MediaKeys::new(&tokens, VOCAB as u32, &[])?;
            let points = if slot == 0 { vec![(0, 64)] } else { vec![] };
            group.push(Prefill { job: active.job, constraint: None, tokens, keys, done: 0, resume: 0,
                plan: PointPlan { chunks: vec![64, 72], points }, pending_points: Vec::new(), chunks: 0, failure: PrefillFailure::Local,
                placement, capacity: active.capacity, lease: active.lease, seq: Draft,
                logits: None, first: None, prompt_row: None, started: Instant::now(), ahead: None,
                busy: 0.0, phases: [0.0; 2], id: slot as u64, ticket: active.ticket });
        }
        for outcome in prefill_group(&engine, &family, &mut cache, &mut selector, &mut group, true) {
            assert!(matches!(outcome?, Chunk::More));
        }
        // Both members' chunks of 64 rows ran as one step.
        assert!(probes.iter().all(|probe| probe.record().prefill_steps == [128]));
        assert_eq!(cache.peek(&group[0].tokens, true), 64);
        assert_eq!(cache.peek(&group[1].tokens, true), 0);
        assert_eq!(*engine.hint_events.borrow(), [
            HintEvent::Prefill(0, None), HintEvent::Prefill(1, Some(2)), HintEvent::Restore(0, 64, 1)]);
        Ok(())
    }

    #[test]
    fn closed_prefill_member_cannot_park_a_failed_outer_pass() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let mut selector = TokenSelector::new(&library, SelectPlacement::Host, VOCAB, 4)?;
        let engine = Engine { hint_events: RefCell::default(), exact_row_graphs: false, library: &library, head: Default::default(), stream: std::ptr::null_mut(),
            profile: RefCell::new([0.0; 2]), served: Cell::new(0), scored: Cell::new(0), packed: RefCell::default(),
            sealer: None, rounds: RefCell::default(), poison: Cell::new(None) };
        let dir = super::loop_abort_tests::byte_tokenizer();
        for (pass, failed) in [
            (Err(anyhow::anyhow!("head failure after target advance")), true),
            (Ok(vec![Ok(())]), true), // invalid backend cardinality
            (Ok(vec![Ok(()), Err(anyhow::anyhow!("local completion")), Ok(())]), false),
        ] {
            engine.packed.replace(Some(pass));
            let family = Family::default();
            let mut cache = PrefixCache::<HostCopyEngine<'_>>::new(family.layout(), PrefixConfig {
                entries: 2, mark_slots: 0, keep_logits: false, min_tokens: 0 }, None)?;
            let mut receivers = Vec::new();
            let mut group = Vec::new();
            for slot in 0..3 {
                let (active, rx) = request(&dir, slot, None);
                if slot != 0 { receivers.push(rx); }
                let tokens = vec![1 + slot as u32; 72];
                let placement = cache.admit_cold(&family, 64, 64, |pages| Placed { pages, len: 4, slot })?.placement;
                let keys = MediaKeys::new(&tokens, VOCAB as u32, &[])?;
                group.push(Prefill { job: active.job, constraint: None, tokens, keys, done: 4, resume: 4,
                    plan: PointPlan { chunks: vec![64], points: vec![] }, pending_points: Vec::new(), chunks: 0, failure: PrefillFailure::Local,
                    placement, capacity: active.capacity, lease: active.lease, seq: Draft,
                    logits: None, first: None, prompt_row: None, started: Instant::now(), ahead: None,
                    busy: 0.0, phases: [0.0; 2], id: slot as u64, ticket: active.ticket });
            }
            let outcomes = prefill_group(&engine, &family, &mut cache, &mut selector, &mut group, false);
            assert_eq!(group[0].placement.len, 64);
            let mut slots = Vec::new();
            if failed {
                assert!(outcomes.iter().all(Result::is_err));
                assert!(group.iter().all(|p| p.failure == PrefillFailure::FailedPass && p.done == p.resume));
            } else {
                // The backend produced no heads for these intermediate members.
                assert_eq!(group[0].failure, PrefillFailure::Cancelled);
                assert_eq!(group[0].done, 64);
                assert_eq!(group[1].failure, PrefillFailure::Local);
                assert!(outcomes[1].is_err());
                assert!(outcomes[2].is_ok());
            }
            let mut stepped = false;
            let mut next_deferred_id = 1;
            for (member, outcome) in group.iter_mut().zip(outcomes) {
                if let Err(error) = outcome {
                    member.retire(&family, &mut cache, None, &mut stepped, &mut next_deferred_id, &mut slots, "fixture", &error, || Ok(()))?;
                }
            }
            if failed {
                assert_eq!(cache.stats().parked, 0);
                assert_eq!(family.drains.get(), 3);
                assert_eq!(cache.pool().free(), 4);
                assert_eq!(slots, [0, 1, 2]);
            } else {
                assert_eq!(cache.stats().parked, 1);
                assert_eq!(slots, [0, 1]);
                assert_eq!(cache.pool().free(), 2); // parked member and running sibling
            }
        }
        Ok(())
    }

    /// #790: the scheduler's queue runs the prompt with the fewest rows left. A burst of four
    /// two-chunk prompts finishes one prompt at a time (not every first chunk, then every second),
    /// a one-chunk prompt that arrived last passes them, and a prompt whose client left goes first.
    /// Every chunk keeps its planned rows.
    #[test]
    fn scheduler_prefills_fewest_rows_left_first_with_unchanged_chunks() -> Result<()> {
        let dir = super::loop_abort_tests::byte_tokenizer();
        // One unbounded round: the order under test is priority, not the round's deadline.
        let mut queue = prefill_queue::<Placed, Draft>(DecodeShareArgs { decode_share: 0.2 })?.unbounded_rounds();
        let mut receivers = Vec::new();
        for (slot, (rows, chunks)) in std::iter::repeat_n((132, vec![68, 132]), 4).chain([(36, vec![36])]).enumerate() {
            let (active, rx) = request(&dir, slot as i32, None);
            // Slot 2's client is gone.
            if slot != 2 { receivers.push(rx); }
            let tokens = vec![1 + slot as u32; rows];
            let placement = Placed { pages: vec![], len: 4, slot: slot as i32 };
            let keys = MediaKeys::new(&tokens, VOCAB as u32, &[])?;
            queue.push(Prefill { job: active.job, constraint: None, tokens, keys, done: 4, resume: 4,
                plan: PointPlan { chunks, points: vec![] }, pending_points: Vec::new(), chunks: 0, failure: PrefillFailure::Local,
                placement, capacity: active.capacity, lease: active.lease, seq: Draft,
                logits: None, first: None, prompt_row: None, started: Instant::now(), ahead: None,
                busy: 0.0, phases: [0.0; 2], id: slot as u64, ticket: active.ticket });
        }
        let mut ran = Vec::new();
        let mut finished = Vec::new();
        while !queue.is_empty() {
            for (p, outcome) in round_packed(&mut queue, None, None, 8, false, &Default::default(), packed_chunk,
                |_, _| [0; 2], |group| {
                    assert_eq!(group.len(), 1, "no packed limits: every prompt runs alone");
                    let p = &mut group[0];
                    let end = p.plan.chunks[p.chunks];
                    ran.push((p.id, p.done..end));
                    p.done = end;
                    p.chunks += 1;
                    vec![Ok(if p.done == p.tokens.len() { Chunk::Done } else { Chunk::More })]
                }) {
                outcome?;
                finished.push(p.id);
            }
        }
        assert_eq!(finished, [2, 4, 0, 1, 3]);
        let mut expected = vec![(2, 4..68), (2, 68..132), (4, 4..36)];
        for id in [0, 1, 3] { expected.extend([(id, 4..68), (id, 68..132)]); }
        assert_eq!(ran, expected);
        Ok(())
    }

    #[test]
    fn qwen549_anchor_batch_precedes_draft_and_full_verify_hint() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        let head = Allocation::new(device, 4 * VOCAB * 4, Tag::workspace("test/head"))?;
        let engine = Engine { hint_events: RefCell::default(), exact_row_graphs: false, library: &library, head: head.buffer, stream: stream.raw,
            profile: RefCell::new([0.0; 2]), served: Cell::new(0), scored: Cell::new(0), packed: RefCell::default(),
            sealer: None, rounds: RefCell::default(), poison: Cell::new(None) };
        let geometry = engine.geometry();
        let family = Family::default();
        let mut cache = PrefixCache::<HostCopyEngine<'_>>::new(family.layout(), PrefixConfig {
            entries: 0, mark_slots: 0, keep_logits: false, min_tokens: 0 }, None)?;
        let mut selector = TokenSelector::new(&library, SelectPlacement::Host, VOCAB, 4)?;
        let dir = super::loop_abort_tests::byte_tokenizer();
        let (mut a, _rx_a) = request(&dir, 0, None);
        let (mut b, _rx_b) = request(&dir, 1, None);
        // The committed tokens and the already-emitted anchor are distinct.
        a.history = vec![2, 3, 4, 5, a.next];
        b.history = vec![3, 4, 5, 6, b.next];
        let prefixes = [a.history[..4].to_vec(), b.history[..4].to_vec()];
        let mut active = vec![a, b];
        let mut policy = Some(Policy::new(DraftLength { draft_length: Some(3), ..Default::default() }, 3,
            cuteafd_core::HeadScore::None));
        let lanes = crate::shared::serve::lanes::LaneSet::default();
        let runtime = tokio::runtime::Builder::new_current_thread().build()?;
        let mut lane = DecodeLane { steps: 0, trace_round: 0, verify_s: 0.0, timing: DraftTiming::default(),
            stats: VerifyStats::new(geometry.decode_rows) };
        let (mut free, mut trace, mut accepted) = (Vec::new(), None, AcceptedEvents::default());
        // The live schedule passes true only after reserve.round admits/resumes a member.
        let finished = runtime.block_on(lanes.run_one(|lease| decode_round(lease, &engine, &geometry,
            Drafts::Neural { depth: 3 }, &mut lane, &mut active, &mut policy, &mut selector,
            &mut cache, &family, &mut free, &mut trace, &mut accepted, Instant::now(), true)))?
            .context("fixture round failed")?;
        assert_eq!(finished, [false, false]);
        let events = engine.hint_events.take();
        let [HintEvent::Hint(anchors), HintEvent::Draft, HintEvent::Hint(full), HintEvent::Verify(verify), HintEvent::Hint(next)] = events.as_slice()
            else { panic!("expected admission -> draft -> verify hints -> verify -> next: {events:?}") };
        assert_eq!(anchors, &prefixes.iter().map(|p| (p.clone(), vec![1])).collect::<Vec<_>>());
        assert!(verify.iter().any(|rows| rows.len() > 1));
        assert_eq!(full, &prefixes.iter().cloned().zip(verify.iter().cloned()).collect::<Vec<_>>());
        assert_eq!(next, &active.iter().map(|a| (a.history[..a.history.len()-1].to_vec(), vec![a.next])).collect::<Vec<_>>());
        Ok(())
    }

    /// Four rows for two requests leave one block. The first request has room for six more tokens but is
    /// past the drafter's last block: the second one drafts in every round.
    #[test]
    fn a_request_without_a_draft_block_leaves_its_turn_to_the_other() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        let head = Allocation::new(device, 4 * VOCAB * 4, Tag::workspace("test/head"))?;
        let engine = Engine { hint_events: RefCell::default(), exact_row_graphs: false, library: &library, head: head.buffer, stream: stream.raw,
            profile: RefCell::new([0.0; 2]), served: Cell::new(0), scored: Cell::new(0), packed: RefCell::default(),
            sealer: None, rounds: RefCell::default(), poison: Cell::new(None) };
        let geometry = engine.geometry();
        let family = Family::default();
        let mut cache = PrefixCache::<HostCopyEngine<'_>>::new(family.layout(), PrefixConfig {
            entries: 0, mark_slots: 0, keep_logits: false, min_tokens: 0 }, None)?;
        let mut selector = TokenSelector::new(&library, SelectPlacement::Host, VOCAB, 4)?;
        let dir = super::loop_abort_tests::byte_tokenizer();
        let (mut last, _rx_a) = request(&dir, 0, None);
        let (mut roomy, _rx_b) = request(&dir, 1, None);
        (last.placement.len, last.placement.pages) = (249, (0..16).collect());
        // No token repeats at the end of the histories, so nothing is copied from them.
        last.history = vec![last.next; 1];
        roomy.history = vec![2, 3, 4, 5, roomy.next];
        assert!(!engine.has_draft_block(&last.placement) && engine.has_draft_block(&roomy.placement));
        let mut active = vec![last, roomy];
        let mut policy = Some(Policy::new(DraftLength::default(), 3, cuteafd_core::HeadScore::Probability));
        let lanes = crate::shared::serve::lanes::LaneSet::default();
        let runtime = tokio::runtime::Builder::new_current_thread().build()?;
        let mut lane = DecodeLane { steps: 0, trace_round: 0, verify_s: 0.0, timing: DraftTiming::default(),
            stats: VerifyStats::new(geometry.decode_rows) };
        let (mut free, mut trace, mut accepted) = (Vec::new(), None, AcceptedEvents::default());
        for round in 0..2 {
            let finished = runtime.block_on(lanes.run_one(|lease| decode_round(lease, &engine, &geometry,
                Drafts::Neural { depth: 3 }, &mut lane, &mut active, &mut policy, &mut selector,
                &mut cache, &family, &mut free, &mut trace, &mut accepted, Instant::now(), false)))?
                .context("fixture round failed")?;
            assert_eq!(finished, [false, false]);
            let events = engine.hint_events.take();
            let rows = events.iter().find_map(|event| match event {
                HintEvent::Verify(rows) => Some(rows.iter().map(Vec::len).collect::<Vec<_>>()), _ => None }).context("no verify")?;
            assert_eq!((rows[0], rows[1] > 1), (1, true), "round {round}: {events:?}");
        }
        Ok(())
    }

    /// The existing decode fixture drives the real scheduler with Qwen4's
    /// exact-row shape hook. Two fixed four-draft requests (within a native
    /// seven-draft block) form ten rows, so two suffix rows must be dropped.
    #[test]
    fn qwen549_exact_row_trim_precedes_verify_hint_and_preserves_next_anchors() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        let head = Allocation::new(device, 64 * VOCAB * 4, Tag::workspace("test/head"))?;
        let engine = Engine { hint_events: RefCell::default(), exact_row_graphs: true, library: &library,
            head: head.buffer, stream: stream.raw, profile: RefCell::new([0.0; 2]), served: Cell::new(0),
            scored: Cell::new(0), packed: RefCell::default(), sealer: None, rounds: RefCell::default(),
            poison: Cell::new(None) };
        let geometry = engine.geometry();
        let family = Family::default();
        let mut cache = PrefixCache::<HostCopyEngine<'_>>::new(family.layout(), PrefixConfig {
            entries: 0, mark_slots: 0, keep_logits: false, min_tokens: 0 }, None)?;
        let mut selector = TokenSelector::new(&library, SelectPlacement::Host, VOCAB, geometry.decode_rows)?;
        let dir = super::loop_abort_tests::byte_tokenizer();
        let (mut a, _rx_a) = request(&dir, 0, None);
        let (mut b, _rx_b) = request(&dir, 1, None);
        // Distinct, consistent histories and emitted anchors. The fixture's
        // draft and target generate successive tokens modulo VOCAB.
        a.history = vec![0, 1, 2, 3, 4];
        b.history = vec![1, 2, 3, 4, 5];
        a.keyed_history = a.history.clone();
        b.keyed_history = b.history.clone();
        a.next = 4;
        b.next = 5;
        a.generated = 1;
        b.generated = 1;
        let mut active = vec![a, b];
        let mut policy = Some(Policy::new(DraftLength { draft_length: Some(4), ..Default::default() }, 7,
            cuteafd_core::HeadScore::None));
        let lanes = crate::shared::serve::lanes::LaneSet::default();
        let runtime = tokio::runtime::Builder::new_current_thread().build()?;
        let mut lane = DecodeLane { steps: 0, trace_round: 0, verify_s: 0.0, timing: DraftTiming::default(),
            stats: VerifyStats::new(geometry.decode_rows) };
        let (mut free, mut trace, mut accepted) = (Vec::new(), None, AcceptedEvents::default());
        let finished = runtime.block_on(lanes.run_one(|lease| decode_round(lease, &engine, &geometry,
            Drafts::Neural { depth: 4 }, &mut lane, &mut active, &mut policy, &mut selector,
            &mut cache, &family, &mut free, &mut trace, &mut accepted, Instant::now(), true)))?
            .context("fixture round failed")?;
        assert_eq!(finished, [false, false]);
        let events = engine.hint_events.take();
        let [HintEvent::Hint(admission), HintEvent::Draft, HintEvent::Shape(10, 2, 8),
            HintEvent::Hint(full), HintEvent::Verify(verify), HintEvent::Hint(next),
            HintEvent::Commit(committed)] = events.as_slice()
            else { panic!("expected admission -> draft -> trim shape -> trimmed hints -> verify -> next -> commit: {events:?}") };
        // The original anchors and nonduplicated prefixes are still present.
        assert_eq!(admission, &[(vec![0, 1, 2, 3], vec![4]), (vec![1, 2, 3, 4], vec![5])]);
        assert_eq!(verify, &[vec![4, 5, 6, 7], vec![5, 6, 7, 0]]);
        assert_eq!(full, &admission.iter().zip(verify).map(|((prefix, _), rows)|
            (prefix.clone(), rows.clone())).collect::<Vec<_>>());
        // No trimmed suffix may be counted as proposed/accepted. Each target
        // emitted four tokens, leaving a bonus anchor after its kept rows.
        assert_eq!(committed, &[(verify[0].clone(), Some((4, 0))), (verify[1].clone(), Some((4, 1)))]);
        assert_eq!(active.iter().map(|a| (a.placement.len(), a.proposed, a.accepted, a.generated, a.next)).collect::<Vec<_>>(),
            [(8, 3, 3, 5, 0), (8, 3, 3, 5, 1)]);
        assert_eq!(next, &[(vec![0, 1, 2, 3, 4, 5, 6, 7], vec![0]),
            (vec![1, 2, 3, 4, 5, 6, 7, 0], vec![1])]);
        Ok(())
    }

    #[test]
    #[cfg_attr(debug_assertions, should_panic)]
    fn qwen549_wrong_anchor_is_never_hashed() {
        // Debug builds expose the violated internal invariant; release builds
        // skip the advisory hint and leave the actual demand verify untouched.
        assert!(decode_hint(&[1, 2], &[3, 4]).is_none());
    }

    #[test]
    fn qwen549_trim_preserves_all_anchors_and_prefixes() {
        let members: &[(&[u32], &[u32])] = &[(&[7], &[1, 2, 3]), (&[8], &[]), (&[9], &[4, 5, 6])];
        for cap in 0..=6 {
            let trimmed = bounded_hint_members(members, cap);
            assert_eq!(trimmed.iter().map(|(_, rows)| rows.len()).sum::<usize>(), cap);
            assert_eq!(trimmed.len(), cap.min(2));
            if cap >= 2 {
                assert_eq!(trimmed[0].0, &[7]);
                assert_eq!(trimmed[1].0, &[9]);
                assert_eq!((trimmed[0].1[0], trimmed[1].1[0]), (1, 4));
            }
            if cap == 3 { assert_eq!(trimmed[0].1, &[1, 2]); assert_eq!(trimmed[1].1, &[4]); }
        }
        // 128 anchors / 256 candidates: every anchor must survive a one-batch hint.
        let members = vec![(&[7][..], &[1, 2][..]); 128];
        assert!(bounded_hint_members(&members, 128).iter().all(|(_, rows)| *rows == [1]));
        assert_eq!(bounded_hint_members(&members, 128).len(), 128);
    }

    #[test]
    fn probed_decode_selects_the_served_step_and_records_its_rows() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        let head = Allocation::new(device, 4 * VOCAB * 4, Tag::workspace("test/head"))?;
        let engine = Engine { hint_events: RefCell::default(), exact_row_graphs: false, library: &library, head: head.buffer, stream: stream.raw,
            profile: RefCell::new([0.0; 2]), served: Cell::new(0), scored: Cell::new(0), packed: RefCell::default(),
            sealer: None, rounds: RefCell::default(), poison: Cell::new(None) };
        let dir = super::loop_abort_tests::byte_tokenizer();
        let geometry = engine.geometry();
        let family = Family::default();
        let mut cache = PrefixCache::<HostCopyEngine<'_>>::new(family.layout(), PrefixConfig {
            entries: 0, mark_slots: 0, keep_logits: false, min_tokens: 0 }, None)?;
        let mut selector = TokenSelector::new(&library, SelectPlacement::Host, VOCAB, 4)?;
        let steps = 3;
        // Solo unprobed, then probed batched with two unprobed peers, then solo probed.
        let mut records = Vec::new();
        let mut generated = Vec::new();
        for (probed, slots) in [(None, &[0, 1, 2][..]), (Some(1), &[0, 1, 2][..]), (Some(0), &[1][..])] {
            let probe = Probe::new(ProbeSpec { record_rows: steps, top_k: 2, ..ProbeSpec::default() });
            let mut receivers = Vec::new();
            let mut active = slots.iter().enumerate().map(|(i, &slot)| {
                let (active, receive) = request(&dir, slot, (probed == Some(i)).then(|| probe.clone()));
                receivers.push(receive);
                active
            }).collect::<Vec<_>>();
            let (served, scored) = (engine.served.get(), engine.scored.get());
            let lanes = crate::shared::serve::lanes::LaneSet::default();
            let runtime = tokio::runtime::Builder::new_current_thread().build()?;
            let mut lane = DecodeLane { steps: 0, trace_round: 0, verify_s: 0.0, timing: DraftTiming::default(),
                stats: VerifyStats::new(geometry.decode_rows) };
            let (mut policy, mut free, mut trace, mut accepted) = (None, Vec::new(), None, AcceptedEvents::default());
            for _ in 0..steps {
                let finished = runtime.block_on(lanes.run_one(|lease| decode_round(lease, &engine, &geometry,
                    Drafts::None, &mut lane, &mut active, &mut policy, &mut selector,
                    &mut cache, &family, &mut free, &mut trace, &mut accepted, Instant::now(), false)))?
                    .context("decode round failed")?;
                assert!(finished.iter().all(|&done| !done));
            }
            assert_eq!(engine.served.get() - served, steps, "every round is one served step");
            assert_eq!(engine.scored.get(), scored, "a probe never routes decode to the scoring path");
            generated.push(active.iter().map(|a| (a.placement.slot, a.history[4..].to_vec())).collect::<Vec<_>>());
            if probed.is_some() { records.push((slots[probed.unwrap()], probe.record())); }
        }
        // Probing changes no request's tokens: probed and unprobed batches agree slot for slot.
        assert_eq!(generated[0], generated[1]);
        assert_eq!(generated[2][0], generated[0][1]);
        for (slot, record) in records {
            assert_eq!(record.rows.len(), steps);
            for (k, recorded) in record.rows.iter().enumerate() {
                // The probe hashes the row the served step wrote for this request
                // (positions 5.. after a 4-token prompt), just as in scoring.
                let expected = cuteafd_api::openai::probe::summarize(4 + k, &row(slot, 4 + k + 1), 2, &[]);
                assert_eq!((recorded.position, &recorded.hash, recorded.argmax),
                    (expected.position, &expected.hash, expected.argmax));
            }
        }
        Ok(())
    }

    #[test]
    fn verified_tail_stops_before_committing_the_last_reserved_row() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        let head = Allocation::new(device, 4 * VOCAB * 4, Tag::workspace("test/head"))?;
        let dir = super::loop_abort_tests::byte_tokenizer();
        let engine = Engine { hint_events: RefCell::default(), exact_row_graphs: false, library: &library, head: head.buffer, stream: stream.raw,
            profile: RefCell::new([0.0; 2]), served: Cell::new(0), scored: Cell::new(0), packed: RefCell::default(),
            sealer: None, rounds: RefCell::default(), poison: Cell::new(None) };
        let geometry = engine.geometry();
        let family = Family::default();
        let mut cache = PrefixCache::<HostCopyEngine<'_>>::new(family.layout(), PrefixConfig {
            entries: 0, mark_slots: 0, keep_logits: false, min_tokens: 0 }, None)?;
        let mut selector = TokenSelector::new(&library, SelectPlacement::Host, VOCAB, 4)?;
        let (mut request, _receive) = request(&dir, 0, None);
        // Four legal verify rows, but the last position is reserved for output.
        request.capacity = request.placement.len + 4;
        let mut active = vec![request];
        let mut policy = Some(Policy::new(DraftLength { draft_length: Some(3), ..Default::default() }, 3,
            cuteafd_core::HeadScore::None));
        let lanes = crate::shared::serve::lanes::LaneSet::default();
        let runtime = tokio::runtime::Builder::new_current_thread().build()?;
        let mut lane = DecodeLane { steps: 0, trace_round: 0, verify_s: 0.0, timing: DraftTiming::default(),
            stats: VerifyStats::new(geometry.decode_rows) };
        let (mut free, mut trace, mut accepted) = (Vec::new(), None, AcceptedEvents::default());
        let finished = runtime.block_on(lanes.run_one(|lease| decode_round(lease, &engine, &geometry,
            Drafts::Neural { depth: 3 }, &mut lane, &mut active, &mut policy, &mut selector,
            &mut cache, &family, &mut free, &mut trace, &mut accepted, Instant::now(), false)))?
            .context("decode round failed")?;
        assert_eq!(finished, [true]);
        assert_eq!(engine.rounds.take(), [(4, 4, 0)]);
        assert_eq!(active[0].placement.len, active[0].capacity - 1);
        assert_eq!(active[0].generated, 3);
        Ok(())
    }

    /// #492: a drafter that proposes ids outside the vocabulary (a NaN draft row) costs
    /// its sequence the invalid tail of that proposal only. The round still serves, the
    /// scheduler keeps running, and the generated tokens are the clean run's.
    #[test]
    fn invalid_draft_ids_truncate_the_proposal_and_never_stop_the_round() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        let head = Allocation::new(device, 4 * VOCAB * 4, Tag::workspace("test/head"))?;
        let dir = super::loop_abort_tests::byte_tokenizer();
        let mut generated = Vec::new();
        for poison in [None, Some((0, 1))] {
            let engine = Engine { hint_events: RefCell::default(), exact_row_graphs: false, library: &library, head: head.buffer, stream: stream.raw,
                profile: RefCell::new([0.0; 2]), served: Cell::new(0), scored: Cell::new(0), packed: RefCell::default(),
                sealer: None, rounds: RefCell::default(), poison: Cell::new(poison) };
            let geometry = engine.geometry();
            let family = Family::default();
            let mut cache = PrefixCache::<HostCopyEngine<'_>>::new(family.layout(), PrefixConfig {
                entries: 0, mark_slots: 0, keep_logits: false, min_tokens: 0 }, None)?;
            let mut selector = TokenSelector::new(&library, SelectPlacement::Host, VOCAB, 4)?;
            let (mut request, mut receive) = request(&dir, 0, None);
            request.job.max_tokens = 40;
            let mut active = vec![request];
            let mut policy = Some(Policy::new(DraftLength { draft_length: Some(3), ..Default::default() }, 3,
                cuteafd_core::HeadScore::None));
            let lanes = crate::shared::serve::lanes::LaneSet::default();
            let runtime = tokio::runtime::Builder::new_current_thread().build()?;
            let mut lane = DecodeLane { steps: 0, trace_round: 0, verify_s: 0.0, timing: DraftTiming::default(),
                stats: VerifyStats::new(geometry.decode_rows) };
            let (mut free, mut trace, mut accepted) = (Vec::new(), None, AcceptedEvents::default());
            for _ in 0..100 {
                let finished = runtime.block_on(lanes.run_one(|lease| decode_round(lease, &engine, &geometry,
                    Drafts::Neural { depth: 3 }, &mut lane, &mut active, &mut policy, &mut selector,
                    &mut cache, &family, &mut free, &mut trace, &mut accepted, Instant::now(), false)))?
                    .context("an invalid proposal must not fail the round")?;
                if finished[0] { break; }
            }
            assert_eq!(active[0].generated, 40);
            while let Ok(event) = receive.try_recv() { assert!(event.is_ok(), "no request failure"); }
            let rounds = engine.rounds.take();
            match poison {
                None => assert!(rounds.iter().any(|&(_, rows, _)| rows == 4), "clean rounds speculate"),
                // The anchor and the one valid draft before the bad id.
                Some(_) => assert!(rounds.iter().all(|&(_, rows, _)| rows <= 2) && rounds.iter().any(|&(_, rows, _)| rows == 2)),
            }
            generated.push(active[0].history.clone());
        }
        assert_eq!(generated[0], generated[1], "truncation changes rounds, never tokens");
        Ok(())
    }

    /// #492 (review #1421): an anchor-only sequence (its first drafted id is invalid) ahead of a
    /// speculating peer in the same batch. Each sequence's rows keep their offsets: the poisoned
    /// one verifies its anchor alone, the peer still verifies drafts, and both generate the
    /// tokens of the clean run.
    #[test]
    fn an_anchor_only_sequence_beside_a_speculating_peer_keeps_both_outputs() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        let head = Allocation::new(device, 4 * VOCAB * 4, Tag::workspace("test/head"))?;
        let dir = super::loop_abort_tests::byte_tokenizer();
        let mut outputs = Vec::new();
        for poison in [None, Some((0, 0))] {
            let engine = Engine { hint_events: RefCell::default(), exact_row_graphs: false, library: &library, head: head.buffer, stream: stream.raw,
                profile: RefCell::new([0.0; 2]), served: Cell::new(0), scored: Cell::new(0), packed: RefCell::default(),
                sealer: None, rounds: RefCell::default(), poison: Cell::new(poison) };
            let geometry = engine.geometry();
            let family = Family::default();
            let mut cache = PrefixCache::<HostCopyEngine<'_>>::new(family.layout(), PrefixConfig {
                entries: 0, mark_slots: 0, keep_logits: false, min_tokens: 0 }, None)?;
            let mut selector = TokenSelector::new(&library, SelectPlacement::Host, VOCAB, 4)?;
            let mut active = Vec::new();
            let mut receivers = Vec::new();
            for slot in [0, 1] {
                let (mut request, receive) = request(&dir, slot, None);
                request.job.max_tokens = 40;
                active.push(request);
                receivers.push(receive);
            }
            let mut policy = Some(Policy::new(DraftLength { draft_length: Some(3), ..Default::default() }, 3,
                cuteafd_core::HeadScore::None));
            let lanes = crate::shared::serve::lanes::LaneSet::default();
            let runtime = tokio::runtime::Builder::new_current_thread().build()?;
            let mut lane = DecodeLane { steps: 0, trace_round: 0, verify_s: 0.0, timing: DraftTiming::default(),
                stats: VerifyStats::new(geometry.decode_rows) };
            let (mut free, mut trace, mut accepted) = (Vec::new(), None, AcceptedEvents::default());
            let mut rows: std::collections::BTreeMap<i32, Vec<usize>> = Default::default();
            let mut histories = std::collections::BTreeMap::new();
            for _ in 0..200 {
                if active.is_empty() { break; }
                let slots: Vec<i32> = active.iter().map(|a| a.placement.slot).collect();
                let finished = runtime.block_on(lanes.run_one(|lease| decode_round(lease, &engine, &geometry,
                    Drafts::Neural { depth: 3 }, &mut lane, &mut active, &mut policy, &mut selector,
                    &mut cache, &family, &mut free, &mut trace, &mut accepted, Instant::now(), false)))?
                    .context("an invalid proposal must not fail the round")?;
                let rounds = engine.rounds.take();
                assert_eq!(rounds.len(), slots.len(), "one verify sequence per active request, in order");
                for (slot, &(_, count, _)) in slots.iter().zip(&rounds) { rows.entry(*slot).or_default().push(count); }
                for index in (0..active.len()).rev() {
                    if finished[index] {
                        let done = active.remove(index);
                        assert_eq!(done.generated, 40);
                        histories.insert(done.placement.slot, done.history.clone());
                    }
                }
            }
            assert!(active.is_empty(), "both requests finish");
            for receive in &mut receivers {
                while let Ok(event) = receive.try_recv() { assert!(event.is_ok(), "no request failure"); }
            }
            if poison.is_some() {
                assert!(rows[&0].iter().all(|&count| count == 1), "the poisoned sequence verifies its anchor only");
            }
            assert!(rows[&1].iter().any(|&count| count > 1), "the peer still speculates");
            outputs.push(histories);
        }
        assert_eq!(outputs[0], outputs[1], "an anchor-only neighbour changes no tokens");
        Ok(())
    }

    /// RFC #402 C4/C5 through the shared round: over BMS pages every verify window ends in its
    /// anchor's page and sees the pages below it sealed, and each completed page is sealed once,
    /// at the commit that completed it. Without BMS pages nothing seals and windows cross page
    /// ends; the generated tokens are the same either way.
    #[test]
    fn bms_verify_windows_end_in_their_page_and_commits_seal_once() -> Result<()> {
        use crate::shared::bms_seal::{BmsSeal, RecordingSealer, SealSite};
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        let head = Allocation::new(device, 4 * VOCAB * 4, Tag::workspace("test/head"))?;
        let dir = super::loop_abort_tests::byte_tokenizer();
        let mut generated = Vec::new();
        for bms in [false, true] {
            let engine = Engine { hint_events: RefCell::default(), exact_row_graphs: false, library: &library, head: head.buffer, stream: stream.raw,
                profile: RefCell::new([0.0; 2]), served: Cell::new(0), scored: Cell::new(0), packed: RefCell::default(),
                sealer: bms.then(RecordingSealer::default), rounds: RefCell::default(), poison: Cell::new(None) };
            let geometry = engine.geometry();
            let family = Family::default();
            let mut cache = PrefixCache::<HostCopyEngine<'_>>::new(family.layout(), PrefixConfig {
                entries: 0, mark_slots: 0, keep_logits: false, min_tokens: 0 }, None)?;
            let mut selector = TokenSelector::new(&library, SelectPlacement::Host, VOCAB, 4)?;
            let (mut request, _receive) = request(&dir, 0, None);
            // Four-row rounds from position 5 reach page ends mid-window.
            request.job.max_tokens = 150;
            request.placement = Placed { len: 5, slot: 0, pages: vec![10, 11, 12, 13] };
            request.history.push(1);
            let mut active = vec![request];
            let mut policy = Some(Policy::new(DraftLength { draft_length: Some(3), ..Default::default() }, 3,
                cuteafd_core::HeadScore::None));
            let lanes = crate::shared::serve::lanes::LaneSet::default();
            let runtime = tokio::runtime::Builder::new_current_thread().build()?;
            let mut lane = DecodeLane { steps: 0, trace_round: 0, verify_s: 0.0, timing: DraftTiming::default(),
                stats: VerifyStats::new(geometry.decode_rows) };
            let (mut free, mut trace, mut accepted) = (Vec::new(), None, AcceptedEvents::default());
            for _ in 0..200 {
                let finished = runtime.block_on(lanes.run_one(|lease| decode_round(lease, &engine, &geometry,
                    Drafts::Neural { depth: 3 }, &mut lane, &mut active, &mut policy, &mut selector,
                    &mut cache, &family, &mut free, &mut trace, &mut accepted, Instant::now(), false)))?
                    .context("decode round failed")?;
                if finished[0] { break; }
            }
            assert_eq!(active[0].placement.len, 5 + 150);
            let rounds = engine.rounds.take();
            assert!(rounds.iter().any(|&(_, rows, _)| rows == 4), "rounds speculate");
            let crossing = rounds.iter().filter(|&&(start, rows, _)| (start + rows - 1) / 64 != start / 64).count();
            match &engine.sealer {
                Some(sealer) => {
                    assert_eq!(crossing, 0, "no window crosses a page end");
                    // A round's rows see every page below their own sealed and their own open.
                    for &(start, _, sealed) in &rounds { assert_eq!(sealed, start / 64, "round at {start}"); }
                    assert_eq!(sealer.launches.take(), [(SealSite::Commit, vec![BmsSeal { slot: 0, unit: 10, row: 0, start: -1 }]),
                        (SealSite::Commit, vec![BmsSeal { slot: 0, unit: 11, row: 0, start: -1 }])]);
                }
                None => assert!(crossing > 0, "unclamped windows cross page ends"),
            }
            generated.push(active[0].history.clone());
        }
        assert_eq!(generated[0], generated[1], "the clamp changes rounds, never tokens");
        Ok(())
    }

    /// A cold replay's decode chunk over BMS pages runs one append per page piece and seals
    /// between them: a prefill ending at 63, then a 2-row chunk, appends row 63, seals page 0,
    /// then appends row 64. Without BMS pages the chunk is one append and seals nothing; the
    /// replay keeps the chunk's last logit row either way.
    #[test]
    fn bms_scoring_appends_seal_at_each_page_end() -> Result<()> {
        use crate::shared::bms_seal::{BmsSeal, RecordingSealer, SealSite};
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        let head = Allocation::new(device, 16 * VOCAB * 4, Tag::workspace("test/head"))?;
        let family = Family::default();
        let cache = PrefixCache::<HostCopyEngine<'_>>::new(family.layout(), PrefixConfig {
            entries: 0, mark_slots: 0, keep_logits: false, min_tokens: 0 }, None)?;
        for bms in [false, true] {
            let engine = Engine { hint_events: RefCell::default(), exact_row_graphs: false, library: &library, head: head.buffer, stream: stream.raw,
                profile: RefCell::new([0.0; 2]), served: Cell::new(0), scored: Cell::new(0), packed: RefCell::default(),
                sealer: bms.then(RecordingSealer::default), rounds: RefCell::default(), poison: Cell::new(None) };
            for (start, rows, appends) in [(63, 2, vec![(63, 1, 0), (64, 1, 1)]), (120, 10, vec![(120, 8, 0), (128, 2, 1)]),
                (10, 4, vec![(10, 4, 0)])] {
                let mut placement = Placed { len: start, slot: 3, pages: vec![40, 41, 42] };
                let logits = score_appended(&engine, &mut placement, &[7; 16][..rows], cache.pool())?.context("logits")?;
                assert_eq!(placement.len, start + rows);
                let last = if bms { appends.last().unwrap().1 } else { rows };
                assert_eq!(logits.rows, last, "the last append holds the chunk's last row");
                let rounds = engine.rounds.take();
                let launches = engine.sealer.as_ref().map(|sealer| sealer.launches.take());
                if bms {
                    assert_eq!(rounds, appends, "{start}+{rows}");
                    // The page the chunk completes (its last page end), sealed once before the
                    // next piece.
                    let expected = if appends.len() > 1 {
                        let page = (start + rows) / 64 - 1;
                        vec![(SealSite::Commit, vec![BmsSeal { slot: 3, unit: 40 + page as u32, row: 0, start: -1 }])]
                    } else { Vec::new() };
                    assert_eq!(launches, Some(expected), "{start}+{rows}");
                } else {
                    assert_eq!(rounds, [(start, rows, 0)], "one append without BMS pages");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn abort_cancels_every_verified_member_in_order_and_returns_first_error() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let engine = Engine { hint_events: RefCell::default(), exact_row_graphs: false, library: &library,
            head: Default::default(), stream: std::ptr::null_mut(), profile: RefCell::new([0.0; 2]),
            served: Cell::new(0), scored: Cell::new(0), packed: RefCell::default(), sealer: None,
            rounds: RefCell::default(), poison: Cell::new(None) };
        let slots = [-2, 1, -1, 0];
        let mut members = slots.map(|slot| (Placed { slot, ..Default::default() }, Draft));
        let verified = members.iter_mut().enumerate().map(|(first_row, (placement, seq))| Verified {
            placement, seq, start: 0, history: (), rows: &[1], first_row, kept: None, finished: true, neural: true,
        }).collect();
        let mut accept = Accept { engine: &engine, verified, spec: true, page_rows: 64 };
        let error = accept.abort_and_drain().unwrap_err();
        assert_eq!(engine.hint_events.take(), slots.map(HintEvent::Cancel));
        assert_eq!(error.to_string(), "cancel failed for slot -2");
        Ok(())
    }

    /// The lane commit seals on the kept length only: verify rows written past a page end and
    /// then rejected seal nothing, and a member with nothing kept seals nothing.
    #[test]
    fn bms_commit_seals_only_kept_rows() -> Result<()> {
        use crate::shared::bms_seal::{BmsSeal, RecordingSealer, SealSite};
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let engine = Engine { hint_events: RefCell::default(), exact_row_graphs: false, library: &library, head: Default::default(), stream: std::ptr::null_mut(),
            profile: RefCell::new([0.0; 2]), served: Cell::new(0), scored: Cell::new(0), packed: RefCell::default(),
            sealer: Some(RecordingSealer::default()), rounds: RefCell::default(), poison: Cell::new(None) };
        let rows = [1u32; 8];
        // (start, length the placement was left at, kept): a verify of 60..68 rejected after
        // three rows; a poisoned member at 62..70; a member at 63 whose one kept row fills page 0.
        let mut members = [(60, 68, Some((3, 1))), (62, 70, None), (63, 64, Some((1, 1)))]
            .map(|(start, len, kept)| (Placed { len, slot: start as i32, pages: vec![20 + start as u32, 90] }, Draft, start, kept));
        let verified = members.iter_mut().map(|(placement, seq, start, kept)| Verified { placement, seq, start: *start,
            history: (), rows: &rows, first_row: 0, kept: *kept, finished: kept.is_none(), neural: true }).collect();
        let mut accept = Accept { engine: &engine, verified, spec: true, page_rows: 64 };
        accept.begin()?;
        assert_eq!(engine.sealer.as_ref().unwrap().launches.take(),
            [(SealSite::Commit, vec![BmsSeal { slot: 63, unit: 83, row: 0, start: -1 }])]);
        Ok(())
    }

    /// Real scheduler rounds (`decode_round`) running drafts ON vs drafts OFF:
    /// - `min_tokens` boundary crossed INSIDE a multi-token verify window;
    /// - EOS inside an accepted draft under `ignore_eos = true`;
    /// - active grammar terminating while stop is suppressed -> dropped to unconstrained;
    /// - shipped loop guard suppressed under `ignore_eos` and below `min_tokens`.
    #[test]
    fn ignore_eos_and_min_tokens_match_drafts_on_vs_off_across_verify_windows_and_grammar() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        let head = Allocation::new(device, 4 * VOCAB * 4, Tag::workspace("test/head"))?;
        let dir = super::loop_abort_tests::byte_tokenizer();

        let run_case = |ignore_eos: bool,
                        min_tokens: usize,
                        max_tokens: usize,
                        stop_token_ids: Vec<u32>,
                        with_grammar: bool,
                        drafts_on: bool| -> Result<(Vec<u32>, InferenceFinishReason, bool, bool)> {
            let engine = Engine {
                hint_events: RefCell::default(),
                exact_row_graphs: false,
                library: &library,
                head: head.buffer,
                stream: stream.raw,
                profile: RefCell::new([0.0; 2]),
                served: Cell::new(0),
                scored: Cell::new(0),
                packed: RefCell::default(),
                sealer: None,
                rounds: RefCell::default(),
                poison: Cell::new(None),
            };
            let geometry = engine.geometry();
            let family = Family::default();
            let mut cache = PrefixCache::<HostCopyEngine<'_>>::new(
                family.layout(),
                PrefixConfig { entries: 0, mark_slots: 0, keep_logits: false, min_tokens: 0 },
                None,
            )?;
            let mut selector = TokenSelector::new(&library, SelectPlacement::Host, VOCAB, 4)?;
            let (mut req, mut receive) = request(&dir, 0, None);
            req.job.ignore_eos = ignore_eos;
            req.job.min_tokens = min_tokens;
            req.job.max_tokens = max_tokens;
            req.job.stop_token_ids = stop_token_ids.clone();
            if with_grammar {
                req.constraint = Some(crate::shared::constraints::State::scripted_for_test(
                    VOCAB,
                    stop_token_ids,
                    vec![5],
                ));
            }
            let mut active = vec![req];
            let mut policy = drafts_on.then(|| {
                Policy::new(DraftLength { draft_length: Some(3), ..Default::default() }, 3, cuteafd_core::HeadScore::None)
            });
            let drafts = if drafts_on { Drafts::Neural { depth: 3 } } else { Drafts::None };
            let lanes = crate::shared::serve::lanes::LaneSet::default();
            let runtime = tokio::runtime::Builder::new_current_thread().build()?;
            let mut lane = DecodeLane {
                steps: 0,
                trace_round: 0,
                verify_s: 0.0,
                timing: DraftTiming::default(),
                stats: VerifyStats::new(geometry.decode_rows),
            };
            let (mut free, mut trace, mut accepted) = (Vec::new(), None, AcceptedEvents::default());
            for _ in 0..64 {
                let finished = runtime.block_on(lanes.run_one(|lease| {
                    decode_round(
                        lease, &engine, &geometry, drafts, &mut lane, &mut active, &mut policy,
                        &mut selector, &mut cache, &family, &mut free, &mut trace,
                        &mut accepted, Instant::now(), false,
                    )
                }))?
                .context("decode_round failed")?;
                if finished[0] {
                    break;
                }
            }
            let mut finish_reason = None;
            while let Ok(ev) = receive.try_recv() {
                match ev.expect("no request error") {
                    InferenceChunk::Finish { finish_reason: r } => finish_reason = Some(r),
                    _ => {}
                }
            }
            let speculated = engine.rounds.borrow().iter().any(|&(_, rows, _)| rows > 1);
            let constraint_remaining = active[0].constraint.is_some();
            Ok((
                active[0].history[4..].to_vec(),
                finish_reason.expect("finish reason"),
                speculated,
                constraint_remaining,
            ))
        };

        // 1. min_tokens=2 with stop_token_ids=[6, 7]: verify window covers pos 5,6,7,8
        //    (indices 0,1,2,3), crossing min_tokens=2 mid-window. Index 1 (pos 6) masks
        //    stop 6 -> picks runner-up 5; index 2 (pos 7) unmasks stop 7 -> stops!
        let (off_toks, off_fin, off_spec, _) = run_case(false, 2, 16, vec![6, 7], false, false)?;
        let (on_toks, on_fin, on_spec, _) = run_case(false, 2, 16, vec![6, 7], false, true)?;
        assert!(!off_spec && on_spec);
        assert_eq!(off_toks, vec![5, 5, 7]);
        assert_eq!(on_toks, off_toks, "drafts ON must match drafts OFF across min_tokens boundary");
        assert_eq!(off_fin, InferenceFinishReason::Stop);
        assert_eq!(on_fin, off_fin);

        // 2. min_tokens=2 with stop_token_ids=[7]: drafts [5, 6, 7] match target through
        //    the unmasked EOS at row 2 (index 2 == min_tokens) and stop cleanly at row 2.
        let (off_toks, off_fin, _, _) = run_case(false, 2, 16, vec![7], false, false)?;
        let (on_toks, on_fin, on_spec, _) = run_case(false, 2, 16, vec![7], false, true)?;
        assert!(on_spec);
        assert_eq!(off_toks, vec![5, 6, 7]);
        assert_eq!(on_toks, off_toks);
        assert_eq!(off_fin, InferenceFinishReason::Stop);
        assert_eq!(on_fin, off_fin);

        // 3. ignore_eos=true with stop_token_ids=[6]: EOS 6 is inside an accepted draft
        //    ([5, 6, 7]) and appears twice before max_tokens=12. Runs straight to Length.
        let (off_toks, off_fin, _, _) = run_case(true, 0, 12, vec![6], false, false)?;
        let (on_toks, on_fin, on_spec, _) = run_case(true, 0, 12, vec![6], false, true)?;
        assert!(on_spec);
        assert_eq!(off_toks, vec![5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0]);
        assert_eq!(on_toks, off_toks, "ignore_eos with EOS in accepted draft must match drafts OFF");
        assert_eq!(off_fin, InferenceFinishReason::Length);
        assert_eq!(on_fin, off_fin);

        // 4. Active grammar terminating under ignore_eos=true: grammar enforces [5] then
        //    terminates on stop token 6 -> drops constraint to None and continues unconstrained.
        let (off_toks, off_fin, _, off_rem) = run_case(true, 0, 8, vec![6], true, false)?;
        let (on_toks, on_fin, on_spec, on_rem) = run_case(true, 0, 8, vec![6], true, true)?;
        assert!(on_spec);
        assert!(!off_rem && !on_rem, "finished grammar must be dropped when stop is suppressed");
        assert_eq!(off_toks, vec![5, 6, 7, 0, 1, 2, 3, 4]);
        assert_eq!(on_toks, off_toks, "grammar drop under ignore_eos must stay bitwise invariant");
        assert_eq!(off_fin, InferenceFinishReason::Length);
        assert_eq!(on_fin, off_fin);

        // 5. Active grammar terminating below min_tokens=4 (ignore_eos=false): grammar
        //    terminates on stop 6 at index 1 (< 4) -> drops constraint, continues unconstrained
        //    through min_tokens, then stops cleanly on the next unmasked EOS 6 at index 9.
        let (off_toks, off_fin, _, off_rem) = run_case(false, 4, 16, vec![6], true, false)?;
        let (on_toks, on_fin, on_spec, on_rem) = run_case(false, 4, 16, vec![6], true, true)?;
        assert!(on_spec);
        assert!(!off_rem && !on_rem, "finished grammar must be dropped below min_tokens");
        assert_eq!(off_toks, vec![5, 6, 7, 0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(on_toks, off_toks, "grammar drop below min_tokens must stay bitwise invariant");
        assert_eq!(off_fin, InferenceFinishReason::Stop);
        assert_eq!(on_fin, off_fin);

        // 6. Active grammar with default StopPolicy still terminates at stop token 6.
        let (def_toks, def_fin, _, _) = run_case(false, 0, 16, vec![6], true, true)?;
        assert_eq!(def_toks, vec![5, 6]);
        assert_eq!(def_fin, InferenceFinishReason::Stop);

        // 7. Client disconnect while emitting only ignored EOS tokens is detected immediately
        //    on the very next emit (both Output::Text and Output::TokenIds) instead of holding
        //    slot/KV until max_tokens.
        for token_ids_mode in [false, true] {
            let (mut req, rx) = request(&dir, 0, None);
            req.job.ignore_eos = true;
            req.job.max_tokens = 131_072;
            req.job.stop_token_ids = vec![6];
            if token_ids_mode {
                req.output = Output::TokenIds;
            }
            // Connected client: ignored EOS token does not finish the request and records
            // first_suppressed_stop at token index 0.
            assert!(!req.emit(6)?);
            assert_eq!(req.job.finish_detail.first_suppressed_stop(), Some(0));
            // Drop client receiver: next ignored EOS token must fail immediately with disconnect.
            drop(rx);
            let err = req
                .emit(6)
                .expect_err("disconnected client must abort immediately on ignored EOS");
            assert!(
                err.to_string().contains("client went away"),
                "unexpected error: {err:#}"
            );
            assert_eq!(req.generated, 2, "must abort immediately on the disconnect token without looping to max_tokens");
        }

        Ok(())
    }

    /// Full §6.1 Phase 1 bitwise `spec == decode` constrained matrix on the shared Qwen
    /// scheduler (covering all 17 shared-scheduler families):
    /// - greedy (T = 0) AND stochastic (T = 0.8, top_p = 0.9, top_k = 40, min_p = 0.05, fixed seed)
    /// - accept-0, partial-accept, full-accept + bonus, k = 0 collapse
    /// - min_tokens / ignore_eos + stop-only masks
    /// - mixed constrained + unconstrained C4 batch under a tight decode_rows budget
    /// - neural_lengths clamping on grammar truncation without trim_copy_rows
    /// - pre-truncation telemetry + SPECULATION_TRACE `constrained_round` fields.
    #[test]
    fn shared_scheduler_constrained_spec_matches_decode_bitwise_greedy_sampled_mixed_c4_and_trace() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        let head = Allocation::new(device, 64 * VOCAB * 4, Tag::workspace("test/head-c4"))?;
        let dir = super::loop_abort_tests::byte_tokenizer();

        let sampled = cuteafd_core::TargetSamplingParams::new(0.8, 0.9, Some(40), 0.05, 1289).unwrap();

        let run_c4_batch = |sampling: cuteafd_core::TargetSamplingParams,
                            drafts_on: bool,
                            trace_path: Option<&Path>|
         -> Result<Vec<(Vec<u32>, InferenceFinishReason, bool)>> {
            let engine = Engine {
                hint_events: RefCell::default(),
                exact_row_graphs: true, // decode_rows = 64, slots = 4
                library: &library,
                head: head.buffer,
                stream: stream.raw,
                profile: RefCell::new([0.0; 2]),
                served: Cell::new(0),
                scored: Cell::new(0),
                packed: RefCell::default(),
                sealer: None,
                rounds: RefCell::default(),
                poison: Cell::new(None),
            };
            let geometry = engine.geometry();
            let family = Family::default();
            let mut cache = PrefixCache::<HostCopyEngine<'_>>::new(
                family.layout(),
                PrefixConfig { entries: 0, mark_slots: 0, keep_logits: false, min_tokens: 0 },
                None,
            )?;
            let mut selector = TokenSelector::new(&library, SelectPlacement::Host, VOCAB, geometry.decode_rows)?;

            // C4 mixed batch:
            // slot 0: constrained (reasoning close at 5 -> strict answer [2, 4, 1], stop=6), normal stop
            //         forces k=0 collapse / partial accept / full accept depending on draft vs grammar!
            // slot 1: constrained stop-only under ignore_eos=true + min_tokens=4 (drops grammar after stop=6, continues unconstrained!)
            // slot 2: unconstrained with min_tokens=3 + stop=6 (tests mixed unconstrained sibling)
            // slot 3: unconstrained normal stop=7
            let mut active = Vec::new();
            let mut receivers = Vec::new();
            for slot in 0..4i32 {
                let (mut req, rx) = request(&dir, slot, None);
                req.job.sampling = sampling;
                req.job.max_tokens = 12;
                req.job.stop_token_ids = if slot == 3 { vec![7] } else { vec![6] };
                match slot {
                    0 => {
                        req.constraint = Some(
                            crate::shared::constraints::State::scripted_for_test(VOCAB, vec![6], vec![5, 2, 4, 1])
                                .with_reasoning_close_for_test(5),
                        );
                    }
                    1 => {
                        req.job.ignore_eos = true;
                        req.job.min_tokens = 4;
                        req.constraint = Some(crate::shared::constraints::State::scripted_for_test(
                            VOCAB,
                            vec![6],
                            vec![3],
                        ));
                    }
                    2 => {
                        req.job.min_tokens = 3;
                    }
                    _ => {}
                }
                active.push(req);
                receivers.push(rx);
            }

            let mut policy = drafts_on.then(|| {
                Policy::new(DraftLength { draft_length: Some(3), ..Default::default() }, 3, cuteafd_core::HeadScore::None)
            });
            let drafts = if drafts_on { Drafts::Neural { depth: 3 } } else { Drafts::None };
            let lanes = crate::shared::serve::lanes::LaneSet::default();
            let runtime = tokio::runtime::Builder::new_current_thread().build()?;
            let mut lane = DecodeLane {
                steps: 0,
                trace_round: 0,
                verify_s: 0.0,
                timing: DraftTiming::default(),
                stats: VerifyStats::new(geometry.decode_rows),
            };
            let mut free = Vec::new();
            let mut accepted = AcceptedEvents::default();
            let mut trace = trace_path
                .map(|p| Ok::<_, anyhow::Error>(Trace(crate::shared::speculation_trace::Trace::open_path_for_test(p)?)))
                .transpose()?;
            let mut outputs: Vec<Option<(Vec<u32>, bool)>> = vec![None; 4];

            for _ in 0..64 {
                if active.is_empty() {
                    break;
                }
                let finished = runtime.block_on(lanes.run_one(|lease| {
                    decode_round(
                        lease, &engine, &geometry, drafts, &mut lane, &mut active, &mut policy,
                        &mut selector, &mut cache, &family, &mut free, &mut trace,
                        &mut accepted, Instant::now(), false,
                    )
                }))?
                .context("decode_round failed")?;
                let mut i = 0;
                active.retain(|req| {
                    let done = finished[i];
                    i += 1;
                    if done {
                        outputs[req.placement.slot as usize] = Some((req.history[4..].to_vec(), req.constraint.is_some()));
                        if let Some(p) = policy.as_mut() {
                            p.release(req.ticket.id());
                        }
                    }
                    !done
                });
            }
            drop(trace);

            let mut results = Vec::with_capacity(4);
            for (slot, mut rx) in receivers.into_iter().enumerate() {
                let (tokens, constraint_rem) = outputs[slot].take().expect("request must finish");
                let mut finish_reason = None;
                while let Ok(ev) = rx.try_recv() {
                    if let InferenceChunk::Finish { finish_reason: r } = ev.expect("no request error") {
                        finish_reason = Some(r);
                    }
                }
                results.push((tokens, finish_reason.expect("finish reason"), constraint_rem));
            }
            Ok(results)
        };

        for (label, sampling) in [("greedy", cuteafd_core::TargetSamplingParams::greedy()), ("sampled", sampled)] {
            let trace_dir = tempfile::tempdir()?;
            let trace_file = trace_dir.path().join(format!("qwen-{label}.jsonl"));
            let off = run_c4_batch(sampling, false, None)?;
            let on = run_c4_batch(sampling, true, Some(&trace_file))?;
            assert_eq!(on, off, "qwen C4 mixed constrained batch {label}: drafts ON != drafts OFF");
            // Slot 0 followed strict scripted grammar [5, 2, 4, 1, 6] and stopped!
            assert_eq!(on[0].0, vec![5, 2, 4, 1, 6], "{label} slot 0 must obey grammar");
            assert_eq!(on[0].1, InferenceFinishReason::Stop);
            // Slot 1 hit stop-only grammar under ignore_eos + min_tokens -> dropped grammar & continued to max_tokens!
            assert_eq!(on[1].0[..2], [3, 6], "{label} slot 1 must emit [3, 6] then continue unconstrained");
            assert_eq!(on[1].0.len(), 12);
            assert_eq!(on[1].1, InferenceFinishReason::Length);
            assert!(!on[1].2, "slot 1 grammar must be dropped after suppressed stop");

            // Verify trace file: neural_lengths <= depths (clamped!) AND constrained_round records carry all Phase 0 fields!
            let raw = std::fs::read_to_string(&trace_file)?;
            let mut saw_constrained_round = false;
            let mut saw_cycle_round = false;
            let mut expected_round = 0u64;
            let mut saw_reasoning_phase = false;
            let mut saw_answer_phase = false;
            let mut saw_grammar_violation = false;
            let mut saw_forced_unaccepted = false;
            for line in raw.lines() {
                let v: serde_json::Value = serde_json::from_str(line)?;
                if v.get("neural_lengths").is_some() && v.get("depths").is_some() {
                    saw_cycle_round = true;
                    expected_round += 1;
                    assert_eq!(v["round"].as_u64(), Some(expected_round));
                    assert!(v["spec"].is_boolean());
                    let seqs = v["seqs"].as_u64().unwrap() as usize;
                    for array_field in ["request_ids", "starts", "verify_tokens", "committed_tokens", "neural_tokens", "accepted", "finished"] {
                        assert_eq!(
                            v[array_field].as_array().map(Vec::len),
                            Some(seqs),
                            "{label}: cycle record field {array_field} length mismatch"
                        );
                    }
                    let nl = v["neural_lengths"].as_array().unwrap();
                    let dp = v["depths"].as_array().unwrap();
                    for (n, d) in nl.iter().zip(dp) {
                        assert!(
                            n.as_u64().unwrap() <= d.as_u64().unwrap(),
                            "{label}: neural_length {n} exceeded verified depth {d} after grammar truncation"
                        );
                    }
                }
                if v.get("type").and_then(|t| t.as_str()) == Some("constrained_round") {
                    saw_constrained_round = true;
                    for req in v["requests"].as_array().unwrap() {
                        for field in [
                            "id", "grammar_kind", "stop_ids", "min_tokens", "ignore_eos",
                            "remaining_capacity", "in_reasoning", "phase", "raw_draft_len",
                            "verified_draft_len", "accepted_drafts", "truncation_reason",
                            "grammar_truncated_at", "grammar_truncated_source",
                            "all_masks_none", "forced_unaccepted_tokens",
                        ] {
                            assert!(req.get(field).is_some(), "missing field {field} in constrained_round");
                        }
                        if req["id"] == 0 {
                            if req["phase"] == "reasoning" { saw_reasoning_phase = true; }
                            if req["phase"] == "answer" { saw_answer_phase = true; }
                            if req["truncation_reason"] == "grammar_violation" {
                                saw_grammar_violation = true;
                                assert_eq!(req["grammar_truncated_source"], "neural");
                                assert!(req["raw_draft_len"].as_u64().unwrap() > req["verified_draft_len"].as_u64().unwrap());
                            }
                            if req["forced_unaccepted_tokens"].as_u64().unwrap() > 0 {
                                saw_forced_unaccepted = true;
                            }
                        }
                    }
                }
            }
            assert!(saw_constrained_round, "{label}: expected constrained_round trace records");
            assert!(saw_cycle_round, "{label}: expected untyped cycle trace records");
            assert!(saw_reasoning_phase && saw_answer_phase, "{label}: expected reasoning -> answer transition");
            assert!(saw_grammar_violation, "{label}: expected GrammarViolation truncation trace");
            assert!(saw_forced_unaccepted, "{label}: expected forced_unaccepted_tokens > 0");
        }
        Ok(())
    }

    /// Minimal sidecar backend over `Fixture` driving the real `schedule_sidecar`
    /// loop (including `TokenSelector` device+pinned allocations and `PrefixCopies`
    /// stream ownership) for Findings 3 & 4 unit tests.
    struct SidecarFixtureFamily<'a> {
        _copies: crate::shared::prefix::PrefixCopies<'a>,
        drops: Arc<std::sync::atomic::AtomicUsize>,
    }
    impl Drop for SidecarFixtureFamily<'_> {
        fn drop(&mut self) {
            self.drops.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }
    impl PrefixFamily for SidecarFixtureFamily<'_> {
        type Placement = Placed;
        fn layout(&self) -> FamilyLayout {
            FamilyLayout {
                open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages,
                page_rows: 64,
                pages: 8,
                page_bytes: 64,
                mark_bytes: 0,
                draft_bytes: 0,
                rule: ReuseRule::EXACT,
                mark_store: MarkStore::Arena,
                page_owners: PageOwners::Uniform,
                draft_page_bytes: 0,
            }
        }
        fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
            cuteafd_engine::prefix::FamilyKvTierSpec::test_only("test_sidecar_fixture", 64, false, false, false)
        }
        fn pages<'p>(&self, p: &'p Placed) -> &'p [u32] { &p.pages }
        fn commit_point(&self, placement: &Placed) -> usize { placement.len }
        fn capture(&self, _: MarkSlot, _: &Placed, _: usize) -> Result<(), BoxError> { Ok(()) }
        fn restore(&self, _: Option<MarkSlot>, _: &mut Placed, _: usize) -> Result<(), BoxError> { Ok(()) }
        fn copy_rows(&self, _: TailCopy) -> Result<(), BoxError> { Ok(()) }
        fn drain(&self) -> Result<(), BoxError> { Ok(()) }
        fn page_segments(&self, _: u32) -> Vec<DeviceRange> { Vec::new() }
        fn mark_segments(&self, _: MarkSlot) -> Vec<DeviceRange> { Vec::new() }
    }

    struct SidecarFixtureBackend<'a> {
        library: &'a NativeLibrary,
        head: CuteafdDeviceBuffer,
        stream: *mut std::ffi::c_void,
        profile: RefCell<[f64; 2]>,
        family_drops: Arc<std::sync::atomic::AtomicUsize>,
        on_prefill: Box<dyn Fn() -> Result<()>>,
        on_decode: Box<dyn Fn() -> Result<()>>,
        on_poll_idle: Option<Box<dyn Fn() -> Result<()> + 'a>>,
        stop_signal: Option<(Arc<std::sync::atomic::AtomicBool>, Arc<tokio::sync::Notify>)>,
        /// The ring of an elastic KV pool, and what a poll of the pool does.
        elastic: Option<(Arc<tokio::sync::Notify>, Box<dyn Fn()>)>,
        /// The online expert map; `None` is a launch without one.
        expert_map: Option<Box<dyn Fn(Boundary) -> Result<Next> + 'a>>,
    }

    const SIDECAR_VOCAB: usize = 256;

    impl<'a> SidecarFixtureBackend<'a> {
        fn write_logits(&self, count: usize) -> Result<DeviceLogits> {
            let bytes: Vec<u8> = (0..count)
                .flat_map(|i| {
                    let top = (65 + i) % SIDECAR_VOCAB;
                    (0..SIDECAR_VOCAB).map(move |v| if v == top { 10.0f32 } else { 0.0f32 })
                })
                .flat_map(f32::to_le_bytes)
                .collect();
            self.library.copy_h2d(self.head, &bytes)?;
            Ok(DeviceLogits {
                ptr: self.head.ptr,
                rows: count,
                vocab: SIDECAR_VOCAB,
                stride: SIDECAR_VOCAB,
                stream: self.stream,
                greedy: None,
            })
        }
    }

    impl<'a> Backend<'a> for SidecarFixtureBackend<'a> {
        type Placement = Placed;
        type Draft = Draft;
        type History = ();
        type Coordinates = ();
        type Encoder = crate::shared::qwen::Encoder;
        type Meta = ();
        type Prefix = SidecarFixtureFamily<'a>;
        fn geometry(&self) -> Geometry {
            Geometry { family: "qwen4", vocab_size: SIDECAR_VOCAB, max_context: 256, slots: 4, prefill_rows: 64, decode_rows: 4 }
        }
        fn library(&self) -> &'a NativeLibrary { self.library }
        fn profile(&self) -> &RefCell<[f64; 2]> { &self.profile }
        fn prefix_cache(&self, _: &PrefixArgs, _: usize)
            -> Result<(SidecarFixtureFamily<'a>, PrefixCache<HostCopyEngine<'a>, ()>)> {
            let copies = crate::shared::prefix::PrefixCopies::new(
                self.library,
                vec![vec![crate::shared::prefix::Reader { device: 0, stream: self.stream }]],
            )?;
            let family = SidecarFixtureFamily { _copies: copies, drops: Arc::clone(&self.family_drops) };
            let cache = PrefixCache::<HostCopyEngine<'a>>::new(
                family.layout(),
                PrefixConfig { entries: 0, mark_slots: 0, keep_logits: false, min_tokens: 0 },
                None,
            )?;
            Ok((family, cache))
        }
        fn prepare(&self, job: NativeRequest, tokens: Vec<u32>) -> Result<(Prompt, RequestMedia, Vec<EncodeJob>)> {
            let keys = MediaKeys::new(&tokens, SIDECAR_VOCAB as u32, &[])?;
            let media = RequestMedia::new(Vec::new(), 8, tokens.len())?;
            Ok((Prompt { job, tokens, keys }, media, Vec::new()))
        }
        fn probe_features(&self, _: &Prompt, _: &mut RequestMedia, _: &mut cuteafd_engine::media::EmbeddingCache, _: &Path) -> Result<()> { Ok(()) }
        fn coordinates(&self, _: &[u32], _: &NativeRequest, _: &RequestMedia) -> Result<()> { Ok(()) }
        fn placement(&self, pages: Vec<u32>, slot: i32) -> Placed { Placed { len: 0, slot, pages } }
        fn bind_request(&self, _: &mut Placed, _: (), _: RequestMedia, _: &[u32], _: usize) -> Result<()> { Ok(()) }
        fn history(&self, _: &Placed) {}
        fn require_live(&self) -> Result<()> { Ok(()) }
        fn log_table_stats(&self, _: &str) {}
        fn prefill_device(&self, p: &mut Placed, tokens: &[u32], _: usize, _: &cuteafd_engine::prefix::RefPagePool) -> Result<Option<DeviceLogits>> {
            (self.on_prefill)()?;
            p.len += tokens.len();
            Ok(Some(self.write_logits(1)?))
        }
        fn verify_device(&self, sequences: &mut [(&mut Placed, &[u32])], _: bool, _: &cuteafd_engine::prefix::RefPagePool) -> Result<Option<DeviceLogits>> {
            (self.on_decode)()?;
            let count = sequences.len();
            for (p, tokens) in sequences.iter_mut() {
                p.len += tokens.len();
            }
            Ok(Some(self.write_logits(count)?))
        }
        fn score_device(&self, sequences: &mut [(&mut Placed, &[u32])], pool: &cuteafd_engine::prefix::RefPagePool) -> Result<Option<DeviceLogits>> {
            self.verify_device(sequences, false, pool)
        }
        fn prefill_draft(&self, _: &Placed, _: usize, _: &[u32], _: Option<u32>, _: &mut Draft) -> Result<()> { Ok(()) }
        fn verify_bucket_rows(&self, rows: usize, _: bool) -> usize { rows }
        fn verify_attention_trace(&self, _: &[Vec<usize>], _: usize) -> crate::shared::speculation_trace::Deferred {
            crate::shared::speculation_trace::Deferred::new(|| serde_json::Value::Null)
        }
        fn draft(&self, _: &mut [DraftSeq<'_, Placed, Draft>], _: &mut DraftTiming, _: &mut TokenSelector<'_>) -> Result<Vec<Vec<u32>>> {
            unreachable!()
        }
        fn accept(&self, _: &mut [Verified<'_, Placed, Draft, ()>], _: bool) -> Result<()> { Ok(()) }
        fn poll_idle(&self) -> Result<()> {
            if let Some(cb) = &self.on_poll_idle {
                cb()?;
            }
            Ok(())
        }
        fn elastic_sidecar_stop_signal(
            &self,
        ) -> Option<(Arc<std::sync::atomic::AtomicBool>, Arc<tokio::sync::Notify>)> {
            self.stop_signal.clone()
        }
        fn elastic_vmm_wakeup(&self) -> Option<Arc<tokio::sync::Notify>> { self.elastic.as_ref().map(|(wakeup, _)| Arc::clone(wakeup)) }
        fn elastic_vmm_idle_poll_interval(&self) -> Option<Duration> { Some(Duration::from_secs(60)) }
        fn poll_elastic_vmm(&self, _: &mut PrefixCache<HostCopyEngine<'a>, ()>, _: &SidecarFixtureFamily<'a>) -> Result<()> {
            if let Some((_, poll)) = &self.elastic { poll(); }
            Ok(())
        }
        fn at_expert_boundary(&self, at: Boundary) -> Result<Next> {
            self.expert_map.as_ref().map_or_else(|| Ok(Next::default()), |map| map(at))
        }
    }

    use super::testing::native_request as make_native_request;

    /// Finding 3: when the paired primary `GpuTurn` closes mid-flight, every
    /// in-flight sidecar request (already active decoding AND newly arriving at
    /// admission/bind) receives a terminal `NativeFailure::Worker` event instead
    /// of a bare channel close, and the scoped sidecar `EngineHealth` fails.
    #[test]
    fn sidecar_turn_close_mid_flight_delivers_worker_failure_to_all_in_flight_requests() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        let head = Allocation::new(device, 4 * SIDECAR_VOCAB * 4, Tag::workspace("test/sidecar-head"))?;
        let dir = super::loop_abort_tests::byte_tokenizer();

        let turn = Arc::new(crate::shared::gpu_turn::GpuTurn::new());
        // Drop the primary SchedulerTurn right after req1 finishes prefill (so req1 is
        // in `active` and req2 arrives at admission/bind right as the turn closes!).
        let close_primary = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let timed_out = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (tx, mut rx) = mpsc::channel(8);
        let (req1, mut ev1) = make_native_request("a", 8);
        let (req2, mut ev2) = make_native_request("b", 8);
        tx.blocking_send(req1)?;
        let tx_holder = Arc::new(Mutex::new(Some(tx)));
        let tx_for_hook = Arc::clone(&tx_holder);
        let req2_cell = Mutex::new(Some(req2));
        let close_for_hook = Arc::clone(&close_primary);

        let family_drops = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let backend = SidecarFixtureBackend {
            library: &library,
            head: head.buffer,
            stream: stream.raw,
            profile: RefCell::new([0.0; 2]),
            family_drops: Arc::clone(&family_drops),
            on_prefill: Box::new(|| Ok(())),
            on_decode: Box::new(move || {
                // While req1 is active and executing decode step 1 (holding MediaTurn),
                // queue req2 and signal the primary thread to close SchedulerTurn. On the
                // next loop iteration req1 remains in `active` while req2 becomes `ready`
                // and hits the admission `acquire_sidecar_turn` failure.
                if let Some(r2) = req2_cell.lock().unwrap().take() {
                    if let Some(tx) = tx_for_hook.lock().unwrap().as_ref() {
                        let _ = tx.try_send(r2);
                    }
                }
                close_for_hook.store(true, std::sync::atomic::Ordering::Release);
                Ok(())
            }),
            on_poll_idle: None,
            stop_signal: None,
            elastic: None,
            expert_map: None,
        };
        let stats = Mutex::new(serde_json::Value::Null);
        let mut media = MediaAdmission::new(
            cuteafd_engine::media::EmbeddingCache::new(0),
            crate::shared::qwen::Encoder::Off,
            4,
        );
        let health = crate::shared::api::EngineHealth::new();
        let _health_guard = crate::shared::api::scope_engine_health(health.clone());
        let _console_guard = console::scope_sidecar(Arc::new(console::EngineTotals::new()));
        // Drive the primary SchedulerTurn in a scoped thread: offer() grants req1's
        // admission/bind/prefill turns; once on_decode sets `close_primary`, the
        // very next offer() returns with scheduler=true and drops SchedulerTurn so
        // the sidecar's next acquire_sidecar_turn deterministically observes closed=true!
        struct CloseDriverOnDrop(Arc<std::sync::atomic::AtomicBool>);
        impl Drop for CloseDriverOnDrop {
            fn drop(&mut self) {
                self.0.store(true, std::sync::atomic::Ordering::Release);
            }
        }
        let result = std::thread::scope(|scope| {
            let primary = turn.scheduler().unwrap();
            let close_for_driver = Arc::clone(&close_primary);
            let timed_out_for_driver = Arc::clone(&timed_out);
            let tx_for_driver = Arc::clone(&tx_holder);
            let driver = scope.spawn(move || {
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
                loop {
                    if close_for_driver.load(std::sync::atomic::Ordering::Acquire) {
                        drop(primary);
                        break;
                    }
                    if std::time::Instant::now() >= deadline {
                        timed_out_for_driver.store(true, std::sync::atomic::Ordering::Release);
                        drop(primary);
                        drop(tx_for_driver.lock().unwrap_or_else(|e| e.into_inner()).take());
                        break;
                    }
                    let _ = primary.offer();
                    std::thread::yield_now();
                }
            });
            let _stop_driver = CloseDriverOnDrop(Arc::clone(&close_primary));
            let res = schedule_sidecar(
                &backend,
                dir.path(),
                &mut rx,
                &stats,
                4,
                Drafts::None,
                DraftLength::default(),
                vec![],
                DecodeShareArgs { decode_share: 0.2 },
                &PrefixArgs::sidecar_device_only(4),
                LoopAbortConfig::default(),
                SelectPlacement::Host,
                &mut media,
                None,
                Some(Arc::clone(&turn)),
                || Ok(()),
            );
            drop(_stop_driver);
            driver.join().unwrap();
            res
        });
        assert!(!timed_out.load(std::sync::atomic::Ordering::Acquire), "primary turn driver timed out");
        assert!(result.is_err(), "closed paired GpuTurn must fail schedule_sidecar");
        assert!(!health.is_healthy(), "scoped sidecar EngineHealth must record terminal failure");

        let saw_worker_err = |ev: &mut mpsc::UnboundedReceiver<std::result::Result<InferenceChunk, NativeFailure>>| -> bool {
            let mut got_err = false;
            while let Ok(item) = ev.try_recv() {
                if let Err(NativeFailure::Worker(msg)) = item {
                    assert!(msg.contains("paired primary GPU turn closed"), "unexpected error: {msg}");
                    got_err = true;
                }
            }
            got_err
        };
        assert!(saw_worker_err(&mut ev1), "active request must receive NativeFailure::Worker, not bare EOF");
        assert!(saw_worker_err(&mut ev2), "in-flight arriving request must receive NativeFailure::Worker, not bare EOF");
        // Finding 4: on this fault exit, TokenSelector + PrefixCopies were quarantined!
        assert_eq!(family_drops.load(std::sync::atomic::Ordering::SeqCst), 0);
        assert!(library.is_quarantined_after_failed_drain());
        assert!(fixture.resident()?, "quarantined TokenSelector allocations must remain resident");
        Ok(())
    }

    /// Finding 4: `schedule_sidecar` quarantines its own GPU owners (`TokenSelector`
    /// device/pinned allocations and `Prefix`/`PrefixCopies`) on BOTH error and panic
    /// unwind (zero `free_device_buffer` / `free_host_buffer` calls), and on clean TP2
    /// exit acquires `GpuTurn::media()` before dropping them cleanly.
    #[test]
    fn sidecar_scheduler_quarantines_local_gpu_owners_on_panic_and_takes_turn_on_clean_exit() -> Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let dir = super::loop_abort_tests::byte_tokenizer();

        // 1. Panic unwind inside backend: TokenSelector and PrefixCopies are quarantined
        //    with ZERO device/host frees!
        {
            let fixture = Fixture::build_for_tests()?;
            let library = fixture.load()?;
            fixture.configure_memory(&library, 0, 1 << 30)?;
            fixture.immediate_copies(&library)?;
            let device = Device { library: &library, id: 0 };
            let stream = Stream::new(device)?;
            let head = Allocation::new(device, 4 * SIDECAR_VOCAB * 4, Tag::workspace("test/panic-head"))?;
            let (tx, mut rx) = mpsc::channel(4);
            let (req, _ev) = make_native_request("a", 4);
            tx.blocking_send(req)?;
            let family_drops = Arc::new(AtomicUsize::new(0));
            let backend = SidecarFixtureBackend {
                library: &library,
                head: head.buffer,
                stream: stream.raw,
                profile: RefCell::new([0.0; 2]),
                family_drops: Arc::clone(&family_drops),
                on_prefill: Box::new(|| panic!("injected sidecar panic")),
                on_decode: Box::new(|| Ok(())),
                on_poll_idle: None,
                stop_signal: None,
                elastic: None,
                expert_map: None,
            };
            let stats = Mutex::new(serde_json::Value::Null);
            let mut media = MediaAdmission::new(
                cuteafd_engine::media::EmbeddingCache::new(0),
                crate::shared::qwen::Encoder::Off,
                4,
            );
            let health = crate::shared::api::EngineHealth::new();
            let _health_guard = crate::shared::api::scope_engine_health(health.clone());
            let _console_guard = console::scope_sidecar(Arc::new(console::EngineTotals::new()));
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                schedule_sidecar(
                    &backend,
                    dir.path(),
                    &mut rx,
                    &stats,
                    4,
                    Drafts::None,
                    DraftLength::default(),
                    vec![],
                    DecodeShareArgs { decode_share: 0.2 },
                    &PrefixArgs::sidecar_device_only(4),
                    LoopAbortConfig::default(),
                    SelectPlacement::Host,
                    &mut media,
                    None,
                    None,
                    || Ok(()),
                )
            }));
            // Either caught by run_scheduler (Err) or unwound (Err panic): either way quarantined!
            let failed = match res {
                Ok(inner) => inner.is_err(),
                Err(_) => true,
            };
            assert!(failed);
            assert_eq!(
                family_drops.load(Ordering::SeqCst),
                0,
                "family/PrefixCopies must be quarantined on panic"
            );
            assert!(
                library.is_quarantined_after_failed_drain(),
                "library must be marked quarantined before TokenSelector drops"
            );
            let events = fixture.events()?;
            assert!(
                !events.contains('d') && !events.contains('h'),
                "no device/host frees may run during sidecar fault/panic teardown: events={events:?}"
            );
        }

        // 2. Clean exit on TP2: TokenSelector and PrefixCopies WAIT for primary
        //    SchedulerTurn::offer() before dropping, then release cleanly.
        {
            let fixture = Fixture::build_for_tests()?;
            let library = fixture.load()?;
            fixture.configure_memory(&library, 0, 1 << 30)?;
            fixture.immediate_copies(&library)?;
            let turn = Arc::new(crate::shared::gpu_turn::GpuTurn::new());
            let primary = turn.scheduler().unwrap();
            let family_drops = Arc::new(AtomicUsize::new(0));
            let (tx, mut rx) = mpsc::channel::<NativeRequest>(4);
            // Close channel immediately so schedule_sidecar initializes and exits cleanly.
            drop(tx);
            let dir_path = dir.path().to_path_buf();
            let turn_for_sidecar = Arc::clone(&turn);
            let drops_for_sidecar = Arc::clone(&family_drops);
            std::thread::scope(|scope| {
                let primary = primary;
                let handle = scope.spawn(|| -> Result<()> {
                    let device = Device { library: &library, id: 0 };
                    let stream = Stream::new(device)?;
                    let head = Allocation::new(device, 4 * SIDECAR_VOCAB * 4, Tag::workspace("test/clean-head"))?;
                    let backend = SidecarFixtureBackend {
                        library: &library,
                        head: head.buffer,
                        stream: stream.raw,
                        profile: RefCell::new([0.0; 2]),
                        family_drops: drops_for_sidecar,
                        on_prefill: Box::new(|| Ok(())),
                        on_decode: Box::new(|| Ok(())),
                        on_poll_idle: None,
                        stop_signal: None,
                        elastic: None,
                        expert_map: None,
                    };
                    let stats = Mutex::new(serde_json::Value::Null);
                    let mut media = MediaAdmission::new(
                        cuteafd_engine::media::EmbeddingCache::new(0),
                        crate::shared::qwen::Encoder::Off,
                        4,
                    );
                    let health = crate::shared::api::EngineHealth::new();
                    let _health_guard = crate::shared::api::scope_engine_health(health);
                    let _console_guard = console::scope_sidecar(Arc::new(console::EngineTotals::new()));
                    schedule_sidecar(
                        &backend,
                        &dir_path,
                        &mut rx,
                        &stats,
                        4,
                        Drafts::None,
                        DraftLength::default(),
                        vec![],
                        DecodeShareArgs { decode_share: 0.2 },
                        &PrefixArgs::sidecar_device_only(4),
                        LoopAbortConfig::default(),
                        SelectPlacement::Host,
                        &mut media,
                        None,
                        Some(turn_for_sidecar),
                        || Ok(()),
                    )
                });
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
                while !turn.has_waiters() {
                    assert!(
                        !handle.is_finished() && std::time::Instant::now() < deadline,
                        "sidecar exited or timed out before requesting its teardown turn"
                    );
                    std::thread::yield_now();
                }
                assert_eq!(
                    family_drops.load(Ordering::SeqCst),
                    0,
                    "clean sidecar teardown must wait for primary SchedulerTurn::offer() before dropping GPU owners"
                );
                primary.offer().unwrap();
                handle.join().unwrap().unwrap();
            });
            assert_eq!(family_drops.load(Ordering::SeqCst), 1);
            assert!(!library.is_quarantined_after_failed_drain());
        }

        Ok(())
    }

    /// Review #4744 Important 2: when the paired turn closes while lanes are full,
    /// jobs still buffered in `receive` (never popped by the admission loop) AND
    /// prompts queued in `media` both receive `NativeFailure::Worker` instead of a
    /// bare channel close, and `receive` is closed cleanly.
    #[test]
    fn sidecar_turn_close_fails_buffered_receive_and_media_queued_requests() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        let head = Allocation::new(device, 4 * SIDECAR_VOCAB * 4, Tag::workspace("test/buffered-head"))?;
        let dir = super::loop_abort_tests::byte_tokenizer();

        let turn = Arc::new(crate::shared::gpu_turn::GpuTurn::new());
        let close_primary = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let timed_out = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (tx, mut rx) = mpsc::channel(8);
        let (req1, mut ev1) = make_native_request("a", 8);
        let (req_buffered, mut ev_buffered) = make_native_request("b", 8);
        tx.blocking_send(req1)?;
        tx.blocking_send(req_buffered)?;
        let tx_holder = Arc::new(Mutex::new(Some(tx)));

        // Pre-enqueue a vision prompt waiting on a stalled/slow encode in `media`.
        let mut fake = cuteafd_engine::media::FakeEncoder::default();
        fake.delay_polls = 1000;
        let mut media = MediaAdmission::new(
            cuteafd_engine::media::EmbeddingCache::new(64),
            crate::shared::qwen::Encoder::Fixture(
                fake,
                Arc::new(std::sync::atomic::AtomicBool::new(true)),
            ),
            4,
        );
        let (req_media, mut ev_media) = make_native_request("m", 4);
        let img_key = cuteafd_core::media::ImageKey([7; 32]);
        let media_tokens = vec![10u32, 11u32];
        let media_span = cuteafd_engine::media::MediaSpan { start: 0, len: 2, key: img_key.into() };
        let media_keys = MediaKeys::new(&media_tokens, SIDECAR_VOCAB as u32, &[media_span])?;
        let req_media_desc = RequestMedia::new(vec![media_span], 2, 2)?;
        let media_job = EncodeJob::image(img_key, [1, 2, 2], Arc::from([7u8; 12]), 2, 2);
        media
            .enqueue(MediaWaiter::new(
                Prompt { job: req_media, tokens: media_tokens, keys: media_keys },
                req_media_desc,
                vec![media_job],
                0,
            )?)
            .map_err(|(_, e)| anyhow::anyhow!("media enqueue failed: {e:?}"))?;

        let close_for_hook = Arc::clone(&close_primary);
        let family_drops = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let backend = SidecarFixtureBackend {
            library: &library,
            head: head.buffer,
            stream: stream.raw,
            profile: RefCell::new([0.0; 2]),
            family_drops: Arc::clone(&family_drops),
            on_prefill: Box::new(|| Ok(())),
            on_decode: Box::new(move || {
                // `max_sequences == 1` keeps `req1` as the sole admitted request, so
                // `req_buffered` stays untouched inside `receive` and `req_media`
                // stays pending inside `media` when the paired turn closes.
                close_for_hook.store(true, std::sync::atomic::Ordering::Release);
                Ok(())
            }),
            on_poll_idle: None,
            stop_signal: None,
            elastic: None,
            expert_map: None,
        };
        let stats = Mutex::new(serde_json::Value::Null);
        let health = crate::shared::api::EngineHealth::new();
        let _health_guard = crate::shared::api::scope_engine_health(health.clone());
        let _console_guard = console::scope_sidecar(Arc::new(console::EngineTotals::new()));
        struct CloseDriverOnDrop(Arc<std::sync::atomic::AtomicBool>);
        impl Drop for CloseDriverOnDrop {
            fn drop(&mut self) {
                self.0.store(true, std::sync::atomic::Ordering::Release);
            }
        }
        let result = std::thread::scope(|scope| {
            let primary = turn.scheduler().unwrap();
            let close_for_driver = Arc::clone(&close_primary);
            let timed_out_for_driver = Arc::clone(&timed_out);
            let tx_for_driver = Arc::clone(&tx_holder);
            let driver = scope.spawn(move || {
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
                loop {
                    if close_for_driver.load(std::sync::atomic::Ordering::Acquire) {
                        drop(primary);
                        break;
                    }
                    if std::time::Instant::now() >= deadline {
                        timed_out_for_driver.store(true, std::sync::atomic::Ordering::Release);
                        drop(primary);
                        drop(tx_for_driver.lock().unwrap_or_else(|e| e.into_inner()).take());
                        break;
                    }
                    let _ = primary.offer();
                    std::thread::yield_now();
                }
            });
            let _stop_driver = CloseDriverOnDrop(Arc::clone(&close_primary));
            let res = schedule_sidecar(
                &backend,
                dir.path(),
                &mut rx,
                &stats,
                1,
                Drafts::None,
                DraftLength::default(),
                vec![],
                DecodeShareArgs { decode_share: 0.2 },
                &PrefixArgs::sidecar_device_only(4),
                LoopAbortConfig::default(),
                SelectPlacement::Host,
                &mut media,
                None,
                Some(Arc::clone(&turn)),
                || Ok(()),
            );
            drop(_stop_driver);
            driver.join().unwrap();
            res
        });
        assert!(!timed_out.load(std::sync::atomic::Ordering::Acquire), "primary turn driver timed out");
        assert!(result.is_err(), "closed paired GpuTurn must fail schedule_sidecar");
        assert!(!health.is_healthy(), "scoped sidecar EngineHealth must record terminal failure");
        assert!(
            tx_holder.lock().unwrap().as_ref().is_some_and(mpsc::Sender::is_closed),
            "terminal scheduler exit must close receive"
        );
        assert!(media.is_empty(), "terminal scheduler exit must drain media waiters");

        let assert_worker_err = |label: &str, ev: &mut mpsc::UnboundedReceiver<std::result::Result<InferenceChunk, NativeFailure>>| {
            let mut got_err = false;
            while let Ok(item) = ev.try_recv() {
                if let Err(NativeFailure::Worker(msg)) = item {
                    assert!(msg.contains("paired primary GPU turn closed"), "{label}: unexpected error: {msg}");
                    got_err = true;
                }
            }
            assert!(got_err, "{label} must receive NativeFailure::Worker, not bare EOF");
        };
        assert_worker_err("active request", &mut ev1);
        assert_worker_err("receive-buffered request", &mut ev_buffered);
        assert_worker_err("media-queued request", &mut ev_media);
        Ok(())
    }

    /// Review #4750 Important 1: when a panic unwinds inside a prefill chunk
    /// closure after `PrefillQueue` has popped the prompt into its round-local
    /// collection, the outer fallback still delivers `NativeFailure::Worker`
    /// (never a bare EOF) to that popped request as well as buffered `receive`
    /// and `media`-queued requests, without double-notifying an already-retired
    /// request.
    #[test]
    fn sidecar_prefill_chunk_panic_delivers_worker_failure_to_popped_request() -> Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        let head = Allocation::new(device, 4 * SIDECAR_VOCAB * 4, Tag::workspace("test/panic-prefill-head"))?;
        let dir = super::loop_abort_tests::byte_tokenizer();

        let (tx, mut rx) = mpsc::channel(8);
        let (req_done, mut ev_done) = make_native_request("a", 1);
        let (req_popped, mut ev_popped) = make_native_request("b", 4);
        let (req_buffered, mut ev_buffered) = make_native_request("c", 4);
        tx.blocking_send(req_done)?;

        // Pre-enqueue a vision prompt waiting in `media`.
        let mut fake = cuteafd_engine::media::FakeEncoder::default();
        fake.delay_polls = 1000;
        let mut media = MediaAdmission::new(
            cuteafd_engine::media::EmbeddingCache::new(64),
            crate::shared::qwen::Encoder::Fixture(
                fake,
                Arc::new(std::sync::atomic::AtomicBool::new(true)),
            ),
            4,
        );
        let (req_media, mut ev_media) = make_native_request("m", 4);
        let img_key = cuteafd_core::media::ImageKey([9; 32]);
        let media_tokens = vec![10u32, 11u32];
        let media_span = cuteafd_engine::media::MediaSpan { start: 0, len: 2, key: img_key.into() };
        let media_keys = MediaKeys::new(&media_tokens, SIDECAR_VOCAB as u32, &[media_span])?;
        let req_media_desc = RequestMedia::new(vec![media_span], 2, 2)?;
        let media_job = EncodeJob::image(img_key, [1, 2, 2], Arc::from([9u8; 12]), 2, 2);
        media
            .enqueue(MediaWaiter::new(
                Prompt { job: req_media, tokens: media_tokens, keys: media_keys },
                req_media_desc,
                vec![media_job],
                0,
            )?)
            .map_err(|(_, e)| anyhow::anyhow!("media enqueue failed: {e:?}"))?;

        let prefill_calls = Arc::new(AtomicUsize::new(0));
        let prefill_calls_for_hook = Arc::clone(&prefill_calls);
        let tx_for_hook = tx.clone();
        let next_requests = Mutex::new(Some((req_popped, req_buffered)));
        let family_drops = Arc::new(AtomicUsize::new(0));
        let backend = SidecarFixtureBackend {
            library: &library,
            head: head.buffer,
            stream: stream.raw,
            profile: RefCell::new([0.0; 2]),
            family_drops: Arc::clone(&family_drops),
            on_prefill: Box::new(move || {
                let call = prefill_calls_for_hook.fetch_add(1, Ordering::SeqCst);
                if call == 0 {
                    // Request 0 finishes on its first token (`max_tokens = 1`) and
                    // retires cleanly; queue req_popped + req_buffered for the next
                    // iteration so req_popped enters `PrefillQueue` alone while
                    // req_buffered stays in `receive`.
                    if let Some((popped, buffered)) = next_requests.lock().unwrap().take() {
                        tx_for_hook.try_send(popped).unwrap();
                        tx_for_hook.try_send(buffered).unwrap();
                    }
                    Ok(())
                } else {
                    panic!("injected prefill chunk panic");
                }
            }),
            on_decode: Box::new(|| Ok(())),
            on_poll_idle: None,
            stop_signal: None,
            elastic: None,
            expert_map: None,
        };
        let stats = Mutex::new(serde_json::Value::Null);
        let health = crate::shared::api::EngineHealth::new();
        let _health_guard = crate::shared::api::scope_engine_health(health.clone());
        let _console_guard = console::scope_sidecar(Arc::new(console::EngineTotals::new()));
        let result = schedule_sidecar(
            &backend,
            dir.path(),
            &mut rx,
            &stats,
            1,
            Drafts::None,
            DraftLength::default(),
            vec![],
            DecodeShareArgs { decode_share: 0.2 },
            &PrefixArgs::sidecar_device_only(4),
            LoopAbortConfig::default(),
            SelectPlacement::Host,
            &mut media,
            None,
            None,
            || Ok(()),
        );
        let err = result.expect_err("panic inside prefill chunk must fail schedule_sidecar");
        assert!(err.to_string().contains("scheduler panicked"), "unexpected error: {err:#}");
        assert_eq!(prefill_calls.load(Ordering::SeqCst), 2, "expected req_done + req_popped prefill calls");
        assert!(!health.is_healthy(), "scoped sidecar EngineHealth must record terminal failure");
        assert!(tx.is_closed(), "terminal scheduler exit must close receive");
        assert!(media.is_empty(), "terminal scheduler exit must drain media waiters");
        assert_eq!(family_drops.load(Ordering::SeqCst), 0, "GPU owners must be quarantined on panic");
        assert!(library.is_quarantined_after_failed_drain());

        // Already-retired req_done received Finish and ZERO spurious Worker errors.
        let mut done_finished = false;
        let mut done_errors = 0usize;
        while let Ok(item) = ev_done.try_recv() {
            match item {
                Ok(InferenceChunk::Finish { .. }) => done_finished = true,
                Err(_) => done_errors += 1,
                Ok(_) => {}
            }
        }
        assert!(done_finished, "already-completed request must have received Finish");
        assert_eq!(done_errors, 0, "retired request must never receive a post-Finish Worker error");

        let assert_single_panic_err = |label: &str, expect_ready: bool, ev: &mut mpsc::UnboundedReceiver<std::result::Result<InferenceChunk, NativeFailure>>| {
            let mut saw_ready = false;
            let mut err_count = 0usize;
            while let Ok(item) = ev.try_recv() {
                match item {
                    Ok(InferenceChunk::Ready { .. }) => saw_ready = true,
                    Err(NativeFailure::Worker(msg)) => {
                        assert!(msg.contains("scheduler panicked"), "{label}: unexpected error: {msg}");
                        err_count += 1;
                    }
                    Err(other) => panic!("{label}: unexpected failure variant: {other:?}"),
                    Ok(_) => {}
                }
            }
            if expect_ready {
                assert!(saw_ready, "{label} must have reached Ready before PrefillQueue popped it");
            }
            assert_eq!(err_count, 1, "{label} must receive exactly one NativeFailure::Worker, not bare EOF or duplicates");
            assert!(
                matches!(ev.try_recv(), Err(mpsc::error::TryRecvError::Disconnected)),
                "{label} channel must be closed after terminal Worker error"
            );
        };
        assert_single_panic_err("popped prefill request", true, &mut ev_popped);
        assert_single_panic_err("receive-buffered request", false, &mut ev_buffered);
        assert_single_panic_err("media-queued request", false, &mut ev_media);
        Ok(())
    }

    /// Finding #3 (Review #4830) & Finding #1 (Review #4836): exercise the REAL production
    /// `schedule_sidecar` idle-wait path with the HTTP request sender (`tx`) held open throughout
    /// and deterministic handshakes (zero sleeps!). Each scenario owns `tx` inside an RAII guard
    /// scoped inside `std::thread::scope` and enforces a bounded timeout on `done_rx` so a lost
    /// stop signal drops `tx` before joining the worker thread and FAILS promptly rather than
    /// hanging `std::thread::scope`:
    /// 1. Concurrent shutdown triggered AFTER `tokio::select!` has polled `Poll::Pending` wakes
    ///    the registered `stop_notify` waiter and exits `schedule_sidecar` cleanly (`Ok(())`).
    /// 2. Shutdown racing right after `notified.as_mut().enable()` before `stop_flag.load` exits
    ///    cleanly without losing the wakeup.
    /// 3. Shutdown triggered right before entering the idle wait (inside `poll_idle`) exits cleanly.
    #[test]
    fn production_schedule_sidecar_idle_wait_exits_on_stop_signal_with_open_request_sender() -> Result<()> {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        let dir = super::loop_abort_tests::byte_tokenizer();

        /// Ensures any panic or timeout unwind inside `std::thread::scope` closes `tx` AND fires
        /// `stop_flag`/`stop_notify` BEFORE `std::thread::scope` joins the worker thread, so a
        /// regression fails the test promptly instead of hanging forever.
        struct UnblockWorkerOnDrop {
            tx: Option<mpsc::Sender<NativeRequest>>,
            stop_flag: Arc<AtomicBool>,
            stop_notify: Arc<tokio::sync::Notify>,
        }
        impl Drop for UnblockWorkerOnDrop {
            fn drop(&mut self) {
                self.stop_flag.store(true, Ordering::Release);
                self.stop_notify.notify_waiters();
                drop(self.tx.take());
            }
        }

        let run_bounded_scenario = |label: &'static str,
                                    tag_name: &'static str,
                                    make_hooks: Box<
                                        dyn FnOnce(
                                                Arc<AtomicBool>,
                                                Arc<tokio::sync::Notify>,
                                            )
                                                -> (
                                                    Option<TestStopWaitHooks>,
                                                    Option<Box<dyn Fn() -> Result<()>>>,
                                                ) + Send,
                                    >,
                                    trigger: Box<
                                        dyn FnOnce(
                                            &UnblockWorkerOnDrop,
                                            &Arc<AtomicBool>,
                                            &Arc<tokio::sync::Notify>,
                                        ),
                                    >|
         -> Result<()> {
            let fixture = Fixture::build_for_tests()?;
            let library = fixture.load()?;
            fixture.configure_memory(&library, 0, 1 << 30)?;
            fixture.immediate_copies(&library)?;
            let stop_flag = Arc::new(AtomicBool::new(false));
            let stop_notify = Arc::new(tokio::sync::Notify::new());
            let (tx, mut rx) = mpsc::channel::<NativeRequest>(4);
            let (done_tx, done_rx) = std::sync::mpsc::sync_channel::<Result<()>>(1);
            let dir_path = dir.path().to_path_buf();
            let sf_worker = Arc::clone(&stop_flag);
            let sn_worker = Arc::clone(&stop_notify);
            let family_drops = Arc::new(AtomicUsize::new(0));
            let drops_worker = Arc::clone(&family_drops);

            let lib_ref = &library;
            std::thread::scope(|scope| {
                // Owned INSIDE `thread::scope`: drops before `scope` joins `handle` on any panic!
                let mut tx_guard = UnblockWorkerOnDrop {
                    tx: Some(tx),
                    stop_flag: Arc::clone(&stop_flag),
                    stop_notify: Arc::clone(&stop_notify),
                };
                let handle = scope.spawn(move || {
                    let (hooks, on_poll_idle) =
                        make_hooks(Arc::clone(&sf_worker), Arc::clone(&sn_worker));
                    TEST_STOP_WAIT_HOOKS.with(|cell| {
                        *cell.borrow_mut() = hooks;
                    });
                    let res = (|| -> Result<()> {
                        let device = Device { library: lib_ref, id: 0 };
                        let stream = Stream::new(device)?;
                        let head = Allocation::new(
                            device,
                            4 * SIDECAR_VOCAB * 4,
                            Tag::workspace(tag_name),
                        )?;
                        let backend = SidecarFixtureBackend {
                            library: lib_ref,
                            head: head.buffer,
                            stream: stream.raw,
                            profile: RefCell::new([0.0; 2]),
                            family_drops: drops_worker,
                            on_prefill: Box::new(|| Ok(())),
                            on_decode: Box::new(|| Ok(())),
                            on_poll_idle,
                            stop_signal: Some((sf_worker, sn_worker)),
                            elastic: None,
                            expert_map: None,
                        };
                        let stats = Mutex::new(serde_json::Value::Null);
                        let mut media = MediaAdmission::new(
                            cuteafd_engine::media::EmbeddingCache::new(0),
                            crate::shared::qwen::Encoder::Off,
                            4,
                        );
                        let health = crate::shared::api::EngineHealth::new();
                        let _health_guard = crate::shared::api::scope_engine_health(health);
                        let _console_guard =
                            console::scope_sidecar(Arc::new(console::EngineTotals::new()));
                        schedule_sidecar(
                            &backend,
                            &dir_path,
                            &mut rx,
                            &stats,
                            4,
                            Drafts::None,
                            DraftLength::default(),
                            vec![],
                            DecodeShareArgs { decode_share: 0.2 },
                            &PrefixArgs::sidecar_device_only(4),
                            LoopAbortConfig::default(),
                            SelectPlacement::Host,
                            &mut media,
                            None,
                            None,
                            || Ok(()),
                        )
                    })();
                    TEST_STOP_WAIT_HOOKS.with(|cell| {
                        *cell.borrow_mut() = None;
                    });
                    let _ = done_tx.send(res);
                });

                trigger(&tx_guard, &stop_flag, &stop_notify);

                let res = match done_rx.recv_timeout(Duration::from_secs(5)) {
                    Ok(res) => res,
                    Err(err) => {
                        // Drop sender BEFORE panicking/joining so worker unblocks cleanly.
                        drop(tx_guard);
                        panic!("{label}: production schedule_sidecar timed out with sender open ({err})");
                    }
                };
                assert!(
                    tx_guard.tx.as_ref().is_some(),
                    "{label}: request sender must still be held open until schedule_sidecar exits"
                );
                res.unwrap_or_else(|e| panic!("{label}: schedule_sidecar failed: {e:#}"));
                // Drop `tx` ONLY AFTER schedule_sidecar has already exited cleanly!
                drop(tx_guard.tx.take());
                handle.join().unwrap();
            });
            assert_eq!(family_drops.load(Ordering::SeqCst), 1, "{label}");
            assert!(!library.is_quarantined_after_failed_drain(), "{label}");
            Ok(())
        };

        // Scenario 1: Concurrent shutdown AFTER production idle-wait `tokio::select!` is genuinely
        // pending (synchronized via `await_with_pending_handshake`, zero `sleep`), with `tx` open!
        {
            let (pending_tx, pending_rx) = std::sync::mpsc::sync_channel::<()>(1);
            run_bounded_scenario(
                "concurrent-stop-after-pending",
                "test/stop-pending-head",
                Box::new(move |_, _| {
                    (
                        Some(TestStopWaitHooks {
                            on_enabled: None,
                            on_pending: Some(Box::new(move || {
                                let _ = pending_tx.send(());
                            })),
                        }),
                        None,
                    )
                }),
                Box::new(move |tx_guard, stop_flag, stop_notify| {
                    pending_rx
                        .recv_timeout(Duration::from_secs(5))
                        .expect("production schedule_sidecar must reach pending idle select");
                    assert!(
                        !tx_guard.tx.as_ref().unwrap().is_closed(),
                        "request sender must remain open while idle-wait is pending"
                    );
                    stop_flag.store(true, Ordering::Release);
                    stop_notify.notify_waiters();
                }),
            )?;
        }

        // Scenario 2: Shutdown fires AFTER `notified.as_mut().enable()` and BEFORE `stop_flag.load`
        // (zero lost wakeups) with `tx` held open and bounded completion deadline!
        run_bounded_scenario(
            "stop-after-enable-before-flag-load",
            "test/stop-enabled-head",
            Box::new(|sf_hook, sn_hook| {
                (
                    Some(TestStopWaitHooks {
                        on_enabled: Some(Box::new(move || {
                            sf_hook.store(true, Ordering::Release);
                            sn_hook.notify_waiters();
                        })),
                        on_pending: None,
                    }),
                    None,
                )
            }),
            Box::new(|_, _, _| {}),
        )?;

        // Scenario 3: Shutdown fires in `poll_idle()` right before entering the idle wait,
        // with `tx` held open and bounded completion deadline!
        run_bounded_scenario(
            "stop-in-poll-idle-before-wait",
            "test/stop-pre-idle-head",
            Box::new(|sf_idle, sn_idle| {
                (
                    None,
                    Some(Box::new(move || {
                        sf_idle.store(true, Ordering::Release);
                        sn_idle.notify_waiters();
                        Ok(())
                    })),
                )
            }),
            Box::new(|_, _, _| {}),
        )?;

        Ok(())
    }

    /// What a scheduler without a request did, in order.
    type Happened = std::sync::mpsc::Receiver<&'static str>;

    /// Waits for the next thing to happen; five seconds without one is a failure.
    #[track_caller]
    fn next_event(happened: &Happened) -> &'static str {
        happened.recv_timeout(Duration::from_secs(5)).expect("the scheduler sleeps on")
    }

    #[track_caller]
    fn assert_silent(happened: &Happened, when: &str) {
        let more: Vec<_> = std::iter::from_fn(|| happened.recv_timeout(Duration::from_millis(200)).ok()).take(8).collect();
        assert!(more.is_empty(), "{when}: {more:?}");
    }

    /// Serves `receive` on this thread until its senders are gone, and tells `events` about prefills, decode steps, idle polls and
    /// polls of the elastic pool. What the expert map does is the caller's.
    #[allow(clippy::too_many_arguments)]
    fn serve_fixture<'a>(library: &'a NativeLibrary, receive: &mut mpsc::Receiver<NativeRequest>, events: &std::sync::mpsc::Sender<&'static str>,
        stop_signal: Option<(Arc<std::sync::atomic::AtomicBool>, Arc<tokio::sync::Notify>)>, elastic: Option<Arc<tokio::sync::Notify>>,
        turn: Option<Arc<crate::shared::gpu_turn::GpuTurn>>, expert_map: Option<Box<dyn Fn(Boundary) -> Result<Next> + 'a>>) -> Result<()> {
        serve_fixture_ending(library, receive, events, stop_signal, elastic, turn, expert_map, Box::new(|| {}))
    }

    /// [`serve_fixture`], which calls `at_poll` in every `poll_idle`.
    #[allow(clippy::too_many_arguments)]
    fn serve_fixture_ending<'a>(library: &'a NativeLibrary, receive: &mut mpsc::Receiver<NativeRequest>, events: &std::sync::mpsc::Sender<&'static str>,
        stop_signal: Option<(Arc<std::sync::atomic::AtomicBool>, Arc<tokio::sync::Notify>)>, elastic: Option<Arc<tokio::sync::Notify>>,
        turn: Option<Arc<crate::shared::gpu_turn::GpuTurn>>, expert_map: Option<Box<dyn Fn(Boundary) -> Result<Next> + 'a>>,
        at_poll: Box<dyn Fn() + 'a>) -> Result<()> {
        let device = Device { library, id: 0 };
        let stream = Stream::new(device)?;
        let head = Allocation::new(device, 4 * SIDECAR_VOCAB * 4, Tag::workspace("test/idle-head"))?;
        let tell = |what: &'static str| { let events = events.clone(); move || { let _ = events.send(what); } };
        let (prefill, decode, idle, poll) = (tell("prefill"), tell("decode"), tell("poll_idle"), tell("elastic"));
        let backend = SidecarFixtureBackend {
            library,
            head: head.buffer,
            stream: stream.raw,
            profile: RefCell::new([0.0; 2]),
            family_drops: Arc::default(),
            on_prefill: Box::new(move || { prefill(); Ok(()) }),
            on_decode: Box::new(move || { decode(); Ok(()) }),
            on_poll_idle: Some(Box::new(move || { idle(); at_poll(); Ok(()) })),
            stop_signal,
            elastic: elastic.map(|wakeup| (wakeup, Box::new(poll) as Box<dyn Fn()>)),
            expert_map,
        };
        let dir = super::loop_abort_tests::byte_tokenizer();
        let mut media = MediaAdmission::new(cuteafd_engine::media::EmbeddingCache::new(0), crate::shared::qwen::Encoder::Off, 4);
        let _health_guard = crate::shared::api::scope_engine_health(crate::shared::api::EngineHealth::new());
        schedule(&backend, dir.path(), receive, &Mutex::new(serde_json::Value::Null), 1, Drafts::None, DraftLength::default(), vec![],
            DecodeShareArgs { decode_share: 0.2 }, &PrefixArgs::sidecar_device_only(1), LoopAbortConfig::default(), SelectPlacement::Host,
            &mut media, None, turn, || Ok(()))
    }

    /// With the lock of the tests that install a process-wide GPU turn: a scheduler without one of its own would take it.
    fn idle_fixture() -> Result<(std::sync::MutexGuard<'static, ()>, Fixture, Arc<NativeLibrary>)> {
        let turns = crate::shared::gpu_turn::test_process_gpu_turn_lock();
        let fixture = Fixture::build_for_tests()?;
        let library = Arc::new(fixture.load()?);
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        Ok((turns, fixture, library))
    }

    /// A launch without an online expert map sleeps as it always did: once idle it does nothing at all until the next request, the
    /// pool's ring or the stop signal. This test also passes with the three separate waits the scheduler had before #1778.
    #[test]
    fn an_idle_server_without_an_online_map_waits_as_before() -> Result<()> {
        for launch in ["plain", "paired", "stop signal", "elastic"] {
            let (_turns, _fixture, library) = idle_fixture()?;
            let stop = (launch == "stop signal").then(|| (Arc::new(std::sync::atomic::AtomicBool::new(false)), Arc::new(tokio::sync::Notify::new())));
            let ring = (launch == "elastic").then(|| Arc::new(tokio::sync::Notify::new()));
            let turn = (launch == "paired").then(|| Arc::new(crate::shared::gpu_turn::GpuTurn::new()));
            let (events, happened) = std::sync::mpsc::channel();
            let (tx, mut rx) = mpsc::channel(4);
            std::thread::scope(|scope| {
                // Dropped first if an assertion fails: then the server ends, too.
                let tx = tx;
                let server = scope.spawn({
                    let (stop, ring, library) = (stop.clone(), ring.clone(), &library);
                    move || serve_fixture(library, &mut rx, &events, stop, ring, turn, None)
                });
                // The pool is also polled before every admission and step, as often as the loop comes round.
                let served = |expected: &[&str]| for what in expected {
                    let mut event = next_event(&happened);
                    while event == "elastic" && *what != "elastic" { event = next_event(&happened); }
                    assert_eq!(event, *what, "{launch}");
                };
                let polls_end = || if launch == "elastic" { assert_eq!(next_event(&happened), "elastic"); };
                served(&["poll_idle"]);
                polls_end();
                assert_silent(&happened, launch);
                for _ in 0..2 {
                    let (request, _reply) = make_native_request("a", 2);
                    tx.blocking_send(request).unwrap();
                    served(&["prefill", "decode", "poll_idle"]);
                    polls_end();
                    assert_silent(&happened, launch);
                }
                if let Some(ring) = &ring {
                    // One ring, one service: at once, and again before it sleeps.
                    ring.notify_one();
                    served(&["elastic", "elastic"]);
                    assert_silent(&happened, launch);
                }
                if let Some((flag, notify)) = &stop {
                    flag.store(true, std::sync::atomic::Ordering::Release);
                    notify.notify_waiters();
                    server.join().unwrap().unwrap();
                    assert!(!tx.is_closed() || happened.try_recv().is_err(), "{launch}: nothing after the stop");
                } else {
                    drop(tx);
                    server.join().unwrap().unwrap();
                }
            });
        }
        Ok(())
    }

    /// The last decode step has used an expert that is not on the card, and no request follows. The server orders it, the transfer's end
    /// wakes it, it lands, comes back for the repack, commits, and is silent. The next request is served as ever.
    #[test]
    fn an_idle_server_orders_what_was_used_lands_it_and_is_silent() -> Result<()> {
        use crate::shared::experts::cache::test_pull_harness::{build_held_single_card_driver, seed_masked_misses, FIXTURE_COLD_EXPERT, FIXTURE_LAYER_ID};
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
        for paired in [false, true] {
            let (_turns, _fixture, library) = idle_fixture()?;
            let turn = paired.then(|| Arc::new(crate::shared::gpu_turn::GpuTurn::new()));
            let (held, committed) = (Arc::new(AtomicBool::new(true)), Arc::new(AtomicU64::new(0)));
            let (events, happened) = std::sync::mpsc::channel();
            let (asleep, sleeps) = std::sync::mpsc::channel();
            let (tx, mut rx) = mpsc::channel(4);
            std::thread::scope(|scope| {
                let tx = tx;
                let server = scope.spawn({
                    let (library, held, committed) = (&library, Arc::clone(&held), Arc::clone(&committed));
                    move || -> Result<()> {
                        let snapshot = tempfile::tempdir()?;
                        let (driver, _stream, _) = build_held_single_card_driver(library, snapshot.path(), "qwen4", held)?;
                        let observer = driver.observer();
                        let (driver, used) = (RefCell::new(driver), Cell::new(false));
                        TEST_STOP_WAIT_HOOKS.with(|cell| *cell.borrow_mut() = Some(TestStopWaitHooks {
                            on_enabled: None,
                            on_pending: Some(Box::new(move || { let _ = asleep.send(()); })),
                        }));
                        let idle = events.clone();
                        let map = |at: Boundary| {
                            let mut driver = driver.borrow_mut();
                            if at == Boundary::Idle {
                                let _ = idle.send("idle");
                                if !used.replace(true) { seed_masked_misses(&observer, FIXTURE_LAYER_ID, FIXTURE_COLD_EXPERT as u32, 8); }
                            }
                            let next = at.run(Some(&mut driver))?;
                            committed.store(driver.telemetry().swaps_committed, Ordering::Release);
                            Ok(next)
                        };
                        let served = serve_fixture(library, &mut rx, &events, None, None, turn, Some(Box::new(map)));
                        TEST_STOP_WAIT_HOOKS.with(|cell| *cell.borrow_mut() = None);
                        served
                    }
                });
                assert_eq!([next_event(&happened), next_event(&happened)], ["poll_idle", "idle"]);
                sleeps.recv_timeout(Duration::from_secs(5)).expect("the server does not sleep");
                assert_eq!(committed.load(Ordering::Acquire), 0, "the transfer is held");
                assert_silent(&happened, "only its ring wakes the server");
                held.store(false, Ordering::Release);
                let deadline = Instant::now() + Duration::from_secs(5);
                while committed.load(Ordering::Acquire) == 0 {
                    assert!(Instant::now() < deadline, "the swap is never committed");
                    std::thread::sleep(Duration::from_millis(1));
                }
                let boundaries = std::iter::from_fn(|| happened.recv_timeout(Duration::from_millis(50)).ok()).take(100).count();
                // One for the transfer, and more while the repack runs.
                assert!((1..=20).contains(&boundaries), "{boundaries} boundaries for one swap");
                assert_silent(&happened, "everything is committed");

                let (request, mut reply) = make_native_request("a", 1);
                tx.blocking_send(request).unwrap();
                assert_eq!([next_event(&happened), next_event(&happened), next_event(&happened)], ["prefill", "poll_idle", "idle"]);
                assert_silent(&happened, "after the request");
                assert!(std::iter::from_fn(|| reply.try_recv().ok()).any(|event| matches!(event, Ok(InferenceChunk::Finish { .. }))));
                drop(tx);
                server.join().unwrap().unwrap();
                assert_eq!(committed.load(Ordering::Acquire), 1);
            });
        }
        Ok(())
    }

    /// Requests first: no idle boundary before one that is here already, and none after one that came during a boundary, neither the half
    /// that orders nor another one, whatever rings. An error at either half ends the server as at any other boundary, and a server that
    /// is closed does not wait for a transfer.
    #[test]
    fn a_request_goes_before_an_idle_boundary_and_an_error_at_one_ends_the_server() -> Result<()> {
        for fails in [None, Some(Boundary::Idle), Some(Boundary::Order)] {
            let (_turns, _fixture, library) = idle_fixture()?;
            let (events, happened) = std::sync::mpsc::channel();
            let (tx, mut rx) = mpsc::channel(4);
            let (first, _first_reply) = make_native_request("a", 1);
            let (second, _second_reply) = make_native_request("b", 2);
            tx.blocking_send(first)?;
            // From the last to the first: nothing during the first two halves, the second request during the third, the end of all senders during
            // the fifth.
            let last = tx.clone();
            let (during, idle) = (RefCell::new(vec![(Some(tx), None), (None, None), (Some(last), Some(second)), (None, None), (None, None)]), events.clone());
            let ring = Arc::new(tokio::sync::Notify::new());
            let looks = Cell::new(0);
            let map = move |at: Boundary| {
                let _ = idle.send(match at {
                    Boundary::Idle => "idle",
                    Boundary::Order => "order",
                    Boundary::Land => "land",
                    Boundary::Tick => "tick",
                    Boundary::Hold | Boundary::Pump => "round",
                });
                if !matches!(at, Boundary::Idle | Boundary::Order) { return Ok(Next::default()); }
                looks.set(looks.get() + 1);
                anyhow::ensure!(looks.get() < 50, "the rings keep the request waiting");
                anyhow::ensure!(fails != Some(at), "injected failure at an idle boundary");
                if let Some((tx, request)) = during.borrow_mut().pop() {
                    if let (Some(tx), Some(request)) = (tx, request) { tx.try_send(request).unwrap(); }
                }
                ring.notify_one();
                Ok(Next { wake: Some(Arc::clone(&ring)), again: Some(Duration::ZERO) })
            };
            let served = serve_fixture(&library, &mut rx, &events, None, None, None, Some(Box::new(map)));
            drop(events);
            let happened: Vec<_> = happened.iter().collect();
            if let Some(fails) = fails {
                assert!(format!("{:#}", served.unwrap_err()).contains("injected failure at an idle boundary"));
                let halves: &[&str] = if fails == Boundary::Idle { &["idle"] } else { &["idle", "order"] };
                assert_eq!(happened, [&["poll_idle", "prefill", "land", "poll_idle"], halves].concat());
            } else {
                served?;
                assert_eq!(happened, ["poll_idle", "prefill", "land", "poll_idle", "idle", "order", "idle", "prefill", "land", "round", "round", "decode", "tick", "poll_idle", "idle", "order"]);
            }
        }
        Ok(())
    }

    /// A server whose senders are gone, or whose stop flag was set since the last look at it, ends without an idle boundary: one
    /// that fails would turn the shutdown into an engine failure.
    #[test]
    fn a_server_that_ends_meets_no_idle_boundary() -> Result<()> {
        for closed in [true, false] {
            let (_turns, _fixture, library) = idle_fixture()?;
            let (events, happened) = std::sync::mpsc::channel();
            let (tx, mut rx) = mpsc::channel(4);
            let flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let stop = Some((Arc::clone(&flag), Arc::new(tokio::sync::Notify::new())));
            let tx = RefCell::new(Some(tx));
            let map = |at: Boundary| { anyhow::ensure!(!matches!(at, Boundary::Idle | Boundary::Order), "an idle boundary of a server that ends"); Ok(Next::default()) };
            // `poll_idle` is the last thing before the boundary.
            serve_fixture_ending(&library, &mut rx, &events, stop, None, None, Some(Box::new(map)), Box::new(|| match closed {
                true => drop(tx.borrow_mut().take()),
                false => flag.store(true, std::sync::atomic::Ordering::Release),
            }))?;
            drop(events);
            assert_eq!(happened.iter().collect::<Vec<_>>(), ["poll_idle"], "closed: {closed}");
        }
        Ok(())
    }

    /// What is asked of the map's controller while nobody is served happens without a request: the server wakes for it, orders the moves
    /// of a goal, reports `locked` once it is reached, and is silent again. A request that comes together with a goal goes first.
    #[test]
    fn an_idle_server_follows_the_controller_of_its_map_and_a_request_goes_first() -> Result<()> {
        use crate::shared::experts::cache::{
            control::{ControllerHandle, Goal, Mode, ReportedMode},
            test_pull_harness::{build_single_card_driver, FIXTURE_COLD_EXPERT, FIXTURE_LAYER_ID, FIXTURE_OTHER_COLD_EXPERT},
        };
        let goal = |expert: usize| Goal::from_resident_maps([(FIXTURE_LAYER_ID, [expert].into())].into());
        let (_turns, _fixture, library) = idle_fixture()?;
        let (events, happened) = std::sync::mpsc::channel();
        let (asleep, sleeps) = std::sync::mpsc::channel();
        let (tell, told) = std::sync::mpsc::channel::<(ControllerHandle, Arc<std::sync::atomic::AtomicU64>)>();
        let (tx, mut rx) = mpsc::channel(4);
        let (with_goal, mut together) = mpsc::channel::<NativeRequest>(1);
        std::thread::scope(|scope| {
            let tx = tx;
            let server = scope.spawn({
                let (library, tx) = (&library, tx.downgrade());
                move || -> Result<()> {
                    let snapshot = tempfile::tempdir()?;
                    let (driver, _stream, _) = build_single_card_driver(library, snapshot.path(), "qwen4")?;
                    let (handle, ordered) = (driver.controller(), Arc::new(std::sync::atomic::AtomicU64::new(0)));
                    let _ = tell.send((handle.clone(), Arc::clone(&ordered)));
                    let driver = RefCell::new(driver);
                    TEST_STOP_WAIT_HOOKS.with(|cell| *cell.borrow_mut() = Some(TestStopWaitHooks {
                        on_enabled: None,
                        on_pending: Some(Box::new(move || { let _ = asleep.send(()); })),
                    }));
                    let idle = events.clone();
                    let together = RefCell::new(&mut together);
                    let map = |at: Boundary| {
                        if at == Boundary::Idle { let _ = idle.send("idle"); }
                        let next = at.run(Some(&mut driver.borrow_mut()))?;
                        ordered.store(driver.borrow().telemetry().swaps_requested, std::sync::atomic::Ordering::Release);
                        if let (Boundary::Idle, Ok(request)) = (at, together.borrow_mut().try_recv()) {
                            handle.set_goal(goal(FIXTURE_OTHER_COLD_EXPERT), Mode::Locked)?;
                            tx.upgrade().unwrap().try_send(request).unwrap();
                        }
                        Ok(next)
                    };
                    let served = serve_fixture(library, &mut rx, &events, None, None, None, Some(Box::new(map)));
                    TEST_STOP_WAIT_HOOKS.with(|cell| *cell.borrow_mut() = None);
                    served
                }
            });
            let (handle, ordered) = told.recv_timeout(Duration::from_secs(60)).expect("no driver");
            assert_eq!([next_event(&happened), next_event(&happened)], ["poll_idle", "idle"]);
            sleeps.recv_timeout(Duration::from_secs(5)).expect("the server does not sleep");
            let locked = |remaining: &str| {
                let deadline = Instant::now() + Duration::from_secs(10);
                loop {
                    let status = handle.status();
                    if status.reported_mode == ReportedMode::Locked && !status.pending_request {
                        assert_eq!((status.in_flight, status.ready_to_commit, status.settled_epoch), (0, 0, Some(status.map_epoch)));
                        return status;
                    }
                    assert!(Instant::now() < deadline, "{remaining}: {status:?}");
                    std::thread::sleep(Duration::from_millis(1));
                }
            };
            handle.set_mode(Mode::Locked);
            assert_eq!(locked("a mode is not taken over").map_epoch, 0);
            assert_eq!(next_event(&happened), "idle");
            assert_silent(&happened, "one boundary for a mode");

            handle.set_goal(goal(FIXTURE_COLD_EXPERT), Mode::Locked).unwrap();
            assert!(locked("a goal is not reached").map_epoch > 0);
            assert_eq!(ordered.load(std::sync::atomic::Ordering::Acquire), 1);
            let boundaries = std::iter::from_fn(|| happened.recv_timeout(Duration::from_millis(50)).ok()).take(100).count();
            assert!((2..=20).contains(&boundaries), "{boundaries} boundaries for one move");
            assert_silent(&happened, "the goal is reached");

            // The next idle boundary finds a goal and a request behind it.
            let (request, mut reply) = make_native_request("a", 1);
            with_goal.blocking_send(request).unwrap();
            handle.clear_goal();
            assert_eq!([next_event(&happened), next_event(&happened)], ["idle", "prefill"], "the request first");
            assert_eq!([next_event(&happened), next_event(&happened)], ["poll_idle", "idle"]);
            locked("the goal is not reached behind the request");
            assert!(std::iter::from_fn(|| reply.try_recv().ok()).any(|event| matches!(event, Ok(InferenceChunk::Finish { .. }))));
            drop(tx);
            server.join().unwrap().unwrap();
            assert_eq!(ordered.load(std::sync::atomic::Ordering::Acquire), 2);
        });
        Ok(())
    }

    /// Which arm ends an idle wait when several could, and that a ring that loses is kept.
    #[test]
    fn an_idle_wait_ends_with_the_request_first_and_only_by_arms_it_has() -> Result<()> {
        use std::sync::atomic::{AtomicBool, Ordering};
        use tokio::sync::Notify;
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
        let soon = Duration::from_millis(1);
        let wait = |arms: &IdleArms<'_>, rx: &mut mpsc::Receiver<u32>| runtime.block_on(async {
            tokio::time::timeout(Duration::from_millis(100), arms.wait(rx)).await.ok()
        });
        let (tx, mut rx) = mpsc::channel::<u32>(4);

        let none = IdleArms::default();
        assert!(none.only_a_request());
        assert_eq!(wait(&none, &mut rx), None, "sleeps on");

        let (elastic, experts) = (Notify::new(), Arc::new(Notify::new()));
        let arms = IdleArms { elastic: Some((&elastic, Duration::from_secs(60))), stop: None, experts: Next { wake: Some(Arc::clone(&experts)), again: None } };
        assert!(!arms.only_a_request());
        elastic.notify_one();
        experts.notify_one();
        tx.blocking_send(7)?;
        assert_eq!([wait(&arms, &mut rx), wait(&arms, &mut rx), wait(&arms, &mut rx), wait(&arms, &mut rx)],
            [Some(IdleEvent::Job(Some(7))), Some(IdleEvent::Elastic), Some(IdleEvent::Experts), None]);

        // The timers.
        let arms = IdleArms { experts: Next { wake: Some(Arc::clone(&experts)), again: Some(soon) }, ..Default::default() };
        assert_eq!(wait(&arms, &mut rx), Some(IdleEvent::Experts));
        let arms = IdleArms { elastic: Some((&elastic, soon)), ..Default::default() };
        assert_eq!(wait(&arms, &mut rx), Some(IdleEvent::Elastic));

        // A stop before the wait goes even before a request, which stays in the queue; one during it ends it.
        let (flag, stop) = (AtomicBool::new(true), Notify::new());
        let arms = IdleArms { stop: Some((&flag, &stop)), experts: Next { wake: Some(Arc::clone(&experts)), again: None }, ..Default::default() };
        experts.notify_one();
        tx.blocking_send(8)?;
        assert_eq!(wait(&arms, &mut rx), Some(IdleEvent::Stopped));
        flag.store(false, Ordering::Release);
        assert_eq!([wait(&arms, &mut rx), wait(&arms, &mut rx)], [Some(IdleEvent::Job(Some(8))), Some(IdleEvent::Experts)]);
        let (event, ()) = runtime.block_on(async { tokio::join!(arms.wait(&mut rx), async { stop.notify_waiters() }) });
        assert_eq!(event, IdleEvent::Stopped);

        // Closed: at once, although a transfer could still ring.
        drop(tx);
        assert_eq!(wait(&arms, &mut rx), Some(IdleEvent::Job(None)));
        Ok(())
    }

    /// Review #4813 Important 1: while primary decode requests are active, the
    /// scheduler loop must offer the paired `GpuTurn` ONCE per decode step (not
    /// twice via both an unconditional top-of-loop offer and the pre-decode offer).
    /// With a back-to-back sidecar constantly waiting on `GpuTurn::media()`, each
    /// primary decode step may grant at most 1 sidecar burst (never 2).
    #[test]
    fn primary_active_decode_offers_gpu_turn_once_per_step_not_twice() -> Result<()> {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        let head = Allocation::new(device, 4 * SIDECAR_VOCAB * 4, Tag::workspace("test/fair-head"))?;
        let dir = super::loop_abort_tests::byte_tokenizer();

        let turn = Arc::new(crate::shared::gpu_turn::GpuTurn::new());
        let (tx, mut rx) = mpsc::channel(4);
        const DECODE_TOKENS: usize = 24;
        let (req, mut ev) = make_native_request("a", DECODE_TOKENS);
        tx.blocking_send(req)?;
        drop(tx);

        let decode_steps = Arc::new(AtomicUsize::new(0));
        let prefill_done = Arc::new(AtomicBool::new(false));
        let decode_bursts = Arc::new(AtomicUsize::new(0));
        let stop_sidecar = Arc::new(AtomicBool::new(false));

        let prefill_done_hook = Arc::clone(&prefill_done);
        let turn_prefill_hook = Arc::clone(&turn);
        let decode_steps_hook = Arc::clone(&decode_steps);
        let turn_decode_hook = Arc::clone(&turn);
        let family_drops = Arc::new(AtomicUsize::new(0));
        let backend = SidecarFixtureBackend {
            library: &library,
            head: head.buffer,
            stream: stream.raw,
            profile: RefCell::new([0.0; 2]),
            family_drops,
            on_prefill: Box::new(move || {
                // Wait until the sidecar thread is parked on `GpuTurn::media()` so
                // the post-prefill `offer()` deterministically grants a burst even
                // under heavy host CPU load.
                let deadline = Instant::now() + Duration::from_secs(5);
                while !turn_prefill_hook.has_waiters() {
                    assert!(
                        Instant::now() < deadline,
                        "sidecar did not queue on GpuTurn::media() during prefill"
                    );
                    std::thread::yield_now();
                }
                prefill_done_hook.store(true, Ordering::Release);
                Ok(())
            }),
            on_decode: Box::new(move || {
                // Wait until the sidecar thread has re-entered `GpuTurn::media()`
                // before returning so fast mock decode steps cannot outrun the
                // sidecar thread under host CPU load and cause false fairness flakes.
                let deadline = Instant::now() + Duration::from_secs(5);
                while !turn_decode_hook.has_waiters() {
                    assert!(
                        Instant::now() < deadline,
                        "sidecar did not queue on GpuTurn::media() during decode"
                    );
                    std::thread::yield_now();
                }
                decode_steps_hook.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }),
            on_poll_idle: None,
            stop_signal: None,
            elastic: None,
            expert_map: None,
        };
        let stats = Mutex::new(serde_json::Value::Null);
        let mut media = MediaAdmission::new(
            cuteafd_engine::media::EmbeddingCache::new(0),
            crate::shared::qwen::Encoder::Off,
            4,
        );

        std::thread::scope(|scope| -> Result<()> {
            let turn_sidecar = Arc::clone(&turn);
            let prefill_done_s = Arc::clone(&prefill_done);
            let decode_bursts_s = Arc::clone(&decode_bursts);
            let stop_s = Arc::clone(&stop_sidecar);
            let sidecar = scope.spawn(move || {
                // Wait until primary has attached its SchedulerTurn and entered
                // active decoding before counting back-to-back bursts.
                while !turn_sidecar.is_scheduler_attached() && !stop_s.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
                while !stop_s.load(Ordering::Acquire) {
                    let guard = turn_sidecar.media();
                    if guard.closed {
                        break;
                    }
                    if prefill_done_s.load(Ordering::Acquire) {
                        decode_bursts_s.fetch_add(1, Ordering::SeqCst);
                    }
                    // Hold each burst briefly so any second back-to-back offer()
                    // inside the same primary loop iteration would deterministically
                    // grant a second burst before the next decode step.
                    std::thread::sleep(Duration::from_millis(2));
                }
            });

            let res = schedule(
                &backend,
                dir.path(),
                &mut rx,
                &stats,
                4,
                Drafts::None,
                DraftLength::default(),
                vec![],
                DecodeShareArgs { decode_share: 0.2 },
                &PrefixArgs::sidecar_device_only(4),
                LoopAbortConfig::default(),
                SelectPlacement::Host,
                &mut media,
                None,
                Some(Arc::clone(&turn)),
                || Ok(()),
            );
            stop_sidecar.store(true, Ordering::Release);
            sidecar.join().unwrap();
            res
        })?;

        let mut emitted = 0usize;
        while let Ok(item) = ev.try_recv() {
            match item? {
                InferenceChunk::Token { .. } => emitted += 1,
                InferenceChunk::Text { content_tokens, .. } => emitted += content_tokens,
                _ => {}
            }
        }
        assert_eq!(emitted, DECODE_TOKENS);
        let steps = decode_steps.load(Ordering::SeqCst);
        let bursts = decode_bursts.load(Ordering::SeqCst);
        assert_eq!(steps, DECODE_TOKENS - 1, "expected 1 prefill token + {} decode steps", DECODE_TOKENS - 1);
        // With 1 offer per active decode step (+ at most 1 final top-of-loop offer
        // after active empties before shutdown), bursts cannot exceed steps + 2.
        // A double-offer regression grants ~2 * steps bursts and fails immediately!
        assert!(
            bursts <= steps + 2,
            "double-offer regression: sidecar took {bursts} bursts during {steps} active decode steps (expected <= {})",
            steps + 2
        );
        assert!(
            bursts >= steps / 2,
            "fairness regression: sidecar took only {bursts} bursts during {steps} active decode steps"
        );
        Ok(())
    }

    /// Review #4844 / Mail #43954: prefill-only rounds (`active.is_empty()`,
    /// `!prefills.is_empty()`) must offer `GpuTurn` ONCE per prefill chunk
    /// (not twice via both top-of-loop and per-chunk offers), while truly idle
    /// rounds (`active.is_empty() && prefills.is_empty()`) still yield cleanly.
    #[test]
    fn primary_prefill_only_offers_gpu_turn_once_per_chunk_and_idle_yields_cleanly() -> Result<()> {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        // 240 bytes with `prefill_rows = 64` plans 4 chunks (60 tokens each).
        // Send 3 sequential prompts with `max_tokens = 1` (pure prefill: 0 decode steps),
        // exercising 3 * 3 = 9 inter-chunk outer-loop transitions where
        // `active.is_empty()` is true and `!prefills.is_empty()` is true, plus
        // truly-idle phases before, between, and after prompts.
        const PROMPT_LEN: usize = 240;
        const CHUNKS_PER_PROMPT: usize = 4;
        const PROMPTS: usize = 3;

        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        let head = Allocation::new(device, 4 * SIDECAR_VOCAB * 4, Tag::workspace("test/prefill-turn-head"))?;
        let dir = super::loop_abort_tests::byte_tokenizer();
        // Enable whitespace pre-tokenization so `"a ".repeat(PROMPT_LEN)` encodes to
        // exactly `PROMPT_LEN` tokens (splitting into `CHUNKS_PER_PROMPT` prefill chunks).
        let tok_path = dir.path().join("tokenizer.json");
        let mut tok_json: serde_json::Value = serde_json::from_slice(&std::fs::read(&tok_path)?)?;
        tok_json["pre_tokenizer"] = serde_json::json!({"type": "Whitespace"});
        std::fs::write(&tok_path, tok_json.to_string())?;

        let turn = Arc::new(crate::shared::gpu_turn::GpuTurn::new());
        let (tx, mut rx) = mpsc::channel(4);

        let prefill_chunks = Arc::new(AtomicUsize::new(0));
        let decode_steps = Arc::new(AtomicUsize::new(0));
        let counting_prefill = Arc::new(AtomicBool::new(false));
        let prefill_bursts = Arc::new(AtomicUsize::new(0));
        let idle_bursts = Arc::new(AtomicUsize::new(0));
        let stop_sidecar = Arc::new(AtomicBool::new(false));

        let prefill_chunks_hook = Arc::clone(&prefill_chunks);
        let counting_prefill_hook = Arc::clone(&counting_prefill);
        let turn_hook = Arc::clone(&turn);
        let decode_steps_hook = Arc::clone(&decode_steps);
        let family_drops = Arc::new(AtomicUsize::new(0));
        let backend = SidecarFixtureBackend {
            library: &library,
            head: head.buffer,
            stream: stream.raw,
            profile: RefCell::new([0.0; 2]),
            family_drops,
            on_prefill: Box::new(move || {
                let idx = prefill_chunks_hook.fetch_add(1, Ordering::SeqCst);
                let chunk_in_prompt = idx % CHUNKS_PER_PROMPT;
                if chunk_in_prompt + 1 == CHUNKS_PER_PROMPT {
                    // Stop counting BEFORE returning from the prompt's final chunk so
                    // post-prompt idle bursts are counted separately from prefill bursts.
                    counting_prefill_hook.store(false, Ordering::Release);
                    return Ok(());
                }
                // Wait until the sidecar thread is parked on `GpuTurn::media()` so
                // every inter-chunk `offer()` deterministically grants a burst.
                let deadline = Instant::now() + Duration::from_secs(5);
                while !turn_hook.has_waiters() {
                    assert!(Instant::now() < deadline, "sidecar did not queue on GpuTurn::media()");
                    std::thread::yield_now();
                }
                if chunk_in_prompt == 0 {
                    counting_prefill_hook.store(true, Ordering::Release);
                }
                Ok(())
            }),
            on_decode: Box::new(move || {
                decode_steps_hook.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }),
            on_poll_idle: None,
            stop_signal: None,
            elastic: None,
            expert_map: None,
        };
        let stats = Mutex::new(serde_json::Value::Null);
        let mut media = MediaAdmission::new(
            cuteafd_engine::media::EmbeddingCache::new(0),
            crate::shared::qwen::Encoder::Off,
            4,
        );

        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let (done_tx, done_rx) = std::sync::mpsc::sync_channel::<Result<()>>(1);
        std::thread::scope(|scope| -> Result<()> {
            let turn_sidecar = Arc::clone(&turn);
            let counting_s = Arc::clone(&counting_prefill);
            let prefill_bursts_s = Arc::clone(&prefill_bursts);
            let idle_bursts_s = Arc::clone(&idle_bursts);
            let stop_s = Arc::clone(&stop_sidecar);
            let sidecar = scope.spawn(move || {
                while !turn_sidecar.is_scheduler_attached() && !stop_s.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
                while !stop_s.load(Ordering::Acquire) {
                    let guard = turn_sidecar.media();
                    if guard.closed {
                        break;
                    }
                    if counting_s.load(Ordering::Acquire) {
                        prefill_bursts_s.fetch_add(1, Ordering::SeqCst);
                    } else {
                        idle_bursts_s.fetch_add(1, Ordering::SeqCst);
                    }
                    // Hold each burst briefly so a second back-to-back offer() inside
                    // the same outer-loop prefill iteration would grant a second burst.
                    std::thread::sleep(Duration::from_millis(2));
                }
            });

            let driver = scope.spawn(move || -> Result<()> {
                ready_rx
                    .recv_timeout(Duration::from_secs(5))
                    .expect("scheduler did not signal ready");
                // 1. Truly idle phase before any request: sidecar must take bursts cleanly.
                let deadline = Instant::now() + Duration::from_secs(5);
                while idle_bursts.load(Ordering::SeqCst) < 2 {
                    assert!(Instant::now() < deadline, "truly idle scheduler starved sidecar before first prompt");
                    std::thread::sleep(Duration::from_millis(1));
                }

                // 2. Run 3 sequential multi-chunk prefill-only prompts (`max_tokens = 1`).
                let prompt_text = "a ".repeat(PROMPT_LEN);
                for _ in 0..PROMPTS {
                    let (req, mut ev) = make_native_request(&prompt_text, 1);
                    tx.blocking_send(req)?;
                    let mut emitted = 0usize;
                    let mut seen_prompt_tokens = 0usize;
                    while let Some(item) = ev.blocking_recv() {
                        match item? {
                            InferenceChunk::Ready { prompt_usage, .. } => {
                                seen_prompt_tokens = prompt_usage.prompt_tokens;
                            }
                            InferenceChunk::Token { .. } => emitted += 1,
                            InferenceChunk::Text { content_tokens, .. } => emitted += content_tokens,
                            InferenceChunk::Finish { .. } => break,
                            _ => {}
                        }
                    }
                    assert_eq!(seen_prompt_tokens, PROMPT_LEN, "prompt must encode to {PROMPT_LEN} tokens");
                    assert_eq!(emitted, 1, "prefill-only prompt must emit its first token and retire");
                }

                // 3. Truly idle phase after prefill completes (tx still open): sidecar must
                //    continue acquiring bursts cleanly without starving.
                let after_prefill_idle = idle_bursts.load(Ordering::SeqCst);
                let deadline = Instant::now() + Duration::from_secs(5);
                while idle_bursts.load(Ordering::SeqCst) < after_prefill_idle + 2 {
                    assert!(Instant::now() < deadline, "truly idle scheduler starved sidecar after prefill");
                    std::thread::sleep(Duration::from_millis(1));
                }
                drop(tx);
                Ok(())
            });

            let res = schedule(
                &backend,
                dir.path(),
                &mut rx,
                &stats,
                4,
                Drafts::None,
                DraftLength::default(),
                vec![],
                DecodeShareArgs { decode_share: 0.2 },
                &PrefixArgs::sidecar_device_only(4),
                LoopAbortConfig::default(),
                SelectPlacement::Host,
                &mut media,
                None,
                Some(Arc::clone(&turn)),
                || {
                    let _ = ready_tx.send(());
                    Ok(())
                },
            );
            let _ = done_tx.send(res);
            let driver_res = driver.join().unwrap();
            stop_sidecar.store(true, Ordering::Release);
            sidecar.join().unwrap();
            driver_res?;
            done_rx.recv().unwrap()
        })?;

        assert_eq!(decode_steps.load(Ordering::SeqCst), 0, "max_tokens=1 must run prefill-only");
        assert_eq!(
            prefill_chunks.load(Ordering::SeqCst),
            PROMPTS * CHUNKS_PER_PROMPT,
            "expected {PROMPTS} prompts x {CHUNKS_PER_PROMPT} chunks"
        );
        let expected_inter_chunk_offers = PROMPTS * (CHUNKS_PER_PROMPT - 1);
        let bursts = prefill_bursts.load(Ordering::SeqCst);
        assert_eq!(
            bursts, expected_inter_chunk_offers,
            "prefill double-offer regression: sidecar took {bursts} bursts across {expected_inter_chunk_offers} inter-chunk transitions"
        );
        Ok(())
    }

    #[test]
    fn prefix_draft_warm_restore_immediate_draft_retained_turn_and_no_speculation() -> Result<()> {
        use crate::shared::speculation::dflash::{RingSpan, RingSpans, RING};
        use cuteafd_api::openai::probe::{Probe, ProbeSpec};
        use std::rc::Rc;

        const VOCAB: usize = SIDECAR_VOCAB;

        #[derive(Clone)]
        struct RingPlaced {
            len: usize,
            slot: i32,
            ring: Option<usize>,
            pages: Vec<u32>,
        }
        impl Placement for RingPlaced {
            fn len(&self) -> usize { self.len }
            fn set_len(&mut self, len: usize) { self.len = len; }
            fn units(&self) -> &[u32] { &self.pages }
            fn slot(&self) -> i32 { self.slot }
            fn spans(&self) -> &[cuteafd_core::MediaSpan] { &[] }
        }

        #[derive(Default)]
        struct RingDraft {
            ring: Option<usize>,
            inner: crate::shared::draft::state::DraftState,
        }
        impl DraftState for RingDraft {
            fn pending_rows(&self) -> usize {
                if self.ring.is_none() { 0 } else { self.inner.pending_rows() }
            }
            fn close(&mut self, token: u32) { self.inner.close(token); }
            fn restored(&mut self, frontier: usize) { self.inner.restored(frontier); }
        }

        #[derive(Debug, PartialEq, Eq)]
        enum Ev {
            Prepare(i32, bool, Option<usize>),
            RestoreMark(Option<usize>, RingSpan, usize),
            RestoreDraft(i32, usize, Option<usize>, bool),
            DraftCall(usize, usize, usize),
            Accept(i32, bool, Option<usize>, Option<usize>),
            CaptureMeta(Option<usize>, usize, RingSpan),
            Cancel(i32, Option<usize>),
        }

        struct RingFamily {
            spans: Rc<RingSpans>,
            events: Rc<RefCell<Vec<Ev>>>,
            fail_restore_once: Rc<Cell<bool>>,
            fail_bind_once: Rc<Cell<bool>>,
        }
        impl PrefixFamily<RingSpan> for RingFamily {
            type Placement = RingPlaced;
            fn layout(&self) -> FamilyLayout {
                FamilyLayout {
                    open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages,
                    page_rows: 64,
                    pages: 16,
                    page_bytes: 64,
                    mark_bytes: 64,
                    draft_bytes: 0,
                    draft_page_bytes: 0,
                    rule: ReuseRule::EXACT,
                    mark_store: MarkStore::Arena,
                    page_owners: PageOwners::Uniform,
                }
            }
            fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
                cuteafd_engine::prefix::FamilyKvTierSpec::test_only("prefix_draft_fixture", 64, true, false, false)
            }
            fn pages<'p>(&self, p: &'p RingPlaced) -> &'p [u32] { &p.pages }
            fn commit_point(&self, p: &RingPlaced) -> usize { p.len }
            fn bind(&self, _: &mut RingPlaced) -> Result<(), BoxError> {
                if self.fail_bind_once.replace(false) {
                    return Err("injected cold bind failure".into());
                }
                Ok(())
            }
            fn capture_meta(&self, p: &RingPlaced, len: usize) -> Result<RingSpan, BoxError> {
                let span = p.ring.and_then(|r| self.spans.until(r, len));
                self.events.borrow_mut().push(Ev::CaptureMeta(p.ring, len, span));
                Ok(span)
            }
            fn capture(&self, _: MarkSlot, _: &RingPlaced, _: usize) -> Result<(), BoxError> { Ok(()) }
            fn restore_with(
                &self,
                _: Option<&cuteafd_engine::prefix::Mark>,
                saved: Option<&RingSpan>,
                placement: &mut RingPlaced,
                plan: &cuteafd_engine::prefix::RestorePlan,
                _: &cuteafd_engine::prefix::RestoreContext<'_>,
            ) -> Result<(), BoxError> {
                let span = saved.copied().flatten();
                self.events.borrow_mut().push(Ev::RestoreMark(placement.ring, span, plan.resume()));
                if let Some(ring) = placement.ring {
                    self.spans.restore(ring, span, || {
                        if self.fail_restore_once.replace(false) {
                            Err("injected restore copy failure")
                        } else {
                            Ok(())
                        }
                    })?;
                }
                placement.len = plan.resume();
                Ok(())
            }
            fn restore(&self, _: Option<MarkSlot>, _: &mut RingPlaced, _: usize) -> Result<(), BoxError> {
                unreachable!("RingSpan metadata uses restore_with")
            }
            fn copy_rows(&self, _: TailCopy) -> Result<(), BoxError> { Ok(()) }
            fn drain(&self) -> Result<(), BoxError> { Ok(()) }
            fn page_segments(&self, _: u32) -> Vec<DeviceRange> { Vec::new() }
            fn mark_segments(&self, _: MarkSlot) -> Vec<DeviceRange> { Vec::new() }
        }

        struct RingBackend<'a> {
            library: &'a NativeLibrary,
            head: cuteafd_ffi::CuteafdDeviceBuffer,
            stream: *mut std::ffi::c_void,
            profile: RefCell<[f64; 2]>,
            spans: Rc<RingSpans>,
            free_rings: RefCell<Vec<usize>>,
            slot_rings: RefCell<Vec<Option<usize>>>,
            events: Rc<RefCell<Vec<Ev>>>,
            fail_restore_once: Rc<Cell<bool>>,
            fail_bind_once: Rc<Cell<bool>>,
            placement_calls: Cell<usize>,
            abort_calls: Cell<usize>,
        }
        impl<'a> RingBackend<'a> {
            fn write_logits(&self, rows: usize, token: usize) -> Result<DeviceLogits> {
                let mut bytes = Vec::with_capacity(rows * VOCAB * 4);
                for _ in 0..rows {
                    for v in 0..VOCAB {
                        let val: f32 = if v == token { 10.0 } else { 0.0 };
                        bytes.extend_from_slice(&val.to_le_bytes());
                    }
                }
                self.library.copy_h2d(self.head, &bytes)?;
                Ok(DeviceLogits { ptr: self.head.ptr, rows, vocab: VOCAB, stride: VOCAB, stream: self.stream, greedy: None })
            }
        }
        impl<'a> Backend<'a> for RingBackend<'a> {
            type Placement = RingPlaced;
            type Draft = RingDraft;
            type History = ();
            type Coordinates = ();
            type Encoder = crate::shared::qwen::Encoder;
            type Meta = RingSpan;
            type Prefix = RingFamily;

            fn geometry(&self) -> Geometry {
                Geometry { family: "qwen4", vocab_size: VOCAB, max_context: 256, slots: 2, prefill_rows: 64, decode_rows: 8 }
            }
            fn library(&self) -> &'a NativeLibrary { self.library }
            fn profile(&self) -> &RefCell<[f64; 2]> { &self.profile }
            fn prefix_cache(&self, _: &PrefixArgs, _: usize) -> Result<(RingFamily, PrefixCache<HostCopyEngine<'a>, RingSpan>)> {
                let family = RingFamily {
                    spans: Rc::clone(&self.spans),
                    events: Rc::clone(&self.events),
                    fail_restore_once: Rc::clone(&self.fail_restore_once),
                    fail_bind_once: Rc::clone(&self.fail_bind_once),
                };
                let cache = PrefixCache::new(
                    family.layout(),
                    PrefixConfig { entries: 8, mark_slots: 4, keep_logits: true, min_tokens: 1 },
                    None,
                )?;
                Ok((family, cache))
            }
            fn prepare(&self, job: NativeRequest, tokens: Vec<u32>) -> Result<(Prompt, RequestMedia, Vec<EncodeJob>)> {
                let keys = MediaKeys::new(&tokens, VOCAB as u32, &[])?;
                let media = RequestMedia::new(Vec::new(), 8, tokens.len())?;
                Ok((Prompt { job, tokens, keys }, media, Vec::new()))
            }
            fn probe_features(&self, _: &Prompt, _: &mut RequestMedia, _: &mut cuteafd_engine::media::EmbeddingCache, _: &Path) -> Result<()> { Ok(()) }
            fn coordinates(&self, _: &[u32], _: &NativeRequest, _: &RequestMedia) -> Result<()> { Ok(()) }
            fn prepare_admit(&self, slot: i32, neural: bool) -> Result<()> {
                let idx = usize::try_from(slot)?;
                if let Some(stale) = self.slot_rings.borrow_mut()[idx].take() {
                    self.free_rings.borrow_mut().push(stale);
                }
                let ring = if neural { self.free_rings.borrow_mut().pop() } else { None };
                if let Some(r) = ring {
                    self.spans.set(r, None);
                }
                self.slot_rings.borrow_mut()[idx] = ring;
                self.events.borrow_mut().push(Ev::Prepare(slot, neural, ring));
                Ok(())
            }
            fn abort_admit(&self, slot: i32) {
                self.abort_calls.set(self.abort_calls.get() + 1);
                if let Ok(idx) = usize::try_from(slot) {
                    if let Some(ring) = self.slot_rings.borrow_mut()[idx].take() {
                        self.free_rings.borrow_mut().push(ring);
                    }
                }
            }
            fn placement(&self, pages: Vec<u32>, slot: i32) -> RingPlaced {
                self.placement_calls.set(self.placement_calls.get() + 1);
                let ring = usize::try_from(slot).ok().and_then(|i| self.slot_rings.borrow()[i]);
                RingPlaced { len: 0, slot, ring, pages }
            }
            fn bind_request(&self, _: &mut RingPlaced, _: (), _: RequestMedia, _: &[u32], _: usize) -> Result<()> { Ok(()) }
            fn history(&self, _: &RingPlaced) {}
            fn restore_draft(&self, p: &RingPlaced, frontier: usize, _: &[u32], draft: &mut RingDraft) -> Result<()> {
                draft.ring = p.ring;
                let warm = p.ring.and_then(|r| self.spans.until(r, frontier)).map(|(first, _)| first);
                if let Some(first) = warm {
                    draft.inner.valid_from = first;
                    draft.inner.ready = true;
                } else {
                    draft.inner.restored(frontier);
                }
                self.events.borrow_mut().push(Ev::RestoreDraft(p.slot, frontier, warm, draft.inner.ready));
                Ok(())
            }
            fn require_live(&self) -> Result<()> { Ok(()) }
            fn prefill_device(&self, p: &mut RingPlaced, tokens: &[u32], logit_rows: usize, _: &cuteafd_engine::prefix::RefPagePool) -> Result<Option<DeviceLogits>> {
                p.len += tokens.len();
                Ok(if logit_rows > 0 { Some(self.write_logits(logit_rows, 1)?) } else { None })
            }
            fn verify_device(&self, seqs: &mut [(&mut RingPlaced, &[u32])], _: bool, _: &cuteafd_engine::prefix::RefPagePool) -> Result<Option<DeviceLogits>> {
                let mut rows = 0;
                for (p, t) in seqs.iter_mut() {
                    p.len += t.len();
                    rows += t.len();
                }
                Ok(Some(self.write_logits(rows, 1)?))
            }
            fn score_device(&self, _: &mut [(&mut RingPlaced, &[u32])], _: &cuteafd_engine::prefix::RefPagePool) -> Result<Option<DeviceLogits>> { unreachable!() }
            fn verify_bucket_rows(&self, rows: usize, _: bool) -> usize { rows }
            fn verify_attention_trace(&self, _: &[Vec<usize>], _: usize) -> crate::shared::speculation_trace::Deferred {
                crate::shared::speculation_trace::Deferred::new(|| serde_json::Value::Null)
            }
            fn prefill_draft(&self, p: &RingPlaced, start: usize, chunk: &[u32], next: Option<u32>, draft: &mut RingDraft) -> Result<()> {
                if let Some(r) = p.ring {
                    let staged = self.spans.writing((0..chunk.len()).map(|k| (r, start + k)));
                    self.spans.written(staged);
                    let first = self.spans.until(r, p.len).map_or(start, |(f, _)| f);
                    draft.inner.valid_from = first;
                    draft.inner.ready = true;
                    draft.inner.anchor = next;
                }
                Ok(())
            }
            fn draft(&self, seqs: &mut [DraftSeq<'_, RingPlaced, RingDraft>], _: &mut DraftTiming, _: &mut TokenSelector<'_>) -> Result<Vec<Vec<u32>>> {
                let mut out = vec![Vec::new(); seqs.len()];
                for (i, s) in seqs.iter().enumerate() {
                    if s.depth > 0 {
                        if let Some(r) = s.placement.ring {
                            self.events.borrow_mut().push(Ev::DraftCall(r, s.seq.inner.valid_from, s.placement.len));
                            out[i] = vec![1; s.depth];
                        }
                    }
                }
                Ok(out)
            }
            fn accept(&self, verified: &mut [Verified<'_, RingPlaced, RingDraft, ()>], _: bool) -> Result<()> {
                for v in verified.iter_mut() {
                    self.events.borrow_mut().push(Ev::Accept(
                        v.placement.slot,
                        v.finished,
                        v.neural_kept().map(|(k, _)| k),
                        v.placement.ring,
                    ));
                    if let Some((kept, next)) = v.neural_kept() {
                        if let Some(r) = v.placement.ring {
                            let staged = self.spans.writing((0..kept).map(|k| (r, v.start + k)));
                            self.spans.written(staged);
                            if !v.finished {
                                if let Some((first, _)) = self.spans.until(r, v.placement.len) {
                                    v.seq.inner.valid_from = first;
                                }
                                v.seq.inner.ready = true;
                                v.seq.inner.anchor = Some(next);
                            }
                        }
                    }
                }
                Ok(())
            }
            fn cancel(&self, p: &RingPlaced) -> Result<()> {
                let ring = usize::try_from(p.slot).ok().and_then(|i| self.slot_rings.borrow_mut()[i].take());
                if let Some(r) = ring {
                    self.free_rings.borrow_mut().push(r);
                }
                self.events.borrow_mut().push(Ev::Cancel(p.slot, ring));
                Ok(())
            }
        }

        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        let head = Allocation::new(device, 8 * VOCAB * 4, Tag::workspace("test/prefix-draft-head"))?;
        let dir = super::loop_abort_tests::byte_tokenizer();

        let spans = Rc::new(RingSpans::new(2, RING));
        let events = Rc::new(RefCell::new(Vec::new()));
        let fail_restore_once = Rc::new(Cell::new(false));
        let fail_bind_once = Rc::new(Cell::new(false));
        let backend = RingBackend {
            library: &library,
            head: head.buffer,
            stream: stream.raw,
            profile: RefCell::new([0.0; 2]),
            spans: Rc::clone(&spans),
            free_rings: RefCell::new(vec![1, 0]),
            slot_rings: RefCell::new(vec![None; 2]),
            events: Rc::clone(&events),
            fail_restore_once: Rc::clone(&fail_restore_once),
            fail_bind_once: Rc::clone(&fail_bind_once),
            placement_calls: Cell::new(0),
            abort_calls: Cell::new(0),
        };

        let drain_ev = |ev: &mut mpsc::UnboundedReceiver<std::result::Result<InferenceChunk, NativeFailure>>| -> (usize, bool, Option<String>) {
            let mut hit = 0;
            let mut done = false;
            let mut err = None;
            while let Some(item) = ev.blocking_recv() {
                match item {
                    Ok(InferenceChunk::Ready { prompt_usage, .. }) => hit = prompt_usage.prompt_cache_hit_tokens,
                    Ok(InferenceChunk::Finish { .. }) => { done = true; break; }
                    Ok(_) => {}
                    Err(e) => { err = Some(format!("{e:?}")); break; }
                }
            }
            (hit, done, err)
        };

        // Drive requests sequentially so each snapshot is retained before the next request probes it.
        let (tx, rx) = mpsc::channel(8);
        let stats = Mutex::new(serde_json::Value::Null);
        let mut media = MediaAdmission::new(
            cuteafd_engine::media::EmbeddingCache::new(0),
            crate::shared::qwen::Encoder::Off,
            4,
        );

        let (r1_hit, r2_hit, r3_hit, r4_hit, r5_hit) = std::thread::scope(|scope| {
            let mut rx = rx;
            let client = scope.spawn(move || {
                // Req 1: cold 8-token prompt ("abcdefgh"), max_tokens=3 -> retains Prompt(8) and Turn(10).
                let (mut r1, mut ev1) = make_native_request("abcdefgh", 3);
                r1.probe = Some(Probe::new(ProbeSpec { prompt_ids: Some(vec![2, 3, 4, 5, 6, 7, 8, 9]), ..Default::default() }));
                tx.blocking_send(r1).unwrap();
                let (h1, d1, e1) = drain_ev(&mut ev1);
                assert!(d1 && e1.is_none(), "req1: {e1:?}");

                // Req 2: exact whole-prompt hit on Prompt(8), max_tokens=3 -> must draft IMMEDIATELY with valid_from=0!
                let (mut r2, mut ev2) = make_native_request("abcdefgh", 3);
                r2.probe = Some(Probe::new(ProbeSpec { prompt_ids: Some(vec![2, 3, 4, 5, 6, 7, 8, 9]), ..Default::default() }));
                tx.blocking_send(r2).unwrap();
                let (h2, d2, e2) = drain_ev(&mut ev2);
                assert!(d2 && e2.is_none(), "req2: {e2:?}");

                // Req 3: prefix hit on Req 1's Turn(10) (prompt + 2 generated tokens [1, 1]) + 2 new suffix tokens!
                let (mut r3, mut ev3) = make_native_request("abcdefghijkl", 3);
                r3.probe = Some(Probe::new(ProbeSpec { prompt_ids: Some(vec![2, 3, 4, 5, 6, 7, 8, 9, 1, 1, 10, 11]), ..Default::default() }));
                tx.blocking_send(r3).unwrap();
                let (h3, d3, e3) = drain_ev(&mut ev3);
                assert!(d3 && e3.is_none(), "req3: {e3:?}");

                // Req 4: no_speculation probe on distinct 6-token prompt -> NO ring slot, Prompt(6) saved with RingSpan=None!
                let (mut r4, mut ev4) = make_native_request("uvwxyz", 2);
                r4.probe = Some(Probe::new(ProbeSpec {
                    prompt_ids: Some(vec![20, 21, 22, 23, 24, 25]),
                    no_speculation: true,
                    ..Default::default()
                }));
                tx.blocking_send(r4).unwrap();
                let (h4, d4, e4) = drain_ev(&mut ev4);
                assert!(d4 && e4.is_none(), "req4: {e4:?}");

                // Req 5: drafting request hitting Req 4's ringless Prompt(6) -> restores cold (valid_from=6, ready=false),
                // runs 1 plain decode step at pos=6, then drafts at pos=7 with valid_from=6!
                let (mut r5, mut ev5) = make_native_request("uvwxyz", 4);
                r5.probe = Some(Probe::new(ProbeSpec { prompt_ids: Some(vec![20, 21, 22, 23, 24, 25]), ..Default::default() }));
                tx.blocking_send(r5).unwrap();
                let (h5, d5, e5) = drain_ev(&mut ev5);
                assert!(d5 && e5.is_none(), "req5: {e5:?}");

                drop(tx);
                (h1, h2, h3, h4, h5)
            });

            let res = schedule(
                &backend,
                dir.path(),
                &mut rx,
                &stats,
                2,
                Drafts::Neural { depth: 2 },
                DraftLength { draft_length: Some(2), ..Default::default() },
                vec![],
                DecodeShareArgs { decode_share: 0.2 },
                &PrefixArgs::sidecar_device_only(2),
                LoopAbortConfig::default(),
                SelectPlacement::Host,
                &mut media,
                None,
                Some(Arc::new(crate::shared::gpu_turn::GpuTurn::new())),
                || Ok(()),
            );
            drop(rx);
            let out = client.join().unwrap();
            res.unwrap();
            out
        });
        assert_eq!((r1_hit, r2_hit, r3_hit, r4_hit, r5_hit), (0, 8, 10, 0, 6));
        assert_eq!(backend.free_rings.borrow().len(), 2, "all drafter ring slots must be returned");

        let evs = events.borrow();
        // Req 1 captured Prompt(8) with Some((0, 8)) AND committed its finished retained turn before Turn(10) with Some((0, 10))!
        assert!(evs.contains(&Ev::CaptureMeta(Some(0), 8, Some((0, 8)))), "Prompt(8) must capture full ring span: {evs:?}");
        assert!(evs.iter().any(|e| matches!(e, Ev::Accept(_, true, Some(_), Some(0)))),
            "finished retained turn must commit its last rows to the drafter ring: {evs:?}");
        assert!(evs.contains(&Ev::CaptureMeta(Some(0), 10, Some((0, 10)))), "Turn(10) must capture full ring span: {evs:?}");
        // Req 2 (whole-prompt hit at 8) restored warm Some((0, 8)) and IMMEDIATELY drafted at position 8 with valid_from=0!
        assert!(evs.contains(&Ev::RestoreMark(Some(0), Some((0, 8)), 8)), "Req 2 must restore warm ring span: {evs:?}");
        assert!(evs.contains(&Ev::RestoreDraft(0, 8, Some(0), true)), "Req 2 must be immediately ready on warm whole-prompt hit: {evs:?}");
        assert!(evs.contains(&Ev::DraftCall(0, 0, 8)), "Req 2 must draft immediately at pos 8 with valid_from=0: {evs:?}");
        // Req 3 (Turn(10) hit + 2 suffix tokens) restored Some((0, 10)) and drafted at pos 12 with unbroken valid_from=0!
        assert!(evs.contains(&Ev::RestoreMark(Some(0), Some((0, 10)), 10)), "Req 3 must restore Turn(10) warm ring span: {evs:?}");
        assert!(evs.contains(&Ev::DraftCall(0, 0, 12)), "Req 3 must extend restored turn context unbroken from 0 to 12: {evs:?}");
        // Req 4 (no_speculation) allocated NO ring and saved Prompt(6) with RingSpan=None!
        assert!(evs.contains(&Ev::Prepare(0, false, None)), "no_speculation must not take a drafter ring: {evs:?}");
        assert!(evs.contains(&Ev::CaptureMeta(None, 6, None)), "no_speculation snapshot must carry RingSpan=None: {evs:?}");
        // Req 5 (drafting hit on ringless Prompt(6)) restored cold (warm=None, ready=false) and never drafted at pos 6!
        assert!(evs.contains(&Ev::RestoreMark(Some(0), None, 6)), "Req 5 must see RingSpan=None from ringless snapshot: {evs:?}");
        assert!(evs.contains(&Ev::RestoreDraft(0, 6, None, false)), "Req 5 must start cold on ringless snapshot: {evs:?}");
        assert!(!evs.iter().any(|e| matches!(e, Ev::DraftCall(_, _, 6))), "cold whole-prompt hit must wait 1 step before drafting: {evs:?}");
        assert!(evs.contains(&Ev::DraftCall(0, 6, 7)), "after 1 plain step, cold hit drafts from valid_from=6 at pos=7: {evs:?}");
        drop(evs);

        // Phase B: restore-copy failure -> cold fallback reuses SAME prepared ring without double-pop,
        // AND failed admission (`bind` error) triggers `abort_admit` so the ring is never leaked!
        let (tx2, mut rx2) = mpsc::channel(8);
        let events2 = Rc::new(RefCell::new(Vec::new()));
        let fail_restore2 = Rc::new(Cell::new(false));
        let fail_bind2 = Rc::new(Cell::new(false));
        let backend2 = RingBackend {
            library: &library,
            head: head.buffer,
            stream: stream.raw,
            profile: RefCell::new([0.0; 2]),
            spans: Rc::new(RingSpans::new(2, RING)),
            free_rings: RefCell::new(vec![1, 0]),
            slot_rings: RefCell::new(vec![None; 2]),
            events: Rc::clone(&events2),
            fail_restore_once: Rc::clone(&fail_restore2),
            fail_bind_once: Rc::clone(&fail_bind2),
            placement_calls: Cell::new(0),
            abort_calls: Cell::new(0),
        };
        // First trigger a cold bind failure (`fail_bind_once = true`) -> abort_admit must reclaim ring!
        fail_bind2.set(true);
        let (mut bad_req, mut bad_ev) = make_native_request("abcdefgh", 1);
        bad_req.probe = Some(Probe::new(ProbeSpec { prompt_ids: Some(vec![2, 3, 4, 5, 6, 7, 8, 9]), ..Default::default() }));
        // Then seed Prompt(8), then trigger restore failure (`fail_restore_once` armed via a helper backend below).
        let (mut seed_req, mut seed_ev) = make_native_request("abcdefgh", 1);
        seed_req.probe = Some(Probe::new(ProbeSpec { prompt_ids: Some(vec![2, 3, 4, 5, 6, 7, 8, 9]), ..Default::default() }));
        tx2.try_send(bad_req)?;
        tx2.try_send(seed_req)?;
        drop(tx2);
        schedule(
            &backend2,
            dir.path(),
            &mut rx2,
            &stats,
            2,
            Drafts::Neural { depth: 2 },
            DraftLength { draft_length: Some(2), ..Default::default() },
            vec![],
            DecodeShareArgs { decode_share: 0.2 },
            &PrefixArgs::sidecar_device_only(2),
            LoopAbortConfig::default(),
            SelectPlacement::Host,
            &mut media,
            None,
            Some(Arc::new(crate::shared::gpu_turn::GpuTurn::new())),
            || Ok(()),
        )?;
        let (_, bad_done, bad_err) = drain_ev(&mut bad_ev);
        assert!(!bad_done && bad_err.is_some(), "injected bind failure must fail request");
        let (seed_hit, seed_done, seed_err) = drain_ev(&mut seed_ev);
        assert_eq!(seed_hit, 0);
        assert!(seed_done && seed_err.is_none(), "following request must succeed with reclaimed ring: {seed_err:?}");
        assert_eq!(backend2.abort_calls.get(), 1, "failed admission must call abort_admit exactly once");
        assert_eq!(backend2.free_rings.borrow().len(), 2, "abort_admit must return the prepared ring slot");

        // Phase C: restore failure inside `Prompt::admit_prefix` falls back to `admit_cold` with the SAME prepared ring
        // (`placement` called twice for one `prepare_admit`, zero ring leak, empty ring after fallback!).
        let (tx3, rx3) = mpsc::channel(8);
        let events3 = Rc::new(RefCell::new(Vec::new()));
        let fail_restore3 = Rc::new(Cell::new(true));
        let backend3 = RingBackend {
            library: &library,
            head: head.buffer,
            stream: stream.raw,
            profile: RefCell::new([0.0; 2]),
            spans: Rc::new(RingSpans::new(2, RING)),
            free_rings: RefCell::new(vec![1, 0]),
            slot_rings: RefCell::new(vec![None; 2]),
            events: Rc::clone(&events3),
            fail_restore_once: Rc::clone(&fail_restore3),
            fail_bind_once: Rc::new(Cell::new(false)),
            placement_calls: Cell::new(0),
            abort_calls: Cell::new(0),
        };
        // Req A (cold) seeds Prompt(8) (does not hit restore_with, so fail_restore_once stays armed!).
        // Req B matches Prompt(8), triggers restore_with failure -> falls back to admit_cold!
        let (mut ra, mut eva) = make_native_request("abcdefgh", 1);
        ra.probe = Some(Probe::new(ProbeSpec { prompt_ids: Some(vec![2, 3, 4, 5, 6, 7, 8, 9]), ..Default::default() }));
        let (mut rb, mut evb) = make_native_request("abcdefgh", 2);
        rb.probe = Some(Probe::new(ProbeSpec { prompt_ids: Some(vec![2, 3, 4, 5, 6, 7, 8, 9]), ..Default::default() }));
        std::thread::scope(|scope| {
            let mut rx3 = rx3;
            let client = scope.spawn(move || {
                tx3.blocking_send(ra).unwrap();
                let (ha, da, ea) = drain_ev(&mut eva);
                assert!(ha == 0 && da && ea.is_none(), "reqA: {ea:?}");
                tx3.blocking_send(rb).unwrap();
                let (hb, db, eb) = drain_ev(&mut evb);
                drop(tx3);
                (hb, db, eb)
            });
            let res = schedule(
                &backend3,
                dir.path(),
                &mut rx3,
                &stats,
                2,
                Drafts::Neural { depth: 2 },
                DraftLength { draft_length: Some(2), ..Default::default() },
                vec![],
                DecodeShareArgs { decode_share: 0.2 },
                &PrefixArgs::sidecar_device_only(2),
                LoopAbortConfig::default(),
                SelectPlacement::Host,
                &mut media,
                None,
                Some(Arc::new(crate::shared::gpu_turn::GpuTurn::new())),
                || Ok(()),
            );
            drop(rx3);
            let (hb, db, eb) = client.join().unwrap();
            res.unwrap();
            assert_eq!(hb, 0, "restore failure must fall back to cold resume=0");
            assert!(db && eb.is_none(), "cold fallback must complete cleanly: {eb:?}");
        });
        assert!(!fail_restore3.get(), "the warm restore must consume the injected failure");
        // 2 requests -> 2 prepare_admit calls, but 3 placement calls (Req A cold + Req B failed restore + Req B cold fallback)!
        let prepares = events3.borrow().iter().filter(|e| matches!(e, Ev::Prepare(..))).count();
        assert_eq!(prepares, 2, "restore fallback must NOT re-call prepare_admit or double-pop a ring");
        assert_eq!(backend3.placement_calls.get(), 3, "failed restore fallback must invoke placement again with the same prepared ring");
        assert_eq!(backend3.abort_calls.get(), 0);
        assert_eq!(backend3.free_rings.borrow().len(), 2, "all rings returned cleanly after restore fallback");
        // Req B's restore_draft saw cold (frontier=0, warm=None, ready=false) before prefilling fresh!
        assert!(events3.borrow().contains(&Ev::RestoreDraft(0, 0, None, false)));
        Ok(())
    }

    #[test]
    fn backend_hooks_publish_fingerprint_extended_stats_and_verify_timing() -> Result<()> {
        use cuteafd_api::openai::probe::verify_timing::{VerifyTiming, VerifyTimingRecord};
        use cuteafd_api::openai::probe::{Probe, ProbeSpec};
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct HookedBackend<'a> {
            inner: SidecarFixtureBackend<'a>,
            timing_calls: Arc<AtomicUsize>,
            idle_stats_seen: Arc<AtomicUsize>,
        }
        impl<'a> Backend<'a> for HookedBackend<'a> {
            type Placement = Placed;
            type Draft = Draft;
            type History = ();
            type Coordinates = ();
            type Encoder = crate::shared::qwen::Encoder;
            type Meta = ();
            type Prefix = SidecarFixtureFamily<'a>;

            fn geometry(&self) -> Geometry { self.inner.geometry() }
            fn system_fingerprint(&self) -> Option<String> { Some("glmf-fp-test".to_owned()) }
            fn extend_stats(&self, stats: &mut serde_json::Value, idle: bool) {
                stats["draft_ring_misses"] = serde_json::json!(0);
                if idle {
                    self.idle_stats_seen.fetch_add(1, Ordering::SeqCst);
                    stats["memory_ledger"] = serde_json::json!({"first_prefill_boundaries": []});
                }
            }
            fn supports_verify_timing(&self) -> bool { true }
            fn run_verify_timing(
                &self,
                _family: &Self::Prefix,
                _cache: &mut PrefixCache<HostCopyEngine<'a>, Self::Meta>,
                _selector: &mut TokenSelector<'a>,
                _free_slots: &mut Vec<i32>,
                _tokens: &[u32],
                _timing: &VerifyTiming,
            ) -> Result<VerifyTimingRecord> {
                self.timing_calls.fetch_add(1, Ordering::SeqCst);
                Ok(VerifyTimingRecord {
                    family: "glm5_flash".into(),
                    timing_scope: "test".into(),
                    samples: Vec::new(),
                })
            }
            fn library(&self) -> &'a NativeLibrary { self.inner.library() }
            fn profile(&self) -> &RefCell<[f64; 2]> { self.inner.profile() }
            fn prefix_cache(&self, args: &PrefixArgs, lanes: usize) -> Result<(Self::Prefix, PrefixCache<HostCopyEngine<'a>, ()>)> {
                self.inner.prefix_cache(args, lanes)
            }
            fn prepare(&self, job: NativeRequest, tokens: Vec<u32>) -> Result<(Prompt, RequestMedia, Vec<EncodeJob>)> {
                self.inner.prepare(job, tokens)
            }
            fn probe_features(&self, prompt: &Prompt, media: &mut RequestMedia, cache: &mut cuteafd_engine::media::EmbeddingCache, snapshot: &Path) -> Result<()> {
                self.inner.probe_features(prompt, media, cache, snapshot)
            }
            fn coordinates(&self, tokens: &[u32], job: &NativeRequest, media: &RequestMedia) -> Result<()> {
                self.inner.coordinates(tokens, job, media)
            }
            fn placement(&self, units: Vec<u32>, slot: i32) -> Self::Placement { self.inner.placement(units, slot) }
            fn bind_request(&self, placement: &mut Self::Placement, coords: (), media: RequestMedia, tokens: &[u32], resume: usize) -> Result<()> {
                self.inner.bind_request(placement, coords, media, tokens, resume)
            }
            fn history(&self, placement: &Self::Placement) { self.inner.history(placement) }
            fn require_live(&self) -> Result<()> { self.inner.require_live() }
            fn prefill_device(&self, placement: &mut Self::Placement, tokens: &[u32], logit_rows: usize, pool: &cuteafd_engine::prefix::RefPagePool) -> Result<Option<DeviceLogits>> {
                self.inner.prefill_device(placement, tokens, logit_rows, pool)
            }
            fn verify_device(&self, sequences: &mut [(&mut Self::Placement, &[u32])], speculative: bool, pool: &cuteafd_engine::prefix::RefPagePool) -> Result<Option<DeviceLogits>> {
                self.inner.verify_device(sequences, speculative, pool)
            }
            fn score_device(&self, sequences: &mut [(&mut Self::Placement, &[u32])], pool: &cuteafd_engine::prefix::RefPagePool) -> Result<Option<DeviceLogits>> {
                self.inner.score_device(sequences, pool)
            }
            fn verify_bucket_rows(&self, rows: usize, speculative: bool) -> usize { self.inner.verify_bucket_rows(rows, speculative) }
            fn verify_attention_trace(&self, contexts: &[Vec<usize>], rows: usize) -> crate::shared::speculation_trace::Deferred {
                self.inner.verify_attention_trace(contexts, rows)
            }
            fn prefill_draft(&self, placement: &Self::Placement, start: usize, chunk: &[u32], next: Option<u32>, draft: &mut Draft) -> Result<()> {
                self.inner.prefill_draft(placement, start, chunk, next, draft)
            }
            fn draft(&self, sequences: &mut [DraftSeq<'_, Self::Placement, Draft>], timing: &mut DraftTiming, selector: &mut TokenSelector<'_>) -> Result<Vec<Vec<u32>>> {
                self.inner.draft(sequences, timing, selector)
            }
            fn accept(&self, verified: &mut [Verified<'_, Self::Placement, Draft, ()>], speculative: bool) -> Result<()> {
                self.inner.accept(verified, speculative)
            }
        }

        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        let head = Allocation::new(device, 4 * SIDECAR_VOCAB * 4, Tag::workspace("test/hooked-head"))?;
        let dir = super::loop_abort_tests::byte_tokenizer();

        let timing_calls = Arc::new(AtomicUsize::new(0));
        let idle_stats_seen = Arc::new(AtomicUsize::new(0));
        let backend = HookedBackend {
            inner: SidecarFixtureBackend {
                library: &library,
                head: head.buffer,
                stream: stream.raw,
                profile: RefCell::new([0.0; 2]),
                family_drops: Arc::new(AtomicUsize::new(0)),
                on_prefill: Box::new(|| Ok(())),
                on_decode: Box::new(|| Ok(())),
                on_poll_idle: None,
                stop_signal: None,
                elastic: None,
                expert_map: None,
            },
            timing_calls: Arc::clone(&timing_calls),
            idle_stats_seen: Arc::clone(&idle_stats_seen),
        };

        let (tx, mut rx) = mpsc::channel(4);
        // Request 1: verify_timing probe on idle server.
        let timing: VerifyTiming = serde_json::from_value(serde_json::json!({"shapes": ["1x1"], "context": 16}))?;
        let probe = Probe::new(ProbeSpec { prompt_ids: Some(vec![1; 20]), verify_timing: Some(timing), ..Default::default() });
        let (mut timing_req, mut timing_ev) = make_native_request("a", 1);
        timing_req.probe = Some(probe.clone());
        tx.try_send(timing_req)?;
        // Request 2: ordinary 3-token generation verifying system_fingerprint + verify stats.
        let (gen_req, mut gen_ev) = make_native_request("a", 3);
        tx.try_send(gen_req)?;
        drop(tx);

        let stats = Mutex::new(serde_json::Value::Null);
        let mut media = MediaAdmission::new(
            cuteafd_engine::media::EmbeddingCache::new(0),
            crate::shared::qwen::Encoder::Off,
            4,
        );
        schedule(
            &backend,
            dir.path(),
            &mut rx,
            &stats,
            4,
            Drafts::None,
            DraftLength::default(),
            vec![],
            DecodeShareArgs { decode_share: 0.2 },
            &PrefixArgs::sidecar_device_only(4),
            LoopAbortConfig::default(),
            SelectPlacement::Host,
            &mut media,
            None,
            Some(Arc::new(crate::shared::gpu_turn::GpuTurn::new())),
            || Ok(()),
        )?;

        assert_eq!(timing_calls.load(Ordering::SeqCst), 1);
        assert!(probe.record().verify_timing.is_some());
        let mut timing_fp = None;
        while let Ok(item) = timing_ev.try_recv() {
            if let InferenceChunk::Ready { system_fingerprint, .. } = item? {
                timing_fp = system_fingerprint;
            }
        }
        assert_eq!(timing_fp.as_deref(), Some("glmf-fp-test"));

        let mut gen_fp = None;
        while let Ok(item) = gen_ev.try_recv() {
            if let InferenceChunk::Ready { system_fingerprint, .. } = item? {
                gen_fp = system_fingerprint;
            }
        }
        assert_eq!(gen_fp.as_deref(), Some("glmf-fp-test"));
        assert!(idle_stats_seen.load(Ordering::SeqCst) >= 1);
        let snap = stats.lock().unwrap().clone();
        assert_eq!(snap["draft_ring_misses"], 0);
        assert!(snap["memory_ledger"]["first_prefill_boundaries"].is_array());
        assert_eq!(snap["verify"]["verification_rounds"], 2);
        assert_eq!(snap["verify"]["output_tokens"], 2);
        Ok(())
    }

    #[test]
    fn publish_uses_caller_idle_and_runs_extend_stats_outside_stats_mutex() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        let copies = crate::shared::prefix::PrefixCopies::new(
            &library,
            vec![vec![crate::shared::prefix::Reader { device: 0, stream: stream.raw }]],
        )?;
        let family = SidecarFixtureFamily {
            _copies: copies,
            drops: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        };
        let cache = PrefixCache::<HostCopyEngine<'_>>::new(
            family.layout(),
            PrefixConfig { entries: 0, mark_slots: 0, keep_logits: false, min_tokens: 0 },
            None,
        )?;
        let media = MediaAdmission::new(
            cuteafd_engine::media::EmbeddingCache::new(0),
            crate::shared::qwen::Encoder::Off,
            4,
        );
        let verify = VerifyStats::new(4);
        let reserve = Reserve::new(PrefixArgs::sidecar_device_only(4).reserve.config(256)?, 64);
        let stats = Mutex::new(serde_json::json!({"sentinel": "previous"}));

        let mut seen_idle = None;
        let mut reader_saw_previous = false;
        publish(
            &stats,
            0,
            0,
            0,
            0,
            &cache,
            &media,
            None,
            &verify,
            &reserve,
            0,
            None,
            false,
            |snapshot, idle| {
                seen_idle = Some(idle);
                let prev = stats
                    .try_lock()
                    .expect("stats mutex must not be held while extend_stats runs");
                reader_saw_previous = prev["sentinel"] == "previous";
                snapshot["hook_idle"] = serde_json::json!(idle);
            },
        );
        assert_eq!(seen_idle, Some(false));
        assert!(reader_saw_previous);
        assert_eq!(stats.lock().unwrap()["hook_idle"], serde_json::json!(false));

        let mut seen_idle_2 = None;
        let mut reader_saw_busy_snapshot = false;
        publish(
            &stats,
            0,
            0,
            0,
            0,
            &cache,
            &media,
            None,
            &verify,
            &reserve,
            0,
            None,
            true,
            |snapshot, idle| {
                seen_idle_2 = Some(idle);
                let prev = stats
                    .try_lock()
                    .expect("stats mutex must not be held while extend_stats runs");
                reader_saw_busy_snapshot = prev["hook_idle"] == serde_json::json!(false);
                snapshot["hook_idle"] = serde_json::json!(idle);
            },
        );
        assert_eq!(seen_idle_2, Some(true));
        assert!(reader_saw_busy_snapshot);
        assert_eq!(stats.lock().unwrap()["hook_idle"], serde_json::json!(true));
        Ok(())
    }

    #[test]
    fn packed_prefill_budget_uses_current_chunk_end_for_long_prompts() -> Result<()> {
        use crate::shared::prefill_packing::{Limits, MemberOutcome, TableBudget};

        struct ChunkedPackedFamily<'a> {
            _copies: crate::shared::prefix::PrefixCopies<'a>,
        }
        impl PrefixFamily for ChunkedPackedFamily<'_> {
            type Placement = Placed;
            fn layout(&self) -> FamilyLayout {
                FamilyLayout {
                    open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages,
                    page_rows: 64,
                    pages: 32,
                    page_bytes: 64,
                    mark_bytes: 0,
                    draft_bytes: 0,
                    rule: ReuseRule::EXACT,
                    mark_store: MarkStore::Arena,
                    page_owners: PageOwners::Uniform,
                    draft_page_bytes: 0,
                }
            }
            fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
                cuteafd_engine::prefix::FamilyKvTierSpec::test_only("test_packed_chunk_end", 64, false, false, false)
            }
            fn pages<'p>(&self, p: &'p Placed) -> &'p [u32] { &p.pages }
            fn commit_point(&self, placement: &Placed) -> usize { placement.len }
            fn capture(&self, _: MarkSlot, _: &Placed, _: usize) -> Result<(), BoxError> { Ok(()) }
            fn restore(&self, _: Option<MarkSlot>, _: &mut Placed, _: usize) -> Result<(), BoxError> { Ok(()) }
            fn copy_rows(&self, _: TailCopy) -> Result<(), BoxError> { Ok(()) }
            fn drain(&self) -> Result<(), BoxError> { Ok(()) }
            fn page_segments(&self, _: u32) -> Vec<DeviceRange> { Vec::new() }
            fn mark_segments(&self, _: MarkSlot) -> Vec<DeviceRange> { Vec::new() }
        }

        struct ChunkedPackedBackend<'a> {
            inner: SidecarFixtureBackend<'a>,
            packed_passes: RefCell<Vec<Vec<(usize, usize)>>>,
            singleton_passes: RefCell<Vec<(usize, usize)>>,
            observed_ends: RefCell<Vec<usize>>,
        }
        impl<'a> Backend<'a> for ChunkedPackedBackend<'a> {
            type Placement = Placed;
            type Draft = Draft;
            type History = ();
            type Coordinates = ();
            type Encoder = crate::shared::qwen::Encoder;
            type Meta = ();
            type Prefix = ChunkedPackedFamily<'a>;

            fn geometry(&self) -> Geometry {
                Geometry {
                    family: "glm5_flash",
                    vocab_size: SIDECAR_VOCAB,
                    max_context: 512,
                    slots: 4,
                    prefill_rows: 64,
                    decode_rows: 4,
                }
            }
            fn library(&self) -> &'a NativeLibrary { self.inner.library() }
            fn profile(&self) -> &RefCell<[f64; 2]> { self.inner.profile() }
            fn prefix_cache(&self, _: &PrefixArgs, _: usize)
                -> Result<(Self::Prefix, PrefixCache<HostCopyEngine<'a>, ()>)> {
                let copies = crate::shared::prefix::PrefixCopies::new(
                    self.inner.library,
                    vec![vec![crate::shared::prefix::Reader { device: 0, stream: self.inner.stream }]],
                )?;
                let family = ChunkedPackedFamily { _copies: copies };
                let cache = PrefixCache::<HostCopyEngine<'a>>::new(
                    family.layout(),
                    PrefixConfig { entries: 0, mark_slots: 0, keep_logits: false, min_tokens: 0 },
                    None,
                )?;
                Ok((family, cache))
            }
            fn prepare(&self, job: NativeRequest, tokens: Vec<u32>) -> Result<(Prompt, RequestMedia, Vec<EncodeJob>)> {
                self.inner.prepare(job, tokens)
            }
            fn probe_features(&self, prompt: &Prompt, media: &mut RequestMedia, cache: &mut cuteafd_engine::media::EmbeddingCache, snapshot: &Path) -> Result<()> {
                self.inner.probe_features(prompt, media, cache, snapshot)
            }
            fn coordinates(&self, tokens: &[u32], job: &NativeRequest, media: &RequestMedia) -> Result<()> {
                self.inner.coordinates(tokens, job, media)
            }
            fn placement(&self, units: Vec<u32>, slot: i32) -> Placed { self.inner.placement(units, slot) }
            fn bind_request(&self, placement: &mut Placed, coords: (), media: RequestMedia, tokens: &[u32], resume: usize) -> Result<()> {
                self.inner.bind_request(placement, coords, media, tokens, resume)
            }
            fn history(&self, placement: &Placed) { self.inner.history(placement) }
            fn require_live(&self) -> Result<()> { self.inner.require_live() }
            fn packed_limits(&self) -> Option<Limits> {
                Some(Limits { rows: 128, chunk_rows: 64, max_context: 512, taps: None })
            }
            fn packed_table_budget(&self) -> Option<TableBudget> {
                Some(TableBudget([6, 0]))
            }
            fn packed_table_entries(&self, _placement: &Placed, end: usize) -> [usize; 2] {
                self.observed_ends.borrow_mut().push(end);
                [end.div_ceil(64), 0]
            }
            fn prefill_packed(
                &self,
                sequences: &mut [PrefillSeq<'_, Placed, Draft>],
                _pool: &cuteafd_engine::prefix::RefPagePool,
                on_logits: &mut dyn FnMut(usize, DeviceLogits) -> MemberOutcome,
            ) -> Result<Vec<Result<()>>> {
                let shapes: Vec<(usize, usize)> = sequences
                    .iter()
                    .map(|s| (s.start, s.tokens.len()))
                    .collect();
                self.packed_passes.borrow_mut().push(shapes);
                let mut outcomes = Vec::with_capacity(sequences.len());
                for (i, s) in sequences.iter_mut().enumerate() {
                    s.placement.len += s.tokens.len();
                    let outcome = if s.next.is_none() {
                        on_logits(i, self.inner.write_logits(1)?)?
                    } else {
                        Ok(())
                    };
                    outcomes.push(outcome);
                }
                Ok(outcomes)
            }
            fn prefill_device(&self, placement: &mut Placed, tokens: &[u32], logit_rows: usize, pool: &cuteafd_engine::prefix::RefPagePool) -> Result<Option<DeviceLogits>> {
                self.singleton_passes.borrow_mut().push((placement.len, tokens.len()));
                self.inner.prefill_device(placement, tokens, logit_rows, pool)
            }
            fn verify_device(&self, sequences: &mut [(&mut Placed, &[u32])], speculative: bool, pool: &cuteafd_engine::prefix::RefPagePool) -> Result<Option<DeviceLogits>> {
                self.inner.verify_device(sequences, speculative, pool)
            }
            fn score_device(&self, sequences: &mut [(&mut Placed, &[u32])], pool: &cuteafd_engine::prefix::RefPagePool) -> Result<Option<DeviceLogits>> {
                self.inner.score_device(sequences, pool)
            }
            fn verify_bucket_rows(&self, rows: usize, speculative: bool) -> usize { self.inner.verify_bucket_rows(rows, speculative) }
            fn verify_attention_trace(&self, contexts: &[Vec<usize>], rows: usize) -> crate::shared::speculation_trace::Deferred {
                self.inner.verify_attention_trace(contexts, rows)
            }
            fn prefill_draft(&self, placement: &Placed, start: usize, chunk: &[u32], next: Option<u32>, draft: &mut Draft) -> Result<()> {
                self.inner.prefill_draft(placement, start, chunk, next, draft)
            }
            fn draft(&self, sequences: &mut [DraftSeq<'_, Placed, Draft>], timing: &mut DraftTiming, selector: &mut TokenSelector<'_>) -> Result<Vec<Vec<u32>>> {
                self.inner.draft(sequences, timing, selector)
            }
            fn accept(&self, verified: &mut [Verified<'_, Placed, Draft, ()>], speculative: bool) -> Result<()> {
                self.inner.accept(verified, speculative)
            }
        }

        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        let head = Allocation::new(device, 4 * SIDECAR_VOCAB * 4, Tag::workspace("test/packed-head"))?;
        let dir = super::loop_abort_tests::byte_tokenizer();
        let tok_path = dir.path().join("tokenizer.json");
        let mut tok_json: serde_json::Value = serde_json::from_slice(&std::fs::read(&tok_path)?)?;
        tok_json["pre_tokenizer"] = serde_json::json!({"type": "Whitespace"});
        std::fs::write(&tok_path, tok_json.to_string())?;

        let backend = ChunkedPackedBackend {
            inner: SidecarFixtureBackend {
                library: &library,
                head: head.buffer,
                stream: stream.raw,
                profile: RefCell::new([0.0; 2]),
                family_drops: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                on_prefill: Box::new(|| Ok(())),
                on_decode: Box::new(|| Ok(())),
                on_poll_idle: None,
                stop_signal: None,
                elastic: None,
                expert_map: None,
            },
            packed_passes: RefCell::new(Vec::new()),
            singleton_passes: RefCell::new(Vec::new()),
            observed_ends: RefCell::new(Vec::new()),
        };

        let (tx, mut rx) = mpsc::channel(4);
        let prompt_a = "a ".repeat(256);
        let prompt_b = "b ".repeat(256);
        let (req_a, mut ev_a) = make_native_request(&prompt_a, 1);
        let (req_b, mut ev_b) = make_native_request(&prompt_b, 1);
        tx.try_send(req_a)?;
        tx.try_send(req_b)?;
        drop(tx);

        let stats = Mutex::new(serde_json::Value::Null);
        let mut media = MediaAdmission::new(
            cuteafd_engine::media::EmbeddingCache::new(0),
            crate::shared::qwen::Encoder::Off,
            4,
        );
        schedule(
            &backend,
            dir.path(),
            &mut rx,
            &stats,
            4,
            Drafts::None,
            DraftLength::default(),
            vec![],
            DecodeShareArgs { decode_share: 0.2 },
            &PrefixArgs::sidecar_device_only(4),
            LoopAbortConfig::default(),
            SelectPlacement::Host,
            &mut media,
            None,
            Some(Arc::new(crate::shared::gpu_turn::GpuTurn::new())),
            || Ok(()),
        )?;

        for ev in [&mut ev_a, &mut ev_b] {
            let mut finished = false;
            while let Ok(item) = ev.try_recv() {
                if matches!(item?, InferenceChunk::Finish { .. }) {
                    finished = true;
                }
            }
            assert!(finished, "both long prompts must finish cleanly");
        }
        assert_eq!(
            *backend.packed_passes.borrow(),
            vec![
                vec![(0, 64), (0, 64)],
                vec![(64, 64), (64, 64)],
                vec![(128, 64), (128, 64)],
            ],
            "chunks whose combined chunk-end table entries fit the budget must pack together"
        );
        assert_eq!(
            *backend.singleton_passes.borrow(),
            vec![(192, 64), (192, 64)],
            "only the final chunk whose combined end entries exceed the budget should split"
        );
        assert!(backend.observed_ends.borrow().contains(&64));
        assert!(backend.observed_ends.borrow().contains(&128));
        assert!(backend.observed_ends.borrow().contains(&192));
        assert!(backend.observed_ends.borrow().contains(&256));
        Ok(())
    }

    #[test]
    fn decode_round_guards_selector_and_terminally_drains_or_quarantines_before_recycling() -> Result<()> {
        use crate::shared::memory::device::{Allocation, Device, Stream};
        use cuteafd_core::memory_layout::Tag;
        use cuteafd_engine::prefix::{BoxError, FamilyLayout, MarkSlot, MarkStore, PageOwners, PrefixConfig, ReuseRule, TailCopy};
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use std::cell::Cell;

        const VOCAB: usize = 8;

        #[derive(Clone)]
        struct Placed { len: usize, slot: i32, pages: Vec<u32> }
        impl Placement for Placed {
            fn len(&self) -> usize { self.len }
            fn set_len(&mut self, len: usize) { self.len = len; }
            fn units(&self) -> &[u32] { &self.pages }
            fn slot(&self) -> i32 { self.slot }
            fn spans(&self) -> &[cuteafd_core::MediaSpan] { &[] }
        }

        #[derive(Default)]
        struct Draft;
        impl DraftState for Draft {
            fn pending_rows(&self) -> usize { 0 }
            fn close(&mut self, _: u32) {}
        }

        struct GuardedFamily {
            events: std::rc::Rc<RefCell<Vec<&'static str>>>,
            quarantined: std::rc::Rc<Cell<bool>>,
        }
        impl PrefixFamily for GuardedFamily {
            type Placement = Placed;
            fn layout(&self) -> FamilyLayout {
                FamilyLayout {
                    open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages,
                    page_rows: 64,
                    pages: 4,
                    page_bytes: 64,
                    mark_bytes: 0,
                    draft_bytes: 0,
                    rule: ReuseRule::EXACT,
                    mark_store: MarkStore::Arena,
                    page_owners: PageOwners::Uniform,
                    draft_page_bytes: 0,
                }
            }
            fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
                cuteafd_engine::prefix::FamilyKvTierSpec::test_only("guarded_fixture", 64, false, false, false)
            }
            fn pages<'p>(&self, placement: &'p Placed) -> &'p [u32] { &placement.pages }
            fn commit_point(&self, placement: &Placed) -> usize { placement.len }
            fn capture(&self, _: MarkSlot, _: &Placed, _: usize) -> Result<(), BoxError> { Ok(()) }
            fn restore(&self, _: Option<MarkSlot>, _: &mut Placed, _: usize) -> Result<(), BoxError> { Ok(()) }
            fn copy_rows(&self, _: TailCopy) -> Result<(), BoxError> { Ok(()) }
            fn drain(&self) -> Result<(), BoxError> {
                self.events.borrow_mut().push("family_drain");
                if self.quarantined.get() {
                    return Err("storage retained after failed compute drain".into());
                }
                Ok(())
            }
            fn page_segments(&self, _: u32) -> Vec<cuteafd_hostcache::copy::DeviceRange> { Vec::new() }
            fn mark_segments(&self, _: MarkSlot) -> Vec<cuteafd_hostcache::copy::DeviceRange> { Vec::new() }
        }

        #[derive(Clone, Copy)]
        enum VerifyFault { Typed, Latched }

        struct GuardedBackend<'a> {
            verify_fault: Option<VerifyFault>,
            library: &'a NativeLibrary,
            head: cuteafd_ffi::CuteafdDeviceBuffer,
            stream: *mut std::ffi::c_void,
            profile: RefCell<[f64; 2]>,
            fail_compute_drain: bool,
            terminal: Cell<bool>,
            quarantined: std::rc::Rc<Cell<bool>>,
            events: std::rc::Rc<RefCell<Vec<&'static str>>>,
        }
        impl<'a> Backend<'a> for GuardedBackend<'a> {
            type Placement = Placed;
            type Draft = Draft;
            type History = ();
            type Coordinates = ();
            type Encoder = crate::shared::qwen::Encoder;
            type Meta = ();
            type Prefix = GuardedFamily;
            fn geometry(&self) -> Geometry {
                Geometry { family: "guarded_fixture", vocab_size: VOCAB, max_context: 256, slots: 4, prefill_rows: 64, decode_rows: 4 }
            }
            fn library(&self) -> &'a NativeLibrary { self.library }
            fn profile(&self) -> &RefCell<[f64; 2]> { &self.profile }
            fn prefix_cache(&self, _: &PrefixArgs, _: usize) -> Result<(GuardedFamily, PrefixCache<HostCopyEngine<'a>, ()>)> { unreachable!() }
            fn prepare(&self, _: NativeRequest, _: Vec<u32>) -> Result<(Prompt, RequestMedia, Vec<EncodeJob>)> { unreachable!() }
            fn probe_features(&self, _: &Prompt, _: &mut RequestMedia, _: &mut cuteafd_engine::media::EmbeddingCache, _: &Path) -> Result<()> { unreachable!() }
            fn coordinates(&self, _: &[u32], _: &NativeRequest, _: &RequestMedia) -> Result<()> { Ok(()) }
            fn placement(&self, pages: Vec<u32>, slot: i32) -> Placed { Placed { len: 0, slot, pages } }
            fn bind_request(&self, _: &mut Placed, _: (), _: RequestMedia, _: &[u32], _: usize) -> Result<()> { Ok(()) }
            fn history(&self, _: &Placed) {}
            fn require_live(&self) -> Result<()> {
                anyhow::ensure!(!self.terminal.get(), "terminal after failed guarded consumer");
                Ok(())
            }
            fn prefill_device(&self, _: &mut Placed, _: &[u32], _: usize, _: &cuteafd_engine::prefix::RefPagePool) -> Result<Option<DeviceLogits>> { unreachable!() }
            async fn verify_device_async(&self, sequences: &mut [(&mut Placed, &[u32])], spec: bool,
                pool: &cuteafd_engine::prefix::RefPagePool) -> Result<Option<DeviceLogits>> {
                self.events.borrow_mut().push("target_wait");
                tokio::task::yield_now().await;
                if let Some(fault) = self.verify_fault {
                    let error = anyhow::anyhow!("async verify failed");
                    return match fault {
                        VerifyFault::Typed => Err(error.context(lanes::UnprovenDrain)),
                        VerifyFault::Latched => {
                            self.library.quarantine_module_after_failed_drain();
                            Err(error)
                        }
                    };
                }
                self.verify_device(sequences, spec, pool)
            }
            fn verify_device(&self, sequences: &mut [(&mut Placed, &[u32])], _: bool, _: &cuteafd_engine::prefix::RefPagePool) -> Result<Option<DeviceLogits>> {
                self.events.borrow_mut().push("verify_device");
                // Deliberately report 2 rows so a capacity-1 selector fails inside `selector.select`
                // after `verify_device` has already queued compute work.
                let rows: usize = sequences.iter().map(|(_, t)| t.len()).sum();
                Ok(Some(DeviceLogits { ptr: self.head.ptr, rows, vocab: VOCAB, stride: VOCAB, stream: self.stream, greedy: None }))
            }
            fn score_device(&self, _: &mut [(&mut Placed, &[u32])], _: &cuteafd_engine::prefix::RefPagePool) -> Result<Option<DeviceLogits>> { unreachable!() }
            fn verify_bucket_rows(&self, rows: usize, _: bool) -> usize { rows }
            fn verify_attention_trace(&self, _: &[Vec<usize>], _: usize) -> crate::shared::speculation_trace::Deferred {
                crate::shared::speculation_trace::Deferred::new(|| serde_json::Value::Null)
            }
            fn prefill_draft(&self, _: &Placed, _: usize, _: &[u32], _: Option<u32>, _: &mut Draft) -> Result<()> { Ok(()) }
            fn draft(&self, _: &mut [DraftSeq<'_, Placed, Draft>], _: &mut DraftTiming, _: &mut TokenSelector<'_>) -> Result<Vec<Vec<u32>>> { unreachable!() }
            fn accept(&self, _: &mut [Verified<'_, Placed, Draft, ()>], _: bool) -> Result<()> { Ok(()) }
            fn cancel(&self, _: &Placed) -> Result<()> {
                self.events.borrow_mut().push("cancel");
                anyhow::ensure!(!self.quarantined.get(), "storage retained after failed compute drain");
                Ok(())
            }
            fn guard_step_consumer<T>(&self, body: impl FnOnce() -> Result<T>) -> Result<T> where Self: Sized {
                self.events.borrow_mut().push("guard_enter");
                let res = body();
                if res.is_err() {
                    self.events.borrow_mut().push("compute_drain");
                    self.terminal.set(true);
                    if self.fail_compute_drain {
                        self.quarantined.set(true);
                    }
                }
                res
            }
        }

        let fixture = Fixture::build_for_tests()?;
        let dir = loop_abort_tests::byte_tokenizer();
        for (fail_compute_drain, verify_fault) in [
            (false, None), (true, None), (false, Some(VerifyFault::Typed)), (false, Some(VerifyFault::Latched)),
        ] {
            let library = fixture.load()?;
            fixture.configure_memory(&library, 0, 1 << 30)?;
            fixture.immediate_copies(&library)?;
            let device = Device { library: &library, id: 0 };
            let stream = Stream::new(device)?;
            let head = Allocation::new(device, 4 * VOCAB * 4, Tag::workspace("test/guarded-head"))?;
            let events = std::rc::Rc::new(RefCell::new(Vec::new()));
            let quarantined = std::rc::Rc::new(Cell::new(false));
            let engine = GuardedBackend {
                verify_fault,
                library: &library,
                head: head.buffer,
                stream: stream.raw,
                profile: RefCell::new([0.0; 2]),
                fail_compute_drain,
                terminal: Cell::new(false),
                quarantined: std::rc::Rc::clone(&quarantined),
                events: std::rc::Rc::clone(&events),
            };
            let geometry = engine.geometry();
            let family = GuardedFamily {
                events: std::rc::Rc::clone(&events),
                quarantined: std::rc::Rc::clone(&quarantined),
            };
            let mut cache = PrefixCache::<HostCopyEngine<'_>>::new(family.layout(), PrefixConfig {
                entries: 2, mark_slots: 0, keep_logits: false, min_tokens: 0,
            }, None)?;
            // Selector capacity = 1 while active batch has 2 requests -> `selector.select` fails
            // inside `guard_step_consumer` AFTER `verify_device` succeeded!
            let mut selector = TokenSelector::new(&library, SelectPlacement::Host, VOCAB, 1)?;
            let mut active = Vec::new();
            let mut receivers = Vec::new();
            let mut owned_pages = Vec::new();
            for slot in 0..2i32 {
                let (job, rx) = testing::native_request("", 16);
                let loop_abort = LoopAbortConfig { run: 0, copies: 8, fast_span: 0, fast_copies: 8 }
                    .guard(job.finish_detail.clone(), slot as u64 + 1);
                let lease = cuteafd_engine::reserve::KvReserve::new(
                    cuteafd_engine::reserve::ReserveConfig::new(16_384, 0, -1, 1_000_000)?, 1,
                ).lease(0, 16, 1, usize::MAX)?;
                let placement = cache.admit_cold(&family, 4, 64, |pages| Placed { len: 4, slot, pages })?.placement;
                owned_pages.push(placement.pages[0]);
                active.push(Active {
                    job, history: vec![1; 4], keyed_history: vec![1; 4], constraint: None,
                    placement, draft: Draft, proposed: 0, accepted: 0, cycles: 0, turn: None,
                    capacity: 256, lease, next: 1,
                    output: Output::for_family("qwen4", dir.path())?,
                    generated: 0, started: Instant::now(), id: slot as u64 + 1,
                    ticket: console::Ticket::new(slot as u64 + 1, 0, None), loop_abort, looped: false,
                    pending_prompt_capture: None,
                });
                receivers.push(rx);
            }
            let lanes = crate::shared::serve::lanes::LaneSet::default();
            let runtime = tokio::runtime::Builder::new_current_thread().build()?;
            let mut lane = DecodeLane { steps: 0, trace_round: 0, verify_s: 0.0, timing: DraftTiming::default(), stats: VerifyStats::new(geometry.decode_rows) };
            let (mut free, mut trace, mut accepted, mut policy) = (Vec::new(), None, AcceptedEvents::default(), None);
            let err = runtime.block_on(lanes.run_one(|lease| decode_round(
                lease, &engine, &geometry, Drafts::None, &mut lane, &mut active, &mut policy,
                &mut selector, &mut cache, &family, &mut free, &mut trace, &mut accepted,
                Instant::now(), false,
            ))).expect_err("terminal guarded selection failure must propagate out of decode_round");
            if verify_fault.is_some() {
                assert!(err.is::<lanes::UnprovenDrain>());
                assert!(format!("{err:#}").contains("async verify failed"));
                assert!(engine.require_live().is_ok() && library.is_quarantined_after_failed_drain());
                assert_eq!(events.borrow().as_slice(), ["target_wait"]);
                assert_eq!(active.len(), 2);
                assert!(free.is_empty());
                for page in owned_pages { assert_eq!(cache.pool().refs(page), 1); }
                for mut rx in receivers {
                    assert!(matches!(rx.try_recv(), Err(mpsc::error::TryRecvError::Empty)));
                }
                continue;
            }
            assert!(
                format!("{err:#}").contains("exceed the token selector's"),
                "unexpected error: {err:#}"
            );
            assert_eq!(err.is::<lanes::UnprovenDrain>(), fail_compute_drain);
            assert!(engine.require_live().is_err(), "backend must be terminal after guarded selection failure");
            for mut rx in receivers {
                assert!(matches!(rx.try_recv(), Ok(Err(NativeFailure::Worker(msg))) if msg.contains("exceed the token selector's")));
            }
            let trace_events = events.borrow().clone();
            if !fail_compute_drain {
                assert_eq!(
                    trace_events,
                    ["target_wait", "verify_device", "guard_enter", "compute_drain", "cancel", "family_drain", "cancel", "family_drain"],
                    "compute drain must precede every cancel/family_drain/page recycle"
                );
                assert_eq!(free, [0, 1]);
                assert_eq!(cache.pool().free(), 4);
            } else {
                assert_eq!(
                    trace_events,
                    ["target_wait", "verify_device", "guard_enter", "compute_drain", "cancel", "cancel"],
                    "failed compute drain must abort cancel before family_drain or page recycle"
                );
                assert!(free.is_empty(), "slots must stay quarantined on failed compute drain");
                for page in owned_pages {
                    assert_eq!(cache.pool().refs(page), 1, "page {page} must stay quarantined");
                }
            }
        }
        Ok(())
    }

    /// Review #5499 (R3): post-prefill constraint-building (`push_next_with_stop`)
    /// and `take` failures (both sampling `NonFinite` and grammar `accept` rejection)
    /// must escape `guard_step_consumer` so guarded backends drain or quarantine
    /// queued compute work BEFORE `FailedPass` / `release_failed` touches placement,
    /// while non-guarded sibling families keep identical recoverable `FailedPass` behavior.
    #[test]
    fn single_prefill_guards_constraint_and_take_failures_before_release_failed() -> Result<()> {
        use crate::shared::memory::device::{Allocation, Device, Stream};
        use cuteafd_core::memory_layout::Tag;
        use cuteafd_engine::prefix::{BoxError, FamilyLayout, MarkSlot, MarkStore, PageOwners, PrefixConfig, ReuseRule, TailCopy};
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use std::cell::Cell;

        const VOCAB: usize = 256;

        #[derive(Clone, Copy, Debug)]
        enum FaultKind {
            ConstraintMask,
            TakeSamplingNonFinite,
            TakeGrammarAccept,
        }

        #[derive(Clone, Copy, Debug)]
        enum GuardMode {
            Guarded { fail_compute_drain: bool },
            LibraryQuarantined,
            Unguarded,
        }

        #[derive(Clone)]
        struct Placed { len: usize, slot: i32, pages: Vec<u32> }
        impl Placement for Placed {
            fn len(&self) -> usize { self.len }
            fn set_len(&mut self, len: usize) { self.len = len; }
            fn units(&self) -> &[u32] { &self.pages }
            fn slot(&self) -> i32 { self.slot }
            fn spans(&self) -> &[cuteafd_core::MediaSpan] { &[] }
        }

        #[derive(Default)]
        struct Draft;
        impl DraftState for Draft {
            fn pending_rows(&self) -> usize { 0 }
            fn close(&mut self, _: u32) {}
        }

        struct GuardedFamily {
            events: std::rc::Rc<RefCell<Vec<&'static str>>>,
            quarantined: std::rc::Rc<Cell<bool>>,
        }
        impl PrefixFamily for GuardedFamily {
            type Placement = Placed;
            fn layout(&self) -> FamilyLayout {
                FamilyLayout {
                    open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages,
                    page_rows: 64,
                    pages: 4,
                    page_bytes: 64,
                    mark_bytes: 0,
                    draft_bytes: 0,
                    rule: ReuseRule::EXACT,
                    mark_store: MarkStore::Arena,
                    page_owners: PageOwners::Uniform,
                    draft_page_bytes: 0,
                }
            }
            fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
                cuteafd_engine::prefix::FamilyKvTierSpec::test_only("guarded_prefill_fixture", 64, false, false, false)
            }
            fn pages<'p>(&self, placement: &'p Placed) -> &'p [u32] { &placement.pages }
            fn commit_point(&self, placement: &Placed) -> usize { placement.len }
            fn capture(&self, _: MarkSlot, _: &Placed, _: usize) -> Result<(), BoxError> { Ok(()) }
            fn restore(&self, _: Option<MarkSlot>, _: &mut Placed, _: usize) -> Result<(), BoxError> { Ok(()) }
            fn copy_rows(&self, _: TailCopy) -> Result<(), BoxError> { Ok(()) }
            fn drain(&self) -> Result<(), BoxError> {
                self.events.borrow_mut().push("family_drain");
                if self.quarantined.get() {
                    return Err("storage retained after failed compute drain".into());
                }
                Ok(())
            }
            fn page_segments(&self, _: u32) -> Vec<cuteafd_hostcache::copy::DeviceRange> { Vec::new() }
            fn mark_segments(&self, _: MarkSlot) -> Vec<cuteafd_hostcache::copy::DeviceRange> { Vec::new() }
        }

        struct PrefillGuardedBackend<'a> {
            library: &'a NativeLibrary,
            head: cuteafd_ffi::CuteafdDeviceBuffer,
            stream: *mut std::ffi::c_void,
            profile: RefCell<[f64; 2]>,
            mode: GuardMode,
            nan_first_prefill: bool,
            prefill_calls: Cell<usize>,
            terminal: Cell<bool>,
            quarantined: std::rc::Rc<Cell<bool>>,
            events: std::rc::Rc<RefCell<Vec<&'static str>>>,
            admitted_slots: RefCell<Vec<i32>>,
            admitted_pages: RefCell<Vec<u32>>,
            shutdown_pool: RefCell<Option<(usize, Vec<u32>)>>,
        }
        impl<'a> Backend<'a> for PrefillGuardedBackend<'a> {
            type Placement = Placed;
            type Draft = Draft;
            type History = ();
            type Coordinates = ();
            type Encoder = crate::shared::qwen::Encoder;
            type Meta = ();
            type Prefix = GuardedFamily;
            fn geometry(&self) -> Geometry {
                Geometry { family: "qwen4", vocab_size: VOCAB, max_context: 256, slots: 1, prefill_rows: 64, decode_rows: 4 }
            }
            fn library(&self) -> &'a NativeLibrary { self.library }
            fn profile(&self) -> &RefCell<[f64; 2]> { &self.profile }
            fn prefix_cache(&self, _: &PrefixArgs, _: usize) -> Result<(GuardedFamily, PrefixCache<HostCopyEngine<'a>, ()>)> {
                let family = GuardedFamily {
                    events: std::rc::Rc::clone(&self.events),
                    quarantined: std::rc::Rc::clone(&self.quarantined),
                };
                let cache = PrefixCache::<HostCopyEngine<'a>>::new(
                    family.layout(),
                    PrefixConfig { entries: 0, mark_slots: 0, keep_logits: false, min_tokens: 0 },
                    None,
                )?;
                Ok((family, cache))
            }
            fn prepare(&self, job: NativeRequest, tokens: Vec<u32>) -> Result<(Prompt, RequestMedia, Vec<EncodeJob>)> {
                let keys = MediaKeys::new(&tokens, VOCAB as u32, &[])?;
                let media = RequestMedia::new(Vec::new(), 8, tokens.len())?;
                Ok((Prompt { job, tokens, keys }, media, Vec::new()))
            }
            fn probe_features(&self, _: &Prompt, _: &mut RequestMedia, _: &mut cuteafd_engine::media::EmbeddingCache, _: &Path) -> Result<()> { Ok(()) }
            fn coordinates(&self, _: &[u32], _: &NativeRequest, _: &RequestMedia) -> Result<()> { Ok(()) }
            fn placement(&self, pages: Vec<u32>, slot: i32) -> Placed {
                self.admitted_slots.borrow_mut().push(slot);
                self.admitted_pages.borrow_mut().extend_from_slice(&pages);
                Placed { len: 0, slot, pages }
            }
            fn bind_request(&self, _: &mut Placed, _: (), _: RequestMedia, _: &[u32], _: usize) -> Result<()> { Ok(()) }
            fn history(&self, _: &Placed) {}
            fn require_live(&self) -> Result<()> {
                anyhow::ensure!(!self.terminal.get(), "terminal after failed guarded prefill consumer");
                Ok(())
            }
            fn prefill_device(&self, p: &mut Placed, tokens: &[u32], _: usize, _: &cuteafd_engine::prefix::RefPagePool) -> Result<Option<DeviceLogits>> {
                self.events.borrow_mut().push("prefill_device");
                let call = self.prefill_calls.get();
                self.prefill_calls.set(call + 1);
                p.len += tokens.len();
                let bytes: Vec<u8> = if self.nan_first_prefill && call == 0 {
                    (0..VOCAB).flat_map(|_| f32::NAN.to_le_bytes()).collect()
                } else {
                    (0..VOCAB).flat_map(|v| (if v == 0 { 10.0f32 } else { 0.0f32 }).to_le_bytes()).collect()
                };
                self.library.copy_h2d(self.head, &bytes)?;
                Ok(Some(DeviceLogits { ptr: self.head.ptr, rows: 1, vocab: VOCAB, stride: VOCAB, stream: self.stream, greedy: None }))
            }
            fn verify_device(&self, _: &mut [(&mut Placed, &[u32])], _: bool, _: &cuteafd_engine::prefix::RefPagePool) -> Result<Option<DeviceLogits>> { unreachable!() }
            fn score_device(&self, _: &mut [(&mut Placed, &[u32])], _: &cuteafd_engine::prefix::RefPagePool) -> Result<Option<DeviceLogits>> { unreachable!() }
            fn verify_bucket_rows(&self, rows: usize, _: bool) -> usize { rows }
            fn verify_attention_trace(&self, _: &[Vec<usize>], _: usize) -> crate::shared::speculation_trace::Deferred {
                crate::shared::speculation_trace::Deferred::new(|| serde_json::Value::Null)
            }
            fn prefill_draft(&self, _: &Placed, _: usize, _: &[u32], _: Option<u32>, _: &mut Draft) -> Result<()> { Ok(()) }
            fn draft(&self, _: &mut [DraftSeq<'_, Placed, Draft>], _: &mut DraftTiming, _: &mut TokenSelector<'_>) -> Result<Vec<Vec<u32>>> { unreachable!() }
            fn accept(&self, _: &mut [Verified<'_, Placed, Draft, ()>], _: bool) -> Result<()> { Ok(()) }
            fn cancel(&self, _: &Placed) -> Result<()> {
                self.events.borrow_mut().push("cancel");
                anyhow::ensure!(!self.quarantined.get(), "storage retained after failed compute drain");
                Ok(())
            }
            fn guard_step_consumer<T>(&self, body: impl FnOnce() -> Result<T>) -> Result<T> where Self: Sized {
                match self.mode {
                    GuardMode::Unguarded => body(),
                    GuardMode::LibraryQuarantined => {
                        let result = body();
                        if result.is_err() { self.library.quarantine_module_after_failed_drain(); }
                        result
                    }
                    GuardMode::Guarded { fail_compute_drain } => {
                        self.events.borrow_mut().push("guard_enter");
                        let res = body();
                        if res.is_err() {
                            self.events.borrow_mut().push("compute_drain");
                            self.terminal.set(true);
                            if fail_compute_drain {
                                self.quarantined.set(true);
                            }
                        }
                        res
                    }
                }
            }
            fn shutdown_elastic_vmm(
                &self,
                cache: &mut PrefixCache<HostCopyEngine<'a>, ()>,
                _: &GuardedFamily,
            ) -> Result<()> {
                let refs = self.admitted_pages.borrow().iter().map(|&p| cache.pool().refs(p)).collect();
                *self.shutdown_pool.borrow_mut() = Some((cache.pool().free(), refs));
                Ok(())
            }
        }

        let fixture = Fixture::build_for_tests()?;
        let dir = loop_abort_tests::byte_tokenizer();

        for fault in [
            FaultKind::ConstraintMask,
            FaultKind::TakeSamplingNonFinite,
            FaultKind::TakeGrammarAccept,
        ] {
            let expected_msg = match fault {
                FaultKind::ConstraintMask => "scripted matcher fill_bitmask after stop accepted",
                FaultKind::TakeSamplingNonFinite => "sampling: NonFinite",
                FaultKind::TakeGrammarAccept => "emitted token violates request grammar",
            };
            for mode in [
                GuardMode::Guarded { fail_compute_drain: false },
                GuardMode::Guarded { fail_compute_drain: true },
                GuardMode::LibraryQuarantined,
                GuardMode::Unguarded,
            ] {
                // A failed drain permanently quarantines its NativeLibrary.
                let library = fixture.load()?;
                fixture.configure_memory(&library, 0, 1 << 30)?;
                fixture.immediate_copies(&library)?;
                let device = Device { library: &library, id: 0 };
                let stream = Stream::new(device)?;
                let head = Allocation::new(device, VOCAB * 4, Tag::workspace("test/guarded-prefill-head"))?;
                let events = std::rc::Rc::new(RefCell::new(Vec::new()));
                let quarantined = std::rc::Rc::new(Cell::new(false));
                let engine = PrefillGuardedBackend {
                    library: &library,
                    head: head.buffer,
                    stream: stream.raw,
                    profile: RefCell::new([0.0; 2]),
                    mode,
                    nan_first_prefill: matches!(fault, FaultKind::TakeSamplingNonFinite),
                    prefill_calls: Cell::new(0),
                    terminal: Cell::new(false),
                    quarantined: std::rc::Rc::clone(&quarantined),
                    events: std::rc::Rc::clone(&events),
                    admitted_slots: RefCell::new(Vec::new()),
                    admitted_pages: RefCell::new(Vec::new()),
                    shutdown_pool: RefCell::new(None),
                };
                let (tx, mut rx) = mpsc::channel(4);
                let (mut failing_req, mut failing_ev) = testing::native_request("a", 1);
                match fault {
                    FaultKind::ConstraintMask => {
                        failing_req.constraint = Some(cuteafd_api::openai::NativeConstraint("__test_failing_mask__".into()));
                    }
                    FaultKind::TakeGrammarAccept => {
                        failing_req.constraint = Some(cuteafd_api::openai::NativeConstraint("__test_rejecting_accept__".into()));
                    }
                    FaultKind::TakeSamplingNonFinite => {}
                }
                tx.blocking_send(failing_req)?;
                let mut sibling_ev = if matches!(mode, GuardMode::Unguarded) {
                    let (ok_req, ok_ev) = testing::native_request("b", 1);
                    tx.blocking_send(ok_req)?;
                    Some(ok_ev)
                } else {
                    None
                };
                drop(tx);

                let stats = Mutex::new(serde_json::Value::Null);
                let mut media = MediaAdmission::new(
                    cuteafd_engine::media::EmbeddingCache::new(0),
                    crate::shared::qwen::Encoder::Off,
                    4,
                );
                let health = crate::shared::api::EngineHealth::new();
                let _health_guard = crate::shared::api::scope_engine_health(health);
                let res = schedule(
                    &engine,
                    dir.path(),
                    &mut rx,
                    &stats,
                    1,
                    Drafts::None,
                    DraftLength::default(),
                    vec![],
                    DecodeShareArgs { decode_share: 0.2 },
                    &PrefixArgs::sidecar_device_only(1),
                    LoopAbortConfig::default(),
                    SelectPlacement::Host,
                    &mut media,
                    None,
                    Some(Arc::new(crate::shared::gpu_turn::GpuTurn::new())),
                    || Ok(()),
                );

                // The failing request always gets Ready followed by a Worker error containing the root cause.
                let mut failing_err = None;
                while let Ok(item) = failing_ev.try_recv() {
                    if let Err(NativeFailure::Worker(msg)) = item {
                        failing_err = Some(msg);
                    }
                }
                let failing_err = failing_err.unwrap_or_else(|| panic!("{fault:?}/{mode:?}: missing Worker error"));
                assert!(failing_err.contains(expected_msg), "{fault:?}/{mode:?}: unexpected client error: {failing_err}");

                let trace_events = events.borrow().clone();
                let shutdown = engine.shutdown_pool.borrow().clone();
                match mode {
                    GuardMode::Guarded { fail_compute_drain: false } => {
                        let (pool_free, page_refs) = shutdown.expect("drained pool snapshot");
                        let err = res.expect_err("guarded post-prefill failure must propagate terminal error");
                        assert!(format!("{err:#}").contains(expected_msg), "{fault:?}: unexpected schedule err: {err:#}");
                        assert!(engine.require_live().is_err(), "{fault:?}: guarded backend must be terminal");
                        assert_eq!(
                            trace_events,
                            ["prefill_device", "guard_enter", "compute_drain", "cancel", "family_drain"],
                            "{fault:?}: compute drain must precede release_failed cancel/family_drain"
                        );
                        assert_eq!(pool_free, 4, "{fault:?}: drained pages must recycle");
                        assert_eq!(page_refs, [0], "{fault:?}: drained page refcount must drop to 0");
                    }
                    GuardMode::Guarded { fail_compute_drain: true } => {
                        let err = res.expect_err("guarded post-prefill failure must propagate terminal error");
                        assert!(format!("{err:#}").contains(expected_msg), "{fault:?}: unexpected schedule err: {err:#}");
                        assert!(engine.require_live().is_err(), "{fault:?}: guarded backend must be terminal");
                        assert_eq!(
                            trace_events,
                            ["prefill_device", "guard_enter", "compute_drain", "cancel"],
                            "{fault:?}: failed compute drain must abort cancel before family_drain or page recycle"
                        );
                        assert!(err.is::<lanes::UnprovenDrain>());
                        assert!(library.is_quarantined_after_failed_drain());
                        assert!(shutdown.is_none(), "elastic mappings still have unproven DMA");
                    }
                    GuardMode::LibraryQuarantined => {
                        assert!(res.unwrap_err().is::<lanes::UnprovenDrain>());
                        assert!(engine.require_live().is_ok() && library.is_quarantined_after_failed_drain());
                        assert_eq!(trace_events, ["prefill_device"]);
                        assert!(shutdown.is_none());
                    }
                    GuardMode::Unguarded => {
                        let (pool_free, _) = shutdown.expect("clean pool snapshot");
                        res.unwrap_or_else(|e| panic!("{fault:?}: unguarded sibling backend must stay live: {e:#}"));
                        assert!(engine.require_live().is_ok(), "{fault:?}: unguarded backend must remain live");
                        // With `slots: 1`, request 2 cannot be admitted until request 1's
                        // `FailedPass` / `release_failed` drains and recycles slot 0.
                        assert_eq!(
                            *engine.admitted_slots.borrow(),
                            [0, 0],
                            "{fault:?}: unguarded sibling request must reuse slot 0 recycled by release_failed"
                        );
                        assert_eq!(
                            trace_events,
                            ["prefill_device", "cancel", "family_drain", "prefill_device", "cancel"],
                            "{fault:?}: unguarded backend must drain failed pass then continue serving"
                        );
                        let mut finished_ok = false;
                        while let Ok(item) = sibling_ev.as_mut().unwrap().try_recv() {
                            if matches!(item?, InferenceChunk::Finish { .. }) {
                                finished_ok = true;
                            }
                        }
                        assert!(finished_ok, "{fault:?}: sibling request must finish cleanly after unguarded FailedPass");
                        assert_eq!(pool_free, 4, "{fault:?}: all pages must be free after clean unguarded exit");
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn backend_media_failure_hook_allows_sanitization_without_breaking_default_mapper() -> Result<()> {
        let source = include_str!("scheduler.rs");
        let body = source.split_once("\npub fn schedule").unwrap().1
            .split_once("\nfn media_failure").unwrap().0;
        assert_eq!(body.matches("engine.media_failure(error)").count(), 3);
        let progress = source.split_once("\nfn progress_kv_tier").unwrap().1
            .split_once("\nfn shutdown_kv_tier").unwrap().0;
        assert_eq!(progress.matches("engine.media_failure(error)").count(), 1);
        assert!(!body.contains("(media_failure(error))"));
        assert!(!progress.contains("(media_failure(error))"));
        Ok(())
    }

    #[test]
    fn every_path_meets_the_expert_map_at_its_boundaries() -> Result<()> {
        use crate::shared::memory::device::{Allocation, Device, Stream};
        use cuteafd_api::openai::probe::{Probe, ProbeSpec};
        use cuteafd_core::memory_layout::Tag;
        use cuteafd_engine::prefix::{BoxError, FamilyLayout, MarkSlot, MarkStore, PageOwners, PrefixConfig, ReuseRule, TailCopy};
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use std::cell::Cell;

        const VOCAB: usize = 256;

        #[derive(Clone)]
        struct Placed { len: usize, slot: i32, pages: Vec<u32> }
        impl Placement for Placed {
            fn len(&self) -> usize { self.len }
            fn set_len(&mut self, len: usize) { self.len = len; }
            fn units(&self) -> &[u32] { &self.pages }
            fn slot(&self) -> i32 { self.slot }
            fn spans(&self) -> &[cuteafd_core::MediaSpan] { &[] }
        }
        #[derive(Default)]
        struct Draft;
        impl DraftState for Draft {
            /// More than half of the decode rows with the anchor, so that every round drafts.
            fn pending_rows(&self) -> usize { 2 }
            fn close(&mut self, _: u32) {}
        }
        struct NoopFamily;
        impl PrefixFamily for NoopFamily {
            type Placement = Placed;
            fn layout(&self) -> FamilyLayout {
                FamilyLayout {
                    open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages,
                    page_rows: 64,
                    pages: 16,
                    page_bytes: 64,
                    mark_bytes: 0,
                    draft_bytes: 0,
                    rule: ReuseRule::EXACT,
                    mark_store: MarkStore::Arena,
                    page_owners: PageOwners::Uniform,
                    draft_page_bytes: 0,
                }
            }
            fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
                cuteafd_engine::prefix::FamilyKvTierSpec::test_only("land_fixture", 64, false, false, false)
            }
            fn pages<'p>(&self, placement: &'p Placed) -> &'p [u32] { &placement.pages }
            fn commit_point(&self, placement: &Placed) -> usize { placement.len }
            fn capture(&self, _: MarkSlot, _: &Placed, _: usize) -> Result<(), BoxError> { Ok(()) }
            fn restore(&self, _: Option<MarkSlot>, _: &mut Placed, _: usize) -> Result<(), BoxError> { Ok(()) }
            fn copy_rows(&self, _: TailCopy) -> Result<(), BoxError> { Ok(()) }
            fn drain(&self) -> Result<(), BoxError> { Ok(()) }
            fn page_segments(&self, _: u32) -> Vec<cuteafd_hostcache::copy::DeviceRange> { Vec::new() }
            fn mark_segments(&self, _: MarkSlot) -> Vec<cuteafd_hostcache::copy::DeviceRange> { Vec::new() }
        }
        struct HookBackend<'a> {
            library: &'a NativeLibrary,
            head: cuteafd_ffi::CuteafdDeviceBuffer,
            stream: *mut std::ffi::c_void,
            profile: RefCell<[f64; 2]>,
            events: RefCell<Vec<&'static str>>,
            /// The next event of this name fails with the message.
            fail: RefCell<Option<(&'static str, &'static str)>>,
            /// A client that hangs up during the next step or prefill.
            hang_up: RefCell<Option<mpsc::UnboundedReceiver<std::result::Result<InferenceChunk, NativeFailure>>>>,
            hang_up_early: bool,
            terminal: Cell<bool>,
            packed: bool,
        }
        impl<'a> HookBackend<'a> {
            fn note(&self, event: &'static str) -> Result<()> {
                self.events.borrow_mut().push(event);
                if self.fail.borrow().is_some_and(|(at, _)| at == event) {
                    let (_, message) = self.fail.borrow_mut().take().unwrap();
                    self.terminal.set(true);
                    anyhow::bail!("{message}");
                }
                Ok(())
            }
            fn write_head(&self, rows: usize) -> Result<DeviceLogits> {
                let mut bytes = Vec::with_capacity(rows * VOCAB * 4);
                for _ in 0..rows {
                    for v in 0..VOCAB {
                        bytes.extend_from_slice(&(if v == usize::from(b'a') { 10.0f32 } else { 0.0f32 }).to_le_bytes());
                    }
                }
                self.library.copy_h2d(self.head, &bytes)?;
                Ok(DeviceLogits { ptr: self.head.ptr, rows, vocab: VOCAB, stride: VOCAB, stream: self.stream, greedy: None })
            }
        }
        impl<'a> Backend<'a> for HookBackend<'a> {
            type Placement = Placed;
            type Draft = Draft;
            type History = ();
            type Coordinates = ();
            type Encoder = crate::shared::qwen::Encoder;
            type Meta = ();
            type Prefix = NoopFamily;
            fn geometry(&self) -> Geometry {
                Geometry { family: "qwen4", vocab_size: VOCAB, max_context: 256, slots: 2, prefill_rows: 64, decode_rows: 4 }
            }
            fn library(&self) -> &'a NativeLibrary { self.library }
            fn profile(&self) -> &RefCell<[f64; 2]> { &self.profile }
            fn prefix_cache(&self, _: &PrefixArgs, _: usize) -> Result<(NoopFamily, PrefixCache<HostCopyEngine<'a>, ()>)> {
                let family = NoopFamily;
                let cache = PrefixCache::<HostCopyEngine<'a>>::new(
                    family.layout(),
                    PrefixConfig { entries: 0, mark_slots: 0, keep_logits: false, min_tokens: 0 },
                    None,
                )?;
                Ok((family, cache))
            }
            fn prepare(&self, job: NativeRequest, tokens: Vec<u32>) -> Result<(Prompt, RequestMedia, Vec<EncodeJob>)> {
                let keys = MediaKeys::new(&tokens, VOCAB as u32, &[])?;
                let media = RequestMedia::new(Vec::new(), 8, tokens.len())?;
                Ok((Prompt { job, tokens, keys }, media, Vec::new()))
            }
            fn probe_features(&self, _: &Prompt, _: &mut RequestMedia, _: &mut cuteafd_engine::media::EmbeddingCache, _: &Path) -> Result<()> { Ok(()) }
            fn coordinates(&self, _: &[u32], _: &NativeRequest, _: &RequestMedia) -> Result<()> { Ok(()) }
            fn placement(&self, pages: Vec<u32>, slot: i32) -> Placed { Placed { len: 0, slot, pages } }
            fn bind_request(&self, _: &mut Placed, _: (), _: RequestMedia, _: &[u32], _: usize) -> Result<()> { Ok(()) }
            fn history(&self, _: &Placed) {}
            fn require_live(&self) -> Result<()> {
                anyhow::ensure!(!self.terminal.get(), "terminal after an injected failure");
                Ok(())
            }
            fn packed_limits(&self) -> Option<crate::shared::prefill_packing::Limits> {
                self.packed.then_some(crate::shared::prefill_packing::Limits { rows: 64, chunk_rows: 32, max_context: 256, taps: None })
            }
            fn prefill_device(&self, p: &mut Placed, tokens: &[u32], logit_rows: usize, _: &cuteafd_engine::prefix::RefPagePool) -> Result<Option<DeviceLogits>> {
                self.note("prefill_device")?;
                if self.hang_up_early { drop(self.hang_up.borrow_mut().take()); }
                p.len += tokens.len();
                Ok((logit_rows > 0).then(|| self.write_head(logit_rows)).transpose()?)
            }
            fn prefill_packed(&self, sequences: &mut [PrefillSeq<'_, Placed, Draft>], _: &cuteafd_engine::prefix::RefPagePool,
                on_logits: &mut dyn FnMut(usize, DeviceLogits) -> crate::shared::prefill_packing::MemberOutcome) -> Result<Vec<Result<()>>> {
                self.note("prefill_packed")?;
                if self.hang_up_early { drop(self.hang_up.borrow_mut().take()); }
                let mut outcomes = Vec::with_capacity(sequences.len());
                for (i, seq) in sequences.iter_mut().enumerate() {
                    seq.placement.len += seq.tokens.len();
                    let head = self.write_head(1)?;
                    outcomes.push(on_logits(i, head)?);
                }
                Ok(outcomes)
            }
            fn verify_device(&self, sequences: &mut [(&mut Placed, &[u32])], _: bool, _: &cuteafd_engine::prefix::RefPagePool) -> Result<Option<DeviceLogits>> {
                self.note("verify_device")?;
                drop(self.hang_up.borrow_mut().take());
                let rows = sequences.iter().map(|(_, tokens)| tokens.len()).sum();
                Ok(Some(self.write_head(rows)?))
            }
            fn score_device(&self, sequences: &mut [(&mut Placed, &[u32])], pool: &cuteafd_engine::prefix::RefPagePool) -> Result<Option<DeviceLogits>> {
                self.verify_device(sequences, false, pool)
            }
            fn verify_bucket_rows(&self, rows: usize, _: bool) -> usize { rows }
            fn verify_attention_trace(&self, _: &[Vec<usize>], _: usize) -> crate::shared::speculation_trace::Deferred {
                crate::shared::speculation_trace::Deferred::new(|| serde_json::Value::Null)
            }
            fn prefill_draft(&self, _: &Placed, _: usize, _: &[u32], _: Option<u32>, _: &mut Draft) -> Result<()> { Ok(()) }
            fn draft(&self, sequences: &mut [DraftSeq<'_, Placed, Draft>], _: &mut DraftTiming, _: &mut TokenSelector<'_>) -> Result<Vec<Vec<u32>>> {
                self.note("draft")?;
                Ok(sequences.iter().map(|sequence| vec![u32::from(b'a'); sequence.depth]).collect())
            }
            fn accept(&self, verified: &mut [Verified<'_, Placed, Draft, ()>], _: bool) -> Result<()> {
                self.note("accept")?;
                for seq in verified {
                    if let Some((kept, _)) = seq.kept {
                        seq.placement.len = seq.start + kept;
                    }
                }
                Ok(())
            }
            fn at_expert_boundary(&self, at: Boundary) -> Result<Next> {
                self.note(match at {
                    // Before the first request and after the last; `an_idle_server_*` are about it.
                    Boundary::Idle | Boundary::Order => return Ok(Next::default()),
                    Boundary::Hold => "hold",
                    Boundary::Pump => "pump",
                    Boundary::Land => "land",
                    Boundary::Tick => "tick",
                })?;
                Ok(Next::default())
            }
            fn release_expert_map(&self) {
                self.events.borrow_mut().push("release");
            }
        }

        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        let head = Allocation::new(device, 4 * VOCAB * 4, Tag::workspace("test/land-hook-head"))?;
        let dir = super::loop_abort_tests::byte_tokenizer();

        let run = |packed: bool, drafts: Drafts, hang_up: Option<&str>, reqs: Vec<NativeRequest>, fail: Option<(&'static str, &'static str)>| -> Result<(Vec<&'static str>, Vec<Vec<std::result::Result<InferenceChunk, NativeFailure>>>, Result<()>)> {
            let backend = HookBackend {
                library: &library,
                head: head.buffer,
                stream: stream.raw,
                profile: RefCell::new([0.0; 2]),
                events: RefCell::new(Vec::new()),
                fail: RefCell::new(fail),
                hang_up: RefCell::new(None),
                hang_up_early: hang_up == Some("prefill"),
                terminal: Cell::new(false),
                packed,
            };
            let (tx, mut rx) = mpsc::channel(4);
            let mut receivers = Vec::new();
            for mut req in reqs {
                let (ev_tx, ev_rx) = mpsc::unbounded_channel();
                req.events = ev_tx;
                receivers.push(ev_rx);
                tx.blocking_send(req)?;
            }
            drop(tx);
            if hang_up.is_some() { *backend.hang_up.borrow_mut() = receivers.pop(); }
            let stats = Mutex::new(serde_json::Value::Null);
            let mut media = MediaAdmission::new(
                cuteafd_engine::media::EmbeddingCache::new(0),
                crate::shared::qwen::Encoder::Off,
                4,
            );
            let _health_guard = crate::shared::api::scope_engine_health(crate::shared::api::EngineHealth::new());
            let res = schedule(
                &backend,
                dir.path(),
                &mut rx,
                &stats,
                if packed { 2 } else { 1 },
                drafts,
                DraftLength::default(),
                vec![],
                DecodeShareArgs { decode_share: 0.2 },
                &PrefixArgs::sidecar_device_only(if packed { 2 } else { 1 }),
                LoopAbortConfig::default(),
                SelectPlacement::Host,
                &mut media,
                None,
                Some(Arc::new(crate::shared::gpu_turn::GpuTurn::new())),
                || Ok(()),
            );
            let collected = receivers
                .into_iter()
                .map(|mut r| std::iter::from_fn(|| r.try_recv().ok()).collect())
                .collect();
            Ok((backend.events.into_inner(), collected, res))
        };

        let text = |tokens: usize| testing::native_request("hello", tokens).0;
        let finished = |out: &[Vec<std::result::Result<InferenceChunk, NativeFailure>>]|
            out.iter().all(|events| events.iter().any(|event| matches!(event, Ok(InferenceChunk::Finish { .. }))));
        const PLAIN: [&str; 6] = ["hold", "pump", "verify_device", "release", "accept", "tick"];
        const DRAFTED: [&str; 7] = ["hold", "draft", "pump", "verify_device", "release", "accept", "tick"];

        // A prefill alone and a packed one land, and only that.
        let (events, out, res) = run(false, Drafts::None, None, vec![text(1)], None)?;
        res?;
        assert!(finished(&out), "{out:?}");
        assert_eq!(events, ["prefill_device", "land"]);
        let (events, out, res) = run(true, Drafts::None, None, vec![text(1), text(1)], None)?;
        res?;
        assert!(finished(&out), "{out:?}");
        assert_eq!(events, ["prefill_packed", "land"]);

        // Decode, without and with drafts.
        let (events, out, res) = run(false, Drafts::None, None, vec![text(3)], None)?;
        res?;
        assert!(finished(&out), "{out:?}");
        assert_eq!(events, [&["prefill_device", "land"][..], &PLAIN, &PLAIN].concat());
        let (events, out, res) = run(false, Drafts::Neural { depth: 2 }, None, vec![text(4)], None)?;
        res?;
        assert!(finished(&out), "{out:?}");
        assert_eq!(events[..9], [&["prefill_device", "land"][..], &DRAFTED].concat());

        // A client that hangs up during a round: the round ends as usual, and no other begins.
        let (events, _, res) = run(false, Drafts::None, Some("step"), vec![text(64)], None)?;
        res?;
        assert_eq!(events, [&["prefill_device", "land"][..], &PLAIN].concat());
        // During a prefill, alone or packed with another that goes on: it lands once.
        let (events, _, res) = run(false, Drafts::None, Some("prefill"), vec![text(64)], None)?;
        res?;
        assert_eq!(events, ["prefill_device", "land"]);
        let (events, out, res) = run(true, Drafts::None, Some("prefill"), vec![text(1), text(64)], None)?;
        res?;
        assert!(finished(&out), "{out:?}");
        assert_eq!(events, ["prefill_packed", "land"]);

        // Scoring: a prefill lands, each decode step ticks, without a round.
        let mut scored = text(1);
        scored.probe = Some(Probe::new(ProbeSpec { prompt_ids: Some(vec![97, 98, 99, 100]), score_from: Some(0), ..ProbeSpec::default() }));
        let (events, out, res) = run(false, Drafts::None, None, vec![scored], None)?;
        res?;
        assert!(finished(&out), "{out:?}");
        assert!(events.contains(&"prefill_device") && events.contains(&"verify_device"), "{events:?}");
        for pair in events.chunks(2) { assert!(pair == ["prefill_device", "land"] || pair == ["verify_device", "tick"], "{events:?}"); }

        // An error at any boundary reaches the client and the loop, and a round lets go of the map exactly once.
        for (packed, at, last) in [(false, "prefill_device", "prefill_device"), (true, "prefill_packed", "prefill_packed"), (false, "land", "land"), (true, "land", "land"), (false, "hold", "release"), (false, "pump", "release"),
            (false, "verify_device", "release"), (false, "accept", "accept"), (false, "tick", "tick")] {
            let message = "injected failure at a boundary";
            let (events, out, res) = run(packed, Drafts::None, None, (0..1 + usize::from(packed)).map(|_| text(3)).collect(), Some((at, message)))?;
            assert!(format!("{:#}", res.expect_err(at)).contains(message), "{at}");
            for client in &out {
                assert!(client.iter().any(|event| matches!(event, Err(NativeFailure::Worker(m)) if m.contains(message))), "{at}: {out:?}");
            }
            assert_eq!(events.last(), Some(&last), "{at}: {events:?}");
            let count = |name| events.iter().filter(|event| **event == name).count();
            assert_eq!(count("hold"), count("release"), "{at}: {events:?}");
            assert_eq!(count(at), 1, "{at}: {events:?}");
        }
        Ok(())
    }

    /// The decode steps of a scoring request and a golden's appends, each in its own page pieces, tick once per step.
    #[test]
    fn a_scored_step_ticks_before_it_seals() {
        let scoring = include_str!("scheduler.rs").split_once("\npub fn score_appended").unwrap().1.split_once("\n}").unwrap().0;
        let at = |what: &str| scoring.find(what).unwrap_or_else(|| panic!("{what}"));
        assert!(at("engine.score_device(") < at("engine.at_expert_boundary(Boundary::Tick)?;"));
        assert!(at("engine.at_expert_boundary(Boundary::Tick)?;") < at("seal_appends("));
    }
}
