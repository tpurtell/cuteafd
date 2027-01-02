//! FR-01 (W64 F2 / W48 F6): a failed decode/verify round must fail and retire
//! ITS requests instead of wedging the serve loop.
//!
//! Live, after `native decode round failed` the failed-round branch marked every
//! active request `finished/failed`, but the next Retire pass never completed
//! (`serve loop stalled ... phase="retire" busy=48`). The loop called
//! `retire_request(...)?`, so the first release error propagated out of `serve`
//! and the remaining members were stranded with their console tickets, KV leases
//! and draft slots still held.
//!
//! The bookkeeping is extracted here, generic over a small [`RoundMember`] trait
//! (the scheduler implements it for [`Active`]; the tests use plain structs) and
//! a [`Releaser`] (the scheduler's adapter calls `retire_request`). There is no
//! CPU fake of `ServingTarget`/`Requests`: the helpers only touch the member
//! lifecycle, never the GPU path.
//!
//! * [`fail_round`] marks every member failed and sends the error once.
//! * [`retire_done`] takes every done member out and releases EACH one even if an
//!   earlier release errors; it logs each error with the request id and never
//!   returns early. A per-request failure must not end the engine (FX-F6).

use super::super::prefix::V41Cache as PrefixCache;
use super::super::speculative::{DraftChain, DraftRuntime};
use super::{retire_request, Active};
use super::super::ClientGone;
use crate::families::deepseek_v41::v41_requests::Requests;
use crate::families::deepseek_v41::v41_backbone_cache::CacheLease;

/// One member of a decode/verify round whose lifecycle the failure path owns.
pub(in super::super) trait RoundMember {
    /// Report `message` to the client (once) and mark the member terminal.
    fn fail(&mut self, failure: cuteafd_api::openai::NativeFailure);
    /// The member is ready to leave the scheduler (finished or client gone).
    fn is_done(&self) -> bool;
    /// The request id, for logging a release error.
    fn id(&self) -> u64;
}

/// Releases a retired member's owners (console ticket, KV lease, draft slot).
pub(super) trait Releaser<M> {
    fn release(&mut self, member: M) -> anyhow::Result<()>;
}

/// What one [`retire_done`] pass did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct RetireReport {
    /// Members taken out of the round and released without error.
    pub retired: usize,
    /// Members whose release returned an error (still taken out of the round).
    pub errors: usize,
}

/// Fail every member of a round that returned an error: send the error once and
/// mark each member terminal so the next Retire pass releases it.
pub(super) fn fail_round<M: RoundMember>(active: &mut [Option<M>], error: &anyhow::Error) {
    let message = format!("{error:#}");
    for member in active.iter_mut().flatten() {
        if !member.is_done() { member.fail(message.clone().into()); }
    }
}

/// Return true only for an explicitly attributed host-side failure. Unknown ids
/// are internal faults, not permission to resume a possibly broken round.
pub(super) fn fail_request<M: RoundMember>(active: &mut [Option<M>],
    failure: &crate::shared::serve::RequestFailure) -> bool {
    let Some(member) = active.iter_mut().flatten().find(|member| member.id() == failure.id) else { return false; };
    if !member.is_done() { member.fail(failure.retry()); }
    true
}

/// A packed pass's failure after the round's prologue reset the links once
/// (`slot_prefill::recover_packed`): its members are answered without another reset.
/// The text is the original failure's, unchanged.
#[derive(Debug)]
pub(super) struct PackedRecovered(anyhow::Error);
impl std::fmt::Display for PackedRecovered {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "{:#}", self.0) }
}
impl std::error::Error for PackedRecovered {}

/// Mark a stored packed failure recovered; true when it was not yet.
pub(super) fn mark_recovered<T>(stored: &mut Option<anyhow::Result<T>>) -> bool {
    match stored.take() {
        Some(Err(error)) if error.downcast_ref::<PackedRecovered>().is_none() => {
            *stored = Some(Err(anyhow::Error::new(PackedRecovered(error))));
            true
        }
        other => { *stored = other; false }
    }
}

/// Whether a prompt's failed chunk must reset every expert link. Only a failure
/// that may have left a wave unlanded does: a client that left is observed at
/// a drained boundary ([`ClientGone`]), a finished scoring probe dispatched
/// nothing more, and a recovered packed failure already reset.
pub(super) fn needs_reset(error: &anyhow::Error) -> bool {
    error.downcast_ref::<ClientGone>().is_none()
        && error.downcast_ref::<super::super::ScoringDone>().is_none()
        && error.downcast_ref::<PackedRecovered>().is_none()
}

static RESETS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Count one full reset of the expert links (`/v1/stats` `link_resets`).
pub(super) fn count_reset() { RESETS.fetch_add(1, std::sync::atomic::Ordering::Relaxed); }
pub(super) fn resets() -> u64 { RESETS.load(std::sync::atomic::Ordering::Relaxed) }

/// Reset only after a round-wide fault; callers invoke this after both lanes
/// drain. The callback keeps the classification and reset decision inseparable.
pub(in super::super) fn handle<M: RoundMember>(active: &mut [Option<M>], error: anyhow::Error,
    reset: impl FnOnce() -> anyhow::Result<()>) -> anyhow::Result<()> {
    // A typed request fault can carry a failed drain as context. Leave every
    // member for terminal cleanup after the RemoteArena failure fence.
    if error.is::<crate::shared::serve::lanes::UnprovenDrain>() { return Err(error); }
    if let Some(failure) = error.downcast_ref::<crate::shared::serve::RequestFailure>() {
        if fail_request(active, failure) { return Ok(()); }
    }
    if let Some(failures) = error.downcast_ref::<crate::shared::serve::RequestFailures>() {
        if failures.0.iter().all(|failure| active.iter().flatten().any(|member| member.id() == failure.id)) {
            for failure in &failures.0 { fail_request(active, failure); }
            return Ok(());
        }
    }
    fail_round(active, &error);
    reset().map_err(|reset| error.context(format!("resetting expert links failed: {reset:#}")))
}

/// Per-request errors do not strand the remaining owners. An unproven
/// device drain is terminal and leaves those owners pinned for quarantine.
pub(super) fn retire_done<M: RoundMember, R: Releaser<M>>(active: &mut [Option<M>],
    releaser: &mut R) -> anyhow::Result<RetireReport> {
    let mut report = RetireReport::default();
    for entry in active.iter_mut() {
        if !entry.as_ref().is_some_and(RoundMember::is_done) { continue; }
        let id = entry.as_ref().unwrap().id();
        let member = entry.take().unwrap();
        match releaser.release(member) {
            Ok(()) => report.retired += 1,
            Err(error) if error.is::<crate::shared::serve::lanes::UnprovenDrain>() => return Err(error),
            Err(error) => {
                report.errors += 1;
                tracing::error!(request_id = id, %error,
                    "retired request was not fully released; the serve loop continues");
            }
        }
    }
    Ok(report)
}

/// RV3-4: the serve loop is exiting (a fatal `?` or the channel closed). Fail
/// every member that is not done yet (once) and release drained owners.
/// A failed device drain still interrupts release during normal shutdown.
pub(super) fn drain_on_exit<M: RoundMember, R: Releaser<M>>(active: &mut [Option<M>],
    releaser: &mut R, message: &str) -> anyhow::Result<RetireReport> {
    for member in active.iter_mut().flatten() {
        if !member.is_done() { member.fail(message.into()); }
    }
    retire_done(active, releaser)
}

/// RV3-5: release both owners of an admission that never entered the round
/// (KV lease, then draft slot). The second runs even when the first errors; the
/// first error is returned for the caller to log. A per-request release error
/// must not end `serve` (FX-F6).
pub(super) fn release_both(kv: impl FnOnce() -> anyhow::Result<()>,
    draft: impl FnOnce() -> anyhow::Result<()>) -> anyhow::Result<()> {
    let first = kv();
    let second = draft();
    first.and(second)
}

/// Drain admissions that never reached `active`, including ready media waiters.
/// Pop one at a time so a fatal error during admission leaves all other owners here.
pub(super) fn drain_admissions(
    admitted: &mut std::collections::VecDeque<super::PackedAdmission>, message: &str,
    mut release: impl FnMut(CacheLease, u64),
) {
    while let Some((prepared, id, lease, ..)) = admitted.pop_front() {
        let _ = prepared.job.events.send(Err(message.to_owned().into()));
        release(lease, id);
    }
}

/// RV3-5: the scheduler's admission release: [`release_both`] over the KV lease
/// and the draft slot, logging (never returning) an error.
pub(super) fn release_admission<'w, 'a, C: DraftChain<'a>>(requests: &mut Requests<'a>,
    draft: Option<&mut DraftRuntime<'w, 'a, C>>, lease: CacheLease, id: u64) {
    let result = release_both(|| requests.release_if_present(lease),
        || draft.map_or(Ok(()), |draft| draft.release(id)));
    if let Err(error) = result {
        tracing::error!(request_id = id, %error, "admission release failed; the serve loop continues");
    }
}

impl RoundMember for Active<'_> {
    fn fail(&mut self, failure: cuteafd_api::openai::NativeFailure) {
        let _ = self.job.events.send(Err(failure));
        self.finished = true;
        self.cacheable = false;
        self.failed = true;
    }
    fn is_done(&self) -> bool { self.finished || self.job.events.is_closed() }
    fn id(&self) -> u64 { self.ticket.id() }
}

/// The scheduler's [`Releaser`]: the only place the Retire loop calls
/// `retire_request`. A release error is returned to [`retire_done`], which logs
/// it and keeps going instead of propagating out of `serve`.
pub(super) struct RetireAdapter<'r, 'p, 'd, 'w, 'a, C: DraftChain<'a>> {
    pub(super) requests: &'r mut Requests<'a>,
    pub(super) prefixes: &'p mut PrefixCache<'a>,
    pub(super) draft: Option<&'d mut DraftRuntime<'w, 'a, C>>,
}

impl<'a, C: DraftChain<'a>> Releaser<Active<'a>> for RetireAdapter<'_, '_, '_, '_, 'a, C> {
    fn release(&mut self, member: Active<'a>) -> anyhow::Result<()> {
        retire_request(member, self.requests, self.prefixes, self.draft.as_deref_mut())
    }
}

#[cfg(test)]
pub(in super::super) mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::sync::{Arc, Mutex};

    type ErrorLog = Arc<Mutex<Vec<(u64, String)>>>;

    struct FakeMember {
        id: u64,
        /// The client left before the failure: `fail` cannot deliver an error.
        closed: bool,
        failed: bool,
        done: bool,
        errors: ErrorLog,
    }

    impl FakeMember {
        fn new(id: u64, closed: bool, errors: &ErrorLog) -> Self {
            Self { id, closed, failed: false, done: closed, errors: Arc::clone(errors) }
        }
    }

    impl RoundMember for FakeMember {
        fn fail(&mut self, failure: cuteafd_api::openai::NativeFailure) {
            self.failed = true;
            self.done = true;
            if !self.closed { self.errors.lock().unwrap().push((self.id, failure.to_string())); }
        }
        fn is_done(&self) -> bool { self.done }
        fn id(&self) -> u64 { self.id }
    }

    struct FakeReleaser {
        leases: HashSet<u64>,
        retired: usize,
        fail_on: Option<u64>,
    }

    impl Releaser<FakeMember> for FakeReleaser {
        fn release(&mut self, member: FakeMember) -> anyhow::Result<()> {
            self.leases.remove(&member.id);
            if self.fail_on == Some(member.id) {
                anyhow::bail!("release failed for request {}", member.id);
            }
            self.retired += 1;
            Ok(())
        }
    }

    fn round(count: u64, closed: u64, errors: &ErrorLog) -> Vec<Option<FakeMember>> {
        (0..count).map(|id| Some(FakeMember::new(id, id < closed, errors))).collect()
    }

    fn leases(count: u64) -> HashSet<u64> { (0..count).collect() }

    fn fault(message: &str) -> anyhow::Error { anyhow::anyhow!("{message}") }

    pub(in super::super::super) fn active_fixture<'a>(id: u64, lane: u8) -> (Active<'a>,
        tokio::sync::mpsc::UnboundedReceiver<std::result::Result<super::super::InferenceChunk,
            cuteafd_api::openai::NativeFailure>>, std::sync::Arc<UsageLog>) {
        use super::super::*;
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("tokenizer.json"), serde_json::json!({
            "version":"1.0", "model":{"type":"WordLevel", "vocab":{"?":0,"end":1}, "unk_token":"?"}
        }).to_string()).unwrap();
        let decoder = cuteafd_loader_io::streaming_token_decoder(dir.path(), false).unwrap();
        let log = Arc::new(UsageLog::default());
        let usage = cuteafd_api::usage::UsageHandle::new(Default::default(), log.clone());
        usage.finished(200);
        let mut ticket = console::Ticket::new(id, lane, Some(usage));
        let now = Instant::now();
        ticket.announce(1, 0, 1, false, 0, (now, now));
        let (events, output) = mpsc::unbounded_channel();
        let job = NativeRequest { ignore_eos: false, min_tokens: 0, prefill_timing: None, image_groups: Vec::new(), prefix_cache_source: Default::default(), finish_detail: Default::default(), literal_spans: Vec::new(),
            prompt: String::new(), constraint: None, images: Vec::new(), media: Vec::new(), audio: Vec::new(),
            max_tokens: 1, sampling: Default::default(), stop_token_ids: Vec::new(), events,
            usage: None, probe: None };
        (Active { constraint: None, ticket, lease: CacheLease::unbound_for_test(id as usize), job,
            decoder, anchor: 0, generated: 0, buffered: 0, finished: false, cacheable: false, failed: false,
            tokens: vec![0], image_keys: super::super::super::prefix::media_keys(&[0], &[]).unwrap(),
            next_after_commit: None,
            reserve: cuteafd_engine::reserve::KvReserve::new(cuteafd_engine::reserve::ReserveConfig::new(16_384, 0, -1, 1)
                .unwrap(), super::super::UNIT_TOKENS).lease(1, 1, 1, usize::MAX).unwrap(), stalled: false,
            loop_abort: crate::shared::loop_abort::LoopAbortConfig::default().guard(Default::default(), id) },
            output, log)
    }

    #[derive(Default)]
    pub(in super::super::super) struct UsageLog {
        pub records: Mutex<Vec<cuteafd_api::usage::Record>>,
        counters: cuteafd_api::usage::Counters,
    }
    impl cuteafd_api::usage::UsageSink for UsageLog {
        fn record(&self, record: cuteafd_api::usage::Record) { self.records.lock().unwrap().push(record); }
        fn counters(&self) -> &cuteafd_api::usage::Counters { &self.counters }
    }

    #[test]
    fn same_round_lane_finish_survives_peer_failure() {
        use super::super::InferenceChunk;
        let (mut finished, mut finished_output, finished_log) = active_fixture(1, 0);
        let (running, mut running_output, running_log) = active_fixture(2, 1);
        finished.emit(&[1]).unwrap();
        let mut active = [Some(finished), Some(running)];
        fail_round(&mut active, &fault("lane 1 verification failed"));
        fail_round(&mut active, &fault("repeated failure"));
        assert!(active[0].as_ref().unwrap().cacheable, "finished turn retains its prefix");
        assert!(!active[0].as_ref().unwrap().failed);
        let mut finishes = 0;
        while let Ok(event) = finished_output.try_recv() {
            match event.unwrap() { InferenceChunk::Finish { .. } => finishes += 1, _ => () }
        }
        assert_eq!(finishes, 1);
        assert!(matches!(running_output.try_recv(), Ok(Err(_))));
        assert!(running_output.try_recv().is_err(), "peer gets exactly one terminal error");
        for mut member in active.into_iter().flatten() { member.console_retire(); }
        let finished = finished_log.records.lock().unwrap();
        assert_eq!(finished.len(), 1);
        assert_eq!(finished[0].outcome, "ok");
        assert!(finished[0].error_class.is_none(), "console ticket retires done, not failed");
        assert_eq!(running_log.records.lock().unwrap()[0].error_class.as_deref(), Some("worker"));
    }

    #[test]
    fn fatal_admission_exit_answers_and_releases_all_pending_owners() {
        let mut pending = std::collections::VecDeque::new();
        let mut outputs = Vec::new();
        let mut slots = HashSet::new();
        let mut kv = HashSet::new();
        let mut draft = HashSet::new();
        for id in 0..3 {
            let (request, output, _) = active_fixture(id, 0);
            slots.insert(id as usize); kv.insert(id); draft.insert(id);
            let now = std::time::Instant::now();
            pending.push_back((super::super::Prompt { job: request.job, tokens: vec![0], keys: request.image_keys },
                id, request.lease, id as usize, None, (now, now), vec![super::super::V41Segment { end: 1, capture: false }]));
            outputs.push(output);
        }
        // The first packed member has already transferred ownership to active;
        // the two remaining owners include a ready media waiter.
        let first = pending.pop_front().unwrap();
        drain_admissions(&mut pending, "prefill/reset failed", |lease, id| {
            assert_eq!(lease, CacheLease::unbound_for_test(id as usize));
            kv.remove(&id); draft.remove(&id); slots.remove(&(id as usize));
        });
        assert!(pending.is_empty());
        assert_eq!(kv, HashSet::from([0]));
        assert_eq!(draft, HashSet::from([0]));
        assert_eq!(slots, HashSet::from([0]));
        for output in &mut outputs[1..] {
            assert!(matches!(output.try_recv(), Ok(Err(_))));
            assert!(output.try_recv().is_err());
        }
        assert!(outputs[0].try_recv().is_err(), "active owner is untouched by admission drain");
        drop(first);
    }

    #[test]
    fn request_failure_preserves_peer_bytes_and_releases_only_its_owners_once() {
        use super::super::InferenceChunk;
        struct Owners { kv: HashSet<u64>, draft: HashSet<u64>, marks: HashSet<u64>, released: Vec<u64> }
        impl Releaser<Active<'static>> for Owners {
            fn release(&mut self, mut member: Active<'static>) -> anyhow::Result<()> {
                let id = member.id();
                assert!(self.kv.remove(&id));
                assert!(self.draft.remove(&id));
                assert!(self.marks.remove(&id));
                self.released.push(id);
                member.console_retire();
                Ok(())
            }
        }
        fn bytes(output: &mut tokio::sync::mpsc::UnboundedReceiver<Result<InferenceChunk,
            cuteafd_api::openai::NativeFailure>>) -> Vec<u8> {
            let mut result = Vec::new();
            while let Ok(event) = output.try_recv() {
                match event.unwrap() {
                    InferenceChunk::Text { content, content_tokens } => {
                        result.extend_from_slice(content.as_bytes()); result.extend(content_tokens.to_le_bytes());
                    }
                    InferenceChunk::Finish { .. } => result.extend_from_slice(b"finish"),
                    _ => panic!("unexpected fixture event"),
                }
            }
            result
        }
        let (a, mut ao, _) = active_fixture(10, 0);
        let (bad, mut bo, _) = active_fixture(11, 0);
        let (c, mut co, _) = active_fixture(12, 1);
        let mut active = [Some(a), Some(bad), Some(c)];
        let failure = || anyhow::Error::new(crate::shared::serve::RequestFailure::new(11, "member shape differs"))
            .context("decode validation");
        for _ in 0..2 { handle(&mut active, failure(), || panic!("request fault must not reset links")).unwrap(); }
        assert!(matches!(bo.try_recv(), Ok(Err(cuteafd_api::openai::NativeFailure::Retry(message)))
            if message.contains("11") && message.contains("retry")));
        assert!(bo.try_recv().is_err());
        let mut owners = Owners { kv: HashSet::from([10, 11, 12]), draft: HashSet::from([10, 11, 12]),
            marks: HashSet::from([10, 11, 12]), released: Vec::new() };
        assert_eq!(retire_done(&mut active, &mut owners).unwrap().retired, 1);
        assert_eq!(retire_done(&mut active, &mut owners).unwrap().retired, 0);
        assert_eq!(owners.released, [11]);
        assert!(active[1].is_none());
        for (index, output) in [(0, &mut ao), (2, &mut co)] {
            let member = active[index].as_mut().unwrap();
            assert!(!member.failed && !member.finished);
            let id = member.id();
            let (mut baseline, mut reference, _) = active_fixture(id, member.lane() as u8);
            member.emit(&[0, 1]).unwrap(); baseline.emit(&[0, 1]).unwrap();
            assert_eq!(bytes(output), bytes(&mut reference), "peer output is byte-identical without failing member");
            baseline.console_retire();
        }
        assert_eq!(retire_done(&mut active, &mut owners).unwrap().retired, 2);
        assert_eq!(retire_done(&mut active, &mut owners).unwrap().retired, 0);
        assert!(owners.kv.is_empty() && owners.draft.is_empty() && owners.marks.is_empty());
    }

    #[test]
    fn round_wide_failure_fails_every_member_and_resets() {
        let errors = ErrorLog::default();
        let mut active = round(3, 0, &errors);
        let mut resets = 0;
        handle(&mut active, fault("retained frontier download extent differs"), || { resets += 1; Ok(()) }).unwrap();
        assert_eq!(resets, 1);
        assert_eq!(errors.lock().unwrap().len(), 3);
        let mut releaser = FakeReleaser { leases: leases(3), retired: 0, fail_on: None };
        assert_eq!(retire_done(&mut active, &mut releaser).unwrap().retired, 3);
        assert!(releaser.leases.is_empty());
    }

    #[test]
    fn simultaneous_lane_request_and_device_fault_fails_round_and_resets() {
        use crate::shared::serve::{lanes::LaneSet, RequestFailure};
        for reverse in [false, true] {
            let errors = ErrorLog::default();
            let mut active = round(3, 0, &errors);
            let runtime = tokio::runtime::Builder::new_current_thread().build().unwrap();
            let local = anyhow::Error::new(RequestFailure::new(0, "member shape differs"));
            let device = fault("device execution fault");
            let (first, second) = if reverse { (device, local) } else { (local, device) };
            let error = runtime.block_on(LaneSet::default().run(|_| async { Err(first) }, |_| async { Err(second) })).unwrap_err();
            assert_eq!(error.root_cause().to_string(), "device execution fault");
            assert!(format!("{error:#}").contains("member shape differs"));
            assert!(!error.is::<RequestFailure>(), "local fault is context text, not a downcastable cause");
            let mut resets = 0;
            handle(&mut active, error, || { resets += 1; Ok(()) }).unwrap();
            assert_eq!(resets, 1);
            assert_eq!(errors.lock().unwrap().len(), 3);
        }
    }

    #[test]
    fn failed_cleanup_does_not_retry_a_request_or_reset_links() {
        use crate::shared::serve::{lanes, RequestFailure};
        let (member, mut rx, _) = active_fixture(10, 0);
        let mut active = [Some(member)];
        let original = RequestFailure::new(10, "verification mask failed");
        let error = lanes::after_cleanup(Err(original.into()), Err(fault("discard failed"))).unwrap_err();
        let error = handle(&mut active, error, || panic!("unsafe reset")).unwrap_err();
        assert!(error.is::<lanes::UnprovenDrain>() && error.is::<RequestFailure>());
        assert!(format!("{error:#}").contains("discard failed"));
        assert!(rx.try_recv().is_err(), "terminal drain must precede client completion");
        assert!(!active[0].as_ref().unwrap().is_done());
        fail_round(&mut active, &error);
        assert!(rx.try_recv().unwrap().is_err());
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn simultaneous_request_failures_retire_both_without_resetting_peer() {
        use crate::shared::serve::{lanes::LaneSet, RequestFailure};
        let errors = ErrorLog::default();
        let mut active = round(3, 0, &errors);
        let runtime = tokio::runtime::Builder::new_current_thread().build().unwrap();
        let error = runtime.block_on(LaneSet::default().join(
            async { Err(RequestFailure::new(0, "shape").into()) },
            async { Err(RequestFailure::new(1, "capacity").into()) })).unwrap_err();
        handle(&mut active, error, || panic!("local faults must not reset links")).unwrap();
        assert_eq!(errors.lock().unwrap().len(), 2);
        assert!(!active[2].as_ref().unwrap().done);
    }

    #[test]
    fn lane_admission_refuses_before_ready_or_round() {
        let source = include_str!("../scheduler.rs");
        let ready = &source[source.find("let ready = (|| -> Result<_>").unwrap()..];
        assert!(ready.find("RequestFailure::check_lane").unwrap() < ready.find("InferenceChunk::Ready").unwrap());
        let failure = crate::shared::serve::RequestFailure::check_lane(17, 2, 2).unwrap_err();
        let (job, mut output, _) = active_fixture(17, 0);
        job.job.events.send(Err(failure.retry())).unwrap();
        assert!(matches!(output.try_recv(), Ok(Err(cuteafd_api::openai::NativeFailure::Retry(_)))));
        assert!(output.try_recv().is_err(), "no Ready or round output before refusal");
        assert!(crate::shared::serve::RequestFailure::check_lane(18, 1, 2).is_ok());
    }

    /// 48 members, one failed round: every member gets exactly one error event.
    #[test]
    fn failed_round_errors_every_member_once() {
        let errors: ErrorLog = Arc::new(Mutex::new(Vec::new()));
        let mut active = round(48, 0, &errors);
        fail_round(&mut active, &fault("invalid vocabulary projection rows"));
        let logged = errors.lock().unwrap();
        assert_eq!(logged.len(), 48);
        let ids: HashSet<u64> = logged.iter().map(|(id, _)| *id).collect();
        assert_eq!(ids.len(), 48, "each member is answered exactly once");
        assert!(logged.iter().all(|(_, message)| message == "invalid vocabulary projection rows"));
        assert!(active.iter().flatten().all(|member| member.failed && member.done));
    }

    /// The next Retire pass takes every failed member out: slots `None`, the
    /// console tickets retire (48) and the KV leases are released.
    #[test]
    fn failed_round_members_retire_next_pass() {
        let errors: ErrorLog = Arc::new(Mutex::new(Vec::new()));
        let mut active = round(48, 0, &errors);
        fail_round(&mut active, &fault("window batch shape differs"));
        let mut releaser = FakeReleaser { leases: leases(48), retired: 0, fail_on: None };
        let report = retire_done(&mut active, &mut releaser).unwrap();
        assert!(active.iter().all(Option::is_none), "every slot is released");
        assert_eq!(report, RetireReport { retired: 48, errors: 0 });
        assert_eq!(releaser.retired, 48);
        assert!(releaser.leases.is_empty(), "every KV lease is released");
    }

    /// One member's release error must not strand the other 47.
    #[test]
    fn unproven_retirement_preserves_later_owners() {
        use crate::shared::serve::lanes::UnprovenDrain;
        struct FailedDrain;
        impl Releaser<FakeMember> for FailedDrain {
            fn release(&mut self, member: FakeMember) -> anyhow::Result<()> {
                assert_eq!(member.id, 0);
                Err(UnprovenDrain.into())
            }
        }
        let mut active = round(2, 2, &ErrorLog::default());
        assert!(retire_done(&mut active, &mut FailedDrain).unwrap_err().is::<UnprovenDrain>());
        assert!(active[1].is_some());
    }

    #[test]
    fn release_error_does_not_strand_the_rest() {
        let errors: ErrorLog = Arc::new(Mutex::new(Vec::new()));
        let mut active = round(48, 0, &errors);
        fail_round(&mut active, &fault("invalid vocabulary projection rows"));
        let mut releaser = FakeReleaser { leases: leases(48), retired: 0, fail_on: Some(3) };
        let report = retire_done(&mut active, &mut releaser).unwrap();
        assert!(active.iter().all(Option::is_none), "the failing member still leaves its slot");
        assert_eq!(report, RetireReport { retired: 47, errors: 1 });
        assert_eq!(releaser.retired, 47);
        assert!(releaser.leases.is_empty(), "the other 47 leases are released");
    }

    /// Half the clients disconnected before the failure: they still retire, and
    /// only the connected half receives an error event.
    #[test]
    fn failed_round_with_closed_clients_still_retires() {
        let errors: ErrorLog = Arc::new(Mutex::new(Vec::new()));
        let mut active = round(48, 24, &errors);
        fail_round(&mut active, &fault("window batch shape differs"));
        assert_eq!(errors.lock().unwrap().len(), 24, "closed clients get no error event");
        let mut releaser = FakeReleaser { leases: leases(48), retired: 0, fail_on: None };
        let report = retire_done(&mut active, &mut releaser).unwrap();
        assert!(active.iter().all(Option::is_none));
        assert_eq!(report, RetireReport { retired: 48, errors: 0 });
        assert!(releaser.leases.is_empty());
    }

    /// RV3-4: on exit, 24 live members get one error each, all 48 are released.
    #[test]
    fn exit_drain_releases_every_member() {
        let errors: ErrorLog = Arc::new(Mutex::new(Vec::new()));
        let mut active = round(48, 24, &errors);
        let mut releaser = FakeReleaser { leases: leases(48), retired: 0, fail_on: None };
        let report = drain_on_exit(&mut active, &mut releaser, "serve loop stopped").unwrap();
        assert_eq!(errors.lock().unwrap().len(), 24, "only the not-done members are answered");
        assert!(active.iter().all(Option::is_none), "every slot is released");
        assert_eq!(report, RetireReport { retired: 48, errors: 0 });
        assert!(releaser.leases.is_empty(), "every KV lease is released");
    }

    /// RV3-4: one release error on exit does not stop the drain.
    #[test]
    fn exit_drain_release_error_does_not_stop_the_drain() {
        let errors: ErrorLog = Arc::new(Mutex::new(Vec::new()));
        let mut active = round(48, 0, &errors);
        let mut releaser = FakeReleaser { leases: leases(48), retired: 0, fail_on: Some(7) };
        let report = drain_on_exit(&mut active, &mut releaser, "serve loop stopped").unwrap();
        assert_eq!(errors.lock().unwrap().len(), 48);
        assert!(active.iter().all(Option::is_none));
        assert_eq!(report, RetireReport { retired: 47, errors: 1 });
        assert!(releaser.leases.is_empty());
    }

    /// RV3-4: the failed-round branch answers and marks its members BEFORE any
    /// `?` on a reset can leave `serve`; the exit block drains `active` once.
    #[test]
    fn fail_round_precedes_the_resets() {
        let source = include_str!("../scheduler.rs");
        let body = &source[source.find("\"native decode round failed\"").expect("failed-round branch")..];
        let fail = body.find("round_failure::handle(").expect("failure handler in the branch");
        let reset = body.find("P::reset_connections(first_transport)?").expect("reset in the branch");
        assert!(fail < reset, "fail_round must run before the resets");
        assert_eq!(source.matches("round_failure::drain_on_exit(").count(), 1);
        // Terminal scheduler exit records terminal health and drains RemoteArena engines before waking clients.
        let rec_health = source.find("cuteafd_transport::health::record_failure(").expect("record_failure on exit");
        let ra_engram = source.find("requests.fail_and_drain_remote_arenas(reason);").expect("engram drain on exit");
        let ra_kv = source.find("prefixes.fail_and_drain_remote_arena(reason);").expect("kv drain on exit");
        let drain_exit = source.find("round_failure::drain_on_exit(").expect("drain_on_exit");
        let latch = source.find("let mut result = lanes::check_drain(lib, result)").unwrap();
        let notify = source.find("if let Some(events) = fatal_admission").unwrap();
        let fail_active = source.find("round_failure::fail_round(&mut active").unwrap();
        assert!(latch < rec_health && rec_health < ra_engram && ra_engram < ra_kv);
        assert!(ra_kv < notify && ra_kv < fail_active, "both RemoteArenas must drain before client wakeup");
        assert!(
            rec_health < drain_exit && ra_engram < drain_exit && ra_kv < drain_exit,
            "terminal health record and RemoteArena drain must precede drain_on_exit so 503 and drain_ms precede client wakeup"
        );
    }

    /// RV3-5: the draft slot is released even when the KV release errors.
    #[test]
    fn admission_release_runs_both_owners_after_an_error() {
        let mut draft_released = false;
        let result = release_both(|| anyhow::bail!("kv release failed"),
            || { draft_released = true; Ok(()) });
        assert!(draft_released, "the second owner is still released");
        assert_eq!(format!("{}", result.unwrap_err()), "kv release failed");
        assert!(release_both(|| Ok(()), || Ok(())).is_ok());
    }

    /// RV3-5: no admission release in `serve` can `?` out of the loop.
    #[test]
    fn serve_admission_releases_never_propagate() {
        let source = include_str!("../scheduler.rs");
        let start = source.find(concat!("pub(super) fn ", "serve<")).expect("serve");
        let end = start + source[start..].find(concat!("media.stop(", "&mut release")).expect("end of serve");
        let body = &source[start..end];
        assert!(!body.contains(concat!("release_if_present(lease)", "?")), "KV release `?` in serve");
        assert!(!body.contains(concat!("draft.release(id)", "?")), "draft release `?` in serve");
        assert!(body.contains("round_failure::release_admission("));
    }

    /// The serve loop wires each helper exactly once (no second failure path).
    #[test]
    fn scheduler_wires_the_round_failure_helpers_once() {
        let source = include_str!("../scheduler.rs");
        assert_eq!(source.matches("round_failure::handle(").count(), 1);
        assert_eq!(source.matches("round_failure::retire_done(").count(), 1);
    }

    #[test]
    fn first_request_is_reconciled_after_serial_retirement_before_idle() {
        let source = include_str!("../scheduler.rs");
        let (_, serve) = source.split_once("pub(super) fn serve<").unwrap();
        let (boundary, _) = serve.split_once("time_idle_wait(").unwrap();
        let observe = boundary.find("device::observe_completed(").unwrap();
        let retire = boundary.find("round_failure::retire_done(").unwrap();
        let sample = boundary.find("requests.reconcile_completed()").unwrap();
        assert!(observe < retire && retire < sample,
            "a single request must be sampled on its own joined retirement boundary");
    }

    /// The reset classification: only a failure that may have left a wave in
    /// flight resets; the client-gone text is the untyped string it replaced.
    #[test]
    fn only_a_possibly_in_flight_failure_resets_the_links() {
        assert!(!needs_reset(&anyhow::Error::new(ClientGone)));
        assert!(!needs_reset(&anyhow::Error::new(super::super::super::ScoringDone)));
        assert!(needs_reset(&fault("native GPU execution failed")));
        let mut stored: Option<anyhow::Result<()>> = Some(Err(fault("packed prefill of 2 prompts: wire down")));
        assert!(mark_recovered(&mut stored));
        assert!(!mark_recovered(&mut stored), "a recovered failure is marked once");
        let error = stored.unwrap().unwrap_err();
        assert!(!needs_reset(&error));
        assert_eq!(format!("{error:#}"), "packed prefill of 2 prompts: wire down", "the client text is unchanged");
        assert_eq!(ClientGone.to_string(), "client disconnected", "the log line and client message do not move");
    }
}
