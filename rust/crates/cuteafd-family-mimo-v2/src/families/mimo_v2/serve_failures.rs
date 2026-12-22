//! Preserve the fatal scheduler cause for admitted and queued clients.
use cuteafd_api::openai::{InferenceChunk, NativeFailure, NativeRequest};
use tokio::sync::mpsc;

type Event = Result<InferenceChunk, NativeFailure>;

/// Weak senders do not keep finished or cancelled request streams open. The
/// bounded scheduler owns the strong senders until its failure is reported.
#[derive(Default)]
pub(super) struct FailureRecipients {
    events: Vec<mpsc::WeakUnboundedSender<Event>>,
}

impl FailureRecipients {
    pub(super) fn watch(&mut self, events: &mpsc::UnboundedSender<Event>) {
        self.events.retain(|sender| sender.strong_count() != 0);
        // A KV admission retry watches the same request again.
        if !self.events.iter().any(|sender| sender.upgrade().is_some_and(|s| s.same_channel(events))) {
            self.events.push(events.downgrade());
        }
    }

    /// Finish may have been sent while the request still owns turn-cache data.
    /// That client must not receive another terminal event on a later failure.
    pub(super) fn finished(&mut self, events: &mpsc::UnboundedSender<Event>) {
        self.events.retain(|sender| sender.upgrade().is_some_and(|s| !s.same_channel(events)));
    }

    /// Setup may have moved the job into a partially constructed request.
    /// Send the cause before propagating a fatal error. Only a live engine can
    /// retain the prompt and return the placement to the scheduler.
    pub(super) fn setup_failed(&mut self, events: &mpsc::UnboundedSender<Event>, error: anyhow::Error,
        terminal: bool, cleanup: impl FnOnce()) -> anyhow::Result<()> {
        self.finished(events);
        let _ = events.send(Err(NativeFailure::Worker(format!("{error:#}"))));
        if terminal { return Err(error); }
        cleanup();
        Ok(())
    }

    pub(super) fn fail_and_close(&self, error: &anyhow::Error, receive: &mut mpsc::Receiver<NativeRequest>) {
        // Close new queue reservations before draining jobs already queued.
        receive.close();
        let cause = format!("{error:#}");
        for events in self.events.iter().filter_map(mpsc::WeakUnboundedSender::upgrade) {
            let _ = events.send(Err(NativeFailure::Worker(cause.clone())));
        }
        while let Ok(job) = receive.try_recv() {
            let _ = job.events.send(Err(NativeFailure::Worker(cause.clone())));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(events: mpsc::UnboundedSender<Event>) -> NativeRequest {
        NativeRequest { ignore_eos: false, min_tokens: 0, prefill_timing: None, image_groups: Vec::new(),
            prefix_cache_source: Default::default(), finish_detail: Default::default(), literal_spans: Vec::new(), prompt: "queued".into(), constraint: None, images: vec![], media: Vec::new(), audio: Vec::new(), max_tokens: 1,
            sampling: Default::default(), stop_token_ids: vec![], events, usage: None, probe: None,
        }
    }

    #[test]
    fn fatal_cause_reaches_admitted_waiting_and_queued_requests_once() {
        let mut recipients = FailureRecipients::default();
        let mut senders = Vec::new();
        let mut receivers = Vec::new();
        // Active decode, pending prefill and deferred KV admission.
        for _ in 0..3 {
            let (tx, rx) = mpsc::unbounded_channel();
            recipients.watch(&tx);
            recipients.watch(&tx);
            senders.push(tx);
            receivers.push(rx);
        }
        let (queue, mut receive) = mpsc::channel(2);
        let (tx, rx) = mpsc::unbounded_channel();
        assert!(queue.try_send(job(tx)).is_ok());
        receivers.push(rx);
        let error = anyhow::anyhow!("real backend failure").context("target submission");
        recipients.fail_and_close(&error, &mut receive);
        assert!(queue.is_closed());
        assert!(receive.is_empty());
        for mut events in receivers {
            assert!(matches!(events.try_recv(), Ok(Err(NativeFailure::Worker(cause)))
                if cause == "target submission: real backend failure"));
            assert!(events.try_recv().is_err(), "duplicate terminal event");
        }
    }

    #[test]
    fn a_finished_response_does_not_receive_a_later_scheduler_error() {
        let mut recipients = FailureRecipients::default();
        let (tx, mut rx) = mpsc::unbounded_channel();
        recipients.watch(&tx);
        assert!(tx.send(Ok(InferenceChunk::Finish {
            finish_reason: cuteafd_api::openai::InferenceFinishReason::Stop,
        })).is_ok());
        recipients.finished(&tx);
        let (_queue, mut receive) = mpsc::channel(1);
        recipients.fail_and_close(&anyhow::anyhow!("later failure"), &mut receive);
        assert!(matches!(rx.try_recv(), Ok(Ok(InferenceChunk::Finish { .. }))));
        assert!(matches!(rx.try_recv(), Err(mpsc::error::TryRecvError::Empty)));
    }

    #[test]
    fn finished_requests_do_not_keep_the_stream_or_registry_alive() {
        let mut recipients = FailureRecipients::default();
        let (tx, mut rx) = mpsc::unbounded_channel();
        recipients.watch(&tx);
        drop(tx);
        assert!(matches!(rx.try_recv(), Err(mpsc::error::TryRecvError::Disconnected)));
        let (next, mut events) = mpsc::unbounded_channel();
        recipients.watch(&next);
        assert_eq!(recipients.events.len(), 1);
        let (_queue, mut receive) = mpsc::channel(1);
        recipients.fail_and_close(&anyhow::anyhow!("later failure"), &mut receive);
        assert!(matches!(events.try_recv(), Ok(Err(NativeFailure::Worker(cause))) if cause == "later failure"));
        assert!(matches!(rx.try_recv(), Err(mpsc::error::TryRecvError::Disconnected)));
    }

    #[test]
    fn setup_uses_one_error_sender_and_releases_once() {
        let source = include_str!("serve.rs");
        let setup = source.split_once("engine.mtp_reset(p.placement.ring").unwrap().1
            .split_once("prefills.settle(").unwrap().0;
        assert_eq!(setup.matches("p.job.events.clone()").count(), 1, "retain a single setup sender");
        let failed = setup.split_once("Err(error) =>").unwrap().1;
        assert_eq!(failed.matches("failures.setup_failed(").count(), 1);
        assert!(!failed.contains(".send("));
        assert_eq!(failed.matches("retain_prompt(cache, &placement)").count(), 1);
        assert_eq!(failed.matches("release(family, cache, &mut free_rings, &mut free_slots, &placement, slot)").count(), 1);
    }

    #[test]
    fn setup_reports_once_even_if_the_scheduler_fails_and_only_recycles_live_placements() {
        for terminal in [false, true] {
            let mut recipients = FailureRecipients::default();
            let (events, mut client) = mpsc::unbounded_channel();
            let (other, mut waiting) = mpsc::unbounded_channel();
            recipients.watch(&events);
            recipients.watch(&other);
            let mut releases = 0;
            let error = anyhow::anyhow!("decoder unavailable").context("setup");
            let result = recipients.setup_failed(&events, error, terminal, || releases += 1);
            assert_eq!(releases, usize::from(!terminal));
            assert!(matches!(client.try_recv(), Ok(Err(NativeFailure::Worker(cause)))
                if cause == "setup: decoder unavailable"));
            let fatal = if terminal {
                result.unwrap_err()
            } else {
                result.unwrap();
                anyhow::anyhow!("later failure")
            };
            let (_queue, mut receive) = mpsc::channel(1);
            recipients.fail_and_close(&fatal, &mut receive);
            assert!(matches!(waiting.try_recv(), Ok(Err(NativeFailure::Worker(cause)))
                if cause == if terminal { "setup: decoder unavailable" } else { "later failure" }));
            assert!(matches!(client.try_recv(), Err(mpsc::error::TryRecvError::Empty)));
            drop(events);
            assert!(matches!(client.try_recv(), Err(mpsc::error::TryRecvError::Disconnected)));
        }
    }

    #[test]
    fn disconnected_client_still_releases_the_placement() {
        let mut recipients = FailureRecipients::default();
        let (events, client) = mpsc::unbounded_channel();
        recipients.watch(&events);
        drop(client);
        let mut releases = 0;
        recipients.setup_failed(&events, anyhow::anyhow!("setup"), false, || releases += 1).unwrap();
        assert_eq!(releases, 1);
        assert!(recipients.events.is_empty());
    }

    #[test]
    fn finished_responses_leave_fatal_fanout_before_sealing_can_fail() {
        let round = include_str!("serve.rs").split_once("\nasync fn decode_round(").unwrap().1;
        let seal = round.split_once("engine.seal_committed(&commits)?").unwrap().0;
        assert!(seal.contains("if done { failures.finished(&request.job.events); }"));
    }

    #[test]
    fn missing_prefill_output_reports_an_error_before_releasing() {
        let missing = include_str!("serve.rs").split_once("if p.first.is_none() && p.logits.is_none()").unwrap().1
            .split_once("continue;").unwrap().0;
        assert_eq!(missing.matches("failures.setup_failed(&p.job.events,").count(), 1);
        assert_eq!(missing.matches("release(").count(), 1);
    }
}
