//! Serve-loop parts a family scheduler composes: independent decode lanes
//! ([`lanes`]) and the two-part lane commit ([`lanes::LaneCommit`]).
pub mod lanes;

/// Message starts of the GLM chat template: a snapshot right before one is a message boundary.
pub const GLM_MESSAGE_STARTS: [&str; 4] = ["<|system|>", "<|user|>", "<|assistant|>", "<|observation|>"];

/// Derive an `org/model` identifier from an HF cache `models--org--model` ancestor directory.
pub fn model_id(snapshot: &std::path::Path) -> Option<String> {
    snapshot.ancestors().find_map(|dir| {
        let name = dir.file_name()?.to_str()?.strip_prefix("models--")?;
        let (org, model) = name.split_once("--")?;
        Some(format!("{org}/{model}"))
    })
}

use super::console::Ticket;
use cuteafd_api::openai::{InferenceChunk, NativeFailure};
use tokio::sync::mpsc::UnboundedSender;

/// The console ticket owns the once-only retirement transition. Count the
/// whole reply here, including the first token already streamed by prefill.
pub fn retire(ticket: &mut Ticket, generated: usize, requests: &mut u64, generated_total: &mut u64) {
    if ticket.done_once(generated) {
        *requests += 1;
        *generated_total += generated as u64;
    }
}

/// Called after first-token emission and prompt retention. A continuing
/// request is counted only when it leaves decode or the KV reserve.
#[must_use]
pub fn retire_first(emitted: anyhow::Result<bool>, events: &UnboundedSender<Result<InferenceChunk, NativeFailure>>,
    ticket: &mut Ticket, generated: usize, requests: &mut u64, generated_total: &mut u64) -> bool {
    match emitted {
        Ok(false) => return false,
        Ok(true) => {}
        Err(error) => {
            let _ = events.send(Err(NativeFailure::Worker(format!("{error:#}"))));
        }
    }
    retire(ticket, generated, requests, generated_total);
    true
}

/// A host-side validation or per-request constraint/mask failure attributed to
/// one request before its round is committed (either before execution or during
/// uncommitted CPU verification/mask fallback, so surviving members can retry
/// cleanly). Device/transport errors must never be wrapped in this type.
#[derive(Debug, Clone, thiserror::Error)]
#[error("request {id}: {message}; retry the request")]
pub struct RequestFailure {
    pub id: u64,
    pub message: String,
}
/// Two independently rejected requests at the same drained lane boundary.
#[derive(Debug, thiserror::Error)]
#[error("both lanes rejected requests: {}; {}", .0[0], .0[1])]
pub struct RequestFailures(pub [RequestFailure; 2]);

impl RequestFailure {
    pub fn new(id: u64, message: impl ToString) -> Self { Self { id, message: message.to_string() } }
    pub fn retry(&self) -> cuteafd_api::openai::NativeFailure {
        cuteafd_api::openai::NativeFailure::Retry(self.to_string())
    }
    pub fn check_lane(id: u64, occupied: usize, capacity: usize) -> Result<(), Self> {
        if occupied < capacity { Ok(()) } else {
            Err(Self::new(id, "decode lane request capacity exhausted"))
        }
    }
}

/// Forward the original startup error, never its Display text. After readiness,
/// the scheduler keeps ownership of its normal completion result.
pub fn forward_initialization(result: anyhow::Result<()>, ready: bool,
    context: &'static str, send: impl FnOnce(anyhow::Error) -> Result<(), anyhow::Error>) -> anyhow::Result<()> {
    if !ready { return result; }
    let error = match result {
        Err(error) => error.context(context),
        Ok(()) => anyhow::anyhow!("{context}: worker exited before readiness"),
    };
    match send(error) { Ok(()) => Ok(()), Err(error) => Err(error) }
}

#[cfg(test)]
mod readiness_tests {
    #[test]
    fn all_startup_channels_use_typed_forwarding() {
        for (family, rel) in [
            ("deepseek_v4", "serve.rs"),
            ("ergo", "serve.rs"),
            ("glm5", "serve.rs"),
            ("glm5_flash", "serve.rs"),
            ("glm54", "serve.rs"),
            ("kimi_k3", "serve.rs"),
            ("mimo_v2", "serve.rs"),
            ("muse_glimmer", "serve.rs"),
            ("muse_spark", "serve.rs"),
            ("qwen3_5", "serve.rs"),
            ("qwen4", "serve.rs"),
            ("step5", "serve.rs"),
            ("hy4_flash", "serve.rs"),
            ("hy4", "serve.rs"),
            ("lfm3", "serve.rs"),
            ("ling33", "serve.rs"),
            ("nemochonk", "serve.rs"),
            ("deepseek_v41", "v41_native_serve.rs"),
            ("deepseek_v41", "v41_vision_encoder.rs"),
        ] {
            let source = crate::shared::source_paths::read_family_source(family, rel);
            assert!(source.contains("shared::serve::forward_initialization("), "{family}/{rel}");
        }
        let error = super::forward_initialization(Ok(()), true, "fixture", Err).unwrap_err();
        assert!(error.to_string().contains("exited before readiness"));
        let result = super::forward_initialization(Ok(()), false, "fixture", |_| panic!("already ready"));
        assert!(result.is_ok());
    }


}

#[cfg(test)]
mod retirement_tests {
    use super::*;
    use crate::shared::{console, probe};
    use std::time::Instant;
    use tokio::sync::mpsc;

    #[test]
    fn continuation_waits_for_decode_but_an_immediate_stop_can_trigger_first_request() {
        let (tx, _rx) = mpsc::unbounded_channel();
        let (mut requests, mut tokens) = (0, 0);
        let once = std::sync::Once::new();
        let mut samples = 0;
        let mut continuing = console::admit(1, 0, 2, false, 0, Instant::now(), None);
        continuing.first(65);
        assert!(!retire_first(Ok(false), &tx, &mut continuing, 1, &mut requests, &mut tokens));
        probe::first_request(&once, requests, || samples += 1);
        assert_eq!((requests, tokens, samples), (0, 0, 0));

        let mut immediate = console::admit(1, 0, 8, false, 0, Instant::now(), None);
        immediate.finishing();
        immediate.first(66);
        assert!(retire_first(Ok(true), &tx, &mut immediate, 1, &mut requests, &mut tokens));
        probe::first_request(&once, requests, || samples += 1);
        assert_eq!((requests, tokens, samples), (1, 1, 1));
        retire(&mut immediate, 1, &mut requests, &mut tokens);
        continuing.finishing();
        retire(&mut continuing, 2, &mut requests, &mut tokens);
        probe::first_request(&once, requests, || samples += 1);
        assert_eq!((requests, tokens, samples), (2, 3, 1));
    }

    #[test]
    fn first_token_error_retires_even_if_client_left_and_reports_only_once() {
        for disconnected in [true, false] {
            let (tx, mut rx) = mpsc::unbounded_channel();
            if disconnected { rx.close(); }
            let mut ticket = console::admit(1, 0, 1, false, 0, Instant::now(), None);
            ticket.first(65);
            let (mut requests, mut tokens) = (0, 0);
            assert!(retire_first(Err(anyhow::anyhow!("first token")), &tx, &mut ticket, 1, &mut requests, &mut tokens));
            retire(&mut ticket, 1, &mut requests, &mut tokens);
            assert_eq!((requests, tokens), (1, 1));
            if !disconnected {
                assert!(matches!(rx.try_recv(), Ok(Err(NativeFailure::Worker(s))) if s == "first token"));
            }
            assert!(rx.try_recv().is_err());
        }
    }

    fn check_retirement_sites(family: &str, source: &str) {
        let schedule = source.split_once("\nfn schedule(").unwrap().1.split_once("\nasync fn decode_round(").unwrap().0;
        let first = schedule.split_once("let emitted = request.emit(").unwrap().1
            .split_once("prefills.settle(").unwrap().0;
        let mut remaining = first;
        for stage in ["request.ticket.first(", "retain_prompt(", "if crate::shared::serve::retire_first(emitted,",
            "request.generated, &mut requests, &mut generated_total)", "release(", "} else {", "active.push(request)"] {
            remaining = remaining.split_once(stage).unwrap_or_else(|| panic!("{family} missing {stage}")).1;
        }
        assert!(!first.contains("request.job.events.send("), "{family} duplicate failure");
        assert_eq!(schedule.matches("serve::retire(&mut request.ticket, request.generated,").count(), 2, "{family}");
        assert!(!schedule.contains("requests += 1"), "{family} duplicated counter");
        let idle = schedule.split_once("AdmissionPoll::Empty").unwrap().1.split_once("time_idle_wait(").unwrap().0;
        assert!(idle.contains("stats, requests, generated_total,"), "{family} stale idle counts");
        let publish = source.split_once("\nfn publish(").unwrap().1.split_once("\n}").unwrap().0;
        assert!(publish.contains("first_request(&FIRST, requests,"), "{family} missing capture");
    }

    #[test]
    fn glm5_retires_first_token_before_idle_receive() {
        check_retirement_sites("glm5", &crate::shared::source_paths::read_family_source("glm5", "serve.rs"));
    }

    #[test]
    fn glm5_flash_delegates_retirement_to_shared_scheduler() {
        let source = crate::shared::source_paths::read_family_source("glm5_flash", "serve.rs");
        assert!(source.contains("scheduler::schedule("));
    }

    #[test]
    fn mimo_v2_delegates_retirement_to_shared_scheduler() {
        let source = crate::shared::source_paths::read_family_source("mimo_v2", "serve.rs");
        assert!(source.contains("shared::qwen::scheduler::schedule("));
    }

    #[test]
    fn deepseek_v4_delegates_retirement_to_shared_scheduler() {
        let source = crate::shared::source_paths::read_family_source("deepseek_v4", "serve.rs");
        let prod = source.split("#[cfg(test)]").next().unwrap();
        assert_eq!(prod.matches("scheduler::schedule(").count(), 1);
        assert!(prod.contains("primary_process_gpu_turn(true)"));
        assert!(!prod.contains("fn decode_round(") && !prod.contains("TokenSelector::new("));
        assert!(!prod.contains("push_next(") && !prod.contains("push_sequence_isolated("));
        assert!(prod.split_once("scheduler::schedule(").unwrap().1.contains("vec![eos]"));
    }

    #[test]
    fn qwen_calls_first_token_handler_at_admission() {
        let (helpers, schedule) = include_str!("qwen/scheduler.rs").split_once("\npub fn schedule").unwrap();
        let first = helpers.split_once("fn emit_first(").unwrap().1.split_once("fn emit(").unwrap().0;
        let retained = first.split_once("retain_prompt(&self.placement);").unwrap().1;
        assert!(retained.contains("serve::retire_first(emitted, &self.job.events, &mut self.ticket, self.generated,"));
        assert!(!first.contains("self.job.events.send("));
        let schedule = schedule.split_once("\nasync fn decode_round").unwrap().0;
        assert!(schedule.contains("if request.emit_first(|placement| retain_prompt(cache, placement), &mut requests, &mut generated_total)"));
        assert_eq!(schedule.matches("serve::retire(&mut request.ticket, request.generated,").count(), 2);
    }

    #[test]
    fn every_scheduler_honors_ignore_eos_and_min_tokens() {
        // Every non-V4.1 standalone scheduler + shared Qwen scheduler (covering 16 families)
        // must wire both emission-time stop suppression and selection-time min_tokens masking,
        // leaving zero bare unmasked `batch.push_next(` / `batch.push_sequence_isolated(` sites.
        for (name, source) in [
            ("shared/qwen/scheduler.rs", include_str!("qwen/scheduler.rs").to_owned()),
            ("glm5/serve.rs", crate::shared::source_paths::read_family_source("glm5", "serve.rs")),
        ] {
            assert!(source.contains("eos_stop_suppressed("), "{name} missing eos_stop_suppressed");
            assert!(source.contains("loop_abort.push_with_policy("), "{name} missing loop_abort.push_with_policy");
            assert!(source.contains("self.constraint = None;"), "{name} missing finished-grammar drop");
            assert!(source.contains("note_suppressed_stop("), "{name} missing note_suppressed_stop");
            let emit_fn = source.split_once("fn emit(").expect("emit fn").1
                .split_once("fn finish(").expect("finish fn").0;
            assert!(emit_fn.contains("self.job.events.is_closed()"), "{name} emit missing disconnect check");
            assert!(source.contains("push_next_with_stop("), "{name} missing push_next_with_stop");
            assert!(source.contains("push_sequence_isolated_with_stop("), "{name} missing push_sequence_isolated_with_stop");
            assert!(source.contains("select_host_with_stop("), "{name} missing select_host_with_stop");
            // The shared scheduler interleaves test modules with production code.
            assert!(!source.contains("batch.push_next("), "{name} still has bare batch.push_next(");
            assert!(!source.contains("batch.push_sequence_isolated("), "{name} still has bare batch.push_sequence_isolated(");
            assert!(!source.contains("loop_abort.push("), "{name} still has bare loop_abort.push(");
        }
        // DeepSeek V4.1 scheduler covers both single-lane and independent dual-lane execution.
        let v41 = crate::shared::source_paths::read_family_source("deepseek_v41", "v41_native_serve/scheduler.rs");
        let v41_code = v41.split("#[cfg(test)]\nmod sampling_tests").next().unwrap();
        assert!(v41_code.contains("eos_stop_suppressed("), "v41 missing eos_stop_suppressed");
        assert!(v41_code.contains("loop_abort.push_with_policy("), "v41 missing loop_abort.push_with_policy");
        assert!(!v41_code.contains("loop_abort.push("), "v41 still has bare loop_abort.push(");
        assert!(v41_code.contains("self.constraint = None;"), "v41 missing finished-grammar drop");
        assert!(v41_code.contains("note_suppressed_stop("), "v41 missing note_suppressed_stop");
        let v41_emit = v41_code.split_once("fn emit_one(").expect("emit_one").1
            .split_once("fn end(").expect("end").0;
        assert!(v41_emit.contains("self.job.events.is_closed()"), "v41 emit_one missing disconnect check");
        assert!(v41_code.contains("apply_logit_mask_cow("), "v41 missing prefill apply_logit_mask_cow");
        assert!(v41_code.contains("apply_logit_mask("), "v41 missing frontier apply_logit_mask");
        let verify = v41_code.split_once("fn push_verify_rows(").expect("push_verify_rows").1
            .split_once("\n}").unwrap().0;
        assert!(verify.contains("batch.push_sequence_with_stop("), "v41 missing selection-time stop policy");
        assert!(v41_code.contains("settle_verification(inputs,") && v41_code.contains("policy: request.job.stop_policy()"),
            "v41 must settle with the request stop policy");
        assert!(include_str!("qwen/scheduler.rs").contains("verify_dspark_greedy_policy("));
        assert!(!v41_code.contains("verify_dspark_greedy("), "v41 still has bare verify_dspark_greedy(");
    }
}
