//! Loop abort: the shared serving-path wiring for [`RepeatGuard`].
//!
//! Every family's serve loop builds one [`LoopAbort`] per admitted request from
//! the boot-time [`LoopAbortConfig`], feeds it each generated token id, and
//! treats a `true` from [`LoopAbort::push`] exactly like the `max_tokens` finish:
//! flush the decoder, send `Finish { Length }`, and retire the row in the same
//! round. The abort also sets `usage.finish_detail = "repetition"` and bumps the
//! `loop_aborts` console total.
//!
//! The knobs are generic (`--loop-abort-run`, `CUTEAFD_LOOP_ABORT_RUN`, ...) so
//! every family shares them; the rule itself lives in [`super::repeat_guard`].
//! They are boot-time configuration only: the values are read once at startup
//! and there is no runtime setter or admin endpoint.
//!
//! Each rule has its own off switch: `--loop-abort-run 0` disables rule R and
//! `--loop-fast-span 0` disables rule F. The detector is fully off only when
//! **both** are zero; setting just one leaves the other rule active.

use clap::Args;
use cuteafd_api::openai::FinishDetail;

use super::repeat_guard::{LoopHit, RepeatGuard};

/// The four loop-abort knobs, flattened into every family's serve args.
#[derive(Debug, Clone, Copy, Args)]
pub struct LoopAbortArgs {
    /// Loop abort: end a response with finish_reason=length once this many
    /// consecutive 32-token shingles are an eighth-or-later verbatim copy of
    /// earlier output (rule R). Rule R only considers blocks longer than 256
    /// tokens; shorter units are rule F's. 0 = off.
    #[arg(long, default_value_t = 512, env = "CUTEAFD_LOOP_ABORT_RUN",
        value_parser = clap::value_parser!(u32).range(0..=65536))]
    pub loop_abort_run: u32,

    /// Loop abort: how many verbatim copies of a block count as a loop (rule R).
    /// 8 = the shipped patience.
    #[arg(long, default_value_t = 8, env = "CUTEAFD_LOOP_ABORT_COPIES",
        value_parser = clap::value_parser!(u32).range(2..=64))]
    pub loop_abort_copies: u32,

    /// Loop abort: the fast short-cycle rule (F) fires once the copies after the
    /// first span at least this many tokens. 0 = off.
    #[arg(long, default_value_t = 1024, env = "CUTEAFD_LOOP_FAST_SPAN",
        value_parser = clap::value_parser!(u32).range(0..=65536))]
    pub loop_fast_span: u32,

    /// Loop abort: how many identical copies of a short unit count as a loop
    /// (rule F). 8 = the shipped patience.
    #[arg(long, default_value_t = 8, env = "CUTEAFD_LOOP_FAST_COPIES",
        value_parser = clap::value_parser!(u32).range(2..=64))]
    pub loop_fast_copies: u32,
}

impl Default for LoopAbortArgs {
    fn default() -> Self {
        Self { loop_abort_run: 512, loop_abort_copies: 8, loop_fast_span: 1024, loop_fast_copies: 8 }
    }
}

impl LoopAbortArgs {
    /// The resolved, copyable config a serve loop hands to each request.
    pub fn config(&self) -> LoopAbortConfig {
        LoopAbortConfig { run: self.loop_abort_run, copies: self.loop_abort_copies,
            fast_span: self.loop_fast_span, fast_copies: self.loop_fast_copies }
    }
}

/// The resolved loop-abort knobs. `Copy`, so a serve loop can build one guard
/// per request without borrowing the args.
#[derive(Debug, Clone, Copy)]
pub struct LoopAbortConfig {
    pub run: u32,
    pub copies: u32,
    pub fast_span: u32,
    pub fast_copies: u32,
}

impl Default for LoopAbortConfig {
    fn default() -> Self {
        LoopAbortArgs::default().config()
    }
}

impl LoopAbortConfig {
    /// Build the per-request guard, sharing the request's finish detail.
    pub fn guard(&self, detail: FinishDetail, request_id: u64) -> LoopAbort {
        LoopAbort {
            guard: RepeatGuard::new(self.run, self.copies, self.fast_span, self.fast_copies),
            detail,
            request_id,
        }
    }
}

/// One request's loop guard: the detector plus the request-local finish detail.
pub struct LoopAbort {
    guard: RepeatGuard,
    detail: FinishDetail,
    request_id: u64,
}

impl LoopAbort {
    /// Feed one generated token. Returns `true` when the reply must be aborted
    /// now; the finish detail and the console total are updated as a side effect.
    pub fn push(&mut self, token: u32) -> bool {
        let Some(hit) = self.guard.push(token) else { return false };
        self.detail.set_repetition();
        super::console::totals::loop_abort();
        let (rule, period, span, period_hint) = match hit {
            LoopHit::Repeat { period } => ("repeat", period, self.guard.consecutive(), self.guard.period_hint()),
            LoopHit::Fast { period } => ("fast", period as usize, self.guard.fast_span(period), None),
        };
        tracing::info!(target: "cuteafd::loop_abort", request_id = self.request_id,
            rule, period, span, period_hint = ?period_hint,
            last_ids = ?self.guard.last_ids(),
            "loop abort: repeated block; finishing with length");
        true
    }

    /// Feed one generated token, honoring `policy`.
    ///
    /// Suppressed whenever `policy.eos_stop_suppressed(generated_before)` is true
    /// (`ignore_eos = true` or `generated_before < min_tokens`), so fixed-length
    /// runs and minimum-length prefixes are never terminated early by post-EOS
    /// repetition and never record a spurious `repetition` finish detail.
    pub fn push_with_policy(
        &mut self,
        token: u32,
        generated_before: usize,
        policy: cuteafd_core::StopPolicy,
    ) -> bool {
        if policy.eos_stop_suppressed(generated_before) {
            return false;
        }
        self.push(token)
    }

    /// The request-local finish detail, for the response renderer.
    pub fn detail(&self) -> &FinishDetail { &self.detail }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_config_never_aborts() {
        let config = LoopAbortConfig { run: 0, copies: 8, fast_span: 0, fast_copies: 8 };
        for period in [1, 300] {
            let detail = FinishDetail::default();
            let mut abort = config.guard(detail.clone(), 1);
            let mut enabled = LoopAbortConfig::default().guard(FinishDetail::default(), 2);
            let mut enabled_aborted = false;
            for token in (0..if period == 1 { 2_000 } else { 3_000 }).map(|i| i % period) {
                assert!(!abort.push(token));
                if !enabled_aborted { enabled_aborted = enabled.push(token); }
            }
            assert!(enabled_aborted, "enabled detector must abort period {period}");
            assert_eq!(detail.name(), None);
        }
    }

    #[test]
    fn abort_sets_the_request_local_detail() {
        let config = LoopAbortConfig::default();
        let detail = FinishDetail::default();
        let other = FinishDetail::default();
        let mut abort = config.guard(detail.clone(), 7);
        let unit: Vec<u32> = (2..602).collect();
        let mut aborted = false;
        for _ in 0..9 {
            for &token in &unit {
                if abort.push(token) { aborted = true; break; }
            }
            if aborted { break; }
        }
        assert!(aborted, "the shipped guard aborts a nine-copy loop");
        assert_eq!(detail.name(), Some("repetition"));
        assert_eq!(other.name(), None, "the detail is request-local");
        assert_eq!(abort.detail().name(), Some("repetition"));
    }

    #[test]
    fn stop_policy_suppresses_loop_abort_under_ignore_eos_and_below_min_tokens() {
        let config = LoopAbortConfig::default();

        // 1. ignore_eos=true: neither short-cycle (rule F) nor long-block (rule R)
        //    ever terminates the request or marks finish_detail = "repetition".
        let ignore = cuteafd_core::StopPolicy { ignore_eos: true, min_tokens: 0 };
        for period in [1u32, 300] {
            let detail = FinishDetail::default();
            let mut abort = config.guard(detail.clone(), 11);
            for pos in 0..6_000 {
                assert!(
                    !abort.push_with_policy((pos as u32) % period, pos, ignore),
                    "ignore_eos must suppress loop abort for period {period} at pos {pos}"
                );
            }
            assert_eq!(detail.name(), None);
        }

        // 2. min_tokens=2000: a repeating stream never aborts while generated_before < 2000,
        //    keeps finish_detail unset below the threshold, and resumes normal loop abort
        //    once generated_before >= 2000.
        let min_policy = cuteafd_core::StopPolicy { ignore_eos: false, min_tokens: 2_000 };
        let detail = FinishDetail::default();
        let mut abort = config.guard(detail.clone(), 12);
        for pos in 0..2_000 {
            assert!(!abort.push_with_policy(42, pos, min_policy));
        }
        assert_eq!(detail.name(), None, "must not mark repetition below min_tokens");
        let mut aborted_at = None;
        for pos in 2_000..5_000 {
            if abort.push_with_policy(42, pos, min_policy) {
                aborted_at = Some(pos);
                break;
            }
        }
        assert!(aborted_at.is_some(), "loop abort must still fire once past min_tokens");
        assert_eq!(detail.name(), Some("repetition"));

        // 3. Default policy still aborts normally.
        let default_detail = FinishDetail::default();
        let mut default_abort = config.guard(default_detail.clone(), 13);
        let hit = (0..2_000).any(|pos| default_abort.push_with_policy(42, pos, cuteafd_core::StopPolicy::default()));
        assert!(hit, "default policy must still abort a 1-token loop");
        assert_eq!(default_detail.name(), Some("repetition"));
    }
}
