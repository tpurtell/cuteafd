//! Owner-thread progress for one ordered Spark miss batch in a pinned GPU step.
//! No resident decode or whole-page restore selects this path.

use super::*;
use std::time::Instant;

/// Only an outstanding cancelled ticket needs further scheduler-driven
/// transport progress. A GPU consumer holds memory without requesting wakes.
struct MissWake<'s> {
    pending: &'s AtomicBool,
    previous: bool,
    hold: &'s mut Option<RecordHold>,
}

impl Drop for MissWake<'_> {
    fn drop(&mut self) {
        if !matches!(
            self.hold.as_ref().map(|h| h.fence),
            Some(RecordFence::Cancelled(_))
        ) {
            self.pending.store(self.previous, Ordering::Release);
        }
    }
}

impl<E: CopyEngine, M: Clone + Default> KvTierRuntime<'_, E, M> {
    /// Call after queuing the selector's D2H and before checking readiness.
    /// The caller owns the selector stream's cancellation guard. `discover`
    /// returns None until the descriptors are ready. Only a nonempty result
    /// authorizes a subsequent owner launch. Retire the same GPU step after
    /// the final consumer, including any cancellation drain.
    ///
    /// Dropping this future cancels unsubmitted chunks. The scheduler retains
    /// any outstanding ticket, source and staging until a terminal poll.
    pub async fn fetch_step_records<'s, F: PrefixFamily<M>>(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        family: &F,
        snapshot: u64,
        consumer: ConsumerEventId,
        scratch: &mut RecordScratch,
        mut discover: impl FnMut() -> Result<Option<&'s [RecordSelection<'s>]>, KvPagingError>,
    ) -> Result<Option<DeviceRange>, KvPagingError> {
        if self.shutdown_done
            || self.record_quarantined
            || self.record_hold.is_some()
            || self.primary.backing_tier() != BackingTier::SparkRdma
            || !self.coordinator.fences().has_consumer(consumer)
        {
            return Err(KvPagingError::Rejected(
                "record fetch requires an available pinned Spark step".into(),
            ));
        }
        let armed = MissWake {
            pending: &self.pending_work,
            previous: self.pending_work.swap(true, Ordering::AcqRel),
            hold: &mut self.record_hold,
        };
        self.wake.notify();
        // The driver's timed notification is primary. Retain the shared
        // scheduler's OS timer fallback for a missing or stalled driver.
        let wait =
            || tokio::time::timeout(Duration::from_millis(2), self.scheduler_wakeup.notified());
        let selections = loop {
            if let Some(rows) = discover()? {
                break rows;
            }
            let _ = wait().await;
        };
        if selections.is_empty() {
            return Ok(None);
        }
        let mut vault = DynVaultHandle(self.primary.as_mut());
        let mut read = RecordRead::begin(
            &mut self.coordinator,
            &mut vault,
            snapshot,
            scratch,
            selections,
            consumer,
        )?;
        read.handoff_on_drop(armed.hold);
        loop {
            match read.poll_until_parked(cache) {
                Ok(Some(range)) => return Ok(Some(range)),
                Ok(None) => {
                    let _ = wait().await;
                }
                Err(err) => {
                    drop(read);
                    drop(armed);
                    self.record_quarantined = !scratch.available();
                    if let KvPagingError::Transport { quiescent, reason } = &err {
                        self.handle_tier_failure(
                            cache,
                            family,
                            BackingTier::SparkRdma,
                            *quiescent,
                            reason,
                            &[],
                            &[],
                        );
                    }
                    return Err(err);
                }
            }
        }
    }

    pub(super) fn poll_cancelled_records<F: PrefixFamily<M>>(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        family: &F,
    ) {
        let Some(RecordFence::Cancelled(ticket)) = self.record_hold.as_ref().map(|h| h.fence)
        else {
            return;
        };
        let tier = BackingTier::SparkRdma;
        let result =
            self.with_tier_vault(cache, tier, |_, vault| poll_record_ticket(vault, ticket));
        if matches!(result, Ok(false)) {
            return;
        }
        let hold = self.record_hold.take().expect("cancelled record ticket");
        match result {
            Ok(true) => hold.release(&mut self.coordinator),
            Err(err) => {
                let quiescent = matches!(
                    err,
                    KvPagingError::Transport {
                        quiescent: true,
                        ..
                    }
                );
                if quiescent {
                    hold.release(&mut self.coordinator);
                } else {
                    self.record_quarantined = true;
                    hold.quarantine(&mut self.coordinator);
                }
                self.handle_tier_failure(
                    cache,
                    family,
                    tier,
                    quiescent,
                    &err.to_string(),
                    &[],
                    &[],
                );
            }
            Ok(false) => unreachable!(),
        }
    }

    pub(super) fn shutdown_records<F: PrefixFamily<M>>(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        family: &F,
    ) {
        let timeout = self.driver.as_ref().map_or(
            super::super::driver::DEFAULT_SHUTDOWN_TIMEOUT,
            ProgressDriverHandle::shutdown_timeout,
        );
        let started = Instant::now();
        while matches!(
            self.record_hold.as_ref().map(|h| h.fence),
            Some(RecordFence::Cancelled(_))
        ) {
            let epoch = self.wake.epoch();
            self.poll_cancelled_records(cache, family);
            if self.record_hold.is_none() {
                return;
            }
            let remaining = timeout.saturating_sub(started.elapsed());
            if remaining.is_zero() {
                break;
            }
            self.wake
                .wait_timeout(epoch, remaining.min(Duration::from_millis(1)));
        }
        if let Some(hold) = self.record_hold.take() {
            // Report unresolved cleanup so the outer scheduler retains the
            // GPU owners even if the progress thread itself joined cleanly.
            self.record_quarantined = true;
            let wedged = matches!(hold.fence, RecordFence::Cancelled(_));
            hold.quarantine(&mut self.coordinator);
            if wedged {
                // Invalidate all Spark directory bindings before shutdown
                // can recycle any other slot on the unproven transport.
                self.handle_tier_failure(
                    cache,
                    family,
                    BackingTier::SparkRdma,
                    false,
                    "cancelled record ticket exceeded the shutdown deadline",
                    &[],
                    &[],
                );
            }
            tracing::error!("quarantined record staging on shutdown without both fences");
        }
    }
}
