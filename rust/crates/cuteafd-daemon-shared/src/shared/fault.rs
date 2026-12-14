//! Test-only fault injection at request-local failure sites (#1817).
//!
//! Compiled into unit tests and into WIP coordinator builds that opt in with
//! the `dev-fault-hooks` Cargo feature (`CUTEAFD_WIP_CARGO_FEATURES`). Release
//! builds never set the feature: there [`fire`] is a constant `false`.
//!
//! A feature build arms a site with `CUTEAFD_DIAG_FAULT_<SITE>=N`, which
//! `run-family.sh` forwards like every `CUTEAFD_DIAG_*` name: the site fires
//! once, on its N-th visit after the API published readiness (startup and
//! warm-up never fire). Tests arm the current thread with [`arm_for_test`].

/// A failure site a hook may fire at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Site {
    /// The mapped token-table gather wait at its consumer reports a timeout.
    GatherTimeout,
    /// A recoverable submission boundary fails before its body queues anything.
    BeforeSubmission,
    /// One two-GPU hop (MiniMax Layers, every HopLink) or peer-exchange push
    /// (Heads) is issued without its peer push, so the matching abortable wait
    /// times out (#2542 repro: the device skips the wait). One shared countdown.
    DropPeerPush,
}

#[cfg(any(test, feature = "dev-fault-hooks", feature = "test-support"))]
impl Site {
    const ALL: [Site; 3] = [Site::GatherTimeout, Site::BeforeSubmission, Site::DropPeerPush];
    fn index(self) -> usize { self as usize }
    #[cfg(feature = "dev-fault-hooks")]
    fn env(self) -> &'static str {
        match self {
            Site::GatherTimeout => "CUTEAFD_DIAG_FAULT_GATHER_TIMEOUT",
            Site::BeforeSubmission => "CUTEAFD_DIAG_FAULT_BEFORE_SUBMISSION",
            Site::DropPeerPush => cuteafd_loader::serving_capacity::DROP_PEER_PUSH_FAULT,
        }
    }
}

#[cfg(any(test, feature = "dev-fault-hooks", feature = "test-support"))]
mod armed {
    use super::Site;
    use std::cell::Cell;

    thread_local! {
        /// Per-thread countdowns (0: disarmed): tests run in parallel threads.
        static LOCAL: [Cell<u32>; 3] = const { [Cell::new(0), Cell::new(0), Cell::new(0)] };
    }

    pub(super) fn local(site: Site) -> bool {
        LOCAL.with(|counts| {
            let count = &counts[site.index()];
            match count.get() {
                0 => false,
                1 => { count.set(0); true }
                n => { count.set(n - 1); false }
            }
        })
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(super) fn arm(site: Site, nth: u32) {
        LOCAL.with(|counts| counts[site.index()].set(nth));
    }

    #[cfg(feature = "dev-fault-hooks")]
    pub(super) fn global(site: Site) -> bool {
        use std::sync::{atomic::{AtomicU32, Ordering}, OnceLock};
        static COUNTS: OnceLock<[AtomicU32; 3]> = OnceLock::new();
        let counts = COUNTS.get_or_init(|| Site::ALL.map(|site| {
            let nth = std::env::var(site.env()).ok().and_then(|value| value.parse::<u32>().ok()).unwrap_or(0);
            if nth > 0 { tracing::warn!(site = ?site, nth, "dev fault hook armed"); }
            AtomicU32::new(nth)
        }));
        let count = &counts[site.index()];
        if count.load(Ordering::Acquire) == 0 || cuteafd_bench::context::readiness_s().is_none() { return false; }
        // Exactly one visit observes the 1 -> 0 transition.
        count.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1)) == Ok(1)
    }
}

/// Whether an armed hook fires at `site` now (always false in release builds).
#[inline]
pub fn fire(site: Site) -> bool {
    #[cfg(any(test, feature = "dev-fault-hooks", feature = "test-support"))]
    {
        let mut fired = armed::local(site);
        #[cfg(feature = "dev-fault-hooks")]
        { fired = fired || armed::global(site); }
        if fired { tracing::warn!(site = ?site, "dev fault hook fired"); }
        fired
    }
    #[cfg(not(any(test, feature = "dev-fault-hooks", feature = "test-support")))]
    {
        let _ = site;
        false
    }
}

/// Test-only device peer-wait timeout for a `DropPeerPush` repro (#2542). A
/// feature build armed with `CUTEAFD_DIAG_FAULT_DROP_PEER_PUSH` shortens the
/// 60 s device wait to `CUTEAFD_DIAG_FAULT_PEER_WAIT_TIMEOUT_MS` (default 1000),
/// below the Spark exchange's 5 s no-progress watchdog, so the device records the
/// skipped wait before a Spark-backed card fails its wire. Always `None` in
/// release builds and when the site is not armed.
pub fn drop_push_wait_timeout() -> Option<std::time::Duration> {
    #[cfg(feature = "dev-fault-hooks")]
    {
        if !cuteafd_loader::serving_capacity::drop_peer_push_fault_armed() { return None; }
        let ms = std::env::var("CUTEAFD_DIAG_FAULT_PEER_WAIT_TIMEOUT_MS").ok()
            .and_then(|value| value.parse::<u64>().ok()).filter(|&ms| ms > 0).unwrap_or(1000);
        tracing::warn!(ms, "dev fault hook shortens the device peer-wait timeout");
        Some(std::time::Duration::from_millis(ms))
    }
    #[cfg(not(feature = "dev-fault-hooks"))]
    { None }
}

/// Arms `site` on this thread to fire on its `nth` visit (1: the next one).
#[cfg(any(test, feature = "test-support"))]
pub fn arm_for_test(site: Site, nth: u32) { armed::arm(site, nth) }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn armed_site_fires_once_on_its_nth_visit_and_only_on_its_thread() {
        assert!(!fire(Site::GatherTimeout));
        arm_for_test(Site::GatherTimeout, 2);
        assert!(std::thread::spawn(|| !fire(Site::GatherTimeout)).join().unwrap());
        assert!(!fire(Site::BeforeSubmission));
        assert!(!fire(Site::GatherTimeout));
        assert!(fire(Site::GatherTimeout));
        assert!(!fire(Site::GatherTimeout));
    }

    #[test]
    fn release_builds_cannot_enable_dev_fault_hooks() {
        let manifest = include_str!("../../Cargo.toml");
        assert!(manifest.contains("dev-fault-hooks = [\"cuteafd-loader/dev-fault-hooks\"]"));
        let default = manifest.split_once("[features]").unwrap().1.split_once("\n[").unwrap().0;
        assert!(!default.contains("default ="), "no default features may arm fault hooks");
        let release = include_str!("../../../../../scripts/build/build-release-artifacts.sh");
        assert!(release.contains("release coordinator features may not include dev-* hooks"));
    }
}
