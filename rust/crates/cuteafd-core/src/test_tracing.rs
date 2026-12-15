//! Race-free scoped `tracing` subscriber helpers for parallel unit tests.
//!
//! In `tracing-core 0.1.36`, `Dispatchers` sets `has_just_one = true` whenever
//! at most one live [`tracing::Dispatch`] exists in `LOCKED_DISPATCHERS`. While
//! `has_just_one` is true, `rebuilder()` skips `LOCKED_DISPATCHERS`'s `RwLock`
//! and returns `Rebuilder::JustOne`, evaluating only the calling thread's
//! default dispatcher; an unsubscribed thread registering a callsite therefore
//! caches `Interest::never()` process-wide and can even overwrite a concurrent
//! subscriber's interest rebuild if suspended mid-registration.
//!
//! Crucially, `tracing-core 0.1.36` initializes `MAX_LEVEL` to
//! [`LevelFilter::OFF`] (`metadata.rs:245`), and every `tracing` macro checks
//! `level_enabled!` (`lvl <= LevelFilter::current()`) before calling
//! `__CALLSITE.interest()`. Using `NoSubscriber` as a permanent sentinel would
//! break that gate because `NoSubscriber::max_level_hint()` inherits `None`,
//! which `callsite.rs:412` maps to `LevelFilter::TRACE` — raising `MAX_LEVEL`
//! on the first sentinel while `has_just_one` is still `true` and opening an
//! in-flight `JustOne` registration window before the second sentinel lands.
//!
//! Instead, we retain two process-lifetime [`SilentOffSubscriber`] dispatches
//! whose `max_level_hint()` returns `Some(LevelFilter::OFF)` and whose
//! `register_callsite()` returns `Interest::never()`:
//! 1. Before initialization, `MAX_LEVEL == OFF`, so no macro callsite can
//!    enter `DefaultCallsite::register()`.
//! 2. Sentinel #1 registers with `len == 1` (`has_just_one = true`), keeping
//!    `MAX_LEVEL == OFF` so still no thread can enter callsite registration.
//! 3. Sentinel #2 registers with `len == 2`, storing `has_just_one = false`
//!    (`SeqCst`) while `MAX_LEVEL` is still `OFF`.
//! 4. Only when a real test subscriber subsequently calls `Dispatch::new` does
//!    `LOCKED_DISPATCHERS.write()` raise `MAX_LEVEL` above `OFF`, strictly
//!    after `has_just_one` is permanently `false` (`len >= 2` forever). No
//!    logging thread can therefore ever observe `MAX_LEVEL != OFF` while
//!    `has_just_one` is `true`, closing the `Rebuilder::JustOne` path completely.

use std::sync::OnceLock;

use tracing::{
    callsite::rebuild_interest_cache,
    dispatcher::{self, DefaultGuard, Dispatch},
    level_filters::LevelFilter,
    span::{Attributes, Id, Record},
    subscriber::Interest,
    Event, Metadata, Subscriber,
};

struct SilentOffSubscriber;

impl Subscriber for SilentOffSubscriber {
    #[inline]
    fn max_level_hint(&self) -> Option<LevelFilter> {
        Some(LevelFilter::OFF)
    }

    #[inline]
    fn register_callsite(&self, _: &'static Metadata<'static>) -> Interest {
        Interest::never()
    }

    #[inline]
    fn enabled(&self, _: &Metadata<'_>) -> bool {
        false
    }

    fn new_span(&self, _: &Attributes<'_>) -> Id {
        Id::from_u64(0xDEAD)
    }

    fn record(&self, _: &Id, _: &Record<'_>) {}
    fn record_follows_from(&self, _: &Id, _: &Id) {}
    fn event(&self, _: &Event<'_>) {}
    fn enter(&self, _: &Id) {}
    fn exit(&self, _: &Id) {}
}

static KEEP_MULTI_DISPATCHER: OnceLock<[Dispatch; 2]> = OnceLock::new();

fn ensure_multi_dispatcher() {
    KEEP_MULTI_DISPATCHER.get_or_init(|| {
        [
            Dispatch::new(SilentOffSubscriber),
            Dispatch::new(SilentOffSubscriber),
        ]
    });
}

/// Set `subscriber` as this thread's default dispatcher for the lifetime of the
/// returned guard, preventing `tracing-core`'s single-dispatcher interest-cache
/// race across parallel test threads.
#[must_use = "Dropping the guard unregisters the subscriber."]
pub fn set_default<S>(subscriber: S) -> DefaultGuard
where
    S: Subscriber + Send + Sync + 'static,
{
    ensure_multi_dispatcher();
    let dispatch = Dispatch::new(subscriber);
    let guard = dispatcher::set_default(&dispatch);
    rebuild_interest_cache();
    guard
}

/// Run `f` with `subscriber` installed as this thread's default dispatcher,
/// preventing `tracing-core`'s single-dispatcher interest-cache race across
/// parallel test threads.
pub fn with_default<S, T>(subscriber: S, f: impl FnOnce() -> T) -> T
where
    S: Subscriber + Send + Sync + 'static,
{
    let _guard = set_default(subscriber);
    f()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Barrier,
    };
    use tracing::Level;

    struct LevelCapture {
        max_level: Level,
        count: Arc<AtomicUsize>,
    }

    impl Subscriber for LevelCapture {
        fn enabled(&self, metadata: &Metadata<'_>) -> bool {
            *metadata.level() <= self.max_level
        }
        fn max_level_hint(&self) -> Option<LevelFilter> {
            Some(self.max_level.into())
        }
        fn new_span(&self, _: &Attributes<'_>) -> Id {
            Id::from_u64(1)
        }
        fn record(&self, _: &Id, _: &Record<'_>) {}
        fn record_follows_from(&self, _: &Id, _: &Id) {}
        fn event(&self, _: &Event<'_>) {
            self.count.fetch_add(1, Ordering::SeqCst);
        }
        fn enter(&self, _: &Id) {}
        fn exit(&self, _: &Id) {}
    }

    struct WorkerGroup {
        stop: Arc<AtomicBool>,
        handles: Vec<std::thread::JoinHandle<()>>,
    }

    impl WorkerGroup {
        fn spawn(count: usize, f: fn()) -> Self {
            let stop = Arc::new(AtomicBool::new(false));
            let handles = (0..count)
                .map(|_| {
                    let stop = Arc::clone(&stop);
                    std::thread::spawn(move || {
                        while !stop.load(Ordering::Relaxed) {
                            f();
                        }
                    })
                })
                .collect();
            Self { stop, handles }
        }

        fn stop_and_join(mut self) {
            self.stop.store(true, Ordering::Relaxed);
            for handle in self.handles.drain(..) {
                handle.join().unwrap();
            }
        }
    }

    impl Drop for WorkerGroup {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Relaxed);
            for handle in self.handles.drain(..) {
                let _ = handle.join();
            }
        }
    }

    #[test]
    fn silent_off_sentinel_keeps_max_level_off_until_real_subscriber_registers() {
        const CHILD: &str = "CUTEAFD_TEST_TRACING_OFF_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "test_tracing::tests::silent_off_sentinel_keeps_max_level_off_until_real_subscriber_registers",
                    "--exact",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed; 0 failed"),
                "isolated test_tracing invariant failed: {stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }
        assert_eq!(SilentOffSubscriber.max_level_hint(), Some(LevelFilter::OFF));
        assert_eq!(LevelFilter::current(), LevelFilter::OFF);
        ensure_multi_dispatcher();
        // Both sentinels are now live (`has_just_one == false` permanently) while MAX_LEVEL
        // is still OFF, so no macro callsite can enter `Rebuilder::JustOne` during init.
        assert_eq!(LevelFilter::current(), LevelFilter::OFF);
        let count = Arc::new(AtomicUsize::new(0));
        with_default(
            LevelCapture { max_level: Level::ERROR, count: Arc::clone(&count) },
            || {
                assert_eq!(LevelFilter::current(), LevelFilter::ERROR);
                tracing::error!("post-init event");
            },
        );
        assert_eq!(count.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn other_thread_logging_first_does_not_cache_never_for_capturing_thread() {
        fn emit() {
            tracing::error!("test_tracing race probe");
        }
        // Hit the callsite first on an unsubscribed thread before any helper call on this thread.
        std::thread::spawn(emit).join().unwrap();

        let workers = WorkerGroup::spawn(4, emit);
        let mut counts = Vec::with_capacity(50);
        for _ in 0..50 {
            let count = Arc::new(AtomicUsize::new(0));
            with_default(
                LevelCapture { max_level: Level::ERROR, count: Arc::clone(&count) },
                emit,
            );
            counts.push(count.load(Ordering::SeqCst));
        }
        workers.stop_and_join();

        assert_eq!(counts, vec![1; 50]);
    }

    #[test]
    fn concurrent_info_and_debug_subscribers_filter_independently() {
        fn emit_debug() {
            tracing::debug!("test_tracing debug isolation probe");
        }
        let barrier = Arc::new(Barrier::new(2));
        let info_count = Arc::new(AtomicUsize::new(0));
        let debug_count = Arc::new(AtomicUsize::new(0));

        let b1 = Arc::clone(&barrier);
        let c1 = Arc::clone(&info_count);
        let t_info = std::thread::spawn(move || {
            with_default(LevelCapture { max_level: Level::INFO, count: c1 }, || {
                b1.wait();
                for _ in 0..50 {
                    emit_debug();
                }
                b1.wait();
            });
        });

        let b2 = Arc::clone(&barrier);
        let c2 = Arc::clone(&debug_count);
        let t_debug = std::thread::spawn(move || {
            with_default(LevelCapture { max_level: Level::DEBUG, count: c2 }, || {
                b2.wait();
                for _ in 0..50 {
                    emit_debug();
                }
                b2.wait();
            });
        });

        t_info.join().unwrap();
        t_debug.join().unwrap();
        assert_eq!(info_count.load(Ordering::SeqCst), 0);
        assert_eq!(debug_count.load(Ordering::SeqCst), 50);
    }

    #[test]
    fn subsequent_subscribers_still_capture_after_prior_subscriber_drops() {
        fn emit_first() {
            tracing::warn!("test_tracing prior subscriber probe");
        }
        fn emit_second() {
            tracing::warn!("test_tracing post-drop subscriber probe");
        }
        let first = Arc::new(AtomicUsize::new(0));
        with_default(
            LevelCapture { max_level: Level::WARN, count: Arc::clone(&first) },
            emit_first,
        );
        assert_eq!(first.load(Ordering::SeqCst), 1);

        // Prior subscriber has now dropped. Another thread hitting a fresh callsite
        // without a subscriber must still not flip `has_just_one` back to true.
        std::thread::spawn(emit_second).join().unwrap();

        let second = Arc::new(AtomicUsize::new(0));
        with_default(
            LevelCapture { max_level: Level::WARN, count: Arc::clone(&second) },
            emit_second,
        );
        assert_eq!(second.load(Ordering::SeqCst), 1);
    }
}
