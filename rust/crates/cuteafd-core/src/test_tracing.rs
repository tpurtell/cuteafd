//! Race-free scoped `tracing` subscriber helpers for parallel unit tests.
//!
//! In `tracing-core 0.1.36`, `Dispatchers` defaults to `has_just_one = true`
//! whenever at most one live [`tracing::Dispatch`] exists in the process. While
//! `has_just_one` is true, any thread without a thread-local subscriber that
//! first registers a callsite evaluates `Rebuilder::JustOne` against its own
//! `NoSubscriber` and caches `Interest::never()` process-wide, hiding that
//! event from another thread's scoped subscriber. Holding only a local second
//! `Dispatch` per test still resets `has_just_one` to `true` after prior
//! dispatches drop and the next test registers its first dispatch.
//!
//! Retaining two process-lifetime no-op dispatches keeps `LOCKED_DISPATCHERS`
//! at length >= 2 permanently, so `has_just_one` stays `false` and every
//! callsite registration queries all live dispatchers under `tracing-core`'s
//! `RwLock`.

use std::sync::OnceLock;

use tracing::{
    callsite::rebuild_interest_cache,
    dispatcher::{self, DefaultGuard, Dispatch},
    subscriber::NoSubscriber,
    Subscriber,
};

static KEEP_MULTI_DISPATCHER: OnceLock<[Dispatch; 2]> = OnceLock::new();

fn ensure_multi_dispatcher() {
    let mut initialized = false;
    KEEP_MULTI_DISPATCHER.get_or_init(|| {
        initialized = true;
        [
            Dispatch::new(NoSubscriber::default()),
            Dispatch::new(NoSubscriber::default()),
        ]
    });
    if initialized {
        // Let any thread finishing an earlier `Rebuilder::JustOne` callsite
        // registration drain before we rebuild interest under multi-dispatcher
        // locking.
        std::thread::yield_now();
    }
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
    use tracing::{
        level_filters::LevelFilter,
        span::{Attributes, Id, Record},
        Event, Level, Metadata,
    };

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

    #[test]
    fn other_thread_logging_first_does_not_cache_never_for_capturing_thread() {
        fn emit() {
            tracing::error!("test_tracing race probe");
        }
        // Hit the callsite first on an unsubscribed thread before any helper call on this thread.
        std::thread::spawn(emit).join().unwrap();

        let stop = Arc::new(AtomicBool::new(false));
        let workers: Vec<_> = (0..4)
            .map(|_| {
                let stop = Arc::clone(&stop);
                std::thread::spawn(move || {
                    while !stop.load(Ordering::Relaxed) {
                        emit();
                    }
                })
            })
            .collect();

        for _ in 0..50 {
            let count = Arc::new(AtomicUsize::new(0));
            with_default(
                LevelCapture { max_level: Level::ERROR, count: Arc::clone(&count) },
                emit,
            );
            assert_eq!(count.load(Ordering::SeqCst), 1);
        }

        stop.store(true, Ordering::Relaxed);
        for worker in workers {
            worker.join().unwrap();
        }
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
