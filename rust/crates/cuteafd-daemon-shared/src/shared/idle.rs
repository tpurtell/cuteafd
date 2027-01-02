//! The waiting place of a scheduler that serves no request: for the shared scheduler and for V4.1's own loop.
use crate::shared::{experts::cache::{Boundary, Next}, gpu_turn::{MediaStalled, SchedulerMedia}};
use anyhow::Result;
use std::{sync::atomic::{AtomicBool, Ordering}, time::Duration};
use tokio::{runtime::Runtime, sync::{mpsc::Receiver, Notify}};

/// What ended the wait of a scheduler that serves no request.
#[derive(Debug, PartialEq)]
pub enum IdleEvent<T> {
    /// `None` once every sender is gone.
    Job(Option<T>),
    Stopped,
    Elastic,
    Experts,
}

/// What a scheduler that serves no request waits for besides the next one. An arm that is absent never ends the wait.
#[derive(Default)]
pub struct IdleArms<'w> {
    /// The elastic KV pool's ring, and how often it wants to be polled without one.
    pub elastic: Option<(&'w Notify, Duration)>,
    /// A sidecar's stop signal.
    pub stop: Option<(&'w AtomicBool, &'w Notify)>,
    /// The online expert map.
    pub experts: Next,
}

impl IdleArms<'_> {
    fn only_a_request(&self) -> bool { self.elastic.is_none() && self.stop.is_none() && self.experts.is_empty() }

    /// Runs both halves of the idle boundary with `at`, and takes over when to come back. Before each half: a request that is here
    /// already goes first, and a server that ends moves nothing more, as an error there would make a failure of it.
    pub fn at_expert_boundaries<T>(&mut self, receive: &Receiver<T>, mut at: impl FnMut(Boundary) -> Result<Next>) -> Result<()> {
        self.experts = Next::default();
        for half in [Boundary::Idle, Boundary::Order] {
            let ends = receive.is_closed() || self.stop.is_some_and(|(flag, _)| flag.load(Ordering::Acquire));
            if ends || !receive.is_empty() { break; }
            // What the later half says holds for landings and orders together, and replaces what the earlier one said.
            self.experts = at(half)?;
        }
        Ok(())
    }

    /// Sleeps until something ends the wait. A paired GPU turn is free meanwhile.
    pub fn receive<T>(&self, turn: &SchedulerMedia<'_>, runtime: &Runtime, receive: &mut Receiver<T>) -> Result<IdleEvent<T>, MediaStalled> {
        match self.only_a_request() {
            true => turn.receive(runtime, receive).map(IdleEvent::Job),
            false => turn.receive_select(runtime, self.wait(receive)),
        }
    }

    /// A request goes before everything that rings at the same time; only a stop that was signalled before the wait goes before
    /// it. A ring that loses is kept for the next wait.
    pub(crate) async fn wait<T>(&self, receive: &mut Receiver<T>) -> IdleEvent<T> {
        async fn after(time: Option<Duration>) {
            match time {
                Some(time) => tokio::time::sleep(time).await,
                None => std::future::pending().await,
            }
        }
        let never = Notify::new();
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
            if flag.load(Ordering::Acquire) { return IdleEvent::Stopped; }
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

#[cfg(test)]
pub(crate) struct TestStopWaitHooks {
    pub(crate) on_enabled: Option<Box<dyn FnOnce()>>,
    pub(crate) on_pending: Option<Box<dyn FnOnce()>>,
}

#[cfg(test)]
std::thread_local! {
    pub(crate) static TEST_STOP_WAIT_HOOKS: std::cell::RefCell<Option<TestStopWaitHooks>> = const { std::cell::RefCell::new(None) };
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use tokio::sync::mpsc;

    /// Which arm ends an idle wait when several could, and that a ring that loses is kept.
    #[test]
    fn an_idle_wait_ends_with_the_request_first_and_only_by_arms_it_has() -> Result<()> {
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
}
