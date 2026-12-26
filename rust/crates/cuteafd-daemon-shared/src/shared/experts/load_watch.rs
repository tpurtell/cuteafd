//! A worker's load ends when its coordinator has gone, instead of reading on for nobody.
//! The loaders ask between their parts. They are shared with the coordinator's own cards,
//! where no watch is set and the question costs nothing.
use anyhow::Result;
use cuteafd_transport::worker_selection::{check_coordinator, CoordinatorGone};
use std::{cell::RefCell, marker::PhantomData, net::TcpStream, sync::Arc};

thread_local! { static COORDINATOR: RefCell<Option<Arc<TcpStream>>> = const { RefCell::new(None) }; }

/// Lets [`check`] on this thread watch the coordinator's connection until it drops.
#[must_use = "the watch ends when the guard drops"]
pub(crate) struct LoadWatch(PhantomData<*const ()>);

impl LoadWatch {
    pub(crate) fn new(stream: &TcpStream) -> Result<Self> {
        COORDINATOR.set(Some(Arc::new(stream.try_clone()?)));
        Ok(Self(PhantomData))
    }
}

impl Drop for LoadWatch {
    fn drop(&mut self) { COORDINATOR.set(None); }
}

/// Refuse if the watched coordinator has gone.
pub(crate) fn check() -> Result<()> { checker()() }

/// [`check`] for the reader threads of a load that starts on this thread.
pub(crate) fn checker() -> impl Fn() -> Result<()> + Sync {
    let stream = COORDINATOR.with_borrow(Clone::clone);
    move || stream.as_deref().map_or(Ok(()), check_coordinator)
}

/// Why a load failed: if [`check`] ended it, only that, without the part that was being read. Any other
/// error stays, also when the coordinator has gone since.
pub(crate) fn cause(error: anyhow::Error) -> anyhow::Error {
    error.downcast::<CoordinatorGone>().map_or_else(|error| error, Into::into)
}

/// Loopback workers around the shared loader: each accepts, loads and reports as `service::local::run` does.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::experts::load_in_rank_order;
    use anyhow::{ensure, Context};
    use cuteafd_core::{ExpertGeometry, SparkEndpoint, SparkIngress, SparkRings};
    use cuteafd_transport::worker_selection::{receive_worker_selection, start_model_admission,
        InstalledModelAdmission, ModelAdmission, NoRequest, PendingModelAdmission, WorkerIdentity, WorkerSelection};
    use std::{net::{SocketAddr, TcpListener}, sync::mpsc::{channel, Receiver, Sender}, thread::JoinHandle, time::Duration};

    const LAYERS: [usize; 6] = [3, 4, 5, 8, 9, 10];
    const LONG: Duration = Duration::from_secs(60);

    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Event { NoRequest, Requested, Layer(usize), Ready }

    /// What the worker does at each of its steps.
    enum Step { Go, UntilClosed }

    fn selection() -> Result<WorkerSelection> {
        let root = tempfile::tempdir()?;
        std::fs::write(root.path().join("config.json"), b"{}")?;
        std::fs::write(root.path().join("model.safetensors.index.json"), br#"{"weight_map":{}}"#)?;
        let model = ModelAdmission::new(
            vec![SparkEndpoint { ring_depth: None, capacity: 2048, ingress: SparkIngress::Fp8K32, partial_reply_bytes: None }],
            SparkRings { max_frame_bytes: 64 << 20, depth: 8, slot_bytes: 8 << 20, alignment: 4096 },
            cuteafd_loader_plan::plan::spark_executions::admit_family("glm5_flash", &cuteafd_core::EXL3_CAPACITIES, None, 2048, 4)?)?;
        WorkerSelection::new(WorkerIdentity::from_snapshot(root.path(), ExpertGeometry::GLM5_FLASH,
            crate::shared::spark_topology::world(1)?)?, &[])?.with_model(model)
    }

    fn report() -> cuteafd_core::ModelAdmissionResponse {
        cuteafd_core::ModelAdmissionResponse { rank: 0, resident_bytes: 0, slices: vec![],
            runtime: cuteafd_core::SparkRuntimeInventory { detail: Default::default(),
                sample: cuteafd_core::RuntimeSample { device: 0, total_bytes: 120 << 30, free_bytes: 100 << 30,
                    context_bytes: 1 << 30, module_bytes: 0, sms: 48, arch: "sm_121".into(), driver: "test".into() },
                workspace_bytes: 0, pinned_workspace_bytes: 0 },
            mapped_ring_bytes: 0, host_exchange_bytes: 0, row_indices_bytes: 0,
            remote_engram: cuteafd_core::RemoteEngramAdmissionOutcome::NotRequested }
    }

    struct Worker { peer: SocketAddr, events: Receiver<Event>, steps: Sender<Step>, memory: Arc<()>, job: JoinHandle<Result<()>> }

    impl Worker {
        fn start() -> Result<Self> {
            let listener = TcpListener::bind("127.0.0.1:0")?;
            let peer = listener.local_addr()?;
            let (seen, events) = channel();
            let (steps, step) = channel();
            let memory = Arc::new(());
            let owned = memory.clone();
            let job = std::thread::spawn(move || serve(&listener, &seen, &step, owned));
            Ok(Self { peer, events, steps, memory, job })
        }

        fn next(&self) -> Result<Event> { self.events.recv_timeout(LONG).context("the worker is silent") }

        /// The worker ended because the coordinator had gone, said so in one line and holds nothing.
        fn gave_up(self) -> Result<Vec<Event>> {
            let error = self.job.join().unwrap().err().context("the worker loaded on for nobody")?;
            ensure!(error.is::<CoordinatorGone>() && format!("{error:#}").starts_with("coordinator disconnected before Ready")
                && error.chain().count() == 1, "{error:#}");
            ensure!(Arc::strong_count(&self.memory) == 1, "layers are still loaded");
            Ok(self.events.iter().collect())
        }
    }

    fn serve(listener: &TcpListener, seen: &Sender<Event>, steps: &Receiver<Step>, memory: Arc<()>) -> Result<()> {
        let (mut stream, selection) = loop {
            let (stream, _) = listener.accept()?;
            match receive_worker_selection(&stream, 0, LONG) {
                Ok(selection) => break (stream, selection),
                Err(error) if error.is::<NoRequest>() => seen.send(Event::NoRequest)?,
                Err(error) => return Err(error),
            }
        };
        let watch = LoadWatch::new(&stream)?;
        let step = || -> Result<()> {
            match steps.recv_timeout(LONG)? {
                Step::Go => {}
                Step::UntilClosed => ensure!(stream.peek(&mut [0]).map_or(true, |bytes| bytes == 0), "the coordinator spoke"),
            }
            Ok(())
        };
        seen.send(Event::Requested)?;
        step()?;
        let layers = load_in_rank_order(&LAYERS, 0, |_, layer| {
            let owned = memory.clone();
            seen.send(Event::Layer(layer))?;
            step()?;
            Ok(owned)
        })?;
        drop(memory);
        InstalledModelAdmission::new(0, selection, Some(report()))?.acknowledge(&mut stream)?;
        drop(watch);
        seen.send(Event::Ready)?;
        drop(layers);
        Ok(())
    }

    fn coordinator(peer: SocketAddr) -> Result<PendingModelAdmission> { start_model_admission(&[peer], &selection()?, LONG) }

    fn order() -> Vec<Event> {
        cuteafd_loader_placement::push_load::rank_load_order(LAYERS.len(), 0).into_iter().map(|at| Event::Layer(LAYERS[at])).collect()
    }

    #[test]
    fn a_silent_coordinator_is_waited_for() -> Result<()> {
        let worker = Worker::start()?;
        let pending = coordinator(worker.peer)?;
        let ready = std::thread::spawn(move || pending.wait());
        let mut events = vec![worker.next()?];
        for _ in 0..=LAYERS.len() {
            std::thread::sleep(Duration::from_millis(20));
            worker.steps.send(Step::Go)?;
            events.push(worker.next()?);
        }
        assert_eq!(events, [vec![Event::Requested], order(), vec![Event::Ready]].concat());
        assert_eq!(ready.join().unwrap()?, [report()]);
        worker.job.join().unwrap()
    }

    #[test]
    fn a_connection_without_a_request_is_no_start() -> Result<()> {
        let worker = Worker::start()?;
        drop(TcpStream::connect(worker.peer)?);
        assert_eq!(worker.next()?, Event::NoRequest);
        let pending = coordinator(worker.peer)?;
        assert_eq!(worker.next()?, Event::Requested);
        drop(pending);
        worker.steps.send(Step::UntilClosed)?;
        // Closed after the request: not one layer is loaded.
        assert_eq!(worker.gave_up()?, []);
        Ok(())
    }

    /// The coordinator goes away while layer number `at` loads.
    fn gone_at(at: usize, leave: impl FnOnce(SocketAddr) -> Result<Box<dyn FnOnce() -> Result<()>>>) -> Result<()> {
        let worker = Worker::start()?;
        let leave = leave(worker.peer)?;
        assert_eq!(worker.next()?, Event::Requested);
        for expected in &order()[..=at] {
            worker.steps.send(Step::Go)?;
            assert_eq!(worker.next()?, *expected);
        }
        leave()?;
        worker.steps.send(Step::UntilClosed)?;
        assert_eq!(worker.gave_up()?, [], "the worker went on after layer {at}");
        Ok(())
    }

    #[test]
    fn a_closed_connection_ends_the_load_at_the_next_layer_and_before_ready() -> Result<()> {
        for at in [0, 2, LAYERS.len() - 1] {
            gone_at(at, |peer| {
                let pending = coordinator(peer)?;
                Ok(Box::new(move || { drop(pending); Ok(()) }))
            })?;
        }
        Ok(())
    }

    #[test]
    fn a_load_that_failed_by_itself_keeps_its_reason() -> Result<()> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        drop(TcpStream::connect(listener.local_addr()?)?);
        let (worker, _) = listener.accept()?;
        ensure!(worker.peek(&mut [0])? == 0);
        let _watch = LoadWatch::new(&worker)?;
        let gone = check().unwrap_err().context("layer 4").context("reading shards");
        assert_eq!(format!("{:#}", cause(gone)), "coordinator disconnected before Ready (connection closed)");
        // A shard's read can fail in the way a closed connection does.
        for kind in [std::io::ErrorKind::ConnectionReset, std::io::ErrorKind::BrokenPipe] {
            let own = anyhow::Error::new(std::io::Error::new(kind, "the mount went away")).context("reading shard 4");
            assert_eq!(format!("{:#}", cause(own)), "reading shard 4: the mount went away");
        }
        Ok(())
    }

    const CHILD: &str = "CUTEAFD_TEST_LOAD_WATCH_PEER";

    #[test]
    fn a_killed_coordinator_ends_the_load() -> Result<()> {
        if let Ok(peer) = std::env::var(CHILD) {
            let _pending = coordinator(peer.parse()?)?;
            std::thread::sleep(LONG);
            anyhow::bail!("not killed");
        }
        gone_at(2, |peer| {
            let mut child = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "shared::experts::load_watch::tests::a_killed_coordinator_ends_the_load"])
                .env(CHILD, peer.to_string()).stdout(std::process::Stdio::null()).spawn()?;
            Ok(Box::new(move || { child.kill()?; child.wait()?; Ok(()) }))
        })
    }
}
