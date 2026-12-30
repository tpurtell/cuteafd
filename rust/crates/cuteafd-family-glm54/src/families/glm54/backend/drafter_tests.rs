//! What happens to the drafter on GPU 1 when a request ends early, a step breaks off or a draft fails, on the real backend
//! and the CPU fixture. The fixture queues every signal and wait between the GPUs and only runs them when a stream is drained.
use super::*;
use crate::{families::glm54::{draft::Drafter, fixture_tests::{with_programs, Deployment, DRAFT}, media_tests::images},
    shared::{api, draft::glm_drafter::GlmDrafter, peer_split::DIRECT, vision::glm54::Glm54Images}};
use crate::shared::qwen::scheduler::Backend as _;
use cuteafd_ffi::native_library_lifetime_fixture::{Fixture, PeerOperation};
use cuteafd_loader_plan::plan::MediaMode;
use std::{os::unix::process::ExitStatusExt, panic::{catch_unwind, AssertUnwindSafe}};

/// The buffers of a drafter are gigabytes, so only one test at a time has one.
static MEMORY: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct Bench<'f, 'a> {
    fixture: &'f Fixture,
    library: &'a NativeLibrary,
    backend: Backend<'a, Glm54Images>,
    selector: TokenSelector<'a>,
    pool: RefPagePool,
    /// Of the only request at a time.
    pages: Vec<u32>,
}

fn bench(gpus: usize, run: impl FnOnce(Bench<'_, '_>) -> Result<()>) -> Result<()> {
    bench_with_graphs(gpus, false, run)
}

fn bench_with_graphs(gpus: usize, graphs: bool, run: impl FnOnce(Bench<'_, '_>) -> Result<()>) -> Result<()> {
    let _one = MEMORY.lock().unwrap_or_else(|error| error.into_inner());
    let options = ["--draft-sequences", "2", "--decode-graphs", if graphs { "true" } else { "false" }];
    let deployment = Deployment::with(gpus, MediaMode::Off, |_| false, &[&DRAFT[..], &options].concat())?;
    let (args, planned) = (&deployment.args, &deployment.planned);
    // The fixture has no kernel for taps, so the drafter gets the states without their contents.
    with_programs(&deployment, true, &[], |fixture, library, programs, engine, mut host| {
        fixture.accept_fp8_linear(library)?;
        let admitted = &planned.inputs.draft.as_ref().context("no drafter in the plan")?.drafter;
        let drafter = Drafter::start(library, programs, admitted, &engine, &host, args.decode_graphs, |load| load())?;
        host.drafter = Some(drafter);
        let sizes = planned.sizes()?;
        let window = engine.window_pool(sizes.slots)?;
        let mut pool = RefPagePool::new(engine.layout.history_pages * gpus, PAGE_ROWS);
        let pages = pool.alloc(4).context("no pages")?;
        let selector = TokenSelector::new(library, args.token_io.token_select, engine.cfg.vocab_size, sizes.decode_rows)?;
        let memory = Memory { plan: planned.admitted.solved.clone(), devices: args.devices() };
        let mut backend = Backend::new(engine, host, window, images(), sizes, memory, args.prefill_packing);
        if graphs {
            fixture.configure_capture_nodes(library, 3)?;
            backend.record_graphs(&planned.inputs.graph_reserve, None)?;
        }
        ensure!(backend.host.borrow().drafter.as_ref().is_some_and(|drafter| drafter.common.is_remote()) == (gpus == 2));
        run(Bench { fixture, library, backend, selector, pool, pages })
    })
}

impl Bench<'_, '_> {
    fn place(&self) -> Placement { self.backend.placement(self.pages.clone(), 0) }

    /// Prefills `rows` rows and gives the drafter their states.
    fn prefill(&self, placement: &mut Placement, draft: &mut DraftState, rows: usize) -> Result<()> {
        let (start, tokens) = (placement.len, vec![9; rows]);
        self.backend.prefill_device(placement, &tokens, 1, &self.pool)?;
        self.backend.prefill_draft(placement, start, &tokens, Some(9), draft)
    }

    fn draft(&mut self, placement: &Placement, draft: &mut DraftState) -> Result<Vec<Vec<u32>>> {
        self.backend.draft(&mut [DraftSeq { placement, seq: draft, depth: 3 }], &mut DraftTiming::default(), &mut self.selector)
    }

    /// Drafts, checks the drafts and keeps two of the rows.
    fn round(&mut self, placement: &mut Placement, draft: &mut DraftState) -> Result<()> {
        let drafted = self.draft(placement, draft)?;
        let rows = [vec![9], drafted[0].clone()].concat();
        self.backend.verify_device(&mut [(&mut *placement, &rows)], true, &self.pool)?;
        let start = placement.len;
        self.backend.accept(&mut [Verified { placement, seq: draft, start, history: (), rows: &rows, first_row: 0, kept: Some((2, 7)),
            finished: false, neural: true }], true)
    }

    /// GPU 0's stream, and the drafter's on GPU 1.
    fn streams(&self) -> Result<[*mut std::ffi::c_void; 2]> {
        let host = self.backend.host.borrow();
        let drafter = &host.drafter.as_ref().context("no drafter")?.common;
        Ok([self.backend.engine.lead().stream.raw, drafter.stream().context("no stream of its own")?])
    }

    /// Why the drafter can't be used any more.
    fn drafter_state(&self) -> String {
        self.backend.host.borrow().drafter.as_ref().unwrap().common.require_live().map_or_else(|error| format!("{error:#}"), |()| "live".into())
    }

    fn launches(&self) -> Result<usize> { Ok(self.fixture.program_launches(self.library)?.len()) }
}

/// Three slots require two chunks. Neither the second chunk nor a draft-free
/// step ages the target. The single-sequence tail can replay on another slot.
#[test]
fn one_draft_cycle_per_nonempty_round_on_the_home_gpu() -> Result<()> {
    use crate::shared::decode_graph::{device::snapshots, sections::testing::GRAPHS, testing::prewarm_off_on_this_thread};
    let _one = GRAPHS.lock().unwrap_or_else(|error| error.into_inner());
    let _lazy = prewarm_off_on_this_thread();
    for gpus in [1, 2] {
        bench_with_graphs(gpus, true, |mut bench| {
            let cycles = || snapshots().into_iter().map(|gpu| gpu.epochs.cycles).collect::<Vec<_>>();
            let mut expected = vec![[0, 0]; gpus];
            let mut slots = Vec::new();
            for slot in 0..3 {
                let pages = bench.pool.alloc(4).context("no draft pages")?;
                let mut placement = bench.backend.placement(pages, slot);
                let mut draft = DraftState::default();
                bench.prefill(&mut placement, &mut draft, 40)?;
                slots.push((placement, draft));
            }
            bench.fixture.trace_program_launches(bench.library)?;
            {
                let (backend, selector) = (&bench.backend, &mut bench.selector);
                let mut submit = |depth| {
                    let mut seqs = slots.iter_mut().map(|(placement, seq)| DraftSeq { placement, seq, depth }).collect::<Vec<_>>();
                    backend.draft(&mut seqs, &mut DraftTiming::default(), selector)
                };
                submit(0)?;
                backend.eagerly(|| submit(3))?;
                ensure!(bench.fixture.graph_launches(bench.library)?.is_empty());
                ensure!(cycles() == expected);
                for _ in 0..2 {
                    submit(3)?;
                    expected[gpus - 1][1] += 1;
                    ensure!(cycles() == expected);
                }
            }
            let launches = bench.fixture.graph_launches(bench.library)?;
            ensure!(launches.len() == 4 && launches[0] != launches[1] && launches[..2] == launches[2..],
                "expected the same two draft graphs for both rounds, got {launches:?}");
            let (placement, draft) = &mut slots[0];
            bench.round(placement, draft)?;
            ensure!(bench.fixture.graph_launches(bench.library)?.get(4) == Some(&launches[1]),
                "slot 0 should replay the single-sequence graph captured for slot 2");
            expected[gpus - 1][1] += 1;
            for epoch in &mut expected { epoch[0] += 1; }
            ensure!(cycles() == expected);
            let ran = bench.backend.host.borrow().drafter.as_ref().unwrap().graphs.as_ref().context("no draft bank")?.bank.ran.get();
            ensure!(ran == [3, 2, 0], "draft replay, capture, eager: {ran:?}");
            {
                let drafter = bench.backend.drafter()?;
                let cfg = &drafter.common.cfg;
                let rows = drafter.common.gqa_graph_outputs(1)?;
                let home = drafter.common.context_readers()?[0].device;
                ensure!(rows.iter().all(|(_, view)| view.device_id == home));
                ensure!(rows.map(|(_, view)| view.bytes) == [
                    cfg.block * cfg.hidden * 2, cfg.block * cfg.vocab * 4,
                    cfg.drafts() * 64, cfg.drafts() * 64, cfg.drafts() * 16, cfg.drafts() * 4,
                ]);
                ensure!(drafter.common.gqa_graph_outputs(0).is_err());
                ensure!(drafter.common.gqa_graph_outputs(3).is_err());
            }
            bench.backend.terminate();
            ensure!(bench.backend.host.borrow().drafter.as_ref().unwrap().graphs.is_none());
            Ok(())
        })?;
    }
    Ok(())
}

/// A request ends while the drafter still reads its states, and the next one gets its slot. Nobody waits for the drafter in
/// between: GPU 0 doesn't overwrite the states on GPU 1 before the drafter has said that it is done with them, whoever they
/// belong to. All waits come to an end, also if GPU 0 is ahead.
#[test]
fn the_next_request_in_a_slot_waits_for_the_drafter() -> Result<()> {
    bench(2, |mut bench| {
        let streams = bench.streams()?;
        bench.fixture.peer_runs_ahead(bench.library, streams[0])?;
        let (first, synced) = (bench.fixture.peer_operations(bench.library)?.len(), bench.fixture.peer_syncs(bench.library)?.len());
        for rows in [40, 70, 5] {
            let (mut placement, mut draft) = (bench.place(), DraftState::default());
            bench.prefill(&mut placement, &mut draft, rows)?;
            bench.backend.cancel(&placement)?;
        }
        ensure!(!bench.fixture.peer_syncs(bench.library)?[synced..].contains(&(streams[1] as usize)), "the host waited for the drafter");
        let (mut placement, mut draft) = (bench.place(), DraftState::default());
        bench.prefill(&mut placement, &mut draft, 60)?;
        for _ in 0..3 { bench.round(&mut placement, &mut draft)?; }

        let (_, taps) = taps(&bench)?;
        let operations = &bench.fixture.peer_operations(bench.library)?[first..];
        // An update is a run of writes, one for each row.
        let writes = |op: &PeerOperation| op.stream == streams[0] as usize && taps.contains(&op.dst) && op.bytes > 0;
        let updates = (0..operations.len()).filter(|&at| writes(&operations[at]) && (at == 0 || !writes(&operations[at - 1]))).collect::<Vec<_>>();
        ensure!(updates.len() == 7, "{} of 7 updates", updates.len());
        for pair in updates.windows(2) {
            let between = &operations[pair[0]..pair[1]];
            let last = between.iter().rposition(|op| op.stream == streams[0] as usize).context("nothing on GPU 0")?;
            let answered = between[..last].iter().any(|op| op.stream == streams[1] as usize && op.bytes == 0 && op.flag == between[last].flag);
            ensure!(between[last].bytes == 0 && answered, "the states are overwritten while the drafter may read them");
        }
        bench.backend.engine.drain()?;
        bench.backend.require_live()
    })
}

/// Where the states lie on both GPUs.
fn taps(bench: &Bench<'_, '_>) -> Result<(Range<usize>, Range<usize>)> {
    let range = |buffer: cuteafd_ffi::CuteafdDeviceBuffer| buffer.ptr as usize..buffer.ptr as usize + buffer.bytes;
    let host = bench.backend.host.borrow();
    let GlmDrafter::Remote(remote) = &host.drafter.as_ref().context("no drafter")?.common else { anyhow::bail!("a drafter on GPU 0") };
    let sent = remote.bridge_buffers().into_iter().find(|(name, _)| *name == "taps").context("no taps")?.1;
    Ok((range(sent), range(remote.draft.taps.buffer)))
}

/// A draft fails between its waits. Nothing more is queued then, not for the same slot either, and the end is an orderly one.
#[test]
fn nothing_runs_after_a_failed_draft() -> Result<()> {
    bench(2, |mut bench| {
        bench.fixture.record_program_launches(bench.library)?;
        let (mut placement, mut draft) = (bench.place(), DraftState::default());
        bench.prefill(&mut placement, &mut draft, 40)?;
        // No embedding has a row for it.
        draft.anchor = Some(u32::MAX);
        bench.draft(&placement, &mut draft).err().context("a draft of a token that does not exist")?;
        ensure!(bench.backend.failed.get() && bench.drafter_state().contains("Drained"), "{}", bench.drafter_state());
        bench.backend.cancel(&placement)?;
        let (mut placement, mut draft) = (bench.place(), DraftState::default());
        let launches = bench.launches()?;
        let error = format!("{:#}", bench.prefill(&mut placement, &mut draft, 40).err().context("a step after the failed draft")?);
        ensure!(error.contains("has stopped after an error"), "{error}");
        ensure!(bench.launches()? == launches, "the refused step launched something");
        ensure!(bench.backend.require_live().is_err());
        bench.backend.terminate();
        ensure!(bench.drafter_state().contains("Drained"), "{}", bench.drafter_state());
        Ok(())
    })
}

/// As with GLM-5.3, one request without its states costs the server nothing if no other GPU waits for them.
#[test]
fn one_gpu_goes_on_after_a_failed_update() -> Result<()> {
    bench(1, |bench| {
        ensure!(bench.backend.drafter()?.common.gqa_graph_outputs(1).is_err());
        bench.backend.configure_draft_scores(false, true);
        let fail = || -> Result<()> {
            let _scores = bench.backend.trace_draft_scores()?;
            assert_eq!(bench.backend.drafter()?.common.selector_readback(), (true, true));
            anyhow::bail!("early exit")
        };
        assert_eq!(fail().unwrap_err().to_string(), "early exit");
        assert_eq!(bench.backend.drafter()?.common.selector_readback(), (false, true));
        let lost = Placement { slot: 99, len: 5, ..Default::default() };
        bench.backend.prefill_draft(&lost, 0, &[9; 5], Some(9), &mut DraftState::default()).err().context("the drafter has no slot 99")?;
        bench.backend.require_live()
    })
}

/// A step that panics has stopped both GPUs and the drafter before anyone else gets to see that.
#[test]
fn a_panic_in_a_step_stops_the_drafter_at_once() -> Result<()> {
    bench(2, |mut bench| {
        let (mut placement, mut draft) = (bench.place(), DraftState::default());
        bench.prefill(&mut placement, &mut draft, 40)?;
        let backend = &bench.backend;
        let step = || backend.guarded(|_| -> Result<()> {
            // GPU 0 waits for what GPU 1 will never send.
            backend.engine.exchange.as_ref().unwrap().halves.wait(0, DIRECT)?;
            panic!("a step panicked")
        });
        ensure!(catch_unwind(AssertUnwindSafe(step)).is_err() && backend.failed.get(), "nothing has stopped yet");
        ensure!(bench.drafter_state().contains("Drained"), "{}", bench.drafter_state());
        let error = format!("{:#}", bench.prefill(&mut placement, &mut draft, 5).err().context("a step after the end")?);
        ensure!(error.contains("has stopped after an error"), "{error}");
        Ok(())
    })
}

const CASE: &str = "CUTEAFD_TEST_GLM54_LOST_SIGNAL";

/// A signal between the GPUs gets lost, so a wait never ends by itself. The server says why it stopped and lives on. If the
/// end leaves out the drafter, as it once did, the whole process dies: `forgotten` keeps that visible.
#[test]
fn a_lost_signal_does_not_kill_the_server() -> Result<()> {
    if let Ok(case) = std::env::var(CASE) { return lose_signal(&case); }
    let _one = MEMORY.lock().unwrap_or_else(|error| error.into_inner());
    // `None`: the process gets killed.
    for (case, reason) in [("target", Some("timed out")), ("drafter", Some("a step broke off")), ("target forgotten", None)] {
        let test = "families::glm54::backend::drafter_tests::a_lost_signal_does_not_kill_the_server";
        // A killed process would leave gigabytes behind.
        let output = std::process::Command::new("sh").args(["-c", "ulimit -c 0; exec \"$0\" --exact \"$1\" --nocapture"])
            .arg(std::env::current_exe()?).arg(test).env(CASE, case).output()?;
        let said = String::from_utf8_lossy(&output.stdout).lines().filter(|line| line.contains("still here")).collect::<String>();
        let what = format!("{case}: {}: {said}: {}", output.status, String::from_utf8_lossy(&output.stderr));
        match reason {
            Some(reason) => ensure!(output.status.success() && said.contains(reason), "{what}"),
            None => ensure!(output.status.signal() == Some(6) && said.is_empty(), "{what}"),
        }
    }
    Ok(())
}

/// The server's part of the test above, in a process of its own.
fn lose_signal(case: &str) -> Result<()> {
    let stopped = api::run_scheduler(|| bench(2, |mut bench| {
        let (mut placement, mut draft) = (bench.place(), DraftState::default());
        bench.prefill(&mut placement, &mut draft, 40)?;
        if case == "drafter" {
            // Its stream hangs, and the next update has GPU 0 wait for its answer.
            bench.fixture.peer_stream_fault(bench.library, bench.streams()?[1])?;
            bench.prefill(&mut placement, &mut draft, 5)?;
            return bench.backend.guarded(|_| anyhow::bail!("a step broke off"));
        }
        // The drafter's answer is still to come when a wait of the target runs into its time limit.
        bench.fixture.peer_wait_timeouts(bench.library)?;
        bench.backend.engine.exchange.as_ref().unwrap().halves.wait(0, DIRECT)?;
        bench.backend.engine.drain()?;
        let failed = bench.backend.require_live();
        if case == "target forgotten" {
            bench.backend.failed.set(true);
            let host = bench.backend.host.borrow();
            let routes = &host.pair().context("no experts")?.routes;
            crate::shared::decode_graph::fatal_drain(bench.backend.engine.stop(&[routes], || Ok(())), "without the drafter");
        }
        failed
    }));
    ensure!(stopped.is_err());
    println!("still here: {}", cuteafd_transport::health::failure_reason().context("no reason")?);
    Ok(())
}
