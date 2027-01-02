use super::*;
use crate::shared::experts::cache::{tests::build_dual_card_live_driver_harness_from, RouteDeltaBatch};
use cuteafd_loader_placement::placement::saved_use::StartOrder;
use cuteafd_transport::ExpertProtocolV2RouteEntry;
use std::{io::{BufRead, Write}, os::unix::process::ExitStatusExt, path::Path, process::{Command, ExitStatus}};

const LONG: Duration = Duration::from_secs(60);

fn open(dir: &Path) -> SavedUse { SavedUse::for_test(dir, "org/model", &[4, 7], 3) }

/// Both layers of the package have slots on the card; layer 7 has all of its experts there.
fn slots() -> BTreeMap<usize, (usize, bool)> { BTreeMap::from([(4, (0, false)), (7, (8, true))]) }

/// As the link counts a decode wave of one row, in the first layer.
fn wave(observer: &WaveRouteObserver, experts: &[u32], on_sparks: u32) {
    let routes: Vec<_> = experts.iter().map(|&expert_id| ExpertProtocolV2RouteEntry { row_index: 0, expert_id, gate_weight: 1.0 }).collect();
    let timed = observer.record_masked_wave(observer.layer_ids()[0], routes.len(), &routes, &[on_sparks]);
    assert_eq!(timed.is_some(), observer.is_timed());
}

fn counting() -> Arc<WaveRouteObserver> { Arc::new(WaveRouteObserver::new(vec![4], 3).unwrap()) }

/// The waves of the first layer in the file, and how many of them each expert appeared in.
fn saved_waves(saved: &SavedUse, layer: usize) -> Option<(f64, Vec<f64>)> {
    saved.layer(layer).map(|(seen, uses)| (seen.round(), uses.iter().map(|uses| uses.round()).collect()))
}

#[test]
fn a_server_with_a_fixed_map_counts_for_the_next_start() {
    let dir = tempfile::tempdir().unwrap();
    let saved = || Arc::new(open(dir.path()));
    let fixed = FixedMapUse::start(Some(&saved()), &slots(), 3).unwrap();
    let observer = fixed.observer();
    assert_eq!(observer.layer_ids(), [4], "a layer without split waves");
    assert!(!observer.is_timed() && observer.for_phase(true).is_none(), "a fixed map needs no times and learns from decode");
    // Expert 2 is on the card all the time, and twice in one wave counts once.
    for other in [0, 0, 1, 1, 2] { wave(&observer, &[2, other], if other == 2 { 0 } else { 0b10 }); }
    assert!(!saved().path().exists(), "written before its time");
    drop(fixed);
    let close = |seen: f64, uses: [f64; 3]| {
        let saved = open(dir.path());
        let (have, counted) = saved.layer(4).unwrap();
        assert!((have - seen).abs() < 0.02 && counted.iter().zip(uses).all(|(a, b)| (a - b).abs() < 0.02), "{have} {counted:?}");
        assert!(saved.layer(7).is_none());
    };
    close(5.0, [2.0, 2.0, 5.0]);
    assert_eq!(StartOrder::from_saved_for_test(open(dir.path())).fill().unwrap()[&4], [2, 0, 1]);

    // The next one adds to it, whether it runs with a fixed map or swaps.
    let fixed = FixedMapUse::start(Some(&saved()), &slots(), 3).unwrap();
    wave(&fixed.observer(), &[1, 2], 0b01);
    drop(fixed);
    close(6.0, [2.0, 3.0, 6.0]);
    let swapping = counting();
    let writer = UseWriter::start(&saved(), swapping.clone()).unwrap();
    let mut drained = RouteDeltaBatch::default();
    for _ in 0..4 {
        wave(&swapping, &[1], 1);
        swapping.drain_deltas(&mut drained);
        assert_eq!(drained.layers, [(4, 1, vec![(1, 1)])]);
    }
    drop(writer);
    close(10.0, [2.0, 7.0, 6.0]);

    // One that decodes nothing leaves the file as it is.
    let found = saved();
    std::fs::remove_file(found.path()).unwrap();
    drop(FixedMapUse::start(Some(&found), &slots(), 3).unwrap());
    assert!(!found.path().exists());

    // Without a place to save, or with every expert on the card, there is nothing to run.
    assert!(FixedMapUse::start(None, &slots(), 3).is_none());
    assert!(FixedMapUse::start(Some(&found), &BTreeMap::from([(7, (0, true))]), 3).is_none());
}

/// While the server runs its use is saved again and again, by another thread, and only if there is news.
#[test]
fn use_is_saved_while_the_server_runs() {
    let dir = tempfile::tempdir().unwrap();
    let (written, writes) = mpsc::channel();
    let observer = counting();
    let writer = UseWriter::start_with(&open(dir.path()), observer.clone(), Duration::from_millis(1), move |saved| {
        saved.write()?;
        written.send((std::thread::current().id(), saved.layer(4).unwrap().0.round())).unwrap();
        Ok(())
    }).unwrap();
    for waves in [3.0, 4.0] {
        for _ in 0..if waves == 3.0 { 3 } else { 1 } { wave(&observer, &[0, 2], 0b01); }
        loop {
            let (thread, sum) = writes.recv_timeout(LONG).expect("not saved");
            assert_ne!(thread, std::thread::current().id());
            assert!(sum <= waves, "counted twice");
            if sum == waves { break; }
        }
        assert_eq!(open(dir.path()).layer(4).unwrap().0.round(), waves);
        // Dozens of looks later nothing was written, as nothing came.
        assert!(writes.recv_timeout(Duration::from_millis(50)).is_err(), "written without news");
    }
    drop(writer);
    assert!(writes.try_recv().is_err(), "written without news at the end");
}

/// Without a file no time is told, so that nobody waits for a save of nothing. With one a save without news is as good as any.
#[test]
fn the_time_of_a_save_needs_a_file() {
    let dir = tempfile::tempdir().unwrap();
    // Asks for a save and has it done.
    let save = |waves: u32| {
        let observer = counting();
        let writer = UseWriter::start_with(&open(dir.path()), observer.clone(), LONG, SavedUse::write).unwrap();
        let (now, before) = (writer.save_now(), writer.save_now().saved_at_ms());
        for _ in 0..waves { wave(&observer, &[0], 1); }
        assert!(now.ask());
        drop(writer);
        (before, now.saved_at_ms())
    };
    assert_eq!(save(0), (None, None));
    assert!(!open(dir.path()).path().exists());
    let (before, written) = save(3);
    assert!(before.is_none() && written.is_some() && open(dir.path()).path().exists());
    let (found, quiet) = save(0);
    assert_eq!(found, Some(open(dir.path()).saved_at() * 1000), "of the server before");
    assert!(quiet >= written && open(dir.path()).layer(4).unwrap().0.round() == 3.0);

    // A file can state any time.
    let path = open(dir.path()).path().to_owned();
    let mut file: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    file["saved_at"] = u64::MAX.into();
    std::fs::write(&path, file.to_string()).unwrap();
    assert_eq!(save(0).0, Some(u64::MAX));
}

/// However slow the disk is, the link counts on, and the end waits but not for ever.
#[test]
fn a_stuck_disk_holds_neither_the_link_nor_the_end() {
    let dir = tempfile::tempdir().unwrap();
    let (entered, has_entered) = mpsc::channel();
    let (release, released) = mpsc::channel::<()>();
    let observer = counting();
    let writer = UseWriter::start_with(&open(dir.path()), observer.clone(), Duration::from_millis(1), move |saved| {
        entered.send(saved.layer(4).unwrap().0.round()).unwrap();
        released.recv_timeout(LONG).expect("never released");
        Ok(())
    }).unwrap();
    wave(&observer, &[0], 1);
    assert_eq!(has_entered.recv_timeout(LONG).unwrap(), 1.0);
    for _ in 0..1000 { wave(&observer, &[0], 1); }
    assert!(has_entered.try_recv().is_err(), "a second write beside the first");
    let ending = std::time::Instant::now();
    writer.finish_within(Duration::from_millis(50));
    assert!((Duration::from_millis(50)..LONG / 2).contains(&ending.elapsed()));
    // Freed, it writes what was counted meanwhile, and then it is over.
    for _ in 0..2 { release.send(()).unwrap(); }
    drop(writer);
    assert_eq!(has_entered.try_iter().last(), Some(1001.0));
}

#[test]
fn a_failed_write_is_tried_again_with_the_whole_sum() {
    let dir = tempfile::tempdir().unwrap();
    let (tried, tries) = mpsc::channel();
    let observer = counting();
    let mut first = true;
    let writer = UseWriter::start_with(&open(dir.path()), observer.clone(), LONG, move |saved| {
        tried.send(()).unwrap();
        anyhow::ensure!(!std::mem::take(&mut first), "disk full");
        saved.write()
    }).unwrap();
    for _ in 0..10 { wave(&observer, &[0], 1); }
    writer.wake.send(false).unwrap();
    tries.recv_timeout(LONG).unwrap();
    // Nothing new since, and still it has to be written.
    drop(writer);
    assert_eq!(saved_waves(&open(dir.path()), 4), Some((10.0, vec![10.0, 0.0, 0.0])));
}

/// The worker counts while the copy is made, so a copy can have experts of a wave without the wave.
#[test]
fn experts_copied_before_their_wave_are_saved_with_it() {
    let sum = |copies: Vec<Counts>| {
        let dir = tempfile::tempdir().unwrap();
        spawn(open(dir.path()), copies.into_iter().map(|copy| (1, copy)), Arc::default(), SavedUse::write).unwrap().recv_timeout(LONG).unwrap();
        saved_waves(&open(dir.path()), 4).unwrap()
    };
    // No wave of layer 4 is complete in the first copy, while layer 7 has news.
    let early = vec![(4, 0, vec![1, 0, 0]), (7, 2, vec![2, 0, 0])];
    assert_eq!(sum(vec![early, vec![(4, 1, vec![1, 1, 0]), (7, 2, vec![2, 0, 0])]]), (1.0, vec![1.0, 1.0, 0.0]));
    // Five are complete and a sixth has begun: expert 0, in every wave, is one ahead.
    assert_eq!(sum(vec![vec![(4, 5, vec![6, 5, 2])], vec![(4, 6, vec![6, 6, 3])]]), (6.0, vec![6.0, 6.0, 3.0]));
}

const CHILD: &str = "CUTEAFD_USE_AT_STOP_CHILD";
const READY: &str = "USE_AT_STOP_READY";

/// Runs the test `name` in a process of its own, which finds `case` in [`CHILD`], and sends it `signals` once it is ready.
fn signalled(name: &str, case: &str, signals: &[&str]) -> ExitStatus {
    let name = format!("{}::{name}", module_path!().split_once("::").unwrap().1);
    let mut child = Command::new(std::env::current_exe().unwrap()).args(["--exact", &name, "--nocapture"])
        .env(CHILD, case).stdout(std::process::Stdio::piped()).spawn().unwrap();
    let mut ready = false;
    for line in std::io::BufReader::new(child.stdout.take().unwrap()).lines() {
        if !line.unwrap().contains(READY) { continue; }
        ready = true;
        for signal in signals {
            assert!(Command::new("/bin/kill").args([*signal, &child.id().to_string()]).status().unwrap().success());
        }
    }
    assert!(ready, "{case}: ended before the signal");
    child.wait().unwrap()
}

/// In the child: what the parent asked for. A child that hangs ends itself.
fn asked() -> Option<String> {
    let case = std::env::var(CHILD).ok()?;
    std::thread::spawn(|| { std::thread::sleep(LONG); eprintln!("the child hangs"); std::process::abort() });
    Some(case)
}

fn say_ready() {
    println!("{READY}");
    std::io::stdout().flush().unwrap();
}

/// An HTTP server with one request, which is running when the process says it is ready and ends after `then`.
fn listen(then: impl FnOnce() + Send + 'static, engine: tokio::sync::mpsc::Sender<()>) -> (std::net::TcpListener, axum::Router, std::thread::JoinHandle<()>) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let address = listener.local_addr().unwrap();
    let then = Arc::new(std::sync::Mutex::new(Some(then)));
    let router = axum::Router::new().route("/running", axum::routing::get(move || {
        let (then, engine) = (then.lock().unwrap().take().unwrap(), engine.clone());
        async move {
            axum::body::Body::from_stream(async_stream::stream! {
                yield Ok::<_, std::convert::Infallible>("started");
                tokio::task::spawn_blocking(then).await.unwrap();
                drop(engine);
                yield Ok("[DONE]");
            })
        }
    }));
    let client = std::thread::spawn(move || {
        tokio::runtime::Runtime::new().unwrap().block_on(async {
            let mut running = reqwest::get(format!("http://{address}/running")).await.unwrap();
            assert!(running.chunk().await.unwrap().is_some());
            say_ready();
            // A request that is still running after its 10 seconds is cut off.
            assert!(running.text().await.unwrap().ends_with("[DONE]"), "cut off");
        });
    });
    (listener, router, client)
}

fn writer_threads() -> usize {
    std::fs::read_dir("/proc/self/task").unwrap()
        .filter(|task| std::fs::read_to_string(task.as_ref().unwrap().path().join("comm")).is_ok_and(|name| name.trim() == "expert-use")).count()
}

/// The package of the driver's harness: layer 2 with 4 experts.
fn open_small(dir: &Path) -> SavedUse { SavedUse::for_test(dir, "org/model", &[2], 4) }

/// A server as the families run it gets the signal, twice, while a request runs. That request ends only once it has seen the
/// file, and decodes one wave more: the file came within the request's 10 seconds, and the save at the end adds to it.
#[test]
fn a_stop_signal_saves_while_a_request_still_runs() {
    let Some(case) = asked() else {
        for mode in ["static", "on"] {
            for folder in [true, false] {
                let dir = tempfile::tempdir().unwrap();
                let case = format!("{mode} {folder} {}", dir.path().display());
                let status = signalled("a_stop_signal_saves_while_a_request_still_runs", &case, &["-TERM", "-INT"]);
                assert!(status.success(), "{case}: {status}");
                assert_eq!(saved_waves(&open_small(dir.path()), 2), folder.then(|| (4.0, vec![3.0, 0.0, 4.0, 0.0])), "{case}");
                assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), usize::from(folder), "{case}");
            }
        }
        return;
    };
    let mut parts = case.splitn(3, ' ');
    let (swaps, folder, dir) = (parts.next() == Some("on"), parts.next() == Some("true"), parts.next().unwrap().to_owned());
    let saved = folder.then(|| Arc::new(open_small(Path::new(&dir))));
    let (queue, mut requests) = tokio::sync::mpsc::channel::<()>(1);
    let (started, engine) = mpsc::channel::<Arc<WaveRouteObserver>>();
    tokio::runtime::Runtime::new().unwrap().block_on(async move {
        let worker = tokio::task::spawn_blocking(move || {
            let waves = |observer: &WaveRouteObserver| for _ in 0..3 { wave(observer, &[0, 2], 0b10); };
            if swaps {
                let (_fixture_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
                let library = Arc::new(fixture.load()?);
                for card in 0..2 { fixture.configure_memory(&library, card, 1 << 30)?; }
                fixture.immediate_copies(&library)?;
                let package = tempfile::tempdir()?;
                let start = saved.map_or_else(StartOrder::default, |saved| StartOrder::from_saved_for_test(SavedUse::clone(&saved)));
                let (mut driver, _bitset0, _bitset1, _stream0, _stream1, _) =
                    build_dual_card_live_driver_harness_from(&library, package.path(), start)?;
                waves(&driver.observer());
                driver.tick_at(1_000_000, true)?;
                assert_eq!(driver.observer().totals().2, 0, "not drained");
                started.send(driver.observer())?;
                while requests.blocking_recv().is_some() {}
            } else {
                let fixed = FixedMapUse::start(saved.as_ref(), &BTreeMap::from([(2, (0, false))]), 4);
                assert_eq!(fixed.is_some(), folder);
                let observer = fixed.as_ref().map_or_else(|| Arc::new(WaveRouteObserver::new(vec![2], 4).unwrap()), FixedMapUse::observer);
                waves(&observer);
                started.send(observer)?;
                while requests.blocking_recv().is_some() {}
            }
            Ok(())
        });
        let observer = tokio::task::spawn_blocking(move || engine.recv().expect("no engine")).await.unwrap();
        let (stop, stopped) = mpsc::channel();
        cuteafd_bench::at_stop(move || stop.send(()).unwrap());
        let (listener, router, client) = listen(move || {
            stopped.recv().unwrap();
            assert_eq!(writer_threads(), usize::from(folder));
            if folder {
                while !open_small(Path::new(&dir)).path().exists() { std::thread::sleep(Duration::from_millis(1)); }
                assert_eq!(saved_waves(&open_small(Path::new(&dir)), 2), Some((3.0, vec![3.0, 0.0, 3.0, 0.0])));
            }
            wave(&observer, &[2], 1);
        }, queue);
        crate::shared::api::serve_ready(worker, "fixture", || async move { Ok((tokio::net::TcpListener::from_std(listener)?, router)) }).await.unwrap();
        client.join().unwrap();
    });
}

/// The write that the signal asks for hangs until the server has stopped.
#[test]
fn a_disk_that_hangs_at_the_signal_does_not_hold_the_stop() {
    const NAME: &str = "a_disk_that_hangs_at_the_signal_does_not_hold_the_stop";
    let Some(dir) = asked() else {
        let dir = tempfile::tempdir().unwrap();
        assert!(signalled(NAME, dir.path().to_str().unwrap(), &["-TERM"]).success());
        assert_eq!(saved_waves(&open(dir.path()), 4), Some((1.0, vec![1.0, 0.0, 0.0])));
        return;
    };
    let (entered, has_entered) = mpsc::channel();
    let (release, released) = mpsc::channel::<()>();
    let observer = counting();
    let writer = UseWriter::start_with(&open(Path::new(&dir)), observer.clone(), LONG, move |saved| {
        entered.send(()).unwrap();
        released.recv().unwrap();
        saved.write()
    }).unwrap();
    wave(&observer, &[0], 1);
    let (engine, _requests) = tokio::sync::mpsc::channel(1);
    let (listener, router, client) = listen(move || has_entered.recv().unwrap(), engine);
    tokio::runtime::Runtime::new().unwrap().block_on(async move {
        crate::shared::api::serve_http(tokio::net::TcpListener::from_std(listener).unwrap(), router, "fixture").await.unwrap();
    });
    client.join().unwrap();
    assert!(!open(Path::new(&dir)).path().exists(), "the disk did not hang");
    release.send(()).unwrap();
    drop(writer);
}

/// While the engine starts nobody handles the signal yet, and from the open port to the first request the server just exits:
/// both as without saving, at once, with the file of the server before.
#[test]
fn a_signal_before_the_server_is_ready_ends_it_as_ever() {
    const NAME: &str = "a_signal_before_the_server_is_ready_ends_it_as_ever";
    let Some(case) = asked() else {
        for (at, code, signal) in [("starting", None, Some(15)), ("open", Some(143), None)] {
            let dir = tempfile::tempdir().unwrap();
            let mut before = open(dir.path());
            before.add(4, 7, &[7, 0, 0]);
            before.write().unwrap();
            let status = signalled(NAME, &format!("{at} {}", dir.path().display()), &["-TERM", "-TERM"]);
            assert_eq!((status.code(), status.signal()), (code, signal), "{at}");
            assert_eq!(saved_waves(&open(dir.path()), 4), Some((7.0, vec![7.0, 0.0, 0.0])), "{at}");
        }
        return;
    };
    let (at, dir) = case.split_once(' ').unwrap();
    let observer = counting();
    let _writer = UseWriter::start_with(&open(Path::new(dir)), observer.clone(), LONG, |_| loop { std::thread::park(); }).unwrap();
    wave(&observer, &[0], 1);
    tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap().block_on(async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        if at == "open" {
            cuteafd_bench::ready(&listener);
            // The task that waits for the signal runs up to there.
            tokio::task::yield_now().await;
        }
        say_ready();
        std::future::pending::<()>().await;
    });
}
