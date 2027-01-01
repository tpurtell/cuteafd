use super::*;
use crate::shared::experts::cache::policy::{ExpertCodePair, LayerPolicySpec, OnlinePolicyConfig};
use cuteafd_loader_placement::placement::saved_use::StartOrder;
use cuteafd_transport::ExpertProtocolV2RouteEntry;
use std::{path::Path, sync::Mutex, thread::ThreadId};

const LONG: Duration = Duration::from_secs(60);

fn policy() -> AdaptivePerLayerPolicy {
    let pool = ExpertCodePair { fc1_marker: 4, fc2_marker: 4 }.uniform();
    let specs = [4, 7].map(|layer_id| LayerPolicySpec {
        layer_id, total_experts: 3, expert_pools: vec![Some(pool); 3], initial_resident: vec![0],
    });
    AdaptivePerLayerPolicy::new(OnlinePolicyConfig::default(), &specs, 0).unwrap()
}

fn open(dir: &Path) -> SavedUse { SavedUse::for_test(dir, "org/model", &[4, 7], 3) }

#[test]
fn what_a_server_counted_is_there_for_the_next() {
    let dir = tempfile::tempdir().unwrap();
    // The first server: nothing before the minute is over, then what was counted up to there, and the rest at its end.
    let mut policy = policy();
    let mut writer = UseWriter::start(&open(dir.path()), 5).unwrap();
    policy.observe_layer(4, 10, 100, &[(2, 60), (1, 10)]);
    writer.tick(EVERY_NS + 4, &policy);
    assert!(!writer.busy.load(Ordering::Acquire), "copied before its time");
    writer.tick(EVERY_NS + 5, &policy);
    writer.tick(EVERY_NS + 6, &policy);
    policy.observe_layer(4, 20, 100, &[(1, 90)]);
    policy.observe_layer(7, 20, 50, &[(0, 50)]);
    writer.finish(&policy);
    let first = open(dir.path());
    let close = |saved: &SavedUse, layer, seen: f64, uses: [f64; 3]| {
        let (have, counted) = saved.layer(layer).unwrap();
        assert!((have - seen).abs() < 0.02 && counted.iter().zip(uses).all(|(a, b)| (a - b).abs() < 0.02), "{have} {counted:?}");
    };
    close(&first, 4, 200.0, [0.0, 100.0, 60.0]);
    close(&first, 7, 50.0, [50.0, 0.0, 0.0]);

    // The next one adds to it. Its own counts start at 0 again.
    let mut policy = self::policy();
    policy.observe_layer(4, 10, 100, &[(2, 100)]);
    UseWriter::start(&first, 0).unwrap().finish(&policy);
    close(&open(dir.path()), 4, 300.0, [0.0, 100.0, 160.0]);
    close(&open(dir.path()), 7, 50.0, [50.0, 0.0, 0.0]);

    // One that decodes nothing leaves the file as it is.
    let path = open(dir.path()).path().to_owned();
    std::fs::remove_file(&path).unwrap();
    UseWriter::start(&first, 0).unwrap().finish(&self::policy());
    assert!(!path.exists());
}

/// The step boundary never touches the file and never waits for it, however slow it is.
#[test]
fn a_stuck_disk_blocks_neither_a_step_nor_the_end() {
    let dir = tempfile::tempdir().unwrap();
    let threads = Arc::new(Mutex::new(Vec::<ThreadId>::new()));
    let (entered, has_entered) = mpsc::channel();
    let (release, released) = mpsc::channel::<()>();
    let seen = threads.clone();
    let mut writer = UseWriter::start_with(open(dir.path()), 0, move |saved| {
        seen.lock().unwrap().push(std::thread::current().id());
        entered.send(saved.layer(4).unwrap().0.round()).unwrap();
        released.recv_timeout(LONG).expect("never released");
        Ok(())
    }).unwrap();
    let mut policy = policy();
    policy.observe_layer(4, 1, 10, &[(0, 1)]);
    writer.tick(EVERY_NS, &policy);
    assert_eq!(has_entered.recv_timeout(LONG).unwrap(), 10.0);
    // The first write hangs. Steps go on, and no copies pile up.
    for minute in 2..100 {
        policy.observe_layer(4, minute, 10, &[(0, 1)]);
        writer.tick(minute * EVERY_NS, &policy);
    }
    assert!(has_entered.try_recv().is_err(), "a second write beside the first");
    // Freed, it writes once more, with everything counted meanwhile.
    release.send(()).unwrap();
    let waiting = std::time::Instant::now();
    while writer.busy.load(Ordering::Acquire) { assert!(waiting.elapsed() < LONG, "still busy"); std::thread::yield_now(); }
    writer.tick(100 * EVERY_NS, &policy);
    assert_eq!(has_entered.recv_timeout(LONG).unwrap(), 990.0);
    // The end waits, but not for ever.
    let ending = std::time::Instant::now();
    writer.finish_within(policy.counts(), Duration::from_millis(50));
    assert!((Duration::from_millis(50)..LONG / 2).contains(&ending.elapsed()));
    let threads = threads.lock().unwrap();
    assert!(threads.len() == 2 && threads.iter().all(|&id| id != std::thread::current().id()), "{threads:?}");
    let _ = release.send(());
}

#[test]
fn a_failed_write_is_tried_again_with_the_whole_sum() {
    let dir = tempfile::tempdir().unwrap();
    let mut tries = 0;
    let writer = UseWriter::start_with(open(dir.path()), 0, move |saved| {
        tries += 1;
        anyhow::ensure!(tries > 1, "disk full");
        saved.write()
    }).unwrap();
    let mut policy = policy();
    policy.observe_layer(4, 1, 10, &[(0, 7)]);
    writer.counts.send(policy.counts()).unwrap();
    // Nothing new since, and still it has to be written.
    writer.finish_within(policy.counts(), LONG);
    assert_eq!(open(dir.path()).layer(4).unwrap().0.round(), 10.0);
}

/// Both layers of the package have slots on the card; layer 7 has all of its experts there.
fn slots() -> BTreeMap<usize, (usize, bool)> { BTreeMap::from([(4, (0, false)), (7, (8, true))]) }

/// As the link counts a decode wave of one row.
fn wave(observer: &WaveRouteObserver, experts: &[u32], on_sparks: u32) {
    let routes: Vec<_> = experts.iter().map(|&expert_id| ExpertProtocolV2RouteEntry { row_index: 0, expert_id, gate_weight: 1.0 }).collect();
    assert_eq!(observer.record_masked_wave(4, routes.len(), &routes, &[on_sparks]), None, "timed");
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
    let mut policy = policy();
    policy.observe_layer(4, 10, 4, &[(1, 4)]);
    UseWriter::start(&saved(), 0).unwrap().finish(&policy);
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
fn a_fixed_map_is_saved_while_the_server_runs() {
    let dir = tempfile::tempdir().unwrap();
    let (written, writes) = mpsc::channel();
    let fixed = FixedMapUse::start_with(&open(dir.path()), &slots(), 3, Duration::from_millis(1), move |saved| {
        saved.write()?;
        written.send((std::thread::current().id(), saved.layer(4).unwrap().0.round())).unwrap();
        Ok(())
    }).unwrap();
    let observer = fixed.observer();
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
    drop(fixed);
    assert!(writes.try_recv().is_err(), "written without news at the end");
}

/// However slow the disk is, the link counts on, and the end waits but not for ever.
#[test]
fn a_stuck_disk_does_not_hold_a_server_with_a_fixed_map() {
    let dir = tempfile::tempdir().unwrap();
    let (entered, has_entered) = mpsc::channel();
    let (release, released) = mpsc::channel::<()>();
    let mut fixed = FixedMapUse::start_with(&open(dir.path()), &slots(), 3, Duration::from_millis(1), move |saved| {
        entered.send(saved.layer(4).unwrap().0.round()).unwrap();
        released.recv_timeout(LONG).expect("never released");
        Ok(())
    }).unwrap();
    let observer = fixed.observer();
    wave(&observer, &[0], 1);
    assert_eq!(has_entered.recv_timeout(LONG).unwrap(), 1.0);
    for _ in 0..1000 { wave(&observer, &[0], 1); }
    let ending = std::time::Instant::now();
    fixed.finish_within(Duration::from_millis(50));
    assert!((Duration::from_millis(50)..LONG / 2).contains(&ending.elapsed()));
    // Freed, it writes what was counted meanwhile, and then it is over.
    for _ in 0..2 { release.send(()).unwrap(); }
    drop(fixed);
    assert_eq!(has_entered.try_iter().last(), Some(1001.0));
}

/// The worker counts while the copy is made, so a copy can have experts of a wave without the wave.
#[test]
fn experts_copied_before_their_wave_are_saved_with_it() {
    let sum = |copies: Vec<Counts>| {
        let dir = tempfile::tempdir().unwrap();
        let ended = spawn(open(dir.path()), copies.into_iter(), SavedUse::write, || ()).unwrap();
        ended.recv_timeout(LONG).unwrap();
        let (seen, uses) = open(dir.path()).layer(4).map(|(seen, uses)| (seen, uses.to_vec())).unwrap();
        (seen.round(), uses.iter().map(|uses| uses.round()).collect::<Vec<_>>())
    };
    // No wave of layer 4 is complete in the first copy, while layer 7 has news.
    let early = vec![(4, 0, vec![1, 0, 0]), (7, 2, vec![2, 0, 0])];
    assert_eq!(sum(vec![early, vec![(4, 1, vec![1, 1, 0]), (7, 2, vec![2, 0, 0])]]), (1.0, vec![1.0, 1.0, 0.0]));
    // Five are complete and a sixth has begun: expert 0, in every wave, is one ahead.
    assert_eq!(sum(vec![vec![(4, 5, vec![6, 5, 2])], vec![(4, 6, vec![6, 6, 3])]]), (6.0, vec![6.0, 6.0, 3.0]));
}
