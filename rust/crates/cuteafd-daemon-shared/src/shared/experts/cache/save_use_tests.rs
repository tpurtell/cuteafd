use super::*;
use crate::shared::experts::cache::policy::{ExpertCodePair, LayerPolicySpec, OnlinePolicyConfig};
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
