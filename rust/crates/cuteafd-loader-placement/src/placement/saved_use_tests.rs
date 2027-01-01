use super::*;
use cuteafd_core::expert_cache::{
    plan_balanced_static_startup_fill, ExpertSwapBoundary, PlanarProjectionCost, PlanarProjectionKind, StartupExpertSpec,
    StartupFillBudget, StartupLayerSpec,
};
use std::os::unix::fs::PermissionsExt;
use std::sync::atomic::{AtomicUsize, Ordering};

const ROUTED: [usize; 3] = [4, 7, 9];
const E: usize = 6;

fn open(dir: &Path) -> SavedUse { SavedUse::for_test(dir, "org/model", &ROUTED, E) }

/// What `work` warns about.
fn warnings(work: impl FnOnce()) -> usize {
    struct Count(Arc<AtomicUsize>);
    impl tracing::Subscriber for Count {
        fn enabled(&self, _: &tracing::Metadata<'_>) -> bool { true }
        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id { tracing::span::Id::from_u64(1) }
        fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
        fn event(&self, event: &tracing::Event<'_>) {
            if *event.metadata().level() == tracing::Level::WARN { self.0.fetch_add(1, Ordering::SeqCst); }
        }
        fn enter(&self, _: &tracing::span::Id) {}
        fn exit(&self, _: &tracing::span::Id) {}
    }
    let seen = Arc::new(AtomicUsize::new(0));
    tracing::subscriber::with_default(Count(seen.clone()), work);
    seen.load(Ordering::SeqCst)
}

#[test]
fn what_is_written_is_read_again_and_ranks_by_use_then_number() {
    let root = tempfile::tempdir().unwrap();
    // The server makes the folder if the launcher has not.
    let dir = root.path().join("instance/usage");
    let mut saved = open(&dir);
    assert!(saved.ranking().is_empty());
    saved.add(7, 1000, &[5, 900, 0, 900, 5, 1000]);
    saved.add(4, 10, &[0, 0, 0, 0, 0, 0]);
    saved.add(9, 0, &[1; E]);
    saved.add(9, 10, &[1; E + 1]);
    saved.write().unwrap();
    assert_eq!(saved.path(), dir.join("expert-use-org--model.json"));
    let mode = |path: &Path| std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
    assert_eq!((mode(&dir), mode(saved.path())), (0o700, 0o600));
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1, "the new file stayed beside it");

    let mut again = None;
    assert_eq!(warnings(|| again = Some(open(&dir))), 0);
    let again = again.unwrap();
    assert_eq!(again, saved);
    // Equal use goes by number, and a layer without any use is in the order of today. Layer 9 was never counted.
    assert_eq!(again.ranking(), BTreeMap::from([(4, vec![0, 1, 2, 3, 4, 5]), (7, vec![5, 1, 3, 0, 4, 2])]));
    // A later write replaces the file whole.
    let mut next = again.clone();
    next.add(7, 1000, &[1000, 0, 0, 0, 0, 0]);
    next.write().unwrap();
    assert_eq!(open(&dir), next);
    assert_eq!(next.ranking()[&7][0], 0);
}

#[test]
fn a_file_that_cannot_be_used_starts_like_none_with_one_warning() {
    let dir = tempfile::tempdir().unwrap();
    assert_eq!(warnings(|| assert!(open(dir.path()).ranking().is_empty())), 0, "a missing file is no fault");
    let mut saved = open(dir.path());
    for layer in ROUTED { saved.add(layer, 100, &[6, 5, 4, 3, 2, 1]); }
    saved.write().unwrap();
    let path = saved.path().to_owned();
    let good: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let with = |change: &dyn Fn(&mut serde_json::Value)| { let mut v = good.clone(); change(&mut v); v.to_string().into_bytes() };
    let json = serde_json::to_string(&good).unwrap();
    let first = good["layers"][0]["uses"][0].to_string();
    let raw = |number: &str| json.replacen(&first, number, 1).into_bytes();
    assert!(raw("7") != json.as_bytes());
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("empty", Vec::new()),
        ("cut off", json.as_bytes()[..json.len() / 2].to_vec()),
        ("no JSON", vec![0xff; 100]),
        ("another shape", b"[]".to_vec()),
        ("deeply nested", vec![b'['; 1 << 20]),
        ("another version", with(&|v| v["version"] = 2.into())),
        ("another unit", with(&|v| v["unit"] = "rows".into())),
        ("another package", with(&|v| v["package"]["name"] = "org/other".into())),
        ("another build of the package", with(&|v| v["package"]["bytes"] = 2.into())),
        ("other layers", with(&|v| v["package"]["layers"] = 2.into())),
        ("other experts", with(&|v| v["package"]["experts"] = 7.into())),
        ("an unknown field", with(&|v| v["more"] = 1.into())),
        ("a layer without routed experts", with(&|v| v["layers"][0]["layer"] = 5.into())),
        ("a layer twice", with(&|v| v["layers"][1]["layer"] = 4.into())),
        ("a huge layer", with(&|v| v["layers"][2]["layer"] = u64::MAX.into())),
        ("too many experts", with(&|v| v["layers"][1]["uses"].as_array_mut().unwrap().push(0.into()))),
        ("too few experts", with(&|v| { v["layers"][1]["uses"].as_array_mut().unwrap().pop(); })),
        ("no experts", with(&|v| v["layers"][1]["uses"] = serde_json::json!([]))),
        ("a negative use", with(&|v| v["layers"][1]["uses"][0] = (-1).into())),
        ("more use than waves", with(&|v| v["layers"][1]["uses"][0] = 101.into())),
        ("negative waves", with(&|v| v["layers"][1]["seen"] = (-1).into())),
        ("huge counts", with(&|v| { v["layers"][1]["seen"] = 1e300.into(); v["layers"][1]["uses"][0] = 1e300.into(); })),
        ("a word", with(&|v| v["layers"][1]["uses"][0] = "many".into())),
        ("a null", with(&|v| v["layers"][1]["uses"][0] = serde_json::Value::Null)),
        ("NaN", raw("NaN")),
        ("infinity", raw("1e999")),
    ];
    for (what, bytes) in cases {
        std::fs::write(&path, &bytes).unwrap();
        let mut ranking = None;
        assert_eq!(warnings(|| ranking = Some(open(dir.path()).ranking())), 1, "{what}");
        assert!(ranking.unwrap().is_empty(), "{what}");
    }
    // Neither a folder nor a pipe, which would block the start, is a file.
    std::fs::remove_file(&path).unwrap();
    std::fs::create_dir(&path).unwrap();
    assert_eq!(warnings(|| assert!(open(dir.path()).ranking().is_empty())), 1);
    std::fs::remove_dir(&path).unwrap();
    let name = std::ffi::CString::new(path.to_str().unwrap()).unwrap();
    // SAFETY: a valid C string.
    assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
    assert_eq!(warnings(|| assert!(open(dir.path()).ranking().is_empty())), 1);
    // The next save repairs it, without the use that could not be read.
    let mut fresh = open(dir.path());
    fresh.add(4, 1, &[0, 0, 1, 0, 0, 0]);
    fresh.write().unwrap();
    assert_eq!(open(dir.path()).ranking()[&4][0], 2);
}

fn names(dir: &Path) -> Vec<String> {
    let mut names: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    names.sort();
    names
}

#[test]
fn a_failed_write_leaves_nothing_behind() {
    let dir = tempfile::tempdir().unwrap();
    let mut saved = open(dir.path());
    saved.add(4, 10, &[1, 2, 3, 4, 5, 6]);
    // Nothing can be renamed over a folder.
    std::fs::create_dir(saved.path()).unwrap();
    assert!(saved.write().is_err());
    assert_eq!(names(dir.path()), ["expert-use-org--model.json"]);
    std::fs::remove_dir(saved.path()).unwrap();
    saved.write().unwrap();
    assert_eq!(names(dir.path()), ["expert-use-org--model.json"]);
}

/// Two servers in containers have the same process number and write at the same moment.
#[test]
fn servers_with_the_same_process_number_never_share_a_new_file() {
    let dir = tempfile::tempdir().unwrap();
    let (mut first, mut second) = (open(dir.path()), open(dir.path()));
    let (new, mut file) = first.create_new(7, 1_000).unwrap();
    file.write_all(b"half of").unwrap();
    let (other, _) = second.create_new(7, 1_000).unwrap();
    assert_ne!(new, other);
    second.add(4, 10, &[0, 0, 9, 0, 0, 0]);
    second.write().unwrap();
    assert_eq!(std::fs::read(&new).unwrap(), b"half of", "taken from the server that writes it");
    assert_eq!(open(dir.path()), second);
    for path in [new, other] { std::fs::remove_file(path).unwrap(); }

    // Threads share the process number for real. No write fails, and a start never finds half a file.
    first.add(4, 10, &[1; E]);
    first.write().unwrap();
    std::thread::scope(|scope| {
        let writers: Vec<_> = (0..4).map(|_| {
            let mut mine = first.clone();
            scope.spawn(move || for _ in 0..25 { mine.write().unwrap(); })
        }).collect();
        while !writers.iter().all(|writer| writer.is_finished()) { assert!(read(first.path()).unwrap().is_some()); }
    });
    assert_eq!(names(dir.path()), ["expert-use-org--model.json"]);
}

#[test]
fn what_killed_servers_left_goes_after_a_day_and_nothing_else() {
    let dir = tempfile::tempdir().unwrap();
    let put = |name: &str, hours: u64| {
        let file = std::fs::File::create(dir.path().join(name)).unwrap();
        file.set_modified(SystemTime::now() - Duration::from_secs(hours * 3600)).unwrap();
    };
    put("expert-use-org--model.7-1000-0.new", 25);
    put("expert-use-org--other-2.5.19-1000-3.new", 25);
    let kept = ["expert-use-org--model.7-2000-0.new", "expert-use-org--model.json", "expert-use-org--model.mine.new",
        "expert-use-org--model.7-1000.new", "expert-use-org--model.7--0.new", "expert-use-org--old.json", "usage.7-1000-0.new"];
    for name in &kept[1..] { put(name, 1000); }
    put(kept[0], 23);
    let mut saved = open(dir.path());
    saved.add(4, 1, &[1; E]);
    saved.write().unwrap();
    let mut expected = kept.map(String::from);
    expected.sort();
    assert_eq!(names(dir.path()), expected);
}

#[test]
fn old_use_fades_by_half_lives_and_never_by_a_short_run() {
    let dir = tempfile::tempdir().unwrap();
    let (old, new) = ([100, 80, 60, 40, 20, 0], [0, 20, 40, 60, 80, 100]);
    let run = |saved: &mut SavedUse, waves: u64, uses: [u64; E]| saved.add(4, waves, &uses.map(|n| n * waves / 100));
    let ratio = |a: f64, b: f64| (a / b - 1.0).abs() < 1e-9;
    let mut saved = open(dir.path());
    // Weeks of one topic.
    for _ in 0..1000 { run(&mut saved, 100_000, old); }
    let (long, uses) = saved.layer(4).map(|(seen, uses)| (seen, uses.to_vec())).unwrap();
    assert!(ratio(long, MOST_SEEN * (1.0 - 0.5f64.powf(1e8 / HALF_LIFE_WAVES))), "{long}");
    assert!(ratio(uses[1], long * 0.8));
    // An afternoon of the opposite, 4 hours at 13 ms, leaves the order as it was.
    run(&mut saved, 1_100_000, new);
    assert_eq!(saved.ranking()[&4], [0, 1, 2, 3, 4, 5]);
    // After one half-life both weigh the same, and after that the new topic wins.
    let mut lasting = saved.clone();
    run(&mut lasting, HALF_LIFE_WAVES as u64, new);
    assert_eq!(lasting.ranking()[&4], [5, 4, 3, 2, 1, 0]);
    // In small steps as in one.
    let mut steps = saved.clone();
    for _ in 0..50 { run(&mut steps, HALF_LIFE_WAVES as u64 / 50, new); }
    for (a, b) in steps.layer(4).unwrap().1.iter().zip(lasting.layer(4).unwrap().1) { assert!((a - b).abs() < 1.0, "{a} {b}"); }
    // A new server counts from its first wave.
    let mut first = open(dir.path());
    first.add(4, 1, &[0, 0, 0, 1, 0, 0]);
    assert!(ratio(first.layer(4).unwrap().0, 1.0) || (first.layer(4).unwrap().0 - 1.0).abs() < 1e-6);
    assert_eq!(first.ranking()[&4][0], 3);
}

#[test]
fn any_history_can_be_read_again() {
    let dir = tempfile::tempdir().unwrap();
    let mut saved = open(dir.path());
    // Uneven parts, an expert in every wave, a count that raced ahead of its wave and a server that ran for years.
    for (i, waves) in [1, 7, 4_999, 123_456_789, 3, u64::MAX, 60_001].into_iter().enumerate() {
        saved.add(4, waves, &[waves, waves.saturating_add(1), waves / 3, i as u64 % waves.max(1), 0, waves / 2]);
        saved.write().unwrap();
        let mut again = None;
        assert_eq!(warnings(|| again = Some(open(dir.path()))), 0, "after {waves}");
        assert_eq!(again.unwrap(), saved);
    }
}

#[test]
fn names_of_packages_make_plain_file_names() {
    for (package, file) in [
        ("org/model-4bpw", "expert-use-org--model-4bpw.json"),
        ("/data/packages/my model/", "expert-use-my_model.json"),
        ("/", "expert-use-local.json"),
        ("../../etc/passwd", "expert-use-..--..--etc--passwd.json"),
    ] {
        assert_eq!(file_name(package), file);
    }
    assert!(file_name(&"x".repeat(5000)).len() < 255);
}

/// Three code pairs of different sizes, as in a package of mixed codes.
fn layer(layer_id: usize, pinned_whole: bool) -> StartupLayerSpec {
    let cost = |projection, code_marker: u32| PlanarProjectionCost { projection, code_marker, slot_bytes: 1000 * u64::from(code_marker) };
    StartupLayerSpec {
        layer_id, priority_tier: 1, pinned_whole, gated: false, rotation_bytes: 0, per_layer_fixed_bytes: 0,
        experts: (0..E).map(|expert_id| {
            let (up, down) = [(1, 1), (2, 1), (2, 3)][expert_id % 3];
            StartupExpertSpec { expert_id, projections: vec![cost(PlanarProjectionKind::Up, up), cost(PlanarProjectionKind::Down, down)] }
        }).collect(),
    }
}

#[test]
fn the_fill_keeps_to_the_codes_and_the_budget_in_the_saved_order() {
    let dir = tempfile::tempdir().unwrap();
    let budget = StartupFillBudget { boundary: ExpertSwapBoundary::Static, cache_bytes: 20_000, per_layer_local_cap: E,
        arena_alignment_bytes: 1, exec_workspace_bytes: 0, decode_lanes: 1, split_work_bytes: 0 };
    // Layer 4 is pinned, so what was saved of it has no say; 9 was never partial and has nothing saved.
    let layers = [layer(4, true), layer(7, false), layer(9, false)];
    let mut saved = open(dir.path());
    saved.add(4, 10, &[0, 0, 0, 0, 0, 9]);
    saved.add(7, 10, &[1, 0, 9, 0, 0, 8]);
    let order = StartOrder::from_saved_for_test(saved.clone());
    let plan = plan_balanced_static_startup_fill(&layers, &budget, order.fill()).unwrap();
    let of = |id| &plan.layers.iter().find(|l| l.layer_id == id).unwrap().resident_experts;
    assert_eq!(of(4), &[0, 1, 2, 3, 4, 5]);
    assert!(of(7).contains(&2) && of(7).contains(&5) && !of(7).contains(&1), "{:?}", of(7));
    assert!(of(9).starts_with(&[0, 1]), "{:?}", of(9));
    assert!(plan.ledger.total_card_bytes <= budget.cache_bytes);
    // The slots are those of the chosen experts' own codes.
    let chosen = plan.layers.iter().filter(|l| !l.pinned_whole);
    for filled in chosen {
        let spec = &layers.iter().find(|l| l.layer_id == filled.layer_id).unwrap().experts;
        let mut want = BTreeMap::new();
        for &e in &filled.resident_experts {
            for p in &spec[e].projections { *want.entry((p.projection, p.code_marker)).or_insert(0) += 1; }
        }
        let have: BTreeMap<_, _> = filled.planar_pool_counts.iter().map(|(key, &n)| ((key.projection, key.code_marker), n)).collect();
        assert_eq!(have, want, "layer {}", filled.layer_id);
    }
    // The same file gives the same map, and no file the map of today.
    assert_eq!(plan_balanced_static_startup_fill(&layers, &budget, StartOrder::from_saved_for_test(saved).fill()).unwrap(), plan);
    let empty = StartOrder::from_saved_for_test(open(dir.path()));
    assert!(empty.fill().is_none() && empty.learned(7).is_none() && empty.saved().is_some());
    assert_eq!(empty.source(), StartSource::None);
}

#[test]
fn a_diagnostic_ranking_wins_and_frees_no_slots_by_use() {
    let dir = tempfile::tempdir().unwrap();
    let mut saved = open(dir.path());
    saved.add(7, 10, &[1, 0, 9, 0, 0, 8]);
    let saved = Arc::new(saved);
    let ranking = BTreeMap::from([(7, vec![5, 4, 3, 2, 1, 0])]);
    let order = StartOrder::choose(Some(&ranking), Some(saved.clone()));
    assert_eq!(order.fill(), Some(&ranking));
    assert!(order.learned(7).is_none());
    // The server goes on counting into the file.
    assert_eq!(order.saved(), Some(&saved));
    assert_eq!(order.source(), StartSource::Ranking);
    let order = StartOrder::choose(None, Some(saved));
    assert_eq!(order.source(), StartSource::SavedUse { saved_at: 0 });
    assert_eq!(order.learned(7), Some(&[2, 5, 0, 1, 3, 4][..]));
    assert!(order.learned(4).is_none());
    assert_eq!(StartOrder::choose(None, None), StartOrder::default());
}

#[test]
fn paired_static_ranks_wave_shares_across_layers_without_overspending() {
    let dir = tempfile::tempdir().unwrap();
    let mut saved = open(dir.path());
    // Layer 9 won no slots last time. Two of its experts are now hotter than any
    // in layer 7 despite that layer's much longer history.
    saved.add(4, 10, &[10; E]);
    saved.add(7, 1000, &[700, 0, 0, 0, 0, 0]);
    saved.add(9, 10, &[0, 8, 0, 9, 0, 0]);
    saved.write().unwrap();
    let order = StartOrder::from_saved_for_test(open(dir.path()));
    let layers = [layer(4, true), layer(7, false), layer(9, false)];
    let budget = StartupFillBudget { boundary: ExpertSwapBoundary::Static, cache_bytes: 5_080, per_layer_local_cap: E,
        arena_alignment_bytes: 1, exec_workspace_bytes: 0, decode_lanes: 1, split_work_bytes: 0 };
    let ranked = order.plan_for_cards(&layers, &budget, 2).unwrap();
    assert_eq!(ranked.fill_order, [9, 7]);
    assert!(ranked.layer(4).unwrap().pinned_whole);
    assert_eq!(ranked.layer(9).unwrap().resident_experts, [1, 3]);
    assert_eq!(ranked.layer(7).unwrap().resident_count, 0);
    assert_eq!(ranked.ledger.total_card_bytes, budget.cache_bytes);
    assert_eq!(ranked.ledger.other_bytes, 0);
    let balanced = plan_balanced_static_startup_fill(&layers, &budget, order.fill()).unwrap();
    assert_ne!(ranked, balanced);
    assert_eq!(order.plan_for_cards(&layers, &budget, 1).unwrap(), balanced);
    let diagnostic = StartOrder::choose(order.fill(), order.saved().cloned());
    assert_eq!(diagnostic.plan_for_cards(&layers, &budget, 2).unwrap(), balanced);
    let online = StartupFillBudget { boundary: ExpertSwapBoundary::On, ..budget };
    assert_eq!(order.plan_for_cards(&layers, &online, 2).unwrap(),
        plan_balanced_static_startup_fill(&layers, &online, order.fill()).unwrap());

    // A rejected mixed-code candidate cannot let a colder expert jump the queue.
    let tight = StartupFillBudget { cache_bytes: 4_160, ..budget };
    let plan = order.plan_for_cards(&layers, &tight, 2).unwrap();
    assert_eq!(plan.layer(7).unwrap().resident_experts, [0]);
    assert_eq!(plan.layer(9).unwrap().resident_experts, [3]);
    assert_eq!(plan.ledger.total_card_bytes, tight.cache_bytes);

    // An incompatible file must leave paired admission at its normal balanced map.
    let cold = plan_balanced_static_startup_fill(&layers, &budget, None).unwrap();
    let mut foreign = SavedUse::for_test(dir.path(), "other", &ROUTED, E);
    foreign.add(9, 1, &[0, 1, 0, 0, 0, 0]);
    foreign.write().unwrap();
    std::fs::copy(foreign.path(), saved.path()).unwrap();
    assert_eq!(warnings(|| {
        let start = StartOrder::from_saved_for_test(open(dir.path()));
        assert_eq!(start.source(), StartSource::None);
        assert_eq!(start.plan_for_cards(&layers, &budget, 2).unwrap(), cold);
    }), 1);
}
