use super::*;
use clap::Parser;
use cuteafd_loader_ling33::families::ling33::testing;
use cuteafd_loader_placement::{placement::planner::{Location, Phase}, plan::{checkpoint::CoreView, fitq_decode::Decode}};
use rustix::fs::{setxattr, XattrFlags};

#[derive(Parser)]
pub(super) struct Line {
    #[command(flatten)]
    pub(super) args: EngineArgs,
}

/// A package with the official names and sizes but no data, and the programs of a build.
pub(super) struct Fixture {
    pub(super) dir: tempfile::TempDir,
    pub(super) args: EngineArgs,
}

pub(super) const SPARKS: &str = "192.0.2.1:19441,192.0.2.2:19441";

/// Cards of 96 GiB, and a Spark of 115 GiB for every peer that can hold layers.
pub(super) fn machine(args: &EngineArgs) -> Machine {
    Machine { cards: Cards::Planned(vec![96 << 30; args.devices().len()]), sparks: vec![115 << 30; args.onboard(68).1], host: (256 << 30, 240 << 30),
        sms: vec![188; args.devices().len()] }
}

impl Fixture {
    fn new(expert_code: fn(usize) -> &'static str, flags: &[&str]) -> Result<Self> { Self::on(2, expert_code, flags) }

    /// On one card or two.
    pub(super) fn on(cards: usize, expert_code: fn(usize) -> &'static str, flags: &[&str]) -> Result<Self> {
        Self::of(cards, flags, |dir| testing::write_planner_inputs(dir, testing::dense_code_4bpw, expert_code))
    }

    /// The vendor's checkpoint, in FP8.
    #[allow(dead_code)]
    pub(super) fn official(cards: usize, flags: &[&str]) -> Result<Self> { Self::of(cards, flags, testing::write_official_planner_inputs) }

    fn of(cards: usize, flags: &[&str], write: impl FnOnce(&std::path::Path) -> std::path::PathBuf) -> Result<Self> {
        let dir = tempfile::tempdir()?;
        let programs = write(dir.path());
        let (snapshot, programs) = (dir.path().display().to_string(), programs.display().to_string());
        let line = ["serve-ling33", "--snapshot", &snapshot, "--native-lib", "/n.so", "--manifest", &programs,
            "--max-context-tokens", "131072", "--max-sequences", "4", "--media-cache-bytes", "0"];
        let second: &[&str] = if cards == 2 { &["--split-device", "1"] } else { &[] };
        let mut args = Line::try_parse_from(line.iter().chain(second).chain(flags))?.args;
        args.check()?;
        Ok(Self { dir, args })
    }

    pub(super) fn view(&self) -> Result<CheckpointView> { Ok(CheckpointView::select(self.dir.path(), CoreView::Original)?) }

    pub(super) fn planned_on(&self, machine: Machine) -> Result<Planned> {
        let view = self.view()?;
        let (launch, prefill) = open(&self.args, &view, &vec![188; self.args.devices().len()])?;
        Planned::solve(&self.args, launch, prefill, machine, SparkReplyFormats::default())
    }

    pub(super) fn planned(&self) -> Result<Planned> { self.planned_on(machine(&self.args)) }

    /// Adds the drafter's programs to the list of the build.
    pub(super) fn list_drafter(&self) -> Result<()> {
        let mut list: serde_json::Value = serde_json::from_slice(&std::fs::read(&self.args.manifest)?)?;
        list["programs"].as_array_mut().context("programs")?.extend(cuteafd_ffi::ling33_draft::manifest_entries(self.args.draft_kv_cache, 4096)?);
        Ok(std::fs::write(&self.args.manifest, serde_json::to_vec(&list)?)?)
    }

    /// As SparkNest shows a snapshot that it pushes; `complete` if it has the shard too.
    pub(super) fn in_sparknest(&self, complete: bool) -> Result<()> {
        setxattr(self.dir.path(), "user.sparknest.cluster", br#"{"me":"test"}"#, XattrFlags::empty())?;
        let shard = ["model.safetensors", "model-00001-of-00001.safetensors"].map(|name| self.dir.path().join(name)).into_iter().find(|shard| shard.exists());
        if complete { setxattr(shard.context("no shard")?, "user.sparknest.hosts", br#"["test"]"#, XattrFlags::empty())?; }
        Ok(())
    }
}

/// What the daemon installs at its start for a plan of a push. Once for all tests.
pub(in crate::families::ling33) fn registered() {
    static REGISTER: std::sync::Once = std::sync::Once::new();
    REGISTER.call_once(register_push_planner);
}

/// The drafter is a snapshot of its own. Mounted, the plan has the reader's bank while the drafter loads. Pushed, it
/// has a receive ring for each card and what the push stages, priced from the drafter's headers, and nothing else of
/// the plan changes.
#[test]
fn a_pushed_drafter_is_charged_in_main_memory_while_it_loads() -> Result<()> {
    use crate::shared::experts::rtx::push::ring_bytes;
    use cuteafd_loader_placement::placement::planner::Lifetime;
    registered();
    for cards in [1, 2] {
        let dir = tempfile::tempdir()?;
        crate::families::ling33::draft::tests::snapshot(dir.path())?;
        let fixture = Fixture::on(cards, testing::expert_code_4bpw, &["--peers", SPARKS, "--vision", "off", "--draft", &dir.path().display().to_string()])?;
        fixture.list_drafter()?;
        let loads = |planned: &Planned| planned.admitted.solved.facts.allocations.iter().filter(|owner| owner.id.starts_with("ling33.draft.load."))
            .map(|owner| (owner.id.clone(), owner.location, owner.bytes, owner.lifetime)).collect::<Vec<_>>();
        let only = Lifetime { first: Phase::DraftLoad, last: Phase::DraftLoad };

        let mounted = fixture.planned()?;
        let drafter = &mounted.inputs.draft.as_ref().context("no drafter in the plan")?.drafter;
        assert_eq!(loads(&mounted), [("ling33.draft.load.mount".to_owned(), Location::PINNED, drafter.layout.mount_bank_bytes()? as u64, only)]);

        setxattr(dir.path(), "user.sparknest.cluster", br#"{"me":"test"}"#, XattrFlags::empty())?;
        let pushed = fixture.planned()?;
        let staged = crate::families::ling33::draft::push_staging(drafter)?.bytes()?;
        assert!(staged > 0, "the drafter's push stages nothing");
        assert_eq!(loads(&pushed), [("ling33.draft.load.push".to_owned(), Location::PINNED, (cards * ring_bytes()? + staged) as u64, only)], "{cards} cards");
        assert!(pushed.transfer.is_none(), "the package is mounted");
        assert_eq!((&pushed.admitted.solved.decisions, pushed.admitted.solved.pool_tokens), (&mounted.admitted.solved.decisions, mounted.admitted.solved.pool_tokens));
    }
    Ok(())
}

/// A start drafts for every number of requests it accepts, and all of them in one pass (#1396). 65 are refused with or without it.
#[test]
fn a_start_drafts_for_every_number_of_requests_it_accepts() -> Result<()> {
    let dir = tempfile::tempdir()?;
    crate::families::ling33::draft::tests::snapshot(dir.path())?;
    let mut fixture = Fixture::on(2, testing::expert_code_2bpw, &["--draft", &dir.path().display().to_string()])?;
    fixture.list_drafter()?;
    for requests in [1, 16, 32, 33, 64] {
        fixture.args.max_sequences = requests;
        fixture.args.check()?;
        // Larger cards than there are, so that only the drafter's own limits can refuse.
        let cards = Machine { cards: Cards::Planned(vec![128 << 30; 2]), ..machine(&fixture.args) };
        let planned = fixture.planned_on(cards).with_context(|| format!("{requests} requests"))?;
        let capacity = planned.inputs.draft.as_ref().context("no drafter in the plan")?.drafter.capacity;
        assert_eq!((planned.sizes()?.slots, capacity.context_slots, capacity.max_batch_sequences), (requests, requests, requests));
    }
    fixture.args.max_sequences = 65;
    assert!(fixture.args.check().is_err());
    Ok(())
}

/// A start that is refused with the drafter plans again without it, and that is the plan of a start with `SPECULATOR=off`, to the
/// last charge (#1396). Two cards alone have their MLA layers elsewhere then.
#[test]
fn a_start_without_room_for_the_drafter_is_planned_again_as_one_without_it() -> Result<()> {
    use cuteafd_loader_ling33::families::ling33::cache::MlaOwners::{ByTurns, MostOnFirst};
    let dir = tempfile::tempdir()?;
    crate::families::ling33::draft::tests::snapshot(dir.path())?;
    let drafter = dir.path().display().to_string();
    for (cards, peers, owners) in [(2, None, MostOnFirst), (1, Some(SPARKS), ByTurns), (2, Some(SPARKS), ByTurns)] {
        let mut flags = vec!["--draft", &drafter];
        if let Some(peers) = peers { flags.extend(["--peers", peers]); }
        let code = if peers.is_some() { testing::expert_code_4bpw } else { testing::expert_code_2bpw };
        let mut fixture = Fixture::on(cards, code, &flags)?;
        fixture.list_drafter()?;
        let what = format!("{cards} cards, {peers:?}");
        let facts = |planned: &Planned| format!("{:?}\n{:?}\n{:?}", planned.inputs, planned.admitted, planned.launch.shape);
        let drafting = fixture.planned()?;
        assert_eq!(drafting.launch.shape.owners, owners, "{what}");
        let again = Planned::without_drafter(&fixture.args, &fixture.view()?, machine(&fixture.args), SparkReplyFormats::default())?;
        assert_eq!(again.launch.shape.owners, ByTurns, "{what}");

        // Cards that hold the launch without the drafter and not with it.
        let sized = |gib: u64| Machine { cards: Cards::Planned(vec![gib << 30; cards]), ..machine(&fixture.args) };
        let fits = |gib: u64| Planned::without_drafter(&fixture.args, &fixture.view()?, sized(gib), SparkReplyFormats::default()).map(drop);
        if peers.is_none() {
            let (mut small, mut enough) = (40, 96);
            while enough - small > 1 {
                let gib = (small + enough) / 2;
                if fits(gib).is_err() { small = gib } else { enough = gib }
            }
            let error = format!("{:#}", fixture.planned_on(sized(enough)).err().context("the drafter takes memory of a card")?);
            assert!(error.contains("Ling-3.3 does not fit") && error.contains("It fits without the drafter: SPECULATOR=off serves without it."), "{error}");
            let error = format!("{:#}", fixture.planned_on(sized(small)).err().context("planned")?);
            assert!(error.contains("Ling-3.3 does not fit") && !error.contains("SPECULATOR"), "{error}");
        }

        fixture.args.draft = None;
        assert!(facts(&fixture.planned()?) == facts(&again), "{what}: the plan again differs from that of a start without the drafter");
        assert!(facts(&drafting) != facts(&again), "{what}");
    }
    Ok(())
}

fn charged(planned: &Planned, part: &str) -> u64 {
    planned.admitted.solved.facts.allocations.iter().filter(|owner| owner.id.contains(part)).map(|owner| owner.bytes).sum()
}

/// With vision off the plan reserves no tower memory. A text server has two marks on every card for
/// copies on their way, and main memory for the snapshots themselves.
#[test]
fn a_mounted_text_launch_is_planned_without_tower_and_with_snapshots() -> Result<()> {
    let fixture = Fixture::new(testing::expert_code_4bpw, &["--peers", SPARKS, "--vision", "off"])?;
    let planned = fixture.planned()?;
    assert!(planned.transfer.is_none() && planned.inputs.vision.is_none());
    let sizes = planned.sizes()?;
    assert_eq!((sizes.slots, sizes.decode_rows, sizes.context, sizes.marks), (4, 64, 131072, cuteafd_core::prefix::HOST_MARK_STAGING_SLOTS as usize));
    assert_eq!((sizes.prefill.rows, sizes.prefill.waves), (planned.launch.shape.prefill_rows, planned.launch.shape.waves));
    assert_eq!(planned.pages()? as u64 * PAGE_ROWS as u64, planned.admitted.placement.pool_tokens);
    assert!(planned.pages()? * PAGE_ROWS >= sizes.context);
    let marks = planned.inputs.states.iter().map(|states| Ok(states.marks_bytes()? as u64)).sum::<Result<u64>>()?;
    assert_eq!((charged(&planned, "ling33.vision."), charged(&planned, ".marks")), (0, marks));
    assert!(marks > 0 && sizes.host_bytes > 0 && charged(&planned, "host.prefix.") > 0);
    assert_eq!(planned.prefix(&fixture.args.prefix).host_cache_bytes, HostBudget::Bytes(sizes.host_bytes));
    // Every routed layer is on a card or on the Sparks, and the mount is charged while loading.
    let (cards, sparks) = (planned.on_cards(), planned.on_sparks());
    assert_eq!(cards.len() + sparks.len(), 68);
    assert!(!sparks.is_empty() && cards.iter().all(|layer| !sparks.contains(layer)));
    assert!(planned.inputs.weight_load.iter().all(|owner| !owner.id.starts_with("ling33.push.")) && !planned.inputs.weight_load.is_empty());
    Ok(())
}

/// The server's plan of a pushed snapshot is the one that `cuteafd plan` shows for it.
#[test]
fn a_pushed_launch_is_planned_as_the_plan_command_plans_it() -> Result<()> {
    for (code, flags, pair) in [(testing::expert_code_4bpw as fn(usize) -> &'static str, &["--peers", SPARKS][..], true),
        (testing::expert_code_2bpw, &["--rtx-expert-layers", "all"], true)] {
        let fixture = Fixture::new(code, flags)?;
        let mounted = fixture.planned()?;
        fixture.in_sparknest(true)?;
        let pushed = fixture.planned()?;
        assert_eq!(matches!(pushed.transfer, Some(Transfer::Pair(_))), pair);
        assert!(pushed.inputs.weight_load.iter().all(|owner| owner.id.starts_with("ling33.push.")) && !pushed.inputs.weight_load.is_empty());
        // The push changes what loading takes and nothing of the placement.
        assert_eq!(pushed.admitted.solved.decisions, mounted.admitted.solved.decisions);
        assert_eq!(pushed.admitted.solved.pool_tokens, mounted.admitted.solved.pool_tokens);
        let host = |planned: &Planned| planned.admitted.solved.remaining("host", Phase::Load);
        assert!(host(&pushed).is_some() && host(&pushed) != host(&mounted), "{:?}", host(&pushed));

        registered();
        let offline = admission::admit_by_route(&mounted.launch, &mounted.inputs, fixture.args.onboard(68).0, SparkReplyFormats::default())?;
        assert!(offline.solved == pushed.admitted.solved, "`cuteafd plan` and the server plan a push differently");
    }
    Ok(())
}

/// A launch that drafts and whose list lacks one of the drafter's programs has no plan: the drafter is loaded last,
/// and the start would end only there.
#[test]
fn a_drafting_launch_without_one_of_its_programs_has_no_plan() -> Result<()> {
    registered();
    let dir = tempfile::tempdir()?;
    crate::families::ling33::draft::tests::snapshot(dir.path())?;
    let fixture = Fixture::on(1, testing::expert_code_4bpw, &["--peers", SPARKS, "--vision", "off", "--draft", &dir.path().display().to_string()])?;
    let lost = "ling33_dspark_router_m64";
    let mut list: serde_json::Value = serde_json::from_slice(&std::fs::read(&fixture.args.manifest)?)?;
    list["programs"].as_array_mut().context("programs")?.extend(cuteafd_ffi::ling33_draft::manifest_entries(fixture.args.draft_kv_cache, 4096)?
        .into_iter().filter(|entry| entry["name"] != lost));
    std::fs::write(&fixture.args.manifest, serde_json::to_vec(&list)?)?;
    let error = fixture.planned().err().context("a plan without the drafter's router")?;
    assert!(format!("{error:#}").contains(&format!("no {lost}")), "{error:#}");
    Ok(())
}

/// A push that cannot run ends the start. The mount is not tried instead.
#[test]
fn a_push_that_cannot_be_planned_is_no_mounted_launch() -> Result<()> {
    let fixture = Fixture::new(testing::expert_code_4bpw, &["--peers", SPARKS])?;
    fixture.in_sparknest(false)?;
    let error = format!("{:#}", fixture.planned().err().context("planned without the shard")?);
    assert!(error.contains("model.safetensors"), "{error}");
    Ok(())
}

#[test]
fn a_machine_that_is_too_small_is_refused_with_a_remedy() -> Result<()> {
    let fixture = Fixture::new(testing::expert_code_4bpw, &["--peers", SPARKS])?;
    let small = Machine { cards: Cards::Planned(vec![16 << 30; 2]), ..machine(&fixture.args) };
    let error = format!("{:#}", fixture.planned_on(small).err().context("planned on 16 GiB cards")?);
    assert!(error.contains("Ling-3.3 does not fit") && error.contains("Lower MAX_CONTEXT"), "{error}");
    Ok(())
}

/// The launch has the formats that the options name, and INT8 where nothing is said.
#[test]
fn the_launch_runs_what_the_options_say() -> Result<()> {
    let fixture = Fixture::new(testing::expert_code_4bpw, &["--peers", SPARKS, "--kda-state", "bf16", "--mla-kv-cache", "i8"])?;
    let planned = fixture.planned()?;
    assert_eq!((planned.launch.kda_state.label(), planned.launch.kv_cache.to_string().as_str()), ("bf16", "i8"));
    assert_eq!(planned.inputs.kda_state.label(), "bf16");
    for (phase, Decode { core, routed }) in planned.launch.activations().unwrap() { assert!(core.is_int8() && routed.is_int8(), "{phase}"); }
    let exact = Fixture::new(testing::expert_code_4bpw, &["--peers", SPARKS, "--exl3-decode", "core:exact,rtx:int8"])?.planned()?;
    let [_, (_, decode)] = exact.launch.activations().unwrap();
    assert!(!decode.core.is_int8() && decode.routed.is_int8());
    Ok(())
}

/// The first launch this server starts: the 2 bpw package with every expert layer on two cards. Its plan has nothing for
/// Sparks, and a budget for the experts of each card.
#[test]
fn the_launch_without_sparks_has_every_layer_and_a_budget_on_the_cards() -> Result<()> {
    let planned = Fixture::new(testing::expert_code_2bpw, &["--rtx-expert-layers", "all"])?.planned()?;
    assert_eq!((planned.launch.bank.sparks(), planned.on_cards(), planned.on_sparks()), (0, (4..72).collect(), Vec::new()));
    assert!(planned.admit_sparks(&[])?.is_none());
    let budgets = budget::available(&planned.admitted.solved, "rtx", 2)?;
    assert!(budgets.len() == 2 && budgets.iter().all(|&bytes| bytes > 0 && bytes <= 96 << 30), "{budgets:?}");
    let error = budget::available(&planned.admitted.solved, "rtx", 3).unwrap_err();
    assert!(error.to_string().contains("no budget rtx2"), "{error:#}");
    Ok(())
}

/// What no layout has is refused without the library: the path of these launches names none. So is a launch whose
/// Sparks nobody has measured. Peers of a launch with every layer on the cards hold nothing and stop nothing.
#[test]
fn what_needs_no_card_is_refused_before_the_library_is_loaded() -> Result<()> {
    let refusal = |flags: &[&str]| Ok::<_, anyhow::Error>(format!("{:#}", with_runtime(&Fixture::new(testing::expert_code_2bpw, flags)?.args, |_| Ok(())).unwrap_err()));
    let three = "192.0.2.1:19441,192.0.2.2:19441,192.0.2.3:19441";
    let nine = (1..=9).map(|i| format!("192.0.2.{i}:19441")).collect::<Vec<_>>().join(",");
    for (peers, message) in [(&nine as &str, "9"), (three, "needs the memory of every Spark"), (SPARKS, "needs the memory of every Spark")] {
        let error = refusal(&["--peers", peers])?;
        assert!(error.contains(message) && !error.contains("/n.so"), "{peers}: {error}");
    }
    for peers in [SPARKS, three] {
        let error = refusal(&["--rtx-expert-layers", "all", "--peers", peers])?;
        assert!(error.contains("/n.so") && !error.contains("Sparks"), "{error}");
    }
    Ok(())
}

/// A cache of no entries is no cache: no marks on the cards, no slots for them, and no main memory for copies.
#[test]
fn a_launch_without_prefix_cache_is_planned_without_marks_and_host_memory() -> Result<()> {
    let fixture = Fixture::new(testing::expert_code_2bpw, &["--rtx-expert-layers", "all", "--prefix-cache-entries", "0"])?;
    let planned = fixture.planned()?;
    let sizes = planned.sizes()?;
    assert_eq!((sizes.marks, sizes.host_bytes, planned.inputs.mark_slots, planned.inputs.host_prefix.quota_bytes), (0, 0, 0, 0));
    for states in &planned.inputs.states { assert_eq!(states.marks_bytes()?, 0); }
    assert_eq!((charged(&planned, ".marks"), charged(&planned, "host.prefix."), charged(&planned, "prefix")), (0, 0, 0));
    assert_eq!(planned.prefix(&fixture.args.prefix).host_cache_bytes, HostBudget::Bytes(0));
    Ok(())
}

/// Every option that the start settles is in the server's report with the value of the plan, the snapshots of the prefix
/// cache included.
#[test]
fn the_report_has_the_values_of_the_plan() -> Result<()> {
    use crate::shared::bench_seam::assert_resolved_args_seam;
    let all = &["--rtx-expert-layers", "all"][..];
    for (flags, entries, graphs) in [(&[][..], cuteafd_core::concurrency::prefix_entries(4).to_string(), "false"),
        (&["--prefix-cache-entries", "7", "--decode-graphs", "auto"], "7".into(), "true"), (&["--prefix-cache-entries", "0"], "0".into(), "false")] {
        let fixture = Fixture::new(testing::expert_code_2bpw, &[all, flags].concat())?;
        let planned = fixture.planned()?;
        let report = || -> Result<()> {
            fixture.args.clone().check()?;
            planned.publish(&fixture.args);
            Ok(())
        };
        assert_resolved_args_seam::<super::super::serve::ServeArgs, _>("ling33", &[], report)?;
        let ((), facts) = cuteafd_bench::context::capture_resolved(|| report().unwrap());
        let mut context = cuteafd_bench::context::ServerContext::default();
        facts.apply(&mut context);
        let pool = planned.admitted.placement.pool_tokens.to_string();
        for (name, value) in [("prefix-cache-entries", entries.as_str()), ("decode-graphs", graphs), ("pool-tokens", &pool), ("exl3-decode", "int8"),
            ("mla-kv-cache", "fp8"), ("kda-state", "fp32"), ("max-context-tokens", "131072"), ("decode-rows", "64"), ("rtx-expert-layers", "68")] {
            let found = context.settings.iter().find(|setting| setting.name == name).and_then(|setting| setting.value.as_deref());
            ensure!(found == Some(value), "{flags:?} {name}: {found:?}, not {value}");
        }
    }
    Ok(())
}

#[test]
fn the_still_tower_follows_the_admitted_device() -> Result<()> {
    use cuteafd_loader_plan::plan::encoder::EncoderKind;
    for cards in [1, 2] {
        for (mode, expected) in [("rtx:0", EncoderKind::Rtx { gpu: 0 }), ("auto", EncoderKind::Spark { rank: 0 })] {
            let mut fixture = Fixture::on(cards, testing::expert_code_2bpw, &["--peers", SPARKS, "--vision", mode, "--rtx-expert-layers", "0"])?;
            fixture.args.media.media_cache_bytes = Some(1 << 20);
            let planned = fixture.planned()?;
            assert!(charged(&planned, "ling33.vision.") > 0);
            let tower = planned.inputs.vision.as_ref().context("no still tower")?;
            let placement = tower.admitted(&planned.admitted.solved).context("no tower placement")?;
            assert_eq!(placement.kind, expected);
            let allocations = &planned.admitted.solved.facts.allocations;
            let external = allocations.iter().filter(|a| a.id.starts_with(tower.weights.id())).collect::<Vec<_>>();
            assert!(external.iter().any(|a| a.view.is_some()));
            assert!(external.iter().any(|a| a.id.ends_with(".scratch")));
            assert!(external.iter().any(|a| a.id.contains(".media.")));
            for owner in external {
                assert!(owners::is_external(owner), "missing tower receipt for {}", owner.id);
            }
            assert_eq!(placement.admitted_bytes(), (tower.weights.bytes() + tower.scratch.bytes()) as u64);
        }
    }
    Ok(())
}

/// `#1623` R2 Finding 2: exercises real Ling-3.3 `Planned::solve` (`Fixture::planned_on`) with
/// (a) small remaining Spark capacity (proving finalized Spark capacity governs BOTH admitted
/// `host.prefix.*` bytes/chunks and `planned.inputs.kv_tier_host`, strictly smaller than presolve)
/// and (b) non-default CLI `--prefix-cache-min-tokens 8192` under both `host-ddr5` and `spark`.
#[test]
fn ling33_planned_solve_finalizes_small_spark_capacity_and_cli_min_tokens_8192() -> Result<()> {
    use cuteafd_core::prefix::KvTierPlanMode;

    let sorted_plan_chunks = |plan: &cuteafd_core::prefix::KvTierHostVaultPlan| -> Vec<u64> {
        let mut chunks = plan.pinned_chunk_sizes();
        chunks.sort_unstable();
        chunks
    };

    let solved_prefix_chunks = |planned: &Planned| -> Vec<u64> {
        let mut chunks: Vec<u64> = planned
            .admitted
            .solved
            .facts
            .allocations
            .iter()
            .filter(|a| {
                a.view.is_none()
                    && a.location == Location::PINNED
                    && a.id.starts_with("host.prefix.")
            })
            .map(|a| a.bytes)
            .collect();
        chunks.sort_unstable();
        chunks
    };

    // 1. Small remaining Spark capacity under KV_TIER=spark: probe baseline Spark usage, then
    //    tighten Spark RAM so only ~512 MiB/rank remains for Spark KV-tier vaults.
    let probe_fixture = Fixture::on(
        2,
        testing::expert_code_4bpw,
        &[
            "--peers", SPARKS,
            "--vision", "off",
            "--rtx-expert-layers", "34",
            "--kv-tier", "spark",
            "--host-cache-bytes", "auto",
            "--prefix-cache-entries", "64",
            "--prefix-cache-min-tokens", "64",
        ],
    )?;
    let probe = probe_fixture.planned()?;
    let probe_kv = probe.spark_kv_plan.as_ref().context("probe SparkKvTierPlan")?;
    let probe_leftover = probe_kv.spark_plan.per_rank_accounting.total_bytes()
        + probe_kv.spark_plan.per_rank_remaining_bytes[0];
    let tight_spark = (115 << 30) - probe_leftover + (64u64 << 20);
    let tight_machine = Machine {
        sparks: vec![tight_spark; probe_fixture.args.onboard(68).1],
        ..machine(&probe_fixture.args)
    };
    let tight = probe_fixture.planned_on(tight_machine)?;
    let spark_plan = tight.spark_kv_plan.as_ref().context("tight SparkKvTierPlan")?;
    let final_host = tight.inputs.kv_tier_host.context("finalized kv_tier_host")?;
    let presolve_host = cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_presolve(
        KvTierPlanMode::Spark,
        tight.inputs.raw_host_quota_bytes,
        false,
        &vec![tight_spark; probe_fixture.args.onboard(68).1],
        None,
        tight.inputs.host_geometry,
        tight.inputs.prefix_entries,
        tight.inputs.prefix_min_tokens,
    )?;
    let expected_final = tight
        .inputs
        .exact_kv_tier_host_plan(KvTierPlanMode::Spark, false, spark_plan.runtime_capacity_units()?)?
        .context("expected finalized host plan")?;
    assert_eq!(final_host, expected_final);
    assert!(
        final_host.total_pinned_bytes < presolve_host.total_pinned_bytes,
        "Ling-3.3 small remaining Spark capacity must shrink admitted host mark vault ({} vs presolve {})",
        final_host.total_pinned_bytes,
        presolve_host.total_pinned_bytes
    );
    let chunks = solved_prefix_chunks(&tight);
    assert_eq!(chunks, sorted_plan_chunks(&final_host));
    assert_eq!(chunks.iter().sum::<u64>(), final_host.total_pinned_bytes);

    // 2. Non-default CLI `--prefix-cache-min-tokens 8192` under both HostDdr5 and Spark.
    let ddr5_64 = Fixture::on(
        2,
        testing::expert_code_2bpw,
        &[
            "--rtx-expert-layers", "all",
            "--vision", "off",
            "--kv-tier", "host-ddr5",
            "--host-cache-bytes", "8GiB",
            "--prefix-cache-entries", "64",
            "--prefix-cache-min-tokens", "64",
        ],
    )?
    .planned()?;
    let ddr5_8192 = Fixture::on(
        2,
        testing::expert_code_2bpw,
        &[
            "--rtx-expert-layers", "all",
            "--vision", "off",
            "--kv-tier", "host-ddr5",
            "--host-cache-bytes", "8GiB",
            "--prefix-cache-entries", "64",
            "--prefix-cache-min-tokens", "8192",
        ],
    )?
    .planned()?;
    let plan_64 = ddr5_64.inputs.kv_tier_host.context("ddr5 64 plan")?;
    let plan_8192 = ddr5_8192.inputs.kv_tier_host.context("ddr5 8192 plan")?;
    assert_eq!(ddr5_8192.inputs.prefix_min_tokens, Some(8192));
    assert!(plan_8192.mark_slots() <= plan_64.mark_slots());
    assert_eq!(
        Some(plan_8192),
        ddr5_8192.inputs.exact_kv_tier_host_plan(KvTierPlanMode::HostDdr5, true, 0)?
    );
    assert_eq!(solved_prefix_chunks(&ddr5_8192), sorted_plan_chunks(&plan_8192));

    let spark_64_fixture = Fixture::on(
        2,
        testing::expert_code_4bpw,
        &[
            "--peers", SPARKS,
            "--vision", "off",
            "--rtx-expert-layers", "34",
            "--kv-tier", "spark",
            "--host-cache-bytes", "8GiB",
            "--prefix-cache-entries", "64",
            "--prefix-cache-min-tokens", "64",
        ],
    )?;
    let spark_64 = spark_64_fixture.planned_on(Machine {
        sparks: vec![tight_spark; spark_64_fixture.args.onboard(68).1],
        ..machine(&spark_64_fixture.args)
    })?;
    let spark_8192_fixture = Fixture::on(
        2,
        testing::expert_code_4bpw,
        &[
            "--peers", SPARKS,
            "--vision", "off",
            "--rtx-expert-layers", "34",
            "--kv-tier", "spark",
            "--host-cache-bytes", "8GiB",
            "--prefix-cache-entries", "64",
            "--prefix-cache-min-tokens", "8192",
        ],
    )?;
    let spark_8192 = spark_8192_fixture.planned_on(Machine {
        sparks: vec![tight_spark; spark_8192_fixture.args.onboard(68).1],
        ..machine(&spark_8192_fixture.args)
    })?;
    let sp_64 = spark_64.inputs.kv_tier_host.context("spark 64 plan")?;
    let sp_8192 = spark_8192.inputs.kv_tier_host.context("spark 8192 plan")?;
    let sp_plan = spark_8192.spark_kv_plan.as_ref().context("spark 8192 kv plan")?;
    assert_eq!(spark_8192.inputs.prefix_min_tokens, Some(8192));
    assert!(sp_8192.effective_tokens_per_mark > sp_64.effective_tokens_per_mark);
    assert!(sp_8192.mark_slots() < sp_64.mark_slots());
    assert_eq!(
        Some(sp_8192),
        spark_8192.inputs.exact_kv_tier_host_plan(
            KvTierPlanMode::Spark,
            true,
            sp_plan.runtime_capacity_units()?,
        )?
    );
    assert_eq!(solved_prefix_chunks(&spark_8192), sorted_plan_chunks(&sp_8192));
    Ok(())
}

/// #1623 R3 regression (ling33 audit): `ling33::admission::finalize_kv_tier_host_with_readmit`
/// MUST accept convergence on the 3rd (final) update and bail after 3 updates without a wasted 4th
/// re-admit.
#[test]
fn ling33_kv_tier_refinement_converges_on_third_update_and_bails_without_fourth_readmit() -> Result<()> {
    use cuteafd_core::prefix::KvTierPlanMode;
    use cuteafd_loader_ling33::families::ling33::admission;

    let fixture = Fixture::on(
        2,
        testing::expert_code_4bpw,
        &[
            "--peers", SPARKS,
            "--vision", "off",
            "--rtx-expert-layers", "34",
            "--kv-tier", "spark",
            "--host-cache-bytes", "auto",
            "--prefix-cache-entries", "64",
            "--prefix-cache-min-tokens", "64",
        ],
    )?;
    let sparks = fixture.args.onboard(68).1;
    let probe = fixture.planned_on(Machine {
        sparks: vec![120 << 30; sparks],
        ..machine(&fixture.args)
    })?;
    let probe_kv = probe.spark_kv_plan.as_ref().context("probe spark kv plan")?;
    let probe_leftover = probe_kv.spark_plan.per_rank_accounting.total_bytes()
        + probe_kv.spark_plan.per_rank_remaining_bytes[0];
    let spark_base = (120u64 << 30) - probe_leftover;

    let caps = [
        spark_base + (512u64 << 20),
        spark_base + (256u64 << 20),
        spark_base + (128u64 << 20),
        spark_base + (64u64 << 20),
    ];
    let mut states = Vec::new();
    let mut exacts = Vec::new();
    for cap in caps {
        let p = fixture.planned_on(Machine {
            sparks: vec![cap; sparks],
            ..machine(&fixture.args)
        })?;
        let comps = p.inputs.spark_kv_components()?;
        let kv = cuteafd_loader_plan::plan::layout::plan_spark_kv_tier_for_solved(
            &p.admitted.solved,
            p.inputs.sparks,
            p.inputs.host_geometry.unit_rows as u16,
            &comps,
            None,
        )?;
        let exact = p.inputs.exact_kv_tier_host_plan(
            KvTierPlanMode::Spark,
            false,
            kv.runtime_capacity_units()?,
        )?;
        states.push(p);
        exacts.push(exact);
    }
    for i in 0..exacts.len() {
        for j in (i + 1)..exacts.len() {
            assert_ne!(exacts[i], exacts[j], "Ling-3.3 states {i} and {j} must differ");
        }
    }

    // Converges on 3rd update:
    let mut init_in = states[1].inputs.clone();
    init_in.kv_tier_host = exacts[0];
    let mut calls = 0usize;
    let (final_in, _, _, kv_plan) = admission::finalize_kv_tier_host_with_readmit(
        init_in,
        states[1].admitted.clone(),
        (),
        KvTierPlanMode::Spark,
        false,
        None,
        |refined| {
            calls += 1;
            let next_adm = match calls {
                1 => states[2].admitted.clone(),
                2 => states[3].admitted.clone(),
                3 => states[3].admitted.clone(),
                n => panic!("unexpected extra readmit call #{n}"),
            };
            Ok((refined, next_adm, ()))
        },
    )?;
    assert_eq!(calls, 3);
    assert_eq!(final_in.kv_tier_host, exacts[3]);
    assert!(kv_plan.is_some());

    // Fails after 3 updates without a 4th readmit:
    let mut fail_in = states[1].inputs.clone();
    fail_in.kv_tier_host = exacts[0];
    let mut fail_calls = 0usize;
    let err = admission::finalize_kv_tier_host_with_readmit(
        fail_in,
        states[1].admitted.clone(),
        (),
        KvTierPlanMode::Spark,
        false,
        None,
        |refined| {
            fail_calls += 1;
            let next_adm = match fail_calls {
                1 => states[2].admitted.clone(),
                2 => states[3].admitted.clone(),
                3 => states[0].admitted.clone(),
                n => panic!("must not execute wasted 4th readmit (call #{n})"),
            };
            Ok((refined, next_adm, ()))
        },
    )
    .expect_err("non-converging Ling-3.3 refinement must fail");
    assert_eq!(fail_calls, 3);
    assert!(format!("{err:#}").contains("failed to converge within 3 refinement passes"));
    Ok(())
}
