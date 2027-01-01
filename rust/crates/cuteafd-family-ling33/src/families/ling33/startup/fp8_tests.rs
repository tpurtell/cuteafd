//! A start from the vendor's FP8 checkpoint, as far as it runs without a card.
use super::{tests::{machine, registered, Line, SPARKS}, *};
use crate::families::ling33::experts::fp8::tests::install;
use crate::shared::experts::rtx::push::ring_bytes;
use clap::Parser;
use cuteafd_loader_ling33::families::ling33::testing;
use cuteafd_loader_placement::{placement::planner::{Location, Phase}, plan::checkpoint::CoreView};
use rustix::fs::{setxattr, XattrFlags};
use std::{collections::{BTreeMap, BTreeSet}, path::{Path, PathBuf}};

fn peers(sparks: usize) -> (String, Vec<SocketAddr>) {
    let peers = (1..=sparks).map(|n| SocketAddr::from(([192, 0, 2, n as u8], 19441))).collect::<Vec<_>>();
    (peers.iter().map(ToString::to_string).collect::<Vec<_>>().join(","), peers)
}

/// One generated snapshot directory reused across multiple `(cards, sparks, flags)` plans inside a
/// test so 211,321-tensor FP8 and 70,000-record FITQ2 fixtures are not written from scratch per case.
struct SharedFixture {
    dir: tempfile::TempDir,
    programs: PathBuf,
}

impl SharedFixture {
    fn official() -> Result<Self> {
        let dir = tempfile::tempdir()?;
        let programs = testing::write_official_planner_inputs(dir.path());
        Ok(Self { dir, programs })
    }

    fn fitq_4bpw() -> Result<Self> {
        let dir = tempfile::tempdir()?;
        let programs = testing::write_planner_inputs(dir.path(), testing::dense_code_4bpw, testing::expert_code_4bpw);
        Ok(Self { dir, programs })
    }

    fn args_with_manifest(&self, manifest: &Path, cards: usize, flags: &[&str]) -> Result<EngineArgs> {
        let (snapshot, programs) = (self.dir.path().display().to_string(), manifest.display().to_string());
        let line = ["serve-ling33", "--snapshot", &snapshot, "--native-lib", "/n.so", "--manifest", &programs,
            "--max-context-tokens", "131072", "--max-sequences", "4", "--media-cache-bytes", "0"];
        let second: &[&str] = if cards == 2 { &["--split-device", "1"] } else { &[] };
        let mut args = Line::try_parse_from(line.iter().chain(second).chain(flags))?.args;
        args.check()?;
        Ok(args)
    }

    fn args(&self, cards: usize, flags: &[&str]) -> Result<EngineArgs> {
        self.args_with_manifest(&self.programs, cards, flags)
    }

    /// Write a copy of `PROGRAMS.json` with the drafter entries appended beside the same `fp8/` / `exl3/` packages.
    fn drafter_manifest(&self, kv_cache: cuteafd_core::MlaKvLayout) -> Result<PathBuf> {
        let mut list: serde_json::Value = serde_json::from_slice(&std::fs::read(&self.programs)?)?;
        list["programs"].as_array_mut().context("programs")?.extend(cuteafd_ffi::ling33_draft::manifest_entries(kv_cache, 4096)?);
        let path = self.programs.with_file_name("PROGRAMS.drafter.json");
        std::fs::write(&path, serde_json::to_vec(&list)?)?;
        Ok(path)
    }

    fn opened(&self) -> Result<OpenedView> {
        let view = CheckpointView::select(self.dir.path(), CoreView::Original)?;
        let checkpoint = Checkpoint::open_view(&view)?;
        let catalog = Arc::new(Catalog::of(&checkpoint)?);
        let fp8_tensors = (catalog.format == cuteafd_loader_ling33::families::ling33::catalog::Format::Fp8)
            .then(|| cuteafd_loader_placement::formats::fp8_experts::Fp8ExpertTensors::read_with_checkpoint(
                cuteafd_loader_ling33::families::ling33::routed_fp8::shape(&catalog.cfg),
                &checkpoint,
            ))
            .transpose()?;
        Ok(OpenedView { view, checkpoint, catalog, fp8_tensors })
    }

    fn in_sparknest(&self, complete: bool) -> Result<()> {
        setxattr(self.dir.path(), "user.sparknest.cluster", br#"{"me":"test"}"#, XattrFlags::empty())?;
        let shard = ["model.safetensors", "model-00001-of-00001.safetensors"]
            .map(|name| self.dir.path().join(name))
            .into_iter()
            .find(|shard| shard.exists());
        if complete {
            setxattr(shard.context("no shard")?, "user.sparknest.hosts", br#"["test"]"#, XattrFlags::empty())?;
        }
        Ok(())
    }
}

struct OpenedView {
    view: CheckpointView,
    checkpoint: Checkpoint,
    catalog: Arc<Catalog>,
    fp8_tensors: Option<cuteafd_loader_placement::formats::fp8_experts::Fp8ExpertTensors>,
}

fn plan_opened(args: &EngineArgs, opened: &OpenedView, on: Machine) -> Result<Planned> {
    let sms = vec![188; args.devices().len()];
    let (launch, prefill) = open_with_opened(
        args,
        &opened.view,
        Some(&opened.checkpoint),
        opened.fp8_tensors.as_ref(),
        Arc::clone(&opened.catalog),
        &sms,
    )?;
    Planned::solve_with_checkpoint(
        args,
        launch,
        prefill,
        on,
        SparkReplyFormats::default(),
        Some(&opened.checkpoint),
        opened.fp8_tensors.as_ref(),
    )
}

/// The layouts that hold the checkpoint: the cards bind what the plan gave them, and every Spark is asked for the weights the
/// plan charged it and may allocate no more than that beside them. No Spark package is installed here.
#[test]
fn the_fp8_checkpoint_is_planned_checked_and_admitted() -> Result<()> {
    let shared = SharedFixture::official()?;
    let opened = shared.opened()?;
    let _modules_2 = install(shared.programs.parent().context("programs")?, &opened.catalog.cfg, 2)?;
    let _modules_1 = install(shared.programs.parent().context("programs")?, &opened.catalog.cfg, 1)?;
    for (cards, sparks, held) in [(2, 4, 19), (1, 5, 8), (1, 6, 8)] {
        let case = format!("{cards} cards and {sparks} Sparks");
        let (list, peers) = peers(sparks);
        let args = shared.args(cards, &["--peers", &list])?;
        let planned = plan_opened(&args, &opened, machine(&args)).with_context(|| case.clone())?;
        let launch = &planned.launch;
        assert!(launch.bank.fp8().is_some() && planned.transfer.is_none(), "{case}");
        assert_eq!(planned.on_cards(), (4..4 + held).collect::<Vec<_>>(), "{case}");
        planned.publish(&args);

        let ids = (0..cards as i32).collect::<Vec<_>>();
        let budgets = budget::available(&planned.admitted.solved, "rtx", cards)?;
        let Checked::Fp8(Some(checked)) = experts::check(&opened.view, &launch.catalog.cfg, &launch.bank, &planned.on_cards(), &ids, &budgets)? else {
            panic!("{case}: the FP8 experts were checked as something else");
        };
        assert_eq!((checked.layers, checked.budgets), (planned.on_cards(), budgets), "{case}");

        // On every card the plan's arena and workspace are what the experts take, to the byte.
        let counted = &planned.inputs.card_experts;
        let exact = counted.arenas.iter().map(|arenas| arenas[held - 1].bytes() + counted.workspace[held - 1].iter().sum::<u64>() as usize).collect::<Vec<_>>();
        experts::check(&opened.view, &launch.catalog.cfg, &launch.bank, &planned.on_cards(), &ids, &exact).with_context(|| case.clone())?;
        for card in 0..cards {
            let mut short = exact.clone();
            short[card] -= 1;
            let error = experts::check(&opened.view, &launch.catalog.cfg, &launch.bank, &planned.on_cards(), &ids, &short).err().context("a byte too few")?.to_string();
            assert!(error.contains(&format!("take {} bytes on card {card}, and the plan has {}", exact[card], short[card])), "{case}: {error}");
        }

        let admission = planned.admit_sparks(&peers)?.context("no admission")?;
        assert!(admission.execution_owners_are_upper_bounds(), "{case}");
        let charges = &launch.spark_charges()?[held];
        let owners = admission.execution_owners().context("no bounds")?;
        for (rank, assignment) in admission.assignments_for_test().iter().enumerate() {
            assert_eq!(assignment.slices.len(), 68 - held, "{case}, rank {rank}");
            // The plan's arena may pad what the Spark holds, never the other way round.
            assert!(assignment.resident_bytes <= charges[rank].experts && charges[rank].experts - assignment.resident_bytes < 1 << 20,
                "{case}, rank {rank}: {} for {}", assignment.resident_bytes, charges[rank].experts);
            // The exchange, the row indices, the reply prefixes and the rings come on top.
            let io = &assignment.io;
            assert_eq!(owners[rank].total().context("overflow")? + io.host_exchange + io.row_indices + io.mapped_rings + io.endpoint_staging,
                charges[rank].owners, "{case}, rank {rank}");
        }
        let error = planned.admit_sparks(&peers[..sparks - 1]).err().context("admitted with a Spark missing")?.to_string();
        assert!(error.contains("Sparks and"), "{error}");
    }
    Ok(())
}

/// A SparkNest snapshot is pushed: the same placement, with the receivers charged in place of the readers. Every byte that the
/// group sends has a place in what the plan charged, on the cards and on Sparks whose slices rotate with the layer.
#[test]
fn a_pushed_fp8_checkpoint_keeps_its_placement() -> Result<()> {
    use crate::shared::{experts::{layer::ExpertLayer, rtx::push::{CoordinatorExperts, CoordinatorPush, WholeOwner}}, memory::push_fp8::{self, RankPlan}};
    use cuteafd_loader_ling33::families::ling33::routed_fp8::SLICING;
    use cuteafd_transport::worker_selection::push::Offer;
    let shared = SharedFixture::official()?;
    let opened = shared.opened()?;
    let cases = [(2usize, 4usize, "off"), (2, 4, "rtx"), (1, 5, "off")];
    let mounted_plans: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = cases.iter().map(|&(cards, sparks, vision)| {
            let shared = &shared;
            let opened = &opened;
            scope.spawn(move || -> Result<_> {
                let case = format!("{cards} cards, {sparks} Sparks, vision {vision}");
                let (list, peers) = peers(sparks);
                let args = shared.args(cards, &["--peers", &list, "--vision", vision])?;
                let mounted = plan_opened(&args, opened, machine(&args)).with_context(|| case.clone())?;
                Ok((args, peers, mounted))
            })
        }).collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect::<Result<Vec<_>>>()
    })?;

    shared.in_sparknest(true)?;
    // xattr changes only push-policy detection on `view.snapshot()`, not checkpoint metadata or headers.
    let catalog = cuteafd_loader_plan::plan::expert_catalog::expert_catalog_from_checkpoint_with_families(
        &opened.checkpoint,
        &Ok(()),
        cuteafd_loader_ling33::FAMILIES,
    )?;
    let fp8_tensors = catalog.fp8().context("no FP8 experts")?;
    let header_tensors = opened.checkpoint.tensors.iter()
        .filter(|tensor| tensor.meta.name.contains(".mlp.experts."))
        .map(|tensor| (tensor.meta.byte_offset, (tensor.meta.byte_length, tensor.meta.name.as_str()))).collect::<BTreeMap<_, _>>();

    std::thread::scope(|scope| -> Result<()> {
        let handles: Vec<_> = cases.iter().zip(mounted_plans).map(|(&(cards, sparks, vision), (args, peers, mounted))| {
            let shared = &shared;
            let opened = &opened;
            let catalog = &catalog;
            let header_tensors = &header_tensors;
            scope.spawn(move || -> Result<()> {
                let _ = shared;
                let case = format!("{cards} cards, {sparks} Sparks, vision {vision}");
                let pushed = plan_opened(&args, opened, machine(&args)).with_context(|| case.clone())?;
                assert_eq!(matches!(pushed.transfer, Some(Transfer::Pair(_))), cards == 2, "{case}");
                assert_eq!(pushed.admitted.solved.decisions, mounted.admitted.solved.decisions, "{case}");
                assert_eq!(pushed.admitted.solved.pool_tokens, mounted.admitted.solved.pool_tokens, "{case}");
                assert!(pushed.inputs.weight_load.iter().all(|owner| owner.id.starts_with("ling33.push.")), "{case}");
                assert!((0..cards).all(|rank| pushed.admitted.solved.facts.allocations.iter().any(|owner| owner.id.starts_with(&format!("ling33.push.{rank}.routed_tables.")))), "{case}");
                let admission = pushed.admit_sparks(&peers)?.context("no admission")?;
                assert!(admission.pushes(), "{case}");
                if vision != "off" { return Ok(()); }

                // The group as its driver plans it, with the offers that the workers make.
                let (on_cards, on_sparks) = (pushed.on_cards(), pushed.on_sparks());
                let layers = on_sparks.iter().map(|&layer| (layer, SLICING)).collect::<Vec<_>>();
                let mut offers = Vec::new();
                for (rank, assignment) in admission.assignments_for_test().iter().enumerate() {
                    let plan = RankPlan::from_tensors(fp8_tensors, &layers, sparks, rank, usize::try_from(assignment.resident_bytes)?)?;
                    offers.push(Offer { rank, host: format!("spark{rank}"), arena_bytes: plan.layout.logical_bytes() as u64, placement: plan.placement });
                }
                let owners = (0..cards).map(|rank| WholeOwner { rank, budget: pushed.inputs.card_experts.arenas[rank][on_cards.len() - 1].bytes(),
                    selections: on_cards.iter().map(|&layer| if cards == 1 { ExpertLayer::BackboneFull { layer } } else { ExpertLayer::BackboneTp2 { layer, rank } })
                        .collect() }).collect::<Vec<_>>();
                for owner in &owners { offers.push(Offer { rank: sparks + owner.rank, host: "cards".into(), arena_bytes: owner.budget as u64, placement: Vec::new() }); }
                let (_push, _streams, ranks) = CoordinatorPush::prepare_view(&opened.view, Some(catalog), cards, Some(CoordinatorExperts::Native { owners }))?;
                let checked = push_fp8::checked_plan(opened.view.snapshot(), catalog, admission.assignments_for_test(), &offers, Some(&ranks))?;
                let mut arrive = vec![0u64; offers.len()];
                for entry in &checked.plan.entries {
                    let pattern = &checked.plan.patterns[entry.pattern as usize];
                    arrive[entry.rank as usize] += pattern.runs().len() as u64 * u64::from(pattern.run);
                }
                // Equal totals could hide a slice sent twice and another left out: every byte of every tensor goes to one rank, on the
                // side that holds its layer. Few cuts differ, and each is laid out once.
                let mut cuts = BTreeMap::<u64, Vec<(u64, u32)>>::new();
                for entry in &checked.plan.entries {
                    let (&start, (_, name)) = header_tensors.range(..=entry.src_base).next_back().context("not an expert's bytes")?;
                    let layer = name.split_once(".layers.").and_then(|(_, rest)| rest.split('.').next()).context("no layer")?.parse::<usize>()?;
                    assert_eq!(on_cards.contains(&layer), entry.rank as usize >= sparks, "{case}: {name} for rank {}", entry.rank);
                    cuts.entry(start).or_default().push((entry.src_base - start, entry.pattern));
                }
                assert!(cuts.len() == 68 * 512 * 6 && cuts.keys().eq(header_tensors.keys()), "{case}: {} tensors sent", cuts.len());
                let mut seen = BTreeSet::new();
                for (start, mut cut) in cuts {
                    let (bytes, name) = header_tensors[&start];
                    cut.sort_unstable();
                    if !seen.insert((bytes, cut.clone())) { continue; }
                    let mut runs = cut.iter().flat_map(|&(at, pattern)| {
                        let pattern = &checked.plan.patterns[pattern as usize];
                        pattern.runs().into_iter().map(move |(from, _)| (at + from, at + from + u64::from(pattern.run)))
                    }).collect::<Vec<_>>();
                    runs.sort_unstable();
                    assert!(runs[0].0 == 0 && runs.last().is_some_and(|run| run.1 == bytes) && runs.windows(2).all(|pair| pair[0].1 == pair[1].0), "{case}: {name}");
                }
                assert!(seen.len() < 200, "{case}: {} cuts", seen.len());

                let expert = 3 * (4096 * 1280 + 32 * 10 * 4) * 512u64;
                assert_eq!(arrive[..sparks].iter().sum::<u64>(), on_sparks.len() as u64 * expert, "{case}: every expert once on the Sparks");
                assert_eq!(arrive[sparks..].iter().sum::<u64>(), on_cards.len() as u64 * expert, "{case}: every expert once on the cards");
                Ok(())
            })
        }).collect();
        for h in handles { h.join().unwrap()?; }
        Ok(())
    })?;
    Ok(())
}

/// A Spark that receives a push has no reader. Its receiver is gone before it allocates what it serves with, so Sparks with
/// exactly the memory for serving take a push, and not a mounted start. The number of layers on the cards is given, or the plan would
/// move some there from Sparks that are too small.
#[test]
fn a_push_needs_no_memory_for_the_reader_of_the_mount() -> Result<()> {
    let shared = SharedFixture::official()?;
    let opened = shared.opened()?;
    let args = shared.args(2, &["--peers", &peers(4).0, "--rtx-expert-layers", "18"])?;
    let used = |planned: &Planned, phase: Phase| (0..4).map(|rank| {
        let id = format!("spark{rank}");
        planned.admitted.solved.phases.iter().find(|row| row.budget == id && row.phase == phase).map(|row| row.owned + row.opaque)
    }).collect::<Option<Vec<_>>>().context("no Spark in the plan");
    let mounted = plan_opened(&args, &opened, machine(&args))?;
    let serving = used(&mounted, Phase::Ready)?;
    assert!(used(&mounted, Phase::Load)?.iter().zip(&serving).all(|(load, serving)| load > serving));
    let machine = |short: u64| Machine { sparks: serving.iter().map(|bytes| bytes - short).collect(), ..machine(&args) };
    let refused = |short: u64| -> Result<()> {
        let error = format!("{:#}", plan_opened(&args, &opened, machine(short)).err().context("planned")?);
        ensure!(error.contains("Ling-3.3 does not fit") && error.contains("spark1 lacks"), "{error}");
        Ok(())
    };
    refused(0)?;

    shared.in_sparknest(true)?;
    let pushed = plan_opened(&args, &opened, machine(0))?;
    assert_eq!(pushed.admitted.solved.decisions, mounted.admitted.solved.decisions);
    assert_eq!((used(&pushed, Phase::Load)?, used(&pushed, Phase::Ready)?), (serving.clone(), serving.clone()));
    for charge in &pushed.inputs.spark_experts[pushed.on_cards().len()] {
        assert!(charge.load > ring_bytes()? as u64 && charge.load < charge.owners, "{charge:?}");
    }
    refused(1)
}

/// The vendor's checkpoint runs on 1 to 8 Sparks, also where a FITQ package has no programs. Past that the start ends before
/// a card is touched. Four Sparks of 115 GiB with one card hold it by push only, and from the mount the start says by name what lacks.
#[test]
fn a_layout_without_room_or_programs_is_refused_by_name() -> Result<()> {
    let shared = SharedFixture::official()?;
    let opened = shared.opened()?;
    let args9 = shared.args(2, &["--peers", &peers(9).0])?;
    let error = check_on_host(&args9, &opened.view, SparkReplyFormats::default()).err().context("nine Sparks")?.to_string();
    assert!(error.contains("0 to 8 Sparks, not on 9"), "{error}");

    let args4 = shared.args(1, &["--peers", &peers(4).0])?;
    let error = format!("{:#}", plan_opened(&args4, &opened, machine(&args4)).err().context("one card with four Sparks, from the mount")?);
    assert!(error.contains("Ling-3.3 does not fit") && error.contains("9 expert layers on the cards, spark"), "{error}");

    // The default drafter doesn't fit beside it, and the start names the way out (#1396). From the mount there is none.
    let drafter = tempfile::tempdir()?;
    crate::families::ling33::draft::tests::snapshot(drafter.path())?;
    let draft_path = drafter.path().display().to_string();
    let draft_manifest = shared.drafter_manifest(args4.draft_kv_cache)?;
    let args4_draft = shared.args_with_manifest(&draft_manifest, 1, &["--peers", &peers(4).0, "--draft", &draft_path])?;
    let error = format!("{:#}", plan_opened(&args4_draft, &opened, machine(&args4_draft)).err().context("one card with four Sparks and the drafter")?);
    assert!(error.contains("Ling-3.3 does not fit") && !error.contains("SPECULATOR"), "{error}");

    // What is missing is the reader's memory, which a push doesn't take.
    shared.in_sparknest(true)?;
    assert_eq!(plan_opened(&args4, &opened, machine(&args4))?.on_cards().len(), 9);
    let more = Machine { sparks: vec![120 << 30; 4], ..machine(&args4) };
    assert!(plan_opened(&args4, &opened, more)?.launch.bank.fp8().is_some());
    let error = format!("{:#}", plan_opened(&args4_draft, &opened, machine(&args4_draft)).err().context("one card with four Sparks and the drafter")?);
    assert!(error.contains("Ling-3.3 does not fit") && error.contains("It fits without the drafter: SPECULATOR=off serves without it."), "{error}");
    Ok(())
}

/// The options that choose the arithmetic of a FITQ package have nothing to choose here.
#[test]
fn fitq_options_are_refused_for_the_fp8_checkpoint() -> Result<()> {
    let shared = SharedFixture::official()?;
    let opened = shared.opened()?;
    let list = peers(4).0;
    for flags in [["--exl3-prefill", "int8"], ["--exl3-decode", "int8"]] {
        let args = shared.args(2, &[&["--peers", &list][..], &flags].concat())?;
        let error = format!("{:#}", plan_opened(&args, &opened, machine(&args)).err().with_context(|| format!("{flags:?} was taken"))?);
        assert!(error.contains("no EXL3 experts") || error.contains("non-EXL3 checkpoint"), "{flags:?}: {error}");
    }
    Ok(())
}

/// The drafter beside the vendor's checkpoint: the same bytes on its home card as beside a FITQ package, so fewer expert
/// layers fit there and the Sparks hold more, mounted and pushed. What the plan leaves on the cards passes the check
/// before the start loads anything.
#[test]
fn the_vendors_checkpoint_is_planned_with_a_drafter() -> Result<()> {
    registered();
    let dir = tempfile::tempdir()?;
    crate::families::ling33::draft::tests::snapshot(dir.path())?;
    let draft = dir.path().display().to_string();
    let on_home = |planned: &Planned| planned.admitted.solved.facts.allocations.iter()
        .filter(|owner| owner.view.is_none() && ["ling33.draft.", "ling33/draft/"].iter().any(|name| owner.id.starts_with(name)) && owner.location == Location::coordinator(planned.launch.shape.gpus as u8 - 1))
        .map(|owner| owner.bytes).sum::<u64>();

    // Build and open one official FP8 snapshot (211k tensors) and one FITQ 4bpw snapshot (70k records)
    // concurrently and reuse their immutable Checkpoint + Catalog + Fp8ExpertTensors across all cases.
    let ((official, official_opened), (fitq, fitq_opened)) = std::thread::scope(|scope| -> Result<_> {
        let off_h = scope.spawn(|| -> Result<_> {
            let s = SharedFixture::official()?;
            let o = s.opened()?;
            Ok((s, o))
        });
        let fitq_h = scope.spawn(|| -> Result<_> {
            let s = SharedFixture::fitq_4bpw()?;
            let o = s.opened()?;
            Ok((s, o))
        });
        Ok((off_h.join().unwrap()?, fitq_h.join().unwrap()?))
    })?;
    let sample_args = official.args(2, &["--peers", SPARKS, "--vision", "off", "--draft", &draft])?;
    let official_draft_manifest = official.drafter_manifest(sample_args.draft_kv_cache)?;
    let fitq_draft_manifest = fitq.drafter_manifest(sample_args.draft_kv_cache)?;

    // Plan the FITQ drafter baseline once per distinct card count (1 and 2).
    let fitq_bytes_by_cards: BTreeMap<usize, u64> = std::thread::scope(|scope| {
        let handles: Vec<_> = [1usize, 2].into_iter().map(|cards| {
            let fitq = &fitq;
            let fitq_opened = &fitq_opened;
            let fitq_draft_manifest = &fitq_draft_manifest;
            let draft = &draft;
            scope.spawn(move || -> Result<(usize, u64)> {
                let fitq_args = fitq.args_with_manifest(fitq_draft_manifest, cards, &["--peers", SPARKS, "--vision", "off", "--draft", draft])?;
                let planned = plan_opened(&fitq_args, fitq_opened, machine(&fitq_args))?;
                Ok((cards, on_home(&planned)))
            })
        }).collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect::<Result<BTreeMap<_, _>>>()
    })?;
    let _modules_2 = install(official_draft_manifest.parent().context("programs")?, &official_opened.catalog.cfg, 2)?;
    let _modules_1 = install(official_draft_manifest.parent().context("programs")?, &official_opened.catalog.cfg, 1)?;

    let cases = [(2usize, 4usize), (2, 6), (1, 5)];
    let check_phase = |pushed: bool| -> Result<()> {
        std::thread::scope(|scope| -> Result<()> {
            let handles: Vec<_> = cases.iter().map(|&(cards, sparks)| {
                let official = &official;
                let official_opened = &official_opened;
                let official_draft_manifest = &official_draft_manifest;
                let draft = &draft;
                let bytes = fitq_bytes_by_cards[&cards];
                scope.spawn(move || -> Result<()> {
                    let (list, _) = peers(sparks);
                    let flags = ["--peers", &list, "--vision", "off"];
                    let plain_args = official.args(cards, &flags)?;
                    let draft_args = official.args_with_manifest(official_draft_manifest, cards, &[&flags[..], &["--draft", draft]].concat())?;
                    let without = plan_opened(&plain_args, official_opened, machine(&plain_args))?;
                    let with = plan_opened(&draft_args, official_opened, machine(&draft_args))?;
                    assert_eq!((on_home(&without), on_home(&with), with.taps()), (0, bytes, &[56, 64, 72][..]), "{cards} cards and {sparks} Sparks");
                    assert!(bytes > 12 << 30 && with.on_cards().len() < without.on_cards().len() && !with.on_cards().is_empty(),
                        "{cards} cards and {sparks} Sparks: {} layers with the drafter, {} without", with.on_cards().len(), without.on_cards().len());
                    assert_eq!(with.transfer.is_some(), pushed);
                    let budgets = budget::available(&with.admitted.solved, "rtx", cards)?;
                    experts::check(&official_opened.view, &with.launch.catalog.cfg, &with.launch.bank, &with.on_cards(), &draft_args.devices(), &budgets)?;
                    Ok(())
                })
            }).collect();
            for h in handles { h.join().unwrap()?; }
            Ok(())
        })
    };
    check_phase(false)?;
    official.in_sparknest(true)?;
    check_phase(true)?;
    Ok(())
}
