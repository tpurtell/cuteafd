//! A start from the vendor's FP8 checkpoint, as far as it runs without a card.
use super::{tests::{machine, registered, Fixture, SPARKS}, *};
use crate::families::ling33::experts::fp8::tests::install;
use crate::shared::experts::rtx::push::ring_bytes;
use cuteafd_loader_ling33::families::ling33::testing;
use cuteafd_loader_placement::placement::planner::{Location, Phase};
use std::collections::{BTreeMap, BTreeSet};

fn peers(sparks: usize) -> (String, Vec<SocketAddr>) {
    let peers = (1..=sparks).map(|n| SocketAddr::from(([192, 0, 2, n as u8], 19441))).collect::<Vec<_>>();
    (peers.iter().map(ToString::to_string).collect::<Vec<_>>().join(","), peers)
}

/// The layouts that hold the checkpoint: the cards bind what the plan gave them, and every Spark is asked for the weights the
/// plan charged it and may allocate no more than that beside them. No Spark package is installed here.
#[test]
fn the_fp8_checkpoint_is_planned_checked_and_admitted() -> Result<()> {
    for (cards, sparks, held) in [(2, 4, 19), (1, 5, 8), (1, 6, 8)] {
        let case = format!("{cards} cards and {sparks} Sparks");
        let (list, peers) = peers(sparks);
        let fixture = Fixture::official(cards, &["--peers", &list])?;
        let view = fixture.view()?;
        let planned = fixture.planned().with_context(|| case.clone())?;
        let launch = &planned.launch;
        assert!(launch.bank.fp8().is_some() && planned.transfer.is_none(), "{case}");
        assert_eq!(planned.on_cards(), (4..4 + held).collect::<Vec<_>>(), "{case}");
        planned.publish(&fixture.args);

        let _modules = install(fixture.args.manifest.parent().context("programs")?, &launch.catalog.cfg, cards)?;
        let ids = (0..cards as i32).collect::<Vec<_>>();
        let budgets = budget::available(&planned.admitted.solved, "rtx", cards)?;
        let Checked::Fp8(Some(checked)) = experts::check(&view, &launch.catalog.cfg, &launch.bank, &planned.on_cards(), &ids, &budgets)? else {
            panic!("{case}: the FP8 experts were checked as something else");
        };
        assert_eq!((checked.layers, checked.budgets), (planned.on_cards(), budgets), "{case}");

        // On every card the plan's arena and workspace are what the experts take, to the byte.
        let counted = &planned.inputs.card_experts;
        let exact = counted.arenas.iter().map(|arenas| arenas[held - 1].bytes() + counted.workspace[held - 1].iter().sum::<u64>() as usize).collect::<Vec<_>>();
        experts::check(&view, &launch.catalog.cfg, &launch.bank, &planned.on_cards(), &ids, &exact).with_context(|| case.clone())?;
        for card in 0..cards {
            let mut short = exact.clone();
            short[card] -= 1;
            let error = experts::check(&view, &launch.catalog.cfg, &launch.bank, &planned.on_cards(), &ids, &short).err().context("a byte too few")?.to_string();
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
    for (cards, sparks, vision) in [(2, 4, "off"), (2, 4, "rtx"), (1, 5, "off")] {
        let case = format!("{cards} cards, {sparks} Sparks, vision {vision}");
        let (list, peers) = peers(sparks);
        let fixture = Fixture::official(cards, &["--peers", &list, "--vision", vision])?;
        let mounted = fixture.planned().with_context(|| case.clone())?;
        fixture.in_sparknest(true)?;
        let pushed = fixture.planned().with_context(|| case.clone())?;
        assert_eq!(matches!(pushed.transfer, Some(Transfer::Pair(_))), cards == 2, "{case}");
        assert_eq!(pushed.admitted.solved.decisions, mounted.admitted.solved.decisions, "{case}");
        assert_eq!(pushed.admitted.solved.pool_tokens, mounted.admitted.solved.pool_tokens, "{case}");
        assert!(pushed.inputs.weight_load.iter().all(|owner| owner.id.starts_with("ling33.push.")), "{case}");
        assert!((0..cards).all(|rank| pushed.admitted.solved.facts.allocations.iter().any(|owner| owner.id.starts_with(&format!("ling33.push.{rank}.routed_tables.")))), "{case}");
        let admission = pushed.admit_sparks(&peers)?.context("no admission")?;
        assert!(admission.pushes(), "{case}");
        if vision != "off" { continue; }

        // The group as its driver plans it, with the offers that the workers make.
        let view = fixture.view()?;
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(&view, cuteafd_loader_ling33::FAMILIES)?;
        let tensors = catalog.fp8().context("no FP8 experts")?;
        let (on_cards, on_sparks) = (pushed.on_cards(), pushed.on_sparks());
        let layers = on_sparks.iter().map(|&layer| (layer, SLICING)).collect::<Vec<_>>();
        let mut offers = Vec::new();
        for (rank, assignment) in admission.assignments_for_test().iter().enumerate() {
            let plan = RankPlan::from_tensors(tensors, &layers, sparks, rank, usize::try_from(assignment.resident_bytes)?)?;
            offers.push(Offer { rank, host: format!("spark{rank}"), arena_bytes: plan.layout.logical_bytes() as u64, placement: plan.placement });
        }
        let owners = (0..cards).map(|rank| WholeOwner { rank, budget: pushed.inputs.card_experts.arenas[rank][on_cards.len() - 1].bytes(),
            selections: on_cards.iter().map(|&layer| if cards == 1 { ExpertLayer::BackboneFull { layer } } else { ExpertLayer::BackboneTp2 { layer, rank } })
                .collect() }).collect::<Vec<_>>();
        for owner in &owners { offers.push(Offer { rank: sparks + owner.rank, host: "cards".into(), arena_bytes: owner.budget as u64, placement: Vec::new() }); }
        let (_push, _streams, ranks) = CoordinatorPush::prepare_view(&view, Some(&catalog), cards, Some(CoordinatorExperts::Native { owners }))?;
        let checked = push_fp8::checked_plan(view.snapshot(), &catalog, admission.assignments_for_test(), &offers, Some(&ranks))?;
        let mut arrive = vec![0u64; offers.len()];
        for entry in &checked.plan.entries {
            let pattern = &checked.plan.patterns[entry.pattern as usize];
            arrive[entry.rank as usize] += pattern.runs().len() as u64 * u64::from(pattern.run);
        }
        // Equal totals could hide a slice sent twice and another left out: every byte of every tensor goes to one rank, on the
        // side that holds its layer. Few cuts differ, and each is laid out once.
        let headers = Checkpoint::open_view_for_spark_role(&view, "experts", |name| name.contains(".mlp.experts."))?;
        let tensors = headers.tensors.iter()
            .map(|tensor| (tensor.meta.byte_offset, (tensor.meta.byte_length, tensor.meta.name.as_str()))).collect::<BTreeMap<_, _>>();
        let mut cuts = BTreeMap::<u64, Vec<(u64, u32)>>::new();
        for entry in &checked.plan.entries {
            let (&start, (_, name)) = tensors.range(..=entry.src_base).next_back().context("not an expert's bytes")?;
            let layer = name.split_once(".layers.").and_then(|(_, rest)| rest.split('.').next()).context("no layer")?.parse::<usize>()?;
            assert_eq!(on_cards.contains(&layer), entry.rank as usize >= sparks, "{case}: {name} for rank {}", entry.rank);
            cuts.entry(start).or_default().push((entry.src_base - start, entry.pattern));
        }
        assert!(cuts.len() == 68 * 512 * 6 && cuts.keys().eq(tensors.keys()), "{case}: {} tensors sent", cuts.len());
        let mut seen = BTreeSet::new();
        for (start, mut cut) in cuts {
            let (bytes, name) = tensors[&start];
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
    }
    Ok(())
}

/// A Spark that receives a push has no reader. Its receiver is gone before it allocates what it serves with, so Sparks with
/// exactly the memory for serving take a push, and not a mounted start. The number of layers on the cards is given, or the plan would
/// move some there from Sparks that are too small.
#[test]
fn a_push_needs_no_memory_for_the_reader_of_the_mount() -> Result<()> {
    let fixture = Fixture::official(2, &["--peers", &peers(4).0, "--rtx-expert-layers", "18"])?;
    let used = |planned: &Planned, phase: Phase| (0..4).map(|rank| {
        let id = format!("spark{rank}");
        planned.admitted.solved.phases.iter().find(|row| row.budget == id && row.phase == phase).map(|row| row.owned + row.opaque)
    }).collect::<Option<Vec<_>>>().context("no Spark in the plan");
    let mounted = fixture.planned()?;
    let serving = used(&mounted, Phase::Ready)?;
    assert!(used(&mounted, Phase::Load)?.iter().zip(&serving).all(|(load, serving)| load > serving));
    let machine = |short: u64| Machine { sparks: serving.iter().map(|bytes| bytes - short).collect(), ..machine(&fixture.args) };
    let refused = |short: u64| -> Result<()> {
        let error = format!("{:#}", fixture.planned_on(machine(short)).err().context("planned")?);
        ensure!(error.contains("Ling-3.3 does not fit") && error.contains("spark1 lacks"), "{error}");
        Ok(())
    };
    refused(0)?;

    fixture.in_sparknest(true)?;
    let pushed = fixture.planned_on(machine(0))?;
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
    let fixture = Fixture::official(2, &["--peers", &peers(9).0])?;
    let error = check_on_host(&fixture.args, &fixture.view()?, SparkReplyFormats::default()).err().context("nine Sparks")?.to_string();
    assert!(error.contains("0 to 8 Sparks, not on 9"), "{error}");

    let fixture = Fixture::official(1, &["--peers", &peers(4).0])?;
    let error = format!("{:#}", fixture.planned().err().context("one card with four Sparks, from the mount")?);
    assert!(error.contains("Ling-3.3 does not fit") && error.contains("9 expert layers on the cards, spark"), "{error}");
    // What is missing is the reader's memory, which a push doesn't take.
    fixture.in_sparknest(true)?;
    assert_eq!(fixture.planned()?.on_cards().len(), 9);
    let more = Machine { sparks: vec![120 << 30; 4], ..machine(&fixture.args) };
    assert!(fixture.planned_on(more)?.launch.bank.fp8().is_some());

    // The default drafter doesn't fit beside it, and the start names the way out (#1396). From the mount there is none.
    let drafter = tempfile::tempdir()?;
    crate::families::ling33::draft::tests::snapshot(drafter.path())?;
    let fixture = Fixture::official(1, &["--peers", &peers(4).0, "--draft", &drafter.path().display().to_string()])?;
    fixture.list_drafter()?;
    let refused = || -> Result<String> { Ok(format!("{:#}", fixture.planned().err().context("one card with four Sparks and the drafter")?)) };
    let error = refused()?;
    assert!(error.contains("Ling-3.3 does not fit") && !error.contains("SPECULATOR"), "{error}");
    fixture.in_sparknest(true)?;
    let error = refused()?;
    assert!(error.contains("Ling-3.3 does not fit") && error.contains("It fits without the drafter: SPECULATOR=off serves without it."), "{error}");
    Ok(())
}

/// The options that choose the arithmetic of a FITQ package have nothing to choose here.
#[test]
fn fitq_options_are_refused_for_the_fp8_checkpoint() -> Result<()> {
    for flags in [["--exl3-prefill", "int8"], ["--exl3-decode", "int8"]] {
        let fixture = Fixture::official(2, &[&["--peers", &peers(4).0][..], &flags].concat())?;
        let error = format!("{:#}", fixture.planned().err().with_context(|| format!("{flags:?} was taken"))?);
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
    for (cards, sparks) in [(2, 4), (2, 6), (1, 5)] {
        let (list, _) = peers(sparks);
        let flags = ["--peers", &list, "--vision", "off"];
        let plain = Fixture::official(cards, &flags)?;
        let drafting = Fixture::official(cards, &[&flags[..], &["--draft", &draft]].concat())?;
        drafting.list_drafter()?;
        let fitq = Fixture::on(cards, testing::expert_code_4bpw, &["--peers", SPARKS, "--vision", "off", "--draft", &draft])?;
        fitq.list_drafter()?;
        let fitq = fitq.planned()?;
        let bytes = on_home(&fitq);
        let _modules = install(drafting.args.manifest.parent().context("programs")?, &fitq.launch.catalog.cfg, cards)?;
        for pushed in [false, true] {
            if pushed { for fixture in [&plain, &drafting] { fixture.in_sparknest(true)?; } }
            let (without, with) = (plain.planned()?, drafting.planned()?);
            assert_eq!((on_home(&without), on_home(&with), with.taps()), (0, bytes, &[56, 64, 72][..]), "{cards} cards and {sparks} Sparks");
            assert!(bytes > 12 << 30 && with.on_cards().len() < without.on_cards().len() && !with.on_cards().is_empty(),
                "{cards} cards and {sparks} Sparks: {} layers with the drafter, {} without", with.on_cards().len(), without.on_cards().len());
            assert_eq!(with.transfer.is_some(), pushed);
            let budgets = budget::available(&with.admitted.solved, "rtx", cards)?;
            experts::check(&drafting.view()?, &with.launch.catalog.cfg, &with.launch.bank, &with.on_cards(), &drafting.args.devices(), &budgets)?;
        }
    }
    Ok(())
}
