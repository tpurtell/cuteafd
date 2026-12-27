//! A start from the vendor's FP8 checkpoint, as far as it runs without a card.
use super::{tests::{machine, Fixture}, *};
use crate::families::ling33::experts::fp8::tests::install;

fn peers(sparks: usize) -> (String, Vec<SocketAddr>) {
    let peers = (1..=sparks).map(|n| SocketAddr::from(([192, 0, 2, n as u8], 19441))).collect::<Vec<_>>();
    (peers.iter().map(ToString::to_string).collect::<Vec<_>>().join(","), peers)
}

/// The layouts that hold the checkpoint: the cards bind what the plan gave them, and every Spark is asked for the weights the
/// plan charged it and may allocate no more than that beside them. No Spark package is installed here.
#[test]
fn the_fp8_checkpoint_is_planned_checked_and_admitted() -> Result<()> {
    for (cards, sparks, held) in [(2, 4, 18), (1, 5, 8), (1, 6, 8)] {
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

/// The vendor's checkpoint runs on 1 to 8 Sparks, also where a FITQ package has no programs. Past that the start ends before
/// a card is touched. Four Sparks with one card hold it not quite, which the start says by name.
#[test]
fn a_layout_without_room_or_programs_is_refused_by_name() -> Result<()> {
    let fixture = Fixture::official(2, &["--peers", &peers(9).0])?;
    let error = check_on_host(&fixture.args, &fixture.view()?, SparkReplyFormats::default()).err().context("nine Sparks")?.to_string();
    assert!(error.contains("0 to 8 Sparks, not on 9"), "{error}");

    let fixture = Fixture::official(1, &["--peers", &peers(4).0])?;
    let error = format!("{:#}", fixture.planned().err().context("one card with four Sparks")?);
    assert!(error.contains("Ling-3.3 does not fit") && error.contains("spark"), "{error}");
    let more = Machine { sparks: vec![120 << 30; 4], ..machine(&fixture.args) };
    assert!(fixture.planned_on(more)?.launch.bank.fp8().is_some());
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
