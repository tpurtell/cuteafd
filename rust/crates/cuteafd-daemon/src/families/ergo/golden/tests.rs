use anyhow::{Context, Result};
use clap::Parser;
use crate::families::ergo::golden::*;
use cuteafd_bench::{
    fidelity::{Run, verdict},
    fidelity_dataset,
    fidelity_precision::Precision,
    reference::Fidelity,
};

#[derive(Parser)]
struct Cmd {
    #[command(flatten)]
    args: GoldenArgs,
}

    #[test]
    fn golden_cli_dispatches_and_enforces_generated_row_verdict_contract() -> Result<()> {
        use cuteafd_bench::reference::Position;

        let argv = crate::commands::family::resolve(
            crate::commands::family::Kind::Golden,
            crate::commands::family::FamilyArgs {
                family: Some("ergo".into()),
                args: vec![
                    "--snapshot".into(),
                    "/s".into(),
                    "--golden".into(),
                    "/g".into(),
                    "--nll".into(),
                    "--decode".into(),
                    "--resume-at".into(),
                    "1024".into(),
                ],
            },
        )?
        .context("ergo golden dispatch")?
        .argv;
        assert_eq!(argv[1], "ergo-golden");
        let parsed = Cmd::try_parse_from(&argv[1..])?.args;
        assert!(parsed.nll && parsed.decode && parsed.decode_graphs());
        assert_eq!(parsed.resume_at, vec![1024]);

        // Generated-row fidelity contract: pass requires generated rows passing tier bar;
        // context rows cannot rescue failing generated rows, and good generated rows pass.
        let pos = |role: &str, p: usize, agree: bool, kl: f64| Position {
            window: "a00".into(),
            block: "A".into(),
            bucket: "long".into(),
            role: role.into(),
            position: p,
            agree,
            confident: true,
            top3_contained: true,
            agree_text: agree,
            finite: true,
            kl,
            nll: 1.0,
            ref_nll: 1.0,
            argmax: 1,
            reference_argmax: if agree { 1 } else { 2 },
        };
        let bad_gen = vec![pos("ctx", 1, true, 0.0), pos("gen", 2, false, 0.25)];
        let run_fail = Run {
            schema: "cuteafd.fidelity.run/2".into(),
            arm: "original".into(),
            checkpoint: "Amazon-FMR/Ergo".into(),
            family: Some("ergo".into()),
            set_sha256: "set".into(),
            reference_sha256: fidelity_dataset::ERGO_MANIFEST_SHA256.into(),
            tier: "quick".into(),
            path_shape: "prefill-shaped".into(),
            kl_kind: "reference-top1024-plus-tail".into(),
            verify_rows: None,
            dataset: None,
            reference_selection: None,
            standard_balance: None,
            engine: "ergo-native".into(),
            settings: serde_json::json!({}),
            seconds: 1.0,
            score: Fidelity::from_records(bad_gen),
            floor_top1: 0.93,
            floor_kl: 0.05,
            precision: Some(Precision::new(4.0, "mxfp4", false, "fixture")?),
            tripwire_expect: None,
        };
        assert!(!verdict(&run_fail).pass);

        let good_gen = vec![pos("ctx", 1, false, 1.0), pos("gen", 2, true, 0.01)];
        let run_pass = Run {
            score: Fidelity::from_records(good_gen),
            ..run_fail
        };
        assert!(verdict(&run_pass).pass);
        Ok(())
    }
