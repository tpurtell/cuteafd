
    use crate::shared::draft::length::*;
    use crate::cli::{Cli, Commands};
    use crate::shared::draft::history::Policy;
    use clap::Parser;
    use cuteafd_core::{DraftControl, HeadScore};

    fn config(command: &str, extra: &[&str]) -> DraftLength {
        let mut argv = vec!["cuteafd", command, "--snapshot", "/model", "--native-lib", "/native.so"];
        if matches!(command, "serve-native" | "serve-step5") { argv.extend(["--peers", "127.0.0.1:19441"]); }
        argv.extend(extra);
        match Cli::try_parse_from(argv).unwrap().command {
            Commands::ServeNative(a) => a.draft_length,
            Commands::ServeDsv4(a) => a.draft_length,
            Commands::ServeGlm(a) => a.draft_length,
            Commands::ServeGlmf(a) => a.draft_length,
            Commands::ServeMimo(a) => a.draft_length,
            Commands::ServeKimi(a) => a.draft_length,
            Commands::ServeMuse(a) => a.draft_length,
            Commands::ServeMinimax(a) => a.draft_length,
            Commands::ServeInkling2(a) => a.draft_length,
            Commands::ServeInkling2Mini(a) => a.draft_length,
            Commands::ServeQwen4(a) => a.draft_length,
            Commands::ServeQwen35(a) => a.draft_length,
            Commands::ServeStep5(a) => a.draft_length,
            _ => panic!("not a family serve command"),
        }
    }

    fn contract(command: &str, native: usize) {
        let unset = config(command, &[]);
        assert_eq!((unset.control(), unset.effective(native), unset.label(native)),
            (DraftControl::History, native, "adaptive".to_string()));
        let off = config(command, &["--draft-policy", "off"]);
        assert_eq!((off.control(), off.effective(native), off.label(native)),
            (DraftControl::Off, 0, "no speculation".to_string()));
        // `clamped` is `history` with a per-round cut, on every family.
        let clamped = config(command, &["--draft-policy", "clamped"]);
        assert_eq!((clamped.control(), clamped.cut_rule(), clamped.effective(native), clamped.label(native)),
            (DraftControl::History, cuteafd_core::CutRule::Clamped, native, "clamped".to_string()));
        assert_eq!(unset.cut_rule(), cuteafd_core::CutRule::Fixed);
        // A fixed width still overrides it.
        assert_eq!(config(command, &["--draft-policy", "clamped", "--draft-length", "2"]).cut_rule(),
            cuteafd_core::CutRule::Fixed);
        for requested in [1, 4, native + 10] {
            let value = requested.to_string();
            // A fixed width overrides the policy either way.
            for extra in [&["--draft-length", &value][..], &["--draft-length", &value, "--draft-policy", "off"]] {
                let length = config(command, extra);
                let effective = requested.min(native);
                assert_eq!(length.effective(native), effective);
                let (mut policy, settings) = cuteafd_bench::context::capture_resolved(||
                    Policy::new(length, native, HeadScore::None));
                assert!(policy.fixed());
                assert!(settings.0.iter().any(|(k, v)| k == "draft-mode" && v == &format!("fixed {effective}")));
                let mut context = cuteafd_bench::context::ServerContext::default();
                settings.apply(&mut context);
                context.resolve("draft", "/drafter");
                assert_eq!(cuteafd_bench::server::configuration(&context, &Default::default()).draft,
                    format!("fixed {effective}"));
                assert_eq!(policy.plan(&[(1, 64)], 64), [effective]);
                let requests: Vec<_> = (0..16).map(|id| (id, 64)).collect();
                let capped = policy.plan(&requests, 24);
                assert!(capped.iter().all(|&n| n <= effective));
                assert_eq!(capped.iter().sum::<usize>() + requests.len(), 24.min(16 * (effective + 1)));
            }
        }
        assert!(parse("0").is_err());
        assert!(parse("-1").is_err());
        assert!(Cli::try_parse_from(["cuteafd", command, "--snapshot", "/model", "--native-lib", "/native.so",
            "--draft-policy", "simple"]).is_err());
    }

    #[test]
    fn inactive_override_reports_no_speculation() {
        let (_, settings) = cuteafd_bench::context::capture_resolved(||
            DraftLength { draft_length: Some(4), ..Default::default() }.report_inactive(false));
        let mut context = cuteafd_bench::context::ServerContext::default();
        settings.apply(&mut context);
        assert_eq!(context.draft_mode(), "no speculation");
        assert_eq!(cuteafd_bench::server::configuration(&context, &Default::default()).draft, "no speculation");
    }

    #[test]
    fn bms_page_clamp_ends_every_window_in_its_page() {
        for position in 0..256 {
            assert_eq!(DraftLength::page_clamp(false, position), usize::MAX, "inert without BMS pages");
            let drafts = DraftLength::page_clamp(true, position);
            assert_eq!(drafts, 63 - position % 64);
            assert_eq!((position + drafts) / 64, position / 64);
        }
    }

    #[test] fn v41() { contract("serve-native", 7); }
    #[test] fn v4_markov_dspark() { contract("serve-dsv4", 5); }
    #[test] fn glm5_and_ml4() { contract("serve-glm", 7); contract("serve-glm", 5); }
    #[test] fn glm_flash() { contract("serve-glmf", 7); contract("serve-glmf", 8); }
    #[test] fn kimi() { contract("serve-kimi", 7); contract("serve-kimi", 16); }
    #[test] fn muse() { contract("serve-muse", 7); }
    #[test] fn minimax() { contract("serve-minimax", 7); }
    #[test] fn inkling() { contract("serve-inkling2", 8); }
    #[test] fn inkling_mini() { contract("serve-inkling2-mini", 8); }
    #[test] fn mimo() { contract("serve-mimo", 7); contract("serve-mimo", 3); }
    #[test] fn qwen35() { contract("serve-qwen35", 7); contract("serve-qwen35", 3); }
    #[test] fn qwen4() { contract("serve-qwen4", 3); }
    #[test] fn step5() { contract("serve-step5", 3); }

