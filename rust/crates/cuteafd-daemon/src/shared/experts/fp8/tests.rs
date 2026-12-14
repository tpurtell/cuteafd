use clap::Parser;

    #[derive(Parser)]
    struct QwenArgs {
        #[command(flatten)]
        engine: crate::families::qwen4::EngineArgs,
    }

    #[derive(Parser)]
    struct GlmfArgs {
        #[command(flatten)]
        engine: crate::families::glm5_flash::EngineArgs,
    }

    #[test]
    fn local_expert_paging_requires_an_explicit_diagnostic_window() {
        let args = ["test", "--snapshot", "/snapshot", "--native-lib", "/native.so", "--local-experts"];
        let qwen = QwenArgs::try_parse_from(args).unwrap();
        let glmf = GlmfArgs::try_parse_from(args).unwrap();
        assert_eq!(qwen.engine.expert_window, None);
        assert_eq!(glmf.engine.expert_window, None);
        assert_eq!(qwen.engine.expert_reserve_gib, 12);
        assert_eq!(glmf.engine.expert_reserve_gib, 12);
        let paged: Vec<_> = args.into_iter().chain(["--expert-window", "16"]).collect();
        assert_eq!(QwenArgs::try_parse_from(&paged).unwrap().engine.expert_window, Some(16));
        assert_eq!(GlmfArgs::try_parse_from(&paged).unwrap().engine.expert_window, Some(16));
        let no_local = ["test", "--snapshot", "/snapshot", "--native-lib", "/native.so", "--expert-window", "1"];
        assert!(QwenArgs::try_parse_from(no_local).is_err());
        assert!(GlmfArgs::try_parse_from(no_local).is_err());
    }
