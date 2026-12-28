use clap::Parser;
use crate::families::glm5_flash::{EngineArgs, head, normalize_head, resolve_prefill, resolved_settings};

#[derive(Parser)]
struct Parse {
    #[command(flatten)]
    engine: EngineArgs,
}

fn parse(extra: &[&str]) -> EngineArgs {
    let mut args = Parse::try_parse_from(["test", "--snapshot", "/checkpoint", "--native-lib", "/native"].into_iter()
        .chain(extra.iter().copied())).unwrap().engine;
    if args.attention_placement != "unknown" {
        resolve_prefill(&mut args, true).unwrap();
    }
    args
}

    #[test]
    fn plan_and_serve_auto_share_checkpoint_topology_resolution() {
        use head::GlmfHeadFormat::Bf16;
        for (native, ranks, expected) in [(false, 1, Bf16), (false, 2, Bf16), (true, 1, Bf16), (true, 2, Bf16)] {
            let cli = crate::cli::Cli::try_parse_from(["cuteafd", "plan", "/checkpoint", "--layout", "--rtx", &ranks.to_string()]).unwrap();
            let crate::cli::Commands::Plan(plan) = cli.command else { panic!("plan") };
            let mut serve = if ranks == 2 { parse(&["--split-device", "1"]) } else { parse(&[]) };
            normalize_head(&mut serve, native);
            assert_eq!(plan.head_format.resolve(native, ranks), expected);
            assert_eq!(serve.head_format, expected);
            let mut context = cuteafd_bench::context::ServerContext::default();
            context.require_resolved("fp8-head");
            for (name, value) in resolved_settings(&serve) { context.resolve(name, &value); }
            let settings = context.report_settings();
            let reported = settings.iter().find(|setting| setting.name == "fp8-head").unwrap();
            assert_eq!(reported.source, "resolved");
            assert_eq!(reported.value.as_deref(), Some(expected.setting()));
            assert_ne!(reported.value.as_deref(), Some("auto"));
        }
    }
