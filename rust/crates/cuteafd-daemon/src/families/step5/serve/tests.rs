use clap::Parser;
use crate::families::step5::serve::ServeArgs;

fn args() -> ServeArgs {
    let cli = crate::cli::Cli::try_parse_from(["cuteafd", "serve-step5", "--snapshot", "/m",
        "--native-lib", "/lib.so", "--peers", "127.0.0.1:1,127.0.0.1:2,127.0.0.1:3,127.0.0.1:4"]).unwrap();
    let crate::cli::Commands::ServeStep5(args) = cli.command else { panic!("Step-5 dispatch") };
    args
}

    #[test]
    fn decode_graphs_default_on_and_allow_explicit_off() {
        assert!(args().decode_graphs);
        let cli = crate::cli::Cli::try_parse_from(["cuteafd", "serve-step5", "--snapshot", "/m",
            "--native-lib", "/lib.so", "--peers", "127.0.0.1:1", "--decode-graphs", "false"]).unwrap();
        let crate::cli::Commands::ServeStep5(args) = cli.command else { panic!("Step-5 dispatch") };
        assert!(!args.decode_graphs);
        let cli = crate::cli::Cli::try_parse_from(["cuteafd", "plan", "/m"]).unwrap();
        let crate::cli::Commands::Plan(args) = cli.command else { panic!("plan dispatch") };
        assert_eq!(args.decode_graphs, "on");
        let cli = crate::cli::Cli::try_parse_from(["cuteafd", "plan", "/m", "--decode-graphs", "off"]).unwrap();
        let crate::cli::Commands::Plan(args) = cli.command else { panic!("plan dispatch") };
        assert_eq!(args.decode_graphs, "off");
        assert!(cuteafd_loader::plan::layout::LayoutOptions::default().decode_graphs);
    }
