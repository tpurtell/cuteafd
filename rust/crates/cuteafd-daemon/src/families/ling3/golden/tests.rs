use anyhow::{Context, Result};
use clap::Parser;
use crate::families::ling3::golden::GoldenArgs;

#[derive(Parser)]
struct Cmd {
    #[command(flatten)]
    args: GoldenArgs,
}

const LAUNCH: [&str; 9] = ["ling3-golden", "--snapshot", "/s", "--native-lib", "/n.so", "--golden", "/g", "--peers",
    "192.0.2.1:19441,192.0.2.2:19441,192.0.2.3:19441,192.0.2.4:19441"];

fn parse(flags: &[&str]) -> Result<GoldenArgs, clap::Error> {
    Cmd::try_parse_from(LAUNCH.iter().chain(flags)).map(|cmd| cmd.args)
}

#[test]
fn the_family_command_reaches_the_golden_with_serve_options() -> Result<()> {
    let argv = crate::commands::family::resolve(crate::commands::family::Kind::Golden, crate::commands::family::FamilyArgs {
        family: Some("ling3".into()), args: LAUNCH[1..].iter().chain(&["--identity", "--resume-at", "1000,1024", "--nll",
            "--window", "d00,e00", "--kda-state", "bf16"]).map(|arg| (*arg).to_owned()).collect() })?
        .context("Ling golden dispatch")?.argv;
    assert_eq!(argv[1], "ling3-golden");
    let args = Cmd::try_parse_from(&argv[1..])?.args;
    assert!(args.identity && args.nll && !args.check_headers);
    assert_eq!((args.resume_at.as_slice(), args.window.len(), args.serve.peers.len()), (&[1000, 1024][..], 2, 4));
    assert!(parse(&["--window", "d00"]).is_err(), "windows are scored by --nll");
    assert!(parse(&["--baseline", "/b.json"]).is_err(), "a baseline compares --identity's rows");
    Ok(())
}
