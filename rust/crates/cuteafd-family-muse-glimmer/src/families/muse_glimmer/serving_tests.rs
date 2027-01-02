use super::serve::ServeArgs;
use clap::Parser;
use cuteafd_loader_plan::plan::resolve_decode_lanes;

#[derive(Parser)]
struct Command {
    #[command(flatten)]
    serve: ServeArgs,
}

#[test]
fn console_text_accepts_both_launcher_settings() {
    for enabled in [true, false] {
        let command = Command::try_parse_from([
            "serve-muse-glimmer",
            "--snapshot",
            ".",
            "--native-lib",
            "libcuteafd_native.so",
            "--console-text",
            &enabled.to_string(),
        ])
        .unwrap();
        assert_eq!(command.serve.console.console_text, enabled);
    }
}

#[test]
fn decode_graph_buckets_cli_parses_auto_on_off_and_rejects_unknown() {
    use crate::shared::decode_graph::DecodeGraphBuckets;
    let default = Command::try_parse_from([
        "serve-muse-glimmer",
        "--snapshot",
        ".",
        "--native-lib",
        "libcuteafd_native.so",
    ])
    .unwrap();
    assert_eq!(default.serve.decode_graph_buckets, DecodeGraphBuckets::Auto);
    for (raw, expected) in [
        ("auto", DecodeGraphBuckets::Auto),
        ("on", DecodeGraphBuckets::On),
        ("off", DecodeGraphBuckets::Off),
    ] {
        let parsed = Command::try_parse_from([
            "serve-muse-glimmer",
            "--snapshot",
            ".",
            "--native-lib",
            "libcuteafd_native.so",
            "--decode-graph-buckets",
            raw,
        ])
        .unwrap();
        assert_eq!(parsed.serve.decode_graph_buckets, expected, "{raw}");
    }
    assert!(Command::try_parse_from([
        "serve-muse-glimmer",
        "--snapshot",
        ".",
        "--native-lib",
        "libcuteafd_native.so",
        "--decode-graph-buckets",
        "bogus",
    ])
    .is_err());
}

#[test]
fn exl3_prefill_cli_parses_default_and_explicit_modes() {
    use cuteafd_loader_placement::plan::fitq_prefill::{Mode, Request};
    let default = Command::try_parse_from([
        "serve-muse-glimmer",
        "--snapshot",
        ".",
        "--native-lib",
        "libcuteafd_native.so",
    ])
    .unwrap();
    assert_eq!(default.serve.fitq_prefill, Request::Auto);

    for (raw, expected) in [
        ("auto", Request::Auto),
        ("exact", Request::Exact),
        ("int8", Request::Int8),
        (
            "core:int8",
            Request::Parts {
                core: Mode::Int8,
                routed: Mode::Auto,
            },
        ),
        (
            "core:int8,rtx:exact",
            Request::Parts {
                core: Mode::Int8,
                routed: Mode::Exact,
            },
        ),
    ] {
        let parsed = Command::try_parse_from([
            "serve-muse-glimmer",
            "--snapshot",
            ".",
            "--native-lib",
            "libcuteafd_native.so",
            "--exl3-prefill",
            raw,
        ])
        .unwrap();
        assert_eq!(parsed.serve.fitq_prefill, expected, "{raw}");
    }
    assert!(Command::try_parse_from([
        "serve-muse-glimmer",
        "--snapshot",
        ".",
        "--native-lib",
        "libcuteafd_native.so",
        "--exl3-prefill",
        "bogus",
    ])
    .is_err());
}

#[test]
fn exl3_decode_cli_parses_default_auto_and_explicit_modes() {
    use cuteafd_loader_placement::plan::{fitq_decode::Request, fitq_prefill::Mode};
    let default = Command::try_parse_from([
        "serve-muse-glimmer",
        "--snapshot",
        ".",
        "--native-lib",
        "libcuteafd_native.so",
    ])
    .unwrap();
    assert_eq!(default.serve.fitq_decode, Request::AUTO);

    for (raw, expected) in [
        ("auto", Request::AUTO),
        ("exact", Request::EXACT),
        ("int8", Request::INT8),
        ("core:int8", Request::CORE_INT8),
        ("core:int8,rtx:exact", Request::CORE_INT8),
        (
            "core:auto",
            Request {
                core: Mode::Auto,
                routed: Mode::Exact,
            },
        ),
    ] {
        let parsed = Command::try_parse_from([
            "serve-muse-glimmer",
            "--snapshot",
            ".",
            "--native-lib",
            "libcuteafd_native.so",
            "--exl3-decode",
            raw,
        ])
        .unwrap();
        assert_eq!(parsed.serve.fitq_decode, expected, "{raw}");
    }
    assert!(Command::try_parse_from([
        "serve-muse-glimmer",
        "--snapshot",
        ".",
        "--native-lib",
        "libcuteafd_native.so",
        "--exl3-decode",
        "bogus",
    ])
    .is_err());
}

#[test]
fn single_lane_uses_the_shared_scheduler() {
    for gpus in [1, 2] {
        assert_eq!(
            resolve_decode_lanes("muse_glimmer", None, 16, gpus).unwrap(),
            1
        );
        let error = resolve_decode_lanes("muse_glimmer", Some(2), 16, gpus).unwrap_err();
        assert!(error.to_string().contains("#1070"));
    }
    // The shared scheduler gates run_one and lanes::commit for all its backends.
    let serve = include_str!("serve.rs");
    assert_eq!(serve.matches("scheduler::schedule(").count(), 1);
    for source in [
        serve,
        include_str!("backend.rs"),
        include_str!("startup.rs"),
    ] {
        assert!(!source.contains("LaneSet::"));
    }
}

#[test]
fn readiness_follows_prewarm_cache_capacity_and_inventory() {
    let startup = include_str!("startup.rs");
    let (_, warmed) = startup
        .split_once("engine.prewarm(args.decode_graphs)?")
        .unwrap();
    assert!(warmed.contains("serve::schedule("));

    let backend = include_str!("backend.rs");
    let (_, cached) = backend
        .split_once("PrefixCache::new(layout, config, host)?")
        .unwrap();
    assert!(
        cached
            .split_once("Ok((family, cache))")
            .unwrap()
            .0
            .contains("context::set_kv(")
    );

    let serve = include_str!("serve.rs");
    let (schedule, run) = serve.split_once("pub async fn run(").unwrap();
    assert_eq!(schedule.matches(".send(Ok(").count(), 1);
    let (_, callback) = schedule.split_once("scheduler::schedule(").unwrap();
    let (_, probed) = callback.split_once("inventory::startup_probe(").unwrap();
    assert!(probed.contains(".send(Ok(api))"));
    let (_, initialized) = run.split_once("rx.await").unwrap();
    assert!(initialized.contains("cuteafd_bench::ready("));
}

#[test]
fn dflash2_cli_parses_draft_tp2_dflash_and_draft_kv_cache() {
    use cuteafd_core::WindowedPlaneKvLayout;

    let default = Command::try_parse_from([
        "serve-muse-glimmer",
        "--snapshot",
        ".",
        "--native-lib",
        "libcuteafd_native.so",
    ])
    .unwrap();
    assert!(default.serve.draft.is_none());
    assert!(!default.serve.tp2_dflash);
    assert_eq!(default.serve.draft_kv_cache, WindowedPlaneKvLayout::Fp8);
    assert!(default.serve.validate().is_ok());

    let parsed = Command::try_parse_from([
        "serve-muse-glimmer",
        "--snapshot",
        ".",
        "--native-lib",
        "libcuteafd_native.so",
        "--draft",
        "/tmp/drafter",
        "--tp2-dflash",
        "true",
        "--draft-kv-cache",
        "bf16",
        "--decode-rows",
        "128",
        "--split-device",
        "1",
    ])
    .unwrap();
    assert_eq!(parsed.serve.draft.as_deref(), Some(std::path::Path::new("/tmp/drafter")));
    assert!(parsed.serve.tp2_dflash);
    assert_eq!(parsed.serve.draft_kv_cache, WindowedPlaneKvLayout::Bf16);
    assert!(parsed.serve.validate().is_ok());

    // --tp2-dflash true without --draft fails validation.
    let bad = Command::try_parse_from([
        "serve-muse-glimmer",
        "--snapshot",
        ".",
        "--native-lib",
        "libcuteafd_native.so",
        "--tp2-dflash",
        "true",
        "--split-device",
        "1",
    ])
    .unwrap();
    assert!(bad.serve.validate().is_err());

    // --tp2-dflash true without --split-device fails validation.
    let bad_tp1 = Command::try_parse_from([
        "serve-muse-glimmer",
        "--snapshot",
        ".",
        "--native-lib",
        "libcuteafd_native.so",
        "--draft",
        "/tmp/drafter",
        "--tp2-dflash",
        "true",
    ])
    .unwrap();
    assert!(bad_tp1.serve.validate().is_err());

    // --draft-block accepts 2..=128 and rejects 0, 1, 129, bogus.
    let block8 = Command::try_parse_from([
        "serve-muse-glimmer",
        "--snapshot",
        ".",
        "--native-lib",
        "libcuteafd_native.so",
        "--draft",
        "/tmp/drafter",
        "--draft-block",
        "8",
    ])
    .unwrap();
    assert_eq!(block8.serve.draft_block, Some(8));
    assert_eq!(block8.serve.validate().unwrap(), 128);

    // Automatic DECODE_ROWS = max(64, requests * block) with drafting, 64 without drafting,
    // and explicit overrides (--decode-rows / --draft-block / --draft-length) respected.
    let parse_validate = |extra: &[&str]| {
        let mut argv = vec![
            "serve-muse-glimmer",
            "--snapshot",
            ".",
            "--native-lib",
            "libcuteafd_native.so",
        ];
        argv.extend_from_slice(extra);
        Command::try_parse_from(argv).unwrap().serve.validate()
    };
    assert_eq!(parse_validate(&["--max-sequences", "16", "--draft", "/tmp/d"]).unwrap(), 128);
    assert_eq!(parse_validate(&["--max-sequences", "32", "--draft", "/tmp/d"]).unwrap(), 256);
    assert_eq!(parse_validate(&["--max-sequences", "64", "--draft", "/tmp/d"]).unwrap(), 512);
    assert_eq!(parse_validate(&["--max-sequences", "16"]).unwrap(), 64);
    assert_eq!(parse_validate(&["--max-sequences", "64"]).unwrap(), 64);
    assert_eq!(parse_validate(&["--max-sequences", "16", "--draft", "/tmp/d", "--decode-rows", "64"]).unwrap(), 64);
    assert_eq!(parse_validate(&["--max-sequences", "64", "--draft", "/tmp/d", "--decode-rows", "128"]).unwrap(), 128);
    assert_eq!(parse_validate(&["--max-sequences", "16", "--draft", "/tmp/d", "--draft-block", "16"]).unwrap(), 256);
    assert_eq!(parse_validate(&["--max-sequences", "16", "--draft", "/tmp/d", "--draft-length", "3"]).unwrap(), 64);
    assert!(parse_validate(&["--max-sequences", "16", "--draft", "/tmp/d", "--decode-rows", "256"]).is_err());

    for bad_block in ["0", "1", "129", "auto", "bogus"] {
        assert!(
            Command::try_parse_from([
                "serve-muse-glimmer",
                "--snapshot",
                ".",
                "--native-lib",
                "libcuteafd_native.so",
                "--draft-block",
                bad_block,
            ])
            .is_err(),
            "expected --draft-block {bad_block} to fail"
        );
    }
}
