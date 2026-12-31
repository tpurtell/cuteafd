//! Focused CPU/admission/guard/lifecycle unit tests for DeepSeek-V4.1-Flash (`#1579`)
//! thin FITQ 2.0 expert paging (`EXPERT_SWAP_BOUNDARY=off|static|on`).

use super::admission;
use crate::cli::{Cli, Commands, NativeServeArgs};
use anyhow::{Context, Result};
use clap::Parser;
use cuteafd_core::expert_cache::ExpertSwapBoundary;

fn parse_serve_args(extra: &[&str]) -> Result<NativeServeArgs> {
    let mut argv = vec![
        "cuteafd",
        "serve-native",
        "--snapshot",
        "/tmp/v41-snap",
        "--native-lib",
        "/tmp/libcuteafd_native.so",
        "--peers",
        "10.55.0.1:19441,10.55.0.2:19441",
    ];
    argv.extend_from_slice(extra);
    let Commands::ServeNative(args) = Cli::try_parse_from(argv)?.command else {
        anyhow::bail!("expected serve-native");
    };
    Ok(args)
}

#[test]
fn cli_expert_swap_boundary_defaults_off_parses_modes_and_rejects_invalid_or_duplicate_json(
) -> Result<()> {
    // Default is `off` with no hidden diagnostic overrides.
    let default_args = parse_serve_args(&[])?;
    assert_eq!(default_args.expert_swap_boundary, ExpertSwapBoundary::Off);
    assert!(default_args.expert_static_budget_bytes.is_none());
    assert!(default_args.expert_static_ranking_json.is_none());
    let opts = default_args.expert_swap_options()?;
    assert_eq!(opts.boundary, ExpertSwapBoundary::Off);
    assert!(opts.budget_bytes.is_none() && opts.ranking.is_none());

    // Valid values `off`, `static`, `on`.
    for (raw, expected) in [
        ("off", ExpertSwapBoundary::Off),
        ("static", ExpertSwapBoundary::Static),
        ("on", ExpertSwapBoundary::On),
    ] {
        let args = parse_serve_args(&["--expert-swap-boundary", raw])?;
        assert_eq!(args.expert_swap_boundary, expected);
    }

    // Invalid enum values fail closed.
    for bad in ["true", "auto", "dynamic", "partial"] {
        assert!(
            parse_serve_args(&["--expert-swap-boundary", bad]).is_err(),
            "expected {bad:?} to fail closed"
        );
    }

    // Hidden diagnostic overrides wire cleanly through `expert_swap_options()`, rejecting
    // duplicate JSON keys (both identical keys and numeric aliases like "1" vs "01").
    let dir = tempfile::tempdir()?;
    let dup = dir.path().join("dup.json");
    std::fs::write(&dup, r#"{"2":[0,1],"2":[2,3]}"#)?;
    let dup_args = parse_serve_args(&[
        "--expert-swap-boundary",
        "static",
        "--expert-static-ranking-json",
        dup.to_str().context("dup path")?,
    ])?;
    assert!(dup_args.expert_swap_options().is_err());

    let alias = dir.path().join("alias.json");
    std::fs::write(&alias, r#"{"1":[0,1],"01":[2,3]}"#)?;
    let alias_args = parse_serve_args(&[
        "--expert-swap-boundary",
        "on",
        "--expert-static-ranking-json",
        alias.to_str().context("alias path")?,
    ])?;
    assert!(alias_args.expert_swap_options().is_err());

    let good = dir.path().join("good.json");
    std::fs::write(&good, r#"{"0":[7,3,1],"20":[9,8]}"#)?;
    let good_args = parse_serve_args(&[
        "--expert-swap-boundary",
        "static",
        "--expert-static-budget-bytes",
        "4294967296",
        "--expert-static-ranking-json",
        good.to_str().context("good path")?,
    ])?;
    let parsed = good_args.expert_swap_options()?;
    assert_eq!(parsed.boundary, ExpertSwapBoundary::Static);
    assert_eq!(parsed.budget_bytes, Some(4_294_967_296));
    let ranking = parsed.ranking.expect("ranking loaded");
    assert_eq!(ranking[&0], vec![7, 3, 1]);
    assert_eq!(ranking[&20], vec![9, 8]);
    Ok(())
}

#[test]
fn prepare_preweight_fails_closed_for_non_fitq2_and_unsupported_topologies() -> Result<()> {
    let (_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
    let library = fixture.load()?;
    let snap = tempfile::tempdir()?;
    cuteafd_loader_placement::plan::testing::write_v41_snapshot(snap.path());
    let catalog = cuteafd_loader_placement::read_official_v41_catalog(snap.path())?;
    assert!(catalog.fitq2().is_none());

    let native_lib = library.artifact_root().join("libcuteafd_native.so");
    let snap_s = snap.path().to_str().context("snap")?;
    let lib_s = native_lib.to_str().context("lib")?;

    // Enabling `static` or `on` on a non-FITQ2 V4.1 checkpoint fails closed inside `prepare_preweight`.
    for mode in ["static", "on"] {
        let Commands::ServeNative(args) = Cli::try_parse_from([
            "cuteafd",
            "serve-native",
            "--snapshot",
            snap_s,
            "--native-lib",
            lib_s,
            "--peers",
            "10.55.0.1:19441",
            "--expert-swap-boundary",
            mode,
        ])?
        .command
        else {
            anyhow::bail!("expected serve-native");
        };
        let err = admission::prepare_preweight(&library, &catalog, &args)
            .err()
            .context("non-FITQ2 checkpoint must fail closed")?;
        assert!(err.to_string().contains("FITQ 2.0"), "{err:#}");
    }

    // Off mode with hidden diagnostic override also fails closed early in `prepare_preweight`.
    let Commands::ServeNative(args) = Cli::try_parse_from([
        "cuteafd",
        "serve-native",
        "--snapshot",
        snap_s,
        "--native-lib",
        lib_s,
        "--peers",
        "10.55.0.1:19441",
        "--expert-swap-boundary",
        "off",
        "--expert-static-budget-bytes",
        "1073741824",
    ])?
    .command
    else {
        anyhow::bail!("expected serve-native");
    };
    let err = admission::prepare_preweight(&library, &catalog, &args)
        .err()
        .context("off + budget override must fail closed")?;
    assert!(
        err.to_string().contains("EXPERT_SWAP_BOUNDARY=static or on"),
        "{err:#}"
    );
    Ok(())
}

#[test]
fn partial_workspace_requests_match_local_expert_wave_for_both_exact_and_int8_policies(
) -> Result<()> {
    use crate::families::deepseek_v41::v41_experts::local::LocalExpertWave;
    use crate::shared::experts::rtx::exl3::fitq2::fixture::write_slot_programs;
    use cuteafd_core::ExpertGeometry;
    use cuteafd_loader_deepseek::placement::families::deepseek_v41::{
        expert_cache::v41_fitq2_partial_workspace_requests, owners::FitqDecode,
    };
    use cuteafd_loader_io::formats::fitq2::{
        fixture::{generate_sparse_checkpoint, FixtureLinearSpec},
        slots::SlotClass,
    };
    use cuteafd_loader_placement::{
        families::deepseek_v41::v41_catalog::fitq2::{open_routed_catalog, routed_view},
        formats::fitq2::ExpertTileOrder,
        plan::{fitq_decode::Decode, fitq_decode::RoutedPrograms, fitq_prefill::Policy},
    };

    // Build a minimal sparse V4.1 FITQ 2.0 routed catalog + matching slot program bank.
    let dir = tempfile::tempdir()?;
    let snap = dir.path().join("snap");
    let share = dir.path().join("share");
    std::fs::create_dir_all(&snap)?;
    std::fs::create_dir_all(&share)?;
    let manifest = share.join("PROGRAMS.json");
    std::fs::write(&manifest, "{}")?;

    let mut signs = Vec::with_capacity(40 * 385);
    let mut linears = Vec::with_capacity(40 * 384 * 2);
    for layer in 0..40 {
        let in_sign = format!("L{layer}.in.ffn");
        signs.push((in_sign.clone(), 5120usize, layer as i64, 0usize));
        for expert in 0..384 {
            let down_sign = format!("L{layer}.in.e{expert}.down");
            signs.push((down_sign.clone(), 2304usize, layer as i64, 0usize));
            linears.push(FixtureLinearSpec {
                record_name: format!("layers.{layer}.ffn.experts.{expert}.gate_up"),
                layer: layer as i64,
                role: "expert".into(),
                shape: [4608, 5120],
                code: "fq2".into(),
                sign_in: in_sign.clone(),
                shard: 0,
            });
            linears.push(FixtureLinearSpec {
                record_name: format!("layers.{layer}.ffn.experts.{expert}.down"),
                layer: layer as i64,
                role: "expert".into(),
                shape: [5120, 2304],
                code: "fq2".into(),
                sign_in: down_sign,
                shard: 0,
            });
        }
    }
    let sign_refs: Vec<(&str, usize, i64, usize)> = signs
        .iter()
        .map(|(n, k, l, s)| (n.as_str(), *k, *l, *s))
        .collect();
    generate_sparse_checkpoint(&snap, 1, 40, Some(Some(128)), &sign_refs, &linears, &[]);
    let mut config: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json"
    ))?;
    config["quantization_config"] = serde_json::json!({
        "quant_method": "fitq",
        "format_version": 2,
        "version": "2.0.3",
        "tile_order": "input_major",
        "manifest": "fitq_manifest.json",
    });
    std::fs::write(snap.join("config.json"), serde_json::to_vec(&config)?)?;
    let catalog = open_routed_catalog(routed_view(&snap)?)?;

    let package_name = cuteafd_loader_io::Exl3Codebook::FitqF32
        .package_name("v41", SlotClass::M.menu());
    let package = share.join("exl3").join(&package_name).join("rtx-tp1");

    for (prefill_policy, decode_policy) in [
        (Policy::Exact, Policy::Exact),
        (Policy::Int8, Policy::Exact),
        (Policy::Int8, Policy::Int8),
    ] {
        let routed = RoutedPrograms {
            prefill: prefill_policy,
            decode: decode_policy,
            c6_decode: false,
        };
        write_slot_programs(
            &package,
            ExpertGeometry::DEEPSEEK_V41,
            1,
            SlotClass::M,
            ExpertTileOrder::InputMajor,
            routed,
            false,
            2048,
        )?;
        let decode_plan = FitqDecode::routed_only(Decode {
            core: Policy::Exact,
            routed: decode_policy,
        });
        let expected_decode = LocalExpertWave::exl3_device_bytes(&package, 64, routed)? as u64;
        let expected_slot = LocalExpertWave::exl3_device_bytes(&package, 2048, routed)? as u64;

        // P == 0: decode-only workspace; `rtx_a8` matches `routed.staging_policy() == Policy::Int8`.
        let ([s0, o0], reqs0, a8_0) = v41_fitq2_partial_workspace_requests(
            &catalog,
            &manifest,
            2048,
            3,
            64,
            0,
            prefill_policy,
            &decode_plan,
        )?;
        assert_eq!(s0 + o0, expected_decode);
        assert_eq!(reqs0.iter().sum::<u64>(), expected_decode);
        assert_eq!(a8_0, routed.staging_policy() == Policy::Int8);

        // P > 0: 3 prefill slots + 1 decode lane.
        let ([sp, op], reqsp, a8_p) = v41_fitq2_partial_workspace_requests(
            &catalog,
            &manifest,
            2048,
            3,
            64,
            1,
            prefill_policy,
            &decode_plan,
        )?;
        assert_eq!(sp + op, expected_slot * 3 + expected_decode);
        assert_eq!(reqsp.iter().sum::<u64>(), expected_slot * 3 + expected_decode);
        assert_eq!(a8_p, a8_0);
    }
    Ok(())
}

#[test]
fn v41_expert_paging_lifecycle_and_review_invariants_hold() {
    // 1) Drop order invariant: `NativeTp4Wave` declares `partial` BEFORE `local` so
    //    `PartialExpertCache` drops its repack stream / pull buffers before `local` weights.
    let coord = include_str!("../v41_experts/coordinator.rs");
    let struct_pos = coord.find("pub struct NativeTp4Wave").expect("NativeTp4Wave");
    let struct_body = &coord[struct_pos..struct_pos + 1200];
    let partial_pos = struct_body
        .find("partial: Option<crate::shared::experts::cache::PartialExpertCache")
        .expect("partial field");
    let local_pos = struct_body
        .find("local: Option<super::local::LocalExpertWave")
        .expect("local field");
    assert!(
        partial_pos < local_pos,
        "NativeTp4Wave must declare `partial` before `local` for safe CUDA drop order"
    );

    // 2) Review #5415: `retire_link` drains online repack before retiring links and does not
    //    abort link teardown if drain returns an error.
    let retire_pos = coord.find("pub fn retire_link").expect("retire_link");
    let retire_body = &coord[retire_pos..retire_pos + 1200];
    assert!(retire_body.contains("drain_online_repack_shutdown"));
    assert!(retire_body.contains("if let Err("));

    // 3) Review #5416: masked decode FFN splits dispatch (borrowing `link` only for split+send)
    //    and finish (local + land + reduce) around `shared` so link borrow is never held across shared.
    let lane = include_str!("../v41_backbone_lane.rs");
    assert!(lane.contains("dispatch_partial_decode_ffn"));
    assert!(lane.contains("finish_partial_decode_ffn"));

    // 4) Review #5410: `TargetPass::execute_phase` pairs `begin_online_step` with `end_online_step`
    //    before propagating `?` on any pass exit.
    let target_pass = include_str!("../v41_target_pass.rs");
    assert!(target_pass.contains("begin_online_step"));
    assert!(target_pass.contains("end_online_step"));

    // 5) Option C3 (`#1520` Step 4): `independent.rs` pins snapshot across draft -> pump -> verify ->
    //    guaranteed `end_online_round`, then commits/discards at `tick_online_cache`.
    let sched = include_str!("scheduler/independent.rs");
    for hook in [
        "begin_online_round",
        "pump_online_transfers",
        "end_online_round",
        "tick_online_cache",
    ] {
        assert!(sched.contains(hook), "independent.rs missing Option C3 hook {hook}");
    }

    // 6) Distributed TP2 refuses `EXPERT_SWAP_BOUNDARY != off` fail-closed.
    let dist = include_str!("distributed.rs");
    assert!(dist.contains("expert_swap_boundary.is_enabled()"));

    // 7) Live `[UNQUALIFIED_WORK]` emission is gated strictly on `pool.partial_expert_cache`
    //    (zero warnings when `off` or after fallback).
    let serve = include_str!("../v41_native_serve.rs");
    assert!(serve.contains("v41_expert_swap_unqualified_warning"));
}
