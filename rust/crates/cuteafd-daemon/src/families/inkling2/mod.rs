//! Inkling arithmetic and operands on shared ownership/execution mechanisms.
mod graph_sites;
mod graphs;
pub(crate) mod weights;
pub(crate) mod owners;
pub(crate) mod cache;
pub(crate) mod bms;
pub(crate) mod experts;
pub(crate) mod layers;
pub(crate) mod head;
pub(crate) mod admission;
pub(crate) mod golden;
pub(crate) mod width_invariance;
pub(crate) mod prefill;
pub(crate) mod startup;
pub(crate) mod engine;
pub(crate) mod backend;
pub(crate) mod serve;
pub(crate) mod draft_taps;
pub(crate) mod verify;
pub(crate) mod draft;
pub(crate) mod verify_target;

fn vocab_span(cfg: &cuteafd_loader::families::inkling2::Inkling2Config, rank: usize) -> anyhow::Result<std::ops::Range<usize>> {
    let rows = cuteafd_loader::shared::vocabulary::shard(cfg.vocab_size, 128, rank)?;
    anyhow::ensure!(rows.start < cfg.unpadded_vocab_size, "Inkling rank owns no valid tokens");
    Ok(rows.start..rows.end.min(cfg.unpadded_vocab_size))
}

/// Direct serving, golden runs and planning validate the same physical layout.
pub(crate) fn parse_global_kv(family: &str, value: &str) -> std::result::Result<cuteafd_core::GqaRowServingLayout, String> {
    use cuteafd_core::{GqaRowServingLayout, KvFormatSet, PhysicalKvLayout};
    let layout = if family == "inkling2_mini" {
        GqaRowServingLayout::parse_unrotated_bms(value)
    } else { value.parse::<GqaRowServingLayout>() }.map_err(|e| e.to_string())?;
    cuteafd_core::require_p3d_kv_serving(family, &KvFormatSet {
        gqa: Some(layout.format()), ..Default::default()
    }, None).map_err(|e| e.to_string())?;
    Ok(layout)
}

pub(crate) fn parse_swa_kv(family: &str, value: &str) -> std::result::Result<cuteafd_core::GqaRowServingLayout, String> {
    let swa = value.parse::<cuteafd_core::KvPrecision>().map_err(|e| e.to_string())?;
    cuteafd_core::require_p3d_kv_serving(family, &cuteafd_core::KvFormatSet {
        swa: Some(swa), ..Default::default()
    }, None).map_err(|e| e.to_string())?;
    cuteafd_loader::families::inkling2::execution::swa_layout(swa).map_err(|e| e.to_string())
}


// The ordinary command-line option and serving/planner gates remain closed.
// Only the feature-enabled diagnostic golden or its test-only scheduler may name this candidate.
pub(crate) fn qualify_fp8_swa_candidate(family: &str, mini: bool, parts: usize, decode_rows: usize,
    global: cuteafd_core::GqaRowServingLayout, swa: &mut cuteafd_core::GqaRowServingLayout,
    manifest: &std::path::Path, qualify: bool) -> anyhow::Result<()> {
    use cuteafd_core::GqaRowServingLayout as Layout;
    cuteafd_core::require_p3d_row_serving(family, global, Some(*swa))?;
    #[cfg(not(feature = "dev-inkling-fp8-swa-qual"))]
    {
        let _ = (mini, parts, decode_rows, manifest, Layout::I8);
        anyhow::ensure!(!qualify, "private FP8 SWA qualification feature is disabled");
    }
    #[cfg(feature = "dev-inkling-fp8-swa-qual")]
    if qualify {
        anyhow::ensure!(*swa == Layout::I8 && global.bms_layout().is_none(),
            "private FP8 SWA qualification requires the i8 SWA baseline and a non-BMS global record");
        let raw = serde_json::from_slice(&std::fs::read(manifest)?)?;
        cuteafd_loader::families::inkling2::validate_fp8_swa_target_records(Some(&raw), mini, parts, decode_rows)?;
        *swa = Layout::Fp8;
    }
    Ok(())
}

pub(crate) fn validate_startup_swa(family: &str, global: cuteafd_core::GqaRowServingLayout,
    swa: cuteafd_core::GqaRowServingLayout, qualify: bool) -> anyhow::Result<()> {
    use cuteafd_core::GqaRowServingLayout as Layout;
    anyhow::ensure!(!qualify || cfg!(feature = "dev-inkling-fp8-swa-qual"), "private FP8 SWA qualification feature is disabled");
    if qualify {
        anyhow::ensure!(swa == Layout::Fp8 && global.bms_layout().is_none(),
            "private FP8 SWA qualification requires the exact FP8 ring and non-BMS global pages");
        cuteafd_core::require_p3d_row_serving(family, global, Some(Layout::I8))?;
    } else {
        cuteafd_core::require_p3d_row_serving(family, global, Some(swa))?;
    }
    Ok(())
}

/// The normal binary has no private scheduler qualification constructor.
/// The feature-enabled ignored integration test uses the identical worker in-process.
#[derive(Clone, Copy, Debug)]
pub(crate) enum SchedulerMode {
    Public,
    #[cfg(all(test, feature = "dev-inkling-fp8-swa-qual"))]
    Fp8SwaQualification,
}
impl SchedulerMode {
    pub(crate) fn qualifies_fp8_swa(self) -> bool {
        match self {
            Self::Public => false,
            #[cfg(all(test, feature = "dev-inkling-fp8-swa-qual"))]
            Self::Fp8SwaQualification => true,
        }
    }
}

#[cfg(all(test, feature = "dev-inkling-fp8-swa-qual"))]
pub(crate) mod fp8_swa_lossless;

#[cfg(test)]
mod fp8_swa_feature_tests {
    use super::*;
    use clap::{CommandFactory, FromArgMatches};
    use cuteafd_core::GqaRowServingLayout::{Fp8, I8};

    #[test]
    fn fp8_swa_public_serve_and_direct_golden_format_remain_closed() {
        use crate::cli::Cli;
        for family in ["inkling2","inkling2-mini"] {
            let serve = format!("serve-{family}");
            let golden = format!("{family}-golden");
            let common = ["--snapshot","/unused","--native-lib","/unused.so"];
            for (cmd,extra) in [(&serve, vec![]), (&golden, vec!["--tokens","/unused.json","--save-logits","/unused-out"])] {
                let mut argv = vec!["cuteafd",cmd.as_str()];
                argv.extend(common);
                argv.extend(extra);
                assert!(Cli::command().try_get_matches_from(argv.clone()).is_ok());
                let mut direct = argv.clone();
                direct.extend(["--swa-kv-cache","fp8"]);
                assert!(Cli::command().try_get_matches_from(direct).is_err());
                argv.push("--qualify-fp8-swa");
                let parsed = Cli::command().try_get_matches_from(argv);
                if cmd == &serve || !cfg!(feature = "dev-inkling-fp8-swa-qual") {
                    assert!(parsed.is_err(), "unexpected private flag acceptance on {cmd}");
                } else {
                    let cli = Cli::from_arg_matches(&parsed.unwrap()).unwrap();
                    match cli.command {
                        crate::cli::Commands::Inkling2Golden(a) => assert!(a.qualifies_fp8_swa()),
                        crate::cli::Commands::Inkling2MiniGolden(a) => assert!(a.qualifies_fp8_swa()),
                        _ => panic!("expected feature-enabled golden only"),
                    }
                }
            }
        }
    }

    #[test]
    fn fp8_swa_feature_gates_private_recipe_before_owners() {
        // Historical actual reader/packer records, not a fabricated native manifest.
        let record = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../cuteafd-loader/tests/fixtures/inkling2_fp8_swa_records.json");
        for (family,mini) in [("inkling2",false),("inkling2_mini",true)] {
            let mut swa = I8;
            assert!(qualify_fp8_swa_candidate(family,mini,1,64,I8,&mut swa,&record,false).is_ok());
            assert_eq!(swa,I8);
            let qualified = qualify_fp8_swa_candidate(family,mini,1,64,I8,&mut swa,&record,true);
            assert_eq!(qualified.is_ok(),cfg!(feature = "dev-inkling-fp8-swa-qual"));
            assert_eq!(swa,if qualified.is_ok(){Fp8}else{I8});
            assert!(validate_startup_swa(family,I8,Fp8,false).is_err());
            assert_eq!(validate_startup_swa(family,I8,Fp8,true).is_ok(),
                cfg!(feature = "dev-inkling-fp8-swa-qual"));
        }
    }
}
