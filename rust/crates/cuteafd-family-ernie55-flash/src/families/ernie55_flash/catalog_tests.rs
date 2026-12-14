//! Inspect the compiled coordinator table and its installed checkpoint plans
//! on the host, without loading CUDA modules or allocating device memory.
use std::{collections::BTreeSet, path::PathBuf};

use anyhow::{Context, Result, ensure};
use cuteafd_ffi::{
    NativeLibrary,
    dense_trellis::{self, TrellisDType},
    draft_projection::{self, ProjectionOutput},
    native_attention,
};
use cuteafd_loader::{
    families::ernie55_flash::{
        Ernie55FlashConfig,
        projections::{LinearStorage, WeightPlan},
    },
    plan::checkpoint::{Checkpoint, CheckpointView, CoreView},
};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum WeightFormat {
    Bf16,
    BlockFp8,
    Mul1(usize),
}

#[test]
#[ignore = "reads the installed ERNIE checkpoint and a linked, source-locked SM120 coordinator package"]
fn linked_catalog_admits_every_installed_target_view_and_rank() -> Result<()> {
    let rows = 4096;
    let context = 1048576;
    let snapshot = PathBuf::from(std::env::var("CUTEAFD_SNAPSHOT")?);
    let path = PathBuf::from(std::env::var("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")?);
    let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    super::programs::validate_coordinator_source(&manifest)?;
    for (field, value) in [
        ("sparkinfer_revision", serde_json::json!("invalid-revision")),
        ("capability", serde_json::json!([12, 1])),
    ] {
        let mut wrong = manifest.clone();
        wrong[field] = value;
        assert!(
            super::programs::validate_coordinator_source(&wrong).is_err(),
            "accepted changed {field}"
        );
    }
    // SAFETY: this opt-in test receives the trusted native build. Static table
    // count/info and symbol lookup do not invoke CUDA device initialization.
    let library = unsafe {
        NativeLibrary::load_for_experts(
            std::env::var("CUTEAFD_NATIVE_LIB")?,
            cuteafd_core::ExpertGeometry::ERNIE55_FLASH,
        )?
    };
    library.ernie_target_ops()?;
    // One linked SM120 build. Explicit card selection is CPU-only: do not
    // call spec(), which may query the absent current device for card plans.
    let cards = [188, 170]
        .into_iter()
        .map(|sms| {
            let mut selected = manifest.clone();
            cuteafd_core::coordinator_programs::select_card_plans(&mut selected, sms as u32)?;
            Ok((
                sms,
                library.programs()?.with_manifest_for_sms(&path, sms)?,
                selected,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    for (sms, programs, _) in &cards {
        for c in super::programs::TARGET_CONTRACTS {
            c.validate(
                programs.spec_for_sms(c.name, *sms)?,
                if c.name == "ernie55f_phase_target" {
                    context
                } else {
                    rows
                },
            )?;
        }
        super::mla::check_all_programs(programs, rows, context, *sms)?;
        for ranks in [1, 2] {
            let query =
                cuteafd_loader::families::ernie55_flash::programs::hca_query_contract(ranks)?;
            query.validate(programs.spec_for_sms(&query.name, *sms)?, rows, context)?;
        }
        eprintln!(
            "ERNIE {sms} SM catalog: {} linked coordinator programs, all HCA and MLA/DSA contracts",
            programs.names().count()
        );
    }
    for view in [
        CoreView::Original,
        CoreView::K8Compact,
        CoreView::K6Compact,
        CoreView::Fp8Compact,
    ] {
        let checkpoint = Checkpoint::open_view(&CheckpointView::select(&snapshot, view)?)?;
        let cfg = Ernie55FlashConfig::from_hf(&checkpoint.config)?;
        for (ranks, rank) in [(1, 0), (2, 0), (2, 1)] {
            let plan = WeightPlan::target(&cfg, &checkpoint, rank, ranks, cuteafd_loader::placement::AttentionPlacement::Layers)?;
            let mut shapes = BTreeSet::new();
            for linear in plan.linears.values() {
                let [n, k] = linear.shape;
                let format = match &linear.storage {
                    LinearStorage::Bf16(_) => WeightFormat::Bf16,
                    LinearStorage::Fp8 { .. } => WeightFormat::BlockFp8,
                    LinearStorage::Trellis(w) => {
                        ensure!(
                            matches!(
                                w.codebook,
                                cuteafd_loader::formats::exl3_storage::Exl3Codebook::Mul1
                            ),
                            "ERNIE target core codebook"
                        );
                        WeightFormat::Mul1(w.bits)
                    }
                };
                shapes.insert((format, k, n, linear.partial));
            }
            // Bind the actual selected rank geometry, not just the union of
            // names present in the linked table. TP2 HCA uses 32 heads; MLA
            // layers remain whole and use the 64-head contract.
            let stride = plan.mla_stride()?;
            for (sms, programs, selected) in &cards {
                let mut names = BTreeSet::new();
                for &(format, k, n, partial) in &shapes {
                    let output = if partial {
                        ProjectionOutput::F32
                    } else {
                        ProjectionOutput::Bf16
                    };
                    match format {
                        WeightFormat::Bf16 => {
                            names.insert(draft_projection::validate_package_geometry_with_output(
                                selected, k, n, rows, output,
                            )?);
                        }
                        WeightFormat::BlockFp8 => {
                            for live_rows in [64, rows] {
                                let (name, scratch) = native_attention::validate_package_geometry(
                                    selected, k, n, live_rows, output,
                                )?;
                                ensure!(
                                    scratch == 256,
                                    "ERNIE native FP8 projection scratch differs"
                                );
                                names.insert(name);
                            }
                        }
                        WeightFormat::Mul1(bits) => {
                            names.extend(dense_trellis::validate_package_geometry_bits(
                                selected,
                                k,
                                n,
                                if partial { 2 } else { 1 },
                                bits,
                                "mul1",
                                rows,
                                TrellisDType::Bf16,
                            )?);
                        }
                    }
                }
                for c in super::programs::rank_contracts(ranks)? {
                    c.validate(
                        programs.spec_for_sms(c.name, *sms)?,
                        if c.name == "ernie55f_phase_target" {
                            context
                        } else {
                            rows
                        },
                    )?;
                }
                let query =
                    cuteafd_loader::families::ernie55_flash::programs::hca_query_contract(ranks)?;
                query.validate(programs.spec_for_sms(&query.name, *sms)?, rows, context)?;
                for contract in cuteafd_loader::families::ernie55_flash::programs::mla_contracts(
                    cuteafd_loader::families::ernie55_flash::KvFormats::DEFAULT.mla,
                    stride,
                ) {
                    contract.validate(
                        programs.spec_for_sms(&contract.name, *sms)?,
                        rows,
                        context,
                    )?;
                }
                for name in &names {
                    let spec = programs.spec_for_sms(name, *sms).with_context(|| {
                        format!("{view} TP{ranks} rank {rank}, {sms} SM: {name}")
                    })?;
                    let entry = selected["programs"]
                        .as_array()
                        .context("selected programs")?
                        .iter()
                        .find(|entry| entry["name"] == name.as_str())
                        .with_context(|| format!("missing selected projection {name}"))?;
                    ensure!(
                        spec.geometry == entry["geometry"]
                            && spec.capacity_rows as u64
                                == entry["capacity_rows"].as_u64().unwrap_or(0)
                            && serde_json::to_value(&spec.scratch)?
                                == entry["scratch_bytes_at_capacity"],
                        "{view} TP{ranks} rank {rank}, {sms} SM: {name} selected projection ABI differs"
                    );
                }
                eprintln!(
                    "ERNIE linked {view} TP{ranks} rank {rank}, {sms} SM: {} real layer linears, {} geometries, {} selected programs",
                    plan.linears.len(),
                    shapes.len(),
                    names.len()
                );
            }
        }
    }
    eprintln!(
        "ERNIE checked both 188/170 SM catalogs from one linked table, 24 selected view/rank target plans; CPU only"
    );
    Ok(())
}
