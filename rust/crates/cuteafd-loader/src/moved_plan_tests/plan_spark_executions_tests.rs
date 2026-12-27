use cuteafd_loader_plan::plan::spark_executions::*;
#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::ExecutionAdmissionError;
    use cuteafd_core::{DecodeExecution, PrefillExecution};

    #[test]
    fn glmf_decode_admission_uses_program_width() {
        let exports = SparkBackend::Fp8.exports();
        let admit = |rows| admit_family("glm5_flash", &exports, Some(rows), 64, 1);
        for (rows, width) in [(1, 64), (63, 64), (64, 64), (65, 128), (96, 128), (128, 128)] {
            let owners = admit(rows).unwrap();
            assert_eq!(owners.decode[0].capacity, width);
            assert_eq!(owners.prefill.capacity, 64);
        }
        for rows in [0, 129] { assert!(admit(rows).is_err()); }
    }

    #[test]
    fn native_census_covers_both_native_capacity_ladders() {
        for backend in [SparkBackend::Native, SparkBackend::V41] {
            assert!(backend.is_native_census());
        }
        for backend in [SparkBackend::Fp8,
            SparkBackend::Exl3(cuteafd_core::Exl3RowPolicy::Nearest)] {
            assert!(!backend.is_native_census());
        }
    }

    #[test]
    fn v41_wide_exports_require_native_mxfp4_and_explicit_world() {
        let backend = SparkBackend::V41;
        let legacy = cuteafd_core::V41_TARGET_CAPACITIES.map(|n| n as u32).to_vec();
        assert_eq!(backend.exports(), legacy);
        for world in 2..=8 {
            for nvfp4 in [false, true] {
                let exports = backend.exports_for_world(world, nvfp4, 256).unwrap();
                if !nvfp4 && matches!(world, 4 | 6 | 8) {
                    assert_eq!(exports, [1, 16, 64, 128, 256, 1024, 4096]);
                    assert!(backend.exports_for_world(world, nvfp4, 257).is_err());
                } else {
                    assert_eq!(exports, legacy);
                }
            }
        }
    }

    #[test]
    fn artifact_format_precedes_v41_native_geometry() {
        let geometry = cuteafd_core::ExpertGeometry::DEEPSEEK_V41;
        assert_eq!(SparkBackend::for_formats(geometry, true, false), SparkBackend::Fp8);
        assert_eq!(SparkBackend::for_formats(geometry, false, true),
            SparkBackend::Exl3(cuteafd_core::Exl3RowPolicy::for_geometry(geometry)));
        assert_eq!(SparkBackend::for_formats(geometry, false, false), SparkBackend::V41);
    }

    #[test]
    fn every_descriptor_admits_one_prefill_owner_at_the_selected_unit_export() {
        for family in crate::plan::family_registry::registry().iter().filter(|family| family.spark_decode().is_some()) {
            for waves in 1..=cuteafd_loader_placement::serving_capacity::prefill_waves::MAX_WAVES {
                let unit = cuteafd_loader_placement::serving_capacity::prefill_waves::unit_rows(waves);
                for backend in [SparkBackend::Fp8, SparkBackend::Native,
                    SparkBackend::Exl3(cuteafd_core::Exl3RowPolicy::Nearest),
                    SparkBackend::Exl3(cuteafd_core::Exl3RowPolicy::GlmFlashK64)] {
                    let lanes = family.decode_lanes().max_lanes();
                    let plan = admit(*family, &backend.exports(), None, PrefillUnits::ladder(unit, waves), lanes).unwrap();
                    assert_eq!(plan.prefill, PrefillExecution { capacity: unit as u32,
                        compiled_capacity: cuteafd_core::covering_export(&backend.exports(), unit as u32).unwrap(),
                        unit_rows: unit as u32, buffered_units: waves as u8 }, "{} {backend:?}", family.id());
                    assert_eq!(plan.decode.len(), usize::from(family.decode_lanes().max_lanes()));
                }
            }
        }
    }

    #[test]
    fn static_prefill_owner_preserves_default_exports_and_shrinks_narrow_pins() {
        for backend in [SparkBackend::Fp8, SparkBackend::Native,
            SparkBackend::Exl3(cuteafd_core::Exl3RowPolicy::Nearest)] {
            for (unit, waves) in [(4096, 2), (2752, 3), (256, 3)] {
                let compiled = match backend {
                    SparkBackend::Exl3(_) => unit as u32,
                    _ if unit == 256 => 256,
                    _ => 4096,
                };
                let plan = admit_family("glm5", &backend.exports(), None, unit, waves).unwrap();
                assert_eq!(plan.prefill, PrefillExecution { capacity: unit as u32,
                    compiled_capacity: compiled, unit_rows: unit as u32, buffered_units: waves as u8 });
                let owner = plan.owners().last().unwrap();
                assert_eq!((owner.capacity, owner.compiled, owner.staging_rows, owner.buffered_units),
                    (unit as u32, compiled, unit as u32, waves as u8));
            }
        }
    }

    #[test]
    fn decode_compiled_capacity_follows_the_backend_ladder() {
        let glm = &cuteafd_loader_glm5::plan::families::glm::GLM5;
        let k64 = SparkBackend::Exl3(cuteafd_core::Exl3RowPolicy::GlmFlashK64);
        for (backend, rows, compiled) in [(SparkBackend::Fp8, 64, 80), (SparkBackend::Native, 64, 80),
            (k64, 16, 80), (k64, 80, 80), (k64, 128, 128),
            (SparkBackend::Exl3(cuteafd_core::Exl3RowPolicy::Nearest), 16, 16),
            (SparkBackend::Exl3(cuteafd_core::Exl3RowPolicy::Nearest), 128, 128),
            (SparkBackend::Fp8, 128, 128), (SparkBackend::Native, 128, 256)] {
            let plan = admit(glm, &backend.exports(), Some(rows), PrefillUnits::ladder(2752, 3), 1).unwrap();
            assert_eq!(plan.decode, [DecodeExecution { capacity: rows, compiled_capacity: compiled }], "{backend:?}");
        }
        // V4.1's unit selects its covering native main.
        let v41 = admit(&cuteafd_loader_deepseek::plan::families::deepseek::DEEPSEEK_V41, &SparkBackend::V41.exports(), None,
            PrefillUnits { unit_rows: 256, waves: 2 }, 2).unwrap();
        assert_eq!(v41.decode, [DecodeExecution { capacity: 64, compiled_capacity: 64 }; 2]);
        // One resolved lane admits one decode execution; a one-lane family never two.
        let one = admit(&cuteafd_loader_deepseek::plan::families::deepseek::DEEPSEEK_V41, &SparkBackend::V41.exports(), None,
            PrefillUnits { unit_rows: 256, waves: 2 }, 1).unwrap();
        assert_eq!(one.decode, [DecodeExecution { capacity: 64, compiled_capacity: 64 }]);
        assert_eq!(one.prefill, v41.prefill);
        assert_eq!(admit(glm, &SparkBackend::Fp8.exports(), None, PrefillUnits::ladder(2752, 3), 2).unwrap().decode.len(), 1);
        assert_eq!(v41.prefill, PrefillExecution { capacity: 256, compiled_capacity: 256, unit_rows: 256, buffered_units: 2 });
    }

    #[test]
    fn uncovered_decode_capacity_and_over_capacity_pins_are_typed_refusals() {
        let glm = &cuteafd_loader_glm5::plan::families::glm::GLM5;
        let ladder = PrefillUnits::ladder;
        // A decode extent beyond the package's largest export is refused.
        assert_eq!(admit(glm, &[1, 80, 4096], Some(4097), ladder(4096, 1), 1).unwrap_err(),
            ExecutionAdmissionError::Uncovered { owner: "decode", rows: 4097, exports: vec![1, 80, 4096] });
        // Only the selected unit needs a covering export, not unused larger shapes.
        assert_eq!(admit(glm, &[1, 80, 2048], None, ladder(2048, 4), 1).unwrap().prefill.compiled_capacity, 2048);
        assert!(matches!(admit(glm, &[1, 80, 2048], None, ladder(2752, 3), 1),
            Err(ExecutionAdmissionError::Uncovered { owner: "prefill", rows: 2752, .. })));
        // An over-capacity unit pin needs an export beyond the ladder.
        assert!(matches!(admit(glm, &SparkBackend::Fp8.exports(), None, ladder(4160, 2), 1),
            Err(ExecutionAdmissionError::Uncovered { owner: "prefill", rows: 4160, .. })));
        assert!(matches!(admit(glm, &SparkBackend::Fp8.exports(), None, ladder(2048, 5), 1),
            Err(ExecutionAdmissionError::BufferedUnits { units: 5, .. })));
        assert!(admit_family("unknown", &SparkBackend::Fp8.exports(), None, 4096, 1).is_err());
        assert!(matches!(admit(&cuteafd_loader_plan::plan::families::dflash::DFLASH2, &SparkBackend::Fp8.exports(), None, ladder(4096, 1), 1),
            Err(ExecutionAdmissionError::DecodeLanes { lanes: 0, .. })));
    }
}

use crate::plan::testing;
use cuteafd_core::memory_layout::DeviceKind;
use cuteafd_loader_placement::{placement::SparkWorkingSet, plan::checkpoint::{CheckpointView, CoreView}};
use std::path::PathBuf;

fn installed_input(card: &str) -> anyhow::Result<(testing::BudgetedPlanInput, usize, usize)> {
    let config = std::fs::read_to_string(format!("../../../examples/configs/{card}.config"))?;
    let field = |key: &str| config.lines().find_map(|line| line.strip_prefix(key)).unwrap();
    let snapshot = PathBuf::from(std::env::var("CUTEAFD_DEPLOYMENT_TEST_HF_HOME")?)
        .join("hub")
        .join(format!("models--{}", field("MODEL_ID=").replace('/', "--")))
        .join("snapshots")
        .join(field("MODEL_REVISION="));
    let view = config
        .lines()
        .find_map(|line| line.strip_prefix("CORE_VIEW="))
        .map(str::parse::<CoreView>)
        .transpose()?
        .unwrap_or_default();
    let selected = CheckpointView::select(&snapshot, view)?;
    let input = testing::BudgetedPlanInput::open_view(&selected)?;
    let ranks = field("SPARK_COUNT=").parse()?;
    let gpus = field("RTX_GPUS=").parse()?;
    Ok((input, ranks, gpus))
}

/// Check both Spark constructors independently of coordinator projection exports.
#[test]
#[ignore = "reads installed Ergo checkpoint headers"]
fn ergo_partial_reply_inventory() -> anyhow::Result<()> {
    use cuteafd_loader_ergo::families::ergo::{replies::{self, ErgoPartialPolicy, ReplyInputs}, ErgoConfig, NativeSparkFormat};
    use cuteafd_loader_ergo::placement::families::ergo;
    use cuteafd_loader_placement::placement::SparkBudgetInventory;
    use cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillPlan;
    use cuteafd_core::memory_layout::{self, Basis, Category, DeviceLayout, Item};

    for (card, format) in [
        ("ergo-exl3-k4-mc-min", NativeSparkFormat::Exl3),
        ("ergo-mxfp4-min", NativeSparkFormat::Mxfp4),
    ] {
        let (input, ranks, _) = installed_input(card)?;
        let catalog = input.expert_catalog()?;
        let cfg = ErgoConfig::read(catalog.snapshot())?;
        let routed = catalog.routed_experts();
        let working = SparkWorkingSet {
            spark_layers: (routed.first_layer..routed.layers).collect(),
            spark_ranks: ranks,
            prefill_lanes: ergo::LANES,
            ..Default::default()
        };
        let prefill = PrefillPlan { unit_rows: 2752, waves: 3, span_rows: 8256 };
        let policy = ErgoPartialPolicy::resolve(ReplyInputs {
            formats: Default::default(),
            transform: Some(cuteafd_core::spark_reply::SparkReplyTransform::Off),
            experts: format,
            sidecar: replies::sidecar(input.checkpoint()),
            spark_exl3: replies::spark_backend(cuteafd_core::ergo_spark_exl3_mode(), format, ranks),
        })?;
        let (endpoint, rings) = ergo::spark_endpoint(&cfg, prefill, policy, 64)?;
        let exl3 = catalog.exl3().is_some();
        assert_eq!(exl3, matches!(format, NativeSparkFormat::Exl3));
        let reserve = ergo::spark_reserve_bytes_for_rows(exl3, ranks, 3, 2752, 64)?;
        let executions = ergo::spark_executions_for_rows(exl3, 3, 2752, 64)?;
        let inventory = if exl3 { SparkBudgetInventory::exl3 } else { SparkBudgetInventory::mxfp4 };
        let mut budget = inventory(catalog, &working, &[endpoint], rings, 121 << 30, reserve)?;
        for rank in 0..ranks {
            let resident = budget.resident_at(rank, 0)?;
            assert!(resident > 0);
            let mut device = DeviceLayout {
                kind: DeviceKind::Spark,
                index: rank.try_into()?,
                capacity_bytes: budget.budget,
                worker_budget_bytes: budget.budget,
                kv_tokens: 0,
                items: vec![Item::new(Category::Experts, "arena", "", resident, Basis::Exact)],
            };
            let io = working.rank_endpoints_io(rank, routed.geometry()?, &[endpoint], rings)?;
            assert_eq!(io.intake, 2752 * (8192 * 33 / 32 + 8 * 4 + 4));
            cuteafd_loader_plan::plan::layout::charge_spark_transport(&mut device, io);
            cuteafd_loader_plan::plan::layout::spark_slots::charge_owners(&mut device, &executions, ergo::selected_owner_bytes(exl3, ranks)?)?;
            memory_layout::charge_spark_runtime(&mut device).unwrap();
            assert!(!device.items.iter().any(|i| i.group == "expert intake"));
            let required = resident + memory_layout::spark_runtime_reserve_bytes(resident).unwrap()
                + reserve.workspace.total().unwrap() + io.host_exchange + io.row_indices
                + io.mapped_rings + io.endpoint_staging;
            assert_eq!(device.items.iter().map(|i| i.bytes).sum::<u64>(), required);
            // Independent installed TP6 receipts for the pinned all-routed suffix.
            let measured = if exl3 { 95_592_551_360 } else {
                [99_548_233_888, 99_620_372_640, 99_692_511_392][rank.min(ranks - rank - 1)]
            };
            assert_eq!(required, measured, "{card} spark{rank}");
            assert_eq!(budget.rank_bytes(rank, 0)?, required);
            budget.rank_budgets.push(required);
            eprintln!("{card} spark{rank} required={required} intake={}", io.intake);
        }
        assert_eq!(budget.minimum_rtx_layers()?, 0);
        budget.rank_budgets[ranks - 1] -= 1;
        assert_eq!(budget.minimum_rtx_layers()?, 1);
    }
    Ok(())
}
