//! V4.1 routed slot admission. The workers open only the target expert shards.
use std::path::Path;

use anyhow::{Context, Result, ensure};
use cuteafd_core::ExpertGeometry;
use cuteafd_loader_placement::{
    OfficialV41Catalog, families::deepseek_v41::v41_catalog::fitq2,
    formats::fitq2::ExpertTileOrder, placement::SparkWorkingSet, plan::fitq_decode::{Policy, RoutedPrograms},
};
use cuteafd_loader_plan::plan::layout::spark_slots::{v41_slot_owner, v41_fitq2_spark_root};
use cuteafd_transport::worker_selection::ModelAdmission;

use crate::shared::{
    experts::rtx::push::PushPolicy,
    placement::{Fitq2RemoteSparkRankInput, Fitq2SparkRankInput, SparkAdmission},
};

const GEOMETRY: ExpertGeometry = ExpertGeometry::DEEPSEEK_V41;

fn budget((available, carveout): (u64, u64), resident: u64) -> Result<usize> {
    // Only the expert arena can use the GB10 display carveout.
    Ok(usize::try_from(available.checked_add(carveout.min(resident))
        .context("V4.1 Spark expert budget overflow")?)?)
}

pub(super) fn plan(
    catalog: &OfficialV41Catalog, native_lib: &Path, working: &SparkWorkingSet,
    model: ModelAdmission, parts: &[(u64, u64)], programs: RoutedPrograms,
) -> Result<SparkAdmission> {
    plan_with_export(catalog, native_lib, working, model, parts, programs, 0)
}

pub(super) fn plan_with_export(
    catalog: &OfficialV41Catalog, native_lib: &Path, working: &SparkWorkingSet,
    model: ModelAdmission, parts: &[(u64, u64)], programs: RoutedPrograms,
    online_export_per_rank_bytes: u64,
) -> Result<SparkAdmission> {
    let world = working.spark_ranks;
    ensure!(world > 0 && parts.len() == world, "V4.1 Spark rank budgets differ from the working set");
    let view = fitq2::routed_view(catalog.snapshot())?;
    let slots = catalog.fitq2().context("V4.1 Spark admission requires FITQ slots")?;
    let routed = slots.routed_programs()?;
    if working.spark_layers.is_empty() {
        // Cache or Engram only. No expert package, execution or push group.
        return SparkAdmission::plan_fitq2(&view, GEOMETRY, working, world, model, Policy::Exact, &[]);
    }

    programs.check_spark_executions(&model.executions)?;
    let installed = v41_fitq2_spark_root(Some(native_lib), routed.class, world)?;
    let mut plans = Vec::with_capacity(world);
    let mut budgets = Vec::with_capacity(world);
    let mut assignments = Vec::with_capacity(world);
    let mut owners = Vec::with_capacity(world);
    for (rank, &part) in parts.iter().enumerate() {
        let workspace = model.executions.workspace_bytes(|extent| {
            v41_slot_owner(catalog, working, rank, extent, programs, Some(native_lib))
        })?.context("V4.1 Spark FITQ workspace overflow")?;
        owners.push(workspace);
        let resident = catalog.fitq2_spark_arena_bytes(&working.spark_layers, world, rank)?;
        // Online expert-export allocations (`EXPERT_EXPORT_RING_ARENA_BYTES` + RDMA registration)
        // come strictly out of `available_bytes`, never display `carveout`.
        let available_after_export = part.0.checked_sub(online_export_per_rank_bytes).with_context(|| {
            format!(
                "V4.1 Spark rank {rank} available memory ({} B) cannot fit online expert-export allocations ({online_export_per_rank_bytes} B)",
                part.0
            )
        })?;
        budgets.push(budget((available_after_export, part.1), resident)?);
        assignments.push((resident, working.rank_endpoints_io(rank, GEOMETRY, &model.endpoints, model.rings)?));
        plans.push(working.spark_layers.iter().map(|&layer|
            catalog.fitq2_routed_layer(layer, world, rank, true)
        ).collect::<Result<Vec<_>>>()?);
    }

    let admission = if let Some(root) = installed {
        let directories: Vec<_> = (0..world).map(|rank| root.join(format!("tp{world}-rank{rank}"))).collect();
        let ranks: Vec<_> = (0..world).map(|rank| Fitq2SparkRankInput {
            plans: &plans[rank], package: &directories[rank], device_budget: budgets[rank],
        }).collect();
        SparkAdmission::plan_fitq2(&view, GEOMETRY, working, world, model, programs, &ranks)?
    } else {
        let ranks: Vec<_> = (0..world).map(|rank| Fitq2RemoteSparkRankInput {
            plans: &plans[rank], workspace_bound: owners[rank], device_budget: budgets[rank],
        }).collect();
        SparkAdmission::plan_fitq2_remote_workers(&view, GEOMETRY, working, world, model, programs, &ranks)?
    }.with_fitq_slot_class(routed.class);
    admission.verify_assignment_bytes(&assignments)?;
    ensure!(admission.execution_owners() == Some(owners.as_slice()), "V4.1 Spark FITQ workspace drift");
    match PushPolicy::for_snapshot(view.snapshot())? {
        PushPolicy::Required => admission.push_fitq2(ExpertTileOrder::InputMajor),
        PushPolicy::Mount => Ok(admission),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_io::{Exl3Codebook, formats::fitq2::slots::SlotClass};

    #[test]
    fn carveout_can_back_only_resident_expert_bytes() -> Result<()> {
        assert_eq!(budget((1024, 4096), 0)?, 1024);
        assert_eq!(budget((1024, 4096), 512)?, 1536);
        assert_eq!(budget((1024, 4096), 8192)?, 5120);
        assert_eq!(budget((1024, 0), 8192)?, 1024);
        assert!(budget((u64::MAX, 1), 1).is_err());
        Ok(())
    }

    #[test]
    fn one_installed_rank_requires_the_whole_bank_for_its_class_and_world() -> Result<()> {
        let root = tempfile::tempdir()?;
        let lib = root.path().join("native.so");
        let bank = root.path().join("exl3").join(Exl3Codebook::FitqF32.package_name("v41", SlotClass::M.menu()));
        std::fs::create_dir_all(bank.join("rtx-tp2"))?;
        assert_eq!(v41_fitq2_spark_root(Some(&lib), SlotClass::M, 4)?, None);
        std::fs::create_dir_all(bank.join("tp4-rank2"))?;
        assert_eq!(v41_fitq2_spark_root(Some(&lib), SlotClass::M, 4)?, Some(bank));
        assert_eq!(v41_fitq2_spark_root(Some(&lib), SlotClass::M, 2)?, None);
        assert_eq!(v41_fitq2_spark_root(Some(&lib), SlotClass::X, 4)?, None);
        Ok(())
    }

    #[test]
    #[ignore = "requires both V4.1 FITQ snapshots, headers only"]
    fn real_v41_fitq2_spark_admission_installed_and_remote() -> Result<()> {
        use crate::shared::placement::fitq2_fixture::write_spark_fitq2_slot_package;
        use crate::shared::experts::rtx::exl3::fitq2::fixture::write_slot_a8_decode;
        use cuteafd_loader_placement::families::deepseek_v41::v41_catalog::read_official_v41_catalog;
        use cuteafd_transport::worker_selection::WorkerIdentity;

        for (key, class) in [("CUTEAFD_V41_FITQ2_260_SNAPSHOT", SlotClass::M),
            ("CUTEAFD_V41_FITQ2_325_SNAPSHOT", SlotClass::X)] {
            let snapshot = std::path::PathBuf::from(std::env::var_os(key).context(key)?);
            let catalog = read_official_v41_catalog(&snapshot)?;
            let root = tempfile::tempdir()?;
            let lib = root.path().join("native.so");
            let (working, model) = super::super::spark_layout(&catalog, 39, 4, 256, 2, 1, 64,
                Some(Policy::Exact.into()))?;
            let parts = [(64 << 30, 0); 4];
            let programs = RoutedPrograms { prefill: Policy::Int8, decode: Policy::Int8, c6_decode: false };
            let (_, striped) = super::super::spark_layout(&catalog, 39, 4, 256, 2, 2, 65,
                Some(programs))?;
            let remote_decode = plan(&catalog, &lib, &working, striped.clone(), &parts, programs)?;
            assert_eq!(remote_decode.selection_for_test().fitq_programs(), Some(programs));
            let remote = plan(&catalog, &lib, &working, model.clone(), &parts, Policy::Exact.into())?;
            let int8 = plan(&catalog, &lib, &working, model.clone(), &parts, Policy::Int8.into())?;
            assert_eq!(int8.selection_for_test().fitq_prefill(), Some(Policy::Int8));
            let selection = remote.selection_for_test();
            let identity = WorkerIdentity::from_view(catalog.selected_view().context("missing target view")?,
                GEOMETRY, crate::shared::spark_topology::world(4)?)?;
            selection.validate_for(&identity)?;
            assert_eq!(selection.fitq_slot_class(), Some(class));
            assert_eq!(selection.fitq_prefill(), Some(Policy::Exact));
            assert_eq!(selection.push_weights(), PushPolicy::for_snapshot(&snapshot)? == PushPolicy::Required);
            assert!(remote.execution_owners_are_upper_bounds());
            let bank = root.path().join("exl3").join(Exl3Codebook::FitqF32.package_name("v41", class.menu()));
            let caps = cuteafd_core::Exl3RowPolicy::for_geometry(GEOMETRY).capacities(256)?;
            for (rank, width) in [640, 640, 512, 512].into_iter().enumerate() {
                write_spark_fitq2_slot_package(&bank.join(format!("tp4-rank{rank}")),
                    ExpertGeometry { intermediate: width, ..GEOMETRY }, 1, 1, class,
                    ExpertTileOrder::InputMajor, &caps, "bf16", true)?;
                write_slot_a8_decode(&bank.join(format!("tp4-rank{rank}")),
                    ExpertGeometry { intermediate: width, ..GEOMETRY }, 1, class, ExpertTileOrder::InputMajor, true)?;
            }
            let installed_decode = plan(&catalog, &lib, &working, striped.clone(), &parts, programs)?;
            assert_eq!(installed_decode.selection_for_test(), remote_decode.selection_for_test());
            std::fs::remove_file(bank.join("tp4-rank0/m64-a8-decode/v41_exl3.json"))?;
            let err = plan(&catalog, &lib, &working, striped, &parts, programs)
                .err().context("accepted missing tp4-rank0/m64-a8-decode")?;
            let message = format!("{err:#}");
            assert!(message.contains("tp4-rank0/m64-a8-decode/v41_exl3.json") && message.contains("EXL3_DECODE=exact"), "{message}");
            let installed_int8 = plan(&catalog, &lib, &working, model.clone(), &parts, Policy::Int8.into())?;
            assert_eq!(int8.selection_for_test(), installed_int8.selection_for_test());
            assert!(!installed_int8.execution_owners_are_upper_bounds());
            std::fs::remove_file(bank.join("tp4-rank3/m256-a8/v41_exl3.json"))?;
            let err = plan(&catalog, &lib, &working, model.clone(), &parts, Policy::Int8.into())
                .err().context("accepted missing tp4-rank3/m256-a8")?;
            let message = format!("{err:#}");
            assert!(message.contains("tp4-rank3/m256-a8/v41_exl3.json") && message.contains("EXL3_PREFILL=exact"), "{message}");
            let installed = plan(&catalog, &lib, &working, model, &parts, Policy::Exact.into())?;
            assert!(!installed.execution_owners_are_upper_bounds());
            assert_eq!(remote.assignments_for_test(), installed.assignments_for_test());
            assert_eq!(remote.selection_for_test(), installed.selection_for_test());
            let tables = crate::shared::memory::push_engram::EngramLoadCoordinatorPlan::for_v41(
                &snapshot, &catalog, 4)?;
            let pushes_tables = tables.uses_sparknest_push();
            let combined = installed.with_remote_engram(tables)?;
            let engram = combined.selection_for_test().remote_engram().context("missing Engram admission")?;
            assert_eq!(engram.row_bytes, if class == SlotClass::M { 194 } else { 258 });
            assert_eq!(engram.push_host_arena, pushes_tables);
            assert_eq!(combined.assignments_for_test(), remote.assignments_for_test());
            assert_eq!(combined.pushes(), remote.pushes());
            let (idle, model) = super::super::spark_layout(&catalog, 40, 4, 256, 2, 1, 64,
                Some(Policy::Exact.into()))?;
            let cache = plan(&catalog, &lib, &idle, model, &parts, Policy::Exact.into())?;
            assert!(!cache.pushes());
            assert!(cache.execution_owners().is_none());
        }
        Ok(())
    }
}
