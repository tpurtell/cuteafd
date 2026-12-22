//! Golden has no serving solver. Price its selected layer split with the
//! family's actual serving recipe and keep that separate from worker Ready.
use anyhow::{Context, Result};
use cuteafd_core::ExpertGeometry;
use cuteafd_loader_hy4::families::{hy4, hy4_flash};
use cuteafd_loader_placement::{OfficialV41Catalog, placement::{SparkWorkingSet, planner::PrefillShape}};
use cuteafd_transport::worker_selection::ModelAdmission;
use serde_json::{Value, json};

pub(super) fn plan(
    family: &str, geometry: ExpertGeometry, catalog: &OfficialV41Catalog,
    working: &SparkWorkingSet, model: &ModelAdmission, decode_rows: u32,
) -> Result<Vec<Value>> {
    use cuteafd_loader_plan::plan::layout::{spark_rings_for_ranks, spark_slots::catalog_owner_bytes};
    let world = working.spark_ranks;
    let count = working.rtx_layers.len();
    let routed = [working.rtx_layers.as_slice(), working.spark_layers.as_slice()].concat();
    let prefill = PrefillShape {
        rows: model.executions.prefill.unit_rows.into(),
        waves: model.executions.prefill.buffered_units.into(),
    };
    let capacity = u64::from(model.endpoints[0].capacity);
    // The two families have distinct SparkCharge types.
    macro_rules! selected {
        ($module:ident) => {{
            let choices = $module::admission::build_spark_charges(
                catalog, &routed, world, prefill, decode_rows, capacity)?;
            choices[count].iter().map(|c| (c.experts, c.owners, c.runtime)).collect::<Vec<_>>()
        }};
    }
    let charges = match geometry {
        ExpertGeometry::HY4 => selected!(hy4),
        ExpertGeometry::HY4_FLASH => selected!(hy4_flash),
        _ => anyhow::bail!("unsupported golden Spark geometry"),
    };
    let rings = spark_rings_for_ranks(world)?;
    charges.into_iter().enumerate().map(|(rank, (experts, owners, runtime))| {
        let io = working.rank_endpoints_io(rank, geometry, &model.endpoints, rings)?;
        let mut executions = Vec::new();
        let workspace = model.executions.workspace_bytes(|extent| -> Result<_> {
            let bytes = catalog_owner_bytes(catalog, family, working, rank, extent)?;
            executions.push(json!({
                "execution": format!("{:?}", extent.owner), "capacity": extent.capacity,
                "compiled_capacity": extent.compiled, "scratch_bytes": bytes.scratch,
                "io_bytes": bytes.io, "pinned_bytes_per_unit": bytes.pinned_staging,
                "buffered_units": extent.buffered_units,
            }));
            Ok(bytes)
        })?.context("Spark workspace overflow")?;
        // The legacy first-slot credit belongs to a different recipe. Measure
        // any net adjustment here against the selected family's actual charge.
        let gross = [io.intake, io.host_exchange, io.row_indices, io.mapped_rings,
            io.endpoint_staging, workspace.device_bytes, workspace.pinned_bytes]
            .into_iter().map(i128::from).sum::<i128>();
        Ok(json!({
            "experts_bytes": experts, "owners_bytes": owners, "runtime_bytes": runtime,
            "driver_bytes": cuteafd_core::memory_layout::spark_arena_driver_overhead_bytes(experts),
            "intake_bytes": io.intake, "host_exchange_bytes": io.host_exchange,
            "row_indices_bytes": io.row_indices, "mapped_ring_bytes": io.mapped_rings,
            "endpoint_staging_bytes": io.endpoint_staging, "executions": executions,
            "workspace_bytes": workspace.device_bytes, "pinned_workspace_bytes": workspace.pinned_bytes,
            "net_credit_bytes": gross - i128::from(owners),
        }))
    }).collect()
}

#[test]
#[ignore = "requires Hy4 or Hy4 Flash MC CUTEAFD_SNAPSHOT"]
fn checkpoint_spark_plan() -> Result<()> {
    use cuteafd_core::{SparkEndpoint, SparkIngress};
    use cuteafd_loader_hy4::{plan::families, placement::families as placement};
    use cuteafd_loader_placement::plan::checkpoint::{Checkpoint, CheckpointView, CoreView};
    use cuteafd_loader_plan::plan::{expert_catalog, spark_executions};
    let snapshot = std::env::var("CUTEAFD_SNAPSHOT")?;
    let view = CheckpointView::select(std::path::Path::new(&snapshot), CoreView::K6Compact)?;
    let cp = Checkpoint::open_view(&view)?;
    let (family, geometry, prefill_lanes, routed) = match cp.model_type() {
        Some("hy_v4_vl") => ("hy4", ExpertGeometry::HY4, placement::hy4::LANES,
            families::hy4::Model::open(&cp)?.cfg.routed_layers()),
        Some("hy_v4_flash") => ("hy4_flash", ExpertGeometry::HY4_FLASH, placement::hy4_flash::LANES,
            families::hy4_flash::Model::open(&cp)?.cfg.routed_layers()),
        other => anyhow::bail!("unexpected model {other:?}"),
    };
    let catalog = expert_catalog::read_expert_catalog_view_with_families(&view, cuteafd_loader_hy4::FAMILIES)?;
    let backend = spark_executions::SparkBackend::for_catalog(&catalog)?;
    let working = SparkWorkingSet {
        rtx_layers: routed[..1].to_vec(),
        spark_layers: routed[1..].to_vec(),
        spark_ranks: 4,
        prefill_lanes,
    };
    // Wave 93 golden and the multi-wave serving shape. Only full Hy4 has
    // a matched worker census establishing the intake overlap.
    for (capacity, waves) in [(2048, 1), (2752, 3)] {
        let executions = spark_executions::admit_family(family, &backend.exports(), Some(64), capacity, waves)?;
        let endpoint = SparkEndpoint {
            ring_depth: None, capacity: capacity.try_into()?,
            ingress: SparkIngress::Fp8K32, partial_reply_bytes: None,
        };
        let model = ModelAdmission::for_clients(geometry, endpoint,
            cuteafd_loader_plan::plan::layout::spark_rings_for_ranks(4)?, 1, executions)?;
        let rows = plan(family, geometry, &catalog, &working, &model, 64)?;
        assert_eq!(rows.len(), 4);
        for row in rows {
            eprintln!("{family} {row}");
            let intake = capacity * if family == "hy4" { 18_688 } else { 4_784 };
            assert_eq!(row["intake_bytes"], intake);
            assert_eq!(row["net_credit_bytes"], if family == "hy4" { intake } else { 0 });
            assert!(row["experts_bytes"].as_u64().unwrap() > 0);
            assert_eq!(row["executions"].as_array().unwrap().len(), model.executions.owners().count());
        }
    }
    Ok(())
}
