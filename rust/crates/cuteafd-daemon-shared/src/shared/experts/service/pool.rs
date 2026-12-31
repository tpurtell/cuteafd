//! Header-only preflight for a capped Start. No execution or allocation authority.
use super::{Experts, NativeExpertServiceConfig};
use anyhow::{ensure, Context, Result};
use cuteafd_loader_io::formats::fitq2::Kind;
use cuteafd_loader_placement::{
    formats::fitq2::{spark_pool_layout, NemoChonkRoutedPair},
    placement::expert_cache::{fitq2_spark_share_bytes_for_codes, Writeback},
};
use cuteafd_transport::worker_selection::{pool::RankLayout, WorkerIdentity, WorkerSelection};

impl Experts {
    pub(super) fn verify_pool_selection(
        &self,
        config: &NativeExpertServiceConfig,
        selection: &WorkerSelection,
        live_session: u64,
    ) -> Result<()> {
        let pool = selection.fitq_pool().context("missing Spark pool")?;
        let Self::Fitq2(source) = self else {
            anyhow::bail!("Spark pool requires native FITQ 2.0");
        };
        ensure!(
            source.family == "nemochonk",
            "Spark pool requires NemoChonk"
        );
        let identity =
            WorkerIdentity::from_view(&source.view, source.geometry, config.spark_world()?)?;
        ensure!(
            selection.identity() == &identity,
            "Spark pool worker identity mismatch"
        );
        let cold = selection.pool_card_only()?;
        let layers = selection.layers();
        ensure!(
            source
                .layer_prefixes
                .keys()
                .copied()
                .skip(pool.pinned_layers())
                .eq(layers.iter().copied()),
            "Spark pool must select the routed suffix after the pinned prefix"
        );

        // Check the same wire, programs and slot ABI as ordinary admission.
        // Never publish a candidate to either the mount or push loader.
        let mut candidate = config.clone();
        self.check_selection(&mut candidate, selection)?;
        let order = source.validate_packages_and_tile_order(
            &candidate,
            &source.packages(&candidate)?,
            &layers,
        )?;
        ensure!(order == pool.tile_order(), "Spark pool tile order mismatch");
        let g = source.geometry;
        let resident = spark_pool_layout(
            &source.view,
            config.world,
            config.rank,
            order,
            g.experts as usize,
            &layers,
            &cold,
        )?;

        // The coordinator prices the largest eligible RTX overlap, which can
        // still be resident here. The seal identifies only the card-only subset.
        // Cover that subset and require a real uniform pair at the quoted stride.
        let manifest = source.view.fitq2().context("missing FITQ manifest")?;
        let mut writeback = None;
        for (&id, layer) in resident.layers() {
            if layer.is_ragged() {
                continue;
            }
            let prefix = &source.layer_prefixes[&id];
            let (up, down) = NemoChonkRoutedPair::detect(manifest, prefix)?.names();
            for e in 0..g.experts as usize {
                let marker = |name: &str| -> Result<u32> {
                    let key = format!("{prefix}.experts.{e}.{name}");
                    let record = manifest
                        .records
                        .get(&key)
                        .with_context(|| format!("missing {key}"))?;
                    let Kind::Linear { marker, .. } = record.kind else {
                        anyhow::bail!("expected FITQ linear {key}");
                    };
                    Ok(marker)
                };
                let bytes = fitq2_spark_share_bytes_for_codes(
                    g.hidden as usize,
                    g.intermediate as usize,
                    config.world,
                    false,
                    marker(up)?,
                    marker(down)?,
                )?;
                ensure!(
                    !cold.contains(&(id, e)) || bytes <= pool.stride(),
                    "Spark writeback stride cannot hold layer {id} expert {e}"
                );
                if writeback.is_none() {
                    let price = Writeback::price(bytes, 1)?;
                    if price.stride == pool.stride() {
                        writeback = Some(price);
                    }
                }
            }
        }
        let writeback = writeback.context("Spark writeback stride matches no uniform expert")?;
        let prefix = format!(
            "nemochonk.spark{}.experts.{}.migration",
            config.rank,
            pool.pinned_layers()
        );
        let (repack, _) = writeback.layout(&prefix, config.rank)?;
        selection.verify_pool_rank(
            config.rank,
            live_session,
            RankLayout {
                resident: &resident,
                repack: &repack,
                writeback: &writeback,
            },
        )
    }
}

#[cfg(test)]
#[test]
fn capped_start_reconstructs_the_worker_rank_without_admitting_a_load() -> Result<()> {
    use super::fitq2_service_tests::{test_service_config, write_nemochonk_nano_fitq2_snapshot};
    use crate::shared::placement::fitq2_fixture::write_spark_fitq2_slot_package;
    use cuteafd_core::{Exl3RowPolicy, ExpertGeometry, SparkEndpoint, SparkIngress};
    use cuteafd_loader_io::formats::{
        exl3_storage::{FITQ_Q2K3P5, FITQ_Q3K2P5},
        fitq2::slots::SlotClass,
    };
    use cuteafd_loader_placement::{
        formats::fitq2::ExpertTileOrder,
        plan::{
            checkpoint::{CheckpointView, CoreView},
            fitq_prefill::Policy,
        },
    };
    use cuteafd_transport::worker_selection::ModelAdmission;
    use std::collections::BTreeSet;

    let dir = tempfile::tempdir()?;
    write_nemochonk_nano_fitq2_snapshot(dir.path(), Some(128), "fq3p5")?;
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;
    let mut config = test_service_config(
        dir.path().to_owned(),
        dir.path().join("libcuteafd_native.so"),
        None,
        2,
        1,
    )?;
    let experts = Experts::open(&config, &view, "nemochonk")?;
    let Experts::Fitq2(source) = &experts else {
        anyhow::bail!("expected native FITQ")
    };
    let g = ExpertGeometry::NEMOCHONK_NANO;
    let order = ExpertTileOrder::InputMajor;
    write_spark_fitq2_slot_package(
        &source.package_directory(&config)?,
        g,
        2,
        1,
        SlotClass::M,
        order,
        &Exl3RowPolicy::for_geometry(g).capacities(64)?,
        "bf16",
        false,
    )?;
    let model = ModelAdmission::new(
        vec![SparkEndpoint {
            ring_depth: None,
            capacity: 64,
            ingress: SparkIngress::Bf16,
            partial_reply_bytes: None,
        }],
        cuteafd_loader_plan::plan::layout::configured_spark_rings()?,
        cuteafd_core::SparkExecutions::admit(&[64], 64, 64, 1, &cuteafd_core::EXL3_CAPACITIES)?,
    )?;
    let selection = WorkerSelection::new(
        WorkerIdentity::from_view(&view, g, config.spark_world()?)?,
        &[3],
    )?
    .with_model(model)?
    .with_fitq_prefill(Policy::Exact)
    .with_expected_worker_sessions(vec![11, 12])?;
    let cold = BTreeSet::from([(3, 1)]);
    let resident = (0..2)
        .map(|rank| spark_pool_layout(&view, 2, rank, order, g.experts as usize, &[3], &cold))
        .collect::<Result<Vec<_>>>()?;
    let seal = |marker: usize, extra: u64| -> Result<WorkerSelection> {
        let bytes = fitq2_spark_share_bytes_for_codes(
            g.hidden as usize,
            g.intermediate as usize,
            2,
            false,
            marker as u32,
            marker as u32,
        )?;
        let price = Writeback::price(bytes + extra, 1)?;
        let arenas = (0..2)
            .map(|rank| price.layout(&format!("nemochonk.spark{rank}.experts.1.migration"), rank))
            .collect::<Result<Vec<_>>>()?;
        let ranks = resident
            .iter()
            .zip(&arenas)
            .map(|(resident, (repack, _))| RankLayout {
                resident,
                repack,
                writeback: &price,
            })
            .collect::<Vec<_>>();
        selection.clone().with_fitq_pool(1, order, &cold, &ranks)
    };
    let valid = seal(FITQ_Q2K3P5, 0)?;
    experts.verify_pool_selection(&config, &valid, 12)?;
    assert!(experts.verify_pool_selection(&config, &valid, 11).is_err());
    for rejected in [seal(FITQ_Q3K2P5, 0)?, seal(FITQ_Q2K3P5, 4096)?] {
        let err = experts
            .verify_pool_selection(&config, &rejected, 12)
            .unwrap_err();
        assert!(err.to_string().contains("writeback stride"), "{err:#}");
    }
    for (field, value, reason) in [
        ("pinned_layers", serde_json::json!(0), "routed suffix"),
        (
            "layout_digests",
            serde_json::json!(["a".repeat(64), "b".repeat(64)]),
            "digest mismatch",
        ),
    ] {
        let mut wire = serde_json::to_value(&valid)?;
        wire["fitq_pool"][field] = value;
        let err = experts
            .verify_pool_selection(&config, &serde_json::from_value(wire)?, 12)
            .unwrap_err();
        assert!(err.to_string().contains(reason), "{err:#}");
    }
    for sealed in [valid.clone(), valid.with_push_weights()] {
        assert!(experts.admit_selection(&mut config, &sealed).is_err());
        assert!(config.selected_layers.is_none() && config.model_admission.is_none());
    }
    experts.admit_selection(&mut config, &selection)?;
    Ok(())
}
