//! Spark side of a single shared FITQ startup group. Keep detached from
//! startup until coordinator selection and end-to-end qualification land.
use super::{
    Fitq2SparkSource, NativeExpertServiceConfig, backend, modules::Fitq2PreparedRank, push,
};
use crate::shared::{
    experts::exl3::{Exl3Weights, fitq2},
    memory::{
        push_exl3::Fitq2RankPlan,
        push_fitq2::RoutedPush,
        weight_arena::{ArenaLayout, DeliveredArena, ExpectedCoverage},
    },
};
use anyhow::{Context, Result, ensure};
use cuteafd_core::memory_layout::{ArenaTag, arena_class};
use cuteafd_ffi::{
    NativeLibrary,
    push_ring::{DEFAULT_SLOT_BYTES, DEFAULT_SLOTS},
};
use cuteafd_loader_placement::{
    V41Exl3Residency,
    formats::fitq2::RoutedLayerStaging,
    push_load::{PushClient, builder::Builder, is_push_shard},
};
use cuteafd_transport::worker_selection::push::Offer;
use std::{net::TcpStream, path::Path, rc::Rc};

fn tag() -> ArenaTag<arena_class::Immutable> {
    ArenaTag::experts("experts/spark-fitq2")
}

struct Delivery<'a> {
    routed: RoutedPush<'a>,
    layout: ArenaLayout,
    expected: ExpectedCoverage,
}

fn plan<'a>(
    config: &NativeExpertServiceConfig,
    source: &Fitq2SparkSource,
    layers: &'a [&'a RoutedLayerStaging],
    rank: &Fitq2RankPlan,
    root: &Path,
    device: i32,
) -> Result<Delivery<'a>> {
    let selected = config.resident_layers(source.geometry.layers as usize)?;
    let (ep, tp) = source.ep_tp(config.world)?;
    ensure!(
        config.snapshot == source.view.snapshot()
            && config.rank < config.world
            && (rank.ep_groups, rank.routed_tp) == (ep, tp)
            && selected.len() == layers.len()
            && rank.residencies.len() == layers.len()
            && rank.placement.len() == layers.len(),
        "FITQ Spark selection differs from prepared rank"
    );
    for ((layer, p), residency) in selected.into_iter().zip(layers).zip(&rank.residencies) {
        ensure!(
            p.spark
                && p.world == tp
                && p.rank == config.rank % tp
                && matches!(residency.layer, cuteafd_loader_placement::V41Exl3Layer::Backbone(id) if id == layer)
                && source.layer_prefixes.get(&layer) == Some(&p.layer_prefix),
            "FITQ Spark layer or rank differs from selection"
        );
        fitq2::verify_fitq2_ep_expert_block(
            p,
            config.rank / tp,
            ep,
            source.geometry.experts as usize,
        )?;
    }
    let group_rank = u32::try_from(config.rank)?;
    let routed = RoutedPush::new(layers, group_rank)?;
    let bytes = usize::try_from(rank.resident_bytes)?;
    ensure!(
        routed.device_bytes() == bytes,
        "FITQ Spark resident extent changed"
    );
    let layout = ArenaLayout::new([bytes], config.device_budget)?
        .with_validation(routed.tail_bytes(), routed.tail_bytes())?
        .with_weights(fitq2::rank_arena_layout(device, "spark-fitq2", layers)?)?;
    let mut arenas = vec![0; config.world];
    arenas[config.rank] = u64::try_from(layout.logical_bytes())?;
    let mut builder = Builder::new(root, arenas);
    routed.append(&mut builder, &config.snapshot)?;
    let checked = builder.finish()?;
    ensure!(
        checked
            .plan
            .files
            .iter()
            .all(|file| is_push_shard(&root.join(file))),
        "FITQ Spark source is not a SparkNest shard"
    );
    let expected = ExpectedCoverage::from_plan(&checked, group_rank)?;
    Ok(Delivery {
        routed,
        layout,
        expected,
    })
}

fn initialize<'d>(
    delivered: DeliveredArena<'d>,
    routed: RoutedPush<'_>,
    layers: &[&RoutedLayerStaging],
    residencies: Vec<V41Exl3Residency>,
) -> Result<Vec<Exl3Weights<'d>>> {
    let ready = routed.initialize(delivered, routed.pinned_bytes())?;
    fitq2::bind_fitq2_layers(
        ready.into_weights(tag())?,
        layers.iter().copied().zip(residencies).collect(),
    )
}

#[allow(dead_code)] // #1224: backend::load_fitq2 still refuses push.
pub(super) fn load<'d>(
    library: &'d NativeLibrary,
    source: &Fitq2SparkSource,
    config: &NativeExpertServiceConfig,
    prepared: Fitq2PreparedRank,
    stream: &mut TcpStream,
) -> Result<(backend::Weights<'d>, usize)> {
    let layers = prepared
        .staged_layers
        .iter()
        .map(|(_, p)| p)
        .collect::<Vec<_>>();
    let rank = &prepared.rank_plan;
    let (delivery, credentials) = push::plan_offer(&config.snapshot, stream, |root, host| {
        let workspace = backend::fitq2_workspace(source, config, &prepared)?;
        let delivery = plan(
            config,
            source,
            &layers,
            rank,
            root,
            library.cuda_get_device()?,
        )?;
        let resident = delivery.layout.bytes();
        // consume drains and releases its ring before the initializer allocates
        // pinned scratch. Only the packed signs span both phases.
        let ring = DEFAULT_SLOTS
            .checked_mul(DEFAULT_SLOT_BYTES)
            .context("Spark ring overflow")?;
        let pinned = delivery.routed.pinned_bytes();
        let tail = delivery.routed.tail_bytes();
        // The checked transport plan is gone. The live allocation sample
        // already includes the retained plan and coverage metadata.
        let peak = super::spark_admission_budget_for_geometry(
            config,
            source.geometry,
            resident,
            0,
            ring.max(pinned),
            tail,
            workspace,
        )?;
        super::check_worker_peaks(
            config.rank,
            super::LoadPath::Push,
            peak.load_peak,
            peak.serve_peak,
            config.device_budget,
        )?;
        super::admit_worker_peak(
            library,
            config.rank,
            super::LoadPath::Push,
            peak.load_peak,
            peak.serve_peak,
        )?;
        tracing::info!(
            rank = config.rank,
            resident,
            coverage_bytes = delivery.expected.heap_bytes(),
            ring,
            pinned,
            tail,
            workspace,
            "FITQ Spark push admitted"
        );
        let offer = Offer {
            rank: config.rank,
            host: host.into(),
            arena_bytes: delivery.layout.logical_bytes() as u64,
            placement: rank.placement.clone(),
        };
        Ok((delivery, offer))
    })?
    .context("FITQ Spark push requires SparkNest")?;
    let Delivery {
        layout,
        expected,
        routed,
    } = delivery;
    let remaining = config.device_budget - layout.bytes();
    let weights = push::required_receive(push::receive_covered_arena(
        library,
        layout,
        expected,
        config.rank,
        &PushClient::default(),
        stream,
        credentials,
        tag(),
        |owner| {
            push::catch_startup("FITQ initialization", || {
                initialize(owner, routed, &layers, prepared.rank_plan.residencies)
            })
        },
    ))?
    .context("FITQ Spark group did not commit")?;
    Ok((backend::Weights::Exl3(Rc::new(weights)), remaining))
}

#[test]
#[ignore = "requires SparkNest Qwen4 FITQ checkpoint and CPU lifetime fixture"]
fn real_spark_fitq2_delivery() -> Result<()> {
    use crate::shared::{
        fitq2_staging::{HostArenaSink, stage_routed_layer},
        memory::{device::Device, weight_arena::LoadingArena},
    };
    use cuteafd_loader_placement::{
        formats::fitq2::ExpertTileOrder,
        plan::{
            checkpoint::{CheckpointView, CoreView},
            fitq_prefill::Policy,
        },
        push_load::{builder::test_helpers::land, namespace},
    };
    let snapshot = std::path::PathBuf::from(
        std::env::var_os("FITQ_QWEN4_SNAPSHOT").context("missing snapshot")?,
    );
    let (root, _) = namespace(&snapshot)?;
    let view = CheckpointView::select(&snapshot, CoreView::Original)?;
    let source = Fitq2SparkSource::open(&view, "qwen4_moe")?;
    let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build()?;
    let library = fixture.load()?;
    let device = Device {
        library: &library,
        id: 0,
    };
    let mut cfg = super::fitq2_service_tests::test_service_config(
        snapshot.clone(),
        Default::default(),
        None,
        8,
        7,
    )?;
    cfg.selected_layers = Some(vec![0, 2]);
    cfg.fitq_prefill = Some(Policy::Exact);
    let (staged, rank) = source.plan_rank_staging(&cfg, ExpertTileOrder::N64Major)?;
    let layers = staged.iter().map(|(_, p)| p).collect::<Vec<_>>();
    cfg.rank = 3;
    assert!(plan(&cfg, &source, &layers, &rank, &root, 0).is_err());
    cfg.rank = 7;
    cfg.selected_layers = Some(vec![0, 1]);
    assert!(plan(&cfg, &source, &layers, &rank, &root, 0).is_err());
    cfg.selected_layers = Some(vec![0, 2]);
    let Delivery {
        routed,
        layout,
        expected,
    } = plan(&cfg, &source, &layers, &rank, &root, 0)?;
    let bytes = layout.bytes();
    let mut arenas = vec![0; 8];
    arenas[7] = layout.logical_bytes() as u64;
    let mut builder = Builder::new(&root, arenas);
    routed.append(&mut builder, &snapshot)?;
    let checked = builder.finish()?;
    let image = land(&checked, &root).pop().unwrap();
    let mut owner = LoadingArena::new(device, layout, expected, tag())?;
    device.run(|| library.copy_h2d(owner.destination(0, bytes)?, &image[..bytes]))?;
    for entry in checked.plan.entries.iter().rev() {
        assert_eq!(entry.rank, 7);
        let pattern = &checked.plan.patterns[entry.pattern as usize];
        for (_, dst) in pattern.runs() {
            let at = entry.dst_base + dst;
            if at < bytes as u64 {
                owner.copied(at, pattern.run as u64)?;
            } else {
                owner
                    .copy_validation(at, &image[at as usize..at as usize + pattern.run as usize])?;
            }
        }
    }
    eprintln!(
        "Spark rank 7/8 resident={bytes} tail={} pinned={}",
        routed.tail_bytes(),
        routed.pinned_bytes()
    );
    let weights = initialize(owner.done()?, routed, &layers, rank.residencies)?;
    assert_eq!(weights.len(), layers.len());
    assert_eq!(
        weights
            .iter()
            .map(Exl3Weights::resident_bytes)
            .sum::<usize>(),
        bytes
    );
    for (weight, p) in weights.iter().zip(layers) {
        assert_eq!(weight.fitq2_tile_order(), Some(p.tile_order));
        let mut oracle = HostArenaSink::new(p.arena_layout("mounted")?);
        stage_routed_layer(&snapshot, p, &mut oracle)?;
        oracle.verify_complete()?;
        for (name, len) in &p.arena_regions {
            let mut actual = vec![0u8; *len];
            library.copy_d2h_quiescent(&mut actual, weight.buffer(name)?)?;
            ensure!(
                actual == oracle.view_bytes(name)?,
                "{name} differs from mount"
            );
        }
    }
    Ok(())
}
