//! Spark side of a single shared FITQ startup group.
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
use cuteafd_transport::worker_selection::push::{Offer, Placement};
use sha2::{Digest, Sha256};
use std::{net::TcpStream, path::Path, rc::Rc};

use crate::shared::memory::{load_timing::step, push_exl3::{CoordinatorRanks, validate_offer}};
use cuteafd_loader_placement::{
    formats::fitq2::ExpertTileOrder,
    placement::SparkAssignment,
    plan::{checkpoint::CheckpointView, fitq_decode::RoutedPrograms},
    push_load::{PushGroup, builder::CheckedPlan, namespace, proto::RankSpec},
};

// The residency fingerprint seals the named device views. Push also needs
// identical snapshot-relative physical ranges, sign records and transforms.
fn push_placement(rank: &Fitq2RankPlan, layers: &[&RoutedLayerStaging]) -> Result<Vec<Placement>> {
    ensure!(
        rank.placement.len() == layers.len(),
        "FITQ push placement layer count changed"
    );
    let mut placement = rank.placement.clone();
    let mut encoded = Vec::new();
    for (item, layer) in placement.iter_mut().zip(layers) {
        let mut hash = Sha256::new();
        hash.update(item.fingerprint.as_bytes());
        for projection in &layer.projections {
            encoded.clear();
            serde_json::to_writer(&mut encoded, projection)?;
            hash.update(&encoded);
        }
        item.fingerprint = format!("{:x}", hash.finalize());
    }
    Ok(placement)
}

pub(super) fn tag() -> ArenaTag<arena_class::Immutable> {
    ArenaTag::experts("experts/spark-fitq2")
}

pub(super) struct Delivery<'a> {
    pub(super) routed: RoutedPush<'a>,
    pub(super) layout: ArenaLayout,
    pub(super) expected: ExpectedCoverage,
}

// Opening the source validates the family catalog. GLM-5.4 also fixes
// both programs, including the staging of INT8 scales, in its routed bank.
fn check_push(source: &Fitq2SparkSource, programs: RoutedPrograms) -> Result<()> {
    match source.family {
        "qwen4_moe" if source.qwen4_catalog.is_some() => {}
        "deepseek_v41" if source.qwen4_catalog.is_none() => ensure!(
            !programs.c6_decode,
            "V4.1 FITQ Spark push does not support RTX C6 programs"
        ),
        "glm54" if source.qwen4_catalog.is_none() => ensure!(
            programs == cuteafd_loader_glm54::families::glm54::routed::PROGRAMS,
            "GLM-5.4 Spark push requires INT8 prefill and decode"
        ),
        "glm5_flash" | "hy4_flash" | "ling33" | "nemochonk" if source.qwen4_catalog.is_none() => {}
        family => anyhow::bail!("unsupported FITQ Spark push catalog for {family}"),
    }
    Ok(())
}

fn plan<'a>(
    config: &NativeExpertServiceConfig,
    source: &Fitq2SparkSource,
    layers: &'a [&'a RoutedLayerStaging],
    rank: &Fitq2RankPlan,
    root: &Path,
    device: i32,
) -> Result<Delivery<'a>> {
    check_push(
        source,
        config.fitq_programs.context("missing FITQ push programs")?,
    )?;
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
    delivery(root, &config.snapshot, config.world, group_rank, routed, layout)
}

mod capped;
pub use capped::checked_pool_push;

pub(super) fn plan_pool<'a>(
    pool: &'a cuteafd_loader_placement::formats::fitq2::SparkPoolLayout,
    selection_digest: &str,
    world: usize,
    rank: usize,
    budget: usize,
) -> Result<(Delivery<'a>, Offer, std::path::PathBuf)> {
    use cuteafd_loader_placement::formats::fitq2::RoutedPushSource;
    let (root, host) = namespace(pool.snapshot())?;
    let group_rank = u32::try_from(rank)?;
    let routed = RoutedPush::from_source(RoutedPushSource::pool(pool), group_rank)?;
    let layout = ArenaLayout::new([routed.device_bytes()], budget)?
        .with_validation(routed.tail_bytes(), routed.tail_bytes())?
        .with_weights(pool.arena().clone())?;
    let plan = delivery(&root, pool.snapshot(), world, group_rank, routed, layout)?;
    // Verify the builder's wire ranges independently against physical tiers
    // before any transfer. Initialization still verifies the delivered owner.
    let tail = plan.layout.logical_bytes().checked_sub(plan.layout.bytes())
        .context("Spark pool logical extent smaller than resident arena")?;
    plan.routed.verify_delivery(&plan.expected, plan.layout.bytes(), tail)?;
    let offer = Offer {
        rank,
        host,
        arena_bytes: u64::try_from(plan.layout.logical_bytes())?,
        placement: capped::placement(pool, rank, selection_digest)?,
    };
    Ok((plan, offer, root))
}

fn delivery<'a>(
    root: &Path,
    snapshot: &Path,
    world: usize,
    group_rank: u32,
    routed: RoutedPush<'a>,
    layout: ArenaLayout,
) -> Result<Delivery<'a>> {
    let mut arenas = vec![0; world];
    *arenas.get_mut(group_rank as usize).context("FITQ push rank outside world")? =
        u64::try_from(layout.logical_bytes())?;
    let mut builder = Builder::new(root, arenas);
    routed.append(&mut builder, snapshot)?;
    let checked = checked_shards(builder, root)?;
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
        let workspace = backend::fitq2_workspace(config, &prepared)?;
        let device = library.cuda_get_device()?;
        let delivery = step(Some(device), "plan this Spark", rank.resident_bytes as usize, || {
            plan(config, source, &layers, rank, root, device)
        })?;
        let resident = delivery.layout.bytes();
        // consume drains and releases its ring before the initializer allocates
        // pinned scratch. Only the packed signs span both phases.
        let ring = DEFAULT_SLOTS
            .checked_mul(DEFAULT_SLOT_BYTES)
            .context("Spark ring overflow")?;
        let pinned = delivery.routed.pinned_bytes();
        let tail = delivery.routed.tail_bytes();
        // The checked transport plan is gone. The live allocation sample
        // already includes the retained plan and coverage metadata; the
        // configured budget has to be charged for the coverage.
        let peak = super::spark_admission_budget_for_geometry(
            config,
            source.geometry,
            resident,
            0,
            delivery.routed.spark_pinned_peak()?,
            tail,
            workspace,
        )?;
        super::check_worker_peaks(
            config.rank,
            super::LoadPath::Push,
            peak.load_peak.checked_add(delivery.expected.heap_bytes()).context("FITQ Spark load peak overflow")?,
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
            placement: push_placement(rank, &layers)?,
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

#[cfg(test)]
impl<'a> Delivery<'a> {
    pub(super) fn land<'d>(
        self, library: &'d NativeLibrary, rank: usize, checked: &CheckedPlan, image: Vec<u8>,
    ) -> Result<(RoutedPush<'a>, DeliveredArena<'d>)> {
        use crate::shared::memory::{device::Device, weight_arena::LoadingArena};
        let device = Device { library, id: 0 };
        let Delivery { routed, layout, expected } = self;
        let bytes = layout.bytes();
        let mut owner = LoadingArena::new(device, layout, expected, tag())?;
        device.run(|| library.copy_h2d(owner.destination(0, bytes)?, &image[..bytes]))?;
        for entry in checked.plan.entries.iter().rev().filter(|entry| entry.rank as usize == rank) {
            let pattern = &checked.plan.patterns[entry.pattern as usize];
            for (_, dst) in pattern.runs() {
                let at = entry.dst_base + dst;
                if at < bytes as u64 {
                    owner.copied(at, pattern.run as u64)?;
                } else {
                    owner.copy_validation(at, &image[at as usize..at as usize + pattern.run as usize])?;
                }
            }
        }
        drop(image);
        Ok((routed, owner.done()?))
    }
}

/// A package on SparkNest: a real one, named by an environment variable, or a fixture's.
#[cfg(test)]
struct PushedPackage {
    root: std::path::PathBuf,
    view: CheckpointView,
    source: Fitq2SparkSource,
    tile_order: ExpertTileOrder,
}

#[cfg(test)]
impl PushedPackage {
    fn open(variable: &str, family: &str, tile_order: ExpertTileOrder) -> Result<Self> {
        let snapshot = std::path::PathBuf::from(std::env::var_os(variable).context("missing snapshot")?);
        let (root, _) = namespace(&snapshot)?;
        let view = CheckpointView::select(&snapshot, cuteafd_loader_placement::plan::checkpoint::CoreView::Original)?;
        let source = Fitq2SparkSource::open(&view, family)?;
        Ok(Self { root, view, source, tile_order })
    }

    fn qwen4() -> Result<Self> {
        Self::open("FITQ_QWEN4_SNAPSHOT", "qwen4_moe", ExpertTileOrder::N64Major)
    }

    fn config(&self, world: usize, rank: usize, layers: &[usize], programs: RoutedPrograms)
        -> Result<NativeExpertServiceConfig> {
        let mut cfg = super::fitq2_service_tests::test_service_config(
            self.view.snapshot().to_owned(), Default::default(), None, world, rank)?;
        cfg.selected_layers = Some(layers.to_vec());
        cfg.fitq_programs = Some(programs);
        // One Spark can't hold all layers of a large package, but its byte ranges are planned all the same.
        cfg.device_budget = usize::MAX >> 1;
        Ok(cfg)
    }

    fn group<'a>(&'a self, layers: &'a [usize], assignments: &'a [SparkAssignment], programs: RoutedPrograms)
        -> Fitq2SparkGroup<'a> {
        Fitq2SparkGroup { view: &self.view, family: self.source.family, layers, assignments, programs,
            tile_order: self.tile_order }
    }

    /// Land what rank `rank` of `world` receives and compare every view with the mounted loader's.
    fn check_delivery(&self, world: usize, rank: usize, selected: &[usize], programs: RoutedPrograms) -> Result<()> {
        let snapshot = self.view.snapshot();
        let cfg = self.config(world, rank, selected, programs)?;
        let (staged, plans) = self.source.plan_rank_staging(&cfg, self.tile_order)?;
        let layers = staged.iter().map(|(_, p)| p).collect::<Vec<_>>();
        let Delivery { routed, layout, expected } = plan(&cfg, &self.source, &layers, &plans, &self.root, 0)?;
        let mut arenas = vec![0; world];
        arenas[rank] = layout.logical_bytes() as u64;
        let mut builder = Builder::new(&self.root, arenas);
        routed.append(&mut builder, snapshot)?;
        let checked = builder.finish()?;
        let image = cuteafd_loader_placement::push_load::builder::test_helpers::land(&checked, &self.root).swap_remove(rank);
        self.check_received(rank, Delivery { routed, layout, expected }, &checked, image, &layers, plans.residencies)
    }

    fn check_received(
        &self,
        rank: usize,
        delivery: Delivery<'_>,
        checked: &CheckedPlan,
        image: Vec<u8>,
        layers: &[&RoutedLayerStaging],
        residencies: Vec<V41Exl3Residency>,
    ) -> Result<()> {
        use crate::shared::fitq2_staging::{HostArenaSink, stage_routed_layer};
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let bytes = delivery.layout.bytes();
        let (routed, owner) = delivery.land(&library, rank, checked, image)?;
        eprintln!("rank {rank} resident={bytes} tail={} pinned={}", routed.tail_bytes(), routed.pinned_bytes());
        let weights = initialize(owner, routed, layers, residencies)?;
        assert_eq!(weights.len(), layers.len());
        assert_eq!(weights.iter().map(Exl3Weights::resident_bytes).sum::<usize>(), bytes);
        for (weight, p) in weights.iter().zip(layers) {
            assert_eq!(weight.fitq2_tile_order(), Some(p.tile_order));
            let mut oracle = HostArenaSink::new(p.arena_layout("mounted")?);
            stage_routed_layer(self.view.snapshot(), p, &mut oracle)?;
            oracle.verify_complete()?;
            for (name, len) in &p.arena_regions {
                let mut actual = vec![0u8; *len];
                library.copy_d2h_quiescent(&mut actual, weight.buffer(name)?)?;
                ensure!(actual == oracle.view_bytes(name)?, "{name} differs from mount");
            }
        }
        Ok(())
    }

    /// The server's group holds exactly what each Spark plans for itself, and that is what the mounted loader reads:
    /// every pushed range lies within its reads, and the pushed bytes are the ones the views need.
    fn check_group(&self, world: usize, selected: &[usize], programs: RoutedPrograms)
        -> Result<(Vec<Offer>, Vec<SparkAssignment>)> {
        use cuteafd_loader_placement::formats::fitq2_jobs::{routed_units, staging_jobs};
        let snapshot = self.view.snapshot();
        let mut offers = Vec::new();
        let mut assignments = Vec::new();
        let mut workers = Vec::new();
        for rank in 0..world {
            let cfg = self.config(world, rank, selected, programs)?;
            let (staged, rp) = self.source.plan_rank_staging(&cfg, self.tile_order)?;
            let layers = staged.iter().map(|(_, p)| p).collect::<Vec<_>>();
            let delivery = plan(&cfg, &self.source, &layers, &rp, &self.root, 0)?;
            let arena_bytes = delivery.layout.logical_bytes() as u64;
            assignments.push(rp.spark_assignment(rank, Default::default())?);
            offers.push(Offer { rank, host: format!("spark{rank}"), arena_bytes, placement: push_placement(&rp, &layers)? });
            let mut arenas = vec![0; world];
            arenas[rank] = arena_bytes;
            let mut builder = Builder::new(&self.root, arenas);
            delivery.routed.append(&mut builder, snapshot)?;
            let worker = builder.finish()?;

            let mut reads = std::collections::BTreeMap::<_, Vec<(u64, u64)>>::new();
            for layer in &layers {
                for extent in staging_jobs(routed_units(&layer.projections)?).into_iter().flat_map(|job| job.extents) {
                    let file = std::fs::canonicalize(snapshot.join(extent.shard))?;
                    reads.entry(file).or_default().push((extent.file.start, extent.file.end));
                }
            }
            for ranges in reads.values_mut() {
                ranges.sort_unstable();
                ranges.dedup_by(|next, last| next.0 <= last.1 && { last.1 = last.1.max(next.1); true });
            }
            let mut pushed = 0;
            for entry in &worker.plan.entries {
                let file = std::fs::canonicalize(self.root.join(&worker.plan.files[entry.file as usize]))?;
                let ranges = reads.get(&file).with_context(|| format!("the mount does not read {file:?}"))?;
                let pattern = &worker.plan.patterns[entry.pattern as usize];
                for (src, _) in pattern.runs() {
                    let (start, end) = (entry.src_base + src, entry.src_base + src + pattern.run as u64);
                    let at = ranges.partition_point(|range| range.0 <= start);
                    ensure!(at > 0 && end <= ranges[at - 1].1, "{file:?} {start}..{end} is not in the mount's reads");
                    pushed += pattern.run as u64;
                }
            }
            let stored: usize = layers.iter().flat_map(|layer| &layer.projections)
                .map(|p| p.routed_payload_bytes().map(|(tiles, rows)| tiles + rows)).sum::<Result<usize>>()?;
            assert_eq!(pushed, (stored + delivery.routed.tail_bytes()) as u64);
            eprintln!("Spark rank {rank}/{world}: {} layers, {} entries, {pushed} bytes", layers.len(), worker.plan.entries.len());
            workers.push(worker);
        }
        let checked = self.group(selected, &assignments, programs).checked(&offers, None)?;
        for (rank, worker) in workers.iter().enumerate() {
            assert_eq!(worker.arenas[rank], checked.arenas[rank]);
            let mut entries = checked.plan.entries.iter().filter(|e| e.rank as usize == rank);
            assert!(!worker.plan.entries.is_empty());
            for expected in &worker.plan.entries {
                let actual = entries.next().context("missing rank entry")?;
                assert_eq!(checked.plan.files[actual.file as usize], worker.plan.files[expected.file as usize]);
                assert_eq!((actual.src_base, actual.dst_base), (expected.src_base, expected.dst_base));
                let a = &checked.plan.patterns[actual.pattern as usize];
                let b = &worker.plan.patterns[expected.pattern as usize];
                assert_eq!(a.run, b.run);
                assert_eq!(a.runs(), b.runs());
            }
            assert!(entries.next().is_none());
        }
        Ok((offers, assignments))
    }

    /// The server's group refuses offers that differ in any way from its own plan. `selected` has two layers or more.
    fn check_faults(&self, selected: &[usize], programs: RoutedPrograms, mut offers: Vec<Offer>, assignments: &[SparkAssignment])
        -> Result<()> {
        let group = self.group(selected, assignments, programs);
        let refused = |offers: &[Offer]| assert!(group.checked(offers, None).is_err());
        let (world, last) = (offers.len(), offers.len() - 1);
        group.checked(&offers, None)?;
        refused(&offers[..last]);
        let (mut staged, rp) = self.source.stage_rank(selected, world, last, usize::MAX, programs, self.tile_order)?;
        staged[0].1.projections[0].weights_part.byte_offset += 1;
        let layers = staged.iter().map(|(_, p)| p).collect::<Vec<_>>();
        let changed = push_placement(&rp, &layers)?;
        assert_ne!(offers[last].placement[0], changed[0]);
        assert_eq!(offers[last].placement[1], changed[1]);
        let original = std::mem::replace(&mut offers[last].placement, changed);
        refused(&offers);
        if world > 1 {
            offers[last].placement = offers[world / 2 - 1].placement.clone();
            refused(&offers);
        }
        offers[last].placement = original;
        offers[last].arena_bytes += 1;
        refused(&offers);
        offers[last].arena_bytes -= 1;
        offers[last].rank += 1;
        refused(&offers);
        offers[last].rank -= 1;
        offers[last].host.clear();
        refused(&offers);
        Ok(())
    }
}

/// The programs of `EXL3_PREFILL=exact` with INT8 decode.
#[cfg(test)]
fn int8_decode() -> RoutedPrograms {
    RoutedPrograms { decode: Policy::Int8, ..Policy::Exact.into() }
}

#[test]
fn fitq2_nemochonk_spark_push_accepts_worker_offers() -> Result<()> {
    let dir = tempfile::tempdir()?;
    super::fitq2_service_tests::write_nemochonk_nano_fitq2_snapshot(dir.path(), Some(128), "fq3p5")?;
    super::tests::sparknest_namespace(dir.path())?;
    let view = CheckpointView::select(dir.path(), cuteafd_loader_placement::plan::checkpoint::CoreView::Original)?;
    let source = Fitq2SparkSource::open(&view, "nemochonk")?;
    let package = PushedPackage { root: dir.path().canonicalize()?, view, source, tile_order: ExpertTileOrder::InputMajor };
    // Each worker runs check_push before its offer can join the coordinator's group.
    package.check_group(2, &[1, 3], Policy::Exact.into())?;
    Ok(())
}

#[test]
#[ignore = "requires SparkNest Qwen4 FITQ checkpoint and CPU lifetime fixture"]
fn real_spark_fitq2_delivery() -> Result<()> {
    let package = PushedPackage::qwen4()?;
    let mut cfg = package.config(8, 7, &[0, 2], Policy::Exact.into())?;
    let (staged, rank) = package.source.plan_rank_staging(&cfg, package.tile_order)?;
    let layers = staged.iter().map(|(_, p)| p).collect::<Vec<_>>();
    cfg.rank = 3;
    assert!(plan(&cfg, &package.source, &layers, &rank, &package.root, 0).is_err());
    cfg.rank = 7;
    cfg.selected_layers = Some(vec![0, 1]);
    assert!(plan(&cfg, &package.source, &layers, &rank, &package.root, 0).is_err());
    package.check_delivery(8, 7, &[0, 2], Policy::Exact.into())
}

#[test]
#[ignore = "requires both DeepSeek V4.1 FITQ checkpoints on SparkNest and CPU lifetime fixture"]
fn real_spark_v41_fitq2_mount_and_push() -> Result<()> {
    use cuteafd_loader_placement::families::deepseek_v41::v41_catalog::fitq2;
    for key in ["CUTEAFD_V41_FITQ2_260_SNAPSHOT", "CUTEAFD_V41_FITQ2_325_SNAPSHOT"] {
        let mut package = PushedPackage::open(key, fitq2::FAMILY, ExpertTileOrder::InputMajor)?;
        // Offers come from the role-only worker. Rebuild independently from
        // the full coordinator view in Fitq2SparkGroup::checked.
        let role = fitq2::routed_view(package.view.snapshot())?;
        package.source = Fitq2SparkSource::open(&role, fitq2::FAMILY)?;
        for programs in [Policy::Exact.into(), RoutedPrograms { prefill: Policy::Int8, decode: Policy::Int8, c6_decode: false }] {
            let (_, assignments) = package.check_group(4, &[0, 39], programs)?;
            assert!(assignments[0].resident_bytes > assignments[2].resident_bytes);
            for rank in [0, 3] {
                package.check_delivery(4, rank, &[0], programs)?;
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the GLM Flash FITQ 2.0 package on SparkNest"]
fn real_spark_fitq2_glm_flash() -> Result<()> {
    check_real_package(PushedPackage::open("CUTEAFD_TEST_GLMF_FITQ2_PACKAGE", "glm5_flash", ExpertTileOrder::InputMajor)?, &[1, 2, 4])
}

#[test]
#[ignore = "requires a Hy4-flash or Hy4.1-flash FITQ 2.0 package on SparkNest"]
fn real_spark_fitq2_hy4_flash() -> Result<()> {
    let package = PushedPackage::open("CUTEAFD_TEST_HY4F_FITQ2_PACKAGE", "hy4_flash", ExpertTileOrder::InputMajor)?;
    check_real_package(package, &cuteafd_loader_hy4::families::hy4_flash::fitq2::routed::SPARK_WORLDS)
}

/// The byte ranges of all expert layers in every world, and the real bytes of one layer of each code mix.
#[cfg(test)]
fn check_real_package(package: PushedPackage, worlds: &[usize]) -> Result<()> {
    let codes = cuteafd_loader_placement::formats::fitq2::fitq2_layer_codes(&package.view)?;
    let layers: Vec<_> = package.source.layer_prefixes.keys().copied().collect();
    let mut mixes = std::collections::BTreeMap::new();
    for (&layer, prefix) in &package.source.layer_prefixes {
        mixes.entry(codes.get(prefix).context("layer without codes")?.clone()).or_insert(layer);
    }
    eprintln!("code mixes and their first layers: {mixes:?}");
    if package.source.family == "glm5_flash" {
        assert!(mixes.keys().any(|mix| mix.contains(&cuteafd_loader_io::formats::exl3_storage::FITQ_Q3K5)));
    }
    for &world in worlds {
        package.check_group(world, &layers, int8_decode())?;
        for rank in 0..world {
            for &layer in mixes.values() {
                package.check_delivery(world, rank, &[layer], int8_decode())?;
            }
        }
    }
    Ok(())
}

/// Coordinator's independent inputs from admission and the selected Spark package.
/// Worker offers cannot choose the layer set, routed programs or tile order.
pub struct Fitq2SparkGroup<'a> {
    pub view: &'a CheckpointView,
    pub family: &'a str,
    pub layers: &'a [usize],
    pub assignments: &'a [SparkAssignment],
    pub programs: RoutedPrograms,
    pub tile_order: ExpertTileOrder,
}

impl Fitq2SparkGroup<'_> {
    fn checked(
        &self,
        offers: &[Offer],
        coordinator: Option<&CoordinatorRanks>,
    ) -> Result<CheckedPlan> {
        let world = self.assignments.len();
        ensure!(
            world > 0
                && offers.len().checked_sub(world) == Some(coordinator.map_or(0, |c| c.ranks)),
            "FITQ Spark push world differs from admission"
        );
        ensure!(
            offers
                .iter()
                .enumerate()
                .all(|(i, o)| o.rank == i && !o.host.is_empty() && o.arena_bytes > 0),
            "FITQ push requires ordered rank offers with hosts and arenas"
        );
        let source = Fitq2SparkSource::open(self.view, self.family)?;
        check_push(&source, self.programs)?;
        let snapshot = self.view.snapshot();
        let (root, host) = namespace(snapshot)?;
        ensure!(
            offers[world..].iter().all(|o| o.host == host),
            "FITQ coordinator host differs from the selected namespace"
        );
        let mut builder = Builder::new(&root, offers.iter().map(|o| o.arena_bytes).collect());
        // Keep only one rank's staging descriptors live while building the group.
        for (rank, (assignment, offer)) in self.assignments.iter().zip(offers).enumerate() {
            step(None, "group: plan one Spark", assignment.resident_bytes as usize, || -> Result<()> {
                let (staged, plan) = source.stage_rank(
                    self.layers,
                    world,
                    rank,
                    usize::try_from(assignment.resident_bytes)?,
                    self.programs,
                    self.tile_order,
                )?;
                let layers = staged.iter().map(|(_, p)| p).collect::<Vec<_>>();
                let routed = RoutedPush::new(&layers, u32::try_from(rank)?)?;
                ensure!(
                    assignment.resident_bytes == plan.resident_bytes
                        && u64::try_from(routed.device_bytes())? == plan.resident_bytes,
                    "FITQ Spark rank {rank} resident bytes differ from admission"
                );
                let logical = plan
                    .resident_bytes
                    .checked_add(u64::try_from(routed.tail_bytes())?)
                    .context("FITQ Spark arena overflow")?;
                validate_offer(
                    offer,
                    rank,
                    assignment,
                    &push_placement(&plan, &layers)?,
                    logical,
                )?;
                routed.append(&mut builder, snapshot)?;
                Ok(())
            })?;
        }
        if let Some(local) = coordinator {
            step(None, "group: plan the cards", 0, || (local.append)(&mut builder, None, &offers[world..]))?;
        }
        step(None, "group: check the plan", 0, || checked_shards(builder, &root))
    }

    /// Open one group after checking all Spark and optional local GPU offers.
    pub fn prepare(
        &self,
        offers: &[Offer],
        coordinator: Option<&CoordinatorRanks>,
        client: &PushClient,
    ) -> Result<PushGroup> {
        let checked = self.checked(offers, coordinator)?;
        let ranks = offers
            .iter()
            .map(|o| {
                Ok(RankSpec {
                    rank: u32::try_from(o.rank)?,
                    host: o.host.clone(),
                    arena_bytes: o.arena_bytes,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(step(None, "group: hand the plan to SparkNest", 0, || client.create_owned(ranks, checked.plan))?)
    }
}

fn checked_shards(builder: Builder, root: &Path) -> Result<CheckedPlan> {
    let checked = builder.finish()?;
    ensure!(
        checked
            .plan
            .files
            .iter()
            .all(|file| is_push_shard(&root.join(file))),
        "FITQ Spark source is not a SparkNest shard"
    );
    Ok(checked)
}

#[cfg(test)]
use cuteafd_loader_placement::plan::fitq_prefill::Policy;

#[test]
#[ignore = "requires SparkNest Qwen4 FITQ checkpoint"]
fn real_spark_fitq2_group() -> Result<()> {
    check_spark_group(Policy::Exact.into())
}

#[test]
#[ignore = "requires SparkNest Qwen4 FITQ checkpoint"]
fn real_spark_fitq2_group_int8_decode() -> Result<()> {
    // Exercise the shared group planner independently of family launch eligibility.
    check_spark_group(int8_decode())
}

#[cfg(test)]
fn check_spark_group(programs: RoutedPrograms) -> Result<()> {
    let package = PushedPackage::qwen4()?;
    let selected = [0, 2];
    let (offers, assignments) = package.check_group(8, &selected, programs)?;
    mixed_tp2(&package.group(&selected, &assignments, programs), &offers)?;
    package.check_faults(&selected, programs, offers, &assignments)
}

/// #1507: Hy4-flash and Hy4.1-flash in every world, from a package of real shapes. Prefill and decode choose the INT8
/// form of the experts apart, and the plan's price is what the receiver takes.
#[test]
fn hy4_flash_spark_push_groups_hold_what_the_mount_reads() -> Result<()> {
    use cuteafd_loader_hy4::families::hy4_flash::fitq2::{fixture, routed::SPARK_WORLDS};
    use cuteafd_loader_placement::push_load::{fitq2_spark_load, fitq2_spark_load_suffixes};
    let dir = tempfile::tempdir()?;
    fixture::write_with(dir.path(), |_| None, |_| {});
    let view = CheckpointView::select(dir.path(), cuteafd_loader_placement::plan::checkpoint::CoreView::Original)?;
    let source = Fitq2SparkSource::open(&view, "hy4_flash")?;
    let package = PushedPackage { root: dir.path().canonicalize()?, view, source, tile_order: ExpertTileOrder::InputMajor };
    crate::shared::memory::push_fitq2::register_spark_receiver();
    // The first and the last expert layer and one between, which have other codes.
    let selected = [1, 20, 41];
    // The bytes to load all of `selected`, checked against those the plan adds up layer by layer, and the reader's staging.
    let loading = |world, rank, programs| -> Result<(u64, u64)> {
        let (staged, plan) = package.source.stage_rank(&selected, world, rank, usize::MAX, programs, package.tile_order)?;
        let layers = staged.iter().map(|(_, p)| p).collect::<Vec<_>>();
        let whole = |n: usize| -> Result<u64> { Ok(fitq2_spark_load(package.view.snapshot(), &layers[layers.len() - n..])?.bytes()) };
        for (n, load) in fitq2_spark_load_suffixes(package.view.snapshot(), &layers).into_iter().enumerate() {
            assert_eq!(load, Ok(whole(n)?), "the last {n} layers, rank {rank} of {world}");
        }
        Ok((whole(layers.len())?, plan.transient_staging_bytes))
    };
    let (mounted, reader) = loading(2, 1, int8_decode())?;
    assert_eq!(mounted, reader, "a mounted package costs the reader's staging");
    super::tests::sparknest_namespace(dir.path())?;
    for world in SPARK_WORLDS {
        for programs in [Policy::Exact.into(), int8_decode()] {
            let (offers, assignments) = package.check_group(world, &selected, programs)?;
            package.check_faults(&selected, programs, offers, &assignments)?;
            for rank in 0..world {
                let cfg = package.config(world, rank, &selected, programs)?;
                let (staged, rp) = package.source.plan_rank_staging(&cfg, package.tile_order)?;
                let layers = staged.iter().map(|(_, p)| p).collect::<Vec<_>>();
                let delivery = plan(&cfg, &package.source, &layers, &rp, &package.root, 0)?;
                let ring = DEFAULT_SLOTS * DEFAULT_SLOT_BYTES;
                let takes = ring.max(delivery.routed.pinned_bytes()) + delivery.routed.tail_bytes() + delivery.expected.heap_bytes();
                assert_eq!(loading(world, rank, programs)?.0, takes as u64, "rank {rank} of {world}, {programs:?}");
            }
        }
    }
    // A layer whose shard can't be pushed rules out the splits that need it, and no other.
    let (mut staged, _) = package.source.stage_rank(&selected, 2, 0, usize::MAX, int8_decode(), package.tile_order)?;
    std::fs::copy(dir.path().join("config.json"), dir.path().join("unmarked"))?;
    staged[1].1.projections[0].weights_part.shard = "unmarked".into();
    let loads = fitq2_spark_load_suffixes(package.view.snapshot(), &staged.iter().map(|(_, p)| p).collect::<Vec<_>>());
    assert!(loads[..2].iter().all(|load| load.is_ok()) && loads[2] == loads[3], "{loads:?}");
    assert!(loads[2].as_ref().is_err_and(|why| why.contains("layers.20") && why.contains("unavailable FITQ push shard")), "{loads:?}");
    for bad in [0usize, 9] {
        let refused = package.source.stage_rank(&selected, bad, 0, usize::MAX, int8_decode(), package.tile_order);
        assert!(refused.err().with_context(|| format!("{bad} Sparks were staged"))?.to_string().contains(&format!("does not support world={bad}")));
    }
    Ok(())
}

#[cfg(test)]
fn mixed_tp2(group: &Fitq2SparkGroup<'_>, sparks: &[Offer]) -> Result<()> {
    use crate::shared::{
        experts::rtx::push::{CoordinatorExperts, CoordinatorPush, NoDense, PushStartupError},
        memory::{device::Device, push_fitq2::RtxSet},
    };
    use cuteafd_loader_placement::formats::fitq2::{
        plan_routed_layer_staging_ep,
    };
    use cuteafd_transport::worker_selection::push::{Begin, coordinate, offer};
    let view = group.view;
    let rank = |gpu| -> Result<RtxSet> {
        let layer = plan_routed_layer_staging_ep(
            view,
            "model.language_model.layers.1.mlp",
            2,
            gpu,
            1,
            0,
            false,
            false,
            ExpertTileOrder::InputMajor,
        )?;
        let refs = [&layer];
        let routed = RoutedPush::new(&refs, u32::try_from(sparks.len() + gpu)?)?;
        RtxSet::new(
            view.snapshot(),
            vec![layer.clone()].into(),
            routed.device_bytes(),
            routed.tail_bytes(),
            routed.pinned_bytes(),
        )
    };
    let experts = CoordinatorExperts::Fitq2(Box::new([rank(0)?, rank(1)?]));
    let (local, streams, ranks) = CoordinatorPush::prepare_view(view, None, 2, Some(experts))?;
    let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build()?;
    let library = fixture.load()?;
    let devices = [0, 1].map(|id| Device {
        library: &library,
        id,
    });
    use crate::shared::{
        experts::rtx::dense::{Operand, RankLayout},
        memory::push_fitq2_exact::exact_lands,
    };
    use cuteafd_loader_placement::{
        formats::fitq2::plan_exact_staging, serving_capacity::WeightArenaLayout,
    };
    use std::os::unix::fs::FileExt;
    let (root, _) = namespace(view.snapshot())?;
    let mut mounted = crate::shared::fitq2_staging::Fitq2SourceReader::new(view.snapshot());
    let records = plan_exact_staging(view)?;
    let mut names = records
        .iter()
        .filter(|r| r.part.byte_length <= 65536)
        .map(|r| (r.record_name.clone(), r.part.byte_length as usize))
        .take(2)
        .collect::<Vec<_>>();
    assert_eq!(names.len(), 2);
    let layout = WeightArenaLayout::new("exact", names.clone())?;
    let layouts = [layout.clone(), layout.clone()];
    names[0].1 += 1;
    let wrong_size = format!("{}: FITQ exact view differs from record", names[0].0);
    let err = exact_lands(
        view,
        &[layout.clone(), WeightArenaLayout::new("bad", names)?],
    )
    .unwrap_err();
    assert_eq!(err.to_string(), wrong_size);

    use cuteafd_loader_io::formats::{
        exl3_contract::{mtp, routed},
        fitq2::Kind,
    };
    let count = cuteafd_loader_placement::formats::fitq2::layers(view)?;
    let (encoded, _) = view
        .fitq2()
        .unwrap()
        .records
        .iter()
        .find(|(name, record)| {
            matches!(record.kind, Kind::Linear { .. }) && !mtp(name, count) && !routed(name)
        })
        .context("missing encoded FITQ backbone projection")?;
    let err = exact_lands(
        view,
        &[
            WeightArenaLayout::new("encoded", [(encoded.clone(), 1)])?,
            layout.clone(),
        ],
    )
    .unwrap_err();
    assert_eq!(
        err.to_string(),
        format!("{encoded}: expected active FITQ exact weight")
    );
    let lands = exact_lands(view, &layouts)?;
    let mut backing = vec![0u8; layout.view_bytes()];
    let plans = lands
        .iter()
        .zip(devices)
        .map(|(lands, device)| {
            let buffer = cuteafd_ffi::CuteafdDeviceBuffer {
                ptr: backing.as_mut_ptr().cast(),
                bytes: backing.len(),
                device_id: device.id,
                flags: 0,
            };
            let operand = Operand {
                device: device.id,
                buffer,
                bytes: buffer.bytes,
                lands: lands.clone(),
            };
            Ok(RankLayout::new(vec![operand], vec![], device.id)?.plan())
        })
        .collect::<Result<Vec<_>>>()?;
    let base = plans[0].base;
    let dense = Some(Ok((plans, vec![NoDense, NoDense])));
    let mut drivers = Vec::new();
    let mut workers = Vec::new();
    for spark in sparks {
        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let mut stream = TcpStream::connect(listener.local_addr()?)?;
        drivers.push(listener.accept()?.0);
        let spark = spark.clone();
        workers.push(std::thread::spawn(move || offer(&mut stream, Some(spark))));
    }
    drivers.extend(streams);
    // Use the real coordinator's loopback offers. Decline before hub creation
    // so the CPU fixture exercises the required-delivery abort path.
    let mut checked = false;
    let (received, driven) =
        local.receive_sets_with::<NoDense, _>(devices.to_vec(), None, sparks.len(), dense, || {
            let mut drivers = drivers;
            coordinate(&mut drivers, |offers| {
                let mixed = group.checked(offers, Some(&ranks))?;
                let first = sparks.len();
                assert_eq!(mixed.arenas.len(), first + 2);
                let mut files = std::collections::HashMap::new();
                for rank in first..first + 2 {
                    assert_eq!(mixed.arenas[rank], offers[rank].arena_bytes);
                    let entries = mixed
                        .plan
                        .entries
                        .iter()
                        .filter(|e| e.rank as usize == rank);
                    let exact = entries
                        .clone()
                        .filter(|e| e.dst_base < base)
                        .collect::<Vec<_>>();
                    assert_eq!(exact.len(), lands[rank - first].len());
                    for (rect, at) in &lands[rank - first] {
                        let entry = exact.iter().find(|e| e.dst_base == *at as u64).unwrap();
                        assert_eq!(entry.src_base, rect.base);
                        let record = records.iter().find(|r| r.record_name == rect.name).unwrap();
                        let target = layout.view(&record.record_name).unwrap();
                        assert_eq!(entry.dst_base, target.offset() as u64);
                        let mut expected = vec![0u8; target.bytes()];
                        mounted.read_exact_at(&record.part, 0, &mut expected)?;
                        let pushed = &mut backing[*at..*at + target.bytes()];
                        let file = match files.entry(entry.file) {
                            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                            std::collections::hash_map::Entry::Vacant(e) => {
                                e.insert(std::fs::File::open(
                                    root.join(&mixed.plan.files[entry.file as usize]),
                                )?)
                            }
                        };
                        file.read_exact_at(pushed, entry.src_base)?;
                        assert_eq!(pushed, expected.as_slice());
                        assert_eq!(
                            mixed.plan.patterns[entry.pattern as usize].run as usize,
                            rect.bytes()
                        );
                    }
                    assert!(
                        mixed
                            .plan
                            .entries
                            .iter()
                            .any(|entry| entry.rank as usize == rank && entry.dst_base >= base)
                    );
                }
                eprintln!(
                    "FITQ mixed entries={} arenas={:?}",
                    mixed.plan.entries.len(),
                    mixed.arenas
                );
                let mut changed = offers.to_vec();
                changed[first].arena_bytes += 1;
                assert!(
                    group
                        .checked(&changed, Some(&ranks))
                        .err()
                        .unwrap()
                        .to_string()
                        .contains("admitted arenas")
                );
                changed[first].arena_bytes -= 1;
                changed[first + 1].placement = offers[0].placement.clone();
                assert!(
                    group
                        .checked(&changed, Some(&ranks))
                        .err()
                        .unwrap()
                        .to_string()
                        .contains("admitted arenas")
                );
                changed[first + 1].placement.clear();
                changed[first].host.push('x');
                assert!(group.checked(&changed, Some(&ranks)).is_err());
                checked = true;
                anyhow::bail!("mixed refusal")
            })
        });
    driven?;
    for worker in workers {
        assert!(
            matches!(worker.join().unwrap()?, Begin::Declined(reason) if reason.contains("mixed refusal"))
        );
    }
    assert!(checked);
    assert!(matches!(
        received.err().unwrap().downcast_ref::<PushStartupError>(),
        Some(PushStartupError::Uncommitted(Some(cause))) if cause.contains("mixed refusal")
    ));
    Ok(())
}

#[test]
fn glm54_spark_push_checks_physical_selection_and_extent() -> Result<()> {
    use cuteafd_loader_glm54::families::glm54::{routed::PROGRAMS, testing};
    use cuteafd_loader_placement::plan::checkpoint::CoreView;

    let dir = tempfile::tempdir()?;
    testing::write_experts(dir.path(), testing::expert_code);
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;
    let source = Fitq2SparkSource::open(&view, "glm54")?;
    let selected = [3, 25, 77];
    let tile_order = ExpertTileOrder::N64Major;
    let mut assignments = Vec::new();
    let mut offers = Vec::new();
    for rank in 0..2 {
        let mut cfg = super::fitq2_service_tests::test_service_config(
            dir.path().to_owned(),
            Default::default(),
            None,
            2,
            rank,
        )?;
        cfg.selected_layers = Some(selected.to_vec());
        cfg.fitq_programs = Some(PROGRAMS);
        let (staged, rp) = source.plan_rank_staging(&cfg, tile_order)?;
        let layers = staged.iter().map(|(_, p)| p).collect::<Vec<_>>();
        let prepare =
            |cfg: &NativeExpertServiceConfig| plan(cfg, &source, &layers, &rp, dir.path(), 0);
        if rank == 0 {
            assert_eq!(
                prepare(&cfg)
                    .err()
                    .expect("invalid plan accepted")
                    .to_string(),
                "not a SparkNest namespace"
            );
            super::tests::sparknest_namespace(dir.path())?;
        }
        let delivery = prepare(&cfg)?;
        let arena_bytes = delivery.layout.logical_bytes() as u64;
        assert_eq!(
            arena_bytes,
            rp.resident_bytes + delivery.routed.tail_bytes() as u64
        );
        assert!(delivery.routed.tail_bytes() > 0);
        assignments.push(rp.spark_assignment(rank, Default::default())?);
        offers.push(Offer {
            rank,
            host: format!("spark{rank}"),
            arena_bytes,
            placement: push_placement(&rp, &layers)?,
        });
        cfg.fitq_programs = Some(Policy::Exact.into());
        assert_eq!(
            prepare(&cfg)
                .err()
                .expect("invalid plan accepted")
                .to_string(),
            "GLM-5.4 Spark push requires INT8 prefill and decode"
        );
        cfg.fitq_programs = Some(PROGRAMS);
        cfg.selected_layers = Some(vec![3, 26, 77]);
        assert_eq!(
            prepare(&cfg)
                .err()
                .expect("invalid plan accepted")
                .to_string(),
            "FITQ Spark layer or rank differs from selection"
        );
        cfg.selected_layers = Some(selected.to_vec());
        cfg.device_budget = rp.resident_bytes as usize - 1;
        assert_eq!(
            prepare(&cfg)
                .err()
                .expect("invalid plan accepted")
                .to_string(),
            format!(
                "rank weight arena needs {} bytes, admitted {}",
                rp.resident_bytes, cfg.device_budget
            )
        );
    }
    let group = Fitq2SparkGroup {
        view: &view,
        family: "glm54",
        layers: &selected,
        assignments: &assignments,
        programs: PROGRAMS,
        tile_order,
    };
    let checked = group.checked(&offers, None)?;
    for offer in &offers {
        assert_eq!(checked.arenas[offer.rank], offer.arena_bytes);
        ExpectedCoverage::from_plan(&checked, offer.rank as u32)?;
    }
    offers[1].arena_bytes -= 1;
    assert_eq!(
        group
            .checked(&offers, None)
            .err()
            .expect("invalid offer accepted")
            .to_string(),
        "worker-reported push placement differs from admitted balanced residency"
    );
    offers[1].arena_bytes += 1;
    offers[0].placement[0].fingerprint.push('x');
    assert_eq!(
        group
            .checked(&offers, None)
            .err()
            .expect("invalid offer accepted")
            .to_string(),
        "worker-reported push placement differs from admitted balanced residency"
    );
    Ok(())
}

#[cfg(test)]
#[path = "push_fitq2_dev_tests.rs"]
mod ragged_dev_tests;
