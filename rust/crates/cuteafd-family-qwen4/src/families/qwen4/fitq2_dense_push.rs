//! Dense keep-list and separate mounted exact arenas.
use super::*;
use crate::shared::memory::push_fitq2_dense::{
    self, DenseContract, DenseHostDemand, ExactOperand, PackedPlan,
};
use cuteafd_loader_placement::formats::trellis_core::CoreSplit;
use cuteafd_loader_qwen4::{
    families::qwen4::{core, fitq2::FITQ2_DENSE_WIDTHS},
    placement::families::qwen4::moe_plan::MountMode,
};

use super::super::fitq2_startup::OpenedFitq2;
use crate::shared::{
    experts::rtx::exl3::{Exl3Tp2Weights, fitq2::RtxRoutedPreflight},
    memory::{push_fitq2::RtxSet, push_fitq2_exact::CoordinatorWeights},
};

/// Independently admitted host staging on one coordinator rank.
#[derive(Clone, Copy, Debug)]
pub struct RankHostBudget {
    /// Dense and exact tables plus their peak shared staging scratch, in bytes.
    pub dense_and_exact: DenseHostDemand,
    /// Host bytes for validating routed signs before initialization.
    pub routed_tail: usize,
    /// Heap retained by the checked routed destination footprint.
    pub routed_coverage: usize,
    /// Peak pinned scratch for routed signs, descriptors and tile transforms, in bytes.
    pub routed_pinned: usize,
}

impl RankHostBudget {
    fn staging_bytes(self) -> Result<usize> {
        let peak = self
            .dense_and_exact
            .coordinator_pinned_peak(self.routed_pinned)?;
        self.dense_and_exact
            .staging
            .table_bytes
            .checked_add(self.routed_tail)
            .and_then(|n| n.checked_add(self.routed_coverage))
            .and_then(|n| n.checked_add(peak))
            .context("FITQ rank host staging overflow")
    }
}

/// One group owns both rank rings and keeps the packed and routed tails
/// live across Done. Admission and delivery use the same immutable budgets.
pub struct StartupPush<'v> {
    dense: DenseAdmission<'v>,
    budgets: [RankHostBudget; 2],
}

pub fn validate_qualification(topology: &Qwen4Fitq2Topology, draft: bool) -> Result<()> {
    ensure!(
        matches!(topology.mount_mode, MountMode::PushGroup),
        "FITQ push qualification requires SparkNest"
    );
    ensure!(
        topology.rtx_ranks == 2 && topology.has_spark_layers(),
        "FITQ push qualification requires TP2 with active Sparks"
    );
    ensure!(!draft, "FITQ push does not yet deliver draft weights");
    Ok(())
}

impl<'v> StartupPush<'v> {
    pub fn plan(opened: &'v OpenedFitq2) -> Result<Self> {
        use crate::shared::memory::push_fitq2::RoutedPush;
        let dense = DenseAdmission::plan(
            &opened.view,
            &opened.catalog,
            &opened.topology,
            opened.staging.split_cut,
        )?;
        let budget = |rank: usize| -> Result<RankHostBudget> {
            let layers = opened
                .staging
                .rtx_routed
                .get(rank)
                .context("missing FITQ RTX rank staging")?;
            ensure!(
                layers.len() == opened.topology.onboard_layers,
                "FITQ RTX routed staging count differs from topology"
            );
            let refs = layers.iter().map(|(_, layer)| layer).collect::<Vec<_>>();
            let (routed_tail, routed_pinned, routed_coverage) = if refs.is_empty() {
                (0, 0, 0)
            } else {
                let routed = RoutedPush::new(&refs, 0)?;
                (
                    routed.tail_bytes(),
                    routed.pinned_bytes(),
                    routed.coverage_bytes(opened.view.snapshot())?,
                )
            };
            Ok(RankHostBudget {
                dense_and_exact: DenseHostDemand {
                    staging: dense.host[rank].with_packed(&dense.exact[rank])?,
                    ..dense.host[rank]
                },
                routed_tail,
                routed_coverage,
                routed_pinned,
            })
        };
        let budgets = [budget(0)?, budget(1)?];
        Ok(Self { dense, budgets })
    }

    pub fn staging_bytes(&self) -> Result<u64> {
        let [left, right] = self.budgets;
        let bytes = left
            .staging_bytes()?
            .checked_add(right.staging_bytes()?)
            .context("FITQ TP2 host staging overflow")?;
        Ok(u64::try_from(bytes)?)
    }

    pub fn deliver<'d>(
        self,
        admission: crate::shared::placement::SparkAdmission,
        peers: &[std::net::SocketAddr],
        devices: &[Device<'d>],
        opened: &OpenedFitq2,
        preflight: &[RtxRoutedPreflight],
    ) -> Result<DeliveredCore<'d>> {
        self.dense.deliver(
            admission,
            peers,
            devices.try_into().context("FITQ push requires TP2")?,
            self.budgets,
            opened,
            preflight,
        )
    }
}

pub struct DeliveredCore<'d> {
    pub core: MountedFitq2Core<'d>,
    pub routed: Option<[Exl3Tp2Weights<'d>; 2]>,
}

struct Binding<'v> {
    view: &'v CheckpointView,
    cfg: &'v Qwen4Config,
    topology: Qwen4Fitq2Topology,
    owners: Vec<usize>,
    dense: Vec<Vec<DenseProjectionStaging>>,
    embedding: EmbedSource,
    embedding_bytes: usize,
    spec: &'v Qwen4Fitq2ExactCoordinatorSpec,
    exact_bytes: [usize; 2],
}

pub struct DenseAdmission<'v> {
    binding: Binding<'v>,
    expected: BTreeMap<String, Vec<usize>>,
    pub layouts: [WeightArenaLayout; 2],
    exact: [PackedPlan; 2],
    pub host: [DenseHostDemand; 2],
}

impl<'v> DenseAdmission<'v> {
    pub fn contract(&self) -> DenseContract<'_> {
        Self::contract_for(&self.expected)
    }

    fn contract_for(expected: &BTreeMap<String, Vec<usize>>) -> DenseContract<'_> {
        DenseContract {
            expected,
            widths: FITQ2_DENSE_WIDTHS,
            selection: None,
            split: &|_| Some(CoreSplit::Whole),
            headers: None,
        }
    }

    pub fn plan(
        view: &'v CheckpointView,
        catalog: &'v Qwen4Fitq2Catalog,
        topology: &Qwen4Fitq2Topology,
        split_cut: Option<usize>,
    ) -> Result<Self> {
        ensure!(
            topology.rtx_ranks == 2
                && topology.has_spark_layers()
                && matches!(topology.mount_mode, MountMode::PushGroup),
            "Qwen4 FITQ dense push requires TP2 with active Spark push"
        );
        let (_, dense) = Qwen4Fitq2StagingPlan::dense_by_owner(view, catalog, topology, split_cut)?;
        let layout = |rank: usize| {
            dense_staging_arena_layout(
                format!("qwen4moe:fitq2.core.rtx{rank}.weights"),
                &dense[rank],
            )
        };
        let layouts = [layout(0)?, layout(1)?];
        let expected = core::expected(&catalog.geometry);
        let host =
            push_fitq2_dense::host_demand(view, &layouts, Some(&Self::contract_for(&expected)))?;
        let owners = topology.layer_owners(split_cut)?;
        ensure!(
            catalog.view_fingerprint == view.fingerprint(),
            "FITQ catalog snapshot mismatch"
        );
        let spec = catalog.exact_coordinator_spec();
        let (layouts_exact, embedding_bytes) = spec.arenas(&owners, 2, true)?;
        // Check all view names, offsets and sizes before delivery. The private
        // packed plans move these exact layouts through ReadyArena::into_weights,
        // so binding never needs a duplicate map or another planning pass.
        {
            let (mounted, bytes) =
                plan_fitq2_exact_coordinator_arenas(view, &catalog.geometry, &owners, 2, true)?;
            ensure!(
                mounted == layouts_exact && bytes == embedding_bytes,
                "Qwen4 FITQ exact admission differs from mounted layout"
            );
        }
        let [left, right] = layouts_exact
            .try_into()
            .map_err(|_| anyhow::anyhow!("missing TP2 exact layout"))?;
        let packed = |layout| {
            PackedPlan::new(view, layout, resident::native_operand_bytes(0), |name| {
                let records = if name == "embedding.table" {
                    vec![format!("{PREFIX}embed_tokens.weight")]
                } else if let Some(layer) = name.strip_suffix(".ple.scale") {
                    let Some(key) = spec.ple_scale_record(layer) else {
                        return ExactOperand::UnitF32;
                    };
                    vec![key]
                } else {
                    name.split('+').map(str::to_owned).collect()
                };
                ExactOperand::Records {
                    records,
                    f32: spec.f32_operands.contains(name) || name.ends_with(".ple.scale"),
                }
            })
        };
        let cfg = &catalog.geometry;
        let name = format!("{PREFIX}embed_tokens.weight");
        let index = Fitq2ExactIndex::from_view(view, cfg.layers)?;
        let (part, bytes) = index.bf16_exact(&name, &[cfg.vocab_size, cfg.hidden])?;
        ensure!(
            bytes == embedding_bytes,
            "FITQ embedding admission mismatch"
        );
        let embedding = EmbedSource {
            path: view.snapshot().join(&part.shard),
            offset: part.byte_offset,
            vocab: cfg.vocab_size,
            hidden: cfg.hidden,
            snapshot: Some(view.snapshot().to_owned()),
            tensor_name: name,
        };
        Ok(Self {
            binding: Binding {
                view,
                cfg,
                topology: topology.clone(),
                owners,
                dense,
                embedding,
                embedding_bytes,
                spec,
                exact_bytes: [left.bytes(), right.bytes()],
            },
            exact: [packed(left)?, packed(right)?],
            expected,
            layouts,
            host,
        })
    }

    #[cfg(test)]
    fn host_bytes(&self) -> Result<[usize; 2]> {
        let rank_bytes = |rank: usize| self.host[rank].with_packed(&self.exact[rank])?.bytes();
        Ok([rank_bytes(0)?, rank_bytes(1)?])
    }

    /// Consume the two admitted arena layouts together. Publication waits
    /// for the same group commit as all routed sets and Spark workers.
    pub fn deliver<'d>(
        self,
        admission: crate::shared::placement::SparkAdmission,
        peers: &[std::net::SocketAddr],
        devices: [Device<'d>; 2],
        admitted_host: [RankHostBudget; 2],
        opened: &OpenedFitq2,
        preflight: &[RtxRoutedPreflight],
    ) -> Result<DeliveredCore<'d>> {
        ensure!(
            std::ptr::eq(self.binding.view, &opened.view)
                && std::ptr::eq(self.binding.cfg, &opened.catalog.geometry)
                && self.binding.topology == opened.topology
                && self.binding.owners == opened.topology.layer_owners(opened.staging.split_cut)?,
            "Qwen4 FITQ routed and dense admission differ"
        );
        opened.staging.verify_binding(
            &opened.view,
            &opened.catalog,
            &opened.topology,
            &opened.bank,
        )?;
        let (sets, targets) = if opened.topology.onboard_layers == 0 {
            ensure!(preflight.is_empty(), "unexpected RTX routed preflight");
            (Vec::new(), None)
        } else {
            let [left, right] = preflight else {
                bail!("expected two FITQ RTX preflights")
            };
            (
                vec![[
                    rank_set(opened, 0, left, admitted_host[0])?,
                    rank_set(opened, 1, right, admitted_host[1])?,
                ]],
                Some([
                    (left, opened.staging.rtx_routed[0].as_slice()),
                    (right, opened.staging.rtx_routed[1].as_slice()),
                ]),
            )
        };
        let ranks = admission.load_fitq2_core_routed(
            peers,
            devices,
            self.layouts,
            Some(Self::contract_for(&self.expected)),
            Some(self.exact),
            [
                admitted_host[0].dense_and_exact.staging.bytes()?,
                admitted_host[1].dense_and_exact.staging.bytes()?,
            ],
            sets,
            opened.bank.tile_order,
        )?;
        self.binding.bind(devices, ranks, targets)
    }

    #[cfg(test)]
    fn concurrent_host_bytes(&self) -> Result<usize> {
        let [left, right] = self.host_bytes()?;
        left.checked_add(right)
            .context("Qwen4 FITQ dense host overflow")
    }
}

fn rank_set(
    opened: &OpenedFitq2,
    rank: usize,
    plan: &RtxRoutedPreflight,
    host: RankHostBudget,
) -> Result<RtxSet> {
    let layers: Vec<_> = (0..opened.topology.onboard_layers).collect();
    let policy = opened.topology.routed_programs(
        opened.catalog.routed,
        opened.bank.resolved_prefill.rtx_routed,
    );
    plan.verify_mount(rank, opened.topology.bound_rows(), policy, &layers)?;
    let staged = &opened.staging.rtx_routed[rank];
    ensure!(
        staged.iter().map(|(id, _)| *id).eq(layers.iter().copied()),
        "FITQ RTX layer coverage changed"
    );
    RtxSet::new(
        opened.view.snapshot(),
        staged.iter().map(|(_, p)| p.clone()).collect(),
        plan.arena_bytes,
        host.routed_tail,
        host.routed_pinned,
    )
}

impl Binding<'_> {
    fn bind<'d>(
        self,
        devices: [Device<'d>; 2],
        ranks: Vec<CoordinatorWeights<'d>>,
        targets: Option<[(&RtxRoutedPreflight, &[(usize, RoutedLayerStaging)]); 2]>,
    ) -> Result<DeliveredCore<'d>> {
        ensure!(ranks.len() == 2, "expected two committed FITQ ranks");
        let mut arenas = Qwen4Fitq2CoreArenas {
            dense: Vec::new(),
            exact: Vec::new(),
            embedding_bytes: self.embedding_bytes,
        };
        ensure!(
            targets.is_some() == (self.topology.onboard_layers != 0),
            "FITQ RTX target coverage mismatch"
        );
        let mut routed = Vec::new();
        for (rank, weights) in ranks.into_iter().enumerate() {
            let device = devices[rank];
            let exact = weights
                .exact
                .context("missing committed FITQ exact arena")?;
            let layout = dense_staging_arena_layout(
                format!("qwen4moe:fitq2.core.rtx{rank}.weights"),
                &self.dense[rank],
            )?;
            verify_device_arena_matches_layout("dense", device, &weights.core, &layout)?;
            self.spec
                .verify_gpu_layout(&self.owners, rank, exact.layout())?;
            let owner = exact.allocation();
            ensure!(
                owner.device.id == device.id
                    && std::ptr::eq(owner.device.library, device.library)
                    && owner.raw_buffer().bytes == self.exact_bytes[rank]
                    && owner.buffer.bytes == self.exact_bytes[rank],
                "wrong committed FITQ exact owner for rank {rank}"
            );
            let mut sets = weights.routed.into_iter();
            if let Some(targets) = targets {
                let (plan, layers) = targets[rank];
                routed.push(Exl3Tp2Weights::adopt_fitq2(
                    device,
                    cuteafd_core::ExpertGeometry::QWEN4_MOE,
                    self.view,
                    plan,
                    layers,
                    sets.next().context("missing committed FITQ RTX target")?,
                )?);
            }
            ensure!(sets.next().is_none(), "extra committed FITQ RTX owners");
            arenas.dense.push(weights.core);
            arenas.exact.push(exact);
        }
        let routed = if targets.is_some() {
            Some(
                routed
                    .try_into()
                    .ok()
                    .context("missing FITQ RTX target rank")?,
            )
        } else {
            None
        };
        let core = assemble_core(
            devices[0].library,
            &devices,
            &arenas,
            self.view,
            self.cfg,
            &self.dense,
            &self.owners,
            CoreSource::Committed(self.embedding, self.spec),
        )?;
        Ok(DeliveredCore { core, routed })
    }
}

#[cfg(test)]
const REWRITE_WINDOW: usize = 96 << 20;

/// Derive packed sign tails and pinned staging independently from checkpoint shapes and layer ownership.
#[cfg(test)]
fn expected_dense_staging(catalog: &Qwen4Fitq2Catalog, owners: &[usize]) -> Result<([usize; 2], [usize; 2])> {
    use cuteafd_loader_io::formats::exl3_storage::{FITQ_FQ0P75, FITQ_Q4K6};
    use cuteafd_loader_qwen4::families::qwen4::core_admission::stem_layer;

    let mut signs = [std::collections::BTreeSet::new(), std::collections::BTreeSet::new()];
    let mut tails = [0; 2];
    let mut expanded = [0; 2];
    let mut rewrite = [0; 2];
    for p in catalog.core_projections.values() {
        let rank = stem_layer(&p.stem).map_or(0, |layer| owners[layer]);
        let [n, k] = p.shape;
        if signs[rank].insert(&p.sign_in) {
            tails[rank] += k / 8;
        }
        tails[rank] += n / 8;
        expanded[rank] = expanded[rank].max(2 * n.max(k));
        // push_finish batches readback and upload together across all reordered tiles.
        // Every Qwen4 piece (64 KiB blocks or 128 plain8 rows) fits within the cap.
        let payload = match p.marker as usize {
            4 => n * k / 2,
            8 => n * k,
            FITQ_Q4K6 => n * k * 6 / 8,
            FITQ_FQ0P75 => 0, // Planar bytes already have the device order.
            marker => bail!("unexpected dense marker {marker}"),
        };
        rewrite[rank] += 2 * payload;
    }
    // Unpacking signs and reordering tiles reuse the same pinned allocation.
    Ok((tails, std::array::from_fn(|r| expanded[r].max(rewrite[r].min(REWRITE_WINDOW)))))
}

#[test]
fn mixed_dense_push_prices_transform_windows_and_signs() -> Result<()> {
    use cuteafd_loader_qwen4::families::qwen4::fitq2::test_fixture::{
        Qwen4Fitq2FixtureSpec, write_mixed_dense_snapshot, write_qwen4_fitq2_snapshot,
    };
    for mixed in [false, true] {
        let dir = tempfile::tempdir()?;
        if mixed {
            write_mixed_dense_snapshot(dir.path())?;
        } else {
            let mut spec = Qwen4Fitq2FixtureSpec::for_flat(4);
            spec.core_code = "fq4";
            write_qwen4_fitq2_snapshot(dir.path(), &spec)?;
        }
        crate::shared::placement::fitq2_fixture::mark_namespace(dir.path())?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let catalog = Qwen4Fitq2Catalog::open(&view)?;
        let topology = Qwen4Fitq2Topology::new(2, 2, 0, catalog.geometry.layers, 2048, 1, 64, MountMode::PushGroup)?;
        // A single layer on the second rank exercises the uncapped sum across matrices.
        let uneven = mixed.then_some(Some(catalog.geometry.layers - 1));
        for cut in std::iter::once(None).chain(uneven) {
            let plan = DenseAdmission::plan(&view, &catalog, &topology, cut)?;
            let (tails, scratch) = expected_dense_staging(&catalog, &topology.layer_owners(cut)?)?;
            assert_eq!(scratch[0], REWRITE_WINDOW);
            assert_eq!(scratch[1] < REWRITE_WINDOW, cut.is_some());
            for (rank, host) in plan.host.iter().enumerate() {
                assert_eq!(host.tail, tails[rank]);
                assert_eq!(host.staging.staging_bytes, scratch[rank], "mixed={mixed}, cut={cut:?}, rank={rank}");
            }
        }
    }
    Ok(())
}

#[test]
fn planar_dense_push_prices_both_mounted_rank_layouts() -> Result<()> {
    use cuteafd_loader_io::formats::exl3_storage::{
        FITQ_FQ0P75, FITQ_Q2K3P5, FITQ_Q3K4P5, FITQ_Q3K5, FITQ_Q3K5P5,
    };
    use cuteafd_loader_placement::formats::fitq2::DenseTileTransform;
    use cuteafd_loader_qwen4::families::qwen4::fitq2::test_fixture::{
        Qwen4Fitq2FixtureSpec, write_qwen4_fitq2_snapshot,
    };

    for (code, marker) in [
        ("fq0p75", FITQ_FQ0P75),
        ("fq3p5", FITQ_Q2K3P5),
        ("fq4p5", FITQ_Q3K4P5),
        ("fq5", FITQ_Q3K5),
        ("fq5p5", FITQ_Q3K5P5),
    ] {
        let dir = tempfile::tempdir()?;
        let mut spec = Qwen4Fitq2FixtureSpec::for_flat(FITQ_Q2K3P5);
        spec.core_code = code;
        write_qwen4_fitq2_snapshot(dir.path(), &spec)?;
        crate::shared::placement::fitq2_fixture::mark_namespace(dir.path())?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let catalog = Qwen4Fitq2Catalog::open(&view)?;
        let topology = Qwen4Fitq2Topology::new(
            2, 2, 0, catalog.geometry.layers, 2048, 1, 64, MountMode::PushGroup,
        )?;
        // Admission prices each rank through the push recipe against its mounted layout.
        let plan = DenseAdmission::plan(&view, &catalog, &topology, None)?;
        for (rank, projections) in plan.binding.dense.iter().enumerate() {
            assert!(!projections.is_empty());
            assert!(projections.iter().all(|p| p.marker as usize == marker
                && p.tile_transform == DenseTileTransform::Planar));
            let demand = plan.host[rank];
            assert!(demand.tail > 0 && demand.staging.table_bytes >= demand.tail);
            // Planar payloads land directly. Only expanded signs need a staging buffer.
            let max_sign = projections.iter().flat_map(|p| p.local_shape).max().unwrap();
            assert_eq!(demand.staging.staging_bytes, max_sign * 2);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires two RTX GPUs, live Spark workers and CUTEAFD_QWEN_PUSH_ARGV"]
fn fitq2_tp2_push_device() -> Result<()> {
    use clap::Parser;
    #[derive(Parser)]
    struct Invocation {
        #[command(flatten)]
        engine: super::super::EngineArgs,
    }
    let argv: Vec<String> = serde_json::from_str(&std::env::var("CUTEAFD_QWEN_PUSH_ARGV")?)?;
    let args =
        Invocation::try_parse_from(std::iter::once("fitq2-push".to_owned()).chain(argv))?.engine;
    super::super::open(&args)?.qualify_fitq2_push(&args)
}

#[test]
#[ignore = "requires SparkNest Qwen4 FITQ checkpoint"]
fn real_spark_fitq2_qwen_dense() -> Result<()> {
    // Geometry is process-wide. Keep QWEN4_MOE out of the parent test binary,
    // including when --include-ignored runs the QWEN4 head-split cases.
    const CHILD: &str = "CUTEAFD_TEST_QWEN4_DENSE_PUSH_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "families::qwen4::fitq2_weights::dense_push::real_spark_fitq2_qwen_dense",
                "--ignored",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        ensure!(
            output.status.success() && stdout.contains("1 passed"),
            "Qwen4 dense push child failed ({})\n{stdout}\n{stderr}",
            output.status,
        );
        eprint!("{stderr}");
        return Ok(());
    }
    let snapshot =
        std::path::PathBuf::from(std::env::var_os("FITQ_QWEN4_SNAPSHOT").context("snapshot")?);
    let view = CheckpointView::select(&snapshot, CoreView::Original)?;
    let catalog = Qwen4Fitq2Catalog::open(&view)?;
    // Mutate descriptors from the real package only. The unit fallback
    // must never mask malformed physical scales or a missing E4M3 scale.
    {
        use cuteafd_loader_placement::formats::fitq2::plan_exact_staging;
        let mut staged = [plan_exact_staging(&view)?];
        let layer = catalog.geometry.ple_layers.first().context("PLE layer")?;
        let prefix = format!("{PREFIX}layers.{layer}");
        let key = catalog
            .exact_coordinator_spec()
            .ple_scale_record(&prefix)
            .context("PLE scale")?;
        let at = staged[0]
            .iter()
            .position(|r| r.record_name == key)
            .context("scale descriptor")?;
        staged[0][at].part.byte_length += 1;
        assert!(
            Fitq2ExactIndex::from_staging(&staged)?
                .ple_scale_exact(&prefix)
                .is_err()
        );
        staged[0][at].part.byte_length -= 1;
        staged[0][at].dtype = DType::F8E4M3;
        assert!(
            Fitq2ExactIndex::from_staging(&staged)?
                .ple_scale_exact(&prefix)
                .is_err()
        );
        staged[0].swap_remove(at);
        let shard = format!("{prefix}.ple.ple_embedding.ngram_embedding.shard_0.weight");
        let shard = staged[0]
            .iter()
            .position(|r| r.record_name == shard)
            .context("PLE shard")?;
        staged[0][shard].dtype = DType::F8E4M3;
        assert!(
            Fitq2ExactIndex::from_staging(&staged)?
                .ple_scale_exact(&prefix)
                .is_err()
        );
        staged[0][shard].dtype = DType::Bf16;
        assert!(
            Fitq2ExactIndex::from_staging(&staged)?
                .ple_scale_exact(&prefix)?
                .is_none()
        );
    }
    let topology = Qwen4Fitq2Topology::new(
        2,
        2,
        0,
        catalog.geometry.layers,
        2048,
        1,
        64,
        MountMode::PushGroup,
    )?;
    // Use only virtual extents for the real package. This checks binding
    // and owner lifetime, not payload delivery or numerical parity.
    let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.extent_only(&library)?;
    let devices = [0, 1].map(|id| Device {
        library: &library,
        id,
    });
    for device in devices {
        fixture.configure_memory(&library, device.id, 64 << 30)?;
    }
    for cut in [None, Some(catalog.geometry.layers / 3)] {
        let plan = DenseAdmission::plan(&view, &catalog, &topology, cut)?;
        let total = plan.concurrent_host_bytes()?;
        let bytes = plan.host_bytes()?;
        eprintln!(
            "cut {cut:?} dense host {bytes:?}, total {total}, {:?}",
            plan.host
        );
        assert_ne!(bytes[0], bytes[1]);
        assert_eq!(total, bytes.iter().sum::<usize>());
        let owners = topology.layer_owners(cut)?;
        let (tails, scratch) = expected_dense_staging(&catalog, &owners)?;
        for p in catalog.core_projections.values() {
            let name = format!("{}.trellis", p.stem);
            let owner = cuteafd_loader_qwen4::families::qwen4::core_admission::stem_layer(&p.stem)
                .map_or(0, |layer| owners[layer]);
            assert!(matches!(p.marker as usize, 8 | cuteafd_loader_io::formats::exl3_storage::FITQ_Q4K6));
            assert!(plan.layouts[owner].view(&name).is_some(), "{name}");
            assert!(plan.layouts[1 - owner].view(&name).is_none(), "{name}");
        }
        let mounted =
            plan_fitq2_exact_coordinator_arenas(&view, &catalog.geometry, &owners, 2, true)?.0;
        for (rank, host) in plan.host.iter().enumerate() {
            let exact = plan.exact[rank].staging();
            let layout = plan.exact[rank].layout();
            let mut views = layout.views().iter().collect::<Vec<_>>();
            views.sort_unstable_by_key(|(_, region)| region.offset());
            let mut regions = views
                .into_iter()
                .map(|(name, region)| (name.clone(), region.bytes()))
                .collect::<Vec<_>>();
            let (first, rest) = regions.split_first_mut().context("exact views")?;
            std::mem::swap(&mut first.0, &mut rest[0].0);
            let swapped = WeightArenaLayout::new(layout.id(), regions)?;
            assert_eq!(swapped.bytes(), layout.bytes());
            assert!(
                plan.binding
                    .spec
                    .verify_gpu_layout(&owners, rank, &swapped)
                    .is_err()
            );
            assert_eq!(layout, &mounted[rank]);
            assert_eq!(layout.view("embedding.table").is_some(), rank == 0);
            assert!(
                layout
                    .views()
                    .keys()
                    .any(|key| key.contains("in_proj_b.weight+"))
            );
            for &layer in &catalog.geometry.ple_layers {
                assert_eq!(
                    layout
                        .view(&format!("{PREFIX}layers.{layer}.ple.scale"))
                        .is_some(),
                    owners[layer] == rank
                );
            }
            assert_eq!(
                exact.staging_bytes,
                4 * catalog.geometry.gdn_conv_width() * catalog.geometry.conv_kernel
            );
            assert!(exact.table_bytes > 0);
            eprintln!("rank {rank} exact {} {exact:?}", layout.bytes());
            assert_eq!(
                bytes[rank],
                host.staging.table_bytes
                    + exact.table_bytes
                    + scratch[rank].max(exact.staging_bytes)
            );
            assert_eq!(host.tail, tails[rank]);
            assert_eq!(host.staging.staging_bytes, scratch[rank]);
            assert!(host.staging.table_bytes > host.tail);
        }
        let mut ranks = Vec::new();
        let tag = ArenaTag::weights("fitq2/coordinator");
        for (rank, device) in devices.into_iter().enumerate() {
            ranks.push(CoordinatorWeights {
                core: DeviceWeightArena::new(device, plan.layouts[rank].clone(), tag)?,
                exact: Some(DeviceWeightArena::new(device, mounted[rank].clone(), tag)?),
                routed: Vec::new(),
            });
        }
        let admitted = fixture.mapped_bytes(&library)?;
        assert!(admitted > 0);
        let delivered = plan.binding.bind(devices, ranks, None)?;
        assert!(delivered.routed.is_none());
        assert_eq!(delivered.core.dense_peak_transient_bytes, 0);
        assert_eq!(delivered.core.exact_peak_transient_bytes, 0);
        assert_eq!(
            delivered.core.model_weights.layers.len(),
            catalog.geometry.layers
        );
        super::super::weights::arena::probe(
            &library,
            &[0, 1],
            &delivered.core.model_weights,
            &delivered.core.embedding,
        )?;
        assert_eq!(fixture.mapped_bytes(&library)?, admitted);
        drop(delivered);
        assert_eq!(fixture.mapped_bytes(&library)?, 0);
    }
    let mut mounted = topology;
    mounted.mount_mode = MountMode::DirectMount;
    assert!(DenseAdmission::plan(&view, &catalog, &mounted, None).is_err());
    // Exercise the onboarded prefix with generated program metadata for this package.
    use cuteafd_loader_qwen4::families::qwen4::fitq2::test_fixture::install_fitq2_program_bank;
    cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::QWEN4_MOE)
        .map_err(|g| anyhow::anyhow!("geometry already {g:?}"))?;
    let dir = tempfile::tempdir_in(fixture.directory())?;
    let manifest = install_fitq2_program_bank(dir.path(), catalog.routed.class, true, false, 1, true)?;
    let topology = Qwen4Fitq2Topology::new(
        2,
        2,
        1,
        catalog.geometry.layers,
        2048,
        1,
        64,
        MountMode::PushGroup,
    )?;
    let bank = verify_program_bank(
        &catalog,
        &topology,
        &manifest,
        Request::Auto,
        SparkReplyFormat::Bf16,
        &[188, 188],
    )?;
    let staging = Qwen4Fitq2StagingPlan::build(
        &view,
        &catalog,
        &topology,
        None,
        bank.resolved_prefill,
        bank.tile_order,
    )?;
    let plans = super::super::fitq2_startup::preflight_fitq2_rtx_routed(
        &view,
        &catalog,
        &topology,
        &bank,
        &staging,
        &manifest,
        &[0, 1],
        &[usize::MAX; 2],
    )?;
    let opened = OpenedFitq2 {
        view,
        catalog,
        topology,
        bank,
        staging,
        spark_reply: SparkReplyFormat::Bf16,
    };
    check_routed_binding(&library, opened, &plans)?;
    assert_eq!(fixture.mapped_bytes(&library)?, 0);
    Ok(())
}

#[test]
fn fitq2_push_tables_survive_each_pinned_peak() -> Result<()> {
    let ring = crate::shared::experts::rtx::push::ring_bytes()?;
    for (dense, routed, peak) in [
        (1, 0, ring),
        (ring + 1, ring, ring + 1),
        (1, ring + 2, ring + 2),
    ] {
        let mut demand = DenseHostDemand::default();
        demand.staging.table_bytes = 37;
        demand.staging.staging_bytes = dense;
        let mut budget = RankHostBudget {
            dense_and_exact: demand,
            routed_tail: 13,
            routed_coverage: 7,
            routed_pinned: routed,
        };
        assert_eq!(budget.staging_bytes()?, peak + 37 + 13 + 7);
        budget.routed_coverage = usize::MAX;
        assert!(budget.staging_bytes().is_err());
    }
    Ok(())
}

/// Exercise binding and ownership on the real package's virtual extents.
/// The shared real_fitq2_push_initialize test verifies the delivered payload.
#[cfg(test)]
fn check_routed_binding(
    library: &NativeLibrary,
    mut opened: OpenedFitq2,
    plans: &[RtxRoutedPreflight],
) -> Result<()> {
    use crate::shared::memory::{
        push_fitq2::RoutedPush,
        weight_arena::{ArenaLayout, ExpectedCoverage, LoadingArena},
    };
    use cuteafd_loader_placement::formats::fitq2::rank_arena_layout;
    let devices = [0, 1].map(|id| Device { library, id });
    {
        let ring = crate::shared::experts::rtx::push::ring_bytes()?;
        let startup = StartupPush::plan(&opened)?;
        let mut expected = 0;
        for (rank, layers) in opened.staging.rtx_routed.iter().enumerate() {
            let refs = layers.iter().map(|(_, layer)| layer).collect::<Vec<_>>();
            let routed = RoutedPush::new(&refs, 0)?;
            let budget = startup.budgets[rank];
            assert!(budget.routed_coverage > 0);
            let core = startup.dense.host[rank].staging;
            let exact = startup.dense.exact[rank].staging();
            expected += core.table_bytes
                + exact.table_bytes
                + routed.tail_bytes()
                + budget.routed_coverage
                + ring
                    .max(core.staging_bytes)
                    .max(exact.staging_bytes)
                    .max(routed.pinned_bytes());
        }
        assert_eq!(startup.staging_bytes()?, expected as u64);
    }
    for (rank, plan) in plans.iter().enumerate() {
        let refs = [&opened.staging.rtx_routed[rank][0].1];
        let push = RoutedPush::new(&refs, 0)?;
        let host = RankHostBudget {
            dense_and_exact: DenseHostDemand::default(),
            routed_tail: push.tail_bytes(),
            routed_coverage: 0,
            routed_pinned: push.pinned_bytes(),
        };
        rank_set(&opened, rank, plan, host)?;
        let mut wrong = plan.clone();
        wrong.workspace.rows += 1;
        assert_eq!(
            rank_set(&opened, rank, &wrong, host)
                .unwrap_err()
                .to_string(),
            format!(
                "FITQ 2.0 RTX rank {rank} mount differs from preflight rank, rows, policy or layers"
            )
        );
        opened.staging.rtx_routed[rank][0].0 = 1;
        assert_eq!(
            rank_set(&opened, rank, plan, host).unwrap_err().to_string(),
            "FITQ RTX layer coverage changed"
        );
        opened.staging.rtx_routed[rank][0].0 = 0;
    }
    let targets = [0, 1].map(|rank| (&plans[rank], opened.staging.rtx_routed[rank].as_slice()));
    for extra in [true, false] {
        let dense = DenseAdmission::plan(&opened.view, &opened.catalog, &opened.topology, None)?;
        let mut ranks = Vec::new();
        for (rank, device) in devices.into_iter().enumerate() {
            let tag = ArenaTag::weights("fitq2/coordinator");
            let layout = rank_arena_layout(device.id, "fitq2", &[&targets[rank].1[0].1])?;
            let owner = || {
                let bytes = layout.bytes();
                LoadingArena::new(
                    device,
                    ArenaLayout::new([bytes], bytes)?.with_weights(layout.clone())?,
                    ExpectedCoverage::spans(&[]),
                    ArenaTag::experts("experts/rtx-onboard"),
                )?
                .done()?
                .initialize(|_| Ok(()))
            };
            let mut routed = vec![owner()?];
            if rank == 1 && extra {
                routed.push(owner()?);
            }
            ranks.push(CoordinatorWeights {
                core: DeviceWeightArena::new(device, dense.layouts[rank].clone(), tag)?,
                exact: Some(DeviceWeightArena::new(
                    device,
                    dense.exact[rank].layout().clone(),
                    tag,
                )?),
                routed,
            });
        }
        let result = dense.binding.bind(devices, ranks, Some(targets));
        if extra {
            assert_eq!(
                result
                    .err()
                    .context("accepted extra routed owner")?
                    .to_string(),
                "extra committed FITQ RTX owners"
            );
        } else {
            let pair = result?.routed.context("missing routed target pair")?;
            for (rank, weights) in pair.iter().enumerate() {
                assert_eq!(weights.device().id, devices[rank].id);
                assert_eq!(weights.layers(), &[0]);
                assert_eq!(weights.max_rows(), plans[rank].workspace.rows);
            }
        }
    }
    Ok(())
}
