//! Dense keep-list and separate mounted exact arenas.
use super::*;
use crate::shared::memory::push_fitq2_dense::{
    self, DenseContract, DenseHostDemand, ExactOperand, PackedPlan,
};
use cuteafd_loader_placement::formats::trellis_core::CoreSplit;
use cuteafd_loader_qwen4::{
    families::qwen4::core, placement::families::qwen4::moe_plan::MountMode,
};

pub struct DenseAdmission {
    expected: BTreeMap<String, Vec<usize>>,
    pub layouts: [WeightArenaLayout; 2],
    pub exact: [PackedPlan; 2],
    pub host: [DenseHostDemand; 2],
}

impl DenseAdmission {
    pub fn contract(&self) -> DenseContract<'_> {
        Self::contract_for(&self.expected)
    }

    fn contract_for(expected: &BTreeMap<String, Vec<usize>>) -> DenseContract<'_> {
        DenseContract {
            expected,
            widths: core::COMPACT_CORE_WIDTHS,
            split: &|_| Some(CoreSplit::Whole),
        }
    }

    pub fn plan(
        view: &CheckpointView,
        catalog: &Qwen4Fitq2Catalog,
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
        let spec = catalog.exact_coordinator_spec();
        let (layouts_exact, _) = spec.arenas(&owners, 2, true)?;
        let [left, right] = layouts_exact
            .try_into()
            .map_err(|_| anyhow::anyhow!("missing TP2 exact layout"))?;
        let packed = |layout| {
            PackedPlan::new(view, layout, resident::native_operand_bytes(0), |name| {
                ExactOperand {
                    records: if name == "embedding.table" {
                        vec![format!("{PREFIX}embed_tokens.weight")]
                    } else if let Some(layer) = name.strip_suffix(".ple.scale") {
                        // Only deliver a physical scalar. A missing scale requires
                        // the mounted unit initializer and must fail closed here.
                        vec![format!(
                            "{layer}.ple.ple_embedding.ngram_embedding.weight_scale"
                        )]
                    } else {
                        name.split('+').map(str::to_owned).collect()
                    },
                    f32: spec.f32_operands.contains(name) || name.ends_with(".ple.scale"),
                }
            })
        };
        Ok(Self {
            exact: [packed(left)?, packed(right)?],
            expected,
            layouts,
            host,
        })
    }

    pub fn host_bytes(&self) -> Result<[usize; 2]> {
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
        admitted_host: [usize; 2],
        sets: Vec<[crate::shared::memory::push_fitq2::RtxSet; 2]>,
        tile_order: cuteafd_loader_placement::formats::fitq2::ExpertTileOrder,
    ) -> Result<Vec<crate::shared::memory::push_fitq2_exact::CoordinatorWeights<'d>>> {
        admission.load_fitq2_core_routed(
            peers,
            devices,
            self.layouts,
            Some(Self::contract_for(&self.expected)),
            Some(self.exact),
            admitted_host,
            sets,
            tile_order,
        )
    }

    pub fn concurrent_host_bytes(&self) -> Result<usize> {
        let [left, right] = self.host_bytes()?;
        left.checked_add(right)
            .context("Qwen4 FITQ dense host overflow")
    }
}

#[test]
#[ignore = "requires SparkNest Qwen4 FITQ checkpoint"]
fn real_spark_fitq2_qwen_dense() -> Result<()> {
    let snapshot =
        std::path::PathBuf::from(std::env::var_os("FITQ_QWEN4_SNAPSHOT").context("snapshot")?);
    let view = CheckpointView::select(&snapshot, CoreView::Original)?;
    let catalog = Qwen4Fitq2Catalog::open(&view)?;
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
        let mut signs = [
            std::collections::BTreeSet::new(),
            std::collections::BTreeSet::new(),
        ];
        let mut tails = [0; 2];
        let mut scratch = [0; 2];
        let owners = topology.layer_owners(cut)?;
        for p in catalog.core_projections.values() {
            let name = format!("{}.trellis", p.stem);
            let owner = cuteafd_loader_qwen4::families::qwen4::core_admission::stem_layer(&p.stem)
                .map_or(0, |layer| owners[layer]);
            // Derive packed sign bytes from catalog identities and expanded scratch
            // from logical shapes, independently of the push descriptor list.
            let [n, k] = p.shape;
            if signs[owner].insert(&p.sign_in) {
                tails[owner] += k / 8;
            }
            tails[owner] += n / 8;
            let block = match p.marker as usize {
                8 => 128 * k,
                cuteafd_loader_io::formats::exl3_storage::FITQ_Q4K6 => {
                    (65536 / 192 * 192).min(n * k * 6 / 8)
                }
                m => bail!("unexpected K3-cal-v5 marker {m}"),
            };
            scratch[owner] = scratch[owner].max(2 * n.max(k).max(block));
            assert!(plan.layouts[owner].view(&name).is_some(), "{name}");
            assert!(plan.layouts[1 - owner].view(&name).is_none(), "{name}");
        }
        let mounted =
            plan_fitq2_exact_coordinator_arenas(&view, &catalog.geometry, &owners, 2, true)?.0;
        for (rank, host) in plan.host.iter().enumerate() {
            let exact = plan.exact[rank].staging();
            let layout = plan.exact[rank].layout();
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
    }
    let mut mounted = topology;
    mounted.mount_mode = MountMode::DirectMount;
    assert!(DenseAdmission::plan(&view, &catalog, &mounted, None).is_err());
    Ok(())
}
