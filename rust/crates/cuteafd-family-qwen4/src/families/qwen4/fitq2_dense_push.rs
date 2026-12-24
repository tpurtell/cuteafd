//! Dense keep-list only. Packed exact operands have a separate mounted arena.
use super::*;
use crate::shared::memory::push_fitq2_dense::{self, DenseContract, DenseHostDemand};
use cuteafd_loader_placement::formats::trellis_core::CoreSplit;
use cuteafd_loader_qwen4::{
    families::qwen4::core, placement::families::qwen4::moe_plan::MountMode,
};

pub struct DenseAdmission {
    expected: BTreeMap<String, Vec<usize>>,
    pub layouts: [WeightArenaLayout; 2],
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
        Ok(Self {
            expected,
            layouts,
            host,
        })
    }

    pub fn host_bytes(&self) -> Result<[usize; 2]> {
        Ok([self.host[0].staging.bytes()?, self.host[1].staging.bytes()?])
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
        for (rank, host) in plan.host.iter().enumerate() {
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
