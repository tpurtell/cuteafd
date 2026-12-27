//! Coordinator core delivery. Bind committed arena views without reopening the checkpoint.
use super::*;
use crate::shared::{
    memory::{
        push_fitq2::RtxSet,
        push_fitq2_dense::{self, DenseContract, Initializer, Selection, Slice},
        weight_arena::ReadyArena,
    },
    placement::SparkAdmission,
};
use cuteafd_loader_glm54::families::glm54::launch::Launch;
use cuteafd_loader_placement::formats::fitq2::DenseProjectionStaging;
use std::net::SocketAddr;

fn select(
    catalog: &Catalog,
    view: &CheckpointView,
    card: &DenseCard,
    rank: usize,
    gpus: usize,
    context: usize,
) -> Result<BTreeMap<String, Selection>> {
    let cfg = &catalog.cfg;
    let mut selections = BTreeMap::new();
    for fill in fills(catalog, view, card, rank, gpus)? {
        match fill {
            Fill::Slice {
                region,
                at,
                part,
                stride,
                rows,
                columns,
            } => {
                let selected = selections.entry(region).or_insert_with(|| Selection {
                    sources: vec![],
                    initialize: None,
                });
                ensure!(
                    at == selected
                        .sources
                        .iter()
                        .map(|s| s.rows.len() * s.columns.len())
                        .sum::<usize>(),
                    "non-contiguous GLM-5.4 operand"
                );
                selected.sources.push(Slice {
                    part,
                    stride,
                    rows,
                    columns,
                });
            }
            Fill::KvB {
                tensor,
                part,
                heads,
            } => {
                let (nope, latent) = (cfg.qk_nope_head_dim, cfg.kv_lora_rank);
                let key = nope * latent * 2;
                let stride = key + cfg.v_head_dim * latent * 2;
                for (half, columns) in [0..key, key..stride].into_iter().enumerate() {
                    let source = Slice {
                        part: part.clone(),
                        stride,
                        rows: heads.clone(),
                        columns,
                    };
                    let initialize = (half == 0).then(|| {
                        Initializer::new(key, move |_, input, out| {
                            split_head(input, nope, latent, out);
                            Ok(())
                        })
                    });
                    selections.insert(
                        format!("{tensor}.{}", KV_B[half]),
                        Selection {
                            sources: vec![source],
                            initialize,
                        },
                    );
                }
            }
            Fill::Rows { .. } => {} // The shared receiver decodes these directly.
            Fill::Angles => {
                let dim = cfg.qk_rope_head_dim;
                ensure!(
                    context > 0
                        && card
                            .arena
                            .view("cos_sin")
                            .context("missing RoPE table")?
                            .bytes()
                            == context * dim * 4,
                    "GLM-5.4 RoPE extent changed"
                );
                let theta = cfg.rope_theta as f32;
                let block = context.min(1 << 16);
                let initialize = Initializer::new(block * dim * 4, move |offset, _, out| {
                    write_angles(dim, theta, offset / (dim * 4), out);
                    Ok(())
                });
                selections.insert(
                    "cos_sin".into(),
                    Selection {
                        sources: vec![],
                        initialize: Some(initialize),
                    },
                );
            }
        }
    }
    Ok(selections)
}

fn split<const N: usize>(stem: &str) -> Option<CoreSplit> {
    core_split(stem, AttentionPlacement::Context)
        .map(|split| if N == 1 { CoreSplit::Whole } else { split })
}

pub struct Delivered<'d> {
    pub weights: Weights<'d>,
    pub routed: Vec<ReadyArena<'d>>,
}

pub struct Group<'a, const N: usize> {
    launch: &'a Launch,
    expected: BTreeMap<String, Vec<usize>>,
}

impl<'a, const N: usize> Group<'a, N> {
    pub fn new(launch: &'a Launch) -> Result<Self> {
        ensure!(
            matches!(N, 1 | 2) && launch.dense.cards.len() == N && launch.shape.gpus == N,
            "GLM-5.4 group size differs from launch"
        );
        let expected = launch
            .catalog
            .tensors
            .iter()
            .map(|(name, t)| (name.clone(), t.shape.clone()))
            .collect();
        Ok(Self { launch, expected })
    }

    fn selection(
        &self,
        view: &CheckpointView,
        rank: usize,
        staging: &[DenseProjectionStaging],
    ) -> Result<BTreeMap<String, Selection>> {
        let launch = self.launch;
        ensure!(
            launch.view.snapshot() == view.snapshot()
                && launch.view.fingerprint() == view.fingerprint(),
            "GLM-5.4 group checkpoint differs from launch"
        );
        let card = &launch.dense.cards[rank];
        ensure!(
            staging == card.staging,
            "GLM-5.4 group staging differs from launch"
        );
        select(&launch.catalog, view, card, rank, N, launch.shape.context)
    }

    fn contract<'c>(
        &'c self,
        selection: &'c dyn Fn(
            &CheckpointView,
            usize,
            &[DenseProjectionStaging],
        ) -> Result<BTreeMap<String, Selection>>,
    ) -> DenseContract<'c> {
        DenseContract {
            expected: &self.expected,
            widths: catalog::CORE_WIDTHS,
            split: &split::<N>,
            selection: Some(selection),
            headers: None,
        }
    }

    fn layouts(&self) -> [cuteafd_loader_placement::serving_capacity::WeightArenaLayout; N] {
        std::array::from_fn(|rank| self.launch.dense.cards[rank].arena.clone())
    }

    pub fn demand(&self) -> Result<[push_fitq2_dense::DenseHostDemand; N]> {
        push_fitq2_dense::host_demand(
            &self.launch.view,
            &self.layouts(),
            Some(
                &self.contract(&|view, rank, projections| self.selection(view, rank, projections)),
            ),
        )
    }

    pub fn deliver<'d>(
        self,
        admission: SparkAdmission,
        peers: &[SocketAddr],
        devices: [Device<'d>; N],
        admitted_host: [usize; N],
        sets: Vec<[RtxSet; N]>,
    ) -> Result<Vec<Delivered<'d>>> {
        let count = sets.len();
        let delivered = admission.load_fitq2_core_routed(
            peers,
            devices,
            self.layouts(),
            Some(self.contract(&|view, rank, projections| self.selection(view, rank, projections))),
            None,
            admitted_host,
            sets,
            self.launch.bank.tile_order,
        )?;
        ensure!(delivered.len() == N, "GLM-5.4 group rank count changed");
        let adopt = |rank: usize,
                     owners: crate::shared::memory::push_fitq2_exact::CoordinatorWeights<'d>|
         -> Result<_> {
            let card = &self.launch.dense.cards[rank];
            ensure!(
                owners.exact.is_none()
                    && owners.routed.len() == count
                    && owners.core.layout() == &card.arena
                    && owners.core.allocation().device.id == devices[rank].id,
                "GLM-5.4 delivered owners differ from admission"
            );
            // Each view retains the shared backing after the arena handle drops.
            let exact = card
                .arena
                .views()
                .iter()
                .map(|(name, extent)| Ok((name.clone(), owners.core.view(name, extent.bytes())?)))
                .collect::<Result<_>>()?;
            let catalog = &self.launch.catalog;
            let weights = Weights::bind(catalog, card, rank, exact, |table| {
                TokenEmbedding::pushed_bf16(catalog.cfg.vocab_size, catalog.cfg.hidden, table)
            })?;
            Ok(Delivered {
                weights,
                routed: owners.routed,
            })
        };
        delivered
            .into_iter()
            .enumerate()
            .map(|(rank, owners)| adopt(rank, owners))
            .collect()
    }
}

#[cfg(test)]
#[test]
fn group_prices_both_cards_from_the_selected_package() -> Result<()> {
    use crate::families::glm54::fixture_tests::Deployment;
    use cuteafd_loader_plan::plan::MediaMode;
    use rustix::fs::{XattrFlags, setxattr};
    let deployment = Deployment::new(2, MediaMode::Off)?;
    let launch = &deployment.planned.launch;
    setxattr(
        launch.view.snapshot(),
        "user.sparknest.cluster",
        br#"{"me":"test"}"#,
        XattrFlags::empty(),
    )?;
    let group = Group::<2>::new(launch)?;
    ensure!(group.demand().is_err());
    setxattr(
        launch.view.snapshot().join("model.safetensors"),
        "user.sparknest.hosts",
        br#"["test"]"#,
        XattrFlags::empty(),
    )?;
    for rank in group.demand()? {
        ensure!(rank.staging.bytes()? > 0);
    }
    Ok(())
}

#[cfg(test)]
#[path = "weights_push_tests.rs"]
mod tests;
