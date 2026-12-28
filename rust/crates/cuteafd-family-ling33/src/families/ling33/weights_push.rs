//! The dense weights of all cards in one push group. The same [`fills`] as through the mount, so the same bytes.
use super::weights::{fills, transpose, write_inv_freq, Card, Convert, Fill, Weights};
use crate::shared::{
    experts::rtx::push::fitq2_group::{self, Fitq2Group, Selector},
    memory::{device::Allocation, push_fitq2_dense::{DenseContract, Initializer, Selection, Slice}},
    token_io::TokenEmbedding,
};
pub use crate::shared::experts::rtx::push::fitq2_group::Peers;
use anyhow::{ensure, Context, Result};
use cuteafd_loader_ling33::families::ling33::{catalog::CORE_WIDTHS, launch::Launch};
use cuteafd_loader_placement::{
    formats::fitq2::DenseProjectionStaging,
    plan::checkpoint::CheckpointView,
    serving_capacity::WeightArenaLayout,
};
use std::collections::BTreeMap;

fn select(card: &Card) -> Result<BTreeMap<String, Selection>> {
    let mut out = BTreeMap::new();
    for (region, fill) in fills(card)? {
        let selection = match fill {
            // The shared receiver decodes these itself.
            Fill::Rows => continue,
            Fill::Stored { sources, convert } => Selection {
                sources: sources.into_iter().map(|source| Slice { part: source.part, columns: 0..source.stride, stride: source.stride,
                    rows: source.rows }).collect(),
                initialize: match convert {
                    Convert::Copy => None,
                    Convert::Widen => Some(Initializer::WidenBf16),
                    Convert::Transpose(shape) => Some(Initializer::new(shape[0] * shape[1] * 2, move |_, head, out| {
                        transpose(head, shape, out);
                        Ok(())
                    })),
                },
            },
            Fill::InvFreq => {
                let (theta, dim) = (card.cfg.rope_theta, card.cfg.qk_rope_dim);
                Selection { sources: vec![], initialize: Some(Initializer::new(dim / 2 * 4, move |offset, _, out| {
                    write_inv_freq(theta, dim, offset / 4, out);
                    Ok(())
                })) }
            }
        };
        out.insert(region, selection);
    }
    Ok(out)
}

pub type Delivered<'d> = fitq2_group::Delivered<'d, Weights<'d>>;

pub struct Group<'p, const N: usize> {
    pub cards: [Card<'p>; N],
    /// The shape of every tensor.
    expected: BTreeMap<String, Vec<usize>>,
}

impl<'p, const N: usize> Group<'p, N> {
    pub fn of(launch: &'p Launch) -> Result<Self> {
        ensure!(launch.shape.gpus == N && launch.dense.cards.len() == N, "Ling-3.3 push group: {N} cards for a launch on {}", launch.shape.gpus);
        Ok(Self::new(std::array::from_fn(|gpu| Card::of(launch, gpu)), launch.catalog.dense_shapes()))
    }

    pub(super) fn new(cards: [Card<'p>; N], expected: BTreeMap<String, Vec<usize>>) -> Self { Self { cards, expected } }
}

impl<const N: usize> Fitq2Group<N> for Group<'_, N> {
    type Weights<'d> = Weights<'d>;
    fn view(&self) -> &CheckpointView { self.cards[0].view }
    fn layout(&self, rank: usize) -> &WeightArenaLayout { self.cards[rank].arena }

    fn selection(&self, view: &CheckpointView, rank: usize, staging: &[DenseProjectionStaging]) -> Result<BTreeMap<String, Selection>> {
        let card = &self.cards[rank];
        ensure!((card.gpu, card.gpus) == (rank, N) && card.view.snapshot() == view.snapshot()
            && card.view.fingerprint() == view.fingerprint(), "Ling-3.3 push group: card {rank} belongs to another launch");
        ensure!(staging == card.staging, "Ling-3.3 push group: card {rank}'s encoded matrices differ from its plan");
        select(card)
    }

    fn contract<'c>(&'c self, selection: &'c Selector<'c>) -> DenseContract<'c> {
        DenseContract { expected: &self.expected, widths: CORE_WIDTHS, split: &|stem| Card::split(N, stem), selection: Some(selection) }
    }

    fn bind<'d>(&self, rank: usize, views: BTreeMap<String, Allocation<'d>>) -> Result<Weights<'d>> {
        bind(&self.cards[rank], views)
    }
}

#[cfg(test)]
pub(super) fn adopt<'d>(card: &Card, arena: &crate::shared::memory::weight_arena::DeviceWeightArena<'d>) -> Result<Weights<'d>> {
    bind(card, fitq2_group::committed_views(card.gpu, card.arena, arena)?)
}

fn bind<'d>(card: &Card, exact: BTreeMap<String, Allocation<'d>>) -> Result<Weights<'d>> {
    Weights::bind(card, exact, |table| TokenEmbedding::pushed_bf16(card.cfg.vocab, card.cfg.hidden, table))
        .with_context(|| format!("card {}", card.gpu))
}
