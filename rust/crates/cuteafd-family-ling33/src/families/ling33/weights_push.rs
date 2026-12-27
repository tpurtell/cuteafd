//! The dense weights of all cards in one push group. The same [`fills`] as through the mount, so the same bytes.
use super::weights::{fills, transpose, write_inv_freq, Card, Convert, Fill, Weights};
use crate::shared::{
    experts::rtx::push::load_fitq2_alone,
    memory::{
        device::Device,
        push_fitq2::RtxSet,
        push_fitq2_dense::{self, DenseContract, DenseHostDemand, Initializer, Selection, Slice},
        weight_arena::{DeviceWeightArena, ReadyArena},
    },
    placement::SparkAdmission,
    token_io::TokenEmbedding,
};
use anyhow::{ensure, Context, Result};
use cuteafd_loader_ling33::families::ling33::{catalog::CORE_WIDTHS, launch::Launch};
use cuteafd_loader_placement::{
    formats::fitq2::{DenseProjectionStaging, ExpertTileOrder},
    plan::checkpoint::CheckpointView,
    serving_capacity::WeightArenaLayout,
};
use std::{collections::BTreeMap, net::SocketAddr};

fn select(card: &Card) -> Result<BTreeMap<String, Selection>> {
    let mut out = BTreeMap::new();
    for (region, fill) in fills(card)? {
        let selection = match fill {
            // The shared receiver decodes these itself.
            Fill::Rows => continue,
            Fill::Stored { sources, convert } => Selection {
                sources: sources.into_iter().map(|source| Slice { part: source.part, stride: source.stride, rows: source.rows,
                    columns: if let Convert::Columns { from, to, .. } = convert { from..to } else { 0..source.stride } }).collect(),
                initialize: match convert {
                    Convert::Copy | Convert::Columns { .. } => None,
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

/// Who receives beside the cards.
pub enum Peers<'p> {
    Sparks { admission: SparkAdmission, peers: &'p [SocketAddr] },
    /// The cards hold every expert.
    None,
}

pub struct Delivered<'d> {
    pub weights: Weights<'d>,
    /// The card's experts, one arena per set.
    pub routed: Vec<ReadyArena<'d>>,
}

pub struct Group<'p, const N: usize> {
    pub cards: [Card<'p>; N],
    /// The shape of every tensor.
    expected: BTreeMap<String, Vec<usize>>,
    /// Of a FITQ package's experts.
    tile_order: Option<ExpertTileOrder>,
}

type Selector<'c> = dyn Fn(&CheckpointView, usize, &[DenseProjectionStaging]) -> Result<BTreeMap<String, Selection>> + 'c;

impl<'p, const N: usize> Group<'p, N> {
    pub fn of(launch: &'p Launch) -> Result<Self> {
        ensure!(launch.shape.gpus == N && launch.dense.cards.len() == N, "Ling-3.3 push group: {N} cards for a launch on {}", launch.shape.gpus);
        Ok(Self { tile_order: launch.bank.fitq().map(|bank| bank.tile_order),
            ..Self::new(std::array::from_fn(|gpu| Card::of(launch, gpu)), launch.catalog.dense_shapes()) })
    }

    pub(super) fn new(cards: [Card<'p>; N], expected: BTreeMap<String, Vec<usize>>) -> Self { Self { cards, expected, tile_order: None } }

    pub(super) fn selection(&self, view: &CheckpointView, rank: usize, staging: &[DenseProjectionStaging]) -> Result<BTreeMap<String, Selection>> {
        let card = &self.cards[rank];
        ensure!((card.gpu, card.gpus) == (rank, N) && card.view.snapshot() == view.snapshot()
            && card.view.fingerprint() == view.fingerprint(), "Ling-3.3 push group: card {rank} belongs to another launch");
        ensure!(staging == card.staging, "Ling-3.3 push group: card {rank}'s encoded matrices differ from its plan");
        select(card)
    }

    pub(super) fn contract<'c>(&'c self, selection: &'c Selector<'c>) -> DenseContract<'c> {
        DenseContract { expected: &self.expected, widths: CORE_WIDTHS, split: &|stem| Card::split(N, stem), selection: Some(selection) }
    }

    pub fn layouts(&self) -> [WeightArenaLayout; N] { self.cards.map(|card| card.arena.clone()) }

    /// Host memory of every card's receiver, without its ring.
    pub fn demand(&self) -> Result<[DenseHostDemand; N]> {
        push_fitq2_dense::host_demand(self.cards[0].view, &self.layouts(),
            Some(&self.contract(&|view, rank, staging| self.selection(view, rank, staging))))
    }

    /// Pushes everything. `admitted` are the host bytes of [`Self::demand`] in the plan, `sets` the experts of the cards.
    pub fn deliver<'d>(&self, peers: Peers, devices: [Device<'d>; N], admitted: [usize; N], sets: Vec<[RtxSet; N]>)
        -> Result<Vec<Delivered<'d>>> {
        let count = sets.len();
        let selection = |view: &CheckpointView, rank: usize, staging: &[DenseProjectionStaging]| self.selection(view, rank, staging);
        let contract = self.contract(&selection);
        let owners = match peers {
            Peers::Sparks { admission, peers } => admission.load_fitq2_core_routed(peers, devices, self.layouts(), Some(contract), None, admitted, sets,
                self.tile_order.context("Ling-3.3 pushes FITQ experts of another package")?)?,
            Peers::None => load_fitq2_alone(self.cards[0].view, devices, self.layouts(), contract, admitted, sets)?,
        };
        ensure!(owners.len() == N, "Ling-3.3 push group: {} of {N} cards", owners.len());
        owners.into_iter().enumerate().map(|(rank, owners)| {
            ensure!(owners.exact.is_none() && owners.routed.len() == count && owners.core.allocation().device.id == devices[rank].id,
                "Ling-3.3 push group: card {rank} received other weights than planned");
            Ok(Delivered { weights: adopt(&self.cards[rank], &owners.core)?, routed: owners.routed })
        }).collect()
    }
}

/// Each view keeps the arena alive.
pub(super) fn adopt<'d>(card: &Card, arena: &DeviceWeightArena<'d>) -> Result<Weights<'d>> {
    ensure!(arena.layout() == card.arena, "Ling-3.3 push group: card {}'s arena differs from its plan", card.gpu);
    let exact = card.arena.views().iter().map(|(name, extent)| Ok((name.clone(), arena.view(name, extent.bytes())?)))
        .collect::<Result<_>>()?;
    Weights::bind(card, exact, |table| TokenEmbedding::pushed_bf16(card.cfg.vocab, card.cfg.hidden, table))
        .with_context(|| format!("card {}", card.gpu))
}
