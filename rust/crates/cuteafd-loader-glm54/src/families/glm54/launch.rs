//! One launch of a package: its catalog and every program it runs, checked from files, and what they allocate.
//!
//! The memory plan and the server both open it, so they refuse the same launches, and what the plan prices is what the
//! server loads.
use super::{
    dense::{DenseCore, DensePrecision},
    routed::{self, RoutedBank, RoutedRequest},
    programs::{lists, Purpose, Twins, LIVE},
    step::StepShape,
    Catalog, ContextLayout, LayerPlan, StepLayout, StepPrograms,
};
use crate::plan::GLM54;
use anyhow::{ensure, Context, Result};
use cuteafd_core::MlaKvLayout;
use cuteafd_loader_placement::formats::fitq2::{rank_arena_layout, resident_accounting, ResidentAccounting, RoutedLayerStaging};
use cuteafd_loader_placement::placement::{inventory::ProgramSet, SparkWorkingSet};
use cuteafd_loader_placement::plan::{checkpoint::CheckpointView, fitq_decode, fitq_prefill::{self, Policy}};
use cuteafd_loader_placement::serving_capacity::{prefill_waves::PrefillLimits, WeightArenaLayout};
use cuteafd_loader_plan::plan::Family;
use std::path::Path;
use std::sync::Arc;

/// What a prefill call may be cut into. The plan and the server both ask here, so that they come to the same units: with BMS
/// records one is in flight at a time, by default and at most, because the engine has only one table of open pages for units.
pub fn prefill_limits(kv: MlaKvLayout, waves: Option<u64>) -> Result<PrefillLimits> {
    let limits = Family::prefill_limits(&GLM54);
    if !kv.is_bms() { return Ok(limits); }
    ensure!(waves.is_none_or(|waves| waves <= 1), "GLM-5.4 prefills one unit at a time with {kv} KV, not {} (#1252); set PREFILL_WAVES=1 or leave it out",
        waves.unwrap_or(1));
    Ok(PrefillLimits { max_waves: 1, ..limits })
}

/// A graph is made for a bucket of rows, and the programs with open pages have no version that counts its rows on the card.
pub fn check_decode_graphs(kv: MlaKvLayout, on: bool) -> Result<()> {
    ensure!(!(on && kv.is_bms()), "GLM-5.4 decodes without graphs with {kv} KV: DECODE_GRAPHS=off");
    Ok(())
}

/// The context that a launch is built for: all positions of the model, or as many as `requested`; 0 asks for none in particular.
pub fn context(longest: usize, requested: usize) -> Result<usize> {
    ensure!(requested <= longest, "GLM-5.4 has {longest} positions, not {requested}; set MAX_CONTEXT_TOKENS to auto or to no more than that");
    Ok(if requested == 0 { longest } else { requested })
}

#[derive(Debug, Clone, Copy)]
pub struct LaunchRequest<'a> {
    pub purpose: Purpose,
    /// The installed `PROGRAMS.json`; the experts' programs lie beside it.
    pub programs: &'a Path,
    /// SMs of each card. Their number is the number of cards.
    pub sms: &'a [u32],
    /// Sparks that share the experts; 0 when the cards hold every layer.
    pub sparks: usize,
    pub decode_rows: usize,
    /// Rows of a prefill unit, and units in flight.
    pub prefill_rows: usize,
    pub waves: usize,
    pub context: usize,
    pub sequences: usize,
    /// `EXL3_PREFILL` and `EXL3_DECODE`. The dense core runs INT8 unless they ask for 16 bits, the experts always.
    pub prefill: fitq_prefill::Request,
    pub decode: fitq_decode::Request,
}

impl LaunchRequest<'_> {
    pub fn precision(&self) -> DensePrecision {
        DensePrecision { prefill: self.prefill.fitq_core(), decode: self.decode.with_auto(Policy::Int8).core }
    }

    /// The step of card 0.
    pub fn shape(&self) -> StepShape {
        StepShape { gpus: self.sms.len(), gpu: 0, decode_rows: self.decode_rows, prefill_rows: self.prefill_rows,
            waves: self.waves, context: self.context, sequences: self.sequences }
    }
}

#[derive(Debug, Clone)]
pub struct Launch {
    pub view: CheckpointView,
    /// Its config has the KV format of the launch.
    pub catalog: Arc<Catalog>,
    pub plan: LayerPlan,
    pub shape: StepShape,
    pub precision: DensePrecision,
    pub dense: DenseCore,
    pub steps: StepPrograms,
    pub bank: RoutedBank,
}

/// The experts on the cards, by how many layers of [`Launch::order`] they hold.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CardExperts {
    /// `arenas[gpu][n - 1]` holds the first `n` layers, in rising order.
    pub arenas: Vec<Vec<WeightArenaLayout>>,
    /// What the programs of one card allocate as soon as it holds a layer: scratch, and the replies.
    pub workspace: [u64; 2],
    /// The single allocations of that scratch.
    pub scratch: Vec<u64>,
}

/// What one Spark allocates.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SparkCharge {
    pub experts: u64,
    pub owners: u64,
    pub runtime: u64,
}

impl Launch {
    pub fn open(view: &CheckpointView, catalog: Arc<Catalog>, request: &LaunchRequest<'_>) -> Result<Self> {
        let shape = request.shape();
        catalog.check_cards(shape.gpus)?;
        let bytes = std::fs::read(request.programs).with_context(|| format!("reading {}", request.programs.display()))?;
        let programs = serde_json::from_slice(&bytes).with_context(|| format!("parsing {}", request.programs.display()))?;
        // The experts come first: what a layout can't run at all is refused before any single program.
        let bank = RoutedBank::open(view, &catalog, &RoutedRequest { programs: request.programs, cards: shape.gpus,
            sparks: request.sparks, rows: shape.most_rows(), decode_rows: shape.decode_rows, prefill: request.prefill,
            decode: request.decode })?;
        let plan = LayerPlan::new(&catalog.cfg);
        let precision = request.precision();
        let resolve = |twins| Ok::<_, anyhow::Error>((StepPrograms::resolve_with(&catalog.cfg, &programs, request.sms, shape.decode_rows, twins)?,
            DenseCore::resolve_with(&catalog, view, &programs, &shape, precision, twins)?));
        // A list with only some of the twins is a build that lacks the others: it is refused by their names.
        let planned = if request.purpose == Purpose::Serve || lists(&programs, |name| name.starts_with("glm54_") && name.ends_with(LIVE)) { None }
            else { Some(resolve(Twins::Planned)?) };
        let (steps, dense) = match planned.filter(|(steps, dense): &(StepPrograms, DenseCore)| !lists(&programs, |name| name.ends_with(LIVE)
            && (steps.names.contains(name) || dense.programs.contains(name)))) {
            Some(planned) => planned,
            None => resolve(Twins::Listed)?,
        };
        Ok(Self { view: view.clone(), catalog, plan, shape, precision, dense, steps, bank })
    }

    /// What prefill and decode run in: the dense core and the experts.
    pub fn activations(&self) -> [(&'static str, fitq_decode::Decode); 2] {
        let runs = |core, routed| fitq_decode::Decode { core, routed };
        [("prefill", runs(self.precision.prefill, routed::PROGRAMS.prefill)), ("decode", runs(self.precision.decode, routed::PROGRAMS.decode))]
    }

    /// The programs of the steps and of the dense core, whose code is loaded before the memory is measured.
    pub fn program_set(&self) -> ProgramSet {
        ProgramSet { families: vec!["glm54".into()],
            names: self.steps.names.iter().chain(&self.dense.programs).cloned().collect(), scratch: Vec::new() }
    }

    pub fn on_card(&self, gpu: usize) -> StepShape { StepShape { gpu, ..self.shape } }

    pub fn step_layout(&self, gpu: usize) -> Result<StepLayout> { self.on_card(gpu).layout(&self.catalog.cfg) }

    /// What two cards need to share the KV pool; one card needs nothing.
    pub fn context_layout(&self, gpu: usize) -> Result<Option<ContextLayout>> {
        (self.shape.gpus == 2).then(|| ContextLayout::new(&self.catalog.cfg, &self.on_card(gpu))).transpose()
    }

    /// The physical layers with experts, in the order they go to the cards.
    pub fn order(&self) -> Vec<usize> { routed::onboard_order(&self.catalog, &self.plan) }

    pub fn card_experts(&self) -> Result<CardExperts> {
        let order = self.order();
        let arenas = (0..self.bank.cards).map(|gpu| {
            let staged = self.bank.card_layers(&self.view, gpu, &order)?;
            (1..=staged.len()).map(|held| rank_arena_layout(gpu as i32, "fitq2", &rising(&staged[..held]))).collect()
        }).collect::<Result<_>>()?;
        let [scratch, output] = self.bank.card_workspace()?;
        Ok(CardExperts { arenas, workspace: [scratch as u64, output as u64], scratch: self.bank.card_scratch()? })
    }

    /// `[held][rank]`: what each Spark allocates when the cards hold the first `held` layers of [`Self::order`].
    pub fn spark_charges(&self) -> Result<Vec<Vec<SparkCharge>>> {
        let (order, sparks) = (self.order(), self.bank.sparks);
        if sparks == 0 { return Ok(vec![Vec::new(); order.len() + 1]); }
        let executions = routed::spark_executions(self.shape.prefill_rows, self.shape.decode_rows, self.shape.waves)?;
        let endpoint = cuteafd_core::SparkEndpoint { ring_depth: None, capacity: self.shape.most_rows().try_into()?,
            ingress: cuteafd_core::SparkIngress::Fp8K32, partial_reply_bytes: None };
        let rings = cuteafd_loader_plan::plan::layout::spark_rings_for_ranks(sparks)?;
        let runtime = cuteafd_core::memory_layout::spark_runtime_reserve_bytes(0).context("Spark runtime reserve")?;
        let ranks = (0..sparks).map(|rank| Ok((
            self.bank.spark_layers(&self.view, rank, &order)?,
            self.bank.spark_workspace(rank, &executions)?,
        ))).collect::<Result<Vec<_>>>()?;
        (0..=order.len()).map(|held| {
            if held == order.len() { return Ok(vec![SparkCharge::default(); sparks]); }
            let working = SparkWorkingSet { rtx_layers: sorted(&order[..held]), spark_layers: sorted(&order[held..]),
                spark_ranks: sparks, prefill_lanes: 1 };
            ranks.iter().enumerate().map(|(rank, (staged, workspace))| {
                let io = working.rank_endpoints_io(rank, routed::GEOMETRY, &[endpoint], rings)?;
                // The execution slots already hold input rows, routes and the output plane.
                let owners = io.serve_owners(*workspace)?;
                let experts = rank_arena_layout(0, "spark-fitq2", &rising(&staged[held..]))?.bytes() as u64;
                Ok(SparkCharge { experts, owners, runtime })
            }).collect()
        }).collect()
    }

    /// Host bytes of the lanes that load any card from a mounted package, with every expert layer on the cards.
    /// Includes the sequential `Bf16Rows` host decode peak for `embed_tokens`, input-rotated `lm_head`, or decoded `kv_a`.
    pub fn card_staging_bytes(&self) -> Result<u64> {
        let order = self.order();
        self.dense.cards.iter().enumerate().try_fold(0, |most, (rank, card)| {
            let staged = self.bank.card_layers(&self.view, rank, &order)?;
            Ok(most
                .max(resident_accounting(&[], &card.staging, &rising(&staged))?.peak_transient_staging_bytes)
                .max(card.decoded_host_bytes as u64))
        })
    }

    /// Average bits of a weight in the routed experts, without scales and signs.
    pub fn expert_bits(&self) -> Result<f64> {
        let staged = self.bank.card_layers(&self.view, 0, &self.order())?;
        let tiles = resident_accounting(&[], &[], &rising(&staged))?.routed_matrix_bytes.tiles * self.bank.cards as u64;
        let (cfg, layers) = (&self.catalog.cfg, staged.len());
        Ok((tiles * 8) as f64 / (layers * cfg.experts * 3 * cfg.hidden * cfg.moe_intermediate) as f64)
    }

    /// The weights of the first card, or with no expert layer on it, those of the first Spark beside its dense part.
    pub fn accounting(&self, held: usize) -> Result<ResidentAccounting> {
        let order = self.order();
        let staged = if held == 0 { self.bank.spark_layers(&self.view, 0, &order)? }
            else { self.bank.card_layers(&self.view, 0, &order[..held])? };
        let card = &self.dense.cards[0];
        let mut accounting = resident_accounting(&[], &card.staging, &rising(&staged))?;
        // Everything the arena holds in plain numbers.
        let plain = (card.arena.payload_bytes() as u64).checked_sub(accounting.dense_matrix_bytes.total()?)
            .context("the dense arena is smaller than its encoded matrices")?;
        let padding = card.arena.padding_bytes() as u64;
        accounting.total_resident_bytes += plain + padding - accounting.dense_arena_alignment_bytes;
        accounting.exact_bytes = plain;
        accounting.dense_arena_alignment_bytes = padding;
        accounting.validate()?;
        Ok(accounting)
    }
}

fn sorted(layers: &[usize]) -> Vec<usize> {
    let mut layers = layers.to_vec();
    layers.sort_unstable();
    layers
}

/// An arena holds its layers in rising order, whichever went first.
fn rising(staged: &[(usize, RoutedLayerStaging)]) -> Vec<&RoutedLayerStaging> {
    let mut staged = staged.iter().collect::<Vec<_>>();
    staged.sort_by_key(|(layer, _)| *layer);
    staged.into_iter().map(|(_, plan)| plan).collect()
}

#[cfg(test)]
mod tests;
