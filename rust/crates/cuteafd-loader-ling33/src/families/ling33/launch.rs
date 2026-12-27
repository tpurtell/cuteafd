//! One launch of a Ling-3.3-flash FITQ 2.0 package: its catalog and every program it runs,
//! checked from files, and what they allocate.
//!
//! The memory planner and the engine both open [`Launch`], so they refuse the same launches and
//! price the exact same buffers and programs.
use super::{
    cache::{KdaState, StateLayout},
    catalog::Catalog,
    dense::{DenseCore, DensePrecision},
    programs::{lists, Purpose, StepPrograms, Twins, LIVE},
    routed::{self, RoutedBank, RoutedRequest},
    step::{StepLayout, StepShape},
};
use crate::plan::LING33;
use anyhow::{ensure, Context, Result};
use cuteafd_core::MlaKvLayout;
use cuteafd_loader_placement::formats::fitq2::{
    rank_arena_layout, resident_accounting, ResidentAccounting, RoutedLayerStaging,
};
use cuteafd_loader_placement::placement::{inventory::ProgramSet, SparkWorkingSet};
use cuteafd_loader_placement::plan::{
    checkpoint::CheckpointView,
    fitq_decode::{self, Decision, RoutedPrograms},
    fitq_prefill::{self, Policy},
};
use cuteafd_loader_placement::serving_capacity::{prefill_waves::PrefillLimits, WeightArenaLayout};
use cuteafd_loader_plan::plan::Family;
use std::path::Path;
use std::sync::Arc;

/// Prefill wave limits: default 3 waves (8192-row reserve -> 3x2752), or 1 wave for BMS KV modes.
pub fn prefill_limits(kv: MlaKvLayout, waves: Option<u64>) -> Result<PrefillLimits> {
    let limits = Family::prefill_limits(&LING33);
    if !kv.is_bms() {
        return Ok(limits);
    }
    ensure!(
        waves.is_none_or(|w| w <= 1),
        "Ling-3.3-flash prefills one unit at a time with {kv} KV, not {}; set PREFILL_WAVES=1 or leave it out",
        waves.unwrap_or(1)
    );
    Ok(PrefillLimits { max_waves: 1, ..limits })
}

/// BMS open-page programs have no live-row graph twin yet.
pub fn check_decode_graphs(kv: MlaKvLayout, on: bool) -> Result<()> {
    ensure!(
        !(on && kv.is_bms()),
        "Ling-3.3-flash decodes without graphs with {kv} KV: set DECODE_GRAPHS=off"
    );
    Ok(())
}

/// Context length a launch is built for: native 1M (`longest`) when `requested == 0`, else `requested <= longest`.
pub fn context(longest: usize, requested: usize) -> Result<usize> {
    ensure!(
        requested <= longest,
        "Ling-3.3-flash has {longest} positions, not {requested}; set MAX_CONTEXT_TOKENS to auto or no more than that"
    );
    Ok(if requested == 0 { longest } else { requested })
}

#[derive(Debug, Clone, Copy)]
pub struct LaunchRequest<'a> {
    pub purpose: Purpose,
    /// Installed `PROGRAMS.json`; the `exl3/` routed packages lie beside it.
    pub programs: &'a Path,
    /// SMs of each coordinator card (`sms.len()` is `1` or `2`).
    pub sms: &'a [u32],
    /// Sparks sharing offboarded routed experts (`0` for 2x RTX 2bpw, or `1`, `2`, `4`).
    pub sparks: usize,
    pub decode_rows: usize,
    pub prefill_rows: usize,
    pub waves: usize,
    pub context: usize,
    pub sequences: usize,
    pub kv_cache: MlaKvLayout,
    pub kda_state: KdaState,
    pub prefill: fitq_prefill::Request,
    pub decode: fitq_decode::Request,
}

impl LaunchRequest<'_> {
    /// Step shape of coordinator card 0.
    pub fn shape(&self) -> StepShape {
        StepShape {
            gpus: self.sms.len(),
            gpu: 0,
            decode_rows: self.decode_rows,
            prefill_rows: self.prefill_rows,
            waves: self.waves,
            context: self.context,
            sequences: self.sequences,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Launch {
    pub view: CheckpointView,
    pub catalog: Arc<Catalog>,
    pub kv_cache: MlaKvLayout,
    pub kda_state: KdaState,
    pub shape: StepShape,
    pub precision: DensePrecision,
    pub decode_decision: Decision,
    pub dense: DenseCore,
    pub steps: StepPrograms,
    pub bank: RoutedBank,
}

/// Onboarded routed experts on the coordinator cards, indexed by prefix length of [`Launch::order`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CardExperts {
    /// `arenas[gpu][n - 1]` holds the first `n` routed layers in rising order.
    pub arenas: Vec<Vec<WeightArenaLayout>>,
    /// `workspace[n - 1]` is `[scratch, output]` allocated on each card when holding the first `n` layers:
    /// `1..=60` layers bind only `Unclamped` (`L4..63`), while `61..=68` bind both `Unclamped` and `Clamp10` (`L64..71`).
    pub workspace: Vec<[u64; 2]>,
    /// `scratch[n - 1]` is the list of individual scratch allocations on one card for `n` onboarded layers.
    pub scratch: Vec<Vec<u64>>,
}

/// What one Spark rank allocates for its offboarded routed layers.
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
        let bytes = std::fs::read(request.programs)
            .with_context(|| format!("reading {}", request.programs.display()))?;
        let programs: serde_json::Value = serde_json::from_slice(&bytes)
            .with_context(|| format!("parsing {}", request.programs.display()))?;

        let manifest = view.fitq2().context("Ling-3.3-flash needs a FITQ 2.0 manifest")?;
        let prefill_req = request.prefill.for_a8_block(manifest.a8)?;
        let decode_req = request.decode.for_a8_block(manifest.a8)?;
        let routed_prefill = if prefill_req.routed() == fitq_prefill::Request::Exact {
            Policy::Exact
        } else {
            Policy::Int8
        };
        let core_prefill = prefill_req.fitq_core();

        let has_live = request.purpose == Purpose::Serve
            || lists(&programs, |name| {
                (name.starts_with("ling33_") || name.starts_with("ling332_")) && name.ends_with(LIVE)
            });

        // Resolve step programs first (independent of INT8 dense/routed decode choice).
        let resolve_steps = |twins| {
            StepPrograms::resolve_with(
                &catalog.cfg,
                request.kv_cache,
                request.kda_state,
                &programs,
                request.sms,
                shape.decode_rows,
                twins,
            )
        };
        let planned_steps = if has_live { None } else { Some(resolve_steps(Twins::Planned)?) };
        let steps = match planned_steps
            .filter(|s| !lists(&programs, |name| name.ends_with(LIVE) && s.names.contains(name)))
        {
            Some(s) => s,
            None => resolve_steps(Twins::Listed)?,
        };
        let twins = if has_live || lists(&programs, |name| name.ends_with(LIVE) && steps.names.contains(name)) {
            Twins::Listed
        } else {
            Twins::Planned
        };

        // Resolve INT8 decode (`EXL3_DECODE=auto` defaults to INT8 via `Request::resolve`, #1377).
        let ((bank, dense, precision, resolved_decode), why_exact) = decode_req.resolve(|decode| {
            decode.check_dense_rows(shape.decode_rows)?;
            decode.check_routed_rows(shape.decode_rows)?;
            let routed_programs = RoutedPrograms {
                prefill: routed_prefill,
                decode: decode.routed,
                c6_decode: false,
            };
            let bank = RoutedBank::open_with_policies(
                view,
                &catalog,
                &RoutedRequest {
                    programs: request.programs,
                    cards: shape.gpus,
                    sparks: request.sparks,
                    rows: shape.most_rows(),
                    decode_rows: shape.decode_rows,
                    prefill: prefill_req,
                    decode: decode_req,
                },
                routed_programs,
            )?;
            let precision = DensePrecision { prefill: core_prefill, decode: decode.core };
            let dense = DenseCore::resolve_with(&catalog, view, &programs, &shape, precision, twins)?;
            Ok((bank, dense, precision, decode))
        })?;

        Ok(Self {
            view: view.clone(),
            catalog,
            kv_cache: request.kv_cache,
            kda_state: request.kda_state,
            shape,
            precision,
            decode_decision: Decision { decode: resolved_decode, why_exact },
            dense,
            steps,
            bank,
        })
    }

    /// Resolved activations of prefill and decode (`dense core` and `routed experts`).
    pub fn activations(&self) -> [(&'static str, fitq_decode::Decode); 2] {
        let runs = |core, routed| fitq_decode::Decode { core, routed };
        [
            ("prefill", runs(self.precision.prefill, self.bank.programs.prefill)),
            ("decode", runs(self.precision.decode, self.bank.programs.decode)),
        ]
    }

    /// Programs whose code is loaded before device memory is sampled.
    pub fn program_set(&self) -> ProgramSet {
        let mut families = vec!["ling33".into()];
        if self.shape.gpus == 2 {
            families.push("ling332".into());
        }
        ProgramSet {
            families,
            names: self.steps.names.iter().chain(&self.dense.programs).cloned().collect(),
            scratch: Vec::new(),
        }
    }

    /// [`Self::program_set`] of card `gpu`. The drafter's programs, for rings in `rings`, are loaded on its home card
    /// only, and only by a launch that drafts.
    pub fn program_set_on(&self, gpu: usize, rings: Option<MlaKvLayout>) -> Result<ProgramSet> {
        let set = self.program_set();
        match rings.filter(|_| usize::from(super::draft::DraftHome::of(self.shape.gpus).gpu()) == gpu) {
            Some(rings) => Ok(set.with_names(&["ling33"], cuteafd_ffi::ling33_draft::names(rings)?.iter().map(String::as_str))),
            None => Ok(set),
        }
    }

    pub fn on_card(&self, gpu: usize) -> StepShape {
        StepShape { gpu, ..self.shape }
    }

    pub fn step_layout(&self, gpu: usize) -> Result<StepLayout> {
        self.on_card(gpu).layout(&self.catalog.cfg)
    }

    pub fn state_layout(&self, gpu: usize, slots: usize, marks: usize) -> Result<StateLayout> {
        StateLayout::new(
            &self.catalog.cfg,
            self.shape.gpus,
            gpu,
            self.kv_cache,
            self.kda_state,
            slots,
            marks,
            self.shape.decode_rows,
        )
    }

    /// Physical routed layers (`4..72`) in onboarding order.
    pub fn order(&self) -> Vec<usize> {
        routed::onboard_order(&self.catalog)
    }

    /// Compute both [`CardExperts`] and mounted host staging bytes in a single staging pass per card.
    pub(crate) fn card_experts_and_staging(&self) -> Result<(CardExperts, u64)> {
        let order = self.order();
        let mut arenas = Vec::with_capacity(self.bank.cards);
        let mut mount_bytes = 0u64;
        for gpu in 0..self.bank.cards {
            let staged = self.bank.card_layers(&self.view, gpu, &order)?;
            let lanes = resident_accounting(&[], &self.dense.cards[gpu].staging, &rising(&staged))?
                .peak_transient_staging_bytes;
            mount_bytes = mount_bytes
                .max(lanes)
                .max(self.dense.cards[gpu].exact_mount_host_bytes)
                .max(self.dense.cards[gpu].decoded_host_bytes as u64);
            let card_arenas = (1..=staged.len())
                .map(|held| rank_arena_layout(gpu as i32, "fitq2", &rising(&staged[..held])))
                .collect::<Result<Vec<_>>>()?;
            arenas.push(card_arenas);
        }
        // Compute per-class-set workspace once (at most 2 subsets: `[Unclamped]` for `held <= 60`,
        // `[Unclamped, Clamp10]` for `held >= 61`) and map each `held in 1..=order.len()` to its exact bound packages.
        let mut by_classes = std::collections::BTreeMap::<Vec<routed::ActivationClass>, ([u64; 2], Vec<u64>)>::new();
        let mut workspace = Vec::with_capacity(order.len());
        let mut scratch = Vec::with_capacity(order.len());
        for held in 1..=order.len() {
            let classes = routed::classes_for_layers(&self.catalog.cfg, &order[..held]);
            let entry = match by_classes.get(&classes) {
                Some(cached) => cached.clone(),
                None => {
                    let [ws_scratch, ws_output] = self.bank.card_workspace_for(&classes)?;
                    let reqs = self.bank.card_scratch_for(&classes)?;
                    let built = ([ws_scratch as u64, ws_output as u64], reqs);
                    by_classes.insert(classes, built.clone());
                    built
                }
            };
            workspace.push(entry.0);
            scratch.push(entry.1);
        }
        Ok((
            CardExperts {
                arenas,
                workspace,
                scratch,
            },
            mount_bytes,
        ))
    }

    pub fn card_experts(&self) -> Result<CardExperts> {
        Ok(self.card_experts_and_staging()?.0)
    }

    /// `[held][rank]`: what each Spark rank allocates when cards hold the first `held` layers of [`Self::order`].
    pub fn spark_charges(&self) -> Result<Vec<Vec<SparkCharge>>> {
        let (order, sparks) = (self.order(), self.bank.sparks);
        if sparks == 0 {
            return Ok(vec![Vec::new(); order.len() + 1]);
        }
        let executions = routed::spark_executions(
            self.shape.prefill_rows,
            self.shape.decode_rows,
            self.shape.waves,
            self.bank.programs,
        )?;
        let endpoint = cuteafd_core::SparkEndpoint {
            ring_depth: None,
            capacity: self.shape.most_rows().try_into()?,
            ingress: cuteafd_core::SparkIngress::Fp8K32,
            partial_reply_bytes: None,
        };
        let rings = cuteafd_loader_plan::plan::layout::spark_rings_for_ranks(sparks)?;
        let runtime =
            cuteafd_core::memory_layout::spark_runtime_reserve_bytes(0).context("Spark runtime reserve")?;
        let staged_by_rank: Vec<_> = (0..sparks)
            .map(|rank| self.bank.spark_layers(&self.view, rank, &order))
            .collect::<Result<_>>()?;
        let mut ws_cache =
            std::collections::BTreeMap::<(usize, Vec<routed::ActivationClass>), u64>::new();

        (0..=order.len())
            .map(|held| {
                if held == order.len() {
                    return Ok(vec![SparkCharge::default(); sparks]);
                }
                let spark_layers = &order[held..];
                let spark_classes = routed::classes_for_layers(&self.catalog.cfg, spark_layers);
                let working = SparkWorkingSet {
                    rtx_layers: sorted(&order[..held]),
                    spark_layers: sorted(spark_layers),
                    spark_ranks: sparks,
                    prefill_lanes: 1,
                };
                staged_by_rank
                    .iter()
                    .enumerate()
                    .map(|(rank, staged)| {
                        let key = (rank, spark_classes.clone());
                        let workspace = match ws_cache.get(&key) {
                            Some(&bytes) => bytes,
                            None => {
                                let bytes = self
                                    .bank
                                    .spark_workspace_for(rank, &executions, &spark_classes)?
                                    .total()
                                    .context("Spark workspace overflow")?;
                                ws_cache.insert(key, bytes);
                                bytes
                            }
                        };
                        let io = working.rank_endpoints_io(rank, routed::GEOMETRY, &[endpoint], rings)?;
                        let owners = [
                            io.intake,
                            io.host_exchange,
                            io.row_indices,
                            io.mapped_rings,
                            io.endpoint_staging,
                            workspace,
                        ]
                        .into_iter()
                        .try_fold(0u64, u64::checked_add)
                        .context("Spark owners overflow")?;
                        let experts =
                            rank_arena_layout(0, "spark-fitq2", &rising(&staged[held..]))?.bytes() as u64;
                        Ok(SparkCharge { experts, owners, runtime })
                    })
                    .collect()
            })
            .collect()
    }

    /// Peak host staging bytes to load any card from a mounted package (max of FITQ2 lane staging,
    /// exact-tensor staging + T7 widen/transpose buffer, and `Bf16Rows::host_bytes`, per T7 §1.5 / `#45714`).
    pub fn card_staging_bytes(&self) -> Result<u64> {
        let order = self.order();
        self.dense
            .cards
            .iter()
            .enumerate()
            .try_fold(0u64, |most, (rank, card)| {
                let staged = self.bank.card_layers(&self.view, rank, &order)?;
                let lanes = resident_accounting(&[], &card.staging, &rising(&staged))?
                    .peak_transient_staging_bytes;
                Ok(most
                    .max(lanes)
                    .max(card.exact_mount_host_bytes)
                    .max(card.decoded_host_bytes as u64))
            })
    }

    /// Average bits per routed expert weight (tiles only, excluding scales and signs).
    pub fn expert_bits(&self) -> Result<f64> {
        let staged = self.bank.card_layers(&self.view, 0, &self.order())?;
        let tiles = resident_accounting(&[], &[], &rising(&staged))?.routed_matrix_bytes.tiles
            * self.bank.cards as u64;
        let (cfg, layers) = (&self.catalog.cfg, staged.len());
        Ok((tiles * 8) as f64 / (layers * cfg.experts * 3 * cfg.hidden * cfg.moe_intermediate) as f64)
    }

    /// Exact resident weight accounting (`other_bytes == 0`) for card 0 plus its routed experts
    /// (or Spark 0's routed experts when `held == 0` and Sparks are active).
    pub fn accounting(&self, held: usize) -> Result<ResidentAccounting> {
        let order = self.order();
        let staged = if held == 0 && self.bank.sparks > 0 {
            self.bank.spark_layers(&self.view, 0, &order)?
        } else {
            self.bank.card_layers(&self.view, 0, &order[..held])?
        };
        let card = &self.dense.cards[0];
        let mut accounting = resident_accounting(&[], &card.staging, &rising(&staged))?;
        let plain = (card.arena.payload_bytes() as u64)
            .checked_sub(accounting.dense_matrix_bytes.total()?)
            .context("Ling-3.3-flash dense arena is smaller than its encoded matrices")?;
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

fn rising(staged: &[(usize, RoutedLayerStaging)]) -> Vec<&RoutedLayerStaging> {
    let mut staged = staged.iter().collect::<Vec<_>>();
    staged.sort_by_key(|(layer, _)| *layer);
    staged.into_iter().map(|(_, plan)| plan).collect()
}
