//! One launch of Ling-3.3-flash, from a FITQ 2.0 package or the vendor's FP8 checkpoint: its catalog and every program it runs,
//! checked from files, and what they allocate.
//!
//! The memory planner and the engine both open [`Launch`], so they refuse the same launches and
//! price the exact same buffers and programs.
use super::{
    cache::{KdaState, MlaOwners, StateLayout},
    catalog::{Catalog, Format},
    dense::{DenseCore, DensePrecision},
    programs::{lists, Purpose, StepPrograms, Twins, LIVE},
    routed::{self, RoutedBank, RoutedRequest},
    routed_fp8::{self, Fp8Bank, Fp8Load},
    step::{StepLayout, StepShape},
};
use crate::plan::LING33;
use anyhow::{ensure, Context, Result};
use cuteafd_core::MlaKvLayout;
use cuteafd_loader_placement::formats::fitq2::{
    rank_arena_layout, resident_accounting, ResidentAccounting, RoutedLayerStaging,
};
use cuteafd_loader_placement::placement::{fitq2_admission::{self, rising}, inventory::ProgramSet};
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
    /// Whether the launch has a drafter.
    pub drafts: bool,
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
            owners: MlaOwners::of(self.sms.len(), self.sparks, self.drafts),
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
    /// What `EXL3_DECODE` came to. `None` for the vendor's checkpoint, whose programs leave no choice.
    pub decode_decision: Option<Decision>,
    pub dense: DenseCore,
    pub steps: StepPrograms,
    pub bank: Bank,
}

/// The routed experts of a launch, in the form the checkpoint has them.
#[derive(Debug, Clone)]
pub enum Bank {
    Fitq(RoutedBank),
    Fp8(Fp8Bank),
}

impl Bank {
    pub fn cards(&self) -> usize {
        match self {
            Self::Fitq(bank) => bank.cards,
            Self::Fp8(bank) => bank.cards,
        }
    }

    pub fn sparks(&self) -> usize {
        match self {
            Self::Fitq(bank) => bank.sparks,
            Self::Fp8(bank) => bank.sparks,
        }
    }

    /// What the experts are stored as.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Fitq(_) => "fitq2",
            Self::Fp8(_) => "fp8",
        }
    }

    pub fn fitq(&self) -> Option<&RoutedBank> {
        match self {
            Self::Fitq(bank) => Some(bank),
            Self::Fp8(_) => None,
        }
    }

    pub fn fp8(&self) -> Option<&Fp8Bank> {
        match self {
            Self::Fitq(_) => None,
            Self::Fp8(bank) => Some(bank),
        }
    }

    /// Refuses a number of Sparks that has no programs, before anything is opened.
    pub fn check_sparks(format: Format, sparks: usize) -> Result<()> {
        match format {
            Format::Fitq2 => routed::check_sparks(sparks),
            Format::Fp8 => routed_fp8::check_sparks(sparks),
        }
    }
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
    /// Host memory of the loader: the reader of a mounted checkpoint or the receiver of a push. The worker frees it before it
    /// allocates `owners`, and admits the larger of both.
    pub load: u64,
}

impl Launch {
    pub fn open(view: &CheckpointView, catalog: Arc<Catalog>, request: &LaunchRequest<'_>) -> Result<Self> {
        Self::open_with_checkpoint(view, None, catalog, request)
    }

    pub fn open_with_checkpoint(
        view: &CheckpointView,
        checkpoint: Option<&cuteafd_loader_placement::plan::Checkpoint>,
        catalog: Arc<Catalog>,
        request: &LaunchRequest<'_>,
    ) -> Result<Self> {
        Self::open_with_checkpoint_and_fp8(view, checkpoint, None, catalog, request)
    }

    pub fn open_with_checkpoint_and_fp8(
        view: &CheckpointView,
        checkpoint: Option<&cuteafd_loader_placement::plan::Checkpoint>,
        fp8_tensors: Option<&cuteafd_loader_placement::formats::fp8_experts::Fp8ExpertTensors>,
        catalog: Arc<Catalog>,
        request: &LaunchRequest<'_>,
    ) -> Result<Self> {
        let shape = request.shape();
        catalog.check_cards(shape.gpus)?;
        let bytes = std::fs::read(request.programs)
            .with_context(|| format!("reading {}", request.programs.display()))?;
        let programs: serde_json::Value = serde_json::from_slice(&bytes)
            .with_context(|| format!("parsing {}", request.programs.display()))?;

        if catalog.format == Format::Fp8 {
            return Self::open_fp8(view, checkpoint, fp8_tensors, catalog, request, &programs);
        }
        let manifest = view.fitq2().context("Ling-3.3-flash needs a FITQ 2.0 manifest")?;
        let prefill_req = request.prefill.for_a8_block(manifest.a8)?;
        let decode_req = request.decode.for_a8_block(manifest.a8)?;
        let routed_prefill = if prefill_req.routed() == fitq_prefill::Request::Exact {
            Policy::Exact
        } else {
            Policy::Int8
        };
        let core_prefill = prefill_req.fitq_core();

        // Resolve step programs first (independent of INT8 dense/routed decode choice).
        let (steps, twins) = Self::steps(&catalog, request, &programs)?;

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
            decode_decision: Some(Decision { decode: resolved_decode, why_exact }),
            dense,
            steps,
            bank: Bank::Fitq(bank),
        })
    }

    /// The vendor's checkpoint: every FP8 matrix runs as stored, with one program for each number of rows.
    fn open_fp8(
        view: &CheckpointView,
        checkpoint: Option<&cuteafd_loader_placement::plan::Checkpoint>,
        fp8_tensors: Option<&cuteafd_loader_placement::formats::fp8_experts::Fp8ExpertTensors>,
        catalog: Arc<Catalog>,
        request: &LaunchRequest<'_>,
        programs: &serde_json::Value,
    ) -> Result<Self> {
        let shape = request.shape();
        let (steps, twins) = Self::steps(&catalog, request, programs)?;
        let precision = DensePrecision { prefill: Policy::Exact, decode: Policy::Exact };
        let dense = DenseCore::resolve_with(&catalog, view, programs, &shape, precision, twins)?;
        let bank = match (fp8_tensors, checkpoint) {
            (Some(tensors), _) => Fp8Bank::open_with_tensors(tensors.clone(), &catalog, request.programs, shape.gpus, request.sparks, shape.most_rows())?,
            (None, Some(cp)) => Fp8Bank::open_with_checkpoint(cp, &catalog, request.programs, shape.gpus, request.sparks, shape.most_rows())?,
            (None, None) => Fp8Bank::open(view, &catalog, request.programs, shape.gpus, request.sparks, shape.most_rows())?,
        };
        Ok(Self {
            view: view.clone(),
            catalog,
            kv_cache: request.kv_cache,
            kda_state: request.kda_state,
            shape,
            precision,
            decode_decision: None,
            dense,
            steps,
            bank: Bank::Fp8(bank),
        })
    }

    /// The step programs, and whether the build lists their live twins.
    fn steps(catalog: &Catalog, request: &LaunchRequest<'_>, programs: &serde_json::Value) -> Result<(StepPrograms, Twins)> {
        let has_live = request.purpose == Purpose::Serve
            || lists(programs, |name| {
                (name.starts_with("ling33_") || name.starts_with("ling332_")) && name.ends_with(LIVE)
            });
        let resolve_steps = |twins| {
            StepPrograms::resolve_with(
                &catalog.cfg,
                request.kv_cache,
                request.kda_state,
                programs,
                request.sms,
                request.decode_rows,
                twins,
            )
        };
        let planned_steps = if has_live { None } else { Some(resolve_steps(Twins::Planned)?) };
        let steps = match planned_steps
            .filter(|s| !lists(programs, |name| name.ends_with(LIVE) && s.names.contains(name)))
        {
            Some(s) => s,
            None => resolve_steps(Twins::Listed)?,
        };
        let twins = if has_live || lists(programs, |name| name.ends_with(LIVE) && steps.names.contains(name)) {
            Twins::Listed
        } else {
            Twins::Planned
        };
        Ok((steps, twins))
    }

    /// Resolved activations of prefill and decode (`dense core` and `routed experts`) of a FITQ package.
    pub fn activations(&self) -> Option<[(&'static str, fitq_decode::Decode); 2]> {
        let bank = self.bank.fitq()?;
        let runs = |core, routed| fitq_decode::Decode { core, routed };
        Some([
            ("prefill", runs(self.precision.prefill, bank.programs.prefill)),
            ("decode", runs(self.precision.decode, bank.programs.decode)),
        ])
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
            self.shape.owners,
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
        let cards = self.bank.cards();
        let mut arenas = Vec::with_capacity(cards);
        let mut mount_bytes = 0u64;
        for gpu in 0..cards {
            let card = &self.dense.cards[gpu];
            let (card_arenas, staging) = match &self.bank {
                Bank::Fitq(bank) => {
                    let staged = bank.card_layers(&self.view, gpu, &order)?;
                    let lanes = resident_accounting(&[], &card.staging, &rising(&staged))?.peak_transient_staging_bytes;
                    (fitq2_admission::card_arenas(gpu, &staged)?, lanes)
                }
                Bank::Fp8(bank) => {
                    let regions = order.iter().map(|&layer| bank.regions(layer, cards, gpu)).collect::<Result<Vec<_>>>()?;
                    let arenas = (1..=regions.len())
                        .map(|held| Fp8Bank::arena(gpu as i32, &regions[..held]))
                        .collect::<Result<Vec<_>>>()?;
                    (arenas, fp8_card_load(bank, &order, gpu)?)
                }
            };
            mount_bytes = mount_bytes.max(staging).max(card.exact_mount_host_bytes).max(card.decoded_host_bytes as u64);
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
                    let built = match &self.bank {
                        Bank::Fitq(bank) => {
                            let [ws_scratch, ws_output] = bank.card_workspace_for(&classes)?;
                            ([ws_scratch as u64, ws_output as u64], bank.card_scratch_for(&classes)?)
                        }
                        Bank::Fp8(bank) => {
                            let workspace = bank.card_workspace(&classes)?;
                            (workspace, vec![workspace[0]])
                        }
                    };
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
        let (order, sparks) = (self.order(), self.bank.sparks());
        if sparks == 0 {
            return Ok(vec![Vec::new(); order.len() + 1]);
        }
        let executions = self.spark_executions()?;
        let endpoint = cuteafd_core::SparkEndpoint {
            ring_depth: None,
            capacity: self.shape.most_rows().try_into()?,
            ingress: cuteafd_core::SparkIngress::Fp8K32,
            partial_reply_bytes: None,
        };
        let rings = cuteafd_loader_plan::plan::layout::spark_rings_for_ranks(sparks)?;
        let runtime =
            cuteafd_core::memory_layout::spark_runtime_reserve_bytes(0).context("Spark runtime reserve")?;
        // For each rank, what its last layers take, by the number of layers the cards hold.
        let ranks: Vec<_> = (0..sparks).map(|rank| self.spark_layers(rank, &order)).collect::<Result<_>>()?;
        // Validate every rank's full layer set once through the exact arena builder, then compute
        // suffix byte sizes in O(L) via `WeightArenaLayout::ALIGNMENT` packing (identical to
        // `PackedWeightRegions::new` without rebuilding O(L^2) BTreeMaps and SHA-256 arena IDs).
        for layers in &ranks {
            match layers {
                SparkLayers::Fitq(staged) => {
                    let full = rank_arena_layout(0, "spark-fitq2", &rising(staged))?;
                    debug_assert_eq!(
                        full.bytes() as u64,
                        packed_arena_bytes(rising(staged).into_iter().flat_map(|p| p.arena_regions.iter().map(|(_, b)| *b)))?,
                    );
                }
                SparkLayers::Fp8(regions, _) => {
                    let full = Fp8Bank::arena(0, regions)?;
                    debug_assert_eq!(
                        full.bytes() as u64,
                        packed_arena_bytes(regions.iter().flat_map(|layer| layer.iter().map(|(_, b)| *b)))?,
                    );
                }
            }
        }
        let mut ws_cache = std::collections::BTreeMap::new();

        (0..=order.len())
            .map(|held| {
                if held == order.len() {
                    return Ok(vec![SparkCharge::default(); sparks]);
                }
                let spark_layers = &order[held..];
                let spark_classes = routed::classes_for_layers(&self.catalog.cfg, spark_layers);
                let working = fitq2_admission::working_set(&order, held, sparks);
                ranks
                    .iter()
                    .enumerate()
                    .map(|(rank, layers)| {
                        let packages = match &self.bank {
                            Bank::Fitq(_) => 0,
                            Bank::Fp8(bank) => bank.spark_packages(rank, spark_layers)?,
                        };
                        let key = (rank, spark_classes.clone(), packages);
                        let workspace = match ws_cache.get(&key) {
                            Some(&bytes) => bytes,
                            None => {
                                let bytes = match &self.bank {
                                    Bank::Fitq(bank) => bank.spark_workspace_for(rank, &executions, &spark_classes)?,
                                    Bank::Fp8(bank) => bank.spark_workspace(&executions, packages)?,
                                };
                                ws_cache.insert(key, bytes);
                                bytes
                            }
                        };
                        let io = working.rank_endpoints_io(rank, routed::GEOMETRY, &[endpoint], rings)?;
                        let owners = io.serve_owners(workspace)?;
                        let (experts, load) = match layers {
                            SparkLayers::Fitq(staged) => (
                                packed_arena_bytes(
                                    rising(&staged[held..])
                                        .into_iter()
                                        .flat_map(|p| p.arena_regions.iter().map(|(_, b)| *b)),
                                )?,
                                0,
                            ),
                            SparkLayers::Fp8(regions, loads) => (
                                packed_arena_bytes(
                                    regions[held..]
                                        .iter()
                                        .flat_map(|layer| layer.iter().map(|(_, b)| *b)),
                                )?,
                                loads[held..].iter().map(|load| load.total()).max().unwrap_or(0),
                            ),
                        };
                        Ok(SparkCharge { experts, owners, runtime, load })
                    })
                    .collect()
            })
            .collect()
    }

    pub fn spark_executions(&self) -> Result<cuteafd_core::SparkExecutions> {
        let shape = &self.shape;
        match &self.bank {
            Bank::Fitq(bank) => {
                routed::spark_executions(shape.prefill_rows, shape.decode_rows, shape.waves, bank.programs)
            }
            Bank::Fp8(_) => routed_fp8::spark_executions(shape.prefill_rows, shape.decode_rows, shape.waves),
        }
    }

    fn spark_layers(&self, rank: usize, layers: &[usize]) -> Result<SparkLayers> {
        Ok(match &self.bank {
            Bank::Fitq(bank) => SparkLayers::Fitq(bank.spark_layers(&self.view, rank, layers)?),
            Bank::Fp8(bank) => SparkLayers::Fp8(
                layers.iter().map(|&layer| bank.regions(layer, bank.sparks, rank)).collect::<Result<_>>()?,
                layers.iter().map(|&layer| bank.load(layer, bank.sparks, rank)).collect::<Result<_>>()?,
            ),
        })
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
                let lanes = match &self.bank {
                    Bank::Fitq(bank) => {
                        let staged = bank.card_layers(&self.view, rank, &order)?;
                        resident_accounting(&[], &card.staging, &rising(&staged))?.peak_transient_staging_bytes
                    }
                    Bank::Fp8(bank) => fp8_card_load(bank, &order, rank)?,
                };
                Ok(most
                    .max(lanes)
                    .max(card.exact_mount_host_bytes)
                    .max(card.decoded_host_bytes as u64))
            })
    }

    /// Average bits per routed expert weight (tiles only, excluding scales and signs).
    pub fn expert_bits(&self) -> Result<f64> {
        let Some(bank) = self.bank.fitq() else { return Ok(8.0) };
        let staged = bank.card_layers(&self.view, 0, &self.order())?;
        let cfg = &self.catalog.cfg;
        fitq2_admission::expert_bits(&staged, bank.cards, cfg.experts, cfg.hidden, cfg.moe_intermediate)
    }

    /// Exact resident weight accounting (`other_bytes == 0`) for card 0 plus its routed experts
    /// (or Spark 0's routed experts when `held == 0` and Sparks are active).
    pub fn accounting(&self, held: usize) -> Result<ResidentAccounting> {
        let order = self.order();
        let bank = self.bank.fitq().context("only a FITQ 2.0 package has this accounting")?;
        let staged = if held == 0 && bank.sparks > 0 {
            bank.spark_layers(&self.view, 0, &order)?
        } else {
            bank.card_layers(&self.view, 0, &order[..held])?
        };
        self.accounting_for(&staged)
    }

    /// Like [`Self::accounting`], using an explicit set of staged card layers (e.g. unified
    /// whole-pinned + partial-cached `#1570` layers on GPU 0).
    pub fn accounting_for(
        &self,
        staged: &[(usize, cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging)],
    ) -> Result<ResidentAccounting> {
        let card = &self.dense.cards[0];
        fitq2_admission::card_accounting_with_plain8_rot64(
            &card.arena,
            &card.staging,
            &card.plain8_rot64,
            staged,
            "Ling-3.3-flash dense arena is smaller than its encoded matrices",
        )
    }
}

/// What one Spark holds, layer by layer in the order of [`Launch::order`].
enum SparkLayers {
    Fitq(Vec<(usize, RoutedLayerStaging)>),
    Fp8(Vec<Vec<(String, usize)>>, Vec<Fp8Load>),
}

/// Exact byte length of `WeightArenaLayout::new` (`PackedWeightRegions::new` with
/// `WeightArenaLayout::ALIGNMENT` per-region start alignment) without building a `BTreeMap` or ID.
fn packed_arena_bytes(sizes: impl IntoIterator<Item = usize>) -> Result<u64> {
    const ALIGN: usize = WeightArenaLayout::ALIGNMENT;
    let mut bytes = 0usize;
    let mut count = 0usize;
    for size in sizes {
        ensure!(size > 0, "empty weight arena tensor");
        bytes = bytes
            .checked_add(ALIGN - 1)
            .context("weight region alignment overflow")?
            & !(ALIGN - 1);
        bytes = bytes.checked_add(size).context("weight region extent overflow")?;
        count += 1;
    }
    ensure!(count > 0, "empty weight arena scope");
    Ok(bytes as u64)
}

/// Host memory that loading the FP8 experts of all cards takes, if both cards load at the same time.
fn fp8_card_load(bank: &Fp8Bank, layers: &[usize], gpu: usize) -> Result<u64> {
    let mut most = 0;
    for &layer in layers {
        most = most.max(bank.load(layer, bank.cards, gpu)?.total());
    }
    Ok(most * bank.cards as u64)
}
