//! Native FITQ staging before per-device placement. The inventory describes one
//! dense slice and one routed shard, which may belong to different devices.
use super::{GlmNextAttention, GlmNextConfig, Hint, RuntimeStatus};
use crate::families::glm5_flash::core::{self, CoreSplit};
use anyhow::{Context, Result, ensure};
use cuteafd_core::DType;
use cuteafd_loader_io::formats::fitq2::{Bf16Rows, Kind, Manifest, slots::SlotPrograms};
use cuteafd_loader_placement::kda::{KdaError, KdaOperand};
use cuteafd_loader_placement::{
    formats::fitq2::{
        DenseProjectionStaging, ExactTensorStaging, ExpertTileOrder, MatrixBytes, RoutedLayerStaging,
        fitq2_layer_codes, fitq2_routed_programs, plan_dense_staging, plan_exact_staging,
        resident_accounting, slot_layer_tiers,
    },
    placement::AttentionPlacement,
    plan::checkpoint::CheckpointView,
    plan::fitq_decode::{self, NoInt8, RoutedPrograms},
    plan::fitq_prefill::{self, Policy, Request},
    serving_capacity::WeightArenaLayout,
};
use cuteafd_loader_plan::plan::{fitq2::{ExecutablePlan, Fitq2PlanContext}, fitq_bank};
use std::{collections::{BTreeMap, BTreeSet}, path::{Path, PathBuf}};

/// Record the selected public launch separately from earlier private target runs.
/// `sparks` hold expert layers.
pub fn serving_warning(
    manifest: &Manifest,
    cards: usize,
    sparks: usize,
    decode_rows: u32,
    prefill: Request,
    decode: fitq_decode::Decode,
) -> cuteafd_core::unqualified_work::UnqualifiedWorkWarning {
    cuteafd_core::unqualified_work::UnqualifiedWorkWarning::new(
        "fitq2_serving",
        "glm5_flash",
        format!("{cards}xRTX+{sparks}xSpark/weights={}/rows={decode_rows}/prefill={prefill}/decode={decode}", manifest.weights_sha256),
        "Public GLM Flash FITQ 2.0 serving awaits generated-row verification for this configuration",
    )
}

/// Structured `[UNQUALIFIED_WORK]` warning emitted whenever `EXPERT_SWAP_BOUNDARY != off` on
/// GLM-5.3-Flash for unmeasured cells.
///
/// `1×RTX + 2×Sparks` (`sparks == 2`) without drafting passed live GPU qualification in `#1520`
/// Steps 2–3 (`static` and `on` without drafting), returning `None`. Untested Spark counts
/// (`sparks != 2`) and drafting combinations (`static + draft` pending post-`#1533` verification
/// and `on + draft` pending `#1520` Step 4 fixed-snapshot `R_t` verify-vs-serial-decode bitwise
/// qualification) continue emitting `[UNQUALIFIED_WORK]`.
pub fn expert_swap_unqualified_warning(
    boundary: cuteafd_core::expert_cache::ExpertSwapBoundary,
    sparks: usize,
    drafting: bool,
) -> Option<cuteafd_core::unqualified_work::UnqualifiedWorkWarning> {
    if !boundary.is_enabled() {
        return None;
    }
    if sparks == 2 && !drafting {
        return None;
    }
    let suffix = if drafting { "+draft" } else { "" };
    let detail = if boundary.is_online() && drafting {
        if sparks == 2 {
            "GLM-5.3-Flash EXPERT_SWAP_BOUNDARY=on + drafting (DFlash2/dSpark) is implemented under #1520 Step 4 (Option C3) and pending live GPU fixed-snapshot R_t verify-vs-serial-decode qualification (#1520 Steps 2-3 qualified static and on without drafting on 1xRTX+2xSpark)"
        } else {
            "GLM-5.3-Flash EXPERT_SWAP_BOUNDARY is qualified on 1xRTX+2xSpark without drafting (#1520 Steps 2-3); this Spark topology and on+draft combination await live GPU fixed-snapshot R_t qualification (#1520 Step 4)"
        }
    } else if drafting {
        "GLM-5.3-Flash EXPERT_SWAP_BOUNDARY=static + drafting is pending live GPU post-#1533 bitwise spec==decode qualification (#1520 Steps 2-3 qualified static and on without drafting on 1xRTX+2xSpark)"
    } else {
        "GLM-5.3-Flash EXPERT_SWAP_BOUNDARY is qualified on 1xRTX+2xSpark without drafting (#1520 Steps 2-3); this Spark topology is unmeasured"
    };
    Some(cuteafd_core::unqualified_work::UnqualifiedWorkWarning::new(
        "expert_swap_boundary",
        "glm5_flash",
        format!("boundary={boundary}/1xRTX+{sparks}xSpark{suffix}"),
        detail,
    ))
}

/// Shared gate for GLM Flash `EXPERT_SWAP_BOUNDARY=on`: online expert pull requires EP == 1
/// (every Spark holds a TP slice of every expert). Called by CLI option checks, layout planning,
/// and Spark admission so all three agree on the exact error and rule.
pub fn ensure_online_swap_world(
    sparks: usize,
    intermediate: usize,
) -> Result<cuteafd_core::tp_units::FitqSparkSplit> {
    let split = cuteafd_core::tp_units::fitq_spark_split(sparks, intermediate)
        .map_err(|_| anyhow::anyhow!("invalid GLM Flash FITQ Spark world {sparks}"))?;
    ensure!(
        split.ep == 1,
        "EXPERT_SWAP_BOUNDARY=on does not support {sparks} Sparks (EP{}xTP{}): \
         online expert pull needs a share of every expert on every Spark; \
         use EXPERT_SWAP_BOUNDARY=static",
        split.ep,
        split.tp
    );
    Ok(split)
}

pub fn validate_geometry(cfg: &GlmNextConfig) -> Result<()> {
    let g = cuteafd_core::ExpertGeometry::GLM5_FLASH;
    ensure!(
        cfg.layers == g.layers as usize
            && cfg.hidden == g.hidden as usize
            && cfg.experts == g.experts as usize
            && cfg.topk == g.topk as usize
            && cfg.moe_intermediate == g.intermediate as usize
            && Some(cfg.swiglu_limit) == g.swiglu_limit().map(f64::from),
        "expected native GLM Flash geometry for the FITQ package"
    );
    Ok(())
}

/// The program manifest of a plan. The packages of the experts lie beside it.
pub(crate) fn installed_programs(options: &cuteafd_loader_plan::plan::layout::LayoutOptions) -> &Path {
    options.workspace_manifest.as_deref().unwrap_or_else(|| Path::new("/opt/cuteafd/share/PROGRAMS.json"))
}

/// What the experts run on each of `cards`, installed beside `installed` (the program manifest or the native library).
fn rtx_package(programs: SlotPrograms, installed: &Path, cards: usize) -> Result<PathBuf> {
    let family = cuteafd_core::ExpertGeometry::GLM5_FLASH.family().context("GLM Flash family")?;
    let name = cuteafd_loader_io::Exl3Codebook::FitqF32.package_name(family, programs.class.menu());
    Ok(fitq_bank::package_root_beside(installed, &name)?.join(format!("rtx-tp{cards}")))
}

/// One of `world` cards or Sparks that share each expert layer.
fn rank_layout(routed: SlotPrograms, world: usize, spark: bool) -> Result<fitq_bank::RoutedLayout> {
    let geometry = cuteafd_core::ExpertGeometry::GLM5_FLASH;
    if spark {
        let split = cuteafd_core::tp_units::fitq_spark_split(world, geometry.intermediate as usize)
            .map_err(|_| anyhow::anyhow!("GLM Flash FITQ experts run on 1..=8 Sparks, not on {world}"))?;
        let experts = cuteafd_core::tp_units::fitq_ep_compiled_experts(geometry.experts as usize, split.ep)
            .map_err(|_| anyhow::anyhow!("invalid GLM Flash FITQ EP group count {}", split.ep))?;
        return Ok(fitq_bank::RoutedLayout {
            geometry, width: split.width, experts, routed, spark,
        });
    }
    ensure!(matches!(world, 1 | 2), "GLM Flash FITQ experts run on 1 or 2 cards, not on {world}");
    Ok(fitq_bank::RoutedLayout {
        geometry, width: geometry.intermediate as usize / world, experts: geometry.experts as usize, routed, spark,
    })
}

/// Why the installed programs of the Sparks, one layout per rank, can't decode the experts in INT8 where the cards do.
pub fn spark_decode_refusal(view: &CheckpointView, packages: &[&Path], programs: RoutedPrograms) -> Result<Option<String>> {
    if programs.decode == Policy::Exact { return Ok(None); }
    let routed = routed_programs(view)?.context("missing GLM Flash FITQ routed layers")?;
    let layout = rank_layout(routed, packages.len(), true)?;
    let mut order = fitq_bank::TileOrder::default();
    Ok(packages.iter().try_for_each(|dir| layout.check_int8_decode(dir, fitq_decode::MAX_ROWS as usize, programs, &mut order))
        .err().map(|error| format!("{error:#}")))
}

/// Refuses expert `layers` on Sparks for the reason [`spark_decode_refusal`] gave.
pub fn check_spark_decode_layers(view: &CheckpointView, refusal: Option<&str>, layers: usize) -> Result<()> {
    let routed = routed_programs(view)?.context("missing GLM Flash FITQ routed layers")?;
    let package = cuteafd_loader_io::Exl3Codebook::FitqF32.package_name("glmf", routed.class.menu());
    fitq_bank::check_spark_decode_layers(refusal, layers, "glmf", &package)
}

/// Why every expert layer goes on the cards of a launch with Sparks, for the reason [`spark_decode_refusal`] gave.
pub fn cards_only(view: &CheckpointView, why: &str) -> Result<String> {
    let routed = routed_programs(view)?.context("missing GLM Flash FITQ routed layers")?;
    Ok(format!("every expert layer has to go on the cards, because this build has only some of the INT8 decode programs for \
        the Sparks: {why}. For layers on the Sparks, rebuild their package {} with glmf in CUTEAFD_FITQ_A8_DECODE, or decode \
        the experts at 16 bits with {}=core:int8,rtx:exact",
        cuteafd_loader_io::Exl3Codebook::FitqF32.package_name("glmf", routed.class.menu()), fitq_decode::KEY))
}

/// What the executions of one of `world` Sparks allocate, from the exporter's recipe: a server build without the Sparks'
/// programs has no files to read.
pub fn spark_workspace(routed: SlotPrograms, world: usize, executions: &cuteafd_core::SparkExecutions,
    programs: RoutedPrograms) -> Result<cuteafd_core::expert_geometry::SparkWorkspaceBytes> {
    let layout = rank_layout(routed, world, true)?;
    fitq_bank::spark_program_workspace_bound(layout.geometry, executions, programs, |capacities| {
        Ok(capacities.iter().map(|&capacity| fitq_bank::offline_capacity_manifest(layout.geometry, true, layout.width,
            layout.experts, capacity, programs.prefill.routed_a8(capacity))).collect())
    })
}

/// The Spark counts the experts run on (`1..=8`, via the universal `tp = gcd(N, U)` rule).
pub const SPARK_WORLDS: [usize; 8] = cuteafd_core::tp_units::FITQ_SPARK_WORLDS;

/// The Spark and card programs of a package's experts, for a launch on `cards`.
pub fn expert_contract(view: &CheckpointView, cards: usize) -> Result<cuteafd_loader_plan::plan::family::ExpertContract> {
    let routed = routed_programs(view)?.context("missing GLM Flash FITQ routed layers")?;
    let name = cuteafd_loader_io::Exl3Codebook::FitqF32.package_name("glmf", routed.class.menu());
    Ok(cuteafd_loader_plan::plan::family::ExpertContract {
        package: name.replacen("exl3-glmf-", "glmf:exl3-", 1),
        block: 128,
        spark_worlds: SPARK_WORLDS.to_vec(),
        local: Ok(if cards == 1 { "GLM Flash FITQ 2.0 experts whole on one card" } else { "GLM Flash FITQ 2.0 experts split over two cards" }.into()),
    })
}

/// Prefill capabilities of each home. A home that only decodes has `None`.
#[derive(Clone)]
pub struct Routing {
    pub block: cuteafd_loader_io::formats::fitq2::A8Block,
    pub programs: SlotPrograms,
    pub rtx_a8: Option<bool>,
    pub spark_a8: Option<bool>,
}

impl Routing {
    // The cards and the Sparks use one routed staging format.
    // Auto uses INT8 for slots only when every participating home ships it.
    pub fn policy(&self, request: Request) -> Result<Policy> {
        let codebook = Some(cuteafd_loader_io::Exl3Codebook::FitqF32);
        let rtx = self.rtx_a8.map(|a8| request.routed_for(codebook, a8)).transpose()?;
        let Some(a8) = self.spark_a8 else {
            return rtx.context("missing FITQ routed program bank");
        };
        let spark = request.routed_for_spark_slots(a8)?;
        Ok(if rtx == Some(Policy::Exact) { Policy::Exact } else { spark })
    }

    pub fn selection(&self, prefill: Request, decode: fitq_decode::Decode) -> Result<RoutedPrograms> {
        Ok(RoutedPrograms { prefill: self.policy(prefill)?, decode: decode.routed, c6_decode: self.programs.c6_decode })
    }
}

/// The packages of the experts installed beside the program manifest or the native library.
pub struct InstalledExperts {
    pub rtx: PathBuf,
    /// One per Spark. A server build for the cards alone has none; each Spark then checks its own.
    pub sparks: Option<Vec<PathBuf>>,
    pub routing: Routing,
}

impl InstalledExperts {
    /// Check card prefill exports only when the cards may hold whole expert layers.
    pub fn find(view: &CheckpointView, installed: &Path, cards: usize, sparks: usize, needs_rtx_prefill: bool) -> Result<Self> {
        use cuteafd_loader_placement::placement::rtx_onboard::package_ships_a8;
        let programs = routed_programs(view)?.context("missing FITQ routed programs")?;
        let rtx = rtx_package(programs, installed, cards)?;
        let root = rtx.parent().context("missing FITQ package root")?;
        let packages = (sparks > 0 && root.try_exists()? && fitq_bank::pkg_root_has_spark_layouts(root, sparks)?)
            .then(|| (0..sparks).map(|rank| root.join(format!("tp{sparks}-rank{rank}"))).collect::<Vec<_>>());
        let mut spark_a8 = (sparks > 0).then_some(true);
        for package in packages.iter().flatten() {
            spark_a8 = spark_a8.map(|ships| Ok::<_, anyhow::Error>(ships & package_ships_a8(package)?)).transpose()?;
        }
        let routing = Routing {
            block: view.fitq2().context("missing FITQ manifest")?.a8,
            programs,
            rtx_a8: needs_rtx_prefill.then(|| package_ships_a8(&rtx)).transpose()?,
            spark_a8,
        };
        Ok(Self { rtx, sparks: packages, routing })
    }
}

/// Only whole expert layers prefill on RTX. A partial cache still needs its decode package,
/// priced separately at decode_rows, even when every prefill runs on Sparks.
pub fn needs_rtx_prefill(input: &crate::placement::families::glm5_flash::GlmfInputs<'_>) -> bool {
    input.spark_ranks == 0
        || input.onboard != cuteafd_loader_placement::placement::Onboard::Layers(0)
}

/// The zero-pinned cache only decodes. A wide INT8 decode bank also binds m256 for
/// scratch, so request its baseline export independently of Spark prefill precision.
pub fn partial_programs(input: &crate::placement::families::glm5_flash::GlmfInputs<'_>, policy: RoutedPrograms) -> RoutedPrograms {
    if needs_rtx_prefill(input) { policy } else { RoutedPrograms { prefill: Policy::Exact, ..policy } }
}

/// The `requests` of a card that prefills the layers which the expert cache completes, where none is pinned. Nothing if the
/// package has no programs for that: then every layer leaves an expert to the Sparks. Programs that are there and can't be
/// used refuse the launch.
pub fn completed_prefill<T: Default>(package: &Path, input: &crate::placement::families::glm5_flash::GlmfInputs<'_>, policy: RoutedPrograms,
    requests: impl FnOnce() -> Result<T>) -> Result<T> {
    let rows = crate::serving_capacity::glmf_expert_rows(input.prefill_rows, input.decode_rows).try_into()?;
    if fitq_bank::bank_prefills(package, cuteafd_core::ExpertGeometry::GLM5_FLASH, (policy, rows),
        (partial_programs(input, policy), input.decode_rows.try_into()?))? { return requests(); }
    tracing::info!("GLM Flash: the expert cache completes no layer, because {} has no programs to prefill one on the card", package.display());
    Ok(T::default())
}

/// Where a launch with Sparks may put its expert layers.
pub enum Split {
    /// All on the cards, for the reason given if it isn't the launch's own wish.
    Cards(Option<String>),
    /// The solver decides, or keeps the wanted number on the cards.
    Shared,
}

/// Decided before the solver: it fills the KV pool first and gives the Sparks layers that the cards could hold, and with
/// several prefill waves it has no candidate without Spark layers. `sparks` are the Sparks' installed packages, one per
/// rank. Without them each Spark checks its own programs when it loads.
pub fn split_experts(view: &CheckpointView, input: &crate::placement::families::glm5_flash::GlmfInputs<'_>,
    sparks: Option<&[&Path]>, programs: RoutedPrograms) -> Result<Split> {
    use cuteafd_loader_placement::placement::Onboard;
    let refusal = sparks.map(|dirs| spark_decode_refusal(view, dirs, programs.for_sparks())).transpose()?.flatten();
    let refusal = refusal.as_deref();
    let layers = expert_layers(input);
    if let Onboard::Layers(count) = input.onboard {
        check_spark_decode_layers(view, refusal, layers.saturating_sub(count))?;
    }
    Ok(match refusal {
        Some(why) => Split::Cards(Some(cards_only(view, why)?)),
        None if input.onboard == Onboard::Layers(layers) => Split::Cards(None),
        None => Split::Shared,
    })
}

fn expert_layers(input: &crate::placement::families::glm5_flash::GlmfInputs<'_>) -> usize {
    input.cfg.dense.iter().take(input.layers).filter(|&&dense| !dense).count()
}

/// Where the experts may go, and what runs them there.
pub struct Placed {
    pub split: Split,
    pub programs: RoutedPrograms,
    pub routing: Routing,
}

/// The one decision of plan and start. What the Sparks lack counts only if they take part: with all layers on the cards,
/// the cards' package alone decides. A launch that leaves the split open puts them there if the Sparks can't run what is
/// asked for by name.
pub fn place_experts(view: &CheckpointView, input: &crate::placement::families::glm5_flash::GlmfInputs<'_>,
    routing: Routing, sparks: Option<&[&Path]>, prefill: Request, decode: fitq_decode::Decode) -> Result<Placed> {
    use cuteafd_loader_placement::placement::Onboard;
    let cards = Routing { spark_a8: None, ..routing.clone() };
    let split = if input.spark_ranks == 0 || input.onboard == Onboard::Layers(expert_layers(input)) {
        Split::Cards(None)
    } else {
        match routing.selection(prefill, decode) {
            Ok(programs) => match split_experts(view, input, sparks, programs)? {
                Split::Shared => return Ok(Placed { split: Split::Shared, programs, routing }),
                cards => cards,
            },
            Err(why) => {
                // What the cards themselves lack is no reason to put more layers there.
                if cards.rtx_a8.is_some() { cards.selection(prefill, decode)?; }
                let why = format!("the installed package of the Sparks can't prefill as {}={prefill} asks: {why:#}", fitq_prefill::KEY);
                ensure!(input.onboard == Onboard::Auto, "expert layers are on Sparks, but {why}. Put every layer on the \
                    cards with RTX_EXPERT_LAYERS=all, or prefill the experts at 16 bits");
                Split::Cards(Some(format!("every expert layer has to go on the cards, because {why}")))
            }
        }
    };
    Ok(Placed { split, programs: cards.selection(prefill, decode)?, routing: cards })
}

/// What every Spark executes for this launch.
pub fn spark_executions(input: &crate::placement::families::glm5_flash::GlmfInputs<'_>, programs: RoutedPrograms)
    -> Result<cuteafd_core::SparkExecutions> {
    use cuteafd_loader_plan::plan::spark_executions::{SparkBackend, admit_family};
    let ladder = cuteafd_core::Exl3RowPolicy::for_geometry(cuteafd_core::ExpertGeometry::GLM5_FLASH);
    let handoff = SparkBackend::Exl3(ladder).decode_handoff_rows(u32::try_from(input.decode_rows)?);
    admit_family("glm5_flash", &programs.capacities(ladder, 4096)?, Some(handoff), input.prefill_rows, input.prefill_lanes)
}

/// What a launch has for INT8 decode.
#[derive(Debug, Clone, Copy)]
pub struct DecodeLaunch<'a> {
    pub cards: usize,
    /// `PROGRAMS.json` with the dense programs.
    pub manifest: &'a Path,
    /// That file, if the caller has parsed it already.
    pub parsed: Option<&'a serde_json::Value>,
    /// The packages of the experts lie beside it: the program manifest or the native library.
    pub experts: &'a Path,
    pub decode_rows: usize,
    /// `DECODE_GRAPH_BUCKETS=on`.
    pub bucketed_graphs: bool,
    pub sparks: usize,
    /// `RTX_EXPERT_LAYERS`, if given.
    pub onboard: Option<cuteafd_loader_placement::placement::OnboardSetting>,
}

/// The one decision on `EXL3_DECODE` for a launch. Experts on Sparks decode as those on the cards do; what the
/// Sparks' programs lack is no reason for 16 bits, but refuses expert layers there ([`check_spark_decode_layers`]). Plan and server ask it before they price or bind anything,
/// each with its own installed programs, and use only its answer from there on. `auto` decodes the dense core and the
/// experts in INT8. Each part goes back to 16 bits by itself if this launch can't run it or if none of its programs is
/// installed. A build with only some of a part's programs is refused. What is asked by name runs or is refused.
pub fn resolve_decode(view: &CheckpointView, launch: &DecodeLaunch<'_>, request: fitq_decode::Request)
    -> Result<fitq_decode::Decision> {
    let block = view.fitq2().context("missing FITQ manifest")?.a8;
    let (decode, why_exact) = request.resolve(|decode| {
        if decode.int8() {
            block.require_a8().map_err(|why| NoInt8(format!("{why} (checkpoint declares {block:?})")))?;
        }
        if decode.core == Policy::Int8 {
            decode.check_dense_rows(launch.decode_rows)?;
            check_int8_core(view, launch)?;
        }
        if decode.routed == Policy::Int8 {
            decode.check_routed_rows(launch.decode_rows)?;
            check_int8_experts(view, launch, request.routed == fitq_prefill::Mode::Int8)?;
        }
        Ok(decode)
    })?;
    Ok(fitq_decode::Decision { decode, why_exact })
}

/// Whether this launch decodes the target's dense core in INT8. The LM head decodes at 16 bits either way.
fn check_int8_core(view: &CheckpointView, launch: &DecodeLaunch<'_>) -> Result<()> {
    use crate::families::glm5_flash::core::CoreInventory;
    ensure!(!launch.bucketed_graphs, NoInt8("DECODE_GRAPH_BUCKETS=on needs live-row programs, which the dense core has \
        at 16 bits only".into()));
    let cfg = GlmNextConfig::from_hf(&view.config()?)?;
    let headers = cuteafd_loader_plan::plan::files::open_coordinator_view_with_families(crate::FAMILIES, view, false, false)?;
    let core = CoreInventory::for_decode(&cfg, &headers, Policy::Int8)?;
    core.check_decode_body(Policy::Int8)?;
    let read;
    let manifest = match launch.parsed {
        Some(manifest) => manifest,
        None => {
            let bytes = std::fs::read(launch.manifest).with_context(|| format!("reading {}", launch.manifest.display()))?;
            read = serde_json::from_slice(&bytes).with_context(|| format!("parsing {}", launch.manifest.display()))?;
            &read
        }
    };
    let rows = crate::serving_capacity::glmf_program_decode_rows(launch.decode_rows.try_into()?);
    core.check_int8_decode(&cfg, launch.cards, rows.try_into()?, manifest)
}

/// Whether the installed programs decode every expert of the target in INT8. A program that can't be read or belongs to
/// another layout is an error of its own, like a build with only some of them.
///
/// With `RTX_EXPERT_LAYERS=0` the cards run no expert and each Spark checks its own programs, so INT8 by name needs none
/// here. `auto` still goes by the cards' programs: the Sparks' aren't known yet, and may be 16 bits only.
fn check_int8_experts(view: &CheckpointView, launch: &DecodeLaunch<'_>, named: bool) -> Result<()> {
    let cards = launch.cards;
    let programs = routed_programs(view)?.context("missing GLM Flash FITQ routed layers")?;
    let package = rtx_package(programs, launch.experts, cards)?;
    let sparks_alone = launch.sparks > 0 && launch.onboard == Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0));
    if named && sparks_alone { return Ok(()); }
    fitq_bank::bank_a8_decode(&package, &fitq_decode::ROUTED_CAPACITIES)?.decode("glmf")?;
    rank_layout(programs, cards, false)?.check_int8_decode(&package, fitq_decode::MAX_ROWS as usize,
        RoutedPrograms { prefill: Policy::Exact, decode: Policy::Int8, c6_decode: programs.c6_decode }, &mut fitq_bank::TileOrder::default())
}

/// The plan's admission. It makes the server's decisions with the server's functions, for the programs installed here.
pub fn admit(
    view: &CheckpointView,
    mut input: crate::placement::families::glm5_flash::GlmfInputs<'_>,
    sms: usize,
    options: &cuteafd_loader_plan::plan::layout::LayoutOptions,
    process: crate::placement::families::glm5_flash::admission::ProcessOwners,
) -> Result<crate::placement::families::glm5_flash::admission::AdmittedGlmf> {
    use crate::placement::families::glm5_flash::admission::fitq2::{admit_rtx, admit_rtx_push, plan_push, plan_workers};

    validate_geometry(input.cfg)?;
    let cards = input.gpus.len();
    ensure!(cards == 1 || options.head_split, "GLM Flash FITQ on two cards splits its layers between them");
    let needs_rtx_prefill = needs_rtx_prefill(&input);
    let InstalledExperts { rtx: package, sparks, routing } =
        InstalledExperts::find(view, installed_programs(options), cards, input.spark_ranks, needs_rtx_prefill)?;
    let sparks: Option<Vec<_>> = sparks.as_ref().map(|dirs| dirs.iter().map(PathBuf::as_path).collect());
    let Placed { split, programs: policy, routing } = place_experts(view, &input, routing, sparks.as_deref(),
        options.fitq_prefill, options.fitq_decode.opt_in())?;
    if let Split::Cards(why) = split {
        ensure!(
            !input.expert_swap_boundary.is_enabled(),
            "GLM Flash EXPERT_SWAP_BOUNDARY={} requires Spark workers",
            input.expert_swap_boundary
        );
        input.spark_ranks = 0;
        let rtx = rtx(view, &input, &package, policy, true)?;
        let admitted = if process.push_required {
            plan_push(view, input, process, |input, process, price|
                Ok(admit_rtx_push(view, input, sms, rtx.clone(), process, price)?.0))
        }
            else { admit_rtx(view, input, sms, rtx, process).map(|(admitted, _)| admitted) };
        return match why { Some(why) => admitted.context(why), None => admitted };
    }
    let mut rtx_whole = rtx(view, &input, &package, policy, needs_rtx_prefill)?;
    if !needs_rtx_prefill && input.expert_swap_boundary.is_enabled() {
        rtx_whole.requests = completed_prefill(&package, &input, policy, || Ok(rtx(view, &input, &package, policy, true)?.requests))?;
    }
    let rtx = rtx_whole;
    let decode_rtx = if input.expert_swap_boundary.is_enabled() {
        Some(rtx_for_rows(view, &input, &package, partial_programs(&input, policy), input.decode_rows, true)?)
    } else {
        None
    };
    let programs = policy.for_sparks();
    let workspace = spark_workspace(routing.programs, input.spark_ranks, &spark_executions(&input, programs)?, programs)?;
    let quote = |link: cuteafd_loader_placement::placement::SparkEndpointOwners| Ok(vec![workspace; link.ranks]);
    if process.push_required {
        return plan_push(view, input, process, |input, process, price|
            plan_workers(view, input, sms, rtx.clone(), decode_rtx.clone(), process, Some(price), quote));
    }
    plan_workers(view, input, sms, rtx, decode_rtx, process, None, quote)
}

/// The cards' part of the experts, priced from the installed programs. The planner numbers the visible ranks locally;
/// the server binds physical devices.
fn rtx(
    view: &CheckpointView,
    input: &crate::placement::families::glm5_flash::GlmfInputs<'_>,
    package: &Path,
    policy: RoutedPrograms,
    required: bool,
) -> Result<crate::placement::families::glm5_flash::admission::fitq2::Rtx<'static>> {
    let rows = crate::serving_capacity::glmf_expert_rows(input.prefill_rows, input.decode_rows);
    rtx_for_rows(view, input, package, policy, rows, required)
}

fn rtx_for_rows(
    view: &CheckpointView,
    input: &crate::placement::families::glm5_flash::GlmfInputs<'_>,
    package: &Path,
    policy: RoutedPrograms,
    rows: u64,
    required: bool,
) -> Result<crate::placement::families::glm5_flash::admission::fitq2::Rtx<'static>> {
    use crate::placement::families::glm5_flash::admission::fitq2::Rtx;
    use cuteafd_loader_placement::serving_capacity::{Exl3Epilogue, Exl3WorkspaceAlign, Exl3WorkspaceLayout, exl3_rtx_output_bytes};
    let geometry = cuteafd_core::ExpertGeometry::GLM5_FLASH;
    let programs = routed_programs(view)?.context("missing GLM Flash FITQ routed layers")?;
    let cards = input.gpus.len();
    let devices = [0, 1].as_slice().get(..cards).context("GLM Flash FITQ runs on one or two cards")?;
    let capacities = policy.capacities(cuteafd_core::Exl3RowPolicy::for_geometry(geometry), usize::try_from(rows)?)?;
    if !required {
        return Ok(Rtx { devices, policy, requests: Vec::new() });
    }
    let layout = rank_layout(programs, cards, false)?;
    let mut order = fitq_bank::TileOrder::default();
    let mut manifests = Vec::new();
    for &capacity in &capacities {
        let meta = layout.check_installed(package, &policy.export(capacity), capacity,
            policy.slot_kernel(capacity), &mut order)?;
        policy.check_export(capacity, &meta)?;
        manifests.push(meta);
    }
    ensure!(order.get() == Some(ExpertTileOrder::InputMajor), "GLM Flash requires input-major FITQ");
    let physical = Exl3WorkspaceLayout::from_manifests_with_align(
        &manifests, !geometry.exl3_bf16_input(), Exl3Epilogue::Sum,
        Exl3WorkspaceAlign::for_rtx_geometry(geometry),
    )?;
    let mut requests = Exl3WorkspaceLayout::rtx_receipts(
        physical.owners.iter().map(|owner| (owner.name.as_str(), owner.bytes)), &capacities,
    )?;
    requests.push(("output".into(), exl3_rtx_output_bytes(rows, input.cfg.hidden as u64)?));
    Ok(Rtx {
        devices,
        policy,
        requests: requests.into_iter().map(|(name, n)| Ok((name, usize::try_from(n)?))).collect::<Result<_>>()?,
    })
}

pub const EMBEDDING: &str = "model.language_model.embed_tokens.weight";
pub const HEAD: &str = "lm_head.weight";

pub fn layer_leaf(stem: &str) -> Option<(usize, &str)> {
    let (layer, leaf) = stem
        .strip_prefix("model.language_model.layers.")?
        .split_once('.')?;
    Some((layer.parse().ok()?, leaf))
}

fn attention_layer(stem: &str) -> Option<usize> {
    let (layer, leaf) = layer_leaf(stem)?;
    leaf.starts_with("self_attn.").then_some(layer)
}

pub fn split(
    cfg: &GlmNextConfig,
    stem: &str,
    attention: AttentionPlacement,
) -> Option<CoreSplit> {
    let split = core::split(cfg, stem)?;
    // In layer placement MLA stays whole. KDA and FFNs retain TP.
    let layer = attention_layer(stem);
    if attention == AttentionPlacement::Layers
        && layer.is_some_and(|i| cfg.attention[i] == GlmNextAttention::Mla)
    {
        return Some(CoreSplit::Whole);
    }
    Some(split)
}

fn dense_slices(
    cfg: &GlmNextConfig,
    view: &CheckpointView,
    rank: usize,
    ranks: usize,
    attention: AttentionPlacement,
) -> Result<Vec<DenseProjectionStaging>> {
    plan_dense_staging(view, &core::expected(cfg), core::NATIVE_CORE_WIDTHS, rank, ranks, |stem| rank_split(cfg, stem, attention, ranks))
}

/// How `ranks` cards hold a core matrix: one card holds it whole, also an input projection, which has no cross-rank
/// reduction before egress there.
pub fn rank_split(cfg: &GlmNextConfig, stem: &str, attention: AttentionPlacement, ranks: usize) -> Option<CoreSplit> {
    if ranks == 1 { core::split(cfg, stem).map(|_| CoreSplit::Whole) } else { split(cfg, stem, attention) }
}

/// Only whole-row pieces occur in packed exact operands.
pub struct PackedPart {
    pub source: ExactTensorStaging,
    pub offset: usize,
    pub bytes: usize,
    pub widen: bool,
    pub heads: Option<usize>,
}

impl PackedPart {
    pub fn scratch(&self) -> usize {
        if self.heads.is_some() {
            self.source.part.byte_length as usize
        } else if self.widen {
            self.bytes + self.bytes / 2
        } else {
            self.bytes
        }
    }
}

pub struct PackedView {
    pub name: String,
    pub parts: Vec<PackedPart>,
    pub bytes: usize,
}

/// A matrix the host decodes to BF16 while loading. Its arena view has the record's name and the BF16 size, as if
/// the checkpoint stored it as BF16.
pub struct DecodedRows {
    pub record_name: String,
    pub shape: [usize; 2],
    /// Host memory of the decode.
    pub host: usize,
}

impl DecodedRows {
    pub fn bytes(&self) -> usize {
        self.shape[0] * self.shape[1] * 2
    }
}

/// The embedding if the package stores it as `int8row`, and the head if it is encoded without output rotation.
fn decoded_rows(cfg: &GlmNextConfig, view: &CheckpointView) -> Result<Vec<DecodedRows>> {
    let manifest = view.fitq2().context("missing FITQ 2.0 manifest")?;
    let mut decoded = Vec::new();
    for (name, record) in &manifest.records {
        let (form, expected) = match &record.kind {
            Kind::Int8Row => ("int8row embedding", EMBEDDING),
            Kind::InputRotated { .. } => ("head without output rotation", HEAD),
            _ => continue,
        };
        let shape = [cfg.vocab_size, cfg.hidden];
        ensure!(
            name == expected && record.layer == -1 && record.shape == shape,
            "{name}: expected the {form} {expected} {shape:?}"
        );
        decoded.push(DecodedRows {
            record_name: name.clone(),
            shape,
            host: Bf16Rows::host_bytes(&record.kind, shape)?,
        });
    }
    Ok(decoded)
}

pub struct Absorption {
    pub source: ExactTensorStaging,
    pub rows: std::ops::Range<usize>,
    pub heads: usize,
    pub nope: usize,
    pub value: usize,
    pub latent: usize,
    pub uk: (String, usize),
    pub uv: (String, usize),
    pub pinned: usize,
}

fn prepare_mla(
    cfg: &GlmNextConfig,
    config: &serde_json::Value,
    prefix: &str,
    rank: usize,
    ranks: usize,
    remaining: &mut BTreeMap<String, ExactTensorStaging>,
    views: &mut Vec<PackedView>,
) -> Result<Absorption> {
    use cuteafd_loader_placement::{
        plan::checkpoint::usize_field,
        shared::dense_read::{PINNED_FLOOR_BYTES, STEP_BYTES},
    };
    use cuteafd_loader_plan::draft_physical::absorb_geometry;
    let text = config.get("text_config").unwrap_or(config);
    let dim = usize_field(text, "index_head_dim")?;
    let count = usize_field(text, "index_n_heads")?;
    ensure!(
        dim > 0 && count > 0 && cfg.heads % ranks == 0,
        "{prefix}: invalid MLA geometry"
    );
    let mut take = |leaf: &str, shape: &[usize]| -> Result<ExactTensorStaging> {
        let key = format!("{prefix}.self_attn.{leaf}");
        let t = remaining
            .remove(&key)
            .with_context(|| format!("missing {key}"))?;
        ensure!(
            t.dtype == DType::Bf16 && t.shape == shape,
            "{key}: expected BF16 {shape:?}"
        );
        Ok(t)
    };
    let (nope, value, latent) = (cfg.qk_nope_dim, cfg.v_head_dim, cfg.kv_lora_rank);
    let (rows, bytes, uk, uv) = absorb_geometry(cfg.heads, nope, value, latent)?;
    let source = take("kv_b_proj.weight", &[cfg.heads * rows, latent])?;
    for (name, leaf, shape) in [
        ("q_a_norm", "q_a_layernorm.weight", vec![cfg.q_lora_rank]),
        ("kv_a_norm", "kv_a_layernorm.weight", vec![latent]),
        (
            "w_iq",
            "indexer.wq_b.weight",
            vec![
                count.checked_mul(dim).context("indexer width overflow")?,
                cfg.q_lora_rank,
            ],
        ),
        ("k_norm_w", "indexer.k_norm.weight", vec![dim]),
        ("k_norm_b", "indexer.k_norm.bias", vec![dim]),
        (
            "ape",
            "indexer.index_kpool_compress_ape",
            vec![cfg.index_kpool, dim],
        ),
        ("w_ik", "indexer.wk.weight", vec![dim, cfg.hidden]),
    ] {
        let mut sources = vec![take(leaf, &shape)?];
        if name == "w_ik" {
            sources.push(take("indexer.weights_proj.weight", &[count, cfg.hidden])?);
            sources.push(take(
                "indexer.index_kpool_compress_gate",
                &[dim, cfg.hidden],
            )?);
        }
        let mut parts = Vec::new();
        let mut total = 0usize;
        for source in sources {
            let bytes = usize::try_from(source.part.byte_length)?;
            total = total
                .checked_add(bytes)
                .context("MLA operand size overflow")?;
            parts.push(PackedPart {
                source,
                offset: 0,
                bytes,
                widen: false,
                heads: None,
            });
        }
        views.push(PackedView {
            name: format!("{prefix}.{name}"),
            parts,
            bytes: total,
        });
    }
    let heads = cfg.heads / ranks;
    let first = rank * heads * rows;
    Ok(Absorption {
        source,
        rows: first..first + heads * rows,
        heads,
        nope,
        value,
        latent,
        uk: (format!("{prefix}.w_uk"), heads * uk),
        uv: (format!("{prefix}.w_uv"), heads * uv),
        pinned: (heads.min(STEP_BYTES / bytes) * bytes).max(PINNED_FLOOR_BYTES),
    })
}

/// The operands of a layer that the engine reads as FP32 whatever the checkpoint stores, besides those KDA packs.
fn is_fp32(name: &str) -> bool {
    layer_leaf(name).is_some_and(|(_, leaf)| {
        leaf == "mlp.gate.e_score_correction_bias"
            || ["attn", "ffn"].iter().any(|site| {
                leaf.strip_prefix("hc_").and_then(|leaf| leaf.strip_prefix(site))
                    .is_some_and(|part| matches!(part, "_fn" | "_scale" | "_base"))
            })
    })
}

/// Whether the target's head is BF16 on the card: stored so, or decoded while loading. No FITQ program runs it.
pub fn bf16_head(view: &CheckpointView) -> bool {
    view.fitq2().and_then(|m| m.records.get(HEAD))
        .is_some_and(|r| matches!(r.kind, Kind::Exact | Kind::InputRotated { .. }))
}

/// Whether `source` widens to FP32 while loading. The engine takes no other type for these operands.
fn widens(source: &ExactTensorStaging) -> Result<bool> {
    let name = &source.record_name;
    match source.dtype {
        _ if !is_fp32(name) => Ok(false),
        DType::F32 => Ok(false),
        DType::Bf16 => Ok(true),
        _ => anyhow::bail!("{name}: expected BF16 or FP32, found {:?}", source.dtype),
    }
}

/// Take the BF16 ones out of `exact`: they widen while loading, into an FP32 view with the tensor's name.
fn widen_fp32(exact: &mut Vec<ExactTensorStaging>) -> Result<Vec<PackedView>> {
    let mut views = Vec::new();
    let mut kept = Vec::with_capacity(exact.len());
    for source in exact.drain(..) {
        if !widens(&source)? {
            kept.push(source);
            continue;
        }
        let name = source.record_name.clone();
        let bytes = usize::try_from(source.part.byte_length)?.checked_mul(2).context("FP32 operand size overflow")?;
        views.push(PackedView {
            name,
            parts: vec![PackedPart { source, offset: 0, bytes, widen: true, heads: None }],
            bytes,
        });
    }
    *exact = kept;
    Ok(views)
}

fn prepare_attention(
    config: &serde_json::Value,
    owners: Option<&[u8]>,
    cfg: &GlmNextConfig,
    rank: usize,
    ranks: usize,
    exact: &mut Vec<ExactTensorStaging>,
) -> Result<(Vec<PackedView>, Vec<Absorption>)> {
    use KdaOperand as Op;
    let mut remaining: BTreeMap<_, _> = exact
        .drain(..)
        .map(|t| (t.record_name.clone(), t))
        .collect();
    let geometry = core::kda_geometry(cfg);
    let mut views = Vec::new();
    let mut absorptions = Vec::new();
    for (layer, kind) in cfg.attention.iter().enumerate() {
        let prefix = format!("model.language_model.layers.{layer}");
        if *kind == GlmNextAttention::Mla {
            if owners.is_none_or(|o| usize::from(o[layer]) == rank) {
                let (rank, ranks) = if owners.is_some() {
                    (0, 1)
                } else {
                    (rank, ranks)
                };
                absorptions.push(prepare_mla(
                    cfg,
                    config,
                    &prefix,
                    rank,
                    ranks,
                    &mut remaining,
                    &mut views,
                )?);
            }
            continue;
        }
        for op in [
            Op::WAux,
            Op::WFg,
            Op::ConvW,
            Op::ALog,
            Op::DtBias,
            Op::ONorm,
        ] {
            let name = format!("{prefix}.{}", op.name());
            let plan = geometry
                .plan(op, ranks, |role| {
                    let key = core::kda_name(&prefix, role);
                    let source = remaining.get(&key).ok_or_else(|| KdaError::Source(key))?;
                    Ok((source.dtype.clone(), source.shape.clone()))
                })
                .with_context(|| name.clone())?;
            let width = if plan.dtype == DType::F32 { 4 } else { 2 };
            let mut parts = Vec::new();
            let mut bytes = 0;
            for piece in &plan.ranks[rank] {
                let source = remaining
                    .remove(&core::kda_name(&prefix, piece.role))
                    .context("missing KDA exact source")?;
                ensure!(
                    piece.window == (0..piece.cols) && piece.at * width == bytes,
                    "{name}: noncontiguous KDA piece"
                );
                let input = if source.dtype == DType::F32 { 4 } else { 2 };
                let size = piece.elements() * width;
                parts.push(PackedPart {
                    source,
                    offset: piece.rows.start * piece.cols * input,
                    bytes: size,
                    widen: input != width,
                    heads: plan.a_log,
                });
                bytes += size;
            }
            views.push(PackedView { name, parts, bytes });
        }
    }
    exact.extend(remaining.into_values());
    Ok((views, absorptions))
}

/// Native dense owners after placement. Only ranks with local tensors need an arena.
pub struct DenseRank<'a> {
    snapshot: &'a std::path::Path,
    manifest: &'a Manifest,
    projections: Vec<DenseProjectionStaging>,
    exact: Vec<ExactTensorStaging>,
    decoded: Vec<DecodedRows>,
    packed: Vec<PackedView>,
    absorptions: Vec<Absorption>,
    layout: WeightArenaLayout,
    peak: u64,
}

impl<'a> DenseRank<'a> {
    /// Use the same per-layer MLA owner vector as CoreCharges. Head and context
    /// placements omit it and replicate only the unsplit attention projections.
    pub fn new(
        view: &'a CheckpointView,
        rank: usize,
        ranks: usize,
        mla_owners: Option<&[u8]>,
    ) -> Result<Option<Self>> {
        Self::with_embedding(view, rank, ranks, mla_owners, 0)
    }

    /// Mount the active exact records verbatim alongside the trellises. This
    /// describes raw staging, before KDA packing and MLA absorption for serving.
    pub fn with_embedding(
        view: &'a CheckpointView,
        rank: usize,
        ranks: usize,
        mla_owners: Option<&[u8]>,
        embedding_rank: usize,
    ) -> Result<Option<Self>> {
        Self::placed(view, rank, ranks, mla_owners, embedding_rank, false)
    }

    /// Replace raw attention sources with native KDA and MLA operands, and widen the FP32 operands of each layer.
    pub fn prepared(
        view: &'a CheckpointView,
        rank: usize,
        ranks: usize,
        mla_owners: Option<&[u8]>,
        embedding_rank: usize,
    ) -> Result<Option<Self>> {
        Self::placed(view, rank, ranks, mla_owners, embedding_rank, true)
    }

    fn placed(
        view: &'a CheckpointView,
        rank: usize,
        ranks: usize,
        mla_owners: Option<&[u8]>,
        embedding_rank: usize,
        prepare: bool,
    ) -> Result<Option<Self>> {
        ensure!(
            rank < ranks && embedding_rank < ranks,
            "invalid GLM Flash FITQ rank"
        );
        let config = view.config()?;
        let cfg = GlmNextConfig::from_hf(&config)?;
        let attention = if let Some(owners) = mla_owners {
            ensure!(
                ranks == 2
                    && owners.len() == cfg.layers
                    && cfg
                        .attention
                        .iter()
                        .zip(owners)
                        .all(|(kind, &owner)| *kind != GlmNextAttention::Mla
                            || usize::from(owner) < ranks),
                "invalid GLM Flash FITQ MLA owners"
            );
            AttentionPlacement::Layers
        } else {
            AttentionPlacement::Heads
        };
        let mut exact = Vec::new();
        for tensor in plan_exact_staging(view)? {
            let name = tensor.record_name.as_str();
            if super::is_vision(name) {
                continue;
            }
            let local = if let Some((layer, leaf)) = layer_leaf(name) {
                ensure!(
                    layer < cfg.layers && tensor.layer == layer as i64,
                    "{name}: invalid GLM Flash exact layer"
                );
                !leaf.starts_with("self_attn.")
                    || cfg.attention[layer] != GlmNextAttention::Mla
                    || mla_owners.is_none_or(|owners| usize::from(owners[layer]) == rank)
            } else {
                ensure!(
                    tensor.layer == -1,
                    "{name}: invalid GLM Flash global tensor"
                );
                if name == EMBEDDING || name == HEAD {
                    ensure!(
                        tensor.dtype == DType::Bf16 && tensor.shape == [cfg.vocab_size, cfg.hidden],
                        "{name}: expected BF16 [vocab, hidden]"
                    );
                }
                if name == EMBEDDING {
                    rank == embedding_rank
                } else {
                    rank == 0
                }
            };
            if local {
                exact.push(tensor);
            }
        }
        let mut decoded = decoded_rows(&cfg, view)?;
        // The head is whole on the first card, as an encoded one is.
        decoded.retain(|d| rank == if d.record_name == EMBEDDING { embedding_rank } else { 0 });
        let projections = Self::placed_projections(&cfg, view, rank, ranks, attention, mla_owners)?;
        if projections.is_empty() && exact.is_empty() && decoded.is_empty() {
            return Ok(None);
        }
        let (packed, absorptions) = if prepare {
            let (mut packed, absorptions) =
                prepare_attention(&config, mla_owners, &cfg, rank, ranks, &mut exact)?;
            packed.extend(widen_fp32(&mut exact)?);
            (packed, absorptions)
        } else {
            Default::default()
        };
        Self::assemble(
            view,
            format!("glmf/fitq2/dense/{rank}"),
            projections,
            exact,
            decoded,
            packed,
            absorptions,
        )
        .map(Some)
    }

    fn assemble(
        view: &'a CheckpointView,
        id: String,
        projections: Vec<DenseProjectionStaging>,
        exact: Vec<ExactTensorStaging>,
        decoded: Vec<DecodedRows>,
        packed: Vec<PackedView>,
        absorptions: Vec<Absorption>,
    ) -> Result<Self> {
        let pinned = absorptions.iter().map(|a| a.pinned).max().unwrap_or(0);
        let absorbed_bytes = absorptions
            .iter()
            .map(|a| (a.uk.1 + a.uv.1) as u64)
            .sum::<u64>();
        let packed_peak = packed
            .iter()
            .flat_map(|v| &v.parts)
            .map(PackedPart::scratch)
            .max()
            .unwrap_or(0);
        let packed_bytes = packed.iter().map(|v| v.bytes as u64).sum::<u64>();
        let decoded_bytes = decoded.iter().map(|d| d.bytes() as u64).sum::<u64>();
        let decoded_peak = decoded.iter().map(|d| d.host).max().unwrap_or(0);
        let mut exact_views = exact
            .iter()
            .map(|t| Ok((t.record_name.clone(), usize::try_from(t.part.byte_length)?)))
            .collect::<Result<Vec<_>>>()?;
        // The exact tensors are in name order already. A decoded one takes the place it has in a BF16 package.
        exact_views.extend(decoded.iter().map(|d| (d.record_name.clone(), d.bytes())));
        exact_views.sort();
        let layout = WeightArenaLayout::new(
            id,
            projections
                .iter()
                .flat_map(DenseProjectionStaging::arena_regions)
                .chain(exact_views)
                .chain(
                    absorptions
                        .iter()
                        .flat_map(|a| [a.uk.clone(), a.uv.clone()]),
                )
                .chain(packed.iter().map(|v| (v.name.clone(), v.bytes))),
        )?;
        let accounting = resident_accounting(&exact, &projections, &[])?;
        ensure!(
            layout.payload_bytes() as u64
                == accounting.dense_matrix_bytes.total()?
                    + accounting.exact_bytes
                    + decoded_bytes
                    + packed_bytes
                    + absorbed_bytes,
            "GLM Flash FITQ mount payload disagrees with inventory"
        );
        Ok(Self {
            snapshot: view.snapshot(),
            manifest: view.fitq2().context("missing FITQ 2.0 manifest")?,
            projections,
            exact,
            decoded,
            packed,
            absorptions,
            layout,
            peak: accounting
                .peak_transient_staging_bytes
                .max(packed_peak.max(pinned).max(decoded_peak) as u64),
        })
    }

    pub fn a8_block(&self) -> cuteafd_loader_io::formats::fitq2::A8Block {
        self.manifest.a8
    }

    // Before placement, Layers counts each whole MLA once in the aggregate
    // inventory. Only a solved owner vector can produce a mountable Layers plan.
    fn placed_projections(
        cfg: &GlmNextConfig,
        view: &'a CheckpointView,
        rank: usize,
        ranks: usize,
        attention: AttentionPlacement,
        mla_owners: Option<&[u8]>,
    ) -> Result<Vec<DenseProjectionStaging>> {
        let mut projections = dense_slices(cfg, view, rank, ranks, attention)?;
        projections.retain(|p| {
            if p.stem == "lm_head" {
                return rank == 0;
            }
            let Some(owners) = mla_owners else {
                return true;
            };
            // Only validated layer stems reach here. KDA and FFNs stay split.
            let Some(layer) = attention_layer(&p.stem) else {
                return true;
            };
            cfg.attention[layer] != GlmNextAttention::Mla || usize::from(owners[layer]) == rank
        });
        Ok(projections)
    }

    pub fn absorptions(&self) -> &[Absorption] {
        &self.absorptions
    }
    pub fn packed(&self) -> &[PackedView] {
        &self.packed
    }

    pub fn exact(&self) -> &[ExactTensorStaging] {
        &self.exact
    }

    pub fn decoded(&self) -> &[DecodedRows] {
        &self.decoded
    }

    /// Open a matrix of [`Self::decoded`] for reading. It reads the row scales.
    pub fn open_rows(&self, matrix: &DecodedRows) -> Result<Bf16Rows> {
        Bf16Rows::open(self.snapshot, self.manifest, &matrix.record_name)
    }

    pub fn layout(&self) -> &WeightArenaLayout {
        &self.layout
    }
    pub fn snapshot(&self) -> &std::path::Path {
        self.snapshot
    }
    pub fn projections(&self) -> &[DenseProjectionStaging] {
        &self.projections
    }
    pub fn peak_transient_bytes(&self) -> u64 {
        self.peak
    }
}

/// The slot programs of a GLM Flash checkpoint's routed experts. `None` without routed backbone layers.
pub fn routed_programs(view: &CheckpointView) -> Result<Option<SlotPrograms>> {
    if fitq2_layer_codes(view)?.is_empty() {
        return Ok(None);
    }
    Ok(Some(fitq2_routed_programs(view, true)?))
}

pub(crate) fn routed_layers<'a>(
    cfg: &GlmNextConfig,
    routed: &'a BTreeMap<String, RoutedLayerStaging>,
    inventory: &BTreeMap<String, MatrixBytes>,
    programs: SlotPrograms,
    ep_groups: usize,
    ep_rank: usize,
) -> Result<Option<Vec<&'a RoutedLayerStaging>>> {
    ensure!(
        routed.keys().eq(inventory.keys()),
        "GLM Flash FITQ routed layer mismatch"
    );
    let expected_experts = cuteafd_core::tp_units::fitq_ep_group_size(cfg.experts, ep_groups, ep_rank)
        .map_err(|_| anyhow::anyhow!("invalid GLM Flash FITQ EP group {ep_rank}/{ep_groups}"))?;
    let mut layers = Vec::new();
    for (i, &is_dense) in cfg.dense.iter().enumerate() {
        if is_dense {
            continue;
        }
        let short = format!("model.layers.{i}.mlp");
        let long = format!("model.language_model.layers.{i}.mlp");
        let Some(layer) = routed.get(&short).or_else(|| routed.get(&long)) else {
            return Ok(None);
        };
        ensure!(
            layer.hidden == cfg.hidden
                && layer.experts == expected_experts
                && layer.global_intermediate == cfg.moe_intermediate
                && layer.gated,
            "invalid GLM Flash FITQ expert geometry at layer {i}"
        );
        let markers: Vec<usize> = layer.tiers.iter().map(|t| t.marker as usize).collect();
        let local_codes: BTreeSet<usize> = markers.iter().copied().collect();
        let Ok(expected) = slot_layer_tiers(programs, &local_codes) else {
            return Ok(None);
        };
        if markers != expected {
            return Ok(None);
        }
        if ep_groups == 1 {
            ensure!(
                inventory.get(&layer.layer_prefix) == Some(&layer.matrix_bytes),
                "GLM Flash FITQ routed staging disagrees with inventory at {}",
                layer.layer_prefix
            );
        }
        layers.push(layer);
    }
    ensure!(
        layers.len() == routed.len(),
        "unexpected or ambiguous GLM Flash routed layer"
    );
    Ok(Some(layers))
}

/// Only stacks share one input unconditionally. KDA V and MLA kv_a
/// check the resident inputs and can always rotate separately.
fn check_stack_signs(dense: &[DenseProjectionStaging]) -> Result<()> {
    use crate::families::glm5_flash::core_admission::STACK_GROUPS;
    let mut groups = BTreeMap::new();
    for weight in dense {
        let Some((layer, leaf)) = layer_leaf(&weight.stem) else {
            continue;
        };
        let Some(index) = STACK_GROUPS.iter().position(|group| group.contains(&leaf)) else {
            continue;
        };
        groups
            .entry((layer, index))
            .or_insert_with(Vec::new)
            .push(weight);
    }
    for ((layer, index), group) in groups {
        if group.len() == STACK_GROUPS[index].len()
            && group.iter().all(|w| w.marker == group[0].marker)
        {
            ensure!(
                group
                    .iter()
                    .all(|w| w.sign_in_record == group[0].sign_in_record),
                "GLM Flash layer {layer} stacked INT8 decode requires the same sign_in record, set EXL3_DECODE=exact"
            );
        }
    }
    Ok(())
}

pub(super) fn plan(ctx: &Fitq2PlanContext<'_>) -> Result<Option<ExecutablePlan>> {
    let inv = ctx.inventory;
    if !ctx.input.checkpoint().missing_shards.is_empty() || inv.routed_per_rank.is_empty() {
        return Ok(None);
    }
    let cfg = GlmNextConfig::from_hf(&ctx.view.config()?)?;
    let (tower, exact): (Vec<_>, Vec<_>) =
        plan_exact_staging(ctx.view)?.into_iter().partition(|t| super::is_vision(&t.record_name));
    let tower_bytes = tower.iter().map(|t| t.part.byte_length).sum::<u64>();
    let dense = DenseRank::placed_projections(
        &cfg,
        ctx.view,
        0,
        ctx.rtx_gpus,
        ctx.attention_placement,
        None,
    )?;

    let slices = inv
        .dense_slices
        .as_ref()
        .context("missing GLM Flash dense slices")?;
    ensure!(
        slices.len() == dense.len()
            && dense.iter().all(|d| {
                slices.get(&d.stem).is_some_and(|s| {
                    s.tp == d.ranks && s.shape == d.local_shape && s.bytes == d.matrix_bytes()
                })
            }),
        "GLM Flash FITQ dense staging disagrees with inventory"
    );

    let Some(programs) = routed_programs(ctx.view)? else {
        return Ok(None);
    };

    let order = ExpertTileOrder::InputMajor;
    let block = ctx.view.fitq2().context("GLM Flash FITQ 2.0 manifest missing")?.a8;
    let decode = ctx
        .options
        .layout
        .as_ref()
        .map_or(ctx.options.fitq_decode, |l| l.fitq_decode)
        .for_a8_block(block)?;
    let decode_rows = ctx.options.layout.as_ref().map_or_else(
        || ctx.options.decode_rows.unwrap_or(crate::serving_capacity::GLMF_DECODE_ROWS as u32),
        |layout| layout.decode_rows,
    ).max(1);
    let prefill = ctx
        .options
        .layout
        .as_ref()
        .map_or(ctx.options.fitq_prefill, |l| l.fitq_prefill)
        .for_a8_block(block)?
        .for_decode_rows(decode_rows)?;
    if decode.int8() {
        decode.check_checkpoint(
            ctx.view.snapshot(),
            "glm5_flash",
            Some(cuteafd_loader_io::Exl3Codebook::FitqF32),
        )?;
        crate::families::glm5_flash::core_admission::check_decode(
            decode,
            usize::try_from(decode_rows)?,
        )?;
    }
    if decode.opt_in().core.dense() {
        check_stack_signs(&dense)?;
    }
    use crate::placement::families::glm5_flash::admission::fitq2::routed_arena;

    // The inventory reports one shard (widest EP group when EP > 1). Check every rank against
    // admission before publishing the widest rank's representative extent, including inter-layer gaps.
    let spark = ctx.options.placement.spark_ranks() != 0;
    let world = inv.routed_tp * inv.routed_ep;
    let mut group_arena: Vec<Option<(usize, usize)>> = vec![None; inv.routed_ep];
    let mut widest_layer_matrix: BTreeMap<String, MatrixBytes> = BTreeMap::new();
    let mut representative = None;
    for rank in 0..world {
        let ep_rank = rank / inv.routed_tp;
        let tp_rank = rank % inv.routed_tp;
        let routed = cuteafd_loader_placement::formats::fitq2::plan_routed_staging_ep(
            ctx.view,
            inv.routed_tp,
            tp_rank,
            inv.routed_ep,
            ep_rank,
            spark,
            prefill.routed() == Request::Int8,
            order,
        )?;
        let Some(layers) = routed_layers(&cfg, &routed, &inv.routed_per_rank, programs, inv.routed_ep, ep_rank)? else {
            return Ok(None);
        };
        let arena = routed_arena(&layers, cfg.experts, spark, world, rank, 0)?;
        if let Some((bytes, padding)) = group_arena[ep_rank] {
            ensure!(
                bytes == arena.bytes() && padding == arena.padding_bytes(),
                "GLM Flash FITQ routed arena differs at rank {rank} inside EP group {ep_rank}"
            );
        } else {
            group_arena[ep_rank] = Some((arena.bytes(), arena.padding_bytes()));
            for layer in &layers {
                let entry = widest_layer_matrix
                    .entry(layer.layer_prefix.clone())
                    .or_insert_with(|| layer.matrix_bytes.clone());
                if layer.matrix_bytes.total()? > entry.total()? {
                    *entry = layer.matrix_bytes.clone();
                }
            }
            let acc = resident_accounting(&exact, &dense, &layers)?;
            let replace = representative
                .as_ref()
                .is_none_or(|(_, prev_bytes, _)| arena.bytes() > *prev_bytes);
            if replace {
                representative = Some((acc, arena.bytes(), arena.padding_bytes()));
            }
        }
    }
    if inv.routed_ep > 1 {
        ensure!(
            widest_layer_matrix == inv.routed_per_rank,
            "GLM Flash FITQ EP-group widest routed staging disagrees with inventory"
        );
    }
    let (mut accounting, _, padding) = representative.context("missing FITQ routed rank")?;
    ensure!(
        accounting.exact_bytes.checked_add(tower_bytes) == Some(inv.exact_bytes),
        "GLM Flash FITQ exact tensor bytes mismatch"
    );
    // An operand widened while loading is resident as FP32.
    for tensor in &exact {
        if widens(tensor)? {
            accounting.set_resident_exact_bytes(accounting.exact_bytes + tensor.part.byte_length)?;
        }
    }
    // A matrix decoded while loading is resident as BF16, not at its size in the package.
    for matrix in decoded_rows(&cfg, ctx.view)? {
        accounting.set_resident_exact_bytes(accounting.exact_bytes + matrix.bytes() as u64)?;
        accounting.peak_transient_staging_bytes =
            accounting.peak_transient_staging_bytes.max(matrix.host as u64);
    }
    let padding = padding as u64;
    accounting.total_resident_bytes = accounting
        .total_resident_bytes
        .checked_sub(accounting.routed_arena_alignment_bytes)
        .and_then(|v| v.checked_add(padding))
        .context("GLM Flash FITQ rank arena overflow")?;
    accounting.routed_arena_alignment_bytes = padding;
    accounting.validate()?;

    Ok(Some(ExecutablePlan {
        runtime: RuntimeStatus::Planned,
        accounting,
        expert_tile_order: order,
        host_ledger: None,
        unqualified_work_warnings: Vec::new(),
        memory_layout: None,
        placement_supported: false,
        fits: false,
        hints: vec![Hint {
            what: "GLM Flash FITQ staging covers active exact tensors, one dense slice and one routed shard before placement".into(),
            how: "Serving requires the native dense arena, validated kernel packages and a solved device layout".into(),
        }],
        deployment: Default::default(),
    }))
}

/// Rewrite only the activation metadata of a generated checkpoint, preserving
/// its tensor records. None means the legacy default, JSON null means whole-token.
#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub fn set_activation_block(dir: &std::path::Path, block: Option<serde_json::Value>) -> Result<()> {
    let path = dir.join(cuteafd_loader_io::formats::fitq2::MANIFEST);
    let mut doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    doc["meta"].as_object_mut().unwrap().remove("a8_block_size");
    if let Some(block) = block {
        doc["meta"]["a8_block_size"] = block;
    }
    std::fs::write(path, serde_json::to_vec(&doc)?)?;
    Ok(())
}

#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub fn generate_dense_checkpoint(dir: &std::path::Path) -> Result<()> {
    generate_with_geometry(dir, 256, 256)
}

#[cfg(any(test, feature = "test-support"))]
pub(crate) fn generate_with_geometry(
    dir: &std::path::Path,
    latent: usize,
    vocab: usize,
) -> Result<()> {
    generate_with_dense_prefix(dir, latent, vocab, 0)
}

#[cfg(any(test, feature = "test-support"))]
pub(crate) fn generate_with_dense_prefix(
    dir: &std::path::Path,
    latent: usize,
    vocab: usize,
    dense: usize,
) -> Result<()> {
    generate_fixture(dir, latent, vocab, dense, None)
}

#[cfg(test)]
fn generate_mtp_checkpoint(dir: &std::path::Path, eh_code: &str) -> Result<()> {
    generate_fixture(dir, 256, 256, 0, Some(eh_code))
}

#[cfg(any(test, feature = "test-support"))]
pub(crate) fn generate_fixture(
    dir: &std::path::Path,
    latent: usize,
    vocab: usize,
    dense: usize,
    eh_code: Option<&str>,
) -> Result<()> {
    generate_fixture_with_codes(
        dir,
        latent,
        vocab,
        dense,
        eh_code,
        &[&["fq2", "fq3"], &["fq2", "fq3"]],
        &["fq2p5", "fq3p5"],
    )
}

/// Store the embedding of a generated checkpoint as `int8row` or as the BF16 rows that stands for, and return these
/// rows. They come from the definition, not from the loader: `scale * (u8 - 128)` in FP64, rounded to the nearest BF16.
#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub fn store_embedding(dir: &std::path::Path, int8row: bool) -> Vec<u8> {
    use cuteafd_loader_io::formats::fitq2::fixture::{edit_package, int8row_record, PartSpec};
    let nearest = |value: f64| -> u16 {
        let float = |bits: u16| f64::from(f32::from_bits(u32::from(bits) << 16));
        let below = ((value.abs() as f32).to_bits() >> 16) as u16;
        let (low, high) = (value.abs() - float(below), float(below + 1) - value.abs());
        let up = high < low || high == low && below % 2 == 1;
        below + u16::from(up) | u16::from(value.is_sign_negative()) << 15
    };
    let mut rows = Vec::new();
    edit_package(dir, [EMBEDDING, "lm_head.weight"], |records| {
        let (_, (record, _)) = &records[EMBEDDING];
        let shape: [usize; 2] = serde_json::from_value(record["shape"].clone()).unwrap();
        // Every mantissa and sign, exponents 2^-14 to 2^15, and the smallest and largest subnormal.
        let scale = |row: usize| match row % 97 {
            0 => 0x0001,
            1 => 0x83ff,
            _ => (0x0400 + (row * 947 % 0x7800) as u16) | (row as u16 % 2) << 15,
        };
        let float = |bits: u16| -> f64 {
            let (exponent, mantissa) = (i32::from(bits >> 10 & 31), f64::from(bits & 1023));
            let size = if exponent == 0 { mantissa * 2f64.powi(-24) } else { (1024.0 + mantissa) * 2f64.powi(exponent - 25) };
            if bits >> 15 == 1 { -size } else { size }
        };
        let scales: Vec<u16> = (0..shape[0]).map(scale).collect();
        let u8s: Vec<u8> = (0..shape[0] * shape[1]).map(|i| (i / shape[1] * 31 + i % shape[1] * 7) as u8).collect();
        rows = u8s.iter().enumerate()
            .flat_map(|(i, &u)| nearest(float(scales[i / shape[1]]) * (f64::from(u) - 128.0)).to_le_bytes())
            .collect();
        let stored = if int8row {
            int8row_record(shape, &scales, u8s)
        } else {
            (record.clone(), vec![PartSpec("data", "BF16", shape.to_vec(), rows.clone())])
        };
        records.insert(EMBEDDING.into(), (-1, stored));
    });
    rows
}

/// Store the head of a package without output rotation, its rows given by [`patterned_bytes`], as `plain8` or as the
/// BF16 rows it stands for. They come from the definition: `row * H * diag(signs)`, with `H` the orthonormal Hadamard
/// matrix of 128. Returns the BF16 rows.
#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub fn store_head(dir: &std::path::Path, encoded: bool) -> Vec<u8> {
    use cuteafd_loader_io::formats::fitq2::fixture::{edit_package, patterned_bytes, PartSpec};
    let mut rows = Vec::new();
    edit_package(dir, [EMBEDDING, HEAD], |records| {
        let (_, (record, _)) = records.remove(HEAD).unwrap();
        let [n, k]: [usize; 2] = serde_json::from_value(record["shape"].clone()).unwrap();
        // The other matrices of the input keep the signs, so the head gets its own.
        let signs = patterned_bytes(31, "U32", k / 8);
        let u8s = patterned_bytes(32, "U8", n * k);
        // Powers of two, so that FP32 holds every scaled value and FP64 every sum.
        let scales: Vec<f32> = (0..n).map(|row| 2f32.powi((row % 23) as i32 - 11) * if row % 3 == 0 { -1.0 } else { 1.0 }).collect();
        for row in 0..n {
            for column in 0..k {
                let block = column / 128 * 128;
                let sum = (0..128).fold(0f64, |sum, i| {
                    let value = f64::from(scales[row]) * (f64::from(u8s[row * k + block + i]) - 128.0);
                    if (i & (column % 128)).count_ones() % 2 == 1 { sum - value } else { sum + value }
                });
                let negative = signs[column / 8] >> (column % 8) & 1 == 1;
                let value = sum / 128f64.sqrt() * if negative { -1.0 } else { 1.0 };
                let bits = (value as f32).to_bits();
                let up = bits & 0x8000 != 0 && bits & 0x1_7fff != 0;
                rows.extend_from_slice(&(((bits >> 16) + u32::from(up)) as u16).to_le_bytes());
            }
        }
        if encoded {
            let record = serde_json::json!({"kind":"signs","role":"signs","n":k,"block":128,"shape":[k]});
            records.insert("lm_head.sign_in".into(), (-1, (record, vec![PartSpec("bits", "U32", vec![k / 32], signs)])));
            let record = serde_json::json!({"kind":"plain8","role":"head","shape":[n,k],"rot_in":128,"rot_out":1,
                "sign_in":"lm_head.sign_in"});
            let s_row = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
            records.insert(HEAD.into(), (-1, (record, vec![PartSpec("s_row", "F32", vec![n], s_row),
                PartSpec("u8", "U8", vec![n, k], u8s)])));
        } else {
            let record = serde_json::json!({"kind":"exact","dtype":"BF16","role":"head","shape":[n,k]});
            records.insert(HEAD.into(), (-1, (record, vec![PartSpec("data", "BF16", vec![n, k], rows.clone())])));
        }
    });
    rows
}

/// Add the hyper-connection operands and router biases of a real checkpoint, `fn_dtype` being the type of the `fn`
/// matrices. Returns the bytes of every added tensor.
#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub fn add_fp32_operands(dir: &std::path::Path, fn_dtype: &'static str) -> BTreeMap<String, Vec<u8>> {
    use cuteafd_loader_io::formats::fitq2::fixture::{edit_package, patterned_bytes, PartSpec};
    let mut added = BTreeMap::new();
    edit_package(dir, [EMBEDDING, "lm_head.weight"], |records| {
        for layer in 0..2 {
            let mut add = |leaf: String, dtype: &'static str, shape: Vec<usize>| {
                let name = format!("model.language_model.layers.{layer}.{leaf}");
                let width = if dtype == "F32" { 4 } else { 2 };
                let bytes = patterned_bytes(added.len() as u64, dtype, shape.iter().product::<usize>() * width);
                added.insert(name.clone(), bytes.clone());
                let record = serde_json::json!({"kind":"exact","dtype":dtype,"role":"native","shape":shape});
                records.insert(name, (layer, (record, vec![PartSpec("data", dtype, shape, bytes)])));
            };
            for site in ["attn", "ffn"] {
                add(format!("hc_{site}_fn"), fn_dtype, vec![24, 1024]);
                add(format!("hc_{site}_scale"), "F32", vec![3]);
                add(format!("hc_{site}_base"), "F32", vec![24]);
            }
            add("mlp.gate.e_score_correction_bias".into(), "F32", vec![2]);
        }
    });
    added
}

/// Add three unencoded tensors of the vision tower. Returns their bytes in the package.
#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub fn add_tower(dir: &std::path::Path) -> u64 {
    use cuteafd_loader_io::formats::fitq2::fixture::{edit_package, patterned_bytes, PartSpec};
    let mut total = 0;
    edit_package(dir, [EMBEDDING, "lm_head.weight"], |records| {
        for (leaf, len) in [("patch_embed.proj.bias", 1024), ("post_layernorm.weight", 1024), ("downsample.bias", 4096)] {
            let record = serde_json::json!({"kind":"exact","dtype":"BF16","role":"native","shape":[len]});
            let data = PartSpec("data", "BF16", vec![len], patterned_bytes(len as u64, "BF16", 2 * len));
            records.insert(format!("model.visual.{leaf}"), (-1, (record, vec![data])));
            total += 2 * len as u64;
        }
    });
    total
}

/// Generate a miniature GLM Flash FITQ 2.0 checkpoint via the repo generator
/// (`generate_custom_checkpoint`, zero synthetic `np.zeros` fixtures) with explicit
/// per-layer routed expert codes (`layer_codes`) and optional MTP expert codes (`mtp_codes`).
#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub fn generate_fixture_with_codes(
    dir: &std::path::Path,
    latent: usize,
    vocab: usize,
    dense: usize,
    eh_code: Option<&str>,
    layer_codes: &[&[&str]],
    mtp_codes: &[&str],
) -> Result<()> {
    generate_fixture_with_dense_codes(dir, latent, vocab, dense, eh_code, layer_codes, mtp_codes, |_| None)
}

/// [`generate_fixture_with_codes`], with the code `dense_code` gives, if any, for a dense matrix by tensor name.
#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn generate_fixture_with_dense_codes(
    dir: &std::path::Path,
    latent: usize,
    vocab: usize,
    dense: usize,
    eh_code: Option<&str>,
    layer_codes: &[&[&str]],
    mtp_codes: &[&str],
    dense_code: impl Fn(&str) -> Option<&'static str>,
) -> Result<()> {
    use cuteafd_loader_io::formats::fitq2::fixture::{
        FixtureLinearSpec, generate_custom_checkpoint,
    };
    use serde_json::json;
    let num_experts = layer_codes
        .iter()
        .map(|c| c.len())
        .chain(eh_code.map(|_| mtp_codes.len()))
        .max()
        .unwrap_or(2)
        .max(2);
    let mut linears = Vec::new();
    let mut add = |layer, stem: String, code: &str| {
        linears.push(FixtureLinearSpec {
            record_name: format!("{stem}.weight"),
            layer,
            role: "proj".into(),
            shape: [256, 256],
            code: code.into(),
            sign_in: "input".into(),
            shard: 0,
        });
    };
    add(
        0,
        "model.language_model.layers.0.self_attn.q_proj".into(),
        "fq6",
    );
    add(
        0,
        "model.language_model.layers.0.self_attn.o_proj".into(),
        "fq6",
    );
    add(
        1,
        "model.language_model.layers.1.self_attn.q_b_proj".into(),
        "fq6",
    );
    add(-1, "lm_head".into(), "fq6");
    for (idx, (layer, root)) in [(0, "model"), (1, "model.language_model")]
        .into_iter()
        .enumerate()
        .skip(dense)
    {
        let codes = layer_codes.get(idx).copied().unwrap_or(&["fq2", "fq3"]);
        for expert in 0..num_experts {
            let code = codes[expert % codes.len()];
            for leaf in ["gate_proj", "up_proj", "down_proj"] {
                add(
                    layer,
                    format!("{root}.layers.{layer}.mlp.experts.{expert}.{leaf}"),
                    code,
                );
            }
        }
    }
    let mut signs = vec![("input", 256, 0, 0), ("out", 2048, 0, 0)];
    if let Some(code) = eh_code {
        let root = "model.language_model.layers.2";
        for leaf in [
            "self_attn.q_a_proj",
            "self_attn.kv_a_proj_with_mqa",
            "self_attn.q_b_proj",
            "self_attn.o_proj",
            "mlp.shared_experts.gate_proj",
            "mlp.shared_experts.up_proj",
            "mlp.shared_experts.down_proj",
        ] {
            add(2, format!("{root}.{leaf}"), "fq6");
        }
        for expert in 0..num_experts {
            let tier = mtp_codes[expert % mtp_codes.len()];
            for leaf in ["gate_proj", "up_proj", "down_proj"] {
                add(2, format!("{root}.mlp.experts.{expert}.{leaf}"), tier);
            }
        }
        if code != "bf16" {
            add(2, format!("{root}.eh_proj"), code);
            let eh = linears.last_mut().unwrap();
            eh.shape = [256, 512];
            eh.sign_in = "envelope".into();
            signs.push(("envelope", 512, 2, 0));
        }
        let kv = linears
            .iter_mut()
            .find(|p| p.record_name.ends_with(".kv_a_proj_with_mqa.weight"))
            .unwrap();
        kv.shape = [latent, 256];
    }
    for linear in linears.iter_mut().filter(|p| !p.record_name.contains(".experts.")) {
        if let Some(code) = dense_code(&linear.record_name) {
            linear.code = code.into();
        }
    }
    linears[3].shape = [vocab, 256];
    linears[0].shape = [2048, 256];
    linears[1].shape = [256, 2048];
    linears[1].sign_in = "out".into();
    type FixtureExact<'a> = (&'a str, &'static str, Vec<usize>, i64, &'static str, usize);
    fn target_exact(vocab: usize, latent: usize) -> Vec<FixtureExact<'static>> {
        vec![
            (
                "model.language_model.norm.weight",
                "BF16",
                vec![256],
                -1,
                "norm",
                0,
            ),
            (EMBEDDING, "BF16", vec![vocab, 256], -1, "embedding", 0),
            (
                "model.language_model.layers.0.self_attn.f_a_proj.weight",
                "BF16",
                vec![128, 256],
                0,
                "native",
                0,
            ),
            (
                "model.language_model.layers.0.self_attn.g_a_proj.weight",
                "BF16",
                vec![128, 256],
                0,
                "native",
                0,
            ),
            (
                "model.language_model.layers.0.self_attn.b_proj.weight",
                "BF16",
                vec![16, 256],
                0,
                "native",
                0,
            ),
            (
                "model.language_model.layers.0.self_attn.f_b_proj.weight",
                "BF16",
                vec![2048, 128],
                0,
                "native",
                0,
            ),
            (
                "model.language_model.layers.0.self_attn.g_b_proj.weight",
                "BF16",
                vec![2048, 128],
                0,
                "native",
                0,
            ),
            (
                "model.language_model.layers.0.self_attn.q_conv1d.weight",
                "BF16",
                vec![2048, 1, 4],
                0,
                "native",
                0,
            ),
            (
                "model.language_model.layers.0.self_attn.k_conv1d.weight",
                "BF16",
                vec![2048, 1, 4],
                0,
                "native",
                0,
            ),
            (
                "model.language_model.layers.0.self_attn.v_conv1d.weight",
                "BF16",
                vec![2048, 1, 4],
                0,
                "native",
                0,
            ),
            (
                "model.language_model.layers.0.self_attn.dt_bias",
                "F32",
                vec![2048],
                0,
                "native",
                0,
            ),
            (
                "model.language_model.layers.0.self_attn.A_log",
                "F32",
                vec![16],
                0,
                "native",
                0,
            ),
            (
                "model.language_model.layers.0.self_attn.o_norm.weight",
                "BF16",
                vec![128],
                0,
                "native",
                0,
            ),
            (
                "model.language_model.layers.1.self_attn.q_a_layernorm.weight",
                "BF16",
                vec![256],
                1,
                "norm",
                0,
            ),
            (
                "model.language_model.layers.1.self_attn.kv_a_layernorm.weight",
                "BF16",
                vec![latent],
                1,
                "native",
                0,
            ),
            (
                "model.language_model.layers.1.self_attn.kv_b_proj.weight",
                "BF16",
                vec![512, latent],
                1,
                "native",
                0,
            ),
            (
                "model.language_model.layers.1.self_attn.indexer.wq_b.weight",
                "BF16",
                vec![256, 256],
                1,
                "native",
                0,
            ),
            (
                "model.language_model.layers.1.self_attn.indexer.wk.weight",
                "BF16",
                vec![128, 256],
                1,
                "native",
                0,
            ),
            (
                "model.language_model.layers.1.self_attn.indexer.weights_proj.weight",
                "BF16",
                vec![2, 256],
                1,
                "native",
                0,
            ),
            (
                "model.language_model.layers.1.self_attn.indexer.index_kpool_compress_gate",
                "BF16",
                vec![128, 256],
                1,
                "native",
                0,
            ),
            (
                "model.language_model.layers.1.self_attn.indexer.k_norm.weight",
                "BF16",
                vec![128],
                1,
                "native",
                0,
            ),
            (
                "model.language_model.layers.1.self_attn.indexer.k_norm.bias",
                "BF16",
                vec![128],
                1,
                "native",
                0,
            ),
            (
                "model.language_model.layers.1.self_attn.indexer.index_kpool_compress_ape",
                "BF16",
                vec![4, 128],
                1,
                "native",
                0,
            ),
            (
                "model.language_model.layers.1.input_layernorm.weight",
                "BF16",
                vec![256],
                1,
                "norm",
                0,
            ),
        ]
    }
    let mut exact: Vec<FixtureExact<'_>> = target_exact(vocab, latent);
    let mut draft = Vec::new();
    if eh_code.is_some() {
        for (name, dtype, shape, layer, _, _) in &exact {
            if *layer == 1 {
                draft.push((
                    name.replace("layers.1.", "layers.2."),
                    *dtype,
                    shape.clone(),
                ));
            }
        }
        if eh_code == Some("bf16") {
            draft.push((
                "model.language_model.layers.2.eh_proj.weight".into(),
                "BF16",
                vec![256, 512],
            ));
        }
        for norm in [
            "enorm",
            "hnorm",
            "post_attention_layernorm",
            "shared_head.norm",
        ] {
            draft.push((
                format!("model.language_model.layers.2.{norm}.weight"),
                "BF16",
                vec![256],
            ));
        }
        draft.push((
            "model.language_model.layers.2.mlp.gate.weight".into(),
            "BF16",
            vec![num_experts, 256],
        ));
        draft.push((
            "model.language_model.layers.2.mlp.gate.e_score_correction_bias".into(),
            "F32",
            vec![num_experts],
        ));
        exact.extend(
            draft
                .iter()
                .map(|(name, dtype, shape)| (name.as_str(), *dtype, shape.clone(), 2, "native", 0)),
        );
    }
    generate_custom_checkpoint(dir, 1, 2, Some(Some(128)), &signs, &linears, &exact);
    let path = dir.join("config.json");
    let generated: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    let config = json!({
        "architectures": ["Glm5NextForConditionalGeneration"], "model_type": "glm5_next",
        "quantization_config": generated["quantization_config"], "num_hidden_layers": 2, "num_nextn_predict_layers": usize::from(eh_code.is_some()),
        "vocab_size": vocab, "hidden_size": 256, "layer_types": ["linear_attention","deepseek_sparse_attention"],
        "first_k_dense_replace": dense, "intermediate_size": 256, "n_routed_experts": num_experts, "num_experts_per_tok": 1, "moe_intermediate_size": 256,
        "hc_mult": 4, "mla_use_nope": true, "num_attention_heads": 2, "q_lora_rank": 256,
        "kv_lora_rank": latent, "qk_nope_head_dim": 128, "v_head_dim": 128, "index_topk": 64,
        "index_head_dim": 128, "index_n_heads": 2, "index_kpool": 4,
        "linear_attn_config": {"num_heads": 16, "head_dim": 128, "short_conv_kernel_size": 4, "gate_lower_bound": -5.0}
    });
    std::fs::write(path, serde_json::to_vec(&config)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_placement::formats::fitq2::{dense_batch_peak_transient_bytes, exact_batch_peak_transient_bytes, plan_routed_staging};
    use cuteafd_loader_plan::plan::{PlanInput, PlanOptions, render};

    #[test]
    fn glmf_fitq2_nextn_request_stays_staging_only() -> Result<()> {
        use cuteafd_loader_plan::plan::{ExpertPlacement, layout::LayoutOptions, spec::DraftOwnership};
        let dir = tempfile::tempdir()?;
        generate_mtp_checkpoint(dir.path(), "fq6")?;
        let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        let options = PlanOptions {
            placement: ExpertPlacement::Local,
            draft_ownership: Some(DraftOwnership::NativeMtp),
            layout: Some(LayoutOptions {
                rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2],
                glmf_drafter_disabled: true,
                decode_graphs: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        let report = input.plan(&options)?;
        assert!(!report.executable() && !report.wip_launchable());
        assert!(report.memory_layout.is_none());
        assert!(report.fitq2.unwrap().resident_accounting.is_some());
        Ok(())
    }

    #[test]
    fn glmf_fitq2_local_targets_reach_public_admission_but_still_require_programs() -> Result<()> {
        use cuteafd_loader_plan::plan::{ExpertPlacement, layout::LayoutOptions, spec::DraftOwnership};
        for codes in [&["fq2", "fq3"][..], &["fq2", "fq2p5", "fq3"], &["fq2", "fq2p5", "fq3", "fq3p5"]] {
            let dir = tempfile::tempdir()?;
            generate_fixture_with_codes(dir.path(), 512, 8192, 0, None, &[codes, codes], &[])?;
            let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
            let options = PlanOptions {
                placement: ExpertPlacement::Local,
                draft_ownership: Some(DraftOwnership::None),
                layout: Some(LayoutOptions {
                    rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2],
                    head_split: true,
                    glmf_drafter_disabled: true,
                    decode_graphs: true,
                    ..Default::default()
                }),
                ..Default::default()
            };
            let report = input.plan(&options)?;
            assert_eq!(report.runtime, Some(RuntimeStatus::Serving), "{:?}", report.hints);
            assert!(report.memory_layout.is_some());
            assert!(!report.executable() && !report.wip_launchable());
            assert!(!report.native_serving_admitted && report.unqualified_work_warnings.is_empty());
        }
        Ok(())
    }

    #[test]
    fn glmf_fitq2_public_layout_rejects_incompatible_launches() -> Result<()> {
        use cuteafd_loader_plan::plan::{ExpertPlacement, layout::LayoutOptions, spec::DraftOwnership};
        let dir = tempfile::tempdir()?;
        generate_with_geometry(dir.path(), 512, 8192)?;
        let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        let target = LayoutOptions {
            rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2],
            head_split: true, glmf_drafter_disabled: true, decode_graphs: true,
            ..Default::default()
        };
        let plan = |layout, placement| input.plan(&PlanOptions {
            placement, layout: Some(layout), draft_ownership: Some(DraftOwnership::None), ..Default::default()
        });
        let draft = tempfile::tempdir()?;
        crate::plan::testing::write_dflash2(draft.path(), 8192);
        let drafting = LayoutOptions { glmf_drafter_disabled: false, tp2_dflash: true,
            glmf_drafter_snapshot: Some(draft.path().into()), ..target.clone() };
        for layout in [&target, &drafting].into_iter().flat_map(|target| [
            LayoutOptions { host_embedding: true, ..target.clone() },
            LayoutOptions { decode_graphs: false, ..target.clone() },
        ]) {
            let report = plan(layout, ExpertPlacement::Local)?;
            assert!(!report.executable() && !report.wip_launchable());
            assert!(report.hints.iter().any(|hint| hint.what.contains("GLM Flash FITQ requires GPU embedding and decode graphs")),
                "{:?}", report.hints);
            assert!(report.unqualified_work_warnings.is_empty());
        }
        for target in [target, drafting] {
            let single = LayoutOptions { rtx_bytes: vec![target.rtx_bytes[0]], head_split: false, tp2_dflash: false,
                ..target.clone() };
            let report = plan(single, ExpertPlacement::Local)?;
            assert!(!report.executable() && !report.wip_launchable());
            assert!(report.hints.iter().any(|hint| hint.what.contains("GLM Flash FITQ requires two RTX cards")), "{:?}", report.hints);
            assert!(report.unqualified_work_warnings.is_empty());
            let error = plan(target.clone(), ExpertPlacement::from_spark_ranks(3)).err().context("planned 3 Sparks on 2-expert fixture")?;
            assert!(error.to_string().contains("smaller than routed_ep 3 for 3 Sparks"), "{error}");
            let error9 = plan(target, ExpertPlacement::from_spark_ranks(9)).err().context("planned 9 Sparks")?;
            assert!(error9.to_string().contains("invalid spark ranks: 9"), "{error9}");
        }
        Ok(())
    }

    #[test]
    fn glmf_fitq2_public_plan_accepts_uneven_ep_groups_with_mixed_codes() -> Result<()> {
        use cuteafd_loader_plan::plan::{ExpertPlacement, spec::DraftOwnership};
        // 7 routed experts with mixed codes across both layers (`moe_intermediate_size = 256`, U = 2):
        // 3 Sparks -> EP3xTP1 (group sizes 3, 2, 2), 5 Sparks -> EP5xTP1 (2, 2, 1, 1, 1),
        // 6 Sparks -> EP3xTP2 (3, 2, 2 with TP2), 7 Sparks -> EP7xTP1 (1 each).
        let dir = tempfile::tempdir()?;
        generate_fixture_with_codes(
            dir.path(),
            512,
            8192,
            0,
            None,
            &[
                &["fq2", "fq2p5", "fq3", "fq3p5", "fq2", "fq3", "fq2p5"],
                &["fq3p5", "fq2", "fq3", "fq2p5", "fq3", "fq3p5", "fq2"],
            ],
            &[],
        )?;
        let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        for (sparks, expected_ep, expected_tp) in [
            (3usize, 3usize, 1usize),
            (5, 5, 1),
            (6, 3, 2),
            (7, 7, 1),
        ] {
            let options = PlanOptions {
                placement: ExpertPlacement::from_spark_ranks(sparks),
                draft_ownership: Some(DraftOwnership::None),
                spark_budget_bytes: Some(1 << 30),
                inventory_host_memory: Some((16 << 30, 8 << 30)),
                ..Default::default()
            };
            let report = input
                .plan(&options)
                .with_context(|| format!("GLM Flash 7-expert mixed-code plan failed on {sparks} Sparks"))?;
            assert_eq!(report.runtime, Some(RuntimeStatus::Planned), "{sparks} Sparks");
            let inv = report.fitq2.as_ref().context("missing fitq2 inventory")?;
            assert_eq!(
                (inv.routed_ep, inv.routed_tp),
                (expected_ep, expected_tp),
                "{sparks} Sparks"
            );
            let acc = inv
                .resident_accounting
                .as_ref()
                .context("missing resident_accounting")?;
            assert_eq!(acc.other_bytes, 0, "{sparks} Sparks");
            assert!(acc.total_resident_bytes > 0 && inv.routed_bytes > 0, "{sparks} Sparks");
            // Verify `inv.routed_per_rank` matches the exact widest EP group's per-layer MatrixBytes
            // computed independently via `plan_routed_layer_staging_ep` (and exact conservation across groups).
            let view = CheckpointView::select(dir.path(), cuteafd_loader_placement::plan::checkpoint::CoreView::Original)?;
            let mut layer_widest = BTreeMap::<String, MatrixBytes>::new();
            let mut layer_sum = BTreeMap::<String, MatrixBytes>::new();
            for ep_rank in 0..expected_ep {
                let expected_group_len = cuteafd_core::tp_units::fitq_ep_group_size(7, expected_ep, ep_rank)?;
                let staged = cuteafd_loader_placement::formats::fitq2::plan_routed_staging_ep(
                    &view, expected_tp, 0, expected_ep, ep_rank, true, false, ExpertTileOrder::InputMajor,
                )?;
                assert_eq!(staged.len(), 2, "{sparks} Sparks EP{ep_rank}");
                for (_, layer) in &staged {
                    assert_eq!(layer.experts, expected_group_len, "{sparks} Sparks EP{ep_rank} {}", layer.layer_prefix);
                    let entry = layer_widest
                        .entry(layer.layer_prefix.clone())
                        .or_insert_with(|| layer.matrix_bytes.clone());
                    if layer.matrix_bytes.total()? > entry.total()? {
                        *entry = layer.matrix_bytes.clone();
                    }
                    let sum = layer_sum.entry(layer.layer_prefix.clone()).or_default();
                    sum.tiles += layer.matrix_bytes.tiles;
                    sum.row_scales += layer.matrix_bytes.row_scales;
                    sum.input_signs += layer.matrix_bytes.input_signs;
                    sum.output_signs += layer.matrix_bytes.output_signs;
                }
            }
            assert_eq!(inv.routed_per_rank, layer_widest, "{sparks} Sparks widest EP group mismatch");
            let (_, all_slices) = cuteafd_loader_placement::formats::fitq2::routed_slices(&view, expected_tp, true, false)?;
            assert_eq!(layer_sum, all_slices, "{sparks} Sparks EP group byte conservation mismatch");
        }
        Ok(())
    }

    #[test]
    #[ignore = "mounted GLM Flash FITQ TP2 checkpoint and installed coordinator exports"]
    fn glmf_fitq2_mounted_deployment_is_public() -> Result<()> {
        use cuteafd_loader_plan::plan::{
            ExpertPlacement, MediaMode, deployment::{DeploymentOptions, DeploymentSpec},
            layout::LayoutOptions, spec::DraftOwnership, testing::BudgetedPlanInput,
        };
        let snapshot = std::path::PathBuf::from(std::env::var("CUTEAFD_TEST_GLMF_FITQ2_PACKAGE")?);
        let input = BudgetedPlanInput::open_with_families(&snapshot, crate::FAMILIES)?;
        let mut options = PlanOptions {
            placement: ExpertPlacement::Local,
            draft_ownership: Some(DraftOwnership::None),
            vision: MediaMode::Off,
            audio: MediaMode::Off,
            decode_rows: Some(64),
            layout: Some(LayoutOptions {
                rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2],
                head_split: true,
                glmf_drafter_disabled: true,
                decode_graphs: true,
                workspace_manifest: Some(std::env::var("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")?.into()),
                fitq_prefill: "core:int8,rtx:exact".parse().unwrap(),
                fitq_decode: "exact".parse().unwrap(),
                ..Default::default()
            }),
            ..Default::default()
        };
        let report = input.plan_spark_count(&options, 0, Some(0))?;
        assert!(report.executable(), "{:?}", report.hints);
        assert!(report.unqualified_work_warnings.iter().any(|w| w.area == "fitq2_serving"
            && w.family == "glm5_flash" && w.cell.starts_with("2xRTX+0xSpark/")));
        let launch = DeploymentOptions { rtx_gpus: 2, speculator: "off".into(), ..Default::default() };
        let spec = DeploymentSpec::from_report(&report, &launch)?;
        assert!(spec.executable && spec.spark_roles.is_empty());
        let drafter_cards = |spec: &DeploymentSpec<'_>| spec.memory_layout.devices.iter().map(|card| card.items.iter()
            .any(|item| item.category == cuteafd_core::memory_layout::Category::Drafter && item.bytes > 0)).collect::<Vec<_>>();
        assert_eq!((spec.speculator, spec.report.tp2_dflash, drafter_cards(&spec)), ("off", Some(false), vec![false; 2]));
        assert_eq!(report.onboard_layers, Some(report.spec.as_ref().unwrap().moe_layers()));
        let pool = report.memory_layout.context("no layout")?.pool_tokens;
        let layout = options.layout.as_mut().unwrap();
        (layout.glmf_drafter_disabled, layout.tp2_dflash) = (false, true);
        // What `cuteafd plan` passes for SPECULATOR=dflash2: an external drafter, so the package's own is not selected.
        options.draft_ownership = Some(DraftOwnership::selected("glm5_flash", "dflash2"));
        let report = input.plan_spark_count(&options, 0, Some(0))?;
        assert!(report.executable(), "{:?}", report.hints);
        let launch = DeploymentOptions { rtx_gpus: 2, speculator: "dflash2".into(), ..Default::default() };
        let spec = DeploymentSpec::from_report(&report, &launch)?;
        assert!(spec.executable && spec.spark_roles.is_empty());
        assert_eq!((spec.speculator, spec.report.tp2_dflash, drafter_cards(&spec)), ("dflash2", Some(true), vec![true; 2]));
        let drafting = report.memory_layout.context("no layout with the drafter")?.pool_tokens;
        eprintln!("KV pool: {pool} tokens, {drafting} with the drafter");
        assert!(drafting < pool);
        let mut single = options.clone();
        let layout = single.layout.as_mut().unwrap();
        layout.rtx_bytes.truncate(1);
        (layout.head_split, layout.glmf_drafter_disabled, layout.tp2_dflash) = (false, true, false);
        let report = input.plan_spark_count(&single, 0, None)?;
        assert!(!report.executable() && report.hints.iter().any(|hint| hint.what.contains("GB more than this card has")), "{:?}", report.hints);
        eprintln!("one card: {:?}", report.hints);
        // In INT8, beside Sparks with 115 GiB each: as the solver splits the layers, and with all of them on the Sparks.
        let layout = options.layout.as_mut().unwrap();
        (layout.fitq_prefill, layout.fitq_decode, layout.spark_bytes) = (Default::default(), fitq_decode::Request::AUTO, 115 << 30);
        for (drafter, world, setting) in [false, true].into_iter().flat_map(|drafter|
            [(0, "auto"), (2, "auto"), (4, "auto"), (2, "0"), (4, "0")].map(|(world, setting)| (drafter, world, setting))) {
            let layout = options.layout.as_mut().unwrap();
            (layout.glmf_drafter_disabled, layout.tp2_dflash) = (!drafter, drafter);
            layout.onboard = Some(setting.parse().map_err(anyhow::Error::msg)?);
            let report = input.plan_spark_count(&options, world, Some(world))?;
            assert!(report.executable(), "{world} Sparks, {setting}: {:?}", report.hints);
            let spec = DeploymentSpec::from_report(&report, &launch)?;
            let layout = report.memory_layout.as_ref().context("no layout")?;
            eprintln!("drafter {drafter}, {world} Sparks, RTX_EXPERT_LAYERS={setting}: {} layers on the cards, KV pool {} tokens, {:?} prefill waves, \
                roles {}, {}", report.onboard_layers.unwrap_or(0), layout.pool_tokens, report.prefill_waves, spec.spark_roles.len(),
                layout.devices.iter().map(|d| format!("{:?}{} {:.2} of {:.2} GB", d.kind, d.index, d.used_bytes() as f64 / 1e9,
                    d.capacity_bytes as f64 / 1e9)).collect::<Vec<_>>().join(", "));
        }
        Ok(())
    }

    #[test]
    fn glmf_fitq2_rejects_wrong_mla_shapes() -> Result<()> {
        let dir = tempfile::tempdir()?;
        generate_dense_checkpoint(dir.path())?;
        let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        let view = input.checkpoint().view.as_ref().unwrap();
        let config = view.config()?;
        let cfg = GlmNextConfig::from_hf(&config)?;
        for leaf in ["kv_b_proj.weight", "indexer.weights_proj.weight"] {
            let mut exact = plan_exact_staging(view)?;
            let tensor = exact
                .iter_mut()
                .find(|t| t.record_name.ends_with(leaf))
                .unwrap();
            tensor.shape.reverse();
            let err = prepare_attention(&config, None, &cfg, 1, 2, &mut exact)
                .err()
                .unwrap();
            assert!(err.to_string().contains(leaf), "{err}");
        }
        Ok(())
    }

    #[test]
    fn glmf_int8_staging_of_slot_experts_leaves_serving_unavailable() -> Result<()> {
        use cuteafd_loader_placement::plan::fitq_decode::Request;
        let dir = tempfile::tempdir()?;
        generate_fixture_with_codes(
            dir.path(), 256, 512, 0, Some("fq6"),
            &[&["fq2", "fq2p5", "fq3"], &["fq2", "fq3"]], &["fq2", "fq3"],
        )?;
        let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        let view = input.checkpoint().view.as_ref().unwrap();
        let plan = |fitq_decode, rows| {
            let opts = PlanOptions {
                fitq_decode,
                decode_rows: Some(rows),
                spark_budget_bytes: Some(1 << 30),
                inventory_host_memory: Some((16 << 30, 8 << 30)),
                ..Default::default()
            };
            input.plan_spark_count(&opts, 2, Some(0))
        };
        let report = plan(Request::CORE_INT8, 128)?;
        assert_eq!(report.runtime, Some(RuntimeStatus::Planned));
        assert!(!report.fits && !report.placement_supported && !report.executable());
        assert_eq!(plan(Request::INT8, 64)?.runtime, Some(RuntimeStatus::Planned));
        assert_eq!(plan(Request::INT8, 128)?.runtime, Some(RuntimeStatus::Planned));

        // A stack of the target's `q_proj` with a `k_proj` of the same code.
        let target = DenseRank::prepared(view, 0, 1, None, 0)?.context("missing dense rank")?;
        let q = target.projections.iter().find(|p| p.stem.ends_with("layers.0.self_attn.q_proj")).unwrap();
        let mut stack = vec![q.clone(), DenseProjectionStaging { stem: q.stem.replace("q_proj", "k_proj"), ..q.clone() }];
        check_stack_signs(&stack)?;
        stack[1].sign_in_record.push_str("-different");
        assert!(check_stack_signs(&stack).unwrap_err().to_string().contains("sign_in"));
        Ok(())
    }

    #[test]
    fn glmf_activation_blocks_limit_each_int8_request() -> Result<()> {
        let dir = tempfile::tempdir()?;
        generate_dense_checkpoint(dir.path())?;
        for (block, allowed) in [
            (None, true), (Some(128.into()), true),
            (Some(64.into()), false), (Some(serde_json::Value::Null), false),
        ] {
            set_activation_block(dir.path(), block)?;
            let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
            if allowed {
                for prefill in ["auto", "core:int8,rtx:exact"] {
                    let opts = PlanOptions {
                        fitq_prefill: prefill.parse().unwrap(),
                        decode_rows: Some(128),
                        spark_budget_bytes: Some(1 << 30),
                        inventory_host_memory: Some((16 << 30, 8 << 30)),
                        ..Default::default()
                    };
                    assert_eq!(input.plan_spark_count(&opts, 2, Some(0))?.runtime, Some(RuntimeStatus::Planned));
                }
            }
            for (prefill, decode) in [
                ("auto", "auto"), ("exact", "exact"), ("int8", "exact"), ("core:int8", "exact"),
                ("core:exact,rtx:int8", "exact"), ("exact", "core:int8"), ("exact", "rtx:int8"), ("exact", "int8"),
            ] {
                let opts = PlanOptions {
                    fitq_prefill: prefill.parse().unwrap(),
                    fitq_decode: decode.parse().unwrap(),
                    decode_rows: Some(64),
                    spark_budget_bytes: Some(1 << 30),
                    inventory_host_memory: Some((16 << 30, 8 << 30)),
                    ..Default::default()
                };
                let report = input.plan_spark_count(&opts, 2, Some(0));
                if allowed || !(prefill.contains("int8") || decode.contains("int8")) {
                    assert_eq!(report?.runtime, Some(RuntimeStatus::Planned));
                } else {
                    let error = report.err().context("accepted incompatible activations")?;
                    assert!(format!("{error:#}").contains("a8_block_size=128"), "{error:#}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn glmf_fitq2_staging_before_placement() -> Result<()> {
        let dir = tempfile::tempdir()?;
        generate_dense_checkpoint(dir.path())?;
        let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        let cfg = GlmNextConfig::from_hf(&input.checkpoint().view.as_ref().unwrap().config()?)?;
        let view = input.checkpoint().view.as_ref().unwrap();
        let original = plan_dense_staging(view, &core::expected(&cfg), core::NATIVE_CORE_WIDTHS, 0, 1, |stem| {
            core::split(&cfg, stem)
        })?;
        let whole = dense_slices(&cfg, view, 0, 1, AttentionPlacement::Heads)?;
        use cuteafd_loader_placement::formats::fitq2::dense_staging_arena_layout;
        assert_eq!(
            dense_staging_arena_layout("tp1", &original)?.bytes(),
            dense_staging_arena_layout("tp1", &whole)?.bytes()
        );
        let mla = "model.language_model.layers.1.self_attn.q_b_proj";
        assert_eq!(
            split(&cfg, mla, AttentionPlacement::Heads),
            Some(CoreSplit::Output)
        );
        assert_eq!(
            split(&cfg, mla, AttentionPlacement::Layers),
            Some(CoreSplit::Whole)
        );
        let opts = PlanOptions {
            spark_budget_bytes: Some(1 << 30),
            inventory_host_memory: Some((16 << 30, 8 << 30)),
            ..Default::default()
        };
        for sparks in [0, 2] {
            let report = input.plan_spark_count(&opts, 2, Some(sparks))?;
            assert!(
                !report.fits
                    && !report.placement_supported
                    && !report.executable()
                    && !report.wip_launchable()
            );
            assert_eq!(report.runtime, Some(RuntimeStatus::Planned));
            assert!(report.memory_layout.is_none());
            assert!(render(&report).contains("native FITQ staging only"));
            let inv = report.fitq2.unwrap();
            assert_eq!(inv.expert_tile_order, Some(ExpertTileOrder::InputMajor));
            let a = inv.resident_accounting.as_ref().unwrap();
            a.validate()?;
            assert_eq!(a.other_bytes, 0);
            assert_eq!(
                a.exact_bytes,
                3 * 512
                    + 256 * 256 * 2
                    + 2 * (2 * 128 * 256 + 16 * 256 + 2 * 2048 * 128 + 3 * 2048 * 4 + 128)
                    + 4 * (2048 + 16)
                    // MLA kv norm, KV-B, IQ, IK, K norms and pool position embedding.
                    + 2 * (256 + 512 * 256 + 256 * 256 + 258 * 256 + 2 * 128 + 4 * 128)
            );
            let first = cuteafd_loader_placement::formats::fitq2::plan_routed_layer_staging(
                input.checkpoint().view.as_ref().unwrap(),
                "model.layers.0.mlp",
                inv.routed_tp,
                0,
                sparks != 0,
                false,
                ExpertTileOrder::InputMajor,
            )?;
            // Identical layers end on a 16-byte row-scale header offset. Only the
            // first one needs 240 bytes of trailing padding in the mounted arena.
            assert_eq!(first.arena_bytes % 256, 16);
            assert_eq!(
                a.routed_arena_alignment_bytes,
                2 * first.arena_alignment_bytes + 240
            );
            assert_eq!(a.routed_matrix_bytes.total()?, inv.per_rank_routed_bytes()?);
            assert!(a.dense_matrix_bytes.total()? > 0 && a.peak_transient_staging_bytes > 0);
        }
        Ok(())
    }

    /// A package with an `int8row` embedding plans exactly as with the same rows in BF16, except for the inventory of
    /// the files and the host memory of the decode.
    #[test]
    fn glmf_fitq2_int8row_embedding_plans_as_bf16() -> Result<()> {
        const VOCAB: usize = 2560;
        const HOST: u64 = VOCAB as u64 * (4 + 256 * 3);
        let dirs = [tempfile::tempdir()?, tempfile::tempdir()?];
        for (dir, int8row) in dirs.iter().zip([false, true]) {
            generate_with_geometry(dir.path(), 256, VOCAB)?;
            store_embedding(dir.path(), int8row);
        }
        let open = |dir: &tempfile::TempDir| PlanInput::open_with_families(dir.path(), crate::FAMILIES);
        let [bf16, int8] = [open(&dirs[0])?, open(&dirs[1])?];
        let opts = PlanOptions {
            spark_budget_bytes: Some(1 << 30),
            inventory_host_memory: Some((16 << 30, 8 << 30)),
            ..Default::default()
        };
        for sparks in [0, 2] {
            let [bf16, int8] = [&bf16, &int8].map(|input| input.plan_spark_count(&opts, 2, Some(sparks)).unwrap().fitq2.unwrap());
            // The staging ring depends on the matrices of a package, the rest of the accounting does not.
            let int8_accounting = int8.resident_accounting.unwrap();
            let staging = int8_accounting.peak_transient_staging_bytes;
            assert!(staging >= HOST);
            let want = cuteafd_loader_placement::formats::fitq2::ResidentAccounting { peak_transient_staging_bytes: staging, ..bf16.resident_accounting.unwrap() };
            assert_eq!(want, int8_accounting, "{sparks} Sparks");
            let table = VOCAB as u64 * 256;
            assert_eq!(bf16.exact_bytes - int8.exact_bytes, 2 * table);
            assert_eq!(int8.dense_bytes - bf16.dense_bytes, table + 2 * VOCAB as u64);
        }
        let [bf16, int8] = [&bf16, &int8].map(|input| input.checkpoint().view.as_ref().unwrap());
        for (ranks, owners) in [(1, None), (2, None), (2, Some([0u8, 1].as_slice()))] {
            for home in 0..ranks {
                for rank in 0..ranks {
                    let [bf16, int8] = [bf16, int8].map(|view| DenseRank::prepared(view, rank, ranks, owners, home).unwrap().unwrap());
                    assert_eq!(bf16.layout(), int8.layout(), "{ranks} cards, card {rank}, embedding on {home}");
                    assert_eq!(int8.layout().view(EMBEDDING).map(|view| view.bytes()), (rank == home).then_some(VOCAB * 512));
                    assert_eq!((bf16.decoded().len(), int8.decoded().len()), (0, usize::from(rank == home)));
                    assert_eq!(bf16.exact().len(), int8.exact().len() + int8.decoded().len());
                    // Every rank is charged the lanes of its own tensors, the home rank at least the decoded table.
                    for (plan, host) in [(&bf16, 0), (&int8, if rank == home { HOST } else { 0 })] {
                        let lanes = dense_batch_peak_transient_bytes(plan.projections())?.max(exact_batch_peak_transient_bytes(plan.exact())?);
                        assert!(lanes > 0);
                        assert_eq!(plan.peak_transient_bytes(), lanes.max(host), "{ranks} cards, card {rank}, embedding on {home}");
                    }
                }
            }
        }
        Ok(())
    }

    /// The vision runtime loads the tower, so a package with one has the dense arenas of a package without.
    #[test]
    fn glmf_fitq2_leaves_the_tower_out_of_the_dense_arenas() -> Result<()> {
        let dirs = [tempfile::tempdir()?, tempfile::tempdir()?];
        for dir in &dirs {
            generate_dense_checkpoint(dir.path())?;
        }
        let tower = add_tower(dirs[1].path());
        let open = |dir: &tempfile::TempDir| PlanInput::open_with_families(dir.path(), crate::FAMILIES);
        let [without, with] = [open(&dirs[0])?, open(&dirs[1])?];
        let opts = PlanOptions {
            spark_budget_bytes: Some(1 << 30),
            inventory_host_memory: Some((16 << 30, 8 << 30)),
            ..Default::default()
        };
        let [a, b] = [&without, &with].map(|input| input.plan_spark_count(&opts, 2, Some(0)).unwrap().fitq2.unwrap());
        assert_eq!(b.exact_bytes - a.exact_bytes, tower); // the inventory of the files
        assert_eq!(a.resident_accounting.unwrap(), b.resident_accounting.unwrap());
        let [without, with] = [&without, &with].map(|input| input.checkpoint().view.as_ref().unwrap());
        for (ranks, rank) in [(1, 0), (2, 0), (2, 1)] {
            let [a, b] = [without, with].map(|view| DenseRank::prepared(view, rank, ranks, None, 0).unwrap().unwrap());
            assert_eq!(a.layout(), b.layout(), "card {rank} of {ranks}");
            assert_eq!(a.exact().len(), b.exact().len());
        }
        Ok(())
    }

    /// The report of a package lists no components, so the plan finds the tower in the package itself.
    #[test]
    fn glmf_fitq2_plan_finds_the_tower_and_refuses_an_explicit_one_without_it() -> Result<()> {
        use crate::plan::{layout::glm5_flash::glm_flash_towers, testing::glm5_flash_vision_tensors};
        use cuteafd_loader_io::formats::fitq2::fixture::generate_sparse_checkpoint;
        use cuteafd_loader_plan::plan::{layout::vision_source_bytes, MediaMode};
        let tower = glm5_flash_vision_tensors();
        for (count, whole) in [(tower.len(), true), (tower.len() - 1, false), (0, false)] {
            let dir = tempfile::tempdir()?;
            let mut exacts = vec![("model.language_model.norm.weight", "BF16", vec![4096], -1, "norm", 0)];
            exacts.extend(tower[..count].iter().map(|(name, dtype, shape)| (name.as_str(), *dtype, shape.clone(), -1, "native", 0)));
            generate_sparse_checkpoint(dir.path(), 1, 2, None, &[], &[], &exacts);
            let path = dir.path().join("config.json");
            let generated: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
            let mut cfg = cuteafd_loader_placement::plan::testing::glm5_flash_config(2);
            cfg["vision_config"] = serde_json::json!({
                "depth":24,"hidden_size":1024,"intermediate_size":4096,"num_heads":16,
                "out_hidden_size":4096,"patch_size":14,"temporal_patch_size":2,"spatial_merge_size":2,
                "projection_intermediate_size":10240,"in_channels":3,"attention_bias":true,
                "hidden_act":"silu","rms_norm_eps":1e-5,"swiglu_limit":10.0});
            cfg["quantization_config"] = generated["quantization_config"].clone();
            std::fs::write(path, serde_json::to_vec(&cfg)?)?;
            let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
            let mut report = input.plan(&PlanOptions::default())?;
            assert_eq!(vision_source_bytes(&report), 0);
            for mode in [MediaMode::Auto, MediaMode::Rtx(None), MediaMode::Rtx(Some(1)), MediaMode::Spark(None), MediaMode::Off] {
                report.vision = mode;
                let vision = glm_flash_towers(&report, input.checkpoint()).vision;
                match (whole, count, mode) {
                    (true, ..) => assert_eq!(vision.unwrap().0, 1_128_026_176, "{mode:?}"),
                    (_, 0, MediaMode::Auto | MediaMode::Off) => assert_eq!(vision.unwrap().0, 0, "{mode:?}"),
                    (_, 0, _) => assert!(vision.unwrap_err().contains("no model.visual tensors"), "{mode:?}"),
                    _ => assert!(vision.unwrap_err().contains("resident tower needs"), "{mode:?}"),
                }
            }
        }
        Ok(())
    }

    /// The BF16 `fn` matrices are planned at their FP32 size on every card, as if the package stored FP32.
    #[test]
    fn glmf_fitq2_plans_the_fp32_size_of_bf16_operands() -> Result<()> {
        let opts = PlanOptions {
            spark_budget_bytes: Some(1 << 30),
            inventory_host_memory: Some((16 << 30, 8 << 30)),
            ..Default::default()
        };
        let mut plans = Vec::new();
        for dtype in ["BF16", "F32"] {
            let dir = tempfile::tempdir()?;
            generate_dense_checkpoint(dir.path())?;
            add_fp32_operands(dir.path(), dtype);
            let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
            let exact = input.plan_spark_count(&opts, 2, Some(0))?.fitq2.unwrap().resident_accounting.unwrap().exact_bytes;
            let view = input.checkpoint().view.as_ref().unwrap();
            let mut views = Vec::new();
            for (ranks, rank) in [(1, 0), (2, 0), (2, 1)] {
                let plan = DenseRank::prepared(view, rank, ranks, None, 0)?.unwrap();
                for layer in 0..2 {
                    let bytes = |leaf: &str| plan.layout().view(&format!("model.language_model.layers.{layer}.{leaf}")).unwrap().bytes();
                    assert_eq!([bytes("hc_attn_fn"), bytes("hc_ffn_fn")], [24 * 1024 * 4; 2], "{dtype}");
                    assert_eq!([bytes("hc_attn_scale"), bytes("hc_ffn_base"), bytes("mlp.gate.e_score_correction_bias")], [12, 96, 8]);
                }
                views.push(plan.layout().views().iter().map(|(name, view)| (name.clone(), view.bytes())).collect::<Vec<_>>());
            }
            plans.push((exact, views));
        }
        assert!(plans[0] == plans[1]);

        let dir = tempfile::tempdir()?;
        generate_dense_checkpoint(dir.path())?;
        add_fp32_operands(dir.path(), "F16");
        let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        let error = DenseRank::prepared(input.checkpoint().view.as_ref().unwrap(), 0, 1, None, 0).err().context("accepted F16")?;
        assert!(format!("{error:#}").contains("hc_attn_fn: expected BF16 or FP32"), "{error:#}");
        let error = input.plan_spark_count(&opts, 2, Some(0)).err().context("planned F16")?;
        assert!(format!("{error:#}").contains("hc_attn_fn: expected BF16 or FP32"), "{error:#}");
        Ok(())
    }

    /// A package whose head has no output rotation plans exactly as with the same head in BF16, except for the
    /// inventory of the files and the host memory of the decode. The head is whole on the first card.
    #[test]
    fn glmf_fitq2_head_without_output_rotation_plans_as_bf16() -> Result<()> {
        const VOCAB: usize = 512;
        const HOST: u64 = VOCAB as u64 * (4 + 256 * 3) + 256 + 16 * 256 * 8;
        let dirs = [tempfile::tempdir()?, tempfile::tempdir()?, tempfile::tempdir()?];
        for dir in &dirs {
            generate_with_geometry(dir.path(), 256, VOCAB)?;
        }
        store_head(dirs[0].path(), false);
        store_head(dirs[1].path(), true);
        let open = |dir: &tempfile::TempDir| PlanInput::open_with_families(dir.path(), crate::FAMILIES);
        let [bf16, plain, engine] = [open(&dirs[0])?, open(&dirs[1])?, open(&dirs[2])?];
        let opts = PlanOptions {
            spark_budget_bytes: Some(1 << 30),
            inventory_host_memory: Some((16 << 30, 8 << 30)),
            ..Default::default()
        };
        for sparks in [0, 2] {
            let [bf16, plain] = [&bf16, &plain].map(|input| {
                input.plan_spark_count(&opts, 2, Some(sparks)).unwrap().fitq2.unwrap().resident_accounting.unwrap()
            });
            // The staging ring depends on the matrices of a package, the rest of the accounting does not.
            let staging = plain.peak_transient_staging_bytes;
            assert!(staging >= HOST);
            assert_eq!(cuteafd_loader_placement::formats::fitq2::ResidentAccounting { peak_transient_staging_bytes: staging, ..bf16 }, plain, "{sparks} Sparks");
        }
        let [bf16, plain, engine] = [&bf16, &plain, &engine].map(|input| input.checkpoint().view.as_ref().unwrap());
        assert_eq!([bf16, plain, engine].map(bf16_head), [true, true, false]);
        for (ranks, rank) in [(1, 0), (2, 0), (2, 1)] {
            let [bf16, plain] = [bf16, plain].map(|view| DenseRank::prepared(view, rank, ranks, None, 0).unwrap().unwrap());
            assert_eq!(bf16.layout(), plain.layout(), "card {rank} of {ranks}");
            assert_eq!(plain.layout().view(HEAD).map(|view| view.bytes()), (rank == 0).then_some(VOCAB * 512));
            assert_eq!((bf16.decoded().len(), plain.decoded().len()), (0, usize::from(rank == 0)));
            let host = if rank == 0 { HOST } else { 0 };
            assert_eq!(plain.peak_transient_bytes(), bf16.peak_transient_bytes().max(host));
        }
        Ok(())
    }

    /// The target never reads the NextN layer, whatever is encoded there.
    #[test]
    fn glmf_fitq2_target_ignores_an_encoded_drafter_layer() -> Result<()> {
        use cuteafd_loader_io::formats::fitq2::fixture::{edit_package, linear_record, signs_record};
        let dirs = [tempfile::tempdir()?, tempfile::tempdir()?];
        generate_dense_checkpoint(dirs[0].path())?;
        generate_mtp_checkpoint(dirs[1].path(), "fq6")?;
        edit_package(dirs[1].path(), [EMBEDDING, HEAD], |records| {
            records.insert("drafter.sign_in".into(), (2, signs_record(256, 128, 41)));
            for (leaf, outputs) in [("kv_b_proj", 512), ("indexer.wq_b", 256), ("indexer.wk", 128)] {
                let record = linear_record("fq6", [outputs, 256], [128, 128], "drafter.sign_in", 42);
                let old = records.insert(format!("model.language_model.layers.2.self_attn.{leaf}.weight"), (2, record));
                assert_eq!(old.unwrap().1.0["kind"], "exact", "{leaf}");
            }
        });
        let open = |dir: &tempfile::TempDir| PlanInput::open_with_families(dir.path(), crate::FAMILIES);
        let [without, with] = [open(&dirs[0])?, open(&dirs[1])?];
        let opts = PlanOptions {
            spark_budget_bytes: Some(1 << 30),
            inventory_host_memory: Some((16 << 30, 8 << 30)),
            ..Default::default()
        };
        for sparks in [0, 2] {
            let [a, b] = [&without, &with].map(|input| {
                input.plan_spark_count(&opts, 2, Some(sparks)).unwrap().fitq2.unwrap().resident_accounting.unwrap()
            });
            assert_eq!(a, b, "{sparks} Sparks");
        }
        let [without, with] = [&without, &with].map(|input| input.checkpoint().view.as_ref().unwrap());
        for (ranks, rank) in [(1, 0), (2, 0), (2, 1)] {
            let [a, b] = [without, with].map(|view| DenseRank::prepared(view, rank, ranks, None, 0).unwrap().unwrap());
            assert_eq!(a.layout(), b.layout(), "card {rank} of {ranks}");
        }
        Ok(())
    }

    #[test]
    fn glmf_fitq2_refuses_an_int8row_embedding_of_another_shape() -> Result<()> {
        let dir = tempfile::tempdir()?;
        generate_with_geometry(dir.path(), 256, 512)?;
        store_embedding(dir.path(), true);
        let path = dir.path().join("config.json");
        let mut config: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        config["vocab_size"] = 1024.into();
        std::fs::write(&path, config.to_string())?;
        let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        let view = input.checkpoint().view.as_ref().unwrap();
        let error = DenseRank::prepared(view, 0, 1, None, 0).err().context("accepted 512 of 1024 rows")?;
        assert!(format!("{error:#}").contains("expected the int8row embedding"), "{error:#}");
        Ok(())
    }

    #[test]
    fn glmf_fitq2_slot_packages_staging_and_rule_preservation() -> Result<()> {
        use cuteafd_loader_io::formats::fitq2::slots::{SlotClass, SlotPrograms};

        let opts = PlanOptions {
            spark_budget_bytes: Some(1 << 30),
            inventory_host_memory: Some((16 << 30, 8 << 30)),
            ..Default::default()
        };

        // 1. The slot class of each code mix + exact staging accounting.
        for (label, layer_codes, expected_programs, expected_slot_counts) in [
            (
                "flat-fq2-class-M-c6",
                &[&["fq2"][..], &["fq2"][..]][..],
                SlotPrograms { class: SlotClass::M, c6_decode: true },
                [1usize, 1],
            ),
            (
                "hetero-within-fq2-fq3-class-M-c6",
                &[&["fq2", "fq3"][..], &["fq2"][..]][..],
                SlotPrograms { class: SlotClass::M, c6_decode: true },
                [2, 1],
            ),
            (
                "3-code-class-M-c6-hetero",
                &[&["fq1p25", "fq1p75", "fq2"][..], &["fq2"][..]][..],
                SlotPrograms { class: SlotClass::M, c6_decode: true },
                [3, 1],
            ),
            (
                "low-bit-pair-class-M-c6",
                &[&["fq1p25", "fq2"][..], &["fq1p25", "fq2"][..]][..],
                SlotPrograms { class: SlotClass::M, c6_decode: true },
                [2, 2],
            ),
            (
                "3-code-class-M-no-c6",
                &[&["fq2", "fq2p5", "fq3"][..], &["fq2", "fq3"][..]][..],
                SlotPrograms { class: SlotClass::M, c6_decode: false },
                [3, 2],
            ),
            (
                "glm53f-fisher-extreme-triples",
                &[&["fq2p5", "fq3", "fq3p5"][..], &["fq4", "fq4p5", "fq5"][..]][..],
                SlotPrograms { class: SlotClass::X, c6_decode: false },
                [3, 3],
            ),
            (
                "4-code-class-X-with-fq6",
                &[&["fq1", "fq2", "fq3", "fq6"][..], &["fq1", "fq6"][..]][..],
                SlotPrograms { class: SlotClass::X, c6_decode: false },
                [4, 2],
            ),
            (
                "4-code-class-X-no-c6",
                &[&["fq0p5", "fq5", "fq5p5", "fq6"][..], &["fq5p5"][..]][..],
                SlotPrograms { class: SlotClass::X, c6_decode: false },
                [4, 1],
            ),
            (
                "hetero-pairs-trigger-slots-class-X",
                &[&["fq2", "fq3"][..], &["fq4", "fq6"][..]][..],
                SlotPrograms { class: SlotClass::X, c6_decode: false },
                [2, 2],
            ),
        ] {
            let dir = tempfile::tempdir()?;
            generate_fixture_with_codes(dir.path(), 256, 256, 0, None, layer_codes, &[])?;
            let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
            let view = input.checkpoint().view.as_ref().unwrap();
            let programs = routed_programs(view)?.expect(label);
            assert_eq!(programs, expected_programs, "{label}");
            for sparks in [0usize, 2] {
                let report = input.plan_spark_count(&opts, 2, Some(sparks))?;
                let inv = report.fitq2.as_ref().expect(label);
                let a = inv.resident_accounting.as_ref().expect(label);
                a.validate()?;
                assert_eq!(a.other_bytes, 0, "{label} sparks={sparks}");
                assert_eq!(a.routed_matrix_bytes.total()?, inv.per_rank_routed_bytes()?, "{label}");
                let staged = plan_routed_staging(
                    view,
                    inv.routed_tp,
                    0,
                    sparks != 0,
                    false,
                    ExpertTileOrder::InputMajor,
                )?;
                let l0 = &staged["model.layers.0.mlp"];
                let l1 = &staged["model.language_model.layers.1.mlp"];
                assert_eq!([l0.tiers.len(), l1.tiers.len()], expected_slot_counts, "{label}");
            }
        }

        // 2. Fail-closed invalid slot checkpoints: >4 codes in a layer, with and without fq5p5.
        for (label, bad_codes) in [
            ("five-codes", &["fq1", "fq1p25", "fq1p5", "fq1p75", "fq2"][..]),
            ("five-codes-fq5p5", &["fq1", "fq2", "fq3", "fq5", "fq5p5"][..]),
        ] {
            let bad_dir = tempfile::tempdir()?;
            generate_fixture_with_codes(
                bad_dir.path(),
                256,
                256,
                0,
                None,
                &[bad_codes, &["fq2"]],
                &[],
            )?;
            let bad_input = PlanInput::open_with_families(bad_dir.path(), crate::FAMILIES)?;
            let bad_view = bad_input.checkpoint().view.as_ref().unwrap();
            assert!(routed_programs(bad_view).is_err(), "{label} must fail closed");
            assert!(bad_input.plan_spark_count(&opts, 2, Some(0)).is_err(), "{label}");
        }
        Ok(())
    }

    #[test]
    fn glmf_expert_swap_unqualified_warning_keeps_unmeasured_draft_and_spark_cells() {
        use cuteafd_core::expert_cache::ExpertSwapBoundary;

        // `off` and `#1520` Steps 2-3 qualified `1xRTX + 2xSpark` without drafting are silent.
        for (mode, sparks, drafting) in [
            (ExpertSwapBoundary::Off, 2, false),
            (ExpertSwapBoundary::Off, 2, true),
            (ExpertSwapBoundary::Off, 4, true),
            (ExpertSwapBoundary::Static, 2, false),
            (ExpertSwapBoundary::On, 2, false),
        ] {
            assert!(
                expert_swap_unqualified_warning(mode, sparks, drafting).is_none(),
                "expected no expert_swap_boundary warning for ({mode}, sparks={sparks}, drafting={drafting})"
            );
        }

        // `1xRTX + 2xSpark` `on + draft` emits `[UNQUALIFIED_WORK]` citing `#1520` Step 4 `R_t`.
        let on_draft = expert_swap_unqualified_warning(ExpertSwapBoundary::On, 2, true)
            .expect("on + draft on 1xRTX+2xSpark must emit [UNQUALIFIED_WORK]");
        assert_eq!(on_draft.area, "expert_swap_boundary");
        assert_eq!(on_draft.family, "glm5_flash");
        assert_eq!(on_draft.cell, "boundary=on/1xRTX+2xSpark+draft");
        assert!(on_draft.detail.contains("#1520") && on_draft.detail.contains("R_t"), "{}", on_draft.detail);

        // `1xRTX + 2xSpark` `static + draft` and untested Spark counts emit `[UNQUALIFIED_WORK]`.
        let static_draft = expert_swap_unqualified_warning(ExpertSwapBoundary::Static, 2, true)
            .expect("static + draft on 1xRTX+2xSpark must emit [UNQUALIFIED_WORK]");
        assert_eq!(static_draft.area, "expert_swap_boundary");
        assert_eq!(static_draft.family, "glm5_flash");
        assert_eq!(static_draft.cell, "boundary=static/1xRTX+2xSpark+draft");
        assert!(static_draft.detail.contains("#1533"), "{}", static_draft.detail);

        for (mode, sparks, drafting) in [
            (ExpertSwapBoundary::Static, 1, false),
            (ExpertSwapBoundary::Static, 4, false),
            (ExpertSwapBoundary::On, 1, false),
            (ExpertSwapBoundary::On, 4, false),
            (ExpertSwapBoundary::On, 4, true),
        ] {
            let w = expert_swap_unqualified_warning(mode, sparks, drafting)
                .expect("unmeasured Spark topology must emit [UNQUALIFIED_WORK]");
            assert_eq!(w.area, "expert_swap_boundary");
            assert_eq!(w.family, "glm5_flash");
            assert!(w.cell.contains(&format!("{sparks}xSpark")));
            assert_eq!(w.cell.contains("+draft"), drafting);
            assert!(w.detail.contains("#1520"), "{}", w.detail);
            if mode.is_online() && drafting {
                assert!(w.detail.contains("R_t"), "{}", w.detail);
            }
        }
    }
}
