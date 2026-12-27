//! Shared native startup for serving and diagnostics. Admission precedes all
//! retained operands and ordinary admitted-rank transport connection.
use super::{admission, device::NativePrograms, engine::Engine};
use crate::shared::{inventory::{InventoryPhase, RuntimeInventory}, memory::device::{Device, Stream},
    peer_split::{hop::HopLink, PeerExchange, RankDevice}};
use anyhow::{ensure, Context, Result};
use cuteafd_core::ExpertGeometry;
#[cfg(test)]
use cuteafd_core::memory_layout::Basis;
use cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiK3Config;
use cuteafd_loader_placement::{placement::Demand, placement::GpuBudget};
use std::{net::SocketAddr, path::Path, rc::Rc, sync::Arc};
const HIDDEN: usize = 7168;

/// Whether Kimi K3 / K3.1 bucketed decode graphs have cleared bitwise
/// `spec == decode`, fidelity, graph VRAM and ABBA qualification (#316).
/// Qualified after Stage 1B (10/10 lossless + 4-way cross-arm parity on K3 &
/// K3.1 at C=1 and C=5, baseline fidelity PASS, 0 steady captures/eager,
/// `other_bytes=0`) and Stage 2B balanced 4-pair ABBA (`kimi-k3-max`
/// `1.0024 / 0.9957 / 1.0106 / 1.0166`, `-81.0%` / `-2,270 MiB` graph arena;
/// `kimi-k31-mc-k8-compact-max` `0.9924 / 0.9919 / 0.9950 / 0.9990`,
/// `-50.5%` / `-560 MiB` graph arena; plus Stage 2 `kimi-k31-mc-k8-compact-min`
/// `1.0013 / 0.9919 / 1.0052 / 1.0209`).
pub const QUALIFIED: bool = true;

/// Maximum configured `DECODE_ROWS` physically qualified for `DECODE_GRAPH_BUCKETS=auto`
/// on Kimi K3 / K3.1 (#316).
pub const QUALIFIED_DECODE_ROWS: usize = 64;

/// Whether `DECODE_GRAPH_BUCKETS=auto` is physically qualified for configured `decode_rows`.
/// Stage 2 (#316) qualified `decode_rows <= 64`; wide decode (`65..=128`) stays
/// exact-row under `auto` until Kimi standalone/grouped wide bucket qualification clears,
/// while explicit `DECODE_GRAPH_BUCKETS=on` allows opt-in validation.
pub const fn qualified_for(decode_rows: usize) -> bool {
    QUALIFIED && decode_rows <= QUALIFIED_DECODE_ROWS
}

/// The mode Kimi K3 resolves: `auto` on an unqualified family or unmeasured wide decode
/// capacity stays exact-row.
pub fn effective_mode(
    requested: crate::shared::decode_graph::DecodeGraphBuckets,
    qualified: bool,
) -> crate::shared::decode_graph::DecodeGraphBuckets {
    use crate::shared::decode_graph::DecodeGraphBuckets;
    match requested {
        DecodeGraphBuckets::Auto if !qualified => DecodeGraphBuckets::Off,
        mode => mode,
    }
}

/// Resolves `--decode-graph-buckets` for Kimi K3 / K3.1 through the shared
/// resolver. `on` fails closed on `--decode-graphs false`, missing `*_live`
/// programs/ABI, or a straddled projection threshold; `auto` stays exact-row
/// until [`qualified_for`] holds for the configured `decode_rows`.
pub fn resolve_decode_graph_buckets_mode(
    requested: crate::shared::decode_graph::DecodeGraphBuckets,
    qualified: bool,
    decode_graphs: bool,
    buckets: &[usize],
    requirements: impl FnOnce() -> crate::shared::decode_graph::LiveDecodeRequirements,
    check_thresholds: impl FnOnce(&[usize]) -> Result<()>,
) -> Result<bool> {
    let mode = effective_mode(requested, qualified);
    if mode != requested {
        tracing::info!(
            family = "kimi_k3",
            ?requested,
            "decode graph buckets: auto keeps exact-row graphs until Kimi K3 qualifies for this decode capacity"
        );
    }
    let active = crate::shared::decode_graph::resolve_decode_graph_buckets_with_preflight(
        "kimi_k3",
        requested,
        decode_graphs,
        buckets,
        (mode != requested).then_some(crate::shared::decode_graph::BucketReason::FamilyUnqualified),
        requirements,
        check_thresholds,
    )?;
    if active {
        crate::shared::decode_graph::BucketedTailCapturePolicy::ExactRowOutsideGraph
            .validate("kimi_k3 tail", None)?;
    }
    Ok(active)
}

const MEMORY_PHASE_DIAGNOSTIC: &str = "CUTEAFD_DIAG_KIMI_STARTUP_MEMORY";

fn memory_phase_mode(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("off") => Ok(false),
        Some("pre-capture") => Ok(true),
        _ => anyhow::bail!("{MEMORY_PHASE_DIAGNOSTIC} must be off or pre-capture"),
    }
}

pub fn memory_phases<'a>(library: &'a cuteafd_ffi::NativeLibrary, devices: &[i32])
    -> Result<crate::shared::inventory::StartupMemoryPhases<'a>> {
    let mode = std::env::var(MEMORY_PHASE_DIAGNOSTIC).ok();
    Ok(crate::shared::inventory::StartupMemoryPhases::new(library, devices, memory_phase_mode(mode.as_deref())?))
}

fn stop_before_capture(enabled: bool) -> Result<()> {
    ensure!(!enabled, "KIMI_STARTUP_MEMORY_PRE_CAPTURE_STOP: diagnostic complete; target graphs and Ready were not reached");
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Serve,
    Golden { skip_routed_experts: bool },
    #[cfg(test)]
    IntegerWideOracle,
}

impl Role {
    pub(super) fn check_kv(self,
        formats: cuteafd_loader_kimi_k3::families::kimi_k3::records::KvFormats,
        setup: cuteafd_loader_kimi_k3::families::kimi_k3::records::IntegerKvSetup,
    ) -> Result<()> {
        #[cfg(test)]
        if self == Self::IntegerWideOracle {
            use cuteafd_loader_kimi_k3::families::kimi_k3::records::DraftKv;
            ensure!(formats.is_integer() && formats.draft() == DraftKv::Absent
                && !setup.is_k31 && setup.has_split_core && setup.gpus == 2
                && setup.attention == cuteafd_loader_placement::placement::AttentionPlacement::Context
                && setup.decode_rows == 128,
                "integer wide oracle requires K3 compact TP2 context M128 without a drafter");
            return Ok(());
        }
        formats.require_qualified_setup(setup)
    }

    pub fn skip_routed_experts(self) -> bool {
        matches!(self, Self::Golden { skip_routed_experts: true })
    }

    /// A DSA readback diagnostic (`CUTEAFD_KIMI_DSA_*`): golden runs only. A
    /// stray variable never reaches a serving engine, whose graphs it would refuse.
    fn golden_diagnostic<T>(self, key: &str, load: impl FnOnce() -> Result<Option<T>>) -> Result<Option<T>> {
        if matches!(self, Self::Golden { .. }) { return load(); }
        if std::env::var_os(key).is_some() {
            tracing::warn!("{key} is a golden-only Kimi diagnostic; serving ignores it");
        }
        Ok(None)
    }

    fn validate(self, cfg: &KimiK3Config, peers: usize, draft: bool) -> Result<()> {
        if self.skip_routed_experts() {
            ensure!(peers == 0 && !draft, "Kimi --skip-routed-experts golden requires zero Spark peers and no drafter");
        } else {
            ensure!((1..=cuteafd_core::MAX_SPARK_WORLD).contains(&peers),
                "Kimi startup requires 1..8 real expert ranks outside the skipped-routed golden");
        }
        Ok(())
    }
}

pub struct Options<'a, const RANKS: usize = 2> {
    pub media: Option<&'a crate::shared::vision::still::Options>,
    pub role: Role,
    pub token_select: crate::shared::token_io::SelectPlacement,
    pub expert_usage: bool,
    pub expert_usage_reader: cuteafd_core::expert_usage::Reader,
    pub cache_format: cuteafd_core::MlaKvLayout,
    pub devices: [i32; RANKS],
    pub attention: Option<cuteafd_loader_placement::placement::AttentionPlacement>,
    pub native_lib: &'a Path,
    pub manifest: &'a Path,
    pub peers: Vec<SocketAddr>,
    pub rtx_expert_layers: cuteafd_loader_placement::placement::OnboardSetting,
    /// Lane rows: `waves` prefill units of `rows / waves` each.
    pub rows: usize,
    /// Prefill units in flight (Spark waves outstanding, one return slot each).
    pub waves: usize,
    /// Explicit unit rows; unset takes `rows / waves`.
    pub prefill_rows: Option<usize>,
    pub slots: usize,
    pub marks: usize,
    pub max_context: usize,
    pub context: cuteafd_loader_placement::placement::planner::Context,
    pub pool_tokens: Option<u64>,
    pub graphs: bool,
    /// `--decode-graphs` (default on): off charges no graph reserve and runs decode eagerly.
    pub decode_graphs: bool,
    /// `--decode-graph-buckets` (`auto`, `on`, `off`): zero-waste `*d_live_rows` decode buckets.
    pub decode_graph_buckets: crate::shared::decode_graph::DecodeGraphBuckets,
    pub ffn_mode: cuteafd_ffi::KimiFfnMode,
    pub hosted_layers: Option<Vec<usize>>,
    pub draft: Option<super::draft::Options>,
    /// Exact speculative verify widths given startup graphs; 0 = the drafter's block.
    pub verify_rows: usize,
    /// Maximum decode/verify batch rows admitted for this launch (64 or 128).
    pub decode_rows: usize,
    pub prefix: Option<&'a crate::shared::prefix::PrefixArgs>,
    #[cfg(test)]
    pub prove_serve_admission: bool,
}

pub struct Loaded<'a> {
    pub media: crate::shared::vision::still::Ready,
    pub engine: Engine<'a>,
    pub admission_free: Vec<u64>,
    pub admitted_bytes: Vec<u64>,
    pub ownership: Ownership,
    #[cfg(test)]
    pub admission_proof: Option<serde_json::Value>,
}

#[derive(Debug, serde::Serialize)]
pub struct Ownership {
    pub rtx_expert_layers: usize,
    pub spark_layers: Vec<usize>,
    pub inactive_seeded_layers: usize,
    pub inactive_loaded_layers: usize,
}

pub(super) fn check_hosted_layers(setting: cuteafd_loader_placement::placement::OnboardSetting,
    selected: &[usize], seeded: &[usize]) -> Result<usize> {
    ensure!(seeded.windows(2).all(|pair| pair[0] < pair[1]),
        "Kimi worker layer subset must be sorted and unique");
    if setting == cuteafd_loader_placement::placement::OnboardSetting::Auto {
        ensure!(selected.iter().all(|layer| seeded.binary_search(layer).is_ok()),
            "Kimi worker layer subset is missing shared placement layers");
    } else {
        ensure!(selected == seeded, "Kimi worker layer subset differs from shared placement");
    }
    Ok(seeded.len() - selected.len())
}

/// Run before loading native programs, whose card selection can query the GPU.
/// Validates only the selected checkpoint codebook's sibling package so an
/// installed stale/corrupt unselected sibling cannot break startup.
pub fn preflight(
    checkpoint: &cuteafd_loader_placement::plan::Checkpoint,
    manifest: &Path,
    native_lib: &Path,
) -> Result<()> {
    if checked_pmul(checkpoint, manifest)?.is_some() { return Ok(()); }
    let codebook = cuteafd_loader_kimi_k3::plan::families::kimi::routed_exl3_codebook(checkpoint)?;
    let exl3_root = native_lib.parent().unwrap_or(Path::new(".")).join("exl3");
    cuteafd_loader_kimi_k3::families::kimi_k3::validate_selected_expert_inventory(
        manifest,
        &exl3_root,
        codebook,
    )
}

/// Ordinary serve/golden and direct startup must both fail before any GPU owner
/// or Spark link can acquire a legacy package for a native K1.5 checkpoint.
struct PmulPrograms {
    rtx: cuteafd_ffi::pmul1x::RolePrograms,
    spark: cuteafd_ffi::pmul1x::RolePrograms,
}

fn checked_pmul(checkpoint: &cuteafd_loader_placement::plan::Checkpoint, manifest: &Path)
    -> Result<Option<PmulPrograms>> {
    use cuteafd_ffi::pmul1x::Role;
    use cuteafd_loader_kimi_k3::families::kimi_k3::pmul;
    use cuteafd_loader_placement::plan::checkpoint::Exlr8Codec;
    let Some(view) = checkpoint.view.as_ref().filter(|view|
        view.hybrid_codec() == Some(Exlr8Codec::Pmul1xF16K1p5)) else { return Ok(None); };
    cuteafd_loader_kimi_k3::plan::families::kimi::pmul_source(view, cuteafd_core::spark_reply::requested())?;
    Ok(Some(PmulPrograms { rtx: pmul::programs(manifest, Role::Rtx)?,
        spark: pmul::programs(manifest, Role::Spark)? }))
}

/// Starts from a table its caller opened itself, for tests: its manifest is checked here. Serve
/// and ordinary golden launches use [`load_opened`].
#[cfg(test)]
pub fn load<'a, const RANKS: usize>(library: &'a Arc<cuteafd_ffi::NativeLibrary>,
    programs: &'a cuteafd_ffi::programs::Programs<'a>,
    checkpoint: &cuteafd_loader_placement::plan::Checkpoint, full: &KimiK3Config,
    cfg: &KimiK3Config, options: Options<'_, RANKS>) -> Result<Loaded<'a>> {
    let formats = super::kv_programs::formats(options.cache_format, options.draft.as_ref())?;
    let checked = super::kv_programs::require_table(programs, options.manifest, formats)?;
    load_formats(library, programs, checkpoint, full, cfg, options, formats, checked.as_ref(), None)
}

pub(super) fn validate_bms_prefill<const RANKS: usize>(
    full: &KimiK3Config, cfg: &KimiK3Config, options: &Options<'_, RANKS>) -> Result<()> {
    use cuteafd_loader_placement::placement::AttentionPlacement;
    let routed = options.role == (Role::Golden { skip_routed_experts: false })
        && !options.peers.is_empty() && options.hosted_layers.is_some() && cfg.layers == full.layers;
    // The existing eight-layer restore test alone can omit the routed experts.
    let diagnostic = cfg!(test) && options.role.skip_routed_experts() && options.peers.is_empty();
    #[cfg(test)]
    ensure!(!options.prove_serve_admission, "Kimi BMS cannot prove serving admission");
    ensure!(RANKS == 2 && (routed || diagnostic) && options.cache_format.is_bms()
        && cuteafd_loader_kimi_k3::families::kimi_k3::resolve_attention(options.attention, RANKS)
            == AttentionPlacement::Context
        && options.draft.is_none() && !options.graphs && !options.decode_graphs
        && options.verify_rows == 0 && options.decode_rows == 64
        && options.media.is_none() && options.marks > 0 && cfg.mla_layers() > 0 && cfg.dsa.is_some() == full.dsa.is_some(),
        "Kimi BMS requires eager TP2 Context golden prefill and exact marks");
    Ok(())
}

/// Only golden prefill can bind the paired BMS readers and writers. The
/// ordinary projection and index programs are independent of the MLA pages.
pub(super) fn load_bms_prefill<'a, const RANKS: usize>(library: &'a Arc<cuteafd_ffi::NativeLibrary>,
    programs: &'a cuteafd_ffi::programs::Programs<'a>,
    checkpoint: &cuteafd_loader_placement::plan::Checkpoint, full: &KimiK3Config,
    cfg: &KimiK3Config, options: Options<'_, RANKS>) -> Result<Loaded<'a>> {
    use cuteafd_loader_kimi_k3::families::kimi_k3::records::KimiBmsCandidateRole;
    validate_bms_prefill(full, cfg, &options)?;
    let manifest = serde_json::from_slice(&std::fs::read(options.manifest)?)?;
    let pin: serde_json::Value = serde_json::from_str(include_str!("../../../../../../third_party/sparkinfer.lock.json"))?;
    let role = KimiBmsCandidateRole::check_canonical(&manifest,
        pin["revision"].as_str().context("Kimi BMS native revision")?,
        pin["source_tree_sha256"].as_str().context("Kimi BMS source identity")?)?;
    role.check_linked(programs)?;
    for &device in &options.devices {
        let info = library.cuda_device_info(device)?;
        ensure!(role.arch == 120 && info.compute_capability_major == 12
            && info.compute_capability_minor == 0 && info.integrated == 0, "Kimi private BMS requires SM120 RTX");
    }
    let formats = super::kv_programs::formats(cuteafd_core::MlaKvLayout::Fp8, None)?;
    load_formats(library, programs, checkpoint, full, cfg, options, formats, None, Some(&role))
}

/// Starts from a table and choice `kv_programs::open` checked together.
pub(super) fn load_opened<'a, const RANKS: usize>(library: &'a Arc<cuteafd_ffi::NativeLibrary>,
    opened: &'a super::kv_programs::Opened<'a>,
    checkpoint: &cuteafd_loader_placement::plan::Checkpoint, full: &KimiK3Config,
    cfg: &KimiK3Config, options: Options<'_, RANKS>) -> Result<Loaded<'a>> {
    let formats = super::kv_programs::formats(options.cache_format, options.draft.as_ref())?;
    let checked = opened.require_start(options.manifest, formats)?;
    load_formats(library, &opened.programs, checkpoint, full, cfg, options, formats, checked, None)
}

/// For ordinary launches `formats` is the only choice of KV records. Packing, loading, module charges and the
/// drafter all use it. `checked` is the manifest they were checked in, for an integer launch.
#[allow(clippy::too_many_arguments)]
fn load_formats<'a, const RANKS: usize>(library: &'a Arc<cuteafd_ffi::NativeLibrary>,
    programs: &'a cuteafd_ffi::programs::Programs<'a>,
    checkpoint: &cuteafd_loader_placement::plan::Checkpoint, full: &KimiK3Config,
    cfg: &KimiK3Config, mut options: Options<'_, RANKS>,
    formats: cuteafd_loader_kimi_k3::families::kimi_k3::records::KvFormats,
    checked: Option<&super::kv_programs::Checked>,
    bms: Option<&cuteafd_loader_kimi_k3::families::kimi_k3::records::KimiBmsCandidateRole>) -> Result<Loaded<'a>> {
    ensure!(options.cache_format.is_bms() == bms.is_some(), "Kimi BMS requires a verified private role");
    ensure!(matches!(RANKS, 1 | 2), "Kimi startup requires one or two physical devices");
    let pmul = if options.role.skip_routed_experts() { None } else { checked_pmul(checkpoint, options.manifest)? };
    if let Some(role) = &pmul {
        ensure!(programs.pmul1x_role(cuteafd_ffi::pmul1x::Role::Rtx)?.seal() == role.rtx.seal(),
            "Kimi PMUL1x native program table differs from the selected coordinator union");
    }
    // `preflight` read the manifest itself; the expert package must match the checked contents.
    if let Some(checked) = checked.filter(|_| !options.role.skip_routed_experts() && pmul.is_none()) {
        let codebook = cuteafd_loader_kimi_k3::plan::families::kimi::routed_exl3_codebook(checkpoint)?;
        cuteafd_loader_kimi_k3::families::kimi_k3::validate_selected_expert_inventory_in(checked.manifest(),
            &options.native_lib.parent().unwrap_or(Path::new(".")).join("exl3"), codebook)?;
    }

    options.role.validate(full, options.peers.len(), options.draft.is_some())?;
    let skip_routed_experts = options.role.skip_routed_experts();
    let mut memory = memory_phases(library, &options.devices)?;
    memory.sample("context-before-family-modules")?;
    if RANKS == 2 { options.attention = Some(cuteafd_loader_kimi_k3::families::kimi_k3::resolve_attention(options.attention, RANKS)); }
    if bms.is_none() { check_attention(options.attention, RANKS, options.graphs)?; }
    ensure!(options.draft.as_ref().is_none_or(|draft| draft.cache_format == options.cache_format),
        "Kimi draft options must retain the target cache selection");
    let spark_ranks = options.peers.len();
    ensure!(spark_ranks <= cuteafd_core::MAX_SPARK_WORLD, "Kimi Spark peer inventory exceeds eight");
    let core = cuteafd_loader_kimi_k3::plan::families::kimi::core_inventory(checkpoint)?;
    core.validate_runtime_groups(full)?;
    let decode_rows = if options.decode_rows == 0 { 64 } else { options.decode_rows };
    ensure!((1..=128).contains(&decode_rows), "Kimi decode_rows outside 1..=128");
    #[cfg(test)]
    if options.role == Role::IntegerWideOracle {
        ensure!(spark_ranks == 6 && options.draft.is_none() && options.slots == 16
            && options.verify_rows == 8 && options.graphs && options.decode_graphs
            && cfg.attention.len() == full.attention.len(),
            "integer wide oracle requires full 16x8 graph coverage and six expert ranks");
    }
    options.role.check_kv(formats, cuteafd_loader_kimi_k3::families::kimi_k3::records::IntegerKvSetup {
        is_k31: full.dsa.is_some(),
        has_split_core: core.has_split_core(),
        gpus: RANKS,
        attention: cuteafd_loader_kimi_k3::families::kimi_k3::resolve_attention(options.attention, RANKS),
        decode_rows,
    })?;
    let graph_core = cuteafd_loader_kimi_k3::serving_capacity::kimi_prewarm::KimiCoreFormat::from_inventory(&core);
    if RANKS == 2 {
        ensure!(crate::shared::peer_split::probed_device(library, options.devices[0], Some(options.devices[1]))?
            == Some(options.devices[1]), "Kimi TP2 requires bidirectional peer access");
    }
    ensure!(options.devices.iter().all(|device| *device >= 0), "Kimi CUDA device ordinal must be nonnegative");
    let devices = options.devices.map(|id| Device { library, id });
    let head = RANKS - 1;
    let rows = options.rows;
    // Lane rows hold `waves` units; every kernel launch, hook-local scratch,
    // peer exchange, hop and Spark wave serves one unit.
    let unit = cuteafd_loader_kimi_k3::families::kimi_k3::allocation::prefill_shape_with(rows, options.waves,
        options.prefill_rows)?.unit_rows as usize;
    let native_manifest = devices[0].run(|| super::device::native_manifest(programs))?;
    let native_exports = core.native_programs(unit, decode_rows, RANKS, Some(&native_manifest))?;
    let native = devices.iter().map(|&device| NativePrograms::load_resolved_rows(device, full, programs, options.ffn_mode,
        formats, &core, unit, RANKS, &native_exports, decode_rows).map(Rc::new)).collect::<Result<Vec<_>>>()?;
    let native: [_; RANKS] = native.try_into().map_err(|_| anyhow::anyhow!("Kimi native physical rank inventory"))?;
    memory.sample("modules-target")?;
    ensure!(RANKS == 2 || !options.draft.as_ref().is_some_and(|draft| draft.tp2_dflash),
        "Kimi TP2 DFlash requires two physical coordinator GPUs");
    let draft_layout = options.draft.as_ref().map(|draft| devices[head].run(||
        draft.layout(options.slots, options.max_context, library.sm_count()?,head))).transpose()?;
    ensure!(draft_layout.as_ref().map_or(cuteafd_loader_kimi_k3::families::kimi_k3::records::DraftKv::Absent, |layout| layout.draft_kv())
        == formats.draft(), "Kimi drafter layout differs from the launch's KV records");
    // Resolve native modules before the measured baseline, while retaining their handles.
    let _draft_modules = options.draft.as_ref().filter(|_| matches!(draft_layout,
        Some(cuteafd_loader_kimi_k3::families::kimi_k3::draft::DraftLayout::Mla(_)))).map(|draft| devices[head].run(|| {
        use cuteafd_ffi::mla_draft::{MlaDraft, MlaDraftWindow};
        let cfg=cuteafd_loader_plan::formats::dflash::MlaDflashConfig::read(&draft.snapshot)?;
        let cuteafd_loader_kimi_k3::families::kimi_k3::records::DraftKv::Mla(cache)=formats.draft()
            else { anyhow::bail!("Kimi MLA drafter has no KV record") };
        let load = |namespace, window| if draft.fp8 { MlaDraft::load_fp8_weights(programs, namespace, window, cache) }
            else { MlaDraft::load(programs, namespace, window, cache) };
        if cfg.kind == cuteafd_core::coordinator_programs::MlaDraftKind::CausalDflash2 {
            Ok(vec![load("kimik31",MlaDraftWindow::CausalSliding1024)?])
        } else { Ok(vec![load("kimik3", MlaDraftWindow::Full)?,
            load("kimik3", MlaDraftWindow::Sliding4096)?]) }
    })).transpose()?;
    let _block_projection_modules=if let Some(layout)=&draft_layout {
        use cuteafd_loader_kimi_k3::families::kimi_k3::draft::DraftLayout;
        let locals=match layout {
            DraftLayout::Block(local)=>vec![(head,local)],
            DraftLayout::BlockTp2 { ranks,.. }=>ranks.iter().enumerate().collect(),
            DraftLayout::Mla(_)=>Vec::new(),
        };
        locals.into_iter().filter(|(_,local)|local.representation ==
            cuteafd_loader_plan::draft_representation::GlmDraftRepresentation::Bf16Only)
            .map(|(rank,local)|devices[rank].run(|| {
            let rows=2048usize.max(local.capacity.block_rows).max(programs.capacities().decode_rows.unwrap_or(0));
            Ok(cuteafd_ffi::draft_projection::DraftProjections::load(programs,&local.projection_shapes(),rows)?)
        })).collect::<Result<Vec<_>>>()?
    } else { Vec::new() };
    memory.sample("modules-draft-mla")?;
    let _draft_context_modules = if draft_layout.as_ref().is_some_and(|layout| layout.context_split()) {
        use cuteafd_ffi::mla_draft::{MlaDraftPartial, MlaDraftCombine, MlaDraftWindow};
        let cache = match draft_layout.as_ref() { Some(cuteafd_loader_kimi_k3::families::kimi_k3::draft::DraftLayout::Mla(layout))=>layout.cache_format(), _=>unreachable!() };
        let partials = devices.iter().map(|device| device.run(|| Ok([
            MlaDraftPartial::load(programs, "kimik3", MlaDraftWindow::Full, cache)?,
            MlaDraftPartial::load(programs, "kimik3", MlaDraftWindow::Sliding4096, cache)?])))
            .collect::<Result<Vec<_>>>()?;
        Some((partials, devices[head].run(|| Ok(MlaDraftCombine::load(programs, "kimik3")?))?))
    } else { None };
    memory.sample("modules-draft-context")?;
    // The per-Spark cap (`SPARK_MEMORY_CAP`), else Kimi's estimated complete ceiling.
    let spark_budget_bytes = cuteafd_core::memory_policy::MemoryPolicy::current()
        .spark_cap_bytes(cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes().into_iter().max().unwrap_or(0));
    let (spark_budget, rtx, pmul_host) = if skip_routed_experts { (None, None, Vec::new()) } else {
    let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(checkpoint.view.as_ref()
        .context("Kimi startup requires the immutable selected checkpoint view")?, cuteafd_loader_kimi_k3::FAMILIES)?;
    let routed = cfg.dense.iter().filter(|dense| !**dense).count();
    let onboard = options.rtx_expert_layers.resolve(routed);
    let model = crate::shared::placement::spark_rings(cuteafd_transport::TcpTransportConfig::default().max_frame_bytes)?;
    let working = cuteafd_loader_placement::placement::SparkWorkingSet { rtx_layers: vec![],
        spark_layers: cfg.dense.iter().enumerate().filter_map(|(layer, dense)| (!dense).then_some(layer)).collect(),
        spark_ranks, prefill_lanes: 1 };
    let endpoints = [cuteafd_core::SparkEndpoint { ring_depth: None, capacity: u32::try_from(unit)?,
        ingress: cuteafd_core::SparkIngress::Fp8K32, partial_reply_bytes: None }];
    let mut spark_budget = if let Some(roles) = &pmul {
        cuteafd_loader_kimi_k3::families::kimi_k3::pmul::spark_budget(&catalog, &roles.spark, &working, &endpoints,
            model, spark_budget_bytes, unit as u64, options.waves as u64, decode_rows as u64)?
    } else {
        cuteafd_loader_placement::placement::SparkBudgetInventory::exl3(&catalog, &working, &endpoints, model,
            spark_budget_bytes, cuteafd_loader_kimi_k3::families::kimi_k3::spark::reserve_bytes_for_rows(
                spark_ranks, options.waves as u64, unit as u64, decode_rows as u64)?)?
    };
    spark_budget.rank_budgets = cuteafd_loader_placement::serving_capacity::spark_memory::runtime_bytes(&options.peers.iter().map(ToString::to_string).collect::<Vec<_>>())?;
    let rtx = if onboard.layers(routed) == Some(0) { None } else if pmul.is_some() {
        use cuteafd_loader_kimi_k3::families::kimi_k3::pmul;
        let layout = cuteafd_loader_placement::plan::exlr8::residency::pmul1x::PmulRankData::layout(1, RANKS, 0)?;
        let buffers = pmul::RtxBuffers::new(layout.unit_limit(), unit, decode_rows)?;
        Some(admission::RtxInventory { pmul: Some(buffers), package: options.manifest.into(),
            costs: pmul::rtx_costs(&catalog, cfg.layers, RANKS)?,
            workspace: buffers.bytes()?, layers: onboard })
    } else {
        let exl3 = catalog.exl3().context("Kimi TP2 experts require EXL3 checkpoint")?;
        let package = crate::shared::experts::exl3::aot_layout_directory_for(
            options.native_lib, exl3.decoder_tiers(), exl3.codebook(), &format!("rtx-tp{RANKS}"));
        let mut inventory = admission::plan_rtx_for_ranks(cfg, &catalog, package, unit, routed, RANKS)?;
        inventory.layers = onboard;
        Some(inventory)
    };
    let host = if pmul.is_some() { cuteafd_loader_kimi_k3::families::kimi_k3::pmul::coordinator_host(&catalog, RANKS, &working.spark_layers)? }
        else { Vec::new() };
    (Some(spark_budget), rtx, host)
    };
    let expert_modules = devices.iter().map(|&device| rtx.as_ref().filter(|_| pmul.is_none()).map(|inventory| {
        use crate::shared::experts::rtx::{exl3::Exl3Tp2, RtxSelectionPolicy};
        if RANKS == 1 { Exl3Tp2::preload_whole_modules(device, &inventory.package, unit,
            ExpertGeometry::KIMI_K3, RtxSelectionPolicy::CanonicalDecode) }
        else { Exl3Tp2::preload_tp2_modules(device, &inventory.package, unit,
            ExpertGeometry::KIMI_K3, RtxSelectionPolicy::CanonicalDecode) }
    }).transpose()).collect::<Result<Vec<_>>>()?;
    let expert_modules: [_; RANKS] = expert_modules.try_into()
        .map_err(|_| anyhow::anyhow!("Kimi expert module physical rank inventory"))?;
    memory.sample("modules-rtx-experts")?;
    let active_decode_rows = decode_rows.min(unit);
    let decode_buckets = crate::shared::decode_graph::effective_zero_waste_row_buckets(active_decode_rows);
    let max_bucket_rows = decode_buckets.last().copied().unwrap_or(active_decode_rows);
    let context_programs = devices.iter().map(|device|
        (options.attention == Some(cuteafd_loader_placement::placement::AttentionPlacement::Context))
            .then(|| device.run(|| super::context::Programs::load_for_config_rows(
                programs, formats.target(), full, decode_rows, max_bucket_rows,
            ).map(Rc::new)))
            .transpose()).collect::<Result<Vec<_>>>()?;
    let context_programs = context_programs.try_into()
        .map_err(|_| anyhow::anyhow!("Kimi context program rank inventory"))?;
    let parity = bms.map(|role| -> Result<_> {
        let bind = |rank| super::bms::ParityPrograms::bind(devices[rank], programs, role,
            options.cache_format, full.dsa.is_some());
        Ok([bind(0)?, bind(1)?])
    }).transpose()?;
    memory.sample("modules-context-attention")?;
    let qualified = qualified_for(decode_rows);
    let effective_bucket_mode = effective_mode(options.decode_graph_buckets, qualified);
    let decode_buckets_active = resolve_decode_graph_buckets_mode(
        options.decode_graph_buckets,
        qualified,
        options.graphs && options.decode_graphs,
        &decode_buckets,
        || combine_rank_live_requirements(&native, &context_programs, active_decode_rows),
        |buckets| {
            let mut thresholds = Vec::new();
            for rank_programs in &native {
                thresholds.extend(rank_programs.projection_thresholds(active_decode_rows)?);
            }
            crate::shared::decode_graph::check_bucket_thresholds(buckets, &thresholds)
        },
    )?;
    let diagnostics = cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics();
    let inventory = RuntimeInventory::measure(library, &options.devices, InventoryPhase::PreWeight, |_| {
        if RANKS == 2 {
            library.peer_exchange_initialize()?;
            library.peer_abort_initialize()?;
            if diagnostics { library.peer_diagnostic_initialize()?; }
        }
        if !skip_routed_experts { library.v41_compact_reducer()?.require_plane_reduction(spark_ranks as u32)?; }
        Ok(())
    })?;
    memory.sample("modules-shared-peer-reducer")?;
    let lane_layouts: [_; RANKS] = native.iter().enumerate().map(|(rank, native)| {
        let layout = native.lane_layout(full, rank, rows, unit, options.max_context,
            if RANKS == 2 && matches!(options.attention, Some(cuteafd_loader_placement::placement::AttentionPlacement::Heads | cuteafd_loader_placement::placement::AttentionPlacement::Context)) { 48 } else { 96 })?;
        if bms.is_some() { layout.with_bms_lead_unit() } else { Ok(layout) }
    }).collect::<Result<Vec<_>>>()?
        .try_into().map_err(|_| anyhow::anyhow!("Kimi lane physical rank inventory"))?;
    let context_layout = (options.attention == Some(cuteafd_loader_placement::placement::AttentionPlacement::Context))
        .then(|| -> Result<_> {
            let layout = super::context::Programs::layout_rows(programs, formats.target(),
                options.max_context, unit, lane_layouts[0].metadata_banks(), full, decode_rows)?;
            if bms.is_none() { return Ok(layout); }
            let family = if full.dsa.is_some() { "kimik31" } else { "kimik3" };
            let gather = format!("{family}_paged_staging_gather{}", options.cache_format.program_suffix());
            layout.with_bms_prefill(options.cache_format, programs.spec(&gather)?)
        }).transpose()?;
    let lane_layouts = vec![lane_layouts];
    let verify_rows = match options.verify_rows {
        0 => options.draft.as_ref().map(super::draft::Options::verify_rows).transpose()?.unwrap_or(0),
        rows => rows,
    };
    let graph_set = options.graphs.then(|| if let Some(layout) = &context_layout {
        super::graphs::inventory_with_context(cfg, 1, unit, options.slots, verify_rows, RANKS,
            |_, _| true, |layer| cfg.attention[layer] == cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiAttention::Mla,
            Some(layout.decode()))
    } else if RANKS == 1 || options.attention == Some(cuteafd_loader_placement::placement::AttentionPlacement::Heads) {
        super::graphs::inventory_for_ranks(cfg, 1, unit, options.slots, verify_rows, RANKS, |_, _| true)
    } else { super::graphs::owned_inventory(cfg, 1, unit, options.slots, verify_rows) }).transpose()?;
    // One configured arena per physical device: admission owns it, and the
    // startup capture boundary measures inside it.
    let graph_policies = if graph_set.is_some() {
        cuteafd_loader_kimi_k3::families::kimi_k3::allocation::graph_reserve_policies(graph_core, RANKS, options.decode_graphs)?
    } else { Vec::new() };
    let reserve_demands: Vec<_> = graph_policies.iter().enumerate().map(|(rank, reserve)| {
        tracing::info!(rank, reserve = reserve.bytes, source = %reserve.source, "Kimi GPU_GRAPH_RESERVE");
        Demand::new(rank as u8, cuteafd_core::memory_layout::Category::Runtime,
            cuteafd_loader_kimi_k3::families::kimi_k3::allocation::GRAPH_RESERVE, reserve.bytes,
            cuteafd_core::memory_layout::Basis::Estimated)
    }).collect();
    let reserves: [u64; RANKS] = std::array::from_fn(|rank|
        graph_policies.get(rank).map_or(0, |policy| policy.bytes));
    let mut fixed = if RANKS == 2 { exchange_demands(unit, diagnostics)? } else { vec![] };
    if core.needs_f32_peer_receive(RANKS) {
        for rank in 0..RANKS {
            fixed.push(core.native_attention_receive_demand(unit, rank as u8, RANKS)?);
        }
    }
    if let Some(layout) = &draft_layout {
        fixed.extend(cuteafd_loader_kimi_k3::families::kimi_k3::draft::bridge_demands(layout, rows, RANKS)?);
        if core.projections.contains_key("language_model.lm_head") {
            if let Some(mut demand) = cuteafd_loader_kimi_k3::families::kimi_k3::core::draft_head_demand(&core,
                layout.capacity().block_rows, programs.family_metadata("dense_trellis_k6")?)? {
                demand.gpu = head as u8;
                fixed.push(demand);
            }
        }
        if let Some(mut demand) = cuteafd_loader_kimi_k3::families::kimi_k3::core::draft_fp8_head_demand(&core, &native_manifest)? {
            demand.gpu = head as u8;
            fixed.push(demand);
        }
    }
    let selected = charged_programs(
        formats,
        programs.names(),
        cuteafd_loader_kimi_k3::families::kimi_k3::records::ProgramChargeScope {
            is_k31: full.dsa.is_some(),
            has_split_core: core.has_split_core(),
            gpus: RANKS,
            decode_rows,
        },
        &native_exports.programs,
    )?;
    for (rank, sample) in inventory.gpus.iter().enumerate() {
        let pending = crate::shared::inventory::pending_code(library, sample.device, rank, RANKS == 2,
            "kimik3", "exl3", &selected)?;
        fixed.push(cuteafd_loader_kimi_k3::families::kimi_k3::allocation::code_demand(rank, pending, RANKS)?);
    }
    // Price pending core code against the core-only sample above. The actual
    // per-device free memory after binding PMUL is the baseline for weights.
    let mut pmul_modules = Vec::new();
    let inventory = if pmul.is_some() && rtx.is_some() {
        use cuteafd_ffi::pmul1x::{KernelPair, Role, Schedule};
        let sample = RuntimeInventory::measure(library, &options.devices, InventoryPhase::ExpertModulesPreWeight, |_| {
            pmul_modules.push([
                KernelPair::bind(programs, Role::Rtx, Schedule::Decode)?,
                KernelPair::bind(programs, Role::Rtx, Schedule::Prefill)?,
            ]);
            Ok(())
        })?;
        memory.sample("modules-pmul-rtx-experts")?;
        sample
    } else { inventory };
    let gpus = inventory.gpus.iter().map(|sample| {
        GpuBudget { capacity_bytes: sample.total_bytes, reserve_bytes: cuteafd_loader_placement::placement::reserve::gpu("kimi_k3"),
            baseline: cuteafd_loader_placement::placement::Baseline::Measured { free_bytes: sample.free_bytes } }
    }).collect::<Vec<_>>().try_into().map_err(|_| anyhow::anyhow!("Kimi GPU sample count"))?;
    let peer_receive = [core.attention_receive_bytes(unit, RANKS)?,
        core.attention_receive_bytes(unit.min(decode_rows), RANKS)?];
    let vision=options.media.filter(|m|m.vision!=cuteafd_loader_plan::plan::MediaMode::Off).map(|media|->Result<_>{
        let view=checkpoint.view.as_ref().context("Kimi media selected view")?;
        let tower=cuteafd_loader_placement::plan::Checkpoint::open_view_for_role(view,"Kimi still tower",|name|
            cuteafd_loader_io::media::vision_contracts::kimi::VisionContract::is_tensor(name))?;
        let inventory=cuteafd_loader_placement::media::still_tower::StillTowerInventory::from_checkpoint(&tower,16698)?;
        let host=cuteafd_loader_io::formats::mapped_preload::host_memory()?.0;
        Ok((inventory,media.vision,media.vision_replicas,media.media_cache_bytes.unwrap_or((8<<30).min(host/20))))
    }).transpose()?;
    let inputs = admission::Inputs { device_sampling: options.token_select == crate::shared::token_io::SelectPlacement::Device,
        vision, skip_routed_experts, expert_usage: options.expert_usage_reader.configure(options.expert_usage, false).map_err(anyhow::Error::msg)?, cfg, core,
        resident_weight_limit: crate::shared::memory::budget::resident_weight_limit(), cache_format: options.cache_format, gpus, devices: options.devices,
        peer_access: RANKS == 2, spark_ranks, attention: options.attention, context: context_layout, serving_context: options.context, requested_pool: options.pool_tokens,
        state_slots: options.slots, prefix_marks: options.marks, rows, lanes: 1, waves: options.waves,
        unit_rows: options.prefill_rows, lane_layouts, fixed,
        startup: reserve_demands, pool_bounded: vec![], rtx,
        pmul_host, spark_budget, draft: draft_layout.clone(), verify_rows, prefix: options.prefix };
    #[cfg(test)]
    let serve_plan = if options.prove_serve_admission {
        ensure!(!Role::Serve.skip_routed_experts() && !inputs.skip_routed_experts
            && options.draft.is_none(), "paired admission requires ordinary full target without a drafter");
        // Role validation is the unearned qualification gate only. Serve has
        // no distinct solver inputs; use its exact measured CPU admission.
        let mut serve_inputs = inputs.clone();
        serve_inputs.skip_routed_experts = Role::Serve.skip_routed_experts();
        Some(admission::admit(serve_inputs)?)
    } else { None };
    let mut admitted = admission::admit_with_prefill(inputs, parity)?;
    #[cfg(test)]
    let admission_proof = serve_plan.as_ref().map(|serve| -> Result<_> {
        let ordinary = admission_snapshot(serve, options.context, options.cache_format)?;
        let actual = admission_snapshot(&admitted, options.context, options.cache_format)?;
        ensure!(ordinary == actual, "paired Golden admission differs from ordinary Serve admission");
        Ok(serde_json::json!({"ordinary_serve":ordinary,"paired_golden":actual,
            "equal_before_allocation":true,"baseline":"same exact post-module native inventory"}))
    }).transpose()?;
    options.max_context = usize::try_from(options.context.served(admitted.placement.pool_tokens))?;
    {
        use sha2::{Digest, Sha256};
        let hash = |path: &Path| -> Result<String> {
            let mut file = std::fs::File::open(path)?;
            let mut digest = Sha256::new();
            std::io::copy(&mut file, &mut digest)?;
            Ok(format!("{:x}", digest.finalize()))
        };
        let programs_sha256 = hash(options.manifest)?;
        ensure!(checked.is_none_or(|checked| checked.sha256() == programs_sha256),
            "{} changed after its Kimi programs were opened", options.manifest.display());
        cuteafd_ffi::memory_ledger::fault::set_inputs(serde_json::json!({
            "memory_reconciliation_provenance": {
                "schema_version": 1, "family": "kimi_k3",
                "source_commit": cuteafd_core::build_identity().commit(),
                "source_dirty": cuteafd_core::build_identity().dirty(), "toolchain": crate::shared::BUILD_TOOLCHAIN,
                "native_sha256": hash(options.native_lib)?, "programs_sha256": programs_sha256,
                "layout": format!("{RANKS} RTX/{spark_ranks} Sparks; attention/{:?}; context/{}; slots/{}",
                    options.attention, options.max_context, options.slots),
                "devices": inventory.gpus, "spark_world": spark_ranks,
                "onboard_layers": admitted.placement.onboard_layers,
                "decode_graphs": options.decode_graphs,
                "graph_basis": "uncalibrated Kimi byte fallback"
            }
        }));
    }
    memory.sample("admission-resolved")?;
    let graph_set = admitted.graph_set.take();
    let spark_layers = admitted.working_set().spark_layers;
    let inactive_seeded_layers = options.hosted_layers.as_ref().map(|expected|
        check_hosted_layers(options.rtx_expert_layers, &spark_layers, expected)).transpose()?.unwrap_or(0);
    // Golden's seed list is only a coverage hint. WorkerSelection loads exactly
    // the admitted working set, never the inactive hinted layers.
    let ownership = Ownership { rtx_expert_layers: admitted.placement.onboard_layers,
        spark_layers, inactive_seeded_layers, inactive_loaded_layers: 0 };
    if let Some(set) = &graph_set {
        super::graphs::check_placement_for_ranks(cfg, &admitted.placement, &set.keys, RANKS)?;
        tracing::info!(executables = set.keys.len(), bytes = ?(0..RANKS)
            .map(|rank| set.inventory.bytes(rank)).collect::<Vec<_>>(),
            reserve = "estimated", "Kimi startup graph inventory");
    }
    tracing::info!(placement = %admitted.placement.summary(), rtx_expert_layers = admitted.placement.onboard_layers,
        inactive_seeded_layers, inactive_loaded_layers = ownership.inactive_loaded_layers,
        prefix_marks = admitted.mark_selection.slots, marks = %admitted.mark_selection.summary(),
        spark_budget_bytes, reserve = "estimated until W9 census",
        "Kimi admitted TP2 expert ownership");
    cuteafd_bench::context::ResolvedSettings::placement(&admitted.placement).publish();
    cuteafd_bench::context::set_resolved("max-context-tokens", &options.max_context.to_string());
    cuteafd_bench::context::set_resolved("decode-rows", &decode_rows.to_string());
    let plan = admitted.execution_plan()?;
    let admission_free = inventory.gpus.iter().map(|sample| sample.free_bytes).collect::<Vec<_>>();
    let admitted_bytes = admitted.placement.items.iter().map(|items| items.iter().map(|item| item.bytes).sum::<u64>())
        .collect::<Vec<_>>();
    let streams: [_; RANKS] = devices.iter().map(|&device| Stream::new(device).map(Rc::new))
        .collect::<Result<Vec<_>>>()?.try_into().map_err(|_| anyhow::anyhow!("Kimi exchange stream count"))?;
    let (peer, hops) = if RANKS == 2 {
        let ranks = [0, 1].map(|rank| RankDevice { device: streams[rank].device.id, stream: streams[rank].raw });
        let peer = devices[0].run(|| PeerExchange::new_abortable(library, ranks, 1,
            peer_receive[0], peer_receive[1]))?;
        let mut hops = devices[0].run(|| HopLink::new(library, ranks, plan.hops(), plan.spec(),
            unit.min(decode_rows) * plan.spec().row_bytes as usize))?;
        hops.attach_abort([peer.abort_word(0)?.context("Kimi missing abort owner")?,
            peer.abort_word(1)?.context("Kimi missing abort owner")?])?;
        (Some(Rc::new(peer)), Some(hops))
    } else { (None, None) };
    let lane_streams: [_; RANKS] = devices.iter().map(|&device| Stream::new(device).map(Rc::new))
        .collect::<Result<Vec<_>>>()?.try_into().map_err(|_| anyhow::anyhow!("Kimi lane stream count"))?;
    memory.sample("streams-peer-hop")?;
    let draft_layout = admitted.draft_layout().cloned();
    let recorder = crate::shared::experts::rtx::dense::Recorder::start(
        !skip_routed_experts && crate::shared::experts::rtx::push::PushPolicy::for_snapshot(&checkpoint.snapshot)?
            == crate::shared::experts::rtx::push::PushPolicy::Required)?;
    let draft = options.draft.as_ref().zip(draft_layout.as_ref()).map(|(options, layout)|
        super::draft::NativeDraft::load_for_ranks(&mut admitted, programs, options, lane_streams.to_vec(), layout,
            peer.as_ref().map(|peer| ([streams[0].clone(), streams[1].clone()], peer.clone())))).transpose()?;
    if matches!(options.role, Role::Serve) {
        crate::shared::draft::report::publish(admitted.drafter_report()?);
    }
    let mut draft_records = recorder.map(|recorder| recorder.finish()).unwrap_or_default();
    let off=crate::shared::vision::still::Options {vision:cuteafd_loader_plan::plan::MediaMode::Off,..Default::default()};
    let mut media=crate::shared::vision::still::Ready::load(options.media.unwrap_or(&off),&checkpoint.snapshot,
        options.native_lib,library,&options.devices,admitted.vision.clone(),cuteafd_loader_io::media::ImageFamily::Kimi,
        admitted.media_cache_bytes)?;
    draft_records.extend(media.push.records());
    memory.sample("draft-allocated-and-recorded")?;
    if memory.enabled() {
        if let Some(draft) = &draft {
            let mut census = crate::shared::memory::receipts::Census::default();
            census.owners(draft.allocation_receipts(
                cuteafd_loader_placement::placement::planner::CoordinatorDevices::new(&options.devices)?)?);
            census.normalize(cuteafd_loader_placement::placement::planner::PhaseOrder::DRAFT_THEN_TARGET)?;
            let roots = census.receipts.iter().filter(|receipt| receipt.allocation.view.is_none()
                && receipt.allocation.group == "weight arena").collect::<Vec<_>>();
            tracing::info!(roots = roots.len(), bytes = roots.iter().map(|root| root.allocation.bytes).sum::<u64>(),
                load_phase = roots.iter().all(|root| root.allocation.lifetime.contains(
                    cuteafd_loader_placement::placement::planner::Phase::Load,
                    cuteafd_loader_placement::placement::planner::PhaseOrder::DRAFT_THEN_TARGET)),
                "Kimi retained draft weight arena census");
        }
    }
    let engine = Engine::load_admitted(library, streams, lane_streams, draft, draft_records, admitted, options.expert_usage_reader.clone(), checkpoint, native, context_programs, peer, hops,
        options.peers.clone(), cuteafd_transport::TcpTransportConfig { timing: cuteafd_transport::protocol_v2_timing_from_env(), ..Default::default() }, expert_modules, pmul.map(|roles| roles.spark), &mut memory)?
        .with_served_context(options.max_context)?;
    let decode_buckets_active = resolve_context_live_buckets(
        effective_bucket_mode,
        decode_buckets_active,
        engine.check_context_live_ready(),
    )?;
    engine.set_decode_graph_buckets(decode_buckets_active)?;
    std::mem::take(&mut media.push).commit()?;
    if let Some(dump) = options.role.golden_diagnostic(super::dsa_dump::ENV_DIR, super::dsa_dump::DsaDump::from_env)? {
        engine.attach_dsa_dump(dump)?;
    }
    if let Some(dump) = crate::shared::selection_dump::shared("kimi_k3")? {
        engine.attach_selection_dump(dump)?;
    }
    if let Some(dump) = options.role.golden_diagnostic(super::score_dump::ENV_DIR, super::score_dump::ScoreDump::from_env)? {
        engine.attach_dsa_scores(dump)?;
    }
    if let Some(dump) = options.role.golden_diagnostic(super::key_dump::ENV_DIR, super::key_dump::KeyDump::from_env)? {
        engine.attach_dsa_keys(dump)?;
    }
    memory.sample("pre-capture")?;
    stop_before_capture(memory.enabled())?;
    if let Some(set) = graph_set {
        let before = engine.graph_free_bytes()?;
        let capture_started = std::time::Instant::now();
        // Prewarm reachable decode/verify geometry only; row-window prefill
        // stays eager and unselected replayable geometry can capture lazily.
        let bases = graph_policies.iter().map(|policy| policy.base_bytes).collect::<Vec<_>>();
        let bootstraps = (0..RANKS).map(|rank|
            cuteafd_loader_kimi_k3::serving_capacity::kimi_prewarm::kimi_bootstrap(RANKS, rank)).collect::<Vec<_>>();
        let prewarm = if decode_buckets_active {
            let include_speculative = verify_rows > 0 || options.draft.is_some();
            let prewarm = super::graphs::bucketed_prewarm_keys(
                &set.keys,
                &decode_buckets,
                include_speculative,
                unit,
                decode_rows,
            );
            // `kimi_prewarm.json` contains exact-row (`DECODE_GRAPH_BUCKETS=off`) records
            // rather than bucketed live-row geometries, so this branch intentionally ignores
            // the exact-row layout's `capture_bytes` table and fits whole `(rows, speculative)`
            // width units against `bases` via `bootstraps[rank]` (`kimi_bootstrap(RANKS, rank)`).
            // Because `bootstraps[rank]` is the measured census per-executable basis rather than
            // a proven per-geometry upper bound, `engine.warm_graphs` backs this static fit with
            // a runtime measured-vs-`base_bytes` guard between non-pinned widths during bucketed
            // prewarm.
            super::graphs::fit_bucketed_prewarm(prewarm, &bases, &bootstraps)
        } else {
            let prewarm = super::graphs::prewarm_keys_with_limit(cfg, &set.keys,
                cuteafd_loader_kimi_k3::serving_capacity::kimi_prewarm::kimi_layout(graph_core, RANKS), options.slots, unit, decode_rows);
            super::graphs::fit_prewarm(prewarm,
                cuteafd_loader_kimi_k3::serving_capacity::kimi_prewarm::kimi_layout(graph_core, RANKS), &bases, &bootstraps)
        };
        tracing::info!(entries = prewarm.len(), attention_entries = prewarm.iter()
            .filter(|key| matches!(key.op, super::graphs::Op::Attention { .. })).count(),
            decode_buckets_active,
            "Kimi selected startup prewarm keys");
        // Banks attach either way. Under `GRAPH_PREWARM=off` rank-local step banks
        // decline startup tickets and capture on first use; context banks span
        // and always prewarm (#2303).
        let warmup = {
            let _startup = crate::shared::decode_graph::sites::startup(true);
            engine.warm_graphs(&prewarm, &graph_policies)?
        };
        let captured = warmup.captured;
        if !warmup.incomplete_widths.is_empty() {
            tracing::warn!(
                incomplete_widths = ?warmup.incomplete_widths,
                "Kimi bucketed startup prewarm rolled back incomplete widths; those widths will run eagerly without runtime capture"
            );
        }
        let capture_elapsed_ms = capture_started.elapsed().as_millis() as u64;
        let after = engine.graph_free_bytes()?;
        let census_table = if RANKS == 2 { "GRAPH_CENSUS_TP2" } else { "GRAPH_CENSUS_BYTES" };
        for rank in 0..RANKS {
            let first_touch_bytes = before[rank].saturating_sub(warmup.before_capture[rank]);
            let bytes = warmup.before_capture[rank].saturating_sub(after[rank]);
            let count = prewarm.iter().filter(|key| key.rank == rank).count() as u64;
            let reserved = set.inventory.bytes(rank);
            tracing::info!(rank, first_touch_bytes, owner = "KDA eager first-use storage",
                "Kimi startup first-touch census (excluded from graph arena)");
            let charged = crate::shared::decode_graph::device::snapshots().into_iter()
                .find(|sample| sample.device == options.devices[rank]).map_or(0, |sample| sample.charged);
            let capture_delta = i128::from(bytes) - i128::from(charged);
            tracing::info!(rank, executables = count, captured, measured_bytes = bytes,
                graph_charged_bytes = charged, capture_delta_bytes = %capture_delta, capture_elapsed_ms,
                bytes_per_executable = bytes.div_ceil(count.max(1)),
                census_estimate_bytes = reserved, base_bytes = bases[rank], reserve = reserves[rank],
                reserve_basis = "checked-in layout row",
                "Kimi startup graph census");
            if bytes > reserves[rank] {
                tracing::warn!(rank, executables = count, measured_bytes = bytes, reserve = reserves[rank],
                    bytes_per_executable = bytes.div_ceil(count.max(1)), census = census_table,
                    "Kimi startup capture exceeds its graph reserve; update \
                     cuteafd_loader_kimi_k3::serving_capacity::kimi_prewarm with this capture");
            }
        }
    }
    Ok(Loaded { media, engine, admission_free, admitted_bytes, ownership,
        #[cfg(test)] admission_proof,
    })
}

#[cfg(test)]
fn admission_snapshot(admitted: &admission::Admission<'_>,
    context: cuteafd_loader_placement::placement::planner::Context, format: cuteafd_core::MlaKvLayout)
    -> Result<serde_json::Value> {
    let graph_keys = admitted.graph_set.as_ref().map(|set|
        set.keys.iter().map(|key| format!("{key:?}")).collect::<Vec<_>>());
    Ok(serde_json::json!({"pool_tokens":admitted.placement.pool_tokens,
        "max_context":context.served(admitted.placement.pool_tokens),
        "kv_format":format.label(), "placement":admitted.placement,
        "onboard_layers":admitted.placement.onboard_layers,
        "spark_layers":admitted.working_set().spark_layers,
        "marks":{"legacy_slots":admitted.mark_selection.legacy_slots,
            "slots":admitted.mark_selection.slots,"reason":admitted.mark_selection.reduction_reason},
        "graph_keys":graph_keys}))
}

/// The programs a launch's module charge counts: its families' exports without the KV programs
/// `formats` leaves out, its exact per-launch unprefixed `kimi_split` programs for `scope`, its
/// resolved native attention programs, and any loaded `*_live` decode twins of those split/native
/// programs (the shared offline planner rule).
pub(super) fn charged_programs<'a>(
    formats: cuteafd_loader_kimi_k3::families::kimi_k3::records::KvFormats,
    names: impl IntoIterator<Item = &'a str>,
    scope: cuteafd_loader_kimi_k3::families::kimi_k3::records::ProgramChargeScope,
    native: &[String],
) -> Result<cuteafd_loader_placement::placement::ProgramSet> {
    formats.charged_programs_from_names(names, scope, native)
}

fn check_attention(attention: Option<cuteafd_loader_placement::placement::AttentionPlacement>, ranks: usize, graphs: bool) -> Result<()> {
    use cuteafd_loader_placement::placement::AttentionPlacement;
    if attention == Some(AttentionPlacement::Context) {
        ensure!(ranks == 2 && graphs, "Kimi context requires two ranks and startup decode graphs");
    }
    Ok(())
}

fn resolve_context_live_buckets(
    mode: crate::shared::decode_graph::DecodeGraphBuckets,
    admitted: bool,
    context_live_ready: Result<()>,
) -> Result<bool> {
    use crate::shared::decode_graph::DecodeGraphBuckets;
    if !admitted {
        return Ok(false);
    }
    match context_live_ready {
        Ok(()) => Ok(true),
        Err(error) => match mode {
            DecodeGraphBuckets::On => Err(error.context(
                "kimi_k3: --decode-graph-buckets on requires initialized live Context row-copy handles on both ranks",
            )),
            DecodeGraphBuckets::Auto => {
                tracing::warn!(
                    %error,
                    "kimi_k3: --decode-graph-buckets auto falling back to fixed-row decode graphs because Context live row-copy initialization failed"
                );
                Ok(false)
            }
            DecodeGraphBuckets::Off => Ok(false),
        },
    }
}

fn combine_rank_live_requirements<const RANKS: usize>(
    native: &[Rc<NativePrograms<'_>>; RANKS],
    context_programs: &[Option<Rc<super::context::Programs<'_>>>; RANKS],
    max_bucket_rows: usize,
) -> crate::shared::decode_graph::LiveDecodeRequirements {
    let mut ineligible = Vec::new();
    let mut missing = Vec::new();
    for rank in 0..RANKS {
        let req = native[rank].live_decode_requirements(context_programs[rank].as_deref(), max_bucket_rows);
        ineligible.extend(req.ineligible);
        missing.extend(req.missing);
    }
    ineligible.sort();
    ineligible.dedup();
    missing.sort();
    missing.dedup();
    crate::shared::decode_graph::LiveDecodeRequirements::checked(ineligible, missing)
}

pub(super) fn code_demand(rank: usize, pending: u64) -> Result<Demand> {
    cuteafd_loader_kimi_k3::families::kimi_k3::allocation::code_demand(rank, pending, 2)
}

use cuteafd_loader_kimi_k3::families::kimi_k3::core::exchange_recv_bytes;

pub(super) fn exchange_demands(rows: usize, diagnostics: bool) -> Result<Vec<Demand>> {
    let progress = if diagnostics { (2 * std::mem::size_of::<cuteafd_ffi::peer_exchange::PeerProgress>()).max(256) } else { 0 };
    (0..2).map(|rank| cuteafd_loader_kimi_k3::families::kimi_k3::allocation::exchange_demand(
        rows, rank, progress)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_kimi_k3::{families::kimi_k3::core::CoreInventory, families::kimi_k3::core::CoreProjection, families::kimi_k3::core::CoreSplit};
    use cuteafd_loader_kimi_k3::{families::kimi_k3::records::DraftKv, families::kimi_k3::records::KvFormats};

    fn assert_installed_launch_charge_invariants(
        manifest: &serde_json::Value,
        expect_live_split_twins: bool,
    ) -> Result<()> {
        use std::collections::BTreeSet;
        use cuteafd_loader_kimi_k3::{families::kimi_k3::records::ProgramChargeScope, families::kimi_k3::records::program_families};
        let (baseline, full) = cuteafd_loader_kimi_k3::plan::testing::kimi_record_manifests(manifest);
        let [published, full_names] = [&baseline, &full].map(|manifest| manifest["programs"].as_array().unwrap().iter()
            .map(|program| program["name"].as_str().expect("installed program name")).collect::<Vec<_>>());
        let published_set: BTreeSet<&str> = published.iter().copied().collect();
        let formats = [cuteafd_core::MlaKvLayout::Bf16, cuteafd_core::MlaKvLayout::Fp8].map(|target|
            KvFormats::new(target, DraftKv::Absent).unwrap());
        for is_k31 in [false, true] {
            let families = program_families(is_k31);
            for has_split_core in [false, true] {
                for gpus in [1usize, 2] {
                    for decode_rows in [64usize, 128] {
                        let scope = ProgramChargeScope { is_k31, has_split_core, gpus, decode_rows };
                        for formats in formats {
                            let launch = formats.launch_programs(
                                cuteafd_loader_placement::placement::ProgramSet::from_names(families, published.iter().copied()));
                            let launch_set: BTreeSet<String> = launch.names.iter().cloned().collect();
                            let split_set: BTreeSet<String> = formats.split_programs(scope)?.into_iter().collect();
                            assert!(split_set.iter().all(|name| !name.ends_with("_live")),
                                "{scope:?} {formats:?}: split_programs must stay non-live");
                            let live_split_set: BTreeSet<String> = split_set.iter()
                                .map(|name| format!("{name}_live"))
                                .filter(|live| published_set.contains(live.as_str()))
                                .collect();
                            if expect_live_split_twins && !split_set.is_empty() {
                                assert!(!live_split_set.is_empty(),
                                    "{scope:?} {formats:?}: expected exported split *_live twins");
                            }
                            assert!(launch_set.is_disjoint(&split_set), "{scope:?} {formats:?}");
                            assert!(launch_set.is_disjoint(&live_split_set), "{scope:?} {formats:?}");
                            assert!(split_set.is_disjoint(&live_split_set), "{scope:?} {formats:?}");
                            let expected_extra: BTreeSet<String> = split_set.union(&live_split_set).cloned().collect();

                            let charged = charged_programs(formats, published.iter().copied(), scope, &[])?;
                            let charged_set: BTreeSet<String> = charged.names.iter().cloned().collect();
                            assert_eq!(charged.names.len(), charged_set.len(), "{scope:?} {formats:?}: duplicate");
                            assert_eq!(charged_set.difference(&launch_set).cloned().collect::<BTreeSet<_>>(),
                                expected_extra, "{scope:?} {formats:?}: exact set difference");

                            // Baseline vs full published manifest parity: integer records (and their
                            // `*_live` twins) never enter float launches.
                            let mixed = charged_programs(formats, full_names.iter().copied(), scope, &[])?;
                            assert_eq!(mixed.module_bytes(), charged.module_bytes(), "{scope:?}: serve charges an integer record");
                            assert_eq!(mixed, charged, "{scope:?}: serve counts an integer record");

                            // Offline planner manifest path must select the exact same names and module charge.
                            let planned = formats.charged_programs_from_manifest(&full, scope, &[])?;
                            assert_eq!(planned.names, mixed.names, "{scope:?} {formats:?}: planner vs startup");
                            assert_eq!(planned.module_bytes(), mixed.module_bytes(), "{scope:?} {formats:?}");
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn installed_launches_are_charged_for_no_integer_record_program() -> Result<()> {
        let path = cuteafd_core::paths::placement_inputs_manifest().context("CuteAFD builds root unavailable")?;
        let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)
            .with_context(|| format!("required installed PROGRAMS.json: {}", path.display()))?)?;
        assert_installed_launch_charge_invariants(&manifest, false)
    }

    #[test]
    fn installed_launches_account_for_exported_kimi_split_live_twins() -> Result<()> {
        use std::collections::BTreeSet;
        use cuteafd_core::{MlaKvLayout, PhysicalKvLayout};
        use cuteafd_loader_kimi_k3::families::kimi_k3::records::ProgramChargeScope;
        let path = cuteafd_core::paths::placement_inputs_manifest().context("CuteAFD builds root unavailable")?;
        let mut with_live: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)
            .with_context(|| format!("required installed PROGRAMS.json: {}", path.display()))?)?;
        let existing: BTreeSet<String> = with_live["programs"].as_array().unwrap().iter()
            .filter_map(|p| p["name"].as_str().map(str::to_string))
            .collect();
        // Simulate an installed PROGRAMS.json after `python/tools/aot/live_programs/kimik3.py`'s
        // `kimi_split_live_programs` twins (plus integer-record `*_live` twins) are exported.
        let mut live_entries: Vec<(String, &'static str)> = vec![("kda_output_h96_live".into(), "kimi_split")];
        for rows in [64usize, 128] {
            live_entries.push((format!("kda_fused_h96_m{rows}_live"), "kimi_split"));
            for heads in [48usize, 96] {
                live_entries.push((format!("kda_core_h{heads}_m{rows}_live"), "kimi_split"));
                for prefix in ["", "kimik31_"] {
                    live_entries.push((format!("{prefix}mla_query_h{heads}_m{rows}_live"), "kimi_split"));
                    live_entries.push((format!("{prefix}mla_gate_output_h{heads}_m{rows}_live"), "kimi_split"));
                }
            }
        }
        for prefix in ["", "kimik31_"] {
            for &record in MlaKvLayout::ALL {
                let suffix = record.program_suffix();
                for stride in [576usize, 640] {
                    live_entries.push((format!("{prefix}mla_rank_norm_kv{stride}{suffix}_m4096_live"), "kimi_split"));
                }
            }
        }
        live_entries.extend([
            ("kimik3_dense_mla_decode_i8_m64_live".into(), "kimik3"),
            ("kimik31_sparse_mla_i4_m64_live".into(), "kimik31"),
        ]);
        let programs = with_live["programs"].as_array_mut().unwrap();
        for (name, family) in live_entries {
            if !existing.contains(&name) {
                programs.push(serde_json::json!({
                    "name": name,
                    "family": family,
                    "scratch_bytes_at_capacity": {"scratch": 4096},
                }));
            }
        }

        // Verify `kimi_record_manifests` strips integer `*_live` twins from `baseline`
        // and preserves them in `full` (even when `published` synthesizes base integer records).
        let (baseline, full) = cuteafd_loader_kimi_k3::plan::testing::kimi_record_manifests(&with_live);
        let has_name = |m: &serde_json::Value, name: &str| {
            m["programs"].as_array().unwrap().iter().any(|p| p["name"] == name)
        };
        for int_live in [
            "mla_rank_norm_kv576_i8_m4096_live",
            "kimik3_dense_mla_decode_i8_m64_live",
            "kimik31_sparse_mla_i4_m64_live",
        ] {
            assert!(!has_name(&baseline, int_live), "baseline leaked integer live twin {int_live}");
            assert!(has_name(&full, int_live), "full dropped integer live twin {int_live}");
        }

        // Full 32-case (16 scopes x BF16/FP8) invariant must pass cleanly with all live twins exported.
        assert_installed_launch_charge_invariants(&with_live, true)?;

        // Spot-check exact scope gating for key unprefixed `kimi_split_live_programs` twins.
        let all_names: Vec<&str> = with_live["programs"].as_array().unwrap().iter()
            .map(|p| p["name"].as_str().unwrap()).collect();
        let fp8 = KvFormats::new(MlaKvLayout::Fp8, DraftKv::Absent)?;
        let k3_split_1x = charged_programs(
            fp8,
            all_names.iter().copied(),
            ProgramChargeScope { is_k31: false, has_split_core: true, gpus: 1, decode_rows: 64 },
            &[],
        )?;
        for expected in [
            "kda_output_h96_live",
            "kda_fused_h96_m64_live",
            "kda_core_h96_m64_live",
            "mla_query_h48_m64_live",
            "mla_query_h96_m64_live",
            "mla_gate_output_h48_m64_live",
            "mla_gate_output_h96_m64_live",
            "mla_rank_norm_kv576_fp8_m4096_live",
            "mla_rank_norm_kv640_fp8_m4096_live",
        ] {
            assert!(k3_split_1x.names.iter().any(|n| n == expected), "1-RTX K3 split missing {expected}");
        }
        for excluded in [
            "kda_core_h48_m64_live",
            "kda_fused_h96_m128_live",
            "mla_rank_norm_kv576_i8_m4096_live",
            "kimik3_dense_mla_decode_i8_m64_live",
        ] {
            assert!(!k3_split_1x.names.iter().any(|n| n == excluded), "1-RTX K3 split leaked {excluded}");
        }

        let k31_split_2x = charged_programs(
            fp8,
            all_names.iter().copied(),
            ProgramChargeScope { is_k31: true, has_split_core: true, gpus: 2, decode_rows: 64 },
            &[],
        )?;
        assert!(k31_split_2x.names.iter().any(|n| n == "kda_core_h48_m64_live"));
        for excluded in [
            "kda_output_h96_live",
            "kda_fused_h96_m64_live",
            "kda_core_h96_m64_live",
            "mla_query_h48_m64_live",
            "mla_gate_output_h48_m64_live",
            "kimik31_sparse_mla_i4_m64_live",
            "kimik31_mla_rank_norm_kv576_i8_m4096_live",
        ] {
            assert!(!k31_split_2x.names.iter().any(|n| n == excluded), "2-RTX K3.1 split leaked {excluded}");
        }
        Ok(())
    }

    #[test]
    fn golden_role_is_explicit_and_skipped_experts_refuse_peers() -> Result<()> {
        let k3 = cuteafd_loader_placement::plan::testing::kimi_k3_config();
        let mut k31 = k3.clone();
        k31["model_type"] = serde_json::json!("kimi_k31");
        k31["text_config"]["dsa_config"] = serde_json::json!({
            "dsa_layers":k31["text_config"]["linear_attn_config"]["full_attn_layers"],
            "index_num_heads":32,"index_head_dim":128,"index_topk":2048,
            "index_rope_dim":0,"index_k_norm_type":"layernorm","index_topk_freq":1,"index_skip_topk_offset":1});
        for raw in [k3, k31] {
            let cfg = KimiK3Config::from_hf(&raw)?;
            let skipped = Role::Golden { skip_routed_experts: true };
            skipped.validate(&cfg, 0, false)?;
            assert!(skipped.validate(&cfg, 1, false).is_err());
            assert!(skipped.validate(&cfg, 0, true).is_err());
            assert!(Role::Serve.validate(&cfg, 0, false).is_err());
            assert!(Role::Golden { skip_routed_experts: false }.validate(&cfg, 0, false).is_err());
            Role::Serve.validate(&cfg, 6, false)?;
        }
        Ok(())
    }

    #[test]
    fn dsa_readback_diagnostics_attach_only_to_golden_runs() -> Result<()> {
        let refused = || -> Result<Option<()>> { anyhow::bail!("diagnostic loaded") };
        assert!(Role::Serve.golden_diagnostic("CUTEAFD_KIMI_DSA_TEST_UNSET", refused)?.is_none());
        for skip_routed_experts in [false, true] {
            let golden = Role::Golden { skip_routed_experts };
            assert!(golden.golden_diagnostic("CUTEAFD_KIMI_DSA_TEST_UNSET", refused).is_err());
            assert_eq!(golden.golden_diagnostic("CUTEAFD_KIMI_DSA_TEST_UNSET", || Ok(Some(3)))?, Some(3));
        }
        Ok(())
    }

    #[test]
    fn memory_diagnostic_defaults_off_and_stops_before_capture() -> Result<()> {
        assert!(!memory_phase_mode(None)?);
        assert!(!memory_phase_mode(Some("off"))?);
        assert!(memory_phase_mode(Some("pre-capture"))?);
        for mode in ["", "1", "on", "ready"] { assert!(memory_phase_mode(Some(mode)).is_err()); }
        stop_before_capture(false)?;
        let error = stop_before_capture(true).unwrap_err().to_string();
        assert!(error.starts_with("KIMI_STARTUP_MEMORY_PRE_CAPTURE_STOP"));
        assert!(error.contains("Ready were not reached"));
        Ok(())
    }

    #[test]
    fn automatic_hosted_hint_may_cover_but_never_omit_selected_layers() -> Result<()> {
        use cuteafd_loader_placement::{placement::OnboardSetting::Auto, placement::OnboardSetting::All, placement::OnboardSetting::Layers};
        assert_eq!(check_hosted_layers(Auto, &[3, 4], &[2, 3, 4])?, 1);
        assert!(check_hosted_layers(Auto, &[3, 4], &[2, 3]).is_err());
        for setting in [Layers(1), All] {
            assert!(check_hosted_layers(setting, &[3, 4], &[2, 3, 4]).is_err());
            assert_eq!(check_hosted_layers(setting, &[3, 4], &[3, 4])?, 0);
        }
        assert!(check_hosted_layers(Auto, &[3, 4], &[3, 3, 4]).is_err());
        Ok(())
    }

    #[test]
    fn context_cannot_fall_back_to_single_rank_or_eager_decode() {
        use cuteafd_loader_placement::placement::AttentionPlacement;
        assert!(check_attention(Some(AttentionPlacement::Context), 2, true).is_ok());
        assert!(check_attention(Some(AttentionPlacement::Context), 1, true).is_err());
        assert!(check_attention(Some(AttentionPlacement::Context), 2, false).is_err());
        for mode in [None, Some(AttentionPlacement::Heads), Some(AttentionPlacement::Layers)] {
            assert!(check_attention(mode, 2, false).is_ok());
        }
    }

    #[test]
    fn native_modules_load_inside_the_shared_measured_baseline() {
        assert!(crate::shared::source_paths::read_shared_source("inventory.rs").contains("library.tp2_native_initialize()"));
        let source = include_str!("startup.rs");
        let measured = source.split("RuntimeInventory::measure(library, &options.devices, InventoryPhase::PreWeight")
            .nth(1).unwrap().split("let lane_layouts").next().unwrap();
        assert!(!measured.contains("tp2_native_initialize"),
            "the shared inventory preloads native modules; a family copy would load them twice");
    }

    fn projection(stem:&str)->CoreProjection {
        CoreProjection { stem:stem.into(),bits:6,codebook:cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mcg,
            shape:[128,128],stored_outputs:128,split:CoreSplit::Whole,source_bytes:0}
    }

    #[test]
    fn header_native_core_checks_mixed_groups_before_device_access()->Result<()> {
        let cfg=KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        let mut core=CoreInventory::default();
        core.validate_runtime_groups(&cfg)?;
        let head="language_model.lm_head";
        core.projections.insert(head.into(),projection(head));
        core.validate_runtime_groups(&cfg)?;
        let root="language_model.model.layers.1.self_attn";
        let stem=format!("{root}.q_proj");
        core.projections.insert(stem.clone(),projection(&stem));
        let error=core.validate_runtime_groups(&cfg).unwrap_err().to_string();
        assert!(error.contains("validated per-projection") && error.contains(root));
        for leaf in ["k_proj","v_proj","g_proj","o_proj"] {
            let stem=format!("{root}.{leaf}");core.projections.insert(stem.clone(),projection(&stem));
        }
        core.validate_runtime_groups(&cfg)?;
        Ok(())
    }

    #[test]
    fn bf16_partial_receivers_and_admission_use_the_same_exact_extent()->Result<()> {
        for rows in [1,8,64,4096] {for diagnostics in [false,true] {
            let native=exchange_demands(rows,diagnostics)?;
            assert_eq!(exchange_recv_bytes(rows)?,rows*HIDDEN*2);
            for rank in 0..2 {
                let progress=if diagnostics {(2*std::mem::size_of::<cuteafd_ffi::peer_exchange::PeerProgress>()).max(256)}else{0};
                assert_eq!(native[rank].bytes as usize,rows*HIDDEN*2+256+256
                    +progress);
                assert_eq!(native[rank].basis,Basis::Exact);
            }
        }}
        assert!(exchange_recv_bytes(0).is_err());
        assert!(exchange_recv_bytes(4097).is_err());
        Ok(())
    }
    #[test]
    #[ignore = "requires CUTEAFD_KIMI_RUNTIME_ROOT; validates real lib/share layout in an isolated process"]
    fn mounted_runtime_artifact_preflight() -> anyhow::Result<()> {
        let root = std::env::var_os("CUTEAFD_KIMI_RUNTIME_ROOT")
            .ok_or_else(|| anyhow::anyhow!("Kimi runtime root required"))?;
        let root = std::path::Path::new(&root);
        let snap = tempfile::tempdir()?;
        cuteafd_loader_kimi_k3::plan::testing::write_kimi_snapshot(snap.path(), false);
        let checkpoint = cuteafd_loader_plan::plan::files::open_coordinator_with_families(cuteafd_loader_kimi_k3::FAMILIES, snap.path(), false, false)?;
        cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::KIMI_K3)
            .map_err(|_| anyhow::anyhow!("run this mounted preflight test in an isolated process"))?;
        assert!(!root.join("share/exl3").exists());
        super::preflight(&checkpoint, &root.join("share/PROGRAMS.json"), &root.join("lib/libcuteafd_native.so"))
    }

    #[test]
    fn missing_inventory_is_refused_without_native_or_device_access() {
        let dir = tempfile::tempdir().unwrap();
        let snap = tempfile::tempdir().unwrap();
        cuteafd_loader_kimi_k3::plan::testing::write_kimi_snapshot(snap.path(), false);
        let checkpoint = cuteafd_loader_plan::plan::files::open_coordinator_with_families(cuteafd_loader_kimi_k3::FAMILIES, snap.path(), false, false).unwrap();
        assert!(super::preflight(&checkpoint, &dir.path().join("share/absent.json"), &dir.path().join("lib/native.so")).is_err());
    }

    #[test]
    fn single_gpu_k31_startup_resolves_whole_kda_and_binds_state_owners() -> Result<()> {
        use crate::shared::{memory::device::{Device, Stream}, placement::layers::AttentionShare};
        use super::super::{device::LaneLayout, weights::LayerLayout};
        use cuteafd_core::DType;
        use cuteafd_loader_io::LoadedTensor;
        use cuteafd_loader_kimi_k3::{families::kimi_k3::allocation::DsaScratch, families::kimi_k3::allocation::NativeScratch, families::kimi_k3::config::KimiAttention, families::kimi_k3::config::KimiDsaConfig, families::kimi_k3::dsa::IndexerOperand, serving_capacity::kimi_prewarm::kimi_bootstrap, serving_capacity::kimi_prewarm::kimi_layout, serving_capacity::kimi_prewarm::KimiCoreFormat};
        use cuteafd_loader_placement::{placement::inventory::PRO_TOTAL_BYTES, placement::Baseline, placement::FfnMode, placement::GpuBudget, placement::LayerMode, placement::LayerPlanError, placement::ResidentWeights};
        use std::rc::Rc;

        let manifest_path = cuteafd_core::paths::placement_inputs_manifest()
            .context("CuteAFD builds root unavailable")?;
        ensure!(manifest_path.is_file(), "required installed PROGRAMS.json missing: {}", manifest_path.display());
        let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&manifest_path)?)?;

        let mut raw = cuteafd_loader_placement::plan::testing::kimi_k3_config();
        raw["model_type"] = serde_json::json!("kimi_k31");
        raw["architectures"] = serde_json::json!(["KimiK31ForConditionalGeneration"]);
        raw["text_config"]["dsa_config"] = serde_json::json!({
            "dsa_layers": raw["text_config"]["linear_attn_config"]["full_attn_layers"],
            "index_num_heads": 32, "index_head_dim": 128, "index_topk": 2048,
            "index_rope_dim": 0, "index_k_norm_type": "layernorm",
            "index_topk_freq": 1, "index_skip_topk_offset": 1,
        });
        let full = KimiK3Config::from_hf(&raw)?;
        let scratch_1gpu = NativeScratch::from_manifest_for_config(&manifest, &full, 1)?;
        let scratch_2gpu = NativeScratch::from_manifest_for_config(&manifest, &full, 2)?;
        let dsa_scratch = DsaScratch::from_manifest(&manifest)?;
        assert!(scratch_1gpu.kda > scratch_2gpu.kda,
            "1-GPU K3.1 startup must resolve 96-head kda_fused_h96 scratch rather than TP2 48-head scratch");

        let four_layer = super::super::admission::prefix(&full, 4)?;
        let whole = LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner };
        let kda_layout_0 = &LayerLayout::ranks_with_core(&four_layer, 0, whole, &CoreInventory::default(), 1)?[0];
        assert_eq!(kda_layout_0.attention, AttentionShare::Whole);
        let shared_0 = kda_layout_0.shared_layout();
        assert_eq!(shared_0.operands["kda.input"], (4 * 96 * 128 + 128 + 96) * 7168 * 2);
        assert_eq!(shared_0.operands["kda.a_log"], 96 * 4);
        assert_eq!(shared_0.operands["kda.output"], 7168 * (96 * 128) * 2);

        let graph_set = super::super::graphs::inventory_for_ranks(&four_layer, 1, 4096, 1, 5, 1, |_, _| true)?;
        let prewarm = super::super::graphs::prewarm_keys(&four_layer, &graph_set.keys,
            kimi_layout(KimiCoreFormat::Bf16, 1), 1, 4096);
        let (base, _) = cuteafd_loader_kimi_k3::serving_capacity::kimi_prewarm::kimi_default(KimiCoreFormat::Bf16, 1, 0);
        let fitted = super::super::graphs::fit_prewarm(prewarm, kimi_layout(KimiCoreFormat::Bf16, 1),
            &[base], &[kimi_bootstrap(1, 0)]);
        assert!(fitted.iter().any(|key| key.rank == 0
            && matches!(key.op, super::super::graphs::Op::Attention { layer: 0, .. })),
            "1-GPU K3.1 bootstrap prewarm must include rank-0 layer-0 KDA attention");

        let mut lane = LaneLayout::for_ranks(&full, 4096, 4096, 1_048_576, scratch_1gpu, 1)?;
        *lane = (*lane).clone().with_dsa(&full, dsa_scratch)?;
        let arch = cuteafd_loader_placement::placement::ArchContext::for_device("sm_120", PRO_TOTAL_BYTES);
        let selected = KvFormats::new(cuteafd_core::MlaKvLayout::Fp8, DraftKv::Absent)?.charged_programs_from_manifest(
            &manifest,
            cuteafd_loader_kimi_k3::families::kimi_k3::records::ProgramChargeScope {
                is_k31: true,
                has_split_core: false,
                gpus: 1,
                decode_rows: 64,
            },
            &[],
        )?;
        let pending = cuteafd_loader_placement::placement::inventory::loaded_code_allowance(
            "kimik3", "exl3", false, 0, arch, Some(&selected),
        ).pending(arch.context_bytes, arch.context_bytes);
        let admitted = super::super::admission::admit(super::super::admission::Inputs::<1> { device_sampling: true, vision: None,
            skip_routed_experts: true,
            expert_usage: false,
            cfg: &four_layer,
            core: Default::default(),
            resident_weight_limit: ResidentWeights::DEFAULT_LIMIT,
            cache_format: cuteafd_core::MlaKvLayout::Fp8,
            gpus: [GpuBudget {
                capacity_bytes: PRO_TOTAL_BYTES,
                reserve_bytes: cuteafd_loader_placement::placement::reserve::gpu("kimi_k3"),
                baseline: Baseline::Measured { free_bytes: PRO_TOTAL_BYTES - arch.context_bytes },
            }],
            devices: [0],
            peer_access: false,
            spark_ranks: 0,
            attention: None,
            context: None,
            serving_context: cuteafd_loader_placement::placement::planner::Context::pinned(262_144),
            requested_pool: Some(262_144),
            state_slots: 1,
            prefix_marks: 0,
            rows: 4096,
            lanes: 1,
            waves: 1,
            unit_rows: Some(4096),
            lane_layouts: vec![[lane]],
            fixed: vec![cuteafd_loader_kimi_k3::families::kimi_k3::allocation::code_demand(0, pending, 1)?],
            startup: cuteafd_loader_kimi_k3::families::kimi_k3::allocation::graph_reserve_demands(KimiCoreFormat::Bf16, 1, true)?,
            pool_bounded: vec![],
            rtx: None,
            pmul_host: Vec::new(), spark_budget: None,
            draft: None,
            verify_rows: 5,
            prefix: None,
        })?;
        let plan = admitted.execution_plan()?;

        // Scaled 1-GPU K3.1 checkpoint tensors verify real host packing + Whole KDA/DSA/MLA
        // LayerWeights resolution alongside full 96-head KdaBank + 1-page CacheBank state owners.
        let mut scaled = four_layer.clone();
        scaled.hidden = 128; scaled.heads = 4; scaled.kda_heads = 16; scaled.kda_head_dim = 128;
        scaled.q_lora_rank = 32; scaled.kv_lora_rank = 16; scaled.qk_nope_dim = 16; scaled.qk_rope_dim = 8;
        scaled.v_head_dim = 16; scaled.dense_intermediate = 256; scaled.latent = 32; scaled.experts = 4;
        scaled.moe_intermediate = 64; scaled.shared_experts = 2;
        scaled.dsa = Some(KimiDsaConfig { heads: 2, head_dim: 4, topk: 2 });
        let width = scaled.kda_heads * scaled.kda_head_dim;
        let read_scaled = |name: &str| -> Result<LoadedTensor> {
            let (dtype, shape) = if name.contains(".indexer.") {
                let (_, shape) = IndexerOperand::ALL.into_iter().map(|op| op.specification(&scaled, 3).unwrap())
                    .find(|(key, _)| key == name).unwrap();
                (DType::Bf16, shape)
            } else if name.ends_with("e_score_correction_bias") { (DType::F32, vec![scaled.experts]) }
            else if let Some(leaf) = name.split("self_attn.").nth(1) {
                match leaf {
                    "q_proj.weight" | "k_proj.weight" | "v_proj.weight" | "g_proj.weight" =>
                        if name.contains(".layers.3.") { (DType::Bf16, vec![scaled.heads * scaled.v_head_dim, scaled.hidden]) }
                        else { (DType::Bf16, vec![width, scaled.hidden]) },
                    "f_a_proj.weight" => (DType::Bf16, vec![128, scaled.hidden]),
                    "f_b_proj.weight" => (DType::Bf16, vec![width, 128]),
                    "b_proj.weight" => (DType::Bf16, vec![scaled.kda_heads, scaled.hidden]),
                    "q_conv1d.weight" | "k_conv1d.weight" | "v_conv1d.weight" => (DType::F32, vec![width, 1, 4]),
                    "A_log" => (DType::F32, vec![scaled.kda_heads]),
                    "dt_bias" => (DType::F32, vec![width]),
                    "o_norm.weight" => (DType::F32, vec![128]),
                    "o_proj.weight" =>
                        if name.contains(".layers.3.") { (DType::Bf16, vec![scaled.hidden, scaled.heads * scaled.v_head_dim]) }
                        else { (DType::Bf16, vec![scaled.hidden, width]) },
                    "q_a_proj.weight" => (DType::Bf16, vec![scaled.q_lora_rank, scaled.hidden]),
                    "q_a_layernorm.weight" => (DType::Bf16, vec![scaled.q_lora_rank]),
                    "kv_a_layernorm.weight" => (DType::Bf16, vec![scaled.kv_lora_rank]),
                    "kv_a_proj_with_mqa.weight" => (DType::Bf16, vec![scaled.kv_lora_rank + scaled.qk_rope_dim, scaled.hidden]),
                    "q_b_proj.weight" => (DType::Bf16, vec![scaled.heads * (scaled.qk_nope_dim + scaled.qk_rope_dim), scaled.q_lora_rank]),
                    "kv_b_proj.weight" => (DType::Bf16, vec![scaled.heads * (scaled.qk_nope_dim + scaled.v_head_dim), scaled.kv_lora_rank]),
                    _ => anyhow::bail!("unexpected attention tensor {name}"),
                }
            } else if name.ends_with("routed_expert_down_proj.weight") { (DType::Bf16, vec![scaled.latent, scaled.hidden]) }
            else if name.ends_with("routed_expert_up_proj.weight") { (DType::Bf16, vec![scaled.hidden, scaled.latent]) }
            else if name.ends_with("routed_expert_norm.weight") { (DType::Bf16, vec![scaled.latent]) }
            else if name.ends_with("gate.weight") { (DType::Bf16, vec![scaled.experts, scaled.hidden]) }
            else if name.contains(".mlp.down_proj.weight") { (DType::Bf16, vec![scaled.hidden, scaled.dense_intermediate]) }
            else if name.contains(".mlp.") { (DType::Bf16, vec![scaled.dense_intermediate, scaled.hidden]) }
            else if name.ends_with("down_proj.weight") { (DType::Bf16, vec![scaled.hidden, scaled.moe_intermediate * scaled.shared_experts]) }
            else if name.ends_with("gate_proj.weight") || name.ends_with("up_proj.weight") {
                (DType::Bf16, vec![scaled.moe_intermediate * scaled.shared_experts, scaled.hidden])
            } else if name.ends_with("_res_proj.weight") { (DType::Bf16, vec![1, scaled.hidden]) }
            else { (DType::Bf16, vec![scaled.hidden]) };
            let bytes = vec![0u8; shape.iter().product::<usize>() * if dtype == DType::F32 { 4 } else { 2 }];
            Ok(LoadedTensor {
                info: cuteafd_core::TensorInfo { name: name.into(), file: "test".into(), dtype, shape,
                    byte_offset: 0, byte_length: bytes.len() as u64, role: cuteafd_core::TensorRole::Other,
                    layer_id: None, expert_id: None, is_quantization_metadata: false },
                source_path: "test".into(), bytes, elapsed_micros: 0, sha256: String::new(),
            })
        };

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        fixture.configure_memory(&library, 0, 2 << 30)?;
        let device = Device { library: &library, id: 0 };
        let stream = Rc::new(Stream::new(device)?);

        let mut layer_weights = Vec::with_capacity(4);
        for layer in 0..4 {
            let layouts = LayerLayout::ranks_with_core(&scaled, layer, whole, &CoreInventory::default(), 1)?;
            let mut packed = super::super::weights::PackedLayer::ranks_with_core(
                &scaled, layer, whole, &CoreInventory::default(), 1, read_scaled,
            )?;
            let weights = super::super::weights::coordinator_golden_tests::baseline_layer(
                device, &layouts[0], packed.pop().unwrap(),
            )?;
            assert_eq!(weights.attention, AttentionShare::Whole);
            if four_layer.attention[layer] == KimiAttention::Kda {
                let kda = weights.kda()?;
                assert_eq!(kda.a_log.bytes, scaled.kda_heads * 4);
            } else {
                weights.mla()?;
                weights.indexer()?;
            }
            layer_weights.push(weights);
        }

        let kda_bank = super::super::state::KdaLayout::for_ranks(&four_layer, 1, 0, 1, 1)?
            .allocate(device, vec![stream.clone()])?;
        assert_eq!(kda_bank.heads(), 96);
        let mut small_placement = admitted.placement.clone();
        small_placement.pool_tokens = 64;
        let cache_bank = super::super::mla::CacheLayout::for_ranks(
            &four_layer, &small_placement, 0, cuteafd_core::MlaKvLayout::Fp8, 1,
        )?.allocate(device, vec![stream.clone()])?;

        for layer in 0..4 {
            let (has_weights, has_state, has_indexer) = super::super::device::layer_attention_resident(
                &four_layer, layer, 0, &layer_weights[layer], &kda_bank, &cache_bank,
            )?;
            super::super::layers::ResidentAttention::bind(&plan, layer, [Ok((has_weights, has_state, has_indexer))])?;
            if four_layer.attention[layer] == KimiAttention::Mla {
                assert_eq!(has_indexer, Some(true));
            } else {
                assert_eq!(has_indexer, None);
            }
        }

        // Non-owner / absent attention must still fail closed both in kda() and in StateOwners.
        layer_weights[0].attention = AttentionShare::Absent;
        assert!(layer_weights[0].kda().is_err());
        let (has_weights, _, _) = super::super::device::layer_attention_resident(
            &four_layer, 0, 0, &layer_weights[0], &kda_bank, &cache_bank,
        )?;
        assert!(!has_weights);
        assert_eq!(
            super::super::layers::ResidentAttention::bind(&plan, 0, [Ok((has_weights, true, None))])
                .unwrap_err().downcast::<LayerPlanError>().unwrap(),
            LayerPlanError::StateOwners { layer: 0, actual: vec![], expected: vec![0] },
        );
        Ok(())
    }
}

#[cfg(test)]
mod decode_extent_tests {
    use super::*;

    #[test]
    fn declared_decode_extent_matches_native_projection_and_residual() -> Result<()> {
        for capacity in [32usize, 64, 2048] {
            let rows = capacity.min(64);
            let actual = [rows * HIDDEN * 2, rows * 3584 * 2];
            assert_eq!(exchange_recv_bytes(rows)?, actual.into_iter().max().unwrap());
            for verify in [0, 16, 64] {
                assert!(cuteafd_loader_kimi_k3::families::kimi_k3::allocation::graph_rows(verify, capacity)
                    .into_iter().all(|width| width <= rows));
            }
        }
        Ok(())
    }

    #[test]
    fn preflight_validates_only_selected_codebook_sibling_and_faults_invalid_selected_sibling() -> Result<()> {
        let snap_dir = tempfile::tempdir()?;
        cuteafd_loader_kimi_k3::plan::testing::write_kimi_snapshot(snap_dir.path(), false);
        let mcg_checkpoint = cuteafd_loader_plan::plan::files::open_coordinator_with_families(cuteafd_loader_kimi_k3::FAMILIES, snap_dir.path(), false, false)?;

        let pkg_dir = tempfile::tempdir()?;
        let manifest = cuteafd_loader_kimi_k3::plan::testing::write_kimi_installed_inventory(pkg_dir.path(), false);
        let native_lib = pkg_dir.path().join("lib/libcuteafd_native.so");
        let mcg_pkg = pkg_dir.path().join("lib/exl3/exl3-kimik3-k23");
        let mul1_pkg = pkg_dir.path().join("lib/exl3/exl3-kimik3-k23-mul1");

        // Install a stale/corrupt MUL1 sibling next to the valid MCG package: MCG preflight must pass.
        std::fs::create_dir_all(&mul1_pkg)?;
        std::fs::write(
            mul1_pkg.join("manifest.json"),
            r#"{"schema":"cuteafd.exl3-package.v1","geometry":"kimik3","codebook":"mul1","sparkinfer_revision":"0000000000000000000000000000000000000000"}"#,
        )?;
        preflight(&mcg_checkpoint, &manifest, &native_lib)?;

        // Flip checkpoint index markers to MUL1: now the stale MUL1 sibling IS selected and must fault.
        let index_path = snap_dir.path().join("model.safetensors.index.json");
        let raw_index = std::fs::read_to_string(&index_path)?;
        let mul1_snap = tempfile::tempdir()?;
        cuteafd_loader_kimi_k3::plan::testing::write_kimi_snapshot(mul1_snap.path(), false);
        std::fs::write(
            mul1_snap.path().join("model.safetensors.index.json"),
            raw_index.replace(".mcg\"", ".mul1\""),
        )?;
        let mul1_checkpoint = cuteafd_loader_plan::plan::files::open_coordinator_with_families(cuteafd_loader_kimi_k3::FAMILIES, mul1_snap.path(), false, false)?;
        let stale_err = preflight(&mul1_checkpoint, &manifest, &native_lib).unwrap_err().to_string();
        assert!(stale_err.contains("revision mismatch"), "{stale_err}");

        // Missing MUL1 sibling with valid MCG sibling installed must fault with actionable wording.
        std::fs::remove_dir_all(&mul1_pkg)?;
        let missing_err = preflight(&mul1_checkpoint, &manifest, &native_lib).unwrap_err().to_string();
        assert!(missing_err.contains("EXL3 MUL1 routed-expert programs are not exported"), "{missing_err}");

        // Corrupting the selected MCG sibling must still fault MCG preflight.
        std::fs::remove_file(mcg_pkg.join("rtx-tp2/m80/libcuteafd_exl3.so"))?;
        assert!(preflight(&mcg_checkpoint, &manifest, &native_lib).is_err());
        Ok(())
    }

    #[test]
    fn context_live_bucket_gate_preserves_init_error_for_on_and_falls_back_for_auto() -> Result<()> {
        use crate::shared::decode_graph::DecodeGraphBuckets;
        assert!(resolve_context_live_buckets(DecodeGraphBuckets::On, true, Ok(()))?);
        assert!(resolve_context_live_buckets(DecodeGraphBuckets::Auto, true, Ok(()))?);
        assert!(!resolve_context_live_buckets(DecodeGraphBuckets::Off, false, Err(anyhow::anyhow!("rank 1 init failed")))?);
        assert!(!resolve_context_live_buckets(DecodeGraphBuckets::Auto, true, Err(anyhow::anyhow!("rank 1 init failed")))?);
        let err = format!(
            "{:#}",
            resolve_context_live_buckets(
                DecodeGraphBuckets::On,
                true,
                Err(anyhow::anyhow!("rank 1: device_row_copy initialization failed: cudaErrorNoDevice")),
            ).unwrap_err()
        );
        assert!(err.contains("rank 1") && err.contains("cudaErrorNoDevice"), "{err}");
        Ok(())
    }

    #[test]
    fn qualified_kimi_resolves_auto_and_on_with_fail_closed_checks() -> Result<()> {
        use crate::shared::decode_graph::{
            DecodeGraphBuckets, LiveDecodeRequirements, effective_zero_waste_row_buckets,
        };
        assert!(QUALIFIED);
        assert_eq!(effective_mode(DecodeGraphBuckets::Auto, false), DecodeGraphBuckets::Off);
        assert_eq!(effective_mode(DecodeGraphBuckets::Auto, true), DecodeGraphBuckets::Auto);
        assert_eq!(effective_mode(DecodeGraphBuckets::On, false), DecodeGraphBuckets::On);
        assert_eq!(effective_mode(DecodeGraphBuckets::Off, true), DecodeGraphBuckets::Off);

        let buckets_64 = effective_zero_waste_row_buckets(64);
        let ready = || LiveDecodeRequirements::checked(Vec::new(), Vec::new());
        let ok = |_: &[usize]| Ok(());

        let probed = std::cell::Cell::new(false);
        let watch = || {
            probed.set(true);
            ready()
        };
        assert!(!resolve_decode_graph_buckets_mode(
            DecodeGraphBuckets::Auto,
            false,
            true,
            &buckets_64,
            watch,
            ok,
        )?);
        assert!(!probed.get(), "unqualified auto must not probe or capture buckets");
        assert!(!resolve_decode_graph_buckets_mode(
            DecodeGraphBuckets::Off,
            QUALIFIED,
            true,
            &buckets_64,
            ready,
            ok,
        )?);

        assert!(qualified_for(1));
        assert!(qualified_for(64));
        assert!(!qualified_for(65));
        assert!(!qualified_for(128));

        for max_rows in [64usize, 65, 128] {
            let buckets = effective_zero_waste_row_buckets(max_rows);
            let qualified = qualified_for(max_rows);
            assert_eq!(
                effective_mode(DecodeGraphBuckets::Auto, qualified),
                if max_rows <= 64 { DecodeGraphBuckets::Auto } else { DecodeGraphBuckets::Off },
                "decode_rows={max_rows}"
            );
            assert_eq!(effective_mode(DecodeGraphBuckets::On, qualified), DecodeGraphBuckets::On);
            assert_eq!(effective_mode(DecodeGraphBuckets::Off, qualified), DecodeGraphBuckets::Off);

            assert!(resolve_decode_graph_buckets_mode(
                DecodeGraphBuckets::On,
                qualified,
                true,
                &buckets,
                ready,
                ok,
            )?, "explicit On must remain active at decode_rows={max_rows}");
            assert!(!resolve_decode_graph_buckets_mode(
                DecodeGraphBuckets::Off,
                qualified,
                true,
                &buckets,
                ready,
                ok,
            )?, "explicit Off must stay disabled at decode_rows={max_rows}");

            let auto_probed = std::cell::Cell::new(false);
            let watch_auto = || {
                auto_probed.set(true);
                ready()
            };
            let auto_active = resolve_decode_graph_buckets_mode(
                DecodeGraphBuckets::Auto,
                qualified,
                true,
                &buckets,
                watch_auto,
                ok,
            )?;
            assert_eq!(auto_active, max_rows <= 64, "Auto eligibility at decode_rows={max_rows}");
            assert_eq!(auto_probed.get(), max_rows <= 64, "unqualified wide Auto must not probe at decode_rows={max_rows}");
        }

        // Verify both startup resolver calls (effective_mode -> resolve_context_live_buckets and
        // resolve_decode_graph_buckets_mode) agree at decode_rows = 64, 65, and 128.
        for decode_rows in [64usize, 65, 128] {
            let qualified = qualified_for(decode_rows);
            let buckets = effective_zero_waste_row_buckets(decode_rows);
            let auto_mode = effective_mode(DecodeGraphBuckets::Auto, qualified);
            let auto_active = resolve_decode_graph_buckets_mode(
                DecodeGraphBuckets::Auto,
                qualified,
                true,
                &buckets,
                ready,
                ok,
            )?;
            assert_eq!(
                resolve_context_live_buckets(auto_mode, auto_active, Ok(()))?,
                decode_rows <= 64,
                "context live Auto agreement at decode_rows={decode_rows}"
            );
            assert!(!resolve_context_live_buckets(
                auto_mode,
                auto_active,
                Err(anyhow::anyhow!("rank 1 init failed")),
            )?, "Auto must fall back cleanly on context init error at decode_rows={decode_rows}");

            let on_mode = effective_mode(DecodeGraphBuckets::On, qualified);
            let on_active = resolve_decode_graph_buckets_mode(
                DecodeGraphBuckets::On,
                qualified,
                true,
                &buckets,
                ready,
                ok,
            )?;
            assert!(resolve_context_live_buckets(on_mode, on_active, Ok(()))?,
                "explicit On must activate context live at decode_rows={decode_rows}");
            assert!(resolve_context_live_buckets(
                on_mode,
                on_active,
                Err(anyhow::anyhow!("rank 1 init failed")),
            ).is_err(), "explicit On must fail closed on context init error at decode_rows={decode_rows}");

            let off_mode = effective_mode(DecodeGraphBuckets::Off, qualified);
            let off_active = resolve_decode_graph_buckets_mode(
                DecodeGraphBuckets::Off,
                qualified,
                true,
                &buckets,
                ready,
                ok,
            )?;
            assert!(!resolve_context_live_buckets(off_mode, off_active, Ok(()))?,
                "explicit Off must stay disabled at decode_rows={decode_rows}");
        }

        // Structural guard: startup's `load_formats` passes `qualified_for(decode_rows)` to BOTH
        // `effective_mode` and `resolve_decode_graph_buckets_mode` (never raw `QUALIFIED`).
        let source = include_str!("startup.rs");
        let load_block = source
            .split("let active_decode_rows = decode_rows.min(unit);")
            .nth(1)
            .and_then(|s| s.split("let diagnostics =").next())
            .expect("startup bucket resolution block");
        assert!(load_block.contains("let qualified = qualified_for(decode_rows);"), "{load_block}");
        assert!(load_block.contains("effective_mode(options.decode_graph_buckets, qualified)"), "{load_block}");
        assert!(
            load_block.contains("resolve_decode_graph_buckets_mode(\n        options.decode_graph_buckets,\n        qualified,"),
            "{load_block}"
        );
        assert!(!load_block.contains("QUALIFIED"), "startup resolver calls must not bypass qualified_for(decode_rows)");

        let err = resolve_decode_graph_buckets_mode(
            DecodeGraphBuckets::On,
            QUALIFIED,
            false,
            &buckets_64,
            ready,
            ok,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("--decode-graphs true"), "{err}");

        let missing = || LiveDecodeRequirements::checked(Vec::new(), vec!["kimik3_kda_m64_live".into()]);
        assert!(!resolve_decode_graph_buckets_mode(
            DecodeGraphBuckets::Auto,
            QUALIFIED,
            true,
            &buckets_64,
            missing,
            ok,
        )?);
        let err = resolve_decode_graph_buckets_mode(
            DecodeGraphBuckets::On,
            QUALIFIED,
            true,
            &buckets_64,
            missing,
            ok,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("kimik3_kda_m64_live"), "{err}");
        Ok(())
    }
}
