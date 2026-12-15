//! DeepSeek V4 (Flash / Pro) coordinator engine over the exported b12x programs.
mod graph_sites;
pub mod engine;
pub mod live_rows;
pub mod admission;
mod packed_check;
#[cfg(test)]
mod placement_tests;
#[cfg(test)]
mod row_invariance_tests;
pub use crate::shared::experts::exl3::local;
pub mod metadata;
pub mod pool;
pub mod prefix;
pub mod serve;
pub mod weights;

use anyhow::{ensure, Context, Result};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_deepseek::families::deepseek_v4::DeepseekV4Config;
use crate::shared::spark_intake::SparkLink;
use cuteafd_transport::TcpTransportConfig;
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// What every DeepSeek V4 command needs to stand up the engine.
#[derive(Debug, Clone, clap::Args)]
pub struct EngineArgs {
    /// Shared MLA QK/PV operand precision, independent of KV storage.
    #[arg(long, default_value = "bf16")]
    pub attention_precision: cuteafd_core::attention::AttentionPrecision,
    /// Bounded decode/verify CUDA graph replay; false runs decode eagerly and charges no reserve.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub decode_graphs: bool,
    /// Zero-waste `*d_live_rows` bucketed decode segments (shared switch, #300): `on` captures
    /// them and fails closed when a `*_live` program or symbol is missing; `auto` (DeepSeek V4
    /// is qualified, #317) does the same but keeps exact-row graphs when anything is missing;
    /// `off` forces exact-row graphs.
    #[arg(long, value_enum, default_value_t = crate::shared::decode_graph::DecodeGraphBuckets::Auto)]
    pub decode_graph_buckets: crate::shared::decode_graph::DecodeGraphBuckets,
    /// Count executed backbone expert routes by phase (disable with =false).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set, num_args = 0..=1,
        default_missing_value = "true", require_equals = true)]
    pub expert_usage: bool,
    #[arg(skip)]
    pub expert_usage_reader: cuteafd_core::expert_usage::Reader,
    /// Checkpoint snapshot directory.
    #[arg(long)]
    pub snapshot: PathBuf,
    /// Spark expert ranks in TP order, comma-separated HOST:PORT.
    #[arg(long, default_value = "")]
    pub peers: String,
    #[arg(long, env = "CUTEAFD_NATIVE_LIB")]
    pub native_lib: PathBuf,
    /// dsv4_programs.json written by the exporter next to the library.
    #[arg(long, default_value = "/opt/cuteafd/share/PROGRAMS.json")]
    pub manifest: PathBuf,
    /// Longest sequence; 0 selects checkpoint full, bounded by compiled support.
    #[arg(skip)]
    pub max_context: usize,
    #[arg(long, default_value_t = 0)]
    pub device: i32,
    /// Split every backbone layer's attention heads (w_q rows, sinks, wo
    /// groups) and shared expert over --device and this second GPU; mHC, the
    /// latent projection, compressors, indexer and caches are replicated, the
    /// partial sums meet over peer memory. Routers are replicated; head and
    /// drafter stay on --device. Routed-expert TP2 halves fill both GPUs after
    /// reserving their KV pools.
    #[arg(long)]
    pub split_device: Option<i32>,
    /// Optional expert-input quantizer SM ceiling (default: this device's SM count).
    #[arg(long)]
    pub sms: Option<usize>,
    /// Rows per prefill unit; defaults to the shared topology's wave shape.
    #[arg(long)]
    pub prefill_rows: Option<usize>,
    /// Independently outstanding units; defaults to one locally, two below six Sparks, three otherwise.
    #[arg(long)]
    pub prefill_waves: Option<usize>,
    /// Maximum decode/verify batch rows (`auto` = 64, or explicit `1..=128`).
    #[arg(long, default_value = "auto")]
    pub decode_rows: cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting,
    /// Sequences that can be resident at once (compressor state slots).
    #[arg(long, default_value_t = 8)]
    pub max_sequences: usize,
    /// Total tokens the compressed-cache pools hold across sequences; 0 uses
    /// planner admission from measured free memory before cache allocation.
    #[arg(long, default_value_t = 0)]
    pub pool_tokens: usize,
    /// Routed-expert layers to keep on the coordinator GPUs (from layer 0):
    /// `auto` (the default) reserves the target KV pool first and fills what is
    /// left; `all` fixes every routed-expert layer of the target model, and `N`
    /// fixes exactly N; a fixed onboard leaves the KV pool every remaining byte.
    /// 0 sends every layer to the Sparks.
    #[arg(long, value_parser = parse_onboard)]
    pub rtx_expert_layers: Option<cuteafd_loader_placement::placement::OnboardSetting>,
    /// Removed GPU1 whole-layer placement flag.
    #[arg(long = "peer-expert-ranges", hide = true, value_parser = crate::cli::reject_peer_expert_ranges)]
    pub deprecated_peer_expert_ranges: bool,
    /// Keep the dSpark drafter's stage experts on the coordinator GPU (before
    /// backbone layers) so the engine can draft.
    #[arg(long)]
    pub dspark: bool,
    /// Split dSpark expert stages across the two coordinator GPUs.
    #[arg(long, requires_all = ["dspark", "split_device"], conflicts_with = "skip_routed_experts")]
    pub tp2_dspark_experts: bool,
    /// Benchmarks and token gates only: MoE layers run the shared expert
    /// alone (no Sparks, no local experts; outputs do not match the model).
    #[arg(long, hide = true)]
    pub skip_routed_experts: bool,
    #[command(flatten)]
    pub token_io: crate::shared::token_io::TokenIoArgs,
    /// Attention over the two GPUs: auto (the recorded default, heads), context (the C4
    /// layers' compressed records split by 256-token unit parity with a q/candidate/partial
    /// exchange per C4 layer; C128 and window state stay replicated), or heads.
    #[arg(long, env = "CUTEAFD_ATTENTION_PLACEMENT", default_value = "auto")]
    pub attention_placement: String,
    /// Rows the context split's partial reduction plan is tuned for, fixed at startup: auto
    /// (dSpark's verify width, draft block + 1; one row without a drafter) or 1..=decode rows.
    #[arg(long, env = "CUTEAFD_ATTENTION_PLAN_ROWS", default_value = "auto", value_parser = parse_plan_rows)]
    pub attention_plan_rows: PlanRows,
}

/// `--attention-plan-rows`: `auto` or an explicit row count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PlanRows(pub Option<usize>);

fn parse_plan_rows(text: &str) -> std::result::Result<PlanRows, String> {
    match text {
        "auto" => Ok(PlanRows(None)),
        n => n.parse::<usize>().ok().filter(|&n| n > 0).map(|n| PlanRows(Some(n)))
            .ok_or_else(|| format!("attention plan rows must be auto or a positive integer (got {n:?})")),
    }
}

#[derive(Debug, clap::Args)]
pub struct GoldenArgs {
    #[command(flatten)]
    pub engine: EngineArgs,
    /// Published shared fidelity directory, or tokens.bin/layerNN.bin/logits.bin from golden.py.
    #[arg(long)]
    pub golden: PathBuf,
    /// Compare actual multi-member serving units with singleton logits and all KV/state bytes.
    #[arg(long, conflicts_with_all = ["nll", "prefill", "draft", "verify_rows", "token_check", "resume_at"])]
    pub packed_check: Option<usize>,
    #[arg(long, value_enum)]
    pub prefill_packing: Option<crate::shared::prefill_packing::PackingMode>,
    /// Score every prefill row: mean next-token NLL, top-1 agreement and KL against golden.
    #[arg(long)]
    pub nll: bool,
    /// One window from the published sealed quick subset (default: all eight).
    #[arg(long)]
    pub window: Option<String>,
    /// Save tokens.bin and F32 logits.bin for a reference run: with --nll every prefill row,
    /// with --prefill N only the decode/verify rows (positions N.., tokens.bin from N), so two
    /// runs compare exactly the rows the decode path produced.
    #[arg(long)]
    pub save_logits: Option<PathBuf>,
    /// Compare only the first N layers' streams (all logits still compared).
    #[arg(long)]
    pub layers: Option<usize>,
    /// Prefill only the first N tokens and decode the rest one at a time
    /// (teacher-forced), comparing every decode row with the golden logits.
    #[arg(long)]
    pub prefill: Option<usize>,
    /// Before each decode step, draft with dSpark after the true next token
    /// and report how many drafts match the golden continuation.
    #[arg(long)]
    pub draft: bool,
    /// Teacher-force decode in verify steps of this many rows per step.
    #[arg(long)]
    pub verify_rows: Option<usize>,
    /// Prefill in chunks of this many tokens (continuation compressor).
    #[arg(long)]
    pub chunk: Option<usize>,
    /// Token I/O gate after the golden prompt (--prefill N truncates it),
    /// then stop: the resident embedding table against the shard, device
    /// against host greedy selection over this many decode steps, and device
    /// against host sampling.
    #[arg(long)]
    pub token_check: Option<usize>,
    /// Prefix-cache restore check at each token P (comma separated): prefill the first P tokens
    /// (of --prefill, default P + --resume-span), capture their snapshot (shared units, the
    /// copied tail unit, the window/compressor mark), restore it into a second sequence,
    /// continue both (prefill in --prefill-chunk rows, then --resume-decode greedy steps) and
    /// compare every layer's rows, the logits, the paged rows, the final positional state and
    /// the mark round trip byte for byte (a restore must be exact). Every P runs with every
    /// --prefill-chunk. Needs --max-sequences 3 or more.
    #[arg(long, value_delimiter = ',')]
    pub resume_at: Vec<usize>,
    /// Prefill chunk rows of --resume-at, comma separated (default the engine's prefill rows).
    #[arg(long, value_delimiter = ',')]
    pub prefill_chunk: Vec<usize>,
    /// Tokens prefilled past P by --resume-at without --prefill.
    #[arg(long, default_value_t = 1000)]
    pub resume_span: usize,
    #[arg(long, default_value_t = 4)]
    pub resume_decode: usize,
    /// With --resume-at: prefill the second sequence cold on its own units instead of
    /// restoring it (the floor: what page placement alone changes).
    #[arg(long, hide = true)]
    pub resume_cold: bool,
    /// --resume-at attempts on fresh sequences per case (all must be byte-identical).
    #[arg(long, default_value_t = 1)]
    pub resume_repeat: usize,
    /// --resume-at prefills as serving does (chunks of 512 rows or more split into two lanes,
    /// up to twice the prefill rows per chunk); layer streams are then not compared.
    #[arg(long)]
    pub resume_lanes: bool,
}

/// The V4 decode/verify programs whose exports branch on their live `rows` scalar.
fn exact_row_programs(family: &str, decode_rows: u64) -> Vec<String> {
    let mut names = vec![format!("{family}_expert_input_quant"), format!("{family}_shared_ffn_m{decode_rows}")];
    if decode_rows > 64 {
        names.push(format!("{family}_router_scores_m{decode_rows}"));
        for name in ["compressor_decode_c4", "compressor_decode_c128",
            "compressor_continuation_c4", "compressor_continuation_c128"] {
            names.push(format!("{family}_{name}_m{decode_rows}"));
        }
    } else {
        for name in ["compressor_decode_c4", "compressor_decode_c128",
            "compressor_continuation_c4", "compressor_continuation_c128", "router_scores"] {
            names.push(format!("{family}_{name}"));
        }
    }
    names
}

/// Whether `name` is a wide (`_m128`) decode program kept unloaded on 64-row launches.
pub fn is_wide_decode_program(name: &str) -> bool {
    let base = name.strip_suffix("_live").unwrap_or(name);
    let base = base.strip_suffix("_bf16").unwrap_or(base);
    base.ends_with("_m128")
}

fn parse_onboard(text: &str) -> std::result::Result<cuteafd_loader_placement::placement::OnboardSetting, String> {
    text.parse()
}

#[cfg(test)]
mod prefill_shape_tests {
    use super::*;
    use clap::Parser;
    use cuteafd_loader_placement::{serving_capacity::prefill_waves::PrefillError, serving_capacity::prefill_waves::PrefillLimits, serving_capacity::prefill_waves::PrefillOverrides};

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        engine: EngineArgs,
    }

    #[test]
    fn packed_check_cli_uses_explicit_arithmetic_mode_and_rejects_other_diagnostics() {
        #[derive(Parser)]
        struct Golden { #[command(flatten)] args: GoldenArgs }
        let base = ["v4", "--snapshot", "/missing", "--native-lib", "/missing.so", "--golden", "/golden",
            "--packed-check", "3", "--prefill-packing", "exact"];
        let args = Golden::try_parse_from(base).unwrap().args;
        assert_eq!(args.packed_check, Some(3));
        assert_eq!(args.prefill_packing, Some(crate::shared::prefill_packing::PackingMode::Exact));
        assert!(Golden::try_parse_from(base.into_iter().chain(["--nll"])).is_err());
        let defaults = Golden::try_parse_from(&base[..base.len() - 2]).unwrap().args;
        assert_eq!(defaults.prefill_packing.unwrap_or_default(), crate::shared::prefill_packing::PackingMode::Unrestricted);
    }

    #[test]
    fn skipped_routed_experts_disable_usage_before_admission() {
        for requested in [None, Some(false), Some(true)] {
            for skip in [false, true] {
                let mut argv = vec!["v4", "--snapshot", "/missing", "--native-lib", "/missing.so"];
                if let Some(enabled) = requested {
                    argv.push(if enabled { "--expert-usage" } else { "--expert-usage=false" });
                }
                if skip { argv.push("--skip-routed-experts"); }
                let args = Cli::try_parse_from(argv).unwrap().engine;
                assert_eq!(args.expert_usage, requested.unwrap_or(true));
                let enabled = requested.unwrap_or(true) && !skip;
                assert_eq!(args.expert_usage_enabled().unwrap(), enabled);
                assert_eq!(args.expert_usage_reader.require_enabled().is_ok(), enabled);
                assert_eq!(args.expert_usage_reader.snapshot()["enabled"], false);
            }
        }
    }

    #[test]
    fn runtime_shape_matches_planner_policy_and_preserves_explicit_pins() -> Result<()> {
        let base = Cli::try_parse_from(["v4", "--snapshot", "/missing", "--native-lib", "/missing.so"])?.engine;
        assert_eq!(base.prefill_waves, None);
        for ranks in 0..=8 {
            let mut args = base.clone();
            args.peers = (0..ranks).map(|rank| format!("127.0.0.1:{}", 19000 + rank)).collect::<Vec<_>>().join(",");
            args.skip_routed_experts = ranks == 0;
            let shape = args.prefill_shape(4096, None)?;
            let planned = cuteafd_loader_placement::serving_capacity::prefill_waves::prefill_shape(ranks,
                PrefillLimits { max_waves: if ranks == 0 { 1 } else { cuteafd_loader_placement::serving_capacity::prefill_waves::MAX_WAVES },
                    ..cuteafd_loader_plan::plan::Family::prefill_limits(&cuteafd_loader_deepseek::plan::families::deepseek::DEEPSEEK_V4) },
                PrefillOverrides::default())?;
            assert_eq!(shape, planned);
            assert_eq!((shape.unit_rows, shape.waves, shape.span_rows),
                if ranks == 0 { (4096, 1, 4096) } else { (2752, 3, 8256) });
            args.prefill_rows = Some(2048);
            args.prefill_waves = Some(3);
            if ranks == 0 {
                assert!(matches!(args.prefill_shape(4096, Some(6144)),
                    Err(PrefillError::ExecutorCapacity { max_waves: 1, .. })));
            } else {
                assert_eq!((args.prefill_shape(4096, Some(6144))?.unit_rows,
                    args.prefill_shape(4096, Some(6144))?.waves), (2048, 3));
            }
        }
        let mut args = base;
        args.peers = (0..6).map(|rank| format!("127.0.0.1:{}", 19000 + rank)).collect::<Vec<_>>().join(",");
        args.skip_routed_experts = false;
        args.prefill_rows = Some(4096);
        args.prefill_waves = Some(3);
        assert!(matches!(args.prefill_shape(4096, None), Err(PrefillError::ReserveExceeded { .. })));
        args.prefill_rows = Some(2048);
        args.prefill_waves = Some(4);
        assert_eq!(args.prefill_shape(4096, None)?.waves, 4);
        args.prefill_rows = Some(2752);
        args.prefill_waves = Some(3);
        assert!(matches!(args.prefill_shape(4096, Some(8192)), Err(PrefillError::IntakeSpan { .. })));
        assert!(matches!(args.prefill_shape(2048, None), Err(PrefillError::ExecutorCapacity { .. })));
        Ok(())
    }
}

impl EngineArgs {
    fn expert_usage_enabled(&self) -> Result<bool> {
        self.expert_usage_reader.configure(self.expert_usage, self.skip_routed_experts).map_err(anyhow::Error::msg)
    }

    pub fn resolved_decode_rows(&self, manifest_decode: usize) -> Result<usize> {
        let max = live_rows::WIDE_DECODE_MAX_ROWS;
        match self.decode_rows.as_option() {
            None => Ok(manifest_decode),
            Some(rows) => {
                let rows = rows as usize;
                ensure!((1..=max).contains(&rows),
                    "DeepSeek V4 --decode-rows {rows} outside 1..={max}");
                Ok(rows)
            }
        }
    }

    pub fn program_decode_rows(&self, manifest_decode: usize) -> Result<usize> {
        let verify = self.resolved_decode_rows(manifest_decode)?;
        Ok(if verify > manifest_decode { 128 } else { manifest_decode })
    }

    fn prefill_shape(&self, compiled_rows: u64, span_rows: Option<u64>)
        -> std::result::Result<cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillPlan,
            cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillError> {
        use cuteafd_loader_placement::{serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillLimits, serving_capacity::prefill_waves::PrefillOverrides};
        let ranks = if self.skip_routed_experts { 0 } else {
            self.peers.split(',').filter(|peer| !peer.is_empty()).count()
        };
        let shape = prefill_shape(ranks, PrefillLimits { max_unit_rows: compiled_rows.min(4096),
            max_waves: if ranks == 0 { 1 } else { cuteafd_loader_placement::serving_capacity::prefill_waves::MAX_WAVES }, ..cuteafd_loader_plan::plan::Family::prefill_limits(&cuteafd_loader_deepseek::plan::families::deepseek::DEEPSEEK_V4) },
            PrefillOverrides { unit_rows: self.prefill_rows.map(|rows| rows as u64),
                waves: self.prefill_waves.map(|waves| waves as u64), span_rows,
                reserve_rows: None })?;
        cuteafd_bench::context::ResolvedSettings::prefill(shape).publish();
        Ok(shape)
    }

    /// The resolved `--rtx-expert-layers`. Pool
    /// first uniformly unless an explicit onboard is selected; `all` resolves
    /// to `routed`, the target's routed-expert layer count.
    pub fn onboard(&self, routed: usize) -> cuteafd_loader_placement::placement::Onboard {
        self.rtx_expert_layers.map(|setting| setting.resolve(routed))
            .unwrap_or_else(cuteafd_loader_deepseek::placement::families::deepseek_v4::default_onboard)
    }

    pub fn fixed_onboard(&self) -> bool {
        self.rtx_expert_layers.is_some()
    }
}

/// The engine runs three shapes: every layer head-split under `--split-device` (`heads`), the
/// same with every C4 layer token-split (`context`: all or none of them, C128 and window layers
/// head-split), or every layer whole on GPU0, and no hop but the step-start streams push.
/// Anything else the solver hands it is refused before any cache or expert is allocated.
/// Returns whether the C4 layers run `context`.
fn check_modes(placement: &cuteafd_loader_placement::placement::Placement, split: bool, cfg: &DeepseekV4Config)
    -> Result<bool> {
    use cuteafd_loader_placement::{placement::executor_modes::DEEPSEEK_V4, placement::FfnMode, placement::LayerMode};
    DEEPSEEK_V4.check(placement).map_err(|error| anyhow::anyhow!("DeepSeek V4 placement: {error}"))?;
    let context = split && placement.layers.iter().any(|a| a.mode == LayerMode::ContextSplit);
    ensure!(placement.layers.len() == cfg.n_layers, "DeepSeek V4 placement covers {} of {} layers",
        placement.layers.len(), cfg.n_layers);
    for (layer, (assignment, &ratio)) in placement.layers.iter().zip(&cfg.compress_ratios).enumerate() {
        let engine = match (split, context && ratio == 4) {
            (true, true) => LayerMode::ContextSplit,
            (true, false) => LayerMode::HeadSplit,
            (false, _) => LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner },
        };
        ensure!(assignment.mode == engine, "DeepSeek V4 runs layer {layer} (C{ratio}) as {engine:?}; the placement has {:?}",
            assignment.mode);
    }
    Ok(context)
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}

fn bf16s(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(2).map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16)).collect()
}

fn similarity(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut dot, mut na, mut nb, mut diff) = (0f64, 0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (f64::from(*x), f64::from(*y));
        dot += x * y;
        na += x * x;
        nb += y * y;
        diff += (x - y) * (x - y);
    }
    (dot / (na.sqrt() * nb.sqrt()).max(f64::MIN_POSITIVE), diff.sqrt() / nb.sqrt().max(f64::MIN_POSITIVE))
}

/// The checkpoint's `embed.weight` (BF16 [vocab, dim]).
fn embed_source(catalog: &cuteafd_loader_placement::OfficialV41Catalog, dim: usize) -> Result<crate::shared::token_io::EmbedSource> {
    let tensor = catalog.tensor("embed.weight")?;
    crate::shared::token_io::EmbedSource::new(catalog.snapshot(), &tensor.shard, &tensor.metadata, dim)
}

pub async fn run_golden(args: GoldenArgs) -> Result<()> {
    tokio::task::spawn_blocking(move || golden(args)).await?
}

/// Everything the engine borrows, built on the calling (blocking) thread.
pub struct Loaded {
    pub snapshot: PathBuf,
    pub catalog: cuteafd_loader_placement::OfficialV41Catalog,
    pub library: std::sync::Arc<NativeLibrary>,
    pub cfg: DeepseekV4Config,
    pub family: &'static str,
    pub manifest: serde_json::Value,
}

pub fn load(args: &EngineArgs) -> Result<Loaded> {
    let mut catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(&args.snapshot, cuteafd_loader_deepseek::FAMILIES)?;
    cuteafd_loader_plan::plan::expert_catalog::select_catalog_draft_with_family(&mut catalog, &cuteafd_loader_deepseek::plan::families::deepseek::DEEPSEEK_V4, cuteafd_loader_plan::plan::spec::DraftOwnership::selected("deepseek_v4",
        if args.dspark { "dspark" } else { "off" }))?;
    let geometry = catalog.routed_experts().geometry()?;
    cuteafd_core::set_expert_geometry(geometry).map_err(|g| anyhow::anyhow!("geometry already {g:?}"))?;
    let family = match geometry.family() {
        Some("dsv4f") => "dsv4f",
        Some("dsv4p") => "dsv4p",
        other => anyhow::bail!("not a DeepSeek V4 checkpoint (expert family {other:?})"),
    };
    crate::shared::experts::rtx::native::register_stage_inventory(
        &["dsv4f", "dsv4p"], catalog.routed_experts().draft_stages)?;
    let cfg = DeepseekV4Config::read(&args.snapshot, 1)?;
    cuteafd_bench::context::set_family(cfg.family_id());
    let library = std::sync::Arc::new(unsafe { NativeLibrary::load(&args.native_lib) }?);
    library.cuda_set_device(args.device)?;
    let mut manifest = serde_json::from_str(&std::fs::read_to_string(&args.manifest)
        .with_context(|| format!("reading {}", args.manifest.display()))?)?;
    cuteafd_core::coordinator_programs::select_card_plans(&mut manifest,
        library.sm_count()?.try_into().context("runtime SM count exceeds u32")?)?;
    cuteafd_core::attention::select_sparse_mla_manifest(&mut manifest, args.attention_precision);
    Ok(Loaded { snapshot: args.snapshot.clone(), catalog, library, cfg, family, manifest })
}

/// Builds the engine over `loaded` and hands it, with a Spark transport and a
/// runtime for it, to `body`. `held` is the device memory `body` allocates
/// besides the engine's workspaces (the prefix cache's mark arena): it is kept
/// free of local experts.
pub fn with_engine<T>(
    loaded: &Loaded,
    args: &EngineArgs,
    prefix: Option<&crate::shared::prefix::PrefixArgs>,
    held: impl FnOnce(&engine::Engine<'_>) -> Result<usize>,
    body: impl FnOnce(&engine::Engine<'_>, &mut [SparkLink<'_>], &tokio::runtime::Runtime,
        Option<cuteafd_hostcache::config::Config>) -> Result<T>,
) -> Result<T> {
    let selected = cuteafd_core::coordinator_programs::CoordinatorPrograms {
        family: loaded.family,
        split_family: args.split_device.map(|_| if loaded.family == "dsv4f" { "dsv4f2" } else { "dsv4p2" }),
    };
    let programs = loaded.library.programs()?.with_manifest(&args.manifest)?
        .with_sparse_mla_precision(args.attention_precision, |name| selected.contains(name))?;
    let caps = &loaded.manifest["capacities"];
    let manifest_decode = caps["decode_rows"].as_u64().context("decode_rows")? as usize;
    let verify_rows = args.resolved_decode_rows(manifest_decode)?;
    let decode_rows = args.program_decode_rows(manifest_decode)?;
    let wide_decode = decode_rows > manifest_decode;
    let stream_owner = std::rc::Rc::new(crate::shared::memory::device::Stream::new(
        crate::shared::memory::device::Device { library: &loaded.library, id: args.device })?);
    let stream = stream_owner.raw;
    // The head split's second GPU and its stream (load kernels, then the engine's).
    // A head split needs its share's programs (`dsv4f2` / `dsv4p2`) in this build.
    let share_program = format!("{}2_wo_m{decode_rows}", loaded.family);
    let split_device = match args.split_device {
        Some(device) if programs.spec(&share_program).is_ok() => Some(device),
        Some(device) => {
            tracing::info!(device, "no head-split programs ({share_program}) in this build; serving from --device alone");
            None
        }
        None => None,
    };
    let split_device = crate::shared::peer_split::probed_device(&loaded.library, args.device, split_device)?;
    let split_family = format!("{}2", loaded.family);
    let selected = cuteafd_core::coordinator_programs::CoordinatorPrograms {
        family: loaded.family, split_family: split_device.map(|_| split_family.as_str()),
    };
    selected.validate_v4(caps["prefill_rows"].as_u64().context("prefill_rows")?,
        decode_rows as u64, programs.names())?;
    // Exports that branch on their live rows (skinny GEMV, then tensor cores) must keep one
    // route through every decode/verify width. The rest compile one lowering per capacity;
    // `row_invariance_tests` sweeps them all on a GPU.
    let exact_rows = exact_row_programs(loaded.family, decode_rows as u64);
    crate::shared::decode_graph::require_exact_decode_rows(&programs,
        exact_rows.iter().map(String::as_str), decode_rows)?;
    let started = Instant::now();
    if let Some(device) = split_device {
        ensure!(device != args.device, "--split-device must differ from --device");
        loaded.library.cuda_enable_peer(device)?;
        crate::shared::peer_split::on_device(&loaded.library, device,
            || loaded.library.cuda_enable_peer(args.device))?;
    }
    // One inventory sample per GPU around the family's own program modules
    // (placement PR 2): the context and module bytes the planner charges as
    // `ArchContext` + `ProgramSet`.
    let devices: Vec<i32> = std::iter::once(args.device).chain(split_device).collect();
    let inventory = crate::shared::inventory::RuntimeInventory::measure(&loaded.library, &devices, crate::shared::inventory::InventoryPhase::PreWeight, |_| {
        let (loaded_count, skipped) = programs.load_matching(|name| {
            selected.contains(name) && (wide_decode || !is_wide_decode_program(name))
        })?;
        tracing::info!(loaded = loaded_count, skipped, elapsed_ms = started.elapsed().as_millis() as u64,
            "DeepSeek V4 programs loaded");
        Ok(())
    })?;
    let peer_stream_owner = match split_device {
        Some(device) => Some((device, std::rc::Rc::new(crate::shared::memory::device::Stream::new(
            crate::shared::memory::device::Device { library: &loaded.library, id: device })?))),
        None => None,
    };
    let peer_stream = peer_stream_owner.as_ref().map(|(device, owner)| (*device, owner.raw));
    let mut max_context = crate::shared::context::checkpoint_context(
        &args.snapshot, &args.manifest, "deepseek_v4", args.max_context)?;
    let prefill_kernel_rows = caps["prefill_rows"].as_u64().context("prefill_rows")? as usize;
    let span_rows = std::env::var("CUTEAFD_PREFILL_SPAN_ROWS").ok()
        .map(|value| value.parse::<u64>().context("CUTEAFD_PREFILL_SPAN_ROWS must be an integer")).transpose()?;
    let prefill = args.prefill_shape(prefill_kernel_rows as u64, span_rows)?;
    let prefill_rows = usize::try_from(prefill.unit_rows)?;
    let spark_backend = cuteafd_loader_plan::plan::spark_executions::SparkBackend::for_catalog(&loaded.catalog)?;
    let spark_decode_rows = spark_backend.decode_handoff_rows(u32::try_from(decode_rows)?) as usize;
    let skip = args.skip_routed_experts;
    let peers = args.peers.split(',').filter(|p| !p.is_empty()).map(str::parse)
        .collect::<std::result::Result<Vec<std::net::SocketAddr>, _>>()?;
    if skip {
        tracing::warn!("--skip-routed-experts: MoE layers run the shared expert alone (outputs do not match the model)");
    } else if !peers.is_empty() {
        ensure!((1..=8).contains(&peers.len()), "DeepSeek V4 Spark transport requires 1..=8 peers, got {}", peers.len());
        loaded.library.v41_compact_reducer()?.require_rank_count(peers.len() as u32)?;
    }
    // Select and freeze owners before the first weight upload. Header-derived
    // uploads are explicit demands, so the owner chooser sees their true costs.
    let placement = {
        use cuteafd_loader_placement::placement::Baseline;
        ensure!(args.max_sequences > 0, "--max-sequences must be positive");
        let devices: Vec<_> = std::iter::once(args.device).chain(split_device).collect();
        // Each GPU's raw pre-weight sample and the code still to load before
        // ready (lazily loaded functions, cuBLAS). The sample's occupancy is
        // charged as the named `context+modules` owner and the remainder as
        // `loaded code`, so neither hides in the free baseline (#1614). A GPU
        // embedding is admitted inside rank 0's target arena, not here.
        let mut pending_code = Vec::with_capacity(devices.len());
        let gpus = devices.iter().enumerate().map(|(rank, &device)| {
            pending_code.push(crate::shared::inventory::pending_code(&loaded.library, device, rank, devices.len() == 2,
                loaded.family, cuteafd_loader_deepseek::placement::families::deepseek_v4::code_experts(&loaded.catalog),
                &cuteafd_loader_placement::placement::ProgramSet::from_manifest(&loaded.manifest,
                    &[loaded.family, &format!("{}2", loaded.family)]))?);
            crate::shared::peer_split::on_device(&loaded.library, device, || {
                let (free, total) = loaded.library.cuda_memory_info()?;
                Ok((total as u64, Baseline::Measured { free_bytes: free as u64 }))
            })
        }).collect::<Result<Vec<_>>>()?;
        // Physical capacity apart from the `--gpu-memory-cap` (`GPU_MEMORY_CAP`).
        let physical = devices.iter().map(|&device| crate::shared::peer_split::on_device(&loaded.library, device,
            || Ok(loaded.library.cuda_allocatable_memory_info()?.1 as u64))).collect::<Result<Vec<_>>>()?;
        inventory.record(loaded.family, &gpus.iter().map(|(_, b)| match b {
            Baseline::Measured { free_bytes } => *free_bytes, Baseline::Planned { .. } => 0 }).collect::<Vec<_>>());
        let cache_stages = if args.dspark && loaded.cfg.dspark_block_size > 0
            && loaded.catalog.tensor("mtp.0.main_proj.weight").is_ok() { 3 } else { 0 };
        let onboard = args.onboard(loaded.catalog.routed_experts().routed_layers());
        let stages = if args.dspark && !args.skip_routed_experts { cache_stages } else { 0 };
        let max_rows = prefill_rows.max(decode_rows);
        let expert_workspace = if args.skip_routed_experts
            || ((stages == 0 || args.tp2_dspark_experts) && (split_device.is_some() || onboard.layers(loaded.cfg.n_layers) == Some(0))) { Some(0) }
            else { local::workspace_bytes(&loaded.library, &args.native_lib, &loaded.catalog,
                max_rows)?.map(|bytes| bytes as u64) };
        let tp2_workspace = if split_device.is_some() && !args.skip_routed_experts
            && (args.tp2_dspark_experts || onboard.layers(loaded.cfg.n_layers) != Some(0)) {
            use crate::shared::experts::rtx::{native::NativeTp2, exl3::Exl3Tp2};
            let measured = if let Some(manifest) = loaded.catalog.exl3() {
                let package = crate::shared::experts::exl3::aot_layout_directory_for(&args.native_lib,
                    manifest.decoder_tiers(), manifest.codebook(), "rtx-tp2");
                Exl3Tp2::workspace_bytes_for(&package, loaded.cfg.dim, max_rows,
                    crate::shared::experts::exl3::execution::Exl3Prefill::A16)
            } else { NativeTp2::workspace_bytes_for(&loaded.library, max_rows) };
            match measured {
                Ok(bytes) => {
                    let planned = cuteafd_loader_deepseek::serving_capacity::deepseek_v4_tp2_workspace(
                        &loaded.catalog, Some(&args.manifest), max_rows as u64)?;
                    ensure!(bytes as u64 == planned,
                        "V4 TP2 workspace differs from planner: runtime {bytes}, planned {planned}");
                    Some([bytes as u64; 2])
                }
                Err(error) => {
                    tracing::warn!(%error, "V4 TP2 expert package unavailable; auto may keep routed layers on Sparks");
                    None
                }
            }
        } else { None };
        let exchange_f32 = engine::ExchangePolicy::from_env()? == engine::ExchangePolicy::F32;
        let inputs = admission::Inputs { sms: inventory.gpus.iter().map(|gpu| gpu.sms).collect(), cfg: &loaded.cfg, catalog: &loaded.catalog, manifest: &loaded.manifest,
            family: loaded.family, gpus, pending_code, weights_resident: false, cache_stages,
            prefill_rows, decode_rows, max_context, prefix,
            expert_workspace, tp2_workspace, exchange_f32, physical,
            host_memory: cuteafd_loader_io::formats::mapped_preload::host_memory()? };
        let facts = admission::inputs(args, &inputs)?;
        // One solve over every device and host owner, before the first allocation.
        let admitted = admission::admit(&facts)
            .map_err(|error| anyhow::anyhow!("DeepSeek V4 admission: {error}"))?;
        {
            use sha2::{Digest, Sha256};
            let hash = |path: &std::path::Path| -> Result<String> {
                let mut file = std::fs::File::open(path)?;
                let mut digest = Sha256::new();
                std::io::copy(&mut file, &mut digest)?;
                Ok(format!("{:x}", digest.finalize()))
            };
            let layout = format!("snapshot/{}; dspark/{}/tp2={}; attention/{}; context/{}; sequences/{}; \
                pool/{}; onboard/{:?}; device/{}{}; host-prefix/{}; replies/{:?}; graph-sparks/{}",
                loaded.snapshot.display(), args.dspark, args.tp2_dspark_experts, args.attention_placement,
                max_context, args.max_sequences, args.pool_tokens, args.rtx_expert_layers, args.device,
                split_device.map(|device| format!("/{device}")).unwrap_or_default(),
                admitted.host_prefix.quota_bytes, cuteafd_core::spark_reply::requested(), peers.len());
            admission::Provenance { layout, native_sha256: hash(&args.native_lib)?,
                programs_sha256: hash(&args.manifest)?, gpus: inventory.gpus.clone(), spark_world: peers.len(),
                onboard_layers: admitted.decisions.onboard_layers.clone(), prefill: admitted.decisions.prefill,
                graph_reserves: admitted.graphs.reserves.clone(),
                graph_bootstraps: admitted.graphs.bootstraps.clone() }.register();
        }
        if !facts.draft.is_empty() {
            crate::shared::draft::report::publish(draft_report(!facts.draft_half.is_empty(), &devices, &admitted.solved)?);
        }
        let (placement, host_prefix, expert_usage, graphs) = (admitted.placement, admitted.host_prefix,
            admitted.expert_usage, admitted.graphs);
        check_modes(&placement, split_device.is_some(), &loaded.cfg)?;
        if !skip {
            use cuteafd_loader_placement::{placement::ExpertHome, placement::SparkWorkingSet};
            let working = SparkWorkingSet {
                spark_layers: placement.layers.iter().enumerate().filter_map(|(layer, home)|
                    (home.experts == ExpertHome::Spark).then_some(layer)).collect(),
                rtx_layers: placement.layers.iter().enumerate().filter_map(|(layer, home)|
                    matches!(home.experts, ExpertHome::RtxWhole { .. } | ExpertHome::RtxTp2).then_some(layer)).collect(),
                spark_ranks: peers.len(), prefill_lanes: 1,
            };
            if !peers.is_empty() { crate::shared::placement::SparkAdmission::plan_view(&cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(
                &loaded.snapshot, cuteafd_loader_placement::plan::checkpoint::CoreView::Original)?,
                loaded.catalog.routed_experts().geometry()?, Some(&loaded.catalog), &working,
                peers.len(), admission::spark_model(
                    cuteafd_loader_plan::plan::spark_executions::SparkBackend::for_catalog(&loaded.catalog)?,
                    decode_rows, prefill_rows, prefill.waves as usize)?, None)?.select(&peers)?; }
        }
        let loaded_modes = placement.layers.iter().map(|layer| layer.mode).collect::<Vec<_>>();
        crate::shared::inventory::startup_probe(&loaded.library, &devices, "v4/before-push", Default::default())?;
        let started = Instant::now();
        let operands = cuteafd_loader_deepseek::families::deepseek_v4::resident::resident_operands(
            &loaded.cfg, &loaded_modes, devices.len(), args.dspark,
            loaded.catalog.tensors().iter().map(|t| &t.metadata))?;
        // Allocate exactly the arenas admission charged: the selected modes
        // must slice the same final operands the admitted layouts describe.
        let device_embedding = args.token_io.embed_placement == crate::shared::token_io::EmbedPlacement::Gpu;
        let target_layouts = (0..devices.len()).map(|rank|
            cuteafd_loader_deepseek::families::deepseek_v4::weight_arena::coordinator_arena(&operands, rank, false, device_embedding)?
                .context("V4 target weight arena absent")).collect::<Result<Vec<_>>>()?;
        let draft_layout = cuteafd_loader_deepseek::families::deepseek_v4::weight_arena::coordinator_arena(&operands, 0, true, false)?;
        ensure!(target_layouts == facts.weights.target && draft_layout == facts.weights.draft,
            "V4 selected weight arenas differ from the admitted layouts");
        let target_arenas = devices.iter().zip(target_layouts).map(|(&id, layout)|
            crate::shared::memory::weight_arena::DeviceWeightArena::new(
                crate::shared::memory::device::Device { library: &loaded.library, id }, layout, cuteafd_core::memory_layout::ArenaTag::weights("v4/target")))
            .collect::<Result<Vec<_>>>()?;
        let draft_arena = draft_layout.map(|layout|
            crate::shared::memory::weight_arena::DeviceWeightArena::new(
                crate::shared::memory::device::Device { library: &loaded.library, id: args.device }, layout, cuteafd_core::memory_layout::ArenaTag::drafter_weights("v4/mtp"))).transpose()?;
        let loader = weights::WeightLoader {
            library: &loaded.library, catalog: &loaded.catalog, programs: &programs, family: loaded.family, stream,
            device: args.device, target_arenas: &target_arenas, draft_arena: draft_arena.as_ref(),
            peers: peer_stream.iter().map(|&(device, stream)| crate::shared::peer_split::RankDevice { device, stream })
                .collect(),
        };
        let dense_devices = devices.iter().map(|&id| crate::shared::memory::device::Device {
            library: loaded.library.as_ref(), id }).collect::<Vec<_>>();
        let (embedding, (model, shares)) = crate::shared::experts::rtx::push::load_alone(
            &loaded.snapshot, &dense_devices, || crate::shared::token_io::TokenEmbedding::load_with(&loaded.library,
                embed_source(&loaded.catalog, loaded.cfg.dim)?, args.token_io.embed_placement,
                || { let _memory_scope = cuteafd_ffi::memory_ledger::scope("weights");
                    loader.model_modes(&loaded.cfg, args.dspark, &loaded_modes) },
                |name, bytes| target_arenas[0].view(name, bytes)))?;
        if crate::shared::inventory::startup_probe_enabled() {
            let coordinates = cuteafd_loader_placement::placement::planner::CoordinatorDevices::new(&devices)?;
            let mut census = crate::shared::memory::receipts::Census::default();
            census.owners(embedding.allocation_receipts(coordinates, "v4/embedding")?);
            census.owners(model.allocation_receipts(&shares, coordinates)?);
            census.normalize(cuteafd_loader_placement::placement::planner::PhaseOrder::TARGET_THEN_DRAFT)?;
            crate::shared::inventory::startup_probe(&loaded.library, &devices, "v4/after-dense-push",
                crate::shared::inventory::StartupEvidence { census: Some(&census), ..Default::default() })?;
        }
        tracing::info!(elapsed_ms = started.elapsed().as_millis() as u64, "DeepSeek V4 coordinator weights resident");

        tracing::info!(pool_tokens = placement.pool_tokens, onboard = %onboard, onboard_layers = placement.onboard_layers,
            local_per_gpu = ?placement.expert_ranges, "DeepSeek V4 placement: {}", placement.summary());
        cuteafd_bench::context::set_rtx_expert_layers(placement.onboard_layers);
        cuteafd_bench::context::set_resolved("rtx-expert-ranges", &placement.expert_ranges.iter()
            .map(|r| format!("{}..{}", r.first, r.first + r.layers)).collect::<Vec<_>>().join(","));
        cuteafd_bench::context::set_resolved("pool-tokens", &placement.pool_tokens.to_string());
        cuteafd_bench::context::set_resolved("attention-placement", &placement.attention_summary());
        cuteafd_bench::context::set_resolved("attention-by-kind", &serde_json::to_string(&placement.attention_by_kind)?);
        (placement, host_prefix, expert_usage, graphs, embedding, model, shares)
    };
    let (placement, host_prefix, expert_usage, graphs, embedding, model, mut shares) = placement;
    let context_mode = if check_modes(&placement, split_device.is_some(), &loaded.cfg)? {
        Some(cuteafd_loader_deepseek::placement::families::deepseek_v4::manifest_context(&loaded.manifest, loaded.family,
            loaded.cfg.n_heads, decode_rows as u64)
            .context("context placement without the build's C4 context programs")?)
    } else { None };
    // The solver charged staging over the compiled extent it was given.
    let context_extent = max_context;
    max_context = crate::shared::context::pool_context("deepseek_v4", cuteafd_loader_placement::placement::planner::Context::resolve(max_context as u64,
        (args.max_context > 0).then_some(args.max_context as u64)), usize::try_from(placement.pool_tokens)?)?;
    let shape = pool::PoolShape::new(
        args.max_sequences,
        prefill_rows,
        pool::PoolShape::context_units(pool::PoolShape::units_for(usize::try_from(placement.pool_tokens)?,
            args.max_sequences), context_mode.is_some()),
    );
    let mut engine = engine::Engine::new(engine::EngineParts {
        expert_usage: expert_usage.map(|geometry| (geometry, args.expert_usage_reader.clone())),
        library: &loaded.library,
        programs: &programs,
        cfg: loaded.cfg.clone(),
        weights: model,
        family: loaded.family,
        decode_rows,
        verify_rows,
        spark_decode_rows,
        prefill_rows,
        prefill_kernel_rows,
        prefill_waves: usize::try_from(prefill.waves)?,
        prefill_span_rows: usize::try_from(prefill.span_rows)?,
        c128_width: usize::try_from(cuteafd_loader_deepseek::serving_capacity::compiled_c128_width(&loaded.manifest, loaded.family)?)?,
        max_context,
        stream_owner: std::rc::Rc::clone(&stream_owner),
        sms: args.sms,
        shape,
        embedding,
        skip_routed: skip,
        context: context_mode,
    })?;
    // Startup and inference share retirement: an error must not drop a rank
    // owner while the other rank is waiting for its missing publication.
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
    let mut transports = Vec::new();
    let result = (|| -> Result<T> {
        if let Some((device, ref peer_owner)) = peer_stream_owner {
            engine.attach_peer(device, std::rc::Rc::clone(peer_owner), shares.pop().context("head-split shares")?, engine::PeerParts { shape, tp2: placement.tp2.is_some() })?;
        }
        crate::shared::inventory::startup_probe(&loaded.library, &devices, "v4/after-kv-pool", Default::default())?;
        // The host prefix quota and every pinned table were admitted with the placement.
        let host_config = admission::host_config(prefix, prefix::Dsv4Prefix::layout_of(&engine)?,
            engine.max_context, engine.shape.sequences, host_prefix)?;
        let held = held(&engine)?;
        let _ = held; // Prefix bytes were reserved before placement.
        let started = Instant::now();
        let stages = if args.dspark { engine.weights.dspark.as_ref().map_or(0, |d| d.stages.len()) } else { 0 };
        let max_rows = engine.decode_rows.max(engine.prefill_rows);
        let range = &placement.expert_ranges[0];
        ensure!(split_device.is_none() || range.layers == 0,
            "TP1 backbone layers are forbidden under a head split");
        let layers: Vec<_> = (range.first..range.first + range.layers).collect();
        let local = if skip { None } else { local::LocalExperts::load_pushed(
            crate::shared::memory::device::Device { library: &loaded.library, id: args.device },
            &loaded.snapshot, &args.native_lib, &loaded.catalog, if args.tp2_dspark_experts { 0 } else { stages }, &layers,
            max_rows, usize::try_from(range.peak_bytes)?, stream)? };
        ensure!(local.as_ref().map_or(&[][..], |l| l.layers()) == layers,
            "DeepSeek V4 TP1 allocation differs from admitted placement");
        engine.install_local(local)?;
        if let Some(tp2) = placement.tp2.as_ref().filter(|_| !skip) {
            use crate::shared::experts::rtx::{native::NativeTp2, exl3::Exl3Tp2, RtxExpertLayer};
            use crate::shared::memory::device::Device;
            let devices = [Device { library: &loaded.library, id: args.device },
                Device { library: &loaded.library, id: split_device.context("TP2 needs a head split")? }];
            let layers: Vec<_> = (tp2.first..tp2.first + tp2.layers)
                .chain(loaded.cfg.n_layers..loaded.cfg.n_layers + if args.tp2_dspark_experts { stages } else { 0 }).collect();
            let budgets = [usize::try_from(tp2.peak_bytes[0])?, usize::try_from(tp2.peak_bytes[1])?];
            use crate::shared::experts::rtx::{dense::DenseArena,
                push::{CoordinatorExperts, CoordinatorPush, PushPolicy}, RtxSelectionPolicy};
            let policy = PushPolicy::for_snapshot(&loaded.snapshot)?;
            let push = policy.plan(|| CoordinatorPush::prepare_alone(&loaded.snapshot, Some(&loaded.catalog), 2,
                Some(CoordinatorExperts::Tp2 { layers: layers.clone(), budgets: budgets.to_vec() })))?;
            let pushed = if let Some(push) = push {
                let (pushed, ()) = push.receive_with::<DenseArena<'_>, _>(devices.to_vec(), Some(&loaded.catalog), 0, None, || ());
                policy.committed(pushed)?
            } else { None };
            let ranks: [Box<dyn RtxExpertLayer>; 2] = if let Some(manifest) = loaded.catalog.exl3() {
                let package = crate::shared::experts::exl3::aot_layout_directory_for(&args.native_lib,
                    manifest.decoder_tiers(), manifest.codebook(), "rtx-tp2");
                if let Some(pushed) = pushed {
                    let weights = pushed.into_iter().map(|w| w.exl3()).collect::<Result<Vec<_>>>()?;
                    let weights = weights.try_into().map_err(|_| anyhow::anyhow!("TP2 pushed rank count differs"))?;
                    let owners = Exl3Tp2::pushed_pair_weights(devices, &loaded.catalog,
                        cuteafd_core::expert_geometry(), [&package; 2], layers.clone(), max_rows, budgets,
                        RtxSelectionPolicy::CanonicalDecode, crate::shared::experts::exl3::execution::Exl3Prefill::A16, weights)?;
                    [Box::new(owners[0].execution()?), Box::new(owners[1].execution()?)]
                } else {
                    Exl3Tp2::load_pair(devices, &loaded.catalog, &package, layers.clone(), max_rows, budgets)?
                        .map(|rank| Box::new(rank) as Box<dyn RtxExpertLayer>)
                }
            } else if let Some(pushed) = pushed {
                let weights = pushed.into_iter().map(|w| w.native()).collect::<Result<Vec<_>>>()?;
                let weights = weights.try_into().map_err(|_| anyhow::anyhow!("TP2 pushed rank count differs"))?;
                let owners = NativeTp2::pushed_pair_weights(devices, &loaded.catalog, layers.clone(), max_rows, budgets,
                    RtxSelectionPolicy::CanonicalDecode, crate::shared::experts::rtx::native::NativeOutputPolicy::TokenSums, weights)?;
                [Box::new(owners[0].execution()?), Box::new(owners[1].execution()?)]
            } else {
                NativeTp2::load_pair(devices, &loaded.catalog, layers.clone(), max_rows, budgets)?
                    .map(|rank| Box::new(rank) as Box<dyn RtxExpertLayer>)
            };
            ensure!(ranks.iter().all(|r| r.layers() == layers), "TP2 loaded layers differ from admitted placement");
            engine.install_tp2(ranks)?;
        }
        crate::shared::inventory::startup_probe(&loaded.library, &devices, "v4/after-expert-push", Default::default())?;
        // The auto reduction plan uses draft_block(), which is nonzero only after
        // the drafter's local stage experts are installed. Freeze it before capture.
        if context_mode.is_some() {
            engine.attach_context(context_extent, &loaded.manifest, args.attention_plan_rows.0)?;
        } else {
            cuteafd_bench::context::set_resolved("attention-plan-rows", "unused (heads)");
        }
        tracing::info!(tp1 = ?placement.expert_ranges, tp2 = ?placement.tp2,
            elapsed_ms = started.elapsed().as_millis() as u64, "DeepSeek V4 expert layers resident on coordinator GPUs");
        // Declare rank ownership once for every transport and device lane.
        let spark_world = (!peers.is_empty()).then(|| cuteafd_transport::expert::SparkWorld::canonical(peers.len())).transpose()?;
        // Decode graphs retain fixed reply pointers; prefill alone rotates N
        // FIFO return slots on its separate connection set.
        let remote_experts = !skip && placement.layers.iter().any(|layer|
            layer.experts == cuteafd_loader_placement::placement::ExpertHome::Spark);
        if remote_experts {
            let mut decode_link = SparkLink::new(&loaded.library,
                spark_world.context("Spark transport needs a declared world")?, &peers, engine.spark_decode_rows as u32,
                TcpTransportConfig { timing: cuteafd_transport::protocol_v2_timing_from_env(), timeout: Duration::from_secs(120), max_frame_bytes: 64 << 20 },
                loaded.cfg.dim * 2)?;
            decode_link.enable_terminal_ownership(loaded.library.clone())?;
            transports.push(decode_link);
            let mut prefill_link = SparkLink::new_waves(&loaded.library,
                spark_world.context("Spark transport needs a declared world")?, &peers, engine.prefill_rows.max(engine.spark_decode_rows) as u32,
                TcpTransportConfig { timing: cuteafd_transport::protocol_v2_timing_from_env(), timeout: Duration::from_secs(120), max_frame_bytes: 64 << 20 },
                loaded.cfg.dim * 2, engine.prefill_waves, engine.prefill_rows as u32)?;
            prefill_link.enable_terminal_ownership(loaded.library.clone())?;
            transports.push(prefill_link);
        }
        for (index, transport) in transports.iter_mut().enumerate() {
            let rows = if index == 0 { engine.spark_decode_rows } else { engine.prefill_rows };
            transport.bootstrap(&engine.session_shape(rows)?)?;
        }
        crate::shared::memory_report::release_load_staging(&loaded.library)?;
        let started = Instant::now();
        let identity = if !remote_experts { None } else { Some(cuteafd_transport::worker_selection::WorkerIdentity::from_snapshot(
            &loaded.snapshot, loaded.catalog.routed_experts().geometry()?, spark_world.context("worker identity needs a declared world")?)?) };
        let mut installed = None;
        for (index, transport) in transports.iter_mut().enumerate() {
            let layer = placement.layers.iter().position(|home|
                home.experts == cuteafd_loader_placement::placement::ExpertHome::Spark).context("remote V4 layer")?;
            let rows = if index == 0 { engine.spark_decode_rows } else { engine.prefill_rows };
            let kind = if index == 0 { cuteafd_transport::ExpertV2SourceKind::Decode }
                else { cuteafd_transport::ExpertV2SourceKind::Prefill };
            transport.warm_experts(&engine.session_shape(rows)?, layer, loaded.cfg.n_routed_experts, kind)?;
            let reports = transport.installed_grouping()?;
            for (rank, report) in reports.iter().enumerate() {
                report.validate_for(identity.as_ref().context("Spark worker identity")?, rank,
                    engine.spark_decode_rows, engine.local_layers()..loaded.cfg.n_layers)?;
            }
            if let Some(previous) = &installed {
                ensure!(previous == &reports, "Spark transports report different installed expert packages");
            } else { installed = Some(reports); }
        }
        if remote_experts { tracing::info!(elapsed_ms = started.elapsed().as_millis() as u64, "Spark expert transport warm"); }
        engine.prepare_workspaces()?;
        // One graph arena per rank, charged before KV sizing and captured lazily
        // inside it. A capture the reserve cannot hold runs eagerly.
        // The prewarm shape is the resolved layout (coordinator GPUs x Sparks
        // attached), the same key admission selected, not whether experts are
        // remote: onboarding captures graphs either way.
        let bucketed = engine.configure_decode_buckets(args.decode_graph_buckets, args.decode_graphs)?;
        engine.configure_graph_cache(graphs.attach_reserves(bucketed)?, &graphs.bootstraps, !peers.is_empty())?;
        engine.warm_local_graphs()?;
        engine.check_routes(&mut transports, &runtime)?;
        // The traced verify geometries, after the route check settles the
        // exchange policy its keys bake in and before the first request.
        engine.warm_verify_graphs(&mut transports, &runtime)?;
        engine.enable_graph_cycles(&graphs.reserves)?;
        let (graphs0, graphs1, captures) = engine.graph_inventory();
        tracing::info!(graphs0, graphs1, captures, units = engine.shape.units,
            classes = metadata::c4_width_classes(engine.shape.units).len(), "V4 decode graph inventory");
        let _coverage_session = engine.graph_coverage.session();
        body(&engine, &mut transports, &runtime, host_config)
    })();
    crate::shared::decode_graph::fatal_drain(engine.shutdown_submission(&mut transports), "V4 RTX engine retirement");
    if let Err(error) = &result {
        // Teardown may fail after a device fault and would otherwise hide this.
        tracing::error!("{error:#}");
    }
    // Retire Spark links before freeing `UnitSlot` wire arenas (belt-and-suspenders behind
    // `shutdown_submission`'s `terminal_release` above).
    drop(transports);
    drop(engine);
    std::rc::Rc::into_inner(stream_owner).context("deepseek_v4 lead stream still referenced")?.destroy()?;
    if let Some((_, peer_owner)) = peer_stream_owner {
        std::rc::Rc::into_inner(peer_owner).context("deepseek_v4 peer stream still referenced")?.destroy()?;
    }
    result
}

fn golden(args: GoldenArgs) -> Result<()> {
    let shared = args.golden.join("manifest.json").try_exists()?;
    if args.packed_check.is_some() {
        ensure!(shared && args.window.is_none() && args.save_logits.is_none() && args.layers.is_none(),
            "--packed-check requires a published V4 Flash set without other diagnostics");
    } else if shared {
        ensure!(args.nll && args.save_logits.is_some(), "shared V4 fidelity needs --nll --save-logits DIR");
        ensure!(args.prefill.is_none() && !args.draft && args.verify_rows.is_none()
            && args.token_check.is_none() && args.resume_at.is_empty() && args.layers.is_none()
            && args.packed_check.is_none(),
            "shared V4 fidelity cannot be combined with legacy golden diagnostics");
        let output = args.save_logits.as_deref().unwrap();
        ensure!(!output.try_exists()? && output.parent().is_some_and(std::path::Path::is_dir),
            "V4 fidelity output needs an existing parent and a new directory");
    } else {
        ensure!(args.window.is_none(), "--window needs a published shared fidelity set");
    }
    let started = Instant::now();
    let loaded = load(&args.engine)?;
    let cfg = loaded.cfg.clone();
    let windows = if shared && args.packed_check.is_none() {
        Some(fidelity_windows(&args.golden, loaded.family, args.window.as_deref())?)
    } else { None };
    let packed_reference = if args.packed_check.is_some() {
        ensure!(loaded.family == "dsv4f", "packed reference diagnostic supports V4 Flash only");
        let (_, _, hash) = fidelity_publication(loaded.family)?;
        ensure!(cuteafd_bench::fidelity_rows::sha256(&args.golden.join("manifest.json"))? == hash,
            "packed reference manifest differs from immutable publication");
        let manifest: serde_json::Value = cuteafd_loader_io::read_json_file(&args.golden.join("manifest.json"))?;
        let reference = cuteafd_bench::fidelity_dataset::load(&args.golden, &manifest)?;
        let mut windows = reference.windows;
        windows.sort_by_key(|w| w.tokens.len());
        Some(windows)
    } else { None };
    with_engine(&loaded, &args.engine, None, |_| Ok(0), |engine, transports, runtime, _host_config| {
        let before = engine.graph_capture_counts();
        println!("golden ready: {:.3} s | graph captures {} | TP2 expert graph captures {}",
            started.elapsed().as_secs_f64(), before.0, before.1);
        let mode = args.prefill_packing.unwrap_or_default();
        engine.configure_packing(mode, transports)?;
        let result = if let Some(members) = args.packed_check {
            let windows = packed_reference.as_ref().context("packed reference")?;
            packed_check::run(engine, transports, runtime, windows, members, mode)
        } else if let Some(windows) = &windows {
            score_fidelity(&args, engine, transports, runtime, windows)
        } else { match args.token_check {
            Some(steps) => token_check(&args, &loaded, engine, transports, runtime, steps),
            None if !args.resume_at.is_empty() => resume(&args, engine, transports, runtime),
            None if args.nll => nll_run(&args, &cfg, engine, transports, runtime),
            None => golden_run(&args, &cfg, engine, transports, runtime),
        } };
        let after = engine.graph_capture_counts();
        println!("golden post-ready captures: all {} | TP2 experts {}", after.0 - before.0, after.1 - before.1);
        for setting in cuteafd_bench::context::get().settings.into_iter().filter(|s| s.name.starts_with("route-")) {
            println!("golden {}: {}", setting.name, setting.value.unwrap_or_default());
        }
        result
    })
}

fn fidelity_publication(family: &str) -> Result<(&'static str, &'static str, &'static str)> {
    use cuteafd_bench::fidelity_dataset;
    Ok(match family {
        "dsv4f" => (fidelity_dataset::V4FLASH_CONFIG, fidelity_dataset::V4FLASH_REVISION,
            "0566bf91385805a7ab98f850e066c173b467db8bdf574240edee854290d33100"),
        "dsv4p" => (fidelity_dataset::V4PRO_CONFIG, fidelity_dataset::V4PRO_REVISION,
            "7b4fd7b51670ff03fbfab6a21b72d999163ddee9bd3eec34c89f1d6c2f83488f"),
        _ => anyhow::bail!("no shared V4 fidelity publication for {family}"),
    })
}

fn fidelity_windows(root: &std::path::Path, family: &str, selected: Option<&str>)
    -> Result<Vec<cuteafd_bench::reference::Window>> {
    use cuteafd_bench::fidelity_dataset;
    use sha2::{Digest, Sha256};
    let (config, _, hash) = fidelity_publication(family)?;
    let bytes = std::fs::read(root.join("manifest.json"))?;
    ensure!(format!("{:x}", Sha256::digest(&bytes)) == hash,
        "V4 fidelity manifest differs from immutable publication");
    let manifest: serde_json::Value = serde_json::from_slice(&bytes)?;
    ensure!(manifest["config"] == config && manifest["vocab"] == 129280,
        "V4 fidelity config/vocabulary differs");
    let reference = fidelity_dataset::load(root, &manifest)?;
    let mut windows = fidelity_dataset::quick_windows(&reference)?;
    if let Some(id) = selected {
        windows.retain(|window| window.id == id);
        ensure!(windows.len() == 1, "V4 fidelity window must belong to the sealed quick subset");
    }
    ensure!(windows.iter().all(|window| window.media.is_empty() && window.tokens.len() <= 16384
        && window.score_from > 0 && window.score_from < window.tokens.len()),
        "V4 fidelity requires text-only bounded causal windows");
    Ok(windows)
}

fn fidelity_chunks(tokens: usize, capacity: usize) -> Result<Vec<std::ops::Range<usize>>> {
    ensure!((2..=16384).contains(&tokens) && capacity > 0, "V4 fidelity causal window/chunk extent differs");
    let count = tokens - 1;
    Ok((0..count).step_by(capacity).map(|first| first..(first + capacity).min(count)).collect())
}

fn score_fidelity(args: &GoldenArgs, engine: &engine::Engine<'_>, transports: &mut [SparkLink<'_>],
    runtime: &tokio::runtime::Runtime, windows: &[cuteafd_bench::reference::Window]) -> Result<()> {
    use cuteafd_api::openai::probe::{Probe, ProbeSpec};
    use cuteafd_bench::{fidelity_rows, reference::Fidelity};
    let (config, revision, hash) = fidelity_publication(engine.family)?;
    ensure!(engine.weights.layers.len() == engine.cfg.n_layers && engine.cfg.vocab_size == 129280
        && !args.engine.skip_routed_experts, "V4 fidelity needs every target layer, routed experts and published vocabulary");
    let root = args.save_logits.as_deref().context("shared V4 fidelity requires --save-logits")?;
    std::fs::create_dir(root).context("V4 fidelity output must be a new directory with an existing parent")?;
    let chunk_rows = args.chunk.unwrap_or(engine.prefill_capacity()).min(engine.prefill_capacity());
    ensure!(chunk_rows > 0, "V4 fidelity chunk must be positive");
    let provenance = serde_json::json!({"prefill_rows":engine.prefill_rows,
        "prefill_waves":engine.prefill_waves,"prefill_span_rows":chunk_rows});
    let mut allocator = pool::PoolAllocator::for_engine(engine)?;
    let mut records = Vec::new();
    let vocab = engine.cfg.vocab_size;
    for window in windows {
        let mut placement = allocator.admit(window.tokens.len() - 1)?;
        let dump = root.join(&window.id);
        let probe = Probe::new(ProbeSpec { cold: true, no_speculation: true,
            prompt_ids: Some(window.tokens.clone()), score_from: Some(window.score_from),
            score_positions: Some(window.positions.iter().map(|p| p.pos).collect()), top_k: 32,
            want: window.want(), dump_rows: Some(dump.clone()), ..Default::default() });
        probe.admitted("deepseek_v4", &window.tokens, 0);
        probe.selected_score_path("prefill");
        probe.provenance(provenance.clone());
        let consumer = Some(probe.clone());
        for chunk in fidelity_chunks(window.tokens.len(), chunk_rows)? {
            let first_scored = chunk.start.max(window.score_from - 1).min(chunk.end);
            let wanted = chunk.end - first_scored;
            engine.prefill_streamed_scoring(&mut placement, &window.tokens[chunk.clone()], transports,
                crate::shared::probe::ScoringRows { consumer: &consumer, position: chunk.start + 1 })?;
            if wanted > 0 { probe.scored_prefill_chunk(first_scored + 1, wanted); }
        }
        let record = probe.record();
        ensure!(record.error.is_none(), "V4 fidelity row dump failed: {:?}", record.error);
        let mut score = window.score(&record.rows);
        ensure!(score.missing == 0 && score.non_finite == 0 && score.records.len() == window.positions.len(),
            "V4 fidelity did not cover every finite scored row");
        fidelity_rows::score_compact(vocab, window, &dump, &mut score)?;
        println!("V4 window {}: rows={} top-1={:.4}% mean NLL={:.8} mean KL(top1024+tail)={:.8}",
            window.id, score.positions, score.top1 * 100.0, score.nll, score.kl);
        let file = std::fs::OpenOptions::new().write(true).create_new(true).open(root.join(format!("{}.json", window.id)))?;
        serde_json::to_writer(file, &serde_json::json!({"probe":record,"score":score}))?;
        records.extend(score.records);
        engine.drain_state()?;
        allocator.release(placement);
    }
    let score = Fidelity::from_records(records);
    println!("V4 prefill logits: rows={} top-1 agreement {:.4}% | mean NLL engine {:.8} | mean KL(top1024+tail) {:.8}",
        score.positions, score.top1 * 100.0, score.nll, score.kl);
    let file = std::fs::OpenOptions::new().write(true).create_new(true).open(root.join("fidelity.json"))?;
    serde_json::to_writer(file, &serde_json::json!({"schema":"cuteafd.deepseek_v4.golden/1",
        "reference_config":config,"reference_revision":revision,"reference_manifest_sha256":hash,
        "path_shape":"prefill-shaped","kl_kind":"top1024+tail","provenance":provenance,"score":score}))?;
    Ok(())
}

/// `--nll` scores the complete prompt with prefill-shaped kernels, never decode fallbacks.
fn nll_run(args: &GoldenArgs, cfg: &DeepseekV4Config, engine: &engine::Engine<'_>,
    transports: &mut [SparkLink<'_>], runtime: &tokio::runtime::Runtime) -> Result<()> {
    use std::hash::{Hash, Hasher};
    let bytes = std::fs::read(args.golden.join("tokens.bin"))?;
    ensure!(bytes.len() % 4 == 0, "tokens.bin must contain U32 tokens");
    let tokens: Vec<u32> = bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let vocab = cfg.vocab_size;
    ensure!(tokens.len() >= 2 && tokens.iter().all(|&t| (t as usize) < vocab), "invalid golden tokens");
    use std::io::Write;
    let golden = crate::shared::golden_scores::ReferenceRows::open(
        &args.golden.join("logits.bin"), tokens.len(), vocab, true)?;
    let mut output = args.save_logits.as_ref().map(|dir| -> Result<_> {
        std::fs::create_dir_all(dir)?;
        std::fs::write(dir.join("tokens.bin"), &bytes)?;
        Ok(std::io::BufWriter::new(std::fs::File::create(dir.join("logits.bin"))?))
    }).transpose()?;
    let mut raw = std::env::var_os("CUTEAFD_DUMP_PREFILL_LOGITS").map(|path|
        std::fs::File::create(path).map(std::io::BufWriter::new)).transpose()?;
    let mut metrics = crate::shared::golden_scores::RowMetrics::default();
    let mut digest = std::collections::hash_map::DefaultHasher::new();
    let consumer = crate::shared::probe::CallbackRows::new(|position: usize, values: &[f32]| {
        let row = position.checked_sub(1).context("V4 golden zero score position")?;
        ensure!(row == metrics.rows && values.len() == vocab, "V4 golden logits row order/shape differs");
        let reference = golden.as_ref().map(|r| r.row(row)).transpose()?;
        metrics.push(values, reference.as_deref(), tokens.get(row + 1).copied())?;
        values.iter().for_each(|v| v.to_bits().hash(&mut digest));
        for writer in [&mut output, &mut raw].into_iter().flatten() {
            for value in values { writer.write_all(&value.to_le_bytes())?; }
        }
        Ok(())
    });
    let mut allocator = pool::PoolAllocator::for_engine(engine)?;
    let mut placement = allocator.admit(tokens.len())?;
    let chunk = args.chunk.unwrap_or(engine.prefill_capacity()).min(engine.prefill_capacity());
    ensure!(chunk > 0, "prefill chunk must be positive");
    let started = Instant::now();
    for (index, part) in tokens.chunks(chunk).enumerate() {
        engine.prefill_streamed_scoring(&mut placement, part, transports,
            crate::shared::probe::ScoringRows { consumer: &consumer, position: index * chunk + 1 })?;
    }
    drop(consumer);
    allocator.release(placement);
    let seconds = started.elapsed().as_secs_f64();
    ensure!(metrics.rows == tokens.len(), "V4 golden prefill row coverage differs");
    for writer in [&mut output, &mut raw].into_iter().flatten() { writer.flush()?; }
    let rows = tokens.len();
    if golden.is_some() {
        println!("prefill: {rows} tokens in {seconds:.2} s");
        println!("{}", metrics.context_only_line("prefill"));
    } else {
        println!("prefill logits: {rows} tokens in {seconds:.2} s | mean NLL engine {:.4} | logits digest {:016x}",
            metrics.nll / (rows-1) as f64, digest.finish());
    }
    Ok(())
}

/// `--resume-at P,..`: [`prefix::resume_check`] for every P and every --prefill-chunk.
fn resume(args: &GoldenArgs, engine: &engine::Engine<'_>, transports: &mut [SparkLink<'_>],
    runtime: &tokio::runtime::Runtime) -> Result<()> {
    let tokens: Vec<u32> = std::fs::read(args.golden.join("tokens.bin"))?
        .chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let chunks = if args.prefill_chunk.is_empty() { vec![engine.prefill_rows] } else { args.prefill_chunk.clone() };
    let cases: Vec<prefix::ResumeCase> = chunks.iter().flat_map(|&chunk| args.resume_at.iter().map(move |&at| (at, chunk)))
        .map(|(at, chunk)| prefix::ResumeCase { at, n: args.prefill.unwrap_or(at + args.resume_span).min(tokens.len()),
            chunk })
        .collect();
    let mut runner = prefix::Runner { engine, transports, runtime, lanes: args.resume_lanes };
    let passed = prefix::resume_check(&mut runner, &tokens, &cases, args.resume_decode, args.resume_cold,
        args.resume_repeat)?;
    ensure!(passed, "a restored sequence differs from the straight one (see above)");
    println!("resume check: all {} cases byte-identical", cases.len());
    Ok(())
}

fn golden_run(
    args: &GoldenArgs,
    cfg: &DeepseekV4Config,
    engine: &engine::Engine<'_>,
    transports: &mut [SparkLink<'_>],
    runtime: &tokio::runtime::Runtime,
) -> Result<()> {
    let tokens: Vec<u32> = std::fs::read(args.golden.join("tokens.bin"))?
        .chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let started = Instant::now();
    let compare_layers = args.layers.unwrap_or(cfg.n_layers);
    let prefill = args.prefill.unwrap_or(tokens.len()).min(tokens.len());
    let mut allocator = pool::PoolAllocator::for_engine(engine)?;
    let mut placement = allocator.admit(tokens.len())?;
    let chunk = args.chunk.unwrap_or(engine.prefill_capacity()).min(engine.prefill_capacity());
    ensure!(chunk > 0 && tokens.len() >= 2 && prefill > 0, "invalid golden prefill extent");
    let vocab = cfg.vocab_size;
    let golden = crate::shared::golden_scores::ReferenceRows::open(
        &args.golden.join("logits.bin"), tokens.len(), vocab, false)?.context("golden logits missing")?;
    let mut metrics = crate::shared::golden_scores::RowMetrics::default();
    let mut last = Vec::new();
    let consumer = crate::shared::probe::CallbackRows::new(|position: usize, values: &[f32]| {
        let row = position.checked_sub(1).context("V4 golden zero score position")?;
        ensure!(row == metrics.rows && values.len() == vocab, "V4 golden prefill row order/shape differs");
        let reference = golden.row(row)?;
        metrics.push(values, Some(&reference), tokens.get(row + 1).copied())?;
        last = values.to_vec();
        Ok(())
    });
    let mut offset = 0;
    while offset < prefill {
        let end = (offset + chunk).min(prefill);
        let mut compare = |layer: usize, stream: &[u8]| -> Result<()> {
            if layer < compare_layers {
                let golden = std::fs::read(args.golden.join(format!("layer{layer:02}.bin")))?;
                ensure!(golden.len() == stream.len(), "golden layer {layer} has {} bytes, engine {}", golden.len(), stream.len());
                let (cosine, rel) = similarity(&bf16s(stream), &bf16s(&golden));
                println!("layer {layer:2}: cosine {cosine:.6} rel_l2 {rel:.3e}");
            }
            Ok(())
        };
        // Per-layer streams are compared only for a whole-prompt prefill.
        let whole = offset == 0 && end == tokens.len() && compare_layers > 0;
        engine.prefill_consumer(&mut placement, &tokens[offset..end], transports,
            if whole { Some(&mut compare) } else { None },
            crate::shared::probe::ScoringRows { consumer: &consumer, position: offset + 1 })?;
        offset = end;
    }
    drop(consumer);
    ensure!(metrics.rows == prefill, "V4 golden prefill row coverage differs");
    let mut logits = Vec::new();
    let prefill_elapsed = started.elapsed();
    println!("prefill host phases: {}", engine.profile.borrow().report());
    *engine.profile.borrow_mut() = engine::Profile::default();
    let decode_started = Instant::now();
    let mut position = prefill;
    let (mut drafted, mut matched, mut draft_steps) = (0usize, vec![0usize; engine.draft_block() + 1], 0usize);
    let mut draft_seconds = 0f64;
    while position < tokens.len() {
        if args.draft {
            let block = engine.draft_block();
            let mut inputs = vec![tokens[position]];
            inputs.resize(block, cfg.dspark_noise_token_id as u32);
            let started = Instant::now();
            let drafts = engine.draft(&[engine::DraftRequest { placement: &placement, token: tokens[position] }], &inputs)?;
            draft_seconds += started.elapsed().as_secs_f64();
            let truth = &tokens[(position + 1).min(tokens.len())..(position + 1 + block).min(tokens.len())];
            let accepted = drafts[0].iter().zip(truth).take_while(|(d, t)| d == t).count();
            matched[accepted] += 1;
            drafted += truth.len();
            draft_steps += 1;
        }
        let end = (position + args.verify_rows.unwrap_or(1)).min(tokens.len());
        logits.extend(if args.verify_rows.is_some() {
            engine.verify(&mut [(&mut placement, &tokens[position..end])], transports, runtime)?
        } else {
            engine.decode(&mut [(&mut placement, tokens[position])], transports.first_mut(), runtime)?
        });
        position = end;
    }
    if args.draft && draft_steps > 0 {
        let accepted: usize = matched.iter().enumerate().map(|(n, count)| n * count).sum();
        println!("drafts: {draft_steps} steps, {accepted} of {drafted} drafted tokens accepted as a prefix \
            ({:.2} per step), histogram {matched:?}, {:.2} ms/draft", accepted as f64 / draft_steps as f64,
            draft_seconds * 1e3 / draft_steps as f64);
    }
    let decode_steps = tokens.len() - prefill;
    if decode_steps > 0 {
        println!("decode host phases: {}", engine.profile.borrow().report());
        println!("decode: {decode_steps} steps in {:.2} s ({:.1} ms/token)", decode_started.elapsed().as_secs_f64(),
            decode_started.elapsed().as_secs_f64() * 1e3 / decode_steps as f64);
    }
    println!("prefill: {prefill} tokens in {:.2} s", prefill_elapsed.as_secs_f64());
    ensure!(logits.len() == decode_steps * vocab, "V4 golden decode row coverage differs");
    let argmax = |row: &[f32]| row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap();
    for (row, ours) in logits.chunks_exact(vocab).enumerate() {
        let row = prefill + row;
        let reference = golden.row(row)?;
        metrics.push(ours, Some(&reference), tokens.get(row + 1).copied())?;
        last = ours.to_vec();
    }
    let (agree, next_ok, golden_next_ok) = (metrics.agree, metrics.next_ok, metrics.reference_next);
    let t = tokens.len();
    let (cosine, rel) = similarity(&last, &golden.row(t - 1)?);
    println!(
        "logits: top-1 agreement {:.1}% | next-token accuracy engine {:.1}% golden {:.1}% | last row cosine {cosine:.6} rel_l2 {rel:.3e}",
        100.0 * agree as f64 / t as f64,
        100.0 * next_ok as f64 / (t - 1) as f64,
        100.0 * golden_next_ok as f64 / (t - 1) as f64,
    );
    if decode_steps > 0 {
        let (mut decode_agree, mut worst) = (0usize, 1f64);
        for row in prefill..t {
            let reference = golden.row(row)?;
            let (ours, theirs) = (&logits[(row - prefill) * vocab..][..vocab], reference.as_slice());
            decode_agree += usize::from(argmax(ours) == argmax(theirs));
            if argmax(ours) != argmax(theirs) {
                let margin = |l: &[f32]| { let mut v = l.to_vec(); v.sort_by(|a, b| b.total_cmp(a)); v[0] - v[1] };
                println!("decode row {row}: engine {} golden {} (golden top-2 margin {:.3}, cosine {:.6})",
                    argmax(ours), argmax(theirs), margin(theirs), similarity(ours, theirs).0);
            }
            worst = worst.min(similarity(ours, theirs).0);
        }
        // FNV-1a over the decode rows' logits bits: equal digests are byte-identical runs.
        let digest = logits.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| {
            (h ^ u64::from(v.to_bits())).wrapping_mul(0x100_0000_01b3)
        });
        println!("decode rows (context-only, argmax match, no quality verdict): {:.1}% | worst row cosine {worst:.6} | logits digest {digest:016x}",
            100.0 * decode_agree as f64 / decode_steps as f64);
    }
    if let Some(dir) = &args.save_logits {
        ensure!(decode_steps > 0, "--save-logits without --nll saves the decode rows: pass --prefill N");
        std::fs::create_dir_all(dir)?;
        std::fs::write(dir.join("tokens.bin"), tokens[prefill..].iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<_>>())?;
        std::fs::write(dir.join("logits.bin"), logits.iter().flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>())?;
        println!("saved {decode_steps} decode rows (positions {prefill}..{t}) to {}", dir.display());
    }
    Ok(())
}

/// `--token-check N`: prefill the golden prompt, then [`crate::shared::token_io::gate`]
/// over N greedy decode steps.
fn token_check(args: &GoldenArgs, loaded: &Loaded, engine: &engine::Engine<'_>, transports: &mut [SparkLink<'_>],
    runtime: &tokio::runtime::Runtime, steps: usize) -> Result<()> {
    let mut tokens: Vec<u32> = std::fs::read(args.golden.join("tokens.bin"))?
        .chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    if let Some(p) = args.prefill {
        tokens.truncate(p);
    }
    let mut allocator = pool::PoolAllocator::for_engine(engine)?;
    let mut placement = allocator.admit(tokens.len() + steps + 1)?;
    let chunks: Vec<&[u32]> = tokens.chunks(engine.prefill_capacity()).collect();
    let mut last = None;
    for (i, chunk) in chunks.iter().enumerate() {
        last = engine.prefill_device(&mut placement, chunk, transports, runtime, usize::from(i + 1 == chunks.len()))?;
    }
    let last = last.context("prefill produced no logits")?.row_host(&loaded.library, 0)?;
    let first = cuteafd_core::TargetSamplingParams::greedy().select_token(&last, None, 0)? as u32;
    let result = crate::shared::token_io::gate(&loaded.library, &engine.embedding, first, steps, |token| {
        engine.decode_device(&mut [(&mut placement, token)], transports.first_mut(), runtime)
    });
    allocator.release(placement);
    result
}

#[cfg(test)]
mod fidelity_tests {
    use super::*;

    #[test]
    fn published_fidelity_identity_is_family_specific() {
        let (flash, flash_revision, flash_hash) = fidelity_publication("dsv4f").unwrap();
        let (pro, pro_revision, pro_hash) = fidelity_publication("dsv4p").unwrap();
        assert_ne!(flash, pro);
        assert_ne!(flash_revision, pro_revision);
        assert_ne!(flash_hash, pro_hash);
        assert_eq!(flash_hash.len(), 64);
        assert_eq!(pro_hash.len(), 64);
        assert!(fidelity_publication("dsv4f2").is_err());
    }

    #[test]
    fn fidelity_chunks_predict_each_next_token_once_without_final_token_input() -> Result<()> {
        for tokens in [2, 513, 576, 2011, 4610, 11284, 16384] {
            for capacity in [512, 4096, 8192, 16384] {
                let chunks = fidelity_chunks(tokens, capacity)?;
                assert_eq!(chunks.first().unwrap().start, 0);
                assert_eq!(chunks.last().unwrap().end, tokens - 1);
                assert_eq!(chunks.iter().map(|chunk| chunk.len()).sum::<usize>(), tokens - 1);
                assert!(chunks.iter().all(|chunk| !chunk.is_empty() && chunk.len() <= capacity));
                assert!(chunks.windows(2).all(|pair| pair[0].end == pair[1].start));
            }
        }
        assert!(fidelity_chunks(1, 4096).is_err());
        assert!(fidelity_chunks(16385, 4096).is_err());
        assert!(fidelity_chunks(513, 0).is_err());
        Ok(())
    }

    #[test]
    fn common_span_preserves_unit_cuts_at_one_and_two_waves() -> Result<()> {
        use crate::shared::prefill_pipeline::prefill_units;
        // Full spans have an even unit count; tiny tails cannot split below the floor.
        for rows in [4096, 2048, 1024, 512] {
            for span in [8192, 16384, 256] {
                assert_eq!(prefill_units(span, rows, 1, 256)?, prefill_units(span, rows, 2, 256)?);
            }
        }
        for (span, rows) in [(4609, 4096), (4613, 4096), (11283, 2048), (11136, 2048)] {
            assert_eq!(prefill_units(span, rows, 1, 256)?, prefill_units(span, rows, 2, 256)?);
        }
        Ok(())
    }
}

#[cfg(test)]
mod program_selection_tests {
    use cuteafd_core::coordinator_programs::{AttentionReductionPlan, CoordinatorPrograms};

    #[test]
    fn context_plan_is_frozen_after_draft_experts_and_before_capture() {
        let source = include_str!("mod.rs");
        let startup = source.split("let result = (|| -> Result<T> {").nth(1).unwrap()
            .split("body(&engine, &mut transports, &runtime)").next().unwrap();
        let install = startup.find("engine.install_local(local)").unwrap();
        let attach = startup.find("engine.attach_context(").unwrap();
        let capture = startup.find("engine.warm_local_graphs()").unwrap();
        assert!(install < attach && attach < capture,
            "context auto plan must see resident draft experts and precede graph capture");
        assert_eq!(startup.matches("engine.attach_context(").count(), 1);
        let context = include_str!("engine/context.rs");
        assert!(context.contains("let block = self.draft_block();"));
        assert!(context.contains("(block > 0).then_some(block)"));
        let ready = include_str!("engine/dspark.rs");
        assert!(ready.contains("self.local.borrow().as_ref().is_some_and(|l| l.stages() == stages)"));
        assert_eq!(AttentionReductionPlan::new(64, Some(5), None).unwrap().rows(), 6);
        assert_eq!(AttentionReductionPlan::new(64, None, None).unwrap().rows(), 1);
    }

    #[test]
    fn every_v4_dispatch_template_is_selected_and_required_at_startup() {
        let sources = [include_str!("engine.rs"), include_str!("engine/dspark.rs"), include_str!("weights.rs"),
            include_str!("engine/packing.rs"), include_str!("engine/context.rs"), include_str!("engine/tp2.rs")];
        for family in ["dsv4f", "dsv4p"] {
            let split_family = format!("{family}2");
            for split in [false, true] {
                let selected = CoordinatorPrograms { family, split_family: split.then_some(split_family.as_str()) };
                let required = selected.v4_required(4096, 64);
                // These are exactly manifest_context's optional primitives and head ranges.
                // Startup loads them through the same namespace selector as the base set.
                let context_names = ["dsa_candidate_merge", "lse_combine2", "paged_staging_gather_c4",
                    "paged_staging_gather_index", "scored_index_topk_decode_m64",
                    "sparse_mla_partial_h0_s1_m64", "sparse_mla_partial_h32_s1_m64"]
                    .map(|suffix| format!("{family}_{suffix}"));
                let context_manifest = serde_json::json!({"programs": context_names.iter()
                    .map(|name| serde_json::json!({"name": name})).collect::<Vec<_>>()});
                let manifest_context = cuteafd_loader_deepseek::placement::families::deepseek_v4::manifest_context;
                assert!(manifest_context(&context_manifest, family, 64, 64).is_some());
                assert!(context_names.iter().all(|name| selected.contains(name)),
                    "startup load_matching must load every context prerequisite");
                let context_required = required.iter().chain(&context_names).cloned().collect::<Vec<_>>();
                let gather = format!("{family}_paged_staging_gather_c4");
                assert!(context_required.contains(&gather) && !required.contains(&gather));
                let mut incomplete_context = context_manifest.clone();
                incomplete_context["programs"].as_array_mut().unwrap()
                    .retain(|program| program["name"].as_str() != Some(gather.as_str()));
                assert!(manifest_context(&incomplete_context, family, 64, 64).is_none(),
                    "context-enabled startup requires the C4 gather; base startup does not");
                let mut checked = 0;
                for source in sources {
                    for line in source.lines().filter(|line| line.contains("self.run") || line.trim_start().starts_with("gather(\"")) {
                        // Check the literal gather callers as well as ordinary dispatches.
                        let args = line.split("self.run").nth(1).unwrap_or_else(|| line.trim_start().strip_prefix("gather").unwrap());
                        let Some(start) = args.find('"') else {
                            assert!(args.trim() == "_on(0, false, name, pointers, scalars)"
                                || args.trim().starts_with("_on(rank, false, &router,")
                                || args.trim().starts_with("_on(0, false, &router,")
                                || args.trim().starts_with("(&router,")
                                || (line.trim_start().starts_with("let gather = |name: &str, pool: *mut c_void, staging: *mut c_void|")
                                    && args.trim() == "_on(rank, false, name,"),
                                "unrecognized nonliteral dispatch: {line}");
                            continue;
                        };
                        let template = args[start + 1..].split('"').next().unwrap();
                        if template == "router_scores_m{}" {
                            assert!(selected.contains(&format!("{family}_router_scores_m128"))
                                && selected.v4_required(4096, 128).contains(&format!("{family}_router_scores_m128")));
                            checked += 1;
                            continue;
                        }
                        if template.ends_with("_c{ratio}{wide_suffix}") {
                            for ratio in ["4", "128"] {
                                let base = template.replace("{ratio}", ratio).replace("{wide_suffix}", "");
                                let wide = template.replace("{ratio}", ratio).replace("{wide_suffix}", "_m128");
                                assert!(selected.contains(&format!("{family}_{base}"))
                                    && required.contains(&format!("{family}_{base}")));
                                assert!(selected.contains(&format!("{family}_{wide}"))
                                    && selected.v4_required(4096, 128).contains(&format!("{family}_{wide}")));
                            }
                            checked += 1;
                            continue;
                        }
                        for (mode, cap) in [("decode", "64"), ("prefill", "4096")] {
                            if template.contains("_decode_") && mode != "decode" { continue; }
                            for attention in ["win", "c4", "c128"] {
                                for ratio in ["4", "128"] {
                                    for program in ["prefill", "continuation"] {
                                        if template.contains("{}") {
                                            assert!(line.contains("self.kernel_rows(phase)") || line.contains("self.prefill_kernel_rows"),
                                                "unrecognized positional dispatch capacity: {line}");
                                        }
                                        let suffix = template.replace("{cap}", cap).replace("{}", cap).replace("{mode}", mode)
                                            .replace("{attention}", attention).replace("{ratio}", ratio)
                                            .replace("{program}", program);
                                        let name = format!("{family}_{suffix}");
                                        assert!(selected.contains(&name), "unselected dispatch {name}");
                                        let startup_required = if line.trim_start().starts_with("gather(\"") {
                                            &context_required
                                        } else { &required };
                                        assert!(startup_required.contains(&name), "startup misses dispatch {name}");
                                        if split && (args.starts_with("_on(1, true,") || args.starts_with("_on(rank, split,")
                                            || args.starts_with("_on(rank, weights.attention_split,")
                                            || args.starts_with("_on(0, weights.ffn_split,") || args.starts_with("_on(1, weights.ffn_split,")) {
                                            let name = format!("{split_family}_{suffix}");
                                            assert!(selected.contains(&name) && required.contains(&name),
                                                "startup misses split dispatch {name}");
                                        }
                                    }
                                }
                            }
                        }
                        checked += 1;
                    }
                }
                assert!(checked >= 20, "dispatch parser must cover engine and drafter calls");
                for source in sources {
                    for call in source.split("self.programs.program(").skip(1) {
                        if call.starts_with("&resolved, &names)") {
                            // run_on: `{family}_{name}`, or its `_live` twin inside a bucketed
                            // segment, which the startup bucket probe requires (live_rows.rs).
                            assert!(source.contains("let full_name = format!(\"{family}_{name}\");")
                                && source.contains("resolve_live_program(self.programs, &full_name, live)?"));
                            continue;
                        }
                        let template = call.split('"').nth(1).unwrap();
                        if template.contains("block_fp8_scale_prep") {
                            let name = format!("{family}_block_fp8_scale_prep");
                            assert!(selected.contains(&name) && required.contains(&name));
                        } else {
                            assert!(["{}_{name}", "{family}_{name}"].contains(&template),
                                "unrecognized direct program dispatch {template}");
                        }
                    }
                }
                selected.validate_v4(4096, 64, &required).unwrap();
                for missing in &required {
                    let incomplete = required.iter().filter(|name| *name != missing);
                    let error = selected.validate_v4(4096, 64, incomplete).unwrap_err();
                    assert_eq!(&error.0, missing);
                    assert!(error.to_string().contains(missing));
                }
                let required_wide = selected.v4_required(4096, 128);
                assert!(required_wide.contains(&format!("{family}_router_scores_m128")));
                assert!(required_wide.contains(&format!("{family}_producer_m128")));
                assert!(required_wide.contains(&format!("{family}_compressor_decode_c4_m128")));
                assert!(required_wide.contains(&format!("{family}_sparse_mla_decode_c4_m128")));
                if split {
                    assert!(required_wide.contains(&format!("{split_family}_producer_m128")));
                    assert!(required_wide.contains(&format!("{split_family}_wo_m128")));
                    assert!(required_wide.contains(&format!("{split_family}_shared_ffn_m128")));
                    assert!(required_wide.contains(&format!("{split_family}_sparse_mla_decode_c4_m128")));
                }
                selected.validate_v4(4096, 128, &required_wide).unwrap();
            }
        }
    }

    #[test]
    fn decode_rows_resolves_auto_and_explicit_128_and_wide_program_classification() -> anyhow::Result<()> {
        use super::{exact_row_programs, is_wide_decode_program, serve, EngineArgs};
        use clap::Parser;
        #[derive(Parser)]
        struct Cli { #[command(flatten)] engine: EngineArgs }
        let parse = |extra: &[&str]| {
            let mut argv = vec!["v4", "--snapshot", "/missing", "--native-lib", "/missing.so"];
            argv.extend_from_slice(extra);
            Cli::try_parse_from(argv).unwrap().engine
        };
        let mut auto_args = parse(&[]);
        assert_eq!(auto_args.resolved_decode_rows(64)?, 64);
        assert_eq!(serve::resolve_decode_rows(&mut auto_args, None)?, 64);
        for extra in [
            &["--decode-rows", "128", "--dspark", "--max-sequences", "16"][..],
            &["--decode-rows", "128", "--dspark", "--max-sequences", "16", "--split-device", "1"][..],
            &["--decode-rows", "96", "--dspark", "--max-sequences", "16", "--split-device", "1"][..],
        ] {
            let mut args = parse(extra);
            let expected = args.decode_rows.as_option().unwrap();
            assert_eq!(serve::resolve_decode_rows(&mut args, Some(7))?, expected);
            assert_eq!(args.resolved_decode_rows(64)?, expected as usize);
        }
        let mut too_wide = parse(&["--decode-rows", "256", "--dspark", "--max-sequences", "32"]);
        assert!(serve::resolve_decode_rows(&mut too_wide, Some(7)).is_err());
        assert_eq!(exact_row_programs("dsv4f", 64).iter().any(|n| n == "dsv4f_router_scores"), true);
        assert_eq!(exact_row_programs("dsv4f", 128).iter().any(|n| n == "dsv4f_router_scores_m128"), true);
        assert_eq!(exact_row_programs("dsv4f", 128).iter().any(|n| n == "dsv4f_compressor_decode_c4_m128"), true);
        assert!(is_wide_decode_program("dsv4f_producer_m128"));
        assert!(is_wide_decode_program("dsv4f_sparse_mla_decode_c4_m128_bf16_live"));
        assert!(!is_wide_decode_program("dsv4f_producer_m64_live"));
        // V4KvLayout allocates 2 C4 scratch units at DECODE_ROWS=128 (vs 1 at 64) in Context mode.
        let dir = tempfile::tempdir()?;
        cuteafd_loader_deepseek::plan::testing::write_v4_snapshot(dir.path());
        let cfg = cuteafd_loader_deepseek::families::deepseek_v4::DeepseekV4Config::read(dir.path(), 0)?;
        let c4_layers = cfg.compress_ratios.iter().filter(|&&r| r == 4).count();
        let kv64 = cuteafd_loader_deepseek::serving_capacity::V4KvLayout::new(&cfg, 8, 16, 16, true, 0, 4096, 1, 64)?;
        let kv128 = cuteafd_loader_deepseek::serving_capacity::V4KvLayout::new(&cfg, 8, 16, 16, true, 0, 4096, 1, 128)?;
        let decode_table_delta = (128 - 64) * 16 * 4;
        assert_eq!(kv128.bytes() - kv64.bytes(), c4_layers * (37_440 + 8_448) + decode_table_delta);
        Ok(())
    }
}

fn draft_report(expert_halves: bool, devices: &[i32], plan: &cuteafd_loader_placement::placement::planner::ResolvedPlan)
    -> Result<crate::shared::draft::report::DrafterLayout> {
    use crate::shared::draft::report::{self, Kind, Placement};
    let placement = if expert_halves { Placement::Split } else { Placement::Whole };
    report::from_plan(Kind::Dspark, placement, 0, devices, plan,
        |owner| owner.id == "v4.tp1.0" || owner.id.starts_with("v4.tp2.draft."))
}

#[cfg(test)]
#[test]
fn v4_dspark_report_distinguishes_expert_halves() -> Result<()> {
    use crate::shared::draft::report::{Kind, Placement, Rank, tests::{owner, plan}};
    let admitted = plan(vec![owner(0, 512), owner(1, 256)]);
    for (split, placement, ranks) in [(false, Placement::Whole, 1), (true, Placement::Split, 2)] {
        let layout = draft_report(split, &[4, 2], &admitted)?;
        assert_eq!((layout.kind, layout.placement, layout.lead), (Kind::Dspark, Some(placement), Some(Rank::CudaRank(4))));
        assert_eq!(layout.ranks.len(), ranks);
    }
    Ok(())
}
