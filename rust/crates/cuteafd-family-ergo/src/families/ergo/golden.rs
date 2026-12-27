//! Ergo golden runner (`ergo-golden`) supporting published generated-row
//! fidelity verdicts, legacy raw windows, `--check-headers`, `--decode`,
//! `--decode-graphs`, multi-wave prefill, and exact `--resume-at` checks.
use super::{
    execution::Mounted,
    prefix::Placement,
    scheduler::Adapter,
    serve::{MountedMeta, RuntimeRequest, with_runtime},
};
use crate::shared::{
    golden_scores::{
        ReferenceRows, RowMetrics, digest_f32, read_u32_bin,
        score_window_direct_tail, scored_nll,
    },
    prefix::{HostBudget, PrefixArgs, Toggle},
    qwen::scheduler::Backend as _,
    token_io::EmbedPlacement,
};
use anyhow::{Context, Result, ensure};
use cuteafd_bench::{
    fidelity::{Run, Verdict, verdict},
    fidelity_dataset,
    fidelity_precision::{self, Precision},
    reference::{Fidelity, Window},
};
use cuteafd_core::{ExpertGeometry, GqaKvFormat, KvPrecision};
use cuteafd_engine::prefix::{After, SnapshotKind};
use cuteafd_loader_ergo::{families::ergo::ErgoConfig, families::ergo::cache::ErgoCacheLayout, families::ergo::cache::ErgoKvFormats, families::ergo::core::CoreInventory, families::ergo::weight_layout, families::ergo::weight_layout::GlobalLayout, placement::families::ergo as fit, plan::families::ergo::ERGO};
use cuteafd_loader_placement::{formats::mul1_prefill, plan::checkpoint::CoreView};
use cuteafd_loader_placement::{placement::OnboardSetting, placement::planner::EmbeddingHome, plan::checkpoint::Checkpoint, plan::checkpoint::CheckpointView, serving_capacity::prefill_waves::PrefillOverrides, serving_capacity::prefill_waves::PrefillPlan, serving_capacity::prefill_waves::prefill_shape};
use cuteafd_loader_plan::{plan::Family, plan::PlanInput, plan::decode_rows::DecodeRowsSetting};
use std::{
    collections::BTreeSet,
    net::SocketAddr,
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Debug, Clone, clap::Args)]
pub struct GoldenArgs {
    #[command(flatten)]
    pub attention: crate::cli::CoreViewArgs,
    /// `GQA_KV_CACHE`: full-layer GQA cache format (matches serving default `i8`).
    #[arg(long = "gqa-kv-cache", default_value = "i8")]
    pub gqa_kv_cache: GqaKvFormat,
    /// `SWA_KV_CACHE`: sliding-window 512 cache format (matches serving default `i8`).
    #[arg(long = "swa-kv-cache", default_value = "i8")]
    pub swa_kv_cache: KvPrecision,
    /// Checkpoint snapshot directory (official MXFP4 or EXL3-K4-MC).
    #[arg(long)]
    pub snapshot: PathBuf,
    #[arg(long, env = "CUTEAFD_NATIVE_LIB")]
    pub native_lib: Option<PathBuf>,
    #[arg(long, default_value = "/opt/cuteafd/share/PROGRAMS.json")]
    pub manifest: PathBuf,
    /// Directory containing published fidelity set (`manifest.json`) or `tokens.bin`.
    #[arg(long)]
    pub golden: Option<PathBuf>,
    /// Optional window id(s) (comma-separated, `all-quick`, or subdir under `--golden`).
    #[arg(long)]
    pub window: Option<String>,
    /// Primary CUDA device index.
    #[arg(long, default_value_t = 0)]
    pub device: i32,
    /// Optional second CUDA device for 2x RTX TP2 coordinator execution.
    #[arg(long)]
    pub split_device: Option<i32>,
    /// Spark worker peer endpoints (`host:port,...`) for remote routed experts.
    #[arg(long, value_delimiter = ',')]
    pub peers: Vec<SocketAddr>,
    /// Number of leading routed MoE layers to onboard on RTX (`auto`, `all`, or `N`).
    #[arg(long, default_value = "auto")]
    pub rtx_expert_layers: OnboardSetting,
    /// Optional KV pool token override.
    #[arg(long)]
    pub pool_tokens: Option<u64>,
    /// Maximum context length override (`<= 1,048,576`).
    #[arg(long = "max-context-tokens", value_parser = crate::shared::context::parse_tokens::<usize>)]
    pub max_context: Option<usize>,
    /// Embedding home override (`gpu` or `host`).
    #[arg(long = "embedding-placement", value_enum)]
    pub embed_placement: Option<EmbedPlacement>,
    /// Validate checkpoint headers, core views, expert catalog, arena bytes, and reference without CUDA.
    #[arg(long)]
    pub check_headers: bool,
    /// Compute NLL/KL/top-1 and run generated-row `fidelity::verdict()` on published sets.
    #[arg(long)]
    pub nll: bool,
    /// Prefill chunk rows per unit (defaults to the family wave-unit policy).
    #[arg(long)]
    pub prefill_units: Option<usize>,
    /// Prefill wave slots in flight (`1..=3`).
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u8).range(1..=3))]
    pub prefill_waves: u8,
    #[arg(long = "decode-rows", default_value = "auto")]
    pub decode_rows: DecodeRowsSetting,
    /// Serving-shaped 1-token-at-a-time decode parity past `score_from - 1`.
    #[arg(long)]
    pub decode: bool,
    /// Enable bounded decode CUDA graphs during `--decode` or `--resume-at`.
    #[arg(long = "decode-graphs", action = clap::ArgAction::Set)]
    pub decode_graphs: Option<bool>,
    /// Zero-waste `*d_live_rows` decode graph buckets (`auto`, `on`, `off`), as `serve-ergo`.
    #[arg(long, value_enum, default_value_t = crate::shared::decode_graph::DecodeGraphBuckets::Auto)]
    pub decode_graph_buckets: crate::shared::decode_graph::DecodeGraphBuckets,
    /// Exact prefix-restore gate at prefix lengths (`P1,P2,...`).
    #[arg(long, value_delimiter = ',')]
    pub resume_at: Vec<usize>,
    /// Number of 1-token decode steps to verify past each `--resume-at` point.
    #[arg(long, default_value_t = 16)]
    pub resume_rows: usize,
    /// Optional output directory to save `logits.bin` and/or `fidelity.json`.
    #[arg(long, hide = true)]
    pub save_logits: Option<PathBuf>,
    /// dSpark drafter snapshot (Amazon-FMR/Ergo-dspark) for `--dump-taps` or `--draft-oracle`.
    #[arg(long)]
    pub draft: Option<PathBuf>,
    /// The drafter's paged K/V planes (`bf16`, `fp8`, `i8`); BF16 matches the reference oracle.
    #[arg(long, default_value = "bf16", requires = "draft")]
    pub draft_kv_cache: cuteafd_core::GqaPlaneKvLayout,
    /// FP8 drafter body projections, as `serve-ergo --draft-fp8`.
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set, requires = "draft")]
    pub draft_fp8: bool,
    /// Prefill the golden window with the drafter on and write the `LayerExit` tap rows
    /// it appended (`layerNN.bin` `[T, hidden]` BF16, `tokens.bin` i32) into DIR.
    #[arg(long, value_name = "DIR", requires = "draft",
        conflicts_with_all = ["resume_at", "nll", "decode", "save_logits", "draft_oracle"])]
    pub dump_taps: Option<PathBuf>,
    /// With `--dump-taps`: judge each tap against reference exits `layerNN.bin` of the
    /// same tokens at the tap layer and both neighbours (`tap_check` rules); fails the run.
    #[arg(long, value_name = "DIR", requires = "dump_taps")]
    pub tap_reference: Option<PathBuf>,
    /// Run the drafter alone on `--golden`'s tap rows at the pinned reference's anchors
    /// (`drafts.bin`, `confidence.bin`, `hidden.bin`, `meta.json` in DIR); fails the run
    /// outside the `tap_check` oracle bounds.
    #[arg(long, value_name = "DIR", requires = "draft",
        conflicts_with_all = ["resume_at", "nll", "decode", "save_logits"])]
    pub draft_oracle: Option<PathBuf>,
}

impl GoldenArgs {
    fn devices(&self) -> Vec<i32> {
        std::iter::once(self.device)
            .chain(self.split_device)
            .collect()
    }

    fn prefill(&self) -> Result<PrefillPlan> {
        Ok(prefill_shape(
            self.peers.len(),
            Family::prefill_limits(&ERGO),
            PrefillOverrides {
                unit_rows: self.prefill_units.map(|n| n as u64),
                waves: Some(u64::from(self.prefill_waves)),
                span_rows: None,
                reserve_rows: None,
            },
        )?)
    }

    pub fn decode_graphs(&self) -> bool {
        self.decode_graphs.unwrap_or_else(|| {
            (self.decode || !self.resume_at.is_empty())
                && fit::default_decode_graphs(self.devices().len(), self.peers.len())
        })
    }

    /// `--draft` loads the drafter only for `--dump-taps` or `--draft-oracle`.
    fn validate_draft_modes(&self) -> Result<()> {
        ensure!(
            self.draft.is_none() || self.dump_taps.is_some() || self.draft_oracle.is_some(),
            "ergo-golden --draft runs --dump-taps or --draft-oracle"
        );
        Ok(())
    }

    fn runtime_formats(&self, wip: bool, mul1: bool) -> Result<ErgoKvFormats> {
        if wip {
            let full = cuteafd_core::GqaRowServingLayout::resolve_unrotated_bms(self.gqa_kv_cache)?;
            if full.bms_layout().is_some() {
                ensure!(
                    self.split_device.is_none() && !self.decode_graphs()
                        && self.decode_graph_buckets != crate::shared::decode_graph::DecodeGraphBuckets::On
                        && self.draft.is_none() && !mul1,
                    "Ergo BMS qualification requires an eager TP1 golden without a drafter or MUL1"
                );
                let ordinary = ErgoKvFormats::resolve(
                    ErgoKvFormats::DEFAULT, None, Some(self.swa_kv_cache),
                )?;
                return Ok(ErgoKvFormats { full, ..ordinary });
            }
        }
        self.kv_formats()
    }

    // Require the same complete coordinator package even for CPU-only preflight.
    fn bms_package(&self, input: &PlanInput, kv: ErgoKvFormats) -> Result<Option<BmsGolden>> {
        kv.full.bms_layout()
            .map(|_| BmsGolden::new(input.manifest(&self.manifest)?))
            .transpose()
    }

    fn kv_formats(&self) -> Result<ErgoKvFormats> {
        Ok(ErgoKvFormats::resolve(
            ErgoKvFormats::DEFAULT,
            Some(self.gqa_kv_cache),
            Some(self.swa_kv_cache),
        )?)
    }
}

/// Only the hidden golden runner can supply a private writer package.
/// The runtime attaches this same manifest to the native table for ABI checks.
pub(super) struct BmsGolden(std::sync::Arc<serde_json::Value>);

impl BmsGolden {
    fn new(package: std::sync::Arc<serde_json::Value>) -> Result<Self> {
        use cuteafd_core::GqaBmsKvLayout::{I4m, I8I4m};
        use cuteafd_ffi::ergo::{AttentionFull, AttentionKind, QkvPost};
        ensure!(
            package["schema"] == 1 && package["capability"] == serde_json::json!([12, 0])
                && ["ergo_attention", "ergo_exl3", "ergo_mxfp4", "ergo_tp", "expert_reply", "dense_trellis_k6"]
                    .iter().all(|name| package["families"][name].is_object()),
            "Ergo BMS golden requires the complete SM120 WIP coordinator package"
        );
        let names: BTreeSet<_> = package["programs"].as_array().context("missing Ergo inventory")?
            .iter().filter_map(|entry| entry["name"].as_str()).collect();
        let full = ErgoKvFormats::DEFAULT.full;
        let mut required = vec![
            QkvPost::program_name(64, AttentionKind::Full, full),
            AttentionFull::program_name(64, full),
        ];
        for layout in [I4m, I8I4m] {
            let tag = layout.program_tag();
            let [staged, packed] = cuteafd_core::bms_seal_names("ergo", layout.program_suffix());
            required.extend([
                format!("ergo_attention_qkv_post_h64_full_{tag}"),
                format!("ergo_attention_gqa_h64_full_{tag}"),
                staged, packed,
            ]);
        }
        for name in required {
            ensure!(names.contains(name.as_str()), "incomplete Ergo BMS WIP inventory: missing {name}");
        }
        Ok(Self(package))
    }

    pub(super) fn manifest(&self) -> serde_json::Value {
        self.0.as_ref().clone()
    }
}

enum ReferenceSource {
    Published {
        reference: cuteafd_bench::reference::Reference,
        dataset: serde_json::Value,
        windows: Vec<Window>,
    },
    Raw {
        window_dir: PathBuf,
        tokens: Vec<u32>,
    },
}

fn select_windows(
    ref_set: &cuteafd_bench::reference::Reference,
    window: Option<&str>,
) -> Result<Vec<Window>> {
    let wins = match window {
        Some(w) if w.trim() == "all-quick" => {
            let mut ws = Vec::with_capacity(ref_set.quick_windows.len());
            for id in &ref_set.quick_windows {
                let win = ref_set
                    .windows
                    .iter()
                    .find(|w| w.id == *id)
                    .with_context(|| format!("Ergo fidelity window {id:?} not found"))?;
                ws.push(win.clone());
            }
            ws
        }
        Some(w) => {
            let wanted: Vec<String> = w
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            let mut ws = Vec::with_capacity(wanted.len());
            for id in &wanted {
                let win = ref_set
                    .windows
                    .iter()
                    .find(|w| w.id == *id)
                    .with_context(|| format!("Ergo fidelity window {id:?} not found"))?;
                ws.push(win.clone());
            }
            ws
        }
        None => fidelity_dataset::quick_windows(ref_set)?,
    };
    ensure!(!wins.is_empty(), "Ergo fidelity run selected zero windows");
    let ids: BTreeSet<_> = wins.iter().map(|w| &w.id).collect();
    ensure!(ids.len() == wins.len(), "duplicate Ergo fidelity window");
    Ok(wins)
}

fn open_reference(golden_dir: &Path, window: Option<&str>, vocab: usize) -> Result<ReferenceSource> {
    if golden_dir.join("manifest.json").is_file() {
        let (reference, dataset) = fidelity_dataset::load_pinned_config(
            golden_dir, fidelity_dataset::ERGO_REVISION, fidelity_dataset::ERGO_CONFIG,
        )?;
        ensure!(reference.vocab == vocab, "Ergo fidelity vocab {} != {vocab}", reference.vocab);
        let windows = select_windows(&reference, window)?;
        Ok(ReferenceSource::Published { reference, dataset, windows })
    } else {
        let window_dir = match window {
            Some(w) => golden_dir.join(w),
            None => golden_dir.join(""),
        };
        let tokens = read_u32_bin(&window_dir.join("tokens.bin"))?;
        Ok(ReferenceSource::Raw { window_dir, tokens })
    }
}

fn check_headers_only(
    args: &GoldenArgs,
    kv: ErgoKvFormats,
    target_prefill: Option<mul1_prefill::Precision>,
) -> Result<()> {
    let physical = args.devices();
    let gpus = physical.len();
    ensure!(
        physical.iter().all(|&id| id >= 0) && (gpus == 1 || physical[0] != physical[1]),
        "Ergo physical devices must be nonnegative and distinct"
    );
    let view = args
        .attention
        .selected_view
        .clone()
        .map(Ok)
        .unwrap_or_else(|| args.attention.select(&args.snapshot))?;
    args.attention.validate_view(&view)?;
    let input = cuteafd_loader_plan::plan::PlanInput::open_view_with_families(&view, cuteafd_loader_ergo::FAMILIES)?;
    let checkpoint = input.checkpoint();
    let cfg = ErgoConfig::from_hf(&checkpoint.config)?;
    cfg.release_geometry()?;
    let catalog = input.expert_catalog()?;
    ensure!(
        catalog.routed_experts().geometry()? == ExpertGeometry::ERGO,
        "Ergo exact expert catalog required"
    );
    let is_exl3 = catalog.exl3().is_some();
    let prefill = args.prefill()?;
    let unit = usize::try_from(prefill.unit_rows)?;
    let core = CoreInventory::from_checkpoint(&cfg, checkpoint)?;
    let global = GlobalLayout::new(&cfg, &core)?;
    ensure!(
        global.stored_head_outputs(cfg.vocab_size) == cfg.vocab_size,
        "Ergo private native head requires exact stored vocabulary width"
    );
    let cache = if args.bms_package(&input, kv)?.is_some() {
        let (slots, _) = golden_prefix_setup(!args.resume_at.is_empty());
        let decode = super::serve::resolve_decode_rows(args.decode_rows, slots, gpus, unit)?;
        ErgoCacheLayout::for_bms_writer(&cfg, kv.full, kv.sliding, slots, decode as usize)?
    } else {
        ErgoCacheLayout::with_formats(&cfg, gpus, kv.full, kv.sliding)?
    };
    let manifest = args
        .manifest
        .is_file()
        .then(|| input.programs_manifest(&args.manifest))
        .transpose()?;
    let projections =
        weight_layout::projections_with_manifest(&cfg, &core, gpus, unit, manifest.as_deref())?;
    let mut total_arena_bytes = 0usize;
    for rank in 0..gpus {
        let _ = &projections[rank];
        let mut per_layer = Vec::with_capacity(cfg.layers);
        for layer in 0..cfg.layers {
            per_layer.push(
                cuteafd_loader_ergo::families::ergo::weight_layout::LayerLayout::ranks(
                    &cfg, layer, gpus, &core,
                )?[rank]
                    .clone(),
            );
        }
        let borrowed: Vec<_> = per_layer.iter().collect();
        let arena = weight_layout::coordinator_arena(
            rank,
            gpus,
            &global,
            &borrowed,
            EmbeddingHome::HostPinned,
        )?;
        total_arena_bytes += arena.bytes();
    }
    let source = args.golden.as_ref()
        .map(|dir| open_reference(dir, args.window.as_deref(), cfg.vocab_size))
        .transpose()?;
    if let Some(precision) = target_prefill {
        check_mul1_reference(
            precision, view.mode(), prefill,
            source.as_ref().context("Ergo MUL1 qualification requires --golden")?,
        )?;
    }
    let ref_note = match source {
        Some(ReferenceSource::Published { windows, .. }) => format!("published_windows={}", windows.len()),
        Some(ReferenceSource::Raw { tokens, .. }) => format!("raw_tokens={}", tokens.len()),
        None => "reference=none".into(),
    };
    println!(
        "ergo-golden check-headers OK: view={} exl3={} gpus={} layers={} full_records={}B swa_records={}B coordinator_arena_bytes={} {}",
        view.mode().name(),
        is_exl3,
        gpus,
        cfg.layers,
        cache.record_bytes,
        cache.sliding_record_bytes,
        total_arena_bytes,
        ref_note,
    );
    Ok(())
}

fn ergo_precision(
    snapshot: &Path,
    checkpoint: &Checkpoint,
    view: &CheckpointView,
    is_exl3: bool,
) -> Result<Precision> {
    let model = cuteafd_api::openai::snapshot_model_id(snapshot)
        .unwrap_or_else(|| checkpoint.model_type().unwrap_or("Amazon-FMR/Ergo").to_owned());
    match fidelity_precision::resolve(
        &model,
        Some(view.snapshot()),
        &serde_json::json!([]),
        fidelity_dataset::ERGO_ROOT,
        None,
    ) {
        Ok(p) => Ok(p),
        Err(_) => Precision::new(
            4.0,
            if is_exl3 { "exl3" } else { "mxfp4" },
            false,
            if is_exl3 {
                "Ergo EXL3 K4-MC routed experts"
            } else {
                "Amazon-FMR/Ergo official MXFP4 routed experts"
            },
        )
        .map_err(anyhow::Error::msg),
    }
}

fn default_prefix_args(entries: usize) -> PrefixArgs {
    #[derive(clap::Parser)]
    struct PrefixCli {
        #[command(flatten)]
        prefix: PrefixArgs,
    }
    let mut prefix = <PrefixCli as clap::Parser>::try_parse_from(["ergo-golden"])
        .expect("default Ergo golden prefix args")
        .prefix;
    prefix.prefix_cache_entries = entries;
    prefix.host_cache_bytes = HostBudget::Bytes(0);
    prefix.prefix_partial = Toggle::Off;
    prefix
}

fn golden_prefix_setup(resume: bool) -> (usize, PrefixArgs) {
    let max_sequences = if resume { 2 } else { 1 };
    let mut prefix = default_prefix_args(if resume { 4 } else { 0 });
    if resume {
        // Explicit probes include the last open row before the first page seals.
        prefix.prefix_cache_min_tokens = 1;
    }
    prefix.resolve_entries(max_sequences);
    (max_sequences, prefix)
}

// Only the complete scored panel is eligible for paired full-tier prefill comparisons.
fn published_tier<'a>(
    reference: &cuteafd_bench::reference::Reference,
    windows: &'a [Window],
    scored: impl Iterator<Item = (&'a str, usize)>,
) -> Result<&'static str> {
    let expected = windows.iter().flat_map(|w| w.positions.iter().map(|p| (w.id.as_str(), p.pos)));
    ensure!(scored.eq(expected), "Ergo scores differ from the selected reference rows");
    // select_windows resolves every ID against this publication and rejects duplicates.
    Ok(if windows.len() == reference.windows.len() { "full" } else { "quick" })
}

fn run_published<'r, 'a>(
    args: &GoldenArgs,
    cfg: &ErgoConfig,
    adapter: &Adapter<'r, 'a, Mounted<'r, 'a>>,
    library: &std::sync::Arc<cuteafd_ffi::NativeLibrary>,
    meta: MountedMeta,
    view: &CheckpointView,
    checkpoint: &Checkpoint,
    reference: &cuteafd_bench::reference::Reference,
    dataset: &serde_json::Value,
    windows: &[Window],
    kv: ErgoKvFormats,
) -> Result<()> {
    let prefix_args = default_prefix_args(0);
    let (family, mut cache) = adapter.prefix_cache(&prefix_args, adapter.geometry().slots)?;
    let vocab = cfg.vocab_size;
    let started = Instant::now();
    let mut all_records = Vec::new();
    let decode_graphs = args.decode_graphs();

    for win in windows {
        ensure!(
            win.tokens.len() <= meta.shape.context,
            "Ergo window {} length {} exceeds admitted context {}",
            win.id,
            win.tokens.len(),
            meta.shape.context
        );
        let mut placement = cache
            .admit_cold(&family, win.tokens.len(), win.tokens.len(), |pages| Placement {
                slot: 0,
                pages,
                len: 0,
            })?
            .placement;
        let mut full_logits: Option<Vec<f32>> = None;
        let mut scored_slices: Vec<(usize, Vec<f32>)> = Vec::with_capacity(win.positions.len());

        let result = (|| -> Result<()> {
            if args.decode {
                let prefix = win.score_from.saturating_sub(1);
                adapter.prefill_slices(
                    &mut placement,
                    &win.tokens[..prefix],
                    0,
                    cache.pool(),
                    &mut |_, _| Ok(()),
                )?;
                let wanted_set: BTreeSet<usize> = win.positions.iter().map(|p| p.pos).collect();
                for pos in prefix..(win.tokens.len() - 1) {
                    let next_pos = pos + 1;
                    let logits = adapter
                        .verify_step(
                            &mut [(&mut placement, &win.tokens[pos..pos + 1])],
                            !decode_graphs,
                            cache.pool(),
                        )?
                        .context("Ergo decode logits missing")?;
                    if wanted_set.contains(&next_pos) {
                        scored_slices.push((next_pos, logits.row_host(library, 0)?));
                    }
                }
            } else {
                let logit_rows = win.tokens.len() - (win.score_from - 1);
                let wanted: BTreeSet<usize> = win.positions.iter().map(|p| p.pos).collect();
                let mut rows_collected: Vec<(usize, Vec<f32>)> = Vec::new();
                adapter.prefill_slices(
                    &mut placement,
                    &win.tokens,
                    logit_rows,
                    cache.pool(),
                    &mut |at, dev_logits| {
                        let host = dev_logits.to_host(library)?;
                        for (i, slice) in host.chunks_exact(vocab).enumerate() {
                            let pos_id = at + i + 1;
                            if wanted.contains(&pos_id) {
                                rows_collected.push((pos_id, slice.to_vec()));
                            }
                        }
                        if windows.len() == 1 && args.save_logits.is_some() {
                            full_logits.get_or_insert_with(Vec::new).extend_from_slice(&host);
                        }
                        Ok(())
                    },
                )?;
                rows_collected.sort_by_key(|(pos, _)| *pos);
                scored_slices = rows_collected;
            }
            Ok(())
        })();
        let _ = adapter.cancel(&placement);
        cache.release(&family, &placement.pages)?;
        result?;

        // Direct-tail scoring zips slices with reference positions in order.
        ensure!(scored_slices.iter().map(|(pos, _)| *pos).eq(win.positions.iter().map(|p| p.pos)),
            "Ergo logits differ from reference positions for {}", win.id);
        let mut scored_flat = Vec::with_capacity(scored_slices.len() * vocab);
        for (_, slice) in &scored_slices {
            scored_flat.extend_from_slice(slice);
        }
        let score = score_window_direct_tail(win, &scored_slices, vocab);
        let gen_win = Fidelity::from_records(
            score
                .records
                .iter()
                .filter(|r| r.role == "gen")
                .cloned()
                .collect(),
        );
        let ctx_win = Fidelity::from_records(
            score
                .records
                .iter()
                .filter(|r| r.role == "ctx")
                .cloned()
                .collect(),
        );
        let mode = if args.decode { "decode" } else { "prefill" };
        let digest_str = full_logits
            .as_deref()
            .map(digest_f32)
            .unwrap_or_else(|| digest_f32(&scored_flat));
        println!(
            "ergo-golden mode={} waves={} window={} rows={} scored_digest={} mean NLL={:.6} (ref {:.6}) mean KL={:.6} (gen={:.6}/{:.2}%/{} ctx={:.6}/{:.2}%/{}) top-1={:.2}% top-3={:.2}%",
            mode,
            meta.shape.waves,
            win.id,
            score.positions,
            digest_str,
            score.nll,
            score.ref_nll,
            score.kl,
            if gen_win.positions > 0 { gen_win.kl } else { 0.0 },
            if gen_win.positions > 0 { gen_win.top1 * 100.0 } else { 0.0 },
            gen_win.positions,
            if ctx_win.positions > 0 { ctx_win.kl } else { 0.0 },
            if ctx_win.positions > 0 { ctx_win.top1 * 100.0 } else { 0.0 },
            ctx_win.positions,
            score.top1 * 100.0,
            score.top3_contained * 100.0,
        );
        if let Some(out_dir) = &args.save_logits {
            if windows.len() == 1 {
                std::fs::create_dir_all(out_dir)?;
                let to_save = full_logits.as_deref().unwrap_or(&scored_flat);
                let out_bytes: Vec<u8> = to_save.iter().flat_map(|v| v.to_le_bytes()).collect();
                std::fs::write(out_dir.join("logits.bin"), out_bytes)?;
            }
        }
        all_records.extend(score.records);
    }

    let agg = Fidelity::from_records(all_records);
    let checkpoint_id = cuteafd_api::openai::snapshot_model_id(&args.snapshot)
        .unwrap_or_else(|| args.snapshot.display().to_string());
    let run = Run {
        schema: "cuteafd.fidelity.run/2".into(),
        arm: view.mode().name().into(),
        checkpoint: checkpoint_id,
        family: Some("ergo".into()),
        set_sha256: reference.set_sha256.clone(),
        reference_sha256: fidelity_dataset::ERGO_MANIFEST_SHA256.into(),
        tier: published_tier(reference, windows, agg.records.iter().map(|r| (r.window.as_str(), r.position)))?.into(),
        path_shape: if args.decode {
            "decode-shaped"
        } else {
            "prefill-shaped"
        }
        .into(),
        kl_kind: "reference-top1024-plus-tail".into(),
        verify_rows: args.decode.then_some(meta.shape.decode_rows),
        dataset: Some(dataset.clone()),
        reference_selection: None,
        standard_balance: None,
        engine: "ergo-native".into(),
        settings: serde_json::json!({
            "core_view": view.mode().name(),
            "gqa_kv_cache": kv.full.label(),
            "swa_kv_cache": kv.sliding.label(),
            "prefill_units": meta.shape.unit_rows,
            "prefill_waves": meta.shape.waves,
            "decode": args.decode,
            "decode_graphs": decode_graphs,
        }),
        seconds: started.elapsed().as_secs_f64(),
        score: agg.clone(),
        floor_top1: reference.expect.top1_min,
        floor_kl: reference.expect.kl_max,
        precision: Some(ergo_precision(&args.snapshot, checkpoint, view, meta.is_exl3)?),
        tripwire_expect: reference.expect.tripwires.clone(),
    };
    let decision: Verdict = verdict(&run);
    println!(
        "ergo-golden aggregate ({} windows, {} rows): mean NLL={:.6} (ref {:.6}, delta {:+.6}) mean KL={:.6} top-1={:.2}% top-3={:.2}%",
        windows.len(),
        agg.positions,
        agg.nll,
        agg.ref_nll,
        agg.nll - agg.ref_nll,
        agg.kl,
        agg.top1 * 100.0,
        agg.top3_contained * 100.0,
    );
    println!(
        "ergo-golden generated-only ({} rows, verdict subset): pass={} mean NLL={:.6} (ref {:.6}, delta {:+.6}) mean KL={:.6} (max {:.2}) top-1={:.2}% (min {:.2}%) top-3={:.2}% reasons={:?}",
        decision.generated.positions,
        decision.pass,
        decision.generated.nll,
        decision.generated.ref_nll,
        decision.generated.nll - decision.generated.ref_nll,
        decision.generated.kl,
        decision.kl_max,
        decision.generated.top1 * 100.0,
        decision.top1_min * 100.0,
        decision.generated.top3_contained * 100.0,
        decision.reasons,
    );
    if let Some(out_dir) = &args.save_logits {
        std::fs::create_dir_all(out_dir)?;
        std::fs::write(
            out_dir.join("fidelity.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "run": run,
                "verdict": decision,
            }))?,
        )?;
    }
    if args.nll {
        ensure!(
            decision.pass,
            "ergo-golden generated-row fidelity verdict failed: {:?}",
            decision.reasons
        );
    }
    Ok(())
}

fn run_raw_window<'r, 'a>(
    args: &GoldenArgs,
    cfg: &ErgoConfig,
    adapter: &Adapter<'r, 'a, Mounted<'r, 'a>>,
    library: &std::sync::Arc<cuteafd_ffi::NativeLibrary>,
    meta: MountedMeta,
    window_dir: &Path,
    tokens: &[u32],
) -> Result<()> {
    let prefix_args = default_prefix_args(0);
    let (family, mut cache) = adapter.prefix_cache(&prefix_args, adapter.geometry().slots)?;
    let vocab = cfg.vocab_size;
    let mut placement = cache
        .admit_cold(&family, tokens.len(), tokens.len(), |pages| Placement {
            slot: 0,
            pages,
            len: 0,
        })?
        .placement;
    let mut logits = Vec::with_capacity(tokens.len() * vocab);
    let decode_graphs = args.decode_graphs();
    let result = (|| -> Result<()> {
        if args.decode {
            for pos in 0..tokens.len() {
                let row = adapter
                    .verify_step(
                        &mut [(&mut placement, &tokens[pos..pos + 1])],
                        !decode_graphs,
                        cache.pool(),
                    )?
                    .context("Ergo decode raw logits missing")?;
                logits.extend_from_slice(&row.to_host(library)?);
            }
        } else {
            adapter.prefill_slices(
                &mut placement,
                tokens,
                tokens.len(),
                cache.pool(),
                &mut |_, dev_logits| {
                    logits.extend_from_slice(&dev_logits.to_host(library)?);
                    Ok(())
                },
            )?;
        }
        Ok(())
    })();
    let _ = adapter.cancel(&placement);
    cache.release(&family, &placement.pages)?;
    result?;

    let digest = digest_f32(&logits);
    println!(
        "ergo-golden logits digest={} rows={} vocab={} unit={} waves={}",
        digest,
        tokens.len(),
        vocab,
        meta.shape.unit_rows,
        meta.shape.waves,
    );
    if let Some(out_dir) = &args.save_logits {
        std::fs::create_dir_all(out_dir)?;
        let out_bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(out_dir.join("logits.bin"), out_bytes)?;
    }
    if args.nll {
        let reference = ReferenceRows::open(&window_dir.join("logits.bin"), tokens.len(), vocab, true)?;
        let mean_nll = if tokens.len() > 1 {
            scored_nll(&logits[..(tokens.len() - 1) * vocab], &tokens[1..], vocab)?
        } else {
            0.0
        };
        let mut metrics = RowMetrics::default();
        for row in 0..tokens.len() {
            let slice = &logits[row * vocab..(row + 1) * vocab];
            let ref_row = reference.as_ref().map(|r| r.row(row)).transpose()?;
            metrics.push(slice, ref_row.as_deref(), tokens.get(row + 1).copied())?;
        }
        println!(
            "ergo-golden raw mean NLL={mean_nll:.6}\n{}",
            metrics.context_only_line("ergo-golden")
        );
    }
    Ok(())
}

fn run_resume_check<'r, 'a>(
    args: &GoldenArgs,
    cfg: &ErgoConfig,
    adapter: &Adapter<'r, 'a, Mounted<'r, 'a>>,
    library: &std::sync::Arc<cuteafd_ffi::NativeLibrary>,
    tokens: &[u32],
) -> Result<()> {
    ensure!(args.resume_rows > 0, "--resume-rows must be positive");
    let (expected_lanes, prefix_args) = golden_prefix_setup(true);
    let lanes = adapter.geometry().slots;
    ensure!(
        lanes == expected_lanes,
        "Ergo resume check requires {expected_lanes} sequence slots, got {lanes}"
    );
    let (family, mut cache) = adapter.prefix_cache(&prefix_args, lanes)?;
    let decode_graphs = args.decode_graphs();
    let vocab = cfg.vocab_size;

    for &at in &args.resume_at {
        ensure!(
            at > 0 && at + args.resume_rows <= tokens.len(),
            "--resume-at {at} + {} exceeds {} tokens",
            args.resume_rows,
            tokens.len()
        );
        let cap = at + args.resume_rows + 16;
        let mut p_a = cache
            .admit_cold(&family, at, cap, |pages| Placement {
                slot: 0,
                pages,
                len: 0,
            })?
            .placement;
        let mut last_row = Vec::new();
        adapter.prefill_slices(
            &mut p_a,
            &tokens[..at],
            1,
            cache.pool(),
            &mut |_, logits| {
                last_row = logits.to_host(library)?;
                Ok(())
            },
        )?;
        ensure!(last_row.len() == vocab, "Ergo resume prefix last-row len differs");
        let before = family.resume_state(&p_a).with_context(|| format!("--resume-at {at} source"))?;
        ensure!(
            cache.capture(
                &family,
                SnapshotKind::Prompt,
                &tokens[..at],
                &p_a,
                After::from_logits(&last_row, true),
            )?,
            "--resume-at {at}: prefix capture skipped"
        );
        let admitted_b = cache.admit(&family, &tokens[..at + args.resume_rows], cap, false, |pages| {
            Placement {
                slot: 1,
                pages,
                len: 0,
            }
        })?;
        ensure!(
            admitted_b.resume == at,
            "--resume-at {at}: expected resume={at}, got {}",
            admitted_b.resume
        );
        let mut p_b = admitted_b.placement;
        let (private_bytes, hashed_bytes) = family.check_resume_state(&before, &p_b)
            .with_context(|| format!("--resume-at {at} restored state"))?;
        drop(before);
        let mut max_abs = 0.0f32;
        let mut bitwise_eq = 0usize;
        for step in 0..args.resume_rows {
            let tok = &tokens[at + step..at + step + 1];
            let la = adapter
                .verify_step(&mut [(&mut p_a, tok)], !decode_graphs, cache.pool())?
                .context("Ergo resume path A logits missing")?
                .row_host(library, 0)?;
            let lb = adapter
                .verify_step(&mut [(&mut p_b, tok)], !decode_graphs, cache.pool())?
                .context("Ergo resume path B logits missing")?
                .row_host(library, 0)?;
            let exact = la
                .iter()
                .zip(&lb)
                .all(|(x, y)| x.to_bits() == y.to_bits());
            let step_abs = la
                .iter()
                .zip(&lb)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            max_abs = max_abs.max(step_abs);
            bitwise_eq += usize::from(exact);
            ensure!(
                exact,
                "ergo-golden --resume-at {at} step={step}: prefix restore divergence max_abs={step_abs:.8e}"
            );
        }
        cache.release(&family, &p_a.pages)?;
        cache.release(&family, &p_b.pages)?;
        println!(
            "ergo-golden --resume-at {at} PASS: decode_graphs={} exact={bitwise_eq}/{} max_abs={max_abs:.8e} private_bytes={private_bytes} complete_page_sha256_bytes={hashed_bytes}",
            decode_graphs, args.resume_rows,
        );
    }
    Ok(())
}

/// The one golden window the drafter checks run on: a raw `tokens.bin` window,
/// or exactly one selected published window.
fn draft_window_tokens(source: &ReferenceSource) -> Result<&[u32]> {
    match source {
        ReferenceSource::Raw { tokens, .. } => Ok(tokens),
        ReferenceSource::Published { windows, .. } => {
            ensure!(windows.len() == 1, "drafter checks run on one window: pass --window <id>");
            Ok(&windows[0].tokens)
        }
    }
}

fn read_bytes(path: &Path, bytes: usize) -> Result<Vec<u8>> {
    let data = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    ensure!(data.len() == bytes, "{} holds {} bytes, expected {bytes}", path.display(), data.len());
    Ok(data)
}

/// `--dump-taps`: prefill the window with the drafter on, write the tap rows it
/// appended, and with `--tap-reference` judge them against reference exits.
fn run_dump_taps<'r, 'a>(
    args: &GoldenArgs,
    cfg: &ErgoConfig,
    adapter: &Adapter<'r, 'a, Mounted<'r, 'a>>,
    tokens: &[u32],
    record: &super::draft::TapRecord,
    dir: &Path,
) -> Result<()> {
    let (family, mut cache) = adapter.prefix_cache(&default_prefix_args(0), adapter.geometry().slots)?;
    let mut placement = cache
        .admit_cold(&family, tokens.len(), tokens.len(), |pages| Placement { slot: 0, pages, len: 0 })?
        .placement;
    let result = adapter.prefill_slices(&mut placement, tokens, 1, cache.pool(), &mut |_, _| Ok(()));
    let _ = adapter.cancel(&placement);
    cache.release(&family, &placement.pages)?;
    result?;
    record.write(dir)?;
    std::fs::write(dir.join("tokens.bin"), tokens.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<_>>())?;
    println!("ergo-golden --dump-taps: {} rows x LayerExit {:?} -> {}", tokens.len(),
        super::draft::TAP_LAYERS, dir.display());
    let Some(reference) = &args.tap_reference else { return Ok(()) };
    let bytes = tokens.len() * cfg.hidden * 2;
    let ref_tokens = read_u32_bin(&reference.join("tokens.bin"))?;
    ensure!(ref_tokens == tokens, "reference exits are not of the dumped window's tokens");
    let exit = |layer: usize| read_bytes(&reference.join(format!("layer{layer:02}.bin")), bytes);
    let mut failed = Vec::new();
    for (index, &layer) in super::draft::TAP_LAYERS.iter().enumerate() {
        let v = super::tap_check::judge_tap(layer, &record.layer(index)?, &exit(layer - 1)?, &exit(layer)?,
            &exit(layer + 1)?)?;
        println!("tap LayerExit({layer:2}): rel_l2 {:.4e} vs layer step {:.4e} (bound {:.4e}), cosine {:.6}: {}",
            v.error, v.step, super::tap_check::TAP_SITE_MARGIN * v.step, v.cosine,
            if v.pass { "PASS" } else { "FAIL" });
        if !v.pass {
            failed.push(layer);
        }
    }
    ensure!(failed.is_empty(), "ergo-golden tap check FAIL at LayerExit {failed:?}");
    println!("ergo-golden tap check PASS");
    Ok(())
}

/// `--draft-oracle`: the serving drafter alone on the golden window's tap rows
/// (rows `0..p` as context, anchor `tokens[p]`) at the reference's anchors.
fn run_draft_oracle<'r, 'a>(
    cfg: &ErgoConfig,
    adapter: &Adapter<'r, 'a, Mounted<'r, 'a>>,
    golden: &Path,
    tokens: &[u32],
    oracle: &Path,
) -> Result<()> {
    use crate::shared::speculation::dflash::{ContextRow, DraftSeq, TAP_ROWS};
    use super::{draft::TAP_LAYERS, tap_check::{OracleScore, bf16s}};
    let drafter = adapter.drafter().context("--draft-oracle needs --draft")?;
    let (hidden, depth) = (cfg.hidden, drafter.depth());
    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(oracle.join("meta.json"))?)?;
    let positions: Vec<usize> = meta["positions"].as_array().context("oracle meta positions")?.iter()
        .map(|p| p.as_u64().map(|p| p as usize).context("oracle position")).collect::<Result<_>>()?;
    ensure!(!positions.is_empty() && positions.windows(2).all(|w| w[0] < w[1])
        && positions.last().is_some_and(|&p| p < tokens.len()), "oracle anchors must ascend inside the window");
    let n = positions.len();
    let words = |name: &str, count: usize| -> Result<Vec<u32>> {
        Ok(read_bytes(&oracle.join(name), count * 4)?.chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
    };
    let ref_drafts = words("drafts.bin", n * depth)?;
    let ref_confidence: Vec<f32> = words("confidence.bin", n * depth)?.into_iter().map(f32::from_bits).collect();
    let ref_hidden = bf16s(&read_bytes(&oracle.join("hidden.bin"), n * depth * hidden * 2)?);
    let row = hidden * 2;
    let layers = TAP_LAYERS.iter()
        .map(|l| read_bytes(&golden.join(format!("layer{l:02}.bin")), tokens.len() * row))
        .collect::<Result<Vec<_>>>()?;
    let (family, mut cache) = adapter.prefix_cache(&default_prefix_args(0), adapter.geometry().slots)?;
    let placement = cache
        .admit_cold(&family, tokens.len(), tokens.len(), |pages| Placement { slot: 0, pages, len: 0 })?
        .placement;
    let mut score = OracleScore::new();
    let result = (|| -> Result<()> {
        let mut done = 0;
        for (index, &position) in positions.iter().enumerate() {
            while done < position {
                let count = (position - done).min(TAP_ROWS);
                let mut taps = Vec::with_capacity(count * layers.len() * row);
                for r in done..done + count {
                    for layer in &layers {
                        taps.extend_from_slice(&layer[r * row..][..row]);
                    }
                }
                let rows: Vec<_> = (0..count).map(|r| ContextRow { tap_row: r, slot: 0, position: done + r }).collect();
                drafter.append_host(&taps, &rows)?;
                done += count;
            }
            let seq = DraftSeq { slot: 0, anchor: tokens[position], position, valid_from: 0 };
            let draft = adapter.draft_once(drafter, &[seq])?.remove(0);
            let ours = bf16s(&drafter.last_hidden(1)?);
            let span = index * depth..(index + 1) * depth;
            let theirs = &ref_drafts[span.clone()];
            score.record(depth, &draft.tokens, theirs, &draft.confidence, &ref_confidence[span],
                &ours, &ref_hidden[index * depth * hidden..][..depth * hidden])
                .with_context(|| format!("anchor {position}"))?;
            if draft.tokens != theirs {
                println!("anchor {position}: engine {:?} reference {theirs:?}", draft.tokens);
            }
        }
        Ok(())
    })();
    let _ = adapter.cancel(&placement);
    cache.release(&family, &placement.pages)?;
    result?;
    println!("draft oracle: {n} anchors, identical drafts {}/{n}, first draft {}/{n} (min {}%), worst final-norm \
        cosine {:.6} (min {}), confidence max error {:.4} (max {})", score.identical, score.first,
        super::tap_check::ORACLE_FIRST_DRAFT_MIN_PERCENT, score.worst_cosine,
        super::tap_check::ORACLE_HIDDEN_COSINE_MIN, score.confidence_error,
        super::tap_check::ORACLE_CONFIDENCE_MAX_ERROR);
    ensure!(score.pass(), "ergo-golden draft oracle FAIL");
    println!("ergo-golden draft oracle PASS");
    Ok(())
}

pub async fn run_golden(args: GoldenArgs) -> Result<()> {
    tokio::task::spawn_blocking(move || run_blocking(args)).await?
}

// Do not report an A16 qualification when every unit took the static chain.
fn check_qualification_units(
    precision: mul1_prefill::Precision,
    prefill: PrefillPlan,
    spans: impl IntoIterator<Item = usize>,
) -> Result<()> {
    let min_rows = match precision {
        mul1_prefill::Precision::A8 => 1,
        mul1_prefill::Precision::A16 => mul1_prefill::ROUTE_MIN_ROWS,
    };
    for span in spans {
        let units = crate::shared::prefill_pipeline::prefill_units(
            span, usize::try_from(prefill.unit_rows)?, usize::try_from(prefill.waves)?, 64,
        )?;
        if units.iter().any(|unit| unit.len() >= min_rows) {
            return Ok(());
        }
    }
    anyhow::bail!("Ergo MUL1 {precision:?} qualification requires a prefill unit of at least {min_rows} rows")
}

fn check_mul1_reference(
    precision: mul1_prefill::Precision,
    mode: CoreView,
    prefill: PrefillPlan,
    source: &ReferenceSource,
) -> Result<()> {
    ensure!(matches!(mode, CoreView::K6Compact | CoreView::K8Compact),
        "Ergo MUL1 qualification requires k6-compact or k8-compact");
    match source {
        ReferenceSource::Published { windows, .. } =>
            check_qualification_units(precision, prefill, windows.iter().map(|w| w.tokens.len()))?,
        ReferenceSource::Raw { tokens, .. } =>
            check_qualification_units(precision, prefill, [tokens.len()])?,
    }
    Ok(())
}

fn run_blocking(args: GoldenArgs) -> Result<()> {
    args.validate_draft_modes()?;
    let target_prefill = mul1_prefill::qualification_precision()?;
    if target_prefill.is_some() {
        ensure!(args.split_device.is_none() && !args.decode
            && args.resume_at.is_empty() && args.draft.is_none(),
            "Ergo MUL1 qualification requires a TP1 prefill golden without a drafter");
    }
    let kv = args.runtime_formats(
        std::env::var("CUTEAFD_WIP_ERGO_BMS").as_deref() == Ok("ON"),
        target_prefill.is_some(),
    )?;
    if args.check_headers {
        return check_headers_only(&args, kv, target_prefill);
    }
    let physical = args.devices();
    let gpus = physical.len();
    ensure!(
        physical.iter().all(|&id| id >= 0) && (gpus == 1 || physical[0] != physical[1]),
        "Ergo physical devices must be nonnegative and distinct"
    );
    let native_lib = args
        .native_lib
        .clone()
        .unwrap_or_else(|| PathBuf::from("/opt/cuteafd/lib/libcuteafd_native.so"));
    let view = args
        .attention
        .selected_view
        .clone()
        .map(Ok)
        .unwrap_or_else(|| args.attention.select(&args.snapshot))?;
    args.attention.validate_view(&view)?;
    crate::cli::publish_core_view(&view);

    let input = cuteafd_loader_plan::plan::PlanInput::open_view_with_families(&view, cuteafd_loader_ergo::FAMILIES)?;
    let cfg = ErgoConfig::from_hf(&input.checkpoint().config)?;
    cfg.release_geometry()?;
    let golden_dir = args
        .golden
        .as_ref()
        .context("ergo-golden requires --golden <DIR> (unless --check-headers)")?;
    let source = open_reference(golden_dir, args.window.as_deref(), cfg.vocab_size)?;

    let tap_record = match &args.dump_taps {
        Some(_) => Some(std::rc::Rc::new(super::draft::TapRecord::new(
            draft_window_tokens(&source)?.len(),
            cfg.hidden,
            *physical.last().context("Ergo golden has no device")?,
        ))),
        None => None,
    };
    let prefill = args.prefill()?;
    let (max_sequences, prefix) = golden_prefix_setup(!args.resume_at.is_empty());

    if let Some(precision) = target_prefill {
        check_mul1_reference(precision, view.mode(), prefill, &source)?;
        eprintln!("ergo-golden: qualifying TP1 MUL1 {precision:?} prefill");
    }
    let bms_golden = args.bms_package(&input, kv)?;
    let req = RuntimeRequest {
        bms_golden,
        target_prefill,
        snapshot: &args.snapshot,
        native_lib: &native_lib,
        manifest: &args.manifest,
        physical: &physical,
        peers: &args.peers,
        pool_tokens: args.pool_tokens,
        max_context: args.max_context,
        rtx_expert_layers: args.rtx_expert_layers,
        max_sequences,
        decode_rows: args.decode_rows,
        prefill,
        // One sequence at a time: no packed prefill to cap.
        packing: Default::default(),
        kv,
        decode_graphs: args.decode_graphs(),
        decode_graph_buckets: args.decode_graph_buckets,
        graph_reserve_census: false,
        prefix: &prefix,
        embed_placement: args.embed_placement,
        mark_slots: None,
        device_sampling: false,
        draft: args.draft.as_deref().map(|snapshot| super::draft::DraftArgs {
            snapshot,
            kv_cache: args.draft_kv_cache,
            fp8: args.draft_fp8,
        }),
        tap_record: tap_record.clone(),
    };

    with_runtime(
        &input,
        &req,
        |_, _, _, _, _, _, _| Ok(()),
        |cfg, adapter, library, meta, _, _, _| {
            if let (Some(dir), Some(record)) = (&args.dump_taps, &tap_record) {
                return run_dump_taps(&args, cfg, adapter, draft_window_tokens(&source)?, record, dir);
            }
            if let Some(oracle) = &args.draft_oracle {
                return run_draft_oracle(cfg, adapter, golden_dir, draft_window_tokens(&source)?, oracle);
            }
            if !args.resume_at.is_empty() {
                let mut tokens = match &source {
                    ReferenceSource::Published { windows, .. } => {
                        let mut joined = Vec::new();
                        let max_resume = args
                            .resume_at
                            .iter()
                            .copied()
                            .max()
                            .unwrap_or(0)
                            + args.resume_rows;
                        for w in windows {
                            joined.extend_from_slice(&w.tokens);
                            if joined.len() >= max_resume {
                                break;
                            }
                        }
                        joined
                    }
                    ReferenceSource::Raw { tokens, .. } => tokens.clone(),
                };
                let max_resume = args
                    .resume_at
                    .iter()
                    .copied()
                    .max()
                    .unwrap_or(0)
                    + args.resume_rows;
                if tokens.len() < max_resume && !tokens.is_empty() {
                    let base = tokens.clone();
                    while tokens.len() < max_resume {
                        tokens.extend_from_slice(&base);
                    }
                    tokens.truncate(max_resume);
                }
                return run_resume_check(&args, cfg, adapter, library, &tokens);
            }
            match &source {
                ReferenceSource::Published { reference, dataset, windows } => run_published(
                    &args,
                    cfg,
                    adapter,
                    library,
                    meta,
                    &view,
                    input.checkpoint(),
                    reference,
                    dataset,
                    windows,
                    kv,
                ),
                ReferenceSource::Raw { window_dir, tokens } => {
                    run_raw_window(&args, cfg, adapter, library, meta, window_dir, tokens)
                }
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser as _;

    #[derive(clap::Parser)]
    struct Cmd {
        #[command(flatten)]
        args: GoldenArgs,
    }

    #[test]
    fn bms_golden_requires_an_explicit_eager_wip() -> Result<()> {
        let parse = |format, extra: &[&str]| {
            let mut argv = vec!["ergo-golden", "--snapshot", "/s", "--golden", "/g", "--gqa-kv-cache", format];
            argv.extend_from_slice(extra);
            Cmd::try_parse_from(argv).map(|cmd| cmd.args)
        };
        for format in ["i4m", "i8:i4m"] {
            let args = parse(format, &[
                "--decode", "--decode-graphs", "false", "--decode-graph-buckets", "off",
                "--peers", "127.0.0.1:1234", "--swa-kv-cache", "i8", "--decode-rows", "64",
                "--max-context-tokens", "16384", "--pool-tokens", "32768", "--prefill-units", "2048",
                "--nll", "--window", "all-quick", "--core-view", "k6-compact",
            ])?;
            assert!(parse(format, &["--swa-kv-cache", "i4m"]).is_err());
            assert!(args.runtime_formats(false, false).is_err());
            assert!(args.runtime_formats(true, true).is_err());
            let kv = args.runtime_formats(true, false)?;
            let mut headers = args;
            headers.check_headers = true;
            assert_eq!(headers.runtime_formats(true, false)?, kv);
            assert!(headers.runtime_formats(false, false).is_err());
            assert!(headers.runtime_formats(true, true).is_err());
            assert_eq!(kv.full.label(), format);
            assert_eq!(kv.sliding, ErgoKvFormats::DEFAULT.sliding);
            for extra in [
                &["--split-device", "1"][..],
                &["--decode-graphs", "true"], &["--decode-graph-buckets", "on"],
                &["--swa-kv-cache", "i4"], &["--draft", "/d", "--dump-taps", "/t"],
            ] {
                assert!(parse(format, extra)?.runtime_formats(true, false).is_err(), "{extra:?}");
            }
        }
        for format in ["i4mr", "i8:i4mr", "i4"] {
            assert!(parse(format, &[])?.runtime_formats(true, false).is_err());
        }
        let dir = tempfile::tempdir()?;
        let path = cuteafd_loader_placement::plan::testing::write_ergo_installed_inventory(dir.path());
        let inventory = serde_json::from_slice(&std::fs::read(path)?)?;
        assert!(BmsGolden::new(std::sync::Arc::new(inventory)).is_err());
        let ordinary = parse("i8", &[])?;
        assert_eq!(ordinary.runtime_formats(true, false)?, ordinary.kv_formats()?);
        Ok(())
    }

    #[test]
    #[ignore = "requires private Ergo BMS coordinator manifest, MC snapshot and fidelity set"]
    fn bms_headers_with_sealed_coordinator() -> Result<()> {
        let snapshot = std::env::var("CUTEAFD_GOLDEN_SNAPSHOT")?;
        let manifest = std::env::var("CUTEAFD_PROGRAM_MANIFEST")?;
        let golden = std::env::var("CUTEAFD_GOLDEN_FIXTURES")?;
        for format in ["i4m", "i8:i4m"] {
            let args = Cmd::try_parse_from([
                "ergo-golden", "--snapshot", &snapshot, "--manifest", &manifest, "--golden", &golden,
                "--check-headers", "--decode", "--decode-graphs", "false", "--decode-graph-buckets", "off",
                "--gqa-kv-cache", format, "--core-view", "k6-compact", "--prefill-units", "2048",
                "--window", "all-quick", "--nll", "--decode-rows", "64",
                "--peers", "127.0.0.1:19582,127.0.0.2:19582,127.0.0.3:19582,127.0.0.4:19582,127.0.0.5:19582,127.0.0.6:19582",
            ])?.args;
            run_blocking(args)?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the published Ergo independent-window reference"]
    fn installed_mul1_published_tier() -> Result<()> {
        let dir = PathBuf::from(std::env::var("CUTEAFD_ERGO_REFERENCE_CONFIG")?);
        let ReferenceSource::Published { reference, dataset, windows } =
            open_reference(&dir, Some("all-quick"), 262_144)? else {
                anyhow::bail!("published reference required")
            };
        assert_eq!(dataset["qualification"], "reference");
        assert_eq!(dataset["root_checkpoint"]["id"], fidelity_dataset::ERGO_ROOT);
        assert_eq!(dataset["text_checkpoint"], reference.checkpoint);
        fn rows(w: &Window) -> impl Iterator<Item = (&str, usize)> {
            w.positions.iter().map(|p| (w.id.as_str(), p.pos))
        }
        assert_eq!(published_tier(&reference, &windows, windows.iter().flat_map(rows))?, "quick");
        let ids: Vec<_> = reference.windows.iter().rev().map(|w| w.id.as_str()).collect();
        assert!(select_windows(&reference, Some(&format!("{0},{0}", ids[0]))).is_err());
        let all = select_windows(&reference, Some(&ids.join(",")))?;
        let keys = all.iter().flat_map(rows).collect::<Vec<_>>();
        assert_eq!(keys.len(), 32_768);
        assert_eq!(published_tier(&reference, &all, keys.iter().copied())?, "full");
        assert!(published_tier(&reference, &all, keys.iter().copied().skip(1)).is_err());
        Ok(())
    }

    #[test]
    fn mul1_qualification_requires_a_routed_unit() -> Result<()> {
        use mul1_prefill::{Precision::{A8, A16}, ROUTE_MIN_ROWS};
        let args = Cmd::try_parse_from([
            "ergo-golden", "--snapshot", "/s", "--golden", "/g", "--prefill-units", "2048",
        ])?.args;
        let plan = args.prefill()?;
        check_qualification_units(A8, plan, [1])?;
        assert!(check_qualification_units(A16, plan, [1, ROUTE_MIN_ROWS - 1]).is_err());
        check_qualification_units(A16, plan, [1, ROUTE_MIN_ROWS])
    }

    #[test]
    fn check_headers_runs_cpu_only_for_mxfp4_and_mc_snapshots() -> Result<()> {
        for is_mc in [false, true] {
            let dir = tempfile::tempdir()?;
            if is_mc {
                cuteafd_loader_ergo::plan::testing::write_ergo_mc_snapshot(dir.path());
            } else {
                cuteafd_loader_placement::plan::testing::write_ergo_mxfp4_snapshot(dir.path());
            }
            let manifest = cuteafd_loader_placement::plan::testing::write_ergo_installed_inventory(dir.path());
            let args = Cmd::try_parse_from([
                "ergo-golden",
                "--snapshot",
                dir.path().to_str().unwrap(),
                "--manifest",
                manifest.to_str().unwrap(),
                "--check-headers",
            ])?
            .args;
            let mut args = args;
            args.gqa_kv_cache = "i4m".parse()?;
            let kv = args.runtime_formats(true, false)?;
            let err = check_headers_only(&args, kv, None).unwrap_err();
            assert!(err.to_string().contains("complete SM120 WIP coordinator package")
                || err.to_string().contains("incomplete Ergo BMS WIP inventory"), "{err}");
            args.manifest = dir.path().join("absent.json");
            assert!(check_headers_only(&args, kv, None).is_err());
            args.gqa_kv_cache = "i8".parse()?;
            args.manifest = manifest;
            let err = check_headers_only(&args, args.runtime_formats(false, true)?, Some(mul1_prefill::Precision::A8)).unwrap_err();
            assert!(err.to_string().contains("Ergo MUL1 qualification requires --golden"), "{err}");
            run_blocking(args)?;
        }
        Ok(())
    }

    /// #530 §9.2a: the drafter checks' flags parse only in their own combinations.
    #[test]
    fn drafter_check_flags_need_a_drafter_and_exclude_scoring_modes() -> Result<()> {
        let parse = |extra: &[&str]| {
            let mut argv = vec!["ergo-golden", "--snapshot", "/s", "--golden", "/g"];
            argv.extend_from_slice(extra);
            Cmd::try_parse_from(argv).map(|cmd| cmd.args)
        };
        let dump = parse(&["--draft", "/d", "--dump-taps", "/t", "--tap-reference", "/r"])?;
        assert_eq!(dump.draft_kv_cache, cuteafd_core::GqaPlaneKvLayout::Bf16);
        assert!(!dump.draft_fp8 && dump.validate_draft_modes().is_ok());
        let oracle = parse(&["--draft", "/d", "--draft-oracle", "/o", "--draft-kv-cache", "fp8"])?;
        assert_eq!(oracle.draft_kv_cache, cuteafd_core::GqaPlaneKvLayout::Fp8);
        assert!(oracle.validate_draft_modes().is_ok());
        // A drafter alone has nothing to run.
        assert!(parse(&["--draft", "/d"])?.validate_draft_modes().is_err());
        assert!(parse(&[])?.validate_draft_modes().is_ok());
        for refused in [
            &["--dump-taps", "/t"][..],
            &["--draft-oracle", "/o"],
            &["--draft", "/d", "--tap-reference", "/r"],
            &["--draft-kv-cache", "fp8"],
            &["--draft", "/d", "--dump-taps", "/t", "--draft-oracle", "/o"],
            &["--draft", "/d", "--dump-taps", "/t", "--nll"],
            &["--draft", "/d", "--draft-oracle", "/o", "--resume-at", "64"],
            &["--draft", "/d", "--draft-oracle", "/o", "--decode"],
        ] {
            assert!(parse(refused).is_err(), "{refused:?} must refuse");
        }
        Ok(())
    }

    #[test]
    fn golden_mark_slots_match_between_admission_and_prefix_cache() -> Result<()> {
        use crate::families::ergo::prefix::{ErgoPrefix, RankCache};
        use cuteafd_core::GqaRowServingLayout;
        use cuteafd_engine::prefix::{MarkSlot, PrefixFamily as _};
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;

        let cfg = ErgoConfig::from_hf(&cuteafd_loader_placement::plan::testing::ergo_config())?;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.extent_only(&library)?;
        for gpu in 0..2 {
            fixture.configure_memory(&library, gpu, 8 << 30)?;
        }

        // Guard against reverting RuntimeRequest to mark_slots: Some(4) or run_resume_check to lanes = 1.
        let golden_src = include_str!("golden.rs").split("\n#[cfg(test)]").next().unwrap();
        let req_block = golden_src
            .split("let req = RuntimeRequest {")
            .nth(1)
            .and_then(|s| s.split("with_runtime(").next())
            .context("RuntimeRequest block missing in golden.rs")?;
        assert!(
            req_block.contains("mark_slots: None,"),
            "ergo-golden RuntimeRequest must leave mark_slots: None"
        );
        let resume_fn = golden_src
            .split("fn run_resume_check<")
            .nth(1)
            .and_then(|s| s.split("\n/// ").next())
            .context("run_resume_check missing in golden.rs")?;
        assert!(
            resume_fn.contains("let lanes = adapter.geometry().slots;")
                && resume_fn.contains("adapter.prefix_cache(&prefix_args, lanes)?"),
            "run_resume_check must pass admitted lanes (= max_sequences) to prefix_cache"
        );
        let serve_src = include_str!("serve.rs").split("\n#[cfg(test)]").next().unwrap();
        assert!(
            serve_src.contains("let mark_slots = req.mark_slots.unwrap_or_else(|| {"),
            "serve.rs admission mark_slots derivation changed"
        );

        for gpus in [1usize, 2] {
            for sliding in [
                GqaRowServingLayout::I8,
                GqaRowServingLayout::Fp8,
                GqaRowServingLayout::Bf16,
            ] {
                let cache_layout = ErgoCacheLayout::with_formats(&cfg, gpus, sliding, sliding)?;
                let admitted_mark_bytes = cache_layout.total_mark_bytes as usize;

                for (resume, expected_slots) in [(false, 0usize), (true, 10usize)] {
                    let (max_sequences, prefix) = golden_prefix_setup(resume);
                    if resume { assert_eq!(prefix.prefix_cache_min_tokens, 1); }
                    // Mirrors serve.rs::with_runtime (`req.mark_slots = None`).
                    let mark_slots: Option<usize> = None;
                    let admitted_slots = mark_slots.unwrap_or_else(|| {
                        prefix.mark_rule(max_sequences).slots(admitted_mark_bytes)
                    });
                    assert_eq!(admitted_slots, expected_slots, "gpus={gpus} {sliding:?} resume={resume}");
                    if resume {
                        assert_ne!(admitted_slots, 4, "must not undercharge to legacy Some(4)");
                    }

                    let mut streams = Vec::with_capacity(gpus);
                    let mut rank_caches = Vec::with_capacity(gpus);
                    let mut readers = Vec::with_capacity(gpus);
                    for gpu in 0..gpus {
                        let device = crate::shared::memory::device::Device {
                            library: &library,
                            id: gpu as i32,
                        };
                        let stream = crate::shared::memory::device::Stream::new(device)?;
                        rank_caches.push(RankCache::allocate(
                            device,
                            &cfg,
                            &cache_layout,
                            max_sequences,
                            1,
                        )?);
                        readers.push(vec![crate::shared::prefix::Reader {
                            device: device.id,
                            stream: stream.raw,
                        }]);
                        streams.push(stream);
                    }

                    let (family, cache) = ErgoPrefix::create_cache(
                        &cfg,
                        &rank_caches,
                        readers,
                        &prefix,
                        max_sequences,
                        1024,
                        0,
                        None,
                    )?;
                    let allocated_slots = cache.stats().mark_slots;
                    assert_eq!(
                        admitted_slots, allocated_slots,
                        "admission ({admitted_slots}) and prefix_cache ({allocated_slots}) disagree for gpus={gpus} {sliding:?} resume={resume}"
                    );
                    if allocated_slots > 0 {
                        let segs = family.mark_segments(MarkSlot(0));
                        assert_eq!(segs.len(), gpus);
                        let per_slot_bytes: usize = segs.iter().map(|s| s.bytes).sum();
                        assert_eq!(per_slot_bytes, admitted_mark_bytes);
                    }
                    drop(cache);
                    drop(family);
                    drop(rank_caches);
                    drop(streams);
                }
            }
        }
        Ok(())
    }

}
