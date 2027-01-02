//! `muse-glimmer-golden`: byte-exact `N=1` vs `N` logits + committed KV cache verification,
//! wide prefill (`rows > decode_rows`, up to 4096) and packed multi-sequence prefill checks,
//! non-vacuous bucketed decode-graph parity (including rung `1` and multi-sequence steps),
//! prefill-vs-decode split-KV rounding check past 1,024 keys, exact prefix-restore check
//! against prefilled source (and cold `N=1` within single-split bounds), and optional
//! reference NLL/KL scoring for BF16 and FITQ2-K6 Muse-Glimmer checkpoints.
use super::{
    backend::{DraftState, Glimmer, Media},
    engine::{view, Engine, Kv, Rank},
    live_rows,
    prefix::Placement,
    programs::AttentionProgramFilter,
    serve::resolve_kv,
    startup::FitqProgramFilter,
    weights::{ExactProjections, Weights},
};
use crate::shared::{
    bms_seal::{commit_seals, seal_commits},
    decode_graph::{self, device::Cycle, DecodeGraphBuckets, DecodeGraphState, LiveDecodeRequirements},
    golden_kv,
    golden_scores::{read_u32_bin, score_window_direct_tail, ReferenceRows, RowMetrics},
    memory::{
        device::{Device, Stream},
        weight_arena::DeviceWeightArena,
    },
    prefill_packing::PackingMode,
    prefix::PrefixArgs,
    qwen::scheduler::{self, Backend as _},
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_api::openai::NativeRequest;
use cuteafd_bench::{fidelity_dataset, reference::Window};
use cuteafd_core::{
    memory_layout::ArenaTag, GqaKvFormat, KvPrecision, KvRecords, KV_BMS_SEAL_ROWS,
};
use cuteafd_engine::{
    media::{EncodeJob, RequestMedia},
    prefix::{MarkSlot, PrefixFamily, RefPagePool},
};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_muse_glimmer::{
    families::muse_glimmer::{
        Checkpoint, Config, KvLayout, Layer, MuseKvFormats, GLIMMER_DEFAULT_KV, PAGE_ROWS,
    },
    plan::admission,
};
use cuteafd_loader_placement::{
    placement::graph_reserve,
    plan::{fitq_decode, fitq_prefill},
};
use cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs::File,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    rc::Rc,
};

const FAMILY: &str = "muse_glimmer";
const DEFAULT_DECODE_ROWS: usize = 64;
const MAX_DECODE_ROWS: usize = 512;
const DEFAULT_PREFILL_ROWS: usize = 4096;
const MAX_PREFILL_ROWS: usize = 4096;
/// Retain exact host f32 rows for detailed first-column diff diagnostics up to this count
/// (~395 MiB at 512 × 202,048 × 4 B); longer sequences compare streaming per-row SHA-256 digests.
const EXACT_DETAIL_ROW_LIMIT: usize = 512;
const DEFAULT_GRAPH_RESERVE_BYTES: u64 = 64 << 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum CompareRoute {
    /// Compare serial `N=1` against `Cycle::Prefill` (`prefill_device`) in chunks of `N`
    /// (plus an automatic wide prefill unit > `decode_rows` up to `prefill_rows` when eligible).
    Prefill,
    /// Compare serial `N=1` against eager decode (`score_device`) in chunks of `N`.
    Decode,
    /// Compare serial `N=1` against a 2-sequence `prefill_packed` unit (up to `prefill_rows`).
    Packed,
    /// Run both `prefill` (including wide prefill unit) and `decode` `N=1` vs `N` comparisons.
    Both,
    /// Run `prefill` (including wide prefill unit), `decode`, and `packed` comparisons.
    All,
}

impl CompareRoute {
    fn label(self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Decode => "decode",
            Self::Packed => "packed",
            Self::Both => "both",
            Self::All => "all",
        }
    }

    fn includes_prefill(self) -> bool {
        matches!(self, Self::Prefill | Self::Both | Self::All)
    }

    fn includes_decode(self) -> bool {
        matches!(self, Self::Decode | Self::Both | Self::All)
    }

    fn includes_packed(self) -> bool {
        matches!(self, Self::Packed | Self::All)
    }
}

#[derive(Debug, Clone, clap::Args)]
pub struct GoldenArgs {
    #[command(flatten)]
    pub attention: crate::shared::cli::CoreViewArgs,
    /// Checkpoint snapshot directory (BF16 or FITQ2-K6 dense).
    #[arg(long)]
    pub snapshot: PathBuf,
    /// Native coordinator shared library (required unless `--check-headers`).
    #[arg(long, env = "CUTEAFD_NATIVE_LIB")]
    pub native_lib: Option<PathBuf>,
    /// Program manifest path (required for both BF16 ordered-K16 projections and FITQ2-K6).
    #[arg(long, default_value = "/opt/cuteafd/share/PROGRAMS.json")]
    pub manifest: PathBuf,
    /// Primary CUDA device index.
    #[arg(long, default_value_t = 0)]
    pub device: i32,
    /// Optional second CUDA device index for 2× RTX TP2 head-split execution
    /// (accepted as a flag and verified in CPU `--check-headers`; live TP2 GPU qualification pending).
    #[arg(long)]
    pub split_device: Option<i32>,
    /// Full-attention KV cache format (`bf16`, `fp8`, `i8`, `i8:i4`, `i4`, `i8:i4m`, `i4m`,
    /// `i8:i4mr`, `i4mr`).
    #[arg(long = "gqa-kv-cache", default_value = GLIMMER_DEFAULT_KV.full.label())]
    pub kv_cache: GqaKvFormat,
    /// Sliding-window (2048) KV cache format (`bf16`, `fp8`, `i8`).
    #[arg(long = "swa-kv-cache", default_value = GLIMMER_DEFAULT_KV.sliding.label())]
    pub swa_kv_cache: KvPrecision,
    /// Decode/verify lane width (`auto` = 64, or explicit `1..=128`).
    #[arg(long, default_value = "auto")]
    pub decode_rows: DecodeRowsSetting,
    /// Admitted single-wave prefill unit capacity (`1..=4096`, default `4096`).
    #[arg(long, default_value_t = DEFAULT_PREFILL_ROWS)]
    pub prefill_rows: usize,
    /// Dense FITQ2-K6 prefill activation precision (`exact` default so bytewise `--route both`
    /// compares exact A16 against the exact A16 `N=1` reference arm cleanly; pass `auto`, `int8`,
    /// or `core:int8` to exercise INT8 prefill explicitly. Bytewise `prefill`, `packed`, `both`,
    /// `all`, and `--prefix-check-at` compare against the exact A16 `N=1` decode arm and therefore
    /// refuse INT8 prefill — pair `--exl3-prefill int8` with `--route decode`, or use
    /// `cuteafd bench` fidelity scoring to qualify INT8 prefill).
    #[arg(long = "exl3-prefill", env = "CUTEAFD_EXL3_PREFILL", default_value = "exact")]
    pub fitq_prefill: fitq_prefill::Request,
    /// Dense FITQ2-K6 decode activation precision (`exact` default in `muse-glimmer-golden` so
    /// bytewise `--route both` compares exact A16 prefill against exact A16 decode cleanly; pass
    /// `auto`, `int8`, or `core:int8` to exercise INT8 decode).
    #[arg(long = "exl3-decode", env = "CUTEAFD_EXL3_DECODE", default_value = "exact")]
    pub fitq_decode: fitq_decode::Request,
    /// Token input file: LE u32 `.bin`, JSON array `[u32, ...]`, or JSON object with
    /// `"tokens"` / `"pilot_input_ids"`.
    #[arg(long, conflicts_with = "golden")]
    pub tokens: Option<PathBuf>,
    /// Second distinct prompt for a packed unit spanning the second SWA ring wrap.
    /// Both tails must fit together in --prefill-rows. Checks both against isolated prefill.
    #[arg(long, requires = "tokens")]
    pub packed_peer_tokens: Option<PathBuf>,
    /// Golden reference directory (`tokens.bin` + optional `logits.bin`, `windows.json`, or `manifest.json`).
    #[arg(long)]
    pub golden: Option<PathBuf>,
    /// Optional window ID or subdirectory inside `--golden`.
    #[arg(long)]
    pub window: Option<String>,
    /// Truncate the loaded token sequence to at most this many tokens (`>= 2`).
    #[arg(long)]
    pub max_tokens: Option<usize>,
    /// Validate checkpoint headers, weight layout (BF16/FITQ2-K6), KV geometry, and planned
    /// `kv_records` on CPU without CUDA.
    #[arg(long)]
    pub check_headers: bool,
    /// Batch/chunk width(s) to compare byte-for-byte against serial `N=1` on both logits and
    /// committed KV state. Requires `N >= 2` for eager-only comparisons, and also allows `N = 1`
    /// when `--check-decode-graphs true` to verify rung 1 (`DecodeGraph(N=1)` vs eager `N=1`).
    /// Defaults to `[min(max_batch, compare_rows)]`.
    #[arg(long = "batch-widths", value_delimiter = ',')]
    pub batch_widths: Vec<usize>,
    /// Execution route(s) to compare against `N=1`: `prefill`, `decode`, `packed`, `both`, or `all`.
    #[arg(long, value_enum, default_value_t = CompareRoute::Both)]
    pub route: CompareRoute,
    /// Leading prompt tokens to prefill identically before starting the `N=1` vs `N` comparison
    /// (0 compares the full sequence; nonzero enables fast checks across SWA wrap points such as
    /// 2048 or `ring_rows`).
    #[arg(long, default_value_t = 0)]
    pub prefix_len: usize,
    /// Verify byte-identical committed KV state (full NoPE pages + wrapped SWA rings + BMS
    /// open-page staging) alongside logits for every `N=1` vs `N` comparison.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub check_kv: bool,
    /// Also verify graph-captured and graph-replayed decode against eager `N=1` (both logits and KV).
    /// Refuses `CUTEAFD_GPU_GRAPH_RESERVE=0` and asserts real graph residency and launch telemetry.
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub check_decode_graphs: bool,
    /// Decode-graph bucket mode (`auto`, `on`, or `off`) when `--check-decode-graphs true`.
    #[arg(long, value_enum, default_value_t = DecodeGraphBuckets::Auto)]
    pub decode_graph_buckets: DecodeGraphBuckets,
    /// Also verify 2-sequence `prefill_packed` units (automatically enabled by `--route packed` or
    /// `--route all`).
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub check_packed_prefill: bool,
    /// Optional prefix-restore check boundary `P`: capture at `P`, fork/restore into a fresh slot
    /// (zeroing only private forked pages before `copy_rows`), assert byte-identical KV state at `P`,
    /// and compare continuation logits + final KV bytes against the warm prefilled source (always
    /// 0-bit byte-identical) and cold `N=1` (0-bit exact when `P <= 1024` or `prefix_len >= P`;
    /// split-KV rounding metrics past 1,024 keys).
    #[arg(long)]
    pub prefix_check_at: Option<usize>,
    /// Also verify concurrent multi-sequence batched decode/verify steps (3 sequences across
    /// distinct slots/pages hitting multiple bucket rungs, eager and graphed) bitwise against
    /// isolated single-sequence `N=1` for both logits and committed KV bytes.
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub check_multi_seq: bool,
    /// Also verify single-split `Cycle::Prefill` against token-by-token split-KV
    /// `DecodeEager(N=1)`: asserts every row `< 1024` is 0-bit exact (non-vacuous via
    /// `decode_rows` prefill chunks) and checks wide `Cycle::Prefill` rows `>= 1024`
    /// for logit cosine, unbiased NLL parity, and (on low-entropy windows) strict KL/top-1.
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub check_prefill_rounding: bool,
    /// Run the zero-dilution synthetic sharp-K/V SWA `window = 2048` boundary kernel test
    /// (`qk_norm_rope_swa`, `swa_commit`, `attention_swa_prefill`, 2-split `attention_swa_decode`,
    /// and `*_live` decode twins when present) at `pos = ring_rows + 3`. Fails decisively on
    /// window 2047/2049/2112, RoPE off-by-one, causal leak, stale ring wrap, dropped 64-key
    /// pages, or any dropped key. Can run standalone without `--tokens`/`--golden` (no 30B weights).
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub check_swa_window_edge: bool,
    /// Compute NLL / KL / top-1 metrics when `--golden` provides reference logits or a fidelity set.
    #[arg(long)]
    pub nll: bool,
    /// Output directory for flat LE f32 `logits.bin`, `kv-records.json`, and `summary.json`
    /// (compatible with `scripts/bench/golden-run.py --compare-logits`).
    #[arg(long, hide = true)]
    pub save_logits: Option<PathBuf>,
    /// Output directory for `summary.json`, `kv-records.json`, and (when `--save-logits` is unset)
    /// `logits.bin`.
    #[arg(long)]
    pub dump_dir: Option<PathBuf>,
}

impl GoldenArgs {
    pub fn devices(&self) -> Vec<i32> {
        std::iter::once(self.device)
            .chain(self.split_device)
            .collect()
    }

    pub fn kv_formats(&self) -> Result<MuseKvFormats> {
        resolve_kv(Some(self.kv_cache), Some(self.swa_kv_cache))
    }

    pub fn resolved_decode_rows(&self) -> Result<usize> {
        let rows = self
            .decode_rows
            .as_option()
            .map(|v| v as usize)
            .unwrap_or(DEFAULT_DECODE_ROWS);
        ensure!(
            (1..=MAX_DECODE_ROWS).contains(&rows),
            "muse-glimmer-golden --decode-rows ({rows}) must be in 1..={MAX_DECODE_ROWS}"
        );
        Ok(rows)
    }

    fn runs_packed(&self) -> bool {
        self.route.includes_packed() || self.check_packed_prefill
    }

    fn needs_batch_widths(&self) -> bool {
        self.route.includes_prefill() || self.route.includes_decode() || self.check_decode_graphs
    }

    fn max_batch_width(&self, decode_width: usize) -> usize {
        if matches!(self.route, CompareRoute::Prefill | CompareRoute::Packed)
            && !self.check_decode_graphs
        {
            self.prefill_rows
        } else {
            decode_width
        }
    }

    fn min_batch_width(&self) -> usize {
        if self.check_decode_graphs {
            1
        } else {
            2
        }
    }

    fn validate_common(&self) -> Result<(Vec<i32>, usize, usize, MuseKvFormats)> {
        ensure!(
            self.device >= 0
                && self
                    .split_device
                    .is_none_or(|d| d >= 0 && d != self.device),
            "muse-glimmer-golden requires distinct nonnegative coordinator devices"
        );
        if let Some(limit) = self.max_tokens {
            ensure!(
                limit >= 2,
                "muse-glimmer-golden --max-tokens must be at least 2"
            );
        }
        let devices = self.devices();
        let width = self.resolved_decode_rows()?;
        let prefill = self.prefill_rows;
        ensure!(
            (1..=MAX_PREFILL_ROWS).contains(&prefill),
            "muse-glimmer-golden --prefill-rows ({prefill}) must be in 1..={MAX_PREFILL_ROWS}"
        );
        admission::resolve_buckets(
            self.decode_graph_buckets.into(),
            devices.len(),
            self.check_decode_graphs,
            width as u32,
        )?;
        if self.packed_peer_tokens.is_some() {
            ensure!(
                self.runs_packed() && self.check_kv,
                "--packed-peer-tokens requires a packed route and --check-kv true"
            );
        }
        if self.runs_packed() {
            ensure!(
                width >= 2 && prefill >= 2,
                "muse-glimmer-golden packed prefill requires --decode-rows >= 2 and --prefill-rows >= 2"
            );
        }
        if self.check_multi_seq {
            ensure!(
                width >= 4,
                "muse-glimmer-golden --check-multi-seq requires --decode-rows >= 4"
            );
        }
        let formats = self.kv_formats()?;
        let max_batch = self.max_batch_width(width);
        let min_batch = self.min_batch_width();
        for &n in &self.batch_widths {
            ensure!(
                (min_batch..=max_batch).contains(&n),
                "muse-glimmer-golden --batch-widths entry {n} must be in {min_batch}..={max_batch} (N=1 requires --check-decode-graphs true)"
            );
        }
        if self.batch_widths.is_empty() && self.needs_batch_widths() {
            ensure!(
                max_batch >= min_batch,
                "muse-glimmer-golden needs batch capacity >= {min_batch} (got {max_batch})"
            );
        }
        Ok((devices, width, prefill, formats))
    }
}

#[derive(Debug, Clone)]
enum ReferenceSource {
    None,
    RawLogits {
        path: PathBuf,
        rows: usize,
        vocab: usize,
    },
    WindowSet {
        logits_path: PathBuf,
        positions: Vec<usize>,
        roles: Vec<String>,
        vocab: usize,
    },
    PublishedWindow(Window),
}

#[derive(Debug, Clone)]
struct LoadedInput {
    label: String,
    tokens: Vec<u32>,
    reference: ReferenceSource,
}

#[derive(Deserialize)]
struct RawWindowsFile {
    windows: Vec<RawWindowEntry>,
}

#[derive(Deserialize)]
struct RawWindowEntry {
    id: String,
    tokens: Vec<u32>,
    #[serde(default)]
    roles: Vec<String>,
}

#[derive(Deserialize)]
struct RawWindowMeta {
    id: String,
    positions: Vec<usize>,
    vocab: usize,
}

fn parse_tokens_file(path: &Path, vocab: usize) -> Result<Vec<u32>> {
    let tokens = if path.extension().and_then(|e| e.to_str()) == Some("bin") {
        read_u32_bin(path)?
    } else {
        let raw = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let value: serde_json::Value = serde_json::from_slice(&raw)
            .with_context(|| format!("parsing JSON {}", path.display()))?;
        let array = if let Some(arr) = value.as_array() {
            arr
        } else if let Some(arr) = value.get("tokens").and_then(|v| v.as_array()) {
            arr
        } else if let Some(arr) = value.get("pilot_input_ids").and_then(|v| v.as_array()) {
            arr
        } else {
            bail!(
                "{}: expected JSON array of token IDs or object with 'tokens'/'pilot_input_ids'",
                path.display()
            );
        };
        let mut out = Vec::with_capacity(array.len());
        for (i, item) in array.iter().enumerate() {
            let id = item
                .as_u64()
                .with_context(|| format!("{}: non-integer token at index {i}", path.display()))?;
            out.push(u32::try_from(id).context("token id exceeds u32")?);
        }
        out
    };
    validate_tokens(&tokens, vocab, &path.display().to_string())?;
    Ok(tokens)
}

fn validate_tokens(tokens: &[u32], vocab: usize, source: &str) -> Result<()> {
    ensure!(
        tokens.len() >= 2,
        "{source}: muse-glimmer-golden requires at least 2 tokens, got {}",
        tokens.len()
    );
    if let Some((idx, &bad)) = tokens
        .iter()
        .enumerate()
        .find(|(_, &t)| t as usize >= vocab)
    {
        bail!("{source}: token {bad} at index {idx} outside vocabulary {vocab}");
    }
    Ok(())
}

fn load_input(args: &GoldenArgs, cfg: &Config) -> Result<LoadedInput> {
    let mut loaded = if let Some(path) = &args.tokens {
        let tokens = parse_tokens_file(path, cfg.vocab_size)?;
        LoadedInput {
            label: path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "tokens".into()),
            tokens,
            reference: ReferenceSource::None,
        }
    } else if let Some(dir) = &args.golden {
        load_golden_dir(dir, args.window.as_deref(), cfg.vocab_size)?
    } else {
        bail!(
            "muse-glimmer-golden requires --tokens <PATH> or --golden <DIR> (unless --check-headers)"
        );
    };
    if let Some(limit) = args.max_tokens {
        if loaded.tokens.len() > limit {
            loaded.tokens.truncate(limit);
            if matches!(loaded.reference, ReferenceSource::PublishedWindow(_)) {
                loaded.reference = ReferenceSource::None;
            }
        }
    }
    ensure!(
        loaded.tokens.len() <= cfg.max_position_embeddings,
        "token sequence length {} exceeds checkpoint max_position_embeddings {}",
        loaded.tokens.len(),
        cfg.max_position_embeddings
    );
    validate_tokens(&loaded.tokens, cfg.vocab_size, &loaded.label)?;
    Ok(loaded)
}

fn load_golden_dir(dir: &Path, window: Option<&str>, vocab: usize) -> Result<LoadedInput> {
    if dir.join("manifest.json").is_file() {
        let bytes = std::fs::read(dir.join("manifest.json"))?;
        let manifest: serde_json::Value = serde_json::from_slice(&bytes)?;
        let reference = fidelity_dataset::load(dir, &manifest)?;
        ensure!(
            reference.vocab == vocab,
            "golden fidelity vocab {} != {vocab}",
            reference.vocab
        );
        let win = match window {
            Some(id) => reference
                .windows
                .into_iter()
                .find(|w| w.id == id)
                .with_context(|| format!("unknown golden window {id:?} in {}", dir.display()))?,
            None => reference
                .windows
                .into_iter()
                .next()
                .context("published fidelity set contains no windows")?,
        };
        ensure!(
            win.media.is_empty(),
            "muse-glimmer-golden text path requires a text-only window ({} carries media)",
            win.id
        );
        let label = win.id.clone();
        let tokens = win.tokens.clone();
        return Ok(LoadedInput {
            label,
            tokens,
            reference: ReferenceSource::PublishedWindow(win),
        });
    }
    if dir.join("windows.json").is_file() {
        let set: RawWindowsFile =
            serde_json::from_slice(&std::fs::read(dir.join("windows.json"))?)?;
        let win = match window {
            Some(id) => set
                .windows
                .into_iter()
                .find(|w| w.id == id)
                .with_context(|| format!("unknown window {id:?} in windows.json"))?,
            None => set
                .windows
                .into_iter()
                .next()
                .context("windows.json contains no windows")?,
        };
        let win_root = dir.join("golden/windows").join(&win.id);
        let reference =
            if win_root.join("meta.json").is_file() && win_root.join("logits.bin").is_file() {
                let meta: RawWindowMeta =
                    serde_json::from_slice(&std::fs::read(win_root.join("meta.json"))?)?;
                ensure!(
                    meta.id == win.id && meta.vocab == vocab,
                    "windows.json meta mismatch for {}",
                    win.id
                );
                ReferenceSource::WindowSet {
                    logits_path: win_root.join("logits.bin"),
                    positions: meta.positions,
                    roles: win.roles,
                    vocab,
                }
            } else {
                ReferenceSource::None
            };
        return Ok(LoadedInput {
            label: win.id,
            tokens: win.tokens,
            reference,
        });
    }
    let root = match window {
        Some(sub) => dir.join(sub),
        None => dir.to_path_buf(),
    };
    let tokens_path = root.join("tokens.bin");
    let tokens = if tokens_path.is_file() {
        read_u32_bin(&tokens_path)?
    } else if root.join("tokens.json").is_file() {
        parse_tokens_file(&root.join("tokens.json"), vocab)?
    } else {
        bail!(
            "golden directory {} has none of manifest.json, windows.json, tokens.bin, or tokens.json",
            root.display()
        );
    };
    let logits_path = root.join("logits.bin");
    let reference = if logits_path.is_file() {
        ReferenceSource::RawLogits {
            path: logits_path,
            rows: tokens.len(),
            vocab,
        }
    } else {
        ReferenceSource::None
    };
    let label = window.unwrap_or("raw").to_owned();
    Ok(LoadedInput {
        label,
        tokens,
        reference,
    })
}

fn resolved_batch_widths(
    requested: &[usize],
    compare_rows: usize,
    max_batch: usize,
    required: bool,
    allow_width_one: bool,
) -> Result<Vec<usize>> {
    ensure!(
        compare_rows > 0,
        "muse-glimmer-golden needs at least 1 token past --prefix-len"
    );
    if !required && requested.is_empty() {
        return Ok(Vec::new());
    }
    let min_batch = if allow_width_one { 1 } else { 2 };
    if requested.is_empty() {
        let default_n = max_batch.min(compare_rows);
        ensure!(
            default_n >= min_batch,
            "muse-glimmer-golden needs compare_rows >= {min_batch} and batch capacity >= {min_batch} (got compare_rows={compare_rows}, max_batch={max_batch})"
        );
        return Ok(vec![default_n]);
    }
    let mut out = Vec::with_capacity(requested.len());
    for &n in requested {
        ensure!(
            (min_batch..=max_batch).contains(&n),
            "muse-glimmer-golden batch width {n} must be in {min_batch}..={max_batch} (N=1 requires --check-decode-graphs true)"
        );
        if !out.contains(&n) {
            out.push(n);
        }
    }
    Ok(out)
}

fn default_graph_reserve_bytes(
    world: usize,
    layers: usize,
    bucketed: bool,
    decode_rows: usize,
    is_fitq: bool,
) -> Result<u64> {
    let admitted = admission::graph_policy(
        world,
        0,
        layers,
        true,
        bucketed,
        decode_rows,
        is_fitq,
        96 << 30,
    )?
    .0
    .bytes;
    Ok(admitted.max(DEFAULT_GRAPH_RESERVE_BYTES))
}

fn resolve_graph_policies_from(
    world: usize,
    check_decode_graphs: bool,
    default_reserve_bytes: u64,
    reserve_text: Option<&str>,
    extra_text: Option<&str>,
    cap_text: Option<&str>,
) -> Result<Vec<graph_reserve::Resolved>> {
    let policies = (0..world)
        .map(|rank| -> Result<_> {
            if check_decode_graphs {
                Ok(graph_reserve::resolve_envelope(
                    reserve_text,
                    extra_text,
                    cap_text,
                    rank,
                    default_reserve_bytes,
                )?)
            } else {
                Ok(graph_reserve::disabled(rank))
            }
        })
        .collect::<Result<Vec<_>>>()?;
    if check_decode_graphs {
        for (rank, policy) in policies.iter().enumerate() {
            ensure!(
                policy.bytes > 0,
                "muse-glimmer-golden --check-decode-graphs requires nonzero CUTEAFD_GPU_GRAPH_RESERVE on every selected RTX (rank {rank} resolved to 0 B)"
            );
        }
    }
    Ok(policies)
}

fn current_graph_policies(
    world: usize,
    layers: usize,
    check_decode_graphs: bool,
    bucketed: bool,
    decode_rows: usize,
    is_fitq: bool,
) -> Result<Vec<graph_reserve::Resolved>> {
    if !check_decode_graphs {
        return resolve_graph_policies_from(world, false, 0, None, None, None);
    }
    let default_reserve =
        default_graph_reserve_bytes(world, layers, bucketed, decode_rows, is_fitq)?;
    let reserve = graph_reserve::read_env("GPU_GRAPH_RESERVE")?;
    let extra = graph_reserve::read_env("GPU_GRAPH_RESERVE_EXTRA")?;
    let cap = graph_reserve::read_env("GPU_GRAPH_RESERVE_EXTRA_CAP")?;
    resolve_graph_policies_from(
        world,
        true,
        default_reserve,
        reserve.as_deref(),
        extra.as_deref(),
        cap.as_deref(),
    )
}

/// Accurate labels for decode-graph arms:
/// - When `Engine::prewarm(true)` already captured and proved residency, every width runs as a
///   genuine `decode_graph_replay`.
/// - When `GRAPH_PREWARM=off` deferred capture, any width that touches an unseen decode-graph
///   bucket runs `decode_graph_capture` followed by `decode_graph_replay`; widths whose bucket(s)
///   are already resident run `decode_graph_replay`.
fn graph_arm_labels(prewarmed: bool, introduces_unseen_bucket: bool) -> &'static [&'static str] {
    if prewarmed || !introduces_unseen_bucket {
        &["decode_graph_replay"]
    } else {
        &["decode_graph_capture", "decode_graph_replay"]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExecMode {
    Prefill,
    DecodeEager,
    DecodeGraph,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CompareArm {
    route_name: &'static str,
    mode: ExecMode,
    width: usize,
}

fn plan_compare_arms(
    route: CompareRoute,
    batch_widths: &[usize],
    compare_rows: usize,
    decode_width: usize,
    prefill_rows: usize,
    check_decode_graphs: bool,
    prewarmed: bool,
    bucketed: bool,
) -> Vec<CompareArm> {
    let mut arms = Vec::new();
    let mut seen_buckets = BTreeSet::new();
    for &n in batch_widths {
        if route.includes_prefill() {
            arms.push(CompareArm {
                route_name: if n > decode_width {
                    "prefill_unit"
                } else {
                    "prefill"
                },
                mode: ExecMode::Prefill,
                width: n,
            });
        }
        if route.includes_decode() && n >= 2 {
            arms.push(CompareArm {
                route_name: "decode",
                mode: ExecMode::DecodeEager,
                width: n,
            });
        }
        if check_decode_graphs {
            let main_bucket = live_rows::bucket_rows(n.min(compare_rows), decode_width, bucketed);
            let mut unseen = seen_buckets.insert(main_bucket);
            let tail = compare_rows % n;
            if tail > 0 {
                let tail_bucket = live_rows::bucket_rows(tail, decode_width, bucketed);
                unseen |= seen_buckets.insert(tail_bucket);
            }
            for &label in graph_arm_labels(prewarmed, unseen) {
                arms.push(CompareArm {
                    route_name: label,
                    mode: ExecMode::DecodeGraph,
                    width: n,
                });
            }
        }
    }
    // Automatically exercise a wide prefill unit (`rows > decode_width`, up to `prefill_rows`)
    // covering full-unit body projections and `sliding_strips` when eligible.
    if route.includes_prefill()
        && compare_rows > decode_width
        && prefill_rows > decode_width
        && batch_widths.iter().all(|&n| n <= decode_width)
    {
        arms.push(CompareArm {
            route_name: "prefill_unit",
            mode: ExecMode::Prefill,
            width: compare_rows.min(prefill_rows),
        });
    }
    arms
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct MultiSeqPlan {
    starts: [usize; 3],
    steps: Vec<[usize; 3]>,
}

impl MultiSeqPlan {
    fn totals(&self) -> [usize; 3] {
        let mut t = [0usize; 3];
        for s in &self.steps {
            for i in 0..3 {
                t[i] += s[i];
            }
        }
        t
    }
}

/// Plan a concurrent 3-sequence decode/verify workload hitting multiple bucket
/// rungs (`4`, padded `6 -> 8`, `16`, and `48` when capacity & token budget allow)
/// at distinct context offsets (including past the 2,048-token SWA wrap when
/// `total_tokens >= 2160`) while respecting the single-open-page BMS limit.
fn plan_multi_seq_steps(total_tokens: usize, decode_width: usize, bms: bool) -> Result<MultiSeqPlan> {
    ensure!(
        decode_width >= 4 && total_tokens >= 16,
        "muse-glimmer-golden --check-multi-seq requires decode_width >= 4 and >= 16 tokens (got width={decode_width}, tokens={total_tokens})"
    );
    let starts = if total_tokens >= 2160 {
        [2048usize, 128, 16]
    } else if total_tokens >= 200 {
        [64, 16, 0]
    } else {
        [0, total_tokens / 4, total_tokens / 2]
    };
    let mut pos = starts;
    let desired: &[[usize; 3]] = &[
        [1, 1, 2],    // 4 rows -> rung 4
        [1, 2, 3],    // 6 rows -> rung 8 (2 padded rows)
        [4, 5, 7],    // 16 rows -> rung 16
        [16, 16, 16], // 48 rows -> rung 48
    ];
    let mut steps = Vec::new();
    for &want in desired {
        let total_want: usize = want.iter().sum();
        if total_want > decode_width {
            continue;
        }
        let mut step = [0usize; 3];
        let mut ok = true;
        for i in 0..3 {
            let rem = total_tokens.saturating_sub(pos[i]);
            let page_cap = if bms {
                (PAGE_ROWS as usize) - (pos[i] % PAGE_ROWS as usize)
            } else {
                rem
            };
            let take = want[i].min(rem).min(page_cap);
            if take == 0 {
                ok = false;
                break;
            }
            step[i] = take;
        }
        if !ok {
            continue;
        }
        let sum: usize = step.iter().sum();
        if sum > decode_width {
            continue;
        }
        for i in 0..3 {
            pos[i] += step[i];
        }
        steps.push(step);
    }
    ensure!(
        !steps.is_empty(),
        "muse-glimmer-golden --check-multi-seq could not schedule any legal multi-sequence step"
    );
    Ok(MultiSeqPlan { starts, steps })
}

/// Whether a compare arm is mathematically expected to be 0-bit byte-identical
/// to cold `DecodeEager(N=1)` across all 52 layers.
///
/// Over BMS pages (`bms`), RFC #402 C4 seals every completed page `< (end - 1) / 64`
/// *before* attention (`bms_seal_from` from launch rows), whereas `N=1` decode and
/// single-page prefill (`width <= 64`) attend to each query's own page while still
/// open and seal *after* commit. Multi-page BMS prefill therefore intentionally
/// differs downstream of the first full-attention layer; we still execute it to
/// verify `bms_seal_from` produces 0-bit identical sealed pages at the first full
/// layer and output logits satisfy the numerical integrity bar.
fn compare_arm_expects_bit_exact(
    bms: bool,
    mode: ExecMode,
    width: usize,
    prefix_len: usize,
    compare_rows: usize,
) -> bool {
    if !bms || !matches!(mode, ExecMode::Prefill) {
        return true;
    }
    let mut offset = 0usize;
    while offset < compare_rows {
        let before = prefix_len + offset;
        let take = golden_step_take(before, compare_rows - offset, width, bms, mode);
        if cuteafd_core::prefill_seals(before..before + take, before + take)
            .is_ok_and(|s| !s.before.is_empty())
        {
            return false;
        }
        offset += take;
    }
    true
}

/// Whether `--prefix-check-at at` is expected to match cold `DecodeEager(N=1)`
/// bit-for-bit: true up to 1,024 keys on non-BMS (or 64 keys on BMS, where
/// multi-page prefill seals earlier pages before attention) or when
/// `prefix_len >= at` (both arms share the exact same prefix prefill).
fn prefix_restore_expects_cold_exact(at: usize, prefix_len: usize, bms: bool) -> bool {
    let limit = if bms {
        KV_BMS_SEAL_ROWS
    } else {
        PREFILL_ROUNDING_SPLIT_BOUNDARY
    };
    at <= limit || prefix_len >= at
}

const PREFILL_ROUNDING_SPLIT_BOUNDARY: usize = 1024;
/// Low-entropy / generated-style rows (`decode_nll < 0.5`) enforce the strict
/// KL/top-1 split-KV bar; high-entropy raw context rows (where 52-layer BF16
/// models amplify 1-ULP attention rounding even in pure PyTorch BF16) gate on
/// logit cosine similarity, unbiased NLL parity, and a KL sanity ceiling.
const PREFILL_ROUNDING_LOW_ENTROPY_NLL: f64 = 0.5;
const PREFILL_ROUNDING_LOW_ENTROPY_MAX_KL: f64 = 0.005;
const PREFILL_ROUNDING_LOW_ENTROPY_MIN_TOP1: f64 = 0.95;
const PREFILL_ROUNDING_MIN_MEAN_COS: f64 = 0.995;
const PREFILL_ROUNDING_MIN_ROW_COS: f64 = 0.95;
const PREFILL_ROUNDING_MAX_NLL_DELTA: f64 = 0.15;
const PREFILL_ROUNDING_CONTEXT_MAX_KL: f64 = 0.50;

/// Number of compared rows strictly below the 1,024-key split-KV boundary.
fn plan_prefill_lt1024_len(prefix_len: usize, total_tokens: usize) -> usize {
    total_tokens
        .min(PREFILL_ROUNDING_SPLIT_BOUNDARY)
        .saturating_sub(prefix_len)
}

fn logit_cosine(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 && nb == 0.0 {
        return 1.0;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom == 0.0 {
        return 0.0;
    }
    dot / denom
}

#[derive(Debug, Clone, Copy)]
struct PrefillRoundingStats {
    rows_lt_1024: usize,
    rows_lt_1024_diffs: usize,
    wide_lt_1024_diffs: usize,
    rows_ge_1024: usize,
    rows_ge_1024_diffs: usize,
    mean_cos: f64,
    min_cos: f64,
    mean_kl: f64,
    top1: f64,
    mean_nll: f64,
    decode_nll: f64,
    scored_rows: usize,
    max_abs: f32,
}

impl PrefillRoundingStats {
    fn low_entropy_strict(&self) -> bool {
        self.scored_rows > 0 && self.decode_nll < PREFILL_ROUNDING_LOW_ENTROPY_NLL
    }

    fn nll_delta(&self) -> f64 {
        (self.mean_nll - self.decode_nll).abs()
    }
}

fn check_prefill_rounding_stats(
    stats: &PrefillRoundingStats,
    expected_lt_1024: usize,
    expect_ge_1024: bool,
    exact_prefill: bool,
) -> Result<()> {
    ensure!(
        stats.rows_lt_1024 == expected_lt_1024,
        "muse-glimmer-golden --check-prefill-rounding: expected {expected_lt_1024} rows below pos {PREFILL_ROUNDING_SPLIT_BOUNDARY}, checked {}",
        stats.rows_lt_1024
    );
    if exact_prefill {
        ensure!(
            stats.rows_lt_1024_diffs == 0 && stats.wide_lt_1024_diffs == 0,
            "muse-glimmer-golden --check-prefill-rounding: {} of {} rows below pos {PREFILL_ROUNDING_SPLIT_BOUNDARY} (wide_diffs={}) differed between prefill and decode",
            stats.rows_lt_1024_diffs,
            stats.rows_lt_1024,
            stats.wide_lt_1024_diffs,
        );
    }
    if expect_ge_1024 {
        ensure!(
            stats.rows_ge_1024 > 0,
            "muse-glimmer-golden --check-prefill-rounding: sequence exceeds pos {PREFILL_ROUNDING_SPLIT_BOUNDARY} but checked 0 rows >= {PREFILL_ROUNDING_SPLIT_BOUNDARY}"
        );
    }
    if stats.rows_ge_1024 > 0 {
        let nll_delta = stats.nll_delta();
        ensure!(
            stats.mean_cos.is_finite()
                && stats.min_cos.is_finite()
                && stats.mean_kl.is_finite()
                && stats.mean_cos >= PREFILL_ROUNDING_MIN_MEAN_COS
                && stats.min_cos >= PREFILL_ROUNDING_MIN_ROW_COS
                && (stats.scored_rows == 0 || nll_delta <= PREFILL_ROUNDING_MAX_NLL_DELTA)
                && stats.mean_kl < PREFILL_ROUNDING_CONTEXT_MAX_KL,
            "muse-glimmer-golden --check-prefill-rounding exceeded split-KV integrity bar: diff_rows={}/{}, mean_cos={:.6} (min {:.6}), mean_kl={:.6}, top1={:.2}%, nll={:.5} vs dec {:.5} (delta={:.5}), max_abs={:.4e}",
            stats.rows_ge_1024_diffs,
            stats.rows_ge_1024,
            stats.mean_cos,
            stats.min_cos,
            stats.mean_kl,
            stats.top1 * 100.0,
            stats.mean_nll,
            stats.decode_nll,
            nll_delta,
            stats.max_abs,
        );
        if stats.low_entropy_strict() {
            ensure!(
                stats.mean_kl < PREFILL_ROUNDING_LOW_ENTROPY_MAX_KL
                    && stats.top1 >= PREFILL_ROUNDING_LOW_ENTROPY_MIN_TOP1,
                "muse-glimmer-golden --check-prefill-rounding exceeded low-entropy split-KV rounding bar (decode_nll={:.5}): mean_kl={:.6}, top1={:.2}%, mean_cos={:.6}, max_abs={:.4e}",
                stats.decode_nll,
                stats.mean_kl,
                stats.top1 * 100.0,
                stats.mean_cos,
                stats.max_abs,
            );
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PackedPrefillPlan {
    start_a: usize,
    len_a: usize,
    start_b: usize,
    len_b: usize,
}

impl PackedPrefillPlan {
    fn end_a(self) -> usize {
        self.start_a + self.len_a
    }

    fn end_b(self) -> usize {
        self.start_b + self.len_b
    }

    fn total_rows(self) -> usize {
        self.len_a + self.len_b
    }
}

fn packed_inputs(
    args: &GoldenArgs,
    cfg: &Config,
    tokens: &[u32],
    ring_rows: usize,
) -> Result<(PackedPrefillPlan, Option<Vec<u32>>)> {
    let start = args.prefix_len;
    let end = tokens.len();
    let Some(path) = &args.packed_peer_tokens else {
        let bms = args.kv_formats()?.full.bms_layout().is_some();
        return Ok((
            plan_packed_prefill_for_kv(start, end, args.prefill_rows, bms)?,
            None,
        ));
    };
    let mut peer = parse_tokens_file(path, cfg.vocab_size)?;
    if let Some(limit) = args.max_tokens {
        peer.truncate(limit);
    }
    ensure!(peer.len() == end, "packed prompts must have equal length");
    let wrap = 2 * ring_rows;
    ensure!(
        start + 1 < wrap && wrap < end,
        "both packed tails must cross the second SWA wrap at {wrap} (prefix={start}, end={end})"
    );
    ensure!(
        tokens[start + 1..] != peer[start + 1..],
        "packed prompts need distinct tails"
    );
    let plan = PackedPrefillPlan {
        start_a: start,
        len_a: end - start,
        start_b: start + 1,
        len_b: end - start - 1,
    };
    ensure!(
        plan.total_rows() <= args.prefill_rows,
        "both packed tails ({} rows) must fit in --prefill-rows",
        plan.total_rows()
    );
    Ok((plan, Some(peer)))
}

/// Plan a 2-sequence `prefill_packed` unit covering distinct restored/starting page offsets
/// (including an unaligned BMS open-page frontier at 63 when eligible), non-contiguous terminal
/// head gathers, `sliding_strips` when total packed rows exceed `decode_width`, and up to the
/// full `prefill_rows` (4096) unit. Both members terminate at positions `>= prefix_len` so both
/// terminal logits can be checked directly against cold `N=1` `n1_row_hashes`.
#[cfg(test)]
fn plan_packed_prefill(
    prefix_len: usize,
    total_tokens: usize,
    prefill_rows: usize,
) -> Result<PackedPrefillPlan> {
    plan_packed_prefill_for_kv(prefix_len, total_tokens, prefill_rows, false)
}

fn plan_packed_prefill_for_kv(
    prefix_len: usize,
    total_tokens: usize,
    prefill_rows: usize,
    bms: bool,
) -> Result<PackedPrefillPlan> {
    let compare_rows = total_tokens
        .checked_sub(prefix_len)
        .context("prefix_len exceeds total_tokens")?;
    ensure!(
        compare_rows >= 2 && prefill_rows >= 2,
        "muse-glimmer-golden packed prefill requires compare_rows >= 2 and --prefill-rows >= 2 (got compare_rows={compare_rows}, prefill_rows={prefill_rows})"
    );
    let start_a = prefix_len;
    let start_b = if prefix_len == 0 && compare_rows >= 66 && prefill_rows >= 65 {
        63
    } else if compare_rows >= 3 {
        prefix_len + 1
    } else {
        prefix_len
    };
    let page_rows = PAGE_ROWS as usize;
    let bms_cap = |start: usize, rem: usize| -> usize {
        if bms && !start.is_multiple_of(page_rows) {
            rem.min(page_rows - (start % page_rows))
        } else {
            rem
        }
    };
    let rem_a = bms_cap(start_a, total_tokens - start_a);
    let rem_b = bms_cap(start_b, total_tokens - start_b);
    let reserve_a = if rem_b >= prefill_rows {
        (prefill_rows / 4).max(1).min(rem_a)
    } else {
        1
    };
    let len_b = rem_b.min(prefill_rows - reserve_a);
    let max_a = (prefill_rows - len_b).min(rem_a);
    let mut len_a = max_a;
    if len_a > 1 && start_a + len_a == start_b + len_b {
        len_a -= 1;
    }
    let plan = PackedPrefillPlan {
        start_a,
        len_a,
        start_b,
        len_b,
    };
    ensure!(
        plan.len_a > 0
            && plan.len_b > 0
            && plan.total_rows() <= prefill_rows
            && plan.end_a() <= total_tokens
            && plan.end_b() <= total_tokens
            && plan.end_a() > prefix_len
            && plan.end_b() > prefix_len,
        "invalid packed prefill plan {plan:?}"
    );
    Ok(plan)
}

/// Private pages newly allocated by `RefPagePool::fork(source_pages, frontier, seq_pages)`.
/// `fork_pages[..shared]` are reference-shared complete pages belonging to `source_pages` and
/// must NEVER be zeroed; only `fork_pages[shared..]` belong exclusively to the fork and may be
/// zeroed before `copy_rows`.
fn fork_private_pages<'a>(
    source_pages: &[u32],
    fork_pages: &'a [u32],
    frontier: usize,
) -> Result<&'a [u32]> {
    let shared = frontier / PAGE_ROWS as usize;
    ensure!(
        shared <= source_pages.len() && shared <= fork_pages.len(),
        "fork frontier {frontier} ({shared} shared pages) exceeds page tables (source={}, fork={})",
        source_pages.len(),
        fork_pages.len(),
    );
    ensure!(
        fork_pages[..shared] == source_pages[..shared],
        "fork shared prefix pages [..{shared}] do not match source"
    );
    let private = &fork_pages[shared..];
    let shared_set: BTreeSet<u32> = source_pages[..shared].iter().copied().collect();
    ensure!(
        private.iter().all(|p| !shared_set.contains(p)),
        "fork private pages [{shared}..] overlap shared source pages"
    );
    Ok(private)
}

/// Index into cold `N=1` `n1_row_hashes` (recorded over `prefix_len..total_tokens`) for a
/// continuation position `pos`.
fn cold_n1_continuation_index(pos: usize, prefix_len: usize) -> Option<usize> {
    pos.checked_sub(prefix_len)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DecodeGraphCounters {
    device: i32,
    captures: u64,
    hits: u64,
    launches: u64,
}

fn snapshot_decode_counters(ids: &[i32]) -> Vec<DecodeGraphCounters> {
    let stats = decode_graph::device::snapshots();
    ids.iter()
        .map(|&device| {
            let c = stats
                .iter()
                .find(|s| s.device == device)
                .and_then(|s| s.cycles.get(&Cycle::Decode))
                .copied()
                .unwrap_or_default();
            DecodeGraphCounters {
                device,
                captures: c.captures,
                hits: c.hits,
                launches: c.segments_launched,
            }
        })
        .collect()
}

fn verify_graph_arm_deltas(
    route_name: &str,
    before: &[DecodeGraphCounters],
    after: &[DecodeGraphCounters],
    steps: usize,
    keys_per_rank: usize,
) -> Result<Vec<DecodeGraphCounters>> {
    ensure!(
        before.len() == after.len() && !after.is_empty(),
        "muse-glimmer-golden {route_name}: missing decode graph telemetry"
    );
    let expected = (steps as u64)
        .checked_mul(keys_per_rank as u64)
        .context("graph launch count overflow")?;
    ensure!(
        expected > 0,
        "muse-glimmer-golden {route_name}: expected nonzero graph launches"
    );
    let mut deltas = Vec::with_capacity(after.len());
    for (b, a) in before.iter().zip(after) {
        ensure!(b.device == a.device, "decode graph device order mismatch");
        let delta = DecodeGraphCounters {
            device: a.device,
            captures: a.captures.saturating_sub(b.captures),
            hits: a.hits.saturating_sub(b.hits),
            launches: a.launches.saturating_sub(b.launches),
        };
        ensure!(
            delta.launches >= expected,
            "muse-glimmer-golden {route_name}: device {} executed {} graph launches (expected >= {expected} for {steps} step(s) x {keys_per_rank} key(s)); silent eager fallback is forbidden",
            delta.device,
            delta.launches,
        );
        if route_name == "decode_graph_replay" {
            ensure!(
                delta.hits >= expected,
                "muse-glimmer-golden {route_name}: device {} recorded {} replay hits (expected >= {expected}); decode graph replay was not exercised",
                delta.device,
                delta.hits,
            );
        } else {
            ensure!(
                delta.captures >= keys_per_rank as u64
                    && delta.captures.saturating_add(delta.hits) >= expected,
                "muse-glimmer-golden {route_name}: device {} recorded {} captures + {} hits (expected >= {keys_per_rank} captures and >= {expected} total graph executions)",
                delta.device,
                delta.captures,
                delta.hits,
            );
        }
        deltas.push(delta);
    }
    Ok(deltas)
}

pub fn kv_record_owners(
    cfg: &Config,
    world: usize,
    formats: MuseKvFormats,
) -> (Vec<golden_kv::Owner>, Vec<golden_kv::Owner>) {
    let kv_heads = cfg.num_key_value_heads / world;
    let split = if world == 1 { "whole" } else { "heads" };
    let full_record = KvRecords::gqa_serving_rows(formats.full, kv_heads, cfg.head_dim);
    let swa_record = KvRecords::gqa_serving_rows(formats.sliding, kv_heads, cfg.head_dim);
    let mut target = Vec::new();
    let mut swa = Vec::new();
    for rank in 0..world {
        for (layer, &kind) in cfg.layer_types.iter().enumerate() {
            match kind {
                Layer::FullAttention => {
                    target.push(golden_kv::owner(
                        rank,
                        "global_pages",
                        layer,
                        split,
                        full_record,
                    ));
                }
                Layer::SlidingAttention => {
                    swa.push(golden_kv::owner(rank, "ring", layer, split, swa_record));
                }
            }
        }
    }
    (target, swa)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvRegionKind {
    FullSealedPage { page_index: usize },
    FullTailRows { page_index: usize, rows: usize },
    BmsOpenHeaders { page_index: usize },
    SlidingRingRun { chronological_offset: usize, rows: usize },
    BmsOpenPageStaging { full_ordinal: usize, rows: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvRegion {
    pub layer: usize,
    pub kind: KvRegionKind,
    pub offset: usize,
    pub bytes: usize,
}

/// Exact byte regions of committed KV state for one sequence of length `len` in `(slot, pages)`
/// on a single rank:
/// - Every full-attention layer's complete 64-token pages (full `page_bytes`, including BMS
///   block-mean headers) plus committed tail rows and their separately stored BMS headers.
/// - Every sliding-attention layer's visible chronological window (`min(len, sliding_window)` rows)
///   handling ring wrap-around past `sliding_window` and `ring.rows`.
/// - Every full-attention layer's BMS open-page BF16 staging rows when BMS is active and
///   `len % 64 != 0`.
pub fn kv_regions_for_sequence(
    cfg: &Config,
    layout: &KvLayout,
    slot: usize,
    pages: &[u32],
    len: usize,
) -> Result<Vec<KvRegion>> {
    let page_rows = PAGE_ROWS as usize;
    let needed_pages = len.div_ceil(page_rows);
    ensure!(
        needed_pages <= pages.len(),
        "KV sequence length {len} needs {needed_pages} pages, only {} provided",
        pages.len()
    );
    let page_bytes = usize::try_from(layout.page_bytes)?;
    let record_bytes = usize::try_from(layout.record_bytes)?;
    let sliding_record_bytes = usize::try_from(layout.sliding_record_bytes)?;
    let ring_rows = usize::try_from(layout.ring.rows)?;
    let full_pages = len / page_rows;
    let tail_rows = len % page_rows;
    let mut regions = Vec::new();
    let mut full_ordinal = 0usize;
    for (layer, &kind) in cfg.layer_types.iter().enumerate() {
        match kind {
            Layer::FullAttention => {
                for p_idx in 0..full_pages {
                    let phys = pages[p_idx] as usize;
                    regions.push(KvRegion {
                        layer,
                        kind: KvRegionKind::FullSealedPage { page_index: p_idx },
                        offset: phys
                            .checked_mul(page_bytes)
                            .context("full page offset overflow")?,
                        bytes: page_bytes,
                    });
                }
                if tail_rows > 0 {
                    let page_offset = (pages[full_pages] as usize)
                        .checked_mul(page_bytes)
                        .context("full tail page offset overflow")?;
                    regions.push(KvRegion {
                        layer,
                        kind: KvRegionKind::FullTailRows {
                            page_index: full_pages,
                            rows: tail_rows,
                        },
                        offset: page_offset,
                        bytes: tail_rows
                            .checked_mul(record_bytes)
                            .context("full tail row bytes overflow")?,
                    });
                    if let Some(segment) = layout.open_page {
                        // read_row consults the matching header even before sealing. Skip
                        // unwritten records between the committed rows and these headers.
                        let payload = page_rows
                            .checked_mul(record_bytes)
                            .context("BMS page payload overflow")?;
                        regions.push(KvRegion {
                            layer,
                            kind: KvRegionKind::BmsOpenHeaders {
                                page_index: full_pages,
                            },
                            offset: page_offset
                                .checked_add(payload)
                                .context("BMS header offset overflow")?,
                            bytes: page_bytes
                                .checked_sub(payload)
                                .filter(|&bytes| bytes > 0)
                                .context("BMS page has no room for headers")?,
                        });
                        let slot_bytes = segment.bytes();
                        let layer_bytes = slot_bytes / segment.layers;
                        let row_bytes = layer_bytes / page_rows;
                        let offset = slot
                            .checked_mul(slot_bytes)
                            .and_then(|o| o.checked_add(full_ordinal * layer_bytes))
                            .context("BMS staging offset overflow")?;
                        regions.push(KvRegion {
                            layer,
                            kind: KvRegionKind::BmsOpenPageStaging {
                                full_ordinal,
                                rows: tail_rows,
                            },
                            offset,
                            bytes: tail_rows * row_bytes,
                        });
                    }
                }
                full_ordinal += 1;
            }
            Layer::SlidingAttention => {
                for run in layout.ring.visible(len as u64) {
                    let row = slot * ring_rows + run.slot as usize;
                    let bytes = run.rows as usize * sliding_record_bytes;
                    regions.push(KvRegion {
                        layer,
                        kind: KvRegionKind::SlidingRingRun {
                            chronological_offset: run.offset as usize,
                            rows: run.rows as usize,
                        },
                        offset: row
                            .checked_mul(sliding_record_bytes)
                            .context("sliding ring offset overflow")?,
                        bytes,
                    });
                }
            }
        }
    }
    Ok(regions)
}

#[derive(Debug, Clone)]
pub struct CheckHeadersSummary {
    pub checkpoint_format: &'static str,
    pub gpus: usize,
    pub layers: usize,
    pub full_layers: usize,
    pub sliding_layers: usize,
    pub decode_rows: usize,
    pub prefill_rows: usize,
    pub fitq_prefill: fitq_prefill::Policy,
    pub fitq_decode: fitq_decode::Policy,
    pub full_kv: String,
    pub swa_kv: String,
    pub full_record_bytes: u64,
    pub swa_record_bytes: u64,
    pub page_bytes: u64,
    pub ring_rows: u64,
    pub arena_bytes: Vec<usize>,
    pub planned_kv_records: serde_json::Value,
    pub tokens_checked: Option<usize>,
}

pub fn check_headers(args: &GoldenArgs) -> Result<CheckHeadersSummary> {
    let (devices, width, prefill, formats) = args.validate_common()?;
    let world = devices.len();
    let view = args
        .attention
        .selected_view
        .clone()
        .map(Ok)
        .unwrap_or_else(|| args.attention.select(&args.snapshot))?;
    args.attention.validate_view(&view)?;
    let checkpoint = Checkpoint::open(&args.snapshot)?;
    let fitq_prefill =
        admission::fitq_prefill_policy(&checkpoint.source, args.fitq_prefill, width as u32)?;
    let fitq_decode =
        admission::fitq_decode_policy(&checkpoint.source, args.fitq_decode, width as u32)?;
    let cfg = &checkpoint.config;
    let layouts = (0..world)
        .map(|rank| checkpoint.weights(rank, world))
        .collect::<Result<Vec<_>>>()?;
    let is_fitq = !layouts[0].dense.is_empty();
    let (effective_buckets, _) =
        admission::buckets_for_fitq_decode(args.decode_graph_buckets.into(), fitq_decode)?;
    let bucketed_default = matches!(
        effective_buckets,
        cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode::On
    ) || (matches!(
        effective_buckets,
        cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode::Auto
    ) && live_rows::QUALIFIED);
    let _ = current_graph_policies(
        world,
        cfg.num_hidden_layers,
        args.check_decode_graphs,
        bucketed_default,
        width,
        is_fitq,
    )?;
    let kv = KvLayout::new(cfg, world, formats, width as u64)?;
    let tokens_checked = if args.tokens.is_some() || args.golden.is_some() {
        let loaded = load_input(args, cfg)?;
        ensure!(
            args.prefix_len < loaded.tokens.len(),
            "muse-glimmer-golden --prefix-len {} must be < sequence length {}",
            args.prefix_len,
            loaded.tokens.len()
        );
        if let Some(at) = args.prefix_check_at {
            ensure!(
                at > 0 && at < loaded.tokens.len(),
                "muse-glimmer-golden --prefix-check-at {at} must be in 1..{}",
                loaded.tokens.len()
            );
        }
        let compare_rows = loaded.tokens.len() - args.prefix_len;
        let _ = resolved_batch_widths(
            &args.batch_widths,
            compare_rows,
            args.max_batch_width(width),
            args.needs_batch_widths(),
            args.check_decode_graphs,
        )?;
        if args.runs_packed() {
            packed_inputs(args, cfg, &loaded.tokens, kv.ring.rows as usize)?;
        }
        Some(loaded.tokens.len())
    } else {
        None
    };
    let (target, swa) = kv_record_owners(cfg, world, formats);
    let planned_kv_records = golden_kv::planned(target, swa, Vec::new());
    let full_layers = cfg
        .layer_types
        .iter()
        .filter(|&&k| k == Layer::FullAttention)
        .count();
    let sliding_layers = cfg.num_hidden_layers - full_layers;
    let arena_bytes: Vec<usize> = layouts.iter().map(|l| l.arena.bytes()).collect();
    let summary = CheckHeadersSummary {
        checkpoint_format: if is_fitq { "fitq2-k6" } else { "bf16" },
        gpus: world,
        layers: cfg.num_hidden_layers,
        full_layers,
        sliding_layers,
        decode_rows: width,
        prefill_rows: prefill,
        fitq_prefill,
        fitq_decode,
        full_kv: formats.full.label().to_owned(),
        swa_kv: formats.sliding.label().to_owned(),
        full_record_bytes: kv.record_bytes,
        swa_record_bytes: kv.sliding_record_bytes,
        page_bytes: kv.page_bytes,
        ring_rows: kv.ring.rows,
        arena_bytes,
        planned_kv_records,
        tokens_checked,
    };
    println!("golden planned kv_records {}", summary.planned_kv_records);
    println!(
        "muse-glimmer-golden check-headers OK: format={} gpus={} layers={} (full={} swa={}) decode_rows={} prefill_rows={} exl3_prefill={} exl3_decode={} gqa_kv={} ({}B/rec, {}B/page) swa_kv={} ({}B/rec, ring={}) arena_bytes={:?}",
        summary.checkpoint_format,
        summary.gpus,
        summary.layers,
        summary.full_layers,
        summary.sliding_layers,
        summary.decode_rows,
        summary.prefill_rows,
        summary.fitq_prefill,
        summary.fitq_decode,
        summary.full_kv,
        summary.full_record_bytes,
        summary.page_bytes,
        summary.swa_kv,
        summary.swa_record_bytes,
        summary.ring_rows,
        summary.arena_bytes,
    );
    Ok(summary)
}

struct NoMedia;
impl Media for NoMedia {
    fn prepare(
        &self,
        _: NativeRequest,
        _: Vec<u32>,
        _: &Config,
        _: usize,
    ) -> Result<(scheduler::Prompt, RequestMedia, Vec<EncodeJob>)> {
        bail!("muse-glimmer-golden text path does not prepare media requests")
    }
    fn validate(&self, _: &[u32], media: &RequestMedia) -> Result<()> {
        ensure!(
            media.spans().is_empty(),
            "muse-glimmer-golden text path requires empty media spans"
        );
        Ok(())
    }
}

fn zero_slot_kv(
    handles: &[(Rc<Stream<'_>>, Rc<Kv<'_>>)],
    cfg: &Config,
    slot: usize,
    pages: &[u32],
) -> Result<()> {
    for (stream, kv) in handles {
        stream.drain()?;
        let d = stream.device;
        let page_bytes = usize::try_from(kv.layout.page_bytes)?;
        let sliding_record_bytes = usize::try_from(kv.layout.sliding_record_bytes)?;
        let ring_slot_bytes = usize::try_from(kv.layout.ring.rows)? * sliding_record_bytes;
        d.run(|| {
            for (layer, &kind) in cfg.layer_types.iter().enumerate() {
                match kind {
                    Layer::FullAttention => {
                        for &page in pages {
                            let buf =
                                view(kv.layers[layer], page as usize * page_bytes, page_bytes)?;
                            d.library.cuda_zero_bytes(buf, page_bytes)?;
                        }
                    }
                    Layer::SlidingAttention => {
                        let buf =
                            view(kv.layers[layer], slot * ring_slot_bytes, ring_slot_bytes)?;
                        d.library.cuda_zero_bytes(buf, ring_slot_bytes)?;
                    }
                }
            }
            if let (Some(staging), Some(segment)) = (&kv.staging, kv.layout.open_page) {
                let bytes = segment.bytes();
                let buf = view(staging.buffer, slot * bytes, bytes)?;
                d.library.cuda_zero_bytes(buf, bytes)?;
            }
            Ok(())
        })?;
    }
    Ok(())
}

// Simulate allocator reuse with a real sealed page from the cold run. A
// zeroed fork destination would hide a missing open-page header copy.
fn reuse_sealed_page(
    handles: &[(Rc<Stream<'_>>, Rc<Kv<'_>>)],
    cfg: &Config,
    sealed: u32,
    private: u32,
) -> Result<()> {
    ensure!(sealed != private, "fork aliases the cold reference");
    for (stream, kv) in handles {
        let bytes = usize::try_from(kv.layout.page_bytes)?;
        let d = stream.device;
        for (layer, kind) in cfg.layer_types.iter().enumerate() {
            if matches!(kind, Layer::FullAttention) {
                let src = view(kv.layers[layer], sealed as usize * bytes, bytes)?;
                let dst = view(kv.layers[layer], private as usize * bytes, bytes)?;
                // SAFETY: disjoint rank-local pages remain owned through the drain
                // before the prefix copier runs on a different stream.
                d.run(|| unsafe { d.library.copy_d2d_async(dst, src, bytes, stream.raw) })?;
            }
        }
        stream.drain()?;
    }
    Ok(())
}

struct KvComparison {
    full_sha256: String,
    sliding_sha256: String,
    staging_sha256: String,
    full_bytes: usize,
    sliding_bytes: usize,
    staging_bytes: usize,
    mismatch: Option<String>,
    first_mismatch_layer: Option<usize>,
}

fn read_region(
    stream: &Stream<'_>,
    kv: &Kv<'_>,
    region: KvRegion,
    dst: &mut Vec<u8>,
) -> Result<()> {
    dst.resize(region.bytes, 0);
    if region.bytes == 0 {
        return Ok(());
    }
    let buf = match region.kind {
        KvRegionKind::BmsOpenPageStaging { .. } => {
            let staging = kv
                .staging
                .as_ref()
                .context("missing Glimmer BMS staging")?;
            view(staging.buffer, region.offset, region.bytes)?
        }
        _ => view(kv.layers[region.layer], region.offset, region.bytes)?,
    };
    let d = stream.device;
    // SAFETY: `copy_d2h` is stream-ordered on the rank's producing stream and `dst` matches `buf.bytes`.
    d.run(|| unsafe { d.library.copy_d2h(dst, buf, stream.raw) })
}

fn hash_kv_slot(
    handles: &[(Rc<Stream<'_>>, Rc<Kv<'_>>)],
    cfg: &Config,
    slot: usize,
    pages: &[u32],
    len: usize,
) -> Result<(String, String, String)> {
    let mut full_hash = Sha256::new();
    let mut sliding_hash = Sha256::new();
    let mut staging_hash = Sha256::new();
    let mut buf = Vec::new();
    for (stream, kv) in handles {
        let regions = kv_regions_for_sequence(cfg, &kv.layout, slot, pages, len)?;
        for region in regions {
            read_region(stream, kv, region, &mut buf)?;
            match region.kind {
                KvRegionKind::FullSealedPage { .. }
                | KvRegionKind::FullTailRows { .. }
                | KvRegionKind::BmsOpenHeaders { .. } => {
                    full_hash.update(&buf);
                }
                KvRegionKind::SlidingRingRun { .. } => {
                    sliding_hash.update(&buf);
                }
                KvRegionKind::BmsOpenPageStaging { .. } => {
                    staging_hash.update(&buf);
                }
            }
        }
    }
    Ok((
        format!("{:x}", full_hash.finalize()),
        format!("{:x}", sliding_hash.finalize()),
        format!("{:x}", staging_hash.finalize()),
    ))
}

fn compare_kv_slots(
    handles: &[(Rc<Stream<'_>>, Rc<Kv<'_>>)],
    cfg: &Config,
    left_slot: usize,
    left_pages: &[u32],
    right_slot: usize,
    right_pages: &[u32],
    len: usize,
) -> Result<KvComparison> {
    let mut full_hash = Sha256::new();
    let mut sliding_hash = Sha256::new();
    let mut staging_hash = Sha256::new();
    let mut full_bytes = 0usize;
    let mut sliding_bytes = 0usize;
    let mut staging_bytes = 0usize;
    let mut mismatch = None;
    let mut first_mismatch_layer = None;
    let mut a_buf = Vec::new();
    let mut b_buf = Vec::new();
    for (rank, (stream, kv)) in handles.iter().enumerate() {
        let left = kv_regions_for_sequence(cfg, &kv.layout, left_slot, left_pages, len)?;
        let right = kv_regions_for_sequence(cfg, &kv.layout, right_slot, right_pages, len)?;
        ensure!(
            left.len() == right.len(),
            "internal KV region count mismatch on rank {rank}"
        );
        for (l, r) in left.into_iter().zip(right) {
            ensure!(
                l.layer == r.layer && l.kind == r.kind && l.bytes == r.bytes,
                "internal KV region descriptor mismatch on rank {rank} layer {}",
                l.layer
            );
            read_region(stream, kv, l, &mut a_buf)?;
            read_region(stream, kv, r, &mut b_buf)?;
            match l.kind {
                KvRegionKind::FullSealedPage { .. }
                | KvRegionKind::FullTailRows { .. }
                | KvRegionKind::BmsOpenHeaders { .. } => {
                    full_hash.update(&b_buf);
                    full_bytes += b_buf.len();
                }
                KvRegionKind::SlidingRingRun { .. } => {
                    sliding_hash.update(&b_buf);
                    sliding_bytes += b_buf.len();
                }
                KvRegionKind::BmsOpenPageStaging { .. } => {
                    staging_hash.update(&b_buf);
                    staging_bytes += b_buf.len();
                }
            }
            if mismatch.is_none() && a_buf != b_buf {
                let at = a_buf
                    .iter()
                    .zip(&b_buf)
                    .position(|(x, y)| x != y)
                    .unwrap_or(0);
                mismatch = Some(format!(
                    "rank={rank} layer={} kind={:?} byte_offset={at}/{} expected=0x{:02x} actual=0x{:02x}",
                    l.layer, l.kind, l.bytes, a_buf[at], b_buf[at]
                ));
                first_mismatch_layer = Some(l.layer);
            }
        }
    }
    Ok(KvComparison {
        full_sha256: format!("{:x}", full_hash.finalize()),
        sliding_sha256: format!("{:x}", sliding_hash.finalize()),
        staging_sha256: format!("{:x}", staging_hash.finalize()),
        full_bytes,
        sliding_bytes,
        staging_bytes,
        mismatch,
        first_mismatch_layer,
    })
}

fn prefill_silent(
    backend: &Glimmer<'_, NoMedia>,
    placement: &mut Placement,
    tokens: &[u32],
    prefill_rows: usize,
    pool: &RefPagePool,
) -> Result<()> {
    for chunk in tokens.chunks(prefill_rows) {
        backend.prefill_device(placement, chunk, 0, pool)?;
    }
    Ok(())
}

/// Rows to step in a single golden call at `before` with `rem` tokens left.
/// Over BMS pages (`bms`), decode/verify steps never cross a 64-token page end
/// (verify clamp) and prefill steps resuming mid-page first finish their open
/// page so page sealing happens after attention (RFC #402 C4), matching
/// `N=1` decode bit-for-bit.
fn golden_step_take(
    before: usize,
    rem: usize,
    chunk: usize,
    bms: bool,
    mode: ExecMode,
) -> usize {
    let mut take = chunk.min(rem);
    if bms && (!matches!(mode, ExecMode::Prefill) || !before.is_multiple_of(KV_BMS_SEAL_ROWS)) {
        let room = KV_BMS_SEAL_ROWS - (before % KV_BMS_SEAL_ROWS);
        take = take.min(room);
    }
    take
}

fn step_sequence(
    backend: &Glimmer<'_, NoMedia>,
    placement: &mut Placement,
    tokens: &[u32],
    mode: ExecMode,
    chunk: usize,
    pool: &RefPagePool,
    mut on_row: impl FnMut(usize, &[f32]) -> Result<()>,
) -> Result<usize> {
    let bms = backend.bms_sealer().is_some();
    let geometry = backend.geometry();
    let decode_width = geometry.decode_rows;
    let vocab = geometry.vocab_size;
    let mut offset = 0usize;
    let mut steps = 0usize;
    while offset < tokens.len() {
        let before = placement.len;
        let take = golden_step_take(before, tokens.len() - offset, chunk, bms, mode);
        let slice = &tokens[offset..offset + take];
        let logit_rows = match mode {
            ExecMode::Prefill => take.min(decode_width),
            ExecMode::DecodeEager | ExecMode::DecodeGraph => take,
        };
        let logits = match mode {
            ExecMode::Prefill => backend
                .prefill_device(placement, slice, logit_rows, pool)?
                .context("missing prefill logits")?,
            ExecMode::DecodeEager => backend
                .score_device(&mut [(placement, slice)], pool)?
                .context("missing eager decode logits")?,
            ExecMode::DecodeGraph => backend
                .verify_device(&mut [(placement, slice)], false, pool)?
                .context("missing graphed decode logits")?,
        };
        if !matches!(mode, ExecMode::Prefill) {
            if let Some(sealer) = backend.bms_sealer() {
                let seals = commit_seals(
                    i32::try_from(placement.slot)?,
                    &placement.pages,
                    PAGE_ROWS as usize,
                    before,
                    placement.len,
                )?;
                seal_commits(sealer, &seals)?;
            }
        }
        let host = logits.to_host(backend.library())?;
        ensure!(
            host.len() == logit_rows * vocab,
            "unexpected logits length {} (expected {})",
            host.len(),
            logit_rows * vocab
        );
        let first_logit_rel = offset + (take - logit_rows);
        for r in 0..logit_rows {
            let row = &host[r * vocab..(r + 1) * vocab];
            ensure!(
                row.iter().all(|v| v.is_finite()),
                "non-finite logit at position {}",
                before + (take - logit_rows) + r
            );
            on_row(first_logit_rel + r, row)?;
        }
        steps += 1;
        offset += take;
    }
    Ok(steps)
}

fn row_sha256(row: &[f32]) -> [u8; 32] {
    let mut h = Sha256::new();
    for v in row {
        h.update(v.to_le_bytes());
    }
    h.finalize().into()
}

fn row_argmax(row: &[f32]) -> usize {
    row.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
        .map(|(idx, _)| idx)
        .unwrap_or(0)
}

fn write_f32_row(writer: &mut BufWriter<File>, row: &[f32]) -> Result<()> {
    for v in row {
        writer.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn validate_fitq_prefill_for_run(policy: fitq_prefill::Policy, args: &GoldenArgs) -> Result<()> {
    if policy.dense()
        && (args.route.includes_prefill()
            || args.runs_packed()
            || args.prefix_check_at.is_some())
    {
        bail!(
            "muse-glimmer-golden resolved --exl3-prefill {policy}, which uses quantized INT8 \
             prefill activations that are not byte-identical to the exact A16 N=1 decode \
             reference arm (requested route={}, packed={}, prefix_check_at={:?}); use \
             --exl3-prefill exact (the default) for bytewise prefill/packed/prefix parity, or \
             pass --route decode without --check-packed-prefill/--prefix-check-at to verify \
             decode invariance with INT8 prefill loaded (qualify INT8 prefill quality via \
             `cuteafd bench` fidelity scoring)",
            args.route.label(),
            args.runs_packed(),
            args.prefix_check_at,
        );
    }
    Ok(())
}

pub async fn run(args: GoldenArgs) -> Result<()> {
    tokio::task::spawn_blocking(move || run_blocking(args)).await?
}

fn run_blocking(args: GoldenArgs) -> Result<()> {
    if args.check_headers {
        check_headers(&args)?;
        return Ok(());
    }
    let (ids, width, prefill, formats) = args.validate_common()?;
    let world = ids.len();
    let native_lib = args
        .native_lib
        .as_ref()
        .context("muse-glimmer-golden requires --native-lib (or CUTEAFD_NATIVE_LIB)")?;
    let view = args
        .attention
        .selected_view
        .clone()
        .map(Ok)
        .unwrap_or_else(|| args.attention.select(&args.snapshot))?;
    args.attention.validate_view(&view)?;
    crate::cli::publish_core_view(&view);

    let checkpoint = Checkpoint::open(&args.snapshot)?;
    let is_fitq = checkpoint
        .source
        .view
        .as_ref()
        .is_some_and(|v| v.fitq2().is_some());
    let cfg = Rc::new(checkpoint.config.clone());
    if args.check_swa_window_edge && args.tokens.is_none() && args.golden.is_none() {
        let kv_layout = KvLayout::new(&cfg, world, formats, width as u64)?;
        // SAFETY: operator-selected native ABI; outlives all device buffers and streams.
        let lib = unsafe { NativeLibrary::load(native_lib)? };
        lib.cuda_set_device(ids[0])?;
        let device = Device {
            library: &lib,
            id: ids[0],
        };
        let programs = device.run(|| {
            lib.programs()?
                .with_manifest_for_sms(&args.manifest, lib.sm_count()? as usize)
        })?;
        let attn_filter =
            AttentionProgramFilter::for_rank(world, formats, kv_layout.ring.rows, true)?;
        let attention = device.run(|| {
            programs.load_matching(|s| attn_filter.matches(s))?;
            super::programs::AttentionPrograms::bind(
                device,
                &programs,
                &cfg,
                world,
                &kv_layout,
                formats,
                width,
                prefill,
            )
        })?;
        let report = super::swa_window_edge::run_gpu_kernel_check(
            device,
            &attention,
            &cfg,
            world,
            &kv_layout,
            formats,
        )?;
        if let Some(dir) = args.dump_dir.as_deref() {
            std::fs::create_dir_all(dir)?;
            std::fs::write(
                dir.join("summary.json"),
                serde_json::to_vec_pretty(&serde_json::json!({
                    "family": FAMILY,
                    "swa_window_edge": report,
                }))?,
            )?;
        }
        return Ok(());
    }
    let loaded = load_input(&args, &cfg)?;
    let tokens = &loaded.tokens;
    let total_tokens = tokens.len();
    ensure!(
        args.prefix_len < total_tokens,
        "muse-glimmer-golden --prefix-len {} must be < sequence length {total_tokens}",
        args.prefix_len
    );
    if let Some(at) = args.prefix_check_at {
        ensure!(
            at > 0 && at < total_tokens,
            "muse-glimmer-golden --prefix-check-at {at} must be in 1..{total_tokens}"
        );
    }
    let compare_rows = total_tokens - args.prefix_len;
    let batch_widths = resolved_batch_widths(
        &args.batch_widths,
        compare_rows,
        args.max_batch_width(width),
        args.needs_batch_widths(),
        args.check_decode_graphs,
    )?;
    let kv_layout = KvLayout::new(&cfg, world, formats, width as u64)?;
    let (packed_plan, peer) = if args.runs_packed() {
        let (plan, peer) = packed_inputs(&args, &cfg, tokens, kv_layout.ring.rows as usize)?;
        (Some(plan), peer)
    } else {
        (None, None)
    };
    let layouts = (0..world)
        .map(|rank| checkpoint.weights(rank, world))
        .collect::<Result<Vec<_>>>()?;
    let has_dense = layouts.iter().any(|l| !l.dense.is_empty());
    let manifest_json = if has_dense {
        let raw = std::fs::read_to_string(&args.manifest)
            .with_context(|| format!("reading program manifest {}", args.manifest.display()))?;
        Some(
            serde_json::from_str::<serde_json::Value>(&raw)
                .with_context(|| format!("parsing program manifest {}", args.manifest.display()))?,
        )
    } else {
        None
    };
    let fitq_dense = has_dense.then_some(layouts[0].dense.as_slice());
    let fitq_prefill = admission::fitq_prefill_policy_with_manifest(
        &checkpoint.source,
        args.fitq_prefill,
        width as u32,
        fitq_dense,
        manifest_json.as_ref(),
        width.max(prefill),
    )?;
    validate_fitq_prefill_for_run(fitq_prefill, &args)?;
    let (fitq_decode, fitq_decode_decision) = admission::fitq_decode_decision_with_manifest(
        &checkpoint.source,
        args.fitq_decode,
        width as u32,
        fitq_dense,
        manifest_json.as_ref(),
    )?;
    if let Some(decision) = &fitq_decode_decision {
        if let Some(why) = &decision.why_exact {
            tracing::warn!(
                requested = %args.fitq_decode,
                decode = %decision.decode,
                "EXL3 decode: EXL3_DECODE={} runs at 16 bits, because {why}",
                args.fitq_decode
            );
        } else {
            tracing::info!(
                requested = %args.fitq_decode,
                decode = %decision.decode,
                "EXL3 decode"
            );
        }
    }
    let (effective_buckets, decode_bucket_note) = admission::buckets_for_fitq_decode_with_manifest(
        args.decode_graph_buckets.into(),
        fitq_decode,
        fitq_dense,
        manifest_json.as_ref(),
        width,
    )?;
    if let Some(note) = &decode_bucket_note {
        tracing::info!("{note}");
    }
    let planned_bucketed = admission::resolve_buckets(
        effective_buckets,
        world,
        args.check_decode_graphs,
        width as u32,
    )?;
    let policies = current_graph_policies(
        world,
        cfg.num_hidden_layers,
        args.check_decode_graphs,
        planned_bucketed,
        width,
        is_fitq,
    )?;
    let dense_scratch = layouts
        .iter()
        .map(|l| {
            admission::dense_scratch_layout(
                &l.dense,
                width,
                width.max(prefill),
                fitq_prefill,
                fitq_decode,
                manifest_json.as_ref(),
            )
        })
        .collect::<Result<Vec<_>>>()?;

    // SAFETY: operator-selected native ABI; outlives all device buffers, streams, and graphs.
    let lib = unsafe { NativeLibrary::load(native_lib)? };
    lib.cuda_set_device(ids[0])?;
    let devices: Vec<Device<'_>> = ids.iter().map(|&id| Device { library: &lib, id }).collect();
    let programs = devices
        .iter()
        .map(|d| {
            d.run(|| {
                lib.programs()?
                    .with_manifest_for_sms(&args.manifest, lib.sm_count()? as usize)
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let attn_filter = AttentionProgramFilter::for_rank(
        world,
        formats,
        kv_layout.ring.rows,
        planned_bucketed || args.check_swa_window_edge,
    )?;
    let mut projections = Vec::with_capacity(world);
    for (rank, d) in devices.iter().enumerate() {
        let proj = d.run(|| {
            programs[rank].load_matching(|s| attn_filter.matches(s))?;
            if !layouts[rank].dense.is_empty() {
                let filter = FitqProgramFilter::for_package(
                    &layouts[rank].dense,
                    world == 2,
                    fitq_prefill.dense(),
                    fitq_decode.is_int8(),
                    programs[rank].family_metadata("dense_trellis_k6")?,
                )?;
                programs[rank].load_matching(|s| filter.matches(s))?;
            }
            ExactProjections::load(&programs[rank], &layouts[rank], width, prefill)
        })?;
        projections.push(Some(proj));
    }
    let swa_window_edge_summary = if args.check_swa_window_edge {
        let attention = devices[0].run(|| {
            super::programs::AttentionPrograms::bind(
                devices[0],
                &programs[0],
                &cfg,
                world,
                &kv_layout,
                formats,
                width,
                prefill,
            )
        })?;
        super::swa_window_edge::run_gpu_kernel_check(
            devices[0],
            &attention,
            &cfg,
            world,
            &kv_layout,
            formats,
        )?
    } else {
        serde_json::Value::Null
    };
    if world == 2 {
        for (rank, d) in devices.iter().enumerate() {
            d.run(|| {
                lib.cuda_enable_peer(ids[1 - rank])?;
                lib.peer_exchange_initialize()
            })?;
        }
    }

    let seq_pages = total_tokens.div_ceil(PAGE_ROWS as usize);
    let slots = if peer.is_some() || args.check_multi_seq {
        4
    } else if args.prefix_check_at.is_some() || packed_plan.is_some() {
        3
    } else {
        2
    };
    let total_pages = seq_pages * slots;
    let context = total_tokens
        .max(cfg.sliding_window + width)
        .min(cfg.max_position_embeddings);
    let arenas = devices
        .iter()
        .zip(&layouts)
        .map(|(&d, l)| {
            DeviceWeightArena::new(d, l.arena.clone(), ArenaTag::weights("glimmer/target"))
        })
        .collect::<Result<Vec<_>>>()?;

    let live_buckets = planned_bucketed.then(|| admission::decode_graph_rungs(width, true));
    let mut ranks = Vec::with_capacity(world);
    let mut bf16_edges = Vec::new();
    let mut dense_edges = Vec::new();
    for (rank, &device) in devices.iter().enumerate() {
        let weights = device.run(|| {
            Weights::mount(
                device,
                &checkpoint,
                &layouts[rank],
                &arenas[rank],
                &programs[rank],
                projections[rank]
                    .take()
                    .context("missing Glimmer projection inventory")?,
                width,
                width.max(prefill),
                fitq_prefill,
                fitq_decode,
                live_buckets.as_deref(),
                dense_scratch[rank].as_ref(),
            )
        })?;
        let kv = Kv::new(device, &cfg, world, formats, width, total_pages, slots)?;
        let r = Rank::new(
            device,
            cfg.clone(),
            Rc::new(kv),
            Rc::new(weights),
            &programs[rank],
            rank,
            world,
            context,
            policies[rank].bytes,
            prefill,
        )?;
        let (rank_bf16, rank_dense) = r.route_thresholds(width)?;
        bf16_edges.extend(rank_bf16);
        dense_edges.extend(rank_dense);
        decode_graph::device::set_reserve_policy(device.id, policies[rank])?;
        ranks.push(r);
    }
    bf16_edges.sort_unstable();
    bf16_edges.dedup();
    dense_edges.sort_unstable();
    dense_edges.dedup();
    let thresholds = live_rows::thresholds(&bf16_edges, &dense_edges);
    let mut missing_live: Vec<String> = ranks
        .iter()
        .flat_map(|r| r.missing_live_programs())
        .collect();
    missing_live.sort();
    missing_live.dedup();
    let graph_state =
        DecodeGraphState::effective(args.check_decode_graphs, policies.iter().copied());
    let runtime_buckets_mode = match effective_buckets {
        cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode::Off => {
            DecodeGraphBuckets::Off
        }
        cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode::Auto => {
            DecodeGraphBuckets::Auto
        }
        cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode::On => {
            DecodeGraphBuckets::On
        }
    };
    let bucketed = live_rows::resolve(
        runtime_buckets_mode,
        world,
        live_rows::QUALIFIED,
        graph_state,
        width,
        || LiveDecodeRequirements::checked(missing_live, Vec::new()),
        &thresholds,
    )?;

    // Clone handles before moving `ranks` into `Engine` / `Glimmer`, and drop them inside a
    // nested block before `backend` drops so `Rank`'s stream-first drop order is preserved.
    let kv_handles: Vec<(Rc<Stream<'_>>, Rc<Kv<'_>>)> = ranks
        .iter()
        .map(|r| (r.stream.clone(), r.kv.clone()))
        .collect();
    lib.cuda_set_device(ids[0])?;
    let mut engine = Engine::new(ranks, bucketed)?;
    engine.prewarm(args.check_decode_graphs)?;
    let graphs_prewarmed = args.check_decode_graphs && decode_graph::prewarm_enabled();
    if graphs_prewarmed {
        let resident_keys = engine.require_decode_graphs_resident()?;
        println!(
            "muse-glimmer-golden decode graphs prewarmed and resident on {world} rank(s) ({resident_keys} key(s)/rank, bucketed={bucketed})"
        );
    }
    let marks = if args.prefix_check_at.is_some() { 2 } else { 0 };
    let backend = Glimmer::new(
        engine,
        NoMedia,
        marks,
        context,
        prefill,
        PackingMode::Unrestricted,
    );

    let result = {
        let vocab = cfg.vocab_size;
        let (target, swa) = kv_record_owners(&cfg, world, formats);
        let kv_records = golden_kv::records(target, swa, Vec::new());
        golden_kv::emit(&kv_records, vocab)?;

        let logits_dir = args.save_logits.as_deref().or(args.dump_dir.as_deref());
        let mut logits_writer = if let Some(dir) = logits_dir {
            std::fs::create_dir_all(dir)?;
            golden_kv::save(dir, &kv_records, vocab)?;
            Some(BufWriter::new(File::create(dir.join("logits.bin"))?))
        } else {
            None
        };

        // Slot 0 holds the cold `N=1` reference state for the entire run so every arm, packed
        // prefill unit, and prefix-restore continuation can verify against unshared cold `N=1`.
        let mut pool = RefPagePool::new(total_pages, PAGE_ROWS as usize);
        let pages_n1 = pool.alloc(seq_pages)?;
        zero_slot_kv(&kv_handles, &cfg, 0, &pages_n1)?;

        // Arm 0: serial N=1 reference in slot 0.
        let mut p_n1 = Placement {
            slot: 0,
            pages: pages_n1.clone(),
            len: 0,
            media: None,
        };
        if args.prefix_len > 0 {
            prefill_silent(&backend, &mut p_n1, &tokens[..args.prefix_len], prefill, &pool)?;
        }
        let keep_exact = compare_rows <= EXACT_DETAIL_ROW_LIMIT;
        let mut n1_row_hashes = Vec::with_capacity(compare_rows);
        let mut n1_argmax = Vec::with_capacity(compare_rows);
        let mut n1_exact: Option<Vec<f32>> =
            keep_exact.then(|| Vec::with_capacity(compare_rows * vocab));
        let mut n1_overall = Sha256::new();

        // Optional reference scoring state (only when --nll is set).
        let raw_ref = match &loaded.reference {
            ReferenceSource::RawLogits { path, rows, vocab } if args.nll => {
                ReferenceRows::open(path, *rows, *vocab, false)?
            }
            ReferenceSource::WindowSet {
                logits_path,
                positions,
                vocab,
                ..
            } if args.nll => ReferenceRows::open(logits_path, positions.len(), *vocab, false)?,
            _ => None,
        };
        let mut raw_metrics = RowMetrics::default();
        let mut published_slices: Vec<(usize, Vec<f32>)> = Vec::new();
        let published_positions: BTreeSet<usize> = match &loaded.reference {
            ReferenceSource::PublishedWindow(win) if args.nll => {
                win.positions.iter().map(|p| p.pos).collect()
            }
            _ => Default::default(),
        };

        step_sequence(
            &backend,
            &mut p_n1,
            &tokens[args.prefix_len..],
            ExecMode::DecodeEager,
            1,
            &pool,
            |rel_row, row| {
                let pos = args.prefix_len + rel_row;
                n1_row_hashes.push(row_sha256(row));
                n1_argmax.push(row_argmax(row));
                for v in row {
                    n1_overall.update(v.to_le_bytes());
                }
                if let Some(exact) = &mut n1_exact {
                    exact.extend_from_slice(row);
                }
                if let Some(writer) = &mut logits_writer {
                    write_f32_row(writer, row)?;
                }
                if args.nll {
                    match &loaded.reference {
                        ReferenceSource::RawLogits { .. } => {
                            let theirs = raw_ref.as_ref().map(|r| r.row(pos)).transpose()?;
                            let next = tokens.get(pos + 1).copied();
                            raw_metrics.push(row, theirs.as_deref(), next)?;
                        }
                        ReferenceSource::WindowSet {
                            positions, roles, ..
                        } => {
                            let target_pos = pos + 1;
                            if let Some(idx) = positions.iter().position(|&p| p == target_pos) {
                                if roles.is_empty()
                                    || roles.get(target_pos).map(String::as_str) == Some("gen")
                                {
                                    let theirs =
                                        raw_ref.as_ref().map(|r| r.row(idx)).transpose()?;
                                    raw_metrics.push(
                                        row,
                                        theirs.as_deref(),
                                        tokens.get(target_pos).copied(),
                                    )?;
                                }
                            }
                        }
                        ReferenceSource::PublishedWindow(_) => {
                            if published_positions.contains(&(pos + 1)) {
                                published_slices.push((pos + 1, row.to_vec()));
                            }
                        }
                        ReferenceSource::None => {
                            raw_metrics.push(row, None, tokens.get(pos + 1).copied())?;
                        }
                    }
                }
                Ok(())
            },
        )?;
        if let Some(mut writer) = logits_writer {
            writer.flush()?;
        }
        let n1_digest = format!("{:x}", n1_overall.finalize());
        println!(
            "muse-glimmer-golden logits digest={n1_digest} rows={compare_rows} prefix={} total={} vocab={vocab} gpus={world} decode_rows={width} prefill_rows={prefill} exl3_prefill={fitq_prefill} exl3_decode={fitq_decode} gqa_kv={} swa_kv={}",
            args.prefix_len,
            total_tokens,
            formats.full.label(),
            formats.sliding.label(),
        );

        let compare_arms = plan_compare_arms(
            args.route,
            &batch_widths,
            compare_rows,
            width,
            prefill,
            args.check_decode_graphs,
            graphs_prewarmed,
            bucketed,
        );
        let mut arms_summary = Vec::new();
        if !compare_arms.is_empty() {
            let bms = kv_layout.open_page.is_some();
            let first_full_layer = cfg
                .layer_types
                .iter()
                .position(|&t| t == Layer::FullAttention);
            let pages_n = pool.alloc(seq_pages)?;
            for arm in compare_arms {
                let route_name = arm.route_name;
                let mode = arm.mode;
                let n = arm.width;
                let arm_bit_exact = compare_arm_expects_bit_exact(
                    bms,
                    mode,
                    n,
                    args.prefix_len,
                    compare_rows,
                );
                zero_slot_kv(&kv_handles, &cfg, 1, &pages_n)?;
                let mut p_n = Placement {
                    slot: 1,
                    pages: pages_n.clone(),
                    len: 0,
                    media: None,
                };
                if args.prefix_len > 0 {
                    prefill_silent(&backend, &mut p_n, &tokens[..args.prefix_len], prefill, &pool)?;
                }
                let before_graphs = matches!(mode, ExecMode::DecodeGraph)
                    .then(|| snapshot_decode_counters(&ids));
                let mut arm_overall = Sha256::new();
                let mut checked_rows = 0usize;
                let mut diff_rows = 0usize;
                let mut first_diff_rows = Vec::new();
                let mut first_diff_detail: Option<String> = None;
                let mut max_abs = 0.0f32;
                let mut argmax_diffs = 0usize;
                let mut all_finite = true;
                let mut arm_cos_sum = 0.0f64;
                let mut arm_min_cos = 1.0f64;
                let mut arm_metrics = RowMetrics::default();

                let steps = step_sequence(
                    &backend,
                    &mut p_n,
                    &tokens[args.prefix_len..],
                    mode,
                    n,
                    &pool,
                    |rel_row, row| {
                        checked_rows += 1;
                        if !row.iter().all(|v| v.is_finite()) {
                            all_finite = false;
                        }
                        for v in row {
                            arm_overall.update(v.to_le_bytes());
                        }
                        let h = row_sha256(row);
                        if h != n1_row_hashes[rel_row] {
                            diff_rows += 1;
                            if first_diff_rows.len() < 8 {
                                first_diff_rows.push(args.prefix_len + rel_row);
                            }
                            if row_argmax(row) != n1_argmax[rel_row] {
                                argmax_diffs += 1;
                            }
                        }
                        if let Some(exact) = &n1_exact {
                            let base = &exact[rel_row * vocab..(rel_row + 1) * vocab];
                            if !arm_bit_exact {
                                let c = logit_cosine(row, base);
                                arm_cos_sum += c;
                                arm_min_cos = arm_min_cos.min(c);
                                let pos = args.prefix_len + rel_row;
                                arm_metrics.push(row, Some(base), tokens.get(pos + 1).copied())?;
                            }
                            if h != n1_row_hashes[rel_row] {
                                for (col, (&a, &b)) in base.iter().zip(row).enumerate() {
                                    let diff = (a - b).abs();
                                    if diff > max_abs {
                                        max_abs = diff;
                                    }
                                    if first_diff_detail.is_none() && a.to_bits() != b.to_bits() {
                                        first_diff_detail = Some(format!(
                                            "pos={} col={col} n1={a} (0x{:08x}) actual={b} (0x{:08x})",
                                            args.prefix_len + rel_row,
                                            a.to_bits(),
                                            b.to_bits()
                                        ));
                                    }
                                }
                            }
                        }
                        Ok(())
                    },
                )?;
                let graph_deltas = if let Some(before) = before_graphs {
                    backend.finish_and_observe()?;
                    let keys_per_step = backend.keys_per_step();
                    let main_bucket = backend.verify_bucket_rows(n.min(compare_rows), false);
                    backend.require_decode_graph_bucket_resident(main_bucket)?;
                    let tail = compare_rows % n;
                    if tail > 0 {
                        let tail_bucket = backend.verify_bucket_rows(tail, false);
                        if tail_bucket != main_bucket {
                            backend.require_decode_graph_bucket_resident(tail_bucket)?;
                        }
                    }
                    if graphs_prewarmed {
                        backend.require_decode_graphs_resident()?;
                    }
                    let after = snapshot_decode_counters(&ids);
                    let deltas = verify_graph_arm_deltas(
                        route_name,
                        &before,
                        &after,
                        steps,
                        keys_per_step,
                    )?;
                    Some((keys_per_step, deltas))
                } else {
                    None
                };
                let arm_digest = format!("{:x}", arm_overall.finalize());
                let kv_cmp = if args.check_kv {
                    Some(compare_kv_slots(
                        &kv_handles,
                        &cfg,
                        0,
                        &pages_n1,
                        1,
                        &pages_n,
                        total_tokens,
                    )?)
                } else {
                    None
                };
                let full_digest_match = checked_rows < compare_rows || arm_digest == n1_digest;
                let logits_exact = checked_rows > 0 && diff_rows == 0 && full_digest_match;
                let kv_exact = kv_cmp.as_ref().is_none_or(|c| c.mismatch.is_none());
                let graph_note = match &graph_deltas {
                    None => String::new(),
                    Some((keys, deltas)) => {
                        let launches: u64 = deltas.iter().map(|d| d.launches).sum();
                        let hits: u64 = deltas.iter().map(|d| d.hits).sum();
                        let captures: u64 = deltas.iter().map(|d| d.captures).sum();
                        format!(" graphs(keys={keys}/rank captures={captures} hits={hits} launches={launches})")
                    }
                };
                if arm_bit_exact {
                    println!(
                        "muse-glimmer-golden N=1 vs {route_name}(N={n}): logits {} (checked={checked_rows}/{compare_rows}, diff_rows={diff_rows}, argmax_diffs={argmax_diffs}, digest={arm_digest}) kv {}{graph_note}",
                        if logits_exact { "byte-identical" } else { "DIFFERS" },
                        match &kv_cmp {
                            None => "skipped".to_owned(),
                            Some(c) if c.mismatch.is_none() => format!(
                                "byte-identical (full={}B sha={} swa={}B sha={} staging={}B)",
                                c.full_bytes,
                                &c.full_sha256[..12],
                                c.sliding_bytes,
                                &c.sliding_sha256[..12],
                                c.staging_bytes,
                            ),
                            Some(c) => format!("DIFFERS ({})", c.mismatch.as_deref().unwrap_or("")),
                        }
                    );
                    ensure!(
                        logits_exact,
                        "muse-glimmer-golden N=1 vs {route_name}(N={n}) logits mismatch: {diff_rows}/{checked_rows} checked rows differ (first={first_diff_rows:?}, max_abs={max_abs:.6e}, detail={first_diff_detail:?})"
                    );
                    if let Some(c) = &kv_cmp {
                        ensure!(
                            kv_exact,
                            "muse-glimmer-golden N=1 vs {route_name}(N={n}) KV byte mismatch: {}",
                            c.mismatch.as_deref().unwrap_or("unknown")
                        );
                    }
                } else {
                    ensure!(
                        checked_rows > 0 && all_finite,
                        "muse-glimmer-golden N=1 vs {route_name}(N={n}) BMS multi-page prefill produced non-finite or empty logits (checked={checked_rows}, finite={all_finite})"
                    );
                    // Layers 0..=first_full_layer have identical inputs when prefix_len == 0
                    // and total_tokens <= 1024; verify `bms_seal_from` (launch rows) matches
                    // `bms_seal` (staging) bit-for-bit on the first full-attention layer.
                    if args.prefix_len == 0 && total_tokens <= PREFILL_ROUNDING_SPLIT_BOUNDARY {
                        if let (Some(c), Some(fl)) = (&kv_cmp, first_full_layer) {
                            ensure!(
                                c.first_mismatch_layer.is_none_or(|l| l > fl),
                                "muse-glimmer-golden N=1 vs {route_name}(N={n}) BMS seal mismatch at/before first full layer {fl}: {}",
                                c.mismatch.as_deref().unwrap_or("unknown")
                            );
                        }
                    }
                    let stats = if n1_exact.is_some() && arm_metrics.rows > 0 {
                        let r = arm_metrics.rows as f64;
                        let scored = arm_metrics.scored;
                        let st = PrefillRoundingStats {
                            rows_lt_1024: 0,
                            rows_lt_1024_diffs: 0,
                            wide_lt_1024_diffs: 0,
                            rows_ge_1024: arm_metrics.rows,
                            rows_ge_1024_diffs: diff_rows,
                            mean_cos: arm_cos_sum / r,
                            min_cos: arm_min_cos,
                            mean_kl: arm_metrics.kl / r,
                            top1: arm_metrics.agree as f64 / r,
                            mean_nll: if scored > 0 {
                                arm_metrics.nll / scored as f64
                            } else {
                                0.0
                            },
                            decode_nll: if scored > 0 {
                                arm_metrics.reference_nll / scored as f64
                            } else {
                                0.0
                            },
                            scored_rows: scored,
                            max_abs,
                        };
                        check_prefill_rounding_stats(&st, 0, true, false)?;
                        Some(st)
                    } else {
                        None
                    };
                    let seal_note = match (&kv_cmp, first_full_layer) {
                        (Some(_), Some(fl))
                            if args.prefix_len == 0
                                && total_tokens <= PREFILL_ROUNDING_SPLIT_BOUNDARY =>
                        {
                            format!(" first_full_layer={fl}_kv_exact=true")
                        }
                        _ => String::new(),
                    };
                    let metrics_note = match stats {
                        Some(st) => format!(
                            " mean_cos={:.6} min_cos={:.6} mean_kl={:.6} top1={:.2}% nll={:.5} vs n1 {:.5} max_abs={max_abs:.4e}",
                            st.mean_cos,
                            st.min_cos,
                            st.mean_kl,
                            st.top1 * 100.0,
                            st.mean_nll,
                            st.decode_nll,
                        ),
                        None => String::new(),
                    };
                    println!(
                        "muse-glimmer-golden N=1 vs {route_name}(N={n}): BMS multi-page prefill-before-seal verified (checked={checked_rows}/{compare_rows}, diff_rows={diff_rows}, argmax_diffs={argmax_diffs},{seal_note}{metrics_note}, digest={arm_digest})"
                    );
                }
                arms_summary.push(serde_json::json!({
                    "route": route_name,
                    "batch_width": n,
                    "steps": steps,
                    "checked_rows": checked_rows,
                    "logits_byte_identical": logits_exact,
                    "logits_sha256": arm_digest,
                    "kv_checked": args.check_kv,
                    "kv_byte_identical": kv_exact,
                    "kv_full_sha256": kv_cmp.as_ref().map(|c| c.full_sha256.as_str()),
                    "kv_sliding_sha256": kv_cmp.as_ref().map(|c| c.sliding_sha256.as_str()),
                    "kv_staging_sha256": kv_cmp.as_ref().map(|c| c.staging_sha256.as_str()),
                    "decode_graphs": graph_deltas.as_ref().map(|(keys, deltas)| serde_json::json!({
                        "resident_keys_per_rank": keys,
                        "devices": deltas.iter().map(|d| serde_json::json!({
                            "device": d.device,
                            "captures": d.captures,
                            "hits": d.hits,
                            "launches": d.launches,
                        })).collect::<Vec<_>>(),
                    })),
                }));
            }
            pool.release(&pages_n);
        }

        // Optional 2-sequence `prefill_packed` check covering multi-member packed units up to
        // `prefill_rows` (4096), distinct starting/restored page offsets, `sliding_strips`,
        // BMS per-slot `page_pieces`, and non-contiguous head gathers.
        let mut packed_summary = serde_json::Value::Null;
        if let Some(plan) = packed_plan {
            let tokens_b = peer.as_deref().unwrap_or(tokens);
            let pages_a = pool.alloc(seq_pages)?;
            let pages_b = pool.alloc(seq_pages)?;
            zero_slot_kv(&kv_handles, &cfg, 1, &pages_a)?;
            zero_slot_kv(&kv_handles, &cfg, 2, &pages_b)?;
            let mut p_a = Placement {
                slot: 1,
                pages: pages_a,
                len: 0,
                media: None,
            };
            let mut p_b = Placement {
                slot: 2,
                pages: pages_b,
                len: 0,
                media: None,
            };
            if plan.start_a > 0 {
                prefill_silent(&backend, &mut p_a, &tokens[..plan.start_a], prefill, &pool)?;
            }
            if plan.start_b > 0 {
                prefill_silent(
                    &backend,
                    &mut p_b,
                    &tokens_b[..plan.start_b],
                    prefill,
                    &pool,
                )?;
            }
            let expected_pos = [plan.end_a() - 1, plan.end_b() - 1];
            let mut member_hashes: [Option<[u8; 32]>; 2] = [None, None];
            let (mut draft_a, mut draft_b) = (DraftState::default(), DraftState::default());
            let mut seqs = [
                scheduler::PrefillSeq {
                    placement: &mut p_a,
                    tokens: &tokens[plan.start_a..plan.end_a()],
                    start: plan.start_a,
                    next: tokens.get(plan.end_a()).copied(),
                    draft: &mut draft_a,
                    neural: false,
                },
                scheduler::PrefillSeq {
                    placement: &mut p_b,
                    tokens: &tokens_b[plan.start_b..plan.end_b()],
                    start: plan.start_b,
                    next: tokens_b.get(plan.end_b()).copied(),
                    draft: &mut draft_b,
                    neural: false,
                },
            ];
            let outcomes = backend.prefill_packed(&mut seqs, &pool, &mut |idx, logits| {
                let res = (|| -> Result<()> {
                    ensure!(idx < 2, "unexpected packed member index {idx}");
                    let host = logits.to_host(backend.library())?;
                    ensure!(
                        host.len() == vocab,
                        "unexpected packed member {idx} logits length {} (expected {vocab})",
                        host.len()
                    );
                    ensure!(
                        host.iter().all(|v| v.is_finite()),
                        "non-finite logit in packed member {idx} at position {}",
                        expected_pos[idx]
                    );
                    member_hashes[idx] = Some(row_sha256(&host));
                    Ok(())
                })();
                Ok(res)
            })?;
            ensure!(
                outcomes.len() == 2,
                "unexpected packed prefill outcome count {}",
                outcomes.len()
            );
            for (idx, outcome) in outcomes.into_iter().enumerate() {
                outcome.with_context(|| format!("packed prefill member {idx}"))?;
                let actual = member_hashes[idx]
                    .with_context(|| format!("missing packed prefill member {idx} logits"))?;
                if idx == 1 && peer.is_some() {
                    // A different prompt has its own isolated reference below.
                    continue;
                }
                let cold_idx = cold_n1_continuation_index(expected_pos[idx], args.prefix_len)
                    .context("packed member terminal position before prefix_len")?;
                ensure!(
                    actual == n1_row_hashes[cold_idx],
                    "muse-glimmer-golden prefill_packed member {idx} terminal logit mismatch at pos {}",
                    expected_pos[idx]
                );
            }
            ensure!(
                p_a.len == plan.end_a() && p_b.len == plan.end_b(),
                "packed prefill frontier mismatch: a={} (expected {}), b={} (expected {})",
                p_a.len,
                plan.end_a(),
                p_b.len,
                plan.end_b(),
            );
            if peer.is_some() {
                // Slot 3 is disjoint from both packed members and the cold N=1 arm.
                // Match chunk boundaries exactly, changing only batch membership.
                for (idx, (prompt, start, packed)) in [
                    (tokens.as_slice(), plan.start_a, &p_a),
                    (tokens_b, plan.start_b, &p_b),
                ]
                .into_iter()
                .enumerate()
                {
                    let mut isolated = Placement {
                        slot: 3,
                        pages: pool.alloc(seq_pages)?,
                        len: 0,
                        media: None,
                    };
                    zero_slot_kv(&kv_handles, &cfg, isolated.slot, &isolated.pages)?;
                    prefill_silent(&backend, &mut isolated, &prompt[..start], prefill, &pool)?;
                    let logits = backend
                        .prefill_device(&mut isolated, &prompt[start..], 1, &pool)?
                        .context("missing isolated prefill logits")?
                        .to_host(backend.library())?;
                    ensure!(
                        isolated.len == total_tokens
                            && logits.len() == vocab
                            && Some(row_sha256(&logits)) == member_hashes[idx],
                        "packed member {idx} differs from isolated prefill at {total_tokens}"
                    );
                    let cmp = compare_kv_slots(
                        &kv_handles,
                        &cfg,
                        isolated.slot,
                        &isolated.pages,
                        packed.slot,
                        &packed.pages,
                        total_tokens,
                    )?;
                    ensure!(
                        cmp.mismatch.is_none(),
                        "packed member {idx} KV mismatch vs isolated prefill: {:?}",
                        cmp.mismatch
                    );
                    pool.release(&isolated.pages);
                }
            }
            if plan.end_b() < total_tokens {
                prefill_silent(
                    &backend,
                    &mut p_b,
                    &tokens[plan.end_b()..total_tokens],
                    prefill,
                    &pool,
                )?;
            }
            let packed_kv = if args.check_kv {
                let cmp = compare_kv_slots(
                    &kv_handles,
                    &cfg,
                    0,
                    &pages_n1,
                    if peer.is_some() { p_a.slot } else { p_b.slot },
                    if peer.is_some() {
                        &p_a.pages
                    } else {
                        &p_b.pages
                    },
                    total_tokens,
                )?;
                ensure!(
                    cmp.mismatch.is_none(),
                    "muse-glimmer-golden prefill_packed KV byte mismatch vs cold N=1: {}",
                    cmp.mismatch.as_deref().unwrap_or("unknown")
                );
                Some(cmp)
            } else {
                None
            };
            println!(
                "muse-glimmer-golden {} vs prefill_packed(a={}..{}, b={}..{}, total_rows={}): terminal logits byte-identical, kv {}",
                if peer.is_some() { "isolated prefill (both members)" } else { "N=1" },
                plan.start_a,
                plan.end_a(),
                plan.start_b,
                plan.end_b(),
                plan.total_rows(),
                if packed_kv.is_some() {
                    "byte-identical"
                } else {
                    "skipped"
                },
            );
            packed_summary = serde_json::json!({
                "isolated_members_checked": if peer.is_some() { 2 } else { 0 },
                "member_a": [plan.start_a, plan.end_a()],
                "member_b": [plan.start_b, plan.end_b()],
                "total_rows": plan.total_rows(),
                "terminal_logits_byte_identical": true,
                "kv_checked": args.check_kv,
                "kv_byte_identical": packed_kv.as_ref().is_none_or(|c| c.mismatch.is_none()),
            });
            pool.release(&p_a.pages);
            pool.release(&p_b.pages);
        }

        // Optional exact prefix-restore check at `--prefix-check-at P`.
        // Uses slot 1 (`source`) and slot 2 (`restored`) while keeping cold `N=1` slot 0 intact so
        // continuation logits and final KV bytes are verified directly against unshared cold `N=1`.
        let mut prefix_summary = serde_json::Value::Null;
        if let Some(at) = args.prefix_check_at {
            #[derive(clap::Parser)]
            struct PrefixCli {
                #[command(flatten)]
                prefix: PrefixArgs,
            }
            let prefix_args = <PrefixCli as clap::Parser>::try_parse_from([
                "muse-glimmer-golden",
                "--prefix-cache-entries",
                "2",
                "--prefix-cache-min-tokens",
                "1",
                "--prefix-cache-mark-mib",
                "0",
                "--host-cache-bytes",
                "0",
            ])?
            .prefix;
            let (family, _cache) = backend.prefix_cache(&prefix_args, 1)?;
            let source_pages = pool.alloc(seq_pages)?;
            zero_slot_kv(&kv_handles, &cfg, 1, &source_pages)?;
            let mut source = Placement {
                slot: 1,
                pages: source_pages,
                len: 0,
                media: None,
            };
            prefill_silent(&backend, &mut source, &tokens[..at], prefill, &pool)?;
            for (stream, _) in &kv_handles {
                stream.drain()?;
            }
            family
                .capture(MarkSlot(0), &source, at)
                .map_err(anyhow::Error::from_boxed)?;
            family.drain().map_err(anyhow::Error::from_boxed)?;
            let fork = pool.fork(&source.pages, at, seq_pages)?;
            let private_page_count = {
                let private_pages = fork_private_pages(&source.pages, &fork.pages, at)?;
                // Zero ONLY the newly allocated private pages `fork.pages[shared..]` and slot 2's
                // ring/staging BEFORE `copy_rows`; never touch `fork.pages[..shared]` (shared with source).
                zero_slot_kv(&kv_handles, &cfg, 2, private_pages)?;
                private_pages.len()
            };
            let reuse_bms = fork.copy.is_some()
                && total_tokens >= PAGE_ROWS as usize
                && backend.bms_sealer().is_some();
            let copied_tail_rows = if let Some(copy) = fork.copy {
                if reuse_bms {
                    ensure!(
                        Some(&copy.to) == fork.pages.get(at / PAGE_ROWS as usize),
                        "invalid private tail"
                    );
                    reuse_sealed_page(&kv_handles, &cfg, pages_n1[0], copy.to)?;
                }
                let n = copy.rows;
                family.copy_rows(copy).map_err(anyhow::Error::from_boxed)?;
                family.drain().map_err(anyhow::Error::from_boxed)?;
                n
            } else {
                0
            };
            let mut restored = Placement {
                slot: 2,
                pages: fork.pages,
                len: 0,
                media: None,
            };
            family
                .restore(Some(MarkSlot(0)), &mut restored, at)
                .map_err(anyhow::Error::from_boxed)?;
            family.drain().map_err(anyhow::Error::from_boxed)?;

            let at_kv = compare_kv_slots(
                &kv_handles,
                &cfg,
                1,
                &source.pages,
                2,
                &restored.pages,
                at,
            )?;
            ensure!(
                at_kv.mismatch.is_none(),
                "muse-glimmer-golden resume at {at}: restored KV state differs: {}",
                at_kv.mismatch.as_deref().unwrap_or("unknown")
            );
            let cont_chunk = batch_widths
                .first()
                .copied()
                .unwrap_or(width)
                .min(width)
                .max(1);
            let mut src_hashes = Vec::with_capacity(total_tokens - at);
            let mut src_overall = Sha256::new();
            let mut src_cold_diffs = 0usize;
            step_sequence(
                &backend,
                &mut source,
                &tokens[at..],
                ExecMode::DecodeEager,
                cont_chunk,
                &pool,
                |rel, row| {
                    let h = row_sha256(row);
                    src_hashes.push(h);
                    for v in row {
                        src_overall.update(v.to_le_bytes());
                    }
                    if let Some(cold_idx) = cold_n1_continuation_index(at + rel, args.prefix_len) {
                        if h != n1_row_hashes[cold_idx] {
                            src_cold_diffs += 1;
                        }
                    }
                    Ok(())
                },
            )?;
            let mut res_src_diffs = 0usize;
            let mut res_cold_diffs = 0usize;
            let mut cold_n1_checked_rows = 0usize;
            let mut res_cold_metrics = RowMetrics::default();
            let mut res_cold_max_abs = 0.0f32;
            let mut res_overall = Sha256::new();
            step_sequence(
                &backend,
                &mut restored,
                &tokens[at..],
                ExecMode::DecodeEager,
                cont_chunk,
                &pool,
                |rel, row| {
                    let h = row_sha256(row);
                    for v in row {
                        res_overall.update(v.to_le_bytes());
                    }
                    if h != src_hashes[rel] {
                        res_src_diffs += 1;
                    }
                    if let Some(cold_idx) = cold_n1_continuation_index(at + rel, args.prefix_len) {
                        cold_n1_checked_rows += 1;
                        if h != n1_row_hashes[cold_idx] {
                            res_cold_diffs += 1;
                        }
                        if let Some(exact) = &n1_exact {
                            let base = &exact[cold_idx * vocab..(cold_idx + 1) * vocab];
                            for (&a, &b) in base.iter().zip(row) {
                                res_cold_max_abs = res_cold_max_abs.max((a - b).abs());
                            }
                            res_cold_metrics.push(
                                row,
                                Some(base),
                                tokens.get(at + rel + 1).copied(),
                            )?;
                        }
                    }
                    Ok(())
                },
            )?;
            let end_kv_src = compare_kv_slots(
                &kv_handles,
                &cfg,
                1,
                &source.pages,
                2,
                &restored.pages,
                total_tokens,
            )?;
            let expect_cold_exact =
                prefix_restore_expects_cold_exact(at, args.prefix_len, kv_layout.open_page.is_some());
            let end_kv_cold = if args.check_kv && expect_cold_exact {
                Some(compare_kv_slots(
                    &kv_handles,
                    &cfg,
                    0,
                    &pages_n1,
                    2,
                    &restored.pages,
                    total_tokens,
                )?)
            } else {
                None
            };
            // Restored vs warm prefilled source is ALWAYS 0-bit byte-identical (state KV,
            // continuation logits, and final KV) at every frontier including past SWA wrap (> 2112).
            ensure!(
                res_src_diffs == 0 && end_kv_src.mismatch.is_none(),
                "muse-glimmer-golden resume at {at}: restored differs from warm prefilled source (res_vs_src_diffs={res_src_diffs}, kv_vs_src={:?})",
                end_kv_src.mismatch,
            );
            if expect_cold_exact {
                ensure!(
                    cold_n1_checked_rows > 0
                        && src_cold_diffs == 0
                        && res_cold_diffs == 0
                        && end_kv_cold.as_ref().is_none_or(|c| c.mismatch.is_none()),
                    "muse-glimmer-golden resume at {at}: cold N=1 mismatch within single-split bound (cold_n1_checked={cold_n1_checked_rows}, src_vs_cold_diffs={src_cold_diffs}, res_vs_cold_diffs={res_cold_diffs}, kv_vs_cold={:?})",
                    end_kv_cold.as_ref().and_then(|c| c.mismatch.as_deref()),
                );
            }
            let cont_digest = format!("{:x}", res_overall.finalize());
            let cold_note = if expect_cold_exact {
                format!("and cold N=1 ({cold_n1_checked_rows} rows 0-bit identical)")
            } else if res_cold_metrics.rows > 0 {
                let r = res_cold_metrics.rows as f64;
                format!(
                    "(past 1024 split-KV boundary vs cold N=1: diff_rows={res_cold_diffs}/{cold_n1_checked_rows}, mean_kl={:.6}, top1={:.2}%, max_abs={res_cold_max_abs:.4e})",
                    res_cold_metrics.kl / r,
                    res_cold_metrics.agree as f64 / r * 100.0,
                )
            } else {
                format!("(past 1024 split-KV boundary vs cold N=1: diff_rows={res_cold_diffs}/{cold_n1_checked_rows})")
            };
            println!(
                "muse-glimmer-golden resume at {at} of {total_tokens} (copied_tail={copied_tail_rows}, chunk={cont_chunk}): state, continuation logits, and final KV 0-bit byte-identical vs warm prefilled source {cold_note} (digest={cont_digest})"
            );
            prefix_summary = serde_json::json!({
                "frontier": at,
                "shared_pages": at / PAGE_ROWS as usize,
                "private_pages": private_page_count,
                "copied_tail_rows": copied_tail_rows,
                "reused_sealed_bms_page": reuse_bms,
                "continuation_rows": total_tokens - at,
                "cold_n1_checked_rows": cold_n1_checked_rows,
                "expect_cold_exact": expect_cold_exact,
                "state_byte_identical": true,
                "continuation_logits_byte_identical": true,
                "final_kv_byte_identical_vs_source": true,
                "cold_n1_logits_byte_identical": src_cold_diffs == 0 && res_cold_diffs == 0,
                "cold_n1_kv_byte_identical": end_kv_cold.as_ref().map(|c| c.mismatch.is_none()),
                "cold_n1_mean_kl": (res_cold_metrics.rows > 0).then(|| res_cold_metrics.kl / res_cold_metrics.rows as f64),
                "cold_n1_top1": (res_cold_metrics.rows > 0).then(|| res_cold_metrics.agree as f64 / res_cold_metrics.rows as f64),
                "continuation_digest": cont_digest,
            });
            pool.release(&restored.pages);
            pool.release(&source.pages);
        }

        // Optional concurrent multi-sequence decode/verify check across bucket rungs.
        let mut multi_seq_summary = serde_json::Value::Null;
        if args.check_multi_seq {
            let bms = kv_layout.open_page.is_some();
            let ms_plan = plan_multi_seq_steps(total_tokens, width, bms)?;
            let totals = ms_plan.totals();
            // 1. Collect isolated single-sequence `DecodeEager(N=1)` reference hashes + final KV hashes.
            let mut ref_row_hashes: [Vec<[u8; 32]>; 3] = Default::default();
            let mut ref_kv_hashes: [(String, String, String); 3] = Default::default();
            let tmp_pages = pool.alloc(seq_pages)?;
            for i in 0..3 {
                zero_slot_kv(&kv_handles, &cfg, 1, &tmp_pages)?;
                let mut iso = Placement {
                    slot: 1,
                    pages: tmp_pages.clone(),
                    len: 0,
                    media: None,
                };
                if ms_plan.starts[i] > 0 {
                    prefill_silent(&backend, &mut iso, &tokens[..ms_plan.starts[i]], prefill, &pool)?;
                }
                let end = ms_plan.starts[i] + totals[i];
                step_sequence(
                    &backend,
                    &mut iso,
                    &tokens[ms_plan.starts[i]..end],
                    ExecMode::DecodeEager,
                    1,
                    &pool,
                    |_rel, row| {
                        ref_row_hashes[i].push(row_sha256(row));
                        Ok(())
                    },
                )?;
                if args.check_kv {
                    ref_kv_hashes[i] = hash_kv_slot(&kv_handles, &cfg, 1, &iso.pages, end)?;
                }
            }
            pool.release(&tmp_pages);

            // 2. Run concurrent 3-sequence batched steps in eager `score_device` and (when enabled)
            //    graphed `verify_device` modes, asserting 0-bit identical logits and final KV bytes.
            let p1_pages = pool.alloc(seq_pages)?;
            let p2_pages = pool.alloc(seq_pages)?;
            let p3_pages = pool.alloc(seq_pages)?;
            let mut mode_reports = Vec::new();
            let modes: &[(&str, bool)] = if args.check_decode_graphs {
                &[("multi_seq_eager", false), ("multi_seq_graph", true)]
            } else {
                &[("multi_seq_eager", false)]
            };
            for &(label, graphed) in modes {
                zero_slot_kv(&kv_handles, &cfg, 1, &p1_pages)?;
                zero_slot_kv(&kv_handles, &cfg, 2, &p2_pages)?;
                zero_slot_kv(&kv_handles, &cfg, 3, &p3_pages)?;
                let mut p1 = Placement { slot: 1, pages: p1_pages.clone(), len: 0, media: None };
                let mut p2 = Placement { slot: 2, pages: p2_pages.clone(), len: 0, media: None };
                let mut p3 = Placement { slot: 3, pages: p3_pages.clone(), len: 0, media: None };
                if ms_plan.starts[0] > 0 {
                    prefill_silent(&backend, &mut p1, &tokens[..ms_plan.starts[0]], prefill, &pool)?;
                }
                if ms_plan.starts[1] > 0 {
                    prefill_silent(&backend, &mut p2, &tokens[..ms_plan.starts[1]], prefill, &pool)?;
                }
                if ms_plan.starts[2] > 0 {
                    prefill_silent(&backend, &mut p3, &tokens[..ms_plan.starts[2]], prefill, &pool)?;
                }
                let before_graphs = graphed.then(|| snapshot_decode_counters(&ids));
                let mut offsets = [0usize; 3];
                let mut touched_buckets = Vec::new();
                for &step in &ms_plan.steps {
                    let s0 = ms_plan.starts[0] + offsets[0];
                    let s1 = ms_plan.starts[1] + offsets[1];
                    let s2 = ms_plan.starts[2] + offsets[2];
                    let t0 = &tokens[s0..s0 + step[0]];
                    let t1 = &tokens[s1..s1 + step[1]];
                    let t2 = &tokens[s2..s2 + step[2]];
                    let total_rows = step[0] + step[1] + step[2];
                    touched_buckets.push(backend.verify_bucket_rows(total_rows, false));
                    let before_lens = [p1.len, p2.len, p3.len];
                    let logits = {
                        let mut batch = [(&mut p1, t0), (&mut p2, t1), (&mut p3, t2)];
                        if graphed {
                            backend.verify_device(&mut batch, false, &pool)?
                        } else {
                            backend.score_device(&mut batch, &pool)?
                        }
                        .context("missing multi-seq logits")?
                    };
                    if let Some(sealer) = backend.bms_sealer() {
                        for (p, before_len) in [(&p1, before_lens[0]), (&p2, before_lens[1]), (&p3, before_lens[2])] {
                            let seals = commit_seals(
                                i32::try_from(p.slot)?,
                                &p.pages,
                                PAGE_ROWS as usize,
                                before_len,
                                p.len,
                            )?;
                            seal_commits(sealer, &seals)?;
                        }
                    }
                    let host = logits.to_host(backend.library())?;
                    ensure!(
                        host.len() == total_rows * vocab,
                        "{label}: unexpected logits len {} (expected {})",
                        host.len(),
                        total_rows * vocab
                    );
                    let mut row_base = 0usize;
                    for i in 0..3 {
                        for r in 0..step[i] {
                            let row = &host[(row_base + r) * vocab..(row_base + r + 1) * vocab];
                            ensure!(
                                row.iter().all(|v| v.is_finite()),
                                "{label}: non-finite logit for seq {i} row {}",
                                offsets[i] + r
                            );
                            ensure!(
                                row_sha256(row) == ref_row_hashes[i][offsets[i] + r],
                                "{label}: multi-seq logit mismatch vs isolated N=1 on seq {i} step {step:?} rel_row {}",
                                offsets[i] + r
                            );
                        }
                        row_base += step[i];
                        offsets[i] += step[i];
                    }
                }
                if let Some(before) = before_graphs {
                    backend.finish_and_observe()?;
                    for &bucket in &touched_buckets {
                        backend.require_decode_graph_bucket_resident(bucket)?;
                    }
                    let after = snapshot_decode_counters(&ids);
                    let keys_per_step = backend.keys_per_step();
                    let arm_label = if graphs_prewarmed {
                        "decode_graph_replay"
                    } else {
                        "decode_graph_capture"
                    };
                    verify_graph_arm_deltas(
                        arm_label,
                        &before,
                        &after,
                        ms_plan.steps.len(),
                        keys_per_step,
                    )?;
                }
                if args.check_kv {
                    for (i, p) in [(0, &p1), (1, &p2), (2, &p3)] {
                        let actual = hash_kv_slot(&kv_handles, &cfg, p.slot, &p.pages, p.len)?;
                        ensure!(
                            actual == ref_kv_hashes[i],
                            "{label}: multi-seq seq {i} KV mismatch vs isolated N=1 (expected {:?}, actual {:?})",
                            ref_kv_hashes[i],
                            actual
                        );
                    }
                }
                println!(
                    "muse-glimmer-golden {label}: 3 concurrent seqs (starts={:?}, steps={:?}, buckets={touched_buckets:?}) logits + KV 0-bit byte-identical vs isolated N=1",
                    ms_plan.starts, ms_plan.steps
                );
                mode_reports.push(serde_json::json!({
                    "mode": label,
                    "buckets": touched_buckets,
                    "logits_byte_identical": true,
                    "kv_byte_identical": args.check_kv,
                }));
            }
            pool.release(&p1_pages);
            pool.release(&p2_pages);
            pool.release(&p3_pages);
            multi_seq_summary = serde_json::json!({
                "starts": ms_plan.starts,
                "steps": ms_plan.steps,
                "modes": mode_reports,
            });
        }

        // Optional prefill-vs-decode split-KV rounding check past 1,024 tokens.
        let mut prefill_rounding_summary = serde_json::Value::Null;
        if args.check_prefill_rounding {
            let exact = n1_exact.as_ref().context(
                "muse-glimmer-golden --check-prefill-rounding requires compare_rows <= 512 (set --prefix-len appropriately)",
            )?;
            let pre_pages = pool.alloc(seq_pages)?;
            let lt1024_len = plan_prefill_lt1024_len(args.prefix_len, total_tokens);
            let mut pre_lt1024_rows = 0usize;
            let mut pre_lt1024_diffs = 0usize;
            let mut wide_lt1024_diffs = 0usize;
            let mut pre_ge1024_diffs = 0usize;
            let mut pre_ge1024_rows = 0usize;
            let mut max_abs = 0.0f32;
            let mut cos_sum = 0.0f64;
            let mut min_cos = 1.0f64;
            let mut metrics = RowMetrics::default();

            // Pass 1 (non-vacuous `< 1024` check): `ExecMode::Prefill` emits at most
            // `decode_width` tail logits per call, so chunk `[prefix_len..min(1024, total))`
            // by `width` to verify every single row below 1,024 keys 0-bit exact.
            if lt1024_len > 0 {
                zero_slot_kv(&kv_handles, &cfg, 1, &pre_pages)?;
                let mut p_lt = Placement {
                    slot: 1,
                    pages: pre_pages.clone(),
                    len: 0,
                    media: None,
                };
                if args.prefix_len > 0 {
                    prefill_silent(&backend, &mut p_lt, &tokens[..args.prefix_len], prefill, &pool)?;
                }
                step_sequence(
                    &backend,
                    &mut p_lt,
                    &tokens[args.prefix_len..args.prefix_len + lt1024_len],
                    ExecMode::Prefill,
                    width,
                    &pool,
                    |rel_row, row| {
                        pre_lt1024_rows += 1;
                        if row_sha256(row) != n1_row_hashes[rel_row] {
                            pre_lt1024_diffs += 1;
                        }
                        Ok(())
                    },
                )?;
            }

            // Pass 2 (wide `Cycle::Prefill` spanning/past 1,024 keys): single wide chunk
            // (`compare_rows.min(prefill)`) verifies split-KV reduction rounding on `>= 1024`
            // rows while still asserting any returned `< 1024` tail rows stay 0-bit exact.
            let pre_chunk = compare_rows.min(prefill);
            if total_tokens > PREFILL_ROUNDING_SPLIT_BOUNDARY {
                zero_slot_kv(&kv_handles, &cfg, 1, &pre_pages)?;
                let mut p_pre = Placement {
                    slot: 1,
                    pages: pre_pages.clone(),
                    len: 0,
                    media: None,
                };
                if args.prefix_len > 0 {
                    prefill_silent(
                        &backend,
                        &mut p_pre,
                        &tokens[..args.prefix_len],
                        prefill,
                        &pool,
                    )?;
                }
                step_sequence(
                    &backend,
                    &mut p_pre,
                    &tokens[args.prefix_len..],
                    ExecMode::Prefill,
                    pre_chunk,
                    &pool,
                    |rel_row, row| {
                        let pos = args.prefix_len + rel_row;
                        let base = &exact[rel_row * vocab..(rel_row + 1) * vocab];
                        let differs = row_sha256(row) != n1_row_hashes[rel_row];
                        if pos < PREFILL_ROUNDING_SPLIT_BOUNDARY {
                            if differs {
                                wide_lt1024_diffs += 1;
                            }
                        } else {
                            pre_ge1024_rows += 1;
                            if differs {
                                pre_ge1024_diffs += 1;
                            }
                            for (&a, &b) in base.iter().zip(row) {
                                max_abs = max_abs.max((a - b).abs());
                            }
                            let cos = logit_cosine(row, base);
                            cos_sum += cos;
                            min_cos = min_cos.min(cos);
                            metrics.push(row, Some(base), tokens.get(pos + 1).copied())?;
                        }
                        Ok(())
                    },
                )?;
            }
            pool.release(&pre_pages);
            let mean_cos = if pre_ge1024_rows > 0 {
                cos_sum / pre_ge1024_rows as f64
            } else {
                1.0
            };
            let mean_kl = if metrics.rows > 0 {
                metrics.kl / metrics.rows as f64
            } else {
                0.0
            };
            let top1 = if metrics.rows > 0 {
                metrics.agree as f64 / metrics.rows as f64
            } else {
                1.0
            };
            let mean_nll = if metrics.scored > 0 {
                metrics.nll / metrics.scored as f64
            } else {
                0.0
            };
            let ref_nll = if metrics.scored > 0 {
                metrics.reference_nll / metrics.scored as f64
            } else {
                0.0
            };
            let stats = PrefillRoundingStats {
                rows_lt_1024: pre_lt1024_rows,
                rows_lt_1024_diffs: pre_lt1024_diffs,
                wide_lt_1024_diffs: wide_lt1024_diffs,
                rows_ge_1024: pre_ge1024_rows,
                rows_ge_1024_diffs: pre_ge1024_diffs,
                mean_cos,
                min_cos,
                mean_kl,
                top1,
                mean_nll,
                decode_nll: ref_nll,
                scored_rows: metrics.scored,
                max_abs,
            };
            check_prefill_rounding_stats(
                &stats,
                lt1024_len,
                total_tokens > PREFILL_ROUNDING_SPLIT_BOUNDARY,
                fitq_prefill == fitq_prefill::Policy::Exact,
            )?;
            println!(
                "muse-glimmer-golden prefill-vs-decode rounding (chunk={pre_chunk}): rows<1024={pre_lt1024_rows} (diffs={pre_lt1024_diffs}), rows>=1024={pre_ge1024_rows} (diff_rows={pre_ge1024_diffs}, mean_cos={mean_cos:.6}, min_cos={min_cos:.6}, mean_kl={mean_kl:.6}, top1={:.2}%, nll={mean_nll:.5} vs dec {ref_nll:.5}, max_abs={max_abs:.4e}, low_entropy_strict={}) PASS",
                top1 * 100.0,
                stats.low_entropy_strict(),
            );
            prefill_rounding_summary = serde_json::json!({
                "chunk": pre_chunk,
                "rows_lt_1024": pre_lt1024_rows,
                "rows_lt_1024_diffs": pre_lt1024_diffs,
                "rows_ge_1024": pre_ge1024_rows,
                "rows_ge_1024_diffs": pre_ge1024_diffs,
                "mean_cos": mean_cos,
                "min_cos": min_cos,
                "mean_kl": mean_kl,
                "top1": top1,
                "mean_nll": mean_nll,
                "decode_nll": ref_nll,
                "nll_delta": stats.nll_delta(),
                "low_entropy_strict": stats.low_entropy_strict(),
                "max_abs": max_abs,
            });
        }
        pool.release(&pages_n1);

        // Optional reference scoring report.
        let mut nll_summary = serde_json::Value::Null;
        if args.nll {
            match &loaded.reference {
                ReferenceSource::PublishedWindow(win) => {
                    let score = score_window_direct_tail(win, &published_slices, vocab);
                    let gen_score = cuteafd_bench::reference::Fidelity::from_records(
                        score
                            .records
                            .iter()
                            .filter(|r| r.role == "gen")
                            .cloned()
                            .collect(),
                    );
                    let gen_rows = gen_score.records.len();
                    let top1 = if gen_rows > 0 { gen_score.top1 } else { 0.0 };
                    println!(
                        "muse-glimmer-golden window={} generated_rows={gen_rows}: mean NLL={:.6} (ref {:.6}) mean KL={:.6} top-1={:.2}%",
                        win.id,
                        gen_score.nll,
                        gen_score.ref_nll,
                        gen_score.kl,
                        top1 * 100.0,
                    );
                    nll_summary = serde_json::json!({
                        "window": win.id,
                        "generated_rows": gen_rows,
                        "mean_nll": gen_score.nll,
                        "reference_nll": gen_score.ref_nll,
                        "mean_kl": gen_score.kl,
                        "top1": top1,
                    });
                }
                ReferenceSource::RawLogits { .. } => {
                    println!("{}", raw_metrics.context_only_line("muse-glimmer-golden"));
                    let scored = raw_metrics.scored.max(1) as f64;
                    nll_summary = serde_json::json!({
                        "context_only": true,
                        "rows": raw_metrics.rows,
                        "scored": raw_metrics.scored,
                        "mean_nll": raw_metrics.nll / scored,
                        "reference_nll": raw_metrics.reference_nll / scored,
                    });
                }
                ReferenceSource::WindowSet { .. } => {
                    let rows = raw_metrics.rows.max(1) as f64;
                    let scored = raw_metrics.scored.max(1) as f64;
                    println!(
                        "muse-glimmer-golden window={} rows={}: mean NLL={:.6} (ref {:.6}) mean KL={:.6} top-1={:.2}%",
                        loaded.label,
                        raw_metrics.rows,
                        raw_metrics.nll / scored,
                        raw_metrics.reference_nll / scored,
                        raw_metrics.kl / rows,
                        raw_metrics.agree as f64 / rows * 100.0,
                    );
                    nll_summary = serde_json::json!({
                        "window": loaded.label,
                        "rows": raw_metrics.rows,
                        "mean_nll": raw_metrics.nll / scored,
                        "reference_nll": raw_metrics.reference_nll / scored,
                        "mean_kl": raw_metrics.kl / rows,
                        "top1": raw_metrics.agree as f64 / rows,
                    });
                }
                ReferenceSource::None => {
                    let scored = raw_metrics.scored.max(1) as f64;
                    let mean_nll = raw_metrics.nll / scored;
                    println!(
                        "muse-glimmer-golden teacher-forced mean NLL={mean_nll:.6} (scored={} rows)",
                        raw_metrics.scored
                    );
                    nll_summary = serde_json::json!({
                        "scored": raw_metrics.scored,
                        "mean_nll": mean_nll,
                    });
                }
            }
        }

        let summary = serde_json::json!({
            "family": FAMILY,
            "checkpoint_format": if layouts[0].dense.is_empty() { "bf16" } else { "fitq2-k6" },
            "gpus": world,
            "decode_rows": width,
            "prefill_rows": prefill,
            "exl3_prefill": fitq_prefill.to_string(),
            "exl3_decode": fitq_decode.to_string(),
            "route": args.route.label(),
            "gqa_kv_cache": formats.full.label(),
            "swa_kv_cache": formats.sliding.label(),
            "tokens": total_tokens,
            "prefix_len": args.prefix_len,
            "compare_rows": compare_rows,
            "n1_logits_sha256": n1_digest,
            "arms": arms_summary,
            "packed_prefill": packed_summary,
            "prefix_check": prefix_summary,
            "multi_seq": multi_seq_summary,
            "prefill_rounding": prefill_rounding_summary,
            "swa_window_edge": swa_window_edge_summary,
            "nll": nll_summary,
        });
        for dir in [args.save_logits.as_deref(), args.dump_dir.as_deref()]
            .into_iter()
            .flatten()
        {
            std::fs::create_dir_all(dir)?;
            golden_kv::save(dir, &kv_records, vocab)?;
            std::fs::write(
                dir.join("summary.json"),
                serde_json::to_vec_pretty(&summary)?,
            )?;
        }
        Ok::<(), anyhow::Error>(())
    };
    drop(kv_handles);
    drop(backend);
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use cuteafd_core::GqaRowServingLayout;

    #[derive(Debug, Parser)]
    struct TestCli {
        #[command(flatten)]
        args: GoldenArgs,
    }

    fn parse(argv: &[&str]) -> Result<GoldenArgs, clap::Error> {
        let mut full = vec!["muse-glimmer-golden"];
        full.extend_from_slice(argv);
        TestCli::try_parse_from(full).map(|cli| cli.args)
    }

    fn real_config() -> Config {
        let raw: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader-muse-glimmer/tests/4bc2b405-config.json"
        ))
        .unwrap();
        Config::parse(&raw).unwrap()
    }

    #[test]
    fn cli_defaults_and_options_parse_cleanly() -> Result<()> {
        let defaults = parse(&["--snapshot", "/snap", "--check-headers"])?;
        assert_eq!(defaults.devices(), vec![0]);
        assert_eq!(defaults.resolved_decode_rows()?, 64);
        assert_eq!(defaults.prefill_rows, 4096);
        assert_eq!(defaults.kv_formats()?, GLIMMER_DEFAULT_KV);
        assert_eq!(defaults.route, CompareRoute::Both);
        assert!(defaults.check_kv);
        assert!(!defaults.check_decode_graphs);
        assert_eq!(defaults.decode_graph_buckets, DecodeGraphBuckets::Auto);
        assert!(!defaults.check_packed_prefill);
        assert_eq!(defaults.prefix_len, 0);

        let full = parse(&[
            "--snapshot",
            "/snap",
            "--native-lib",
            "/lib.so",
            "--device",
            "0",
            "--split-device",
            "1",
            "--gqa-kv-cache",
            "i8:i4mr",
            "--swa-kv-cache",
            "fp8",
            "--decode-rows",
            "128",
            "--prefill-rows",
            "2048",
            "--tokens",
            "/tokens.json",
            "--batch-widths",
            "4,17,64,128",
            "--route",
            "all",
            "--prefix-len",
            "2040",
            "--check-kv",
            "true",
            "--check-decode-graphs",
            "true",
            "--decode-graph-buckets",
            "on",
            "--check-packed-prefill",
            "true",
            "--prefix-check-at",
            "2112",
            "--nll",
            "--save-logits",
            "/out/logits",
            "--dump-dir",
            "/out/dump",
        ])?;
        assert_eq!(full.devices(), vec![0, 1]);
        assert_eq!(full.resolved_decode_rows()?, 128);
        assert_eq!(full.prefill_rows, 2048);
        assert_eq!(
            full.kv_formats()?,
            MuseKvFormats {
                full: GqaRowServingLayout::I8I4mr,
                sliding: GqaRowServingLayout::Fp8,
            }
        );
        assert_eq!(full.batch_widths, vec![4, 17, 64, 128]);
        assert_eq!(full.route, CompareRoute::All);
        assert_eq!(full.prefix_len, 2040);
        assert!(full.check_decode_graphs);
        assert_eq!(full.decode_graph_buckets, DecodeGraphBuckets::On);
        assert!(full.check_packed_prefill);
        assert_eq!(full.prefix_check_at, Some(2112));
        assert!(full.nll);
        assert_eq!(full.save_logits.as_deref(), Some(Path::new("/out/logits")));
        assert_eq!(full.dump_dir.as_deref(), Some(Path::new("/out/dump")));
        Ok(())
    }

    #[test]
    fn cli_rejects_conflicting_out_of_range_and_n1_batch_widths() -> Result<()> {
        assert!(parse(&["--snapshot", "/s", "--tokens", "/t", "--golden", "/g"]).is_err());

        let bad_split = parse(&["--snapshot", "/s", "--device", "0", "--split-device", "0"])?;
        assert!(bad_split.validate_common().is_err());

        let bad_rows = parse(&["--snapshot", "/s", "--decode-rows", "513"])?;
        assert!(bad_rows.validate_common().is_err());

        let bad_prefill_zero = parse(&["--snapshot", "/s", "--prefill-rows", "0"])?;
        assert!(bad_prefill_zero.validate_common().is_err());

        let bad_prefill_hi = parse(&["--snapshot", "/s", "--prefill-rows", "4097"])?;
        assert!(bad_prefill_hi.validate_common().is_err());

        // N3: --batch-widths 1 without --check-decode-graphs compares eager N=1 against itself
        // and must be refused cleanly, while --check-decode-graphs true allows width 1 to verify
        // bucket rung 1 (`DecodeGraph(N=1)` vs eager `N=1`).
        let bad_n1 = parse(&["--snapshot", "/s", "--batch-widths", "1"])?;
        assert!(bad_n1.validate_common().is_err());
        let bad_n1_mixed = parse(&["--snapshot", "/s", "--batch-widths", "1,17"])?;
        assert!(bad_n1_mixed.validate_common().is_err());
        let ok_n1_graph = parse(&[
            "--snapshot",
            "/s",
            "--route",
            "decode",
            "--check-decode-graphs",
            "true",
            "--batch-widths",
            "1,4,16,48,64",
            "--check-multi-seq",
            "true",
            "--check-prefill-rounding",
            "true",
        ])?;
        assert!(ok_n1_graph.validate_common().is_ok());
        assert!(ok_n1_graph.check_multi_seq && ok_n1_graph.check_prefill_rounding);

        // Decode/both routes cap --batch-widths at --decode-rows; prefill-only allows up to --prefill-rows.
        let bad_width = parse(&["--snapshot", "/s", "--decode-rows", "64", "--batch-widths", "65"])?;
        assert!(bad_width.validate_common().is_err());
        let wide_prefill = parse(&[
            "--snapshot",
            "/s",
            "--decode-rows",
            "64",
            "--prefill-rows",
            "4096",
            "--route",
            "prefill",
            "--batch-widths",
            "256,4096",
        ])?;
        assert!(wide_prefill.validate_common().is_ok());

        // Decode-graphs with --route prefill still require decode-sized widths.
        let wide_with_graphs = parse(&[
            "--snapshot",
            "/s",
            "--decode-rows",
            "64",
            "--route",
            "prefill",
            "--check-decode-graphs",
            "true",
            "--batch-widths",
            "256",
        ])?;
        assert!(wide_with_graphs.validate_common().is_err());

        // Packed prefill requires decode_rows >= 2 and prefill_rows >= 2.
        let packed_tiny = parse(&[
            "--snapshot",
            "/s",
            "--decode-rows",
            "1",
            "--route",
            "packed",
        ])?;
        assert!(packed_tiny.validate_common().is_err());

        let bad_max = parse(&["--snapshot", "/s", "--max-tokens", "1"])?;
        assert!(bad_max.validate_common().is_err());

        // --decode-graph-buckets on requires --check-decode-graphs true.
        let buckets_without_graphs =
            parse(&["--snapshot", "/s", "--decode-graph-buckets", "on"])?;
        assert!(buckets_without_graphs.validate_common().is_err());
        let buckets_with_graphs = parse(&[
            "--snapshot",
            "/s",
            "--check-decode-graphs",
            "true",
            "--decode-graph-buckets",
            "on",
        ])?;
        assert!(buckets_with_graphs.validate_common().is_ok());
        Ok(())
    }

    #[test]
    fn graph_reserve_policy_refuses_zero_when_checking_decode_graphs() -> Result<()> {
        // Default reserve when --check-decode-graphs is on must be positive on every rank,
        // and TP2 bucketed expands the default reserve to cover all 728/936 body sections.
        let tp1_default =
            resolve_graph_policies_from(1, true, DEFAULT_GRAPH_RESERVE_BYTES, None, None, None)?;
        assert_eq!(tp1_default.len(), 1);
        assert_eq!(tp1_default[0].bytes, DEFAULT_GRAPH_RESERVE_BYTES);
        assert_eq!(default_graph_reserve_bytes(1, 52, true, 64, false)?, 114 << 20);
        assert_eq!(default_graph_reserve_bytes(1, 52, true, 128, false)?, 128 << 20);
        assert_eq!(default_graph_reserve_bytes(1, 52, true, 64, true)?, 158 << 20);
        assert_eq!(default_graph_reserve_bytes(1, 52, true, 128, true)?, 204 << 20);
        let tp2_bucketed_default = default_graph_reserve_bytes(2, 52, true, 64, false)?;
        assert_eq!(
            tp2_bucketed_default,
            192 << 20,
            "expected TP2 BF16 bucketed reserve == 192 MiB, got {tp2_bucketed_default}"
        );
        assert_eq!(default_graph_reserve_bytes(2, 52, true, 64, true)?, 158 << 20);
        assert_eq!(default_graph_reserve_bytes(2, 52, true, 128, true)?, 204 << 20);

        // GPU_GRAPH_RESERVE=0 is refused when --check-decode-graphs is enabled (I1).
        let err = resolve_graph_policies_from(
            1,
            true,
            DEFAULT_GRAPH_RESERVE_BYTES,
            Some("0"),
            None,
            None,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("GPU_GRAPH_RESERVE"),
            "unexpected error: {err}"
        );

        // Partial zero on TP2 rank 1 must also be refused.
        let err_tp2 = resolve_graph_policies_from(
            2,
            true,
            tp2_bucketed_default,
            Some("gpu0=16MiB,gpu1=0"),
            None,
            None,
        )
        .unwrap_err();
        assert!(
            err_tp2.to_string().contains("rank 1"),
            "unexpected error: {err_tp2}"
        );

        // Explicit positive reserves on both TP2 ranks succeed.
        let tp2_ok = resolve_graph_policies_from(
            2,
            true,
            tp2_bucketed_default,
            Some("gpu0=16MiB,gpu1=32MiB"),
            None,
            None,
        )?;
        assert_eq!(tp2_ok[0].bytes, 16 << 20);
        assert_eq!(tp2_ok[1].bytes, 32 << 20);

        // When --check-decode-graphs is disabled, zero reserve is accepted (disabled policy).
        let disabled = resolve_graph_policies_from(2, false, 0, Some("0"), None, None)?;
        assert_eq!(disabled.len(), 2);
        assert!(disabled.iter().all(|p| p.bytes == 0));
        Ok(())
    }

    #[test]
    fn graph_arm_labels_and_telemetry_reject_vacuous_eager_fallback() -> Result<()> {
        // N1: prewarmed runs replay on every width; non-prewarmed runs capture whenever a
        // width introduces an unseen bucket and replay otherwise.
        assert_eq!(graph_arm_labels(true, true), &["decode_graph_replay"]);
        assert_eq!(graph_arm_labels(true, false), &["decode_graph_replay"]);
        assert_eq!(
            graph_arm_labels(false, true),
            &["decode_graph_capture", "decode_graph_replay"]
        );
        assert_eq!(graph_arm_labels(false, false), &["decode_graph_replay"]);

        // Bucketed non-prewarmed arms capture once per newly introduced bucket rung,
        // and width=1 schedules DecodeGraph(1) (rung 1) without duplicating DecodeEager(1).
        let bucketed_arms = plan_compare_arms(
            CompareRoute::Decode,
            &[1, 4, 16, 48, 17, 18],
            64,
            64,
            4096,
            true,
            false,
            true,
        );
        let eager_widths: Vec<usize> = bucketed_arms
            .iter()
            .filter(|a| matches!(a.mode, ExecMode::DecodeEager))
            .map(|a| a.width)
            .collect();
        assert_eq!(eager_widths, vec![4, 16, 48, 17, 18]);
        let graph_only: Vec<(&str, usize)> = bucketed_arms
            .iter()
            .filter(|a| matches!(a.mode, ExecMode::DecodeGraph))
            .map(|a| (a.route_name, a.width))
            .collect();
        // width=1 -> rung 1 (new); width=4 -> rung 4 (new); width=16 -> rung 16 (new);
        // width=48 -> rungs 48 & 16 (new); width=17 -> rungs 32 & 16 (32 new);
        // width=18 -> rungs 32 & 16 (both already resident!).
        assert_eq!(
            graph_only,
            vec![
                ("decode_graph_capture", 1),
                ("decode_graph_replay", 1),
                ("decode_graph_capture", 4),
                ("decode_graph_replay", 4),
                ("decode_graph_capture", 16),
                ("decode_graph_replay", 16),
                ("decode_graph_capture", 48),
                ("decode_graph_replay", 48),
                ("decode_graph_capture", 17),
                ("decode_graph_replay", 17),
                ("decode_graph_replay", 18),
            ]
        );

        let before = [
            DecodeGraphCounters {
                device: 0,
                captures: 0,
                hits: 0,
                launches: 0,
            },
            DecodeGraphCounters {
                device: 1,
                captures: 0,
                hits: 0,
                launches: 0,
            },
        ];
        // Replay arm with real launches + hits on both TP2 ranks passes (104 body sections/step).
        let after_ok = [
            DecodeGraphCounters {
                device: 0,
                captures: 0,
                hits: 208,
                launches: 208,
            },
            DecodeGraphCounters {
                device: 1,
                captures: 0,
                hits: 208,
                launches: 208,
            },
        ];
        let deltas = verify_graph_arm_deltas("decode_graph_replay", &before, &after_ok, 2, 104)?;
        assert_eq!(deltas[0].hits, 208);
        assert_eq!(deltas[1].launches, 208);

        // Silent eager fallback (0 launches or missing rank 1 hits) must fail loudly.
        assert!(verify_graph_arm_deltas("decode_graph_replay", &before, &before, 2, 104).is_err());
        let partial_eager = [
            after_ok[0],
            DecodeGraphCounters {
                device: 1,
                captures: 0,
                hits: 104,
                launches: 104,
            },
        ];
        assert!(
            verify_graph_arm_deltas("decode_graph_replay", &before, &partial_eager, 2, 104)
                .is_err()
        );

        // Capture arm requires captures >= keys_per_rank and captures + hits >= expected.
        let after_cap = [
            DecodeGraphCounters {
                device: 0,
                captures: 1,
                hits: 3,
                launches: 4,
            },
        ];
        verify_graph_arm_deltas("decode_graph_capture", &before[..1], &after_cap, 4, 1)?;
        let no_capture = [DecodeGraphCounters {
            device: 0,
            captures: 0,
            hits: 4,
            launches: 4,
        }];
        assert!(
            verify_graph_arm_deltas("decode_graph_capture", &before[..1], &no_capture, 4, 1)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn fork_private_pages_protects_shared_prefix_for_aligned_and_unaligned_frontiers() -> Result<()>
    {
        // B1: zeroing must touch ONLY `fork.pages[shared..]` (never `fork.pages[..shared]`)
        // for both `P % 64 == 0` and `P % 64 != 0`, and cold slot 0 + source slot 1 + forked
        // slot 2 must all fit within `3 * seq_pages`.
        for (total_tokens, frontier) in [
            (128usize, 64usize),   // P % 64 == 0
            (256, 128),            // P % 64 == 0
            (2200, 2112),          // P % 64 == 0 (doc example)
            (128, 1),              // P % 64 != 0 (0 shared pages)
            (128, 63),             // P % 64 != 0 (0 shared pages, end of page 0)
            (128, 65),             // P % 64 != 0 (1 shared page + 1 tail row)
            (2200, 2040),          // P % 64 != 0 (doc example)
            (2200, 2113),          // P % 64 != 0 (33 shared pages + 1 tail row)
        ] {
            let seq_pages = total_tokens.div_ceil(PAGE_ROWS as usize);
            let mut pool = RefPagePool::new(seq_pages * 3, PAGE_ROWS as usize);
            let cold_pages = pool.alloc(seq_pages)?;
            let source_pages = pool.alloc(seq_pages)?;
            let fork = pool.fork(&source_pages, frontier, seq_pages)?;
            let shared = frontier / PAGE_ROWS as usize;

            let private = fork_private_pages(&source_pages, &fork.pages, frontier)?;
            assert_eq!(private, &fork.pages[shared..]);
            assert_eq!(&fork.pages[..shared], &source_pages[..shared]);
            assert_eq!(shared + private.len(), seq_pages);
            for &p in &source_pages[..shared] {
                assert!(
                    !private.contains(&p),
                    "shared source page {p} leaked into private zero slice at frontier {frontier}"
                );
                assert_eq!(pool.refs(p), 2);
            }
            for &p in private {
                assert_eq!(pool.refs(p), 1);
                assert!(!cold_pages.contains(&p));
                assert!(!source_pages.contains(&p));
            }
            if frontier % PAGE_ROWS as usize == 0 {
                assert!(fork.copy.is_none());
            } else {
                let copy = fork.copy.expect("unaligned frontier requires TailCopy");
                assert_eq!(copy.rows, frontier % PAGE_ROWS as usize);
                assert_eq!(copy.from, source_pages[shared]);
                assert_eq!(copy.to, private[0]);
                assert!(private.contains(&copy.to));
                assert!(!private.contains(&copy.from));
            }
            pool.release(&fork.pages);
            pool.release(&source_pages);
            pool.release(&cold_pages);
            assert_eq!(pool.free(), seq_pages * 3);
        }

        // Tampered fork table whose private tail aliases a shared page must fail closed.
        let src = [10u32, 11, 12];
        let bad_fork = [10u32, 11, 10];
        assert!(fork_private_pages(&src, &bad_fork, 128).is_err());
        let bad_prefix = [10u32, 99, 20];
        assert!(fork_private_pages(&src, &bad_prefix, 128).is_err());
        Ok(())
    }

    #[test]
    fn cold_n1_continuation_index_maps_across_prefix_boundaries() {
        assert_eq!(cold_n1_continuation_index(0, 0), Some(0));
        assert_eq!(cold_n1_continuation_index(2112, 0), Some(2112));
        assert_eq!(cold_n1_continuation_index(2112, 2040), Some(72));
        assert_eq!(cold_n1_continuation_index(2039, 2040), None);
        assert_eq!(cold_n1_continuation_index(2040, 2040), Some(0));
    }

    #[test]
    fn compare_arm_and_packed_prefill_plans_cover_wide_4096_units() -> Result<()> {
        // Automatic wide prefill_unit covers rows > decode_width up to 4096.
        let arms = plan_compare_arms(CompareRoute::Both, &[17, 64], 4096, 64, 4096, true, true, false);
        let summary: Vec<(&str, usize)> = arms.iter().map(|a| (a.route_name, a.width)).collect();
        assert_eq!(
            summary,
            vec![
                ("prefill", 17),
                ("decode", 17),
                ("decode_graph_replay", 17),
                ("prefill", 64),
                ("decode", 64),
                ("decode_graph_replay", 64),
                ("prefill_unit", 4096),
            ]
        );

        // Explicit wide prefill widths in --route prefill do not add a duplicate prefill_unit.
        let explicit = plan_compare_arms(
            CompareRoute::Prefill,
            &[256, 4096],
            4096,
            64,
            4096,
            false,
            false,
            false,
        );
        assert_eq!(
            explicit.iter().map(|a| (a.route_name, a.width)).collect::<Vec<_>>(),
            vec![("prefill_unit", 256), ("prefill_unit", 4096)]
        );

        // Packed prefill plans stay within prefill_rows and exercise distinct frontiers & 4096 ceiling.
        for (prefix_len, total_tokens, prefill_rows) in [
            (0usize, 2usize, 4096usize),
            (0, 10, 4096),
            (0, 200, 4096),
            (0, 4096, 4096),
            (0, 5000, 4096),
            (2040, 2200, 4096),
            (0, 100, 2),
        ] {
            let plan = plan_packed_prefill(prefix_len, total_tokens, prefill_rows)?;
            assert!(plan.len_a > 0 && plan.len_b > 0);
            assert!(plan.total_rows() <= prefill_rows);
            assert!(plan.end_a() > prefix_len && plan.end_a() <= total_tokens);
            assert!(plan.end_b() > prefix_len && plan.end_b() <= total_tokens);
            if total_tokens >= 4096 && prefix_len == 0 && prefill_rows == 4096 {
                assert_eq!(plan.total_rows(), 4096);
                assert_eq!(plan.start_b, 63);
            }
            if prefix_len == 2040 && total_tokens == 2200 {
                assert!(plan.total_rows() > 64);
                assert_eq!(plan.end_b(), 2200);
            }
        }
        assert!(plan_packed_prefill(10, 11, 4096).is_err());
        assert!(plan_packed_prefill(0, 10, 1).is_err());
        Ok(())
    }

    #[test]
    fn token_loaders_accept_bin_json_variants_and_fail_closed() -> Result<()> {
        let vocab = real_config().vocab_size;
        let dir = tempfile::tempdir()?;
        let ids: Vec<u32> = vec![200000, 15651, 200023, 202047];

        let bin = dir.path().join("tokens.bin");
        let raw_bytes: Vec<u8> = ids.iter().flat_map(|t| t.to_le_bytes()).collect();
        std::fs::write(&bin, &raw_bytes)?;
        assert_eq!(parse_tokens_file(&bin, vocab)?, ids);

        let arr = dir.path().join("arr.json");
        std::fs::write(&arr, serde_json::to_vec(&ids)?)?;
        assert_eq!(parse_tokens_file(&arr, vocab)?, ids);

        let obj = dir.path().join("obj.json");
        std::fs::write(&obj, serde_json::json!({"tokens": ids}).to_string())?;
        assert_eq!(parse_tokens_file(&obj, vocab)?, ids);

        let lock = dir.path().join("lock.json");
        std::fs::write(&lock, serde_json::json!({"pilot_input_ids": ids}).to_string())?;
        assert_eq!(parse_tokens_file(&lock, vocab)?, ids);

        // Out-of-vocab and single-token files fail closed.
        let oov = dir.path().join("oov.json");
        std::fs::write(&oov, serde_json::json!([1, vocab]).to_string())?;
        assert!(parse_tokens_file(&oov, vocab).is_err());

        let short = dir.path().join("short.json");
        std::fs::write(&short, serde_json::json!([42]).to_string())?;
        assert!(parse_tokens_file(&short, vocab).is_err());

        // Raw golden directory with tokens.bin.
        let loaded = load_golden_dir(dir.path(), None, vocab)?;
        assert_eq!(loaded.tokens, ids);
        assert!(matches!(loaded.reference, ReferenceSource::None));
        Ok(())
    }

    #[test]
    fn kv_regions_cover_full_pages_wrapped_swa_rings_and_bms_staging() -> Result<()> {
        let cfg = real_config();
        for (ranks, width, full, sliding) in [
            (1, 64, GqaRowServingLayout::Bf16, GqaRowServingLayout::Bf16),
            (2, 64, GqaRowServingLayout::Fp8, GqaRowServingLayout::Fp8),
            (1, 128, GqaRowServingLayout::I8, GqaRowServingLayout::Fp8),
            (1, 64, GqaRowServingLayout::I8I4, GqaRowServingLayout::I8),
            (2, 64, GqaRowServingLayout::I4, GqaRowServingLayout::I8),
            (1, 64, GqaRowServingLayout::I8I4m, GqaRowServingLayout::I8),
            (2, 64, GqaRowServingLayout::I4mr, GqaRowServingLayout::I8),
            (2, 128, GqaRowServingLayout::I8I4mr, GqaRowServingLayout::I8),
            (1, 64, GqaRowServingLayout::I4m, GqaRowServingLayout::Bf16),
        ] {
            let formats = MuseKvFormats { full, sliding };
            let layout = KvLayout::new(&cfg, ranks, formats, width)?;
            let ring_rows = layout.ring.rows as usize;
            let slots = 3usize;
            let page_rows = PAGE_ROWS as usize;
            for len in [
                1usize,
                17,
                page_rows - 1,
                page_rows,
                page_rows + 1,
                2048,
                2049,
                ring_rows,
                ring_rows + 13,
            ] {
                let seq_pages = len.div_ceil(page_rows);
                let total_pages = seq_pages * slots;
                let pages: Vec<u32> = (seq_pages as u32..(2 * seq_pages) as u32).collect();
                let regions = kv_regions_for_sequence(&cfg, &layout, 1, &pages, len)?;

                let full_layer_bytes = total_pages * layout.page_bytes as usize;
                let swa_layer_bytes = slots * ring_rows * layout.sliding_record_bytes as usize;
                let staging_bytes = layout.open_page.map_or(0, |s| slots * s.bytes());

                let mut sealed_count = 0usize;
                let mut tail_count = 0usize;
                let mut header_count = 0usize;
                let mut staging_count = 0usize;
                let mut swa_rows_per_layer = std::collections::BTreeMap::<usize, usize>::new();

                for r in &regions {
                    match r.kind {
                        KvRegionKind::FullSealedPage { .. } => {
                            assert!(r.offset + r.bytes <= full_layer_bytes);
                            assert_eq!(r.bytes, layout.page_bytes as usize);
                            sealed_count += 1;
                        }
                        KvRegionKind::FullTailRows { rows, .. } => {
                            assert!(r.offset + r.bytes <= full_layer_bytes);
                            assert_eq!(rows, len % page_rows);
                            assert_eq!(r.bytes, rows * layout.record_bytes as usize);
                            tail_count += 1;
                        }
                        KvRegionKind::BmsOpenHeaders { page_index } => {
                            assert_eq!(page_index, len / page_rows);
                            let page = pages[page_index] as usize;
                            let stride = layout.page_bytes as usize;
                            let start = page.checked_mul(stride).unwrap();
                            let payload =
                                page_rows.checked_mul(layout.record_bytes as usize).unwrap();
                            assert_eq!(r.offset, start.checked_add(payload).unwrap());
                            assert!(r.bytes > 0);
                            assert_eq!(r.offset + r.bytes, start.checked_add(stride).unwrap());
                            header_count += 1;
                        }
                        KvRegionKind::BmsOpenPageStaging { rows, .. } => {
                            assert!(r.offset + r.bytes <= staging_bytes);
                            assert_eq!(rows, len % page_rows);
                            staging_count += 1;
                        }
                        KvRegionKind::SlidingRingRun { rows, .. } => {
                            assert!(r.offset + r.bytes <= swa_layer_bytes);
                            assert_eq!(r.bytes, rows * layout.sliding_record_bytes as usize);
                            *swa_rows_per_layer.entry(r.layer).or_default() += rows;
                        }
                    }
                }
                assert_eq!(sealed_count, 13 * (len / page_rows));
                assert_eq!(tail_count, if len % page_rows > 0 { 13 } else { 0 });
                assert_eq!(
                    staging_count,
                    if layout.open_page.is_some() && len % page_rows > 0 {
                        13
                    } else {
                        0
                    }
                );
                assert_eq!(header_count, staging_count);
                assert_eq!(swa_rows_per_layer.len(), 39);
                for &visible_rows in swa_rows_per_layer.values() {
                    assert_eq!(visible_rows, len.min(2048));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn kv_record_owners_match_tp1_and_tp2_schema() {
        let cfg = real_config();
        for (world, expected_split, expected_full) in [
            (1, "whole", "gqa_rows-i8-v1[2x128]"),
            (2, "heads", "gqa_rows-fp8-v1[1x128]"),
        ] {
            let formats = if world == 1 {
                GLIMMER_DEFAULT_KV
            } else {
                MuseKvFormats {
                    full: GqaRowServingLayout::Fp8,
                    sliding: GqaRowServingLayout::I8,
                }
            };
            let (target, swa) = kv_record_owners(&cfg, world, formats);
            let manifest = golden_kv::records(target, swa, Vec::new());
            assert_eq!(manifest["schema"], "cuteafd.kv-records/2");
            assert_eq!(manifest["source"], "built");
            assert!(manifest["draft"].is_null());
            let target_arr = manifest["target"].as_array().unwrap();
            let swa_arr = manifest["swa"].as_array().unwrap();
            assert_eq!(target_arr.len(), 13 * world);
            assert_eq!(swa_arr.len(), 39 * world);
            assert_eq!(target_arr[0]["split"], expected_split);
            assert_eq!(target_arr[0]["record"], expected_full);
        }
    }

    #[test]
    fn check_headers_validates_synthetic_fitq2_k6_tp1_and_tp2() -> Result<()> {
        let dir = tempfile::tempdir()?;
        cuteafd_loader_muse_glimmer::families::muse_glimmer::testing::fixture(dir.path())?;
        let tokens_path = dir.path().join("tokens.json");
        std::fs::write(&tokens_path, "[200000, 100, 200, 300, 400]")?;
        let snap = dir.path().to_str().unwrap();
        let tok = tokens_path.to_str().unwrap();

        let tp1 = parse(&[
            "--snapshot",
            snap,
            "--check-headers",
            "--tokens",
            tok,
            "--batch-widths",
            "4",
        ])?;
        let s1 = check_headers(&tp1)?;
        assert_eq!(s1.checkpoint_format, "fitq2-k6");
        assert_eq!(s1.gpus, 1);
        assert_eq!((s1.layers, s1.full_layers, s1.sliding_layers), (52, 13, 39));
        assert_eq!(s1.decode_rows, 64);
        assert_eq!(s1.prefill_rows, 4096);
        assert_eq!(s1.fitq_prefill, fitq_prefill::Policy::Exact);
        assert_eq!(s1.fitq_decode, fitq_decode::Policy::Exact);
        assert_eq!(s1.ring_rows, 2112);
        assert_eq!(s1.tokens_checked, Some(5));
        assert_eq!(s1.planned_kv_records["source"], "planned");

        // Explicit --exl3-prefill auto, int8, and core:int8 resolve to Policy::Int8 on FITQ2-K6;
        // explicit --exl3-decode int8 / core:int8 resolve to Int8; default and exact stay Exact;
        // routed:int8 fails closed on both keys.
        for setting in ["auto", "int8", "core:int8"] {
            for dec in ["int8", "core:int8"] {
                let args_i8 = parse(&[
                    "--snapshot",
                    snap,
                    "--check-headers",
                    "--exl3-prefill",
                    setting,
                    "--exl3-decode",
                    dec,
                ])?;
                let si8 = check_headers(&args_i8)?;
                assert_eq!(
                    si8.fitq_prefill,
                    fitq_prefill::Policy::Int8,
                    "setting={setting} dec={dec}"
                );
                assert_eq!(
                    si8.fitq_decode,
                    fitq_decode::Policy::Int8,
                    "setting={setting} dec={dec}"
                );
            }
        }
        // Explicit --exl3-decode auto resolves to Int8 on Muse-Glimmer FITQ2-K6 (when offline
        // or when INT8 decode programs are installed); golden's own default remains exact so
        // bytewise `--route both` compares exact A16 vs exact A16 cleanly.
        // With #1147 dense INT8 *_live twins, --exl3-decode auto/int8 + --decode-graph-buckets on
        // is accepted in manifest-free check-headers for decode_rows <= 128 and refused above 128.
        let args_dec_auto = parse(&[
            "--snapshot",
            snap,
            "--check-headers",
            "--exl3-decode",
            "auto",
        ])?;
        assert_eq!(check_headers(&args_dec_auto)?.fitq_decode, fitq_decode::Policy::Int8);
        let args_swa_edge = parse(&[
            "--snapshot",
            snap,
            "--check-swa-window-edge",
            "true",
        ])?;
        assert!(args_swa_edge.check_swa_window_edge);
        let args_dec_i8_bucket_on_no_graphs = parse(&[
            "--snapshot",
            snap,
            "--check-headers",
            "--exl3-decode",
            "int8",
            "--decode-graph-buckets",
            "on",
        ])?;
        assert!(check_headers(&args_dec_i8_bucket_on_no_graphs)
            .unwrap_err()
            .to_string()
            .contains("requires DECODE_GRAPHS=on"));
        for decode_rows in ["64", "128"] {
            let args_dec_i8_bucket_on = parse(&[
                "--snapshot",
                snap,
                "--check-headers",
                "--check-decode-graphs",
                "true",
                "--exl3-decode",
                "int8",
                "--decode-graph-buckets",
                "on",
                "--decode-rows",
                decode_rows,
            ])?;
            assert_eq!(
                check_headers(&args_dec_i8_bucket_on)?.fitq_decode,
                fitq_decode::Policy::Int8,
                "decode_rows={decode_rows}"
            );
        }
        let args_dec_i8_bucket_on_d512 = parse(&[
            "--snapshot",
            snap,
            "--check-headers",
            "--check-decode-graphs",
            "true",
            "--exl3-decode",
            "int8",
            "--decode-graph-buckets",
            "on",
            "--decode-rows",
            "512",
        ])?;
        assert!(check_headers(&args_dec_i8_bucket_on_d512).is_ok());
        let args_dec_i8_bucket_on_d513 = parse(&[
            "--snapshot",
            snap,
            "--check-headers",
            "--check-decode-graphs",
            "true",
            "--exl3-decode",
            "int8",
            "--decode-graph-buckets",
            "on",
            "--decode-rows",
            "513",
        ])?;
        assert!(check_headers(&args_dec_i8_bucket_on_d513).is_err());
        let args_dec_rtx = parse(&[
            "--snapshot",
            snap,
            "--check-headers",
            "--exl3-decode",
            "rtx:int8",
        ])?;
        assert!(check_headers(&args_dec_rtx).is_err());
        for setting in ["exact", "core:exact"] {
            let args_exact = parse(&[
                "--snapshot",
                snap,
                "--check-headers",
                "--exl3-prefill",
                setting,
                "--exl3-decode",
                "exact",
            ])?;
            let s_exact = check_headers(&args_exact)?;
            assert_eq!(
                s_exact.fitq_prefill,
                fitq_prefill::Policy::Exact,
                "setting={setting}"
            );
            assert_eq!(
                s_exact.fitq_decode,
                fitq_decode::Policy::Exact,
                "setting={setting}"
            );
        }
        let args_rtx_i8 = parse(&[
            "--snapshot",
            snap,
            "--check-headers",
            "--exl3-prefill",
            "rtx:int8",
        ])?;
        assert!(check_headers(&args_rtx_i8).is_err());

        let tp2 = parse(&[
            "--snapshot",
            snap,
            "--check-headers",
            "--split-device",
            "1",
            "--gqa-kv-cache",
            "i8:i4mr",
            "--swa-kv-cache",
            "fp8",
            "--decode-rows",
            "128",
            "--prefill-rows",
            "2048",
            "--route",
            "all",
            "--tokens",
            tok,
            "--prefix-check-at",
            "3",
        ])?;
        let s2 = check_headers(&tp2)?;
        assert_eq!(s2.gpus, 2);
        assert_eq!(s2.decode_rows, 128);
        assert_eq!(s2.prefill_rows, 2048);
        assert_eq!(s2.fitq_prefill, fitq_prefill::Policy::Exact);
        assert_eq!(s2.ring_rows, 2176);
        assert_eq!(s2.swa_record_bytes, 272);
        assert_eq!(s2.arena_bytes.len(), 2);
        assert_eq!(s2.arena_bytes[0], s2.arena_bytes[1]);
        Ok(())
    }

    #[test]
    fn fitq_int8_prefill_route_validation_fails_closed_on_exact_n1_prefill_comparisons() -> Result<()> {
        // Default --exl3-prefill is Exact so every bytewise route passes validation.
        for extra in [
            &[][..],
            &["--route", "prefill"],
            &["--route", "decode"],
            &["--route", "packed"],
            &["--route", "both"],
            &["--route", "all"],
            &["--route", "both", "--prefix-check-at", "4"],
        ] {
            let mut argv = vec!["--snapshot", "/tmp/snap"];
            argv.extend_from_slice(extra);
            let args = parse(&argv)?;
            assert_eq!(args.fitq_prefill, fitq_prefill::Request::Exact);
            validate_fitq_prefill_for_run(fitq_prefill::Policy::Exact, &args)?;
        }

        // Explicit INT8 prefill is allowed for decode-only invariance (including prefix_len +
        // decode graphs) where both N=1 and N share the same prefix prefill and compare decode.
        let ok_decode = parse(&[
            "--snapshot",
            "/tmp/snap",
            "--exl3-prefill",
            "int8",
            "--route",
            "decode",
            "--prefix-len",
            "64",
            "--check-decode-graphs",
            "true",
        ])?;
        validate_fitq_prefill_for_run(fitq_prefill::Policy::Int8, &ok_decode)?;

        // INT8 prefill refuses any route that compares prefill/packed/prefix-restore bytewise
        // against the exact A16 N=1 decode reference arm.
        for bad in [
            &["--route", "both"][..],
            &["--route", "prefill"],
            &["--route", "packed"],
            &["--route", "all"],
            &["--route", "decode", "--check-packed-prefill", "true"],
            &["--route", "decode", "--prefix-check-at", "4"],
        ] {
            let mut argv = vec!["--snapshot", "/tmp/snap", "--exl3-prefill", "int8"];
            argv.extend_from_slice(bad);
            let args = parse(&argv)?;
            let err = validate_fitq_prefill_for_run(fitq_prefill::Policy::Int8, &args)
                .expect_err("INT8 prefill must refuse exact-A16 N=1 prefill/packed/prefix routes")
                .to_string();
            assert!(err.contains("--exl3-prefill exact"), "unexpected error: {err}");
        }
        Ok(())
    }

    #[test]
    fn resolved_batch_widths_deduplicates_defaults_and_handles_n1_graph_arm() -> Result<()> {
        assert_eq!(resolved_batch_widths(&[], 128, 64, true, false)?, vec![64]);
        assert_eq!(resolved_batch_widths(&[], 17, 64, true, false)?, vec![17]);
        assert_eq!(
            resolved_batch_widths(&[4, 17, 4, 64], 128, 64, true, false)?,
            vec![4, 17, 64]
        );
        assert_eq!(
            resolved_batch_widths(&[1, 4, 16, 48, 64], 128, 64, true, true)?,
            vec![1, 4, 16, 48, 64]
        );
        assert_eq!(resolved_batch_widths(&[], 1, 64, true, true)?, vec![1]);
        assert_eq!(
            resolved_batch_widths(&[], 17, 64, false, false)?,
            Vec::<usize>::new()
        );
        assert!(resolved_batch_widths(&[1], 128, 64, true, false).is_err());
        assert!(resolved_batch_widths(&[], 1, 64, true, false).is_err());
        assert!(resolved_batch_widths(&[], 128, 1, true, false).is_err());
        assert!(resolved_batch_widths(&[65], 128, 64, true, false).is_err());
        assert!(resolved_batch_widths(&[], 0, 64, true, false).is_err());

        // Multi-sequence step planner hits rungs 4, 8 (padded), 16, and 48 and respects BMS open pages.
        let long_non_bms = plan_multi_seq_steps(2250, 64, false)?;
        assert_eq!(long_non_bms.starts, [2048, 128, 16]);
        let row_sums: Vec<usize> = long_non_bms
            .steps
            .iter()
            .map(|s| s.iter().sum::<usize>())
            .collect();
        assert_eq!(row_sums, vec![4, 6, 16, 48]);
        let buckets: Vec<usize> = row_sums
            .iter()
            .map(|&r| live_rows::bucket_rows(r, 64, true))
            .collect();
        assert_eq!(buckets, vec![4, 8, 16, 48]);

        let long_bms = plan_multi_seq_steps(2250, 64, true)?;
        let mut pos = long_bms.starts;
        for step in &long_bms.steps {
            for i in 0..3 {
                assert!(
                    pos[i] % 64 + step[i] <= 64,
                    "BMS multi-seq step crossed 64-token page boundary at pos={} step={}",
                    pos[i],
                    step[i]
                );
                pos[i] += step[i];
            }
        }

        // Prefix restore cold-exact boundary matches 1,024-key split-KV split.
        assert!(prefix_restore_expects_cold_exact(512, 0, false));
        assert!(prefix_restore_expects_cold_exact(1024, 0, false));
        assert!(!prefix_restore_expects_cold_exact(1025, 0, false));
        assert!(!prefix_restore_expects_cold_exact(2112, 2040, false));
        assert!(prefix_restore_expects_cold_exact(2112, 2112, false));
        assert!(prefix_restore_expects_cold_exact(64, 0, true));
        assert!(!prefix_restore_expects_cold_exact(65, 0, true));
        assert!(prefix_restore_expects_cold_exact(128, 128, true));
        Ok(())
    }

    #[test]
    fn prefill_rounding_helpers_enforce_non_vacuous_lt1024_and_integrity_bars() -> Result<()> {
        // Sub-1024 planning never drops rows below the 1,024-key split boundary.
        assert_eq!(plan_prefill_lt1024_len(960, 1200), 64);
        assert_eq!(plan_prefill_lt1024_len(784, 1024), 240);
        assert_eq!(plan_prefill_lt1024_len(0, 512), 512);
        assert_eq!(plan_prefill_lt1024_len(1024, 1200), 0);
        assert_eq!(plan_prefill_lt1024_len(1738, 1930), 0);

        // Logit cosine similarity edge cases.
        assert!((logit_cosine(&[1.0, -2.0, 3.0], &[2.0, -4.0, 6.0]) - 1.0).abs() < 1e-12);
        assert!((logit_cosine(&[1.0, 0.0], &[0.0, 1.0])).abs() < 1e-12);
        assert!((logit_cosine(&[1.0, -1.0], &[-1.0, 1.0]) + 1.0).abs() < 1e-12);
        assert_eq!(logit_cosine(&[0.0, 0.0], &[0.0, 0.0]), 1.0);
        assert_eq!(logit_cosine(&[0.0, 0.0], &[1.0, 0.0]), 0.0);

        // Low-entropy window past 1,024 (e.g. a00[1738..1930]) enforces strict KL + top-1.
        let low_ok = PrefillRoundingStats {
            rows_lt_1024: 0,
            rows_lt_1024_diffs: 0,
            wide_lt_1024_diffs: 0,
            rows_ge_1024: 64,
            rows_ge_1024_diffs: 64,
            mean_cos: 0.99999,
            min_cos: 0.9999,
            mean_kl: 0.000018,
            top1: 1.0,
            mean_nll: 0.00285,
            decode_nll: 0.00320,
            scored_rows: 63,
            max_abs: 1.25,
        };
        assert!(low_ok.low_entropy_strict());
        check_prefill_rounding_stats(&low_ok, 0, true, true)?;

        let mut low_bad_kl = low_ok;
        low_bad_kl.mean_kl = 0.01;
        assert!(check_prefill_rounding_stats(&low_bad_kl, 0, true, true).is_err());

        let mut low_bad_top1 = low_ok;
        low_bad_top1.top1 = 0.90;
        assert!(check_prefill_rounding_stats(&low_bad_top1, 0, true, true).is_err());

        // High-entropy crossing window (e.g. a00[960..1200]) enforces non-vacuous 0-bit `< 1024`
        // + cosine/NLL/KL-ceiling on `>= 1024`.
        let ctx_ok = PrefillRoundingStats {
            rows_lt_1024: 64,
            rows_lt_1024_diffs: 0,
            wide_lt_1024_diffs: 0,
            rows_ge_1024: 64,
            rows_ge_1024_diffs: 64,
            mean_cos: 0.99966,
            min_cos: 0.99498,
            mean_kl: 0.236,
            top1: 0.8438,
            mean_nll: 2.984,
            decode_nll: 2.932,
            scored_rows: 63,
            max_abs: 13.04,
        };
        assert!(!ctx_ok.low_entropy_strict());
        check_prefill_rounding_stats(&ctx_ok, 64, true, true)?;

        // Vacuous `< 1024` (0 checked when 64 expected) MUST fail closed!
        let mut vacuous_lt = ctx_ok;
        vacuous_lt.rows_lt_1024 = 0;
        assert!(check_prefill_rounding_stats(&vacuous_lt, 64, true, true).is_err());

        // Any `< 1024` diff under Exact MUST fail closed!
        let mut diff_lt = ctx_ok;
        diff_lt.rows_lt_1024_diffs = 1;
        assert!(check_prefill_rounding_stats(&diff_lt, 64, true, true).is_err());
        // Allowed under INT8 prefill (`exact_prefill = false`).
        check_prefill_rounding_stats(&diff_lt, 64, true, false)?;

        // Vacuous `>= 1024` MUST fail closed!
        let mut vacuous_ge = ctx_ok;
        vacuous_ge.rows_ge_1024 = 0;
        assert!(check_prefill_rounding_stats(&vacuous_ge, 64, true, true).is_err());

        // Real kernel corruption on `>= 1024` fails closed via cosine, NLL bias, or KL ceiling.
        let mut bad_cos = ctx_ok;
        bad_cos.mean_cos = 0.98;
        assert!(check_prefill_rounding_stats(&bad_cos, 64, true, true).is_err());

        let mut bad_min_cos = ctx_ok;
        bad_min_cos.min_cos = 0.90;
        assert!(check_prefill_rounding_stats(&bad_min_cos, 64, true, true).is_err());

        let mut bad_nll = ctx_ok;
        bad_nll.mean_nll = 3.25;
        assert!(check_prefill_rounding_stats(&bad_nll, 64, true, true).is_err());

        let mut bad_kl = ctx_ok;
        bad_kl.mean_kl = 0.60;
        assert!(check_prefill_rounding_stats(&bad_kl, 64, true, true).is_err());
        Ok(())
    }

    #[test]
    fn golden_step_take_clamps_bms_mid_page_prefill_and_all_decode_steps() {
        // Non-BMS never clamps below chunk.
        assert_eq!(golden_step_take(48, 144, 48, false, ExecMode::Prefill), 48);
        assert_eq!(golden_step_take(48, 144, 48, false, ExecMode::DecodeEager), 48);

        // BMS prefill starting at page boundary takes full chunk; resuming mid-page finishes
        // the open 64-token page before advancing to the next page (matching N=1 seal timing).
        let mut pos = 0usize;
        let mut takes = Vec::new();
        while pos < 192 {
            let t = golden_step_take(pos, 192 - pos, 48, true, ExecMode::Prefill);
            takes.push((pos, t));
            pos += t;
        }
        assert_eq!(
            takes,
            vec![(0, 48), (48, 16), (64, 48), (112, 16), (128, 48), (176, 16)]
        );

        // BMS prefill starting at a page boundary with chunk > 64 stays intact for wide prefill.
        assert_eq!(golden_step_take(0, 192, 192, true, ExecMode::Prefill), 192);
        // BMS decode/graph always clamps at the 64-token page boundary.
        assert_eq!(golden_step_take(0, 192, 128, true, ExecMode::DecodeEager), 64);
        assert_eq!(golden_step_take(48, 144, 48, true, ExecMode::DecodeGraph), 16);

        // Non-BMS arms always expect 0-bit exact match against N=1.
        assert!(compare_arm_expects_bit_exact(false, ExecMode::Prefill, 192, 0, 192));
        // BMS decode/graph and single-page prefill (<= 64, including mid-page clamped 48) are 0-bit exact.
        for w in [1, 4, 16, 48, 64] {
            assert!(compare_arm_expects_bit_exact(true, ExecMode::Prefill, w, 0, 192));
            assert!(compare_arm_expects_bit_exact(true, ExecMode::DecodeEager, w, 0, 192));
            assert!(compare_arm_expects_bit_exact(true, ExecMode::DecodeGraph, w, 0, 192));
        }
        // Multi-page BMS prefill seals earlier pages before attention (RFC #402 C4).
        assert!(!compare_arm_expects_bit_exact(true, ExecMode::Prefill, 192, 0, 192));
    }
}
