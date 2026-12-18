//! `nemochonk-golden`: M4a live hardware qualification runner for NemoChonk.
//!
//! Mounts the exact serving runtime (`startup::with_runtime`) and verifies:
//! - `--check-memory`: exact memory reconciliation (`other_bytes == 0`, `untagged == 0`)
//! - `--prompts-json` + `--dump-dir`: greedy & optional teacher-forced generated-row FP32 logits
//!   (plus optional `--bisect-layers` per-block wide residual dumps for M0-GPU parity bisection)
//! - `--spec-lossless`: 10/10 bitwise `spec == decode` invariance (tokens AND `f32::to_bits()`
//!   logits) with native `depth=3` MoE MTP + mixed-width `C=2` batch bitwise invariance
//! - `--cache-exact`: exact prefix-cache restore (aligned, unaligned partial-page `copy_rows`,
//!   `T > 2048` active sparse DSA, markless `len=0`, AND forced `0, 1, 2, 3` accepted draft
//!   tokens / `1..=4` kept rows in `gdp_commit`) with SHA-256 device state equality + bitwise
//!   continuation logits.
use super::{
    execution::NemoChonkExecution,
    mtp::{Catchup, Propose},
    prefix::{NemoChonkPrefix, Placement},
    scheduler::{self, Kept},
    serve::{self, ServeArgs},
    startup,
};
use crate::shared::{
    prefix::HostCopyEngine,
    qwen::scheduler::Backend,
};
use anyhow::{ensure, Context, Result};
use cuteafd_engine::prefix::{After, PrefixCache, PrefixFamily, SnapshotKind};
use cuteafd_ffi::CuteafdDeviceBuffer;
use cuteafd_loader_nemochonk::families::nemochonk::{cache, config::NemoChonkConfig};
use cuteafd_loader_plan::plan::PlanInput;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    io::Write,
    path::{Path, PathBuf},
};

const PAGE_ROWS: usize = cache::PAGE_ROWS as usize;
const SPEC_MIN_PROMPT_TOKENS: usize = 4;
const SPEC_MIXED_P0_MIN_TOKENS: usize = 12;
const SPEC_MIXED_P1_MIN_TOKENS: usize = 9;
const SPEC_QUALIFICATION_CASES: usize = 10;
const SPEC_QUALIFICATION_MTP_DEPTH: usize = super::mtp::DRAFTS;

#[derive(Debug, Clone, clap::Args)]
pub struct GoldenArgs {
    #[command(flatten)]
    pub serve: ServeArgs,
    /// Check headers and options on CPU without CUDA, then exit.
    #[arg(long)]
    pub check_headers: bool,
    /// Verify `memory_report::reconcile` (`other_bytes == 0`, `untagged == 0`) on the mounted runtime.
    #[arg(long)]
    pub check_memory: bool,
    /// Prompts JSON (`{ "prompts": [{ "id": ..., "input_ids": [...] }] }`).
    #[arg(long)]
    pub prompts_json: Option<PathBuf>,
    /// Optional single prompt ID filter from `--prompts-json`.
    #[arg(long)]
    pub prompt_id: Option<String>,
    /// Number of generated tokens (row 0 = prefill last token, rows 1..N = decode).
    #[arg(long, default_value_t = 64)]
    pub max_new_tokens: usize,
    /// Directory to dump raw FP32 generated-row logits (`<id>_gen_logits.bin`) and `summary.json`.
    #[arg(long)]
    pub dump_dir: Option<PathBuf>,
    /// Optional JSON map `{ "<prompt_id>": [u32, ...] }` of teacher-forced generated tokens to score.
    #[arg(long)]
    pub teacher_tokens_json: Option<PathBuf>,
    /// Dump last-row BF16 wide residual after every block (`0..n_blocks`) during prefill for bisection.
    #[arg(long)]
    pub bisect_layers: bool,
    /// Prove 10/10 bitwise `spec == decode` invariance (tokens + FP32 logits) with native MTP.
    #[arg(long)]
    pub spec_lossless: bool,
    /// Number of generated tokens per prompt in `--spec-lossless` (default 16).
    #[arg(long, default_value_t = 16)]
    pub spec_steps: usize,
    /// Prove byte-identical prefix-cache restore (incl. unaligned, `T > 2048`, markless, and forced 0..=3 accepts).
    #[arg(long)]
    pub cache_exact: bool,
    /// Optional JSON report output path.
    #[arg(long)]
    pub report: Option<PathBuf>,
}

#[derive(Debug, Clone, Deserialize)]
struct PromptsFile {
    prompts: Vec<PromptEntry>,
}

#[derive(Debug, Clone, Deserialize)]
struct PromptEntry {
    id: String,
    input_ids: Vec<u32>,
}

#[derive(Debug, Serialize)]
struct TopEntry {
    token: u32,
    logit: f32,
}

#[derive(Debug, Serialize)]
struct PromptResult {
    id: String,
    prompt_len: usize,
    max_new_tokens: usize,
    greedy_tokens: Vec<u32>,
    pos0_top5: Vec<TopEntry>,
    mtp_draft_ids: Vec<u32>,
    gen_logits_file: Option<String>,
    tf_logits_file: Option<String>,
    mtp_logits_file: Option<String>,
    bisect_blocks: usize,
}

#[derive(Debug, Serialize)]
struct SpecPromptReport {
    id: String,
    prompt_len: usize,
    steps: usize,
    rounds: usize,
    drafted: usize,
    accepted: usize,
    accept_rate: f64,
    tokens_per_round: f64,
    bitwise_tokens_equal: bool,
    bitwise_logits_equal: bool,
}

#[derive(Debug, Serialize)]
struct SpecLosslessReport {
    qualified: bool,
    mtp_depth: usize,
    prompts_passed: usize,
    prompts_total: usize,
    sparse_dsa_covered: bool,
    total_drafted: usize,
    total_accepted: usize,
    overall_accept_rate: f64,
    overall_tokens_per_round: f64,
    batched_c2_bitwise_equal: bool,
    prompts: Vec<SpecPromptReport>,
}

#[derive(Debug, Serialize)]
struct CacheCaseReport {
    name: String,
    prefix_len: usize,
    resumed_len: usize,
    state_sha256_match: bool,
    continuation_logits_bitwise_match: bool,
    mtp_drafts_match: Option<bool>,
}

#[derive(Debug, Serialize)]
struct CacheExactReport {
    cases: Vec<CacheCaseReport>,
    all_passed: bool,
}

#[derive(Debug, Serialize)]
struct MemoryReportSummary {
    usage_checked: bool,
    devices: serde_json::Value,
}

#[derive(Debug, Serialize)]
struct GoldenReport {
    core_view: String,
    core_mode: String,
    dsa_kv: String,
    draft_kv: String,
    mtp_depth: usize,
    context: usize,
    memory: MemoryReportSummary,
    prompts: Vec<PromptResult>,
    spec_lossless: Option<SpecLosslessReport>,
    cache_exact: Option<CacheExactReport>,
}

fn page_rows(len: usize, page: usize) -> usize {
    (len - page * PAGE_ROWS).min(PAGE_ROWS)
}

fn argmax_f32(row: &[f32]) -> Result<(u32, f32)> {
    ensure!(!row.is_empty(), "empty logits row");
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in row.iter().enumerate() {
        ensure!(v.is_finite(), "non-finite logit {v} at vocab index {idx}");
        if v > best_val {
            best_val = v;
            best_idx = idx;
        }
    }
    Ok((u32::try_from(best_idx)?, best_val))
}

fn top5_f32(row: &[f32]) -> Vec<TopEntry> {
    let mut best: Vec<(usize, f32)> = Vec::with_capacity(6);
    for (idx, &v) in row.iter().enumerate() {
        if best.len() < 5 || v > best.last().unwrap().1 {
            best.push((idx, v));
            best.sort_by(|a, b| b.1.total_cmp(&a.1));
            if best.len() > 5 {
                best.pop();
            }
        }
    }
    best.into_iter()
        .map(|(i, v)| TopEntry {
            token: i as u32,
            logit: v,
        })
        .collect()
}

fn logits_bitwise_equal(a: &[f32], b: &[f32]) -> Option<(usize, f32, f32)> {
    if a.len() != b.len() {
        return Some((a.len().min(b.len()), f32::NAN, f32::NAN));
    }
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        if x.to_bits() != y.to_bits() {
            return Some((i, x, y));
        }
    }
    None
}

fn hex_digest(hash: Sha256) -> String {
    let mut out = String::with_capacity(64);
    for b in hash.finalize() {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn write_f32_rows(path: &Path, rows: &[Vec<f32>]) -> Result<()> {
    let mut f = fs::File::create(path).with_context(|| format!("creating {}", path.display()))?;
    for row in rows {
        let mut bytes = Vec::with_capacity(row.len() * 4);
        for &v in row {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        f.write_all(&bytes)?;
    }
    f.flush()?;
    Ok(())
}

type Cache<'a> = PrefixCache<HostCopyEngine<'a>, ()>;

struct Harness<'m, 'r, 'a> {
    adapter: &'m scheduler::Adapter<'r, 'a, NemoChonkExecution<'a>>,
    cache: Cache<'a>,
    family: NemoChonkPrefix<'a>,
    scratch: Vec<u8>,
}

impl<'m, 'r, 'a> Harness<'m, 'r, 'a> {
    fn new(
        adapter: &'m scheduler::Adapter<'r, 'a, NemoChonkExecution<'a>>,
        prefix: &crate::shared::prefix::PrefixArgs,
        lanes: usize,
    ) -> Result<Self> {
        let (family, cache) = adapter.cache_with_host(prefix, lanes, 0)?;
        Ok(Self {
            adapter,
            cache,
            family,
            scratch: Vec::new(),
        })
    }

    fn open_cold(&mut self, slot: usize, capacity: usize) -> Result<Placement> {
        Ok(self
            .cache
            .admit_cold(&self.family, capacity, capacity, |pages| Placement {
                slot,
                pages,
                ..Default::default()
            })?
            .placement)
    }

    fn close(&mut self, p: Placement) -> Result<()> {
        self.adapter.cancel(&p)?;
        self.cache.release(&self.family, &p.pages)?;
        Ok(())
    }

    fn prefill_last_host(&mut self, p: &mut Placement, tokens: &[u32]) -> Result<Vec<f32>> {
        let logits = self
            .adapter
            .prefill_last(p, tokens, self.cache.pool())?
            .context("NemoChonk prefill returned no terminal logits")?;
        logits.to_host(self.adapter.library())
    }

    fn decode_host(
        &mut self,
        sequences: &mut [(&mut Placement, &[u32])],
        speculative: bool,
        eager: bool,
    ) -> Result<Vec<Vec<f32>>> {
        let logits = self
            .adapter
            .verify_step(sequences, speculative, eager, self.cache.pool())?
            .context("NemoChonk decode/verify returned no logits")?;
        let flat = logits.to_host(self.adapter.library())?;
        Ok(flat.chunks_exact(logits.vocab).map(<[f32]>::to_vec).collect())
    }

    fn read_hash(&mut self, buf: CuteafdDeviceBuffer, hash: &mut Sha256) -> Result<()> {
        self.scratch.resize(buf.bytes, 0);
        let device = self.adapter.owners().gdp[0].stream.device;
        let scratch = &mut self.scratch;
        device.run(|| device.library.copy_d2h_quiescent(scratch, buf))?;
        hash.update(&self.scratch);
        Ok(())
    }

    /// SHA-256 over ALL 32 GDP `(S, conv)` buffers AND ALL 8 DSA KV + planar FP8 indexer pages
    /// for `p` up to `p.len`.
    fn state_digest(&mut self, p: &Placement) -> Result<BTreeMap<String, String>> {
        self.family
            .drain()
            .map_err(anyhow::Error::from_boxed)?;
        let gdp = self.adapter.owners().gdp[0].clone();
        let dsa = self.adapter.owners().dsa[0].clone();
        gdp.stream.drain()?;
        for reader in gdp.readers() {
            reader.drain()?;
        }

        let mut digests = BTreeMap::new();
        let gdp_blocks = self.adapter.config().gdp_blocks();
        for &block in &gdp_blocks {
            let [state_buf, conv_buf] = gdp.slot(block, p.slot)?;
            let mut h_s = Sha256::new();
            self.read_hash(state_buf, &mut h_s)?;
            digests.insert(format!("gdp_b{block:02}_state"), hex_digest(h_s));

            let mut h_c = Sha256::new();
            self.read_hash(conv_buf, &mut h_c)?;
            digests.insert(format!("gdp_b{block:02}_conv"), hex_digest(h_c));
        }

        let used_pages = p.len.div_ceil(PAGE_ROWS);
        let mut h_dsa = Sha256::new();
        for (page_idx, &page) in p.pages[..used_pages].iter().enumerate() {
            let rows = page_rows(p.len, page_idx);
            for view in dsa.page_copy_views(page as usize, rows)? {
                self.read_hash(view, &mut h_dsa)?;
            }
        }
        digests.insert("dsa_kv_and_indexer".to_owned(), hex_digest(h_dsa));
        Ok(digests)
    }
}

/// Validate a prompt ID from `--prompts-json` as a single safe filename component
/// (rejecting empty strings, `.`, `..`, path separators, NUL bytes, and rooted paths
/// that could escape `--dump-dir`).
fn validate_prompt_id(id: &str) -> Result<()> {
    ensure!(!id.is_empty(), "prompt id must not be empty");
    ensure!(
        !id.contains('/') && !id.contains('\\') && !id.contains('\0'),
        "prompt id {id:?} must be a single safe filename component (no path separators or NUL)"
    );
    let mut comps = Path::new(id).components();
    match (comps.next(), comps.next()) {
        (Some(std::path::Component::Normal(c)), None) if c == id => Ok(()),
        _ => anyhow::bail!("prompt id {id:?} must be a single safe filename component"),
    }
}

fn dump_file_path(dir: &Path, id: &str, suffix: &str) -> Result<(String, PathBuf)> {
    validate_prompt_id(id)?;
    let name = format!("{id}{suffix}");
    Ok((name.clone(), dir.join(name)))
}

fn load_prompts(path: &Path, filter: Option<&str>) -> Result<Vec<PromptEntry>> {
    let raw = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let parsed: PromptsFile = serde_json::from_str(&raw)?;
    let out: Vec<PromptEntry> = parsed
        .prompts
        .into_iter()
        .filter(|p| filter.is_none_or(|id| p.id == id))
        .collect();
    ensure!(!out.is_empty(), "no prompts matched in {}", path.display());
    for p in &out {
        validate_prompt_id(&p.id)?;
        ensure!(
            !p.input_ids.is_empty(),
            "prompt {:?} in {} has empty input_ids",
            p.id,
            path.display()
        );
    }
    Ok(out)
}

#[derive(Debug, Clone)]
struct SpecLosslessSuite {
    prompts: Vec<PromptEntry>,
    split0: usize,
    split1: usize,
}

fn prepare_spec_lossless_suite(
    base_prompts: &[PromptEntry],
    mtp_depth: usize,
    steps: usize,
    sparse_topk: usize,
) -> Result<SpecLosslessSuite> {
    ensure!(
        mtp_depth == SPEC_QUALIFICATION_MTP_DEPTH,
        "--spec-lossless qualification requires native MTP depth {SPEC_QUALIFICATION_MTP_DEPTH} (got {mtp_depth})"
    );
    ensure!(steps >= 2, "--spec-steps must be >= 2 (got {steps})");
    ensure!(
        !base_prompts.is_empty(),
        "--spec-lossless requires at least one prompt"
    );
    for p in base_prompts {
        validate_prompt_id(&p.id)?;
        ensure!(
            p.input_ids.len() >= SPEC_MIN_PROMPT_TOKENS,
            "--spec-lossless prompt {:?} has {} tokens, below minimum {SPEC_MIN_PROMPT_TOKENS}",
            p.id,
            p.input_ids.len()
        );
    }

    let mut out = Vec::with_capacity(base_prompts.len().max(SPEC_QUALIFICATION_CASES));
    for p in base_prompts {
        out.push(p.clone());
    }
    // Deterministically add 6 varied slices (including page-boundary, unaligned, and T > topk sparse DSA)
    // to reach a full 10-prompt lossless qualification suite.
    let slice_specs: &[(usize, usize, &str)] = &[
        (0, 17, "slice_p0_17"),
        (1, 33, "slice_p1_33"),
        (2, 29, "slice_p2_29"),
        (3, 64, "slice_p3_64_aligned"),
        (3, 129, "slice_p3_129_unaligned"),
        (3, 2100, "slice_p3_2100_sparse"),
    ];
    for &(src_idx, target_len, name) in slice_specs {
        if out.len() >= SPEC_QUALIFICATION_CASES {
            break;
        }
        let is_sparse_slice = target_len > sparse_topk;
        let src = if is_sparse_slice {
            base_prompts
                .get(src_idx)
                .filter(|p| p.input_ids.len() > sparse_topk)
                .or_else(|| {
                    base_prompts
                        .iter()
                        .filter(|p| p.input_ids.len() > sparse_topk)
                        .max_by_key(|p| p.input_ids.len())
                })
                .with_context(|| {
                    let max_len = base_prompts
                        .iter()
                        .map(|p| p.input_ids.len())
                        .max()
                        .unwrap_or(0);
                    format!(
                        "--spec-lossless qualification requires a prompt with > {sparse_topk} tokens \
                         for {name} without shortening (longest input has {max_len} tokens)"
                    )
                })?
        } else {
            &base_prompts[src_idx.min(base_prompts.len() - 1)]
        };
        let take = target_len.min(src.input_ids.len());
        ensure!(
            take >= SPEC_MIN_PROMPT_TOKENS && take <= src.input_ids.len(),
            "--spec-lossless derived slice {name} length {take} invalid for source {:?} ({} tokens)",
            src.id,
            src.input_ids.len()
        );
        if is_sparse_slice {
            ensure!(
                take > sparse_topk,
                "--spec-lossless sparse slice {name} must exceed sparse topk {sparse_topk} (got {take})"
            );
        }
        out.push(PromptEntry {
            id: name.to_owned(),
            input_ids: src.input_ids[..take].to_vec(),
        });
    }

    ensure!(
        out.len() >= SPEC_QUALIFICATION_CASES,
        "--spec-lossless qualification requires at least {SPEC_QUALIFICATION_CASES} cases \
         (got {} from {} base prompt(s); do not reduce prompts with --prompt-id for qualification)",
        out.len(),
        base_prompts.len()
    );
    ensure!(
        out.iter().any(|p| p.input_ids.len() > sparse_topk),
        "--spec-lossless qualification requires at least one case with > {sparse_topk} tokens \
         to exercise sparse DSA (longest case has {} tokens)",
        out.iter().map(|p| p.input_ids.len()).max().unwrap_or(0)
    );
    ensure!(
        out[0].input_ids.len() >= SPEC_MIXED_P0_MIN_TOKENS,
        "--spec-lossless C=2 mixed-width check requires prompts[0] ({:?}) to have >= {SPEC_MIXED_P0_MIN_TOKENS} tokens (got {})",
        out[0].id,
        out[0].input_ids.len()
    );
    ensure!(
        out[1].input_ids.len() >= SPEC_MIXED_P1_MIN_TOKENS,
        "--spec-lossless C=2 mixed-width check requires prompts[1] ({:?}) to have >= {SPEC_MIXED_P1_MIN_TOKENS} tokens (got {})",
        out[1].id,
        out[1].input_ids.len()
    );
    let split0 = out[0].input_ids.len() - 4;
    let split1 = out[1].input_ids.len() - 1;
    debug_assert!(split0 >= 8 && split0 + 4 <= out[0].input_ids.len());
    debug_assert!(split1 >= 8 && split1 + 1 <= out[1].input_ids.len());

    Ok(SpecLosslessSuite {
        prompts: out,
        split0,
        split1,
    })
}

fn run_prompts(
    harness: &mut Harness<'_, '_, '_>,
    prompts: &[PromptEntry],
    max_new_tokens: usize,
    dump_dir: Option<&Path>,
    teacher: Option<&BTreeMap<String, Vec<u32>>>,
    bisect_layers: bool,
) -> Result<Vec<PromptResult>> {
    if let Some(dir) = dump_dir {
        fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    let mut results = Vec::with_capacity(prompts.len());
    for entry in prompts {
        let capacity = entry.input_ids.len() + max_new_tokens + PAGE_ROWS;
        let mut p = harness.open_cold(0, capacity)?;
        let pos0 = harness.prefill_last_host(&mut p, &entry.input_ids)?;
        let (tok0, _) = argmax_f32(&pos0)?;
        let pos0_top5 = top5_f32(&pos0);

        let mut mtp_draft_ids = Vec::new();
        let mut mtp_logits_rows: Vec<Vec<f32>> = Vec::new();
        let mtp_depth = harness.adapter.shape().mtp;
        if mtp_depth > 0 {
            let lib = harness.adapter.library();
            let prop = [Propose {
                slot: p.slot,
                frontier: p.len,
                anchor: tok0,
                depth: mtp_depth,
            }];
            let chains = harness.adapter.propose_raw(&prop, &mut |dev_logits, _| {
                let host = dev_logits.to_host(lib)?;
                let mut toks = Vec::with_capacity(dev_logits.rows);
                for row in host.chunks_exact(dev_logits.vocab) {
                    toks.push(argmax_f32(row)?.0);
                    mtp_logits_rows.push(row.to_vec());
                }
                Ok(toks)
            })?;
            if let Some(chain) = chains.into_iter().next() {
                mtp_draft_ids = chain;
            }
        }
        let mtp_logits_file = if !mtp_logits_rows.is_empty() {
            if let Some(dir) = dump_dir {
                let (name, path) = dump_file_path(dir, &entry.id, "_mtp_logits.bin")?;
                write_f32_rows(&path, &mtp_logits_rows)?;
                Some(name)
            } else {
                None
            }
        } else {
            None
        };

        let mut greedy_tokens = Vec::with_capacity(max_new_tokens);
        let mut gen_logits = Vec::with_capacity(max_new_tokens);
        greedy_tokens.push(tok0);
        gen_logits.push(pos0);

        let mut next_tok = tok0;
        for _ in 1..max_new_tokens {
            let rows = harness.decode_host(&mut [(&mut p, &[next_tok])], false, true)?;
            let (tok, _) = argmax_f32(&rows[0])?;
            greedy_tokens.push(tok);
            gen_logits.push(rows.into_iter().next().unwrap());
            next_tok = tok;
        }
        harness.close(p)?;

        let gen_logits_file = if let Some(dir) = dump_dir {
            let (name, path) = dump_file_path(dir, &entry.id, "_gen_logits.bin")?;
            write_f32_rows(&path, &gen_logits)?;
            Some(name)
        } else {
            None
        };

        let tf_logits_file = if let Some(tf_map) = teacher {
            if let Some(ref_tokens) = tf_map.get(&entry.id) {
                let n = ref_tokens.len().min(max_new_tokens);
                let mut p_tf = harness.open_cold(0, entry.input_ids.len() + n + PAGE_ROWS)?;
                let mut tf_logits = Vec::with_capacity(n);
                let l0 = harness.prefill_last_host(&mut p_tf, &entry.input_ids)?;
                tf_logits.push(l0);
                for &tok in ref_tokens.iter().take(n.saturating_sub(1)) {
                    let rows = harness.decode_host(&mut [(&mut p_tf, &[tok])], false, true)?;
                    tf_logits.push(rows.into_iter().next().unwrap());
                }
                harness.close(p_tf)?;
                if let Some(dir) = dump_dir {
                    let (name, path) = dump_file_path(dir, &entry.id, "_tf_logits.bin")?;
                    write_f32_rows(&path, &tf_logits)?;
                    Some(name)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let mut bisect_blocks = 0usize;
        if bisect_layers {
            let dir = dump_dir.context("--bisect-layers requires --dump-dir")?;
            validate_prompt_id(&entry.id)?;
            let p_bi = harness.open_cold(0, entry.input_ids.len() + PAGE_ROWS)?;
            let num_res = harness.adapter.config().wide_residual.num_residuals;
            let dim = harness.adapter.config().dim;
            let row_bytes = num_res * dim * 2;
            let device = harness.adapter.owners().gdp[0].stream.device;
            let lib = harness.adapter.library();
            let id = entry.id.clone();
            let mut block_dump = |block_idx: usize, wr: CuteafdDeviceBuffer, rows: usize| -> Result<()> {
                // Dump ONLY the last prompt row's BF16 wide residual `[3, dim]` to keep disk compact.
                let last_offset = (rows - 1) * row_bytes;
                let last_view = crate::shared::prefix::view(wr, last_offset, row_bytes)?;
                let mut host = vec![0u8; row_bytes];
                device.run(|| lib.copy_d2h_quiescent(&mut host, last_view))?;
                let (_, path) = dump_file_path(dir, &id, &format!("_bisect_block_{block_idx:02}.bin"))?;
                fs::write(&path, &host)?;
                bisect_blocks += 1;
                Ok(())
            };
            let logits = harness
                .adapter
                .execution()
                .borrow_mut()
                .run_prefill_with_block_dump(&p_bi, &entry.input_ids, Some(&mut block_dump))?;
            let (_, logits_path) = dump_file_path(dir, &id, "_bisect_logits.bin")?;
            write_f32_rows(&logits_path, &[logits])?;
            harness.close(p_bi)?;
        }

        println!(
            "nemochonk-golden prompt {}: T={}, gen={}, tok[0..5]={:?}, top1=({}, {:.4})",
            entry.id,
            entry.input_ids.len(),
            greedy_tokens.len(),
            &greedy_tokens[..greedy_tokens.len().min(5)],
            pos0_top5[0].token,
            pos0_top5[0].logit,
        );
        results.push(PromptResult {
            id: entry.id.clone(),
            prompt_len: entry.input_ids.len(),
            max_new_tokens,
            greedy_tokens,
            pos0_top5,
            mtp_draft_ids,
            gen_logits_file,
            tf_logits_file,
            mtp_logits_file,
            bisect_blocks,
        });
    }
    Ok(results)
}

fn run_spec_lossless(
    harness: &mut Harness<'_, '_, '_>,
    base_prompts: &[PromptEntry],
    steps: usize,
) -> Result<SpecLosslessReport> {
    let mtp_depth = harness.adapter.shape().mtp;
    let sparse_topk = harness.adapter.config().dsa.topk;
    let SpecLosslessSuite {
        prompts,
        split0,
        split1,
    } = prepare_spec_lossless_suite(base_prompts, mtp_depth, steps, sparse_topk)?;
    let lib = harness.adapter.library();

    let mut prompt_reports = Vec::with_capacity(prompts.len());
    let mut total_drafted = 0usize;
    let mut total_accepted = 0usize;
    let mut total_rounds = 0usize;
    let mut total_emitted = 0usize;

    for entry in &prompts {
        let cap = entry.input_ids.len() + steps + mtp_depth + PAGE_ROWS;

        // Arm A: strictly non-speculative 1-row eager decode baseline.
        let mut pa = harness.open_cold(0, cap)?;
        let l0_a = harness.prefill_last_host(&mut pa, &entry.input_ids)?;
        let (tok0_a, _) = argmax_f32(&l0_a)?;
        let mut tokens_a = Vec::with_capacity(steps);
        let mut logits_a = Vec::with_capacity(steps);
        tokens_a.push(tok0_a);
        logits_a.push(l0_a);
        let mut cur = tok0_a;
        for _ in 1..steps {
            let rows = harness.decode_host(&mut [(&mut pa, &[cur])], false, true)?;
            let (tok, _) = argmax_f32(&rows[0])?;
            tokens_a.push(tok);
            logits_a.push(rows.into_iter().next().unwrap());
            cur = tok;
        }
        harness.close(pa)?;

        // Arm B: native `depth=3` MoE MTP speculative verify + `gdp_commit`.
        let mut pb = harness.open_cold(0, cap)?;
        let l0_b = harness.prefill_last_host(&mut pb, &entry.input_ids)?;
        let (tok0_b, _) = argmax_f32(&l0_b)?;
        let mut tokens_b = Vec::with_capacity(steps);
        let mut logits_b = Vec::with_capacity(steps);
        tokens_b.push(tok0_b);
        logits_b.push(l0_b);

        let mut anchor = tok0_b;
        let mut drafted = 0usize;
        let mut accepted = 0usize;
        let mut rounds = 0usize;

        while tokens_b.len() < steps {
            let remaining = steps - tokens_b.len();
            let depth = mtp_depth.min(remaining.saturating_sub(1));
            let drafts = if depth > 0 {
                let prop = [Propose {
                    slot: pb.slot,
                    frontier: pb.len,
                    anchor,
                    depth,
                }];
                let chains = harness.adapter.propose_raw(&prop, &mut |dev_logits, _| {
                    let host = dev_logits.to_host(lib)?;
                    host.chunks_exact(dev_logits.vocab)
                        .map(|row| Ok(argmax_f32(row)?.0))
                        .collect()
                })?;
                ensure!(chains.len() == 1 && chains[0].len() == depth, "MTP chain length mismatch");
                chains.into_iter().next().unwrap()
            } else {
                Vec::new()
            };

            let mut verify_tokens = Vec::with_capacity(1 + drafts.len());
            verify_tokens.push(anchor);
            verify_tokens.extend_from_slice(&drafts);
            let verify_logits =
                harness.decode_host(&mut [(&mut pb, verify_tokens.as_slice())], true, false)?;
            ensure!(verify_logits.len() == verify_tokens.len(), "verify logits row count mismatch");

            let mut accept_len = 0usize;
            for k in 0..drafts.len() {
                let (pred, _) = argmax_f32(&verify_logits[k])?;
                if pred == drafts[k] {
                    accept_len += 1;
                } else {
                    break;
                }
            }
            let keep = accept_len + 1;
            let kept = [Kept {
                slot: pb.slot,
                first_row: 0,
                rows: verify_tokens.len(),
                kept: Some(keep),
            }];
            let catchups = [Catchup {
                slot: pb.slot,
                start: pb.len,
                tokens: verify_tokens[..keep].to_vec(),
                first: 0,
            }];
            harness.adapter.accept_raw(&kept, &catchups)?;
            pb.len += keep;

            for k in 0..keep {
                let (tok, _) = argmax_f32(&verify_logits[k])?;
                tokens_b.push(tok);
                logits_b.push(verify_logits[k].clone());
                anchor = tok;
            }
            drafted += drafts.len();
            accepted += accept_len;
            rounds += 1;
        }
        harness.close(pb)?;

        let bitwise_tokens_equal = tokens_a == tokens_b;
        for step_idx in 0..steps {
            if let Some((v, x, y)) = logits_bitwise_equal(&logits_a[step_idx], &logits_b[step_idx]) {
                anyhow::bail!(
                    "SPEC-LOSSLESS BITWISE MISMATCH on {} step {step_idx} vocab {v}: decode={x} ({:#010x}) vs spec={y} ({:#010x})",
                    entry.id,
                    x.to_bits(),
                    y.to_bits()
                );
            }
        }
        let bitwise_logits_equal = true;
        ensure!(
            bitwise_tokens_equal,
            "SPEC-LOSSLESS TOKEN MISMATCH on {}: decode={tokens_a:?} vs spec={tokens_b:?}",
            entry.id
        );

        let accept_rate = if drafted > 0 {
            accepted as f64 / drafted as f64
        } else {
            0.0
        };
        let tok_per_round = if rounds > 0 {
            (steps - 1) as f64 / rounds as f64
        } else {
            0.0
        };
        println!(
            "nemochonk-golden spec-lossless [PASS] {}: T={}, steps={}, rounds={}, accepted={}/{} ({:.1}%), {:.2} tok/round, bitwise_logits=EXACT",
            entry.id,
            entry.input_ids.len(),
            steps,
            rounds,
            accepted,
            drafted,
            accept_rate * 100.0,
            tok_per_round,
        );

        total_drafted += drafted;
        total_accepted += accepted;
        total_rounds += rounds;
        total_emitted += steps - 1;
        prompt_reports.push(SpecPromptReport {
            id: entry.id.clone(),
            prompt_len: entry.input_ids.len(),
            steps,
            rounds,
            drafted,
            accepted,
            accept_rate,
            tokens_per_round: tok_per_round,
            bitwise_tokens_equal,
            bitwise_logits_equal,
        });
    }

    // Also prove multi-sequence C=2 mixed-row batch (`4 + 1 = 5` rows) is bitwise identical to single-row decode!
    let p0 = &prompts[0].input_ids;
    let p1 = &prompts[1].input_ids;

    // Single-sequence references
    let mut s0_ref = harness.open_cold(0, p0.len() + PAGE_ROWS)?;
    harness.prefill_last_host(&mut s0_ref, &p0[..split0])?;
    let mut ref0_rows = Vec::new();
    for &t in &p0[split0..split0 + 4] {
        ref0_rows.push(harness.decode_host(&mut [(&mut s0_ref, &[t])], false, true)?.pop().unwrap());
    }
    harness.close(s0_ref)?;

    let mut s1_ref = harness.open_cold(0, p1.len() + PAGE_ROWS)?;
    harness.prefill_last_host(&mut s1_ref, &p1[..split1])?;
    let ref1_row = harness
        .decode_host(&mut [(&mut s1_ref, &[p1[split1]])], false, true)?
        .pop()
        .unwrap();
    harness.close(s1_ref)?;

    // Mixed C=2 batched step (`4` rows on slot 0 + `1` row on slot 1 = `5` rows in one launch)
    let mut b0 = harness.open_cold(0, p0.len() + PAGE_ROWS)?;
    let mut b1 = harness.open_cold(1, p1.len() + PAGE_ROWS)?;
    harness.prefill_last_host(&mut b0, &p0[..split0])?;
    harness.prefill_last_host(&mut b1, &p1[..split1])?;
    let batch_rows = harness.decode_host(
        &mut [
            (&mut b0, &p0[split0..split0 + 4]),
            (&mut b1, &p1[split1..split1 + 1]),
        ],
        false,
        false,
    )?;
    harness.close(b0)?;
    harness.close(b1)?;

    for k in 0..4 {
        if let Some((v, x, y)) = logits_bitwise_equal(&ref0_rows[k], &batch_rows[k]) {
            anyhow::bail!(
                "C=2 mixed-batch bitwise mismatch on seq0 row {k} vocab {v}: single={x} vs batch={y}"
            );
        }
    }
    if let Some((v, x, y)) = logits_bitwise_equal(&ref1_row, &batch_rows[4]) {
        anyhow::bail!(
            "C=2 mixed-batch bitwise mismatch on seq1 row 0 vocab {v}: single={x} vs batch={y}"
        );
    }
    println!("nemochonk-golden spec-lossless [PASS] C=2 mixed-width (4+1=5 rows) bitwise_logits=EXACT");

    let passed = prompt_reports
        .iter()
        .filter(|r| r.bitwise_tokens_equal && r.bitwise_logits_equal)
        .count();
    let sparse_dsa_covered = prompt_reports.iter().any(|r| r.prompt_len > sparse_topk);
    let qualified = mtp_depth == SPEC_QUALIFICATION_MTP_DEPTH
        && passed == prompt_reports.len()
        && prompt_reports.len() >= SPEC_QUALIFICATION_CASES
        && sparse_dsa_covered;
    ensure!(
        qualified,
        "--spec-lossless did not meet full qualification criteria (mtp={mtp_depth}, passed={passed}/{}, sparse_dsa_covered={sparse_dsa_covered})",
        prompt_reports.len()
    );
    Ok(SpecLosslessReport {
        qualified,
        mtp_depth,
        prompts_passed: passed,
        prompts_total: prompt_reports.len(),
        sparse_dsa_covered,
        total_drafted,
        total_accepted,
        overall_accept_rate: if total_drafted > 0 {
            total_accepted as f64 / total_drafted as f64
        } else {
            0.0
        },
        overall_tokens_per_round: if total_rounds > 0 {
            total_emitted as f64 / total_rounds as f64
        } else {
            0.0
        },
        batched_c2_bitwise_equal: true,
        prompts: prompt_reports,
    })
}

fn run_cache_exact(
    harness: &mut Harness<'_, '_, '_>,
    prompts: &[PromptEntry],
) -> Result<CacheExactReport> {
    let long_prompt = prompts
        .iter()
        .max_by_key(|p| p.input_ids.len())
        .context("--cache-exact requires at least one prompt")?;
    ensure!(
        long_prompt.input_ids.len() >= 2200,
        "--cache-exact needs a long prompt >= 2200 tokens to test T>2048 active sparse DSA (got {})",
        long_prompt.input_ids.len()
    );
    let tokens = &long_prompt.input_ids;
    let has_mtp = harness.adapter.shape().mtp > 0;
    let lib = harness.adapter.library();
    let mut cases = Vec::new();

    // Part 1: Cold vs warm exact prefix-cache restore on aligned (64), unaligned (100, partial-page
    // `copy_rows`!), AND long active sparse DSA (2113 > 2048, unaligned!) prefixes.
    let suffix_len = 8usize;
    for &(name, prefix_len) in &[
        ("exact_aligned_64", 64usize),
        ("exact_unaligned_100_partial_page", 100usize),
        ("exact_long_sparse_2113", 2113usize),
    ] {
        harness.cache.clear(&harness.family)?;
        let cap = prefix_len + suffix_len + PAGE_ROWS;

        // Cold prefill on slot 0 -> retain exact prefix snapshot -> hash state -> continue suffix.
        let mut cold = harness.open_cold(0, cap)?;
        let last_logits = harness.prefill_last_host(&mut cold, &tokens[..prefix_len])?;
        ensure!(
            harness.cache.capture(
                &harness.family,
                SnapshotKind::Prompt,
                &tokens[..prefix_len],
                &cold,
                After::from_logits(&last_logits, true),
            )?,
            "prefix cache failed to retain exact snapshot of {prefix_len} tokens"
        );
        let cold_prefix_state = harness.state_digest(&cold)?;
        let cold_mtp = if has_mtp {
            let (anchor, _) = argmax_f32(&last_logits)?;
            let chains = harness.adapter.propose_raw(
                &[Propose {
                    slot: cold.slot,
                    frontier: cold.len,
                    anchor,
                    depth: harness.adapter.shape().mtp,
                }],
                &mut |dev_logits, _| {
                    let host = dev_logits.to_host(lib)?;
                    host.chunks_exact(dev_logits.vocab)
                        .map(|row| Ok(argmax_f32(row)?.0))
                        .collect()
                },
            )?;
            Some(chains.into_iter().next().unwrap())
        } else {
            None
        };
        let mut cold_cont_logits = Vec::with_capacity(suffix_len);
        for &tok in &tokens[prefix_len..prefix_len + suffix_len] {
            cold_cont_logits.push(
                harness
                    .decode_host(&mut [(&mut cold, &[tok])], false, true)?
                    .pop()
                    .unwrap(),
            );
        }
        let cold_final_state = harness.state_digest(&cold)?;

        // Warm restore on slot 1 via `cache.admit` -> verify exact hit, byte-identical state & logits!
        let admitted = harness.cache.admit(
            &harness.family,
            &tokens[..prefix_len + suffix_len],
            cap,
            true,
            |pages| Placement {
                slot: 1,
                pages,
                ..Default::default()
            },
        )?;
        let src = admitted
            .source
            .with_context(|| format!("{name}: expected exact prefix cache hit"))?;
        ensure!(
            !src.partial && src.approximate_from.is_none() && admitted.resume == prefix_len,
            "{name}: unexpected non-exact restore resume={} source={src:?}",
            admitted.resume
        );
        let mut warm = admitted.placement;
        let warm_prefix_state = harness.state_digest(&warm)?;
        ensure!(
            cold_prefix_state == warm_prefix_state,
            "{name}: restored prefix state SHA256 mismatch!\ncold={cold_prefix_state:?}\nwarm={warm_prefix_state:?}"
        );
        let warm_mtp = if has_mtp {
            let (anchor, _) = argmax_f32(&last_logits)?;
            let chains = harness.adapter.propose_raw(
                &[Propose {
                    slot: warm.slot,
                    frontier: warm.len,
                    anchor,
                    depth: harness.adapter.shape().mtp,
                }],
                &mut |dev_logits, _| {
                    let host = dev_logits.to_host(lib)?;
                    host.chunks_exact(dev_logits.vocab)
                        .map(|row| Ok(argmax_f32(row)?.0))
                        .collect()
                },
            )?;
            Some(chains.into_iter().next().unwrap())
        } else {
            None
        };
        let mtp_match = match (&cold_mtp, &warm_mtp) {
            (Some(a), Some(b)) => {
                ensure!(a == b, "{name}: restored MTP draft tokens differ ({a:?} vs {b:?})");
                Some(true)
            }
            _ => None,
        };
        let mut warm_cont_logits = Vec::with_capacity(suffix_len);
        for &tok in &tokens[prefix_len..prefix_len + suffix_len] {
            warm_cont_logits.push(
                harness
                    .decode_host(&mut [(&mut warm, &[tok])], false, true)?
                    .pop()
                    .unwrap(),
            );
        }
        let warm_final_state = harness.state_digest(&warm)?;
        ensure!(
            cold_final_state == warm_final_state,
            "{name}: final state after continuation SHA256 mismatch"
        );
        for (k, (a, b)) in cold_cont_logits.iter().zip(&warm_cont_logits).enumerate() {
            if let Some((v, x, y)) = logits_bitwise_equal(a, b) {
                anyhow::bail!(
                    "{name}: continuation step {k} vocab {v} bitwise mismatch: cold={x} vs warm={y}"
                );
            }
        }

        harness.close(warm)?;
        harness.close(cold)?;
        println!(
            "nemochonk-golden cache-exact [PASS] {name}: prefix={prefix_len}, resumed={prefix_len}, SHA256=EXACT, continuation_logits=EXACT, mtp={mtp_match:?}"
        );
        cases.push(CacheCaseReport {
            name: name.to_owned(),
            prefix_len,
            resumed_len: prefix_len,
            state_sha256_match: true,
            continuation_logits_bitwise_match: true,
            mtp_drafts_match: mtp_match,
        });
    }

    // Part 2: Markless / cold `len = 0` restore via `cache.admit` (no matching prefix).
    {
        let mut disjoint = tokens[..32].to_vec();
        disjoint[0] = (disjoint[0] + 1) % (harness.adapter.config().vocab_size as u32);
        let cap = disjoint.len() + PAGE_ROWS;
        let admitted = harness.cache.admit(&harness.family, &disjoint, cap, true, |pages| {
            Placement {
                slot: 0,
                pages,
                ..Default::default()
            }
        })?;
        ensure!(
            admitted.resume == 0 && admitted.source.is_none(),
            "markless cold restore unexpectedly hit prefix cache"
        );
        let mut p_admit = admitted.placement;
        let l_admit = harness.prefill_last_host(&mut p_admit, &disjoint)?;
        let st_admit = harness.state_digest(&p_admit)?;
        harness.close(p_admit)?;

        let mut p_cold = harness.open_cold(1, cap)?;
        let l_cold = harness.prefill_last_host(&mut p_cold, &disjoint)?;
        let st_cold = harness.state_digest(&p_cold)?;
        harness.close(p_cold)?;

        ensure!(st_admit == st_cold, "markless len=0 state SHA256 mismatch");
        ensure!(
            logits_bitwise_equal(&l_admit, &l_cold).is_none(),
            "markless len=0 logits mismatch"
        );
        println!("nemochonk-golden cache-exact [PASS] markless_cold_len0: SHA256=EXACT, logits=EXACT");
        cases.push(CacheCaseReport {
            name: "markless_cold_len0".to_owned(),
            prefix_len: 0,
            resumed_len: 0,
            state_sha256_match: true,
            continuation_logits_bitwise_match: true,
            mtp_drafts_match: None,
        });
    }

    // Part 3: Forced `0, 1, 2, 3` accepted draft tokens (`1, 2, 3, 4` kept rows in `gdp_commit`)!
    if has_mtp {
        // Test across a page-crossing frontier (P = 63 -> rows cross page 0 into page 1!)
        let base_len = 63usize;
        let probe_offset = base_len + 4;
        for accepted_drafts in 0..=3usize {
            let keep = accepted_drafts + 1; // 1..=4 kept rows
            let cap = base_len + 16 + PAGE_ROWS;

            // Baseline: prefill `base_len` + `keep` serial 1-row non-speculative decodes + 1 probe decode.
            let mut p_ref = harness.open_cold(0, cap)?;
            harness.prefill_last_host(&mut p_ref, &tokens[..base_len])?;
            for k in 0..keep {
                harness.decode_host(&mut [(&mut p_ref, &[tokens[base_len + k]])], false, true)?;
            }
            let ref_state = harness.state_digest(&p_ref)?;
            let ref_probe = harness
                .decode_host(&mut [(&mut p_ref, &[tokens[probe_offset]])], false, true)?
                .pop()
                .unwrap();
            let ref_after = harness.state_digest(&p_ref)?;
            harness.close(p_ref)?;

            // Speculative verify of 4 rows with intentionally corrupted rejected tail + `gdp_commit(keep)`.
            let mut verify_row = Vec::with_capacity(4);
            for k in 0..4 {
                if k < keep {
                    verify_row.push(tokens[base_len + k]);
                } else {
                    // Corrupted rejected draft token — MUST leave ZERO trace after `gdp_commit(keep)`!
                    verify_row.push((tokens[base_len + k] + 137) % (harness.adapter.config().vocab_size as u32));
                }
            }
            let mut p_spec = harness.open_cold(1, cap)?;
            harness.prefill_last_host(&mut p_spec, &tokens[..base_len])?;
            let _ = harness.decode_host(&mut [(&mut p_spec, verify_row.as_slice())], true, false)?;
            harness.adapter.accept_raw(
                &[Kept {
                    slot: p_spec.slot,
                    first_row: 0,
                    rows: 4,
                    kept: Some(keep),
                }],
                &[Catchup {
                    slot: p_spec.slot,
                    start: p_spec.len,
                    tokens: verify_row[..keep].to_vec(),
                    first: 0,
                }],
            )?;
            p_spec.len += keep;
            let spec_state = harness.state_digest(&p_spec)?;
            ensure!(
                ref_state == spec_state,
                "forced accept={accepted_drafts} (keep={keep}): GDP/DSA state SHA256 mismatch!\nref={ref_state:?}\nspec={spec_state:?}"
            );
            let spec_probe = harness
                .decode_host(&mut [(&mut p_spec, &[tokens[probe_offset]])], false, true)?
                .pop()
                .unwrap();
            let spec_after = harness.state_digest(&p_spec)?;
            harness.close(p_spec)?;

            ensure!(
                ref_after == spec_after,
                "forced accept={accepted_drafts} (keep={keep}): post-probe state SHA256 mismatch"
            );
            if let Some((v, x, y)) = logits_bitwise_equal(&ref_probe, &spec_probe) {
                anyhow::bail!(
                    "forced accept={accepted_drafts} (keep={keep}): probe vocab {v} bitwise mismatch: ref={x} vs spec={y}"
                );
            }
            let name = format!("forced_gdp_commit_accept_{accepted_drafts}_keep_{keep}");
            println!(
                "nemochonk-golden cache-exact [PASS] {name}: base={base_len} (page-crossing), GDP+DSA SHA256=EXACT, probe_logits=EXACT"
            );
            cases.push(CacheCaseReport {
                name,
                prefix_len: base_len + keep,
                resumed_len: base_len + keep,
                state_sha256_match: true,
                continuation_logits_bitwise_match: true,
                mtp_drafts_match: None,
            });
        }
    }

    Ok(CacheExactReport {
        all_passed: cases
            .iter()
            .all(|c| c.state_sha256_match && c.continuation_logits_bitwise_match),
        cases,
    })
}

pub async fn run_golden(args: GoldenArgs) -> Result<()> {
    tokio::task::spawn_blocking(move || run(&args)).await?
}

fn run(args: &GoldenArgs) -> Result<()> {
    ensure!(
        args.check_headers
            || args.check_memory
            || args.prompts_json.is_some()
            || args.spec_lossless
            || args.cache_exact,
        "nemochonk-golden requires at least one of --check-headers, --check-memory, --prompts-json, --spec-lossless, --cache-exact"
    );
    cuteafd_bench::context::set_family("nemochonk");
    let input = PlanInput::open_with_families(&args.serve.snapshot, cuteafd_loader_nemochonk::FAMILIES)?;
    let cfg = NemoChonkConfig::from_params(&input.checkpoint().config)?;
    let (resolved, prefix) = serve::checked(&args.serve, &input, &cfg)?;

    let prompts = args
        .prompts_json
        .as_deref()
        .map(|p| load_prompts(p, args.prompt_id.as_deref()))
        .transpose()?
        .unwrap_or_default();
    let teacher: Option<BTreeMap<String, Vec<u32>>> = args
        .teacher_tokens_json
        .as_deref()
        .map(|p| -> Result<_> {
            let raw = fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?;
            Ok(serde_json::from_str(&raw)?)
        })
        .transpose()?;

    if args.check_headers {
        println!(
            "nemochonk-golden check-headers OK: core_view={}, core_mode={}, dsa_kv={}, draft_kv={}, mtp={}, context={}, prompts={}",
            resolved.core_view.name(),
            resolved.core_mode.label(),
            resolved.kv.dsa.label(),
            resolved.kv.draft.label(),
            resolved.mtp,
            resolved.context,
            prompts.len(),
        );
        return Ok(());
    }

    if args.spec_lossless {
        ensure!(!prompts.is_empty(), "--spec-lossless requires --prompts-json");
        let _ = prepare_spec_lossless_suite(&prompts, resolved.mtp, args.spec_steps, cfg.dsa.topk)?;
    }

    let request = startup::Request {
        args: &args.serve,
        input: &input,
        cfg: &cfg,
        resolved: resolved.clone(),
        prefix: prefix.clone(),
    };

    let report = startup::with_runtime(request, |runtime| {
        // Always enforce exact memory reconciliation (`other_bytes == 0`, `untagged == 0`) on live mount!
        (runtime.check_usage)()?;
        let mem_inputs = cuteafd_ffi::memory_ledger::fault::inputs();
        let mut harness = Harness::new(runtime.adapter, runtime.prefix, runtime.resolved.concurrency)?;
        let memory = MemoryReportSummary {
            usage_checked: true,
            devices: mem_inputs["device.rtx0"].clone(),
        };
        println!(
            "nemochonk-golden memory-reconcile [PASS]: core_view={} ({}) dsa_kv={} draft_kv={} mtp={} rtx0={}",
            runtime.resolved.core_view.name(),
            runtime.resolved.core_mode.label(),
            runtime.resolved.kv.dsa.label(),
            runtime.resolved.kv.draft.label(),
            runtime.resolved.mtp,
            memory.devices,
        );

        let prompt_results = if !prompts.is_empty() && (args.dump_dir.is_some() || (!args.spec_lossless && !args.cache_exact)) {
            run_prompts(
                &mut harness,
                &prompts,
                args.max_new_tokens,
                args.dump_dir.as_deref(),
                teacher.as_ref(),
                args.bisect_layers,
            )?
        } else {
            Vec::new()
        };

        let spec_report = if args.spec_lossless {
            ensure!(!prompts.is_empty(), "--spec-lossless requires --prompts-json");
            Some(run_spec_lossless(&mut harness, &prompts, args.spec_steps)?)
        } else {
            None
        };

        let cache_report = if args.cache_exact {
            ensure!(!prompts.is_empty(), "--cache-exact requires --prompts-json");
            Some(run_cache_exact(&mut harness, &prompts)?)
        } else {
            None
        };

        Ok(GoldenReport {
            core_view: runtime.resolved.core_view.name().to_owned(),
            core_mode: runtime.resolved.core_mode.label().to_owned(),
            dsa_kv: runtime.resolved.kv.dsa.label().to_owned(),
            draft_kv: runtime.resolved.kv.draft.label().to_owned(),
            mtp_depth: runtime.resolved.mtp,
            context: runtime.resolved.context,
            memory,
            prompts: prompt_results,
            spec_lossless: spec_report,
            cache_exact: cache_report,
        })
    })?;

    if let Some(dir) = &args.dump_dir {
        fs::create_dir_all(dir)?;
        let summary_path = dir.join("summary.json");
        fs::write(&summary_path, serde_json::to_string_pretty(&report)?)?;
        println!("nemochonk-golden wrote {}", summary_path.display());
    }
    if let Some(path) = &args.report {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(path, serde_json::to_string_pretty(&report)?)?;
        println!("nemochonk-golden wrote report {}", path.display());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(id: &str, len: usize) -> PromptEntry {
        PromptEntry {
            id: id.to_owned(),
            input_ids: (1..=len as u32).collect(),
        }
    }

    fn valid_base_prompts() -> Vec<PromptEntry> {
        vec![
            entry("p0", 24),
            entry("p1", 32),
            entry("p2", 40),
            entry("p3", 2200),
        ]
    }

    #[test]
    fn prompt_id_validation_rejects_path_traversal_and_unsafe_names() {
        for bad in [
            "",
            ".",
            "..",
            "../escape",
            "../../etc/passwd",
            "/etc/passwd",
            "a/b",
            "a\\b",
            "bad\0id",
            "sub/../x",
        ] {
            assert!(
                validate_prompt_id(bad).is_err(),
                "expected unsafe prompt id {bad:?} to be rejected"
            );
        }
        for good in ["p0", "prompt_01", "math-hard.v2", "case.123"] {
            assert!(
                validate_prompt_id(good).is_ok(),
                "expected safe prompt id {good:?} to be accepted"
            );
        }
    }

    #[test]
    fn load_prompts_rejects_traversal_id_and_empty_tokens() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let bad_id = dir.path().join("bad_id.json");
        fs::write(
            &bad_id,
            r#"{"prompts":[{"id":"../escape","input_ids":[1,2,3,4]}]}"#,
        )?;
        assert!(load_prompts(&bad_id, None).is_err());

        let empty_toks = dir.path().join("empty_toks.json");
        fs::write(&empty_toks, r#"{"prompts":[{"id":"p0","input_ids":[]}]}"#)?;
        assert!(load_prompts(&empty_toks, None).is_err());

        let good = dir.path().join("good.json");
        fs::write(
            &good,
            r#"{"prompts":[{"id":"p0","input_ids":[1,2,3,4]}]}"#,
        )?;
        let loaded = load_prompts(&good, None)?;
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].id, "p0");
        Ok(())
    }

    #[test]
    fn spec_lossless_suite_rejects_short_prompts_and_short_mixed_width_without_panicking() {
        // Prompt shorter than 4 tokens must return clean Err, never panic when slicing.
        let short_p2 = vec![entry("p0", 24), entry("p1", 32), entry("p2", 3), entry("p3", 2200)];
        assert!(prepare_spec_lossless_suite(&short_p2, 3, 16, 2048).is_err());

        let one_tok = vec![entry("p0", 1), entry("p1", 32), entry("p2", 40), entry("p3", 2200)];
        assert!(prepare_spec_lossless_suite(&one_tok, 3, 16, 2048).is_err());

        // Mixed-width C=2 requires p0 >= 12 and p1 >= 9.
        let short_p0 = vec![entry("p0", 11), entry("p1", 32), entry("p2", 40), entry("p3", 2200)];
        assert!(prepare_spec_lossless_suite(&short_p0, 3, 16, 2048).is_err());

        let short_p1 = vec![entry("p0", 12), entry("p1", 8), entry("p2", 40), entry("p3", 2200)];
        assert!(prepare_spec_lossless_suite(&short_p1, 3, 16, 2048).is_err());

        // Boundary minimum lengths (p0=12, p1=9, p2=4, p3=2049) succeed with bounded slices!
        let min_valid = vec![entry("p0", 12), entry("p1", 9), entry("p2", 4), entry("p3", 2049)];
        let suite = prepare_spec_lossless_suite(&min_valid, 3, 16, 2048).unwrap();
        assert_eq!(suite.prompts.len(), 10);
        assert_eq!(suite.split0, 8);
        assert_eq!(suite.split1, 8);
        assert_eq!(suite.prompts[4].input_ids.len(), 12); // slice_p0_17 bounded to p0's 12
        assert_eq!(suite.prompts[5].input_ids.len(), 9);  // slice_p1_33 bounded to p1's 9
        assert_eq!(suite.prompts[6].input_ids.len(), 4);  // slice_p2_29 bounded to p2's 4
        assert_eq!(suite.prompts[9].input_ids.len(), 2049); // slice_p3_2100_sparse > 2048
    }

    #[test]
    fn spec_lossless_qualification_rejects_reduced_prompts_short_sparse_and_non_depth3_mtp() {
        // Filtering to 1 long prompt produces only 7 cases (< 10) -> rejected.
        let filtered_one = vec![entry("p3", 2200)];
        assert!(prepare_spec_lossless_suite(&filtered_one, 3, 16, 2048).is_err());

        // 4 prompts with none > 2048 must NOT silently shorten sparse-DSA case -> rejected.
        let no_sparse = vec![entry("p0", 24), entry("p1", 32), entry("p2", 40), entry("p3", 2048)];
        assert!(prepare_spec_lossless_suite(&no_sparse, 3, 16, 2048).is_err());

        // Non-depth-3 MTP (0, 1, 2) must be rejected for qualification.
        let valid = valid_base_prompts();
        for bad_depth in [0usize, 1, 2] {
            assert!(
                prepare_spec_lossless_suite(&valid, bad_depth, 16, 2048).is_err(),
                "expected mtp_depth={bad_depth} to be rejected for qualification"
            );
        }

        // Full 4-prompt set with >2048 prompt and depth=3 produces 10 valid qualification cases.
        let suite = prepare_spec_lossless_suite(&valid, 3, 16, 2048).unwrap();
        assert_eq!(suite.prompts.len(), 10);
        assert!(suite.prompts.iter().any(|p| p.input_ids.len() > 2048));
        assert_eq!(suite.prompts[9].id, "slice_p3_2100_sparse");
        assert_eq!(suite.prompts[9].input_ids.len(), 2100);
    }
}
