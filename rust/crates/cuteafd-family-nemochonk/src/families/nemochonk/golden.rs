//! `nemochonk-golden`: live hardware qualification runner for NemoChonk.
//!
//! Mounts the exact serving runtime (`startup::with_runtime`) and verifies:
//! - `--check-memory`: exact memory reconciliation (`other_bytes == 0`, `untagged == 0`)
//! - `--prompts-json` + `--dump-dir`: greedy & optional teacher-forced generated-row FP32 logits
//!   (plus optional `--bisect-layers` per-block wide residual dumps for M0-GPU parity bisection)
//! - `--spec-lossless`: 10/10 bitwise `spec == decode` invariance (tokens AND `f32::to_bits()`
//!   logits) with native `depth=3` MoE MTP + mixed-width `C=2` batch bitwise invariance
//! - `--cache-exact`: exact prefix-cache restore (aligned, unaligned partial-page `copy_rows`,
//!   `T > 2048` active sparse DSA, markless `len=0`, AND forced `0, 1, 2, 3` accepted draft
//!   tokens / `1..=4` kept rows in `gdp_commit`) with SHA-256 device state equality (GDP, trunk
//!   DSA, and active MTP draft KV/indexer logical rows + pending sidecar) + bitwise continuation
//!   and draft logits.
use super::{
    execution::NemoChonkExecution,
    mtp::{Catchup, Propose},
    prefix::{NemoChonkPrefix, Placement},
    scheduler::{self, Execution as _, Kept, NemoChonkDraft},
    serve::{self, ServeArgs},
    startup,
};
use crate::shared::{
    experts::cache::{Boundary, OnlineCacheTelemetry, Ruled},
    golden_identity::{
        self,
        map_lossless::{self, map_lossless, most_likely, Drafting},
        Part, Route, Rows, Runner, Tier,
    },
    prefill_packing::PackingMode,
    prefix::HostCopyEngine,
    qwen::scheduler::{Backend, PrefillSeq},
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
/// Minimum `--spec-steps` so round 1 exercises full `depth == DRAFTS` MTP proposal:
/// prefill consumes 1 token, leaving `steps - 1` tokens, and `depth = min(DRAFTS, remaining - 1)`
/// reaches `DRAFTS` iff `steps >= DRAFTS + 2` (`5` for `DRAFTS = 3`).
const SPEC_MIN_QUALIFICATION_STEPS: usize = SPEC_QUALIFICATION_MTP_DEPTH + 2;
/// Sequences per verify step in `--map-lossless`: with depth 3, up to 16 rows.
const MAP_LOSSLESS_BATCH: usize = 4;
const MTP_DRAFT_STATE_KEYS: [&str; 4] = [
    "mtp_draft_frontier",
    "mtp_draft_kv",
    "mtp_draft_indexer",
    "mtp_draft_pending_sidecar",
];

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
    /// Number of generated tokens per prompt in `--spec-lossless` (default 16; min DRAFTS+2=5).
    #[arg(long, default_value_t = 16)]
    pub spec_steps: usize,
    /// Prove per-step losslessness on a moving expert map (`EXPERT_SWAP_BOUNDARY=on`, #1520) via
    /// the shared `map_lossless` driver: every prompt runs alone and in groups, pinning the map per
    /// round while swaps commit between rounds. Uses `--spec-steps`.
    #[arg(long)]
    pub map_lossless: bool,
    /// Prove that a prefill split between card and Sparks (`EXPERT_PREFILL_ON_CARD=all`, `EXPERT_SWAP_BOUNDARY=on`) depends
    /// on nothing but the expert map: one map per call, and equal bits for every repetition on one map, also with
    /// transfers of other experts pending and copies into free slots started right before the call. It does not show that
    /// such a copy still ran on the card beside the prefill. Prints the map before and after every prefill.
    #[arg(long)]
    pub map_prefill: bool,
    /// Prove byte-identical prefix-cache restore (incl. unaligned, `T > 2048`, markless, and forced 0..=3 accepts).
    #[arg(long)]
    pub cache_exact: bool,
    /// Prove segmented packed prefill correctness vs singleton prefill (mixed short/medium/sparse `>2048`,
    /// prefix-hit continuations, shared-prefix double-hit, 1-token boundary, multi-wave straddling,
    /// exact prefix-cache capture after packed prefill, and `PREFILL_PACKING=exact` fail-closed + bitwise check).
    #[arg(long)]
    pub packed_check: bool,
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
    max_depth_exercised: usize,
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
    spec_steps: usize,
    prompts_passed: usize,
    prompts_total: usize,
    sparse_dsa_covered: bool,
    total_drafted: usize,
    total_accepted: usize,
    overall_accept_rate: f64,
    overall_tokens_per_round: f64,
    graph_equals_eager_bitwise: bool,
    batched_c2_bitwise_equal: bool,
    prompts: Vec<SpecPromptReport>,
}

#[derive(Debug, Serialize)]
struct CacheCaseReport {
    name: String,
    prefix_len: usize,
    resumed_len: usize,
    state_sha256_match: bool,
    draft_state_sha256_match: Option<bool>,
    continuation_logits_bitwise_match: bool,
    mtp_drafts_match: Option<bool>,
    mtp_draft_logits_bitwise_match: Option<bool>,
}

#[derive(Debug, Serialize)]
struct CacheExactReport {
    cases: Vec<CacheCaseReport>,
    all_passed: bool,
}

#[derive(Debug, Clone, Serialize)]
struct LogitCompare {
    top1_ref: u32,
    top1_test: u32,
    top1_match: bool,
    cosine: f64,
    max_abs: f32,
    kl_nats: f64,
    bitwise_equal: bool,
}

#[derive(Debug, Serialize)]
struct PackedMemberReport {
    label: String,
    start: usize,
    chunk_len: usize,
    total_len: usize,
    prefill_logits: LogitCompare,
    decode1_logits: LogitCompare,
    mtp_tokens_match: Option<bool>,
    mtp_min_cosine: Option<f64>,
    mtp_max_abs: Option<f32>,
}

#[derive(Debug, Serialize)]
struct PackedCaseReport {
    name: String,
    total_rows: usize,
    unit_rows: usize,
    waves: usize,
    members: Vec<PackedMemberReport>,
    prefix_capture_exact: Option<bool>,
    passed: bool,
}

#[derive(Debug, Serialize)]
struct PackedCheckReport {
    mode: String,
    exact_refused_packed: Option<bool>,
    cases: Vec<PackedCaseReport>,
    all_passed: bool,
}

#[derive(Debug, Serialize)]
struct MemoryReportSummary {
    usage_checked: bool,
    devices: serde_json::Value,
}

#[derive(Debug, Serialize)]
struct GoldenReport {
    ranks: usize,
    onboard_layers: usize,
    core_view: String,
    core_mode: String,
    dsa_kv: String,
    draft_kv: String,
    mtp_depth: usize,
    decode_graphs: bool,
    graph_replayed: u64,
    graph_cache: serde_json::Value,
    context: usize,
    prefill_packing: String,
    memory: MemoryReportSummary,
    prompts: Vec<PromptResult>,
    spec_lossless: Option<SpecLosslessReport>,
    map_lossless: Option<golden_identity::Report>,
    map_prefill: Option<MapPrefillReport>,
    cache_exact: Option<CacheExactReport>,
    packed_check: Option<PackedCheckReport>,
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

fn compare_logits(reference: &[f32], test: &[f32]) -> Result<LogitCompare> {
    ensure!(
        !reference.is_empty() && reference.len() == test.len(),
        "logits length mismatch: ref={} vs test={}",
        reference.len(),
        test.len()
    );
    let (top1_ref, max_ref_f32) = argmax_f32(reference)?;
    let (top1_test, max_test_f32) = argmax_f32(test)?;
    let max_ref = f64::from(max_ref_f32);
    let max_test = f64::from(max_test_f32);
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut max_abs = 0.0f32;
    let mut sum_exp_ref = 0.0f64;
    let mut sum_exp_test = 0.0f64;
    let mut bitwise_equal = true;
    for (&a, &b) in reference.iter().zip(test) {
        if a.to_bits() != b.to_bits() {
            bitwise_equal = false;
        }
        let af = f64::from(a);
        let bf = f64::from(b);
        dot += af * bf;
        na += af * af;
        nb += bf * bf;
        max_abs = max_abs.max((a - b).abs());
        sum_exp_ref += (af - max_ref).exp();
        sum_exp_test += (bf - max_test).exp();
    }
    let cosine = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        0.0
    };
    let lse_ref = max_ref + sum_exp_ref.ln();
    let lse_test = max_test + sum_exp_test.ln();
    let mut kl_nats = 0.0f64;
    for (&a, &b) in reference.iter().zip(test) {
        let log_p = f64::from(a) - lse_ref;
        let log_q = f64::from(b) - lse_test;
        let p = log_p.exp();
        if p > 0.0 {
            kl_nats += p * (log_p - log_q);
        }
    }
    Ok(LogitCompare {
        top1_ref,
        top1_test,
        top1_match: top1_ref == top1_test,
        cosine,
        max_abs,
        kl_nats: kl_nats.max(0.0),
        bitwise_equal,
    })
}

fn hex_digest(hash: Sha256) -> String {
    let mut out = String::with_capacity(64);
    for b in hash.finalize() {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn proposal_depth(mtp_depth: usize, remaining: usize) -> usize {
    mtp_depth.min(remaining.saturating_sub(1))
}

fn is_spec_lossless_qualified(
    mtp_depth: usize,
    steps: usize,
    sparse_topk: usize,
    prompt_reports: &[SpecPromptReport],
) -> bool {
    let passed = prompt_reports
        .iter()
        .filter(|r| r.bitwise_tokens_equal && r.bitwise_logits_equal)
        .count();
    let sparse_dsa_covered = prompt_reports.iter().any(|r| r.prompt_len > sparse_topk);
    let full_depth_covered = !prompt_reports.is_empty()
        && prompt_reports.iter().all(|r| {
            r.steps >= SPEC_MIN_QUALIFICATION_STEPS
                && r.max_depth_exercised == SPEC_QUALIFICATION_MTP_DEPTH
                && r.drafted >= SPEC_QUALIFICATION_MTP_DEPTH
        });
    mtp_depth == SPEC_QUALIFICATION_MTP_DEPTH
        && steps >= SPEC_MIN_QUALIFICATION_STEPS
        && full_depth_covered
        && passed == prompt_reports.len()
        && prompt_reports.len() >= SPEC_QUALIFICATION_CASES
        && sparse_dsa_covered
}

/// Exact logical span of valid canonical NextN draft state for a committed target frontier `F`:
/// - `written_rows = F.saturating_sub(1)` rows (`0..F-1`) hold canonical KV + planar FP8 indexer
///   records across `record_pages`.
/// - When `F > 0`, row `F - 1` is pending: its KV/indexer row is unwritten, and its final-normed
///   target hidden lives in `sidecar(draft_pages[(F - 1) / PAGE_ROWS])`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct DraftLogicalPlan {
    frontier: usize,
    written_rows: usize,
    record_pages: Vec<(usize, usize)>,
    pending_sidecar_page: Option<usize>,
}

fn draft_logical_plan(
    frontier: usize,
    draft_pages: &[i32],
    pool_pages: usize,
) -> Result<DraftLogicalPlan> {
    let expected_pages = frontier.div_ceil(PAGE_ROWS);
    ensure!(
        draft_pages.len() == expected_pages,
        "MTP committed page table length {} != expected {expected_pages} for frontier {frontier}",
        draft_pages.len()
    );
    let mut validated = Vec::with_capacity(draft_pages.len());
    for (idx, &raw) in draft_pages.iter().enumerate() {
        let page = usize::try_from(raw)
            .with_context(|| format!("MTP draft page[{idx}]={raw} is negative"))?;
        ensure!(
            page < pool_pages,
            "MTP draft page[{idx}]={page} outside pool of {pool_pages} pages"
        );
        validated.push(page);
    }
    let written_rows = frontier.saturating_sub(1);
    let used_record_pages = written_rows.div_ceil(PAGE_ROWS);
    let mut record_pages = Vec::with_capacity(used_record_pages);
    for (page_idx, &page) in validated[..used_record_pages].iter().enumerate() {
        record_pages.push((page, page_rows(written_rows, page_idx)));
    }
    let pending_sidecar_page = if frontier > 0 {
        Some(validated[(frontier - 1) / PAGE_ROWS])
    } else {
        None
    };
    Ok(DraftLogicalPlan {
        frontier,
        written_rows,
        record_pages,
        pending_sidecar_page,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DraftChunk {
    KvRows { page: usize, rows: usize },
    IndexerRows { page: usize, rows: usize },
    Sidecar { page: usize },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DraftStateDigest {
    frontier: usize,
    kv_sha256: String,
    indexer_sha256: String,
    pending_sidecar_sha256: String,
}

impl DraftStateDigest {
    fn insert_into(&self, digests: &mut BTreeMap<String, String>) {
        digests.insert("mtp_draft_frontier".to_owned(), self.frontier.to_string());
        digests.insert("mtp_draft_kv".to_owned(), self.kv_sha256.clone());
        digests.insert("mtp_draft_indexer".to_owned(), self.indexer_sha256.clone());
        digests.insert(
            "mtp_draft_pending_sidecar".to_owned(),
            self.pending_sidecar_sha256.clone(),
        );
    }
}

fn hash_draft_state(
    frontier: usize,
    draft_pages: &[i32],
    pool_pages: usize,
    mut hash_chunk: impl FnMut(DraftChunk, &mut Sha256) -> Result<()>,
) -> Result<DraftStateDigest> {
    let plan = draft_logical_plan(frontier, draft_pages, pool_pages)?;

    let mut h_kv = Sha256::new();
    h_kv.update((plan.written_rows as u64).to_le_bytes());
    for &(page, rows) in &plan.record_pages {
        hash_chunk(DraftChunk::KvRows { page, rows }, &mut h_kv)?;
    }

    let mut h_idx = Sha256::new();
    h_idx.update((plan.written_rows as u64).to_le_bytes());
    for &(page, rows) in &plan.record_pages {
        hash_chunk(DraftChunk::IndexerRows { page, rows }, &mut h_idx)?;
    }

    let mut h_sc = Sha256::new();
    match plan.pending_sidecar_page {
        Some(page) => {
            h_sc.update(b"some");
            hash_chunk(DraftChunk::Sidecar { page }, &mut h_sc)?;
        }
        None => {
            h_sc.update(b"none");
        }
    }

    Ok(DraftStateDigest {
        frontier: plan.frontier,
        kv_sha256: hex_digest(h_kv),
        indexer_sha256: hex_digest(h_idx),
        pending_sidecar_sha256: hex_digest(h_sc),
    })
}

fn verify_state_digests_equal(
    case_name: &str,
    stage: &str,
    expected_mtp: bool,
    cold: &BTreeMap<String, String>,
    warm: &BTreeMap<String, String>,
) -> Result<Option<bool>> {
    if expected_mtp {
        for key in MTP_DRAFT_STATE_KEYS {
            ensure!(
                cold.contains_key(key) && warm.contains_key(key),
                "{case_name} ({stage}): missing required MTP draft state digest key {key:?}"
            );
        }
    }
    if cold != warm {
        let mut diffs = Vec::new();
        for (k, v_cold) in cold {
            match warm.get(k) {
                Some(v_warm) if v_warm == v_cold => {}
                Some(v_warm) => diffs.push(format!("{k}: cold={v_cold} vs warm={v_warm}")),
                None => diffs.push(format!("{k}: cold={v_cold} vs warm=<missing>")),
            }
        }
        for (k, v_warm) in warm {
            if !cold.contains_key(k) {
                diffs.push(format!("{k}: cold=<missing> vs warm={v_warm}"));
            }
        }
        anyhow::bail!(
            "{case_name} ({stage}): state SHA256 mismatch on {} key(s): {}",
            diffs.len(),
            diffs.join("; ")
        );
    }
    Ok(expected_mtp.then_some(true))
}

#[derive(Debug, Clone)]
struct DraftProposal {
    tokens: Vec<u32>,
    logits: Vec<Vec<f32>>,
}

fn verify_draft_proposals_bitwise(
    case_name: &str,
    expected_depth: usize,
    cold: &DraftProposal,
    warm: &DraftProposal,
) -> Result<()> {
    ensure!(
        expected_depth > 0,
        "{case_name}: expected positive MTP draft depth (got {expected_depth})"
    );
    ensure!(
        cold.tokens.len() == expected_depth && warm.tokens.len() == expected_depth,
        "{case_name}: MTP draft token count mismatch (cold={}, warm={}, expected={expected_depth})",
        cold.tokens.len(),
        warm.tokens.len()
    );
    ensure!(
        cold.logits.len() == expected_depth && warm.logits.len() == expected_depth,
        "{case_name}: MTP draft logit step count mismatch (cold={}, warm={}, expected={expected_depth})",
        cold.logits.len(),
        warm.logits.len()
    );
    for step in 0..expected_depth {
        if let Some((v, x, y)) = logits_bitwise_equal(&cold.logits[step], &warm.logits[step]) {
            anyhow::bail!(
                "{case_name}: restored MTP draft step {step} vocab {v} bitwise logit mismatch: \
                 cold={x} ({:#010x}) vs warm={y} ({:#010x}) (tokens cold={:?} warm={:?})",
                x.to_bits(),
                y.to_bits(),
                cold.tokens,
                warm.tokens
            );
        }
        ensure!(
            cold.tokens[step] == warm.tokens[step],
            "{case_name}: restored MTP draft token mismatch at step {step} ({:?} vs {:?})",
            cold.tokens,
            warm.tokens
        );
    }
    Ok(())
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
        let (family, cache) = adapter.admitted_cache(prefix, lanes)?;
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
        let host = logits.to_host(self.adapter.library())?;
        crate::shared::spark_waves::healthy()?;
        self.adapter.at_expert_boundary(Boundary::Land)?;
        Ok(host)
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
        if !speculative && !eager && self.adapter.shape().kv.dsa.bms_layout().is_some() {
            // The raw golden path bypasses the scheduler's acceptance hook.
            let mut first_row = 0;
            let kept: Vec<_> = sequences.iter().map(|(p, tokens)| {
                let rows = tokens.len();
                let k = Kept { slot: p.slot, first_row, rows, kept: Some(rows) };
                first_row += rows;
                k
            }).collect();
            self.adapter.accept_raw(&kept, &[])?;
        }
        // As the scheduler does behind a step whose rows all stay.
        if !speculative {
            self.adapter.at_expert_boundary(Boundary::Tick)?;
        }
        let flat = logits.to_host(self.adapter.library())?;
        crate::shared::spark_waves::healthy()?;
        Ok(flat.chunks_exact(logits.vocab).map(<[f32]>::to_vec).collect())
    }

    fn read_hash(&mut self, buf: CuteafdDeviceBuffer, hash: &mut Sha256) -> Result<()> {
        self.scratch.resize(buf.bytes, 0);
        let device = crate::shared::memory::device::Device {
            library: self.adapter.library(),
            id: buf.device_id,
        };
        let scratch = &mut self.scratch;
        device.run(|| device.library.copy_d2h_quiescent(scratch, buf))?;
        hash.update(&self.scratch);
        Ok(())
    }

    fn propose_with_logits(
        &mut self,
        p: &Placement,
        anchor: u32,
        depth: usize,
    ) -> Result<DraftProposal> {
        let lib = self.adapter.library();
        let mut logits = Vec::with_capacity(depth);
        let chains = self.adapter.propose_raw(
            &[Propose {
                slot: p.slot,
                frontier: p.len,
                anchor,
                depth,
            }],
            &mut |dev_logits, _| {
                ensure!(
                    dev_logits.rows == 1,
                    "expected 1 draft logit row per single-sequence MTP step (got {})",
                    dev_logits.rows
                );
                let host = dev_logits.to_host(lib)?;
                crate::shared::spark_waves::healthy()?;
                ensure!(
                    host.len() == dev_logits.vocab,
                    "unexpected MTP draft logits length {} != vocab {}",
                    host.len(),
                    dev_logits.vocab
                );
                let (tok, _) = argmax_f32(&host)?;
                logits.push(host);
                Ok(vec![tok])
            },
        )?;
        ensure!(
            chains.len() == 1 && chains[0].len() == depth && logits.len() == depth,
            "MTP proposal length mismatch: chains={:?}, logits_steps={}, expected depth={depth}",
            chains.iter().map(Vec::len).collect::<Vec<_>>(),
            logits.len()
        );
        Ok(DraftProposal {
            tokens: chains.into_iter().next().unwrap(),
            logits,
        })
    }

    /// SHA-256 over ALL GDP `(S, conv)` buffers and ALL trunk DSA KV + planar FP8 indexer pages
    /// across EVERY coordinator rank (`0..ranks`) for `p` up to `p.len`, AND (when native MTP is
    /// active on `head_rank`) all canonical logical draft KV rows (`0..p.len-1`), planar FP8 draft
    /// indexer rows (`0..p.len-1`), draft frontier, and the pending-hidden sidecar (`(p.len-1)/64`).
    /// The digests of [`Self::trunk_state_digest`] and of the drafter's state.
    fn state_digest(&mut self, p: &Placement) -> Result<BTreeMap<String, String>> {
        let mut digests = self.trunk_state_digest(p)?;
        if let Some(mtp) = self.adapter.owners().mtp.clone() {
            let (draft_frontier, draft_pages) = {
                let table = mtp.table();
                (table.frontier(p.slot)?, table.committed_pages(p.slot)?)
            };
            ensure!(
                draft_frontier == p.len,
                "MTP draft frontier {draft_frontier} != placement len {} for slot {}",
                p.len,
                p.slot
            );
            let draft_digest = hash_draft_state(
                draft_frontier,
                &draft_pages,
                mtp.pages(),
                |chunk, hash| match chunk {
                    DraftChunk::KvRows { page, rows } => {
                        let view = mtp.kv_page_rows(page, rows)?;
                        self.read_hash(view, hash)
                    }
                    DraftChunk::IndexerRows { page, rows } => {
                        for view in mtp.indexer_page_rows(page, rows)? {
                            self.read_hash(view, hash)?;
                        }
                        Ok(())
                    }
                    DraftChunk::Sidecar { page } => {
                        let view = mtp.sidecar(page)?;
                        self.read_hash(view, hash)
                    }
                },
            )?;
            draft_digest.insert_into(&mut digests);
        }
        Ok(digests)
    }

    /// Digests of the GDP state and attention KV of `p`, after every stream has drained.
    fn trunk_state_digest(&mut self, p: &Placement) -> Result<BTreeMap<String, String>> {
        self.family
            .drain()
            .map_err(anyhow::Error::from_boxed)?;
        let gdps = self.adapter.owners().gdp.clone();
        let dsas = self.adapter.owners().dsa.clone();
        let mtp = self.adapter.owners().mtp.clone();
        for gdp in &gdps {
            gdp.stream.drain()?;
            for reader in gdp.readers() {
                reader.drain()?;
            }
        }
        if let Some(mtp) = &mtp {
            mtp.stream().drain()?;
        }
        crate::shared::spark_waves::healthy()?;

        let mut digests = BTreeMap::new();
        let gdp_blocks = self.adapter.config().gdp_blocks();
        let used_pages = p.len.div_ceil(PAGE_ROWS);
        for (rank, (gdp, dsa)) in gdps.iter().zip(&dsas).enumerate() {
            for &block in &gdp_blocks {
                let [state_buf, conv_buf] = gdp.slot(block, p.slot)?;
                let mut h_s = Sha256::new();
                self.read_hash(state_buf, &mut h_s)?;
                digests.insert(format!("r{rank}_gdp_b{block:02}_state"), hex_digest(h_s));

                let mut h_c = Sha256::new();
                self.read_hash(conv_buf, &mut h_c)?;
                digests.insert(format!("r{rank}_gdp_b{block:02}_conv"), hex_digest(h_c));
            }

            let mut h_dsa = Sha256::new();
            for (page_idx, &page) in p.pages[..used_pages].iter().enumerate() {
                let rows = page_rows(p.len, page_idx);
                for view in dsa.page_copy_views(page as usize, rows)? {
                    self.read_hash(view, &mut h_dsa)?;
                }
            }
            digests.insert(format!("r{rank}_dsa_kv_and_indexer"), hex_digest(h_dsa));
            if self.adapter.shape().kv.dsa.bms_layout().is_some() {
                let open = dsa.open.as_ref().context("BMS digest missing open pages")?;
                // Only committed BF16 rows survive a mark. Cold staging can still contain
                // prior-page data where the restored slot has a canonical zero tail.
                let mut hash = Sha256::new();
                let live = (p.len % PAGE_ROWS) * open.layout.channels * 2;
                if live > 0 {
                    let slot = open.slot(p.slot)?;
                    let stride = open.layout.layer_bytes()?;
                    for layer in 0..open.layout.layers {
                        self.read_hash(crate::shared::prefix::view(slot, layer * stride, live)?, &mut hash)?;
                    }
                }
                digests.insert(format!("r{rank}_dsa_open"), hex_digest(hash));
            }
        }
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

fn map_draft_room(mtp: usize, bms: bool, len: usize) -> usize {
    if bms {
        mtp.min(PAGE_ROWS - len % PAGE_ROWS - 1)
    } else {
        mtp
    }
}

impl Runner for Harness<'_, '_, '_> {
    type Sequence = Placement;

    fn open(&mut self, slot: usize, capacity: usize) -> Result<Placement> {
        self.open_cold(slot, capacity)
    }

    fn prefill(&mut self, _: &mut Placement, _: &[u32], _: usize, _: usize) -> Result<Rows> {
        anyhow::bail!("NemoChonk --map-lossless uses prefill_drafting")
    }

    fn step(&mut self, s: &mut [(&mut Placement, &[u32])], route: Route) -> Result<Rows> {
        self.decode_host(s, false, route == Route::Eager)
    }

    fn replayed(&self) -> u64 {
        self.adapter.replayed()
    }

    fn state(&mut self, s: &Placement) -> Result<Vec<Part>> {
        Ok(self
            .trunk_state_digest(s)?
            .into_iter()
            .map(|(name, sha256)| Part { name, sha256 })
            .collect())
    }

    fn retain_on(&mut self, _: Tier) -> Result<()> {
        anyhow::bail!("NemoChonk --map-lossless uses no snapshots")
    }

    fn retain(&mut self, _: &Placement, _: &[u32], _: &[f32]) -> Result<()> {
        anyhow::bail!("NemoChonk --map-lossless uses no snapshots")
    }

    fn restore(&mut self, _: usize, _: &[u32], _: usize) -> Result<(Placement, usize, Option<Vec<f32>>)> {
        anyhow::bail!("NemoChonk --map-lossless uses no snapshots")
    }

    fn close(&mut self, s: Placement) -> Result<()> {
        Harness::close(self, s)
    }
}

impl Drafting for Harness<'_, '_, '_> {
    type Draft = Option<u32>;

    fn prefill_drafting(
        &mut self,
        s: &mut Placement,
        draft: &mut Option<u32>,
        prompt: &[u32],
    ) -> Result<Vec<f32>> {
        let last = self.prefill_last_host(s, prompt)?;
        *draft = Some(most_likely(&last)?);
        Ok(last)
    }

    fn draft_room(&self, s: &Placement) -> Result<usize> {
        Ok(map_draft_room(
            self.adapter.shape().mtp,
            self.adapter.bms_pages(),
            s.len,
        ))
    }

    fn draft(
        &mut self,
        s: &mut [(&Placement, &mut Option<u32>, usize)],
    ) -> Result<Vec<Vec<u32>>> {
        let proposals: Vec<Propose> = s
            .iter()
            .filter(|(_, _, depth)| *depth > 0)
            .map(|(p, anchor, depth)| {
                Ok(Propose {
                    slot: p.slot,
                    frontier: p.len,
                    anchor: anchor.context("NemoChonk MTP chain without anchor")?,
                    depth: *depth,
                })
            })
            .collect::<Result<_>>()?;
        let mut chains = if proposals.is_empty() {
            Vec::new()
        } else {
            self.adapter.propose_device_raw(&proposals)?
        }
        .into_iter();
        s.iter()
            .map(|(_, _, depth)| {
                if *depth > 0 {
                    chains.next().context("missing MTP chain")
                } else {
                    Ok(Vec::new())
                }
            })
            .collect()
    }

    fn verify(&mut self, s: &mut [(&mut Placement, &[u32])]) -> Result<Rows> {
        self.adapter.at_expert_boundary(Boundary::Pump)?;
        self.adapter.execution().borrow_mut().online_experts()?.map_verify(s.len());
        self.decode_host(s, true, false)
    }

    fn commit_kept(
        &mut self,
        s: &mut [map_lossless::Kept<'_, Placement, Option<u32>>],
    ) -> Result<()> {
        let (mut kept, mut catchups) = (Vec::with_capacity(s.len()), Vec::with_capacity(s.len()));
        let mut first_row = 0;
        for item in s.iter() {
            kept.push(Kept {
                slot: item.sequence.slot,
                first_row,
                rows: item.rows.len(),
                kept: Some(item.keep),
            });
            catchups.push(Catchup {
                slot: item.sequence.slot,
                start: item.sequence.len,
                tokens: item.rows[..item.keep].to_vec(),
                first: first_row,
            });
            first_row += item.rows.len();
        }
        self.adapter.accept_raw(&kept, &catchups)?;
        self.adapter.at_expert_boundary(Boundary::Tick)?;
        for item in s.iter_mut() {
            item.sequence.len += item.keep;
            *item.draft = Some(item.next);
        }
        Ok(())
    }

    fn hold_map(&mut self, hold: bool) -> Result<()> {
        if hold {
            return self.adapter.at_expert_boundary(Boundary::Hold).map(drop);
        }
        self.adapter.release_expert_map();
        Ok(())
    }

    fn ask_share(&mut self, turn: usize) -> Result<()> {
        map_lossless::ask_share(self.adapter.execution().borrow_mut().online_experts()?, turn)
    }

    fn take_share(&mut self) -> Result<OnlineCacheTelemetry> {
        self.adapter.execution().borrow_mut().online_experts()?.take_decode_sets()
    }

    fn rule(&mut self, start: bool) -> Result<Ruled> {
        map_lossless::rule(self.adapter.execution().borrow_mut().online_experts()?, start)
    }

    fn swaps(&mut self, commit: bool) -> Result<OnlineCacheTelemetry> {
        if commit {
            self.adapter.tick_experts()?
        } else {
            self.adapter.execution().borrow().online_expert_telemetry()
        }
        .context("--map-lossless: this start has no online expert swaps")
    }
}

/// Every verify step against serial decode on the same expert map while real swaps commit between the
/// steps, via the shared [`map_lossless`] driver (which judges single and grouped runs separately).
fn run_map_lossless(
    harness: &mut Harness<'_, '_, '_>,
    base_prompts: &[PromptEntry],
    steps: usize,
) -> Result<golden_identity::Report> {
    let mtp_depth = harness.adapter.shape().mtp;
    let topk = harness.adapter.config().dsa.topk;
    run_map_lossless_with(harness, base_prompts, mtp_depth, steps, topk)
}

fn run_map_lossless_with<R: Drafting>(
    runner: &mut R,
    base_prompts: &[PromptEntry],
    mtp_depth: usize,
    steps: usize,
    sparse_topk: usize,
) -> Result<golden_identity::Report> {
    let prompts: Vec<Vec<u32>> =
        prepare_spec_lossless_suite(base_prompts, mtp_depth, steps, sparse_topk)?
            .prompts
            .into_iter()
            .map(|p| p.input_ids)
            .collect();
    let mut report = golden_identity::Report::new("nemochonk-golden");
    map_lossless(runner, &prompts, steps - 1, MAP_LOSSLESS_BATCH, &mut report)?;
    report.verdict()?;
    Ok(report)
}

/// Repetitions on one held map in `--map-prefill`.
const MAP_PREFILL_REPEATS: usize = 20;

/// One prefill of `--map-prefill`. `map` digests the tables on the card that it used.
#[derive(Debug, Clone, Serialize)]
struct MapPrefill {
    phase: &'static str,
    prompt: String,
    epochs: [u64; 2],
    committed: [u64; 2],
    in_flight: [usize; 2],
    ready: [usize; 2],
    /// Copies into slots started right before the prefill. They may have ended before its work began on the card.
    writes: u64,
    map: String,
    logits: String,
    /// All trunk state after the prefill.
    state: String,
}

#[derive(Debug, Clone, Default, Serialize)]
struct MapPrefillReport {
    prefills: Vec<MapPrefill>,
    /// Pairs of the same prompt: on one map, those with other bits among them, on two maps, those with other bits.
    same_map: usize,
    same_map_different: usize,
    other_map: usize,
    other_map_different: usize,
    /// Prefills on a held map that began, and that ended, with experts being pulled or written into their slots.
    held_in_flight: [usize; 2],
    /// Prefills on a held map with copies into slots started right before them.
    held_after_writes: usize,
}

/// `--map-prefill`: free running as in `--map-lossless` before the map was held, then held with every transfer done,
/// then held with transfers pending and copies into free slots started right before the prefill.
fn run_map_prefill(harness: &mut Harness<'_, '_, '_>, prompts: &[PromptEntry]) -> Result<MapPrefillReport> {
    fn digest(maps: &BTreeMap<usize, String>) -> String {
        let mut hash = Sha256::new();
        maps.iter().for_each(|(layer, map)| hash.update(format!("{layer}:{map};")));
        hex_digest(hash)[..16].to_owned()
    }
    fn map(harness: &Harness<'_, '_, '_>, card: bool) -> Result<crate::shared::experts::cache::ExpertMapState> {
        harness.adapter.execution().borrow_mut().expert_map_state(card)?.context("--map-prefill: no online expert swaps")
    }
    // Decode is what asks for experts, so some of it between the prefills keeps swaps coming.
    fn stir(harness: &mut Harness<'_, '_, '_>, prompt: &PromptEntry, rows: usize) -> Result<()> {
        let mut p = harness.open_cold(1, prompt.input_ids.len() + rows + PAGE_ROWS)?;
        let mut token = argmax_f32(&harness.prefill_last_host(&mut p, &prompt.input_ids)?)?.0;
        for _ in 0..rows {
            token = argmax_f32(&harness.decode_host(&mut [(&mut p, &[token])], false, false)?[0])?.0;
        }
        harness.close(p)
    }
    fn prefill(
        harness: &mut Harness<'_, '_, '_>,
        phase: &'static str,
        prompt: &PromptEntry,
        settled: bool,
    ) -> Result<MapPrefill> {
        let mut p = harness.open_cold(0, prompt.input_ids.len() + PAGE_ROWS)?;
        let (before, writes) = if settled {
            // Do not restart pulls or count already completed writes as overlap.
            (settle(harness)?, 0)
        } else {
            // Copies start here without waiting. Whether they overlap the prefill is not measured.
            let previous = map(harness, false)?.writes;
            harness.adapter.at_expert_boundary(Boundary::Pump)?;
            let before = map(harness, false)?;
            let writes = before.writes - previous;
            (before, writes)
        };
        let row = harness.prefill_last_host(&mut p, &prompt.input_ids)?;
        let after = map(harness, true)?;
        ensure!(
            after.steps == before.steps + 1 && after.card == before.host,
            "map-prefill {}: {} steps instead of one, or other tables than the map it began with",
            prompt.id,
            after.steps - before.steps
        );
        let mut logits = Sha256::new();
        row.iter().for_each(|value| logits.update(value.to_le_bytes()));
        let mut state = Sha256::new();
        for (name, value) in harness.trunk_state_digest(&p)? {
            state.update(format!("{name}={value};"));
        }
        harness.close(p)?;
        let seen = MapPrefill {
            phase,
            prompt: prompt.id.clone(),
            epochs: [before.epoch, after.epoch],
            committed: [before.committed, after.committed],
            in_flight: [before.in_flight, after.in_flight],
            ready: [before.ready, after.ready],
            writes,
            map: digest(&after.card),
            logits: hex_digest(logits)[..16].to_owned(),
            state: hex_digest(state)[..16].to_owned(),
        };
        println!("nemochonk-golden map-prefill {}", serde_json::to_string(&seen)?);
        Ok(seen)
    }
    fn settle(harness: &mut Harness<'_, '_, '_>) -> Result<crate::shared::experts::cache::ExpertMapState> {
        let end = std::time::Instant::now() + std::time::Duration::from_secs(30);
        loop {
            // A regular pump can replace each finished or failed pull with a new order,
            // so the number in flight may never reach zero even while tickets retire.
            harness.adapter.land_held_transfers()?;
            let state = map(harness, false)?;
            if state.in_flight == 0 {
                return Ok(state);
            }
            ensure!(std::time::Instant::now() < end, "map-prefill: experts still in flight after 30 s");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    let mut report = MapPrefillReport::default();
    for (i, prompt) in prompts.iter().enumerate() {
        stir(harness, &prompts[(i + 1) % prompts.len()], 24)?;
        for _ in 0..3 {
            report.prefills.push(prefill(harness, "free", prompt, false)?);
        }
    }
    for (i, prompt) in prompts.iter().enumerate() {
        stir(harness, &prompts[(i + 1) % prompts.len()], 24)?;
        harness.adapter.at_expert_boundary(Boundary::Hold)?;
        for _ in 0..MAP_PREFILL_REPEATS {
            report.prefills.push(prefill(harness, "held, settled", prompt, true)?);
        }
        harness.adapter.release_expert_map();
        harness.adapter.tick_experts()?;
    }
    // Every round has its own map: some prefills while experts arrive, then one more after the last arrival.
    for round in 0..10 * MAP_PREFILL_REPEATS {
        if report.held_in_flight[0] >= 2 * MAP_PREFILL_REPEATS && report.held_after_writes >= MAP_PREFILL_REPEATS {
            break;
        }
        stir(harness, &prompts[(round + 1) % prompts.len()], 6)?;
        harness.adapter.at_expert_boundary(Boundary::Hold)?;
        for repeat in 0..4 {
            let seen = prefill(harness, "held, in flight", &prompts[round % prompts.len()], repeat == 3)?;
            for (count, in_flight) in report.held_in_flight.iter_mut().zip(seen.in_flight) {
                *count += usize::from(in_flight > 0);
            }
            report.held_after_writes += usize::from(seen.writes > 0);
            report.prefills.push(seen);
        }
        harness.adapter.release_expert_map();
        harness.adapter.tick_experts()?;
    }

    for (i, a) in report.prefills.iter().enumerate() {
        for b in report.prefills[i + 1..].iter().filter(|b| b.prompt == a.prompt) {
            let different = usize::from((&a.logits, &a.state) != (&b.logits, &b.state));
            let (pairs, others) = if a.map == b.map {
                (&mut report.same_map, &mut report.same_map_different)
            } else {
                (&mut report.other_map, &mut report.other_map_different)
            };
            *pairs += 1;
            *others += different;
        }
        ensure!(
            a.phase == "free" || a.epochs[0] == a.epochs[1],
            "map-prefill {}: the held map moved from {} to {}",
            a.prompt,
            a.epochs[0],
            a.epochs[1]
        );
    }
    let summary = format!(
        "{} prefills; pairs on one map: {}, other bits in {}; pairs on two maps: {}, other bits in {}; held map with experts in flight at the start of {} and the end of {} prefills, copies into slots started right before {} (not proof that they overlapped)",
        report.prefills.len(),
        report.same_map,
        report.same_map_different,
        report.other_map,
        report.other_map_different,
        report.held_in_flight[0],
        report.held_in_flight[1],
        report.held_after_writes
    );
    ensure!(report.same_map_different == 0, "MAP-PREFILL MISMATCH on one and the same map: {summary}");
    ensure!(
        report.other_map_different > 0 && report.held_in_flight[0] >= MAP_PREFILL_REPEATS
            && report.held_after_writes >= MAP_PREFILL_REPEATS,
        "--map-prefill proves nothing: {summary}"
    );
    println!("nemochonk-golden map-prefill [PASS]: {summary}");
    Ok(report)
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
    ensure!(
        steps >= SPEC_MIN_QUALIFICATION_STEPS,
        "--spec-steps must be >= {SPEC_MIN_QUALIFICATION_STEPS} (DRAFTS + 2) so round 1 exercises full depth={SPEC_QUALIFICATION_MTP_DEPTH} MTP proposal (got {steps})"
    );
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
    // golden-run compares this receipt across prefill wave counts, alongside
    // the full generation / MTP logits. Capture the state before any proposal.
    let mut frontiers = BTreeMap::new();
    let mut results = Vec::with_capacity(prompts.len());
    for entry in prompts {
        let capacity = entry.input_ids.len() + max_new_tokens + PAGE_ROWS;
        let mut p = harness.open_cold(0, capacity)?;
        let pos0 = harness.prefill_last_host(&mut p, &entry.input_ids)?;
        if dump_dir.is_some() {
            let mut state = harness.state_digest(&p)?;
            let mut hash = Sha256::new();
            for value in &pos0 {
                hash.update(value.to_le_bytes());
            }
            state.insert("prefill_logits".into(), hex_digest(hash));
            ensure!(
                frontiers.insert(&entry.id, state).is_none(),
                "duplicate dump prompt id {:?}",
                entry.id
            );
        }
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
                crate::shared::spark_waves::healthy()?;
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
            // Verify zero-host-round-trip device-side MTP(3) matches host FP32 argmax 100% bitwise!
            let device_chains = harness.adapter.propose_device_raw(&prop)?;
            ensure!(
                device_chains.len() == 1 && device_chains[0] == mtp_draft_ids,
                "prompt {}: device-side MTP draft tokens {:?} differ from host FP32 argmax {:?}",
                entry.id,
                device_chains.first(),
                mtp_draft_ids
            );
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
            let rows = harness.decode_host(&mut [(&mut p, &[next_tok])], false, false)?;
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
                    let rows = harness.decode_host(&mut [(&mut p_tf, &[tok])], false, false)?;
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
            let lib = harness.adapter.library();
            let id = entry.id.clone();
            let mut block_dump = |block_idx: usize, wr: CuteafdDeviceBuffer, rows: usize| -> Result<()> {
                // Dump ONLY the last prompt row's BF16 wide residual `[3, dim]` to keep disk compact.
                let last_offset = (rows - 1) * row_bytes;
                let last_view = crate::shared::prefix::view(wr, last_offset, row_bytes)?;
                let mut host = vec![0u8; row_bytes];
                let device = crate::shared::memory::device::Device {
                    library: lib,
                    id: wr.device_id,
                };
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
    if let Some(dir) = dump_dir {
        fs::write(
            dir.join("logits-sha256.json"),
            serde_json::to_vec_pretty(&frontiers)?,
        )?;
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
    ensure!(
        steps >= SPEC_MIN_QUALIFICATION_STEPS,
        "--spec-steps must be >= {SPEC_MIN_QUALIFICATION_STEPS} (DRAFTS + 2) so round 1 exercises full depth={SPEC_QUALIFICATION_MTP_DEPTH} MTP proposal (got {steps})"
    );
    let SpecLosslessSuite {
        prompts,
        split0,
        split1,
    } = prepare_spec_lossless_suite(base_prompts, mtp_depth, steps, sparse_topk)?;

    let mut prompt_reports = Vec::with_capacity(prompts.len());
    let mut total_drafted = 0usize;
    let mut total_accepted = 0usize;
    let mut total_rounds = 0usize;
    let mut total_emitted = 0usize;
    let graph_equals_eager_bitwise = true;

    for (prompt_idx, entry) in prompts.iter().enumerate() {
        let cap = entry.input_ids.len() + steps + mtp_depth + PAGE_ROWS;

        // Arm A: strictly non-speculative 1-row eager decode baseline (`VerifyMode::Score`).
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

        // Arm C (on short prompt 0 and sparse DSA prompts): 1-row graphed decode (`VerifyMode::Decode`)
        // vs strictly eager Arm A (`VerifyMode::Score`) — proves `graph == eager` bitwise exact!
        if prompt_idx == 0 || entry.input_ids.len() > sparse_topk {
            let mut pc = harness.open_cold(0, cap)?;
            let l0_c = harness.prefill_last_host(&mut pc, &entry.input_ids)?;
            let (tok0_c, _) = argmax_f32(&l0_c)?;
            ensure!(
                tok0_c == tok0_a && logits_bitwise_equal(&l0_c, &logits_a[0]).is_none(),
                "spec-lossless {}: graph-decode prefill pos 0 differs from eager",
                entry.id
            );
            let mut cur_c = tok0_c;
            for step_i in 1..steps {
                let rows = harness.decode_host(&mut [(&mut pc, &[cur_c])], false, false)?;
                let (tok, _) = argmax_f32(&rows[0])?;
                if tok != tokens_a[step_i]
                    || logits_bitwise_equal(&rows[0], &logits_a[step_i]).is_some()
                {
                    anyhow::bail!(
                        "spec-lossless {}: graphed 1-row Decode differs from eager Score at step {step_i} (tok {tok} vs {})",
                        entry.id,
                        tokens_a[step_i]
                    );
                }
                cur_c = tok;
            }
            harness.close(pc)?;
        }

        // Arm B: native `depth=3` device-side graphed MoE MTP speculative verify + `gdp_commit`.
        let mut pb = harness.open_cold(0, cap)?;
        let l0_b = harness.prefill_last_host(&mut pb, &entry.input_ids)?;
        let (tok0_b, _) = argmax_f32(&l0_b)?;
        let mut tokens_b = Vec::with_capacity(steps);
        let mut logits_b = Vec::with_capacity(steps);
        tokens_b.push(tok0_b);
        logits_b.push(l0_b);

        let mut anchor = tok0_b;
        let mut max_depth_exercised = 0usize;
        let mut drafted = 0usize;
        let mut accepted = 0usize;
        let mut rounds = 0usize;

        while tokens_b.len() < steps {
            let remaining = steps - tokens_b.len();
            let depth = proposal_depth(mtp_depth, remaining);
            max_depth_exercised = max_depth_exercised.max(depth);
            let drafts = if depth > 0 {
                let prop = [Propose {
                    slot: pb.slot,
                    frontier: pb.len,
                    anchor,
                    depth,
                }];
                let chains = harness.adapter.propose_device_raw(&prop)?;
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
            harness.adapter.at_expert_boundary(Boundary::Tick)?;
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
        ensure!(
            max_depth_exercised == mtp_depth && drafted >= mtp_depth,
            "SPEC-LOSSLESS on {} did not exercise full depth={mtp_depth} MTP proposal \
             (steps={steps}, max_depth={max_depth_exercised}, drafted={drafted})",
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
            "nemochonk-golden spec-lossless [PASS] {}: T={}, steps={}, rounds={}, max_depth={}, accepted={}/{} ({:.1}%), {:.2} tok/round, bitwise_logits=EXACT",
            entry.id,
            entry.input_ids.len(),
            steps,
            rounds,
            max_depth_exercised,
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
            max_depth_exercised,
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
    let qualified = is_spec_lossless_qualified(mtp_depth, steps, sparse_topk, &prompt_reports)
        && graph_equals_eager_bitwise;
    ensure!(
        qualified,
        "--spec-lossless did not meet full qualification criteria (mtp={mtp_depth}, steps={steps}, passed={passed}/{}, sparse_dsa_covered={sparse_dsa_covered}, graph_equals_eager_bitwise={graph_equals_eager_bitwise})",
        prompt_reports.len()
    );
    Ok(SpecLosslessReport {
        qualified,
        mtp_depth,
        spec_steps: steps,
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
        graph_equals_eager_bitwise,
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
    let mtp_depth = harness.adapter.shape().mtp;
    let has_mtp = mtp_depth > 0;
    let mut cases = Vec::new();

    // Part 1: Cold vs warm exact prefix-cache restore on aligned (64), unaligned (100, partial-page
    // `copy_rows`!), AND long active sparse DSA (2113 > 2048, unaligned!) prefixes.
    let suffix_len = 8usize;
    let mut prefixes = vec![
        ("exact_aligned_64", 64usize),
        ("exact_unaligned_100_partial_page", 100usize),
    ];
    if harness.adapter.shape().kv.dsa.bms_layout().is_some() {
        // Decode one row to seal the restored sparse page, then read it from the next page.
        prefixes.push(("exact_bms_sparse_cross_seal", 33 * PAGE_ROWS - 1));
    }
    // clear() evicts device entries only. Keep shared-prefix cases in increasing
    // order so a longer host hit cannot consume part of a shorter case's suffix.
    prefixes.push(("exact_long_sparse_2113", 2113usize));
    for (name, prefix_len) in prefixes {
        harness.cache.clear(&harness.family)?;
        let cap = prefix_len + suffix_len + PAGE_ROWS;

        // Cold prefill on slot 0 -> retain exact prefix snapshot -> hash GDP+DSA+draft state
        // BEFORE proposal -> capture draft tokens + FP32 logits -> continue suffix.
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
            Some(harness.propose_with_logits(&cold, anchor, mtp_depth)?)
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

        // Force a real host promotion. Drop live references first so the cache
        // must evict the deep snapshot to satisfy a full-pool reservation.
        let hosted = harness.adapter.shape().host_prefix_bytes > 0;
        let before = harness.cache.stats();
        let live = if hosted {
            harness.close(cold)?;
            let capacity = harness.cache.pool().capacity();
            ensure!(
                harness.cache.make_room(&harness.family, capacity, None)?
                    && harness.cache.stats().evictions > before.evictions,
                "{name}: failed to evict the device snapshot"
            );
            if prefix_len > 2048 {
                // A competing device hit must not hide a deeper host frontier.
                let mut ancestor = harness.open_cold(0, PAGE_ROWS)?;
                let logits = harness.prefill_last_host(&mut ancestor, &tokens[..PAGE_ROWS])?;
                ensure!(
                    harness.cache.capture(
                        &harness.family,
                        SnapshotKind::Prompt,
                        &tokens[..PAGE_ROWS],
                        &ancestor,
                        After::from_logits(&logits, true),
                    )?,
                    "{name}: failed to retain competing ancestor"
                );
                harness.close(ancestor)?;
            }
            None
        } else {
            Some(cold)
        };

        // Warm restore on slot 1 via `cache.admit` -> verify exact hit, byte-identical GDP+DSA+draft
        // state BEFORE proposal, bitwise-identical draft logits, and bitwise-identical continuation!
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
        ensure!(
            src.host == hosted && (!hosted || harness.cache.stats().host_promotions > before.host_promotions),
            "{name}: expected host promotion={hosted}, source={src:?}"
        );
        let mut warm = admitted.placement;
        let warm_prefix_state = harness.state_digest(&warm)?;
        let draft_state_match = verify_state_digests_equal(
            name,
            "prefix-restore",
            has_mtp,
            &cold_prefix_state,
            &warm_prefix_state,
        )?;
        let warm_mtp = if has_mtp {
            let (anchor, _) = argmax_f32(&last_logits)?;
            Some(harness.propose_with_logits(&warm, anchor, mtp_depth)?)
        } else {
            None
        };
        let (mtp_match, mtp_logits_match) = match (&cold_mtp, &warm_mtp) {
            (Some(a), Some(b)) => {
                verify_draft_proposals_bitwise(name, mtp_depth, a, b)?;
                (Some(true), Some(true))
            }
            (None, None) => (None, None),
            _ => unreachable!("has_mtp is constant across cold and warm arms"),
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
        verify_state_digests_equal(
            name,
            "post-continuation",
            has_mtp,
            &cold_final_state,
            &warm_final_state,
        )?;
        for (k, (a, b)) in cold_cont_logits.iter().zip(&warm_cont_logits).enumerate() {
            if let Some((v, x, y)) = logits_bitwise_equal(a, b) {
                anyhow::bail!(
                    "{name}: continuation step {k} vocab {v} bitwise mismatch: cold={x} vs warm={y}"
                );
            }
        }

        harness.close(warm)?;
        if let Some(cold) = live {
            harness.close(cold)?;
        }
        println!(
            "nemochonk-golden cache-exact [PASS] {name}: host_promotion={hosted}, prefix={prefix_len}, resumed={prefix_len}, SHA256=EXACT, draft_state={draft_state_match:?}, continuation_logits=EXACT, mtp={mtp_match:?}, mtp_logits={mtp_logits_match:?}"
        );
        cases.push(CacheCaseReport {
            name: name.to_owned(),
            prefix_len,
            resumed_len: prefix_len,
            state_sha256_match: true,
            draft_state_sha256_match: draft_state_match,
            continuation_logits_bitwise_match: true,
            mtp_drafts_match: mtp_match,
            mtp_draft_logits_bitwise_match: mtp_logits_match,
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
        let mtp_admit = if has_mtp {
            let (anchor, _) = argmax_f32(&l_admit)?;
            Some(harness.propose_with_logits(&p_admit, anchor, mtp_depth)?)
        } else {
            None
        };
        harness.close(p_admit)?;

        let mut p_cold = harness.open_cold(1, cap)?;
        let l_cold = harness.prefill_last_host(&mut p_cold, &disjoint)?;
        let st_cold = harness.state_digest(&p_cold)?;
        let mtp_cold = if has_mtp {
            let (anchor, _) = argmax_f32(&l_cold)?;
            Some(harness.propose_with_logits(&p_cold, anchor, mtp_depth)?)
        } else {
            None
        };
        harness.close(p_cold)?;

        let draft_state_match = verify_state_digests_equal(
            "markless_cold_len0",
            "post-prefill",
            has_mtp,
            &st_admit,
            &st_cold,
        )?;
        ensure!(
            logits_bitwise_equal(&l_admit, &l_cold).is_none(),
            "markless len=0 logits mismatch"
        );
        let (mtp_match, mtp_logits_match) = match (&mtp_admit, &mtp_cold) {
            (Some(a), Some(b)) => {
                verify_draft_proposals_bitwise("markless_cold_len0", mtp_depth, a, b)?;
                (Some(true), Some(true))
            }
            (None, None) => (None, None),
            _ => unreachable!("has_mtp is constant across cold and warm arms"),
        };
        println!(
            "nemochonk-golden cache-exact [PASS] markless_cold_len0: SHA256=EXACT, draft_state={draft_state_match:?}, logits=EXACT, mtp_logits={mtp_logits_match:?}"
        );
        cases.push(CacheCaseReport {
            name: "markless_cold_len0".to_owned(),
            prefix_len: 0,
            resumed_len: 0,
            state_sha256_match: true,
            draft_state_sha256_match: draft_state_match,
            continuation_logits_bitwise_match: true,
            mtp_drafts_match: mtp_match,
            mtp_draft_logits_bitwise_match: mtp_logits_match,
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
            let name = format!("forced_gdp_commit_accept_{accepted_drafts}_keep_{keep}");

            // Baseline: prefill `base_len` + `keep` serial 1-row non-speculative decodes + MTP
            // proposal + 1 probe decode.
            let mut p_ref = harness.open_cold(0, cap)?;
            harness.prefill_last_host(&mut p_ref, &tokens[..base_len])?;
            let mut ref_last_logits = Vec::new();
            for k in 0..keep {
                ref_last_logits = harness
                    .decode_host(&mut [(&mut p_ref, &[tokens[base_len + k]])], false, true)?
                    .pop()
                    .unwrap();
            }
            let (anchor, _) = argmax_f32(&ref_last_logits)?;
            let ref_state = harness.state_digest(&p_ref)?;
            let ref_mtp = harness.propose_with_logits(&p_ref, anchor, mtp_depth)?;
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
            let spec_verify_logits =
                harness.decode_host(&mut [(&mut p_spec, verify_row.as_slice())], true, false)?;
            if let Some((v, x, y)) = logits_bitwise_equal(&ref_last_logits, &spec_verify_logits[keep - 1]) {
                anyhow::bail!(
                    "{name}: verify row {} vocab {v} bitwise mismatch: ref={x} vs spec={y}",
                    keep - 1
                );
            }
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
            harness.adapter.at_expert_boundary(Boundary::Tick)?;
            p_spec.len += keep;
            let spec_state = harness.state_digest(&p_spec)?;
            let draft_state_match = verify_state_digests_equal(
                &name,
                "post-commit",
                true,
                &ref_state,
                &spec_state,
            )?;
            let spec_mtp = harness.propose_with_logits(&p_spec, anchor, mtp_depth)?;
            verify_draft_proposals_bitwise(&name, mtp_depth, &ref_mtp, &spec_mtp)?;
            let spec_probe = harness
                .decode_host(&mut [(&mut p_spec, &[tokens[probe_offset]])], false, true)?
                .pop()
                .unwrap();
            let spec_after = harness.state_digest(&p_spec)?;
            harness.close(p_spec)?;

            verify_state_digests_equal(&name, "post-probe", true, &ref_after, &spec_after)?;
            if let Some((v, x, y)) = logits_bitwise_equal(&ref_probe, &spec_probe) {
                anyhow::bail!(
                    "{name}: probe vocab {v} bitwise mismatch: ref={x} vs spec={y}"
                );
            }
            println!(
                "nemochonk-golden cache-exact [PASS] {name}: base={base_len} (page-crossing), GDP+DSA+MTP SHA256=EXACT, mtp_logits=EXACT, probe_logits=EXACT"
            );
            cases.push(CacheCaseReport {
                name,
                prefix_len: base_len + keep,
                resumed_len: base_len + keep,
                state_sha256_match: true,
                draft_state_sha256_match: draft_state_match,
                continuation_logits_bitwise_match: true,
                mtp_drafts_match: Some(true),
                mtp_draft_logits_bitwise_match: Some(true),
            });
        }
    }

    Ok(CacheExactReport {
        all_passed: cases.iter().all(|c| {
            c.state_sha256_match
                && c.draft_state_sha256_match.unwrap_or(true)
                && c.continuation_logits_bitwise_match
                && c.mtp_drafts_match.unwrap_or(true)
                && c.mtp_draft_logits_bitwise_match.unwrap_or(true)
        }),
        cases,
    })
}

fn extend_tokens(source: &[u32], len: usize, salt: u32, vocab: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let base = source[i % source.len()];
        let tok = if i < source.len() && salt == 0 {
            base
        } else {
            (base.wrapping_add(salt).wrapping_add((i / source.len()) as u32)) % vocab.max(1)
        };
        out.push(tok);
    }
    out
}

struct PackedMemberSpec {
    label: String,
    prefix_len: usize,
    tokens: Vec<u32>,
    next_decode_token: u32,
}

fn verify_packed_case(
    harness: &mut Harness<'_, '_, '_>,
    name: &str,
    specs: &[PackedMemberSpec],
    capture_member_idx: Option<usize>,
    seed_prefixes: &[&[u32]],
) -> Result<PackedCaseReport> {
    let shape = harness.adapter.shape();
    let mtp_depth = shape.mtp;
    let has_mtp = mtp_depth > 0;
    let total_rows: usize = specs.iter().map(|s| s.tokens.len() - s.prefix_len).sum();
    let lib = harness.adapter.library();

    // 1. Run singleton references (cold full-prompt prefill for every member, so even prefix-hit
    //    packed members are compared against the true full-prompt cold singleton oracle!).
    let mut ref_prefill = Vec::with_capacity(specs.len());
    let mut ref_mtp: Vec<Option<DraftProposal>> = Vec::with_capacity(specs.len());
    let mut ref_decode1 = Vec::with_capacity(specs.len());
    for spec in specs {
        let cap = spec.tokens.len() + 8 + PAGE_ROWS;
        let mut p = harness.open_cold(0, cap)?;
        let l0 = harness.prefill_last_host(&mut p, &spec.tokens)?;
        let (tok0, _) = argmax_f32(&l0)?;
        let draft = if has_mtp {
            Some(harness.propose_with_logits(&p, tok0, mtp_depth)?)
        } else {
            None
        };
        let d1 = harness
            .decode_host(&mut [(&mut p, &[spec.next_decode_token])], false, true)?
            .pop()
            .unwrap();
        harness.close(p)?;
        ref_prefill.push(l0);
        ref_mtp.push(draft);
        ref_decode1.push(d1);
    }

    // 2. Seed any shared/warm prefixes into the prefix cache via singleton prefill.
    harness.cache.clear(&harness.family)?;
    for prefix_toks in seed_prefixes {
        let cap = prefix_toks.len() + PAGE_ROWS;
        let mut p = harness.open_cold(0, cap)?;
        let l = harness.prefill_last_host(&mut p, prefix_toks)?;
        ensure!(
            harness.cache.capture(
                &harness.family,
                SnapshotKind::Prompt,
                prefix_toks,
                &p,
                After::from_logits(&l, true),
            )?,
            "{name}: failed to seed prefix snapshot of {} tokens",
            prefix_toks.len()
        );
        harness.close(p)?;
    }

    // 3. Admit all members concurrently on distinct slots (`0..specs.len()`).
    let mut placements = Vec::with_capacity(specs.len());
    for (slot, spec) in specs.iter().enumerate() {
        let cap = spec.tokens.len() + 8 + PAGE_ROWS;
        let p = if spec.prefix_len > 0 {
            let admitted = harness.cache.admit(
                &harness.family,
                &spec.tokens,
                cap,
                true,
                |pages| Placement {
                    slot,
                    pages,
                    ..Default::default()
                },
            )?;
            ensure!(
                admitted.resume == spec.prefix_len,
                "{name}: member {} expected prefix hit of {} tokens, got {}",
                spec.label,
                spec.prefix_len,
                admitted.resume
            );
            admitted.placement
        } else {
            harness.open_cold(slot, cap)?
        };
        placements.push(p);
    }

    // 4. Execute ONE `prefill_packed` pass covering all members!
    let mut drafts = vec![NemoChonkDraft::default(); specs.len()];
    let mut packed_prefill: Vec<Option<Vec<f32>>> = vec![None; specs.len()];
    {
        let mut seqs: Vec<PrefillSeq<'_, Placement, NemoChonkDraft>> = placements
            .iter_mut()
            .zip(drafts.iter_mut())
            .zip(specs.iter())
            .map(|((p, d), spec)| PrefillSeq {
                placement: p,
                tokens: &spec.tokens[spec.prefix_len..],
                start: spec.prefix_len,
                next: None,
                draft: d,
                neural: has_mtp,
            })
            .collect();
        let outcomes = harness
            .adapter
            .prefill_packed(&mut seqs, harness.cache.pool(), &mut |i, logits| {
                ensure!(
                    logits.rows == 1,
                    "{name}: packed member {i} returned {} logit rows (expected 1)",
                    logits.rows
                );
                let host = logits.to_host(lib)?;
                crate::shared::spark_waves::healthy()?;
                packed_prefill[i] = Some(host);
                Ok(Ok(()))
            })?;
        harness.adapter.at_expert_boundary(Boundary::Land)?;
        for (i, outcome) in outcomes.into_iter().enumerate() {
            outcome.with_context(|| format!("{name}: packed member {i} failed"))?;
        }
    }

    // 5. Optionally verify exact prefix-cache capture & restore AFTER packed prefill!
    let prefix_capture_exact = if let Some(idx) = capture_member_idx {
        let spec = &specs[idx];
        let p_packed = &placements[idx];
        let l_packed = packed_prefill[idx]
            .as_deref()
            .context("missing packed logits for prefix capture")?;
        let state_before = harness.state_digest(p_packed)?;
        let mtp_before = if has_mtp {
            let (anchor, _) = argmax_f32(l_packed)?;
            Some(harness.propose_with_logits(p_packed, anchor, mtp_depth)?)
        } else {
            None
        };
        ensure!(
            harness.cache.capture(
                &harness.family,
                SnapshotKind::Prompt,
                &spec.tokens,
                p_packed,
                After::from_logits(l_packed, true),
            )?,
            "{name}: prefix cache failed to capture post-packed member {}",
            spec.label
        );
        // Restore into a fresh slot (`specs.len()`) and verify byte-identical device state + bitwise MTP + decode!
        let cap = spec.tokens.len() + 8 + PAGE_ROWS;
        let mut full_probe = spec.tokens.clone();
        full_probe.push(spec.next_decode_token);
        let admitted = harness.cache.admit(
            &harness.family,
            &full_probe,
            cap,
            true,
            |pages| Placement {
                slot: specs.len(),
                pages,
                ..Default::default()
            },
        )?;
        ensure!(
            admitted.resume == spec.tokens.len(),
            "{name}: post-packed capture restore resumed {} != {}",
            admitted.resume,
            spec.tokens.len()
        );
        let mut restored = admitted.placement;
        let state_restored = harness.state_digest(&restored)?;
        verify_state_digests_equal(
            name,
            "post-packed-capture-restore",
            has_mtp,
            &state_before,
            &state_restored,
        )?;
        if let Some(ref before_draft) = mtp_before {
            let (anchor, _) = argmax_f32(l_packed)?;
            let restored_draft = harness.propose_with_logits(&restored, anchor, mtp_depth)?;
            verify_draft_proposals_bitwise(
                name,
                mtp_depth,
                before_draft,
                &restored_draft,
            )?;
        }
        let restored_d1 = harness
            .decode_host(&mut [(&mut restored, &[spec.next_decode_token])], false, true)?
            .pop()
            .unwrap();
        let packed_d1 = harness
            .decode_host(&mut [(&mut placements[idx], &[spec.next_decode_token])], false, true)?
            .pop()
            .unwrap();
        if let Some((v, x, y)) = logits_bitwise_equal(&packed_d1, &restored_d1) {
            anyhow::bail!(
                "{name}: post-packed capture restore decode1 vocab {v} bitwise mismatch: packed={x} vs restored={y}"
            );
        }
        harness.close(restored)?;
        // Note: `placements[idx]` already advanced by 1 decode step (`packed_d1`), so record it below!
        // We store it in a map keyed by idx for member verification below.
        let mut d1_precomputed = BTreeMap::new();
        d1_precomputed.insert(idx, packed_d1);

        // Verify all members (using `d1_precomputed` for `idx`, fresh decode1 for others).
        let mut members = Vec::with_capacity(specs.len());
        let mut all_ok = true;
        for (i, spec) in specs.iter().enumerate() {
            let l_packed = packed_prefill[i].as_deref().context("missing packed logits")?;
            let cmp0 = compare_logits(&ref_prefill[i], l_packed)?;
            let (mtp_tokens_match, mtp_min_cosine, mtp_max_abs) = if has_mtp {
                let packed_draft = if i == idx {
                    mtp_before.clone().unwrap()
                } else {
                    let (anchor, _) = argmax_f32(l_packed)?;
                    harness.propose_with_logits(&placements[i], anchor, mtp_depth)?
                };
                let ref_d = ref_mtp[i].as_ref().unwrap();
                let tok_ok = packed_draft.tokens == ref_d.tokens;
                let mut min_cos = 1.0f64;
                let mut max_a = 0.0f32;
                for (a, b) in ref_d.logits.iter().zip(&packed_draft.logits) {
                    let c = compare_logits(a, b)?;
                    min_cos = min_cos.min(c.cosine);
                    max_a = max_a.max(c.max_abs);
                }
                (Some(tok_ok), Some(min_cos), Some(max_a))
            } else {
                (None, None, None)
            };
            let d1_packed = if let Some(d1) = d1_precomputed.remove(&i) {
                d1
            } else {
                harness
                    .decode_host(&mut [(&mut placements[i], &[spec.next_decode_token])], false, true)?
                    .pop()
                    .unwrap()
            };
            let cmp1 = compare_logits(&ref_decode1[i], &d1_packed)?;
            let member_ok = cmp0.cosine >= 0.9995
                && cmp0.kl_nats <= 1e-2
                && cmp1.cosine >= 0.9995
                && cmp1.kl_nats <= 1e-2
                && mtp_min_cosine.is_none_or(|c| c >= 0.9995);
            if !member_ok {
                all_ok = false;
            }
            println!(
                "nemochonk-golden packed-check [{}] {name}/{}: start={} chunk={} total={} | prefill: top1={} cos={:.6} max_abs={:.4} kl={:.2e} | dec1: top1={} cos={:.6} max_abs={:.4} | mtp_tok={:?} mtp_cos={:?}",
                if member_ok { "PASS" } else { "FAIL" },
                spec.label,
                spec.prefix_len,
                spec.tokens.len() - spec.prefix_len,
                spec.tokens.len(),
                cmp0.top1_match,
                cmp0.cosine,
                cmp0.max_abs,
                cmp0.kl_nats,
                cmp1.top1_match,
                cmp1.cosine,
                cmp1.max_abs,
                mtp_tokens_match,
                mtp_min_cosine.map(|c| format!("{c:.6}")),
            );
            members.push(PackedMemberReport {
                label: spec.label.clone(),
                start: spec.prefix_len,
                chunk_len: spec.tokens.len() - spec.prefix_len,
                total_len: spec.tokens.len(),
                prefill_logits: cmp0,
                decode1_logits: cmp1,
                mtp_tokens_match,
                mtp_min_cosine,
                mtp_max_abs,
            });
        }
        for p in placements {
            harness.close(p)?;
        }
        ensure!(all_ok, "nemochonk-golden packed-check failed on case {name}");
        println!(
            "nemochonk-golden packed-check [PASS] {name}: total_rows={total_rows}, post-packed prefix capture/restore SHA256+MTP+decode1=BITWISE_EXACT"
        );
        return Ok(PackedCaseReport {
            name: name.to_owned(),
            total_rows,
            unit_rows: shape.unit_rows,
            waves: shape.waves,
            members,
            prefix_capture_exact: Some(true),
            passed: true,
        });
    } else {
        None
    };

    // Non-capture path: verify all members cleanly.
    let mut members = Vec::with_capacity(specs.len());
    let mut all_ok = true;
    for (i, spec) in specs.iter().enumerate() {
        let l_packed = packed_prefill[i].as_deref().context("missing packed logits")?;
        let cmp0 = compare_logits(&ref_prefill[i], l_packed)?;
        let (mtp_tokens_match, mtp_min_cosine, mtp_max_abs) = if has_mtp {
            let (anchor, _) = argmax_f32(l_packed)?;
            let packed_draft = harness.propose_with_logits(&placements[i], anchor, mtp_depth)?;
            let ref_d = ref_mtp[i].as_ref().unwrap();
            let tok_ok = packed_draft.tokens == ref_d.tokens;
            let mut min_cos = 1.0f64;
            let mut max_a = 0.0f32;
            for (a, b) in ref_d.logits.iter().zip(&packed_draft.logits) {
                let c = compare_logits(a, b)?;
                min_cos = min_cos.min(c.cosine);
                max_a = max_a.max(c.max_abs);
            }
            (Some(tok_ok), Some(min_cos), Some(max_a))
        } else {
            (None, None, None)
        };
        let d1_packed = harness
            .decode_host(&mut [(&mut placements[i], &[spec.next_decode_token])], false, true)?
            .pop()
            .unwrap();
        let cmp1 = compare_logits(&ref_decode1[i], &d1_packed)?;
        let member_ok = cmp0.cosine >= 0.9995
            && cmp0.kl_nats <= 1e-2
            && cmp1.cosine >= 0.9995
            && cmp1.kl_nats <= 1e-2
            && mtp_min_cosine.is_none_or(|c| c >= 0.9995);
        if !member_ok {
            all_ok = false;
        }
        println!(
            "nemochonk-golden packed-check [{}] {name}/{}: start={} chunk={} total={} | prefill: top1={} cos={:.6} max_abs={:.4} kl={:.2e} | dec1: top1={} cos={:.6} max_abs={:.4} | mtp_tok={:?} mtp_cos={:?}",
            if member_ok { "PASS" } else { "FAIL" },
            spec.label,
            spec.prefix_len,
            spec.tokens.len() - spec.prefix_len,
            spec.tokens.len(),
            cmp0.top1_match,
            cmp0.cosine,
            cmp0.max_abs,
            cmp0.kl_nats,
            cmp1.top1_match,
            cmp1.cosine,
            cmp1.max_abs,
            mtp_tokens_match,
            mtp_min_cosine.map(|c| format!("{c:.6}")),
        );
        members.push(PackedMemberReport {
            label: spec.label.clone(),
            start: spec.prefix_len,
            chunk_len: spec.tokens.len() - spec.prefix_len,
            total_len: spec.tokens.len(),
            prefill_logits: cmp0,
            decode1_logits: cmp1,
            mtp_tokens_match,
            mtp_min_cosine,
            mtp_max_abs,
        });
    }
    for p in placements {
        harness.close(p)?;
    }
    ensure!(all_ok, "nemochonk-golden packed-check failed on case {name}");
    Ok(PackedCaseReport {
        name: name.to_owned(),
        total_rows,
        unit_rows: shape.unit_rows,
        waves: shape.waves,
        members,
        prefix_capture_exact,
        passed: true,
    })
}

fn run_packed_check(
    harness: &mut Harness<'_, '_, '_>,
    prompts: &[PromptEntry],
) -> Result<PackedCheckReport> {
    let long_prompt = prompts
        .iter()
        .max_by_key(|p| p.input_ids.len())
        .context("--packed-check requires at least one prompt")?;
    ensure!(
        long_prompt.input_ids.len() >= 2200,
        "--packed-check needs a long prompt >= 2200 tokens to test T>2048 active sparse DSA (got {})",
        long_prompt.input_ids.len()
    );
    let shape = harness.adapter.shape();
    let vocab = harness.adapter.config().vocab_size as u32;
    let long = &long_prompt.input_ids;
    let p0 = prompts.first().map_or(long.as_slice(), |p| p.input_ids.as_slice());
    let p1 = prompts.get(1).map_or(long.as_slice(), |p| p.input_ids.as_slice());

    if shape.packing == PackingMode::Exact {
        // Under PREFILL_PACKING=exact, checked_packed_limits MUST cap rows to 0 and refuse prefill_packed,
        // and repeated singleton prefills (including >2048 sparse DSA) MUST be bitwise identical!
        let limits = harness
            .adapter
            .checked_packed_limits()?
            .context("expected packed_limits under exact mode")?;
        ensure!(
            limits.rows == 0,
            "PREFILL_PACKING=exact must cap checked_packed_limits.rows to 0 (got {})",
            limits.rows
        );
        let mut q0 = harness.open_cold(0, 128)?;
        let mut q1 = harness.open_cold(1, 128)?;
        let (mut d0, mut d1) = (NemoChonkDraft::default(), NemoChonkDraft::default());
        let mut seqs = [
            PrefillSeq {
                placement: &mut q0,
                tokens: &p0[..8.min(p0.len())],
                start: 0,
                next: None,
                draft: &mut d0,
                neural: shape.mtp > 0,
            },
            PrefillSeq {
                placement: &mut q1,
                tokens: &p1[..8.min(p1.len())],
                start: 0,
                next: None,
                draft: &mut d1,
                neural: shape.mtp > 0,
            },
        ];
        let refused = harness
            .adapter
            .prefill_packed(&mut seqs, harness.cache.pool(), &mut |_, _| Ok(Ok(())))
            .is_err();
        ensure!(refused, "PREFILL_PACKING=exact must refuse prefill_packed fail-closed");
        ensure!(
            q0.len == 0 && q1.len == 0,
            "refused prefill_packed must not advance placement frontiers"
        );
        harness.close(q0)?;
        harness.close(q1)?;

        // Verify singleton bitwise determinism on short (37) and sparse (>2048) prompts.
        let mut members = Vec::new();
        for (label, toks) in [
            ("exact_singleton_short_37", extend_tokens(p0, 37, 0, vocab)),
            ("exact_singleton_sparse_2150", long[..2150].to_vec()),
        ] {
            let cap = toks.len() + 8 + PAGE_ROWS;
            let next_tok = long[2160];
            let mut a = harness.open_cold(0, cap)?;
            let la = harness.prefill_last_host(&mut a, &toks)?;
            let (ta, _) = argmax_f32(&la)?;
            let ma = (shape.mtp > 0)
                .then(|| harness.propose_with_logits(&a, ta, shape.mtp))
                .transpose()?;
            let da = harness
                .decode_host(&mut [(&mut a, &[next_tok])], false, true)?
                .pop()
                .unwrap();
            harness.close(a)?;

            let mut b = harness.open_cold(1, cap)?;
            let lb = harness.prefill_last_host(&mut b, &toks)?;
            let (tb, _) = argmax_f32(&lb)?;
            let mb = (shape.mtp > 0)
                .then(|| harness.propose_with_logits(&b, tb, shape.mtp))
                .transpose()?;
            let db = harness
                .decode_host(&mut [(&mut b, &[next_tok])], false, true)?
                .pop()
                .unwrap();
            harness.close(b)?;

            let cmp0 = compare_logits(&la, &lb)?;
            let cmp1 = compare_logits(&da, &db)?;
            ensure!(
                cmp0.bitwise_equal && cmp1.bitwise_equal,
                "PREFILL_PACKING=exact singleton bitwise mismatch on {label}"
            );
            if let (Some(da_m), Some(db_m)) = (&ma, &mb) {
                verify_draft_proposals_bitwise(label, shape.mtp, da_m, db_m)?;
            }
            println!(
                "nemochonk-golden packed-check [PASS] exact/{label}: refused_packed=true, singleton_prefill=BITWISE_EXACT, mtp=BITWISE_EXACT, decode1=BITWISE_EXACT"
            );
            members.push(PackedMemberReport {
                label: label.to_owned(),
                start: 0,
                chunk_len: toks.len(),
                total_len: toks.len(),
                prefill_logits: cmp0,
                decode1_logits: cmp1,
                mtp_tokens_match: (shape.mtp > 0).then_some(true),
                mtp_min_cosine: (shape.mtp > 0).then_some(1.0),
                mtp_max_abs: (shape.mtp > 0).then_some(0.0),
            });
        }
        return Ok(PackedCheckReport {
            mode: "exact".to_owned(),
            exact_refused_packed: Some(true),
            cases: vec![PackedCaseReport {
                name: "exact_mode_refusal_and_singleton_bitwise".to_owned(),
                total_rows: 0,
                unit_rows: shape.unit_rows,
                waves: shape.waves,
                members,
                prefix_capture_exact: None,
                passed: true,
            }],
            all_passed: true,
        });
    }

    let span = shape.unit_rows * shape.waves;
    let mut cases = Vec::new();

    // Case 1: 4-sequence mixed pack: short cold (37) + medium cold (311) + >2048 sparse DSA +
    // unaligned prefix-hit continuation (500 + 130), plus post-packed exact prefix-cache capture!
    {
        let prefix500 = extend_tokens(long, 500, 17, vocab);
        let mut hit_full = prefix500.clone();
        hit_full.extend_from_slice(&extend_tokens(p1, 130, 29, vocab));

        let (sparse_prefix_len, sparse_full, extra_seed): (usize, Vec<u32>, Option<Vec<u32>>) =
            if span >= 37 + 311 + 2150 + 130 {
                (0, long[..2150].to_vec(), None)
            } else {
                // Narrow span fallback: still exercises >2048 active sparse DSA inside the pack!
                let seed = long[..2000].to_vec();
                (2000, long[..2150].to_vec(), Some(seed))
            };
        let mut seeds: Vec<&[u32]> = vec![prefix500.as_slice()];
        if let Some(ref s) = extra_seed {
            seeds.push(s.as_slice());
        }
        let specs = vec![
            PackedMemberSpec {
                label: "short_cold_37".to_owned(),
                prefix_len: 0,
                tokens: extend_tokens(p0, 37, 0, vocab),
                next_decode_token: long[5],
            },
            PackedMemberSpec {
                label: "medium_cold_311".to_owned(),
                prefix_len: 0,
                tokens: extend_tokens(p1, 311, 3, vocab),
                next_decode_token: long[19],
            },
            PackedMemberSpec {
                label: "long_sparse_2150".to_owned(),
                prefix_len: sparse_prefix_len,
                tokens: sparse_full,
                next_decode_token: long[2151],
            },
            PackedMemberSpec {
                label: "unaligned_prefix_hit_500_plus_130".to_owned(),
                prefix_len: 500,
                tokens: hit_full,
                next_decode_token: long[631],
            },
        ];
        cases.push(verify_packed_case(
            harness,
            "mixed_cold_sparse_and_prefix_hit_4seq",
            &specs,
            Some(2), // capture & exact-restore the >2048 sparse DSA member post-packed!
            &seeds,
        )?);
    }

    // Case 2: Shared sparse (>2048) prefix double-hit (sharing read-only pages across 2 packed
    // members!) + 1-token cold boundary packed together!
    {
        let shared_prefix = long[..2100].to_vec();
        let mut hit_a = shared_prefix.clone();
        hit_a.extend_from_slice(&long[2100..2173]);
        let mut hit_b = shared_prefix.clone();
        hit_b.extend_from_slice(&extend_tokens(p0, 19, 71, vocab));
        let specs = vec![
            PackedMemberSpec {
                label: "shared_sparse_hit_a_2100_plus_73".to_owned(),
                prefix_len: 2100,
                tokens: hit_a,
                next_decode_token: long[2174],
            },
            PackedMemberSpec {
                label: "shared_sparse_hit_b_2100_plus_19".to_owned(),
                prefix_len: 2100,
                tokens: hit_b,
                next_decode_token: long[2180],
            },
            PackedMemberSpec {
                label: "one_token_cold_1".to_owned(),
                prefix_len: 0,
                tokens: vec![p0[0]],
                next_decode_token: long[11],
            },
        ];
        cases.push(verify_packed_case(
            harness,
            "shared_sparse_prefix_double_hit_and_1tok_cold",
            &specs,
            Some(0),
            &[shared_prefix.as_slice()],
        )?);
    }

    // Case 3: Multi-wave packed batch with a sequence straddling Unit 0 -> Unit 1 whenever waves >= 2!
    if shape.waves >= 2 && span >= shape.unit_rows + 256 && shape.unit_rows + 256 < shape.context {
        let mid_len = shape.unit_rows;
        let specs = vec![
            PackedMemberSpec {
                label: "wave0_cold_128".to_owned(),
                prefix_len: 0,
                tokens: extend_tokens(p0, 128, 11, vocab),
                next_decode_token: long[33],
            },
            PackedMemberSpec {
                label: format!("straddling_w0_w1_{mid_len}"),
                prefix_len: 0,
                tokens: extend_tokens(long, mid_len, 0, vocab),
                next_decode_token: long[44],
            },
            PackedMemberSpec {
                label: "wave1_cold_128".to_owned(),
                prefix_len: 0,
                tokens: extend_tokens(p1, 128, 23, vocab),
                next_decode_token: long[55],
            },
        ];
        cases.push(verify_packed_case(
            harness,
            "multi_wave_straddling_pack",
            &specs,
            Some(1), // capture & exact-restore the straddling multi-wave member!
            &[],
        )?);
    }

    let all_passed = cases.iter().all(|c| c.passed);
    Ok(PackedCheckReport {
        mode: "unrestricted".to_owned(),
        exact_refused_packed: None,
        cases,
        all_passed,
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
            || args.map_lossless
            || args.map_prefill
            || args.cache_exact
            || args.packed_check,
        "nemochonk-golden requires at least one of --check-headers, --check-memory, --prompts-json, --spec-lossless, --map-lossless, --map-prefill, --cache-exact, --packed-check"
    );
    cuteafd_bench::context::set_family("nemochonk");
    let mut serve_args = args.serve.clone();
    // Text-only `nemochonk-golden` runs over Flash Spark peers without `--vision-peers`
    // default automatic vision to off so existing golden invocations keep working;
    // explicit `--vision rtx:0` or `--vision spark:0 --vision-peers ...` still mounts Pixtral.
    if serve_args.engine.media.vision == cuteafd_loader_plan::plan::MediaMode::Auto
        && !serve_args.peers.is_empty()
        && serve_args.engine.media.vision_peers.is_empty()
    {
        serve_args.engine.media.vision = cuteafd_loader_plan::plan::MediaMode::Off;
    }
    let view = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(
        &serve_args.snapshot,
        serve_args.engine.core_view,
    )?;
    let input = PlanInput::open_view_with_families(&view, cuteafd_loader_nemochonk::FAMILIES)?;
    let cfg = NemoChonkConfig::from_params(&input.checkpoint().config)?;
    let (resolved, prefix) = serve::checked(&serve_args, &input, &cfg)?;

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

    if args.map_lossless {
        ensure!(
            resolved.expert_swap_boundary.is_online() && resolved.concurrency >= 3 * MAP_LOSSLESS_BATCH,
            "--map-lossless requires EXPERT_SWAP_BOUNDARY=on and --max-sequences >= {}",
            3 * MAP_LOSSLESS_BATCH
        );
    }
    if args.map_prefill {
        ensure!(
            resolved.expert_swap_boundary.is_online()
                && resolved.expert_prefill_on_card == cuteafd_core::expert_cache::ExpertPrefillOnCard::All
                && resolved.concurrency >= 2
                && !prompts.is_empty(),
            "--map-prefill requires EXPERT_SWAP_BOUNDARY=on, EXPERT_PREFILL_ON_CARD=all, --max-sequences >= 2 and --prompts-json"
        );
    }
    if args.spec_lossless || args.map_lossless {
        ensure!(!prompts.is_empty(), "--spec-lossless and --map-lossless require --prompts-json");
        let _ = prepare_spec_lossless_suite(&prompts, resolved.mtp, args.spec_steps, cfg.dsa.topk)?;
    }

    let request = startup::Request {
        args: &serve_args,
        input: &input,
        cfg: &cfg,
        resolved: resolved.clone(),
        prefix: prefix.clone(),
    };

    let report = startup::with_runtime(request, |runtime| {
        let mut harness = Harness::new(runtime.adapter, runtime.prefix, runtime.resolved.concurrency)?;
        // Always enforce exact memory reconciliation (`other_bytes == 0`, `untagged == 0`) on live mount!
        (runtime.check_usage)()?;
        let mem_inputs = cuteafd_ffi::memory_ledger::fault::inputs();
        let mut dev_map = serde_json::Map::new();
        for rank in 0..runtime.resolved.ranks() {
            let key = format!("rtx{rank}");
            dev_map.insert(key.clone(), mem_inputs[format!("device.{key}")].clone());
        }
        for rank in 0..args.serve.peers.len() {
            let key = format!("spark{rank}");
            dev_map.insert(key.clone(), mem_inputs[format!("device.{key}")].clone());
        }
        let memory = MemoryReportSummary {
            usage_checked: true,
            devices: serde_json::Value::Object(dev_map),
        };
        println!(
            "nemochonk-golden memory-reconcile [PASS]: ranks={} onboard={} core_view={} ({}) dsa_kv={} draft_kv={} mtp={} host_cache_bytes={} marks={} devices={}",
            runtime.resolved.ranks(),
            runtime.onboard_layers,
            runtime.resolved.core_view.name(),
            runtime.resolved.core_mode.label(),
            runtime.resolved.kv.dsa.label(),
            runtime.resolved.kv.draft.label(),
            runtime.resolved.mtp,
            harness.cache.host_config().map_or(0, |cfg| cfg.bytes),
            harness.family.mark_slots(),
            memory.devices,
        );

        let prompt_results = if !prompts.is_empty()
            && (args.dump_dir.is_some()
                || (!args.spec_lossless && !args.map_lossless && !args.map_prefill && !args.cache_exact && !args.packed_check))
        {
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

        let map_prefill_report =
            if args.map_prefill { Some(run_map_prefill(&mut harness, &prompts)?) } else { None };

        let map_report = if args.map_lossless {
            Some(run_map_lossless(&mut harness, &prompts, args.spec_steps)?)
        } else {
            None
        };

        let cache_report = if args.cache_exact {
            ensure!(!prompts.is_empty(), "--cache-exact requires --prompts-json");
            Some(run_cache_exact(&mut harness, &prompts)?)
        } else {
            None
        };

        let packed_report = if args.packed_check {
            ensure!(!prompts.is_empty(), "--packed-check requires --prompts-json");
            Some(run_packed_check(&mut harness, &prompts)?)
        } else {
            None
        };

        let graph_replayed = runtime.adapter.replayed();
        let graph_cache =
            serde_json::to_value(crate::shared::decode_graph::device::snapshots())?;
        println!(
            "nemochonk-golden graph-summary: enabled={} replayed={} snapshots={}",
            runtime.resolved.decode_graphs, graph_replayed, graph_cache
        );
        Ok(GoldenReport {
            ranks: runtime.resolved.ranks(),
            onboard_layers: runtime.onboard_layers,
            core_view: runtime.resolved.core_view.name().to_owned(),
            core_mode: runtime.resolved.core_mode.label().to_owned(),
            dsa_kv: runtime.resolved.kv.dsa.label().to_owned(),
            draft_kv: runtime.resolved.kv.draft.label().to_owned(),
            mtp_depth: runtime.resolved.mtp,
            decode_graphs: runtime.resolved.decode_graphs,
            graph_replayed,
            graph_cache,
            context: runtime.resolved.context,
            prefill_packing: match runtime.resolved.prefill_packing {
                PackingMode::Unrestricted => "unrestricted",
                PackingMode::Exact => "exact",
            }
            .to_owned(),
            memory,
            prompts: prompt_results,
            spec_lossless: spec_report,
            map_lossless: map_report,
            map_prefill: map_prefill_report,
            cache_exact: cache_report,
            packed_check: packed_report,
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
    use cuteafd_core::GqaRowServingLayout;

    /// Run one layout per process. NEMOCHONK_BMS_ARGS is a JSON array of ServeArgs
    /// flags for an installed Nano package (eager M64, MTP/vision/host cache off).
    #[test]
    #[ignore = "requires CUDA, Nano snapshot, native BMS union package and golden prompts"]
    fn device_bms_cache_exact() -> Result<()> {
        bms_cache_exact(false)
    }

    #[test]
    #[ignore = "requires CUDA, Nano BMS package, host cache and golden prompts"]
    fn host_bms_cache_exact() -> Result<()> {
        bms_cache_exact(true)
    }

    fn bms_cache_exact(hosted: bool) -> Result<()> {
        with_kv_runtime(KvMode::Target { hosted }, |harness, prompts| {
            ensure!(harness.adapter.shape().kv.dsa.bms_layout().is_some());
            ensure!((harness.adapter.shape().host_prefix_bytes > 0) == hosted);
            ensure!(harness.cache.host_config().is_some() == hosted);
            let report = run_cache_exact(harness, prompts)?;
            ensure!(report.all_passed && report.cases.iter().any(|c| c.name == "exact_bms_sparse_cross_seal"));
            Ok(())
        })
    }

    #[test]
    #[ignore = "requires CUDA, Nano K1 package and golden prompts"]
    fn device_k1_cache_exact() -> Result<()> {
        use cuteafd_core::GqaRowServingLayout::{I4, I8, I8I4};
        with_kv_runtime(KvMode::Target { hosted: false }, |harness, prompts| {
            ensure!(matches!(harness.adapter.shape().kv.dsa, I8 | I8I4 | I4));
            ensure!(harness.adapter.shape().host_prefix_bytes == 0 && harness.cache.host_config().is_none());
            let report = run_cache_exact(harness, prompts)?;
            ensure!(report.all_passed && report.cases.iter().any(|c| c.name == "exact_long_sparse_2113"));
            Ok(())
        })
    }

    #[test]
    #[ignore = "requires installed Nano MTP snapshot, K1 manifest and prompts, no CUDA"]
    fn nano_i8_draft_preflight() -> Result<()> {
        for hosted in [false, true] {
            with_kv_request(KvMode::I8Draft { hosted, flash: false }, |_, _| Ok(()))?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA, Nano MTP snapshot, K1 package and golden prompts"]
    fn device_i8_draft_cache_exact() -> Result<()> {
        i8_draft_cache_exact(false, false)
    }

    #[test]
    #[ignore = "requires CUDA, Nano MTP snapshot, K1 package, host cache and golden prompts"]
    fn host_i8_draft_cache_exact() -> Result<()> {
        i8_draft_cache_exact(true, false)
    }

    #[test]
    #[ignore = "requires installed Flash MTP snapshot, K1 manifest and prompts, no CUDA"]
    fn flash_i8_draft_preflight() -> Result<()> {
        for hosted in [false, true] {
            with_kv_request(KvMode::I8Draft { hosted, flash: true }, |_, _| Ok(()))?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA, Flash TP1 MTP package and two live Spark workers"]
    fn flash_device_i8_draft_cache_exact() -> Result<()> {
        i8_draft_cache_exact(false, true)
    }

    #[test]
    #[ignore = "requires CUDA, Flash TP1 MTP package, host cache and two live Spark workers"]
    fn flash_host_i8_draft_cache_exact() -> Result<()> {
        i8_draft_cache_exact(true, true)
    }

    fn i8_draft_cache_exact(hosted: bool, flash: bool) -> Result<()> {
        with_kv_runtime(KvMode::I8Draft { hosted, flash }, |harness, prompts| {
            let shape = harness.adapter.shape();
            ensure!(shape.kv.dsa == target_layout()?, "unexpected MTP target layout");
            ensure!(shape.kv.draft == cuteafd_core::GqaPlaneKvLayout::I8);
            ensure!(shape.mtp == SPEC_QUALIFICATION_MTP_DEPTH);
            ensure!((shape.host_prefix_bytes > 0) == hosted);
            ensure!(harness.cache.host_config().is_some() == hosted);
            let report = run_cache_exact(harness, prompts)?;
            ensure!(report.all_passed);
            for name in [
                "exact_aligned_64",
                "exact_unaligned_100_partial_page",
                "exact_long_sparse_2113",
                "markless_cold_len0",
                "forced_gdp_commit_accept_0_keep_1",
                "forced_gdp_commit_accept_1_keep_2",
                "forced_gdp_commit_accept_2_keep_3",
                "forced_gdp_commit_accept_3_keep_4",
            ] {
                let case = report.cases.iter().find(|c| c.name == name)
                    .with_context(|| format!("missing i8 MTP case {name}"))?;
                ensure!(
                    case.draft_state_sha256_match == Some(true)
                        && case.mtp_drafts_match == Some(true)
                        && case.mtp_draft_logits_bitwise_match == Some(true),
                    "{name}: incomplete i8 MTP comparison"
                );
            }
            Ok(())
        })
    }

    /// Use the same M0 teacher history for BF16, FP8, K1 and BMS runs.
    #[test]
    #[ignore = "requires CUDA, Nano package and M0 generated rows"]
    fn device_bms_generated_rows() -> Result<()> {
        let teacher: BTreeMap<String, Vec<u32>> = serde_json::from_slice(
            &fs::read(std::env::var("NEMOCHONK_BMS_TEACHER")?)?,
        )?;
        let dump = std::path::PathBuf::from(std::env::var("NEMOCHONK_BMS_DUMP")?);
        with_kv_runtime(KvMode::Target { hosted: false }, |harness, prompts| {
            let ids: std::collections::BTreeSet<_> = prompts.iter().map(|p| &p.id).collect();
            ensure!(
                ids.len() == 4 && prompts.len() == 4 && teacher.keys().eq(ids)
                    && teacher.values().all(|tokens| tokens.len() == 64),
                "expected all four M0 prompts with 64 teacher tokens each"
            );
            fs::create_dir(&dump)?;
            let rows = run_prompts(harness, prompts, 64, Some(&dump), Some(&teacher), false)?;
            ensure!(rows.iter().all(|r| r.tf_logits_file.is_some()));
            fs::write(dump.join("results.json"), serde_json::to_vec_pretty(&rows)?)?;
            Ok(())
        })
    }

    #[test]
    #[ignore = "requires installed Flash TP1 snapshot, manifest and prompts, no CUDA"]
    fn flash_target_preflight() -> Result<()> {
        for hosted in [false, true] {
            with_kv_request(KvMode::Flash { hosted }, |_, _| Ok(()))?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA, Flash TP1 K1/BMS package and two live Spark workers"]
    fn flash_device_cache_exact() -> Result<()> {
        flash_cache_exact(false)
    }

    #[test]
    #[ignore = "requires CUDA, Flash TP1 K1/BMS package, host cache and two live Spark workers"]
    fn flash_host_cache_exact() -> Result<()> {
        flash_cache_exact(true)
    }

    fn flash_cache_exact(hosted: bool) -> Result<()> {
        with_kv_runtime(KvMode::Flash { hosted }, |harness, prompts| {
            let layout = target_layout()?;
            let shape = harness.adapter.shape();
            ensure!(shape.kv.dsa == layout && shape.mtp == 0);
            ensure!((shape.host_prefix_bytes > 0) == hosted);
            ensure!(harness.cache.host_config().is_some() == hosted);
            let report = run_cache_exact(harness, prompts)?;
            ensure!(report.all_passed);
            for name in ["exact_aligned_64", "exact_unaligned_100_partial_page", "exact_long_sparse_2113", "markless_cold_len0"] {
                ensure!(report.cases.iter().any(|c| c.name == name), "missing Flash case {name}");
            }
            if layout.bms_layout().is_some() {
                ensure!(report.cases.iter().any(|c| c.name == "exact_bms_sparse_cross_seal"));
            }
            Ok(())
        })
    }

    enum KvMode {
        Flash { hosted: bool },
        Target { hosted: bool },
        I8Draft { hosted: bool, flash: bool },
    }

    fn with_kv_runtime(
        mode: KvMode,
        run: impl FnOnce(&mut Harness<'_, '_, '_>, &[PromptEntry]) -> Result<()>,
    ) -> Result<()> {
        with_kv_request(mode, |request, prompts| {
            if !request.args.peers.is_empty() {
                let peers = request.args.peers.iter().map(ToString::to_string).collect::<Vec<_>>().join(",");
                ensure!(peers == std::env::var("CUTEAFD_GOLDEN_PEERS")?, "unexpected Spark peers");
                let samples = std::env::var("CUTEAFD_GOLDEN_SPARK_MEMORY_SAMPLES")?;
                cuteafd_loader_placement::serving_capacity::spark_memory::install_samples(&samples)?;
            }
            startup::with_runtime(request, |runtime| {
                let mut harness = Harness::new(runtime.adapter, runtime.prefix, runtime.resolved.concurrency)?;
                (runtime.check_usage)()?;
                run(&mut harness, prompts)
            })
        })
    }

    #[test]
    #[ignore = "requires installed Nano snapshot, manifest and prompts, no CUDA"]
    fn nano_target_preflight() -> Result<()> {
        with_kv_request(KvMode::Target { hosted: false }, |_, _| Ok(()))
    }

    fn target_layout() -> Result<GqaRowServingLayout> {
        Ok(match std::env::var("NEMOCHONK_BMS_LAYOUT")?.as_str() {
            "bf16" => GqaRowServingLayout::Bf16,
            "fp8" => GqaRowServingLayout::Fp8,
            "i8" => GqaRowServingLayout::I8,
            "i8:i4" => GqaRowServingLayout::I8I4,
            "i4" => GqaRowServingLayout::I4,
            "i4m" => GqaRowServingLayout::I4m,
            "i8:i4m" => GqaRowServingLayout::I8I4m,
            other => anyhow::bail!("unsupported target {other}"),
        })
    }

    fn with_kv_request(
        mode: KvMode,
        run: impl FnOnce(startup::Request<'_>, &[PromptEntry]) -> Result<()>,
    ) -> Result<()> {
        use clap::Parser;
        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            serve: ServeArgs,
        }
        let flags: Vec<String> = serde_json::from_str(&std::env::var("NEMOCHONK_BMS_ARGS")?)?;
        let args = Cli::try_parse_from(std::iter::once("nano".to_owned()).chain(flags))?.serve;
        let layout = target_layout()?;
        let view = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(
            &args.snapshot, args.engine.core_view,
        )?;
        let input = PlanInput::open_view_with_families(&view, cuteafd_loader_nemochonk::FAMILIES)?;
        let cfg = NemoChonkConfig::from_params(&input.checkpoint().config)?;
        let (mut resolved, mut prefix) = serve::checked(&args, &input, &cfg)?;
        ensure!(
            !resolved.has_vision()
                && resolved.decode_rows == 64 && !resolved.decode_graphs
                && prefix.host_cache_bytes == crate::shared::prefix::HostBudget::Bytes(0)
                && resolved.concurrency >= 2 && resolved.context >= 2200,
            "expected text-only model with two cache slots and a 2200-token window"
        );
        // Only offline test layouts override public KV resolution.
        if matches!(mode, KvMode::Flash { .. } | KvMode::I8Draft { flash: true, .. }) {
            ensure!(cfg.n_heads == 32 && args.peers.len() == 2 && resolved.ranks() == 1,
                "Flash requires TP1 and two Spark workers");
        } else {
            ensure!(cfg.n_heads == 16 && args.peers.is_empty(), "expected local Nano");
        }
        let hosted = match mode {
            KvMode::Flash { hosted } => {
                ensure!(resolved.mtp == 0 && !matches!(layout, GqaRowServingLayout::Bf16 | GqaRowServingLayout::Fp8),
                    "Flash cache test requires K1 or BMS with MTP off");
                hosted
            }
            KvMode::Target { hosted } => {
                ensure!(resolved.mtp == 0, "target-only tests require MTP off");
                ensure!(!hosted || layout.bms_layout().is_some(), "target-only host promotion requires BMS");
                hosted
            }
            KvMode::I8Draft { hosted, flash } => {
                ensure!(resolved.mtp == SPEC_QUALIFICATION_MTP_DEPTH, "expected depth-three native MTP");
                if flash {
                    ensure!(cuteafd_loader_placement::family_options::NemoChonkKvFormats::is_k1_target(layout),
                        "expected K1 Flash target");
                } else {
                    ensure!(super::super::programs::NANO_I8_DRAFT_TARGETS.contains(&layout),
                        "expected FP8 or K1 Nano target");
                }
                ensure!(resolved.kv.draft == cuteafd_core::GqaPlaneKvLayout::I8, "use --draft-kv-cache i8");
                hosted
            }
        };
        if layout.bms_layout().is_none() {
            ensure!(resolved.kv.dsa == layout, "use --gqa-kv-cache {}", layout.label());
        } else {
            resolved.kv.dsa = layout;
        }
        // Exercise staging, eviction and promotion only in the private host tests.
        if hosted {
            prefix.host_cache_bytes = crate::shared::prefix::HostBudget::Bytes(1 << 30);
        }
        let prompts = load_prompts(Path::new(&std::env::var("NEMOCHONK_BMS_PROMPTS")?), None)?;
        ensure!(prompts.iter().any(|p| p.input_ids.len() >= 2200), "missing sparse golden prompt");
        let manifest: serde_json::Value = serde_json::from_slice(&fs::read(&args.manifest)?)?;
        let installed: std::collections::BTreeSet<_> = manifest["programs"].as_array()
            .context("missing program inventory")?.iter().filter_map(|p| p["name"].as_str()).collect();
        let missing: Vec<_> = super::super::programs::required_program_names(&cfg, &resolved)?
            .into_iter().filter(|name| !installed.contains(name.as_str())).collect();
        ensure!(missing.is_empty(), "incomplete {layout:?} package: {}", missing.join(", "));
        let request = startup::Request { args: &args, input: &input, cfg: &cfg, resolved, prefix };
        run(request, &prompts)
    }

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

    #[test]
    fn spec_lossless_steps_rejects_0_through_4_and_accepts_5_for_full_depth3() {
        let valid = valid_base_prompts();
        assert_eq!(SPEC_MIN_QUALIFICATION_STEPS, super::super::mtp::DRAFTS + 2);
        assert_eq!(SPEC_MIN_QUALIFICATION_STEPS, 5);

        // Prefill consumes 1 token, so steps 2..=4 only reach proposal depths 0, 1, 2 (< DRAFTS=3).
        assert_eq!(proposal_depth(SPEC_QUALIFICATION_MTP_DEPTH, 2 - 1), 0);
        assert_eq!(proposal_depth(SPEC_QUALIFICATION_MTP_DEPTH, 3 - 1), 1);
        assert_eq!(proposal_depth(SPEC_QUALIFICATION_MTP_DEPTH, 4 - 1), 2);
        assert_eq!(
            proposal_depth(SPEC_QUALIFICATION_MTP_DEPTH, 5 - 1),
            SPEC_QUALIFICATION_MTP_DEPTH
        );

        for bad_steps in 0..=4usize {
            assert!(
                prepare_spec_lossless_suite(&valid, SPEC_QUALIFICATION_MTP_DEPTH, bad_steps, 2048)
                    .is_err(),
                "expected --spec-steps {bad_steps} (< DRAFTS + 2 = 5) to be rejected"
            );
        }

        let suite =
            prepare_spec_lossless_suite(&valid, SPEC_QUALIFICATION_MTP_DEPTH, 5, 2048).unwrap();
        assert_eq!(suite.prompts.len(), SPEC_QUALIFICATION_CASES);
    }

    #[test]
    fn spec_lossless_qualification_requires_min_steps_and_full_depth_exercised() {
        let make_reports = |steps: usize, max_depth: usize, drafted: usize| -> Vec<SpecPromptReport> {
            (0..SPEC_QUALIFICATION_CASES)
                .map(|i| SpecPromptReport {
                    id: format!("p{i}"),
                    prompt_len: if i == SPEC_QUALIFICATION_CASES - 1 { 2100 } else { 32 },
                    steps,
                    rounds: 2,
                    max_depth_exercised: max_depth,
                    drafted,
                    accepted: drafted.min(2),
                    accept_rate: 0.5,
                    tokens_per_round: 2.0,
                    bitwise_tokens_equal: true,
                    bitwise_logits_equal: true,
                })
                .collect()
        };

        // Valid minimum steps=5 with full depth=3 exercised qualifies.
        let valid = make_reports(5, 3, 3);
        assert!(is_spec_lossless_qualified(3, 5, 2048, &valid));

        // Steps 2..=4 must never qualify even if reports claim bitwise equality.
        for bad_steps in 2..=4usize {
            let r = make_reports(bad_steps, bad_steps - 2, bad_steps - 2);
            assert!(!is_spec_lossless_qualified(3, bad_steps, 2048, &r));
        }

        // Even with steps=5, a prompt that failed to exercise depth=3 or drafted < 3 must fail.
        let shallow = make_reports(5, 2, 2);
        assert!(!is_spec_lossless_qualified(3, 5, 2048, &shallow));
        let zero_draft = make_reports(5, 0, 0);
        assert!(!is_spec_lossless_qualified(3, 5, 2048, &zero_draft));
    }

    struct HostDraftPool {
        pages: usize,
        kv_row_bytes: usize,
        kv_page_bytes: usize,
        idx_page_bytes: usize,
        sidecar_bytes: usize,
        kv: Vec<u8>,
        indexer: Vec<u8>,
        sidecar: Vec<u8>,
    }

    impl HostDraftPool {
        fn new(pages: usize, kv_row_bytes: usize, sidecar_bytes: usize, fill: u8) -> Self {
            let kv_page_bytes = kv_row_bytes * PAGE_ROWS;
            let idx_page_bytes = cuteafd_ffi::nemochonk::INDEX_PAGE_BYTES;
            Self {
                pages,
                kv_row_bytes,
                kv_page_bytes,
                idx_page_bytes,
                sidecar_bytes,
                kv: vec![fill; pages * kv_page_bytes],
                indexer: vec![fill; pages * idx_page_bytes],
                sidecar: vec![fill; pages * sidecar_bytes],
            }
        }

        fn kv_row_mut(&mut self, page: usize, row: usize) -> &mut [u8] {
            let start = page * self.kv_page_bytes + row * self.kv_row_bytes;
            &mut self.kv[start..start + self.kv_row_bytes]
        }

        fn idx_key_row_mut(&mut self, page: usize, row: usize) -> &mut [u8] {
            let head_dim = cuteafd_ffi::nemochonk::INDEX_HEAD_DIM;
            let start = page * self.idx_page_bytes + row * head_dim;
            &mut self.indexer[start..start + head_dim]
        }

        fn idx_scale_row_mut(&mut self, page: usize, row: usize) -> &mut [u8] {
            let scale_base = PAGE_ROWS * cuteafd_ffi::nemochonk::INDEX_HEAD_DIM;
            let start = page * self.idx_page_bytes + scale_base + row * 4;
            &mut self.indexer[start..start + 4]
        }

        fn sidecar_mut(&mut self, page: usize) -> &mut [u8] {
            let start = page * self.sidecar_bytes;
            &mut self.sidecar[start..start + self.sidecar_bytes]
        }

        fn populate_logical(&mut self, frontier: usize, draft_pages: &[i32]) {
            let written = frontier.saturating_sub(1);
            for logical_row in 0..written {
                let page = draft_pages[logical_row / PAGE_ROWS] as usize;
                let row = logical_row % PAGE_ROWS;
                for (i, b) in self.kv_row_mut(page, row).iter_mut().enumerate() {
                    *b = ((logical_row * 31 + i * 7 + 3) & 0xff) as u8;
                }
                for (i, b) in self.idx_key_row_mut(page, row).iter_mut().enumerate() {
                    *b = ((logical_row * 17 + i * 13 + 5) & 0xff) as u8;
                }
                let scale = (1.0f32 + logical_row as f32 * 0.25).to_le_bytes();
                self.idx_scale_row_mut(page, row).copy_from_slice(&scale);
            }
            if frontier > 0 {
                let pending_page = draft_pages[(frontier - 1) / PAGE_ROWS] as usize;
                for (i, b) in self.sidecar_mut(pending_page).iter_mut().enumerate() {
                    *b = ((frontier * 19 + i * 11 + 9) & 0xff) as u8;
                }
            }
        }

        fn digest(&self, frontier: usize, draft_pages: &[i32]) -> Result<BTreeMap<String, String>> {
            let mut map = BTreeMap::new();
            let draft = hash_draft_state(frontier, draft_pages, self.pages, |chunk, hash| {
                match chunk {
                    DraftChunk::KvRows { page, rows } => {
                        let start = page * self.kv_page_bytes;
                        let len = rows * self.kv_row_bytes;
                        hash.update(&self.kv[start..start + len]);
                    }
                    DraftChunk::IndexerRows { page, rows } => {
                        let base = page * self.idx_page_bytes;
                        for (off, len) in super::super::state::indexer_page_ranges(rows)? {
                            hash.update(&self.indexer[base + off..base + off + len]);
                        }
                    }
                    DraftChunk::Sidecar { page } => {
                        let start = page * self.sidecar_bytes;
                        hash.update(&self.sidecar[start..start + self.sidecar_bytes]);
                    }
                }
                Ok(())
            })?;
            draft.insert_into(&mut map);
            Ok(map)
        }
    }

    #[test]
    fn draft_logical_plan_matches_real_nextn_capture_and_restore_boundaries() -> Result<()> {
        use crate::shared::speculation::nextn::{host::Model, NextnPages};

        for frontier in [0usize, 1, 64, 65, 100, 129] {
            let mut pages = NextnPages::new(16 * PAGE_ROWS, 4, 512, 77, 3, 64)?;
            let mut model = Model::default();
            pages.reset(0)?;
            let toks: Vec<u32> = (1..=frontier as u32).collect();
            for start in (0..toks.len()).step_by(64) {
                let end = (start + 64).min(toks.len());
                model.update(&mut pages, 0, start, &toks[start..end])?;
            }
            let table = pages.committed_pages(0)?;
            let plan = draft_logical_plan(pages.frontier(0)?, &table, pages.capacity())?;
            assert_eq!(plan.frontier, frontier);
            assert_eq!(plan.written_rows, frontier.saturating_sub(1));
            let total_rows: usize = plan.record_pages.iter().map(|&(_, r)| r).sum();
            assert_eq!(total_rows, frontier.saturating_sub(1));
            if frontier == 0 {
                assert_eq!(plan.pending_sidecar_page, None);
                assert!(plan.record_pages.is_empty());
            } else {
                assert_eq!(
                    plan.pending_sidecar_page,
                    Some(table[(frontier - 1) / PAGE_ROWS] as usize)
                );
                // Verify restored slot on a different physical page table produces the exact same
                // logical row counts.
                let (saved, _) = pages.capture(0, frontier)?;
                pages.retain(&saved)?;
                let _ = pages.restore(1, &saved, frontier)?;
                pages.finish_restore(&saved)?;
                let warm_table = pages.committed_pages(1)?;
                let warm_plan =
                    draft_logical_plan(pages.frontier(1)?, &warm_table, pages.capacity())?;
                assert_eq!(
                    plan.record_pages.iter().map(|&(_, r)| r).collect::<Vec<_>>(),
                    warm_plan.record_pages.iter().map(|&(_, r)| r).collect::<Vec<_>>(),
                    "frontier {frontier}: restored record row layout differs"
                );
                assert!(warm_plan.pending_sidecar_page.is_some());
            }
        }
        Ok(())
    }

    #[test]
    fn cache_exact_draft_state_ignores_stale_tails_and_fails_on_1bit_kv_indexer_or_sidecar_diff()
    -> Result<()> {
        // Test across every boundary: empty (0), 1-token pending-only (1), aligned-64 (63 written),
        // page-crossing (65 -> 64 written on p0, 0 written + pending sidecar on p1), unaligned (100),
        // and multi-page (129 -> 128 written on p0..p1, 0 written + pending sidecar on p2).
        for (frontier, cold_pages, warm_pages) in [
            (0usize, vec![], vec![]),
            (1usize, vec![0], vec![5]),
            (64usize, vec![0], vec![6]),
            (65usize, vec![0, 1], vec![7, 3]),
            (100usize, vec![0, 1], vec![4, 2]),
            (129usize, vec![0, 1, 2], vec![7, 4, 1]),
        ] {
            // Fill cold pool with 0x11 and warm pool with completely different 0xEE stale bytes
            // (covering unused pool pages, unwritten page tails, pending KV/indexer row, and
            // non-pending page sidecars).
            let mut cold = HostDraftPool::new(8, 528, 256, 0x11);
            let mut warm = HostDraftPool::new(8, 528, 256, 0xEE);
            cold.populate_logical(frontier, &cold_pages);
            warm.populate_logical(frontier, &warm_pages);

            let cold_map = cold.digest(frontier, &cold_pages)?;
            let warm_map = warm.digest(frontier, &warm_pages)?;
            assert_eq!(
                verify_state_digests_equal("stale_tail_check", "prefix", true, &cold_map, &warm_map)?,
                Some(true),
                "frontier {frontier}: stale bytes past written logical rows must not cause mismatch"
            );
        }

        // Now verify 1-bit sensitivity on unaligned frontier=100 (pages [0, 1] vs [4, 2],
        // 99 written rows: 64 on logical page 0 + 35 on logical page 1, pending sidecar on page 1).
        let frontier = 100usize;
        let cold_pages = [0i32, 1];
        let warm_pages = [4i32, 2];
        let mut cold = HostDraftPool::new(8, 528, 256, 0x11);
        cold.populate_logical(frontier, &cold_pages);
        let cold_map = cold.digest(frontier, &cold_pages)?;

        // 1) Mutate stale tail on warm (pending row 35 KV + indexer key + indexer scale, plus
        //    non-pending page 0 sidecar) -> MUST STILL MATCH!
        let mut warm_stale = HostDraftPool::new(8, 528, 256, 0xEE);
        warm_stale.populate_logical(frontier, &warm_pages);
        warm_stale.kv_row_mut(2, 35)[0] ^= 0x01;
        warm_stale.idx_key_row_mut(2, 35)[0] ^= 0x01;
        warm_stale.idx_scale_row_mut(2, 35)[0] ^= 0x01;
        warm_stale.sidecar_mut(4)[0] ^= 0x01;
        let warm_stale_map = warm_stale.digest(frontier, &warm_pages)?;
        verify_state_digests_equal("stale_mutation", "prefix", true, &cold_map, &warm_stale_map)?;

        // 2) 1-bit flip in last valid draft KV row (logical row 98 -> physical page 2, row 34) -> MUST FAIL!
        let mut warm_kv = HostDraftPool::new(8, 528, 256, 0xEE);
        warm_kv.populate_logical(frontier, &warm_pages);
        warm_kv.kv_row_mut(2, 34)[527] ^= 0x01;
        let err = verify_state_digests_equal(
            "kv_1bit",
            "prefix",
            true,
            &cold_map,
            &warm_kv.digest(frontier, &warm_pages)?,
        )
        .unwrap_err();
        assert!(err.to_string().contains("mtp_draft_kv"), "unexpected err: {err:#}");

        // 3) 1-bit flip in last valid draft indexer E4M3 key byte (page 2, row 34) -> MUST FAIL!
        let mut warm_idx_k = HostDraftPool::new(8, 528, 256, 0xEE);
        warm_idx_k.populate_logical(frontier, &warm_pages);
        warm_idx_k.idx_key_row_mut(2, 34)[127] ^= 0x01;
        let err = verify_state_digests_equal(
            "idx_key_1bit",
            "prefix",
            true,
            &cold_map,
            &warm_idx_k.digest(frontier, &warm_pages)?,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("mtp_draft_indexer"),
            "unexpected err: {err:#}"
        );

        // 4) 1-bit flip in last valid draft indexer FP32 scale byte (page 2, row 34) -> MUST FAIL!
        let mut warm_idx_s = HostDraftPool::new(8, 528, 256, 0xEE);
        warm_idx_s.populate_logical(frontier, &warm_pages);
        warm_idx_s.idx_scale_row_mut(2, 34)[3] ^= 0x01;
        let err = verify_state_digests_equal(
            "idx_scale_1bit",
            "prefix",
            true,
            &cold_map,
            &warm_idx_s.digest(frontier, &warm_pages)?,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("mtp_draft_indexer"),
            "unexpected err: {err:#}"
        );

        // 5) 1-bit flip in pending hidden sidecar (page 2) -> MUST FAIL!
        let mut warm_sc = HostDraftPool::new(8, 528, 256, 0xEE);
        warm_sc.populate_logical(frontier, &warm_pages);
        warm_sc.sidecar_mut(2)[255] ^= 0x01;
        let err = verify_state_digests_equal(
            "sidecar_1bit",
            "prefix",
            true,
            &cold_map,
            &warm_sc.digest(frontier, &warm_pages)?,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("mtp_draft_pending_sidecar"),
            "unexpected err: {err:#}"
        );

        // 6) Draft frontier mismatch (100 vs 99) -> MUST FAIL!
        let err = verify_state_digests_equal(
            "frontier_diff",
            "prefix",
            true,
            &cold_map,
            &warm_stale.digest(frontier - 1, &warm_pages)?,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("mtp_draft_frontier"),
            "unexpected err: {err:#}"
        );

        // 7) Missing MTP keys when MTP is active -> MUST FAIL CLOSED!
        let empty = BTreeMap::new();
        assert!(verify_state_digests_equal("missing_mtp", "prefix", true, &empty, &empty).is_err());

        Ok(())
    }

    #[test]
    fn cache_exact_draft_logits_fails_on_1ulp_non_argmax_diff_when_tokens_match() -> Result<()> {
        let cold = DraftProposal {
            tokens: vec![2, 0, 3],
            logits: vec![
                vec![-1.25, 0.5, 4.0, 0.0],
                vec![5.5, -2.0, 1.0, 0.25],
                vec![0.0, 1.5, -3.5, 6.25],
            ],
        };
        verify_draft_proposals_bitwise("exact_match", 3, &cold, &cold)?;

        // For every draft step (0, 1, 2), perturb a NON-argmax logit by 1 ULP while preserving
        // the exact same argmax token ID -> MUST FAIL bitwise verification!
        for (step, non_argmax_idx) in [(0usize, 1usize), (1usize, 2usize), (2usize, 1usize)] {
            let mut warm = cold.clone();
            let orig = warm.logits[step][non_argmax_idx];
            warm.logits[step][non_argmax_idx] = f32::from_bits(orig.to_bits() + 1);
            assert_eq!(
                argmax_f32(&cold.logits[step])?.0,
                argmax_f32(&warm.logits[step])?.0,
                "step {step} argmax must still match"
            );
            assert_eq!(cold.tokens, warm.tokens);
            let err = verify_draft_proposals_bitwise("non_argmax_1ulp", 3, &cold, &warm)
                .unwrap_err();
            assert!(
                err.to_string().contains(&format!("step {step} vocab {non_argmax_idx}")),
                "unexpected err: {err:#}"
            );
        }

        // Also verify -0.0 vs +0.0 sign bit difference on a non-argmax entry fails bitwise check!
        let mut signed_zero = cold.clone();
        signed_zero.logits[0][3] = -0.0f32;
        assert_eq!(cold.logits[0][3], signed_zero.logits[0][3]); // float == is true
        assert_ne!(cold.logits[0][3].to_bits(), signed_zero.logits[0][3].to_bits());
        assert!(verify_draft_proposals_bitwise("signed_zero", 3, &cold, &signed_zero).is_err());

        Ok(())
    }

    #[test]
    fn compare_logits_reports_exact_match_and_detects_drift() -> Result<()> {
        let a = vec![-2.0f32, 0.5, 4.25, 1.0];
        let same = compare_logits(&a, &a)?;
        assert!(same.top1_match);
        assert!(same.bitwise_equal);
        assert!((same.cosine - 1.0).abs() < 1e-12);
        assert_eq!(same.max_abs, 0.0);
        assert!(same.kl_nats < 1e-12);

        let b = vec![-2.0f32, 0.5, 4.20, 1.05];
        let close = compare_logits(&a, &b)?;
        assert!(close.top1_match);
        assert!(!close.bitwise_equal);
        assert!(close.cosine > 0.9999);
        assert!(close.kl_nats < 1e-3);

        let flipped = vec![5.0f32, 0.5, -1.0, 1.0];
        let bad = compare_logits(&a, &flipped)?;
        assert!(!bad.top1_match);
        assert!(bad.kl_nats > 1.0);
        Ok(())
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum CoverageGap {
        None,
        NoSwaps,
        NoChange,
        Inert,
        AllKept,
        NoneKept,
    }

    #[derive(Clone, Debug, Default)]
    struct MapSeq {
        fold: u64,
        rows: Vec<u32>,
        capacity: usize,
    }

    struct MapHost {
        gap: CoverageGap,
        /// `Some(true)`: inject the gap only in grouped runs; `Some(false)`: only in single runs. Runs with a changing
        /// share then have none.
        only_grouped: Option<bool>,
        map: u64,
        telemetry: OnlineCacheTelemetry,
        held: bool,
        asked: bool,
        /// Sets the rule for the share has changed, once it decides.
        ruled: Option<u64>,
        ticks: usize,
        drafts: usize,
        open: usize,
        opened: usize,
        verified: Vec<MapSeq>,
    }

    impl MapHost {
        const VOCAB: u64 = 11;

        fn new(gap: CoverageGap, only_grouped: Option<bool>) -> Self {
            Self {
                gap,
                only_grouped,
                map: 1,
                telemetry: OnlineCacheTelemetry { current_epoch: 1, ..Default::default() },
                held: false,
                asked: false,
                ruled: None,
                ticks: 0,
                drafts: 0,
                open: 0,
                opened: 0,
                verified: Vec::new(),
            }
        }

        fn mix(a: u64, b: u64) -> u64 {
            (a ^ b.wrapping_mul(0x9e37_79b9_7f4a_7c15))
                .rotate_left(23)
                .wrapping_mul(0x100_0000_01b3)
        }

        /// The 10 single runs open 30 sequences (3 copies per prompt); grouped runs follow, then those with a changing share.
        fn has(&self, gap: CoverageGap) -> bool {
            self.gap == gap
                && self
                    .only_grouped
                    .is_none_or(|grouped| self.opened.saturating_sub(1) / (3 * SPEC_QUALIFICATION_CASES) == usize::from(grouped))
        }

        fn row(&self, s: &mut MapSeq, token: u32) -> Vec<f32> {
            let map = if self.has(CoverageGap::Inert) { 0 } else { self.map };
            s.fold = Self::mix(Self::mix(s.fold, u64::from(token)), map);
            s.rows.push(token);
            assert!(s.rows.len() <= s.capacity, "rows past capacity");
            (0..Self::VOCAB)
                .map(|n| (Self::mix(s.fold, n) % 1009) as f32)
                .collect()
        }

        fn new_share(&mut self) {
            if !std::mem::take(&mut self.asked) { return; }
            self.telemetry.decode_shares_committed += 1;
            self.map += 1;
            self.telemetry.current_epoch += 1;
        }

        fn ruled_set(&mut self) {
            let Some(sets) = &mut self.ruled else { return };
            *sets += 1;
            self.telemetry.decode_sets_ruled = *sets;
            self.telemetry.decode_shares_committed += 1;
            self.map += 1;
            self.telemetry.current_epoch += 1;
        }

        fn tick(&mut self) {
            if !self.held { self.new_share(); }
            self.ticks += 1;
            // At every fifth free boundary the rule has another set.
            if !self.held && self.ticks % 5 == 0 { self.ruled_set(); }
            if self.has(CoverageGap::NoSwaps) || self.ticks % 7 != 0 {
                return;
            }
            if self.held {
                self.telemetry.swaps_deferred_by_pin += 1;
                self.ticks -= 1;
                return;
            }
            self.telemetry.swaps_committed += 1;
            if !self.has(CoverageGap::NoChange) {
                self.map += 1;
                self.telemetry.current_epoch += 1;
            }
        }
    }

    impl Runner for MapHost {
        type Sequence = MapSeq;

        fn open(&mut self, _: usize, capacity: usize) -> Result<MapSeq> {
            self.open += 1;
            self.opened += 1;
            Ok(MapSeq { capacity, ..Default::default() })
        }

        fn prefill(&mut self, _: &mut MapSeq, _: &[u32], _: usize, _: usize) -> Result<Rows> {
            anyhow::bail!("no plain prefill")
        }

        fn step(&mut self, s: &mut [(&mut MapSeq, &[u32])], route: Route) -> Result<Rows> {
            assert!(route == Route::Served && s.len() == 1 && s[0].1.len() == 1);
            let row = self.row(s[0].0, s[0].1[0]);
            self.tick();
            Ok(vec![row])
        }

        fn replayed(&self) -> u64 {
            0
        }

        fn state(&mut self, s: &MapSeq) -> Result<Vec<Part>> {
            Ok(vec![
                Part { name: "fold".into(), sha256: s.fold.to_string() },
                Part { name: "len".into(), sha256: s.rows.len().to_string() },
            ])
        }

        fn retain_on(&mut self, _: Tier) -> Result<()> {
            anyhow::bail!("no snapshots")
        }

        fn retain(&mut self, _: &MapSeq, _: &[u32], _: &[f32]) -> Result<()> {
            anyhow::bail!("no snapshots")
        }

        fn restore(&mut self, _: usize, _: &[u32], _: usize) -> Result<(MapSeq, usize, Option<Vec<f32>>)> {
            anyhow::bail!("no snapshots")
        }

        fn close(&mut self, _: MapSeq) -> Result<()> {
            self.open -= 1;
            Ok(())
        }
    }

    impl Drafting for MapHost {
        type Draft = Option<u32>;

        fn prefill_drafting(&mut self, s: &mut MapSeq, draft: &mut Option<u32>, prompt: &[u32]) -> Result<Vec<f32>> {
            let last = prompt
                .iter()
                .map(|&token| self.row(s, token))
                .last()
                .context("empty prompt")?;
            *draft = Some(most_likely(&last)?);
            self.tick();
            Ok(last)
        }

        fn draft_room(&self, _: &MapSeq) -> Result<usize> {
            Ok(SPEC_QUALIFICATION_MTP_DEPTH)
        }

        fn draft(&mut self, s: &mut [(&MapSeq, &mut Option<u32>, usize)]) -> Result<Vec<Vec<u32>>> {
            assert!(self.held, "drafting on unheld map");
            let mut out = Vec::with_capacity(s.len());
            for (seq, anchor, depth) in s {
                let mut ahead = (*seq).clone();
                ahead.capacity += *depth;
                let mut next = anchor.context("missing anchor")?;
                let right = if self.has(CoverageGap::AllKept) {
                    *depth
                } else if self.has(CoverageGap::NoneKept) {
                    0
                } else {
                    self.drafts % (SPEC_QUALIFICATION_MTP_DEPTH + 1)
                };
                let mut tokens = Vec::with_capacity(*depth);
                for at in 0..*depth {
                    next = most_likely(&self.row(&mut ahead, next))?;
                    tokens.push(if at < right { next } else { (next + 1) % Self::VOCAB as u32 });
                }
                self.drafts += 1;
                out.push(tokens);
            }
            Ok(out)
        }

        fn verify(&mut self, s: &mut [(&mut MapSeq, &[u32])]) -> Result<Rows> {
            assert!(self.held, "verifying on unheld map");
            self.verified = s.iter().map(|(seq, _)| (**seq).clone()).collect();
            let mut out = Rows::new();
            for (seq, tokens) in s.iter_mut() {
                out.extend(tokens.iter().map(|&token| self.row(seq, token)));
            }
            Ok(out)
        }

        fn commit_kept(&mut self, s: &mut [map_lossless::Kept<'_, MapSeq, Option<u32>>]) -> Result<()> {
            for (item, before) in s.iter_mut().zip(std::mem::take(&mut self.verified)) {
                *item.sequence = before;
                for &token in &item.rows[..item.keep] {
                    self.row(item.sequence, token);
                }
                *item.draft = Some(item.next);
            }
            self.tick();
            Ok(())
        }

        fn hold_map(&mut self, hold: bool) -> Result<()> {
            assert_ne!(self.held, hold, "nested hold_map");
            self.held = hold;
            Ok(())
        }

        fn ask_share(&mut self, _: usize) -> Result<()> {
            ensure!(self.ruled.is_none(), "a share is asked for while the rule decides");
            self.asked = true;
            Ok(())
        }

        fn take_share(&mut self) -> Result<OnlineCacheTelemetry> {
            assert!(!self.held, "a boundary while a round holds the map");
            self.new_share();
            self.ruled_set();
            Ok(self.telemetry)
        }

        fn rule(&mut self, start: bool) -> Result<Ruled> {
            if start {
                ensure!(self.ruled.is_none(), "the rule begins once");
                self.ruled = Some(0);
            }
            let sets = self.ruled.context("no rule decides")?;
            Ok(Ruled { kept: 1.0 / (1 + sets) as f64, sets, trip_known: true, decided: 1, layers: 1, ..Default::default() })
        }

        fn swaps(&mut self, commit: bool) -> Result<OnlineCacheTelemetry> {
            if commit {
                self.tick();
            }
            Ok(self.telemetry)
        }
    }

    #[test]
    fn map_lossless_judges_single_and_grouped_coverage_separately() -> Result<()> {
        let base = valid_base_prompts();
        // Full 10-prompt suite passes cleanly when both single and grouped runs cover all events.
        let mut healthy = MapHost::new(CoverageGap::None, None);
        let report = run_map_lossless_with(&mut healthy, &base, SPEC_QUALIFICATION_MTP_DEPTH, 16, 2048)?;
        // 10 single runs + single coverage + 3 grouped runs (4 + 4 + 2) + grouped coverage = 15 checks, and the last 4 twice
        // more, with a changing share and with the rule for it.
        assert_eq!((report.checks.len(), healthy.open, healthy.held), (23, 0, false));
        assert!(report.checks.iter().all(|c| c.gated && c.pass));
        assert!(report.checks[10].name.starts_with("the single runs had something to find"));
        assert!(report.checks[10].name.contains("150 kept rows"));
        assert!(report.checks[10].name.contains("rounds of up to 4 rows"));
        assert!(report.checks[14].name.starts_with("the grouped runs had something to find"));
        assert!(report.checks[14].name.contains("150 kept rows"));
        assert!(report.checks[14].name.contains("rounds of up to 16 rows"));
        assert!(report.checks[18].name.starts_with("the changing-share runs had something to find"));
        assert!(report.checks[22].name.starts_with("the rule runs had something to find"));

        // Minimum qualification steps=5 decodes 4 rows behind each prompt and still reaches full depth=3.
        let mut min_steps = MapHost::new(CoverageGap::None, None);
        let min_report = run_map_lossless_with(
            &mut min_steps,
            &base,
            SPEC_QUALIFICATION_MTP_DEPTH,
            SPEC_MIN_QUALIFICATION_STEPS,
            2048,
        )?;
        assert!(min_report.checks[10].name.contains("40 kept rows") && min_report.checks[10].name.contains("rounds of up to 4 rows"));
        assert!(min_report.checks[14].name.contains("40 kept rows") && min_report.checks[14].name.contains("rounds of up to 16 rows"));

        // Single and grouped runs together cover every event, yet one kind alone is missing one:
        // NemoChonk's old aggregate check would pass all 10 cases, while the shared driver fails each.
        for gap in [
            CoverageGap::NoSwaps,
            CoverageGap::NoChange,
            CoverageGap::Inert,
            CoverageGap::AllKept,
            CoverageGap::NoneKept,
        ] {
            for (only_grouped, expected_kind) in [(false, "the single runs"), (true, "the grouped runs")] {
                let mut host = MapHost::new(gap, Some(only_grouped));
                let err = run_map_lossless_with(&mut host, &base, SPEC_QUALIFICATION_MTP_DEPTH, 16, 2048)
                    .expect_err(&format!("{gap:?} missing in {expected_kind} must fail"));
                let msg = format!("{err:#}");
                assert!(
                    msg.contains(&format!("{expected_kind} had something to find")),
                    "{gap:?} in {expected_kind}: unexpected error {msg}"
                );
                assert_eq!((host.open, host.held), (0, false), "{gap:?} in {expected_kind} leaked state");
            }
        }
        Ok(())
    }

    #[test]
    fn map_draft_room_clamps_to_bms_page_boundary() {
        for len in [0, 1, 60, 61, 62, 63, 64, 127] {
            assert_eq!(map_draft_room(3, false, len), 3);
        }
        assert_eq!(map_draft_room(3, true, 0), 3);
        assert_eq!(map_draft_room(3, true, 60), 3);
        assert_eq!(map_draft_room(3, true, 61), 2);
        assert_eq!(map_draft_room(3, true, 62), 1);
        assert_eq!(map_draft_room(3, true, 63), 0);
        assert_eq!(map_draft_room(3, true, 64), 3);
        assert_eq!(map_draft_room(3, true, 127), 0);
    }
}
