//! Golden-only deterministic ordered decode-graph census for `qwen4_moe`.
//!
//! Operates strictly on the sealed 1-RTX / 0-Spark / all-local / FP8-GQA-KV /
//! original-core / no-MTP / no-vision / single-wave / 64-decode-row trial route
//! (`<= 4 GiB` explicit trial cap charged once pre-KV via the shared `#335`
//! `QwenMoe` solver). Never reachable from `serve-qwen4` or `cuteafd plan`,
//! never populates `qwen4_moe_working_set`, and fails closed on any eager
//! fallback, donor rekey/eviction, unmeasured/pending capture, hard stop,
//! measurement failure, or logits/state parity drift.

use anyhow::{ensure, Context, Result};
use cuteafd_core::GqaRowServingLayout;
use cuteafd_loader::families::qwen4::{config::Qwen4Architecture, Qwen4Attention, Qwen4Config};
use cuteafd_loader::placement::families::qwen4::moe_plan::{MountMode, DECODE_ROWS};
use cuteafd_loader::placement::Onboard;
use cuteafd_loader::plan::checkpoint::CoreView;
use cuteafd_loader::serving_capacity::qwen_graphs::{
    QWEN4_MOE_GRAPH_CENSUS_TRIAL_CAP_MAX, QWEN_MIN_PAGE_STRIDE,
};
use serde::Serialize;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use super::engine::{Allocator, Qwen4Engine, PAGE_ROWS, UNIT_PAGES, UNIT_ROWS};
use crate::shared::decode_graph::device::{
    attach_diagnostic_observer, detach_diagnostic_observer, diagnostic_step_begin,
    observe_completed_cycle_diagnostic, observe_seed_diagnostic,
};
use crate::shared::decode_graph::observer::{
    resolve_cuda_device_uuid, CompletedCycleObservation, DiagnosticObserver, ObserverConfig,
    ObserverStats,
};

pub(crate) const SHORT_PREFILL_TOKENS: usize = 32;
pub(crate) const LONG_PREFILL_TOKENS: usize = 2100;
pub(crate) const MIN_CENSUS_TOKENS: usize = 2140;
pub(crate) const MIN_CENSUS_MAX_ROWS: usize = 4;
pub(crate) const MAX_CENSUS_ROWS: usize = 16;

/// Validated golden-only `qwen4_moe` graph-census trial request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MoeGraphCensusRequest {
    pub trial_cap_bytes: u64,
    pub jsonl_path: PathBuf,
    pub max_rows: usize,
    pub verify_rows: Vec<usize>,
    pub isolate_captures: bool,
}

/// Validate golden-only CLI arguments and shape invariants for the `qwen4_moe`
/// graph-census trial mode before touching CUDA or allocating device memory.
pub(crate) fn validate_moe_graph_census_args(
    args: &super::GoldenArgs,
    cfg: &Qwen4Config,
) -> Result<MoeGraphCensusRequest> {
    let trial_cap_bytes = args
        .graph_census_trial_cap
        .context("missing --graph-census-trial-cap")?
        .0;
    ensure!(
        trial_cap_bytes > 0 && trial_cap_bytes <= QWEN4_MOE_GRAPH_CENSUS_TRIAL_CAP_MAX,
        "Qwen4 MoE --graph-census-trial-cap must be in 1..={QWEN4_MOE_GRAPH_CENSUS_TRIAL_CAP_MAX} B (4 GiB), got {trial_cap_bytes} B"
    );
    ensure!(
        cfg.architecture == Qwen4Architecture::Moe,
        "--graph-census-trial-cap is restricted to qwen4_moe checkpoints (got {})",
        cfg.family_id()
    );
    ensure!(
        args.engine.core_view == CoreView::Original,
        "Qwen4 MoE graph-census trial mode requires --core-view original (got {})",
        args.engine.core_view.name()
    );
    ensure!(
        args.engine.decode_graphs,
        "Qwen4 MoE graph-census trial mode requires --decode-graphs true"
    );
    ensure!(
        args.engine.split_device.is_none(),
        "Qwen4 MoE graph-census trial mode is restricted to 1 RTX (--split-device is forbidden)"
    );
    ensure!(
        args.engine.peers.is_none(),
        "Qwen4 MoE graph-census trial mode is restricted to 0 Sparks (--peers is forbidden)"
    );
    ensure!(
        args.engine.local_experts && !args.engine.shared_only && args.engine.expert_window.is_none(),
        "Qwen4 MoE graph-census trial mode requires all-local routed experts (--local-experts without --shared-only or --expert-window)"
    );
    if let Some(onboard) = args.engine.onboard {
        match onboard.resolve(cfg.layers) {
            Onboard::Auto => {}
            Onboard::Layers(count) if count == cfg.layers => {}
            Onboard::Layers(count) => anyhow::bail!(
                "Qwen4 MoE graph-census trial mode requires all {} routed layers local on RTX (got {count})",
                cfg.layers
            ),
        }
    }
    ensure!(
        args.engine.mtp == 0,
        "Qwen4 MoE graph-census trial mode requires MTP off (--mtp 0)"
    );
    ensure!(
        args.engine.kv_format == GqaRowServingLayout::Fp8,
        "Qwen4 MoE graph-census trial mode requires --gqa-kv-cache fp8 (got {})",
        args.engine.kv_format
    );
    ensure!(
        args.engine.prefill_waves <= 1,
        "Qwen4 MoE graph-census trial mode requires single-wave prefill (--prefill-waves 0 or 1, got {})",
        args.engine.prefill_waves
    );
    ensure!(
        args.engine.planner_media_weights.is_none() && args.engine.planner_media_cache_bytes == 0,
        "Qwen4 MoE graph-census trial mode forbids vision/media state"
    );
    ensure!(
        !crate::shared::decode_graph::donor_always(),
        "Qwen4 MoE graph-census trial mode forbids --graph-donor-always (requires pressure-only donors)"
    );
    ensure!(
        !args.replay_check
            && args.packed_check.is_none()
            && !args.nll
            && args.save_logits.is_none()
            && args.window.is_none()
            && args.prefill.is_none()
            && !args.teacher_force
            && args.spec_keep.is_none()
            && args.mtp_oracle.is_none()
            && args.token_check.is_none()
            && args.spec_decode.is_none()
            && args.resume_at.is_empty()
            && args.bench_decode == 0
            && args.bench_prefill == 0
            && !args.wide_batch,
        "Qwen4 MoE --graph-census-trial-cap cannot be combined with other golden modes"
    );
    ensure!(
        (MIN_CENSUS_MAX_ROWS..=MAX_CENSUS_ROWS).contains(&args.graph_census_max_rows),
        "Qwen4 MoE --graph-census-max-rows must be in {MIN_CENSUS_MAX_ROWS}..={MAX_CENSUS_ROWS} (got {})",
        args.graph_census_max_rows
    );
    ensure!(
        args.engine.slots >= args.graph_census_max_rows,
        "Qwen4 MoE graph-census requires --slots >= --graph-census-max-rows ({} < {})",
        args.engine.slots,
        args.graph_census_max_rows
    );
    let mut verify_seen = BTreeSet::new();
    for &width in &args.graph_census_verify_rows {
        ensure!(
            (1..=MAX_CENSUS_ROWS).contains(&width),
            "Qwen4 MoE --graph-census-verify-rows entries must be in 1..={MAX_CENSUS_ROWS} (got {width})"
        );
        ensure!(
            verify_seen.insert(width),
            "Qwen4 MoE --graph-census-verify-rows contains duplicate width {width}"
        );
    }
    let verify_rows: Vec<usize> = verify_seen.into_iter().collect();

    // Validate the complete MoE startup contract (whole-layer, BF16 core, 64 decode rows, etc.).
    let startup = super::validate_moe_startup_args(&args.engine, cfg, false, MountMode::DirectMount)?;
    ensure!(
        startup.shape.rtx == 1
            && startup.shape.sparks == 0
            && !startup.shape.mtp
            && !startup.shape.vision
            && startup.shape.graphs
            && startup.shape.prefill_waves == 1
            && startup.shape.decode_rows == DECODE_ROWS
            && startup.shape.separate_prefill_slot
            && startup.shape.kv_format == GqaRowServingLayout::Fp8,
        "Qwen4 MoE startup shape violates golden graph-census trial eligibility"
    );

    let jsonl_path = args
        .graph_census_jsonl
        .clone()
        .context("Qwen4 MoE --graph-census-trial-cap requires --graph-census-jsonl <ABSOLUTE_NEW_PATH>")?;
    ensure!(
        jsonl_path.is_absolute(),
        "Qwen4 MoE --graph-census-jsonl must be an absolute path: {}",
        jsonl_path.display()
    );
    ensure!(
        jsonl_path.parent().is_some_and(Path::is_dir),
        "Qwen4 MoE --graph-census-jsonl parent directory must exist: {}",
        jsonl_path.display()
    );
    ensure!(
        !jsonl_path.try_exists()?,
        "Qwen4 MoE --graph-census-jsonl must point to a new file (refusing to overwrite {})",
        jsonl_path.display()
    );

    Ok(MoeGraphCensusRequest {
        trial_cap_bytes,
        jsonl_path,
        max_rows: args.graph_census_max_rows,
        verify_rows,
        isolate_captures: args.graph_census_isolate_captures,
    })
}

/// Phase group of one ordered census case, separating the base W1 rows (`1..=4`),
/// QSA table stride variants within the admitted pool/context, optional extended
/// rows (`5..=16`), and explicit target-only verify widths.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum GraphCensusPhaseGroup {
    W1Base,
    W1QsaStrides,
    ExtendedDecode,
    VerifyTargetOnly,
}

impl GraphCensusPhaseGroup {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::W1Base => "w1_base",
            Self::W1QsaStrides => "w1_qsa_strides",
            Self::ExtendedDecode => "extended_decode",
            Self::VerifyTargetOnly => "verify_target_only",
        }
    }
}

/// One deterministic ordered case in the graph-census schedule.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct GraphCensusCase {
    pub group: GraphCensusPhaseGroup,
    pub label: String,
    pub prefill: usize,
    pub sequences: usize,
    pub width: usize,
    pub spec: bool,
    pub admit_capacity: usize,
    pub expected_long: bool,
    pub expected_page_stride: usize,
    pub expected_pool_stride: usize,
    pub expected_new_captures: u64,
    pub expected_capture_pass_hits: u64,
}

impl GraphCensusCase {
    pub fn rows(&self) -> usize {
        self.sequences * self.width
    }
}

/// Deterministic ordered census schedule derived purely from model geometry,
/// admitted pool/context/slots, and the bounded request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct GraphCensusPlan {
    pub total_segments: u64,
    pub total_expected_captures: u64,
    pub cases: Vec<GraphCensusCase>,
}

/// Key tuple mirroring `engine::GraphKey` for exact per-case capture/hit accounting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct PlannedSegmentKey {
    segment: usize,
    rows: usize,
    spec: bool,
    head: bool,
    long: bool,
    page_width: usize,
    page_stride: usize,
    pool_stride: usize,
}

/// Build the deterministic ordered graph-census schedule for `qwen4_moe`.
/// Covers `rows 1..=4` short (`< 2051`) and long (`> 2051`), QSA table stride
/// geometry variants fitting the admitted `(pool, max_context)` without inflating
/// the requested pool, optional bounded `5..=max_rows`, and optional target verify rows.
pub(crate) fn build_plan(
    cfg: &Qwen4Config,
    pages: usize,
    pool_pages: usize,
    max_context: usize,
    slots: usize,
    token_count: usize,
    request: &MoeGraphCensusRequest,
) -> Result<GraphCensusPlan> {
    ensure!(
        cfg.architecture == Qwen4Architecture::Moe,
        "graph census plan requires Qwen4Architecture::Moe"
    );
    ensure!(
        token_count >= MIN_CENSUS_TOKENS,
        "Qwen4 MoE graph census requires at least {MIN_CENSUS_TOKENS} real fixture tokens (got {token_count})"
    );
    ensure!(
        max_context >= MIN_CENSUS_TOKENS,
        "Qwen4 MoE graph census requires max_context >= {MIN_CENSUS_TOKENS} (got {max_context})"
    );
    ensure!(
        slots >= request.max_rows,
        "Qwen4 MoE graph census requires slots ({slots}) >= max_rows ({})",
        request.max_rows
    );
    ensure!(pages > 0 && pool_pages > 0, "Qwen4 MoE graph census requires a nonzero KV pool");

    let dense_context = cfg.dense_context();
    ensure!(
        SHORT_PREFILL_TOKENS + MAX_CENSUS_ROWS <= dense_context
            && LONG_PREFILL_TOKENS + 1 > dense_context,
        "Qwen4 MoE census prefill bounds disagree with dense_context={dense_context}"
    );
    let total_segments = (cfg.layers + 1) as u64;
    let mut seen: BTreeSet<PlannedSegmentKey> = BTreeSet::new();
    let mut cases = Vec::new();

    let mut push_case = |group: GraphCensusPhaseGroup,
                         prefill: usize,
                         sequences: usize,
                         width: usize,
                         spec: bool,
                         admit_capacity: usize|
     -> Result<bool> {
        let rows = sequences * width;
        let units = admit_capacity.div_ceil(UNIT_ROWS);
        ensure!(
            admit_capacity <= max_context && prefill + width < admit_capacity,
            "census case capacity {admit_capacity} invalid for prefill={prefill}, width={width}, max_context={max_context}"
        );
        ensure!(
            sequences <= slots && sequences * units <= pool_pages,
            "census case (group={:?}, prefill={prefill}, sequences={sequences}, admit_capacity={admit_capacity}) needs {} units across {sequences} slots, exceeding admitted pool ({pool_pages} units, {slots} slots) without inflating pool",
            group,
            sequences * units
        );
        let live_tokens = prefill + width;
        let expected_long = live_tokens > dense_context;
        let allocated = |n, unit| crate::shared::context::decode_allocation_units(n, live_tokens, unit);
        let seq_pages = units * UNIT_PAGES;
        let page_stride = allocated(seq_pages, PAGE_ROWS)
            .next_power_of_two()
            .max(QWEN_MIN_PAGE_STRIDE)
            .min(pages);
        let pool_stride = allocated(units, UNIT_ROWS)
            .next_power_of_two()
            .min(pool_pages);

        let mut new_captures = 0u64;
        for segment in 0..=cfg.layers {
            let attn = cfg.attention.get(segment).copied();
            let full = attn == Some(Qwen4Attention::Full);
            let key = PlannedSegmentKey {
                segment,
                rows,
                spec: attn.is_some() && spec,
                head: attn.is_none(),
                long: full && expected_long,
                page_width: if full { page_stride } else { 0 },
                page_stride: if full { page_stride } else { 0 },
                pool_stride: if full && expected_long { pool_stride } else { 0 },
            };
            if seen.insert(key) {
                new_captures += 1;
            }
        }
        if new_captures == 0 {
            return Ok(false);
        }
        let ctx_tag = if expected_long { "long" } else { "short" };
        let kind_tag = if spec { "verify" } else { "decode" };
        let effective_pool_stride = if expected_long { pool_stride } else { 0 };
        let label = format!("{ctx_tag}_{kind_tag}_r{rows}_ps{page_stride}_pl{effective_pool_stride}");
        cases.push(GraphCensusCase {
            group,
            label,
            prefill,
            sequences,
            width,
            spec,
            admit_capacity,
            expected_long,
            expected_page_stride: page_stride,
            expected_pool_stride: effective_pool_stride,
            expected_new_captures: new_captures,
            expected_capture_pass_hits: total_segments - new_captures,
        });
        Ok(true)
    };

    // 1. W1 base core: rows 1..=4 short (< 2051), then rows 1..=4 long (> 2051).
    for r in 1..=MIN_CENSUS_MAX_ROWS {
        let added = push_case(
            GraphCensusPhaseGroup::W1Base,
            SHORT_PREFILL_TOKENS,
            r,
            1,
            false,
            SHORT_PREFILL_TOKENS + 2,
        )?;
        ensure!(added, "expected novel captures for W1 base short rows={r}");
    }
    for r in 1..=MIN_CENSUS_MAX_ROWS {
        let added = push_case(
            GraphCensusPhaseGroup::W1Base,
            LONG_PREFILL_TOKENS,
            r,
            1,
            false,
            LONG_PREFILL_TOKENS + 2,
        )?;
        ensure!(added, "expected novel captures for W1 base long rows={r}");
    }

    // 2. W1 QSA table stride geometry variants within the admitted (max_context, pool)
    //    without artificially inflating the requested pool:
    //    e.g., for context=8192 & pool=32768, admit_capacity=4352 (17 units -> page_stride=128, pool_stride=32).
    let mut stride_units = (QWEN_MIN_PAGE_STRIDE / UNIT_PAGES) + 1; // 17 units = 4352 tokens -> page_stride=128
    while stride_units * UNIT_ROWS <= max_context && stride_units <= pool_pages {
        let cap = stride_units * UNIT_ROWS;
        for r in 1..=MIN_CENSUS_MAX_ROWS {
            if r * stride_units <= pool_pages {
                let _ = push_case(
                    GraphCensusPhaseGroup::W1QsaStrides,
                    SHORT_PREFILL_TOKENS,
                    r,
                    1,
                    false,
                    cap,
                )?;
            }
        }
        for r in 1..=MIN_CENSUS_MAX_ROWS {
            if r * stride_units <= pool_pages {
                let _ = push_case(
                    GraphCensusPhaseGroup::W1QsaStrides,
                    LONG_PREFILL_TOKENS,
                    r,
                    1,
                    false,
                    cap,
                )?;
            }
        }
        let next_units = (stride_units - 1).saturating_mul(2).saturating_add(1);
        if next_units <= stride_units {
            break;
        }
        stride_units = next_units;
    }

    // 3. Optional bounded extended decode rows (5..=max_rows) short + long.
    for r in (MIN_CENSUS_MAX_ROWS + 1)..=request.max_rows {
        let added = push_case(
            GraphCensusPhaseGroup::ExtendedDecode,
            SHORT_PREFILL_TOKENS,
            r,
            1,
            false,
            SHORT_PREFILL_TOKENS + 2,
        )?;
        ensure!(added, "expected novel captures for extended short rows={r}");
    }
    for r in (MIN_CENSUS_MAX_ROWS + 1)..=request.max_rows {
        let added = push_case(
            GraphCensusPhaseGroup::ExtendedDecode,
            LONG_PREFILL_TOKENS,
            r,
            1,
            false,
            LONG_PREFILL_TOKENS + 2,
        )?;
        ensure!(added, "expected novel captures for extended long rows={r}");
    }

    // 4. Optional target-only multi-row verify widths (explicitly distinct from MTP generation proof).
    for &w in &request.verify_rows {
        let added = push_case(
            GraphCensusPhaseGroup::VerifyTargetOnly,
            SHORT_PREFILL_TOKENS,
            1,
            w,
            true,
            SHORT_PREFILL_TOKENS + w + 1,
        )?;
        ensure!(added, "expected novel captures for short verify width={w}");
    }
    for &w in &request.verify_rows {
        let added = push_case(
            GraphCensusPhaseGroup::VerifyTargetOnly,
            LONG_PREFILL_TOKENS,
            1,
            w,
            true,
            LONG_PREFILL_TOKENS + w + 1,
        )?;
        ensure!(added, "expected novel captures for long verify width={w}");
    }

    let total_expected_captures = seen.len() as u64;
    Ok(GraphCensusPlan { total_segments, total_expected_captures, cases })
}

/// Summary emitted on completion of a golden-only `qwen4_moe` graph census.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct GraphCensusSummary {
    pub status: &'static str,
    pub trial_cap_bytes: u64,
    pub admitted_reserve_bytes: u64,
    pub pool_tokens: usize,
    pub max_context: usize,
    pub slots: usize,
    pub prefill_rows: usize,
    pub decode_rows: usize,
    pub fixture_token_count: usize,
    pub fixture_sha256: String,
    pub isolate_captures: bool,
    pub w1_base_high_water_charged_bytes: u64,
    pub w1_full_high_water_charged_bytes: u64,
    pub w1_max_observed_complete_step_growth_bytes: u64,
    pub overall_high_water_charged_bytes: u64,
    pub final_raw_level_bytes: Option<u64>,
    pub observer: ObserverStats,
    pub cases_planned: usize,
    pub cases_completed: usize,
    pub total_expected_captures: u64,
    pub total_captures: u64,
    pub total_hits: u64,
    pub total_eager_runs: u64,
    pub total_evictions: u64,
    pub total_donor_rekeys: u64,
    pub parity_all_bit_identical: bool,
    pub note: &'static str,
}

fn new_session_id() -> String {
    let millis = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis());
    format!("qwen4-moe-census-pid{}-{millis}", std::process::id())
}

/// Guard owning an attached `DiagnosticObserver` for one census session.
/// Guarantees that the observer is detached once on every exit path (normal
/// completion, body error, summary serialization/write failure, or stack unwind
/// after a panic) and that a single terminal JSONL record (`"summary"` or
/// `"failure"`) is emitted whenever the underlying writer is still writable.
struct CensusObserverSession {
    device_id: i32,
    trial_cap_bytes: u64,
    detached: Option<DiagnosticObserver>,
    terminal_written: bool,
}

impl CensusObserverSession {
    fn attach(device_id: i32, trial_cap_bytes: u64, observer: DiagnosticObserver) -> Result<Self> {
        attach_diagnostic_observer(device_id, observer)?;
        Ok(Self {
            device_id,
            trial_cap_bytes,
            detached: None,
            terminal_written: false,
        })
    }

    fn write_failure(detached: &mut DiagnosticObserver, trial_cap_bytes: u64, error_msg: String) {
        let _ = detached.write_terminal_json(
            "failure",
            serde_json::json!({
                "status": "failed",
                "error": error_msg,
                "trial_cap_bytes": trial_cap_bytes,
                "largest_isolated_single_capture_growth_bytes": serde_json::Value::Null,
                "observer": detached.stats(),
            }),
        );
    }

    fn emit_failure(&mut self, error_msg: String) {
        if self.terminal_written {
            return;
        }
        self.terminal_written = true;
        if let Some(obs) = self.detached.as_mut() {
            Self::write_failure(obs, self.trial_cap_bytes, error_msg);
        }
    }

    /// Detach the diagnostic observer once and write either the terminal
    /// `"summary"` record (on success) or the terminal `"failure"` record (on
    /// body error or summary construction/serialization error).
    fn finish<T, F>(mut self, body_result: Result<T>, build_summary: F) -> Result<GraphCensusSummary>
    where
        F: FnOnce(T, ObserverStats) -> Result<GraphCensusSummary>,
    {
        self.detached = detach_diagnostic_observer(self.device_id);
        match body_result {
            Ok(body) => {
                let Some(stats) = self.detached.as_ref().map(DiagnosticObserver::stats) else {
                    self.terminal_written = true;
                    anyhow::bail!("Qwen4 MoE diagnostic observer disappeared before summary");
                };
                match build_summary(body, stats).and_then(|summary| {
                    let value = serde_json::to_value(&summary)?;
                    let line = serde_json::to_string(&summary)?;
                    Ok((summary, value, line))
                }) {
                    Ok((summary, value, line)) => {
                        self.terminal_written = true;
                        let obs = self
                            .detached
                            .as_mut()
                            .expect("detached observer verified present above");
                        obs.write_terminal_json("summary", value)?;
                        println!("qwen4_moe graph census summary: {line}");
                        Ok(summary)
                    }
                    Err(error) => {
                        self.emit_failure(format!("{error:#}"));
                        Err(error)
                    }
                }
            }
            Err(error) => {
                self.emit_failure(format!("{error:#}"));
                Err(error)
            }
        }
    }
}

impl Drop for CensusObserverSession {
    fn drop(&mut self) {
        if !self.terminal_written {
            let obs = self
                .detached
                .take()
                .or_else(|| detach_diagnostic_observer(self.device_id));
            if let Some(mut obs) = obs {
                let error_msg = if std::thread::panicking() {
                    "Qwen4 MoE graph census panicked before completion".to_owned()
                } else {
                    "Qwen4 MoE graph census exited unexpectedly before completion".to_owned()
                };
                Self::write_failure(&mut obs, self.trial_cap_bytes, error_msg);
            }
            self.terminal_written = true;
        }
    }
}

struct CensusRunMetrics {
    w1_base_hw: u64,
    w1_full_hw: u64,
    w1_max_step: u64,
    cases_completed: usize,
    last_obs: CompletedCycleObservation,
}

/// Execute the deterministic ordered graph-census golden diagnostic on a live
/// 1-RTX `Qwen4Engine` admitted through `QwenMoe::with_golden_graph_census_trial_cap`.
pub(crate) fn run(
    engine: &Qwen4Engine<'_>,
    tokens: &[u32],
    fixture_sha256: &str,
    request: &MoeGraphCensusRequest,
) -> Result<GraphCensusSummary> {
    ensure!(
        engine.cfg.architecture == Qwen4Architecture::Moe
            && engine.use_graphs
            && engine.weights.layers.len() == engine.cfg.layers
            && engine.weights.mtp.is_none()
            && !engine.has_sparks()
            && engine.kv_format == GqaRowServingLayout::Fp8,
        "Qwen4 MoE graph census requires 1-RTX all-local FP8-KV no-MTP MoE engine with graphs enabled"
    );
    let device_id = engine.primary_device_id()?;
    let plan = build_plan(
        &engine.cfg,
        engine.pages,
        engine.pool_pages,
        engine.max_context,
        engine.slots,
        tokens.len(),
        request,
    )?;

    engine.prepare_serving_workspaces()?;
    let reserves = engine.configure_graph_cache()?;
    ensure!(
        reserves == [request.trial_cap_bytes],
        "Qwen4 MoE graph census expected exact admitted trial reserve [{}], got {reserves:?}",
        request.trial_cap_bytes
    );

    let info = engine.library.cuda_device_info(device_id)?;
    ensure!(
        info.compute_capability_major == 12 && info.compute_capability_minor == 0,
        "Qwen4 MoE graph census requires SM120 (got sm_{}{})",
        info.compute_capability_major,
        info.compute_capability_minor
    );
    let sm = format!("sm_{}{}", info.compute_capability_major, info.compute_capability_minor);
    let device_uuid = resolve_cuda_device_uuid(device_id)?;
    let observer = DiagnosticObserver::to_file(
        ObserverConfig {
            session_id: new_session_id(),
            family: "qwen4_moe".into(),
            site: "qwen4_moe.segment".into(),
            rank: 0,
            device: device_id,
            device_uuid,
            sm,
            isolate_captures: request.isolate_captures,
        },
        &request.jsonl_path,
    )?;
    let session = CensusObserverSession::attach(device_id, request.trial_cap_bytes, observer)?;

    let body_result: Result<CensusRunMetrics> = (|| {
        engine.warm_decode_graphs(engine.slots, false)?;
        let seed_obs = observe_seed_diagnostic(engine.library, device_id)?;
        seed_obs.validate_census_step(0, 0, true)?;

        let mut w1_base_hw = 0u64;
        let mut w1_full_hw = 0u64;
        let mut w1_max_step = 0u64;
        let mut cases_completed = 0usize;
        let mut last_obs = seed_obs;

        for case in &plan.cases {
            let mut allocator = Allocator::new(engine.pages, engine.slots, &engine.cfg);
            let mut placements: Vec<_> = (0..case.sequences)
                .map(|_| allocator.admit(case.admit_capacity))
                .collect::<Result<_>>()?;
            for placement in &mut placements {
                for chunk in tokens[..case.prefill].chunks(engine.prefill_rows) {
                    engine.prefill_device(placement, chunk, None, None, 1)?;
                }
            }
            let original = placements.clone();
            let buffers = engine.census_state_buffers();
            let before = engine.snapshot_device_buffers(&buffers)?;
            let input = &tokens[case.prefill..case.prefill + case.width];

            // 1. Eager reference pass from exact prefilled state.
            let mut eager_groups: Vec<_> = placements.iter_mut().map(|p| (p, input)).collect();
            let eager_logits = engine
                .verify_device_ungraphed(&mut eager_groups, case.spec)?
                .context("Qwen4 MoE graph census eager logits missing")?
                .to_host(engine.library)?;
            let eager_state = engine.snapshot_device_buffers(&buffers)?;

            // 2. Capture pass (pass 0) + exact Replay pass (pass 1) from identical restored state.
            for pass in 0..2 {
                let is_replay = pass == 1;
                engine.restore_device_buffers(&buffers, &before)?;
                placements = original.clone();
                let phase = format!(
                    "{}:{}:{}",
                    case.group.as_str(),
                    case.label,
                    if is_replay { "replay" } else { "capture" }
                );
                engine.drain_state()?;
                engine.poll_graph_cycles()?;
                let step_start = diagnostic_step_begin(engine.library, device_id, &phase)?;
                let mut groups: Vec<_> = placements.iter_mut().map(|p| (p, input)).collect();
                let logits = engine
                    .verify_device(&mut groups, case.spec)?
                    .with_context(|| format!("{phase}: graphed logits missing"))?;
                let graphed_logits = logits.to_host(engine.library)?;
                engine.verify_graphed_greedy(&logits, &graphed_logits, case.rows())?;
                engine.drain_state()?;
                engine.poll_graph_cycles()?;
                let obs = observe_completed_cycle_diagnostic(
                    engine.library,
                    device_id,
                    "completed_cycle",
                    &step_start,
                )?;
                let (exp_caps, exp_hits) = if is_replay {
                    (0, plan.total_segments)
                } else {
                    (case.expected_new_captures, case.expected_capture_pass_hits)
                };
                obs.validate_census_step(exp_caps, exp_hits, is_replay)?;

                ensure!(
                    eager_logits.len() == graphed_logits.len()
                        && eager_logits
                            .iter()
                            .zip(&graphed_logits)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{phase}: graphed logits diverged from eager control"
                );
                ensure!(
                    engine.snapshot_device_buffers(&buffers)? == eager_state,
                    "{phase}: graphed persistent cache/state bytes diverged from eager control"
                );

                if matches!(case.group, GraphCensusPhaseGroup::W1Base) {
                    w1_base_hw = w1_base_hw.max(obs.charged_after_bytes);
                    w1_full_hw = w1_full_hw.max(obs.charged_after_bytes);
                    w1_max_step = w1_max_step.max(obs.step_arena_growth_bytes);
                } else if matches!(case.group, GraphCensusPhaseGroup::W1QsaStrides) {
                    w1_full_hw = w1_full_hw.max(obs.charged_after_bytes);
                    w1_max_step = w1_max_step.max(obs.step_arena_growth_bytes);
                }
                last_obs = obs;
            }
            cases_completed += 1;
            println!(
                "qwen4_moe graph census [{}/{}] {}: 0 state bytes differ, logits bit-identical, charged={} B, step_growth={} B, graphs={}",
                cases_completed,
                plan.cases.len(),
                case.label,
                last_obs.charged_after_bytes,
                last_obs.step_arena_growth_bytes,
                engine.captured_graphs(),
            );
        }

        engine.drain_state()?;
        ensure!(
            last_obs.counters_total.captures == plan.total_expected_captures,
            "Qwen4 MoE graph census settled {} total captures, expected {}",
            last_obs.counters_total.captures,
            plan.total_expected_captures
        );
        Ok(CensusRunMetrics {
            w1_base_hw,
            w1_full_hw,
            w1_max_step,
            cases_completed,
            last_obs,
        })
    })();

    session.finish(body_result, |metrics, stats| {
        Ok(GraphCensusSummary {
            status: "ok",
            trial_cap_bytes: request.trial_cap_bytes,
            admitted_reserve_bytes: reserves[0],
            pool_tokens: engine.pages * PAGE_ROWS,
            max_context: engine.max_context,
            slots: engine.slots,
            prefill_rows: engine.prefill_rows,
            decode_rows: engine.decode_rows,
            fixture_token_count: tokens.len(),
            fixture_sha256: fixture_sha256.to_owned(),
            isolate_captures: request.isolate_captures,
            w1_base_high_water_charged_bytes: metrics.w1_base_hw,
            w1_full_high_water_charged_bytes: metrics.w1_full_hw,
            w1_max_observed_complete_step_growth_bytes: metrics.w1_max_step,
            overall_high_water_charged_bytes: stats.high_water_charged_bytes,
            final_raw_level_bytes: metrics.last_obs.raw_level_after_bytes,
            observer: stats,
            cases_planned: plan.cases.len(),
            cases_completed: metrics.cases_completed,
            total_expected_captures: plan.total_expected_captures,
            total_captures: metrics.last_obs.counters_total.captures,
            total_hits: metrics.last_obs.counters_total.hits,
            total_eager_runs: metrics.last_obs.counters_total.eager_runs,
            total_evictions: metrics.last_obs.counters_total.evictions,
            total_donor_rekeys: metrics.last_obs.counters_total.donor_rekeys,
            parity_all_bit_identical: true,
            note: "diagnostic trial census evidence only; not a production calibration receipt",
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    fn moe_cfg() -> Qwen4Config {
        let hf: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"
        ))
        .unwrap();
        Qwen4Config::from_moe_hf(&hf).unwrap()
    }

    fn flash_cfg() -> Qwen4Config {
        Qwen4Config::from_hf(&cuteafd_loader::plan::testing::qwen4_config(48)).unwrap()
    }

    fn parse_golden(extra: &[&str]) -> std::result::Result<super::super::GoldenArgs, clap::Error> {
        let base = [
            "cuteafd",
            "qwen4-golden",
            "--snapshot",
            "/model",
            "--native-lib",
            "/native.so",
            "--golden",
            "/golden",
        ];
        let cli = crate::cli::Cli::try_parse_from(base.into_iter().chain(extra.iter().copied()))?;
        let crate::cli::Commands::Qwen4Golden(args) = cli.command else {
            panic!("expected Qwen4Golden");
        };
        Ok(args)
    }

    #[test]
    fn trial_cap_flag_is_golden_only_and_rejected_on_serve_and_plan() {
        // serve-qwen4 and plan must reject every graph-census diagnostic flag.
        for flag in [
            &["--graph-census-trial-cap", "4GiB"][..],
            &["--graph-census-jsonl", "/tmp/census.jsonl"][..],
            &["--graph-census-max-rows", "4"][..],
            &["--graph-census-verify-rows", "2,4"][..],
            &["--graph-census-isolate-captures", "true"][..],
        ] {
            let serve_argv: Vec<&str> = [
                "cuteafd",
                "serve-qwen4",
                "--snapshot",
                "/model",
                "--native-lib",
                "/native.so",
                "--local-experts",
            ]
            .into_iter()
            .chain(flag.iter().copied())
            .collect();
            assert!(crate::cli::Cli::try_parse_from(&serve_argv).is_err(), "serve-qwen4 accepted {flag:?}");

            let plan_argv: Vec<&str> = ["cuteafd", "plan", "--snapshot", "/model"]
                .into_iter()
                .chain(flag.iter().copied())
                .collect();
            assert!(crate::cli::Cli::try_parse_from(&plan_argv).is_err(), "plan accepted {flag:?}");
        }

        // Verify --graph-census-trial-cap has NO env var binding in clap.
        use clap::CommandFactory;
        let cmd = crate::cli::Cli::command();
        let golden_cmd = cmd
            .get_subcommands()
            .find(|sub| sub.get_name() == "qwen4-golden")
            .expect("qwen4-golden subcommand");
        for arg_id in [
            "graph_census_trial_cap",
            "graph_census_jsonl",
            "graph_census_max_rows",
            "graph_census_verify_rows",
            "graph_census_isolate_captures",
        ] {
            let arg = golden_cmd
                .get_arguments()
                .find(|a| a.get_id() == arg_id)
                .unwrap_or_else(|| panic!("missing golden arg {arg_id}"));
            assert_eq!(arg.get_env(), None, "{arg_id} must NOT bind an environment variable");
        }
    }

    #[test]
    fn golden_census_validation_accepts_strict_1rtx_fp8_shape_and_fails_closed_on_violations() -> Result<()> {
        let cfg = moe_cfg();
        let dir = tempfile::tempdir()?;
        let jsonl = dir.path().join("census.jsonl");
        let jsonl_str = jsonl.to_str().unwrap();

        // Valid strict 1-RTX / 0-Spark / all-local / FP8 KV / original core / no MTP / <= 4 GiB.
        let valid = parse_golden(&[
            "--local-experts",
            "--prefill-rows",
            "128",
            "--pool-tokens",
            "32768",
            "--max-context-tokens",
            "8192",
            "--slots",
            "8",
            "--graph-census-trial-cap",
            "4GiB",
            "--graph-census-jsonl",
            jsonl_str,
        ])?;
        let req = validate_moe_graph_census_args(&valid, &cfg)?;
        assert_eq!(req.trial_cap_bytes, 4 << 30);
        assert_eq!(req.max_rows, 4);
        assert!(req.verify_rows.is_empty());
        assert!(req.isolate_captures);

        // FlashNext must fail closed.
        assert!(validate_moe_graph_census_args(&valid, &flash_cfg()).is_err());

        // Out-of-bounds caps, disallowed shapes, and conflicting modes all fail closed.
        let bad_cases: &[(&str, &[&str])] = &[
            ("zero_cap", &["--local-experts", "--prefill-rows", "128", "--graph-census-trial-cap", "0", "--graph-census-jsonl", jsonl_str]),
            ("over_4gib_cap", &["--local-experts", "--prefill-rows", "128", "--graph-census-trial-cap", "4294967297B", "--graph-census-jsonl", jsonl_str]),
            ("5gib_cap", &["--local-experts", "--prefill-rows", "128", "--graph-census-trial-cap", "5GiB", "--graph-census-jsonl", jsonl_str]),
            ("graphs_off", &["--local-experts", "--prefill-rows", "128", "--decode-graphs", "false", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", jsonl_str]),
            ("dual_rtx", &["--local-experts", "--split-device", "1", "--prefill-rows", "128", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", jsonl_str]),
            ("sparks", &["--peers", "10.0.0.1:9870", "--prefill-rows", "2048", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", jsonl_str]),
            ("mtp_on", &["--local-experts", "--mtp", "1", "--prefill-rows", "128", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", jsonl_str]),
            ("kv_bf16", &["--local-experts", "--gqa-kv-cache", "bf16", "--prefill-rows", "128", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", jsonl_str]),
            ("kv_i8", &["--local-experts", "--gqa-kv-cache", "i8", "--prefill-rows", "128", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", jsonl_str]),
            ("kv_i8_i4", &["--local-experts", "--gqa-kv-cache", "i8:i4", "--prefill-rows", "128", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", jsonl_str]),
            ("kv_i4", &["--local-experts", "--gqa-kv-cache", "i4", "--prefill-rows", "128", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", jsonl_str]),
            ("compact_core", &["--local-experts", "--core-view", "k8-compact", "--prefill-rows", "128", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", jsonl_str]),
            ("partial_onboard", &["--local-experts", "--rtx-expert-layers", "20", "--prefill-rows", "128", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", jsonl_str]),
            ("multi_wave", &["--local-experts", "--prefill-rows", "128", "--prefill-waves", "2", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", jsonl_str]),
            ("shared_only", &["--shared-only", "--prefill-rows", "128", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", jsonl_str]),
            ("missing_jsonl", &["--local-experts", "--prefill-rows", "128", "--graph-census-trial-cap", "2GiB"]),
            ("relative_jsonl", &["--local-experts", "--prefill-rows", "128", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", "relative.jsonl"]),
            ("max_rows_below_4", &["--local-experts", "--prefill-rows", "128", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", jsonl_str, "--graph-census-max-rows", "3"]),
            ("max_rows_above_16", &["--local-experts", "--prefill-rows", "128", "--slots", "20", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", jsonl_str, "--graph-census-max-rows", "17"]),
            ("slots_below_max_rows", &["--local-experts", "--prefill-rows", "128", "--slots", "8", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", jsonl_str, "--graph-census-max-rows", "12"]),
            ("verify_row_zero", &["--local-experts", "--prefill-rows", "128", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", jsonl_str, "--graph-census-verify-rows", "0"]),
            ("verify_row_dup", &["--local-experts", "--prefill-rows", "128", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", jsonl_str, "--graph-census-verify-rows", "4,4"]),
            ("conflict_replay_check", &["--local-experts", "--prefill-rows", "128", "--replay-check", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", jsonl_str]),
        ];
        for (label, extra) in bad_cases {
            let parsed = parse_golden(extra)?;
            assert!(
                validate_moe_graph_census_args(&parsed, &cfg).is_err(),
                "expected fail-closed refusal for {label}"
            );
        }

        // Vision/media metadata fails closed.
        let mut with_media = valid.clone();
        with_media.engine.planner_media_cache_bytes = 64 << 20;
        assert!(validate_moe_graph_census_args(&with_media, &cfg).is_err());

        // Existing JSONL path refuses overwrite.
        std::fs::write(&jsonl, b"existing\n")?;
        assert!(validate_moe_graph_census_args(&valid, &cfg).is_err());
        Ok(())
    }

    #[test]
    fn ordered_census_plan_covers_w1_short_long_qsa_strides_and_optional_extensions() -> Result<()> {
        let cfg = moe_cfg();
        // Phase 2 default target: 32768 pool (512 record pages, 128 units), context 8192, slots 8, 2881 tokens.
        let req = MoeGraphCensusRequest {
            trial_cap_bytes: 4 << 30,
            jsonl_path: PathBuf::from("/tmp/unused.jsonl"),
            max_rows: 4,
            verify_rows: vec![],
            isolate_captures: true,
        };
        let plan = build_plan(&cfg, 512, 128, 8192, 8, 2881, &req)?;
        assert_eq!(plan.total_segments, 41);
        // 4 short W1 base (41 each = 164) + 4 long W1 base (10 each = 40)
        // + 4 short ps128 (10 each = 40) + 4 long ps128/pl32 (10 each = 40) = 284 total unique execs!
        assert_eq!(plan.cases.len(), 16);
        assert_eq!(plan.total_expected_captures, 284);
        let base_cases: Vec<_> = plan.cases.iter().filter(|c| c.group == GraphCensusPhaseGroup::W1Base).collect();
        assert_eq!(base_cases.len(), 8);
        assert_eq!(base_cases[0].rows(), 1);
        assert!(!base_cases[0].expected_long);
        assert_eq!(base_cases[0].expected_new_captures, 41);
        assert_eq!(base_cases[0].expected_capture_pass_hits, 0);
        assert_eq!(base_cases[4].rows(), 1);
        assert!(base_cases[4].expected_long);
        assert_eq!(base_cases[4].expected_page_stride, 64);
        assert_eq!(base_cases[4].expected_pool_stride, 16);
        assert_eq!(base_cases[4].expected_new_captures, 10);
        assert_eq!(base_cases[4].expected_capture_pass_hits, 31);

        let stride_cases: Vec<_> = plan.cases.iter().filter(|c| c.group == GraphCensusPhaseGroup::W1QsaStrides).collect();
        assert_eq!(stride_cases.len(), 8);
        assert_eq!(stride_cases[0].expected_page_stride, 128);
        assert_eq!(stride_cases[0].expected_pool_stride, 0);
        assert_eq!(stride_cases[4].expected_page_stride, 128);
        assert_eq!(stride_cases[4].expected_pool_stride, 32);
        assert!(plan.cases.iter().all(|c| c.expected_new_captures + c.expected_capture_pass_hits == 41));

        // Context 4096 admits only base page_stride=64 without inflating pool.
        let narrow = build_plan(&cfg, 512, 128, 4096, 8, 2881, &req)?;
        assert_eq!(narrow.cases.len(), 8);
        assert_eq!(narrow.total_expected_captures, 204);

        // Optional extended rows (5..=8) + target verify rows [2, 4] fit inside 32K pool cleanly.
        let ext_req = MoeGraphCensusRequest {
            max_rows: 8,
            verify_rows: vec![2, 4],
            ..req.clone()
        };
        let ext = build_plan(&cfg, 512, 128, 8192, 8, 2881, &ext_req)?;
        assert_eq!(
            ext.cases.iter().filter(|c| c.group == GraphCensusPhaseGroup::ExtendedDecode).count(),
            8
        );
        let verify_cases: Vec<_> = ext.cases.iter().filter(|c| c.group == GraphCensusPhaseGroup::VerifyTargetOnly).collect();
        assert_eq!(verify_cases.len(), 4);
        // Short verify widths 2 and 4 reuse the head (spec=false) from decode, so 40 new captures + 1 hit.
        assert_eq!((verify_cases[0].expected_new_captures, verify_cases[0].expected_capture_pass_hits), (40, 1));
        assert_eq!((verify_cases[2].expected_new_captures, verify_cases[2].expected_capture_pass_hits), (10, 31));

        // Insufficient pool for requested max_rows=16 long cases (needs 16*9=144 > 128 units) fails closed!
        let over_pool = MoeGraphCensusRequest { max_rows: 16, ..req.clone() };
        assert!(build_plan(&cfg, 512, 128, 8192, 16, 2881, &over_pool).is_err());

        // Short fixture (< 2140 tokens) fails closed.
        assert!(build_plan(&cfg, 512, 128, 8192, 8, 2000, &req).is_err());
        Ok(())
    }

    #[test]
    fn serve_path_never_passes_golden_trial_cap_to_moe_admission() {
        let serve_src = include_str!("serve.rs");
        assert!(!serve_src.contains("with_golden_graph_census"));
        assert!(!serve_src.contains("with_moe_engine_media_with_trial_cap"));
        assert!(!serve_src.contains("graph_census_trial_cap"));
        let mod_src = include_str!("mod.rs");
        let media = mod_src
            .split_once("    pub(super) fn with_engine_media<T>")
            .unwrap()
            .1
            .split_once("let requested =")
            .unwrap()
            .0;
        assert!(
            media.contains("self.with_moe_engine_media(args, media, body)"),
            "with_engine_media (serving route) must call standard with_moe_engine_media"
        );
        let moe_wrapper = mod_src
            .split_once("    fn with_moe_engine_media<T>")
            .unwrap()
            .1
            .split_once("    fn with_moe_engine_media_with_trial_cap<T>")
            .unwrap()
            .0;
        assert!(
            moe_wrapper.contains("self.with_moe_engine_media_with_trial_cap(args, media, None, body)"),
            "with_moe_engine_media (serving route) must unconditionally pass None for trial cap"
        );
    }

    #[test]
    fn observer_session_detaches_once_and_emits_terminal_record_on_success_error_summary_fail_and_panic() -> Result<()> {
        use crate::shared::decode_graph::device::{
            diagnostic_isolate_captures, Basis, Cycle, Preference, Site,
        };
        use crate::shared::decode_graph::GraphBank;
        use std::io::Write;
        use std::panic::{catch_unwind, AssertUnwindSafe};
        use std::sync::{Arc, Mutex};

        #[derive(Clone, Default)]
        struct SharedBuf(Arc<Mutex<Vec<u8>>>);
        impl Write for SharedBuf {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        struct FailingWriter;
        impl Write for FailingWriter {
            fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
                Err(std::io::Error::other("simulated disk full"))
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Err(std::io::Error::other("simulated disk full"))
            }
        }

        fn parse_lines(buf: &SharedBuf) -> Vec<serde_json::Value> {
            let bytes = buf.0.lock().unwrap().clone();
            String::from_utf8(bytes)
                .unwrap()
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect()
        }

        fn test_site() -> Site {
            Site {
                name: "qwen4_moe.segment",
                cycle: Cycle::Decode,
                preference: Preference::Adaptive,
                bootstrap: cuteafd_loader::serving_capacity::qwen_graphs::QWEN4_MOE_GRAPH_BYTES_PER_GRAPH,
                basis: Basis::Bytes,
                spans_devices: false,
            }
        }

        fn test_obs_config(device: i32) -> ObserverConfig {
            ObserverConfig {
                session_id: format!("census-session-test-{device}"),
                family: "qwen4_moe".into(),
                site: "qwen4_moe.segment".into(),
                rank: 0,
                device,
                device_uuid: "GPU-11111111-2222-3333-4444-555555555555".into(),
                sm: "sm_120".into(),
                isolate_captures: true,
            }
        }

        fn sample_summary(stats: ObserverStats) -> GraphCensusSummary {
            GraphCensusSummary {
                status: "ok",
                trial_cap_bytes: 4 << 30,
                admitted_reserve_bytes: 4 << 30,
                pool_tokens: 32768,
                max_context: 8192,
                slots: 8,
                prefill_rows: 128,
                decode_rows: 64,
                fixture_token_count: 2881,
                fixture_sha256: "deadbeef".into(),
                isolate_captures: true,
                w1_base_high_water_charged_bytes: 0,
                w1_full_high_water_charged_bytes: 0,
                w1_max_observed_complete_step_growth_bytes: 0,
                overall_high_water_charged_bytes: stats.high_water_charged_bytes,
                final_raw_level_bytes: Some(0),
                observer: stats,
                cases_planned: 16,
                cases_completed: 16,
                total_expected_captures: 284,
                total_captures: 284,
                total_hits: 0,
                total_eager_runs: 0,
                total_evictions: 0,
                total_donor_rekeys: 0,
                parity_all_bit_identical: true,
                note: "test",
            }
        }

        // 1. Success path writes exactly one terminal `summary` record and detaches.
        {
            let dev = -324_020;
            let mut bank: GraphBank<String, u64> = GraphBank::with_family("qwen4_moe");
            bank.attach_device_for_test(dev, 4 << 30, test_site())?;
            let buf = SharedBuf::default();
            let session = CensusObserverSession::attach(
                dev,
                4 << 30,
                DiagnosticObserver::with_writer(test_obs_config(dev), Box::new(buf.clone())),
            )?;
            assert!(diagnostic_isolate_captures(dev));
            let summary = session.finish(Ok(()), |(), stats| Ok(sample_summary(stats)))?;
            assert_eq!(summary.status, "ok");
            assert!(!diagnostic_isolate_captures(dev));
            assert!(detach_diagnostic_observer(dev).is_none());
            let rows = parse_lines(&buf);
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0]["record_kind"], "summary");
            assert_eq!(rows[0]["status"], "ok");
        }

        // 2. Body `Err` path detaches once and emits terminal `failure` record.
        {
            let dev = -324_021;
            let mut bank: GraphBank<String, u64> = GraphBank::with_family("qwen4_moe");
            bank.attach_device_for_test(dev, 4 << 30, test_site())?;
            let buf = SharedBuf::default();
            let session = CensusObserverSession::attach(
                dev,
                4 << 30,
                DiagnosticObserver::with_writer(test_obs_config(dev), Box::new(buf.clone())),
            )?;
            let err = session
                .finish(Err::<(), _>(anyhow::anyhow!("body parity mismatch")), |(), stats| {
                    Ok(sample_summary(stats))
                })
                .expect_err("body error must propagate");
            assert!(format!("{err:#}").contains("body parity mismatch"));
            assert!(!diagnostic_isolate_captures(dev));
            assert!(detach_diagnostic_observer(dev).is_none());
            let rows = parse_lines(&buf);
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0]["record_kind"], "failure");
            assert_eq!(rows[0]["status"], "failed");
            assert!(rows[0]["error"].as_str().unwrap().contains("body parity mismatch"));
        }

        // 3. Summary build/serialization error still emits terminal `failure` while file is writable and detaches.
        {
            let dev = -324_022;
            let mut bank: GraphBank<String, u64> = GraphBank::with_family("qwen4_moe");
            bank.attach_device_for_test(dev, 4 << 30, test_site())?;
            let buf = SharedBuf::default();
            let session = CensusObserverSession::attach(
                dev,
                4 << 30,
                DiagnosticObserver::with_writer(test_obs_config(dev), Box::new(buf.clone())),
            )?;
            let err = session
                .finish(Ok(()), |(), _stats| {
                    anyhow::bail!("summary serialization failure")
                })
                .expect_err("summary error must propagate");
            assert!(format!("{err:#}").contains("summary serialization failure"));
            assert!(!diagnostic_isolate_captures(dev));
            assert!(detach_diagnostic_observer(dev).is_none());
            let rows = parse_lines(&buf);
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0]["record_kind"], "failure");
            assert!(rows[0]["error"].as_str().unwrap().contains("summary serialization failure"));
        }

        // 4. Panic inside body triggers Drop guard: observer is detached and terminal `failure` record is written.
        {
            let dev = -324_023;
            let mut bank: GraphBank<String, u64> = GraphBank::with_family("qwen4_moe");
            bank.attach_device_for_test(dev, 4 << 30, test_site())?;
            let buf = SharedBuf::default();
            let session = CensusObserverSession::attach(
                dev,
                4 << 30,
                DiagnosticObserver::with_writer(test_obs_config(dev), Box::new(buf.clone())),
            )?;
            assert!(diagnostic_isolate_captures(dev));
            let panicked = catch_unwind(AssertUnwindSafe(move || {
                let _guard = session;
                panic!("simulated census panic");
            }));
            assert!(panicked.is_err());
            assert!(!diagnostic_isolate_captures(dev));
            assert!(detach_diagnostic_observer(dev).is_none());
            let rows = parse_lines(&buf);
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0]["record_kind"], "failure");
            assert_eq!(rows[0]["status"], "failed");
            assert!(rows[0]["error"].as_str().unwrap().contains("panicked"));
        }

        // 5. Unwritable JSONL writer on terminal summary write returns `Err` and still detaches cleanly.
        {
            let dev = -324_024;
            let mut bank: GraphBank<String, u64> = GraphBank::with_family("qwen4_moe");
            bank.attach_device_for_test(dev, 4 << 30, test_site())?;
            let session = CensusObserverSession::attach(
                dev,
                4 << 30,
                DiagnosticObserver::with_writer(test_obs_config(dev), Box::new(FailingWriter)),
            )?;
            assert!(diagnostic_isolate_captures(dev));
            let err = session
                .finish(Ok(()), |(), stats| Ok(sample_summary(stats)))
                .expect_err("disk full on summary write must fail closed");
            assert!(format!("{err:#}").contains("simulated disk full"));
            assert!(!diagnostic_isolate_captures(dev));
            assert!(detach_diagnostic_observer(dev).is_none());
        }

        Ok(())
    }
}
