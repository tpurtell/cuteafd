//! Golden-only deterministic ordered decode-graph census for `qwen4_moe`.
//!
//! Operates strictly on the sealed 1- or 2-RTX whole-layer / 0..=8-Spark
//! (0 Sparks: all-local Whole/TP2 routed experts, 1 prefill wave; 1..=8 Sparks:
//! at least one remote Spark routed layer, 1..=4 prefill waves) / FP8-GQA-KV /
//! original-core / no-vision / 64-decode-row trial route (`<= 4 GiB`
//! explicit trial cap per coordinator rank charged once pre-KV via the shared
//! `#335` `QwenMoe` solver; Spark ranks capture no `qwen4_moe.segment` graphs
//! and receive zero graph allowance). Native MTP requires a single live RTX
//! with Sparks and the full speculation check. Never reachable from `serve-qwen4` or
//! `cuteafd plan`, never populates `qwen4_moe_working_set`, and fails closed on
//! any eager fallback, donor rekey/eviction, unmeasured/pending capture, hard
//! stop, measurement failure, Spark transport failure, or logits/state parity drift.

use anyhow::{ensure, Context, Result};
use cuteafd_core::GqaRowServingLayout;
use cuteafd_loader_qwen4::{families::qwen4::config::Qwen4Architecture, families::qwen4::config::Qwen4Attention, families::qwen4::decode_graph_bucket, families::qwen4::Qwen4Config};
use cuteafd_loader_qwen4::{placement::families::qwen4::moe_plan::MountMode, placement::families::qwen4::moe_plan::DECODE_ROWS};
use cuteafd_loader_placement::placement::Onboard;
use cuteafd_loader_placement::plan::checkpoint::CoreView;
use cuteafd_loader_qwen4::{serving_capacity::qwen_graphs::qwen_graph_segments, serving_capacity::qwen_graphs::QwenGraphShapeKey, serving_capacity::qwen_graphs::QWEN4_MOE_GRAPH_CENSUS_TRIAL_CAP_MAX, serving_capacity::qwen_graphs::QWEN_MIN_PAGE_STRIDE};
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

pub const SHORT_PREFILL_TOKENS: usize = 32;
pub const LONG_PREFILL_TOKENS: usize = 2100;
pub const MIN_CENSUS_TOKENS: usize = 2140;
pub const MIN_CENSUS_MAX_ROWS: usize = 4;
pub const MAX_CENSUS_ROWS: usize = 16;

/// A provisional share of the admitted diagnostic cap, before the live class has a physical sample.
pub(super) struct LiveTrialTicket {
    pub(super) cap_bytes: u64,
    pub(super) bytes: std::num::NonZeroU64,
}

impl LiveTrialTicket {
    fn new(cap_bytes: u64, planned_captures: u64, isolated: bool) -> Result<Self> {
        ensure!(isolated && cap_bytes <= QWEN4_MOE_GRAPH_CENSUS_TRIAL_CAP_MAX,
            "live trial tickets require isolated captures and a cap at or below 4 GiB");
        let bytes = cap_bytes.checked_div(planned_captures).and_then(std::num::NonZeroU64::new)
            .context("live trial cap must provide a positive ticket for every planned capture")?;
        Ok(Self { cap_bytes, bytes })
    }
}

/// Validated golden-only `qwen4_moe` graph-census trial request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoeGraphCensusRequest {
    pub rtx: usize,
    pub sparks: usize,
    pub trial_cap_bytes: u64,
    pub live_core: bool,
    pub jsonl_path: PathBuf,
    pub jsonl_paths: Vec<PathBuf>,
    pub max_rows: usize,
    /// Per-sequence widths packed into each target verify step.
    pub verify_rows: Vec<Vec<usize>>,
    pub all_strides: bool,
    pub native_mtp: bool,
    pub isolate_captures: bool,
}

fn valid_verify_batch(sequences: usize, width: usize, slots: usize) -> bool {
    (1..=MAX_CENSUS_ROWS).contains(&width)
        && (1..=slots).contains(&sequences)
        && sequences.checked_mul(width).is_some_and(|rows| rows <= DECODE_ROWS)
}

/// Explicit lists keep the original short/long cases. The full sweep also
/// exercises the wider QSA strides at each count.
fn verify_batches(entries: &[String], slots: usize) -> Result<(Vec<Vec<usize>>, bool)> {
    if matches!(entries, [entry] if entry == "all") {
        let batches: Vec<_> = super::engine::verify_widths().collect();
        let required = batches.iter().map(Vec::len).max().context("no speculative widths")?;
        ensure!(required <= slots,
            "Qwen4 MoE --graph-census-verify-rows all requires at least {required} slots");
        return Ok((batches, true));
    }
    let mut verify_seen = BTreeSet::new();
    for entry in entries {
        let (count, width) = entry.split_once('x').unwrap_or(("1", entry.as_str()));
        let sequences = count.parse::<usize>().context("invalid graph census verify sequence count")?;
        let width = width.parse::<usize>().context("invalid graph census verify width")?;
        ensure!(
            valid_verify_batch(sequences, width, slots),
            "invalid --graph-census-verify-rows {entry} (width 1..={MAX_CENSUS_ROWS}, up to {DECODE_ROWS} rows and {slots} slots)"
        );
        ensure!(verify_seen.insert((sequences, width)),
            "Qwen4 MoE --graph-census-verify-rows contains duplicate case {entry}");
    }
    Ok((verify_seen.into_iter().map(|(sequences, width)| vec![width; sequences]).collect(), false))
}

/// Derive per-rank JSONL evidence paths from `--graph-census-jsonl`:
/// - 1-RTX (`ranks == 1`): keeps `<path>` unchanged (byte-identical to Phase 1).
/// - 2-RTX (`ranks == 2`): writes `<stem>.rank0.jsonl` and `<stem>.rank1.jsonl`
///   beside `<path>` so each physical GPU maintains its own strictly ordered
///   `cuteafd.graph_census_observer/1` stream without colliding.
pub fn rank_jsonl_paths(base: &Path, ranks: usize) -> Result<Vec<PathBuf>> {
    ensure!(
        matches!(ranks, 1 | 2),
        "Qwen4 MoE graph census expects 1 or 2 coordinator ranks (got {ranks})"
    );
    ensure!(
        base.is_absolute(),
        "Qwen4 MoE --graph-census-jsonl must be an absolute path: {}",
        base.display()
    );
    let parent = base
        .parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .with_context(|| {
            format!(
                "Qwen4 MoE --graph-census-jsonl must have a parent directory: {}",
                base.display()
            )
        })?;
    let file_name = base
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty())
        .with_context(|| {
            format!(
                "Qwen4 MoE --graph-census-jsonl must end with a valid UTF-8 filename: {}",
                base.display()
            )
        })?;
    if ranks == 1 {
        return Ok(vec![base.to_path_buf()]);
    }
    let stem = file_name
        .strip_suffix(".jsonl")
        .filter(|s| !s.is_empty())
        .unwrap_or(file_name);
    Ok((0..ranks)
        .map(|rank| parent.join(format!("{stem}.rank{rank}.jsonl")))
        .collect())
}

/// Validate golden-only CLI arguments and shape invariants for the `qwen4_moe`
/// graph-census trial mode before touching CUDA or allocating device memory.
pub fn validate_moe_graph_census_args(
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
        !args.engine.shared_only && args.engine.expert_window.is_none(),
        "Qwen4 MoE graph-census trial mode forbids --shared-only and --expert-window"
    );
    let expected_sparks = if let Some(peers_raw) = args.engine.peers.as_deref() {
        ensure!(
            !args.engine.local_experts,
            "Qwen4 MoE graph-census trial mode cannot combine --peers with --local-experts"
        );
        ensure!(
            !peers_raw.is_empty(),
            "Qwen4 MoE graph-census trial mode --peers must list 1..=8 HOST:PORT Spark endpoints"
        );
        let mut unique_peers = BTreeSet::new();
        let mut peer_count = 0usize;
        for entry in peers_raw.split(',') {
            ensure!(
                !entry.is_empty(),
                "Qwen4 MoE graph-census trial mode --peers contains an empty endpoint entry: {peers_raw:?}"
            );
            let addr: std::net::SocketAddr = entry.parse().with_context(|| {
                format!("Qwen4 MoE graph-census --peers entry {entry:?} is not a valid HOST:PORT socket address")
            })?;
            ensure!(
                unique_peers.insert(addr),
                "Qwen4 MoE graph-census --peers contains duplicate endpoint {addr}"
            );
            peer_count += 1;
        }
        ensure!(
            (1..=8).contains(&peer_count),
            "Qwen4 MoE graph-census trial mode supports 1..=8 Spark peers when --peers is set (got {peer_count})"
        );
        if let Some(onboard) = args.engine.onboard {
            match onboard.resolve(cfg.layers) {
                Onboard::Auto => {}
                Onboard::Layers(count) if count < cfg.layers => {}
                Onboard::Layers(count) => anyhow::bail!(
                    "Qwen4 MoE graph-census trial mode with {peer_count} Sparks requires at least one remote Spark routed layer (got --rtx-expert-layers {count} for {} layers; use 0..{} or omit --peers for 0-Spark local census)",
                    cfg.layers,
                    cfg.layers
                ),
            }
        }
        ensure!(
            args.engine.prefill_waves <= 4,
            "Qwen4 MoE graph-census trial mode with Sparks requires --prefill-waves in 0..=4 (got {})",
            args.engine.prefill_waves
        );
        peer_count
    } else {
        ensure!(
            args.engine.local_experts,
            "Qwen4 MoE graph-census trial mode without --peers requires --local-experts"
        );
        if let Some(onboard) = args.engine.onboard {
            match onboard.resolve(cfg.layers) {
                Onboard::Auto => {}
                Onboard::Layers(count) if count == cfg.layers => {}
                Onboard::Layers(count) => anyhow::bail!(
                    "Qwen4 MoE graph-census trial mode with 0 Sparks requires all {} routed layers local on RTX (got {count})",
                    cfg.layers
                ),
            }
        }
        ensure!(
            args.engine.prefill_waves <= 1,
            "Qwen4 MoE graph-census trial mode with 0 Sparks requires single-wave prefill (--prefill-waves 0 or 1, got {})",
            args.engine.prefill_waves
        );
        0
    };
    let native_mtp = args.engine.mtp != 0;
    ensure!(native_mtp == args.spec_check,
        "the native MTP graph census requires --spec-check and --mtp 3 together");
    ensure!(
        args.engine.kv_format == GqaRowServingLayout::Fp8,
        "Qwen4 MoE graph-census trial mode requires --gqa-kv-cache fp8 (got {})",
        args.engine.kv_format
    );
    ensure!(
        args.engine.serving_encoder.is_none()
            && args.engine.planner_media_weights.is_none()
            && args.engine.planner_media_cache_bytes == 0,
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
    let (verify_rows, all_strides) = verify_batches(&args.graph_census_verify_rows, args.engine.slots)?;

    // Validate the complete MoE startup contract (whole-layer, distinct dual devices,
    // BF16 core, 64 decode rows, valid Spark prefill waves/capacities, etc.).
    let startup = super::validate_moe_startup_args(&args.engine, cfg, MountMode::DirectMount)?;
    if native_mtp {
        ensure!(args.engine.mtp == 3 && cfg.mtp_layers == 1 && args.engine.draft.is_none()
            && startup.shape.live_core && expected_sparks > 0 && !startup.shape.mtp_on_sparks
            && all_strides && args.engine.slots == MAX_CENSUS_ROWS && args.graph_census_max_rows == MAX_CENSUS_ROWS,
            "native MTP census requires MTP3, Spark experts, live buckets, 16 slots, max rows 16 and verify rows all");
    }
    let valid_waves = if expected_sparks == 0 {
        startup.shape.prefill_waves == 1
    } else {
        (1..=4).contains(&startup.shape.prefill_waves)
    };
    ensure!(
        matches!(startup.shape.rtx, 1 | 2)
            && startup.shape.sparks == expected_sparks
            && startup.shape.sparks <= 8
            && startup.shape.mtp == native_mtp
            && startup.encoder.is_none()
            && startup.shape.graphs
            && valid_waves
            && startup.shape.decode_rows == DECODE_ROWS
            && startup.shape.separate_prefill_slot
            && startup.shape.attention == cuteafd_loader_placement::placement::AttentionPlacement::Layers
            && startup.shape.kv_format == GqaRowServingLayout::Fp8,
        "Qwen4 MoE startup shape violates golden graph-census trial eligibility"
    );

    let jsonl_path = args
        .graph_census_jsonl
        .clone()
        .context("Qwen4 MoE --graph-census-trial-cap requires --graph-census-jsonl <ABSOLUTE_NEW_PATH>")?;
    let jsonl_paths = rank_jsonl_paths(&jsonl_path, startup.shape.rtx)?;
    for path in &jsonl_paths {
        ensure!(
            path.parent().is_some_and(Path::is_dir),
            "Qwen4 MoE --graph-census-jsonl parent directory must exist: {}",
            path.display()
        );
        ensure!(
            !path.try_exists()?,
            "Qwen4 MoE --graph-census-jsonl target already exists (refusing to overwrite {})",
            path.display()
        );
    }

    ensure!(!startup.shape.live_core || (startup.shape.rtx == 1 && args.graph_census_isolate_captures),
        "Qwen4 MoE live graph census requires one RTX coordinator and isolated capture measurements");
    Ok(MoeGraphCensusRequest {
        rtx: startup.shape.rtx,
        sparks: startup.shape.sparks,
        live_core: startup.shape.live_core,
        trial_cap_bytes,
        jsonl_path,
        jsonl_paths,
        max_rows: args.graph_census_max_rows,
        verify_rows,
        all_strides,
        native_mtp,
        isolate_captures: args.graph_census_isolate_captures,
    })
}

/// Phase group of one ordered census case, separating the base W1 rows (`1..=4`),
/// QSA table stride variants within the admitted pool/context, optional extended
/// rows (`5..=16`), and explicit target-only verify widths.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GraphCensusPhaseGroup {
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
pub struct GraphCensusCase {
    pub group: GraphCensusPhaseGroup,
    pub label: String,
    pub prefill: usize,
    pub widths: Vec<usize>,
    pub spec: bool,
    pub admit_capacity: usize,
    pub expected_long: bool,
    pub expected_page_stride: usize,
    pub expected_pool_stride: usize,
    pub expected_new_captures: u64,
    pub expected_capture_pass_hits: u64,
    pub expected_new_captures_per_rank: Vec<u64>,
    pub expected_capture_pass_hits_per_rank: Vec<u64>,
}

impl GraphCensusCase {
    pub fn rows(&self) -> usize {
        self.widths.iter().sum()
    }

    fn inputs<'a>(&self, tokens: &'a [u32]) -> Vec<&'a [u32]> {
        // Distinct fixture spans make row swaps between packed sequences visible.
        let packed = self.spec && self.widths.len() > 1;
        let mut first = if packed { 0 } else { self.prefill };
        self.widths.iter().map(|&width| {
            let input = &tokens[first..first + width];
            if packed { first += width; }
            input
        }).collect()
    }
}

/// Deterministic ordered census schedule derived purely from model geometry,
/// whole-layer attention owners, admitted pool/context/slots, and the bounded request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphCensusPlan {
    pub total_segments: u64,
    pub total_segments_per_rank: Vec<u64>,
    pub total_expected_captures: u64,
    pub total_expected_captures_per_rank: Vec<u64>,
    pub cases: Vec<GraphCensusCase>,
}

/// Build the deterministic ordered graph-census schedule for `qwen4_moe`.
/// Covers `rows 1..=4` short (`< 2051`) and long (`> 2051`), QSA table stride
/// geometry variants fitting the admitted `(pool, max_context)` without inflating
/// the requested pool, optional bounded `5..=max_rows`, and optional target verify rows.
/// Accounts for exact per-rank capture and hit counts from whole-layer `owners`
/// (with the head segment `cfg.layers` always owned by rank 0).
#[allow(clippy::too_many_arguments)]
pub fn build_plan(
    cfg: &Qwen4Config,
    owners: &[usize],
    pages: usize,
    pool_pages: usize,
    max_context: usize,
    slots: usize,
    token_count: usize,
    request: &MoeGraphCensusRequest,
    moe_capturable: impl Fn(usize) -> bool,
) -> Result<GraphCensusPlan> {
    ensure!(
        cfg.architecture == Qwen4Architecture::Moe,
        "graph census plan requires Qwen4Architecture::Moe"
    );
    ensure!(
        owners.len() == cfg.layers,
        "Qwen4 MoE graph census owners length ({}) differs from layers ({})",
        owners.len(),
        cfg.layers
    );
    let mut total_segments_per_rank = qwen_graph_segments(owners)
        .context("Qwen4 MoE graph census requires valid contiguous whole-layer owners")?;
    let ranks = total_segments_per_rank.len();
    ensure!(
        ranks == request.rtx,
        "Qwen4 MoE graph census owners rank count ({ranks}) differs from request rtx ({})",
        request.rtx
    );
    ensure!(
        request.sparks <= 8,
        "Qwen4 MoE graph census supports 0..=8 Sparks (got {})",
        request.sparks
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
    let segments = cfg.layers + usize::from(!request.live_core);
    if request.live_core {
        ensure!(ranks == 1, "live census requires one RTX coordinator");
        total_segments_per_rank[0] -= 1; // The live head executes eagerly.
    }
    // #552 stage 5: the engine's exact-row decode replays segment 0 and one tail executable when
    // `tail_graph_layout` holds for its MoE capturability (`run` passes the engine's own). Only a
    // single all-local exact-row rank ever reaches that path.
    let tail = ranks == 1 && request.sparks == 0 && !request.live_core
        && super::engine::tail_graph_layout(&cfg.ple_layers, cfg.layers, cfg.layers, &moe_capturable);
    if tail {
        total_segments_per_rank[0] = 2;
    }
    let total_segments: u64 = total_segments_per_rank.iter().sum();
    ensure!(total_segments == if tail { 2 } else { segments as u64 }, "Qwen4 MoE census segment count mismatch");
    let mut seen = vec![BTreeSet::new(); ranks];
    let mut cases = Vec::new();

    let mut push_case = |group: GraphCensusPhaseGroup,
                         prefill: usize,
                         widths: Vec<usize>,
                         stride_capacity: Option<usize>|
     -> Result<bool> {
        let sequences = widths.len();
        let width = *widths.iter().max().context("empty graph census batch")?;
        let rows = widths.iter().sum::<usize>();
        ensure!(widths.iter().all(|w| (1..=MAX_CENSUS_ROWS).contains(w)) && rows <= DECODE_ROWS,
            "invalid graph census batch {widths:?}");
        let spec = group == GraphCensusPhaseGroup::VerifyTargetOnly;
        let admit_capacity = stride_capacity.unwrap_or(prefill + width + 1);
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

        let mut new_captures_per_rank = vec![0u64; ranks];
        let bucket = request.live_core.then(|| decode_graph_bucket(rows, DECODE_ROWS)).transpose()?;
        let strides = [page_stride, page_stride, pool_stride];
        let keys: Vec<(usize, super::engine::GraphKey)> = if tail {
            vec![(0, super::engine::GraphKey::for_segment(0, cfg.attention.first().copied(), rows, None, spec,
                    expected_long, strides)),
                (0, super::engine::GraphKey::tail(1, rows, spec, expected_long, strides))]
        } else {
            (0..segments).map(|segment| (owners.get(segment).copied().unwrap_or(0),
                super::engine::GraphKey::for_segment(segment, cfg.attention.get(segment).copied(),
                    rows, bucket, spec, expected_long, strides))).collect()
        };
        for (owner, key) in keys {
            if seen[owner].insert(key) {
                new_captures_per_rank[owner] += 1;
            }
        }
        let new_captures: u64 = new_captures_per_rank.iter().sum();
        if new_captures == 0 && !request.live_core && !spec {
            return Ok(false);
        }
        let capture_pass_hits_per_rank: Vec<u64> = total_segments_per_rank
            .iter()
            .zip(&new_captures_per_rank)
            .map(|(&rank_total, &rank_new)| rank_total - rank_new)
            .collect();
        let ctx_tag = if expected_long { "long" } else { "short" };
        let kind_tag = if spec { "verify" } else { "decode" };
        let effective_pool_stride = if expected_long { pool_stride } else { 0 };
        let bucket_tag = bucket.map(|n| format!("_b{n}")).unwrap_or_default();
        let batch = if !spec || sequences == 1 {
            String::new()
        } else if rows == sequences * width {
            format!("_{sequences}x{width}")
        } else {
            format!("_{}", widths.iter().map(usize::to_string).collect::<Vec<_>>().join("+"))
        };
        let label = format!("{ctx_tag}_{kind_tag}_r{rows}{bucket_tag}_ps{page_stride}_pl{effective_pool_stride}{batch}");
        cases.push(GraphCensusCase {
            group,
            label,
            prefill,
            widths,
            spec,
            admit_capacity,
            expected_long,
            expected_page_stride: page_stride,
            expected_pool_stride: effective_pool_stride,
            expected_new_captures: new_captures,
            expected_capture_pass_hits: total_segments - new_captures,
            expected_new_captures_per_rank: new_captures_per_rank,
            expected_capture_pass_hits_per_rank: capture_pass_hits_per_rank,
        });
        Ok(true)
    };

    // 1. W1 base core: rows 1..=4 short (< 2051), then rows 1..=4 long (> 2051).
    let prefills = [SHORT_PREFILL_TOKENS, LONG_PREFILL_TOKENS];
    for prefill in prefills {
        for r in 1..=MIN_CENSUS_MAX_ROWS {
            let added = push_case(GraphCensusPhaseGroup::W1Base, prefill, vec![1; r], None)?;
            ensure!(added, "expected novel captures for W1 base prefill={prefill} rows={r}");
        }
    }

    // 2. Reuse W1's admitted QSA capacities for the full width sweep. At context
    // 8192, 17 units (4352 tokens) give page_stride=128 and pool_stride=32.
    let mut capacities = vec![None];
    let mut stride_units = (QWEN_MIN_PAGE_STRIDE / UNIT_PAGES) + 1;
    while stride_units * UNIT_ROWS <= max_context && stride_units <= pool_pages {
        let cap = Some(stride_units * UNIT_ROWS);
        if request.all_strides {
            capacities.push(cap);
        }
        for prefill in prefills {
            for r in 1..=MIN_CENSUS_MAX_ROWS {
                if r * stride_units <= pool_pages {
                    push_case(GraphCensusPhaseGroup::W1QsaStrides, prefill, vec![1; r], cap)?;
                }
            }
        }
        let next_units = (stride_units - 1).saturating_mul(2).saturating_add(1);
        if next_units <= stride_units {
            break;
        }
        stride_units = next_units;
    }

    // 3. Optional bounded extended decode rows (5..=max_rows) short + long.
    for &cap in &capacities {
        for prefill in prefills {
            for r in (MIN_CENSUS_MAX_ROWS + 1)..=request.max_rows {
                let added = push_case(GraphCensusPhaseGroup::ExtendedDecode, prefill, vec![1; r], cap)?;
                ensure!(added, "expected novel captures for extended prefill={prefill} rows={r}");
            }
        }
    }

    // 4. Replay each packing even when an earlier case warmed the same graph.
    // The sequence boundaries and live rows in the uploaded tables differ.
    for cap in capacities {
        for prefill in prefills {
            for widths in &request.verify_rows {
                push_case(GraphCensusPhaseGroup::VerifyTargetOnly, prefill, widths.clone(), cap)?;
            }
        }
    }

    let total_expected_captures_per_rank: Vec<u64> = seen.iter().map(|s| s.len() as u64).collect();
    let total_expected_captures: u64 = total_expected_captures_per_rank.iter().sum();
    Ok(GraphCensusPlan {
        total_segments,
        total_segments_per_rank,
        total_expected_captures,
        total_expected_captures_per_rank,
        cases,
    })
}

/// Identities verified during the pre-weight sample and selected-module admission.
#[derive(Debug, Clone, Serialize)]
pub(super) struct CensusOwner {
    pub live_core: bool,
    pub source_commit: &'static str,
    pub coordinator: cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::RoleIdentity,
    pub core_receipt_sha256: String,
    pub checkpoint_config_sha256: String,
    pub selected_programs: Vec<String>,
    pub pending_code_bytes: u64,
    pub graph_owner_source: String,
    pub bucket_ladder: &'static [usize],
}

/// Summary emitted per rank on completion of a golden-only `qwen4_moe` graph census.
#[derive(Debug, Clone, Serialize)]
pub struct GraphCensusSummary {
    pub status: &'static str,
    pub shape: QwenGraphShapeKey,
    pub rank: usize,
    pub owners_count: usize,
    pub spark_ranks: usize,
    pub local_expert_layers: usize,
    pub remote_expert_layers: usize,
    pub owned_layers: usize,
    pub owned_full_layers: usize,
    pub owned_segments: u64,
    /// Target layers tapped by the loaded DFlash2 drafter during verify.
    pub dflash_tap_layers: Vec<usize>,
    /// Real native draft, verify and commit comparisons after the physical census.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mtp3_bitwise_cases: Option<usize>,
    pub layer_owners: Vec<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub program_owner: Option<CensusOwner>,
    pub trial_cap_bytes: u64,
    pub admitted_reserve_bytes: u64,
    pub pool_tokens: usize,
    pub max_context: usize,
    pub slots: usize,
    pub prefill_rows: usize,
    pub prefill_unit_rows: usize,
    pub prefill_waves: usize,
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

/// Guard owning an attached `DiagnosticObserver` for one physical rank.
/// Guarantees that the observer is detached once on every exit path (normal
/// completion, body error, summary serialization/write failure, partial sibling
/// attach failure, or stack unwind after a panic) and that a single terminal
/// JSONL record (`"summary"` or `"failure"`) is emitted whenever the underlying
/// writer is still writable.
struct CensusObserverSession {
    rank: usize,
    device_id: i32,
    trial_cap_bytes: u64,
    detached: Option<DiagnosticObserver>,
    terminal_written: bool,
}

impl CensusObserverSession {
    fn attach(
        rank: usize,
        device_id: i32,
        trial_cap_bytes: u64,
        observer: DiagnosticObserver,
    ) -> Result<Self> {
        attach_diagnostic_observer(device_id, observer)?;
        Ok(Self {
            rank,
            device_id,
            trial_cap_bytes,
            detached: None,
            terminal_written: false,
        })
    }

    fn detach_now(&mut self) {
        if self.detached.is_none() {
            self.detached = detach_diagnostic_observer(self.device_id);
        }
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

/// Ordered collection of per-rank Drop-guarded `CensusObserverSession`s.
/// Attaching all ranks fails closed: if rank 1 attachment fails, rank 0 is
/// immediately detached and receives a terminal `"failure"` record.
struct CensusObserverSessions {
    sessions: Vec<CensusObserverSession>,
}

impl CensusObserverSessions {
    fn attach_all(
        trial_cap_bytes: u64,
        observers: Vec<(usize, i32, DiagnosticObserver)>,
    ) -> Result<Self> {
        ensure!(
            !observers.is_empty(),
            "Qwen4 MoE graph census requires at least one observer session"
        );
        let mut sessions = Vec::with_capacity(observers.len());
        for (rank, device_id, observer) in observers {
            match CensusObserverSession::attach(rank, device_id, trial_cap_bytes, observer) {
                Ok(session) => sessions.push(session),
                Err(error) => {
                    let msg = format!("{error:#}");
                    for mut existing in sessions {
                        existing.detach_now();
                        existing.emit_failure(msg.clone());
                    }
                    return Err(error);
                }
            }
        }
        Ok(Self { sessions })
    }

    /// Detach every rank's diagnostic observer once and write either the
    /// terminal `"summary"` record on every rank (on success) or the terminal
    /// `"failure"` record on every rank (on body error, summary construction/
    /// serialization error, pre-summary writer unhealthiness, or summary write
    /// error).
    ///
    /// Evidence contract: a multi-rank census run is valid ONLY when every
    /// rank's JSONL file ends with `"record_kind": "summary"` (`"status": "ok"`)
    /// and contains no `"failure"` record. If a later rank fails while writing
    /// its summary, every earlier rank receives an invalidating terminal
    /// `"failure"` record so even a single-rank reader rejects the run fail-closed.
    fn finish_all<T, F>(
        mut self,
        body_result: Result<T>,
        build_summaries: F,
    ) -> Result<Vec<GraphCensusSummary>>
    where
        F: FnOnce(T, Vec<ObserverStats>) -> Result<Vec<GraphCensusSummary>>,
    {
        for session in &mut self.sessions {
            session.detach_now();
        }
        let body = match body_result {
            Ok(body) => body,
            Err(error) => {
                let msg = format!("{error:#}");
                for session in &mut self.sessions {
                    session.emit_failure(msg.clone());
                }
                return Err(error);
            }
        };
        let mut stats = Vec::with_capacity(self.sessions.len());
        for session in &self.sessions {
            let Some(obs) = session.detached.as_ref() else {
                let error = anyhow::anyhow!(
                    "Qwen4 MoE diagnostic observer rank {} (device {}) disappeared before summary",
                    session.rank,
                    session.device_id
                );
                let msg = format!("{error:#}");
                for s in &mut self.sessions {
                    s.emit_failure(msg.clone());
                }
                return Err(error);
            };
            stats.push(obs.stats());
        }
        let built = build_summaries(body, stats).and_then(|summaries| {
            ensure!(
                summaries.len() == self.sessions.len(),
                "Qwen4 MoE graph census built {} summaries for {} observer sessions",
                summaries.len(),
                self.sessions.len()
            );
            let mut encoded = Vec::with_capacity(summaries.len());
            for summary in summaries {
                let value = serde_json::to_value(&summary)?;
                let line = serde_json::to_string(&summary)?;
                encoded.push((summary, value, line));
            }
            Ok(encoded)
        });
        let encoded = match built {
            Ok(encoded) => encoded,
            Err(error) => {
                let msg = format!("{error:#}");
                for session in &mut self.sessions {
                    session.emit_failure(msg.clone());
                }
                return Err(error);
            }
        };

        // Fail closed before emitting any rank's terminal `summary` if any rank's
        // writer has already recorded an I/O error during event logging.
        let mut precheck_err: Option<(usize, anyhow::Error)> = None;
        for session in &self.sessions {
            let obs = session
                .detached
                .as_ref()
                .expect("detached observer verified present above");
            if let Err(err) = obs.check_health() {
                precheck_err = Some((session.rank, err));
                break;
            }
        }
        if let Some((failed_rank, err)) = precheck_err {
            let msg = format!("rank {failed_rank} observer unhealthy before summary: {err:#}");
            for session in &mut self.sessions {
                session.emit_failure(msg.clone());
            }
            return Err(err);
        }

        let mut summaries = Vec::with_capacity(encoded.len());
        let mut lines = Vec::with_capacity(encoded.len());
        let mut write_err: Option<(usize, anyhow::Error)> = None;
        for (idx, (summary, value, line)) in encoded.into_iter().enumerate() {
            if let Some((failed_rank, err)) = &write_err {
                self.sessions[idx].emit_failure(format!(
                    "sibling rank {failed_rank} summary write failed: {err:#}"
                ));
                continue;
            }
            let rank = self.sessions[idx].rank;
            self.sessions[idx].terminal_written = true;
            let write_result = self.sessions[idx]
                .detached
                .as_mut()
                .expect("detached observer verified present above")
                .write_terminal_json("summary", value);
            match write_result {
                Ok(()) => {
                    summaries.push(summary);
                    lines.push((rank, line));
                }
                Err(err) => {
                    let msg = format!("sibling rank {rank} summary write failed: {err:#}");
                    for earlier in &mut self.sessions[..idx] {
                        if let Some(earlier_obs) = earlier.detached.as_mut() {
                            CensusObserverSession::write_failure(
                                earlier_obs,
                                earlier.trial_cap_bytes,
                                msg.clone(),
                            );
                        }
                    }
                    write_err = Some((rank, err));
                }
            }
        }
        if let Some((_, err)) = write_err {
            return Err(err);
        }
        if lines.len() == 1 {
            println!("qwen4_moe graph census summary: {}", lines[0].1);
        } else {
            for (rank, line) in &lines {
                println!("qwen4_moe graph census summary (rank {rank}): {line}");
            }
        }
        Ok(summaries)
    }
}

struct CensusRunMetrics {
    w1_base_hw: Vec<u64>,
    w1_full_hw: Vec<u64>,
    w1_max_step: Vec<u64>,
    cases_completed: usize,
    last_obs: Vec<CompletedCycleObservation>,
}

/// The engine-facing inputs of the census plan (#552 stage 5 review #1904). `run` plans through
/// [`plan_for`] with the live engine; tests plan through the same function with a model of one.
pub trait CensusPlanInputs {
    fn plan_cfg(&self) -> &Qwen4Config;
    fn plan_owners(&self) -> Vec<usize>;
    /// `[pages, pool_pages, max_context, slots]`.
    fn plan_geometry(&self) -> [usize; 4];
    /// Whether layer `index`'s MoE block is captured inside its decode segment.
    fn plan_moe_capturable(&self, index: usize) -> bool;
}

impl CensusPlanInputs for Qwen4Engine<'_> {
    fn plan_cfg(&self) -> &Qwen4Config { &self.cfg }
    fn plan_owners(&self) -> Vec<usize> { self.layer_owners() }
    fn plan_geometry(&self) -> [usize; 4] { [self.pages, self.pool_pages, self.max_context, self.slots] }
    fn plan_moe_capturable(&self, index: usize) -> bool { self.moe_capturable(index) }
}

/// The census plan of `engine`: its layout (tail executable or per-layer segments) follows the
/// engine's own MoE capturability, as its exact-row decode does.
pub fn plan_for(engine: &impl CensusPlanInputs, token_count: usize, request: &MoeGraphCensusRequest)
    -> Result<GraphCensusPlan> {
    let [pages, pool_pages, max_context, slots] = engine.plan_geometry();
    build_plan(engine.plan_cfg(), &engine.plan_owners(), pages, pool_pages, max_context, slots, token_count,
        request, |index| engine.plan_moe_capturable(index))
}

/// Execute the deterministic ordered graph-census golden diagnostic on a live
/// 1- or 2-RTX (0-Spark or 1..=8-Spark) `Qwen4Engine` admitted through
/// `QwenMoe::with_golden_graph_census_trial_cap`.
pub fn run(
    engine: &Qwen4Engine<'_>,
    tokens: &[u32],
    fixture_sha256: &str,
    request: &MoeGraphCensusRequest,
) -> Result<Vec<GraphCensusSummary>> {
    let device_ids = engine.owner_device_ids();
    let owners = engine.layer_owners();
    let ranks = device_ids.len();
    let has_sparks = engine.has_sparks();
    let spark_world = engine.spark_world_size();
    let local_expert_layers = engine.local_expert_layer_count();
    let remote_expert_layers = engine.remote_expert_layer_count();
    let prefill_unit_rows = engine.prefill_unit_rows();
    let prefill_waves = engine.prefill_waves();
    ensure!(
        engine.cfg.architecture == Qwen4Architecture::Moe
            && engine.use_graphs
            && matches!(ranks, 1 | 2)
            && (ranks == 1 || device_ids[0] != device_ids[1])
            && ranks == request.rtx
            && request.sparks <= 8
            && has_sparks == (request.sparks > 0)
            && spark_world == request.sparks
            && local_expert_layers + remote_expert_layers == engine.cfg.layers
            && ((request.sparks == 0 && remote_expert_layers == 0 && prefill_waves == 1)
                || (request.sparks > 0 && remote_expert_layers > 0 && (1..=4).contains(&prefill_waves)))
            && request.jsonl_paths.len() == ranks
            && owners.len() == engine.cfg.layers
            && engine.bucketed == request.live_core
            && (!request.live_core || (ranks == 1 && engine.census_owners.first().is_some_and(|owner| owner.live_core)))
            && engine.weights.layers.len() == engine.cfg.layers
            && engine.weights.mtp.is_some() == request.native_mtp
            && (!request.native_mtp || (request.live_core && has_sparks && engine.dflash().is_none()
                && request.all_strides && request.max_rows == MAX_CENSUS_ROWS && engine.slots == MAX_CENSUS_ROWS))
            && engine.kv_format == GqaRowServingLayout::Fp8,
        "Qwen4 MoE graph census requires a matching 1- or 2-RTX FP8-KV engine, graph mode, drafter and Spark routing"
    );
    let shape = QwenGraphShapeKey::resolve(ranks, has_sparks);
    let plan = plan_for(engine, tokens.len(), request)?;

    engine.prepare_serving_workspaces()?;
    let trial = request.live_core.then(|| LiveTrialTicket::new(
        request.trial_cap_bytes, plan.total_expected_captures, request.isolate_captures,
    )).transpose()?;
    let reserves = engine.configure_graph_cache_with_trial(trial)?;
    let expected_reserves = vec![request.trial_cap_bytes; ranks];
    ensure!(
        reserves == expected_reserves,
        "Qwen4 MoE graph census expected exact admitted trial reserves {expected_reserves:?}, got {reserves:?}"
    );

    let session_id = new_session_id();
    let mut created_paths: Vec<&Path> = Vec::with_capacity(ranks);
    let mut pending_observers = Vec::with_capacity(ranks);
    let open_result: Result<()> = (|| {
        for (rank, (&device_id, jsonl_path)) in device_ids.iter().zip(&request.jsonl_paths).enumerate() {
            let info = engine.library.cuda_device_info(device_id)?;
            ensure!(
                info.compute_capability_major == 12 && info.compute_capability_minor == 0,
                "Qwen4 MoE graph census rank {rank} requires SM120 (got sm_{}{})",
                info.compute_capability_major,
                info.compute_capability_minor
            );
            let sm = format!("sm_{}{}", info.compute_capability_major, info.compute_capability_minor);
            let device_uuid = resolve_cuda_device_uuid(device_id)?;
            let observer = DiagnosticObserver::to_file(
                ObserverConfig {
                    session_id: session_id.clone(),
                    family: "qwen4_moe".into(),
                    site: super::graph_spanning::segment(engine.cfg.architecture, engine.bucketed).name.into(),
                    rank,
                    device: device_id,
                    device_uuid,
                    sm,
                    isolate_captures: request.isolate_captures,
                },
                jsonl_path,
            )?;
            created_paths.push(jsonl_path);
            pending_observers.push((rank, device_id, observer));
        }
        Ok(())
    })();
    if let Err(error) = open_result {
        drop(pending_observers);
        for path in created_paths {
            let _ = std::fs::remove_file(path);
        }
        return Err(error);
    }
    let sessions = CensusObserverSessions::attach_all(request.trial_cap_bytes, pending_observers)?;

    let body_result: Result<CensusRunMetrics> = (|| {
        if request.sparks > 0 {
            crate::shared::spark_waves::healthy()
                .context("Qwen4 MoE Spark transport unhealthy before graph census")?;
        }
        engine.warm_decode_graphs(engine.slots, request.native_mtp)?;
        let mut last_obs = Vec::with_capacity(ranks);
        for (rank, &device_id) in device_ids.iter().enumerate() {
            let seed_obs = observe_seed_diagnostic(engine.library, device_id)
                .with_context(|| format!("rank {rank} (device {device_id}) diagnostic seed"))?;
            seed_obs
                .validate_census_step(0, 0, true)
                .with_context(|| format!("rank {rank} (device {device_id}) seed validation"))?;
            last_obs.push(seed_obs);
        }

        let mut w1_base_hw = vec![0u64; ranks];
        let mut w1_full_hw = vec![0u64; ranks];
        let mut w1_max_step = vec![0u64; ranks];
        let mut cases_completed = 0usize;

        for case in &plan.cases {
            let mut allocator = Allocator::new(engine.pages, engine.slots, &engine.cfg);
            let mut placements: Vec<_> = (0..case.widths.len())
                .map(|_| allocator.admit(case.admit_capacity))
                .collect::<Result<_>>()?;
            for placement in &mut placements {
                for chunk in tokens[..case.prefill].chunks(engine.prefill_rows) {
                    engine.prefill_device(placement, chunk, None, None, 1)?;
                }
            }
            if request.sparks > 0 {
                engine.drain_state()?;
                crate::shared::spark_waves::healthy()
                    .with_context(|| format!("{}: Spark transport unhealthy after prefill", case.label))?;
            }
            let original = placements.clone();
            let mut buffers = engine.census_state_buffers();
            if let Some(draft) = engine.dflash() {
                buffers.push(draft.census_tap_rows(case.rows())?);
            }
            let before = engine.snapshot_device_buffers(&buffers)?;
            let inputs = case.inputs(tokens);

            // 1. Eager reference pass from exact prefilled state.
            let mut eager_groups: Vec<_> = placements.iter_mut().zip(inputs.iter().copied()).collect();
            let eager_logits = engine
                .verify_device_ungraphed(&mut eager_groups, case.spec)?
                .context("Qwen4 MoE graph census eager logits missing")?
                .to_host(engine.library)?;
            if request.sparks > 0 {
                engine.drain_state()?;
                crate::shared::spark_waves::healthy()
                    .with_context(|| format!("{}: Spark transport unhealthy after eager pass", case.label))?;
            }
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
                let mut step_starts = Vec::with_capacity(ranks);
                for (rank, &device_id) in device_ids.iter().enumerate() {
                    step_starts.push(
                        diagnostic_step_begin(engine.library, device_id, &phase)
                            .with_context(|| format!("{phase}: rank {rank} step begin"))?,
                    );
                }
                let mut groups: Vec<_> = placements.iter_mut().zip(inputs.iter().copied()).collect();
                let logits = engine
                    .verify_device(&mut groups, case.spec)?
                    .with_context(|| format!("{phase}: graphed logits missing"))?;
                let graphed_logits = logits.to_host(engine.library)?;
                engine.verify_graphed_greedy(&logits, &graphed_logits, case.rows())?;
                engine.drain_state()?;
                if request.sparks > 0 {
                    crate::shared::spark_waves::healthy()
                        .with_context(|| format!("{phase}: Spark transport unhealthy after graphed pass"))?;
                }
                engine.poll_graph_cycles()?;
                for (rank, &device_id) in device_ids.iter().enumerate() {
                    let obs = observe_completed_cycle_diagnostic(
                        engine.library,
                        device_id,
                        "completed_cycle",
                        &step_starts[rank],
                    )
                    .with_context(|| format!("{phase}: rank {rank} completed-cycle observation"))?;
                    let (exp_caps, exp_hits) = if is_replay {
                        (0, plan.total_segments_per_rank[rank])
                    } else {
                        (
                            case.expected_new_captures_per_rank[rank],
                            case.expected_capture_pass_hits_per_rank[rank],
                        )
                    };
                    obs.validate_census_step(exp_caps, exp_hits, is_replay)
                        .with_context(|| format!("{phase}: rank {rank} (device {device_id})"))?;

                    if matches!(case.group, GraphCensusPhaseGroup::W1Base) {
                        w1_base_hw[rank] = w1_base_hw[rank].max(obs.charged_after_bytes);
                        w1_full_hw[rank] = w1_full_hw[rank].max(obs.charged_after_bytes);
                        w1_max_step[rank] = w1_max_step[rank].max(obs.step_arena_growth_bytes);
                    } else if matches!(case.group, GraphCensusPhaseGroup::W1QsaStrides) {
                        w1_full_hw[rank] = w1_full_hw[rank].max(obs.charged_after_bytes);
                        w1_max_step[rank] = w1_max_step[rank].max(obs.step_arena_growth_bytes);
                    }
                    last_obs[rank] = obs;
                }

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
                    "{phase}: graphed persistent cache/state or DFlash2 tap bytes diverged from eager control"
                );
            }
            cases_completed += 1;
            if ranks == 1 {
                println!(
                    "qwen4_moe graph census [{}/{}] {}: 0 state bytes differ, logits bit-identical, charged={} B, step_growth={} B, graphs={}",
                    cases_completed,
                    plan.cases.len(),
                    case.label,
                    last_obs[0].charged_after_bytes,
                    last_obs[0].step_arena_growth_bytes,
                    engine.captured_graphs(),
                );
            } else {
                let charged: Vec<u64> = last_obs.iter().map(|o| o.charged_after_bytes).collect();
                let graphs_per_rank = engine.captured_graphs_per_rank();
                println!(
                    "qwen4_moe graph census [{}/{}] {}: 0 state bytes differ, logits bit-identical, charged={charged:?} B, graphs={graphs_per_rank:?} (total={})",
                    cases_completed,
                    plan.cases.len(),
                    case.label,
                    engine.captured_graphs(),
                );
            }
        }

        engine.drain_state()?;
        let captured_per_rank = engine.captured_graphs_per_rank();
        for rank in 0..ranks {
            ensure!(
                last_obs[rank].counters_total.captures == plan.total_expected_captures_per_rank[rank],
                "Qwen4 MoE graph census rank {rank} settled {} total captures, expected {}",
                last_obs[rank].counters_total.captures,
                plan.total_expected_captures_per_rank[rank]
            );
            ensure!(
                captured_per_rank[rank] as u64 == plan.total_expected_captures_per_rank[rank],
                "Qwen4 MoE graph census rank {rank} retains {} captured graphs, expected {}",
                captured_per_rank[rank],
                plan.total_expected_captures_per_rank[rank]
            );
        }
        Ok(CensusRunMetrics {
            w1_base_hw,
            w1_full_hw,
            w1_max_step,
            cases_completed,
            last_obs,
        })
    })();

    sessions.finish_all(body_result, |metrics, stats_per_rank| {
        // The observers have detached. Keep proposal/commit work out of the
        // physical measurements, but fail the terminal record on any difference.
        let mtp3_bitwise_cases = request.native_mtp.then(|| engine.check_mtp_census(tokens)).transpose()?;
        let mut summaries = Vec::with_capacity(ranks);
        for (rank, stats) in stats_per_rank.into_iter().enumerate() {
            let owned_layers = owners.iter().filter(|&&o| o == rank).count();
            let owned_full_layers = owners
                .iter()
                .zip(&engine.cfg.attention)
                .filter(|(&o, &attn)| o == rank && attn == Qwen4Attention::Full)
                .count();
            summaries.push(GraphCensusSummary {
                status: "ok",
                program_owner: engine.census_owners.get(rank).cloned(),
                shape,
                rank,
                owners_count: ranks,
                spark_ranks: spark_world,
                local_expert_layers,
                remote_expert_layers,
                owned_layers,
                owned_full_layers,
                owned_segments: plan.total_segments_per_rank[rank],
                mtp3_bitwise_cases,
                dflash_tap_layers: engine.dflash().into_iter().flat_map(|d| d.tapped_layers()).collect(),
                layer_owners: owners.clone(),
                trial_cap_bytes: request.trial_cap_bytes,
                admitted_reserve_bytes: reserves[rank],
                pool_tokens: engine.pages * PAGE_ROWS,
                max_context: engine.max_context,
                slots: engine.slots,
                prefill_rows: engine.prefill_rows,
                prefill_unit_rows,
                prefill_waves,
                decode_rows: engine.decode_rows,
                fixture_token_count: tokens.len(),
                fixture_sha256: fixture_sha256.to_owned(),
                isolate_captures: request.isolate_captures,
                w1_base_high_water_charged_bytes: metrics.w1_base_hw[rank],
                w1_full_high_water_charged_bytes: metrics.w1_full_hw[rank],
                w1_max_observed_complete_step_growth_bytes: metrics.w1_max_step[rank],
                overall_high_water_charged_bytes: stats.high_water_charged_bytes,
                final_raw_level_bytes: metrics.last_obs[rank].raw_level_after_bytes,
                observer: stats,
                cases_planned: plan.cases.len(),
                cases_completed: metrics.cases_completed,
                total_expected_captures: plan.total_expected_captures_per_rank[rank],
                total_captures: metrics.last_obs[rank].counters_total.captures,
                total_hits: metrics.last_obs[rank].counters_total.hits,
                total_eager_runs: metrics.last_obs[rank].counters_total.eager_runs,
                total_evictions: metrics.last_obs[rank].counters_total.evictions,
                total_donor_rekeys: metrics.last_obs[rank].counters_total.donor_rekeys,
                parity_all_bit_identical: true,
                note: "diagnostic trial census evidence only; not a production calibration receipt",
            });
        }
        Ok(summaries)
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
        Qwen4Config::from_hf(&cuteafd_loader_placement::plan::testing::qwen4_config(48)).unwrap()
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
    fn rank_jsonl_path_derivation_preserves_single_rank_and_splits_dual_rank() -> Result<()> {
        assert_eq!(
            rank_jsonl_paths(Path::new("/tmp/census.jsonl"), 1)?,
            vec![PathBuf::from("/tmp/census.jsonl")]
        );
        assert_eq!(
            rank_jsonl_paths(Path::new("/tmp/census.jsonl"), 2)?,
            vec![
                PathBuf::from("/tmp/census.rank0.jsonl"),
                PathBuf::from("/tmp/census.rank1.jsonl"),
            ]
        );
        assert_eq!(
            rank_jsonl_paths(Path::new("/tmp/run1.dual"), 2)?,
            vec![
                PathBuf::from("/tmp/run1.dual.rank0.jsonl"),
                PathBuf::from("/tmp/run1.dual.rank1.jsonl"),
            ]
        );
        assert!(rank_jsonl_paths(Path::new("relative.jsonl"), 1).is_err());
        assert!(rank_jsonl_paths(Path::new("relative.jsonl"), 2).is_err());
        assert!(rank_jsonl_paths(Path::new("/tmp/census.jsonl"), 0).is_err());
        assert!(rank_jsonl_paths(Path::new("/tmp/census.jsonl"), 3).is_err());
        Ok(())
    }

    #[test]
    fn golden_census_validation_accepts_strict_1rtx_and_2rtx_fp8_shapes_and_fails_closed_on_violations() -> Result<()> {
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
        assert_eq!(req.rtx, 1);
        assert_eq!(req.trial_cap_bytes, 4 << 30);
        assert_eq!(req.jsonl_paths, vec![jsonl.clone()]);
        assert_eq!(req.max_rows, 4);
        assert!(req.verify_rows.is_empty());
        assert!(req.isolate_captures);

        assert!(!req.live_core);
        let mut live = valid.clone();
        live.engine.decode_graph_buckets = crate::shared::decode_graph::DecodeGraphBuckets::On;
        assert!(validate_moe_graph_census_args(&live, &cfg)?.live_core);
        live.graph_census_isolate_captures = false;
        assert!(validate_moe_graph_census_args(&live, &cfg).is_err());

        // Valid strict 2-RTX Dual0Spark whole-layer local (`--attention-placement layers` and `auto`).
        let dual_jsonl = dir.path().join("dual.jsonl");
        let dual_jsonl_str = dual_jsonl.to_str().unwrap();
        for placement in ["layers", "auto"] {
            let valid_dual = parse_golden(&[
                "--local-experts",
                "--device",
                "0",
                "--split-device",
                "1",
                "--attention-placement",
                placement,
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
                dual_jsonl_str,
            ])?;
            let dual_req = validate_moe_graph_census_args(&valid_dual, &cfg)?;
            assert_eq!(dual_req.rtx, 2);
            assert_eq!(dual_req.trial_cap_bytes, 4 << 30);
            assert_eq!(
                dual_req.jsonl_paths,
                vec![
                    dir.path().join("dual.rank0.jsonl"),
                    dir.path().join("dual.rank1.jsonl"),
                ]
            );
            assert_eq!(dual_req.max_rows, 4);
            assert!(dual_req.verify_rows.is_empty());
            assert!(dual_req.isolate_captures);
            // FlashNext must fail closed on 2-RTX too.
            assert!(validate_moe_graph_census_args(&valid_dual, &flash_cfg()).is_err());
        }

        // Valid strict 1-RTX + Sparks (SingleSparks) and 2-RTX + Sparks (DualSparks) shapes.
        let single_sparks_jsonl = dir.path().join("single_sparks.jsonl");
        let single_sparks_str = single_sparks_jsonl.to_str().unwrap();
        let valid_single_sparks = parse_golden(&[
            "--peers",
            "10.0.0.1:9870,10.0.0.2:9870,10.0.0.3:9870,10.0.0.4:9870",
            "--rtx-expert-layers",
            "0",
            "--prefill-rows",
            "2048",
            "--prefill-waves",
            "3",
            "--pool-tokens",
            "32768",
            "--max-context-tokens",
            "8192",
            "--slots",
            "8",
            "--graph-census-trial-cap",
            "4GiB",
            "--graph-census-jsonl",
            single_sparks_str,
        ])?;
        let ss_req = validate_moe_graph_census_args(&valid_single_sparks, &cfg)?;
        assert_eq!((ss_req.rtx, ss_req.sparks), (1, 4));
        assert_eq!(ss_req.trial_cap_bytes, 4 << 30);
        assert_eq!(ss_req.jsonl_paths, vec![single_sparks_jsonl.clone()]);
        assert!(validate_moe_graph_census_args(&valid_single_sparks, &flash_cfg()).is_err());

        let dual_sparks_jsonl = dir.path().join("dual_sparks.jsonl");
        let dual_sparks_str = dual_sparks_jsonl.to_str().unwrap();
        let valid_dual_sparks = parse_golden(&[
            "--device",
            "0",
            "--split-device",
            "1",
            "--attention-placement",
            "layers",
            "--peers",
            "10.0.0.1:9870,10.0.0.2:9870,10.0.0.3:9870,10.0.0.4:9870",
            "--rtx-expert-layers",
            "16",
            "--prefill-rows",
            "2048",
            "--prefill-waves",
            "2",
            "--pool-tokens",
            "32768",
            "--max-context-tokens",
            "8192",
            "--slots",
            "8",
            "--graph-census-trial-cap",
            "3GiB",
            "--graph-census-jsonl",
            dual_sparks_str,
        ])?;
        let ds_req = validate_moe_graph_census_args(&valid_dual_sparks, &cfg)?;
        assert_eq!((ds_req.rtx, ds_req.sparks), (2, 4));
        assert_eq!(ds_req.trial_cap_bytes, 3 << 30);
        assert_eq!(
            ds_req.jsonl_paths,
            vec![
                dir.path().join("dual_sparks.rank0.jsonl"),
                dir.path().join("dual_sparks.rank1.jsonl"),
            ]
        );
        assert!(validate_moe_graph_census_args(&valid_dual_sparks, &flash_cfg()).is_err());
        let mut dual_live = valid_dual_sparks.clone();
        dual_live.engine.decode_graph_buckets = crate::shared::decode_graph::DecodeGraphBuckets::On;
        assert!(validate_moe_graph_census_args(&dual_live, &cfg).is_err());

        // FlashNext must fail closed on 1-RTX.
        assert!(validate_moe_graph_census_args(&valid, &flash_cfg()).is_err());

        // Clap-level rejections (arguments refused before reaching validate_moe_graph_census_args).
        let clap_bad_cases: &[(&str, &[&str])] = &[
            ("sparks_waves_5", &["--peers", "10.0.0.1:9870", "--rtx-expert-layers", "0", "--prefill-rows", "2048", "--prefill-waves", "5", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", jsonl_str]),
            ("local_and_peers", &["--local-experts", "--peers", "10.0.0.1:9870", "--prefill-rows", "2048", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", jsonl_str]),
        ];
        for (label, extra) in clap_bad_cases {
            assert!(
                parse_golden(extra).is_err(),
                "expected clap parse refusal for {label}"
            );
        }

        // Validator-level rejections: every case MUST parse via clap and be rejected by validate_moe_graph_census_args.
        let bad_cases: &[(&str, &[&str])] = &[
            ("zero_cap", &["--local-experts", "--prefill-rows", "128", "--graph-census-trial-cap", "0", "--graph-census-jsonl", jsonl_str]),
            ("over_4gib_cap", &["--local-experts", "--prefill-rows", "128", "--graph-census-trial-cap", "4294967297B", "--graph-census-jsonl", jsonl_str]),
            ("5gib_cap", &["--local-experts", "--prefill-rows", "128", "--graph-census-trial-cap", "5GiB", "--graph-census-jsonl", jsonl_str]),
            ("dual_over_4gib_cap", &["--local-experts", "--split-device", "1", "--attention-placement", "layers", "--prefill-rows", "128", "--graph-census-trial-cap", "5GiB", "--graph-census-jsonl", dual_jsonl_str]),
            ("graphs_off", &["--local-experts", "--prefill-rows", "128", "--decode-graphs", "false", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", jsonl_str]),
            ("dual_graphs_off", &["--local-experts", "--split-device", "1", "--attention-placement", "layers", "--prefill-rows", "128", "--decode-graphs", "false", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", dual_jsonl_str]),
            ("dual_same_device", &["--local-experts", "--device", "0", "--split-device", "0", "--attention-placement", "layers", "--prefill-rows", "128", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", dual_jsonl_str]),
            ("dual_heads_placement", &["--local-experts", "--split-device", "1", "--attention-placement", "heads", "--prefill-rows", "128", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", dual_jsonl_str]),
            ("dual_context_placement", &["--local-experts", "--split-device", "1", "--attention-placement", "context", "--prefill-rows", "128", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", dual_jsonl_str]),
            ("sparks_all_40_onboard", &["--peers", "10.0.0.1:9870", "--rtx-expert-layers", "40", "--prefill-rows", "2048", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", jsonl_str]),
            ("sparks_9_peers", &["--peers", "10.0.0.1:9870,10.0.0.2:9870,10.0.0.3:9870,10.0.0.4:9870,10.0.0.5:9870,10.0.0.6:9870,10.0.0.7:9870,10.0.0.8:9870,10.0.0.9:9870", "--rtx-expert-layers", "0", "--prefill-rows", "2048", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", jsonl_str]),
            ("dual_sparks_heads_placement", &["--split-device", "1", "--attention-placement", "heads", "--peers", "10.0.0.1:9870", "--rtx-expert-layers", "0", "--prefill-rows", "2048", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", dual_jsonl_str]),
            ("dual_sparks_over_4gib_cap", &["--split-device", "1", "--attention-placement", "layers", "--peers", "10.0.0.1:9870", "--rtx-expert-layers", "0", "--prefill-rows", "2048", "--graph-census-trial-cap", "5GiB", "--graph-census-jsonl", dual_jsonl_str]),
            ("mtp_on", &["--local-experts", "--mtp", "1", "--prefill-rows", "128", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", jsonl_str]),
            ("dual_mtp_on", &["--local-experts", "--split-device", "1", "--attention-placement", "layers", "--mtp", "1", "--prefill-rows", "128", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", dual_jsonl_str]),
            ("kv_bf16", &["--local-experts", "--gqa-kv-cache", "bf16", "--prefill-rows", "128", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", jsonl_str]),
            ("dual_kv_bf16", &["--local-experts", "--split-device", "1", "--attention-placement", "layers", "--gqa-kv-cache", "bf16", "--prefill-rows", "128", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", dual_jsonl_str]),
            ("kv_i8", &["--local-experts", "--gqa-kv-cache", "i8", "--prefill-rows", "128", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", jsonl_str]),
            ("kv_i8_i4", &["--local-experts", "--gqa-kv-cache", "i8:i4", "--prefill-rows", "128", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", jsonl_str]),
            ("kv_i4", &["--local-experts", "--gqa-kv-cache", "i4", "--prefill-rows", "128", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", jsonl_str]),
            ("compact_core", &["--local-experts", "--core-view", "k8-compact", "--prefill-rows", "128", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", jsonl_str]),
            ("partial_onboard", &["--local-experts", "--rtx-expert-layers", "20", "--prefill-rows", "128", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", jsonl_str]),
            ("dual_partial_onboard", &["--local-experts", "--split-device", "1", "--attention-placement", "layers", "--rtx-expert-layers", "20", "--prefill-rows", "128", "--graph-census-trial-cap", "2GiB", "--graph-census-jsonl", dual_jsonl_str]),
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
            let parsed = parse_golden(extra)
                .unwrap_or_else(|e| panic!("expected clap to parse {label}, got {e}"));
            assert!(
                validate_moe_graph_census_args(&parsed, &cfg).is_err(),
                "expected validator fail-closed refusal for {label}"
            );
        }

        // Direct programmatic validator guard for Spark prefill_waves > 4 (bypassing clap range parser).
        let mut waves_5 = valid_single_sparks.clone();
        waves_5.engine.prefill_waves = 5;
        assert!(validate_moe_graph_census_args(&waves_5, &cfg).is_err());

        // Vision/media metadata fails closed.
        let mut with_media = valid.clone();
        with_media.engine.planner_media_cache_bytes = 64 << 20;
        assert!(validate_moe_graph_census_args(&with_media, &cfg).is_err());

        // Existing JSONL path refuses overwrite (single rank).
        std::fs::write(&jsonl, b"existing\n")?;
        assert!(validate_moe_graph_census_args(&valid, &cfg).is_err());

        // Unrelated existing file at the unused 2-RTX base path does NOT block validation
        // because 2-RTX writes only `<stem>.rank{0,1}.jsonl`.
        let valid_dual = parse_golden(&[
            "--local-experts",
            "--split-device",
            "1",
            "--attention-placement",
            "layers",
            "--prefill-rows",
            "128",
            "--graph-census-trial-cap",
            "2GiB",
            "--graph-census-jsonl",
            dual_jsonl_str,
        ])?;
        std::fs::write(&dual_jsonl, b"unrelated-base\n")?;
        validate_moe_graph_census_args(&valid_dual, &cfg)?;

        // Existing derived rank0 or rank1 JSONL refuses overwrite (dual rank).
        let rank1_path = dir.path().join("dual.rank1.jsonl");
        std::fs::write(&rank1_path, b"existing\n")?;
        assert!(validate_moe_graph_census_args(&valid_dual, &cfg).is_err());
        Ok(())
    }

    #[test]
    fn spark_live_verify_census_covers_dflash_batches_and_reuses_warm_buckets() -> Result<()> {
        let cfg = moe_cfg();
        let dir = tempfile::tempdir()?;
        let jsonl = dir.path().join("live.jsonl");
        // #39035: seven single-sequence widths and fourteen wider 4-row batches.
        let mut args = parse_golden(&[
            "--peers", "10.0.0.1:9870", "--rtx-expert-layers", "0", "--draft", "/drafter",
            "--prefill-rows", "2752", "--prefill-waves", "3", "--slots", "16",
            "--decode-graph-buckets", "on", "--graph-census-trial-cap", "1GiB",
            "--graph-census-jsonl", jsonl.to_str().unwrap(), "--graph-census-verify-rows",
            "2,3,4,5,6,7,8,3x4,4x4,5x4,6x4,7x4,8x4,9x4,10x4,11x4,12x4,13x4,14x4,15x4,16x4",
        ])?;
        let req = validate_moe_graph_census_args(&args, &cfg)?;
        assert!(req.live_core && req.rtx == 1 && req.sparks == 1);
        let owners = vec![0; cfg.layers];
        let plan = build_plan(&cfg, &owners, 1024, 256, 8192, 16, 2881, &req, |_| false)?;
        assert_eq!(plan.total_segments_per_rank, [40]);
        let verify: Vec<_> = plan.cases.iter().filter(|c| c.spec).collect();
        assert_eq!(verify.len(), 42);
        // Seven verify buckets. Short captures every layer, long adds just the ten full layers.
        assert_eq!(verify[..21].iter().map(|c| c.expected_new_captures).sum::<u64>(), 7 * 40);
        assert_eq!(verify[21..].iter().map(|c| c.expected_new_captures).sum::<u64>(), 7 * 10);
        assert_eq!(verify[0].expected_new_captures, 40);
        assert_eq!(verify[1].expected_capture_pass_hits, 40);
        assert!(verify[20].label.ends_with("16x4"));
        assert_eq!((verify[20].rows(), verify[20].expected_capture_pass_hits), (64, 40));
        assert_eq!(plan.total_expected_captures, 140 + 7 * 50);
        assert!(build_plan(&cfg, &owners, 512, 128, 8192, 16, 2881, &req, |_| false).is_err());

        for bad in ["0x4", "1x0", "17x2", "9x8", "1x17", "x4", "2x2x2", "4,1x4", "all,4"] {
            args.graph_census_verify_rows = bad.split(',').map(String::from).collect();
            assert!(validate_moe_graph_census_args(&args, &cfg).is_err(), "{bad}");
        }
        Ok(())
    }

    #[test]
    fn spark_live_census_covers_every_decode_and_verify_count_at_both_strides() -> Result<()> {
        let cfg = moe_cfg();
        let dir = tempfile::tempdir()?;
        let jsonl = dir.path().join("live.jsonl");
        let mut args = parse_golden(&[
            "--peers", "10.0.0.1:9870", "--rtx-expert-layers", "0", "--draft", "/drafter",
            "--prefill-rows", "2752", "--prefill-waves", "3", "--slots", "16",
            "--decode-graph-buckets", "on", "--graph-census-trial-cap", "2GiB",
            "--graph-census-jsonl", jsonl.to_str().unwrap(), "--graph-census-max-rows", "16",
            "--graph-census-verify-rows", "all",
        ])?;
        let req = validate_moe_graph_census_args(&args, &cfg)?;
        let owners = vec![0; cfg.layers];
        let plan = build_plan(&cfg, &owners, 1088, 272, 8192, 16, 2881, &req, |_| false)?;
        assert_eq!(plan.cases.len(), (16 + 63) * 4);
        // Four decode buckets and seven verify buckets. Each captures 40 layers
        // once, then the ten full-attention layers for each other geometry.
        assert_eq!(plan.total_expected_captures, (4 + 7) * (40 + 3 * 10));
        for (long, page, pool) in [(false, 64, 0), (true, 64, 16), (false, 128, 0), (true, 128, 32)] {
            let cases = plan.cases.iter().filter(|c|
                (c.expected_long, c.expected_page_stride, c.expected_pool_stride) == (long, page, pool));
            let decode = cases.clone().filter(|c| !c.spec).map(GraphCensusCase::rows);
            assert!(decode.eq(1..=16));
            let verify = cases.filter(|c| c.spec).collect::<Vec<_>>();
            assert!(verify.iter().map(|c| c.rows()).eq(2..=64));
            let ragged = verify[13 - 2];
            assert_eq!(ragged.widths, [4, 3, 3, 3]);
            assert!(ragged.label.ends_with("_4+3+3+3"));
            assert_eq!(ragged.expected_capture_pass_hits, 40);
        }
        // The largest wide-stride batch needs all 16 slots and 17 units each.
        assert!(build_plan(&cfg, &owners, 1084, 271, 8192, 16, 2881, &req, |_| false).is_err());
        args.graph_census_max_rows = 4;
        args.engine.slots = 15;
        assert!(validate_moe_graph_census_args(&args, &cfg).is_err());
        Ok(())
    }

    #[test]
    fn spark_live_mtp_census_requires_the_full_bitwise_sweep() -> Result<()> {
        let cfg = moe_cfg();
        let dir = tempfile::tempdir()?;
        let jsonl = dir.path().join("mtp.jsonl");
        let args = parse_golden(&[
            "--peers", "10.0.0.1:9870", "--rtx-expert-layers", "0", "--mtp", "3", "--spec-check",
            "--prefill-rows", "2752", "--prefill-waves", "3", "--slots", "16",
            "--decode-graph-buckets", "on", "--graph-census-trial-cap", "2GiB",
            "--graph-census-jsonl", jsonl.to_str().unwrap(), "--graph-census-max-rows", "16",
            "--graph-census-verify-rows", "all",
        ])?;
        let req = validate_moe_graph_census_args(&args, &cfg)?;
        assert!(req.native_mtp && req.live_core && req.all_strides);
        let mut args = args;
        args.engine.decode_graph_buckets = crate::shared::decode_graph::DecodeGraphBuckets::Auto;
        assert!(validate_moe_graph_census_args(&args, &cfg).is_err());
        args.engine.decode_graph_buckets = crate::shared::decode_graph::DecodeGraphBuckets::On;
        args.spec_check = false;
        assert!(validate_moe_graph_census_args(&args, &cfg).is_err());
        args.spec_check = true;
        args.graph_census_verify_rows.clear();
        assert!(validate_moe_graph_census_args(&args, &cfg).is_err());
        Ok(())
    }

    #[test]
    fn live_trial_tickets_use_budget_until_the_live_class_has_a_sample() -> Result<()> {
        use crate::shared::decode_graph::{device, GraphBank};
        use super::super::graph_spanning;

        let cap = QWEN4_MOE_GRAPH_CENSUS_TRIAL_CAP_MAX;
        let request = MoeGraphCensusRequest { rtx: 1, sparks: 0, jsonl_paths: vec![PathBuf::new()], trial_cap_bytes: cap, live_core: true,
            max_rows: 4, verify_rows: vec![], all_strides: false, native_mtp: false, isolate_captures: true, jsonl_path: PathBuf::new() };
        let plan = build_plan(&moe_cfg(), &vec![0; moe_cfg().layers], 512, 128, 8192, 8, 2881, &request, |_| true)?;
        let keys = plan.total_expected_captures;
        assert_eq!(keys, 140);
        let trial = LiveTrialTicket::new(cap, keys, true)?;
        for (bytes, count, isolated) in [(0, keys, true), (keys - 1, keys, true), (cap + 1, keys, true),
            (cap, 0, true), (cap, keys, false)] {
            assert!(LiveTrialTicket::new(bytes, count, isolated).is_err());
        }

        // Exercise the actual miss and settlement path. These injected unit-test samples
        // exercise accounting only and carry no physical calibration.
        let dev = -313_693;
        let site = |live, bootstrap| {
            let mut site = graph_spanning::segment(Qwen4Architecture::Moe, live);
            site.bootstrap = bootstrap;
            site
        };
        let mut exact: GraphBank<u32, u32> = GraphBank::with_family("qwen4_moe");
        let mut live: GraphBank<u32, u32> = GraphBank::with_family("qwen4_moe");
        exact.attach_device_for_test(dev, cap, site(false, 1024))?;
        live.attach_device_for_test(dev, cap, site(true, trial.bytes.get()))?;
        let pending = || device::snapshots().into_iter().find(|s| s.device == dev).unwrap().pending_capture;
        let before = exact.cache_ticket(&0, false, None).context("exact control ticket")?;
        exact.cache_commit(0, 0, before, 1, 1, false);
        exact.cache_measured(8192);

        let cold = live.cache_ticket(&0, false, None).context("first live capture refused")?;
        assert_eq!(pending(), cap / keys, "exact samples must not seed the live class");
        live.cache_commit(0, 0, cold, 1, 1, false);
        live.cache_measured(4096);
        let measured = live.cache_ticket(&1, false, None).context("second live capture refused")?;
        assert_eq!(pending(), 4096, "positive live sample must replace the provisional ticket");
        drop(measured);
        let control = exact.cache_ticket(&1, false, None).context("second exact capture refused")?;
        assert_eq!(pending(), 8192, "live measurements must not alter the exact class");
        drop(control);
        Ok(())
    }

    #[test]
    fn ordered_census_plan_covers_w1_short_long_qsa_strides_and_optional_extensions() -> Result<()> {
        let cfg = moe_cfg();
        let owners = vec![0usize; cfg.layers];
        // Phase 2 default target: 32768 pool (512 record pages, 128 units), context 8192, slots 8, 2881 tokens.
        let req = MoeGraphCensusRequest {
            rtx: 1,
            sparks: 0,
            live_core: false,
            trial_cap_bytes: 4 << 30,
            jsonl_path: PathBuf::from("/tmp/unused.jsonl"),
            jsonl_paths: vec![PathBuf::from("/tmp/unused.jsonl")],
            max_rows: 4,
            verify_rows: vec![],
            all_strides: false,
            native_mtp: false,
            isolate_captures: true,
        };
        let plan = build_plan(&cfg, &owners, 512, 128, 8192, 8, 2881, &req, |_| true)?;
        // One all-local exact-row rank replays segment 0 and the tail executable (#552 stage 5).
        assert_eq!(plan.total_segments, 2);
        assert_eq!(plan.total_segments_per_rank, vec![2]);
        // 4 short W1 base (2 each = 8) + 4 long W1 base (tail only = 4)
        // + 4 short ps128 (tail only = 4) + 4 long ps128/pl32 (tail only = 4) = 20 unique execs.
        assert_eq!(plan.cases.len(), 16);
        assert_eq!(plan.total_expected_captures, 20);
        assert_eq!(plan.total_expected_captures_per_rank, vec![20]);
        let base_cases: Vec<_> = plan.cases.iter().filter(|c| c.group == GraphCensusPhaseGroup::W1Base).collect();
        assert_eq!(base_cases.len(), 8);
        assert_eq!(base_cases[0].rows(), 1);
        assert!(!base_cases[0].expected_long);
        assert_eq!(base_cases[0].expected_new_captures, 2);
        assert_eq!(base_cases[0].expected_capture_pass_hits, 0);
        assert_eq!(base_cases[0].expected_new_captures_per_rank, vec![2]);
        assert_eq!(base_cases[0].expected_capture_pass_hits_per_rank, vec![0]);
        assert_eq!(base_cases[4].rows(), 1);
        assert!(base_cases[4].expected_long);
        assert_eq!(base_cases[4].expected_page_stride, 64);
        assert_eq!(base_cases[4].expected_pool_stride, 16);
        assert_eq!(base_cases[4].expected_new_captures, 1);
        assert_eq!(base_cases[4].expected_capture_pass_hits, 1);

        let stride_cases: Vec<_> = plan.cases.iter().filter(|c| c.group == GraphCensusPhaseGroup::W1QsaStrides).collect();
        assert_eq!(stride_cases.len(), 8);
        assert_eq!(stride_cases[0].expected_page_stride, 128);
        assert_eq!(stride_cases[0].expected_pool_stride, 0);
        assert_eq!(stride_cases[4].expected_page_stride, 128);
        assert_eq!(stride_cases[4].expected_pool_stride, 32);
        assert!(plan.cases.iter().all(|c| c.expected_new_captures + c.expected_capture_pass_hits == 2));

        // Context 4096 admits only base page_stride=64 without inflating pool.
        let narrow = build_plan(&cfg, &owners, 512, 128, 4096, 8, 2881, &req, |_| true)?;
        assert_eq!(narrow.cases.len(), 8);
        assert_eq!(narrow.total_expected_captures, 12);

        // Optional extended rows (5..=8) + target verify rows [2, 4] fit inside 32K pool cleanly.
        let ext_req = MoeGraphCensusRequest {
            max_rows: 8,
            verify_rows: vec![vec![2], vec![4]],
            ..req.clone()
        };
        let ext = build_plan(&cfg, &owners, 512, 128, 8192, 8, 2881, &ext_req, |_| true)?;
        assert_eq!(
            ext.cases.iter().filter(|c| c.group == GraphCensusPhaseGroup::ExtendedDecode).count(),
            8
        );
        let verify_cases: Vec<_> = ext.cases.iter().filter(|c| c.group == GraphCensusPhaseGroup::VerifyTargetOnly).collect();
        assert_eq!(verify_cases.len(), 4);
        // Verify keys segment 0 and the tail by spec: a short width captures both, its long twin the tail.
        assert_eq!((verify_cases[0].expected_new_captures, verify_cases[0].expected_capture_pass_hits), (2, 0));
        assert_eq!((verify_cases[2].expected_new_captures, verify_cases[2].expected_capture_pass_hits), (1, 1));

        // Bucketed decode captures 40 layer segments. The eager head has no capture.
        // Distinct real counts 2, 3 and 4 exercise the same newly captured bucket.
        let live_req = MoeGraphCensusRequest { live_core: true, ..ext_req };
        let live = build_plan(&cfg, &owners, 512, 128, 8192, 8, 2881, &live_req, |_| true)?;
        assert_eq!(live.total_segments, 40);
        assert_eq!(live.total_expected_captures, 240);
        assert_eq!(live.cases[1].expected_new_captures, 40);
        assert!(live.cases[1].label.contains("_r2_b4_"));
        for case in &live.cases[2..4] {
            assert_eq!((case.expected_new_captures, case.expected_capture_pass_hits), (0, 40));
        }
        assert!(live.cases.iter().all(|c| c.expected_new_captures + c.expected_capture_pass_hits == 40));
        let verify_cases: Vec<_> = live.cases.iter().filter(|c| c.group == GraphCensusPhaseGroup::VerifyTargetOnly).collect();
        assert_eq!(verify_cases.iter().map(|c| c.expected_new_captures).collect::<Vec<_>>(), [40, 0, 10, 0]);

        // Insufficient pool for requested max_rows=16 long cases (needs 16*9=144 > 128 units) fails closed!
        let over_pool = MoeGraphCensusRequest { max_rows: 16, ..req.clone() };
        assert!(build_plan(&cfg, &owners, 512, 128, 8192, 16, 2881, &over_pool, |_| true).is_err());

        // Short fixture (< 2140 tokens) fails closed.
        assert!(build_plan(&cfg, &owners, 512, 128, 8192, 8, 2000, &req, |_| true).is_err());
        Ok(())
    }

    /// #552 stage 5 review #1898: the census takes the engine's tail eligibility. A layout the
    /// engine replays per layer (PLE after layer 1, or a MoE block outside capture) keeps one
    /// executable per segment: `build_plan` derives the layout from the capturability it is given.
    #[test]
    fn census_mirrors_engine_tail_eligibility_for_ineligible_layouts() -> Result<()> {
        use super::super::engine::tail_graph_layout;
        let cfg = moe_cfg();
        let owners = vec![0usize; cfg.layers];
        assert!(tail_graph_layout(&cfg.ple_layers, cfg.layers, cfg.layers, |_| true));
        // `ple_layer_ids: [3]` (zero-based 2), one uncapturable MoE layer, a partially resident model.
        assert!(!tail_graph_layout(&[2], cfg.layers, cfg.layers, |_| true));
        assert!(!tail_graph_layout(&cfg.ple_layers, cfg.layers, cfg.layers, |index| index != 17));
        assert!(!tail_graph_layout(&cfg.ple_layers, cfg.layers - 1, cfg.layers, |_| true));
        // Layer 0's MoE block may run between segment 0 and the tail.
        assert!(tail_graph_layout(&cfg.ple_layers, cfg.layers, cfg.layers, |index| index != 0));

        let req = MoeGraphCensusRequest {
            rtx: 1,
            sparks: 0,
            live_core: false,
            trial_cap_bytes: 4 << 30,
            jsonl_path: PathBuf::from("/tmp/unused.jsonl"),
            jsonl_paths: vec![PathBuf::from("/tmp/unused.jsonl")],
            max_rows: 4,
            verify_rows: vec![],
            all_strides: false,
            native_mtp: false,
            isolate_captures: true,
        };
        // The plan selects its layout from the MoE capturability `run` passes (the engine's own):
        // all capturable -> the 2-executable tail; one uncapturable later MoE block or PLE after
        // layer 1 -> per-layer accounting, 41 segments, 4 short x 41 + 4 long x 10 + 8 ps128 x 10 = 284 keys.
        let tail = build_plan(&cfg, &owners, 512, 128, 8192, 8, 2881, &req, |_| true)?;
        assert_eq!((tail.total_segments_per_rank.clone(), tail.total_expected_captures), (vec![2], 20));
        let per_layer_checks = |plan: &GraphCensusPlan| {
            assert_eq!(plan.total_segments_per_rank, vec![41]);
            assert_eq!(plan.total_expected_captures, 284);
            assert!(plan.cases.iter().all(|c| c.expected_new_captures + c.expected_capture_pass_hits == 41));
        };
        per_layer_checks(&build_plan(&cfg, &owners, 512, 128, 8192, 8, 2881, &req, |index| index != 17)?);
        let late_ple = Qwen4Config { ple_layers: vec![2], ..cfg.clone() };
        per_layer_checks(&build_plan(&late_ple, &owners, 512, 128, 8192, 8, 2881, &req, |_| true)?);
        // Layer 0's MoE block runs between segment 0 and the tail: still the tail layout.
        let zero = build_plan(&cfg, &owners, 512, 128, 8192, 8, 2881, &req, |index| index != 0)?;
        assert_eq!(zero.total_segments_per_rank, vec![2]);
        // Live core never takes the tail, whatever the capturability.
        let live = MoeGraphCensusRequest { live_core: true, ..req };
        assert_eq!(build_plan(&cfg, &owners, 512, 128, 8192, 8, 2881, &live, |_| true)?.total_segments_per_rank, vec![40]);
        Ok(())
    }

    /// A model of the engine-facing census inputs: one all-local rank, `uncapturable` MoE layers.
    struct ModelEngine { cfg: Qwen4Config, uncapturable: Vec<usize> }

    impl CensusPlanInputs for ModelEngine {
        fn plan_cfg(&self) -> &Qwen4Config { &self.cfg }
        fn plan_owners(&self) -> Vec<usize> { vec![0; self.cfg.layers] }
        fn plan_geometry(&self) -> [usize; 4] { [512, 128, 8192, 8] }
        fn plan_moe_capturable(&self, index: usize) -> bool { !self.uncapturable.contains(&index) }
    }

    /// #552 stage 5 review #1904: the production planning path (`run` -> `plan_for`) follows the
    /// engine's MoE capturability, and the engine's own inputs and decode eligibility feed it.
    #[test]
    fn production_census_planning_follows_engine_capturability() -> Result<()> {
        let req = MoeGraphCensusRequest {
            rtx: 1,
            sparks: 0,
            live_core: false,
            trial_cap_bytes: 4 << 30,
            jsonl_path: PathBuf::from("/tmp/unused.jsonl"),
            jsonl_paths: vec![PathBuf::from("/tmp/unused.jsonl")],
            max_rows: 4,
            verify_rows: vec![],
            all_strides: false,
            native_mtp: false,
            isolate_captures: true,
        };
        let all = plan_for(&ModelEngine { cfg: moe_cfg(), uncapturable: vec![] }, 2881, &req)?;
        assert_eq!((all.total_segments_per_rank.clone(), all.total_expected_captures), (vec![2], 20));
        let l17 = plan_for(&ModelEngine { cfg: moe_cfg(), uncapturable: vec![17] }, 2881, &req)?;
        assert_eq!((l17.total_segments_per_rank.clone(), l17.total_expected_captures), (vec![41], 284));
        assert!(l17.cases.iter().all(|c| c.expected_new_captures + c.expected_capture_pass_hits == 41));
        let late_ple = Qwen4Config { ple_layers: vec![2], ..moe_cfg() };
        assert_eq!(plan_for(&ModelEngine { cfg: late_ple, uncapturable: vec![] }, 2881, &req)?
            .total_segments_per_rank, vec![41]);

        // The live wiring: run plans only through plan_for, the engine's inputs are its own
        // moe_capturable, and its decode eligibility applies the same predicate.
        let source = include_str!("graph_census.rs");
        let run = source.split_once("\npub fn run(").unwrap().1.split_once("\n}\n").unwrap().0;
        assert_eq!(run.matches("plan_for(engine, tokens.len(), request)").count(), 1);
        assert!(!run.contains("build_plan("));
        let inputs = source.split_once("impl CensusPlanInputs for Qwen4Engine<'_> {").unwrap().1
            .split_once("\n}\n").unwrap().0;
        assert!(inputs.contains("fn plan_moe_capturable(&self, index: usize) -> bool { self.moe_capturable(index) }"));
        let plan_for_body = source.split_once("\npub fn plan_for(").unwrap().1.split_once("\n}\n").unwrap().0;
        assert!(plan_for_body.contains("|index| engine.plan_moe_capturable(index))"));
        let engine = include_str!("engine.rs");
        let eligible = engine.split_once("    pub(super) fn tail_graph_eligible(&self) -> bool {").unwrap().1
            .split_once("\n    }\n").unwrap().0;
        assert!(eligible.contains("tail_graph_layout(&self.cfg.ple_layers, self.weights.layers.len(), self.cfg.layers,")
            && eligible.contains("|index| self.moe_capturable(index))"));
        Ok(())
    }

    #[test]
    fn dual_rtx_ordered_census_plan_partitions_segments_and_captures_per_rank() -> Result<()> {
        let cfg = moe_cfg();
        let req = MoeGraphCensusRequest {
            rtx: 2,
            sparks: 0,
            live_core: false,
            trial_cap_bytes: 4 << 30,
            jsonl_path: PathBuf::from("/tmp/dual.jsonl"),
            jsonl_paths: vec![
                PathBuf::from("/tmp/dual.rank0.jsonl"),
                PathBuf::from("/tmp/dual.rank1.jsonl"),
            ],
            max_rows: 4,
            verify_rows: vec![],
            all_strides: false,
            native_mtp: false,
            isolate_captures: true,
        };

        // 1. Symmetric 20/20 split: rank 0 owns layers 0..20 (5 full) + head = 21 segments;
        //    rank 1 owns layers 20..40 (5 full) = 20 segments.
        let sym_owners: Vec<usize> = (0..cfg.layers).map(|l| usize::from(l >= 20)).collect();
        let plan = build_plan(&cfg, &sym_owners, 512, 128, 8192, 8, 2881, &req, |_| true)?;
        assert_eq!(plan.total_segments, 41);
        assert_eq!(plan.total_segments_per_rank, vec![21, 20]);
        assert_eq!(plan.cases.len(), 16);
        // W1Base: rank 0 = 4*21 + 4*5 = 104, rank 1 = 4*20 + 4*5 = 100 (sum 204).
        // W1QsaStrides: rank 0 = 8*5 = 40, rank 1 = 8*5 = 40 (sum 80).
        // W1Full total: [144, 140], sum 284.
        assert_eq!(plan.total_expected_captures, 284);
        assert_eq!(plan.total_expected_captures_per_rank, vec![144, 140]);
        let base_cases: Vec<_> = plan.cases.iter().filter(|c| c.group == GraphCensusPhaseGroup::W1Base).collect();
        assert_eq!(base_cases[0].expected_new_captures_per_rank, vec![21, 20]);
        assert_eq!(base_cases[0].expected_capture_pass_hits_per_rank, vec![0, 0]);
        assert_eq!(base_cases[4].expected_new_captures_per_rank, vec![5, 5]);
        assert_eq!(base_cases[4].expected_capture_pass_hits_per_rank, vec![16, 15]);
        for case in &plan.cases {
            for rank in 0..2 {
                assert_eq!(
                    case.expected_new_captures_per_rank[rank] + case.expected_capture_pass_hits_per_rank[rank],
                    plan.total_segments_per_rank[rank],
                    "case {} rank {rank}",
                    case.label
                );
            }
            assert_eq!(
                case.expected_new_captures_per_rank.iter().sum::<u64>(),
                case.expected_new_captures
            );
        }

        // Extended rows (5..=8) + target-only verify widths [2, 4]:
        // Rank 0 owns the head segment (spec=false), so short verify reuses 1 hit on rank 0
        // and 0 hits on rank 1! Total: [298, 290], sum 588.
        let ext_req = MoeGraphCensusRequest {
            max_rows: 8,
            verify_rows: vec![vec![2], vec![4]],
            ..req.clone()
        };
        let ext = build_plan(&cfg, &sym_owners, 512, 128, 8192, 8, 2881, &ext_req, |_| true)?;
        assert_eq!(ext.total_expected_captures, 588);
        assert_eq!(ext.total_expected_captures_per_rank, vec![298, 290]);
        let verify_cases: Vec<_> = ext
            .cases
            .iter()
            .filter(|c| c.group == GraphCensusPhaseGroup::VerifyTargetOnly)
            .collect();
        assert_eq!(verify_cases.len(), 4);
        assert_eq!(verify_cases[0].expected_new_captures_per_rank, vec![20, 20]);
        assert_eq!(verify_cases[0].expected_capture_pass_hits_per_rank, vec![1, 0]);
        assert_eq!(verify_cases[2].expected_new_captures_per_rank, vec![5, 5]);
        assert_eq!(verify_cases[2].expected_capture_pass_hits_per_rank, vec![16, 15]);

        // 2. Asymmetric cut with 0 full-attention layers on rank 0 (cut = 3 -> layers 0,1,2 are GDN;
        //    first Full layer is layer 3 on rank 1): rank 0 gets 0 new captures / 4 hits on long &
        //    stride cases while rank 1 gets all 10 full-layer captures.
        let asym_owners: Vec<usize> = (0..cfg.layers).map(|l| usize::from(l >= 3)).collect();
        let asym = build_plan(&cfg, &asym_owners, 512, 128, 8192, 8, 2881, &req, |_| true)?;
        assert_eq!(asym.total_segments_per_rank, vec![4, 37]);
        assert_eq!(asym.total_expected_captures, 284);
        assert_eq!(asym.total_expected_captures_per_rank, vec![16, 268]);
        let asym_base: Vec<_> = asym.cases.iter().filter(|c| c.group == GraphCensusPhaseGroup::W1Base).collect();
        assert_eq!(asym_base[0].expected_new_captures_per_rank, vec![4, 37]);
        assert_eq!(asym_base[4].expected_new_captures_per_rank, vec![0, 10]);
        assert_eq!(asym_base[4].expected_capture_pass_hits_per_rank, vec![4, 27]);

        // 3. Mismatched or invalid owner vectors fail closed.
        assert!(build_plan(&cfg, &vec![0; cfg.layers], 512, 128, 8192, 8, 2881, &req, |_| true).is_err());
        assert!(build_plan(&cfg, &[0, 1], 512, 128, 8192, 8, 2881, &req, |_| true).is_err());
        let non_contiguous: Vec<usize> = (0..cfg.layers).map(|l| l % 2).collect();
        assert!(build_plan(&cfg, &non_contiguous, 512, 128, 8192, 8, 2881, &req, |_| true).is_err());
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
                bootstrap: cuteafd_loader_qwen4::serving_capacity::qwen_graphs::QWEN4_MOE_GRAPH_BYTES_PER_GRAPH,
                basis: Basis::Bytes,
                spans_devices: false,
            }
        }

        fn test_obs_config(rank: usize, device: i32) -> ObserverConfig {
            ObserverConfig {
                session_id: format!("census-session-test-{device}"),
                family: "qwen4_moe".into(),
                site: "qwen4_moe.segment".into(),
                rank,
                device,
                device_uuid: format!("GPU-11111111-2222-3333-4444-55555555555{rank}"),
                sm: "sm_120".into(),
                isolate_captures: true,
            }
        }

        fn sample_summary(rank: usize, owners_count: usize, stats: ObserverStats) -> GraphCensusSummary {
            let shape = QwenGraphShapeKey::resolve(owners_count, false);
            let layer_owners = if owners_count == 1 {
                vec![0; 40]
            } else {
                (0..40).map(|l| usize::from(l >= 20)).collect()
            };
            GraphCensusSummary {
                status: "ok",
                shape,
                rank,
                owners_count,
                spark_ranks: 0,
                local_expert_layers: 40,
                remote_expert_layers: 0,
                owned_layers: if owners_count == 1 { 40 } else { 20 },
                owned_full_layers: if owners_count == 1 { 10 } else { 5 },
                owned_segments: if owners_count == 1 { 41 } else if rank == 0 { 21 } else { 20 },
                layer_owners,
                program_owner: None,
                trial_cap_bytes: 4 << 30,
                admitted_reserve_bytes: 4 << 30,
                pool_tokens: 32768,
                max_context: 8192,
                slots: 8,
                prefill_rows: 128,
                prefill_unit_rows: 128,
                prefill_waves: 1,
                decode_rows: 64,
                fixture_token_count: 2881,
                fixture_sha256: "deadbeef".into(),
                isolate_captures: true,
                dflash_tap_layers: vec![],
                mtp3_bitwise_cases: None,
                w1_base_high_water_charged_bytes: 0,
                w1_full_high_water_charged_bytes: 0,
                w1_max_observed_complete_step_growth_bytes: 0,
                overall_high_water_charged_bytes: stats.high_water_charged_bytes,
                final_raw_level_bytes: Some(0),
                observer: stats,
                cases_planned: 16,
                cases_completed: 16,
                total_expected_captures: if owners_count == 1 { 284 } else if rank == 0 { 144 } else { 140 },
                total_captures: if owners_count == 1 { 284 } else if rank == 0 { 144 } else { 140 },
                total_hits: 0,
                total_eager_runs: 0,
                total_evictions: 0,
                total_donor_rekeys: 0,
                parity_all_bit_identical: true,
                note: "test",
            }
        }

        // 1. Single-rank success path writes one terminal `summary` record and detaches.
        {
            let dev = -324_020;
            let mut bank: GraphBank<String, u64> = GraphBank::with_family("qwen4_moe");
            bank.attach_device_for_test(dev, 4 << 30, test_site())?;
            let buf = SharedBuf::default();
            let sessions = CensusObserverSessions::attach_all(
                4 << 30,
                vec![(
                    0,
                    dev,
                    DiagnosticObserver::with_writer(test_obs_config(0, dev), Box::new(buf.clone())),
                )],
            )?;
            assert!(diagnostic_isolate_captures(dev));
            let summaries = sessions.finish_all(Ok(()), |(), stats| {
                Ok(vec![sample_summary(0, 1, stats.into_iter().next().unwrap())])
            })?;
            assert_eq!(summaries.len(), 1);
            assert_eq!(summaries[0].status, "ok");
            assert!(!diagnostic_isolate_captures(dev));
            assert!(detach_diagnostic_observer(dev).is_none());
            let rows = parse_lines(&buf);
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0]["record_kind"], "summary");
            assert_eq!(rows[0]["status"], "ok");
        }

        // 2. Single-rank body `Err` path detaches once and emits terminal `failure` record.
        {
            let dev = -324_021;
            let mut bank: GraphBank<String, u64> = GraphBank::with_family("qwen4_moe");
            bank.attach_device_for_test(dev, 4 << 30, test_site())?;
            let buf = SharedBuf::default();
            let sessions = CensusObserverSessions::attach_all(
                4 << 30,
                vec![(
                    0,
                    dev,
                    DiagnosticObserver::with_writer(test_obs_config(0, dev), Box::new(buf.clone())),
                )],
            )?;
            let err = sessions
                .finish_all(Err::<(), _>(anyhow::anyhow!("body parity mismatch")), |(), stats| {
                    Ok(vec![sample_summary(0, 1, stats.into_iter().next().unwrap())])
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

        // 3. Single-rank summary build/serialization error emits terminal `failure` and detaches.
        {
            let dev = -324_022;
            let mut bank: GraphBank<String, u64> = GraphBank::with_family("qwen4_moe");
            bank.attach_device_for_test(dev, 4 << 30, test_site())?;
            let buf = SharedBuf::default();
            let sessions = CensusObserverSessions::attach_all(
                4 << 30,
                vec![(
                    0,
                    dev,
                    DiagnosticObserver::with_writer(test_obs_config(0, dev), Box::new(buf.clone())),
                )],
            )?;
            let err = sessions
                .finish_all(Ok(()), |(), _stats| {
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

        // 4. Single-rank panic triggers Drop guard: detached and terminal `failure` written.
        {
            let dev = -324_023;
            let mut bank: GraphBank<String, u64> = GraphBank::with_family("qwen4_moe");
            bank.attach_device_for_test(dev, 4 << 30, test_site())?;
            let buf = SharedBuf::default();
            let sessions = CensusObserverSessions::attach_all(
                4 << 30,
                vec![(
                    0,
                    dev,
                    DiagnosticObserver::with_writer(test_obs_config(0, dev), Box::new(buf.clone())),
                )],
            )?;
            assert!(diagnostic_isolate_captures(dev));
            let panicked = catch_unwind(AssertUnwindSafe(move || {
                let _guard = sessions;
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

        // 5. Single-rank unwritable JSONL writer fails closed and still detaches cleanly.
        {
            let dev = -324_024;
            let mut bank: GraphBank<String, u64> = GraphBank::with_family("qwen4_moe");
            bank.attach_device_for_test(dev, 4 << 30, test_site())?;
            let sessions = CensusObserverSessions::attach_all(
                4 << 30,
                vec![(
                    0,
                    dev,
                    DiagnosticObserver::with_writer(test_obs_config(0, dev), Box::new(FailingWriter)),
                )],
            )?;
            assert!(diagnostic_isolate_captures(dev));
            let err = sessions
                .finish_all(Ok(()), |(), stats| {
                    Ok(vec![sample_summary(0, 1, stats.into_iter().next().unwrap())])
                })
                .expect_err("disk full on summary write must fail closed");
            assert!(format!("{err:#}").contains("simulated disk full"));
            assert!(!diagnostic_isolate_captures(dev));
            assert!(detach_diagnostic_observer(dev).is_none());
        }

        // 6. Dual-rank success: both devices attach, detach cleanly, and each writes its own summary.
        {
            let (d0, d1) = (-324_030, -324_031);
            let mut b0: GraphBank<String, u64> = GraphBank::with_family("qwen4_moe");
            let mut b1: GraphBank<String, u64> = GraphBank::with_family("qwen4_moe");
            b0.attach_device_for_test(d0, 4 << 30, test_site())?;
            b1.attach_device_for_test(d1, 4 << 30, test_site())?;
            let (buf0, buf1) = (SharedBuf::default(), SharedBuf::default());
            let sessions = CensusObserverSessions::attach_all(
                4 << 30,
                vec![
                    (0, d0, DiagnosticObserver::with_writer(test_obs_config(0, d0), Box::new(buf0.clone()))),
                    (1, d1, DiagnosticObserver::with_writer(test_obs_config(1, d1), Box::new(buf1.clone()))),
                ],
            )?;
            assert!(diagnostic_isolate_captures(d0) && diagnostic_isolate_captures(d1));
            let summaries = sessions.finish_all(Ok(()), |(), stats| {
                Ok(stats
                    .into_iter()
                    .enumerate()
                    .map(|(r, s)| sample_summary(r, 2, s))
                    .collect())
            })?;
            assert_eq!(summaries.len(), 2);
            assert_eq!((summaries[0].rank, summaries[1].rank), (0, 1));
            assert!(!diagnostic_isolate_captures(d0) && !diagnostic_isolate_captures(d1));
            assert!(detach_diagnostic_observer(d0).is_none() && detach_diagnostic_observer(d1).is_none());
            for (rank, dev, buf) in [(0, d0, &buf0), (1, d1, &buf1)] {
                let rows = parse_lines(buf);
                assert_eq!(rows.len(), 1);
                assert_eq!(rows[0]["record_kind"], "summary");
                assert_eq!(rows[0]["status"], "ok");
                assert_eq!(rows[0]["rank"], rank);
                assert_eq!(rows[0]["device"], dev);
                assert_eq!(rows[0]["shape"], "dual_0spark");
            }
        }

        // 7. Dual-rank body error detaches BOTH devices and writes terminal `failure` to BOTH.
        {
            let (d0, d1) = (-324_032, -324_033);
            let mut b0: GraphBank<String, u64> = GraphBank::with_family("qwen4_moe");
            let mut b1: GraphBank<String, u64> = GraphBank::with_family("qwen4_moe");
            b0.attach_device_for_test(d0, 4 << 30, test_site())?;
            b1.attach_device_for_test(d1, 4 << 30, test_site())?;
            let (buf0, buf1) = (SharedBuf::default(), SharedBuf::default());
            let sessions = CensusObserverSessions::attach_all(
                4 << 30,
                vec![
                    (0, d0, DiagnosticObserver::with_writer(test_obs_config(0, d0), Box::new(buf0.clone()))),
                    (1, d1, DiagnosticObserver::with_writer(test_obs_config(1, d1), Box::new(buf1.clone()))),
                ],
            )?;
            let err = sessions
                .finish_all(Err::<(), _>(anyhow::anyhow!("rank1 parity drift")), |(), stats| {
                    Ok(stats
                        .into_iter()
                        .enumerate()
                        .map(|(r, s)| sample_summary(r, 2, s))
                        .collect())
                })
                .expect_err("dual body error must propagate");
            assert!(format!("{err:#}").contains("rank1 parity drift"));
            assert!(!diagnostic_isolate_captures(d0) && !diagnostic_isolate_captures(d1));
            assert!(detach_diagnostic_observer(d0).is_none() && detach_diagnostic_observer(d1).is_none());
            for buf in [&buf0, &buf1] {
                let rows = parse_lines(buf);
                assert_eq!(rows.len(), 1);
                assert_eq!(rows[0]["record_kind"], "failure");
                assert!(rows[0]["error"].as_str().unwrap().contains("rank1 parity drift"));
            }
        }

        // 8. Dual-rank panic triggers Drop guard on BOTH ranks.
        {
            let (d0, d1) = (-324_034, -324_035);
            let mut b0: GraphBank<String, u64> = GraphBank::with_family("qwen4_moe");
            let mut b1: GraphBank<String, u64> = GraphBank::with_family("qwen4_moe");
            b0.attach_device_for_test(d0, 4 << 30, test_site())?;
            b1.attach_device_for_test(d1, 4 << 30, test_site())?;
            let (buf0, buf1) = (SharedBuf::default(), SharedBuf::default());
            let sessions = CensusObserverSessions::attach_all(
                4 << 30,
                vec![
                    (0, d0, DiagnosticObserver::with_writer(test_obs_config(0, d0), Box::new(buf0.clone()))),
                    (1, d1, DiagnosticObserver::with_writer(test_obs_config(1, d1), Box::new(buf1.clone()))),
                ],
            )?;
            assert!(diagnostic_isolate_captures(d0) && diagnostic_isolate_captures(d1));
            let panicked = catch_unwind(AssertUnwindSafe(move || {
                let _guard = sessions;
                panic!("simulated dual census panic");
            }));
            assert!(panicked.is_err());
            assert!(!diagnostic_isolate_captures(d0) && !diagnostic_isolate_captures(d1));
            assert!(detach_diagnostic_observer(d0).is_none() && detach_diagnostic_observer(d1).is_none());
            for buf in [&buf0, &buf1] {
                let rows = parse_lines(buf);
                assert_eq!(rows.len(), 1);
                assert_eq!(rows[0]["record_kind"], "failure");
                assert!(rows[0]["error"].as_str().unwrap().contains("panicked"));
            }
        }

        // 9. Partial attach failure (rank 0 attaches, rank 1 has no graph cache):
        //    rank 0 is rolled back, detached, and receives a terminal `failure` record.
        {
            let (d0, d1_missing) = (-324_036, -324_037);
            let mut b0: GraphBank<String, u64> = GraphBank::with_family("qwen4_moe");
            b0.attach_device_for_test(d0, 4 << 30, test_site())?;
            let (buf0, buf1) = (SharedBuf::default(), SharedBuf::default());
            let err = CensusObserverSessions::attach_all(
                4 << 30,
                vec![
                    (0, d0, DiagnosticObserver::with_writer(test_obs_config(0, d0), Box::new(buf0.clone()))),
                    (1, d1_missing, DiagnosticObserver::with_writer(test_obs_config(1, d1_missing), Box::new(buf1))),
                ],
            )
            .err()
            .expect("missing rank 1 graph cache must fail attach_all");
            assert!(format!("{err:#}").contains(&format!("device {d1_missing}")));
            assert!(!diagnostic_isolate_captures(d0));
            assert!(detach_diagnostic_observer(d0).is_none());
            let rows = parse_lines(&buf0);
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0]["record_kind"], "failure");
            assert!(rows[0]["error"].as_str().unwrap().contains(&format!("device {d1_missing}")));
        }

        // 10. Dual-rank writer failure on rank 0 fails closed, detaches BOTH, and emits `failure` on rank 1.
        {
            let (d0, d1) = (-324_038, -324_039);
            let mut b0: GraphBank<String, u64> = GraphBank::with_family("qwen4_moe");
            let mut b1: GraphBank<String, u64> = GraphBank::with_family("qwen4_moe");
            b0.attach_device_for_test(d0, 4 << 30, test_site())?;
            b1.attach_device_for_test(d1, 4 << 30, test_site())?;
            let buf1 = SharedBuf::default();
            let sessions = CensusObserverSessions::attach_all(
                4 << 30,
                vec![
                    (0, d0, DiagnosticObserver::with_writer(test_obs_config(0, d0), Box::new(FailingWriter))),
                    (1, d1, DiagnosticObserver::with_writer(test_obs_config(1, d1), Box::new(buf1.clone()))),
                ],
            )?;
            let err = sessions
                .finish_all(Ok(()), |(), stats| {
                    Ok(stats
                        .into_iter()
                        .enumerate()
                        .map(|(r, s)| sample_summary(r, 2, s))
                        .collect())
                })
                .expect_err("rank 0 summary write failure must fail closed");
            assert!(format!("{err:#}").contains("simulated disk full"));
            assert!(!diagnostic_isolate_captures(d0) && !diagnostic_isolate_captures(d1));
            assert!(detach_diagnostic_observer(d0).is_none() && detach_diagnostic_observer(d1).is_none());
            let rows1 = parse_lines(&buf1);
            assert_eq!(rows1.len(), 1);
            assert_eq!(rows1[0]["record_kind"], "failure");
            assert!(rows1[0]["error"].as_str().unwrap().contains("simulated disk full"));
        }

        // 11. Dual-rank writer failure on rank 1 fails closed, detaches BOTH, and appends an
        //     invalidating terminal `failure` record to rank 0 so rank 0's final record is
        //     `failure`/`failed` rather than `summary`/`ok`.
        {
            let (d0, d1) = (-324_040, -324_041);
            let mut b0: GraphBank<String, u64> = GraphBank::with_family("qwen4_moe");
            let mut b1: GraphBank<String, u64> = GraphBank::with_family("qwen4_moe");
            b0.attach_device_for_test(d0, 4 << 30, test_site())?;
            b1.attach_device_for_test(d1, 4 << 30, test_site())?;
            let buf0 = SharedBuf::default();
            let sessions = CensusObserverSessions::attach_all(
                4 << 30,
                vec![
                    (0, d0, DiagnosticObserver::with_writer(test_obs_config(0, d0), Box::new(buf0.clone()))),
                    (1, d1, DiagnosticObserver::with_writer(test_obs_config(1, d1), Box::new(FailingWriter))),
                ],
            )?;
            let err = sessions
                .finish_all(Ok(()), |(), stats| {
                    Ok(stats
                        .into_iter()
                        .enumerate()
                        .map(|(r, s)| sample_summary(r, 2, s))
                        .collect())
                })
                .expect_err("rank 1 summary write failure must fail closed");
            assert!(format!("{err:#}").contains("simulated disk full"));
            assert!(!diagnostic_isolate_captures(d0) && !diagnostic_isolate_captures(d1));
            assert!(detach_diagnostic_observer(d0).is_none() && detach_diagnostic_observer(d1).is_none());
            let rows0 = parse_lines(&buf0);
            assert_eq!(rows0.len(), 2, "rank 0 must append an invalidating terminal failure record");
            assert_eq!(rows0[0]["record_kind"], "summary");
            assert_eq!(rows0[1]["record_kind"], "failure");
            assert_eq!(rows0[1]["status"], "failed");
            let err_msg = rows0[1]["error"].as_str().unwrap();
            assert!(err_msg.contains("sibling rank 1 summary write failed"), "{err_msg}");
            assert!(err_msg.contains("simulated disk full"), "{err_msg}");
        }

        Ok(())
    }
}
